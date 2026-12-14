"""Evaluate PPO comparison checkpoints and v4 A on the same development cases."""

from __future__ import annotations

import argparse
import hashlib
import json
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
import yaml

from robot_sf.benchmark.map_runner.map_runner import _run_map_episode
from robot_sf.benchmark.map_runner.map_runner_episode import _point_to_segment_distance
from robot_sf.benchmark.map_runner.map_runner_observations import normalize_map_observation
from robot_sf.benchmark.map_runner_policies.planner_speed_profile import (
    resolve_planner_speed_profile,
)
from robot_sf.common.artifact_paths import get_repository_root
from robot_sf.planner.guarded_ppo import (
    GuardedPPOAdapter,
    build_guarded_ppo_config,
    build_guarded_ppo_fallback,
)
from robot_sf.training.ppo_campaign_world import CampaignPPOPlanner, campaign_scenario_path
from robot_sf.training.ppo_comparison import (
    ComparisonPPO,
    load_comparison_campaign,
    recipe_budget,
)
from robot_sf.training.ppo_comparison_env import (
    ACTION_SCHEMAS,
    GRID_VERSION,
    OBSERVATION_VERSION,
    ComparisonControllerInput,
    comparison_scene,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

_V4_A_SHA = "35fcda37ae4e920c1b05bf860727cc4b05782a091a0a63140fd2dc6925109e69"
_DEV_SEEDS = tuple(range(1011, 1021))
_GUARD = "configs/algos/guarded_ppo_release_v0_2_0_retrained.yaml"


def _checkpoint_hash(path: Path) -> str:
    """Return the file digest without reading the whole checkpoint into memory."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _load_candidate(path: Path) -> tuple[ComparisonPPO, str]:
    """Load only a finished checkpoint bound to the comparison contract.

    Returns:
        The deterministic evaluation model on CPU and its verified file digest.
    """
    receipt = json.loads((path.parent / "complete.json").read_text(encoding="utf-8"))
    checksum = _checkpoint_hash(path)
    if path.name != "final.zip" or receipt["checkpoint_sha256"] != checksum:
        raise ValueError("candidate checkpoint does not match the final training receipt")
    model = ComparisonPPO.load(path, device="cpu")
    if (
        model.num_timesteps != recipe_budget(receipt["recipe"])
        or model.comparison_recipe != receipt["recipe"]
        or model.comparison_observation_schema != OBSERVATION_VERSION
        or model.campaign_action_schema != ACTION_SCHEMAS[model.comparison_recipe["reachable"]]
    ):
        raise ValueError("candidate checkpoint has a different training or inference contract")
    return model, checksum


class ComparisonEpisodePolicy:
    """Run inference and collect braking evidence outside the learning signal."""

    def __init__(
        self,
        model: ComparisonPPO | CampaignPPOPlanner,
        scene: Mapping[str, Any],
        *,
        guarded: bool,
        checkpoint_sha256: str | None = None,
    ):
        """Keep the typed checkpoint, scene and optional guard mode for this episode."""
        self.model = model
        self.scene = scene
        self.guarded = guarded
        self.checkpoint_sha256 = checkpoint_sha256
        self.guard: GuardedPPOAdapter | None = None
        self.input: ComparisonControllerInput | None = None
        self.env: Any = None
        self.segments = np.empty((0, 2, 2))
        self.previous_clearance = float("inf")
        self.previous_step: tuple[float, bool, set[str]] | None = None
        self.opportunities: set[str] = set()
        self.first_brake: dict[str, int] = {}
        self.step = 0

    def bind(self, env: Any, config: dict[str, Any]) -> None:
        """Bind the actual map and plant after the benchmark runner resets them."""
        self.env = env
        if isinstance(self.model, CampaignPPOPlanner):
            self.model.bind_env(env)
        else:
            if env.config.grid_config.pedestrian_observation_version != GRID_VERSION:
                raise RuntimeError("candidate evaluation requires pedestrian grid v2")
            env.config.include_goal_next_valid = True
        walls = isinstance(self.model, ComparisonPPO) and self.model.comparison_recipe["walls"]
        self.input = ComparisonControllerInput(env, walls=walls)
        self.segments = np.asarray(list(env.simulator.iter_obstacle_segments()), dtype=float)
        if self.guarded:
            effective, _ = resolve_planner_speed_profile(
                "guarded_ppo", config, env=env, profile=self.scene["planner_speed_profile"]
            )
            self.guard = GuardedPPOAdapter(
                config=build_guarded_ppo_config(effective),
                fallback_adapter=build_guarded_ppo_fallback(effective),
            )
            self.guard.bind_env(env)

    def reset(self, *, seed: int) -> None:
        """Reset the checkpoint and guard hooks with the benchmark's episode seed."""
        if isinstance(self.model, CampaignPPOPlanner):
            self.model.reset(seed=seed)
        if self.guard is not None:
            self.guard.reset(seed=seed)

    def _record_applied_speed(self) -> None:
        """Read the executed result of the previous command, including the final step."""
        if self.previous_step is None:
            return
        before, requested, contexts = self.previous_step
        after = abs(float(self.env.simulator.robots[0].current_speed[0]))
        if requested and (before - after > 0.01):
            for context in contexts:
                self.first_brake.setdefault(context, self.step)
        self.previous_step = None

    def _braking_contexts(self, raw: dict, obs: dict) -> set[str]:
        """Mark shrinking static clearance and currently perceived closing pedestrians.

        Returns:
            The braking opportunities present before the current command.
        """
        robot = normalize_map_observation(raw)["robot"]
        position = np.asarray(robot["position"], dtype=float)
        clearance = min(_point_to_segment_distance(position, line) for line in self.segments)
        clearance -= float(np.asarray(robot["radius"]).item())
        wall = clearance < 1 and clearance < self.previous_clearance and self.step > 0
        self.previous_clearance = clearance
        count = int(obs["pedestrians_count"].item())
        relative = obs["pedestrians_positions"][:count]
        approaching = np.sum(relative * obs["pedestrians_velocities"][:count], axis=1) < 0
        close = np.linalg.norm(relative, axis=1) < 3
        visible = np.asarray(
            self.env.state.sensors.current_pedestrian_visibility[:count], dtype=bool
        )
        pedestrian = np.any(visible & approaching & close)
        return {key for key, active in (("wall", wall), ("pedestrian", pedestrian)) if active}

    def __call__(self, raw: dict[str, Any]) -> tuple[float, float]:
        """Return the candidate or baseline target, optionally passed through the guard."""
        if self.input is None:
            raise RuntimeError("the benchmark did not bind the comparison policy")
        raw = dict(raw)
        if "goal_next_valid" not in raw:
            # The runner binds the first reset observation after it has already been produced.
            raw["goal_next_valid"] = np.asarray(
                [self.env.simulator.next_goal_pos[0] is not None], dtype=np.float32
            )
        policy_input = self.input.observe(raw)
        if isinstance(self.model, CampaignPPOPlanner):
            result = self.model.step(raw)
            target = (result["v"], result["omega"])
        else:
            action, _ = self.model.predict(policy_input, deterministic=True)
            velocity = self.input.target(
                action,
                policy_input["robot_speed"],
                reachable=self.model.comparison_recipe["reachable"],
            )
            target = (float(velocity[0]), float(velocity[1]))
        if self.guard is not None:
            selected, _ = self.guard.choose_command(raw, target)
            return selected
        self._record_applied_speed()
        contexts = self._braking_contexts(raw, policy_input)
        speed = abs(float(policy_input["robot_speed"][0]))
        if speed > 0.15:
            self.opportunities.update(contexts)
            self.previous_step = (speed, speed - abs(target[0]) > 0.01, contexts)
        self.step += 1
        return target

    def stats(self) -> dict[str, Any]:
        """Return realized braking steps and the guard's intervention counts."""
        self._record_applied_speed()
        return {
            "braking_opportunities": sorted(self.opportunities),
            "first_brake_steps": self.first_brake,
            "guard": self.guard.diagnostics() if self.guard else {},
        }

    def build(
        self, algo: str, config: dict[str, Any], **_kwargs: Any
    ) -> tuple[Callable[[dict[str, Any]], tuple[float, float]], dict[str, Any]]:
        """Supply the benchmark runner with the bound callable and runtime hooks.

        Returns:
            The policy function and benchmark method metadata.
        """

        def policy(raw: dict[str, Any]) -> tuple[float, float]:
            return self(raw)

        policy.__dict__.update(
            _planner_bind_env=partial(self.bind, config=config),
            _planner_reset=self.reset,
            _planner_stats=self.stats,
        )
        metadata = {
            "algorithm": algo,
            "status": "ok",
            "comparison_checkpoint_sha256": self.checkpoint_sha256,
        }
        if isinstance(self.model, ComparisonPPO):
            metadata.update(
                comparison_recipe=self.model.comparison_recipe,
                comparison_action_schema=self.model.campaign_action_schema,
                comparison_observation_schema=self.model.comparison_observation_schema,
            )
        return policy, metadata


def _pair_signature(env: Any, _obs: Any) -> dict[str, str]:
    """Return a digest of simulator start states for the paired evidence check."""
    sim = env.simulator
    digest = hashlib.sha256()
    position, heading = sim.robots[0].pose
    for value in (position, heading, sim.ped_pos, sim.ped_vel, sim.robot_navs[0].waypoints):
        array = np.asarray(value, dtype="<f8")
        digest.update(str(array.shape).encode())
        digest.update(array.tobytes())
    return {"start_sha256": digest.hexdigest()}


def evaluate_development(
    model: ComparisonPPO | CampaignPPOPlanner,
    output: Path,
    *,
    arm: str,
    guarded: bool,
    scenario_name: str | None = None,
    checkpoint_sha256: str | None = None,
) -> None:
    """Write benchmark episode rows for the fixed, public development seed block."""
    if arm not in ("main", "wave_2"):
        raise ValueError("development selection allows only main and Wave 2")
    cfg, scenes = load_comparison_campaign(arm)
    selected = [scene for scene in scenes if scenario_name in (None, scene["name"])]
    if not selected:
        raise ValueError("the requested scene is absent from the development matrix")
    guard_config = yaml.safe_load((get_repository_root() / _GUARD).read_text(encoding="utf-8"))
    guard_config["fallback_to_goal"] = False
    candidate = isinstance(model, ComparisonPPO)
    if candidate:
        guard_config.pop("model_id", None)
    mode = "guarded_ppo" if guarded else "ppo"
    with output.open("x", encoding="utf-8") as file:
        for scene in selected:
            for seed in _DEV_SEEDS:
                policy = ComparisonEpisodePolicy(
                    model, scene, guarded=guarded, checkpoint_sha256=checkpoint_sha256
                )
                result = _run_map_episode(
                    comparison_scene(scene) if candidate else dict(scene),
                    seed,
                    horizon=cfg.horizon,
                    dt=cfg.dt,
                    record_forces=cfg.record_forces,
                    snqi_weights=None,
                    snqi_baseline=None,
                    algo=mode,
                    algo_config=guard_config,
                    scenario_path=campaign_scenario_path(),
                    observation_mode="socnav_state",
                    policy_builder=policy.build,
                    pair_reset_hook=_pair_signature,
                )
                file.write(json.dumps({"episode": result, "braking": policy.stats()}) + "\n")
                file.flush()


def main(argv: Sequence[str] | None = None) -> None:
    """Evaluate one completed training or the v4 A baseline on the fixed development block."""
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--candidate", type=Path)
    source.add_argument("--v4-a", type=Path)
    parser.add_argument("--arm", choices=("main", "wave_2"), required=True)
    parser.add_argument("--guarded", action="store_true")
    parser.add_argument("--scene", help="Limit to one scene for a CPU preflight")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    if args.v4_a is not None:
        if _checkpoint_hash(args.v4_a) != _V4_A_SHA:
            raise ValueError("baseline checkpoint does not match the registered v4 A digest")
        model = CampaignPPOPlanner(args.v4_a)
        checksum = _V4_A_SHA
    else:
        model, checksum = _load_candidate(args.candidate)
    evaluate_development(
        model,
        args.output,
        arm=args.arm,
        guarded=args.guarded,
        scenario_name=args.scene,
        checkpoint_sha256=checksum,
    )


if __name__ == "__main__":
    main()
