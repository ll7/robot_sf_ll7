#!/usr/bin/env python3
"""Collect hard-case trajectory supervision data for predictive planner training.

Two scene sources:

* ``--scenario-matrix``: the scenarios of one matrix file, driven by the collector's goal
  policy in its own episode loop; inputs and targets are the observed pedestrians.
* ``--scenes ppo_comparison_inventory``: the 57 main and 68 wave-2 scenes the PPO
  comparison trains on, with its perception contract (memory for lost pedestrians off).
  Each episode runs in the benchmark episode runner with one of two drivers, the goal
  policy or the benchmark ORCA planner, named per episode in the seed manifest. Inputs are
  the pedestrians the robot perceives; targets are the simulator positions of the same
  pedestrians (labels only), masked when the pedestrian has left the simulation.
"""

from __future__ import annotations

import argparse
import json
import warnings
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import yaml

from robot_sf.benchmark.map_runner.map_runner import _build_env_config
from robot_sf.benchmark.map_runner.map_runner_identity import _scenario_with_episode_seed_defaults
from robot_sf.gym_env.environment_factory import make_robot_env
from robot_sf.planner.obstacle_features import (
    PREDICTIVE_EGO_FEATURE_SCHEMA,
    PREDICTIVE_EGO_MOTION_PRODUCER_RUNTIME,
    PREDICTIVE_LEGACY_FEATURE_SCHEMA,
    PREDICTIVE_OBSTACLE_FEATURE_SCHEMA,
    LocalObstacleFeatureExtractor,
    append_obstacle_features,
    obstacle_lines_from_map,
    predictive_feature_schema_metadata,
)
from robot_sf.training.predictive_supervision import (
    PREDICTIVE_DATASET_SCHEMA,
    identity_match_indices,
    observation_episode_ids,
    simulator_episode_ids,
    supervision_metadata,
)
from robot_sf.training.scenario_loader import load_scenarios

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

INVENTORY_SCENES = "ppo_comparison_inventory"
DRIVERS = ("goal", "orca")
INPUT_SOURCE = "ppo_comparison_perception_without_memory"
TARGET_SOURCE = "simulator_truth_same_identity"


@dataclass
class Frame:
    """Single rollout frame for training sample extraction."""

    robot_pos: np.ndarray
    robot_heading: float
    robot_speed: np.ndarray
    goal_current: np.ndarray
    ped_positions_world: np.ndarray
    ped_velocities_ego: np.ndarray
    ped_count: int
    ped_ids: tuple[str, ...] = ()
    # Simulator truth for every pedestrian row (labels only). None keeps observed targets.
    truth_positions_world: np.ndarray | None = None
    truth_ids: tuple[str, ...] | None = None


def _effective_predictive_feature_schema(
    *,
    model_family: str | None,
    ego_conditioning: bool,
) -> dict[str, object]:
    """Resolve the predictive feature schema emitted by the hardcase collector."""
    normalized = str(model_family or "").strip() or PREDICTIVE_LEGACY_FEATURE_SCHEMA
    if normalized == PREDICTIVE_OBSTACLE_FEATURE_SCHEMA:
        effective_family = PREDICTIVE_OBSTACLE_FEATURE_SCHEMA
    elif normalized == PREDICTIVE_EGO_FEATURE_SCHEMA or bool(ego_conditioning):
        effective_family = PREDICTIVE_EGO_FEATURE_SCHEMA
    else:
        effective_family = PREDICTIVE_LEGACY_FEATURE_SCHEMA
    return predictive_feature_schema_metadata(
        model_family=effective_family,
        ego_conditioning=bool(ego_conditioning),
        ego_motion_channel_producer=PREDICTIVE_EGO_MOTION_PRODUCER_RUNTIME,
    )


def _extract_socnav_blocks(obs: dict) -> tuple[dict, dict, dict]:
    """Return robot/goal/pedestrian observation blocks for nested or flat payloads."""
    robot = obs.get("robot")
    goal = obs.get("goal")
    peds = obs.get("pedestrians")
    if isinstance(robot, dict) and isinstance(goal, dict) and isinstance(peds, dict):
        return robot, goal, peds
    robot = {
        "position": obs.get("robot_position", [0.0, 0.0]),
        "heading": obs.get("robot_heading", [0.0]),
        "speed": obs.get("robot_speed", [0.0, 0.0]),
    }
    goal = {"current": obs.get("goal_current", [0.0, 0.0])}
    peds = {
        "positions": obs.get("pedestrians_positions", []),
        "velocities": obs.get("pedestrians_velocities", []),
        "count": obs.get("pedestrians_count", [0]),
    }
    return robot, goal, peds


def _goal_policy(obs: dict, max_speed: float) -> np.ndarray:
    """Simple goal-seeking policy used during data collection rollouts."""
    robot, goal, _peds = _extract_socnav_blocks(obs)
    pos = np.asarray(robot.get("position", [0.0, 0.0]), dtype=np.float32)[:2]
    heading = float(np.asarray(robot.get("heading", [0.0]), dtype=np.float32).reshape(-1)[0])
    tgt = np.asarray(goal.get("current", [0.0, 0.0]), dtype=np.float32)[:2]

    vec = tgt - pos
    dist = float(np.linalg.norm(vec))
    if dist < 1e-6:
        return np.array([0.0, 0.0], dtype=np.float32)
    desired_heading = float(np.arctan2(vec[1], vec[0]))
    heading_error = float((desired_heading - heading + np.pi) % (2 * np.pi) - np.pi)
    omega = np.clip(heading_error, -1.0, 1.0)
    v = np.clip(dist, 0.0, max_speed * max(0.0, 1.0 - abs(heading_error) / np.pi))
    return np.array([v, omega], dtype=np.float32)


def _goal_env_action(env: Any, config: Any, obs: dict, *, max_speed: float) -> np.ndarray:
    """Drive the goal policy through the env's native action, as the benchmark runner does.

    The goal policy returns a unicycle velocity command; the differential drive of the 0.2.0
    world takes accelerations. Passed raw, the command is read as accelerations and the robot
    runs at its plant cap and weaves, unlike any planner the predictor serves.

    Returns:
        The action for ``env.step``.
    """
    from robot_sf.benchmark.map_runner_policies.map_runner_actions import (
        policy_command_to_env_action,
    )

    linear, angular = _goal_policy(obs, max_speed=max_speed)
    return np.asarray(
        policy_command_to_env_action(
            env=env, config=config, command=(float(linear), float(angular))
        ),
        dtype=np.float32,
    )


def _extract_frame(obs: dict, max_agents: int, *, ped_ids: tuple[str, ...] | None = None) -> Frame:
    """Convert observation payload to a compact frame container."""
    robot, goal, peds = _extract_socnav_blocks(obs)
    robot_pos = np.asarray(robot.get("position", [0.0, 0.0]), dtype=np.float32)[:2]
    robot_heading = float(np.asarray(robot.get("heading", [0.0]), dtype=np.float32).reshape(-1)[0])
    robot_speed = np.asarray(robot.get("speed", [0.0, 0.0]), dtype=np.float32).reshape(-1)[:2]
    goal_current = np.asarray(goal.get("current", [0.0, 0.0]), dtype=np.float32)[:2]

    ped_positions = np.asarray(peds.get("positions", []), dtype=np.float32)
    ped_velocities = np.asarray(peds.get("velocities", []), dtype=np.float32)
    ped_count_raw = np.asarray(peds.get("count", [0]), dtype=np.float32).reshape(-1)

    if ped_positions.ndim == 1:
        ped_positions = (
            ped_positions.reshape(-1, 2)
            if ped_positions.size % 2 == 0
            else np.zeros((0, 2), dtype=np.float32)
        )
    if ped_velocities.ndim == 1:
        ped_velocities = (
            ped_velocities.reshape(-1, 2)
            if ped_velocities.size % 2 == 0
            else np.zeros((0, 2), dtype=np.float32)
        )

    ped_count = int(ped_count_raw[0]) if ped_count_raw.size > 0 else 0
    if "count" not in peds and ped_count <= 0 and ped_positions.shape[0] > 0:
        # Some observation payloads omit/zero pedestrian count; infer from positions.
        ped_count = int(ped_positions.shape[0])
    ped_count = max(0, min(ped_count, ped_positions.shape[0], max_agents))
    ped_positions = ped_positions[:ped_count]
    if ped_velocities.shape[0] < ped_count:
        ped_velocities = np.pad(ped_velocities, ((0, ped_count - ped_velocities.shape[0]), (0, 0)))
    ped_velocities = ped_velocities[:ped_count]
    if ped_ids is None or len(ped_ids) < ped_count:
        raise ValueError("Predictive frame requires observation-aligned pedestrian identities")

    return Frame(
        robot_pos=robot_pos,
        robot_heading=robot_heading,
        robot_speed=robot_speed,
        goal_current=goal_current,
        ped_positions_world=ped_positions,
        ped_velocities_ego=ped_velocities,
        ped_count=ped_count,
        ped_ids=tuple(ped_ids[:ped_count]),
    )


def _world_to_ego(
    points_world: np.ndarray, robot_pos: np.ndarray, robot_heading: float
) -> np.ndarray:
    """Transform world-frame points into the robot frame."""
    if points_world.size == 0:
        return np.zeros((0, 2), dtype=np.float32)
    rel = points_world - robot_pos.reshape(1, 2)
    cos_h = float(np.cos(robot_heading))
    sin_h = float(np.sin(robot_heading))
    x_ego = cos_h * rel[:, 0] + sin_h * rel[:, 1]
    y_ego = -sin_h * rel[:, 0] + cos_h * rel[:, 1]
    return np.stack([x_ego, y_ego], axis=1).astype(np.float32)


def _frames_to_samples(  # noqa: C901
    frames: list[Frame],
    *,
    max_agents: int,
    horizon_steps: int,
    ego_conditioning: bool,
    model_family: str = PREDICTIVE_LEGACY_FEATURE_SCHEMA,
    obstacle_lines: list | tuple = (),
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Create supervised samples from temporal frame sequences."""
    schema_metadata = _effective_predictive_feature_schema(
        model_family=model_family,
        ego_conditioning=ego_conditioning,
    )
    state_dim = int(schema_metadata["input_dim"])
    base_dim = int(schema_metadata["base_feature_dim"])
    if len(frames) <= horizon_steps:
        return (
            np.zeros((0, max_agents, state_dim), dtype=np.float32),
            np.zeros((0, max_agents, horizon_steps, 2), dtype=np.float32),
            np.zeros((0, max_agents), dtype=np.float32),
            np.zeros((0, max_agents, horizon_steps), dtype=np.float32),
        )

    states: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    masks: list[np.ndarray] = []
    target_masks: list[np.ndarray] = []
    obstacle_feature_extractor = (
        LocalObstacleFeatureExtractor()
        if model_family == PREDICTIVE_OBSTACLE_FEATURE_SCHEMA
        else None
    )

    for t in range(0, len(frames) - horizon_steps):
        frame_t = frames[t]
        c = min(frame_t.ped_count, max_agents)
        if len(frame_t.ped_ids) != frame_t.ped_count:
            raise ValueError("Predictive source frame has missing pedestrian identities")
        state_base = np.zeros((max_agents, base_dim), dtype=np.float32)
        target = np.zeros((max_agents, horizon_steps, 2), dtype=np.float32)
        mask = np.zeros((max_agents,), dtype=np.float32)
        target_mask = np.zeros((max_agents, horizon_steps), dtype=np.float32)

        if c > 0:
            pos_rel = _world_to_ego(
                frame_t.ped_positions_world[:c],
                frame_t.robot_pos,
                frame_t.robot_heading,
            )
            state_base[:c, 0:2] = pos_rel
            # SOCNAV observations already rotate velocities by -robot_heading.
            # Positions remain world-frame; velocity features are already ego-frame.
            state_base[:c, 2:4] = frame_t.ped_velocities_ego[:c]
            if base_dim >= 9:
                goal_rel = _world_to_ego(
                    frame_t.goal_current.reshape(1, 2),
                    frame_t.robot_pos,
                    frame_t.robot_heading,
                )[0]
                goal_dist = float(np.linalg.norm(goal_rel))
                goal_dir = goal_rel / max(goal_dist, 1e-6)
                ego_features = np.array(
                    [
                        float(frame_t.robot_speed[0]) if frame_t.robot_speed.size > 0 else 0.0,
                        float(frame_t.robot_speed[1]) if frame_t.robot_speed.size > 1 else 0.0,
                        float(goal_dir[0]),
                        float(goal_dir[1]),
                        goal_dist,
                    ],
                    dtype=np.float32,
                )
                state_base[:c, 4:9] = ego_features
            mask[:c] = 1.0

            for k in range(1, horizon_steps + 1):
                frame_k = frames[t + k]
                future_ids, future_positions = _future_rows(frame_k, max_agents)
                if not future_ids:
                    continue
                matches = identity_match_indices(frame_t.ped_ids[:c], future_ids)
                if not matches:
                    continue
                for src_idx, tgt_idx in matches.items():
                    tgt_rel = _world_to_ego(
                        future_positions[tgt_idx : tgt_idx + 1],
                        frame_t.robot_pos,
                        frame_t.robot_heading,
                    )[0]
                    target[src_idx, k - 1, :] = tgt_rel
                    target_mask[src_idx, k - 1] = 1.0

        if model_family == PREDICTIVE_OBSTACLE_FEATURE_SCHEMA:
            state = _append_obstacle_feature_rows(
                state_base=state_base,
                frame=frame_t,
                count=c,
                extractor=obstacle_feature_extractor,
                obstacle_lines=obstacle_lines,
            )
        else:
            state = state_base
        states.append(state)
        targets.append(target)
        masks.append(mask)
        target_masks.append(target_mask)

    return np.stack(states), np.stack(targets), np.stack(masks), np.stack(target_masks)


def _future_rows(frame: Frame, max_agents: int) -> tuple[tuple[str, ...], np.ndarray]:
    """Return the identities and world positions a later frame offers as targets.

    With simulator truth recorded, every simulator pedestrian is a target candidate, so a
    pedestrian that is occluded or out of range later still has its true future position.
    Without it, only the observed rows are (the scenario-matrix path).

    Returns:
        Target identities and their world positions, row-aligned.
    """
    if frame.truth_ids is not None:
        positions = np.asarray(frame.truth_positions_world, dtype=np.float32).reshape(-1, 2)
        if len(frame.truth_ids) != positions.shape[0]:
            raise ValueError("Simulator truth identities and positions differ in length")
        return tuple(frame.truth_ids), positions
    count = min(frame.ped_count, max_agents)
    if count <= 0:
        return (), np.zeros((0, 2), dtype=np.float32)
    if len(frame.ped_ids) != frame.ped_count:
        raise ValueError("Predictive future frame has missing pedestrian identities")
    return tuple(frame.ped_ids[:count]), frame.ped_positions_world


def _append_obstacle_feature_rows(
    *,
    state_base: np.ndarray,
    frame: Frame,
    count: int,
    extractor: LocalObstacleFeatureExtractor,
    obstacle_lines: list | tuple = (),
) -> np.ndarray:
    """Append deterministic map-derived obstacle feature rows to predictive state."""
    obstacle_rows = np.zeros((state_base.shape[0], extractor.feature_dim), dtype=np.float32)
    if count > 0:
        obstacle_rows[:count] = extractor.extract_many(
            frame.ped_positions_world[:count],
            obstacle_lines,
        )
    return append_obstacle_features(
        state_base,
        obstacle_rows,
        schema_metadata=extractor.schema_metadata,
    )


def _load_seed_manifest(path: Path) -> dict[str, list[int]]:
    """Load scenario->seed map from YAML."""
    payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(payload, dict):
        raise TypeError(f"Seed manifest must be a mapping: {path}")
    out: dict[str, list[int]] = {}
    for key, value in payload.items():
        if isinstance(value, list):
            out[str(key)] = [int(v) for v in value]
    return out


def _load_episode_manifest(path: Path, *, default_driver: str) -> dict[str, list[tuple[int, str]]]:
    """Load scenario -> episodes; an entry is a seed or a mapping with its seed and driver.

    Returns:
        Per scenario, the (seed, driver) pairs in manifest order.
    """
    payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(payload, dict):
        raise TypeError(f"Seed manifest must be a mapping: {path}")
    out: dict[str, list[tuple[int, str]]] = {}
    for key, entries in payload.items():
        if not isinstance(entries, list):
            continue
        episodes = []
        for entry in entries:
            if isinstance(entry, dict):
                seed, driver = int(entry["seed"]), str(entry["driver"])
            else:
                seed, driver = int(entry), default_driver
            if driver not in DRIVERS:
                raise ValueError(f"Unknown driver {driver!r}; expected one of {DRIVERS}")
            episodes.append((seed, driver))
        out[str(key)] = episodes
    return out


def inventory_scenes() -> tuple[dict[str, Mapping[str, Any]], dict[str, str]]:
    """Resolve the PPO comparison's scenes; the inventory refuses another perception contract.

    Returns:
        Scenes by name in inventory order, and each scene's source (``main`` or ``wave_2``).
    """
    from robot_sf.training.ppo_comparison import comparison_inventory

    inventory = comparison_inventory()
    sources = {**dict.fromkeys(inventory.main, "main"), **dict.fromkeys(inventory.wave_2, "wave_2")}
    return {str(scene["name"]): scene for scene in inventory.scenes}, sources


@cache
def _campaign_planner(source: str, key: str) -> tuple[str, str | None]:
    from robot_sf.training.ppo_comparison import load_comparison_campaign

    cfg, _ = load_comparison_campaign(source)
    (planner,) = [entry for entry in cfg.planners if entry.key == key]
    path = None if planner.algo_config_path is None else str(planner.algo_config_path)
    return planner.algo, path


def driver_episode_kwargs(driver: str, *, source: str, max_speed: float) -> dict[str, Any]:
    """Return the planner arguments of one driver for the benchmark episode runner.

    ``orca`` is the ORCA entry of the scene's own campaign, resolved by the benchmark as in
    its runs (including the release preset for the 0.2.0 plant). ``goal`` is the
    benchmark's goal planner, the same steering rule as :func:`_goal_policy`, at the
    collector's speed.

    Returns:
        ``algo``, ``algo_config`` and ``algo_config_path`` for ``_run_map_episode``.
    """
    if driver == "goal":
        return {
            "algo": "goal",
            "algo_config": {"max_speed": float(max_speed)},
            "algo_config_path": None,
        }
    if driver != "orca":
        raise ValueError(f"Unknown driver {driver!r}; expected one of {DRIVERS}")
    algo, path = _campaign_planner(source, "orca")
    return {"algo": algo, "algo_config": None, "algo_config_path": path}


def _without_memory(scene: Mapping[str, Any]) -> dict[str, Any]:
    """Keep the scene's benchmark perception but report only pedestrians seen now.

    Returns:
        The scene with memory for lost pedestrians switched off.
    """
    return {
        **scene,
        "observation_visibility": {
            **scene["observation_visibility"],
            "memory_for_lost_pedestrians": False,
        },
    }


class _CapturingPolicy:
    """Record a frame from each observation the benchmark hands the driver, then drive."""

    def __init__(self, inner: Callable[[Any], Any], record: Callable[[Any, Any], None]) -> None:
        self._inner = inner
        self._record = record
        self.commands: list[float] = []
        self.positions: list[np.ndarray] = []
        self._env: Any = None

    def __call__(self, obs: Any) -> Any:
        if self._env is None:
            raise RuntimeError("The episode runner did not bind the environment")
        self._record(obs, self._env)
        self.positions.append(np.array(self._env.simulator.robot_pos[0], dtype=float, copy=True))
        command = self._inner(obs)
        self.commands.append(float(command[0]))
        return command

    def motion(self, frames: list[Frame]) -> np.ndarray:
        """Return pre-step x/y/heading, post-step x/y, commanded and measured speed."""
        dt = float(self._env.simulator.config.time_per_step_in_secs)
        if not np.isclose(dt, 0.1, rtol=0, atol=1e-9):
            raise ValueError(f"Unexpected collection time step {dt}")
        # The last executed step has no subsequent policy call.
        positions = np.asarray([*self.positions, self._env.simulator.robot_pos[0]])
        speed = np.linalg.norm(np.diff(positions, axis=0), axis=1) / dt
        heading = [frame.robot_heading for frame in frames]
        return np.column_stack((positions[:-1], heading, positions[1:], self.commands, speed))

    def _planner_bind_env(self, env: Any) -> None:
        self._env = env
        inner_bind = getattr(self._inner, "_planner_bind_env", None)
        if callable(inner_bind):
            inner_bind(env)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


def run_benchmark_episode(
    scene: Mapping[str, Any],
    *,
    seed: int,
    driver: str,
    source: str,
    max_agents: int,
    max_speed: float,
    episode_id: str,
) -> tuple[list[Frame], dict[str, Any]]:
    """Run one episode in the benchmark episode runner and record its frames.

    The world is the scene's campaign world (campaign horizon, wave-2 encounter, benchmark
    perception) with memory for lost pedestrians off. Each frame holds the perceived pedestrians, as the
    driver received them, and the simulator truth of every pedestrian.

    Returns:
        The frames, one per driver call, and the benchmark episode record.
    """
    from robot_sf.benchmark.map_runner.map_runner import (
        _build_policy,
        _run_map_episode,
    )
    from robot_sf.training.ppo_campaign_world import campaign_scenario_path

    frames: list[Frame] = []

    def record(obs: Any, env: Any) -> None:
        frame = _extract_frame(
            obs, max_agents, ped_ids=observation_episode_ids(env, episode_id=episode_id)
        )
        frame.truth_ids = simulator_episode_ids(env, episode_id=episode_id)
        frame.truth_positions_world = np.array(
            np.asarray(env.simulator.ped_pos, dtype=np.float32).reshape(-1, 2)
        )
        frames.append(frame)

    captured: _CapturingPolicy
    effective_speed: float

    def builder(algo: str, algo_config: dict[str, Any], **kwargs: Any) -> tuple[Any, Any]:
        nonlocal captured, effective_speed
        # The runner has already applied the reset plant's speed profile.
        effective_speed = float(
            algo_config["max_speed" if driver == "goal" else "max_linear_speed"]
        )
        policy, meta = _build_policy(algo, algo_config, **kwargs)
        captured = _CapturingPolicy(policy, record)
        return captured, meta

    result = _run_map_episode(
        _without_memory(scene),
        int(seed),
        horizon=None,
        dt=None,
        record_forces=False,
        snqi_weights=None,
        snqi_baseline=None,
        scenario_path=campaign_scenario_path(),
        observation_mode="socnav_state",
        policy_builder=builder,
        **driver_episode_kwargs(driver, source=source, max_speed=max_speed),
    )
    profile = result["algorithm_metadata"]["planner_speed_profile"]
    if profile["name"] != "plant_bound" or profile["plant_cap_m_s"] != effective_speed:
        raise ValueError(f"Driver speed disagrees with plant binding for {driver}")
    return frames, {
        **result,
        "robot_motion": captured.motion(frames),
        "plant_cap_m_s": profile["plant_cap_m_s"],
        "effective_speed_m_s": effective_speed,
    }


def _episode_env_config(scenario: dict, *, seed: int, scenario_path: Path):
    """Build the episode world as the map runner does, seed defaults included.

    Without the map runner's seed defaults, route crowds draw their start states from an
    unseeded generator, so the same seed would not reproduce the same training episode.

    Returns:
        The environment config for this scenario and seed.
    """
    seeded = _scenario_with_episode_seed_defaults(scenario, seed=int(seed))
    return _build_env_config(seeded, scenario_path=scenario_path)


def _obstacle_lines_for_env(env) -> list:
    """Return map-derived obstacle lines for an environment when available."""
    map_def = getattr(env, "map_def", None)
    if map_def is None:
        map_def = getattr(getattr(env, "simulator", None), "map_def", None)
    return obstacle_lines_from_map(map_def)


def _annotate_obstacle_feature_summary(
    summary: dict[str, object],
    *,
    model_family: str,
    obstacle_line_counts: list[int],
) -> None:
    """Add obstacle-source diagnostics for obstacle-feature hardcase datasets."""
    if str(model_family) != PREDICTIVE_OBSTACLE_FEATURE_SCHEMA:
        return
    max_obstacle_lines = max(obstacle_line_counts, default=0)
    summary["obstacle_feature_source"] = (
        "map_geometry" if max_obstacle_lines > 0 else "not_available"
    )
    summary["obstacle_line_count"] = int(max_obstacle_lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI args for hard-case data collection."""
    parser = argparse.ArgumentParser(description=__doc__)
    world = parser.add_mutually_exclusive_group(required=True)
    world.add_argument("--scenario-matrix", type=Path)
    world.add_argument(
        "--scenes",
        choices=(INVENTORY_SCENES,),
        help="Collect on the PPO comparison's scenes in the benchmark episode runner.",
    )
    parser.add_argument("--seed-manifest", type=Path, required=True)
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Episode cap for --scenario-matrix (default 220); --scenes uses the campaign horizon.",
    )
    parser.add_argument(
        "--driver",
        choices=DRIVERS,
        default="goal",
        help="Driver for manifest seeds that name none; --scenario-matrix supports goal only.",
    )
    parser.add_argument("--max-agents", type=int, default=24)
    parser.add_argument("--horizon-steps", type=int, default=8)
    parser.add_argument("--max-speed", type=float, default=1.2)
    parser.add_argument("--ego-conditioning", action="store_true")
    parser.add_argument(
        "--model-family",
        choices=(
            PREDICTIVE_LEGACY_FEATURE_SCHEMA,
            PREDICTIVE_EGO_FEATURE_SCHEMA,
            PREDICTIVE_OBSTACLE_FEATURE_SCHEMA,
        ),
        default=PREDICTIVE_LEGACY_FEATURE_SCHEMA,
        help="Predictive input schema/model family to collect.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "output/tmp/predictive_planner/datasets/predictive_rollouts_hardcase_identity_v2.npz"
        ),
    )
    return parser.parse_args(argv)


@dataclass
class _Collected:
    """Samples of all episodes of one run, plus the per-episode table of the --scenes path."""

    states: list[np.ndarray]
    targets: list[np.ndarray]
    masks: list[np.ndarray]
    target_masks: list[np.ndarray]
    obstacle_line_counts: list[int]
    episodes: list[dict[str, Any]] | None = None
    episode_of_sample: list[np.ndarray] | None = None
    robot_motion: list[np.ndarray] | None = None


def _samples(frames: list[Frame], args: argparse.Namespace, obstacle_lines: list) -> tuple:
    return _frames_to_samples(
        frames,
        max_agents=int(args.max_agents),
        horizon_steps=int(args.horizon_steps),
        ego_conditioning=bool(args.ego_conditioning),
        model_family=str(args.model_family),
        obstacle_lines=obstacle_lines,
    )


def _select_scenarios(
    scenarios: list[dict], seed_manifest: dict[str, list[int]]
) -> list[tuple[dict, int]]:
    """Pair each matrix scenario with its manifest seeds.

    Returns:
        (scenario, seed) pairs in matrix order.
    """
    selected: list[tuple[dict, int]] = []
    for scenario in scenarios:
        scenario_id = str(
            scenario.get("name") or scenario.get("scenario_id") or scenario.get("id") or "unknown"
        )
        if scenario_id == "unknown":
            warnings.warn(
                f"Scenario has no name/scenario_id/id and may be skipped by seed manifest: {scenario}",
                stacklevel=1,
            )
        for seed in seed_manifest.get(scenario_id, []):
            selected.append((scenario, int(seed)))

    if not selected:
        raise RuntimeError(
            "No hard-case scenarios selected. Check scenario matrix and seed manifest."
        )
    return selected


def _collect_scenario_matrix(args: argparse.Namespace) -> _Collected:
    """Drive the collector's goal policy on one scenario matrix (observed targets).

    Returns:
        The collected samples.
    """
    scenarios = load_scenarios(args.scenario_matrix)
    try:
        seed_manifest = _load_seed_manifest(args.seed_manifest)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "--scenario-matrix takes plain seeds; drivers per episode need --scenes"
        ) from exc
    if args.driver != "goal":
        raise ValueError("--scenario-matrix drives with the goal policy only; use --scenes")
    max_steps = 220 if args.max_steps is None else int(args.max_steps)
    selected = _select_scenarios(scenarios, seed_manifest)
    out = _Collected([], [], [], [], [])
    for episode_index, (scenario, seed) in enumerate(selected):
        config = _episode_env_config(scenario, seed=int(seed), scenario_path=args.scenario_matrix)
        # Supervised trajectories require fresh measurements.
        config.observation_visibility.memory_for_lost_pedestrians = False
        env = make_robot_env(config=config, seed=int(seed), debug=False)
        try:
            obstacle_lines = _obstacle_lines_for_env(env)
            out.obstacle_line_counts.append(len(obstacle_lines))
            obs, _ = env.reset(seed=int(seed))
            episode_frames: list[Frame] = []
            episode_id = f"hardcase-episode-{episode_index}"
            for _step in range(max_steps):
                episode_frames.append(
                    _extract_frame(
                        obs,
                        int(args.max_agents),
                        ped_ids=observation_episode_ids(env, episode_id=episode_id),
                    )
                )
                action = _goal_env_action(env, config, obs, max_speed=float(args.max_speed))
                obs, _reward, terminated, truncated, _info = env.step(action)
                if terminated or truncated:
                    break

            states, targets, masks, target_masks = _samples(episode_frames, args, obstacle_lines)
            if states.shape[0] > 0:
                out.states.append(states)
                out.targets.append(targets)
                out.masks.append(masks)
                out.target_masks.append(target_masks)
        finally:
            env.close()
    return out


def _collect_inventory(args: argparse.Namespace) -> _Collected:
    """Run every manifest episode on the PPO comparison's scenes in the benchmark runner.

    Returns:
        The collected samples with one table row per episode.
    """
    if args.max_steps is not None:
        raise ValueError(
            "--max-steps does not apply to --scenes: episodes run to the campaign horizon"
        )
    scenes, sources = inventory_scenes()
    manifest = _load_episode_manifest(args.seed_manifest, default_driver=str(args.driver))
    unknown = sorted(set(manifest) - set(scenes))
    if unknown:
        raise ValueError(f"Manifest names scenes outside the inventory: {unknown}")
    selected = [(name, seed, driver) for name in scenes for seed, driver in manifest.get(name, [])]
    if not selected:
        raise RuntimeError("No inventory scenes selected. Check the seed manifest.")
    out = _Collected([], [], [], [], [], episodes=[], episode_of_sample=[], robot_motion=[])
    for episode_index, (name, seed, driver) in enumerate(selected):
        frames, record = run_benchmark_episode(
            scenes[name],
            seed=seed,
            driver=driver,
            source=sources[name],
            max_agents=int(args.max_agents),
            max_speed=float(args.max_speed),
            episode_id=f"hardcase-episode-{episode_index}",
        )
        # Obstacle rows are not collected on this path (legacy schema only, see main()).
        states, targets, masks, target_masks = _samples(frames, args, [])
        out.robot_motion.append(record["robot_motion"])
        out.episodes.append(
            {
                "scenario": name,
                "source": sources[name],
                "seed": int(seed),
                "driver": driver,
                "algorithm": record.get("algorithm_metadata", {}).get("algorithm"),
                "status": record.get("status"),
                "steps": len(frames),
                "effective_speed_m_s": record["effective_speed_m_s"],
                "plant_cap_m_s": record["plant_cap_m_s"],
                "samples": int(states.shape[0]),
            }
        )
        if states.shape[0] > 0:
            out.states.append(states)
            out.targets.append(targets)
            out.masks.append(masks)
            out.target_masks.append(target_masks)
            out.episode_of_sample.append(np.full(states.shape[0], episode_index, dtype=np.int32))
    return out


def main(argv: list[str] | None = None) -> int:
    """Collect hard-case trajectories and persist ``.npz`` + metadata sidecar."""
    args = parse_args(argv)
    if args.scenes is not None:
        if str(args.model_family) == PREDICTIVE_OBSTACLE_FEATURE_SCHEMA:
            raise ValueError("--scenes collects no obstacle rows; use another model family")
        collected = _collect_inventory(args)
        metadata = {
            **supervision_metadata("hardcase"),
            "input_source": INPUT_SOURCE,
            "target_source": TARGET_SOURCE,
        }
    else:
        collected = _collect_scenario_matrix(args)
        metadata = supervision_metadata("hardcase")

    if not collected.states:
        raise RuntimeError("No hard-case samples were collected.")

    states_cat = np.concatenate(collected.states, axis=0)
    targets_cat = np.concatenate(collected.targets, axis=0)
    masks_cat = np.concatenate(collected.masks, axis=0)
    target_masks_cat = np.concatenate(collected.target_masks, axis=0)
    feature_schema = _effective_predictive_feature_schema(
        model_family=str(args.model_family),
        ego_conditioning=bool(args.ego_conditioning),
    )
    episode_arrays: dict[str, Any] = {}
    if collected.episodes is not None:
        episode_arrays = {
            "episode": np.concatenate(collected.episode_of_sample, axis=0),
            "robot_motion": np.concatenate(collected.robot_motion, axis=0),
            "episodes_json": json.dumps(collected.episodes, sort_keys=True),
        }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite predictive dataset artifact: {args.output}")
    np.savez_compressed(
        args.output,
        state=states_cat,
        target=targets_cat,
        mask=masks_cat,
        target_mask=target_masks_cat,
        supervision_metadata_json=json.dumps(metadata, sort_keys=True),
        feature_schema_json=json.dumps(feature_schema, sort_keys=True),
        **episode_arrays,
    )

    summary = {
        **metadata,
        "supervision_metadata": metadata,
        "scenario_matrix": None if args.scenario_matrix is None else str(args.scenario_matrix),
        "scenes": args.scenes,
        "seed_manifest": str(args.seed_manifest),
        "num_scenarios": (
            len(collected.episodes)
            if collected.episodes is not None
            else len(collected.obstacle_line_counts)
        ),
        "num_samples": int(states_cat.shape[0]),
        "active_agent_ratio": float(np.mean(masks_cat)),
        "active_target_ratio": float(np.mean(target_masks_cat)),
        "max_agents": int(states_cat.shape[1]),
        "state_dim": int(states_cat.shape[2]),
        "horizon_steps": int(targets_cat.shape[2]),
        "model_family": str(args.model_family),
        "feature_schema": feature_schema,
        "ego_conditioning": bool(args.ego_conditioning),
        "output": str(args.output),
    }
    if collected.episodes is not None:
        summary["episodes_by_driver"] = {
            driver: sum(1 for e in collected.episodes if e["driver"] == driver)
            for driver in DRIVERS
        }
    _annotate_obstacle_feature_summary(
        summary,
        model_family=str(args.model_family),
        obstacle_line_counts=collected.obstacle_line_counts,
    )
    summary_path = args.output.with_suffix(".json")
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    manifest_path = args.output.with_suffix(args.output.suffix + ".manifest.json")
    manifest_path.write_text(
        json.dumps(
            {
                "dataset_id": args.output.stem,
                "dataset_schema": PREDICTIVE_DATASET_SCHEMA,
                "model_family": str(args.model_family),
                "feature_schema": feature_schema,
                "supervision_metadata": metadata,
                "state_dim": int(states_cat.shape[2]),
                "max_agents": int(args.max_agents),
                "horizon_steps": int(args.horizon_steps),
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
