"""Run the frozen wall-distance and reachable-command PPO experiment."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import stable_baselines3
import torch
import yaml
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import configure
from stable_baselines3.common.utils import set_random_seed
from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor

from robot_sf.common.artifact_paths import get_repository_root
from robot_sf.feature_extractors.grid_socnav_extractor import GridSocNavWallExtractor
from robot_sf.gym_env.env_util import global_reset_seed
from robot_sf.gym_env.environment_factory import make_robot_env
from robot_sf.nav.occupancy_grid import GridConfig
from robot_sf.training.layout_seed_journal import (
    WorkerLayoutJournal,
    prepare_layout_journal,
    require_training_layout_seed,
    training_child_seed,
    training_stream_notes,
)
from robot_sf.training.ppo_campaign_world import (
    campaign_delta_bounds,
    campaign_scenario_path,
    load_campaign_world,
)
from robot_sf.training.ppo_comparison_env import (
    ACTION_SCHEMAS,
    OBSERVATION_VERSION,
    PPOComparisonEnv,
    build_comparison_world,
)
from robot_sf.training.scenario_sampling import ScenarioSampler, ScenarioSwitchingEnv
from robot_sf.training.seed_receipts import EpisodeSeedReceiptEnv

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from robot_sf.benchmark.camera_ready._config_types import CampaignConfig

_WORKERS = 16
_ROLLOUT_STEPS = 2048
_BUDGET = 76 * _WORKERS * _ROLLOUT_STEPS
_CHECKPOINT_INTERVAL = 15 * _WORKERS * _ROLLOUT_STEPS
_CAMPAIGN_PREFIX = "paper_experiment_matrix_v2_h600_s30_benchmark_data_v0_2_0_"


@dataclass(frozen=True)
class ComparisonRecipe:
    """The two experiment factors and the paired training master for one run."""

    walls: bool
    reachable: bool
    master: int


def load_comparison_recipe(path: Path) -> ComparisonRecipe:
    """Read a run recipe, validating both selectors and the master seed.

    Returns:
        The three values that vary across the frozen run matrix.
    """
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or set(data) != {"walls", "reachable", "master"}:
        raise ValueError("a comparison recipe requires walls, reachable and master")
    if not isinstance(data["walls"], bool) or not isinstance(data["reachable"], bool):
        raise ValueError("walls and reachable must be booleans")
    return ComparisonRecipe(
        data["walls"], data["reachable"], require_training_layout_seed(data["master"])
    )


def load_comparison_campaign(arm: str) -> tuple[CampaignConfig, list[Mapping[str, Any]]]:
    """Read a campaign's world and omit its evaluation seed policy.

    Returns:
        The campaign config and its fully resolved scenes.
    """
    return load_campaign_world(
        get_repository_root() / "configs" / "benchmarks" / f"{_CAMPAIGN_PREFIX}{arm}.yaml"
    )


@dataclass(frozen=True)
class ComparisonInventory:
    """The two training inventories and their start probabilities."""

    scenes: tuple[Mapping[str, Any], ...]
    main: tuple[str, ...]
    wave_2: tuple[str, ...]
    weights: dict[str, float]


def _family_weights(scenes: Sequence[Mapping[str, Any]], *, wave_2: bool) -> dict[str, float]:
    """Give families equal start mass within a campaign and scale tight main layouts.

    Returns:
        Per-scenario start probabilities summing to one half.
    """
    families: dict[str, dict[str, float]] = defaultdict(dict)
    for scene in scenes:
        meta = scene["metadata"]
        family = (
            meta.get("encounter", {}).get("family", "scripted_routes")
            if wave_2
            else meta["archetype"]
        )
        name = scene["name"]
        families[family][name] = 2.0 if not wave_2 and name.endswith("_scaled_v1") else 1.0
    return {
        name: 0.5 * weight / (len(families) * sum(members.values()))
        for members in families.values()
        for name, weight in members.items()
    }


def comparison_inventory() -> ComparisonInventory:
    """Resolve all main and Wave-2 scenes, with the norm set excluded from sampling.

    Returns:
        Training worlds and weights, with each source matrix identified.
    """
    _, main = load_comparison_campaign("main")
    _, wave = load_comparison_campaign("wave_2")
    main_names, wave_names = (tuple(scene["name"] for scene in arm) for arm in (main, wave))
    if len(set(main_names + wave_names)) != 125 or (len(main_names), len(wave_names)) != (57, 68):
        raise ValueError("comparison inventory requires disjoint 57 and 68 scene sets")
    worlds = (*main, *wave)
    for scene in worlds:
        sim, view = scene["simulation_config"], scene["observation_visibility"]
        if sim["ped_radius"] != 0.28 or (
            view["enabled"],
            view["max_range_m"],
            view["static_occlusion"],
            view["dynamic_occlusion"],
        ) != (True, 10.0, True, True):
            raise ValueError(
                f"comparison world has a different perception contract: {scene['name']}"
            )
    weights = {**_family_weights(main, wave_2=False), **_family_weights(wave, wave_2=True)}
    return ComparisonInventory(worlds, main_names, wave_names, weights)


def _make_episode(
    *,
    recipe: ComparisonRecipe,
    journal: WorkerLayoutJournal,
    delta_bounds: tuple[float, float],
    config: Mapping[str, Any],
    scenario_name: str,
    **_switcher_kwargs: Any,
) -> PPOComparisonEnv:
    """Reserve one layout seed before preparing its scenario and configuring the vehicle.

    Returns:
        A wrapped environment ready to reset with its reserved seed.
    """
    draw = journal.reserve(scenario_name)
    with global_reset_seed(draw.seed):
        world = build_comparison_world(config, draw.seed)
        raw = make_robot_env(config=world, reward_func=_base_reward, scenario_name=scenario_name)
    env = EpisodeSeedReceiptEnv(raw, journal, scenario_name, draw)
    return PPOComparisonEnv(
        env,
        scenario=scenario_name,
        walls=recipe.walls,
        reachable=recipe.reachable,
        delta_bounds=delta_bounds,
    )


def _base_reward(_meta: dict[str, Any]) -> float:
    """Let the comparison wrapper own the full learning reward.

    Returns:
        The neutral base reward.
    """
    return 0.0


def initial_worker_scenes(
    inventory: ComparisonInventory, *, master: int, worker: int, stride: int
) -> tuple[Mapping[str, Any], ...]:
    """Assign a disjoint shard of a shuffled first pass through every training scene.

    Returns:
        The scenes this worker must start before weighted sampling begins.
    """
    rng = np.random.default_rng(training_child_seed(master, "scenario"))
    order = rng.permutation(len(inventory.scenes))[worker::stride]
    return tuple(inventory.scenes[index] for index in order)


class ComparisonSampler(ScenarioSampler):
    """Start every scenario once before sampling by family weight."""

    def __init__(self, inventory: ComparisonInventory, *, journal: WorkerLayoutJournal, seed: int):
        """Use a disjoint initial shard and the regular weighted sampler thereafter."""
        super().__init__(inventory.scenes, weights=inventory.weights, seed=seed)
        self._initial = iter(
            initial_worker_scenes(
                inventory, master=journal.master, worker=journal.worker, stride=journal.stride
            )
        )

    def sample(self) -> tuple[Mapping[str, Any], str]:
        """Return the next cover-first scene or use weighted random sampling.

        Returns:
            The scenario definition and its stable key.
        """
        scene = next(self._initial, None)
        return (scene, scene["name"]) if scene is not None else super().sample()


def _make_worker(
    inventory: ComparisonInventory,
    recipe: ComparisonRecipe,
    journal: WorkerLayoutJournal,
    delta_bounds: tuple[float, float],
) -> ScenarioSwitchingEnv:
    """Give each process a deterministic scenario sampler and journal stream.

    Returns:
        The existing scenario-switching environment for one rollout worker.
    """
    seed = int(training_child_seed(recipe.master, "scenario", journal.worker).generate_state(1)[0])
    return ScenarioSwitchingEnv(
        scenario_sampler=ComparisonSampler(inventory, journal=journal, seed=seed),
        scenario_path=campaign_scenario_path(),
        config_builder=dict,
        env_factory=partial(
            _make_episode, recipe=recipe, journal=journal, delta_bounds=delta_bounds
        ),
        seed=seed,
    )


class ComparisonProgress(BaseCallback):
    """Persist actual scene transitions and fixed checkpoints after completed updates."""

    def __init__(self, output: Path):
        """Start a scene-keyed coverage count for this run."""
        super().__init__()
        self.output = output
        self.transitions: Counter[str] = Counter()
        self.end_reasons: dict[str, Counter[str]] = defaultdict(Counter)

    def _on_step(self) -> bool:
        """Count each sampled environment's real transition and ending flags.

        Returns:
            True so measurement never stops training.
        """
        for info, done in zip(self.locals["infos"], self.locals["dones"], strict=True):
            name = info["scenario"]
            self.transitions[name] += 1
            if done:
                self.end_reasons[name]["episodes"] += 1
                for key in ("is_success", "wall_contact", "pedestrian_contact", "timeout"):
                    self.end_reasons[name][key] += int(info[key])
        return True

    def _on_rollout_start(self) -> None:
        """Save the policy updated by the preceding rollout at fixed intervals."""
        if self.num_timesteps and self.num_timesteps % _CHECKPOINT_INTERVAL == 0:
            self.model.save(self.output / f"step_{self.num_timesteps}.zip")
            self._write_coverage()

    def _on_training_end(self) -> None:
        """Write coverage after the final update as well."""
        self._write_coverage()

    def _write_coverage(self) -> None:
        """Record transitions and outcomes together under the actual step count."""
        _write_json(
            self.output / f"coverage_{self.num_timesteps}.json",
            {"transitions": self.transitions, "end_reasons": self.end_reasons},
        )


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    """Publish complete JSON files atomically."""
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


class ComparisonPPO(PPO):
    """PPO checkpoint with an explicit observation and command interpretation."""

    comparison_recipe: dict[str, Any]
    comparison_observation_schema: str
    campaign_action_schema: str


def _new_model(env: VecMonitor, *, device: str) -> ComparisonPPO:
    """Construct the same actor and value network for all eight runs.

    Returns:
        A fresh PPO model with explicit experiment hyperparameters.
    """
    return ComparisonPPO(
        "MultiInputPolicy",
        env,
        device=device,
        n_steps=_ROLLOUT_STEPS,
        batch_size=256,
        n_epochs=4,
        learning_rate=0.0001,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.1,
        ent_coef=0.01,
        target_kl=0.02,
        policy_kwargs={
            "net_arch": [256, 256],
            "features_extractor_class": GridSocNavWallExtractor,
            "features_extractor_kwargs": {"dropout_rate": 0.0, "include_ego_goal_vector": False},
        },
    )


def train_comparison(recipe_path: Path, output: Path, *, device: str) -> None:
    """Run one fresh 76-update training and publish the one eligible checkpoint."""
    if not hasattr(GridConfig, "pedestrian_observation_version"):
        raise RuntimeError("PPO comparison requires the benchmark pedestrian grid v2")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("no CUDA device is available for this comparison run")
    recipe = load_comparison_recipe(recipe_path)
    inventory = comparison_inventory()
    delta_bounds = campaign_delta_bounds(inventory.scenes)
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    journal_path = output / "layouts.sqlite3"
    attempt = prepare_layout_journal(
        journal_path, master=recipe.master, run_id=recipe_path.stem, resume=False, stride=_WORKERS
    )
    learner = int(training_child_seed(recipe.master, "learner").generate_state(1)[0])
    receipt = {
        "recipe": asdict(recipe),
        "recipe_sha256": hashlib.sha256(recipe_path.read_bytes()).hexdigest(),
        "observation_schema": OBSERVATION_VERSION,
        "action_schema": ACTION_SCHEMAS[recipe.reachable],
        "learner_seed": learner,
        "seed_streams": training_stream_notes(_WORKERS),
        "workers": _WORKERS,
        "planned_transitions": _BUDGET,
        "weighted_start_probabilities": inventory.weights,
        "initial_sampling": "shuffled full inventory partitioned across workers",
        "sb3_version": stable_baselines3.__version__,
        "torch_version": str(torch.__version__),
        "device": device,
    }
    _write_json(output / "resolved_run.json", receipt)
    env = VecMonitor(
        SubprocVecEnv(
            [
                partial(
                    _make_worker,
                    inventory,
                    recipe,
                    WorkerLayoutJournal(journal_path, recipe.master, worker, attempt, _WORKERS),
                    delta_bounds,
                )
                for worker in range(_WORKERS)
            ],
            start_method="spawn",
        )
    )
    try:
        set_random_seed(learner, using_cuda=device == "cuda")
        model = _new_model(env, device=device)
        model.comparison_recipe = asdict(recipe)
        model.comparison_observation_schema = OBSERVATION_VERSION
        model.campaign_action_schema = ACTION_SCHEMAS[recipe.reachable]
        model.set_logger(configure(str(output / "metrics"), ["stdout", "csv", "tensorboard"]))
        progress = ComparisonProgress(output)
        model.learn(total_timesteps=_BUDGET, callback=progress)
        if model.num_timesteps != _BUDGET or sum(progress.transitions.values()) != _BUDGET:
            raise RuntimeError("the PPO and environment transition counts must match the budget")
        if set(progress.transitions) != set(inventory.weights):
            raise RuntimeError("the run did not visit every training scenario")
        final = output / "final.zip"
        model.save(final)
        with final.open("rb") as stream:
            checksum = hashlib.file_digest(stream, "sha256").hexdigest()
        _write_json(
            output / "complete.json",
            {**receipt, "transitions": model.num_timesteps, "checkpoint_sha256": checksum},
        )
    finally:
        env.close()


def main(argv: Sequence[str] | None = None) -> None:
    """Load one array task's recipe and write a fresh, durable run directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipe", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    args = parser.parse_args(argv)
    train_comparison(args.recipe, args.output, device=args.device)


if __name__ == "__main__":
    main()
