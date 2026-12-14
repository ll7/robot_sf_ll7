"""Run the frozen wall-distance and reachable-command PPO experiment."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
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
_UPDATE = _WORKERS * _ROLLOUT_STEPS
_BUDGET = 76 * _UPDATE
_CHECKPOINT_UPDATES = 15
_RECIPE_KEYS = {"walls", "reachable", "master"}
_CAMPAIGN_PREFIX = "paper_experiment_matrix_v2_h600_s30_benchmark_data_v0_2_0_"


@dataclass(frozen=True)
class ComparisonRecipe:
    """The two experiment factors, the paired training master and an optional longer budget."""

    walls: bool
    reachable: bool
    master: int
    transitions: int | None = None

    @property
    def budget(self) -> int:
        """Return the planned transitions; recipes without a budget keep the frozen short run."""
        return _BUDGET if self.transitions is None else self.transitions

    def record(self) -> dict[str, Any]:
        """Return the recipe as stored in receipts and checkpoints.

        Returns:
            The recipe fields; a recipe without a budget keeps the original three-field form.
        """
        data = asdict(self)
        if self.transitions is None:
            data.pop("transitions")
        return data


def recipe_budget(recipe: Mapping[str, Any]) -> int:
    """Return the planned transitions of a stored recipe record.

    Returns:
        The recorded budget, or the frozen short budget when the record has none.
    """
    return int(recipe.get("transitions", _BUDGET))


def load_comparison_recipe(path: Path) -> ComparisonRecipe:
    """Read a run recipe, validating both selectors, the master seed and an optional budget.

    Returns:
        The values that vary across runs of the frozen comparison.
    """
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not _RECIPE_KEYS <= set(data) <= _RECIPE_KEYS | {
        "transitions"
    }:
        raise ValueError(
            "a comparison recipe requires walls, reachable and master and may set transitions"
        )
    if not isinstance(data["walls"], bool) or not isinstance(data["reachable"], bool):
        raise ValueError("walls and reachable must be booleans")
    transitions = data.get("transitions")
    if transitions is not None and (
        isinstance(transitions, bool)
        or not isinstance(transitions, int)
        or transitions <= 0
        or transitions % _UPDATE
    ):
        raise ValueError(
            f"transitions must be a positive multiple of one complete update ({_UPDATE})"
        )
    return ComparisonRecipe(
        data["walls"],
        data["reachable"],
        require_training_layout_seed(data["master"]),
        transitions,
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

    def __init__(
        self,
        inventory: ComparisonInventory,
        *,
        journal: WorkerLayoutJournal,
        seed: int,
        cover_first: bool = True,
    ):
        """Use a disjoint initial shard, unless a resumed run already covered every scene."""
        super().__init__(inventory.scenes, weights=inventory.weights, seed=seed)
        initial = initial_worker_scenes(
            inventory, master=journal.master, worker=journal.worker, stride=journal.stride
        )
        self._initial = iter(initial if cover_first else ())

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
    cover_first: bool = True,
) -> ScenarioSwitchingEnv:
    """Give each process a deterministic scenario sampler and journal stream.

    A resumed attempt draws its scenario order from a stream keyed by the attempt, so it does
    not replay the order the run already used.

    Returns:
        The existing scenario-switching environment for one rollout worker.
    """
    index = (journal.worker,) if journal.attempt == 0 else (journal.worker, journal.attempt)
    seed = int(training_child_seed(recipe.master, "scenario", *index).generate_state(1)[0])
    return ScenarioSwitchingEnv(
        scenario_sampler=ComparisonSampler(
            inventory, journal=journal, seed=seed, cover_first=cover_first
        ),
        scenario_path=campaign_scenario_path(),
        config_builder=dict,
        env_factory=partial(
            _make_episode, recipe=recipe, journal=journal, delta_bounds=delta_bounds
        ),
        seed=seed,
    )


class ComparisonProgress(BaseCallback):
    """Persist actual scene transitions and fixed checkpoints after completed updates."""

    def __init__(
        self,
        output: Path,
        *,
        interval: int = _CHECKPOINT_UPDATES * _UPDATE,
        coverage: Mapping[str, Any] | None = None,
        start: int = 0,
    ):
        """Start or continue a scene-keyed coverage count for this run."""
        super().__init__()
        self.output = output
        self.interval = interval
        self.start = start
        coverage = coverage or {"transitions": {}, "end_reasons": {}}
        self.transitions: Counter[str] = Counter(coverage["transitions"])
        self.end_reasons: dict[str, Counter[str]] = defaultdict(Counter)
        for name, reasons in coverage["end_reasons"].items():
            self.end_reasons[name].update(reasons)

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
        steps = self.num_timesteps
        if steps and steps != self.start and steps % self.interval == 0:
            # Publish the checkpoint before its coverage; resume needs both.
            partial = self.output / f"step_{steps}.partial.zip"
            self.model.save(partial)
            partial.replace(self.output / f"step_{steps}.zip")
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


def latest_checkpoint(output: Path) -> int:
    """Return the newest step whose checkpoint and coverage were both published.

    Returns:
        The transition count of the newest resumable checkpoint.
    """
    steps = [
        int(match.group(1))
        for path in output.glob("step_*.zip")
        if (match := re.fullmatch(r"step_(\d+)\.zip", path.name))
        and (output / f"coverage_{match.group(1)}.json").is_file()
    ]
    if not steps:
        raise FileNotFoundError(
            "no resumable checkpoint; rerun the recipe from scratch in a fresh directory"
        )
    return max(steps)


def _comparable(receipt: Mapping[str, Any]) -> dict[str, Any]:
    """Drop the fields a resumed attempt may change.

    Returns:
        The receipt fields that must match the original run.
    """
    return {key: value for key, value in receipt.items() if key != "device"}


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


def _prepare_output(
    output: Path,
    recipe: ComparisonRecipe,
    run_id: str,
    receipt: dict[str, Any],
    *,
    resume: bool,
) -> tuple[int, int, dict[str, Any] | None, int]:
    """Create a fresh run directory or verify a stopped run before it continues.

    Returns:
        The journal attempt, the resumed transition count, its coverage and the learner seed.
    """
    journal_path = output / "layouts.sqlite3"
    learner = int(receipt["learner_seed"])
    if not resume:
        output.mkdir(parents=True, exist_ok=False)
        attempt = prepare_layout_journal(
            journal_path, master=recipe.master, run_id=run_id, resume=False, stride=_WORKERS
        )
        _write_json(output / "resolved_run.json", receipt)
        return attempt, 0, None, learner
    if (output / "complete.json").exists():
        raise RuntimeError("the run is already complete")
    stored = json.loads((output / "resolved_run.json").read_text(encoding="utf-8"))
    if _comparable(stored) != _comparable(receipt):
        raise ValueError("resume requires the original recipe, budget and training contract")
    start = latest_checkpoint(output)
    coverage = json.loads((output / f"coverage_{start}.json").read_text(encoding="utf-8"))
    attempt = prepare_layout_journal(
        journal_path, master=recipe.master, run_id=run_id, resume=True, stride=_WORKERS
    )
    # The resumed learner draws from a new stream instead of replaying the first attempt's.
    learner = int(training_child_seed(recipe.master, "learner", attempt).generate_state(1)[0])
    _write_json(
        output / f"resume_{attempt}.json",
        {
            "attempt": attempt,
            "from_transitions": start,
            "device": receipt["device"],
            "learner_seed": learner,
        },
    )
    return attempt, start, coverage, learner


def _load_or_create_model(
    env: VecMonitor, output: Path, recipe: ComparisonRecipe, *, start: int, device: str
) -> ComparisonPPO:
    """Build fresh weights, or load the resumed checkpoint and check its contract.

    Returns:
        The model that continues or starts the run.
    """
    if not start:
        model = _new_model(env, device=device)
        model.comparison_recipe = recipe.record()
        model.comparison_observation_schema = OBSERVATION_VERSION
        model.campaign_action_schema = ACTION_SCHEMAS[recipe.reachable]
        return model
    model = ComparisonPPO.load(output / f"step_{start}.zip", env=env, device=device)
    if (
        model.num_timesteps != start
        or model.comparison_recipe != recipe.record()
        or model.comparison_observation_schema != OBSERVATION_VERSION
        or model.campaign_action_schema != ACTION_SCHEMAS[recipe.reachable]
    ):
        raise ValueError("the resume checkpoint has a different training contract")
    return model


def train_comparison(
    recipe_path: Path,
    output: Path,
    *,
    device: str,
    checkpoint_updates: int = _CHECKPOINT_UPDATES,
    resume: bool = False,
) -> None:
    """Run one training to its recipe budget and publish the one eligible checkpoint.

    With ``resume`` the run continues from its newest published checkpoint in ``output``.
    """
    if not hasattr(GridConfig, "pedestrian_observation_version"):
        raise RuntimeError("PPO comparison requires the benchmark pedestrian grid v2")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("no CUDA device is available for this comparison run")
    if checkpoint_updates < 1:
        raise ValueError("checkpoint interval must be at least one update")
    recipe = load_comparison_recipe(recipe_path)
    budget = recipe.budget
    inventory = comparison_inventory()
    delta_bounds = campaign_delta_bounds(inventory.scenes)
    output = output.resolve()
    journal_path = output / "layouts.sqlite3"
    learner = int(training_child_seed(recipe.master, "learner").generate_state(1)[0])
    receipt = {
        "recipe": recipe.record(),
        "recipe_sha256": hashlib.sha256(recipe_path.read_bytes()).hexdigest(),
        "observation_schema": OBSERVATION_VERSION,
        "action_schema": ACTION_SCHEMAS[recipe.reachable],
        "learner_seed": learner,
        "seed_streams": training_stream_notes(_WORKERS),
        "workers": _WORKERS,
        "planned_transitions": budget,
        "checkpoint_interval_transitions": checkpoint_updates * _UPDATE,
        "weighted_start_probabilities": inventory.weights,
        "initial_sampling": "shuffled full inventory partitioned across workers",
        "sb3_version": stable_baselines3.__version__,
        "torch_version": str(torch.__version__),
        "device": device,
    }
    attempt, start, coverage, learner = _prepare_output(
        output, recipe, recipe_path.stem, receipt, resume=resume
    )
    cover_first = coverage is None or set(coverage["transitions"]) != set(inventory.weights)
    env = VecMonitor(
        SubprocVecEnv(
            [
                partial(
                    _make_worker,
                    inventory,
                    recipe,
                    WorkerLayoutJournal(journal_path, recipe.master, worker, attempt, _WORKERS),
                    delta_bounds,
                    cover_first,
                )
                for worker in range(_WORKERS)
            ],
            start_method="spawn",
        )
    )
    try:
        set_random_seed(learner, using_cuda=device == "cuda")
        model = _load_or_create_model(env, output, recipe, start=start, device=device)
        # A resumed attempt logs to its own folder; the CSV writer would replace the history.
        metrics = output / ("metrics" if attempt == 0 else f"metrics_attempt_{attempt}")
        model.set_logger(configure(str(metrics), ["stdout", "csv", "tensorboard"]))
        progress = ComparisonProgress(
            output, interval=checkpoint_updates * _UPDATE, coverage=coverage, start=start
        )
        model.learn(
            total_timesteps=budget - start, callback=progress, reset_num_timesteps=not resume
        )
        if model.num_timesteps != budget or sum(progress.transitions.values()) != budget:
            raise RuntimeError("the PPO and environment transition counts must match the budget")
        if set(progress.transitions) != set(inventory.weights):
            raise RuntimeError("the run did not visit every training scenario")
        final = output / "final.zip"
        model.save(final)
        with final.open("rb") as stream:
            checksum = hashlib.file_digest(stream, "sha256").hexdigest()
        resumed = {"resume_attempts": attempt} if attempt else {}
        _write_json(
            output / "complete.json",
            {
                **receipt,
                **resumed,
                "transitions": model.num_timesteps,
                "checkpoint_sha256": checksum,
            },
        )
    finally:
        env.close()


def main(argv: Sequence[str] | None = None) -> None:
    """Load one array task's recipe and write a fresh, durable run directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipe", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument(
        "--checkpoint-updates",
        type=int,
        default=_CHECKPOINT_UPDATES,
        help="Save a resumable checkpoint after this many complete updates",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Continue the run in --output from its newest checkpoint",
    )
    args = parser.parse_args(argv)
    train_comparison(
        args.recipe,
        args.output,
        device=args.device,
        checkpoint_updates=args.checkpoint_updates,
        resume=args.resume,
    )


if __name__ == "__main__":
    main()
