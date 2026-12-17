"""Fit an experimental interaction residual on 0.2.0 development rollouts.

Run from the repository root with --output FILE and optionally --history.
The campaign supplies the world, never the evaluation seeds or observation memory.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import yaml

from robot_sf.benchmark.map_runner.map_runner_env import build_env_config
from robot_sf.benchmark.map_runner.map_runner_identity import _scenario_with_episode_seed_defaults
from robot_sf.benchmark.seed_bands import DEV_SEEDS
from robot_sf.gym_env.environment_factory import make_robot_env
from robot_sf.planner.interaction_residual import DT, MotionHistory, interaction_vectors
from robot_sf.planner.obstacle_features import (
    PREDICTIVE_EGO_FEATURE_DIM,
    PREDICTIVE_EGO_FEATURE_SCHEMA,
    PREDICTIVE_EGO_MOTION_PRODUCER_RUNTIME,
    predictive_feature_schema_metadata,
)
from robot_sf.planner.predictive_model import PredictiveModelConfig
from robot_sf.training.predictive_supervision import observation_episode_ids
from robot_sf.training.scenario_loader import load_scenarios
from scripts.training.collect_predictive_hardcase_data import (
    Frame,
    _extract_frame,
    _frames_to_samples,
    _goal_policy,
)

CAMPAIGN = Path(
    "configs/benchmarks/paper_experiment_matrix_v2_h600_s30_benchmark_data_v0_2_0_main.yaml"
)
HELD_OUT = frozenset(
    {
        "doorway",
        "frontal_approach",
        "group_crossing",
        "intersection_no_gesture",
        "intersection_proceed",
        "intersection_wait",
        "oblique_crossing",
        "overtaking",
    }
)
MAX_AGENTS = 24


def training_world() -> tuple[Path, list[dict]]:
    """Apply the campaign's robot and simulation settings to the training families."""
    campaign = yaml.safe_load(CAMPAIGN.read_text(encoding="utf-8"))
    matrix = Path(campaign["scenario_matrix"])
    scenarios = load_scenarios(matrix)
    families = {s["metadata"]["archetype"] for s in scenarios}
    if not HELD_OUT.issubset(families) or not all(families):
        raise ValueError("Unexpected 0.2.0 family split")
    train = []
    for scenario in scenarios:
        if scenario["metadata"]["archetype"] in HELD_OUT:
            continue
        row = dict(scenario)
        for key in ("simulation_config", "robot_config"):
            row[key] = {
                **row.get(key, {}),
                # Keep the predictor world's common plant limit even for slow scenarios.
                **campaign["scenario_defaults"].get(key, {}),
                **campaign["scenario_overrides"][key],
            }
        train.append(row)
    return matrix, train


def samples(frames: list[Frame], horizon: int, history: bool):
    """Build per-actor examples, using identities only for supervised targets."""
    state, target, mask, valid = _frames_to_samples(
        frames,
        max_agents=MAX_AGENTS,
        horizon_steps=horizon,
        ego_conditioning=True,
    )
    if horizon == 20:
        # Keep the final twelve short windows in the 0.8 s fit, even when
        # requesting the additional leads through 2 s.
        state, short, mask, short_valid = _frames_to_samples(
            frames, max_agents=MAX_AGENTS, horizon_steps=8, ego_conditioning=True
        )
        extra = len(state) - len(target)
        target = np.pad(target, ((0, extra), (0, 0), (0, 0), (0, 0)))
        valid = np.pad(valid, ((0, extra), (0, 0), (0, 0)))
        target[:, :, :8] = short
        valid[:, :, :8] = short_valid
    if history:
        motion = MotionHistory()
        acceleration = np.zeros_like(state[..., :2])
        for k, frame in enumerate(frames[: len(state)]):
            acceleration[k, : frame.ped_count] = motion.update(
                frame.ped_positions_world, frame.ped_velocities_ego, frame.robot_heading
            )
        state = np.concatenate((state, acceleration), axis=-1)
    vectors = interaction_vectors(torch.from_numpy(state), torch.from_numpy(mask)).numpy()
    times = DT * np.arange(1, horizon + 1)
    cv = state[:, :, None, :2] + times[:, None] * state[:, :, None, 2:4]
    active = mask > 0
    return vectors[active], (target - cv)[active], valid[active].astype(bool)


def _episode(job):
    """Collect a complete episode and exclude emergency contact projections."""
    matrix, scenario, seed, horizon, history = job
    seeded = _scenario_with_episode_seed_defaults(scenario, seed=seed)
    config = build_env_config(seeded, scenario_path=matrix)
    config.observation_visibility.memory_for_lost_pedestrians = False
    if config.sim_config.time_per_step_in_secs != DT:
        raise ValueError("Training requires 0.1 s observations")
    env = make_robot_env(config=config, seed=seed, debug=False)
    try:
        obs, _ = env.reset(seed=seed)
        frames = []
        for _ in range(240):
            ids = observation_episode_ids(env, episode_id="rollout")
            frames.append(_extract_frame(obs, MAX_AGENTS, ped_ids=ids))
            obs, _, terminated, truncated, _ = env.step(_goal_policy(obs, max_speed=1.2))
            if terminated or truncated:
                break
        simulator = env.simulator
        if simulator is None:
            raise RuntimeError("Training requires a live simulator for the contact audit")
        if simulator.pysf_sim.contact_projection_fallback_count:
            return None
        return samples(frames, horizon, history)
    finally:
        env.close()


def fit_coefficients(x: np.ndarray, residual: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Minimize smoothed Euclidean displacement by iteratively reweighted least squares.

    Each lead has its own coefficients shared by both axes. The smoothing distance
    is 0.1 mm. A small ridge stabilizes fits with absent interaction channels.
    """
    width = x.shape[-1]
    result = []
    for step, active in enumerate(valid.T):
        if not active.any():
            raise ValueError(f"No valid training targets at step {step + 1}")
        design = x[active].reshape(-1, width)
        target = residual[active, step].ravel()
        coef = np.zeros(width)
        for _ in range(25):
            error = (design @ coef - target).reshape(-1, 2)
            weight = 1 / np.sqrt((error**2).sum(1) + 1e-8)
            weighted = design.T * np.repeat(weight, 2)
            coef = np.linalg.solve(weighted @ design + 1e-5 * np.eye(width), weighted @ target)
        result.append(coef)
    return np.stack(result)


def train(
    output: Path, *, history: bool, horizon: int, workers: int, seeds: tuple[int, ...]
) -> None:
    """Collect and fit on development seeds, then save weights and split provenance."""
    if not seeds or not set(seeds).issubset(DEV_SEEDS):
        raise ValueError("Use development seeds only")
    if output.exists():
        raise FileExistsError(output)
    matrix, scenarios = training_world()
    jobs = [(matrix, s, seed, horizon, history) for s in scenarios for seed in seeds]
    excluded = []
    batches = []
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        for job, result in zip(jobs, pool.map(_episode, jobs), strict=True):
            if result is None:
                excluded.append([job[1]["name"], job[2]])
            else:
                batches.append(result)
    if not batches:
        raise ValueError("No usable episodes")
    x, y, valid = (np.concatenate(column) for column in zip(*batches, strict=True))
    coefficients = fit_coefficients(x, y, valid)
    config = PredictiveModelConfig(
        input_dim=PREDICTIVE_EGO_FEATURE_DIM,
        feature_schema_name=PREDICTIVE_EGO_FEATURE_SCHEMA,
        max_agents=MAX_AGENTS,
        horizon_steps=horizon,
    )
    metadata = {
        "seeds": list(seeds),
        "history": history,
        "held_out": sorted(HELD_OUT),
        "campaign_sha256": hashlib.sha256(CAMPAIGN.read_bytes()).hexdigest(),
        "matrix_sha256": hashlib.sha256(matrix.read_bytes()).hexdigest(),
        "excluded_episodes": excluded,
        "episodes": len(batches),
        "valid_targets": valid.sum(0).tolist(),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as stream:
        torch.save(
            {
                "interaction_residual_version": 1,
                "state_dict": {"coefficients": torch.from_numpy(coefficients)},
                "config": asdict(config),
                "extra": metadata,
                "feature_schema": predictive_feature_schema_metadata(
                    model_family=PREDICTIVE_EGO_FEATURE_SCHEMA,
                    ego_motion_channel_producer=PREDICTIVE_EGO_MOTION_PRODUCER_RUNTIME,
                ),
            },
            stream,
        )
    print(json.dumps(metadata, sort_keys=True))


def main() -> None:
    """Train one CPU checkpoint from the fixed family split."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--history", action="store_true")
    parser.add_argument("--horizon", type=int, choices=[8, 20], default=8)
    parser.add_argument("--workers", type=int, choices=range(1, 7), default=1)
    parser.add_argument(
        "--seeds-per-scenario", type=int, choices=range(1, len(DEV_SEEDS) + 1), default=12
    )
    args = parser.parse_args()
    train(
        args.output,
        history=args.history,
        horizon=args.horizon,
        workers=args.workers,
        seeds=DEV_SEEDS[: args.seeds_per_scenario],
    )


if __name__ == "__main__":
    main()
