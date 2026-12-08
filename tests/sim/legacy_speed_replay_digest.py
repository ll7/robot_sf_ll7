"""Frozen 0.0.8 state digest for the pedestrian speed model (#10526).

The digest covers the release matrix path that the map runner uses: scenario
load, seed defaults, environment build, reset and zero-action steps. It hashes
every pedestrian state row, the speed caps and the robot pose at every step.
"""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path

import numpy as np

from robot_sf.benchmark.map_runner.map_runner_env import build_env_config
from robot_sf.benchmark.map_runner.map_runner_identity import (
    _scenario_with_episode_seed_defaults,
)
from robot_sf.gym_env.environment_factory import make_robot_env
from robot_sf.training.scenario_loader import load_scenarios

RELEASE_0_0_8 = Path("configs/scenarios/classic_interactions_francis2023_release_0_0_8_v1.yaml")
# Scripted speeds, waiting roles, a moved join actor, route and crowd spawns.
DIGEST_SCENARIOS = (
    "classic_realworld_double_bottleneck_high",
    "classic_station_platform_medium",
    "classic_cross_trap_high",
    "francis2023_pedestrian_obstruction",
    "francis2023_pedestrian_overtaking",
    "francis2023_join_group",
)
DIGEST_SEEDS = (1001, 1002)
DIGEST_STEPS = 40


def legacy_release_trajectories(steps: int = DIGEST_STEPS) -> dict[str, np.ndarray]:
    """Return per-case arrays of pedestrian states, speed caps and robot poses per step.

    Returns:
        One ``(steps + 1, columns)`` float64 array per ``scenario--seed`` case.
    """
    scenarios = {row["name"]: row for row in load_scenarios(RELEASE_0_0_8)}
    cases: dict[str, np.ndarray] = {}
    for name in DIGEST_SCENARIOS:
        for seed in DIGEST_SEEDS:
            scenario = _scenario_with_episode_seed_defaults(dict(scenarios[name]), seed=seed)
            config = build_env_config(scenario, scenario_path=RELEASE_0_0_8)
            env = make_robot_env(config=config, seed=seed, debug=False)
            rows = []
            try:
                env.reset(seed=seed)
                action = np.zeros(env.action_space.shape, dtype=env.action_space.dtype)
                for _ in range(steps + 1):
                    peds = env.simulator.pysf_sim.peds
                    pose = env.simulator.robots[0].pose
                    rows.append(
                        np.concatenate(
                            (
                                np.asarray(peds.state, dtype="<f8").ravel(),
                                np.asarray(peds.max_speeds, dtype="<f8"),
                                np.asarray([pose[0][0], pose[0][1], pose[1]], dtype="<f8"),
                            )
                        )
                    )
                    env.step(action)
            finally:
                env.close()
            cases[f"{name}--{seed}"] = np.asarray(rows, dtype="<f8")
    return cases


def legacy_release_state_digest() -> str:
    """Return the byte digest of the frozen 0.0.8 release path on this machine.

    Returns:
        Hex SHA-256 over all recorded steps of all digest cases.
    """
    hasher = sha256()
    for array in legacy_release_trajectories().values():
        for row in array:
            hasher.update(row.tobytes())
    return hasher.hexdigest()


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        np.savez_compressed(sys.argv[1], **legacy_release_trajectories())
    else:
        print(legacy_release_state_digest())
