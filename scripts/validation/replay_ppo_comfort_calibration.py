"""Replay the fixed Goal-controller development sample for PPO comfort calibration."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
from loguru import logger

from robot_sf.benchmark.map_runner.map_runner import _goal_policy
from robot_sf.benchmark.map_runner.map_runner_env import build_env_config
from robot_sf.benchmark.metrics import robot_force_reductions
from robot_sf.gym_env.environment_factory import make_robot_env
from robot_sf.gym_env.reward import route_completion_v3_reward
from robot_sf.training.ppo_campaign_world import (
    CampaignVelocityDelta,
    campaign_delta_bounds,
    campaign_scenario_path,
    load_campaign_world,
)
from robot_sf.training.scenario_loader import select_scenario

_CAMPAIGN = Path(
    "configs/benchmarks/paper_experiment_matrix_v2_h600_s30_benchmark_data_v0_2_0_main.yaml"
)
_SCENARIOS = (
    "classic_cross_trap_medium",
    "classic_head_on_corridor_medium",
    "francis2023_following_human",
)
_DEVELOPMENT_SEEDS = (1001, 1002, 1003)


def main() -> None:
    """Print per-episode impulse, comfort costs, and motion digests as JSON lines."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("expected_head", help="Full Git SHA of the checkout running the replay")
    parser.add_argument("reward", choices=("route_completion_v3", "route_completion_v4"))
    args = parser.parse_args()
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    if head != args.expected_head:
        parser.error(f"expected checkout {args.expected_head}, found {head}")

    logger.remove()
    _, world = load_campaign_world(_CAMPAIGN)
    for scenario in _SCENARIOS:
        scene = select_scenario(world, scenario)
        for seed in _DEVELOPMENT_SEEDS:
            config = build_env_config(dict(scene), scenario_path=campaign_scenario_path())
            env = CampaignVelocityDelta(
                make_robot_env(config=config, reward_name=args.reward, seed=seed),
                campaign_delta_bounds([scene]),
            )
            forces = []
            costs_v3 = []
            costs_v4 = []
            motion = hashlib.sha256()
            try:
                env.reset(seed=seed)
                sim = env.unwrapped.simulator
                robot = sim.robots[0]
                terminated = truncated = False
                while not (terminated or truncated):
                    pos, yaw = sim.robot_poses[0]
                    target = _goal_policy(
                        {
                            "robot_position": pos,
                            "robot_heading": [yaw],
                            "goal_current": sim.goal_pos[0],
                        },
                        max_speed=robot.config.max_linear_speed,
                    )
                    delta = np.asarray(target) - np.asarray(robot.current_speed)
                    _, reward, terminated, truncated, info = env.step(delta.astype(np.float32))
                    assert np.isfinite(reward)
                    meta = info["meta"]
                    forces.append(sim.last_robot_ped_forces.copy())
                    motion.update(np.asarray(sim.robot_pos).tobytes())
                    motion.update(np.asarray(sim.ped_pos).tobytes())
                    if args.reward == "route_completion_v4":
                        assert meta["robot_force_impulse_invalid_steps"] == 0
                        costs_v4.append(meta["reward_terms"]["comfort"])
                    original = dict(meta)
                    route_completion_v3_reward(original)
                    costs_v3.append(original["reward_terms"]["comfort"])
            finally:
                env.close()

            force_trace = np.full((len(forces), max(map(len, forces)), 2), np.nan)
            present = np.zeros(force_trace.shape[:2], dtype=bool)
            for step, sample in enumerate(forces):
                force_trace[step, : len(sample)] = sample
                present[step, : len(sample)] = True
            impulse = robot_force_reductions(
                force_trace, dt=config.sim_config.time_per_step_in_secs, presence=present
            )["robot_force_impulse_total"]
            result = {
                "head": head,
                "scenario": scenario,
                "seed": seed,
                "steps": len(forces),
                "impulse": impulse,
                "v3": sum(costs_v3),
                "v4": sum(costs_v4) if costs_v4 else None,
                "motion_sha256": motion.hexdigest(),
            }
            print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
