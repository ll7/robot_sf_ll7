"""Paired development approaches for the release planner input checks."""

from __future__ import annotations

import hashlib
import json
import math
import sys
import time

import numpy as np
from loguru import logger

from tests.planner import test_release_planner_inputs as checks


def approach(key, start, doorway, base):
    """Run a short terminal approach and return motion and decision time."""
    _, env = base
    scene = checks._scenario("classic_doorway_medium", start)
    if hasattr(env.config.grid_config, "intersected_wall_cells"):
        checks.apply_map_runner_socnav_observation_version(
            env.config, scene, algo=checks.PLANNERS[key]["algo"]
        )
    distance = np.random.default_rng(start).uniform(0.32, 0.42)
    passage, obs, _, _ = checks._passage(env, 1.22, 0, 0, 0, speed=0, people=False)
    robot = checks.DifferentialDriveRobot(env.simulator.robots[0].config)
    yaw = math.radians(40) if doorway else 0.0
    axes = checks._axes(yaw)
    origin = np.array([18.0, 18.0])
    robot.reset_state((tuple(origin), yaw))
    passage.simulator.robots = [robot]
    if doorway:
        middle = origin + distance / 2 * axes[0]
        passage.map_def.obstacles[:] = [
            (tuple(middle + sign * 0.9 * axes[1]), tuple(middle + sign * 9 * axes[1]))
            for sign in (-1, 1)
        ]
        obs["pedestrians_positions"] = np.array([middle + [-0.5, 1.2] @ axes])
        obs["pedestrians_velocities"] = np.zeros((1, 2))
        obs["pedestrians_count"] = np.ones(1, dtype=int)
    goal = origin + distance * axes[0]
    obs.update(goal_current=goal, goal_next_valid=np.zeros(1), goal_next=np.zeros(2))
    passage.simulator.robot_poses = [robot.pose]
    fn = checks._policy(*checks._resolve(key, scene, start), scene, passage, start)
    trace = []
    elapsed = 0
    for _ in range(20):
        pos, h = robot.pose
        v, w = robot.current_speed
        obs = dict(
            obs,
            robot_position=np.asarray(pos),
            robot_heading=np.array([h]),
            robot_speed=np.array([v, w]),
            robot_velocity_xy=v * checks._axes(h)[0],
            robot_angular_velocity=np.array([w]),
        )
        passage.simulator.robot_poses = [robot.pose]
        checks.RobotEnv._update_occupancy_grid(passage, obs, obs["pedestrians_positions"])
        begin = time.perf_counter_ns()
        cmd = fn(obs)
        elapsed += time.perf_counter_ns() - begin
        action = checks.loop._policy_command_to_env_action(
            env=passage, config=env.config, command=cmd
        )
        robot.apply_action(robot.parse_action(action), checks.DT)
        trace.append([*cmd, *robot.pos, robot.pose[1], *robot.current_speed])
        if math.dist(goal, robot.pos) <= 0.20:
            break
    return trace, math.dist(goal, robot.pos), elapsed


def main():
    """Emit aggregates and a digest over all commands and drive states in order."""
    logger.remove()
    fixture = checks.base.__wrapped__()
    base = next(fixture)
    try:
        for key in sys.argv[1:] or checks.PLANNERS:
            for doorway in (False, True):
                rows = [approach(key, start, doorway, base) for start in range(1001, 1031)]
                steps = sum(len(trace) for trace, _, _ in rows)
                print(
                    json.dumps(
                        {
                            "planner": key,
                            "doorway": doorway,
                            "runs": len(rows),
                            "steps": steps,
                            "arrived": sum(d <= 0.20 for _, d, _ in rows),
                            "mean_gap_m": np.mean([d for _, d, _ in rows]),
                            "ms": sum(ns for _, _, ns in rows) / steps / 1e6,
                            "motion": hashlib.sha256(
                                b"".join(
                                    np.asarray(trace, dtype="<f8").tobytes() for trace, _, _ in rows
                                )
                            ).hexdigest(),
                        }
                    ),
                    flush=True,
                )
    finally:
        fixture.close()


if __name__ == "__main__":
    main()
