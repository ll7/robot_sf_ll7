"""Both states of backward driving act at run time for the ten release planners.

The settings are the ones listed in docs/benchmark_planner_family_coverage.md,
"Backward driving on and off". Each run starts at rest with the goal behind.
"""

from __future__ import annotations

import numpy as np
import pytest

from tests.planner import test_release_planner_inputs as inputs

CAP = 0.5
BEHIND = np.array([-1.0, 0.0])


def _slowest_speed(key: str, *, backward: bool) -> float:
    """Drive 20 steps in an empty room and return the lowest realised speed."""
    scene = inputs._scenario("classic_doorway_medium", 1001)
    algo, config = inputs._resolve(key, scene, 1001)
    config = dict(config)
    if key == "orca":
        config["orca_velocity_conversion"] = "reverse_capable" if backward else "forward_only"
    elif key in (inputs.HYBRID, inputs.CONTINUOUS):
        config["v4_reverse_candidates_enabled"] = backward
    else:
        scene["robot_config"]["limited_reverse"] = backward
    env, _ = inputs._environment(scene, {}, 1001)
    try:
        passage, obs, _, _ = inputs._passage(env, 8.0, 0, 0, 0, speed=0, people=False)
        robot = inputs.DifferentialDriveRobot(env.simulator.robots[0].config)
        start = np.array([18.0, 18.0])
        robot.reset_state((tuple(start), 0.0))
        passage.simulator.robots = [robot]
        if key == "socnav_sampling":
            # Forward samples win ties, so a wall 0.15 m ahead must block them.
            x = float(start[0]) + inputs.R + 0.15
            passage.map_def.obstacles.append(((x, 14.0), (x, 22.0)))
        # Beyond 1.2 m the CEM forces its forward escape command.
        distance = 0.8 if key == "predictive_cem" else 3.0
        obs.update(
            goal_current=start + distance * BEHIND,
            goal_next_valid=np.zeros(1),
            goal_next=np.zeros(2),
        )
        fn = inputs._policy(algo, config, scene, passage, 1001)
        speeds = []
        with inputs.plant_reverse_binding(robot.config):
            for _ in range(20):
                obs = inputs._observe(passage, robot, obs)
                action = inputs.loop._policy_command_to_env_action(
                    env=passage, config=env.config, command=fn(obs)
                )
                robot.apply_action(robot.parse_action(action), inputs.DT)
                speeds.append(robot.current_speed[0])
        return min(speeds)
    finally:
        env.close()


@pytest.mark.parametrize("key", inputs.PLANNERS)
def test_backward_driving_can_be_switched(key):
    """On gives backward motion within the plant's cap, off gives none."""
    assert _slowest_speed(key, backward=False) >= -1e-9
    slowest = _slowest_speed(key, backward=True)
    if key in ("goal", "sacadrl"):
        assert slowest >= -1e-9  # These two have no backward command.
    else:
        assert -CAP - 1e-9 <= slowest < -0.01
