"""Starts beside a wall: every planner leaves them, the hybrids by their configured escape."""

from __future__ import annotations

import numpy as np
import pytest

from tests.planner import test_release_planner_inputs as inputs

base = inputs.base
HYBRIDS = [inputs.HYBRID, inputs.CONTINUOUS]


def _start(key, base, gap, *, width=2.5, heading=0.0):
    """Place a resting robot in an empty straight passage, ``gap`` metres from its right wall."""
    scene, env = base
    offset = -(width / 2 - inputs.R - gap)
    passage, obs, _, _ = inputs._passage(env, width, offset, 0.0, 0, speed=0.0, people=False)
    robot = inputs.DifferentialDriveRobot(env.simulator.robots[0].config)
    robot.reset_state((tuple(obs["robot_position"]), heading))
    passage.simulator.robots = [robot]
    fn = inputs._policy(*inputs._resolve(key, scene, 1001), scene, passage, 1001)
    return fn, passage, robot, obs


def _tick(fn, base, passage, robot, obs, *, held=False):
    """One control step with the drive model of the simulator."""
    (x, y), heading = robot.pose
    speed, turn = robot.current_speed
    obs = dict(
        obs,
        robot_position=np.array([x, y]),
        robot_heading=np.array([heading]),
        robot_speed=np.array([speed, turn]),
        robot_velocity_xy=speed * inputs._axes(heading)[0],
        robot_angular_velocity=np.array([turn]),
    )
    passage.simulator.robot_poses = [robot.pose]
    inputs.RobotEnv._update_occupancy_grid(passage, obs, obs["pedestrians_positions"])
    command = fn(obs)
    if not held:
        action = inputs.loop._policy_command_to_env_action(
            env=passage, config=base[1].config, command=command
        )
        robot.apply_action(robot.parse_action(action), inputs.DT)
    return command


@pytest.mark.parametrize("key", list(inputs.PLANNERS))
@pytest.mark.parametrize("gap", [0.11, 0.19])
def test_planner_leaves_a_start_beside_the_wall(base, key, gap):
    """Campaign starts keep 0.10 m to a wall. With a free way ahead every planner drives off."""
    if key == "sacadrl":
        pytest.importorskip("tensorflow", reason="this policy needs the sacadrl extra")
    fn, passage, robot, obs = _start(key, base, gap)
    x, wall = robot.pos[0], robot.pos[1] - inputs.R - gap
    gaps = []
    for _ in range(50):
        _tick(fn, base, passage, robot, obs)
        gaps.append(robot.pos[1] - inputs.R - wall)

    assert robot.pos[0] - x > 1.0, f"{robot.pos[0] - x:.2f} m driven in 5 s"
    if key in HYBRIDS:
        assert min(gaps) >= gap - 0.05  # static_clearance_escape_tolerance


def test_standard_hybrid_leaves_its_own_smaller_margin(base):
    """The standard hybrid shares the rule. Its margin is 0.05 m."""
    fn, passage, robot, obs = _start(inputs.HYBRID, base, 0.03)
    x = robot.pos[0]
    for _ in range(50):
        _tick(fn, base, passage, robot, obs)

    assert robot.pos[0] - x > 1.0, f"{robot.pos[0] - x:.2f} m driven in 5 s"


@pytest.mark.parametrize("key", HYBRIDS)
def test_escape_keeps_its_limits(base, key):
    """Inside the margin only slow commands that lose at most 0.05 m of clearance are permitted."""
    margin = {inputs.HYBRID: 0.05, inputs.CONTINUOUS: 0.20}[key]
    fn, passage, robot, obs = _start(key, base, margin * 0.6, heading=-1.4)
    speed, _ = _tick(fn, base, passage, robot, obs)
    assert speed == 0.0  # facing the wall, every forward command loses more than that

    fn, passage, robot, obs = _start(key, base, margin * 0.6)
    speeds = [_tick(fn, base, passage, robot, obs)[0] for _ in range(20)]
    assert 0.0 < min(speeds) and max(speeds) <= 0.3 + 1e-9  # static_clearance_escape_max_speed


@pytest.mark.parametrize("heading", [-0.05, -0.1, -0.3])
def test_escape_does_not_creep_towards_the_wall(base, heading):
    """The tolerance holds for the whole way out, not anew for every command."""
    fn, passage, robot, obs = _start(inputs.CONTINUOUS, base, 0.19, heading=heading)
    obs.update(
        goal_current=np.array([27.0, 18.0]), goal_next=np.zeros(2), goal_next_valid=np.zeros(1)
    )
    gaps = []
    for _ in range(100):
        _tick(fn, base, passage, robot, obs)
        gaps.append(robot.pos[1] - 18.0 + 1.25 - inputs.R)

    assert min(gaps) >= 0.19 - 0.05  # static_clearance_escape_tolerance
    assert max(gaps) > 0.20
