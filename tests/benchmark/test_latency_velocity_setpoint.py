"""One-step latency delays the map runner's velocity setpoint, not an acceleration.

The sensitivity profile applies the previous step's command. The map runner
commands a velocity setpoint; the environment queues that setpoint and converts it
to an acceleration from the speed at the step that applies it, as the PPO
``velocity_delta`` path already does. Converting at request time and delaying the
acceleration instead applies it to a different speed and makes the robot oscillate.
"""

from __future__ import annotations

import itertools
from types import SimpleNamespace

import numpy as np
import pytest

from robot_sf.benchmark.map_runner_policies.map_runner_actions import (
    policy_command_to_env_action,
)
from robot_sf.gym_env.environment_factory import make_robot_env
from robot_sf.gym_env.unified_config import RobotSimulationConfig
from robot_sf.robot.differential_drive import DifferentialDriveRobot, DifferentialDriveSettings

SETPOINT = (0.3, 0.5)


def _env(latency: int):
    config = RobotSimulationConfig()
    config.sim_config.action_latency_steps = latency
    env = make_robot_env(config=config, seed=1001, debug=False)
    env.reset(seed=1001)
    return env, config


def _drive(env, config, steps: int) -> list[tuple[float, float]]:
    speeds = []
    for _ in range(steps):
        action = policy_command_to_env_action(env=env, config=config, command=SETPOINT)
        env.step(action)
        speeds.append(tuple(float(x) for x in env.simulator.robots[0].current_speed))
    return speeds


def test_delayed_setpoint_settles_without_oscillation():
    """Constant setpoint, latency 1: the turn rate rises once and stays at the setpoint."""
    env, config = _env(latency=1)
    try:
        env.latency_command_semantics = "velocity_setpoint"
        speeds = _drive(env, config, 20)
    finally:
        env.close()
    # Step 1 applies the zero primer; the setpoint arrives one step later.
    assert speeds[0] == pytest.approx((0.0, 0.0))
    linear = [s[0] for s in speeds]
    angular = [s[1] for s in speeds]
    assert all(b >= a - 1e-12 for a, b in itertools.pairwise(linear))
    assert all(b >= a - 1e-12 for a, b in itertools.pairwise(angular))
    assert max(angular) <= SETPOINT[1] + 1e-9
    np.testing.assert_allclose(speeds[-1], SETPOINT, atol=1e-9)


def test_delayed_setpoint_is_the_zero_latency_response_shifted_by_one_step():
    """Dead time on the command: the delayed response is a shifted copy."""
    env0, config0 = _env(latency=0)
    env1, config1 = _env(latency=1)
    try:
        env1.latency_command_semantics = "velocity_setpoint"
        nominal = _drive(env0, config0, 12)
        delayed = _drive(env1, config1, 13)
    finally:
        env0.close()
        env1.close()
    np.testing.assert_allclose(delayed[1:], nominal, atol=1e-9)


def test_converter_hands_the_setpoint_only_to_an_env_that_queues_it():
    """Zero latency keeps the acceleration conversion; the setpoint is passed only on opt-in."""
    env, config = _env(latency=1)
    try:
        accel = policy_command_to_env_action(env=env, config=config, command=SETPOINT)
        np.testing.assert_allclose(accel, np.asarray(SETPOINT) / 0.1)
        env.latency_command_semantics = "velocity_setpoint"
        setpoint = policy_command_to_env_action(env=env, config=config, command=SETPOINT)
        np.testing.assert_allclose(setpoint, SETPOINT)
    finally:
        env.close()


def test_map_runner_opts_in_only_with_latency():
    """The step loop sets the setpoint semantics for latency > 0 on differential drive."""
    from robot_sf.benchmark.map_runner.map_runner_episode import (
        _bind_latency_command_semantics,
    )

    for latency, expected in ((0, "acceleration"), (1, "velocity_setpoint")):
        env, config = _env(latency=latency)
        try:
            _bind_latency_command_semantics(env, config)
            assert getattr(env, "latency_command_semantics", "acceleration") == expected
        finally:
            env.close()


@pytest.mark.parametrize("latency", [0, 1])
def test_reverse_setpoint_reaches_goal_speed_on_actuation(latency):
    """The reviewed reverse setpoint takes one drive step, including after queuing."""
    config = RobotSimulationConfig(
        robot_config=DifferentialDriveSettings(
            limited_reverse=True, max_linear_accel=1.0, max_linear_decel=2.5
        )
    )
    config.sim_config.time_per_step_in_secs = 0.1
    config.sim_config.action_latency_steps = latency
    env = make_robot_env(config=config, seed=1001, debug=False)
    try:
        env.reset(seed=1001)
        if latency:
            env.latency_command_semantics = "velocity_setpoint"
        target = (-0.04, 0.0)
        robot = env.simulator.robots[0]
        if latency:
            env.step(policy_command_to_env_action(env=env, config=config, command=target))
        robot.state.velocity = (0.15, 0.0)
        command = (0.0, 0.0) if latency else target
        env.step(policy_command_to_env_action(env=env, config=config, command=command))
        assert robot.current_speed == pytest.approx(target, abs=1e-12, rel=0)
    finally:
        env.close()


@pytest.mark.parametrize("dt", [0.05, 0.1, 0.2])
@pytest.mark.parametrize(
    ("limited_reverse", "accel", "brake"),
    [(True, 1.0, 2.5), (True, 2.5, 1.0), (True, 1.0, 1.0), (False, 1.0, 2.5)],
)
def test_reachable_velocity_setpoint_matches_drive_step(dt, limited_reverse, accel, brake):
    """Every velocity reached by a native drive request round-trips via a setpoint."""
    settings = DifferentialDriveSettings(
        limited_reverse=limited_reverse,
        max_linear_accel=accel,
        max_linear_decel=brake,
        max_linear_speed=1.67,
        max_angular_accel=3.2,
        max_angular_speed=1.0,
    )
    robot = DifferentialDriveRobot(settings)
    config = SimpleNamespace(
        robot_config=settings, sim_config=SimpleNamespace(time_per_step_in_secs=dt)
    )
    env = SimpleNamespace(simulator=SimpleNamespace(robots=[robot]))
    linear_speeds = [0.0, 0.025, 0.15, 1.62, 1.67]
    if limited_reverse:
        linear_speeds.extend([-0.5, -0.45, -0.15, -0.025])

    for speed, yaw_rate, linear_request, yaw_request in itertools.product(
        linear_speeds,
        [-1.0, -0.2, 0.0, 0.2, 1.0],
        [-3.0, -2.0, -1.35, -0.5, 0.0, 0.5, 1.35, 2.0, 3.0],
        [-3.2, -0.5, 0.0, 0.5, 3.2],
    ):
        robot.state.velocity = (speed, yaw_rate)
        robot.apply_action((linear_request, yaw_request), dt)
        target = robot.current_speed
        robot.state.velocity = (speed, yaw_rate)
        action = policy_command_to_env_action(env=env, config=config, command=target)
        robot.apply_action(robot.parse_action(action), dt)
        assert robot.current_speed == pytest.approx(target, abs=1e-12, rel=0), (
            speed,
            yaw_rate,
            linear_request,
            yaw_request,
            action,
        )
