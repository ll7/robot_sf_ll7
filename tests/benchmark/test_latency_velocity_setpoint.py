"""One-step latency delays the map runner's velocity setpoint, not an acceleration.

The sensitivity profile applies the previous step's command. The map runner
commands a velocity setpoint; the environment queues that setpoint and converts it
to an acceleration from the speed at the step that applies it, as the PPO
``velocity_delta`` path already does. Converting at request time and delaying the
acceleration instead applies it to a different speed and makes the robot oscillate.
"""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from robot_sf.benchmark.map_runner_policies.map_runner_actions import (
    policy_command_to_env_action,
)
from robot_sf.gym_env.environment_factory import make_robot_env
from robot_sf.gym_env.unified_config import RobotSimulationConfig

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
