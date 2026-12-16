"""Passage, side commitment and waiting at a stationary robot in the live simulator."""

from dataclasses import replace

import numpy as np
import pytest

from robot_sf.gym_env.unified_config import RobotSimulationConfig
from robot_sf.nav.obstacle import Obstacle
from robot_sf.ped_npc.ped_robot_force import PedRobotForce
from robot_sf.sim.sim_config import SimulationSettings
from robot_sf.sim.simulator import init_simulators
from tests.sim.test_pedestrian_desired_speed import _minimal_map
from tests.sim.test_pedestrian_robot_velocity import WALL


def _corridor(
    *, lower=2.0, upper=2.0, crowd=0, delay=0.0, dt=0.1, radii=(0.28, 0.35), response=True
):
    """Place a walker 3 m upstream, with a waypoint 5 m beyond the robot."""
    walls = [
        Obstacle([(1, y), (15, y), (15, y + depth), (1, y + depth)])
        for y, depth in [(5 - lower, -0.2), (5 + upper, 0.2)]
    ]
    n = 2 if crowd else 1
    settings = SimulationSettings(
        obstacle_force_law=WALL,
        population_size=n,
        pedestrian_seed=1001,
        time_per_step_in_secs=dt,
        pedestrian_robot_reaction_delay_s=delay,
    )
    settings.ped_radius = radii[0]
    settings.prf_config.is_active = response
    config = RobotSimulationConfig(sim_config=settings)
    config.robot_config.radius = radii[1]
    sim = init_simulators(config, replace(_minimal_map(), obstacles=walls), random_start_pos=False)[
        0
    ]
    robot = sim.robots[0]
    robot.state.pose = ((8.0, 5.0), 0.0)
    peds = sim.pysf_sim.peds
    peds.state[0, :6] = (11.0, 5.0, -1.3, 0.0, 3.0, 5.0)
    peds.assign_speed_model(np.full(n, 1.3), np.full(n, 1.69))
    if crowd:
        y = 5 + crowd * 0.95
        peds.state[1, :6] = (8.0, y, 0.0, 0.0, 8.0, y)
        peds.contact_held_indices.add(1)
    return sim, robot, peds


def _response(sim):
    """Read the actual robot component separately from wall and crowd forces."""
    return next(f for f in sim.pysf_sim.forces if isinstance(f, PedRobotForce))()[0]


@pytest.mark.parametrize(
    ("kwargs", "side"),
    [
        ({}, 0),
        ({"radii": (0.32, 0.45), "dt": 0.05}, 0),
        ({"upper": 0.75}, -1),
        ({"lower": 0.75}, 1),
        ({"crowd": 1}, -1),
        ({"crowd": -1}, 1),
        ({"upper": 0.75, "lower": 1.16}, -1),
    ],
)
def test_walk_past_and_return_to_original_waypoint(kwargs, side):
    """A steering impulse alone does not count as a passage."""
    sim, robot, peds = _corridor(**kwargs)
    lateral = _response(sim)[1]
    offsets = []
    for _ in range(round(10 / peds.d_t)):
        sim.step_once([(0.0, 0.0)])
        x, y = peds.pos()[0]
        np.testing.assert_array_equal(peds.goal()[0], [3.0, 5.0])
        assert np.hypot(x - 8, y - 5) > robot.config.radius + peds.agent_radius
        if x >= 8.0:
            offsets.append(y - 5)
        if x < 4.0:
            break
    assert x < 4.0
    assert abs(lateral) > 0
    if side:
        assert side * lateral > 0
    assert np.min(np.sign(lateral) * np.asarray(offsets)) >= -1e-10
    assert abs(y - 5) < 0.3


def test_blocked_walker_waits_instead_of_steering_into_wall_or_crowd():
    """On one side the wall blocks the path, on the other a held walker does."""
    sim, _, peds = _corridor(upper=0.75, crowd=-1)
    assert _response(sim)[1] == 0.0
    peds.state[1, 0] = 13.0
    assert _response(sim)[1] < 0.0


def test_side_latches_through_small_changes_and_releases_on_restart():
    """The shorter detour can change while a walker is committed to passing."""
    sim, robot, peds = _corridor()
    peds.state[0, 1] += 0.02
    assert _response(sim)[1] > 0
    peds.state[0, 1] -= 0.04
    assert _response(sim)[1] > 0
    robot.state.velocity = (0.05, 0.0)
    peds.state[0, 1] = 5.0
    assert _response(sim)[1] == pytest.approx(0.0)
    robot.state.velocity = (0.0499, 0.0)
    peds.state[0, 1] = 4.98
    assert _response(sim)[1] < 0


def test_delayed_response_steers_only_for_the_perceived_stop():
    """Braking reads the present, while steering sees the earlier speed and position."""
    sim, robot, _ = _corridor(delay=0.5)
    history = sim.perceived_robots[0]
    robot.state.velocity = (0.05, 0.0)
    history.record()
    robot.state.velocity = (0.0, 0.0)
    for _ in range(5):
        history.record()
        assert _response(sim)[1] == pytest.approx(0.0)
    robot.state.pose = ((15.0, 5.0), 0.0)
    robot.state.velocity = (0.4, 0.0)
    history.record()
    assert abs(_response(sim)[1]) > 0
    for _ in range(5):
        history.record()
    np.testing.assert_array_equal(_response(sim), [0, 0])


def test_held_or_stationary_walker_does_not_acquire_a_detour():
    sim, _, peds = _corridor()
    peds.contact_held_indices.add(0)
    assert _response(sim)[1] == 0
    peds.contact_held_indices.clear()
    peds.state[0, 2:4] = 0.0
    peds.assign_speed_model(np.zeros(1), np.zeros(1))
    np.testing.assert_array_equal(_response(sim), [0, 0])


def test_disabled_response_keeps_the_straight_collision_course():
    sim, _, peds = _corridor(response=False)
    for _ in range(20):
        sim.step_once([(0.0, 0.0)])
    np.testing.assert_allclose(peds.pos()[0], [8.4, 5.0], atol=1e-12)


def test_combined_response_obeys_heading_weight_and_cap():
    """On a close approach, the capped response still includes a lateral component."""
    sim, _, peds = _corridor()
    peds.state[0, 0] = 9.1
    response = _response(sim)
    assert abs(response[1]) > 0
    assert np.linalg.norm(response) == pytest.approx(2.9)
    peds.state[0, 2:4] = (1.3, 0.0)
    np.testing.assert_array_equal(_response(sim), [0, 0])


def test_reset_releases_the_previous_passing_side():
    sim, robot, peds = _corridor()
    peds.state[0, 1] = 5.02
    assert _response(sim)[1] > 0
    sim.reset_state()
    robot.state.pose = ((8.0, 5.0), 0.0)
    peds.state[0, :6] = (11.0, 4.98, -1.3, 0.0, 3.0, 5.0)
    assert _response(sim)[1] < 0


def test_steering_override_requires_a_boolean():
    with pytest.raises(TypeError, match="stopped_robot_steering"):
        SimulationSettings(stopped_robot_steering="false")


@pytest.mark.parametrize("delay", [0.0, 0.5])
def test_waiting_walker_does_not_accelerate_into_a_restarting_robot(delay):
    """The walker drifts sideways but the unmodified goal still points inward."""
    sim, robot, peds = _corridor(lower=0.75, upper=0.75, delay=delay)
    peds.state[0, :4] = (8.81, 5.0, 0.0, 0.09)  # 0.18 m left after a late stop
    np.testing.assert_array_equal(_response(sim), [0, 0])
    robot.state.velocity = (0.05, 0.0)
    if delay:
        for _ in range(5):
            sim.perceived_robots[0].record()
            np.testing.assert_array_equal(_response(sim), [0, 0])
        sim.perceived_robots[0].record()

    # The desired inward acceleration from zero inward speed is 1.30 / 0.50 m/s².
    for _ in range(2):
        fx, fy = _response(sim)
        assert 2.6 <= fx <= 2.9
        assert fy == pytest.approx(0.0)

    # A robot moving away faster than the walker clears the predicted conflict.
    robot.state.velocity = (-1.5, 0.0)
    if delay:
        for _ in range(6):
            sim.perceived_robots[0].record()
    np.testing.assert_array_equal(_response(sim), [0, 0])


def test_moving_robot_does_not_inherit_a_wait_after_episode_reset():
    sim, robot, peds = _corridor(lower=0.75, upper=0.75)
    peds.state[0, :4] = (8.81, 5.0, 0.0, 0.09)
    _response(sim)
    sim.reset_state()
    robot.state.pose = ((8.0, 5.0), 0.0)
    robot.state.velocity = (0.05, 0.0)
    peds.state[0, :6] = (8.81, 5.0, 0.0, 0.09, 3.0, 5.0)
    assert _response(sim)[0] < 2.6
