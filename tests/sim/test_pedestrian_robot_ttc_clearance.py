"""Pedestrian clearance and anticipatory braking under the foundation robot force."""

from dataclasses import replace

import numpy as np
import pytest
from pysocialforce.config import DesiredForceConfig, SceneConfig
from pysocialforce.forces import DesiredForce
from pysocialforce.scene import PedState

from robot_sf.gym_env.unified_config import RobotSimulationConfig
from robot_sf.nav.obstacle import Obstacle
from robot_sf.nav.occupancy import ContinuousOccupancy
from robot_sf.ped_npc.ped_robot_force import TTC_ROBOT_FORCE, PedRobotForce, PedRobotForceConfig
from robot_sf.sim.sim_config import SimulationSettings
from robot_sf.sim.simulator import init_simulators
from tests.sim.test_pedestrian_desired_speed import _minimal_map
from tests.sim.test_pedestrian_robot_velocity import WALL, _simulator

PED_RADIUS_M = 0.28
ROBOT_RADIUS_M = 0.45
BODY_CLEARANCE_M = PED_RADIUS_M + ROBOT_RADIUS_M
DT_S = 0.1


def _walker(start_x: float, start_y: float, goal_y: float) -> PedState:
    scene = SceneConfig(
        agent_radius=PED_RADIUS_M,
        dt_secs=DT_S,
    )
    state = np.array([[start_x, start_y, -1.3, 0.0, -10.0, goal_y]])
    walker = PedState(state, [], scene)
    walker.assign_speed_model(np.array([1.3]), np.array([1.69]))
    return walker


def _robot_force(walker: PedState, robot_speed: float = 0.0) -> PedRobotForce:
    return PedRobotForce(
        PedRobotForceConfig(robot_radius=ROBOT_RADIUS_M),
        walker,
        get_robot_pos=lambda: (0.0, 0.0),
        get_robot_velocity=lambda: (robot_speed, 0.0),
        law=TTC_ROBOT_FORCE,
    )


def _minimum_standing_clearance(walker: PedState) -> float:
    goal_force = DesiredForce(DesiredForceConfig(), walker)
    robot_force = _robot_force(walker)
    minimum_gap = float("inf")
    for _ in range(round(30.0 / DT_S)):
        walker.step(goal_force() + robot_force())
        gap = float(np.linalg.norm(walker.pos()[0])) - BODY_CLEARANCE_M
        minimum_gap = min(minimum_gap, gap)
    return minimum_gap


def test_head_on_walker_does_not_overlap_stopped_robot() -> None:
    """A walker with a goal straight behind the robot maintains clearance for 30 s."""
    walker = _walker(start_x=6.0, start_y=0.0, goal_y=0.0)

    assert _minimum_standing_clearance(walker) >= 0.0


def test_grazing_walker_passes_stopped_robot_without_overlap() -> None:
    """A walker starting on a tangent can make a small correction and pass."""
    walker = _walker(start_x=0.17, start_y=BODY_CLEARANCE_M, goal_y=BODY_CLEARANCE_M - 0.5)

    assert _minimum_standing_clearance(walker) >= 0.0
    assert walker.pos()[0, 0] < -ROBOT_RADIUS_M


def test_approaching_robot_triggers_earlier_avoidance() -> None:
    """The same walker brakes when the robot approaches from outside the static horizon."""
    standing = _walker(start_x=5.0, start_y=0.0, goal_y=0.0)
    approaching = _walker(start_x=5.0, start_y=0.0, goal_y=0.0)

    for walker, speed in ((standing, 0.0), (approaching, 0.4)):
        walker.step(DesiredForce(DesiredForceConfig(), walker)() + _robot_force(walker, speed)())

    np.testing.assert_allclose(standing.vel()[0], [-1.3, 0.0])
    assert -1.3 < approaching.vel()[0, 0] < 0.0


def _encounter(gap: float, robot_speed: float, *, steering=True):
    sim = _simulator(steering=steering)
    robot = sim.robots[0]
    robot.state.pose = ((5.0, 5.0), 0.0)
    robot.state.velocity = (robot_speed, 0.0)
    peds = sim.pysf_sim.peds
    start_x = robot.pos[0] + robot.config.radius + peds.agent_radius + gap
    peds.state[0, :6] = (start_x, 5.0, -1.3, 0.0, 3.0, 5.0)
    peds.assign_speed_model(np.array([1.3]), np.array([1.69]))
    return sim, robot, peds


def _body_gap(robot, peds: PedState) -> float:
    return float(np.linalg.norm(peds.pos()[0] - robot.pos)) - (
        robot.config.radius + peds.agent_radius
    )


def test_walker_keeps_clearance_after_robot_has_stood_for_two_seconds() -> None:
    """With steering ablated the centred walker keeps the original stopping gap."""
    sim, robot, peds = _encounter(gap=5.0, robot_speed=0.0, steering=False)
    for _ in range(round(2.0 / DT_S)):
        sim.step_once([(0.0, 0.0)])
        assert robot.current_speed[0] == 0.0
        assert _body_gap(robot, peds) > 0.0

    assert peds.vel()[0, 0] < -1.0
    for _ in range(round(8.0 / DT_S)):
        sim.step_once([(0.0, 0.0)])
        assert _body_gap(robot, peds) > 0.0

    assert _body_gap(robot, peds) == pytest.approx(0.36, abs=0.03)


def test_crowd_pressure_does_not_push_walkers_into_stopped_robot() -> None:
    """A queue with room to brake keeps clear even as walkers press from behind."""
    population = 5
    sim = _simulator(population=population)
    robot = sim.robots[0]
    robot.state.pose = ((9.0, 9.0), 0.0)
    peds = sim.pysf_sim.peds
    clearance = robot.config.radius + peds.agent_radius
    peds.state[:, :6] = (9.0 + clearance + 0.4, 9.03, -1.3, 0.0, 4.0, 9.03)
    peds.state[:, 0] += np.arange(population) * (2 * peds.agent_radius + 0.001)
    peds.assign_speed_model(np.full(population, 1.3), np.full(population, 1.69))

    minimum_gap = float("inf")
    for _ in range(round(8.0 / DT_S)):
        sim.step_once([(0.0, 0.0)])
        assert robot.current_speed[0] == 0.0
        gap = np.linalg.norm(peds.pos() - robot.pos, axis=1).min() - clearance
        minimum_gap = min(minimum_gap, gap)

    assert 0.0 < minimum_gap < 0.2


@pytest.mark.parametrize(("start_gap", "expect_contact"), [(0.18, True), (2.0, False)])
def test_robot_abrupt_stop_depends_on_available_braking_distance(
    start_gap: float, expect_contact: bool
) -> None:
    """A late stop leaves a collision visible while an early stop allows clearance."""
    sim, robot, peds = _encounter(gap=start_gap, robot_speed=1.0)
    robot.state.wheel_speeds = (1.0 / robot.config.wheel_radius,) * 2
    robot.config.max_linear_decel = 10.0
    sim.step_once([(-10.0, 0.0)])

    assert robot.current_speed[0] == 0.0
    assert peds.d_t == DT_S <= 0.2
    stop_gap = _body_gap(robot, peds)
    assert stop_gap > 0.0, "contact must first occur after the robot stops"
    # Parisi et al., Table II: 2.5 m/s² gives the reference stopping distance.
    braking_distance = peds.vel()[0, 0] ** 2 / (2 * 2.5)
    assert bool(stop_gap < braking_distance) is expect_contact

    for _ in range(round(8.0 / DT_S)):
        sim.step_once([(0.0, 0.0)])
        if _body_gap(robot, peds) <= 0.0:
            break
    assert (_body_gap(robot, peds) <= 0.0) is expect_contact


def test_robot_body_clearance_does_not_project_moving_robot() -> None:
    """Retain the existing overlap when the robot is still moving into the walker."""
    sim, robot, peds = _encounter(gap=0.01, robot_speed=0.4)
    sim.step_once([(0.4, 0.0)])

    assert _body_gap(robot, peds) < 0.0


@pytest.mark.parametrize("inward_speed", [1.3, 0.1])
def test_robot_projection_spends_only_one_step_of_braking(inward_speed: float) -> None:
    """The projector brakes by at most 0.25 m/s and cannot reverse the walker."""
    _, _, peds = _encounter(gap=5e-9, robot_speed=0.0)
    peds.state[0, 2:4] = (-inward_speed, 0.0)

    peds.step(np.zeros((1, 2)))

    assert -peds.vel()[0, 0] == pytest.approx(max(0.0, inward_speed - 0.25), abs=1e-10)


def test_roundoff_overlap_keeps_stopped_robot_clearance_constraint() -> None:
    """A roundoff-sized overlap must not let a walker move farther into the robot."""
    _, robot, peds = _encounter(gap=0.0, robot_speed=0.0)
    peds.state[0, 0] = np.nextafter(peds.state[0, 0], -np.inf)
    peds.state[0, 2:4] = (0.0, 0.0)
    initial_gap = _body_gap(robot, peds)
    assert -1e-12 < initial_gap < 0.0

    peds.step(np.array([[-2.5, 0.0]]))

    assert _body_gap(robot, peds) >= initial_gap - 1e-12


def _blocked_approach(*, ped_radius=0.28, robot_radius=0.35, delay=0.0, response=True, dt=DT_S):
    """Neither side of the robot admits a pedestrian between the body and the wall."""
    walls = [
        Obstacle([(2, y), (14, y), (14, outer), (2, outer)])
        for y, outer in [(4.45, 4.25), (5.55, 5.75)]
    ]
    settings = SimulationSettings(
        obstacle_force_law=WALL,
        population_size=1,
        pedestrian_seed=1001,
        time_per_step_in_secs=dt,
        pedestrian_robot_reaction_delay_s=delay,
    )
    settings.ped_radius = ped_radius
    settings.prf_config.is_active = response
    config = RobotSimulationConfig(sim_config=settings)
    config.robot_config.radius = robot_radius
    sim = init_simulators(config, replace(_minimal_map(), obstacles=walls), random_start_pos=False)[
        0
    ]
    robot = sim.robots[0]
    robot.state.pose = ((5.0, 5.0), 0.0)
    peds = sim.pysf_sim.peds
    peds.state[0, :6] = (10.0, 5.0, -1.3, 0.0, 3.0, 5.0)
    peds.assign_speed_model(np.array([1.3]), np.array([1.69]))
    return sim, robot, peds


@pytest.mark.parametrize(
    ("ped_radius", "robot_radius", "delay"), [(0.28, 0.35, 0), (0.32, 0.45, 0.5)]
)
@pytest.mark.parametrize("dt", [0.1, 0.05])
def test_blocked_walker_stops_short_of_both_bodies(ped_radius, robot_radius, delay, dt):
    sim, robot, peds = _blocked_approach(
        ped_radius=ped_radius, robot_radius=robot_radius, delay=delay, dt=dt
    )
    assert (peds.agent_radius, robot.config.radius) == (ped_radius, robot_radius)
    gaps = []
    for _ in range(round(10 / dt)):
        sim.step_once([(0.0, 0.0)])
        gaps.append(_body_gap(robot, peds))
    assert min(gaps) >= 0.0
    assert np.median(gaps[-round(2 / dt) :]) == pytest.approx(0.36, abs=0.03)
    assert np.linalg.norm(peds.vel()) < 0.01


@pytest.mark.parametrize("response", [True, False])
def test_braking_reads_current_speed_even_with_delayed_force(response):
    _, robot, peds = _blocked_approach(delay=0.5, response=response)
    peds.state[0, :4] = (5.9, 5.0, 0.0, 0.0)
    for speed in (0.0, 0.0499, 0.05):
        robot.state.velocity = (speed, 0.0)
        peds.step(np.array([[-1.0, 0.0]]))
        if response and speed < 0.05:
            assert peds.vel()[0, 0] == pytest.approx(0.0)
        else:
            assert peds.vel()[0, 0] < 0.0


def test_scripted_hold_inside_gap_stays_put():
    _, _, peds = _blocked_approach()
    peds.state[0, :4] = (5.8, 5.0, 0.0, 0.0)
    peds.contact_held_indices.add(0)
    peds.step(np.array([[1.0, 0.0]]))
    np.testing.assert_array_equal(peds.state[0, :4], [5.8, 5.0, 0.0, 0.0])


def test_late_braking_preserves_physical_collision():
    _, robot, peds = _blocked_approach()
    peds.state[0, 0] = 5.0 + 0.63 + 0.05
    occupancy = ContinuousOccupancy(
        width=20,
        height=20,
        get_agent_coords=lambda: robot.pos,
        get_goal_coords=lambda: (3, 5),
        get_obstacle_coords=lambda: np.empty((0, 4)),
        get_pedestrian_coords=peds.pos,
        agent_radius=robot.config.radius,
        ped_radius=peds.agent_radius,
    )
    assert not occupancy.is_pedestrian_collision
    peds.step(np.zeros((1, 2)))
    assert peds.vel()[0, 0] == pytest.approx(-1.05)
    assert occupancy.is_pedestrian_collision


@pytest.mark.parametrize("gap", [0.0, 0.18, 0.36])
def test_stopped_robot_gap_survives_settings_copy(gap):
    """The simulator copies settings before binding the fixed disc."""
    settings = SimulationSettings(obstacle_force_law=WALL, population_size=1, pedestrian_seed=1001)
    settings.stopped_robot_surface_gap_m = gap
    sim = init_simulators(
        RobotSimulationConfig(sim_config=settings), _minimal_map(), random_start_pos=False
    )[0]
    robot = sim.robots[0]
    robot.state.pose = ((5.0, 5.0), 0.0)
    peds = sim.pysf_sim.peds
    peds.state[0, :4] = (5 + robot.config.radius + peds.agent_radius + 0.3, 5, 0, 0)
    peds.step(np.array([[-10.0, 0.0]]))
    # Solve v * 0.1 + v² / 5 = 0.30 - gap, subject to the 1 m/s proposal.
    assert -peds.vel()[0, 0] == pytest.approx({0: 1.0, 0.18: 0.56394103, 0.36: 0.0}[gap], abs=1e-6)
    assert settings.to_dict()["stopped_robot_surface_gap_m"] == gap


@pytest.mark.parametrize("invalid", [-0.1, np.inf, np.nan, True])
def test_invalid_stopped_robot_gap_is_refused(invalid):
    settings = SimulationSettings()
    with pytest.raises((TypeError, ValueError), match="stopped_robot_surface_gap_m"):
        settings.stopped_robot_surface_gap_m = invalid


@pytest.mark.parametrize(("dt", "seed"), [(0.1, 1005), (0.05, 1005), (0.05, 1001)])
def test_off_centre_approach_keeps_gap_when_walls_block_passage(dt, seed):
    """The proposed line can miss the robot even though it runs into a wall."""
    sim, robot, peds = _blocked_approach(dt=dt)
    peds.state[0, 1] += np.random.default_rng(seed).uniform(-0.05, 0.05)
    gaps = []
    for _ in range(round(10 / dt)):
        sim.step_once([(0.0, 0.0)])
        gaps.append(_body_gap(robot, peds))
    assert min(gaps) >= 0.0
    assert np.median(gaps[-round(2 / dt) :]) == pytest.approx(0.36, abs=0.03)
