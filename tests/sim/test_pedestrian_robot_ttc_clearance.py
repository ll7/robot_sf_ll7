"""Pedestrian clearance and anticipatory braking under the foundation robot force."""

import numpy as np
import pytest
from pysocialforce.config import DesiredForceConfig, SceneConfig
from pysocialforce.forces import DesiredForce
from pysocialforce.scene import PedState

from robot_sf.ped_npc.ped_robot_force import TTC_ROBOT_FORCE, PedRobotForce, PedRobotForceConfig
from tests.sim.test_pedestrian_robot_velocity import _simulator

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


def _encounter(gap: float, robot_speed: float):
    sim = _simulator()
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
    """A clear head-on approach can brake while the robot remains at rest."""
    sim, robot, peds = _encounter(gap=5.0, robot_speed=0.0)
    for _ in range(round(2.0 / DT_S)):
        sim.step_once([(0.0, 0.0)])
        assert robot.current_speed[0] == 0.0
        assert _body_gap(robot, peds) > 0.0

    assert peds.vel()[0, 0] < -1.0
    for _ in range(round(8.0 / DT_S)):
        sim.step_once([(0.0, 0.0)])
        assert _body_gap(robot, peds) > 0.0

    assert _body_gap(robot, peds) < 0.2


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
