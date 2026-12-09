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


@pytest.mark.parametrize("robot_speed", [0.0, 0.4], ids=["stopped", "moving"])
def test_robot_body_clearance_applies_to_stopped_robot(robot_speed: float) -> None:
    """Keep normal contact handling when a robot drives into the walker."""
    sim = _simulator()
    robot = sim.robots[0]
    robot.state.pose = ((5.0, 5.0), 0.0)
    robot.state.velocity = (robot_speed, 0.0)
    peds = sim.pysf_sim.peds
    body_radius_sum = robot.config.radius + peds.agent_radius
    start_x = robot.pos[0] + body_radius_sum + 0.01
    peds.state[0, :6] = (start_x, 5.0, -1.3, 0.0, 3.0, 5.0)
    peds.assign_speed_model(np.array([1.3]), np.array([1.69]))

    sim.step_once([(robot_speed, 0.0)])

    clearance = float(np.linalg.norm(peds.pos()[0] - robot.pos)) - body_radius_sum
    if robot_speed == 0.0:
        assert clearance > 0.0
    else:
        assert clearance < 0.0
