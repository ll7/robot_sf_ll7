"""A robot slower than the one system rest speed keeps its stopped-robot protection."""

import numpy as np
import pytest

from robot_sf.benchmark.map_runner import contact_attribution
from robot_sf.ped_npc.ped_robot_force import ROBOT_REST_SPEED_M_S, ttc_robot_force_register
from robot_sf.robot.action_adapters import unicycle_velocity_target_to_acceleration
from robot_sf.robot.differential_drive import DifferentialDriveRobot, DifferentialDriveSettings
from robot_sf.sim import simulator


def _stopped_by_plant(speed: float, *, float32_action: bool) -> DifferentialDriveRobot:
    """Drive at ``speed`` and command a stop the way the velocity-target adapter does."""
    robot = DifferentialDriveRobot(DifferentialDriveSettings())
    robot.state.velocity = (speed, 0.0)
    action = unicycle_velocity_target_to_acceleration(
        np.zeros(2), np.asarray(robot.current_speed, dtype=float), 0.1
    )
    if float32_action:
        action = action.astype(np.float32)
    robot.apply_action(tuple(float(a) for a in action), 0.1)
    return robot


@pytest.mark.parametrize(
    ("speed", "float32_action"),
    [(0.21, False), (0.07, True), (0.21, True)],
)
def test_stop_residue_still_counts_as_stopped(speed: float, float32_action: bool) -> None:
    """A stop that leaves a sub-micrometre-per-second residue still protects the robot."""
    robot = _stopped_by_plant(speed, float32_action=float32_action)
    residue = robot.current_speed[0]
    assert residue != 0.0, "probe must reproduce the plant rounding residue"
    assert abs(residue) < 1e-6

    discs = simulator._stopped_robot_discs([robot])

    assert len(discs) == 1
    assert discs[0][:3] == (*robot.pos, robot.config.radius)


def _moving(speed: float) -> DifferentialDriveRobot:
    robot = DifferentialDriveRobot(DifferentialDriveSettings())
    robot.state.velocity = (speed, 0.0)
    return robot


@pytest.mark.parametrize(
    ("speed", "stopped"), [(0.0, True), (0.03, True), (0.05, False), (0.06, False)]
)
def test_one_rest_speed_decides_the_stopped_robot_disc(speed: float, stopped: bool) -> None:
    """A robot slower than ROBOT_REST_SPEED_M_S gets the disc; at or above it, none."""
    discs = simulator._stopped_robot_discs([_moving(speed)])

    assert len(discs) == (1 if stopped else 0)


def test_simulator_and_attribution_share_one_rest_speed() -> None:
    """Contact attribution and the register use the same rest speed as the simulator."""
    assert ROBOT_REST_SPEED_M_S == 0.05
    assert contact_attribution.REST_SPEED_M_S is ROBOT_REST_SPEED_M_S
    assert ttc_robot_force_register()["robot_rest_speed_m_s"] == ROBOT_REST_SPEED_M_S
    assert not hasattr(simulator, "STOPPED_ROBOT_SPEED_TOLERANCE_MPS")
