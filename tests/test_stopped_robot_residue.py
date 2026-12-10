"""A robot that has stopped up to plant rounding residue keeps its stopped-robot protection."""

import numpy as np
import pytest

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


def test_exact_stop_and_slow_motion_unchanged() -> None:
    """Exact zero stays stopped; a robot moving above the tolerance gets no protection."""
    stopped = DifferentialDriveRobot(DifferentialDriveSettings())
    creeping = DifferentialDriveRobot(DifferentialDriveSettings())
    creeping.state.velocity = (1e-3, 0.0)

    assert len(simulator._stopped_robot_discs([stopped])) == 1
    assert simulator._stopped_robot_discs([creeping]) == ()
