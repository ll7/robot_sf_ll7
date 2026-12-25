"""Action-space adapters for mapping planner outputs into robot commands.

This module provides small, reusable conversions between holonomic velocity
commands (vx, vy) and non-holonomic differential-drive actions (v, omega).
The adapters are intentionally lightweight and can be swapped out or tuned
for specific controllers.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import atan2, copysign, isfinite, pi
from typing import TYPE_CHECKING

import numpy as np

from robot_sf.common.math_utils import clip_scalar
from robot_sf.common.math_utils import wrap_angle_pi as _wrap_angle
from robot_sf.robot.differential_drive import DifferentialDriveSettings, integrate_drive_velocity

if TYPE_CHECKING:
    from robot_sf.common.types import RobotPose


@dataclass
class DiffDriveAdapterConfig:
    """Configuration for holonomic-to-diff-drive action conversion."""

    angular_gain: float = 1.5
    heading_slowdown: float = 0.6
    min_speed: float = 1e-4
    allow_backwards: bool = False


def holonomic_to_diff_drive_action(
    velocity: np.ndarray,
    pose: RobotPose,
    *,
    max_linear_speed: float,
    max_angular_speed: float,
    config: DiffDriveAdapterConfig | None = None,
) -> np.ndarray:
    """Convert holonomic velocity into a differential-drive (v, omega) action.

    Args:
        velocity: Holonomic velocity vector (vx, vy) in world coordinates.
        pose: Robot pose ``((x, y), heading)`` in world coordinates.
        max_linear_speed: Robot maximum linear speed.
        max_angular_speed: Robot maximum angular speed.
        config: Optional adapter configuration.

    Returns:
        np.ndarray: Differential-drive action ``[v, omega]``.
    """
    cfg = config or DiffDriveAdapterConfig()
    velocity = np.asarray(velocity, dtype=float).reshape(2)
    speed = float(np.linalg.norm(velocity))
    if speed < cfg.min_speed:
        return np.zeros(2, dtype=float)

    heading = float(pose[1])
    desired_heading = atan2(velocity[1], velocity[0])
    heading_error = _wrap_angle(desired_heading - heading)

    angular = float(
        clip_scalar(cfg.angular_gain * heading_error, -max_angular_speed, max_angular_speed),
    )
    slowdown = max(0.0, 1.0 - cfg.heading_slowdown * abs(heading_error) / pi)
    linear = speed * slowdown
    if cfg.allow_backwards and abs(heading_error) > (pi / 2):
        linear *= -1.0
    if cfg.allow_backwards:
        linear = float(clip_scalar(linear, -max_linear_speed, max_linear_speed))
    else:
        linear = float(clip_scalar(linear, 0.0, max_linear_speed))

    return np.array([linear, angular], dtype=float)


__all__ = ["DiffDriveAdapterConfig", "holonomic_to_diff_drive_action"]


def ppo_delta_to_velocity_target(
    action: np.ndarray,
    current_speed: np.ndarray,
    *,
    max_linear_speed: float,
    max_angular_speed: float,
) -> np.ndarray:
    """Sum signed PPO velocity deltas before applying the no-reverse target limits.

    Deltas are velocities per policy step, not accelerations and not multiplied by dt.
    The plant subsequently enforces its acceleration limits.

    Returns:
        The bounded target linear and angular velocity.
    """
    action = np.asarray(action, dtype=float).reshape(-1)
    speed = np.asarray(current_speed, dtype=float).reshape(-1)
    if action.size != 2 or not np.all(np.isfinite(action)):
        raise ValueError("velocity_delta requires two finite policy outputs")
    if speed.size != 2 or not np.all(np.isfinite(speed)):
        raise ValueError("velocity_delta requires finite current robot_speed (v, omega)")
    return np.clip(speed + action, [0.0, -max_angular_speed], [max_linear_speed, max_angular_speed])


def reachable_velocity_target(
    action: np.ndarray | tuple[float, float],
    current_speed: np.ndarray | tuple[float, float],
    dt: float,
    *,
    drive: DifferentialDriveSettings,
) -> np.ndarray:
    """Map a signed normalized action into the next-step reachable speed interval.

    Zero holds the current speed. Each sign interpolates toward the corresponding
    bound, using the plant's braking and acceleration phases at a reversal.

    Returns:
        Linear and angular velocity targets after one drive step.
    """
    command, speed = np.asarray(action, dtype=float), np.asarray(current_speed, dtype=float)
    if command.shape != (2,) or speed.shape != (2,) or not np.isfinite([command, speed]).all():
        raise ValueError("reachable command requires finite action and speed pairs")
    if not isfinite(dt) or dt <= 0.0:
        raise ValueError("timestep must be finite and positive")
    command = np.clip(command, -1.0, 1.0)
    direction = np.sign(command)
    brake_limit = drive.max_linear_decel or drive.max_linear_accel
    linear_limit = max(drive.max_linear_accel, brake_limit)
    linear_endpoint = integrate_drive_velocity(
        speed[0],
        direction[0] * linear_limit,
        dt,
        accel_limit=drive.max_linear_accel,
        brake_limit=brake_limit,
    )
    endpoint = np.clip(
        [linear_endpoint, speed[1] + direction[1] * drive.max_angular_accel * dt],
        [drive.min_linear_speed, -drive.max_angular_speed],
        [drive.max_linear_speed, drive.max_angular_speed],
    )
    return speed + np.abs(command) * (endpoint - speed)


def unicycle_velocity_target_to_acceleration(
    target: np.ndarray | tuple[float, float],
    current_speed: np.ndarray | tuple[float, float],
    dt: float,
    *,
    drive: object = None,
) -> np.ndarray:
    """Request the acceleration that reaches a velocity target in one drive step.

    For a reversing differential drive, account for the braking and acceleration
    phases of a sign change. The drive still applies its own speed and acceleration
    bounds for targets beyond its reach.

    Returns:
        Requested linear and angular accelerations for this step.

    Raises:
        ValueError: If the timestep is nonfinite or nonpositive.
    """
    dt = float(dt)
    if not isfinite(dt) or dt <= 0.0:
        raise ValueError("timestep must be finite and positive")
    target_linear, target_angular = map(float, target)
    current_linear, current_angular = map(float, current_speed)
    linear = (target_linear - current_linear) / dt
    if isinstance(drive, DifferentialDriveSettings) and drive.min_linear_speed < 0.0:
        linear = _reverse_acceleration(linear, current_linear, target_linear, dt, drive)
    return np.array([linear, (target_angular - current_angular) / dt], dtype=float)


def _reverse_acceleration(
    request: float, speed: float, target: float, dt: float, drive: DifferentialDriveSettings
) -> float:
    """Invert the drive's two phases when a linear target crosses zero.

    Returns:
        Signed acceleration request, including the drive's saturated request for
        an unreachable target after crossing zero.
    """
    accel = drive.max_linear_accel
    brake = drive.max_linear_decel or accel
    if (
        not (speed > 0.0 > target or speed < 0.0 < target)
        or brake == accel
        or abs(request) <= min(brake, accel)
    ):
        return request

    # At full braking the drive may use up the entire step reaching zero.
    remaining = dt - abs(speed) / brake
    if remaining <= 0.0:
        return request

    if brake < accel:
        # Braking is capped. Choose the acceleration in the time left after stopping.
        magnitude = min(accel, abs(target) / remaining)
    elif abs(target) >= accel * remaining:
        magnitude = brake
    else:
        # Acceleration after zero is capped. Choose when to finish braking.
        magnitude = abs(speed) / (dt - abs(target) / accel)
    return copysign(magnitude, request)
