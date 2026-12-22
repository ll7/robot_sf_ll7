"""Native differential-drive command forecasts shared by physical safety gates."""

import math

import numpy as np
from numba import njit
from numba.extending import register_jitable

from robot_sf.common.math_utils import clip_scalar
from robot_sf.robot.action_adapters import unicycle_velocity_target_to_acceleration
from robot_sf.robot.differential_drive import DifferentialDriveRobot, DifferentialDriveSettings

_MAX_BATCH_COAST_BYTES = 64 * 1024**2


def native_drive_rollout(
    sequence: np.ndarray,
    settings: DifferentialDriveSettings,
    speed: float,
    angular_speed: float,
    dt: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return local positions, headings and endpoint velocities, including braking.

    Reuse FX4's velocity-to-acceleration conversion and native wheel odometry.
    A terminal zero command is integrated until translation stops; the caller
    separates that static viability tail from its pedestrian forecast horizon.
    """
    drive = DifferentialDriveRobot(settings)
    drive.state.velocity = (speed, angular_speed)
    drive.state.wheel_speeds = drive.movement._resulting_wheel_speeds(drive.current_speed)
    positions, headings, velocities = [], [], []

    def advance(command) -> None:
        acceleration = unicycle_velocity_target_to_acceleration(
            command, drive.current_speed, dt, drive=settings
        )
        drive.apply_action(tuple(acceleration), dt)
        positions.append(drive.pos)
        headings.append(drive.pose[1])
        velocities.append(drive.current_speed)

    for action in sequence:
        advance(action)
    while abs(drive.current_speed[0]) > 1e-9:
        advance((0.0, 0.0))
    return np.asarray(positions), np.asarray(headings), np.asarray(velocities)


_clip_drive = register_jitable(clip_scalar)


def batch_native_drive_rollout(
    sequences: np.ndarray,
    settings: DifferentialDriveSettings,
    speed: float,
    angular_speed: float,
    dt: float,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Compile wheel odometry for planner samples with symmetric linear limits.

    Returns:
        Dense trajectories and the number of integrated commands including
        braking for each sample, or None when scalar rollouts are required.

    Raises:
        MemoryError: If dense braking padding exceeds the batch workspace budget.
        ValueError: If the timestep is invalid or braking deceleration is unset.
    """
    if not math.isfinite(dt) or dt <= 0.0:
        raise ValueError("rollout timestep must be finite and positive")
    # DifferentialDriveSettings resolves the optional constructor default.
    if settings.max_linear_decel is None:
        raise ValueError("native batch rollout requires max_linear_decel")
    accel = settings.max_linear_accel
    if settings.max_linear_decel != accel:
        # The scalar drive owns the asymmetric limits and any split at zero speed.
        return None

    min_speed, max_speed = settings.min_linear_speed, settings.max_linear_speed
    speed_step = dt * accel
    slowest, fastest = speed, speed
    for _ in range(sequences.shape[1]):
        slowest = clip_scalar(slowest - speed_step, min_speed, max_speed)
        fastest = clip_scalar(fastest + speed_step, min_speed, max_speed)
    # Each padded step stores five float64 state values per sample.
    max_tail = _MAX_BATCH_COAST_BYTES // (max(1, len(sequences)) * 5 * 8)
    tail = 0
    terminal_speed = max(fastest, -slowest)
    if terminal_speed > 1e-9:
        steps = terminal_speed / speed_step if speed_step > 0.0 else math.inf
        if not math.isfinite(steps) or steps > max_tail - 2:
            raise MemoryError("dense braking tail exceeds the batch workspace budget")
        tail = math.ceil(steps) + 2
    params = (
        min_speed,
        max_speed,
        settings.max_angular_speed,
        accel,
        settings.max_angular_accel,
        settings.wheel_radius,
        settings.interaxis_length,
    )
    return _integrate_batch(sequences, speed, angular_speed, dt, params, tail)


@njit(nogil=True, cache=True)
def _integrate_batch(
    sequences: np.ndarray,
    speed: float,
    angular_speed: float,
    dt: float,
    params: tuple[float, ...],
    tail: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Integrate real commands and coast to a translation stop.

    Returns:
        Dense arrays of x, y, yaw, speed and yaw rate, plus valid length per sample.
        Padding beyond each valid length has no meaning.
    """
    min_v, max_v, max_w, accel, angular_accel, radius, axle = params
    samples, horizon, _ = sequences.shape
    states = np.empty((samples, horizon + tail, 5), np.float64)
    lengths = np.zeros(samples, np.int32)
    for sample in range(samples):
        v, w = speed, angular_speed
        x, y, yaw = 0.0, 0.0, 0.0
        diff = axle * w / 2.0
        left, right = (v - diff) / radius, (v + diff) / radius
        for step in range(horizon + tail):
            if step >= horizon and abs(v) <= 1e-9:
                break
            target_v = sequences[sample, step, 0] if step < horizon else 0.0
            target_w = sequences[sample, step, 1] if step < horizon else 0.0
            v = _clip_drive(v + _clip_drive((target_v - v) / dt, -accel, accel) * dt, min_v, max_v)
            w = _clip_drive(
                w + _clip_drive((target_w - w) / dt, -angular_accel, angular_accel) * dt,
                -max_w,
                max_w,
            )
            diff = axle * w / 2.0
            next_left, next_right = (v - diff) / radius, (v + diff) / radius
            avg_left = (left + next_left) / 2.0
            avg_right = (right + next_right) / 2.0
            distance = radius * ((avg_left + avg_right) / 2.0) * dt
            next_yaw = yaw + radius / axle * (avg_right - avg_left) * dt
            mid_yaw = (yaw + next_yaw) / 2.0
            x += distance * math.cos(mid_yaw)
            y += distance * math.sin(mid_yaw)
            yaw = next_yaw
            left, right = next_left, next_right
            states[sample, step, 0] = x
            states[sample, step, 1] = y
            states[sample, step, 2] = yaw
            states[sample, step, 3] = v
            states[sample, step, 4] = w
            lengths[sample] = step + 1
        if abs(v) > 1e-9:
            raise ValueError("braking did not stop inside the allocated tail")
    return states, lengths
