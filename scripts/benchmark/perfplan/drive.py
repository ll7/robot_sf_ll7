"""Experimental native-drive recurrence for an entire MPPI sample batch."""

import math

import numpy as np
from numba import njit
from numba.extending import register_jitable

from robot_sf.common.math_utils import clip_scalar
from robot_sf.robot.differential_drive import DifferentialDriveSettings

clip = register_jitable(clip_scalar)


def rollout_parameters(
    settings: DifferentialDriveSettings, speed: float, dt: float
) -> tuple[tuple[float, ...], int]:
    """Pack drive settings and bound the reference braking loop.

    Returns:
        Scalar drive parameters in recurrence order and a braking step upper bound.
    """
    if not math.isfinite(dt) or dt <= 0.0:
        raise ValueError("rollout timestep must be finite and positive")
    decel = float(settings.max_linear_decel)
    min_speed = settings.min_linear_speed
    max_speed = settings.max_linear_speed
    largest_speed = max(abs(speed), abs(min_speed), max_speed)
    slowest_braking = min(decel, settings.max_linear_accel)
    tail = math.ceil(largest_speed / (dt * slowest_braking)) + 2
    params = (
        min_speed,
        max_speed,
        settings.max_angular_speed,
        settings.max_linear_accel,
        decel,
        settings.max_angular_accel,
        settings.wheel_radius,
        settings.interaxis_length,
    )
    return params, tail


@njit(nogil=True)
def integrate_batch(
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
    min_v, max_v, max_w, accel, decel, angular_accel, radius, axle = params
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
            v = clip(v + clip((target_v - v) / dt, -decel, accel) * dt, min_v, max_v)
            w = clip(
                w + clip((target_w - w) / dt, -angular_accel, angular_accel) * dt, -max_w, max_w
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
