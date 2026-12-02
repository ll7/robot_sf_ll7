"""Allocation-removal experiments for already-compiled fast-pysf kernels."""

import numpy as np
from numba import njit
from pysocialforce.forces import obstacle_force, social_force_ped_ped


@njit(fastmath=True, nogil=True)
def fused_social_force(
    positions: np.ndarray,
    velocities: np.ndarray,
    activation_threshold: float,
    n: int,
    n_prime: int,
    lambda_importance: float,
    gamma: float,
    wrap_theta: bool = False,
) -> np.ndarray:
    """Filter neighbours and accumulate the unchanged pair law in one traversal."""
    count = positions.shape[0]
    result = np.zeros((count, 2))
    threshold_squared = activation_threshold**2
    for i in range(count):
        for j in range(count):
            if i == j:
                continue
            dx = positions[i, 0] - positions[j, 0]
            dy = positions[i, 1] - positions[j, 1]
            if dx * dx + dy * dy <= threshold_squared:
                force_x, force_y = social_force_ped_ped(
                    (dx, dy),
                    (velocities[j, 0] - velocities[i, 0], velocities[j, 1] - velocities[i, 1]),
                    n,
                    n_prime,
                    lambda_importance,
                    gamma,
                    wrap_theta,
                )
                result[i, 0] += force_x
                result[i, 1] += force_y
    return result


@njit(fastmath=True, nogil=True)
def fused_legacy_wall_force(
    out: np.ndarray, positions: np.ndarray, obstacles: np.ndarray, radius: float
) -> None:
    """Remove inner array views from the existing legacy segment-sum law."""
    for i in range(positions.shape[0]):
        position = (positions[i, 0], positions[i, 1])
        for j in range(obstacles.shape[0]):
            segment = (obstacles[j, 0], obstacles[j, 1], obstacles[j, 2], obstacles[j, 3])
            normal = (obstacles[j, 4], obstacles[j, 5])
            force_x, force_y = obstacle_force(segment, normal, position, radius)
            out[i, 0] += force_x
            out[i, 1] += force_y
