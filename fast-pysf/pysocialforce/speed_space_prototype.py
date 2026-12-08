"""Opt-in experiment with speed-dependent longitudinal pedestrian space."""

import numpy as np
from numba import njit

from pysocialforce.config import SOCIAL_FORCE_KERNEL_WRAPPED_V2, resolve_social_force_kernel_version
from pysocialforce.forces import SocialForce, norm_vec, social_force_ped_ped

# Chraibi et al., Phys. Rev. E 82 (2010) 046111, Eq. (21) and Sec. VII.
MIN_LONGITUDINAL_SEMI_AXIS_M = 0.18
LONGITUDINAL_GROWTH_S = 0.53


@njit(fastmath=True)
def effective_difference(dx, dy, heading_i, heading_j, semi_axis_i, semi_axis_j):
    """Shorten the force distance in front while preserving its direction.

    Returns:
        The displacement passed to the existing relative-velocity force kernel.
    """
    (unit_x, unit_y), distance = norm_vec((dx, dy))
    frontal = max(0.0, -unit_x * heading_i[0] - unit_y * heading_i[1])
    other_projection = abs(unit_x * heading_j[0] + unit_y * heading_j[1])
    offset = frontal * (semi_axis_i * frontal + semi_axis_j * other_projection)
    if offset == 0.0:
        return dx, dy
    # Retain a positive displacement so the original force can recover the bearing.
    scale = max(np.finfo(np.float64).eps, 1.0 - offset / distance)
    return dx * scale, dy * scale


@njit(fastmath=True)
def speed_space_force(positions, velocities, goals, cutoff, pair_parameters):
    """Compute pair forces using projected space and the original angular law.

    Returns:
        A two-component force vector for each pedestrian.
    """
    population = len(positions)
    headings = np.empty_like(velocities)
    semi_axes = np.empty(population)
    cutoff_squared = cutoff * cutoff
    forces = np.zeros_like(velocities)
    for i in range(population):
        heading, speed = norm_vec((velocities[i, 0], velocities[i, 1]))
        if speed == 0.0:
            goal_x, goal_y = goals[i] - positions[i]
            heading, _ = norm_vec((goal_x, goal_y))
        headings[i, 0], headings[i, 1] = heading
        semi_axes[i] = MIN_LONGITUDINAL_SEMI_AXIS_M + LONGITUDINAL_GROWTH_S * speed

    for i in range(population):
        for j in range(population):
            if i == j:
                continue
            dx = positions[i, 0] - positions[j, 0]
            dy = positions[i, 1] - positions[j, 1]
            if dx * dx + dy * dy > cutoff_squared:
                continue
            separation = effective_difference(
                dx, dy, headings[i], headings[j], semi_axes[i], semi_axes[j]
            )
            dv_x = velocities[j, 0] - velocities[i, 0]
            dv_y = velocities[j, 1] - velocities[i, 1]
            fx, fy = social_force_ped_ped(separation, (dv_x, dv_y), *pair_parameters)
            forces[i, 0] += fx
            forces[i, 1] += fy
    return forces


class SpeedSpaceForce(SocialForce):
    """Select the experimental force through the simulator's force factory."""

    def __call__(self) -> np.ndarray:
        """Return the experimental social force scaled by the existing factor."""
        config = self.config
        kernel = resolve_social_force_kernel_version(config.kernel_version)
        return config.factor * speed_space_force(
            self.peds.pos(),
            self.peds.vel(),
            self.peds.goal(),
            config.activation_threshold,
            (
                config.n,
                config.n_prime,
                config.lambda_importance,
                config.gamma,
                kernel == SOCIAL_FORCE_KERNEL_WRAPPED_V2,
            ),
        )
