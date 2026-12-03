"""Force computation module for pedestrian simulation.

This module implements the various forces that act on pedestrians in the
simulation including:

- DesiredForce: Force pulling pedestrians toward their goals
- SocialForce: Interaction between pedestrians
- ObstacleForce: Repulsion from obstacles
- GroupCoherenceForceAlt: Alternative group coherence model
- GroupRepulsiveForce: Repulsion between group members
- GroupGazeForceAlt: Alternative group gaze model
"""

import logging
import re
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict
from math import atan2, exp
from typing import Any, Protocol

import numpy as np
from numba import njit

from pysocialforce.config import (
    BODY_EDGE_EXPONENTIAL_LAW_VERSIONS,
    BODY_EDGE_EXPONENTIAL_V3,
    BODY_EDGE_EXPONENTIAL_V3_CONTACT_STIFF,
    BODY_EDGE_EXPONENTIAL_V3_MULTI_SEGMENT,
    BODY_EDGE_EXPONENTIAL_V3_PHYSICAL_MARGIN,
    BODY_EDGE_EXPONENTIAL_V3_RANGE_ONLY,
    CAPPED_SEGMENT_SUM_V1,
    DEFAULT_GROUPED_WALL,
    GROUPED_WALL_V1,
    HELBING_MOLNAR_1995_BORDER_V1,
    LEGACY_SHIFTED_GRADIENT_V1,
    MAP_WALL_LAW_VERSIONS,
    MERGED_COLLINEAR_SEGMENTS_V1,
    NEAREST_WALL_POINT_V1,
    OBSTACLE_FORCE_DISTANCE_FLOOR,
    SOCIAL_FORCE_KERNEL_WRAPPED_V2,
    DesiredForceConfig,
    GroupCoherenceForceConfig,
    GroupGazeForceConfig,
    GroupReplusiveForceConfig,
    ObstacleForceConfig,
    SocialForceConfig,
    obstacle_force_law_metadata,
    resolve_obstacle_force_law,
    resolve_social_force_kernel_version,
)
from pysocialforce.logging import logger
from pysocialforce.scene import Line2D, PedState, Point2D
from pysocialforce.wall_geometry import (
    COLLINEAR_TOLERANCE_M,
    group_physical_walls,
    merge_collinear_segments,
)

logging.getLogger("numba").setLevel(logging.WARNING)

Force = Callable[[], np.ndarray]
BODY_EDGE_EXPONENTIAL_AMPLITUDE_UNSCALED = 0.3
BODY_EDGE_EXPONENTIAL_DECAY_M = 0.04
BODY_EDGE_EXPONENTIAL_RANGE_M = 0.2
BODY_EDGE_EXPONENTIAL_PHYSICAL_MARGIN_M = 0.05
BODY_EDGE_EXPONENTIAL_CONTACT_BIAS_UNSCALED = 0.6
BODY_EDGE_EXPONENTIAL_CONTACT_STIFFNESS_UNSCALED_PER_M = 4.0
HELBING_MOLNAR_1995_DECAY_M = 0.2

_release_gil_for_social_force: ContextVar[bool] = ContextVar(
    "release_gil_for_social_force",
    default=False,
)


@contextmanager
def social_force_gil_releasing_context() -> Iterator[None]:
    """Select the GIL-releasing social-force kernel within the current context."""
    token = _release_gil_for_social_force.set(True)
    try:
        yield
    finally:
        _release_gil_for_social_force.reset(token)


class SimEntitiesProvider(Protocol):
    """Protocol for providing simulation entities (obstacles and pedestrians)."""

    def get_obstacles(self) -> list[np.ndarray]:
        """Get obstacles as list of obstacle arrays.

        Returns:
            List of obstacle arrays, each representing one obstacle.
        """
        raise NotImplementedError()

    def get_raw_obstacles(self) -> np.ndarray:
        """Get obstacles in raw format.

        Returns:
            Raw obstacles array in format expected by force computation.
        """
        raise NotImplementedError()

    @property
    def peds(self) -> PedState:
        """Get pedestrian state.

        Returns:
            Pedestrian state array containing positions, velocities, and goals.
        """
        raise NotImplementedError()


class DebuggableForce:
    """A wrapper class that adds debugging functionality to a given force."""

    def __init__(self, force: Force):
        """Initialize the DebuggableForce wrapper.

        Args:
            force: The force to wrap with debugging functionality.
        """
        self.force = force

    def __call__(self, debug: bool = False):
        """
        Call the wrapped force and optionally log its value for debugging.

        Args:
            debug (bool, optional): Whether to log the value of the force for debugging. Defaults to False.

        Returns:
            The value of the force.
        """
        force = self.force()
        if debug:
            force_type = self.camel_to_snake(type(self).__name__)
            logger.debug(f"{force_type}:\n {force!r}")
        return force

    @staticmethod
    def camel_to_snake(camel_case_string: str) -> str:
        """
        Convert a CamelCase string to snake_case.

        Args:
            camel_case_string (str): The CamelCase string to convert.

        Returns:
            The snake_case version of the input string.
        """
        return re.sub(r"(?<!^)(?=[A-Z])", "_", camel_case_string).lower()


class DesiredForce:
    """Compute the force that moves a pedestrian toward the next waypoint.

    If the current waypoint is reached, the next waypoint is selected.
    """

    def __init__(self, config: DesiredForceConfig, peds: PedState):
        """Initialize the desired-force calculator.

        Args:
            config: Desired force configuration parameters.
            peds: Pedestrian state accessors.
        """
        self.config = config
        self.peds = peds

    def __call__(self) -> np.ndarray:
        """Calculate the desired force for each pedestrian.

        Returns:
            np.ndarray: Force vectors with shape (num_peds, 2).
        """
        # Relaxation time determines how quickly a pedestrian adapts their velocity
        relexation_time: float = self.config.relaxation_time
        # Threshold distance to consider a goal as reached
        goal_threshold = self.config.goal_threshold

        # Get current position, velocity, and goal for each pedestrian
        pos = self.peds.pos()
        vel = self.peds.vel()
        goal = self.peds.goal()

        # Calculate normalized direction vector and distance to the goal
        direction, dist = normalize(goal - pos)

        # Initialize force array with zeros for each pedestrian
        force = np.zeros((self.peds.size(), 2))

        # For pedestrians further than the goal threshold from their goal,
        # calculate the force based on the desired speed and current velocity
        force[dist > goal_threshold] = (
            direction * self.peds.max_speeds.reshape((-1, 1)) - vel.reshape((-1, 2))
        )[dist > goal_threshold, :]

        # For pedestrians within the goal threshold, apply a braking force
        force[dist <= goal_threshold] = -1.0 * vel[dist <= goal_threshold]

        # Divide the force by the relaxation time to get the final force value
        force /= relexation_time

        # Multiply by a factor from the configuration to scale the force
        return force * self.config.factor


class SocialForce:
    """Calculates the social force between this agent and all the other agents
    belonging to the same scene.
    It iterates over all agents inside the scene, has therefore the complexity
    O(N^2). A better
    agent storing structure in Tscene would fix this. But for small (less than
    10000 agents) scenarios, this is just
    fine.
    :return:  nx2 ndarray the calculated force
    """

    def __init__(self, config: SocialForceConfig, peds: PedState):
        """Initialize the SocialForce instance.

        Args:
            config (SocialForceConfig): Configuration object for social force calculations.
            peds (PedState): Current state of all pedestrians in the simulation.
        """
        self.config = config
        self.peds = peds

    def __call__(self) -> np.ndarray:
        """Calculate the social force for each pedestrian.
        Returns:
            np.ndarray: An array of shape (num_peds, 2) containing the social force vectors for each
            pedestrian.
        """
        ped_positions = self.peds.pos()
        ped_velocities = self.peds.vel()
        kernel = (
            _social_force_gil_releasing if _release_gil_for_social_force.get() else social_force
        )
        kernel_version = resolve_social_force_kernel_version(
            getattr(self.config, "kernel_version", None)
        )
        forces = kernel(
            ped_positions,
            ped_velocities,
            self.config.activation_threshold,
            self.config.n,
            self.config.n_prime,
            self.config.lambda_importance,
            self.config.gamma,
            kernel_version == SOCIAL_FORCE_KERNEL_WRAPPED_V2,
        )
        return forces * self.config.factor


@njit(fastmath=True)
def social_force(
    ped_positions: np.ndarray,
    ped_velocities: np.ndarray,
    activation_threshold: float,
    n: int,
    n_prime: int,
    lambda_importance: float,
    gamma: float,
    wrap_theta: bool = False,
) -> np.ndarray:
    """
    Calculates the social force acting on each pedestrian.

    Args:
        ped_positions (np.ndarray): Array of shape (num_peds, 2) representing the positions of pedestrians.
        ped_velocities (np.ndarray): Array of shape (num_peds, 2) representing the velocities of pedestrians.
        activation_threshold (float): Threshold distance for considering the interaction between pedestrians.
        n (int): Angular decay-shape parameter for the lateral (angle) interaction component.
        n_prime (int): Angular decay-shape parameter for the velocity-aligned interaction component.
        lambda_importance (float): Weight of relative velocity in the interaction direction.
        gamma (float): Scale factor for the interaction range parameter B.
        wrap_theta (bool): Select the corrected shortest-angle calculation. The
            default preserves the historical unwrapped kernel exactly.

    Returns:
        np.ndarray: Array of shape (num_peds, 2) representing the social forces acting on each pedestrian.
    """
    # Number of pedestrians based on the positions array
    num_peds = ped_positions.shape[0]
    # Square of the activation threshold for distance comparison
    activation_threshold_sq = activation_threshold**2
    # Initialize forces array with zeros for all pedestrians
    forces = np.zeros((num_peds, 2))

    # Iterate over each pedestrian to calculate their social force
    for ped_i in range(num_peds):
        # Calculate position differences between current ped and others
        all_pos_diffs = ped_positions[ped_i] - ped_positions
        # Compute squared distances to other pedestrians
        pos_dists_sq = np.sum(all_pos_diffs**2, axis=1)
        # Create a mask for peds within the activation threshold
        ped_mask = pos_dists_sq <= activation_threshold_sq
        # Exclude the current pedestrian from the mask
        ped_mask[ped_i] = False
        # Get indices of other pedestrians within the activation threshold
        other_ped_ids = np.where(ped_mask)[0]

        # Get position and velocity differences for relevant pedestrians
        pos_diffs = all_pos_diffs[other_ped_ids]
        vel_diffs = ped_velocities[other_ped_ids] - ped_velocities[ped_i]
        # Calculate the social force components for the current pedestrian
        force_x, force_y = social_force_single_ped(
            pos_diffs, vel_diffs, n, n_prime, lambda_importance, gamma, wrap_theta
        )
        # Assign calculated force components to the forces array
        forces[ped_i, 0] = force_x
        forces[ped_i, 1] = force_y

    # Return the array containing social forces for all pedestrians
    return forces


_social_force_gil_releasing = njit(fastmath=True, nogil=True)(social_force.py_func)


@njit(fastmath=True)
def social_force_single_ped(
    pos_diffs: np.ndarray,
    vel_diffs: np.ndarray,
    n: int,
    n_prime: int,
    lambda_importance: float,
    gamma: float,
    wrap_theta: bool = False,
) -> Point2D:
    """
    Calculates the social force exerted on a single pedestrian.

    Args:
        pos_diffs (np.ndarray): Array of position differences between the pedestrian and its neighbors.
        vel_diffs (np.ndarray): Array of velocity differences between the pedestrian and its neighbors.
        n (int): Angular decay-shape parameter for the lateral (angle) interaction component.
        n_prime (int): Angular decay-shape parameter for the velocity-aligned interaction component.
        lambda_importance (float): Importance factor for the social force.
        gamma (float): Scaling factor for the social force.
        wrap_theta (bool): Whether to use the versioned shortest-angle correction.

    Returns:
        Point2D: The total social force exerted on the pedestrian in the x and y directions.
    """
    force_sum_x, force_sum_y = 0.0, 0.0
    for i in range(pos_diffs.shape[0]):
        force_x, force_y = social_force_ped_ped(
            pos_diffs[i], vel_diffs[i], n, n_prime, lambda_importance, gamma, wrap_theta
        )
        force_sum_x += force_x
        force_sum_y += force_y
    return force_sum_x, force_sum_y


@njit(fastmath=True)
def social_force_ped_ped(
    pos_diff: Point2D,
    vel_diff: Point2D,
    n: int,
    n_prime: int,
    lambda_importance: float,
    gamma: float,
    wrap_theta: bool = False,
) -> Point2D:
    """
    Calculates the social force between two pedestrians.

    Args:
        pos_diff (Point2D): The position difference between the two pedestrians.
        vel_diff (Point2D): The velocity difference between the two pedestrians.
        n (int): Angular decay-shape parameter for the lateral (angle) interaction component.
        n_prime (int): Angular decay-shape parameter for the velocity-aligned interaction component.
        lambda_importance (float): The importance of the velocity difference.
        gamma (float): The gamma value.
        wrap_theta (bool): Whether to use the versioned shortest-angle correction.

    Returns:
        Point2D: The social force vector between the two pedestrians.
    """
    # Decompose position and velocity differences into components
    pos_diff_x, pos_diff_y = pos_diff
    vel_diff_x, vel_diff_y = vel_diff

    # Calculate normalized direction vector and its length from position diff
    (diff_dir_x, diff_dir_y), diff_length = norm_vec((pos_diff_x, pos_diff_y))

    # Compute interaction vector based on velocity difference and direction
    interaction_vec_x = lambda_importance * vel_diff_x + diff_dir_x
    interaction_vec_y = lambda_importance * vel_diff_y + diff_dir_y

    # Normalize the interaction vector and get its length
    interaction_dir, interaction_length = norm_vec((interaction_vec_x, interaction_vec_y))
    interaction_dir_x, interaction_dir_y = interaction_dir

    # Calculate angle between interaction direction and difference direction
    theta = atan2(interaction_dir[1], interaction_dir[0]) - atan2(diff_dir_y, diff_dir_x)
    if wrap_theta:
        theta = (theta + np.pi) % (2.0 * np.pi) - np.pi
    # Determine the sign of theta for force calculation
    theta_sign = 1 if theta >= 0 else -1
    # Calculate B parameter with a small constant to avoid division by zero
    B = gamma * interaction_length + 1e-8

    # Compute the magnitude of the velocity component of the social force
    force_velocity_amount = exp(-1.0 * diff_length / B - (n_prime * B * theta) ** 2)
    # Compute the magnitude of the angle component of the social force
    force_angle_amount = -theta_sign * exp(-1.0 * diff_length / B - (n * B * theta) ** 2)

    # Calculate the x and y components of the velocity force
    force_velocity_x = interaction_dir_x * force_velocity_amount
    force_velocity_y = interaction_dir_y * force_velocity_amount
    # Calculate the x and y components of the angle force
    force_angle_x = -interaction_dir_y * force_angle_amount
    force_angle_y = interaction_dir_x * force_angle_amount

    # Return the total social force as a combination of both components
    return force_velocity_x + force_angle_x, force_velocity_y + force_angle_y


@njit(fastmath=True)
def norm_vec(vec: Point2D) -> tuple[Point2D, float]:
    """Normalize a 2D vector and return its length.

    Args:
        vec: Input 2D vector ``(x, y)``.

    Returns:
        tuple[Point2D, float]: Unit vector and original vector length.
        For the zero vector, returns ``(vec, 0)``.
    """
    if vec[0] == 0 and vec[1] == 0:
        return vec, 0
    vec_len = (vec[0] ** 2 + vec[1] ** 2) ** 0.5
    return (vec[0] / vec_len, vec[1] / vec_len), vec_len


class ObstacleForce:
    """Calculate repulsive forces between pedestrians and nearby obstacles."""

    def __init__(self, config: ObstacleForceConfig, sim: SimEntitiesProvider):
        """Initialize obstacle force computation.

        Args:
            config: Obstacle force configuration parameters.
            sim: Simulation entity provider with obstacle and pedestrian access.
        """
        self.config = config
        self.get_obstacles = sim.get_raw_obstacles
        self.get_peds = sim.peds.pos
        self._peds = sim.peds
        self.get_agent_radius = lambda: sim.peds.agent_radius
        self.get_obstacle_group_ends = lambda: getattr(
            getattr(sim, "env", None), "obstacle_group_ends", None
        )
        self._group_source = None
        self._grouped_obstacles: tuple[np.ndarray, np.ndarray] | None = None
        self._merge_source = None
        self._merged_obstacles = None
        if getattr(config, "law_version", None) == MERGED_COLLINEAR_SEGMENTS_V1:
            self._merge_at_load(self.get_obstacles())
        self._obstacle_force_applied = False

    def _merge_at_load(self, obstacles: np.ndarray) -> np.ndarray:
        """Cache the union for the loaded geometry and refresh after map replacement.

        Returns:
            The preprocessed segment array.
        """
        merged = self._merged_obstacles
        if merged is None or self._merge_source is not obstacles:
            merged = merge_collinear_segments(obstacles)
            self._merge_source = obstacles
            self._merged_obstacles = merged
        return merged

    def _grouped_geometry(self) -> tuple[np.ndarray, np.ndarray]:
        """Cache merged geometry until the map replaces its raw segment array.

        Returns:
            The merged segment array and cumulative wall group ends.
        """
        raw = self.get_obstacles()
        if self._grouped_obstacles is None or self._group_source is not raw:
            self._grouped_obstacles = group_physical_walls(raw, self.get_obstacle_group_ends())
            self._group_source = raw
        return self._grouped_obstacles

    def contact_segments(self) -> np.ndarray | None:
        """Select hard contact geometry only when enabled.

        Returns:
            The merged segment array or None for a force-only law.
        """
        options = self.config.grouped_wall or DEFAULT_GROUPED_WALL
        if (
            self.config.law_version == GROUPED_WALL_V1
            and options.project_contact
            and self.config.factor
        ):
            return self._grouped_geometry()[0]
        return None

    def __call__(self) -> np.ndarray:
        """Compute obstacle forces for each pedestrian.

        Returns:
            np.ndarray: Force vectors with shape (num_peds, 2).
        """

        positions = self.get_peds()
        options = self.config.grouped_wall or DEFAULT_GROUPED_WALL
        headings = None
        if self.config.law_version == GROUPED_WALL_V1 and options.side_weight < 1:
            headings = self._peds.goal() - positions
        return self.evaluate_at(positions, track_applied=True, headings=headings)

    def evaluate_at(
        self,
        ped_positions: np.ndarray,
        *,
        track_applied: bool = False,
        headings: np.ndarray | None = None,
    ) -> np.ndarray:
        """Evaluate this wall model at arbitrary positions in the loaded map.

        Returns:
            One force vector per query position.
        """
        forces = np.zeros((ped_positions.shape[0], 2))
        law_version = resolve_obstacle_force_law(getattr(self.config, "law_version", None))
        obstacles = self.get_obstacles()
        if len(obstacles) == 0:
            return forces

        factor = float(self.config.factor)
        sigma = self.config.sigma
        threshold = self.config.threshold
        agent_radius = self.get_agent_radius()

        if law_version == GROUPED_WALL_V1:
            if factor == 0.0:
                return forces
            options = self.config.grouped_wall or DEFAULT_GROUPED_WALL
            segments, group_ends = self._grouped_geometry()
            _grouped_wall_forces(
                forces,
                ped_positions,
                headings,
                segments,
                group_ends,
                agent_radius,
                options.amplitude,
                options.decay_m,
                options.cutoff_m,
                options.stiffness,
                options.side_weight,
                options.aggregation == "cap",
                options.kernel == "exponential",
                factor,
                threshold + agent_radius * sigma,
            )
            if track_applied and len(ped_positions):
                self._obstacle_force_applied = True
            return forces
        if law_version == LEGACY_SHIFTED_GRADIENT_V1:
            threshold = threshold + agent_radius * sigma
            all_obstacle_forces(forces, ped_positions, obstacles, threshold)
        elif law_version == MERGED_COLLINEAR_SEGMENTS_V1:
            threshold = threshold + agent_radius * sigma
            all_obstacle_forces(forces, ped_positions, self._merge_at_load(obstacles), threshold)
        elif law_version == NEAREST_WALL_POINT_V1:
            threshold = threshold + agent_radius * sigma
            all_nearest_wall_forces(forces, ped_positions, obstacles, threshold)
        elif law_version == CAPPED_SEGMENT_SUM_V1:
            threshold = threshold + agent_radius * sigma
            all_capped_wall_forces(forces, ped_positions, obstacles, threshold)
        elif law_version == HELBING_MOLNAR_1995_BORDER_V1:
            all_helbing_molnar_border_forces(
                forces, ped_positions, obstacles, self.get_obstacle_group_ends()
            )
        elif law_version in BODY_EDGE_EXPONENTIAL_LAW_VERSIONS:
            all_obstacle_forces_body_edge_exponential(
                forces, ped_positions, obstacles, agent_radius, law_version
            )
        else:
            threshold = threshold + agent_radius * sigma
            all_obstacle_forces_surface_distance_unit_normal(
                forces, ped_positions, obstacles, threshold
            )
        if track_applied and factor != 0.0 and ped_positions.shape[0] > 0:
            self._obstacle_force_applied = True
        return forces * factor

    def law_metadata(self) -> dict[str, object]:
        """Return the fast-pysf law and site conventions used by this force."""
        factor = float(getattr(self.config, "factor", 1.0))
        sigma = float(getattr(self.config, "sigma", 0.0))
        threshold = float(getattr(self.config, "threshold", 0.0))
        agent_radius = float(self.get_agent_radius())
        enabled = factor != 0.0
        law_version = resolve_obstacle_force_law(getattr(self.config, "law_version", None))
        if law_version in BODY_EDGE_EXPONENTIAL_LAW_VERSIONS:
            geometry_convention = (
                "all_nearby_distinct_surface_points"
                if law_version == BODY_EDGE_EXPONENTIAL_V3_MULTI_SEGMENT
                else "nearest_finite_segment_surface"
            )
            radius_convention = "physical_body_edge_clearance"
            parameters = {
                "factor": factor,
                "agent_radius": agent_radius,
                "amplitude_unscaled": BODY_EDGE_EXPONENTIAL_AMPLITUDE_UNSCALED,
                "amplitude_m_s2": factor * BODY_EDGE_EXPONENTIAL_AMPLITUDE_UNSCALED,
                "decay_m": BODY_EDGE_EXPONENTIAL_DECAY_M,
                "range_m": BODY_EDGE_EXPONENTIAL_RANGE_M,
                "distance_floor": OBSTACLE_FORCE_DISTANCE_FLOOR,
            }
            if law_version in (
                BODY_EDGE_EXPONENTIAL_V3_PHYSICAL_MARGIN,
                BODY_EDGE_EXPONENTIAL_V3_CONTACT_STIFF,
            ):
                parameters["contact_radius_margin_m"] = BODY_EDGE_EXPONENTIAL_PHYSICAL_MARGIN_M
            if law_version == BODY_EDGE_EXPONENTIAL_V3_CONTACT_STIFF:
                parameters.update(
                    {
                        "contact_bias_unscaled": BODY_EDGE_EXPONENTIAL_CONTACT_BIAS_UNSCALED,
                        "contact_bias_m_s2": factor * BODY_EDGE_EXPONENTIAL_CONTACT_BIAS_UNSCALED,
                        "contact_stiffness_unscaled_per_m": (
                            BODY_EDGE_EXPONENTIAL_CONTACT_STIFFNESS_UNSCALED_PER_M
                        ),
                        "contact_stiffness_m_s2_per_m": (
                            factor * BODY_EDGE_EXPONENTIAL_CONTACT_STIFFNESS_UNSCALED_PER_M
                        ),
                    }
                )
        elif law_version == GROUPED_WALL_V1:
            geometry_convention = "merged_nearest_point_per_physical_wall"
            radius_convention = "physical_body_edge_clearance"
            parameters = {
                **asdict(self.config.grouped_wall or DEFAULT_GROUPED_WALL),
                "agent_radius": agent_radius,
                "factor": factor,
                "effective_offset": threshold + agent_radius * sigma,
            }
        elif law_version == HELBING_MOLNAR_1995_BORDER_V1:
            geometry_convention = "nearest_finite_segment_point_per_border"
            radius_convention = "centre_to_border_distance"
            parameters = {
                "potential_scale_m2_s2": factor,
                "decay_m": HELBING_MOLNAR_1995_DECAY_M,
            }
        else:
            geometry_convention = "map_line_endpoints_orthogonal_vector"
            radius_convention = "threshold_plus_agent_radius_sigma"
            parameters = {
                "factor": factor,
                "sigma": sigma,
                "threshold": threshold,
                "agent_radius": agent_radius,
                "effective_offset": threshold + agent_radius * sigma,
                "distance_floor": OBSTACLE_FORCE_DISTANCE_FLOOR,
            }
            if law_version == MERGED_COLLINEAR_SEGMENTS_V1:
                geometry_convention = "collinear_segment_union"
                parameters["collinear_tolerance_m"] = COLLINEAR_TOLERANCE_M
            elif law_version == NEAREST_WALL_POINT_V1:
                geometry_convention = "nearest_finite_segment_point"
            elif law_version == CAPPED_SEGMENT_SUM_V1:
                geometry_convention = "segment_sum_capped_by_largest_term"
        return obstacle_force_law_metadata(
            getattr(self.config, "law_version", None),
            site="fast_pysf",
            geometry_convention=geometry_convention,
            radius_convention=radius_convention,
            enabled=enabled,
            applied=bool(getattr(self, "_obstacle_force_applied", False)),
            resolution_mode=getattr(self.config, "obstacle_force_law_resolution_mode", None),
            parameters=parameters,
        )


@njit(cache=True)
def _grouped_wall_forces(  # noqa: PLR0913 - scalar Numba kernel parameters
    out,
    points,
    headings,
    segments,
    group_ends,
    radius,
    amplitude,
    decay,
    cutoff,
    stiffness,
    side_weight,
    cap,
    exponential,
    legacy_factor,
    legacy_offset,
):
    """Sum or cap social repulsion. Keep the per-wall compression unweighted."""
    for i, point in enumerate(points):
        soft_x, soft_y, strongest = 0.0, 0.0, 0.0
        contact_x, contact_y = 0.0, 0.0
        heading_x, heading_y = 0.0, 0.0
        if headings is not None:
            heading_x, heading_y = headings[i]
        heading_norm = np.hypot(heading_x, heading_y)
        start = 0
        for end in group_ends:
            nearest_squared, dx, dy = np.inf, 0.0, 0.0
            for j in range(start, end):
                cx, cy = closest_point_on_segment(segments[j, :4], point)
                sx, sy = point[0] - cx, point[1] - cy
                distance_squared = sx * sx + sy * sy
                if distance_squared < nearest_squared:
                    nearest_squared, dx, dy = distance_squared, sx, sy
            start = end
            distance = np.sqrt(nearest_squared)
            if distance <= OBSTACLE_FORCE_DISTANCE_FLOOR:
                continue
            nx, ny = dx / distance, dy / distance
            clearance = distance - radius
            if exponential:
                strength = amplitude * max(
                    0.0, exp(-max(clearance, 0.0) / decay) - exp(-cutoff / decay)
                )
                compression = stiffness * max(0.0, -clearance)
                contact_x += compression * nx
                contact_y += compression * ny
            else:
                effective_distance = max(distance - legacy_offset, OBSTACLE_FORCE_DISTANCE_FLOOR)
                strength = legacy_factor * distance / effective_distance**4
            if heading_norm > 0:
                forward = max(0.0, -(heading_x * nx + heading_y * ny) / heading_norm)
                strength *= side_weight + (1.0 - side_weight) * forward
            strongest = max(strongest, strength)
            soft_x += strength * nx
            soft_y += strength * ny
        magnitude = np.hypot(soft_x, soft_y)
        scale = strongest / magnitude if cap and magnitude > strongest else 1.0
        out[i, 0] = scale * soft_x + contact_x
        out[i, 1] = scale * soft_y + contact_y


@njit(fastmath=True, nogil=True)
def all_obstacle_forces(
    out_forces: np.ndarray, ped_positions: np.ndarray, obstacles: np.ndarray, ped_radius: float
):
    """Populate `out_forces` with the total obstacle force applied to each pedestrian."""
    # Extract obstacle line segments and their orthogonal vectors
    obstacle_segments = obstacles[:, :4]
    ortho_vecs = obstacles[:, 4:]

    # Get the number of pedestrians and obstacles
    num_peds = ped_positions.shape[0]
    num_obstacles = obstacles.shape[0]

    # Iterate over each pedestrian
    for i in range(num_peds):
        ped_pos = ped_positions[i]  # Current pedestrian position

        # Iterate over each obstacle
        for j in range(num_obstacles):
            # Calculate the force exerted by the current obstacle
            force_x, force_y = obstacle_force(
                obstacle_segments[j], ortho_vecs[j], ped_pos, ped_radius
            )

            # Accumulate forces from all obstacles on the current pedestrian
            out_forces[i, 0] += force_x
            out_forces[i, 1] += force_y


@njit(nogil=True)
def all_obstacle_forces_surface_distance_unit_normal(
    out_forces: np.ndarray, ped_positions: np.ndarray, obstacles: np.ndarray, ped_radius: float
):
    """Populate ``out_forces`` with the opt-in unit-normal obstacle law.

    The obstacle endpoints and orthogonal-vector segment-selection convention are
    shared with :func:`all_obstacle_forces`; only the force direction normalization
    differs from the historical shifted-gradient law.
    """
    obstacle_segments = obstacles[:, :4]
    ortho_vecs = obstacles[:, 4:]
    num_peds = ped_positions.shape[0]
    num_obstacles = obstacles.shape[0]

    for i in range(num_peds):
        ped_pos = ped_positions[i]
        for j in range(num_obstacles):
            force_x, force_y = obstacle_force_surface_distance_unit_normal(
                obstacle_segments[j], ortho_vecs[j], ped_pos, ped_radius
            )
            out_forces[i, 0] += force_x
            out_forces[i, 1] += force_y


@njit(nogil=True)
def closest_point_on_segment(obstacle: Line2D, ped_pos: Point2D) -> tuple[float, float]:
    """Return the closest finite-segment surface point to ``ped_pos``."""
    x1, y1, x2, y2 = obstacle
    dx = x2 - x1
    dy = y2 - y1
    denom = dx * dx + dy * dy
    if denom == 0.0:
        return x1, y1
    t = ((ped_pos[0] - x1) * dx + (ped_pos[1] - y1) * dy) / denom
    if t < 0.0:
        t = 0.0
    elif t > 1.0:
        t = 1.0
    return x1 + t * dx, y1 + t * dy


@njit(nogil=True)
def _nearest_segment(obstacles, point, start, end):
    """Select the closest projection, keeping the first edge at equal distance.

    Returns:
        Segment index, squared distance and both displacement components.
    """
    best_index, best_distance = -1, np.inf
    best_dx, best_dy = 0.0, 0.0
    for index in range(start, end):
        x, y = closest_point_on_segment(obstacles[index, :4], point)
        dx, dy = point[0] - x, point[1] - y
        distance = dx * dx + dy * dy
        if distance < best_distance:
            best_index, best_distance = index, distance
            best_dx, best_dy = dx, dy
    return best_index, best_distance, best_dx, best_dy


@njit(nogil=True)
def all_nearest_wall_forces(out_forces, ped_positions, obstacles, offset):
    """Apply the legacy segment force at the globally nearest wall point."""
    for i, point in enumerate(ped_positions):
        index, _, _, _ = _nearest_segment(obstacles, point, 0, len(obstacles))
        if index >= 0:
            edge = obstacles[index]
            fx, fy = obstacle_force(edge[:4], edge[4:], point, offset)
            out_forces[i, 0], out_forces[i, 1] = fx, fy


@njit(nogil=True)
def all_capped_wall_forces(out_forces, ped_positions, obstacles, offset):
    """Cap the legacy vector sum's magnitude while preserving its direction."""
    for i, point in enumerate(ped_positions):
        fx, fy, largest = 0.0, 0.0, 0.0
        for edge in obstacles:
            dx, dy = obstacle_force(edge[:4], edge[4:], point, offset)
            fx += dx
            fy += dy
            largest = max(largest, np.hypot(dx, dy))
        magnitude = np.hypot(fx, fy)
        if magnitude > largest:
            scale = largest / magnitude
            fx *= scale
            fy *= scale
        out_forces[i, 0], out_forces[i, 1] = fx, fy


@njit(nogil=True)
def all_helbing_molnar_border_forces(out_forces, ped_positions, obstacles, group_ends):
    """Sum analytic gradients of U(d) = exp(-d/R), once per border."""
    group_count = len(obstacles) if group_ends is None else len(group_ends)
    decay = HELBING_MOLNAR_1995_DECAY_M
    for i, point in enumerate(ped_positions):
        start = 0
        for group in range(group_count):
            end = group + 1 if group_ends is None else group_ends[group]
            _, distance_squared, dx, dy = _nearest_segment(obstacles, point, start, end)
            distance = np.sqrt(distance_squared)
            if 0.0 < distance < np.inf:
                scale = exp(-distance / decay) / (decay * distance)
                out_forces[i, 0] += scale * dx
                out_forces[i, 1] += scale * dy
            start = end


@njit(nogil=True)
def body_edge_exponential_force(
    raw_distance: float,
    dx_to_surface: float,
    dy_to_surface: float,
    ped_radius: float,
    ortho_x: float = 0.0,
    ortho_y: float = 0.0,
    law_version: Any = BODY_EDGE_EXPONENTIAL_V3,
) -> tuple[float, float]:
    """Return the finite-range body-edge wall force before the config factor is applied."""
    if (
        not np.isfinite(raw_distance)
        or not np.isfinite(dx_to_surface)
        or not np.isfinite(dy_to_surface)
        or not np.isfinite(ped_radius)
    ):
        return 0.0, 0.0
    if (
        raw_distance <= OBSTACLE_FORCE_DISTANCE_FLOOR
        and law_version == BODY_EDGE_EXPONENTIAL_V3_RANGE_ONLY
    ):
        return 0.0, 0.0
    radius_margin = 0.0
    if law_version == BODY_EDGE_EXPONENTIAL_V3_PHYSICAL_MARGIN:
        radius_margin = BODY_EDGE_EXPONENTIAL_PHYSICAL_MARGIN_M
    elif law_version == BODY_EDGE_EXPONENTIAL_V3_CONTACT_STIFF:
        radius_margin = BODY_EDGE_EXPONENTIAL_PHYSICAL_MARGIN_M
    contact_radius = ped_radius + radius_margin
    clearance = raw_distance - contact_radius
    if clearance >= BODY_EDGE_EXPONENTIAL_RANGE_M:
        return 0.0, 0.0
    if raw_distance > OBSTACLE_FORCE_DISTANCE_FLOOR:
        normal_x = dx_to_surface / raw_distance
        normal_y = dy_to_surface / raw_distance
    else:
        normal_x = -ortho_x
        normal_y = -ortho_y
        normal_norm = euclid_dist(0.0, 0.0, normal_x, normal_y)
        if normal_norm <= OBSTACLE_FORCE_DISTANCE_FLOOR:
            return 0.0, 0.0
        normal_x /= normal_norm
        normal_y /= normal_norm
    strength = BODY_EDGE_EXPONENTIAL_AMPLITUDE_UNSCALED * (
        exp(-max(0.0, clearance) / BODY_EDGE_EXPONENTIAL_DECAY_M)
        - exp(-BODY_EDGE_EXPONENTIAL_RANGE_M / BODY_EDGE_EXPONENTIAL_DECAY_M)
    )
    if law_version == BODY_EDGE_EXPONENTIAL_V3_CONTACT_STIFF:
        penetration = max(0.0, -clearance)
        if penetration > 0.0:
            strength += (
                BODY_EDGE_EXPONENTIAL_CONTACT_BIAS_UNSCALED
                + BODY_EDGE_EXPONENTIAL_CONTACT_STIFFNESS_UNSCALED_PER_M * penetration
            )
    force_x = strength * normal_x
    force_y = strength * normal_y
    if not np.isfinite(force_x) or not np.isfinite(force_y):
        return 0.0, 0.0
    return force_x, force_y


@njit(nogil=True)
def obstacle_force_body_edge_exponential(
    obstacle: Line2D,
    ortho_vec: Point2D,
    ped_pos: Point2D,
    ped_radius: float,
    law_version: Any = BODY_EDGE_EXPONENTIAL_V3,
) -> tuple[float, float]:
    """Calculate the finite-range wall force for one segment.

    Returns:
        Unscaled finite-range force components.
    """
    if not (
        np.isfinite(obstacle[0])
        and np.isfinite(obstacle[1])
        and np.isfinite(obstacle[2])
        and np.isfinite(obstacle[3])
        and np.isfinite(ortho_vec[0])
        and np.isfinite(ortho_vec[1])
        and np.isfinite(ped_pos[0])
        and np.isfinite(ped_pos[1])
        and np.isfinite(ped_radius)
    ):
        return 0.0, 0.0
    closest_x, closest_y = closest_point_on_segment(obstacle, ped_pos)
    dx = ped_pos[0] - closest_x
    dy = ped_pos[1] - closest_y
    raw_distance = euclid_dist(ped_pos[0], ped_pos[1], closest_x, closest_y)
    return body_edge_exponential_force(
        raw_distance,
        dx,
        dy,
        ped_radius,
        ortho_vec[0],
        ortho_vec[1],
        law_version,
    )


@njit(nogil=True)
def all_obstacle_forces_body_edge_exponential(
    out_forces: np.ndarray,
    ped_positions: np.ndarray,
    obstacles: np.ndarray,
    ped_radius: float,
    law_version: Any = BODY_EDGE_EXPONENTIAL_V3,
):
    """Populate nearest-surface forces, or the named distinct-nearby-surfaces candidate."""
    if law_version == BODY_EDGE_EXPONENTIAL_V3_MULTI_SEGMENT:
        all_obstacle_forces_distinct_surface_points(
            out_forces, ped_positions, obstacles, ped_radius
        )
        return
    obstacle_segments = obstacles[:, :4]
    ortho_vecs = obstacles[:, 4:]
    num_peds = ped_positions.shape[0]
    num_obstacles = obstacles.shape[0]

    for i in range(num_peds):
        ped_pos = ped_positions[i]
        nearest_distance = np.inf
        nearest_dx = 0.0
        nearest_dy = 0.0
        nearest_ortho_x = 0.0
        nearest_ortho_y = 0.0
        for j in range(num_obstacles):
            closest_x, closest_y = closest_point_on_segment(obstacle_segments[j], ped_pos)
            dx = ped_pos[0] - closest_x
            dy = ped_pos[1] - closest_y
            raw_distance = euclid_dist(ped_pos[0], ped_pos[1], closest_x, closest_y)
            if raw_distance < nearest_distance:
                nearest_distance = raw_distance
                nearest_dx = dx
                nearest_dy = dy
                nearest_ortho_x = ortho_vecs[j, 0]
                nearest_ortho_y = ortho_vecs[j, 1]
        force_x, force_y = body_edge_exponential_force(
            nearest_distance,
            nearest_dx,
            nearest_dy,
            ped_radius,
            nearest_ortho_x,
            nearest_ortho_y,
            law_version,
        )
        out_forces[i, 0] += force_x
        out_forces[i, 1] += force_y


@njit(nogil=True)
def all_obstacle_forces_distinct_surface_points(
    out_forces: np.ndarray,
    ped_positions: np.ndarray,
    obstacles: np.ndarray,
    ped_radius: float,
):
    """Sum finite-range segments once per shared closest point (including corners)."""
    for i in range(ped_positions.shape[0]):
        point = ped_positions[i]
        accepted = np.empty((obstacles.shape[0], 2))
        count = 0
        for j in range(obstacles.shape[0]):
            edge = obstacles[j]
            if not np.all(np.isfinite(edge)):
                continue
            closest_x, closest_y = closest_point_on_segment(edge[:4], point)
            distance = euclid_dist(point[0], point[1], closest_x, closest_y)
            if not np.isfinite(distance) or distance - ped_radius >= BODY_EDGE_EXPONENTIAL_RANGE_M:
                continue
            duplicate = False
            for k in range(count):
                if (
                    euclid_dist(closest_x, closest_y, accepted[k, 0], accepted[k, 1])
                    <= OBSTACLE_FORCE_DISTANCE_FLOOR
                ):
                    duplicate = True
                    break
            if duplicate:
                continue
            accepted[count, 0] = closest_x
            accepted[count, 1] = closest_y
            count += 1
            fx, fy = body_edge_exponential_force(
                distance,
                point[0] - closest_x,
                point[1] - closest_y,
                ped_radius,
                edge[4],
                edge[5],
                BODY_EDGE_EXPONENTIAL_V3_MULTI_SEGMENT,
            )
            out_forces[i, 0] += fx
            out_forces[i, 1] += fy


@njit(fastmath=True, nogil=True)
def obstacle_force(
    obstacle: Line2D, ortho_vec: Point2D, ped_pos: Point2D, ped_radius: float
) -> tuple[float, float]:
    """
    Calculate the repulsive force exerted by an obstacle on a pedestrian.

    The force is calculated based on the distance from the pedestrian to the
    nearest point on the obstacle and the gradient of the potential field at
    that point. The potential field is inversely proportional to the square of
    the distance to the obstacle.

    Args:
        obstacle: A tuple representing the endpoints (x1, y1, x2, y2) of the
                  line segment that forms the obstacle.
        ortho_vec: A vector orthogonal to the pedestrian's direction of movement.
                   This vector is used to construct a line from the pedestrian's
                   position for intersection testing with the obstacle. The intersection
                   point determines the closest approach vector to the obstacle.
        ped_pos: The current position (x, y) of the pedestrian.
        ped_radius: The radius of the pedestrian (used for collision avoidance).

    Returns:
        A tuple (force_x, force_y) representing the x and y components of the
        repulsive force exerted by the obstacle on the pedestrian.

    Note:
        The ortho_vec parameter represents a direction perpendicular to the pedestrian's
        movement, not to the obstacle. It's used to compute geometric intersection points
        for determining the nearest obstacle location relative to the pedestrian's trajectory.
    """

    # Minimum distance to consider for collision calculations.
    coll_dist = 1e-5

    # Unpack obstacle endpoints and calculate orthogonal projection points.
    x1, y1, x2, y2 = obstacle
    (x3, y3), (x4, y4) = ped_pos, (ped_pos[0] + ortho_vec[0], ped_pos[1] + ortho_vec[1])

    # Case 1: Obstacle is a single point (no length).
    if (x1, y1) == (x2, y2):
        obst_dist = max(euclid_dist(ped_pos[0], ped_pos[1], x1, y1) - ped_radius, coll_dist)
        dx_obst_dist, dy_obst_dist = der_euclid_dist(ped_pos, (x1, y1), obst_dist)
        return potential_field_force(obst_dist, dx_obst_dist, dy_obst_dist)

    # Calculate intersection of orthogonal projection with obstacle line.
    num = (x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)
    den = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    t = num / den
    ortho_hit = 0 <= t <= 1  # Check if intersection is within segment bounds.

    # Case 2: Orthogonal projection does not hit within the obstacle segment.
    if not ortho_hit:
        d1 = euclid_dist(ped_pos[0], ped_pos[1], x1, y1)
        d2 = euclid_dist(ped_pos[0], ped_pos[1], x2, y2)
        obst_dist = max(min(d1, d2) - ped_radius, coll_dist)
        closer_obst_bound = (x1, y1) if d1 < d2 else (x2, y2)
        dx_obst_dist, dy_obst_dist = der_euclid_dist(ped_pos, closer_obst_bound, obst_dist)
        return potential_field_force(obst_dist, dx_obst_dist, dy_obst_dist)

    # Case 1: Orthogonal projection hits within the obstacle segment.
    cross_x, cross_y = x1 + t * (x2 - x1), y1 + t * (y2 - y1)
    obst_dist = max(euclid_dist(ped_pos[0], ped_pos[1], cross_x, cross_y) - ped_radius, coll_dist)
    # Compute derivatives of the intersection point with respect to ped_pos.
    dx3_cross_x = (y4 - y3) / den * (x2 - x1)
    dx3_cross_y = (y4 - y3) / den * (y2 - y1)
    dy3_cross_x = (x3 - x4) / den * (x2 - x1)
    dy3_cross_y = (x3 - x4) / den * (y2 - y1)
    # Compute derivatives of the obstacle distance with respect to ped_pos.
    dx_obst_dist = (
        (cross_x - ped_pos[0]) * (dx3_cross_x - 1) + (cross_y - ped_pos[1]) * dx3_cross_y
    ) / obst_dist
    dy_obst_dist = (
        (cross_x - ped_pos[0]) * dy3_cross_x + (cross_y - ped_pos[1]) * (dy3_cross_y - 1)
    ) / obst_dist
    return potential_field_force(obst_dist, dx_obst_dist, dy_obst_dist)


@njit(nogil=True)
def surface_distance_unit_normal_force(
    raw_distance: float, dx_to_surface: float, dy_to_surface: float, ped_radius: float
) -> tuple[float, float]:
    """Compute the corrected inverse-cubic force from a raw surface normal.

    ``ped_radius`` is the site-specific effective offset passed by the caller.
    At an exactly coincident point the unit normal is undefined, so the force is
    explicitly zero; positive near-contact distances remain finite because the
    same collision-distance floor is retained.

    Returns:
        tuple[float, float]: Corrected repulsive force components.
    """
    if (
        not np.isfinite(raw_distance)
        or not np.isfinite(dx_to_surface)
        or not np.isfinite(dy_to_surface)
        or not np.isfinite(ped_radius)
        or raw_distance <= 0.0
    ):
        return 0.0, 0.0
    obst_dist = max(raw_distance - ped_radius, OBSTACLE_FORCE_DISTANCE_FLOOR)
    if not np.isfinite(obst_dist):
        return 0.0, 0.0
    der_potential = 1 / pow(obst_dist, 3)
    normal_x = dx_to_surface / raw_distance
    normal_y = dy_to_surface / raw_distance
    force_x = der_potential * normal_x
    force_y = der_potential * normal_y
    if not np.isfinite(force_x) or not np.isfinite(force_y):
        return 0.0, 0.0
    return force_x, force_y


@njit(nogil=True)
def obstacle_force_surface_distance_unit_normal(
    obstacle: Line2D, ortho_vec: Point2D, ped_pos: Point2D, ped_radius: float
) -> tuple[float, float]:
    """Calculate the corrected surface-distance/unit-normal obstacle force.

    The point, endpoint, and orthogonal-projection segment branches intentionally
    mirror :func:`obstacle_force`.  The distance offset is applied only to the
    potential magnitude; direction is the unit vector from the selected obstacle
    surface point to the pedestrian position.

    Returns:
        tuple[float, float]: Corrected repulsive force components.
    """
    x1, y1, x2, y2 = obstacle
    (x3, y3), (x4, y4) = ped_pos, (ped_pos[0] + ortho_vec[0], ped_pos[1] + ortho_vec[1])
    if not (
        np.isfinite(x1)
        and np.isfinite(y1)
        and np.isfinite(x2)
        and np.isfinite(y2)
        and np.isfinite(ortho_vec[0])
        and np.isfinite(ortho_vec[1])
        and np.isfinite(ped_pos[0])
        and np.isfinite(ped_pos[1])
        and np.isfinite(ped_radius)
    ):
        return 0.0, 0.0

    if (x1, y1) == (x2, y2):
        raw_distance = euclid_dist(ped_pos[0], ped_pos[1], x1, y1)
        return surface_distance_unit_normal_force(
            raw_distance, ped_pos[0] - x1, ped_pos[1] - y1, ped_radius
        )

    num = (x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)
    den = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if den == 0.0:
        ortho_hit = False
        t = 0.0
    else:
        t = num / den
        ortho_hit = 0 <= t <= 1

    if not ortho_hit:
        d1 = euclid_dist(ped_pos[0], ped_pos[1], x1, y1)
        d2 = euclid_dist(ped_pos[0], ped_pos[1], x2, y2)
        if d1 < d2:
            bound_x, bound_y = x1, y1
            raw_distance = d1
        else:
            bound_x, bound_y = x2, y2
            raw_distance = d2
        return surface_distance_unit_normal_force(
            raw_distance, ped_pos[0] - bound_x, ped_pos[1] - bound_y, ped_radius
        )

    cross_x, cross_y = x1 + t * (x2 - x1), y1 + t * (y2 - y1)
    raw_distance = euclid_dist(ped_pos[0], ped_pos[1], cross_x, cross_y)
    return surface_distance_unit_normal_force(
        raw_distance, ped_pos[0] - cross_x, ped_pos[1] - cross_y, ped_radius
    )


def obstacle_force_for_law(
    obstacle: Line2D,
    ortho_vec: Point2D,
    ped_pos: Point2D,
    ped_radius: float,
    law_version: Any = None,
) -> tuple[float, float]:
    """Dispatch one obstacle force while preserving the unversioned legacy path.

    Returns:
        tuple[float, float]: Force components from the selected law.
    """
    resolved = resolve_obstacle_force_law(law_version)
    if resolved in MAP_WALL_LAW_VERSIONS:
        raise ValueError(f"{resolved} requires the pedestrian simulator wall-force path")
    if resolved == LEGACY_SHIFTED_GRADIENT_V1:
        return obstacle_force(obstacle, ortho_vec, ped_pos, ped_radius)
    if resolved in BODY_EDGE_EXPONENTIAL_LAW_VERSIONS:
        return obstacle_force_body_edge_exponential(
            obstacle, ortho_vec, ped_pos, ped_radius, resolved
        )
    return obstacle_force_surface_distance_unit_normal(obstacle, ortho_vec, ped_pos, ped_radius)


def all_obstacle_forces_for_law(
    out_forces: np.ndarray,
    ped_positions: np.ndarray,
    obstacles: np.ndarray,
    ped_radius: float,
    law_version: Any = None,
) -> None:
    """Dispatch batched obstacle forces by explicit law identifier."""
    resolved = resolve_obstacle_force_law(law_version)
    if resolved in MAP_WALL_LAW_VERSIONS:
        raise ValueError(f"{resolved} requires the pedestrian simulator wall-force path")
    if resolved == LEGACY_SHIFTED_GRADIENT_V1:
        all_obstacle_forces(out_forces, ped_positions, obstacles, ped_radius)
    elif resolved in BODY_EDGE_EXPONENTIAL_LAW_VERSIONS:
        all_obstacle_forces_body_edge_exponential(
            out_forces, ped_positions, obstacles, ped_radius, resolved
        )
    else:
        all_obstacle_forces_surface_distance_unit_normal(
            out_forces, ped_positions, obstacles, ped_radius
        )


def surface_distance_unit_normal_force_vectors(
    relative_positions: np.ndarray,
    effective_offsets: np.ndarray | float,
) -> np.ndarray:
    """Evaluate corrected point-obstacle forces for a vectorized runtime site.

    Args:
        relative_positions: Rows of ``pedestrian_position - obstacle_center``.
        effective_offsets: Per-obstacle offset, including the site's radius terms.

    Returns:
        Unscaled force rows with one vector per obstacle. Coincident or non-finite
        rows are returned as zero vectors.
    """
    positions = np.asarray(relative_positions, dtype=float)
    if positions.ndim != 2 or positions.shape[1] != 2:
        raise ValueError("relative_positions must have shape (N, 2)")

    raw_distances = np.linalg.norm(positions, axis=1)
    offsets = np.asarray(effective_offsets, dtype=float)
    if offsets.ndim == 0:
        offsets = np.full(raw_distances.shape, float(offsets), dtype=float)
    else:
        offsets = offsets.reshape(-1)
    if offsets.shape != raw_distances.shape:
        raise ValueError("effective_offsets must be scalar or have one value per position")

    surface_distances = np.maximum(
        raw_distances - offsets,
        OBSTACLE_FORCE_DISTANCE_FLOOR,
    )
    valid = (
        np.isfinite(positions).all(axis=1)
        & np.isfinite(raw_distances)
        & np.isfinite(offsets)
        & (raw_distances > 0.0)
        & np.isfinite(surface_distances)
    )
    forces = np.zeros_like(positions, dtype=float)
    if np.any(valid):
        normal = positions[valid] / raw_distances[valid, np.newaxis]
        forces[valid] = normal / surface_distances[valid, np.newaxis] ** 3
    return forces


@njit(fastmath=True)
def potential_field_force(
    obst_dist: float, dx_obst_dist: float, dy_obst_dist: float
) -> tuple[float, float]:
    """Compute repulsive obstacle force from distance derivatives.

    Args:
        obst_dist: Distance from pedestrian to obstacle (must be positive).
        dx_obst_dist: Partial derivative of obstacle distance with respect to x.
        dy_obst_dist: Partial derivative of obstacle distance with respect to y.

    Returns:
        tuple[float, float]: Obstacle force components `(force_x, force_y)`.
    """
    der_potential = 1 / pow(obst_dist, 3)
    return der_potential * dx_obst_dist, der_potential * dy_obst_dist


@njit(fastmath=True)
def euclid_dist(x1: float, y1: float, x2: float, y2: float) -> float:
    """Compute Euclidean distance between two 2D points.

    Args:
        x1: X coordinate of the first point.
        y1: Y coordinate of the first point.
        x2: X coordinate of the second point.
        y2: Y coordinate of the second point.

    Returns:
        float: Euclidean distance between `(x1, y1)` and `(x2, y2)`.
    """
    return pow(pow(x2 - x1, 2) + pow(y2 - y1, 2), 0.5)


@njit(fastmath=True)
def euclid_dist_sq(x1: float, y1: float, x2: float, y2: float) -> float:
    """Compute squared Euclidean distance between two 2D points.

    Args:
        x1: X coordinate of the first point.
        y1: Y coordinate of the first point.
        x2: X coordinate of the second point.
        y2: Y coordinate of the second point.

    Returns:
        float: Squared Euclidean distance between `(x1, y1)` and `(x2, y2)`.
    """
    return pow(x2 - x1, 2) + pow(y2 - y1, 2)


@njit(fastmath=True)
def der_euclid_dist(p1: Point2D, p2: Point2D, distance: float) -> tuple[float, float]:
    # info: distance is an expensive operation and therefore pre-computed
    """Compute gradient of Euclidean distance with respect to `p1`.

    Args:
        p1: Reference point `(x, y)` for differentiation.
        p2: Target point `(x, y)`.
        distance: Precomputed `||p1 - p2||` (must be positive).

    Returns:
        tuple[float, float]: Partial derivatives `(d_dist/dx1, d_dist/dy1)`.
    """
    dx1_dist = (p1[0] - p2[0]) / distance
    dy1_dist = (p1[1] - p2[1]) / distance
    return dx1_dist, dy1_dist


class GroupCoherenceForceAlt:
    """
    Alternative group coherence force as specified in pedsim_ros
    This class represents the computation of an alternative model for the group
    coherence force, which is a social force that aims to keep the members of a
    group together.
    """

    def __init__(self, config: GroupCoherenceForceConfig, peds: PedState):
        """
        Initialize the GroupCoherenceForceAlt object.

        :param config: An instance of GroupCoherenceForceConfig containing the
            configuration parameters for the coherence force.
        :param peds: An instance of PedState representing the state
            (position, velocity, etc.) of all pedestrians.
        """
        # Store the pedestrian states which includes positions and velocities.
        self.peds = peds

        # Store the configuration for calculating coherence forces.
        self.config = config

    def __call__(self) -> np.ndarray:
        """Compute alternative group-coherence forces for all pedestrians.

        For each group, this method computes vectors from members to the group
        centroid and applies a tanh-based softening that depends on distance to
        the centroid and group size. If no groups are present, a zero force
        matrix is returned.

        Returns:
            np.ndarray: Force vectors with shape (num_peds, 2), scaled by the
            coherence-force factor.
        """
        ped_count = self.peds.size()
        forces = np.zeros((ped_count, 2))

        # If no groups exist within the pedestrian data, return the initialized zero-forces array.
        if not self.peds.has_group():
            return forces

        ped_positions = self.peds.pos()
        ped_groups = self.peds.groups
        config_factor = self.config.factor

        # Iterate over groups of pedestrians to calculate coherence forces.
        for group in ped_groups:
            # Set the threshold based on the number of members in the group.
            threshold = (len(group) - 1) / 2

            # Extract the positions of all members in the current group.
            member_pos = ped_positions[group, :]

            # Continue to the next group if the current one has no members.
            if len(member_pos) == 0:
                continue

            # Compute the centroid (center of mass) for the group's positions.
            com = centroid(member_pos)

            # Calculate the vector from individual members to the centroid.
            force_vec = com - member_pos

            # Compute the norms (magnitudes) of those vectors.
            norms = np.linalg.norm(force_vec, axis=1)

            # Apply a softening factor based on the distance from the centroid, using
            # hyperbolic tangent.
            softened_factor = (np.tanh(norms - threshold) + 1) / 2

            # Calculate the actual forces applying the softening factor to the force vectors.
            forces[group, :] += (force_vec.T * softened_factor).T

        # Return the calculated forces scaled by the factor defined in the configuration.
        return forces * config_factor


class GroupRepulsiveForce:
    """
    A class representing the computation of group repulsive force which is a social force
    that models the repulsive interaction among different members within a group of pedestrians.
    """

    def __init__(self, config: GroupReplusiveForceConfig, peds: PedState):
        """
        :param config: An instance of GroupReplusiveForceConfig containing configuration parameters for the repulsive force.
        :param peds: An instance of PedState representing the state (position, velocity, etc.) of all pedestrians.
        """
        self.config = config
        self.peds = peds

    def __call__(self) -> np.ndarray:
        """Compute intra-group repulsive forces for all pedestrians.

        For each group, this method computes pairwise relative position vectors
        between members, keeps only neighbors within the configured distance
        threshold, and sums the remaining vectors per pedestrian. If no groups
        are present, a zero force matrix is returned.

        Returns:
            np.ndarray: Force vectors with shape (num_peds, 2), scaled by the
            repulsive-force factor.
        """
        threshold = self.config.threshold
        # Initialize a zero np.array to store repulsive forces for each pedestrian.
        forces = np.zeros((self.peds.size(), 2))

        # If no groups exist in the pedestrian dataset, return the zero-initialized forces array.
        if not self.peds.has_group():
            return forces

        # Iterate over groups of pedestrians.
        for group in self.peds.groups:
            # Skip processing for empty groups.
            if not group:
                continue

            member_pos = self.peds.pos()[group, :]

            forces[group, :] += group_repulsive_force(member_pos, threshold)

        # Multiply the forces by a scaling factor from the configuration and return the result.
        return forces * self.config.factor


@njit(fastmath=True, nogil=True)
def group_repulsive_force(member_pos: np.ndarray, threshold: float) -> np.ndarray:
    """Compute intra-group repulsive forces for one pedestrian group.

    Args:
        member_pos: Group member positions with shape ``(N, 2)``.
        threshold: Maximum pairwise distance contributing to the force.

    Returns:
        np.ndarray: Per-member force vectors with shape ``(N, 2)``.
    """
    size = member_pos.shape[0]
    forces = np.zeros((size, 2))
    threshold_sq = threshold * threshold
    for ped_idx in range(size):
        for other_idx in range(size):
            if ped_idx == other_idx:
                continue
            diff_x = member_pos[ped_idx, 0] - member_pos[other_idx, 0]
            diff_y = member_pos[ped_idx, 1] - member_pos[other_idx, 1]
            dist_sq = diff_x**2 + diff_y**2
            if dist_sq <= threshold_sq:
                forces[ped_idx, 0] += diff_x
                forces[ped_idx, 1] += diff_y
    return forces


class GroupGazeForceAlt:
    """
    Group gaze force
    A class representing the alternative method to compute group gaze force which is
    a social force that models the interaction within a group of pedestrians.
    """

    def __init__(self, config: GroupGazeForceConfig, peds: PedState):
        """
        :param config: An instance of GroupGazeForceConfig containing
            configuration parameters.
        :param peds: An instance of PedState representing the state of all pedestrians.
        """
        self.config = config
        self.peds = peds

    def __call__(self) -> np.ndarray:
        """Calculate group gaze forces for all pedestrian groups.

        Returns:
            np.ndarray: Force vectors with shape (num_peds, 2).
        """
        # Initialize a zero matrix for the forces with dimensions equal to the
        # number of pedestrians by 2 (for x and y components).
        forces = np.zeros((self.peds.size(), 2))

        # If there are no groups, return the zero-initialized forces array.
        if not self.peds.has_group():
            return forces

        ped_positions = self.peds.pos()
        # Calculate desired directions and distances for the group gaze force.
        directions, dist = desired_directions(self.peds.state)

        # Iterate over each group in the pedestrian groups.
        for group in self.peds.groups:
            group_size = len(group)
            # If the group size is less than or equal to 1, skip this group as it does
            # not exert group force.
            if group_size <= 1:
                continue
            # Compute the group gaze force for the current group and assign it to the forces array.
            forces[group, :] = group_gaze_force(
                ped_positions[group, :], directions[group, :], dist[group]
            )

        return forces * self.config.factor


@njit(fastmath=True, nogil=True)
def group_gaze_force(
    member_pos: np.ndarray, member_directions: np.ndarray, member_dist: np.ndarray
) -> np.ndarray:
    """
    Calculates the group gaze force for each member in a group.

    Args:
        member_pos (np.ndarray): Array of shape (group_size, 2) representing the positions of group members.
        member_directions (np.ndarray): Array of shape (group_size, 2) representing the walking directions of group members.
        member_dist (np.ndarray): Array of shape (group_size,) representing the distances between each member and their respective center of mass.

    Returns:
        np.ndarray: Array of shape (group_size, 2) representing the group gaze forces for each member.
    """
    # Determine the number of members in the group based on the array shape.
    group_size = member_pos.shape[0]

    # Initialize a zero array to store the output forces for each member, size
    # Nx2 for N members and 2D forces.
    out_forces = np.zeros((group_size, 2))

    # Iterate over all group members to calculate the force that each should experience.
    eps = 1e-6
    for i in range(group_size):
        # Calculate the center of mass of the other members excluding the current member.
        other_member_pos = member_pos[np.arange(group_size) != i, :2]
        mass_center_without_ped = centroid(other_member_pos)

        # Compute the relative vector pointing from the current member's position
        # to this center of mass.
        relative_com_x = mass_center_without_ped[0] - member_pos[i, 0]
        relative_com_y = mass_center_without_ped[1] - member_pos[i, 1]

        # Normalize this vector and get the distance to the center of mass.
        com_dir, com_dist = norm_vec((relative_com_x, relative_com_y))

        # Calculate the dot product between the pedestrian’s direction and the vector
        # pointing towards the center of mass. This will be used to determine
        # the alignment of the pedestrian's gaze with the group's common direction.
        ped_dir_x, ped_dir_y = member_directions[i]
        element_prod = ped_dir_x * com_dir[0] + ped_dir_y * com_dir[1]

        # Weigh the influence by the distance to the center of mass and the
        # aforementioned dot product, normalized by the member’s desired separation distance.
        dist = member_dist[i]
        if dist <= eps:
            continue
        factor = com_dist * element_prod / dist

        # Project the computed factor onto the pedestrian's direction to obtain
        # the force components.
        force_x, force_y = ped_dir_x * factor, ped_dir_y * factor

        # Assign the calculated force to the output array for the current member.
        out_forces[i, 0] = force_x
        out_forces[i, 1] = force_y

    # Return the array containing the forces to be applied to each group member.
    return out_forces


@njit
def vec_len_2d(vec_x: float, vec_y: float) -> float:
    """Compute the Euclidean length of a 2D vector.

    Args:
        vec_x: X component of the vector.
        vec_y: Y component of the vector.

    Returns:
        float: Vector magnitude ``sqrt(vec_x**2 + vec_y**2)``.
    """
    return (vec_x**2 + vec_y**2) ** 0.5


@njit(nogil=True)
def normalize(vecs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Normalize an (n, 2) array of vectors.

    Args:
        vecs: Array of vectors with shape (n, 2).

    Returns:
        tuple[np.ndarray, np.ndarray]: Unit vectors and their lengths.
    """
    num_vecs = vecs.shape[0]
    vec_lengths = np.zeros(num_vecs)
    unit_vecs = np.zeros((num_vecs, 2))

    for i, (vec_x, vec_y) in enumerate(vecs):
        vec_len = vec_len_2d(vec_x, vec_y)
        vec_lengths[i] = vec_len
        if vec_len > 0:
            unit_vecs[i] = vecs[i] / vec_len

    return unit_vecs, vec_lengths


@njit(nogil=True)
def desired_directions(state: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute desired directions and distances for each pedestrian.

    Args:
        state: Pedestrian state array.

    Returns:
        tuple[np.ndarray, np.ndarray]: Unit direction vectors and distances to goals.
    """
    destination_vectors = state[:, 4:6] - state[:, 0:2]
    directions, dist = normalize(destination_vectors)
    return directions, dist


@njit
def vec_diff(vecs: np.ndarray) -> np.ndarray:
    """Compute pairwise vector differences r_ab = r_a - r_b.

    Args:
        vecs: Array of vectors with shape (n, 2).

    Returns:
        np.ndarray: Pairwise difference array with shape (n, n, 2).
    """
    diff = np.expand_dims(vecs, 1) - np.expand_dims(vecs, 0)
    return diff


def each_diff(vecs: np.ndarray, keepdims=False) -> np.ndarray:
    """Compute pairwise differences and drop diagonal elements.

    Args:
        vecs: Array of vectors with shape (n, 2).
        keepdims: Whether to reshape to (n, n-1, 2).

    Returns:
        np.ndarray: Pairwise differences with diagonal removed.
    """
    diff = vec_diff(vecs)
    diff = diff[~np.eye(diff.shape[0], dtype=bool), :]
    if keepdims:
        diff = diff.reshape(vecs.shape[0], -1, vecs.shape[1])
    return diff


@njit(nogil=True)
def centroid(vecs: np.ndarray) -> tuple[float, float]:
    """
    Compute the centroid of a set of points in 2D space.

    The centroid is calculated as the arithmetic mean (average)
    of all the points. It is often referred to as the "center of gravity" or
    "geometric center" of a two-dimensional shape.

    Parameters:
    vecs (np.ndarray): An array of points where each point is represented as [x, y].

    Returns:
    Tuple[float, float]: A tuple containing the x and y coordinates of the centroid.
    """
    # Check if the array is empty
    if vecs.size == 0:
        raise ValueError("Input array is empty")

    # Determine the number of data points in the array
    num_datapoints = vecs.shape[0]

    # Initialize sums for x and y coordinates
    centroid_x, centroid_y = 0, 0

    # Sum up all x and y coordinates
    for x, y in vecs:
        centroid_x += x
        centroid_y += y

    # Divide by the number of points to get the average for each dimension
    centroid_x /= num_datapoints
    centroid_y /= num_datapoints

    # Return the centroid coordinates as a tuple
    return centroid_x, centroid_y
