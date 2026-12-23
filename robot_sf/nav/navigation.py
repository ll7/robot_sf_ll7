"""Route sampling and waypoint navigation helpers.

This module provides utilities to sample valid robot routes from a map definition and
to track progress along those routes during navigation.
"""

from collections.abc import Iterable
from dataclasses import dataclass, field
from math import atan2, dist, isfinite
from random import sample

import numpy as np
from loguru import logger
from shapely.geometry import Point, Polygon
from shapely.prepared import PreparedGeometry, prep

from robot_sf.common.types import Rect, Vec2D
from robot_sf.nav.free_space_sampling import sample_free_points_in_bounds
from robot_sf.nav.map_config import (
    GOAL_COMPLETION_POLICY_GOAL_ZONE_ENTRY_V1,
    GOAL_COMPLETION_POLICY_WAYPOINT_RADIUS_V1,
    ROBOT_GOAL_SAMPLING_FOOTPRINT_CLEARANCE_V1,
    ROBOT_GOAL_SAMPLING_FOOTPRINT_CLEARANCE_V2,
    MapDefinition,
    normalize_goal_completion_policy,
    normalize_robot_goal_sampling_policy,
)
from robot_sf.nav.spawn_clearance import ROBOT_GOAL_WALL_DISTANCE_M, robot_start_exclusions
from robot_sf.ped_npc.ped_zone import sample_zone
from robot_sf.planner.classic_global_planner import PlanningError
from robot_sf.planner.visibility_planner import PlanningFailedError

_PLANNER_RETRY_ATTEMPTS = 5
#: Candidate budget for clearance-aware robot start sampling before failing loudly.
_ROBOT_START_MAX_ATTEMPTS = 400
# Keep the corrected final-target rejection bounded and fail closed as starts do.
_ROBOT_GOAL_MAX_ATTEMPTS = 400
_DEGENERATE_SEGMENT_LENGTH_TOLERANCE = 1e-9
_DEGENERATE_SEGMENT_LENGTH_SQ_TOLERANCE = _DEGENERATE_SEGMENT_LENGTH_TOLERANCE**2


class SampledRoute(list[Vec2D]):
    """Concrete sampled route with explicit route-to-goal-zone provenance.

    The class intentionally remains a ``list`` subclass so existing planners and
    callers retain the historical route sequence API.  The additional attributes
    let the simulator bind the sampled route's final goal rectangle without
    guessing from coordinates (which is ambiguous for overlapping zones).
    """

    def __init__(
        self,
        waypoints: Iterable[Vec2D],
        *,
        spawn_id: int | None,
        goal_id: int | None,
        goal_zone: Rect | None,
    ) -> None:
        """Initialize a list-compatible route with its source-zone binding.

        Args:
            waypoints: Ordered route points exposed through the legacy list API.
            spawn_id: Source spawn-zone identifier, when available.
            goal_id: Source goal-zone identifier, when available.
            goal_zone: Polygon bound to the source route's goal.
        """
        super().__init__(waypoints)
        self.spawn_id = spawn_id
        self.goal_id = goal_id
        self.goal_zone = goal_zone


GOAL_ZONE_TARGET_TOLERANCE_M = 0.20
"""Planner-neutral arrival radius around the sampled target for ``goal_zone_entry_v1``."""


def _validate_goal_zone(goal_zone: Rect | None) -> Rect | None:
    """Validate a route goal zone before it is used as a success predicate.

    Returns:
        Rect | None: The normalized finite zone, or ``None`` when unset.

    Raises:
        ValueError: If the zone is malformed, non-finite, or degenerate.
    """
    if goal_zone is None:
        return None
    try:
        points = tuple((float(x), float(y)) for x, y in goal_zone)
    except (TypeError, ValueError) as exc:
        raise ValueError("goal_zone must contain finite (x, y) points") from exc
    if len(points) != 3 or not all(isfinite(x) and isfinite(y) for x, y in points):
        raise ValueError("goal_zone must contain exactly three finite (x, y) points")
    polygon = Polygon(points)
    if polygon.is_empty or not polygon.is_valid or polygon.area <= 0.0:
        raise ValueError("goal_zone must be a valid non-empty polygon")
    return points


def _goal_zone_polygon(goal_zone: Rect) -> Polygon:
    """Build the rectangle represented by a three-corner ``Rect`` value.

    Returns:
        Polygon: Shapely polygon covering the full implied rectangle.
    """
    first, second, third = goal_zone
    fourth = (first[0] + third[0] - second[0], first[1] + third[1] - second[1])
    return Polygon((first, second, third, fourth))


@dataclass(frozen=True)
class NavigationSettings:
    """Settings for route sampling behavior in navigation utilities."""

    waypoint_noise_enabled: bool = False
    waypoint_noise_std: float = 0.0

    def __post_init__(self) -> None:
        """Validate waypoint-noise configuration values."""
        if self.waypoint_noise_std < 0:
            raise ValueError("waypoint_noise_std must be >= 0.0")


def _resolve_navigation_settings(map_def: MapDefinition) -> NavigationSettings:
    """Resolve navigation settings from map metadata with safe defaults.

    Returns:
        NavigationSettings: Effective settings for route sampling.
    """
    configured = getattr(map_def, "_navigation_settings", None)
    if isinstance(configured, NavigationSettings):
        return configured
    return NavigationSettings()


def _apply_waypoint_noise(
    waypoints: list[Vec2D],
    *,
    settings: NavigationSettings,
) -> list[Vec2D]:
    """Apply Gaussian noise to intermediate waypoints when enabled.

    Returns:
        list[Vec2D]: New waypoint list with optional noise on intermediate points.
    """
    if not settings.waypoint_noise_enabled or settings.waypoint_noise_std <= 0.0:
        return list(waypoints)
    if not waypoints:
        return []
    waypoints_array = np.asarray(waypoints, dtype=float)
    noise = np.random.normal(0.0, settings.waypoint_noise_std, size=waypoints_array.shape)
    return [tuple(point) for point in (waypoints_array + noise)]


def _first_point_at_distance_on_segment(
    center: np.ndarray,
    segment_start: np.ndarray,
    segment_end: np.ndarray,
    target_distance: float,
) -> np.ndarray | None:
    """Return the earliest point on a segment at the requested distance from a center.

    Returns:
        np.ndarray | None: First point on the segment whose distance from ``center`` is
        ``target_distance``, or ``None`` when the segment never exits the circle.
    """
    segment = segment_end - segment_start
    segment_length_sq = float(np.dot(segment, segment))
    if segment_length_sq <= _DEGENERATE_SEGMENT_LENGTH_SQ_TOLERANCE:
        return None

    target_distance_sq = target_distance * target_distance
    start_offset = segment_start - center
    start_distance_sq = float(np.dot(start_offset, start_offset))
    if start_distance_sq >= target_distance_sq:
        return segment_start.copy()

    end_offset = segment_end - center
    end_distance_sq = float(np.dot(end_offset, end_offset))
    if end_distance_sq < target_distance_sq:
        return None

    quadratic_b = 2.0 * float(np.dot(start_offset, segment))
    quadratic_c = start_distance_sq - target_distance_sq
    discriminant = quadratic_b * quadratic_b - 4.0 * segment_length_sq * quadratic_c
    if discriminant < 0.0:
        if discriminant > -1e-9:
            discriminant = 0.0
        else:
            return None

    sqrt_discriminant = float(np.sqrt(discriminant))
    denominator = 2.0 * segment_length_sq
    for root in sorted(
        (
            (-quadratic_b - sqrt_discriminant) / denominator,
            (-quadratic_b + sqrt_discriminant) / denominator,
        )
    ):
        if -1e-9 <= root <= 1.0 + 1e-9:
            clamped_root = min(max(root, 0.0), 1.0)
            return segment_start + clamped_root * segment
    return None


def _as_vec2d(point: np.ndarray) -> Vec2D:
    """Convert a numpy point to the project Vec2D tuple type.

    Returns:
        Vec2D: Point as a plain ``(x, y)`` tuple.
    """
    return (float(point[0]), float(point[1]))


def _resolve_spawn_handoff_route(
    route: list[Vec2D],
    *,
    start_pos: Vec2D,
    proximity_threshold: float,
) -> list[Vec2D]:
    """Push the initial local target forward along the route when spawn starts too close.

    The sampled robot spawn can land inside the completion radius of the nominal first
    waypoint. In that case, use the earliest point on the route polyline that lies just
    outside the completion radius so local planners receive a meaningful initial target
    instead of instantly skipping waypoint 0 or backtracking toward it.

    Returns:
        list[Vec2D]: Route with an adjusted first handoff target when needed.
    """
    if len(route) < 2 or proximity_threshold <= 0.0:
        return list(route)

    start = np.asarray(start_pos, dtype=float)
    first_waypoint = np.asarray(route[0], dtype=float)
    if float(np.linalg.norm(first_waypoint - start)) > proximity_threshold:
        return list(route)

    target_distance = float(proximity_threshold) + 1e-6
    route_points = [np.asarray(point, dtype=float) for point in route]

    for segment_index in range(len(route_points) - 1):
        segment_start = route_points[segment_index]
        segment_end = route_points[segment_index + 1]
        handoff_target = _first_point_at_distance_on_segment(
            start,
            segment_start,
            segment_end,
            target_distance,
        )
        if handoff_target is None:
            continue

        resolved = [_as_vec2d(handoff_target)]
        resolved.extend(route[segment_index + 1 :])
        if len(resolved) >= 2 and dist(resolved[0], resolved[1]) <= 1e-9:
            return resolved[1:]
        return resolved

    return list(route)


def _select_spawn_id(map_def: MapDefinition, spawn_id: int | None) -> int:
    """Pick a spawn id, falling back to first available or zero.

    Returns:
        int: Selected spawn identifier.
    """
    if spawn_id is not None:
        return spawn_id
    available_spawns = list(map_def.robot_routes_by_spawn_id.keys())
    return sample(available_spawns, k=1)[0] if available_spawns else 0


def _sample_start_goal_global(
    bounds: tuple[float, float, float, float],
    obstacles: list[PreparedGeometry],
    attempt: int,
) -> tuple[Vec2D, Vec2D] | None:
    """Sample start/goal from free space; return None on failure.

    Returns:
        tuple[Vec2D, Vec2D] | None: Sampled start and goal or None when sampling fails.
    """
    try:
        start, goal = sample_free_points_in_bounds(bounds, 2, obstacle_polygons=obstacles)
    except RuntimeError as exc:
        logger.warning(
            "Global sampling failed on attempt {attempt}: {err}",
            attempt=attempt,
            err=exc,
        )
        return None
    if dist(start, goal) < 1e-9:
        logger.warning(
            "Global sampling produced identical start/goal on attempt {attempt}; resampling.",
            attempt=attempt,
        )
        return None
    return start, goal


def _sample_robot_start(
    spawn_zone,
    obstacles: list[PreparedGeometry],
    start_exclusions: list[PreparedGeometry] | None,
) -> Vec2D:
    """Sample one robot start, keeping the robot footprint clear of walls when requested.

    The draws match the legacy unconstrained call; only candidates whose footprint would
    touch a wall or map bound are skipped, so previously valid starts are unchanged.

    Returns:
        Vec2D: The sampled robot start.

    Raises:
        RuntimeError: When no clearance-valid start exists in the spawn zone.
    """
    if not start_exclusions:
        return sample_zone(spawn_zone, 1, obstacle_polygons=obstacles)[0]
    try:
        return sample_zone(
            spawn_zone,
            1,
            obstacle_polygons=obstacles,
            max_attempts_per_point=_ROBOT_START_MAX_ATTEMPTS,
            exclusions=start_exclusions,
        )[0]
    except RuntimeError as exc:
        raise RuntimeError(
            f"No robot start with wall clearance found in spawn zone {spawn_zone!r} after "
            f"{_ROBOT_START_MAX_ATTEMPTS} candidates; the zone lies within the robot radius "
            "plus margin of a wall or map bound (issue #9725). Fix the map spawn zone."
        ) from exc


def _sample_robot_goal(
    goal_zone,
    obstacles: list[PreparedGeometry],
    goal_exclusions: list[PreparedGeometry] | None,
    wall_exclusions: list[PreparedGeometry] | None = None,
) -> Vec2D:
    """Sample a final target under the selected versioned footprint policy.

    A target inside ``wall_exclusions`` is drawn again from a generator of its own, seeded by
    the rejected target. All other targets and every later random draw stay the same.

    Returns:
        Vec2D: A sampled target that satisfies the selected clearance rule.
    """
    if goal_exclusions is None:
        return sample_zone(goal_zone, 1, obstacle_polygons=obstacles)[0]
    try:
        goal = sample_zone(
            goal_zone,
            1,
            obstacle_polygons=obstacles,
            max_attempts_per_point=_ROBOT_GOAL_MAX_ATTEMPTS,
            exclusions=goal_exclusions,
        )[0]
        if not any(blocked.intersects(Point(goal)) for blocked in wall_exclusions or []):
            return goal
        return sample_zone(
            goal_zone,
            1,
            obstacle_polygons=obstacles,
            max_attempts_per_point=_ROBOT_GOAL_MAX_ATTEMPTS,
            exclusions=wall_exclusions,
            rng=np.random.default_rng(np.asarray(goal, dtype=np.float64).view(np.uint64)),
        )[0]
    except RuntimeError as exc:
        raise RuntimeError(
            f"No robot goal with wall clearance found in goal zone {goal_zone!r} after "
            f"{_ROBOT_GOAL_MAX_ATTEMPTS} candidates; fix the versioned goal zone "
            "or its map geometry (issue #9859)."
        ) from exc


def _sample_start_goal_from_routes(
    routes_for_spawn: list,
    obstacles: list[PreparedGeometry],
    start_exclusions: list[PreparedGeometry] | None = None,
    goal_exclusions: list[PreparedGeometry] | None = None,
    wall_exclusions: list[PreparedGeometry] | None = None,
) -> tuple[Vec2D, Vec2D, object]:
    """Sample start/goal from route spawn/goal zones.

    Returns:
        tuple[Vec2D, Vec2D, object]: Sampled start/goal points and their source route.
    """
    route_choice = sample(routes_for_spawn, k=1)[0]
    start = _sample_robot_start(route_choice.spawn_zone, obstacles, start_exclusions)
    goal = _sample_robot_goal(route_choice.goal_zone, obstacles, goal_exclusions, wall_exclusions)
    return start, goal, route_choice


def _plan_with_planner(
    map_def: MapDefinition,
    planner,
    spawn_id: int | None,
    global_sampling: bool,
    prepared_obstacles: list[PreparedGeometry],
    start_exclusions: list[PreparedGeometry] | None = None,
    goal_exclusions: list[PreparedGeometry] | None = None,
    wall_exclusions: list[PreparedGeometry] | None = None,
) -> tuple[SampledRoute | None, int]:
    """Attempt to plan using the configured planner; return route or None plus chosen spawn_id.

    Returns:
        tuple[SampledRoute | None, int]: Planned route (or None) and the spawn id used.
    """
    if not map_def.robot_routes_by_spawn_id and not global_sampling:
        msg = "Planner mode enabled but no robot routes are defined on the map."
        raise ValueError(msg)

    spawn_id = _select_spawn_id(map_def, spawn_id)
    routes_for_spawn = map_def.robot_routes_by_spawn_id.get(spawn_id, [])
    if not routes_for_spawn and not global_sampling:
        msg = f"Planner mode: no routes found for spawn_id={spawn_id}"
        raise ValueError(msg)
    if not routes_for_spawn and global_sampling:
        logger.warning(
            "Global sampling enabled but no predefined routes for spawn_id={spawn_id}; "
            "fallback routes will be unavailable.",
            spawn_id=spawn_id,
        )

    bounds = map_def.get_map_bounds()

    for attempt in range(_PLANNER_RETRY_ATTEMPTS):
        route_choice = None
        sampled = (
            _sample_start_goal_global(
                bounds,
                prepared_obstacles,
                attempt=attempt + 1,
            )
            if global_sampling
            else _sample_start_goal_from_routes(
                routes_for_spawn,
                prepared_obstacles,
                start_exclusions,
                goal_exclusions,
                wall_exclusions,
            )
        )
        if sampled is None:
            continue
        start, goal = sampled[:2]
        if len(sampled) == 3:
            route_choice = sampled[2]
        try:
            planned = planner.plan(start, goal)
        except (PlanningFailedError, PlanningError) as exc:
            start_fmt = f"({start[0]:.2f}, {start[1]:.2f})"
            goal_fmt = f"({goal[0]:.2f}, {goal[1]:.2f})"
            logger.warning(
                "Planner attempt {attempt}/{max_attempts} failed for spawn_id={spawn_id} "
                "start={start} goal={goal}: {err}",
                attempt=attempt + 1,
                max_attempts=_PLANNER_RETRY_ATTEMPTS,
                spawn_id=spawn_id,
                start=start_fmt,
                goal=goal_fmt,
                err=exc,
            )
            continue

        route = planned[0] if isinstance(planned, tuple) else planned
        logger.info(
            "Planner produced route with {n_waypoints} waypoints for spawn_id={spawn_id} "
            "on attempt {attempt}/{max_attempts}",
            n_waypoints=len(route),
            spawn_id=spawn_id,
            attempt=attempt + 1,
            max_attempts=_PLANNER_RETRY_ATTEMPTS,
        )
        return (
            SampledRoute(
                route,
                spawn_id=spawn_id,
                goal_id=getattr(route_choice, "goal_id", None),
                goal_zone=getattr(route_choice, "goal_zone", None),
            ),
            spawn_id,
        )

    logger.error(
        "Planner failed after {attempts} attempts for spawn_id={spawn_id}; "
        "falling back to predefined route.",
        attempts=_PLANNER_RETRY_ATTEMPTS,
        spawn_id=spawn_id,
    )
    if global_sampling and not map_def.robot_routes_by_spawn_id:
        raise PlanningError(
            "Planner failed with global sampling and no predefined routes available for fallback.",
        )
    return None, spawn_id


@dataclass
class RouteNavigator:
    """Tracks progress along an ordered list of waypoints.

    Attributes:
        waypoints: Ordered list of waypoints the robot must follow.
        waypoint_id: Index of the currently targeted waypoint.
        proximity_threshold: Distance tolerance for considering a waypoint reached.
        completion_policy: Versioned route-success definition.
        goal_zone: Goal polygon bound to the sampled route when using
            ``goal_zone_entry_v1``.
        pos: Latest known robot position.
        reached_waypoint: Whether the current waypoint was reached on the last update.
    """

    waypoints: list[Vec2D] = field(default_factory=list)
    waypoint_id: int = 0
    proximity_threshold: float = 1.0  # info: should be set to vehicle radius + goal radius
    pos: Vec2D = field(default=(0, 0))
    reached_waypoint: bool = False
    completion_policy: str = GOAL_COMPLETION_POLICY_WAYPOINT_RADIUS_V1
    goal_zone: Rect | None = None
    route_spawn_id: int | None = None
    route_goal_id: int | None = None
    require_final_waypoint: bool = False
    """Require ordered route progress before completion (pedestrian routes)."""

    def __post_init__(self) -> None:
        """Validate the versioned success policy and any initial goal binding."""
        self.completion_policy = normalize_goal_completion_policy(self.completion_policy)
        if self.completion_policy == GOAL_COMPLETION_POLICY_GOAL_ZONE_ENTRY_V1:
            self.goal_zone = _validate_goal_zone(self.goal_zone)
            if self.waypoints and self.goal_zone is None:
                raise ValueError("goal_zone_entry_v1 requires a goal_zone bound to the route")
        elif self.goal_zone is not None:
            # Historical waypoint-radius runs do not use a goal-zone predicate.  Some
            # generated-replay inputs carry a point-like placeholder in this metadata
            # field; retain valid bindings for diagnostics but ignore malformed legacy
            # values so the historical completion contract remains unchanged.
            try:
                self.goal_zone = _validate_goal_zone(self.goal_zone)
            except ValueError:
                self.goal_zone = None

    @property
    def uses_goal_zone_completion(self) -> bool:
        """Whether route completion is defined by entry into the bound goal zone."""
        return self.completion_policy == GOAL_COMPLETION_POLICY_GOAL_ZONE_ENTRY_V1

    def completion_metadata(self) -> dict[str, object]:
        """Return JSON-safe success-definition and route-binding metadata."""
        goal_zone = self.goal_zone
        return {
            "schema_version": "success_definition.v2",
            "policy": self.completion_policy,
            "criterion": (
                "goal_zone_entry_or_target_radius"
                if self.uses_goal_zone_completion
                else "waypoint_radius"
            ),
            "proximity_threshold_m": float(self.proximity_threshold),
            "target_tolerance_m": (
                GOAL_ZONE_TARGET_TOLERANCE_M if self.uses_goal_zone_completion else None
            ),
            "route_binding": {
                "spawn_id": self.route_spawn_id,
                "goal_id": self.route_goal_id,
                "goal_zone": (
                    [[float(x), float(y)] for x, y in goal_zone] if goal_zone is not None else None
                ),
            },
        }

    @property
    def reached_destination(self) -> bool:
        """Whether the route satisfies its configured success definition.

        Returns:
            bool: ``True`` when the configured completion predicate is satisfied.
        """
        if self.require_final_waypoint and self.waypoint_id < len(self.waypoints) - 1:
            return False
        if self.uses_goal_zone_completion:
            if not self.waypoints or self.goal_zone is None:
                return False
            # Entering the rectangle, or reaching the sampled target point within the
            # planner-neutral tolerance when that point lies near an edge (issue #10776).
            if dist(self.waypoints[-1], self.pos) <= GOAL_ZONE_TARGET_TOLERANCE_M:
                return True
            return bool(_goal_zone_polygon(self.goal_zone).covers(Point(self.pos)))
        return len(self.waypoints) == 0 or dist(self.waypoints[-1], self.pos) <= (
            self.proximity_threshold
        )

    @property
    def current_waypoint(self) -> Vec2D:
        """Current target waypoint.

        Returns:
            Vec2D: Current waypoint coordinates.
        """
        if not self.waypoints:
            raise ValueError("RouteNavigator has no waypoints; cannot fetch current waypoint.")
        return self.waypoints[self.waypoint_id]

    @property
    def next_waypoint(self) -> Vec2D | None:
        """Next waypoint, if it exists.

        Returns:
            Vec2D | None: Next waypoint coordinates, or ``None`` if at the end.
        """

        return (
            self.waypoints[self.waypoint_id + 1]
            if self.waypoint_id + 1 < len(self.waypoints)
            else None
        )

    @property
    def initial_orientation(self) -> float:
        """Initial heading from the first route segment.

        Returns:
            float: Orientation in radians.
        """

        if not self.waypoints:
            raise ValueError("RouteNavigator has no waypoints; cannot compute initial heading.")
        if len(self.waypoints) == 1:
            return atan2(
                self.waypoints[0][1] - self.pos[1],
                self.waypoints[0][0] - self.pos[0],
            )

        return atan2(
            self.waypoints[1][1] - self.waypoints[0][1],
            self.waypoints[1][0] - self.waypoints[0][0],
        )

    def update_position(self, pos: Vec2D) -> None:
        """Update the robot position and advance the waypoint if reached.

        Args:
            pos: New robot position.
        """
        if not self.waypoints:
            self.pos = pos
            self.reached_waypoint = False
            return

        reached_waypoint = dist(self.current_waypoint, pos) <= self.proximity_threshold
        if reached_waypoint:
            next_idx = self.waypoint_id + 1
            if self.waypoints:
                self.waypoint_id = min(len(self.waypoints) - 1, next_idx)
            else:
                self.waypoint_id = 0
        self.pos = pos
        self.reached_waypoint = reached_waypoint

    def new_route(
        self,
        route: list[Vec2D],
        *,
        start_pos: Vec2D | None = None,
        goal_zone: Rect | None = None,
        spawn_id: int | None = None,
        goal_id: int | None = None,
    ) -> None:
        """Replace the active route and reset progress.

        Args:
            route: Ordered list of waypoints to follow.
            start_pos: Optional spawn position used to derive a stable first handoff target.
            goal_zone: Explicit goal polygon bound to this sampled route.
            spawn_id: Source route spawn-zone identifier, when available.
            goal_id: Source route goal-zone identifier, when available.
        """
        if self.uses_goal_zone_completion:
            normalized_goal_zone = _validate_goal_zone(goal_zone)
            if normalized_goal_zone is None:
                raise ValueError("goal_zone_entry_v1 requires a goal_zone bound to the route")
        elif goal_zone is not None:
            # Preserve legacy waypoint-radius behavior for old replay payloads that
            # use a degenerate point placeholder instead of a rectangle.
            try:
                normalized_goal_zone = _validate_goal_zone(goal_zone)
            except ValueError:
                normalized_goal_zone = None
        else:
            normalized_goal_zone = None
        self.waypoints = (
            _resolve_spawn_handoff_route(
                route,
                start_pos=start_pos,
                proximity_threshold=self.proximity_threshold,
            )
            if start_pos is not None
            else list(route)
        )
        self.waypoint_id = 0
        self.reached_waypoint = False
        self.goal_zone = normalized_goal_zone
        self.route_spawn_id = spawn_id
        self.route_goal_id = goal_id
        if start_pos is not None:
            self.pos = start_pos


def sample_route(
    map_def: MapDefinition,
    spawn_id: int | None = None,
    *,
    completion_policy: str | None = None,
    robot_radius: float | None = None,
    robot_goal_sampling_policy: str | None = None,
) -> SampledRoute:
    """Sample a concrete waypoint route for a robot spawn.

    Args:
        map_def: Map definition containing predefined routes and zones.
        spawn_id: Optional spawn identifier; chooses a random spawn when ``None``.
        completion_policy: Optional effective policy override from the simulator config.
        robot_radius: Optional robot collision radius. When given, the start is sampled
            only where the robot footprint plus a margin clears every wall and map bound
            (issue #9725); ``None`` keeps the legacy centre-only obstacle check.
        robot_goal_sampling_policy: Optional explicit versioned final-goal sampler.
            ``None`` preserves historical centre-only goal sampling.

    Returns:
        SampledRoute: Waypoints including sampled spawn and goal positions, with
            explicit source route/goal-zone binding metadata.
    """

    planner = getattr(map_def, "_global_planner", None)
    use_planner = getattr(map_def, "_use_planner", False)
    global_sampling = bool(getattr(map_def, "_sample_positions_globally", False))
    resolved_completion_policy = normalize_goal_completion_policy(
        completion_policy
        if completion_policy is not None
        else getattr(map_def, "goal_completion_policy", None)
    )
    resolved_goal_sampling_policy = normalize_robot_goal_sampling_policy(robot_goal_sampling_policy)
    clearance_aware_goal = resolved_goal_sampling_policy in {
        ROBOT_GOAL_SAMPLING_FOOTPRINT_CLEARANCE_V1,
        ROBOT_GOAL_SAMPLING_FOOTPRINT_CLEARANCE_V2,
    }
    if clearance_aware_goal and robot_radius is None:
        raise ValueError(
            f"{resolved_goal_sampling_policy} robot_goal_sampling_policy requires robot_radius"
        )
    if clearance_aware_goal and global_sampling:
        raise ValueError(
            f"{resolved_goal_sampling_policy} robot_goal_sampling_policy requires "
            "predefined goal zones"
        )
    if resolved_completion_policy == GOAL_COMPLETION_POLICY_GOAL_ZONE_ENTRY_V1 and global_sampling:
        raise ValueError(
            "goal_zone_entry_v1 requires a predefined route bound to a goal zone; "
            "global route sampling has no goal rectangle to enter"
        )
    if getattr(map_def, "_mirror_route_source", None) is not None:
        return _sample_mirrored_route(
            map_def, spawn_id, completion_policy, robot_radius, robot_goal_sampling_policy
        )
    prepared_obstacles = get_prepared_obstacles(map_def)
    start_exclusions = (
        robot_start_exclusions(map_def, float(robot_radius)) if robot_radius is not None else None
    )
    goal_exclusions = start_exclusions if clearance_aware_goal else None
    wall_exclusions = (
        robot_start_exclusions(map_def, float(robot_radius), ROBOT_GOAL_WALL_DISTANCE_M)
        if resolved_goal_sampling_policy == ROBOT_GOAL_SAMPLING_FOOTPRINT_CLEARANCE_V2
        else None
    )
    chosen_spawn = spawn_id

    if use_planner and planner is not None:
        planned_route, chosen_spawn = _plan_with_planner(
            map_def,
            planner,
            spawn_id,
            global_sampling,
            prepared_obstacles,
            start_exclusions,
            goal_exclusions,
            wall_exclusions,
        )
        if planned_route is not None:
            return planned_route

    # If no spawn_id is provided, choose a random one
    if not map_def.robot_routes_by_spawn_id:
        raise PlanningError("No robot routes available for fallback after planner failure.")
    if chosen_spawn is None:
        available_spawns = list(map_def.robot_routes_by_spawn_id.keys())
        chosen_spawn = sample(available_spawns, k=1)[0]
    elif chosen_spawn not in map_def.robot_routes_by_spawn_id:
        raise PlanningError(
            f"No robot routes for spawn_id={chosen_spawn} to fall back on after planner failure.",
        )

    # Get the routes for the chosen spawn_id
    routes = map_def.robot_routes_by_spawn_id[chosen_spawn]

    # Sample a route from the routes
    route = sample(routes, k=1)[0]

    # Sample an initial spawn and a final goal from the route's spawn and goal zones
    initial_spawn = _sample_robot_start(route.spawn_zone, prepared_obstacles, start_exclusions)
    final_goal = _sample_robot_goal(
        route.goal_zone, prepared_obstacles, goal_exclusions, wall_exclusions
    )

    # Construct the route with optional noise on intermediate waypoints only.
    settings = _resolve_navigation_settings(map_def)
    waypoints = _apply_waypoint_noise(route.waypoints, settings=settings)
    route = SampledRoute(
        [initial_spawn, *waypoints, final_goal],
        spawn_id=route.spawn_id,
        goal_id=route.goal_id,
        goal_zone=route.goal_zone,
    )

    return route


def _sample_mirrored_route(
    world: MapDefinition,
    spawn_id: int | None,
    completion_policy: str | None,
    robot_radius: float | None,
    goal_policy: str | None,
) -> SampledRoute:
    """Return a reflected route, including waypoint noise and coordinate-seeded goal retries."""
    if getattr(world, "_use_planner", False) or getattr(world, "_sample_positions_globally", False):
        raise ValueError("Mirrored routes require authored waypoints")
    source = world._mirror_route_source
    source._navigation_settings = _resolve_navigation_settings(world)
    route = sample_route(
        source,
        spawn_id,
        completion_policy=completion_policy,
        robot_radius=robot_radius,
        robot_goal_sampling_policy=goal_policy,
    )
    return SampledRoute(
        [(x, world.height - y) for x, y in route],
        spawn_id=route.spawn_id,
        goal_id=route.goal_id,
        goal_zone=world.robot_routes[0].goal_zone,
    )


def get_prepared_obstacles(map_def: MapDefinition) -> list[PreparedGeometry]:
    """Return cached prepared obstacle polygons for a map definition.

    Args:
        map_def: Map definition with polygonal obstacles.

    Returns:
        list[PreparedGeometry]: Prepared shapely polygons, cached on the map.
    """
    prepared: list[PreparedGeometry] | None = getattr(map_def, "_prepared_obstacles", None)
    if prepared is not None:
        return prepared
    polygons = [
        polygon
        for obstacle in map_def.obstacles
        for polygon in obstacle.iter_polygons()
        if len(polygon.exterior.coords) >= 4
    ]
    prepared = [prep(poly) for poly in polygons if not poly.is_empty]
    map_def._prepared_obstacles = prepared
    return prepared


__all__ = [
    "NavigationSettings",
    "RouteNavigator",
    "SampledRoute",
    "get_prepared_obstacles",
    "sample_route",
]
