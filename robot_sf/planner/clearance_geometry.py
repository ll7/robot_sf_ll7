"""Versioned geometric clearance calculations for planner adapters."""

from __future__ import annotations

from typing import Literal

import numpy as np
import shapely
from shapely.geometry import LineString, Point
from shapely.ops import unary_union

from robot_sf.common.robot_defaults import require_robot_radius

ClearanceModel = Literal["center_v1", "surface_v2"]
CENTER_CLEARANCE_V1: ClearanceModel = "center_v1"
SURFACE_CLEARANCE_V2: ClearanceModel = "surface_v2"


def validate_clearance_model(model: str) -> ClearanceModel:
    """Return a supported clearance model or reject an unknown model name."""
    if model not in {CENTER_CLEARANCE_V1, SURFACE_CLEARANCE_V2}:
        raise ValueError(f"clearance_model must be 'center_v1' or 'surface_v2', got {model!r}")
    return model  # type: ignore[return-value]


def validate_surface_clearance_radii(
    model: str,
    *,
    robot_radius: float | None,
    pedestrian_radius: float,
) -> None:
    """Require declared positive body radii when surface clearance is selected."""
    if validate_clearance_model(model) != SURFACE_CLEARANCE_V2:
        return
    for name, value in (
        ("robot_radius", robot_radius),
        ("pedestrian_radius", pedestrian_radius),
    ):
        # Planner config can leave the robot dimension for environment binding.
        if name == "robot_radius" and value is None:
            continue
        radius = float(value)
        if not np.isfinite(radius) or radius <= 0.0:
            raise ValueError(f"{name} must be finite and positive for surface_v2")


def pedestrian_clearance(
    center_distance: float | np.ndarray,
    *,
    model: str,
    robot_radius: float | None,
    pedestrian_radius: float,
) -> float | np.ndarray:
    """Return center distance or signed surface separation, in metres."""
    selected = validate_clearance_model(model)
    distance = np.asarray(center_distance, dtype=float)
    if selected == SURFACE_CLEARANCE_V2:
        distance = distance - require_robot_radius(robot_radius) - float(pedestrian_radius)
    if distance.ndim == 0:
        return float(distance)
    return distance


def smallest_surface_gap(
    people: np.ndarray, path: np.ndarray, *, robot_radius: float | None, pedestrian_radius: float
) -> float | None:
    """Return the smallest gap between the surfaces of the robot and the people, in metres.

    Args:
        people: Places of each person at each step, shape (people, steps, 2).
        path: Places of the robot at the same steps, shape (steps, 2), in the same frame.
        robot_radius: Radius of the robot. Without one there is no surface.
        pedestrian_radius: Radius of a person.

    Returns:
        The gap, negative where the bodies overlap, or None without people, steps or a radius.
    """
    steps = min(people.shape[1], len(path)) if people.ndim == 3 else 0
    if robot_radius is None or steps == 0 or len(people) == 0:
        return None
    distances = np.linalg.norm(people[:, :steps] - path[None, :steps], axis=2)
    return float(np.min(distances)) - float(robot_radius) - float(pedestrian_radius)


def occupied_cell_clearance(
    row_offsets: np.ndarray,
    column_offsets: np.ndarray,
    *,
    resolution: float,
    model: str,
    robot_radius: float | None,
    point_offset_xy_m: tuple[float, float] = (0.0, 0.0),
) -> float:
    """Return distance to occupied cell centers or signed body-to-cell clearance.

    In ``surface_v2``, occupied cells are treated as axis-aligned square regions
    with the supplied resolution. The returned value is the shortest distance
    from the robot center to a cell square, less the robot radius.
    """
    selected = validate_clearance_model(model)
    resolution_m = float(resolution)
    if selected == SURFACE_CLEARANCE_V2:
        robot_radius_m = require_robot_radius(robot_radius)
    else:
        robot_radius_m = float(robot_radius) if robot_radius is not None else 0.0
        if not np.isfinite(robot_radius_m) or robot_radius_m < 0.0:
            raise ValueError("robot_radius must be finite and non-negative")
    if not np.isfinite(resolution_m) or resolution_m <= 0.0:
        raise ValueError("resolution must be finite and positive")

    rows = np.asarray(row_offsets, dtype=float)
    columns = np.asarray(column_offsets, dtype=float)
    if rows.shape != columns.shape:
        raise ValueError("row_offsets and column_offsets must have matching shapes")
    if rows.size == 0:
        return float("inf")

    if selected == CENTER_CLEARANCE_V1:
        # Retain the historical expression byte-for-byte for v1 callers.
        distance = np.sqrt(rows**2 + columns**2) * resolution_m
    else:
        offset_x, offset_y = point_offset_xy_m
        row_gap = np.maximum(np.abs(rows * resolution_m - offset_y) - resolution_m / 2.0, 0.0)
        column_gap = np.maximum(np.abs(columns * resolution_m - offset_x) - resolution_m / 2.0, 0.0)
        distance = np.hypot(row_gap, column_gap) - robot_radius_m
    return float(np.min(distance))


class StaticObstacleClearance:
    """Continuous body distance to the exact world primitives used to build the grid.

    Polygon interiors are solid; open wall/boundary segments have zero thickness.
    GEOS distances have zero raster discretization error. For the release maps
    (coordinates below 100 m), validation uses a 1e-7 m numerical error budget.
    No cell-size correction is applied. Segments cover motion between samples.
    """

    def __init__(self, segments, polygons) -> None:
        self.geometry = unary_union([*polygons, *(LineString(line) for line in segments)])
        self.solid = unary_union(polygons)

    def clearance(self, point: np.ndarray, radius: float, previous=None) -> float:
        """Return signed body clearance, including the swept segment if supplied."""
        if self.geometry.is_empty:
            return float("inf")
        query = Point(point)
        if self.solid.contains(query):
            return -float(query.distance(self.solid.boundary)) - radius
        if previous is not None and not np.array_equal(previous, point):
            query = LineString([previous, point])
        return float(query.distance(self.geometry)) - radius

    def clearance_batch(
        self,
        points: np.ndarray,
        previous: np.ndarray | None,
        radius: float,
        *,
        include_endpoint: bool = True,
    ) -> np.ndarray:
        """Evaluate signed GEOS clearance for points or movement segments.

        Returns:
            One clearance per point. With previous positions, evaluate the swept
            segments and optionally take the minimum with the endpoint distance.
            Endpoints inside solids always use signed penetration depth.
        """
        if self.geometry.is_empty:
            return np.full(len(points), np.inf)
        endpoints = shapely.points(points)
        inside = shapely.contains(self.solid, endpoints)
        result = np.empty(len(points), dtype=float)
        if np.any(inside):
            result[inside] = -shapely.distance(endpoints[inside], self.solid.boundary) - radius
        outside = ~inside
        queries = endpoints[outside]
        if previous is None:
            result[outside] = shapely.distance(queries, self.geometry) - radius
            return result
        if include_endpoint:
            endpoint_clearance = shapely.distance(queries, self.geometry) - radius
        moving = np.any(previous[outside] != points[outside], axis=1)
        if np.any(moving):
            queries[moving] = shapely.linestrings(
                np.stack((previous[outside][moving], points[outside][moving]), axis=1)
            )
        swept = shapely.distance(queries, self.geometry) - radius
        if include_endpoint:
            # Scalar min keeps the first argument on ties and unordered values.
            np.copyto(endpoint_clearance, swept, where=swept < endpoint_clearance)
            swept = endpoint_clearance
        result[outside] = swept
        return result


def obstacle_rollout_admissible(current: float, minimum: float, margin: float) -> bool:
    """Retain the margin, or allow strictly positive nondecreasing recovery.

    A penetrated or tangent initial body is never a recovery state. Comparing the
    whole swept minimum to the initial clearance also rejects intermediate dips.

    Returns:
        bool: Whether the obstacle rollout is admissible.
    """
    if 0.0 < current < margin:
        return minimum > 0.0 and minimum >= current
    return minimum >= margin


def surface_search_radius_cells(robot_radius: float, margin: float, resolution: float) -> int:
    """Cover every square that can intersect the body plus a safety margin.

    Returns:
        int: Inclusive grid-cell search radius.
    """
    return max(1, int(np.ceil((robot_radius + margin) / resolution)) + 1)


def time_to_circle_contact(
    relative_position: np.ndarray,
    relative_velocity: np.ndarray,
    *,
    combined_radius: float,
) -> float:
    """Return first non-negative time at which two moving circles touch.

    The relative vectors are in metres and metres per second. ``inf`` means
    that constant relative velocity does not produce contact.
    """
    position = np.asarray(relative_position, dtype=float).reshape(-1)
    velocity = np.asarray(relative_velocity, dtype=float).reshape(-1)
    radius = float(combined_radius)
    if position.size != 2 or velocity.size != 2:
        raise ValueError("relative_position and relative_velocity must each have two values")
    if not np.isfinite(position).all() or not np.isfinite(velocity).all():
        raise ValueError("relative position and velocity must be finite")
    if not np.isfinite(radius) or radius < 0.0:
        raise ValueError("combined_radius must be finite and non-negative")

    a = float(np.dot(velocity, velocity))
    c = float(np.dot(position, position) - radius**2)
    if c <= 0.0:
        return 0.0
    if a <= 1e-12:
        return float("inf")
    b = 2.0 * float(np.dot(position, velocity))
    discriminant = b**2 - 4.0 * a * c
    if discriminant < 0.0:
        return float("inf")
    contact_time = (-b - float(np.sqrt(discriminant))) / (2.0 * a)
    return float(contact_time) if contact_time >= 0.0 else float("inf")


def least_bad_clearance_rank(
    min_ped_clearance: float,
    min_obstacle_clearance: float,
    *,
    ped_threshold: float,
    obstacle_threshold: float,
    progress: float,
) -> tuple[float, float]:
    """Rank infeasible rollouts by their worst hard-clearance margin, then progress.

    Larger is better. Missing actors/obstacles contribute infinity. This is
    best-effort recovery, never an admissibility override or a safety claim.

    Returns:
        tuple: Worst clearance margin and progress, in metres.
    """
    return (
        min(min_ped_clearance - ped_threshold, min_obstacle_clearance - obstacle_threshold),
        progress,
    )


__all__ = [
    "CENTER_CLEARANCE_V1",
    "SURFACE_CLEARANCE_V2",
    "ClearanceModel",
    "occupied_cell_clearance",
    "pedestrian_clearance",
    "surface_search_radius_cells",
    "time_to_circle_contact",
    "validate_clearance_model",
    "validate_surface_clearance_radii",
]
