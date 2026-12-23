"""Bind a fixed, clear route and an axial entry to a single empty passage."""

from __future__ import annotations

from copy import copy
from math import isfinite
from typing import TYPE_CHECKING

from shapely import LineString, Point, union_all

from robot_sf.benchmark.release_map_mirror import reflect_map_definition
from robot_sf.nav.navigation import SampledRoute
from robot_sf.nav.spawn_clearance import ROBOT_GOAL_WALL_DISTANCE_M

if TYPE_CHECKING:
    from robot_sf.nav.map_config import MapDefinition


def bind_course(world: MapDefinition, kind: str, offset: float, radius: float) -> MapDefinition:
    """Return a copy, keeping the cached source unchanged even at zero displacement."""
    if kind not in {"straight", "left", "right"} or not isfinite(offset) or abs(offset) > 0.25:
        raise ValueError("Invalid narrow course or axial displacement")
    bound = reflect_map_definition(world, "y") if kind == "right" else copy(world)
    (route,) = bound.robot_routes
    start, *corners, goal = route.waypoints
    points = [(start[0] + offset, start[1])]
    if kind != "straight":
        ((x, y),) = corners
        # The inside corner of the wall expanded by half the width less 1 cm
        # lies 1 cm off both axes. It is the only vertex on the shortest path.
        points.append((x - 0.01, y + (0.01 if kind == "left" else -0.01)))
    points.append(goal)
    walls = union_all([p for wall in bound.obstacles for p in wall.iter_polygons()])
    if LineString(points).distance(walls) <= radius:
        raise ValueError("Narrow route touches a wall")
    if Point(goal).distance(walls) < radius + ROBOT_GOAL_WALL_DISTANCE_M:
        raise ValueError("Narrow goal too close to a wall")
    bound._narrow_route = SampledRoute(
        points, spawn_id=route.spawn_id, goal_id=route.goal_id, goal_zone=route.goal_zone
    )
    return bound
