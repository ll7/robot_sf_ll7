"""Continuous static reachability for the circular footprint used by scenario_cert.v1."""

from __future__ import annotations

import math
from itertools import pairwise
from typing import TYPE_CHECKING

import networkx as nx
import numpy as np
from shapely import buffer, covers, get_parts, linestrings, prepare, union_all
from shapely.geometry import LineString, Point, Polygon, box

if TYPE_CHECKING:
    from shapely.geometry.base import BaseGeometry

    from robot_sf.common.types import Vec2D


def find_footprint_path(
    start: Vec2D,
    goal: Vec2D,
    *,
    bounds: Polygon,
    obstacles: BaseGeometry,
    radius: float,
) -> tuple[list[Vec2D] | None, str]:
    """Find a path in polygonal bounds on the free space for the robot center.

    Returns:
        A path and its search outcome. An uncorrected round buffer uses chords
        inside the true arcs. If even that optimistic free space is disconnected,
        the disc cannot pass. For a witness, enlarge the buffer so its chords
        enclose the true arcs. The two bounds can disagree near a curved edge.
    """
    min_x, min_y, max_x, max_y = bounds.bounds
    if max_x - min_x <= 2 * radius or max_y - min_y <= 2 * radius:
        return None, "continuous_free_space_disconnected"
    center_bounds = box(min_x + radius, min_y + radius, max_x - radius, max_y - radius)
    start_point, goal_point = Point(start), Point(goal)
    if not center_bounds.contains(start_point) or not center_bounds.contains(goal_point):
        return None, "continuous_free_space_disconnected"
    if (
        not obstacles.is_empty
        and min(obstacles.distance(start_point), obstacles.distance(goal_point)) <= radius
    ):
        return None, "continuous_free_space_disconnected"
    # Each straight edge has semicircular caps with exactly 2 * quad_segs chords.
    # A polygon buffer could round the number of segments at a shallow corner.
    edges = (
        [edge for ring in get_parts(obstacles.boundary) for edge in pairwise(ring.coords)]
        if not obstacles.is_empty
        else []
    )
    quad_segs = 32
    optimistic = center_bounds.difference(_offset_obstacles(obstacles, edges, radius, quad_segs))
    if _shared_component(optimistic, start_point, goal_point) is None:
        return None, "continuous_free_space_disconnected"
    # Only refine when the polygonal approximation leaves connectivity unresolved.
    for quad_segs in (32, 64):
        # The micron protects the correction for cap chords from roundoff.
        guarded_radius = radius / math.cos(math.pi / (4 * quad_segs)) + 1.0e-6
        safe_bounds = bounds.buffer(-guarded_radius)
        safe_space = safe_bounds.difference(
            _offset_obstacles(obstacles, edges, guarded_radius, quad_segs)
        )
        component = _shared_component(safe_space, start_point, goal_point)
        if component is not None:
            try:
                return _visibility_path(component, start, goal), "continuous_path_found"
            except nx.NetworkXNoPath:
                return None, "continuous_clearance_unresolved"
    return None, "continuous_clearance_unresolved"


def _offset_obstacles(
    obstacles: BaseGeometry, edges: list[tuple[Vec2D, Vec2D]], radius: float, quad_segs: int
) -> BaseGeometry:
    """Return the union of the obstacles and round buffers around their edges."""
    if not edges:
        return obstacles
    strips = buffer(linestrings(edges), radius, quad_segs=quad_segs)
    return union_all([obstacles, *strips])


def _shared_component(space: BaseGeometry, start: Point, goal: Point) -> Polygon | None:
    """Return a positive-area free-space component containing both endpoints."""
    return next(
        (
            part
            for part in get_parts(space)
            if isinstance(part, Polygon)
            and part.area > 0
            and part.covers(start)
            and part.covers(goal)
        ),
        None,
    )


def _visibility_path(component: Polygon, start: Vec2D, goal: Vec2D) -> list[Vec2D]:
    """Return the shortest polyline through mutually visible free-space vertices."""
    if component.covers(LineString([start, goal])):
        return [start, goal]

    vertices = [start, goal]
    for ring in [component.exterior, *component.interiors]:
        vertices.extend((x, y) for x, y in list(ring.coords)[:-1])
    vertices = list(dict.fromkeys(vertices))
    coordinates = np.asarray(vertices)
    graph = nx.Graph()
    graph.add_nodes_from(range(len(vertices)))
    prepare(component)
    for index, vertex in enumerate(coordinates[:-1]):
        targets = coordinates[index + 1 :]
        segments = linestrings(np.stack((np.broadcast_to(vertex, targets.shape), targets), axis=1))
        for offset in np.flatnonzero(covers(component, segments)):
            target_index = index + 1 + int(offset)
            graph.add_edge(
                index, target_index, weight=math.dist(vertices[index], vertices[target_index])
            )
    return [vertices[index] for index in nx.shortest_path(graph, 0, 1, weight="weight")]
