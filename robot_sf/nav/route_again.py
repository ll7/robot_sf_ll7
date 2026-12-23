"""Plan the robot's route again during a run when a wall stands in its way.

The route is checked after every motion step. While a wall is nearer than the robot's radius to the
straight line from the robot to its next route point, the rest of the route is replaced by the
shortest way to the goal around the walls. People are not part of it. The planners read the new
points as they read the old ones.

The shortest way comes from a visibility graph (Lozano-Perez and Wesley 1979): walls are widened by
the robot's radius plus a margin, and the turning points are their corners. It is the way that Theta*
approximates on a grid, without the error of the cells.
"""

from __future__ import annotations

from math import dist, isfinite
from typing import TYPE_CHECKING, Any

import networkx as nx
from shapely.geometry import LineString, Point, box
from shapely.ops import unary_union

if TYPE_CHECKING:
    from robot_sf.common.types import Vec2D
    from robot_sf.nav.map_config import MapDefinition
    from robot_sf.nav.navigation import RouteNavigator

_ROUNDING_M = 1e-6


class RouteAgain:
    """Replace the route of one robot whenever a wall blocks the line to its next point."""

    def __init__(self, map_def: MapDefinition, *, radius: float, margin: float) -> None:
        """Widen the walls and connect the corners that see each other.

        Args:
            map_def: Map with the walls.
            radius: Robot radius in meters.
            margin: Room beside the robot in meters that a new route keeps where it turns.
        """
        if not isfinite(margin) or margin < 0:
            raise ValueError("robot_route_again_margin_m must be a finite number >= 0")
        self._radius, self._room = float(radius), float(radius) + float(margin)
        self._map_box = (0.0, 0.0, float(map_def.width), float(map_def.height))
        self._walls = unary_union(
            [
                # Leaving the map counts as a wall contact, so its edge is a wall as well.
                box(-1.0, -1.0, map_def.width + 1.0, map_def.height + 1.0).difference(
                    box(*self._map_box)
                ),
                *(part.buffer(0) for wall in map_def.obstacles for part in wall.iter_polygons()),
            ]
        )
        self._corners = self._widened_corners()
        self._graph = nx.Graph()
        self._graph.add_nodes_from(self._corners)
        for index, corner in enumerate(self._corners):
            self._connect(self._graph, corner, self._corners[index + 1 :])
        self._step = 0
        self._blocked_steps = 0
        self._routes: list[dict[str, Any]] = []

    def _widened_corners(self) -> list[Vec2D]:
        wide = self._walls.buffer(self._room, join_style="mitre")
        rings = [
            ring
            for part in getattr(wide, "geoms", [wide])
            for ring in (part.exterior, *part.interiors)
        ]
        corners = {(float(x), float(y)) for ring in rings for x, y in ring.coords}
        inside = box(*self._map_box)
        return sorted(
            c
            for c in corners
            if inside.covers(Point(c)) and self._clearance(c) >= self._room - _ROUNDING_M
        )

    def _clearance(self, *points: Vec2D) -> float:
        shape = Point(points[0]) if len(points) == 1 else LineString(points)
        return float(shape.distance(self._walls))

    def _connect(self, graph: nx.Graph, point: Vec2D, others: list[Vec2D]) -> None:
        """Connect points with room on the whole line, or as much as its nearer end has."""
        for other in others:
            room = min(self._room, self._clearance(point), self._clearance(other))
            if self._clearance(point, other) >= room - _ROUNDING_M:
                graph.add_edge(point, other, weight=dist(point, other))

    def shortest(self, start: Vec2D, goal: Vec2D) -> list[Vec2D] | None:
        """Return the turning points and the goal, or None when no way has enough room."""
        graph = self._graph.copy()
        self._connect(graph, start, [*self._corners, goal])
        self._connect(graph, goal, self._corners)
        try:
            return nx.shortest_path(graph, start, goal, weight="weight")[1:]
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            return None

    def update(self, nav: RouteNavigator) -> None:
        """Check the line to the next route point once per step and replace the route if needed."""
        self._step += 1
        if not nav.waypoints or nav.reached_destination:
            return
        here = (float(nav.pos[0]), float(nav.pos[1]))
        target = (float(nav.current_waypoint[0]), float(nav.current_waypoint[1]))
        if self._clearance(here, target) >= self._radius - _ROUNDING_M:
            return
        self._blocked_steps += 1
        goal = nav.waypoints[-1]
        points = self.shortest(here, (float(goal[0]), float(goal[1])))
        if points is not None:
            points[-1] = goal
            nav.waypoints, nav.waypoint_id = [here, *points], 1
            nav.reached_waypoint = False
        shown = None if points is None else [[float(x), float(y)] for x, y in points]
        if not self._routes or self._routes[-1]["points"] != shown:
            self._routes.append({"step": self._step, "position": list(here), "points": shown})

    def record(self) -> dict[str, Any]:
        """Return every new route once, with the step, the place and its points.

        ``points`` is None when no way with enough room exists; the old route then stays. A route
        that was only confirmed at the following steps is not repeated; ``steps_planned`` counts all.
        """
        return {
            "reason": "a wall was nearer than the robot radius to the line to the next route point",
            "margin_m": self._room - self._radius,
            "steps_planned": self._blocked_steps,
            "routes": self._routes,
        }


__all__ = ["RouteAgain"]
