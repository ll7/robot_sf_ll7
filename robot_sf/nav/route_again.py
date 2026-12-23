"""Plan the robot's route again during a run when a wall stands in its way.

The route is checked after every motion step. While a wall is nearer than the robot's radius to the
straight line from the robot to its next route point, the rest of the route is replaced by the
shortest way to the goal around the walls. People are not part of it. The planners read the new
points as they read the old ones.

With the late start the rule waits until the robot has stood for 4.9 s, as ``standing`` defines it.
Until then the trip is the trip without the rule, step by step. If a robot that stood then drives
on, the missing near point kept it there, and not the place where it waited.

The shortest way comes from a visibility graph (Lozano-Perez and Wesley 1979): walls are widened by
the robot's radius plus a margin, and the turning points are their corners. It is the way that Theta*
approximates on a grid, without the error of the cells.
"""

from __future__ import annotations

from collections import deque
from math import dist, isfinite
from typing import TYPE_CHECKING, Any

import networkx as nx
from shapely.geometry import LineString, Point, box
from shapely.ops import unary_union

from robot_sf.nav.standing import places_needed, stands

if TYPE_CHECKING:
    from robot_sf.common.types import Vec2D
    from robot_sf.nav.map_config import MapDefinition
    from robot_sf.nav.navigation import RouteNavigator
    from robot_sf.sim.sim_config import SimulationSettings

_ROUNDING_M = 1e-6


class RouteAgain:
    """Replace the route of one robot whenever a wall blocks the line to its next point."""

    def __init__(
        self,
        map_def: MapDefinition,
        *,
        radius: float,
        margin: float,
        after_standing: bool = False,
        dt: float = 0.1,
        start: Vec2D | None = None,
    ) -> None:
        """Widen the walls and connect the corners that see each other.

        Args:
            map_def: Map with the walls.
            radius: Robot radius in meters.
            margin: Room beside the robot in meters that a new route keeps where it turns.
            after_standing: Whether the rule starts only once the robot has stood.
            dt: Simulation step in seconds, for the time that a robot has stood.
            start: Place of the robot at the reset; it counts as the first place.
        """
        if not isfinite(margin) or margin < 0:
            raise ValueError("robot_route_again_margin_m must be a finite number >= 0")
        self._radius, self._margin = float(radius), float(margin)
        self._room = self._radius + self._margin
        self._after_standing, self._dt = after_standing, float(dt)
        self._started_step = None if after_standing else 0
        self._places: deque[Vec2D] = deque(maxlen=places_needed(self._dt))
        if start is not None:
            self._places.append((float(start[0]), float(start[1])))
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

    @classmethod
    def from_settings(
        cls,
        map_def: MapDefinition,
        settings: SimulationSettings,
        *,
        radius: float,
        start: Vec2D | None = None,
    ) -> RouteAgain | None:
        """Return the rule that the settings ask for, or None while it is off."""
        margin = settings.robot_route_again_margin_m
        late = settings.robot_route_again_after_standing
        if margin is None:
            if late:
                raise ValueError(
                    "robot_route_again_after_standing needs robot_route_again_margin_m"
                )
            return None
        dt = settings.time_per_step_in_secs
        return cls(map_def, radius=radius, margin=margin, after_standing=late, dt=dt, start=start)

    def _waits(self, here: Vec2D) -> bool:
        """Return whether the late start still waits for the robot to stand."""
        if self._started_step is not None:
            return False
        self._places.append(here)
        if not stands(tuple(self._places), dt=self._dt):
            return True
        self._started_step = self._step
        return False

    def _widened_corners(self) -> list[Vec2D]:
        wide = self._walls.buffer(self._room, join_style="mitre")
        rings = [
            ring
            for part in getattr(wide, "geoms", [wide])
            for ring in (part.exterior, *part.interiors)
        ]
        corners = {(float(x), float(y)) for ring in rings for x, y in ring.coords}
        return sorted(c for c in corners if self._clearance(c) >= self._room - _ROUNDING_M)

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
        here = (float(nav.pos[0]), float(nav.pos[1]))
        if self._waits(here) or not nav.waypoints or nav.reached_destination:
            return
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
        ``started_step`` is the step after which the rule was on: 0 from the reset on, None if the
        late start still waited at the end. The planner's next command is the first that can differ.
        """
        return {
            "reason": "a wall was nearer than the robot radius to the line to the next route point",
            "margin_m": self._margin,
            "after_standing": self._after_standing,
            "started_step": self._started_step,
            "steps_planned": self._blocked_steps,
            "routes": self._routes,
        }


__all__ = ["RouteAgain"]
