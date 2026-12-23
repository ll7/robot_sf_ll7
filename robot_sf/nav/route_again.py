"""Plan the robot's route again during a run when a wall stands in its way.

The route is checked after every motion step. While a wall is nearer than the robot's radius to the
straight line from the robot to its next route point, the rest of the route is replaced by a way to
the goal around the walls, also where a route had points of its own. People are not part of it. The
planners read the new points as they read the old ones.

With the late start the rule waits until such a wall is in the way of a robot that stands, as
``standing`` defines it. Until then the trip is the trip without the rule, step by step. A robot
that waits with a free line ahead does not start it. From the first new route on, the rule stays on.
If a robot that stood then drives on, the missing near point kept it there, and not the place where
it waited.

The way is the shortest one over the corners of the widened walls, a visibility graph (Lozano-Perez
and Wesley 1979). Walls are widened by the robot's radius plus a margin and keep their square corners.
A way that cuts a corner on a circle around the wall can be a little shorter. Theta* on a grid
approximates the same way.
"""

from __future__ import annotations

from collections import deque
from math import dist, isfinite, sqrt
from typing import TYPE_CHECKING, Any

import networkx as nx
from shapely.geometry import LineString, Point, box
from shapely.ops import nearest_points, unary_union

from robot_sf.nav.standing import places_needed, stands

if TYPE_CHECKING:
    from collections.abc import Sequence

    from robot_sf.common.types import Vec2D
    from robot_sf.nav.map_config import MapDefinition
    from robot_sf.nav.navigation import RouteNavigator
    from robot_sf.sim.sim_config import SimulationSettings

_ROUNDING_M = 1e-6


def _point(place: Sequence[float]) -> Vec2D:
    return float(place[0]), float(place[1])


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
            margin: Room beside the robot in meters that a new route keeps.
            after_standing: Whether the rule waits for a robot that stands.
            dt: Simulation step in seconds, for the time that a robot has stood.
            start: Place of the robot at the reset; it counts as the first place.
        """
        if not isfinite(margin) or margin < 0:
            raise ValueError("robot_route_again_margin_m must be a finite number >= 0")
        self._radius, self._margin = float(radius), float(margin)
        self._after_standing, self._dt = after_standing, float(dt)
        self._started_step = None if after_standing else 0
        self._places: deque[Vec2D] = deque(maxlen=places_needed(self._dt))
        if start is not None:
            self._places.append(_point(start))
        inside = box(0.0, 0.0, float(map_def.width), float(map_def.height))
        # Leaving the map counts as a wall contact, so its edge is a wall as well.
        self._walls = unary_union(
            [
                inside.buffer(1.0, join_style="mitre").difference(inside),
                *(part.buffer(0) for wall in map_def.obstacles for part in wall.iter_polygons()),
            ]
        )
        room = self._radius + self._margin
        # From a body's width beside a wall or square corner, the full room is at most this far away.
        self._joining = sqrt(2.0) * self._margin
        self._free = inside.difference(self._walls.buffer(room, join_style="mitre"))
        self._closed = self._walls.buffer(room - _ROUNDING_M, join_style="mitre")
        rings = [
            ring
            for part in getattr(self._free, "geoms", [self._free])
            for ring in (part.exterior, *part.interiors)
        ]
        self._corners = sorted({_point(corner) for ring in rings for corner in ring.coords})
        self._graph = nx.Graph()
        self._graph.add_nodes_from(self._corners)
        for index, corner in enumerate(self._corners):
            self._connect(self._graph, corner, self._corners[index + 1 :])
        self._step = 0
        self._planned_steps = 0
        self._routes: list[dict[str, Any]] = []
        self._targets: list[dict[str, Any]] = []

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

    def _body_passes(self, *points: Vec2D) -> bool:
        """Return whether the robot's body has room at a place or along a line."""
        shape = Point(points[0]) if len(points) == 1 else LineString(points)
        return shape.distance(self._walls) >= self._radius - _ROUNDING_M

    def _wall_in_the_way(self, here: Vec2D, target: Vec2D) -> bool:
        """Return whether the body cannot go straight on; at a wall contact the trip has ended."""
        return self._body_passes(here) and not self._body_passes(here, target)

    def _connect(self, graph: nx.Graph, point: Vec2D, others: Sequence[Vec2D]) -> None:
        """Connect points between which no widened wall lies."""
        for other in others:
            if point != other and not self._closed.intersects(LineString((point, other))):
                graph.add_edge(point, other, weight=dist(point, other))

    def _joining_place(self, here: Vec2D) -> Vec2D | None:
        """Return the nearest place with the full room, or None if it is not right beside the robot.

        A place further away can lie behind a wall or a narrow gap.
        """
        if not self._closed.intersects(Point(here)):
            return here
        if self._free.is_empty:
            return None
        nearest = _point(nearest_points(self._free, Point(here))[0].coords[0])
        beside = dist(here, nearest) <= self._joining + _ROUNDING_M
        return nearest if beside and self._body_passes(here, nearest) else None

    def shortest(self, start: Vec2D, goal: Vec2D) -> list[Vec2D] | None:
        """Return the turning points and the goal, or None when no way has enough room.

        From the first point on, the whole way has the room of the widened walls, the goal included.
        A robot nearer to a wall joins it at the nearest place with that room. Its line to the first
        point needs the room of its body only. The line stays beside the way from the joining place,
        so it cannot lead through a gap that is closed to the way.
        """
        first = self._joining_place(start)
        if first is None:
            return None
        graph = self._graph.copy()
        graph.add_nodes_from((first, goal))
        self._connect(graph, first, [*self._corners, goal])
        self._connect(graph, goal, self._corners)
        try:
            way = nx.shortest_path(graph, first, goal, weight="weight")
        except nx.NetworkXNoPath:
            return None
        straight_on = first == start or (len(way) > 1 and self._body_passes(start, way[1]))
        return way[1:] if straight_on else way

    def due(self, places: Sequence[Vec2D], target: Vec2D) -> bool:
        """Return whether a wall is in the way of the robot, and for the late start whether it stands.

        Args:
            places: The robot's places since the reset, or the last ones; the latest one counts.
            target: The next route point.
        """
        if not self._wall_in_the_way(places[-1], target):
            return False
        return not self._after_standing or stands(places, dt=self._dt)

    def update(self, nav: RouteNavigator) -> None:
        """Check the line to the next route point once per step and replace the route if needed."""
        self._step += 1
        here = _point(nav.pos)
        self._places.append(here)
        if not nav.waypoints or nav.reached_destination:
            return
        target = _point(nav.current_waypoint)
        if self._started_step is None:
            due = self.due(tuple(self._places), target)
        else:
            due = self._wall_in_the_way(here, target)
        if due:
            self._plan(nav, here)
        if self._targets:
            self._note_target(nav)

    def _plan(self, nav: RouteNavigator, here: Vec2D) -> None:
        self._planned_steps += 1
        goal = nav.waypoints[-1]
        points = self.shortest(here, _point(goal))
        if points is not None:
            points[-1] = goal
            nav.waypoints, nav.waypoint_id = [here, *points], 1
            nav.reached_waypoint = False
            if self._started_step is None:
                self._started_step = self._step
            if not self._targets:
                self._note_target(nav)
        shown = None if points is None else [[float(x), float(y)] for x, y in points]
        if not self._routes or self._routes[-1]["points"] != shown:
            self._routes.append({"step": self._step, "position": list(here), "points": shown})

    def _note_target(self, nav: RouteNavigator) -> None:
        point = list(_point(nav.current_waypoint))
        if not self._targets or self._targets[-1]["point"] != point:
            self._targets.append({"step": self._step, "point": point})

    @property
    def after_standing(self) -> bool:
        """Whether this rule waits for standing before changing the route."""
        return self._after_standing

    @property
    def late_command_step(self) -> int | None:
        """Return the next command number only after installing a late route."""
        return self._step + 1 if self._after_standing and self._started_step is not None else None

    @property
    def standing(self) -> bool:
        """Apply the same standing rule at the current position as at the handoff."""
        return stands(tuple(self._places), dt=self._dt)

    def record(self) -> dict[str, Any]:
        """Return what the rule did.

        * ``started_step``: step after which the rule was on: 0 without the late start, None if the
          late start never found a wall in the way of a standing robot.
        * ``routes``: every new route once, with the step after which it applied, the robot's place
          and the points. A route that was only confirmed at the following steps is not repeated;
          ``steps_planned`` counts all. ``points`` is None when no way with enough room exists; the
          old route then stays.
        * ``targets``: every change of the next route point from the first new route on.

        The planner's command after a step is the first that a change at this step can alter.
        """
        return {
            "reason": "a wall was nearer than the robot radius to the line to the next route point",
            "margin_m": self._margin,
            "after_standing": self._after_standing,
            "started_step": self._started_step,
            "steps_planned": self._planned_steps,
            "routes": self._routes,
            "targets": self._targets,
        }


__all__ = ["RouteAgain"]
