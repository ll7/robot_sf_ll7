"""Fail-closed load-time checks for authored pedestrian poses (issue #10673).

A scenario matrix opts in with the top-level key ``authored_pose_check: fail_closed_v1``.
The loader then refuses the whole matrix when any authored pose is invalid. It never moves
a pose to make it valid; the error names the scenario, the actor, the rule and the distance,
so the author fixes the map or the YAML.

Rules (all distances in metres, body radius ``AUTHORED_BODY_RADIUS_M``):

``start_in_wall``
    An authored start must not overlap a wall: centre clearance >= body radius.
``start_overlaps_body``
    Two authored starts must not overlap: centre distance >= two body radii.
``start_overlaps_robot_spawn``
    An authored start must not overlap any robot body that can start in a robot spawn
    zone: distance to the zone >= robot radius + body radius.
``target_in_wall``
    Every authored goal, trajectory waypoint and pedestrian-route waypoint must leave
    room for the body: centre clearance >= body radius.
``target_unreachable``
    Each authored leg (start to first target, then target to target) must be walkable by
    the body, either in a straight line that keeps the body clear of every wall, or by
    some route through the free space shrunk by the body radius.

Legs that are walkable only by a detour are reported as ``route_only`` notes, not refusals:
the scripted walkers steer straight at their target, so a detour-only leg is a hint to check
the run, not a defect in the geometry.

The checks read the same map and override path the runtime uses
(:func:`robot_sf.training.scenario_loader.build_robot_config_from_scenario`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence
    from pathlib import Path

    from shapely.geometry.base import BaseGeometry

    from robot_sf.nav.map_config import MapDefinition

#: Pedestrian body radius used by the check: 0.28 m, the foundation pedestrian radius
#: (F-05, issue #10633; 0.56 m shoulder width).
AUTHORED_BODY_RADIUS_M = 0.28
#: Manifest key and the only accepted value.
AUTHORED_POSE_CHECK_KEY = "authored_pose_check"
AUTHORED_POSE_CHECK_POLICY = "fail_closed_v1"
#: Numerical tolerance for touching geometry (1 mm).
_TOLERANCE_M = 1e-3

_ROLE_ONLY = "role"


@dataclass(frozen=True)
class AuthoredPoseFinding:
    """One refusal or note for one authored actor."""

    scenario: str
    actor: str
    rule: str
    detail: str
    distance_m: float | None = None
    required_m: float | None = None

    def describe(self) -> str:
        """Return one human-readable line naming scenario, actor, rule and distance.

        Returns:
            The finding as one line.
        """
        measure = ""
        if self.distance_m is not None and self.required_m is not None:
            measure = f" ({self.distance_m:.3f} m < required {self.required_m:.3f} m)"
        return (
            f"scenario '{self.scenario}', actor '{self.actor}': {self.rule}: {self.detail}{measure}"
        )


@dataclass(frozen=True)
class AuthoredPoseReport:
    """All refusals and notes for one scenario."""

    scenario: str
    refusals: tuple[AuthoredPoseFinding, ...]
    notes: tuple[AuthoredPoseFinding, ...]
    checked_actors: int


class AuthoredPoseError(ValueError):
    """Raised when a matrix that opted into the check contains an invalid authored pose."""

    def __init__(self, refusals: Sequence[AuthoredPoseFinding]):
        """Store the refusals and build a message listing each of them."""
        self.refusals = tuple(refusals)
        lines = "\n".join(f"- {finding.describe()}" for finding in self.refusals)
        super().__init__(
            f"Authored pose check ({AUTHORED_POSE_CHECK_POLICY}) refused "
            f"{len(self.refusals)} authored pose(s); poses are never moved automatically, "
            f"fix the map or scenario:\n{lines}"
        )


def _obstacle_geometry(map_def: MapDefinition) -> BaseGeometry:
    """Union of obstacle polygons and map bound segments.

    Returns:
        Wall geometry used for clearance and reachability.
    """
    parts: list[BaseGeometry] = []
    for obstacle in map_def.obstacles:
        geometry = getattr(obstacle, "geometry", None)
        if geometry is not None and not geometry.is_empty:
            parts.append(geometry)
        elif len(obstacle.vertices) >= 3:
            parts.append(Polygon(obstacle.vertices).buffer(0))
    for bound in map_def.bounds or []:
        segment = _bound_segment(bound)
        if segment is not None:
            parts.append(segment)
    return unary_union(parts) if parts else Polygon()


def _bound_segment(bound: Any) -> LineString | None:
    """Convert flat ``(x1, x2, y1, y2)`` or pair-of-points bounds into a segment.

    Returns:
        The segment, or ``None`` for a degenerate bound.
    """
    if len(bound) == 4 and all(isinstance(value, (int, float)) for value in bound):
        x1, x2, y1, y2 = (float(value) for value in bound)
        start, end = (x1, y1), (x2, y2)
    elif len(bound) == 2:
        start, end = tuple(bound[0]), tuple(bound[1])
    else:
        return None
    if start == end:
        return None
    return LineString([start, end])


def _zone_polygon(zone: Sequence[Sequence[float]]) -> Polygon:
    """Return the full polygon of a three-corner rectangle or a triangle zone.

    Returns:
        Zone polygon (rectangle ``A, B, C, A + C - B``; triangle when the zone is one).
    """
    from robot_sf.common.types import TriangleZone  # noqa: PLC0415

    a, b, c = (tuple(float(v) for v in corner) for corner in zone)
    if isinstance(zone, TriangleZone):
        return Polygon([a, b, c])
    d = (a[0] + c[0] - b[0], a[1] + c[1] - b[1])
    return Polygon([a, b, c, d]).buffer(0)


def _free_space(map_def: MapDefinition, walls: BaseGeometry, radius: float) -> BaseGeometry:
    """Free space for a body centre: the map minus walls grown by the body radius.

    Returns:
        Polygon or multipolygon of admissible centre positions.
    """
    extent = box(0.0, 0.0, float(map_def.width), float(map_def.height))
    if walls.is_empty:
        return extent.buffer(-radius)
    return extent.difference(walls.buffer(radius)).buffer(0)


def _same_component(free: BaseGeometry, start: Point, end: Point) -> bool:
    """Return whether both centres lie in one connected part of the free space.

    Returns:
        ``True`` when a route exists for the body.
    """
    parts = getattr(free, "geoms", [free])
    for part in parts:
        grown = part.buffer(_TOLERANCE_M)
        if grown.covers(start) and grown.covers(end):
            return True
    return False


def _ped_targets(ped: Any) -> list[tuple[str, tuple[float, float]]]:
    """List the authored targets of one single pedestrian in walking order.

    Returns:
        Labelled target points; empty for role-driven pedestrians without fixed targets.
    """
    if ped.trajectory:
        return [(f"waypoint {index}", tuple(point)) for index, point in enumerate(ped.trajectory)]
    if ped.goal is not None:
        return [("goal", tuple(ped.goal))]
    return []


def _clearance(walls: BaseGeometry, point: Point) -> float:
    """Signed-free clearance from a centre to the nearest wall (0 inside a wall).

    Returns:
        Distance in metres.
    """
    if walls.is_empty:
        return float("inf")
    return float(walls.distance(point))


def check_map_authored_poses(  # noqa: C901
    map_def: MapDefinition,
    *,
    scenario: str,
    robot_radius: float,
    body_radius: float = AUTHORED_BODY_RADIUS_M,
    check_routes: bool = True,
) -> AuthoredPoseReport:
    """Check the authored pedestrian poses of one resolved map definition.

    Args:
        map_def: Map after scenario overrides were applied.
        scenario: Scenario name for the findings.
        robot_radius: Effective robot radius of the scenario.
        body_radius: Pedestrian body radius.
        check_routes: Also check pedestrian-route waypoints.

    Returns:
        Refusals and notes for this scenario.
    """
    refusals: list[AuthoredPoseFinding] = []
    notes: list[AuthoredPoseFinding] = []
    walls = _obstacle_geometry(map_def)
    free = _free_space(map_def, walls, body_radius)
    spawn_zones = [_zone_polygon(zone) for zone in map_def.robot_spawn_zones]
    required_wall = body_radius - _TOLERANCE_M
    peds = list(map_def.single_pedestrians)

    def check_point(actor: str, label: str, xy: tuple[float, float], rule: str) -> bool:
        clearance = _clearance(walls, Point(xy))
        if clearance < required_wall:
            refusals.append(
                AuthoredPoseFinding(
                    scenario,
                    actor,
                    rule,
                    f"{label} ({xy[0]:.2f}, {xy[1]:.2f}) leaves too little room to the nearest wall",
                    clearance,
                    body_radius,
                )
            )
            return False
        return True

    def check_leg(actor: str, label: str, a: tuple[float, float], b: tuple[float, float]) -> None:
        if a == b:
            return
        line = LineString([a, b])
        if walls.is_empty or walls.distance(line) >= required_wall:
            return
        if _same_component(free, Point(a), Point(b)):
            notes.append(
                AuthoredPoseFinding(
                    scenario,
                    actor,
                    "route_only",
                    f"{label}: straight line blocked, reachable only by a detour",
                    float(walls.distance(line)),
                    body_radius,
                )
            )
            return
        refusals.append(
            AuthoredPoseFinding(
                scenario,
                actor,
                "target_unreachable",
                f"{label}: no line of sight and no route for a {body_radius:.2f} m body",
                float(walls.distance(line)),
                body_radius,
            )
        )

    for ped in peds:
        start = (float(ped.start[0]), float(ped.start[1]))
        start_ok = check_point(ped.id, "start", start, "start_in_wall")
        for zone_index, zone in enumerate(spawn_zones):
            distance = float(zone.distance(Point(start)))
            required = robot_radius + body_radius
            if distance < required - _TOLERANCE_M:
                refusals.append(
                    AuthoredPoseFinding(
                        scenario,
                        ped.id,
                        "start_overlaps_robot_spawn",
                        f"start ({start[0]:.2f}, {start[1]:.2f}) is within reach of a robot body "
                        f"in robot spawn zone {zone_index}",
                        distance,
                        required,
                    )
                )
        previous = start
        targets_ok = start_ok
        for label, target in _ped_targets(ped):
            point = (float(target[0]), float(target[1]))
            if not check_point(ped.id, label, point, "target_in_wall"):
                targets_ok = False
            elif targets_ok:
                check_leg(ped.id, f"leg to {label}", previous, point)
            previous = point
    for index, first in enumerate(peds):
        for second in peds[index + 1 :]:
            distance = float(Point(first.start).distance(Point(second.start)))
            required = 2.0 * body_radius
            if distance < required - _TOLERANCE_M:
                refusals.append(
                    AuthoredPoseFinding(
                        scenario,
                        f"{first.id}+{second.id}",
                        "start_overlaps_body",
                        f"starts of '{first.id}' and '{second.id}' overlap",
                        distance,
                        required,
                    )
                )
    if check_routes:
        for route_index, route in enumerate(map_def.ped_routes or []):
            actor = f"ped_route[{route_index}]"
            waypoints = [(float(x), float(y)) for x, y in route.waypoints]
            ok = [
                check_point(actor, f"waypoint {i}", wp, "target_in_wall")
                for i, wp in enumerate(waypoints)
            ]
            for i in range(1, len(waypoints)):
                if ok[i - 1] and ok[i]:
                    check_leg(actor, f"leg {i - 1}->{i}", waypoints[i - 1], waypoints[i])
    return AuthoredPoseReport(
        scenario=scenario,
        refusals=tuple(refusals),
        notes=tuple(notes),
        checked_actors=len(peds),
    )


def check_scenario_authored_poses(
    scenario: Mapping[str, Any],
    *,
    scenario_path: Path,
) -> AuthoredPoseReport:
    """Resolve one scenario through the runtime config path and check its authored poses.

    Returns:
        Refusals and notes for the scenario.
    """
    from robot_sf.training.scenario_loader import (  # noqa: PLC0415
        build_robot_config_from_scenario,
    )

    name = str(scenario.get("name") or scenario.get("scenario_id") or "unknown")
    config = build_robot_config_from_scenario(scenario, scenario_path=scenario_path)
    pool = getattr(config, "map_pool", None)
    if pool is None or not pool.map_defs:
        return AuthoredPoseReport(name, (), (), 0)
    robot_radius = float(getattr(config.robot_config, "radius", 1.0))
    refusals: list[AuthoredPoseFinding] = []
    notes: list[AuthoredPoseFinding] = []
    actors = 0
    for map_def in pool.map_defs.values():
        report = check_map_authored_poses(map_def, scenario=name, robot_radius=robot_radius)
        refusals.extend(report.refusals)
        notes.extend(report.notes)
        actors += report.checked_actors
    return AuthoredPoseReport(name, tuple(refusals), tuple(notes), actors)


def enforce_authored_poses(
    scenarios: Iterable[Mapping[str, Any]],
    *,
    scenario_path: Path,
) -> list[AuthoredPoseReport]:
    """Check every scenario and raise one error listing all refusals.

    Returns:
        Per-scenario reports when nothing is refused.

    Raises:
        AuthoredPoseError: If any authored pose is refused.
    """
    reports = [
        check_scenario_authored_poses(scenario, scenario_path=scenario_path)
        for scenario in scenarios
    ]
    refusals = [finding for report in reports for finding in report.refusals]
    if refusals:
        raise AuthoredPoseError(refusals)
    return reports


def resolve_authored_pose_policy(data: Any, *, source: Path) -> str | None:
    """Read the opt-in key from a top-level manifest mapping.

    Returns:
        The policy name, or ``None`` when the manifest does not opt in.

    Raises:
        ValueError: If the key holds an unknown policy.
    """
    if not isinstance(data, dict) or AUTHORED_POSE_CHECK_KEY not in data:
        return None
    value = data[AUTHORED_POSE_CHECK_KEY]
    if value != AUTHORED_POSE_CHECK_POLICY:
        raise ValueError(
            f"{AUTHORED_POSE_CHECK_KEY} must be '{AUTHORED_POSE_CHECK_POLICY}' in '{source}', "
            f"got {value!r}."
        )
    return str(value)
