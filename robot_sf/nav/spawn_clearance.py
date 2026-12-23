"""Clearance-aware spawn geometry for robots and pedestrians (issue #9725).

The simulator samples spawn *centres*. Collision checks, however, test a robot
circle against wall lines and a robot circle against pedestrian circles. A centre
that lies outside every obstacle polygon can therefore still start the episode
in collision. This module owns the geometry that closes that gap:

* :func:`robot_start_exclusions` pads walls and map bounds by the robot radius
  plus a margin, so robot starts are sampled only where the robot footprint fits.
* :func:`robot_obstacle_clearance` measures the robot-to-wall clearance that
  benchmark records keep for every episode (see ``robot_sf.sim.spawn_validation``).
* :func:`relocate_overlapping_pedestrians` moves pedestrians that overlap a robot
  footprint at reset to the nearest clear point, deterministically and without
  drawing random numbers, so seeds without an overlap keep their exact spawns.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from math import atan2, cos, dist, hypot, isfinite, pi, sin
from typing import TYPE_CHECKING, Any

from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union
from shapely.prepared import PreparedGeometry, prep

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

    from robot_sf.common.types import Vec2D
    from robot_sf.nav.map_config import MapDefinition

#: Extra surface clearance (metres) kept between spawned agents and walls or robots.
SPAWN_CLEARANCE_MARGIN_M = 0.1
#: Surface distance (metres) from a sampled robot goal to walls and map bounds under
#: ``footprint_clearance_v2``: the largest distance to a wall that a planner of the 0.2.0
#: release keeps by its own settings (``first_step_obstacle_clearance`` of the predictive CEM).
ROBOT_GOAL_WALL_DISTANCE_M = 0.35
#: Reason recorded on benchmark rows whose outcome is caused by a spawn overlap.
SPAWN_OVERLAP_INVALID_REASON = "spawn_overlap"

_RELOCATION_ANGLE_STEP_RAD = pi / 12.0
_RELOCATION_DISTANCE_STEPS_M = (0.0, 0.25, 0.5, 1.0, 1.5, 2.0)


def _obstacle_lines(map_def: MapDefinition) -> list[LineString]:
    """Return wall and map-bound segments exactly as the collision checker sees them."""
    lines: list[LineString] = []
    for x1, x2, y1, y2 in getattr(map_def, "obstacles_pysf", []) or []:
        if (x1, y1) == (x2, y2):
            continue
        lines.append(LineString([(x1, y1), (x2, y2)]))
    return lines


def _obstacle_polygons(map_def: MapDefinition) -> list[Polygon]:
    """Return obstacle polygons (interiors count as blocked space)."""
    polygons: list[Polygon] = []
    for obstacle in getattr(map_def, "obstacles", []) or []:
        for polygon in obstacle.iter_polygons():
            if not polygon.is_empty:
                polygons.append(polygon)
    return polygons


def _blocked_geometry(map_def: MapDefinition, clearance: float) -> Any:
    """Build the region whose points are closer than ``clearance`` to any wall or bound.

    Returns:
        A shapely geometry covering padded walls, obstacle interiors, and the
        area outside the ``clearance``-inset map bounds.
    """
    parts: list[Any] = [line.buffer(clearance) for line in _obstacle_lines(map_def)]
    parts.extend(_obstacle_polygons(map_def))
    x_min, x_max, y_min, y_max = map_def.get_map_bounds()
    outer = box(x_min - 1.0e3, y_min - 1.0e3, x_max + 1.0e3, y_max + 1.0e3)
    inner = box(x_min + clearance, y_min + clearance, x_max - clearance, y_max - clearance)
    parts.append(outer.difference(inner) if not inner.is_empty else outer)
    return unary_union(parts)


def robot_start_exclusions(
    map_def: MapDefinition,
    robot_radius: float,
    margin: float = SPAWN_CLEARANCE_MARGIN_M,
) -> list[PreparedGeometry]:
    """Return cached exclusion geometry for clearance-aware robot start sampling.

    A robot centre is admissible only when it is at least ``robot_radius + margin``
    away from every wall segment and map bound, and not inside an obstacle.

    Returns:
        One prepared geometry; a sample point intersecting it is rejected.
    """
    clearance = float(robot_radius) + float(margin)
    if not isfinite(clearance) or clearance < 0.0:
        raise ValueError(f"robot start clearance must be finite and >= 0 (got {clearance!r})")
    cache: dict[float, list[PreparedGeometry]] | None = getattr(
        map_def, "_robot_start_exclusion_cache", None
    )
    if cache is None:
        cache = {}
        map_def._robot_start_exclusion_cache = cache  # type: ignore[attr-defined]
    key = round(clearance, 9)
    if key not in cache:
        cache[key] = [prep(_blocked_geometry(map_def, clearance))]
    return cache[key]


def robot_obstacle_clearance(map_def: MapDefinition, xy: Vec2D, robot_radius: float) -> float:
    """Return the surface clearance between a robot footprint and the static map.

    Negative values mean the robot starts in collision with a wall, a map bound,
    or an obstacle interior (the latter reported as ``-robot_radius`` or less).

    Returns:
        Minimum distance from the robot surface to walls and bounds, in metres.
    """
    point = Point(float(xy[0]), float(xy[1]))
    x_min, x_max, y_min, y_max = map_def.get_map_bounds()
    if not (x_min <= point.x <= x_max and y_min <= point.y <= y_max):
        return -float(robot_radius)
    if any(polygon.contains(point) for polygon in _obstacle_polygons(map_def)):
        return -float(robot_radius)
    distances = [line.distance(point) for line in _obstacle_lines(map_def)]
    if not distances:
        return float("inf")
    return float(min(distances)) - float(robot_radius)


@dataclass
class PedestrianRelocationReport:
    """Rows moved off robot footprints at reset, and rows that could not be moved."""

    relocated: dict[int, tuple[Vec2D, Vec2D]] = field(default_factory=dict)
    unresolved: list[int] = field(default_factory=list)


def _pedestrian_blocked_geometry(map_def: MapDefinition, ped_radius: float) -> PreparedGeometry:
    """Return cached static geometry a pedestrian centre must not enter."""
    cache: dict[float, PreparedGeometry] | None = getattr(
        map_def, "_ped_relocation_block_cache", None
    )
    if cache is None:
        cache = {}
        map_def._ped_relocation_block_cache = cache  # type: ignore[attr-defined]
    key = round(float(ped_radius), 9)
    if key not in cache:
        cache[key] = prep(_blocked_geometry(map_def, float(ped_radius)))
    return cache[key]


def _wall_geometry(map_def: MapDefinition) -> PreparedGeometry:
    """Return cached unbuffered wall segments and obstacle interiors for line-of-sight checks."""
    cached: PreparedGeometry | None = getattr(map_def, "_ped_relocation_wall_cache", None)
    if cached is None:
        parts: list[Any] = [*_obstacle_lines(map_def), *_obstacle_polygons(map_def)]
        cached = prep(unary_union(parts)) if parts else prep(Point(1.0e9, 1.0e9))
        map_def._ped_relocation_wall_cache = cached  # type: ignore[attr-defined]
    return cached


@dataclass(frozen=True, kw_only=True)
class PedestrianRelocationOptions:
    """Select movable rows and an optional route-heading preference for relocation.

    rows limits which pedestrians can move. route_goals prefers a candidate whose
    new heading does not close on a robot; it never weakens either clearance margin.
    """

    rows: Sequence[int] | None = None
    route_goals: Sequence[Vec2D] | None = None


def relocate_overlapping_pedestrians(
    ped_xy: Sequence[Vec2D],
    ped_radius: float,
    robots: Sequence[tuple[Vec2D, float]],
    map_def: MapDefinition,
    margin: float = SPAWN_CLEARANCE_MARGIN_M,
    *,
    robot_margin: float | None = None,
    reaction_clearance_m: Sequence[float] | None = None,
    options: PedestrianRelocationOptions | None = None,
) -> PedestrianRelocationReport:
    """Find clear positions for pedestrians that overlap a robot footprint.

    The robot exclusion radius adds the larger of the scalar robot margin and
    ``margin + reaction_clearance_m[row]`` to the two agent radii. Each selected
    pedestrian inside that radius is
    moved along the ray from the robot through its current position, to the
    nearest point on the exclusion circle; if that point is blocked (walls, other
    pedestrians with margin, other robots, or a wall between the old and new
    position), paired rotated rays and slightly larger radii are tried. Clear
    candidates in each pair are ranked by geometric clearance, without preferring
    a handed direction. Route-following pairs preserve the original goal heading,
    and route-following pedestrians prefer a clear candidate whose
    route velocity does not close on a robot. No random numbers are drawn, so the
    global RNG stream and every non-overlapping spawn stay unchanged.

    Args:
        ped_xy: Current pedestrian positions.
        ped_radius: Pedestrian collision radius.
        robots: ``((x, y), radius)`` for each robot.
        map_def: Map providing walls and bounds.
        margin: Extra surface clearance to keep.
        robot_margin: Robot surface buffer; defaults to margin. Pedestrian-to-pedestrian
            spacing still uses margin, so a reaction buffer does not inflate crowd spacing.
        reaction_clearance_m: Extra robot surface clearance per row, beyond margin.
        options: Movable-row selection and optional non-closing route-heading preference.
            Both clearance margins still apply when every candidate closes on a robot.

    Returns:
        Report with ``row -> (old, new)`` moves and the rows left unresolved.
    """
    options = options or PedestrianRelocationOptions()
    rows, route_goals = options.rows, options.route_goals
    report = PedestrianRelocationReport()
    positions: list[Vec2D] = [(float(p[0]), float(p[1])) for p in ped_xy]
    movable = set(range(len(positions)) if rows is None else rows)
    blocked = _pedestrian_blocked_geometry(map_def, ped_radius)
    walls = _wall_geometry(map_def)
    base_robot_margin = margin if robot_margin is None else robot_margin
    for row in range(len(positions)):
        robot_margin = max(
            base_robot_margin,
            margin + (reaction_clearance_m[row] if reaction_clearance_m is not None else 0.0),
        )
        hit = _overlapping_robot(positions[row], robots, ped_radius, robot_margin)
        if hit is None:
            continue
        if row not in movable:
            report.unresolved.append(row)
            continue
        clear_candidates = [
            candidate
            for pair in _relocation_candidates(positions[row], hit, ped_radius, robot_margin)
            for candidate in _rank_relocation_pair(
                [
                    point
                    for point in pair
                    if _is_clear(
                        point,
                        row,
                        positions,
                        robots,
                        ped_radius,
                        margin,
                        (blocked, walls),
                        robot_margin=robot_margin,
                    )
                ],
                blocked,
                [point for other, point in enumerate(positions) if other != row],
                robots,
                ped_radius,
                route=(positions[row], route_goals[row]) if route_goals is not None else None,
            )
        ]
        # Prefer a non-closing route heading. A goal inside a robot footprint
        # makes that impossible: retain the full reaction buffer and route heading
        # instead of leaving the pedestrian at an overlapping original position.
        new_xy = next(
            (
                candidate
                for candidate in clear_candidates
                if route_goals is None
                or _route_heading_clears_robots(candidate, route_goals[row], robots)
            ),
            clear_candidates[0] if clear_candidates else None,
        )
        if new_xy is None:
            report.unresolved.append(row)
            continue
        report.relocated[row] = (positions[row], new_xy)
        positions[row] = new_xy
    return report


def relocate_generated_contact_spawns(
    ped_xy: Sequence[Vec2D],
    generated_count: int,
    ped_radius: float,
    map_def: MapDefinition,
) -> list[Vec2D]:
    """Clear generated starts while retaining authored actors at their given poses.

    Returns:
        Admitted spawn positions in the original row order.

    Raises:
        ValueError: The search found no layout within 1 m of each sampled start.
    """
    # Keep successful layouts unchanged. When earlier walkers have taken all
    # candidates for a later one, give that walker first choice on a fresh pass.
    # Always restart from the sampled positions so moves cannot accumulate.
    order = list(range(generated_count))
    for _ in range(8):
        positions = list(ped_xy)
        failed = _place_generated_walkers(positions, order, ped_radius, map_def)
        if failed is None:
            return positions
        if failed == order[0]:
            break  # Even without other generated walkers this start cannot fit.
        order.remove(failed)
        order.insert(0, failed)
    raise ValueError(f"contact spawn clearance failed for generated pedestrian row {failed}")


def _place_generated_walkers(
    positions: list[Vec2D],
    order: list[int],
    ped_radius: float,
    map_def: MapDefinition,
) -> int | None:
    """Place generated walkers in priority order, retaining the authored rows.

    Returns:
        The first row that could not be placed, or None on success.
    """
    # Tiny reserve for polygonal approximations of circular wall buffers.
    blocked = _pedestrian_blocked_geometry(map_def, ped_radius + 0.001)
    walls = _wall_geometry(map_def)
    occupied = positions[len(order) :]
    for row in order:
        origin = positions[row]
        clearance = 2 * ped_radius + 1e-8
        if not blocked.intersects(Point(origin)) and all(
            dist(origin, neighbor) >= clearance for neighbor in occupied
        ):
            occupied.append(origin)
            continue
        candidates = (
            (origin[0] + distance * cos(angle), origin[1] + distance * sin(angle))
            for distance in (0.05, 0.10, 0.20, 0.35, 0.50, 0.75, 1.0)
            for angle in (k * _RELOCATION_ANGLE_STEP_RAD for k in range(24))
        )
        candidate = next(
            (
                point
                for point in candidates
                if _is_clear(
                    point,
                    len(occupied),
                    [*occupied, origin],
                    (),
                    ped_radius,
                    1e-8,
                    (blocked, walls),
                )
            ),
            None,
        )
        if candidate is None:
            return row
        positions[row] = candidate
        occupied.append(candidate)
    return None


def _overlapping_robot(
    point: Vec2D,
    robots: Sequence[tuple[Vec2D, float]],
    ped_radius: float,
    margin: float,
) -> tuple[Vec2D, float] | None:
    """Return the first robot whose exclusion circle contains ``point``."""
    for robot_xy, robot_radius in robots:
        if dist(point, robot_xy) < float(robot_radius) + float(ped_radius) + float(margin):
            return robot_xy, robot_radius
    return None


def _relocation_candidates(
    point: Vec2D,
    robot: tuple[Vec2D, float],
    ped_radius: float,
    margin: float,
) -> Iterator[tuple[Vec2D, ...]]:
    """Yield paired positions on and just beyond a robot exclusion circle.

    The ray through the current position comes first, then rays rotated in 15 degree
    steps on both sides together, then the same sweep at slightly larger radii.
    """
    robot_xy, robot_radius = robot
    dx, dy = point[0] - robot_xy[0], point[1] - robot_xy[1]
    base_angle = atan2(dy, dx) if hypot(dx, dy) > 1e-9 else 0.0
    base_radius = float(robot_radius) + float(ped_radius) + float(margin) + 1e-6
    half_turn_steps = 12
    for extra in _RELOCATION_DISTANCE_STEPS_M:
        radius = base_radius + extra
        for k in range(half_turn_steps + 1):
            signs = (1.0, -1.0) if 0 < k < half_turn_steps else (1.0,)
            yield tuple(
                (
                    robot_xy[0] + radius * cos(base_angle + sign * k * _RELOCATION_ANGLE_STEP_RAD),
                    robot_xy[1] + radius * sin(base_angle + sign * k * _RELOCATION_ANGLE_STEP_RAD),
                )
                for sign in signs
            )


def _rank_relocation_pair(
    candidates: list[Vec2D],
    blocked: PreparedGeometry,
    neighbors: Sequence[Vec2D],
    robots: Sequence[tuple[Vec2D, float]],
    ped_radius: float,
    *,
    route: tuple[Vec2D, Vec2D] | None = None,
) -> list[Vec2D]:
    """Rank a clear pair by distances that commute with mirrors and rotations.

    For route followers, first preserve the intended heading toward their goal:
    prefer the smaller change from the original heading. Then prefer the largest
    minimum surface clearance and the sorted clearances to every feature. All
    scores use only dot products and distances, so transforming the whole scene
    transforms the chosen candidate. Nanometre rounding prevents noise from choosing
    a handed side. If the geometry cannot distinguish a pair, skip it: choosing
    either side in an exactly symmetric scene would break reflection symmetry.

    Returns:
        Distinguishable candidates in descending clearance order, or no candidates
        for an exact tie. The axial rays remain available later in the sweep.
    """
    if len(candidates) < 2:
        return candidates

    def score(candidate: Vec2D) -> tuple[float, ...]:
        clearances = [blocked.context.distance(Point(candidate))]
        clearances.extend(dist(candidate, other) - 2 * ped_radius for other in neighbors)
        clearances.extend(
            dist(candidate, robot_xy) - radius - ped_radius for robot_xy, radius in robots
        )
        ordered = sorted(round(clearance, 9) for clearance in clearances)
        if route is None:
            return tuple(ordered)
        start, goal = route
        original = (goal[0] - start[0], goal[1] - start[1])
        redirected = (goal[0] - candidate[0], goal[1] - candidate[1])
        length = hypot(*original) * hypot(*redirected)
        alignment = (
            (original[0] * redirected[0] + original[1] * redirected[1]) / length
            if length > 1e-12
            else 1.0
        )
        return (round(alignment, 9), *ordered)

    ranked = sorted(((score(candidate), candidate) for candidate in candidates), reverse=True)
    if ranked[0][0] == ranked[1][0]:
        return []
    return [candidate for _score, candidate in ranked]


def _is_clear(
    candidate: Vec2D,
    row: int,
    positions: Sequence[Vec2D],
    robots: Sequence[tuple[Vec2D, float]],
    ped_radius: float,
    margin: float,
    geometry: tuple[PreparedGeometry, PreparedGeometry],
    *,
    robot_margin: float | None = None,
) -> bool:
    """Return whether a relocation candidate is a clear, reachable position.

    The candidate must clear every robot exclusion circle, keep the pedestrian radius
    from walls and bounds, keep two pedestrian radii plus the margin from every other
    pedestrian, and be reachable in a straight line from the original position without
    crossing a wall (so a pedestrian is never moved through a wall).
    """
    blocked, walls = geometry
    if (
        _overlapping_robot(
            candidate, robots, ped_radius, margin if robot_margin is None else robot_margin
        )
        is not None
    ):
        return False
    if blocked.intersects(Point(candidate)):
        return False
    if walls.intersects(LineString([positions[row], candidate])):
        return False
    spacing = 2.0 * float(ped_radius) + float(margin)
    return all(
        other == row or dist(candidate, other_xy) >= spacing
        for other, other_xy in enumerate(positions)
    )


def _route_heading_clears_robots(
    point: Vec2D,
    goal: Vec2D,
    robots: Sequence[tuple[Vec2D, float]],
) -> bool:
    """Check the route heading at relocation.

    Returns:
        Whether a velocity toward the goal is non-closing on every robot.
    """
    vx, vy = goal[0] - point[0], goal[1] - point[1]
    return all(vx * (point[0] - xy[0]) + vy * (point[1] - xy[1]) >= -1e-9 for xy, _ in robots)


__all__ = [
    "SPAWN_CLEARANCE_MARGIN_M",
    "SPAWN_OVERLAP_INVALID_REASON",
    "PedestrianRelocationReport",
    "relocate_generated_contact_spawns",
    "relocate_overlapping_pedestrians",
    "robot_obstacle_clearance",
    "robot_start_exclusions",
]
