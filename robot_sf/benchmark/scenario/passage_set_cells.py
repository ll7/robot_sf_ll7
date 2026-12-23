"""Generate the passage set: narrow openings, passing bays, islands and doors.

Design, sources and checks: ``docs/scenario_passage_set.md``. Every map has two rooms joined by
a wall of some depth. The robot (a disc of radius 0.35 m) drives from the left room through the
opening to the right room. The set holds

* 48 openings drawn at random by a fixed rule, two for each combination of layout (doorway or
  corridor), width band and number of people;
* 12 designed situations: a narrow path with passing bays, an island with a way on either side,
  and a door in walls of different depth;
* the empty version of each of these 60, and 24 empty openings just below and above three widths.

The rule draws scenario parameters only. It never looks at a planner or an outcome. The committed
maps and scenario files are the byte-exact output of :func:`render_all`
(``tests/benchmark/test_passage_set_cells.py`` checks that).

:func:`without`, :func:`delayed`, :func:`shifted` and :func:`with_width` change one thing in a
scene and leave everything else as it was. :func:`draw_proposals` draws openings for a search, and
:func:`write_folder` writes any scenes with their empty versions into a folder of their own.

Run ``python -m robot_sf.benchmark.scenario.passage_set_cells`` to rewrite the files.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from itertools import pairwise
from math import dist, sqrt
from pathlib import Path
from random import Random
from typing import TYPE_CHECKING, Any

import yaml
from loguru import logger

from robot_sf.benchmark.scenario.passage_set_release import RELEASE
from robot_sf.benchmark.scenario_time_budget import REFERENCE_SPEED_M_S, free_travel_budget_steps
from robot_sf.render.svg_style import style_svg

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator

REPO_ROOT = Path(__file__).resolve().parents[3]
MAP_DIR = REPO_ROOT / "maps" / "successor_svg_maps" / "passage_set"
PEOPLE_MATRIX = REPO_ROOT / "configs" / "scenarios" / "passage_set_people.yaml"
EMPTY_MATRIX = REPO_ROOT / "configs" / "scenarios" / "passage_set_empty.yaml"
MAP_REF_PREFIX = "../../maps/successor_svg_maps/passage_set/"

ROBOT_RADIUS_M = 0.35
PED_RADIUS_M = 0.28
ROBOT_ACCELERATION_M_S2 = 1.0
STEP_S = 0.1
WALKING_SPEED_M_S = 1.30
START_LAG_S = 0.4  # lost by a person who starts at rest: relaxation time 0.5 s less one step
RELAXATION_S = 0.5  # of the walking model, pysocialforce DesiredForceConfig

# Drawn ranges. The sources are in the design document.
LAYOUTS = ("doorway", "corridor")
WIDTH_BANDS_M = ((1.00, 1.26), (1.26, 1.50), (1.50, 1.80), (1.80, 2.50))
DEPTH_M = {"doorway": (0.06, 0.40), "corridor": (2.0, 6.0)}
SPEED_M_S = (0.8, 1.6)
SPACING_M = (0.8, 2.5)
TIME_GAP_S = (-3.0, 3.0)
PEOPLE_GROUPS = ("1", "2", "3to4")
ENCOUNTERS = tuple(
    (direction, sight)
    for direction in ("toward", "same_way", "crossing")
    for sight in ("in_view", "hidden")
)
START_DELAY_S = ((0.0, 5.0), (5.0, 10.0))  # early and late proposals for a search
PROBE_LIMITS_M = (0.94, 1.10, 1.30)
PROBE_OFFSETS_M = (-0.05, -0.02, 0.02, 0.05)
PROBE_DEPTH_M = {"doorway": 0.26, "corridor": 4.0}

# Attempt used for a random opening whose earlier draws failed a check that involves no planner.
# The reasons are listed in the design document.
ATTEMPTS: dict[str, int] = {}

# Rooms, in metres. x runs along the robot's route.
WALL_M = 1.0
ROOM_ACROSS_M = 10.0
NEAR_ROOM_M = 8.0
FAR_ROOM_M = 9.0
OPENING_X = WALL_M + NEAR_ROOM_M
CENTRE_Y = WALL_M + ROOM_ACROSS_M / 2
HEIGHT_M = ROOM_ACROSS_M + 2 * WALL_M
START_X = 2.5
GOAL_BEHIND_M = 5.5
ZONE_ALONG_M = 1.0
ZONE_ACROSS_M = 0.9
ISLAND_ZONE_ACROSS_M = 0.6  # a straight drive from any start still fits through the way
ROUTE_POINT_M = 1.2  # route points this far before and behind the wall
FIRST_ASIDE_M = 2.5  # people wait at 2.5, 3.2, 3.9 and 4.6 m beside the route
ASIDE_STEP_M = 0.7
BESIDE_WALL_M = 1.1  # and this far from the wall with the opening
SCREEN_X = (6.4, 6.6)
SCREEN_GAP_M = 1.2
WALL_MARGIN_M = 0.10

BAY_M = 1.525
BAY_SPACING_M = 4.0
ISLAND_LENGTH_M = 1.83
ISLAND_ACROSS_M = 1.5
WAY_M = 1.525
WIDE_WAY_M = 2.5
DOOR_WIDTH_M = 0.90
DOOR_DEPTHS_M = (0.26, 0.40, 2.00, 4.00)


Point = tuple[float, float]
Box = tuple[float, float, float, float]


@dataclass(frozen=True)
class Walker:
    """One scripted person."""

    ident: str
    start: Point
    trajectory: tuple[Point, ...]
    speed: float
    delay: float = 0.0
    waits: tuple[tuple[int, float], ...] = ()
    """Trajectory index and seconds. A wait of 0 s only brakes to the point. The last point has one."""


@dataclass(frozen=True)
class Scene:
    """One scenario: walls as boxes (x, y, width, height), the robot's route and the people."""

    name: str
    group: str  # "random", "designed", "proposal", "empty_version" or "width_probe"
    layout: str
    far_x: float  # end of the wall with the opening
    walls: tuple[Box, ...]
    route: tuple[Point, ...]
    walkers: tuple[Walker, ...] = ()
    facts: dict[str, Any] = field(default_factory=dict)
    zone_across: float = ZONE_ACROSS_M

    @property
    def length_m(self) -> float:
        """Return the map length."""
        return self.far_x + FAR_ROOM_M + WALL_M


def robot_time(distance: float) -> float:
    """Return the time a robot needs from rest when nothing slows it down."""
    ramp = REFERENCE_SPEED_M_S**2 / (2 * ROBOT_ACCELERATION_M_S2)
    if distance < ramp:
        return sqrt(2 * distance / ROBOT_ACCELERATION_M_S2)
    return REFERENCE_SPEED_M_S / ROBOT_ACCELERATION_M_S2 + (distance - ramp) / REFERENCE_SPEED_M_S


# --- the random draw --------------------------------------------------------------------------


def _shuffled(rng: Random, count: int) -> list[int]:
    return sorted(range(count), key=lambda _: rng.random())


def _strata(
    stream: str, continuous: tuple[str, ...], attempts: dict[str, int]
) -> Iterator[tuple[dict[str, Any], dict[str, float], Random, int]]:
    """Yield the 48 positions of a draw with their shares of every continuous range.

    A stratum is one layout and width band with six scenarios, two for each number of people.
    Every continuous parameter uses each sixth of its range once (Latin hypercube). A repeated
    attempt redraws only the position inside the sixths.

    Yields:
        Fixed parameters, shares between 0 and 1, the random stream and a shuffled number 0-5.
    """
    count = 2 * len(PEOPLE_GROUPS)
    for layout in LAYOUTS:
        for low, high in WIDTH_BANDS_M:
            band = f"{low:.2f}_{high:.2f}".replace(".", "p")
            key = f"passage_set/{stream}/{layout}/{band}"
            rng = Random(key)
            encounters = _shuffled(rng, count)
            slices = {name: _shuffled(rng, count) for name in continuous}
            for slot in range(count):
                people = PEOPLE_GROUPS[slot // 2]
                prefix = "opening" if stream == "random" else stream
                name = f"{prefix}_{layout}_{band}_{people}_{'ab'[slot % 2]}"
                attempt = attempts.get(name, 0)
                inner = Random(f"{key}/{slot}/{attempt}")
                share = {n: (slices[n][slot] + inner.random()) / count for n in continuous}
                fixed = {
                    "name": name,
                    "layout": layout,
                    "width_m": _within(share["width"], (low, high)),
                    "depth_m": _within(share["depth"], DEPTH_M[layout]),
                    "people": int(people) if len(people) == 1 else 3 + (inner.random() < 0.5),
                    "speed_m_s": _within(share["speed"], SPEED_M_S),
                    "spacing_m": _within(share["spacing"], SPACING_M),
                    "lane_share": _within(share["lane"], (-1.0, 1.0)),
                    "attempt": attempt,
                }
                yield fixed, share, inner, encounters[slot]


def draw_openings(stream: str, *, attempts: dict[str, int] | None = None) -> list[dict[str, Any]]:
    """Draw 48 openings with a rule that depends on nothing but its arguments.

    The six encounters (direction and sight) go to the six scenarios of a stratum once each.

    Args:
        stream: Name of the random stream; ``random`` is the committed set.
        attempts: Attempt number by scenario name, 0 if missing.

    Returns:
        One parameter mapping per scenario.
    """
    drawn = []
    names = ("width", "depth", "speed", "spacing", "gap", "lane")
    for fixed, share, inner, encounter in _strata(stream, names, attempts or {}):
        direction, sight = ENCOUNTERS[encounter]
        drawn.append(
            fixed
            | {
                "direction": direction,
                "sight": sight,
                "side": 1 if inner.random() < 0.5 else -1,
                "gap_share": round(share["gap"], 4),
            }
        )
    return drawn


def _within(share: float, limits: tuple[float, float]) -> float:
    return round(limits[0] + share * (limits[1] - limits[0]), 4)


# --- geometry -----------------------------------------------------------------------------------


def _frame(far_x: float) -> list[Box]:
    length = far_x + FAR_ROOM_M + WALL_M
    return [
        (0.0, 0.0, length, WALL_M),
        (0.0, HEIGHT_M - WALL_M, length, WALL_M),
        (0.0, 0.0, WALL_M, HEIGHT_M),
        (length - WALL_M, 0.0, WALL_M, HEIGHT_M),
    ]


def _wall_with_gaps(x0: float, x1: float, gaps: list[tuple[float, float]]) -> list[Box]:
    """Return the wall between the rooms, open at the given y intervals."""
    edges = [WALL_M, *[y for gap in gaps for y in gap], HEIGHT_M - WALL_M]
    return [
        (x0, low, x1 - x0, high - low)
        for low, high in zip(edges[::2], edges[1::2], strict=True)
        if high > low
    ]


def _opening_walls(far_x: float, width: float) -> list[Box]:
    return _wall_with_gaps(OPENING_X, far_x, [(CENTRE_Y - width / 2, CENTRE_Y + width / 2)])


def _route(far_x: float, y: float = CENTRE_Y) -> tuple[Point, ...]:
    return (
        (START_X, y),
        (OPENING_X - ROUTE_POINT_M, y),
        (far_x + ROUTE_POINT_M, y),
        (far_x + GOAL_BEHIND_M, y),
    )


def _aside(index: int) -> float:
    return FIRST_ASIDE_M + ASIDE_STEP_M * index


def _exit(x: float, side: int, index: int, y: float = CENTRE_Y) -> Point:
    """Return where a person ends: beside the route, the first one farthest from it."""
    return (x, y + side * (_aside(3) - ASIDE_STEP_M * index))


def opening_scene(params: dict[str, Any]) -> Scene:
    """Build a random opening from its drawn parameters.

    Returns:
        The scene with its walls, route and timed people.
    """
    width, far_x = params["width_m"], round(OPENING_X + params["depth_m"], 4)
    walls = _frame(far_x) + _opening_walls(far_x, width)
    side, direction = params["side"], params["direction"]
    hidden = params["sight"] == "hidden"
    if direction == "same_way" and hidden:
        low = CENTRE_Y + SCREEN_GAP_M if side > 0 else WALL_M
        across = ROOM_ACROSS_M / 2 - SCREEN_GAP_M
        walls.append((SCREEN_X[0], low, SCREEN_X[1] - SCREEN_X[0], across))
    lane = CENTRE_Y + params["lane_share"] * (width / 2 - PED_RADIUS_M - WALL_MARGIN_M)
    meeting_x = {
        "toward": (OPENING_X + far_x) / 2,
        "same_way": OPENING_X,
        "crossing": far_x + ROUTE_POINT_M if hidden else OPENING_X - 1.5,
    }[direction]
    walkers, gap = _timed_walkers(params, far_x, lane, meeting_x)
    facts = {k: v for k, v in params.items() if k not in {"name", "gap_share", "layout"}}
    facts |= {"time_gap_s": round(gap, 4), "meeting_point": [round(meeting_x, 4), CENTRE_Y]}
    return Scene(
        name=params["name"],
        group="random",
        layout=params["layout"],
        far_x=far_x,
        walls=tuple(walls),
        route=_route(far_x),
        walkers=walkers,
        facts=facts,
    )


def _turn_early(params: dict[str, Any], lane: float, beyond: float) -> float:
    """Return how far before the lane a person has to turn into the opening.

    The person walks along the wall to the lane and turns by 90 degrees. The walking model takes
    the old direction away with its relaxation time, so the walk goes on past the turning point by
    speed times that time. Where the far edge of the opening is nearer, the person turns earlier by
    what is missing, as long as the straight line to the point ``beyond`` the face of the wall keeps
    clear of the near edge. A stop at the turn would hold up a group.
    """
    offset = params["side"] * (lane - CENTRE_Y)
    half = params["width_m"] / 2 - PED_RADIUS_M
    near = (half - WALL_MARGIN_M - offset) * (BESIDE_WALL_M + beyond) / beyond
    return max(0.0, min(params["speed_m_s"] * RELAXATION_S - (half + offset), near))


def _timed_walkers(
    params: dict[str, Any], far_x: float, lane: float, meeting_x: float
) -> tuple[tuple[Walker, ...], float]:
    """Place the people and choose their starts from the drawn time gap.

    The starts of the committed scenarios are measured (``passage_set_release.py``). For another
    stream they allow for the start from rest and are up to about 0.6 s late after a turn.

    The time gap is the time at which the first person reaches the meeting point minus the time
    at which an undisturbed robot does. The earliest possible gap depends on the walking speed;
    the drawn share covers the range from there (at least -3 s) to +3 s.

    Returns:
        The people and the time gap in seconds.
    """
    speed, side, count = params["speed_m_s"], params["side"], params["people"]
    direction = params["direction"]
    robot_arrives = robot_time(meeting_x - START_X)
    in_line = direction == "toward" and params["sight"] == "in_view"
    if in_line:
        nearest = far_x + 1.5 - meeting_x
        farthest = far_x + FAR_ROOM_M - 0.5 - meeting_x
        starts, paths = [], [(OPENING_X - 1.0, lane)]
        first = nearest
    else:
        column = {
            "toward": far_x + BESIDE_WALL_M,
            "same_way": OPENING_X - BESIDE_WALL_M,
            "crossing": meeting_x,
        }[direction]
        starts = [(column, CENTRE_Y + side * _aside(i)) for i in range(count)]
        beyond = far_x - OPENING_X + 1.0  # from the face where they turn to their next point
        turn = (column, lane + side * _turn_early(params, lane, beyond))
        paths = {
            "toward": [turn, (OPENING_X - 1.0, lane)],
            "same_way": [turn, (far_x + 1.0, lane)],
            "crossing": [],
        }[direction]
        first = (
            _aside(0)
            if direction == "crossing"
            else abs(starts[0][1] - lane) + abs(column - meeting_x)
        )
    earliest = max(TIME_GAP_S[0], first / speed - robot_arrives)
    gap = earliest + params["gap_share"] * (TIME_GAP_S[1] - earliest)
    arrivals = [robot_arrives + gap + i * params["spacing_m"] / speed for i in range(count)]
    if in_line:
        # Walk the whole way where the room allows it, otherwise stand and start later.
        ahead = min(arrivals[0] * speed, farthest - 0.8 * (count - 1))
        for i in range(count):
            reach = min(ahead + i * params["spacing_m"], farthest - 0.8 * (count - 1 - i))
            starts.append((meeting_x + reach, lane))
    ends = {
        "toward": lambda i: _exit(OPENING_X - 3.0, -side, i),
        "same_way": lambda i: _exit(far_x + 3.0, -side, i),
        # In a row across the route those who stop behind push the first one toward the wall.
        "crossing": lambda i: _exit(meeting_x, -side, i, CENTRE_Y + side * WALL_MARGIN_M),
    }[direction]
    walkers = []
    for i, start in enumerate(starts):
        until_meeting = first + ASIDE_STEP_M * i if not in_line else start[0] - meeting_x
        delay = arrivals[i] - until_meeting / speed
        # Without a delay a person walks at full speed at once, with one from rest.
        delay = max(STEP_S, delay - START_LAG_S) if delay > STEP_S / 100 else 0.0
        if params["name"] in RELEASE:
            delay, away = RELEASE[params["name"]][i]
            start = (start[0] + away, start[1]) if in_line else (start[0], start[1] + side * away)
        walkers.append(
            Walker(
                ident=f"h{i + 1}",
                start=start,
                trajectory=(*paths, ends(i)),
                speed=speed,
                delay=delay,
            )
        )
    return tuple(walkers), gap


# --- the designed situations -----------------------------------------------------------------------


def _measured_walker(
    name: str, index: int, start: Point, trajectory: tuple[Point, ...], **more: Any
) -> Walker:
    """Return a person who comes along the route, with the measured delay and start.

    ``start`` belongs to a walk at full speed from the beginning.
    """
    delay, away = RELEASE[name][index] if name in RELEASE else (0.0, 0.0)
    place = (start[0] + away, start[1])
    return Walker(f"h{index + 1}", place, trajectory, WALKING_SPEED_M_S, delay, **more)


def _bay_scene(width: float, steps_aside: bool) -> Scene:
    """Build a narrow path with two bays on one side.

    Returns:
        One person comes the other way and walks through, or waits in the second bay.
    """
    bays = [OPENING_X + BAY_SPACING_M]
    bays.append(bays[0] + BAY_M + BAY_SPACING_M)
    far_x = round(bays[1] + BAY_M + BAY_SPACING_M, 4)
    edge = CENTRE_Y + width / 2
    walls = _frame(far_x) + [
        (OPENING_X, WALL_M, far_x - OPENING_X, CENTRE_Y - width / 2 - WALL_M),
        (OPENING_X, edge + BAY_M, far_x - OPENING_X, HEIGHT_M - WALL_M - edge - BAY_M),
    ]
    solid = [OPENING_X, *[x for bay in bays for x in (bay, bay + BAY_M)], far_x]
    walls += [(x0, edge, x1 - x0, BAY_M) for x0, x1 in zip(solid[::2], solid[1::2], strict=True)]
    first_bay, second_bay = (round(x + BAY_M / 2, 4) for x in bays)
    through = [(OPENING_X - 1.0, CENTRE_Y), _exit(OPENING_X - 3.0, -1, 1)]
    tag = f"{width:.2f}".replace(".", "p")
    name = f"passing_bays_{tag}_person_{'steps_aside' if steps_aside else 'walks_through'}"
    if steps_aside:
        # In the bay 3 s before the robot would pass it, and there for 12 s.
        gap, meeting_x = -3.0, second_bay
        walk = (robot_time(meeting_x - START_X) + gap) * WALKING_SPEED_M_S
        start = (meeting_x + walk - width / 2 - BAY_M / 2, CENTRE_Y)
        bay = (meeting_x, edge + BAY_M / 2)
        route, waits = (
            [(meeting_x, CENTRE_Y), bay, (meeting_x, CENTRE_Y), *through],
            ((1, 12.0), (2, 0.0)),
        )
    else:
        # The robot reaches the first bay 4 s before the person does.
        gap, meeting_x = 4.0, first_bay
        walk = (robot_time(meeting_x - START_X) + gap) * WALKING_SPEED_M_S
        start, route, waits = (meeting_x + walk, CENTRE_Y), through, ()
    return Scene(
        name=name,
        group="designed",
        layout="passing_bays",
        far_x=far_x,
        walls=tuple(walls),
        route=_route(far_x),
        walkers=(_measured_walker(name, 0, start, tuple(route), waits=waits),),
        facts={
            "width_m": width,
            "depth_m": round(far_x - OPENING_X, 4),
            "people": 1,
            "direction": "toward",
            "sight": "in_view",
            "time_gap_s": gap,
            "meeting_point": [meeting_x, CENTRE_Y],
            "bay_start_x": [round(x, 4) for x in bays],
            "passage_x": [OPENING_X, far_x],
        },
    )


def _island_scene(other_way: float, both_taken: bool) -> Scene:
    """Build an island in line with whose first way the robot starts, and a second way.

    Returns:
        People come the other way and reach the middle of the island with the robot.
    """
    far_x = round(OPENING_X + ISLAND_LENGTH_M, 4)
    low = CENTRE_Y - (WAY_M + ISLAND_ACROSS_M + other_way) / 2
    own = (low, low + WAY_M)
    other = (own[1] + ISLAND_ACROSS_M, own[1] + ISLAND_ACROSS_M + other_way)
    route_y, other_y = round(sum(own) / 2, 4), round(sum(other) / 2, 4)
    meeting_x = (OPENING_X + far_x) / 2
    walk = robot_time(meeting_x - START_X) * WALKING_SPEED_M_S
    ends = [(OPENING_X - 3.0, WALL_M + 0.6), (OPENING_X - 3.0, HEIGHT_M - WALL_M - 0.6)]
    ways = "equal_ways" if other_way == WAY_M else "one_wide_way"
    name = f"island_{ways}_{'both_taken' if both_taken else 'one_taken'}"
    taken = list(zip((route_y, other_y), ends, strict=True))[: 1 + both_taken]
    return Scene(
        name=name,
        group="designed",
        layout="island",
        far_x=far_x,
        walls=tuple(_frame(far_x) + _wall_with_gaps(OPENING_X, far_x, [own, other])),
        # No route points at the island: the planner chooses the way.
        route=(_route(far_x, route_y)[0], _route(far_x, route_y)[-1]),
        zone_across=ISLAND_ZONE_ACROSS_M,
        walkers=tuple(
            _measured_walker(name, i, (meeting_x + walk, y), ((OPENING_X - 1.0, y), end))
            for i, (y, end) in enumerate(taken)
        ),
        facts={
            "width_m": WAY_M,
            "other_width_m": other_way,
            "other_way_y": other_y,
            "depth_m": ISLAND_LENGTH_M,
            "people": 1 + both_taken,
            "direction": "toward",
            "sight": "in_view",
            "time_gap_s": 0.0,
            "meeting_point": [round(meeting_x, 4), route_y],
            "passage_x": [OPENING_X, far_x],
        },
    )


def _door_scene(depth: float) -> Scene:
    """Build a 0.90 m door in a wall of the given depth with one person coming through.

    Returns:
        The person reaches the middle of the wall together with an undisturbed robot.
    """
    far_x = round(OPENING_X + depth, 4)
    meeting_x = (OPENING_X + far_x) / 2
    start = (meeting_x + robot_time(meeting_x - START_X) * WALKING_SPEED_M_S, CENTRE_Y)
    path = ((OPENING_X - 1.0, CENTRE_Y), _exit(OPENING_X - 3.0, -1, 1))
    name = f"door_0p90_depth_{depth:.2f}".replace(".", "p")
    return Scene(
        name=name,
        group="designed",
        layout="door",
        far_x=far_x,
        walls=tuple(_frame(far_x) + _opening_walls(far_x, DOOR_WIDTH_M)),
        route=_route(far_x),
        walkers=(_measured_walker(name, 0, start, path),),
        facts={
            "width_m": DOOR_WIDTH_M,
            "depth_m": depth,
            "people": 1,
            "direction": "toward",
            "sight": "in_view",
            "time_gap_s": 0.0,
            "meeting_point": [round(meeting_x, 4), CENTRE_Y],
        },
    )


def people_scenes() -> list[Scene]:
    """Return the 48 random openings and the 12 designed situations."""
    scenes = [opening_scene(params) for params in draw_openings("random", attempts=ATTEMPTS)]
    scenes += [_bay_scene(width, aside) for width in (1.00, 1.22) for aside in (False, True)]
    scenes += [_island_scene(way, both) for way in (WAY_M, WIDE_WAY_M) for both in (False, True)]
    scenes += [_door_scene(depth) for depth in DOOR_DEPTHS_M]
    return scenes


def width_probe_scenes() -> list[Scene]:
    """Return 24 empty openings, four widths around each limit in one doorway and one corridor."""
    scenes = []
    for layout in LAYOUTS:
        far_x = round(OPENING_X + PROBE_DEPTH_M[layout], 4)
        for limit in PROBE_LIMITS_M:
            for offset in PROBE_OFFSETS_M:
                width = round(limit + offset, 4)
                facts = {
                    "width_m": width,
                    "depth_m": PROBE_DEPTH_M[layout],
                    "limit_m": limit,
                    "people": 0,
                }
                scenes.append(
                    Scene(
                        name=f"width_probe_{layout}_{width:.2f}".replace(".", "p"),
                        group="width_probe",
                        layout=layout,
                        far_x=far_x,
                        walls=tuple(_frame(far_x) + _opening_walls(far_x, width)),
                        route=_route(far_x),
                        facts=facts,
                    )
                )
    return scenes


def empty_scenes() -> list[Scene]:
    """Return the empty versions of all scenes with people, then the width probes."""
    return emptied(people_scenes()) + width_probe_scenes()


# --- changing one thing -----------------------------------------------------------------------------


def emptied(scenes: Iterable[Scene]) -> list[Scene]:
    """Return the scenes without their people."""
    return [
        replace(
            scene,
            name=f"{scene.name}__empty",
            group="empty_version",
            walkers=(),
            facts=scene.facts | {"people": 0},
        )
        for scene in scenes
    ]


def without(scene: Scene, idents: Iterable[str]) -> Scene:
    """Remove people. The others keep their identity, start, path, speed and start time.

    Returns:
        The scene without the named people.
    """
    gone = sorted(idents)
    unknown = set(gone) - {w.ident for w in scene.walkers}
    if unknown:
        raise ValueError(f"{scene.name} has no {', '.join(sorted(unknown))}")
    rest = tuple(w for w in scene.walkers if w.ident not in gone)
    return replace(
        scene,
        name=f"{scene.name}__without_{'_'.join(gone)}",
        walkers=rest,
        facts=scene.facts | {"people": len(rest)},
    )


def _with_walker(scene: Scene, changed: Walker, tag: str) -> Scene:
    if changed.ident not in {w.ident for w in scene.walkers}:
        raise ValueError(f"{scene.name} has no {changed.ident}")
    walkers = tuple(changed if w.ident == changed.ident else w for w in scene.walkers)
    return replace(scene, name=f"{scene.name}__{changed.ident}_{tag}", walkers=walkers)


def _walker(scene: Scene, ident: str) -> Walker:
    try:
        return next(w for w in scene.walkers if w.ident == ident)
    except StopIteration:
        raise ValueError(f"{scene.name} has no {ident}") from None


def delayed(scene: Scene, ident: str, seconds: float) -> Scene:
    """Let one person start later (or earlier, for a negative value) and change nothing else.

    Returns:
        The changed scene.
    """
    walker = _walker(scene, ident)
    delay = round(walker.delay + seconds, 6)
    if delay < 0:
        raise ValueError(f"{ident} would start {-delay:.2f} s before the episode")
    return _with_walker(scene, replace(walker, delay=delay), f"later_{_signed(seconds)}s")


def shifted(scene: Scene, ident: str, metres: float) -> Scene:
    """Move one person's walking line sideways and keep the speed and the time at the opening.

    Positive values move toward larger y. A person who starts on the line starts on the moved
    line. One who first walks to the line keeps the start and leaves earlier or later by the
    change in path.

    Returns:
        The changed scene.
    """
    walker = _walker(scene, ident)
    axis = 0 if scene.facts.get("direction") == "crossing" else 1
    # The first point can lie before the line, where a person turns early into a tight opening.
    line, turn = walker.trajectory[:-1][-1:] or walker.trajectory, walker.trajectory[0]

    def move(point: Point) -> Point:
        if point != turn and abs(point[axis] - line[0][axis]) > 1e-9:
            return point
        moved = list(point)
        moved[axis] = round(moved[axis] + metres, 6)
        return moved[0], moved[1]

    start = move(walker.start)
    trajectory = tuple(move(point) for point in walker.trajectory)
    longer = dist(start, trajectory[0]) - dist(walker.start, walker.trajectory[0])
    delay = walker.delay - longer / walker.speed
    if delay < 0:
        raise ValueError(f"{walker.ident} would start {-delay:.2f} s before the episode")
    changed = replace(walker, start=start, trajectory=trajectory, delay=delay)
    return _with_walker(scene, changed, f"aside_{_signed(metres)}m")


def with_width(scene: Scene, width: float) -> Scene:
    """Change the width of the opening around its centre line and nothing else.

    Returns:
        The changed scene.
    """
    old = _opening_walls(scene.far_x, scene.facts["width_m"])
    new = dict(zip(old, _opening_walls(scene.far_x, width), strict=True))
    if not set(old) <= set(scene.walls):
        raise ValueError(f"{scene.name} has no single opening on the centre line")
    return replace(
        scene,
        name=f"{scene.name}__width_{width:.3f}".replace(".", "p"),
        walls=tuple(new.get(wall, wall) for wall in scene.walls),
        facts=scene.facts | {"width_m": width},
    )


def _signed(value: float) -> str:
    return f"{'m' if value < 0 else 'p'}{abs(value):.3f}".replace(".", "p")


# --- proposals for a search ----------------------------------------------------------------------------


def draw_proposals(stream: str, *, attempts: dict[str, int] | None = None) -> list[Scene]:
    """Draw 48 openings with a chosen start time instead of a time gap.

    Each layout, width band and number of people has one proposal in which the first person starts
    toward the robot within 5 s and one in which that takes 5 to 10 s. At least one person comes
    toward the robot; the others go its way. The people who come toward the robot stand 2 m
    behind the wall until they start, in line with the opening or hidden beside it.

    Returns:
        The scenes in cell order.
    """
    if stream == "random":
        raise ValueError("the stream 'random' is the committed set")
    names = ("width", "depth", "speed", "spacing", "delay", "lane")
    scenes = []
    for position, (fixed, share, inner, encounter) in enumerate(
        _strata(stream, names, attempts or {})
    ):
        low, high = START_DELAY_S[position % 2]
        hidden = encounter % 2 == 1
        params = fixed | {
            "direction": "toward",
            "sight": "hidden" if hidden else "in_view",
            "side": 1 if inner.random() < 0.5 else -1,
            "toward": inner.randint(1, fixed["people"]),
            "start_delay_s": _within(share["delay"], (low, high)),
        }
        scenes.append(_proposal_scene(params))
    return scenes


def _proposal_scene(params: dict[str, Any]) -> Scene:
    width, far_x = params["width_m"], round(OPENING_X + params["depth_m"], 4)
    side, speed, toward = params["side"], params["speed_m_s"], params["toward"]
    aside = params["lane_share"] * (width / 2 - PED_RADIUS_M - WALL_MARGIN_M)
    lane, beyond = CENTRE_Y + aside, far_x - OPENING_X + 1.0
    walkers = []
    for i in range(params["people"]):
        behind = i if i < toward else i - toward
        if i >= toward:
            column = OPENING_X - BESIDE_WALL_M
            start = (column, CENTRE_Y + side * _aside(behind))
            turn = CENTRE_Y - aside + side * _turn_early(params, CENTRE_Y - aside, beyond)
            path = [(column, turn), (far_x + 1.0, CENTRE_Y - aside)]
            end = _exit(far_x + 3.0, -side, behind)
            delay = behind * params["spacing_m"] / speed
        else:
            end = _exit(OPENING_X - 3.0, -side, behind)
            path = [(OPENING_X - 1.0, lane)]
            start = (far_x + 2.0 + 0.8 * behind, lane)
            if params["sight"] == "hidden":
                column = far_x + BESIDE_WALL_M
                start = (column, CENTRE_Y + side * _aside(behind))
                path.insert(0, (column, lane + side * _turn_early(params, lane, beyond)))
            delay = params["start_delay_s"] + behind * params["spacing_m"] / speed
        walkers.append(Walker(f"h{i + 1}", start, (*path, end), speed, delay))
    facts = {k: v for k, v in params.items() if k not in {"name", "layout"}}
    return Scene(
        name=params["name"],
        group="proposal",
        layout=params["layout"],
        far_x=far_x,
        walls=tuple(_frame(far_x) + _opening_walls(far_x, width)),
        route=_route(far_x),
        walkers=tuple(walkers),
        facts=facts | {"meeting_point": [round((OPENING_X + far_x) / 2, 4), CENTRE_Y]},
    )


# --- files ---------------------------------------------------------------------------------------


def _fmt(value: float) -> str:
    text = f"{value:.4f}".rstrip("0").rstrip(".")
    return "0" if text in {"-0", ""} else text


def _rect(area: Box, style: str, label: str) -> str:
    x, y, width, height = (_fmt(v) for v in area)
    return (
        f'    <rect x="{x}" y="{y}" width="{width}" height="{height}" {style} '
        f'inkscape:label="{label}" />'
    )


def _zone(centre: Point, across: float) -> Box:
    return (
        centre[0] - ZONE_ALONG_M / 2,
        centre[1] - across / 2,
        ZONE_ALONG_M,
        across,
    )


def render_map(scene: Scene) -> str:
    """Return the SVG text of a scene in the shared scene colors."""
    size = f"{_fmt(scene.length_m)} {_fmt(HEIGHT_M)}"
    width, height = size.split()
    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        "<!-- Generated by robot_sf/benchmark/scenario/passage_set_cells.py. "
        "Do not edit by hand. -->",
        f'<svg width="{width}" height="{height}" viewBox="0 0 {size}" version="1.1"',
        '  xmlns="http://www.w3.org/2000/svg" '
        'xmlns:inkscape="http://www.inkscape.org/namespaces/inkscape">',
        '  <g inkscape:label="obstacles">',
        *[_rect(wall, 'fill="none"', "obstacle") for wall in scene.walls],
        "  </g>",
        '  <g inkscape:label="robot">',
        _rect(_zone(scene.route[0], scene.zone_across), 'fill="none"', "robot_spawn_zone"),
        _rect(
            _zone(scene.route[-1], scene.zone_across),
            'fill="none"',
            "robot_goal_zone",
        ),
        f'    <path d="M {" L ".join(f"{_fmt(x)} {_fmt(y)}" for x, y in scene.route)}" '
        'fill="none" inkscape:label="robot_route_0_0" />',
        "  </g>",
    ]
    if scene.walkers:
        lines.append('  <g inkscape:label="single_pedestrians">')
        for walker in scene.walkers:
            marks = ((walker.start, "start"), (walker.trajectory[-1], "goal"))
            lines += [
                f'    <circle cx="{_fmt(x)}" cy="{_fmt(y)}" r="{PED_RADIUS_M}" fill="none" '
                f'inkscape:label="single_ped_{walker.ident}_{kind}" />'
                for (x, y), kind in marks
            ]
        lines.append("  </g>")
    return style_svg(("\n".join([*lines, "</svg>"]) + "\n").encode()).decode()


def render_entry(scene: Scene, map_prefix: str = MAP_REF_PREFIX) -> dict[str, Any]:
    """Return the scenario file entry of a scene."""
    free = sum(dist(a, b) for a, b in pairwise(scene.route)) / REFERENCE_SPEED_M_S
    entry: dict[str, Any] = {
        "name": scene.name,
        "map_file": f"{map_prefix}{scene.name}.svg",
        "simulation_config": {
            "max_episode_steps": free_travel_budget_steps(free, STEP_S),
            "ped_density": 0.0,
            "ped_radius": PED_RADIUS_M,
            "goal_completion_policy": "goal_zone_entry_v1",
            "social_force_kernel_version": "wrapped_v2",
            "robot_goal_sampling_policy": "footprint_clearance_v2",
        },
        "robot_config": {},
        "metadata": {
            "archetype": f"passage_{scene.layout}",
            "spawn_mode": "markers",
            "passage_set": {"group": scene.group, "layout": scene.layout, **scene.facts},
        },
        "seeds": [1001, 1002, 1003],
    }
    if scene.walkers:
        entry["single_pedestrians"] = [_walker_entry(walker) for walker in scene.walkers]
    return entry


def _walker_entry(walker: Walker) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "id": walker.ident,
        "goal": None,
        "trajectory": [[round(x, 4), round(y, 4)] for x, y in walker.trajectory],
        "speed_m_s": walker.speed,
        # Keep the drawn speed in campaigns that give people different speeds.
        "metadata": {"preserve_authored_speed": True},
    }
    if walker.delay > 0:
        entry["start_delay_s"] = round(walker.delay, 4)
    # A wait of 0 s only brakes: everybody comes to rest at the last point instead of behind it.
    waits = (*walker.waits, (len(walker.trajectory) - 1, 0.0))
    entry["wait_at"] = [{"waypoint_index": index, "wait_s": wait} for index, wait in waits]
    return entry


def render_matrix(scenes: list[Scene], title: str, map_prefix: str = MAP_REF_PREFIX) -> str:
    """Return the YAML text of a scenario file."""
    header = (
        f"# Passage set: {title}.\n"
        "# Generated by robot_sf/benchmark/scenario/passage_set_cells.py; do not edit by hand.\n"
        "# Design, sources and checks: docs/scenario_passage_set.md.\n"
    )
    payload = {
        "authored_pose_check": "fail_closed_v1",
        "scenarios": [render_entry(scene, map_prefix) for scene in scenes],
        "scenario_overrides": {
            "simulation_config": {"obstacle_force_law": "moussaid_2009_nearest_v1"},
            "robot_config": {
                "radius": ROBOT_RADIUS_M,
                "legacy_release_0_0_8": False,
                "limited_reverse": True,
                "max_reverse_speed": 0.5,
            },
        },
    }
    return header + yaml.safe_dump(payload, sort_keys=False, default_flow_style=None, width=100)


def render_all() -> dict[Path, str]:
    """Return every generated file keyed by its path."""
    people, empty = people_scenes(), empty_scenes()
    files = {MAP_DIR / f"{scene.name}.svg": render_map(scene) for scene in [*people, *empty]}
    files[PEOPLE_MATRIX] = render_matrix(people, "60 scenarios with people")
    files[EMPTY_MATRIX] = render_matrix(empty, "their empty versions and 24 width probes")
    return files


def write_folder(scenes: Iterable[Scene], folder: Path) -> None:
    """Write scenes and their empty versions into a new folder: people.yaml, empty.yaml, maps."""
    scenes = list(scenes)
    if len({scene.name for scene in scenes}) != len(scenes):
        raise ValueError("two scenes have the same name")
    folder.mkdir(parents=True)
    parts = {"people": [s for s in scenes if s.walkers], "empty": emptied(scenes)}
    parts["empty"] += [s for s in scenes if not s.walkers]
    for title, part in parts.items():
        for scene in part:
            (folder / f"{scene.name}.svg").write_text(render_map(scene), encoding="utf-8")
        text = render_matrix(part, f"{folder.name}, {title}", map_prefix="")
        (folder / f"{title}.yaml").write_text(text, encoding="utf-8")


def main() -> int:
    """Write all generated files and remove maps that no longer belong to the set.

    Returns:
        Process exit code.
    """
    files = render_all()
    MAP_DIR.mkdir(parents=True, exist_ok=True)
    for path in set(MAP_DIR.glob("*.svg")) - set(files):
        path.unlink()
    for path, text in files.items():
        path.write_text(text, encoding="utf-8")
    logger.info("wrote {} files", len(files))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
