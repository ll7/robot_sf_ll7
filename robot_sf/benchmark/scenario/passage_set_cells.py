"""Generate the passage set: narrow openings, passing bays, islands and doors.

Design, sources and checks: ``docs/scenario_passage_set.md``. Every map has two rooms joined by
a wall of some depth. The robot (a disc of radius 0.35 m) drives from the left room through the
opening to the right room. The set holds

* 48 openings drawn at random by a fixed rule, two for each combination of layout (doorway or
  corridor), width band and number of people;
* 12 designed situations: a narrow path with passing bays, an island with a way on either side,
  and a door in walls of different depth;
* the empty version of each of these 60, and 24 more empty openings around the robot's width.

The rule draws scenario parameters only. It never looks at a planner or an outcome. The committed
maps and scenario files are the byte-exact output of :func:`render_all`
(``tests/benchmark/test_passage_set_cells.py`` checks that).

Run ``python -m robot_sf.benchmark.scenario.passage_set_cells`` to rewrite the files.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from itertools import pairwise
from math import dist, sqrt
from pathlib import Path
from random import Random
from typing import Any

import yaml
from loguru import logger

from robot_sf.benchmark.scenario_time_budget import REFERENCE_SPEED_M_S, free_travel_budget_steps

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
EMPTY_WIDTH_M = (0.80, 1.60)
EMPTY_COUNT = 24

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

ROBOT_BLUE = "#1f5fa8"
PEOPLE_ORANGE = "#d9791a"
WALL_BLACK = "#2b2b2b"

Point = tuple[float, float]
Box = tuple[float, float, float, float]


@dataclass(frozen=True)
class Walker:
    """One scripted person."""

    start: Point
    trajectory: tuple[Point, ...]
    speed: float
    delay: float = 0.0
    wait_at: tuple[int, float] | None = None


@dataclass(frozen=True)
class Scene:
    """One scenario: walls as boxes (x, y, width, height), the robot's route and the people."""

    name: str
    group: str  # "random", "designed", "empty_version" or "empty_opening"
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


def draw_openings(
    stream: str, *, per_cell: int = 2, attempts: dict[str, int] | None = None
) -> list[dict[str, Any]]:
    """Draw openings with a stratified rule that depends on nothing but its arguments.

    A stratum is one layout and width band. Its scenarios share out the numbers of people, the
    six encounters (direction and sight) and, for every continuous parameter, equal slices of
    the range (Latin hypercube). A repeated attempt redraws only the position inside the slices.

    Args:
        stream: Name of the random stream; ``random`` is the committed set.
        per_cell: Scenarios for each layout, width band and people group.
        attempts: Attempt number by scenario name, 0 if missing.

    Returns:
        One parameter mapping per scenario.
    """
    drawn = []
    continuous = ("width", "depth", "speed", "spacing", "gap", "lane")
    for layout in LAYOUTS:
        for low, high in WIDTH_BANDS_M:
            band = f"{low:.2f}_{high:.2f}".replace(".", "p")
            key = f"passage_set/{stream}/{layout}/{band}"
            rng = Random(key)
            count = per_cell * len(PEOPLE_GROUPS)
            encounters = _shuffled(rng, count)
            slices = {name: _shuffled(rng, count) for name in continuous}
            for slot in range(count):
                people = PEOPLE_GROUPS[slot // per_cell]
                name = f"opening_{layout}_{band}_{people}_{chr(ord('a') + slot % per_cell)}"
                attempt = (attempts or {}).get(name, 0)
                inner = Random(f"{key}/{slot}/{attempt}")
                share = {n: (slices[n][slot] + inner.random()) / count for n in continuous}
                direction, sight = ENCOUNTERS[encounters[slot] % len(ENCOUNTERS)]
                drawn.append(
                    {
                        "name": name,
                        "layout": layout,
                        "width_m": _within(share["width"], (low, high)),
                        "depth_m": _within(share["depth"], DEPTH_M[layout]),
                        "people": int(people) if len(people) == 1 else 3 + (inner.random() < 0.5),
                        "direction": direction,
                        "sight": sight,
                        "side": 1 if inner.random() < 0.5 else -1,
                        "speed_m_s": _within(share["speed"], SPEED_M_S),
                        "spacing_m": _within(share["spacing"], SPACING_M),
                        "gap_share": round(share["gap"], 4),
                        "lane_share": _within(share["lane"], (-1.0, 1.0)),
                        "attempt": attempt,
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
    walls = _frame(far_x) + _wall_with_gaps(
        OPENING_X, far_x, [(CENTRE_Y - width / 2, CENTRE_Y + width / 2)]
    )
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


def _timed_walkers(
    params: dict[str, Any], far_x: float, lane: float, meeting_x: float
) -> tuple[tuple[Walker, ...], float]:
    """Place the people and choose their start times from the drawn time gap.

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
        paths = {
            "toward": [(column, lane), (OPENING_X - 1.0, lane)],
            "same_way": [(column, lane), (far_x + 1.0, lane)],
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
        "crossing": lambda i: _exit(meeting_x, -side, i),
    }[direction]
    walkers = []
    for i, start in enumerate(starts):
        until_meeting = first + ASIDE_STEP_M * i if not in_line else start[0] - meeting_x
        walkers.append(
            Walker(
                start=start,
                trajectory=(*paths, ends(i)),
                speed=speed,
                delay=max(0.0, arrivals[i] - until_meeting / speed),
            )
        )
    return tuple(walkers), gap


# --- the designed situations -----------------------------------------------------------------------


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
    if steps_aside:
        # In the bay 3 s before the robot would pass it, and there for 12 s.
        gap, meeting_x = -3.0, second_bay
        walk = (robot_time(meeting_x - START_X) + gap) * WALKING_SPEED_M_S
        start = (meeting_x + walk - width / 2 - BAY_M / 2, CENTRE_Y)
        bay = (meeting_x, edge + BAY_M / 2)
        route, wait = [(meeting_x, CENTRE_Y), bay, (meeting_x, CENTRE_Y), *through], (1, 12.0)
    else:
        # The robot reaches the first bay 4 s before the person does.
        gap, meeting_x = 4.0, first_bay
        walk = (robot_time(meeting_x - START_X) + gap) * WALKING_SPEED_M_S
        start, route, wait = (meeting_x + walk, CENTRE_Y), through, None
    tag = f"{width:.2f}".replace(".", "p")
    return Scene(
        name=f"passing_bays_{tag}_person_{'steps_aside' if steps_aside else 'walks_through'}",
        group="designed",
        layout="passing_bays",
        far_x=far_x,
        walls=tuple(walls),
        route=_route(far_x),
        walkers=(Walker(start, tuple(route), WALKING_SPEED_M_S, wait_at=wait),),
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
    walkers = [
        Walker((meeting_x + walk, y), ((OPENING_X - 1.0, y), end), WALKING_SPEED_M_S)
        for y, end in zip((route_y, other_y), ends, strict=True)
    ]
    ways = "equal_ways" if other_way == WAY_M else "one_wide_way"
    return Scene(
        name=f"island_{ways}_{'both_taken' if both_taken else 'one_taken'}",
        group="designed",
        layout="island",
        far_x=far_x,
        walls=tuple(_frame(far_x) + _wall_with_gaps(OPENING_X, far_x, [own, other])),
        # No route points at the island: the planner chooses the way.
        route=(_route(far_x, route_y)[0], _route(far_x, route_y)[-1]),
        zone_across=ISLAND_ZONE_ACROSS_M,
        walkers=tuple(walkers if both_taken else walkers[:1]),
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
    gap = (CENTRE_Y - DOOR_WIDTH_M / 2, CENTRE_Y + DOOR_WIDTH_M / 2)
    meeting_x = (OPENING_X + far_x) / 2
    start = (meeting_x + robot_time(meeting_x - START_X) * WALKING_SPEED_M_S, CENTRE_Y)
    path = ((OPENING_X - 1.0, CENTRE_Y), _exit(OPENING_X - 3.0, -1, 1))
    return Scene(
        name=f"door_0p90_depth_{depth:.2f}".replace(".", "p"),
        group="designed",
        layout="door",
        far_x=far_x,
        walls=tuple(_frame(far_x) + _wall_with_gaps(OPENING_X, far_x, [gap])),
        route=_route(far_x),
        walkers=(Walker(start, path, WALKING_SPEED_M_S),),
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


def empty_opening_scenes() -> list[Scene]:
    """Return 24 empty openings, one in each 24th of the width range, narrowest first."""
    rng = Random("passage_set/empty_openings")
    half = EMPTY_COUNT // 2
    layouts = [LAYOUTS[i % 2] for i in _shuffled(rng, EMPTY_COUNT)]
    depth_slices = {layout: iter(_shuffled(rng, half)) for layout in LAYOUTS}
    scenes = []
    for i, layout in enumerate(layouts):
        width = _within((i + rng.random()) / EMPTY_COUNT, EMPTY_WIDTH_M)
        depth = _within((next(depth_slices[layout]) + rng.random()) / half, DEPTH_M[layout])
        far_x = round(OPENING_X + depth, 4)
        gap = (CENTRE_Y - width / 2, CENTRE_Y + width / 2)
        scenes.append(
            Scene(
                name=f"empty_opening_{i + 1:02d}",
                group="empty_opening",
                layout=layout,
                far_x=far_x,
                walls=tuple(_frame(far_x) + _wall_with_gaps(OPENING_X, far_x, [gap])),
                route=_route(far_x),
                facts={"width_m": width, "depth_m": depth, "people": 0},
            )
        )
    return scenes


def empty_scenes() -> list[Scene]:
    """Return the emptied versions of all scenes with people, then the empty openings."""
    twins = [
        replace(
            scene,
            name=f"{scene.name}__empty",
            group="empty_version",
            walkers=(),
            facts=scene.facts | {"people": 0},
        )
        for scene in people_scenes()
    ]
    return twins + empty_opening_scenes()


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
    """Return the SVG text of a scene. Starts are filled and goals are open."""
    size = f"{_fmt(scene.length_m)} {_fmt(HEIGHT_M)}"
    width, height = size.split()
    start_style = (
        f'fill="{ROBOT_BLUE}" fill-opacity="0.45" stroke="{ROBOT_BLUE}" stroke-width="0.05"'
    )
    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        "<!-- Generated by robot_sf/benchmark/scenario/passage_set_cells.py. "
        "Do not edit by hand. -->",
        f'<svg width="{width}" height="{height}" viewBox="0 0 {size}" version="1.1"',
        '  xmlns="http://www.w3.org/2000/svg" '
        'xmlns:inkscape="http://www.inkscape.org/namespaces/inkscape">',
        '  <g inkscape:label="obstacles">',
        *[_rect(wall, f'fill="{WALL_BLACK}"', "obstacle") for wall in scene.walls],
        "  </g>",
        '  <g inkscape:label="robot">',
        _rect(_zone(scene.route[0], scene.zone_across), start_style, "robot_spawn_zone"),
        _rect(
            _zone(scene.route[-1], scene.zone_across),
            f'fill="none" stroke="{ROBOT_BLUE}" stroke-width="0.08"',
            "robot_goal_zone",
        ),
        f'    <path d="M {" L ".join(f"{_fmt(x)} {_fmt(y)}" for x, y in scene.route)}" '
        f'stroke="{ROBOT_BLUE}" stroke-width="0.08" stroke-dasharray="0.4 0.15" fill="none" '
        'inkscape:label="robot_route_0_0" />',
        "  </g>",
    ]
    if scene.walkers:
        lines.append('  <g inkscape:label="single_pedestrians">')
        for i, walker in enumerate(scene.walkers, 1):
            marks = (
                (walker.start, f'fill="{PEOPLE_ORANGE}"', "start"),
                (
                    walker.trajectory[-1],
                    f'fill="none" stroke="{PEOPLE_ORANGE}" stroke-width="0.06"',
                    "goal",
                ),
            )
            lines += [
                f'    <circle cx="{_fmt(x)}" cy="{_fmt(y)}" r="{PED_RADIUS_M}" {style} '
                f'inkscape:label="single_ped_h{i}_{kind}" />'
                for (x, y), style, kind in marks
            ]
        lines.append("  </g>")
    return "\n".join([*lines, "</svg>"]) + "\n"


def render_entry(scene: Scene) -> dict[str, Any]:
    """Return the scenario file entry of a scene."""
    free = sum(dist(a, b) for a, b in pairwise(scene.route)) / REFERENCE_SPEED_M_S
    entry: dict[str, Any] = {
        "name": scene.name,
        "map_file": f"{MAP_REF_PREFIX}{scene.name}.svg",
        "simulation_config": {
            "max_episode_steps": free_travel_budget_steps(free, STEP_S),
            "ped_density": 0.0,
            "ped_radius": PED_RADIUS_M,
            "goal_completion_policy": "goal_zone_entry_v1",
            "social_force_kernel_version": "wrapped_v2",
            "robot_goal_sampling_policy": "footprint_clearance_v1",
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
        entry["single_pedestrians"] = [
            _walker_entry(i, walker) for i, walker in enumerate(scene.walkers, 1)
        ]
    return entry


def _walker_entry(index: int, walker: Walker) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "id": f"h{index}",
        "goal": None,
        "trajectory": [[round(x, 4), round(y, 4)] for x, y in walker.trajectory],
        "speed_m_s": walker.speed,
        # Keep the drawn speed in campaigns that give people different speeds.
        "metadata": {"preserve_authored_speed": True},
    }
    if walker.delay > 0:
        entry["start_delay_s"] = round(walker.delay, 4)
    if walker.wait_at is not None:
        entry["wait_at"] = [{"waypoint_index": walker.wait_at[0], "wait_s": walker.wait_at[1]}]
    return entry


def render_matrix(scenes: list[Scene], title: str) -> str:
    """Return the YAML text of a scenario file."""
    header = (
        f"# Passage set: {title}.\n"
        "# Generated by robot_sf/benchmark/scenario/passage_set_cells.py; do not edit by hand.\n"
        "# Design, sources and checks: docs/scenario_passage_set.md.\n"
    )
    payload = {
        "authored_pose_check": "fail_closed_v1",
        "scenarios": [render_entry(scene) for scene in scenes],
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
    files[EMPTY_MATRIX] = render_matrix(empty, "their empty versions and 24 empty openings")
    return files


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
