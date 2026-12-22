"""Passage set: drawn openings, designed bays, islands and doors, and their empty versions.

The checks read the committed maps and scenario files, not the generator's variables, so they
measure what the simulator will load. Design and sources: docs/scenario_passage_set.md.
"""

from __future__ import annotations

import itertools
import math
import subprocess
import sys
from collections import Counter
from functools import cache
from pathlib import Path

import pytest
import yaml
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union

from robot_sf.benchmark.camera_ready._route_clearance import (
    _assert_route_clearance_feasible,
    _build_route_clearance_warnings,
)
from robot_sf.benchmark.scenario import passage_set_cells as ps
from robot_sf.nav.svg_map_parser import convert_map
from robot_sf.scenario_certification.v1 import EXCLUDED_STATUSES, certify_scenario
from robot_sf.training.scenario_loader import load_scenarios

REPO = Path(__file__).resolve().parents[2]
ROBOT_RADIUS_M = 0.35
PED_RADIUS_M = 0.28
ROBOT_SPEED_M_S = 1.67
ROBOT_ACCELERATION_M_S2 = 1.0
BANDS = ((1.00, 1.26), (1.26, 1.50), (1.50, 1.80), (1.80, 2.50))
TOLERANCE_M = 0.002


@cache
def _entries(path: Path) -> dict[str, dict]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    return {entry["name"]: entry for entry in payload["scenarios"]}


def _people() -> dict[str, dict]:
    return _entries(ps.PEOPLE_MATRIX)


def _empty() -> dict[str, dict]:
    return _entries(ps.EMPTY_MATRIX)


def _group(name: str) -> dict[str, dict]:
    everything = {**_people(), **_empty()}
    return {k: v for k, v in everything.items() if v["metadata"]["passage_set"]["group"] == name}


@cache
def _map(path: Path):
    return convert_map(str(path))


def _entry_map(entry: dict, matrix: Path = ps.PEOPLE_MATRIX):
    return _map((matrix.parent / entry["map_file"]).resolve())


def _walls(map_def):
    return unary_union([p for obstacle in map_def.obstacles for p in obstacle.iter_polygons()])


def _zone(points) -> Polygon:
    (ax, ay), (bx, by), (cx, cy) = points
    return Polygon([(ax, ay), (bx, by), (cx, cy), (ax + cx - bx, ay + cy - by)])


def _widest_disc(map_def, *, closed: Polygon | None = None) -> float:
    """Return the diameter of the widest disc that gets from start to goal (bisection)."""
    walls = _walls(map_def) if closed is None else _walls(map_def).union(closed)
    frame = box(0, 0, map_def.width, map_def.height)
    start, goal = _zone(map_def.robot_spawn_zones[0]), _zone(map_def.robot_goal_zones[0])

    def connected(radius: float) -> bool:
        free = frame.difference(walls.buffer(radius))
        return any(
            p.intersects(start) and p.intersects(goal) for p in getattr(free, "geoms", [free])
        )

    low, high = 0.0, 3.0
    while high - low > 1e-4:
        middle = (low + high) / 2
        low, high = (middle, high) if connected(middle) else (low, middle)
    return 2 * low


def _depth_on_route(map_def) -> float:
    """Return how long both sides of the route have a wall within 1.4 m."""
    (x0, y), *_, (x1, _) = map_def.robot_routes[0].waypoints
    walls = _walls(map_def)

    def beside(low: float, high: float) -> list[tuple[float, float]]:
        found = walls.intersection(box(x0, low, x1, high))
        return [(p.bounds[0], p.bounds[2]) for p in getattr(found, "geoms", [found]) if p.area]

    return sum(
        max(0.0, min(b, d) - max(a, c))
        for a, b in beside(y - 1.4, y)
        for c, d in beside(y, y + 1.4)
    )


def _robot_time(distance: float) -> float:
    """Return the time of a robot that starts at rest and accelerates to its top speed."""
    ramp = ROBOT_SPEED_M_S**2 / (2 * ROBOT_ACCELERATION_M_S2)
    if distance < ramp:
        return math.sqrt(2 * distance / ROBOT_ACCELERATION_M_S2)
    return ROBOT_SPEED_M_S / ROBOT_ACCELERATION_M_S2 + (distance - ramp) / ROBOT_SPEED_M_S


def _walker_paths(entry: dict) -> list[tuple[dict, LineString]]:
    starts = {p.id: p.start for p in _entry_map(entry).single_pedestrians}
    return [
        (w, LineString([starts[w["id"]], *w["trajectory"]])) for w in entry["single_pedestrians"]
    ]


def _time_at(walker: dict, path: LineString, point: tuple[float, float]) -> float:
    return walker.get("start_delay_s", 0.0) + path.project(Point(point)) / walker["speed_m_s"]


# --- the files -----------------------------------------------------------------------------


def test_committed_files_are_the_generator_output() -> None:
    """Nobody edited a map or a scenario by hand, and no map is left over."""
    files = ps.render_all()
    for path, text in files.items():
        assert path.read_text(encoding="utf-8") == text, f"regenerate {path.name}"
    assert set(ps.MAP_DIR.glob("*.svg")) == {p for p in files if p.suffix == ".svg"}


def test_draw_is_the_same_in_a_new_process_and_differs_between_streams() -> None:
    """The rule alone fixes the draw, whatever the hash seed of the process."""
    code = (
        "from robot_sf.benchmark.scenario import passage_set_cells as p;"
        "print(p.draw_openings('random')[:7]); print(p.draw_openings('trial', per_cell=5)[:7])"
    )
    runs = [
        subprocess.check_output(
            [sys.executable, "-c", code], text=True, cwd=REPO, stderr=subprocess.DEVNULL
        )
        for _ in range(2)
    ]
    assert runs[0] == runs[1]
    first, other = runs[0].splitlines()
    assert first != other


# --- the random openings -------------------------------------------------------------------


def test_two_random_openings_in_each_of_24_cells() -> None:
    """Layout x four widths x 1, 2, 3-4 people, with directions and sight in equal shares."""
    drawn = [e["metadata"]["passage_set"] for e in _group("random").values()]
    assert len(drawn) == 48
    cells = Counter()
    for d in drawn:
        band = next(i for i, (lo, hi) in enumerate(BANDS) if lo <= d["width_m"] <= hi)
        cells[d["layout"], band, min(d["people"], 3)] += 1
        assert 1 <= d["people"] <= 4
    assert len(cells) == 24
    assert set(cells.values()) == {2}
    assert Counter(d["direction"] for d in drawn) == {"toward": 16, "same_way": 16, "crossing": 16}
    assert Counter(d["sight"] for d in drawn) == {"in_view": 24, "hidden": 24}


@pytest.mark.parametrize("group", ["random", "empty_opening"])
def test_width_and_depth_in_the_map_are_the_declared_ones(group: str) -> None:
    """The passage a disc can use and the length of the narrow part match the scenario file."""
    limits = {"doorway": (0.06, 0.40), "corridor": (2.0, 6.0)}
    for name, entry in _group(group).items():
        declared = entry["metadata"]["passage_set"]
        map_def = _entry_map(entry)
        assert _widest_disc(map_def) == pytest.approx(declared["width_m"], abs=TOLERANCE_M), name
        assert _depth_on_route(map_def) == pytest.approx(declared["depth_m"], abs=TOLERANCE_M), name
        low, high = limits[declared["layout"]]
        assert low <= declared["depth_m"] <= high


def test_sight_matches_its_label() -> None:
    """Hidden: a wall is between the first person and every possible start of the robot."""
    for name, entry in _group("random").items():
        map_def = _entry_map(entry)
        walls = _walls(map_def)
        zone = _zone(map_def.robot_spawn_zones[0])
        eyes = [*zone.exterior.coords[:4], zone.centroid.coords[0]]
        for person in map_def.single_pedestrians:
            blocked = {LineString([eye, person.start]).crosses(walls) for eye in eyes}
            expected = entry["metadata"]["passage_set"]["sight"] == "hidden"
            assert blocked == {expected}, (name, person.id)


def test_people_arrive_with_the_declared_time_gap() -> None:
    """The first person reaches the meeting point the declared time after the robot would."""
    for name, entry in _group("random").items():
        declared = entry["metadata"]["passage_set"]
        map_def = _entry_map(entry)
        start = map_def.robot_routes[0].waypoints[0]
        meeting = declared["meeting_point"]
        walker, path = _walker_paths(entry)[0]
        assert path.distance(Point(meeting)) < 1.0, name
        gap = _time_at(walker, path, meeting) - _robot_time(math.dist(start, meeting))
        assert gap == pytest.approx(declared["time_gap_s"], abs=0.1), name
        assert -3.0 <= declared["time_gap_s"] <= 3.0
        times = [_time_at(w, p, meeting) for w, p in _walker_paths(entry)]
        headways = [b - a for a, b in itertools.pairwise(times)]
        expected = declared["spacing_m"] / declared["speed_m_s"]
        assert headways == pytest.approx([expected] * len(headways), abs=0.1), name


# --- the designed situations ----------------------------------------------------------------


def _free_box(map_def, x: float, y: float, along: float, across: float) -> bool:
    """Return whether a rectangle with its lower left corner at (x, y) is free of walls."""
    return _walls(map_def).intersection(box(x, y, x + along, y + across)).area < 1e-9


def test_bays_meet_the_passing_space_rule() -> None:
    """A path below 1.525 m, 1.525 x 1.525 m bays beside it, and no narrow part above 6 m."""
    bays = {k: v for k, v in _group("designed").items() if "bays" in k}
    assert len(bays) == 4
    assert Counter(v["metadata"]["passage_set"]["width_m"] for v in bays.values()) == {
        1.00: 2,
        1.22: 2,
    }
    for name, entry in bays.items():
        declared = entry["metadata"]["passage_set"]
        map_def = _entry_map(entry)
        assert _widest_disc(map_def) == pytest.approx(declared["width_m"], abs=TOLERANCE_M), name
        edge = map_def.robot_routes[0].waypoints[0][1] + declared["width_m"] / 2
        for x in declared["bay_start_x"]:
            assert _free_box(map_def, x + 1e-6, edge, 1.525 - 2e-6, 1.525 - 1e-6), name
            assert not _free_box(map_def, x - 0.05, edge, 0.02, 1.0), name
            assert not _free_box(map_def, x + 1.525 + 0.03, edge, 0.02, 1.0), name
        first, last = declared["passage_x"]
        ends = [first, *itertools.chain(*[(x, x + 1.525) for x in declared["bay_start_x"]]), last]
        assert len(declared["bay_start_x"]) == 2
        assert all(0 < b - a <= 6.0 for a, b in zip(ends[::2], ends[1::2], strict=True)), name


def test_islands_have_two_ways_of_the_required_width() -> None:
    """Closing either way leaves the other one open at its declared width."""
    islands = {k: v for k, v in _group("designed").items() if "island" in k}
    assert len(islands) == 4
    for name, entry in islands.items():
        declared = entry["metadata"]["passage_set"]
        map_def = _entry_map(entry)
        assert _depth_on_route(map_def) == pytest.approx(declared["depth_m"], abs=TOLERANCE_M), name
        assert declared["depth_m"] >= 1.8288
        route_y = map_def.robot_routes[0].waypoints[0][1]
        x0, x1 = declared["passage_x"]
        own, other = declared["width_m"], declared["other_width_m"]
        assert min(own, other) >= 1.525
        close_own = box(x0, route_y - own / 2, x1, route_y + own / 2)
        close_other = box(x0, route_y + own / 2, x1, map_def.height)
        assert _widest_disc(map_def, closed=close_other) == pytest.approx(own, abs=TOLERANCE_M)
        assert _widest_disc(map_def, closed=close_own) == pytest.approx(other, abs=TOLERANCE_M)
        # No route point ties the robot to one way, and the straight line from any start to any
        # goal still fits through the first way.
        assert len(map_def.robot_routes[0].waypoints) == 2, name
        for zone in (map_def.robot_spawn_zones[0], map_def.robot_goal_zones[0]):
            _, low, _, high = _zone(zone).bounds
            assert max(high - route_y, route_y - low) <= own / 2 - ROBOT_RADIUS_M, name


def test_doors_differ_only_in_the_depth_of_the_wall() -> None:
    """0.90 m wide, 0.26 m and deeper, one person who reaches the middle with the robot."""
    doors = {k: v for k, v in _group("designed").items() if "door" in k}
    depths = []
    for name, entry in doors.items():
        map_def = _entry_map(entry)
        assert _widest_disc(map_def) == pytest.approx(0.90, abs=TOLERANCE_M), name
        depths.append(entry["metadata"]["passage_set"]["depth_m"])
        assert _depth_on_route(map_def) == pytest.approx(depths[-1], abs=TOLERANCE_M), name
        ((walker, path),) = _walker_paths(entry)
        meeting = entry["metadata"]["passage_set"]["meeting_point"]
        robot = _robot_time(math.dist(map_def.robot_routes[0].waypoints[0], meeting))
        assert _time_at(walker, path, meeting) == pytest.approx(robot, abs=0.1), name
    assert sorted(depths) == [0.26, 0.40, 2.00, 4.00]


# --- the empty versions -----------------------------------------------------------------------


def test_every_scenario_with_people_has_an_identical_empty_version() -> None:
    """Same walls, zones, route and time limit; nobody in it."""
    people, empty = _people(), _empty()
    assert len(people) == 60
    assert len(_group("empty_opening")) == 24
    assert set(empty) == {f"{name}__empty" for name in people} | set(_group("empty_opening"))
    for name, entry in people.items():
        twin = empty[f"{name}__empty"]
        a, b = _entry_map(entry), _entry_map(twin)
        assert _walls(a).equals(_walls(b))
        assert a.robot_spawn_zones == b.robot_spawn_zones
        assert a.robot_goal_zones == b.robot_goal_zones
        assert a.robot_routes[0].waypoints == b.robot_routes[0].waypoints
        assert entry["simulation_config"] == twin["simulation_config"]
        assert len(a.single_pedestrians) == entry["metadata"]["passage_set"]["people"] > 0
    for entry in empty.values():
        assert not _entry_map(entry).single_pedestrians
        assert not entry.get("single_pedestrians")


def test_empty_openings_span_the_widths_around_the_robot() -> None:
    """One width in each 24th of 0.80-1.60 m, half doorways and half corridors."""
    declared = [e["metadata"]["passage_set"] for e in _group("empty_opening").values()]
    assert Counter(d["layout"] for d in declared) == {"doorway": 12, "corridor": 12}
    slots = sorted(int((d["width_m"] - 0.80) / (0.80 / 24)) for d in declared)
    assert slots == list(range(24))


# --- what the simulator needs ------------------------------------------------------------------


@pytest.mark.parametrize("matrix", [ps.PEOPLE_MATRIX, ps.EMPTY_MATRIX], ids=lambda p: p.stem)
def test_scenarios_load_with_room_for_every_start_and_a_way_for_the_robot(matrix: Path) -> None:
    """The fail-closed start check loads all, and no certificate excludes a scenario."""
    scenarios = [dict(s) for s in load_scenarios(matrix)]
    assert {float(s["robot_config"]["radius"]) for s in scenarios} == {ROBOT_RADIUS_M}
    _assert_route_clearance_feasible(_build_route_clearance_warnings(scenarios))
    for scenario in scenarios:
        certificate = certify_scenario(scenario, scenario_path=matrix)
        assert certificate.classification not in EXCLUDED_STATUSES, (
            scenario["name"],
            certificate.reasons,
        )


def test_time_limit_follows_the_release_rule() -> None:
    """The longer of three times the free driving time and that time plus 45 s."""
    for entry in [*_people().values(), *_empty().values()]:
        waypoints = _entry_map(entry).robot_routes[0].waypoints
        free = sum(math.dist(a, b) for a, b in itertools.pairwise(waypoints)) / ROBOT_SPEED_M_S
        steps = entry["simulation_config"]["max_episode_steps"]
        assert steps == math.ceil(max(3 * free, free + 45) / 0.1 - 1e-9)


def test_maps_use_the_shared_visual_language() -> None:
    """Robot blue, people orange, walls near-black; a start is filled and a goal is open."""
    for path in ps.MAP_DIR.glob("*.svg"):
        for line in path.read_text(encoding="utf-8").splitlines():
            if 'label="obstacle"' in line:
                assert 'fill="#2b2b2b"' in line
            if "robot_spawn_zone" in line:
                assert 'fill="#1f5fa8"' in line
            if "robot_goal_zone" in line:
                assert 'fill="none" stroke="#1f5fa8"' in line
            if 'label="robot_route' in line:
                assert "stroke-dasharray" in line
                assert 'stroke="#1f5fa8"' in line
            if "_start" in line and "single_ped" in line:
                assert 'fill="#d9791a"' in line
            if "_goal" in line and "single_ped" in line:
                assert 'fill="none" stroke="#d9791a"' in line
