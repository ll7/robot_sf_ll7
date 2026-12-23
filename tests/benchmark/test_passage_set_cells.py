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
from robot_sf.benchmark.scenario.passage_set_release import RELEASE
from robot_sf.nav.spawn_clearance import ROBOT_GOAL_WALL_DISTANCE_M, robot_start_exclusions
from robot_sf.nav.svg_map_parser import convert_map
from robot_sf.scenario_certification.v1 import EXCLUDED_STATUSES, certify_scenario
from robot_sf.training.scenario_loader import load_scenarios
from scripts.validation import check_passage_set as check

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
        "print(p.draw_openings('random')[:7]); print(p.draw_openings('trial')[:7])"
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
        band = max(i for i, (low, _) in enumerate(BANDS) if low <= d["width_m"])
        assert d["width_m"] <= 2.50
        cells[d["layout"], band, min(d["people"], 3)] += 1
        assert 1 <= d["people"] <= 4
    assert len(cells) == 24
    assert set(cells.values()) == {2}
    assert Counter(d["direction"] for d in drawn) == {"toward": 16, "same_way": 16, "crossing": 16}
    assert Counter(d["sight"] for d in drawn) == {"in_view": 24, "hidden": 24}


@pytest.mark.parametrize("group", ["random", "width_probe"])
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


def test_people_walk_through_the_meeting_point_within_the_drawn_range() -> None:
    """The path of the first person leads past the meeting point; the gap is between -3 and 3 s."""
    for name, entry in _group("random").items():
        declared = entry["metadata"]["passage_set"]
        assert _walker_paths(entry)[0][1].distance(Point(declared["meeting_point"])) < 1.0, name
        assert -3.0 <= declared["time_gap_s"] <= 3.0


#: Groups so tight that the crowd model holds the followers back; nobody sets off before the person
#: ahead, so they stay late.
LATE_FOLLOWERS = {
    "opening_doorway_1p00_1p26_2_b",
    "opening_doorway_1p50_1p80_2_b",
    "opening_doorway_1p80_2p50_3to4_b",
    "opening_corridor_1p80_2p50_2_a",
}


@pytest.mark.parametrize("name", list(_people()))
def test_people_come_at_the_listed_times_in_the_simulator(name: str) -> None:
    """The listed times hold although people start from rest and speed up again after a turn.

    The first person keeps the listed time gap. At the islands both people share it. The others are
    timed against the same clock and not against the person ahead.
    """
    case = check.load_case(ps.PEOPLE_MATRIX, name)
    late = [
        a - b for a, b in zip(check.measured_times(case), check.listed_times(case), strict=True)
    ]
    assert late[0] == pytest.approx(0.0, abs=0.05)
    drawn = case.facts["group"] == "random"
    for value in late[1:]:
        assert -0.05 <= value <= (0.6 if name in LATE_FOLLOWERS else 0.07 if drawn else 0.05)


def test_every_measured_start_reaches_its_scene(monkeypatch: pytest.MonkeyPatch) -> None:
    """The generator reads every delay and every moved start of the table, one per person."""
    scenes = {s.name: s for s in ps.people_scenes()}
    assert set(RELEASE) == set(scenes)
    for name, starts in RELEASE.items():
        assert len(starts) == len(scenes[name].walkers), name
    before = {name: [(w.delay, w.start) for w in s.walkers] for name, s in scenes.items()}
    monkeypatch.setattr(
        ps, "RELEASE", {n: tuple((d + 1.0, m + 0.5) for d, m in v) for n, v in RELEASE.items()}
    )
    for scene in ps.people_scenes():
        for (delay, start), walker in zip(before[scene.name], scene.walkers, strict=True):
            assert walker.delay == pytest.approx(delay + 1.0), scene.name
            assert math.dist(walker.start, start) == pytest.approx(0.5), scene.name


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
    assert len(_group("width_probe")) == 24
    assert set(empty) == {f"{name}__empty" for name in people} | set(_group("width_probe"))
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


def test_width_probes_change_nothing_but_the_width() -> None:
    """Four widths around each of three limits, in one doorway and one corridor."""
    probes = _group("width_probe")
    found = {
        (d["layout"], d["limit_m"], round(d["width_m"] - d["limit_m"], 4))
        for d in (e["metadata"]["passage_set"] for e in probes.values())
    }
    offsets = (-0.05, -0.02, 0.02, 0.05)
    assert found == set(itertools.product(("doorway", "corridor"), (0.94, 1.10, 1.30), offsets))
    assert len(probes) == 24
    for layout in ("doorway", "corridor"):
        maps = [
            _entry_map(e)
            for e in probes.values()
            if e["metadata"]["passage_set"]["layout"] == layout
        ]
        rest = {
            (
                m.width,
                m.height,
                tuple(m.robot_routes[0].waypoints),
                m.robot_spawn_zones[0],
                m.robot_goal_zones[0],
                round(_depth_on_route(m), 3),
            )
            for m in maps
        }
        assert len(rest) == 1


# --- changing one thing ---------------------------------------------------------------------------


def _scene(name: str) -> ps.Scene:
    return next(s for s in ps.people_scenes() if s.name == name)


FOUR = "opening_doorway_1p50_1p80_3to4_b"  # four people toward the robot, first hidden


def test_deleting_people_leaves_the_others_as_they_were(tmp_path: Path) -> None:
    """Every subset keeps identity, start, path, speed and start time of the remaining people."""
    scene = _scene(FOUR)
    everybody = {w.ident: w for w in scene.walkers}
    assert len(everybody) == 4
    subsets = [
        ps.without(scene, gone)
        for size in range(1, 5)
        for gone in itertools.combinations(everybody, size)
    ]
    assert len({s.name for s in subsets}) == 15
    ps.write_folder([scene, *subsets], tmp_path / "subsets")
    entries = _entries(tmp_path / "subsets" / "people.yaml")
    full = {w["id"]: w for w in entries[scene.name]["single_pedestrians"]}
    starts = {
        p.id: p.start
        for p in convert_map(str(tmp_path / "subsets" / f"{scene.name}.svg")).single_pedestrians
    }
    for subset in subsets[:-1]:
        entry = entries[subset.name]
        assert entry["single_pedestrians"] == [full[w.ident] for w in subset.walkers]
        map_def = convert_map(str(tmp_path / "subsets" / f"{subset.name}.svg"))
        assert {p.id: p.start for p in map_def.single_pedestrians} == {
            w.ident: starts[w.ident] for w in subset.walkers
        }
    assert subsets[-1].walkers == ()
    with pytest.raises(ValueError, match="h9"):
        ps.without(scene, ["h9"])


def test_deletion_keeps_the_start_and_the_random_numbers_of_the_simulator(tmp_path: Path) -> None:
    """The robot and the remaining people start at the same places, and later draws agree."""
    import numpy as np

    from robot_sf.gym_env.environment_factory import make_robot_env
    from robot_sf.training.scenario_loader import build_robot_config_from_scenario

    scene = _scene(FOUR)
    ps.write_folder([scene, ps.without(scene, ["h2", "h3"])], tmp_path / "pair")
    matrix = tmp_path / "pair" / "people.yaml"
    found = []
    for scenario in load_scenarios(matrix):
        config = build_robot_config_from_scenario(scenario, scenario_path=matrix)
        env = make_robot_env(config=config, seed=1001)
        try:
            env.reset(seed=1001)
            simulator = env.simulator
            order = [p.id for p in simulator.map_def.single_pedestrians]
            found.append(
                {
                    "robot": simulator.robot_poses[0],
                    "goal": tuple(simulator.robot_navs[0].waypoints[-1]),
                    "people": {i: tuple(p) for i, p in zip(order, simulator.ped_pos, strict=True)},
                    "next": np.random.random(),
                }
            )
        finally:
            env.close()
    full, reduced = found
    assert list(reduced["people"]) == ["h1", "h4"]
    assert reduced["people"].items() <= full["people"].items()
    assert reduced["robot"] == full["robot"]
    assert reduced["goal"] == full["goal"]
    assert reduced["next"] == full["next"]


def test_one_input_changes_and_everything_else_stays() -> None:
    """Start delay, walking line and width can each be changed alone."""
    scene = _scene(FOUR)
    first, *others = scene.walkers

    later = ps.delayed(scene, "h1", 2.0)
    assert later.walkers[0].delay == pytest.approx(first.delay + 2.0)
    assert ps.replace(later.walkers[0], delay=first.delay) == first
    assert later.walkers[1:] == tuple(others)
    assert (later.walls, later.route) == (scene.walls, scene.route)

    aside = ps.shifted(scene, "h1", 0.04)
    moved = aside.walkers[0]
    assert aside.walkers[1:] == tuple(others)
    assert (aside.walls, aside.route) == (scene.walls, scene.route)
    middle = (scene.facts["meeting_point"][0], None)
    lines = [
        {round(y, 6) for x, y in w.trajectory if abs(x - middle[0]) < 1.5} for w in (first, moved)
    ]
    assert [round(y - 0.04, 6) for y in lines[1]] == list(lines[0])

    wider = ps.with_width(scene, 1.90)
    assert (wider.walkers, wider.route) == (scene.walkers, scene.route)
    assert wider.facts["width_m"] == 1.90
    assert len(wider.walls) == len(scene.walls)
    assert sum(a != b for a, b in zip(wider.walls, scene.walls, strict=True)) == 2

    for changed in (later, aside, wider):
        assert ps.emptied([changed])[0].walkers == ()
        assert changed.name != scene.name


def test_a_shifted_line_keeps_the_time_at_the_opening() -> None:
    """A person who first walks to the line starts earlier or later by the change in path."""
    scene = _scene(FOUR)
    x, y = scene.facts["meeting_point"]
    for shift in (-0.05, 0.05):
        times = []
        for walker in (scene.walkers[0], ps.shifted(scene, "h1", shift).walkers[0]):
            path = LineString([walker.start, *walker.trajectory])
            times.append(walker.delay + path.project(Point(x, y)) / walker.speed)
        assert times[1] == pytest.approx(times[0], abs=1e-6)


def test_proposals_for_a_search_are_early_and_late_in_every_cell(tmp_path: Path) -> None:
    """48 proposals, at least one person toward the robot, first start split at 5 s."""
    proposals = ps.draw_proposals("trial")
    assert len(proposals) == 48
    cells = Counter()
    for scene in proposals:
        facts = scene.facts
        band = max(i for i, (low, _) in enumerate(BANDS) if low <= facts["width_m"])
        late = facts["start_delay_s"] >= 5
        assert 0 <= facts["start_delay_s"] <= 10
        assert scene.walkers[0].delay == pytest.approx(facts["start_delay_s"], abs=1e-3)
        assert 1 <= facts["toward"] <= facts["people"] == len(scene.walkers) <= 4
        cells[scene.layout, band, min(facts["people"], 3), late] += 1
    assert len(cells) == 48
    assert any(s.facts["toward"] < s.facts["people"] for s in proposals)
    ps.write_folder(proposals, tmp_path / "proposals")
    # The fail-closed check of all starts runs while loading.
    assert len(load_scenarios(tmp_path / "proposals" / "people.yaml")) == 48
    assert not {s.name for s in proposals} & {s.name for s in ps.people_scenes()}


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


@pytest.mark.parametrize("matrix", [ps.PEOPLE_MATRIX, ps.EMPTY_MATRIX])
def test_goals_follow_the_rule_of_the_campaigns_and_every_zone_has_room(matrix: Path) -> None:
    """The passages run without a campaign file, so they must name the goal rule themselves."""
    main = REPO / (
        "configs/benchmarks/paper_experiment_matrix_v2_h600_s30_benchmark_data_v0_2_0_main.yaml"
    )
    campaign = yaml.safe_load(main.read_text(encoding="utf-8"))["scenario_overrides"]
    rule = campaign["simulation_config"]["robot_goal_sampling_policy"]
    for name, entry in _entries(matrix).items():
        assert entry["simulation_config"]["robot_goal_sampling_policy"] == rule, name
        map_def = _entry_map(entry, matrix)
        near = robot_start_exclusions(map_def, ROBOT_RADIUS_M, ROBOT_GOAL_WALL_DISTANCE_M)[0]
        for zone in map_def.robot_goal_zones:
            assert _zone(zone).difference(near.context).area > 0.05, name
