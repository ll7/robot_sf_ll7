"""Check that every scenario of the passage set works before a planner sees it.

Three kinds of episodes run with the settings of the main 0.2.0 campaign, on development seeds:

* ``alone``: the people walk while the robot stands at its start and nobody reacts to it. This
  gives the undisturbed path of every person.
* ``waiting``: the same with people who react to the standing robot.
* ``empty``: the ``goal`` baseline drives through the version without people.

No other planner runs, and the baseline never runs with people. ``--report`` then looks for a
timed path of a 0.35 m robot disc that keeps clear of the walls and of the recorded people.

Usage::

    uv run python scripts/validation/check_passage_set.py --run --seeds 1001-1005 --out rows.jsonl
    uv run python scripts/validation/check_passage_set.py --report rows.jsonl

``--folder DIR`` checks the ``people.yaml`` and ``empty.yaml`` that ``write_folder`` of the
generator has written into DIR instead of the committed set.

The report reads the people's recorded paths. It cannot show how they would react to a robot that
is already moving; a robot that waits at its start until they have passed avoids that question.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, replace
from functools import cache
from itertools import combinations, pairwise
from pathlib import Path
from typing import Any

import numpy as np
from shapely.geometry import LineString, Point
from shapely.ops import unary_union

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from robot_sf.benchmark.scenario import passage_set_cells as cells  # noqa: E402
from robot_sf.benchmark.scenario.scripted_people import ScriptedWalk, wall_impacts  # noqa: E402
from robot_sf.benchmark.scenario_time_budget import REFERENCE_SPEED_M_S  # noqa: E402
from scripts.validation.run_norm_set_pilot import (  # noqa: E402
    PED_ARRIVAL_M,
    _role_checks,
    parse_dev_seeds,
)

MAIN_CAMPAIGN = (
    REPO / "configs/benchmarks/paper_experiment_matrix_v2_h600_s30_benchmark_data_v0_2_0_main.yaml"
)
STEP_S = 0.1
DECELERATION_M_S2 = 2.5
TURN_RAD_S = 1.0
WAIT_STEP_S = 0.5
PEOPLE_MARGIN_M = 0.10
TOUCH_M = cells.ROBOT_RADIUS_M + cells.PED_RADIUS_M
JUMP_M = 0.5
OVERLAP_TOLERANCE_M = 1e-6

Vec = tuple[float, float]


@dataclass(frozen=True)
class Case:
    """What the simulator loads for one scenario."""

    name: str
    walls: Any
    route: tuple[Vec, ...]
    start_zone: tuple[float, float]  # half its size along x and y
    walkers: tuple[Any, ...]
    limit_s: float
    facts: dict[str, Any]
    world: Any = None


def matrix_for(kind: str, folder: Path | None) -> Path:
    """Return the scenario file for a kind of episode."""
    part = "empty" if kind == "empty" else "people"
    if folder is not None:
        return folder.resolve() / f"{part}.yaml"
    return cells.EMPTY_MATRIX if part == "empty" else cells.PEOPLE_MATRIX


# --- episodes ----------------------------------------------------------------------------------


@cache
def _scenarios(matrix: Path) -> dict[str, dict[str, Any]]:
    """Return the scenarios of a file with the settings of the main campaign applied."""
    from robot_sf.benchmark.camera_ready._config import (
        _load_campaign_scenarios,
        load_campaign_config,
    )

    cfg = load_campaign_config(MAIN_CAMPAIGN)
    cfg = replace(
        cfg,
        scenario_matrix_path=matrix,
        scenario_horizons_path=None,
        scenario_horizons_sha256=None,
        seed_policy=replace(
            cfg.seed_policy,
            mode="fixed-list",
            seeds=(1001,),
            seed_set=None,
            expected_seed_set_size=None,
        ),
    )
    return {str(s["name"]): dict(s) for s in _load_campaign_scenarios(cfg)}


@cache
def load_case(matrix: Path, name: str) -> Case:
    """Read walls, route, people and time limit of a scenario from its files."""
    from robot_sf.training.scenario_loader import build_robot_config_from_scenario

    scenario = _scenarios(matrix)[name]
    config = build_robot_config_from_scenario(scenario, scenario_path=REPO / "scenarios.yaml")
    (map_def,) = config.map_pool.map_defs.values()
    (ax, ay), _, (cx, cy) = map_def.robot_spawn_zones[0]
    return Case(
        name=name,
        walls=unary_union([p for o in map_def.obstacles for p in o.iter_polygons()]),
        route=tuple(map_def.robot_routes[0].waypoints),
        start_zone=(abs(cx - ax) / 2, abs(cy - ay) / 2),
        walkers=tuple(map_def.single_pedestrians),
        limit_s=scenario["simulation_config"]["max_episode_steps"] * STEP_S,
        facts=scenario["metadata"]["passage_set"],
        world=map_def,
    )


def run_episode(
    kind: str, name: str, seed: int, folder: Path | None = None, horizon: int | None = None
) -> dict[str, Any]:
    """Run one episode, or its first ``horizon`` steps, and return its compact row.

    Returns:
        Row with the robot's and the people's positions, the ending and the elapsed time.
    """
    from robot_sf.benchmark.map_runner import map_runner

    started = time.perf_counter()
    scenario = dict(_scenarios(matrix_for(kind, folder))[name])
    if kind == "alone":
        scenario["simulation_config"] = scenario["simulation_config"] | {
            "prf_config": {"is_active": False}
        }
    policy = map_runner._goal_policy
    if kind != "empty":
        # A zero speed limit does not hold the robot, because the campaign's speed profile
        # sets the limit again. Replacing the command does.
        map_runner._goal_policy = lambda obs, max_speed: (0.0, 0.0)
    try:
        record = map_runner._run_map_episode(
            scenario,
            seed,
            horizon=horizon,
            dt=None,
            record_forces=False,
            snqi_weights=None,
            snqi_baseline=None,
            algo="goal",
            algo_config={},
            scenario_path=REPO / "scoped_scenarios.json",
            record_simulation_step_trace=True,
        )
    finally:
        map_runner._goal_policy = policy
    trace = record["algorithm_metadata"]["simulation_step_trace"]
    frames = [trace["reset"], *trace["steps"]]
    return {
        "kind": kind,
        "name": name,
        "seed": seed,
        "ending": record["termination_reason"],
        "robot": [[round(v, 4) for v in f["robot"]["position"]] for f in frames],
        "people": [
            [[round(v, 6) for v in f["pedestrians"][i]["position"]] for f in frames]
            for i in range(len(frames[0]["pedestrians"]))
        ],
        "elapsed_s": round(time.perf_counter() - started, 2),
    }


# --- when the people arrive ------------------------------------------------------------------------


def listed_times(case: Case) -> list[float]:
    """Return when each person should reach the meeting point, from the listed numbers alone.

    The first person comes the time gap after an undisturbed robot, the others by their distance.
    """
    facts = case.facts
    robot = cells.robot_time(math.dist(case.route[0], facts["meeting_point"]))
    return [
        robot + facts["time_gap_s"] + i * facts.get("spacing_m", 0.0) / walker.speed_m_s
        for i, walker in enumerate(case.walkers)
    ]


def measured_times(case: Case, folder: Path | None = None) -> list[float]:
    """Return when each person reaches the meeting point, walking with the others past a parked robot.

    A person who steps into a bay counts from the first step at rest there.
    """
    horizon = int(max(listed_times(case)) / STEP_S) + 30
    row = run_episode("alone", case.name, 1001, folder, horizon)
    x, y = case.facts["meeting_point"]
    times = []
    for walker, track in zip(case.walkers, row["people"], strict=True):
        if any(rule.wait_s > 0 for rule in walker.wait_at or []):
            walking = next(k for k, p in enumerate(track) if math.dist(p, track[0]) > 1.0)
            rest = (k for k in range(walking, len(track) - 1) if track[k] == track[k + 1])
            times.append(next(rest, math.inf) * STEP_S)
            continue
        axis, at = (1, y) if case.facts["direction"] == "crossing" else (0, x)
        side = math.copysign(1.0, track[0][axis] - at)
        left = [side * (p[axis] - at) for p in track]
        k = next((k for k, value in enumerate(left) if value <= 0.0), None)
        times.append(math.inf if k is None else (k - left[k] / (left[k] - left[k - 1])) * STEP_S)
    return times


# --- what the people do ----------------------------------------------------------------------------


def _hits(case: Case, tracks: list[list[Vec]]) -> list[str]:
    """Name everybody whom a wall takes more speed than a person can brake in one step.

    The rule is the one of ``tests/benchmark/test_scripted_people.py``. People who come from both
    sides can push each other against the wall of a tight opening.
    """
    positions = np.array([track[: min(map(len, tracks))] for track in tracks]).transpose(1, 0, 2)
    velocities = np.diff(positions, axis=0, prepend=positions[:1]) / STEP_S
    names = tuple(walker.id for walker in case.walkers)
    still = np.zeros(positions.shape[:2], dtype=bool)
    walk = ScriptedWalk(names, positions, velocities, positions[:, 0], still, STEP_S)
    found = wall_impacts(
        walk, case.world, ped_radius=cells.PED_RADIUS_M, braking_m_s2=DECELERATION_M_S2
    )
    return [f"{hit['person']} hits a wall at {hit['speed_m_s']:.1f} m/s" for hit in found]


def people_problems(case: Case, tracks: list[list[Vec]]) -> list[str]:
    """Return what goes wrong when the people walk: moved start, jump, overlap, wall, stuck, late.

    Returns:
        One short text per problem, empty when everybody walks through.
    """
    checks = _role_checks()
    problems = []
    if len(tracks) != len(case.walkers):
        return [f"{len(tracks)} people instead of {len(case.walkers)}"]
    for walker, track in zip(case.walkers, tracks, strict=True):
        who = walker.id
        if math.dist(track[0], walker.start) > checks.MOVED_TOLERANCE_M:
            problems.append(f"{who} start moved")
        if max(math.dist(a, b) for a, b in pairwise(track)) > JUMP_M:
            problems.append(f"{who} jumps")
        gap = min(case.walls.distance(Point(p)) for p in track) - cells.PED_RADIUS_M
        if gap < -OVERLAP_TOLERANCE_M:
            problems.append(f"{who} in a wall by {-gap:.3f} m")
        target = walker.trajectory[-1]
        stops = [walker.trajectory[rule.waypoint_index] for rule in walker.wait_at or []]
        if checks.stuck_intervals(
            track, [math.inf] * len(track), target=target, wait_points=stops, dt=STEP_S
        ):
            problems.append(f"{who} stuck")
        if math.dist(track[-1], target) > PED_ARRIVAL_M:
            problems.append(f"{who} does not arrive")
    problems += _hits(case, tracks)
    named = zip([w.id for w in case.walkers], tracks, strict=True)
    for (i, a), (j, b) in combinations(named, 2):
        gap = min(math.dist(p, q) for p, q in zip(a, b, strict=True)) - 2 * cells.PED_RADIUS_M
        if gap < -OVERLAP_TOLERANCE_M:
            problems.append(f"{i} and {j} overlap by {-gap:.3f} m")
    return problems


# --- a way through for the robot ---------------------------------------------------------------------


def timed_path(points: list[Vec], holds: dict[int, float]) -> list[Vec]:
    """Drive a polyline with the robot's limits and return its position every 0.1 s.

    The robot stops at each bend, turns on the spot and accelerates again. ``holds`` gives the
    time until which it stays at a point (seconds from the start of the episode).

    Returns:
        Positions from time zero to the arrival.
    """
    legs: list[tuple[float, Vec, Vec, float]] = []  # start time, from, to, duration
    now = holds.get(0, 0.0)
    heading = None
    for start, end in _straight_legs(points, holds):
        a, b = points[start], points[end]
        direction = math.atan2(b[1] - a[1], b[0] - a[0])
        if heading is not None:
            turn = abs((direction - heading + math.pi) % (2 * math.pi) - math.pi)
            now += turn / TURN_RAD_S
        legs.append((now, a, b, _duration(math.dist(a, b))))
        now = max(now + legs[-1][3], holds.get(end, 0.0))
        heading = direction
    steps = math.ceil(now / STEP_S - 1e-9)
    return [_position(legs, k * STEP_S) for k in range(steps + 1)]


def _straight_legs(points: list[Vec], holds: dict[int, float]) -> list[tuple[int, int]]:
    """Join segments that continue in the same direction without a hold."""
    stops = [0]
    for i in range(1, len(points) - 1):
        (ax, ay), (bx, by), (cx, cy) = points[i - 1 : i + 2]
        bend = (bx - ax) * (cy - by) - (by - ay) * (cx - bx)
        ahead = (bx - ax) * (cx - bx) + (by - ay) * (cy - by)
        if abs(bend) > 1e-9 or ahead < 0 or i in holds:
            stops.append(i)
    return list(pairwise([*stops, len(points) - 1]))


def _speed_phases(distance: float) -> tuple[float, float, float]:
    """Return the top speed and the times of acceleration and steady driving on a leg."""
    accelerate, brake = cells.ROBOT_ACCELERATION_M_S2, DECELERATION_M_S2
    peak = min(REFERENCE_SPEED_M_S, math.sqrt(2 * distance / (1 / accelerate + 1 / brake)))
    rest = distance - peak**2 / 2 * (1 / accelerate + 1 / brake)
    return peak, peak / accelerate, max(0.0, rest) / peak if peak else 0.0


def _duration(distance: float) -> float:
    peak, up, steady = _speed_phases(distance)
    return up + steady + peak / DECELERATION_M_S2


def _position(legs: list[tuple[float, Vec, Vec, float]], now: float) -> Vec:
    place = legs[0][1]
    for start, a, b, duration in legs:
        if now < start:
            break
        length = math.dist(a, b)
        peak, up, steady = _speed_phases(length)
        t = min(now - start, duration)
        done = 0.5 * cells.ROBOT_ACCELERATION_M_S2 * min(t, up) ** 2
        done += peak * min(max(t - up, 0.0), steady)
        slow = max(t - up - steady, 0.0)
        done += peak * slow - 0.5 * DECELERATION_M_S2 * slow**2
        share = min(1.0, done / length) if length else 1.0
        place = (a[0] + share * (b[0] - a[0]), a[1] + share * (b[1] - a[1]))
    return place


def gap_to_people(robot: list[Vec], people: list[list[Vec]]) -> float:
    """Return the smallest distance between the bodies, with everyone standing at the end."""
    steps = max([len(robot), *[len(p) for p in people]])

    def at(track: list[Vec], k: int) -> Vec:
        return track[min(k, len(track) - 1)]

    return min(
        (math.dist(at(robot, k), at(p, k)) - TOUCH_M for p in people for k in range(steps)),
        default=math.inf,
    )


def find_way(
    route: list[Vec],
    people: list[list[Vec]],
    walls: Any,
    limit_s: float,
    *,
    hold_at: int = 0,
    waits: bool = True,
) -> dict[str, float] | None:
    """Find the shortest wait after which the robot disc drives the route without contact.

    Args:
        route: Points from the start to the goal.
        people: Recorded positions of the people every 0.1 s.
        walls: Wall geometry.
        limit_s: Time limit of the scenario.
        hold_at: Index of the point at which the robot waits.
        waits: Whether the robot may wait at all.

    Returns:
        Wait, arrival and gaps, or ``None`` if no wait works.
    """
    wall_gap = LineString(route).distance(walls) - cells.ROBOT_RADIUS_M
    if wall_gap < 0:
        return None
    for k in range(int(limit_s / WAIT_STEP_S) if waits else 1):
        path = timed_path(route, {hold_at: k * WAIT_STEP_S})
        arrival = (len(path) - 1) * STEP_S
        if arrival > limit_s:
            return None
        gap = gap_to_people(path, people)
        if gap >= PEOPLE_MARGIN_M:
            return {
                "until_s": k * WAIT_STEP_S,
                "arrival_s": round(arrival, 1),
                "people_gap_m": round(gap, 3),
                "wall_gap_m": round(wall_gap, 3),
            }
    return None


def _routes_from_all_starts(case: Case) -> list[list[Vec]]:
    """Return the route from the centre and from each corner of the start zone."""
    (x, y), *rest = case.route
    dx, dy = case.start_zone
    corners = [(0.0, 0.0), (dx, dy), (dx, -dy), (-dx, dy), (-dx, -dy)]
    return [[(x + ax, y + ay), *rest] for ax, ay in corners]


def _other_routes(case: Case) -> dict[str, tuple[list[Vec], int]]:
    """Return routes through a bay or the other way of an island, with the waiting point."""
    start, goal, facts = case.route[0], case.route[-1], case.facts
    if facts["layout"] == "passing_bays":
        x = facts["bay_start_x"][0] + cells.BAY_M / 2
        aside = (x, start[1] + facts["width_m"] / 2 + cells.BAY_M / 2)
        return {"first_bay": ([start, (x, start[1]), aside, (x, start[1]), goal], 2)}
    if facts["layout"] == "island":
        y, (first, last) = facts["other_way_y"], facts["passage_x"]
        around = [start, (first - 1.2, y), (last + 1.2, y), goal]
        return {"other_way": (around, 0)}
    return {}


def first_sight(robot: list[Vec], person: list[Vec], walls: Any) -> float | None:
    """Return when the driving robot first has a free line to a person within 10 m.

    Returns:
        Time in seconds, or ``None`` if it never sees the person.
    """
    for k, place in enumerate(robot):
        other = person[min(k, len(person) - 1)]
        if math.dist(place, other) <= 10.0 and not LineString([place, other]).crosses(walls):
            return round(k * STEP_S, 1)
    return None


def scenario_report(case: Case, rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Judge one scenario with people from its recorded episodes.

    Returns:
        Problems, the undisturbed encounter and the ways through.
    """
    walls, limit = case.walls, case.limit_s
    alone = [r for r in rows if r["kind"] == "alone"]
    waiting = [r for r in rows if r["kind"] == "waiting"]
    empty = [r for r in rows if r["kind"] == "empty"]
    problems = sorted({p for r in [*alone, *waiting] for p in people_problems(case, r["people"])})
    moved = max(math.dist(r["robot"][0], p) for r in [*alone, *waiting] for p in r["robot"])
    free = timed_path(list(case.route), {})
    people = [[tuple(p) for p in track] for track in alone[0]["people"]]
    gap = gap_to_people(free, people)
    first = people[0]
    closest = min(range(len(free)), key=lambda k: math.dist(free[k], first[min(k, len(first) - 1)]))
    seen = first_sight(free, first, walls)
    ways: dict[str, Any] = {}
    for row in waiting:
        for route in _routes_from_all_starts(case):
            ways.setdefault("wait_at_start", []).append(
                find_way(route, row["people"], walls, limit)
            )
        for label, (route, hold_at) in _other_routes(case).items():
            ways.setdefault(label, []).append(
                find_way(route, row["people"], walls, limit, hold_at=hold_at, waits=hold_at > 0)
            )
    return {
        "name": case.name,
        "problems": problems,
        "robot_moved_m": round(moved, 4),
        "same_paths_alone": all(r["people"] == alone[0]["people"] for r in alone),
        # Judged before rounding: one situation overlaps by 0.3 mm.
        "undisturbed_contact": gap < 0.0,
        "undisturbed_gap_m": round(gap, 3),
        "undisturbed_arrival_s": round((len(free) - 1) * STEP_S, 1),
        "first_seen_s": seen,
        "warning_s": None if seen is None else round(closest * STEP_S - seen, 1),
        "limit_s": round(limit, 1),
        "ways": {
            label: None if None in found else max(found, key=lambda w: w["arrival_s"])
            for label, found in ways.items()
        },
        "empty_arrivals": f"{sum(r['ending'] == 'success' for r in empty)}/{len(empty)}",
    }


def report(rows: list[dict[str, Any]], folder: Path | None = None) -> dict[str, Any]:
    """Return the judgement of every scenario found in the rows."""
    by_name: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_name[row["name"].removesuffix("__empty")].append(row)
    matrix = matrix_for("people", folder)
    names = list(_scenarios(matrix))
    people = [
        scenario_report(load_case(matrix, name), by_name[name])
        for name in names
        if {"alone", "waiting"} <= {r["kind"] for r in by_name[name]}
    ]
    empty = {
        name: dict(sorted(_count(r["ending"] for r in found).items()))
        for name, found in by_name.items()
        if name not in names
    }
    return {"with_people": people, "empty_only": empty}


def _count(values: Any) -> dict[str, int]:
    counts: dict[str, int] = defaultdict(int)
    for value in values:
        counts[value] += 1
    return counts


def main(argv: list[str] | None = None) -> int:
    """Run the episodes or print the report.

    Returns:
        Process exit code.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--kinds", default="alone,waiting,empty")
    parser.add_argument("--seeds", default="1001-1005")
    parser.add_argument("--names", default="", help="only scenarios whose name contains this text")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--folder", type=Path, help="scenario folder instead of the committed set")
    args = parser.parse_args(argv)
    seeds = parse_dev_seeds(args.seeds)
    if args.report:
        rows = [json.loads(line) for line in args.report.read_text().splitlines()]
        json.dump(report(rows, args.folder), sys.stdout, indent=1)
        return 0
    if not args.run or args.out is None:
        parser.error("choose --run with --out, or --report")
    tasks = [
        (kind, name, seed, args.folder)
        for kind in args.kinds.split(",")
        for name in _scenarios(matrix_for(kind, args.folder))
        if args.names in name
        for seed in seeds
    ]
    with ProcessPoolExecutor(max_workers=args.workers) as pool, args.out.open("a") as out:
        for done in as_completed([pool.submit(run_episode, *task) for task in tasks]):
            out.write(json.dumps(done.result()) + "\n")
            out.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
