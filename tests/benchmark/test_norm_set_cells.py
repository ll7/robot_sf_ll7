"""Norm-based 0.2.0 sidewalk set: generated files, measured widths, zones and the campaign.

Design and gates: docs/scenario_norm_set_v0_2_0.md (G4 zones fit, G5 disc path).
"""

from __future__ import annotations

import itertools
from pathlib import Path

import pytest
import yaml
from shapely.geometry import Polygon, box
from shapely.ops import unary_union

from robot_sf.benchmark.camera_ready._route_clearance import (
    _assert_route_clearance_feasible,
    _build_route_clearance_warnings,
)
from robot_sf.benchmark.scenario import norm_set_cells as ns
from robot_sf.nav.spawn_clearance import SPAWN_CLEARANCE_MARGIN_M
from robot_sf.nav.svg_map_parser import convert_map
from robot_sf.training.scenario_loader import load_scenarios

REPO = Path(__file__).resolve().parents[2]
CAMPAIGNS = REPO / "configs" / "benchmarks"
MAIN = CAMPAIGNS / "paper_experiment_matrix_v2_h600_s30_benchmark_data_v0_2_0_main.yaml"
NORM_SET = CAMPAIGNS / "paper_experiment_matrix_v2_h600_s30_benchmark_data_v0_2_0_norm_set.yaml"

# Fixed in the design before any run (docs/scenario_norm_set_v0_2_0.md, Section 2).
NORM_WIDTH_BY_TYPE = {"F180": 1.80, "F250": 2.50, "O122": 1.22, "O100": 1.00, "D090": 0.90}
WIDTH_TOLERANCE_M = 0.02
MIN_ZONE_DEPTH_M = 0.50
ARRIVAL_RADII_M = (0.20, 0.25)


def _zone(points) -> Polygon:
    (ax, ay), (bx, by), (cx, cy) = points
    return Polygon([(ax, ay), (bx, by), (cx, cy), (ax + cx - bx, ay + cy - by)])


def _map_geometry(map_path: Path):
    map_def = convert_map(str(map_path))
    walls = unary_union(
        [poly for obstacle in map_def.obstacles for poly in obstacle.iter_polygons()]
    )
    frame = box(0.0, 0.0, float(map_def.width), float(map_def.height))
    spawn = [_zone(z) for z in map_def.robot_spawn_zones]
    goal = [_zone(z) for z in map_def.robot_goal_zones]
    return walls, frame, spawn, goal


def narrowest_passage_width(map_path: Path) -> float:
    """Measure the widest disc that can travel from the spawn zone to the goal zone.

    Same measurement as the NORM-WIDTH arm (PR #10778): bisection on the disc radius; free
    space for the disc centre is the map box minus walls and frame inflated by the radius.

    Returns:
        Twice the largest connecting radius (tolerance 1e-4 m).
    """
    walls, frame, spawn, goal = _map_geometry(map_path)
    spawn_u, goal_u = unary_union(spawn), unary_union(goal)

    def connected(radius: float) -> bool:
        blocked = walls.buffer(radius).union(frame.exterior.buffer(radius))
        free = frame.difference(blocked)
        parts = getattr(free, "geoms", [free])
        return any(
            p.intersects(spawn_u.buffer(radius)) and p.intersects(goal_u.buffer(radius))
            for p in parts
        )

    lo, hi = 0.0, 5.0
    assert connected(lo)
    while hi - lo > 1e-4:
        mid = (lo + hi) / 2.0
        lo, hi = (mid, hi) if connected(mid) else (lo, mid)
    return 2.0 * lo


def _matrix_entries() -> dict[str, dict]:
    payload = yaml.safe_load(ns.NORM_SET_MATRIX.read_text(encoding="utf-8"))
    return {entry["name"]: entry for entry in payload["scenarios"]}


def _map_path(entry: dict) -> Path:
    return (ns.NORM_SET_MATRIX.parent / entry["map_file"]).resolve()


CELL_NAMES = [cell.name for cell in ns.cells()]


def test_generated_files_match_generator_output() -> None:
    """Maps, matrix and horizons are the generator's byte-exact output (no hand edits)."""
    for path, text in ns.render_all().items():
        assert path.is_file(), path
        assert path.read_text(encoding="utf-8") == text, f"regenerate {path.name}"


def test_twenty_one_cells_three_densities_per_type_and_flow() -> None:
    """(2 footway types x 2 flows + 3 one-flow types) x 3 densities = 21 cells."""
    assert len(CELL_NAMES) == 21 == len(set(CELL_NAMES))
    assert list(_matrix_entries()) == CELL_NAMES
    by_group: dict[tuple[str, str], list[int]] = {}
    for cell in ns.cells():
        by_group.setdefault((cell.norm.key, cell.flow), []).append(cell.pedestrians)
    assert len(by_group) == 7
    assert all(counts == [1, 2, 3] for counts in by_group.values())
    for name, entry in _matrix_entries().items():
        count = int(name.rsplit("_", 1)[1])
        assert len(entry["single_pedestrians"]) == count


def test_norm_widths_are_the_registered_ones() -> None:
    """Each type carries the width fixed in the design, in the generator and in the matrix."""
    assert {norm.key: norm.width_m for norm in ns.NORM_TYPES} == NORM_WIDTH_BY_TYPE
    for entry in _matrix_entries().values():
        meta = entry["metadata"]["norm_set"]
        assert meta["passage_width_m"] == NORM_WIDTH_BY_TYPE[meta["type"]]


@pytest.mark.parametrize("cell", CELL_NAMES)
def test_narrowest_passage_equals_norm_width(cell: str) -> None:
    """G5: the measured narrowest start-to-goal passage equals the norm width +- 0.02 m."""
    entry = _matrix_entries()[cell]
    expected = entry["metadata"]["norm_set"]["passage_width_m"]
    measured = narrowest_passage_width(_map_path(entry))
    assert measured == pytest.approx(expected, abs=WIDTH_TOLERANCE_M)
    # A 0.70 m disc (radius 0.35 m) connects spawn and goal zone.
    assert measured >= 2 * ns.ROBOT_RADIUS_M - 1e-9


def test_width_measurement_detects_a_narrower_door(tmp_path: Path) -> None:
    """Mutation: closing the 0.90 m door to 0.80 m changes the measured width."""
    entry = _matrix_entries()["norm_building_door_0p90m__oncoming_1"]
    text = _map_path(entry).read_text(encoding="utf-8")
    lower = 'x="16.4" y="2.35" width="0.2" height="2.65"'
    assert lower in text
    mutated = tmp_path / "door_0p80.svg"
    mutated.write_text(
        text.replace(lower, 'x="16.4" y="2.25" width="0.2" height="2.75"'), encoding="utf-8"
    )
    assert narrowest_passage_width(mutated) == pytest.approx(0.80, abs=WIDTH_TOLERANCE_M)


@pytest.mark.parametrize("cell", CELL_NAMES)
def test_zones_fit_and_leave_room_for_a_sampling_margin(cell: str) -> None:
    """G4: zones lie in free space, are >= 0.5 m deep and fit a margin of 0.20 or 0.25 m.

    The whole zone is admissible for a robot disc of radius 0.35 m with the 0.10 m sampling
    margin, and shrinking the zone by an arrival radius of 0.20 or 0.25 m leaves a non-empty
    target region.
    """
    walls, frame, spawn, goal = _map_geometry(_map_path(_matrix_entries()[cell]))
    assert len(spawn) == 1 and len(goal) == 1
    clearance = ns.ROBOT_RADIUS_M + SPAWN_CLEARANCE_MARGIN_M
    blocked = walls.buffer(clearance).union(frame.exterior.buffer(clearance))
    for zone in (*spawn, *goal):
        minx, miny, maxx, maxy = zone.bounds
        assert min(maxx - minx, maxy - miny) >= MIN_ZONE_DEPTH_M
        assert zone.intersection(blocked).area == pytest.approx(0.0, abs=1e-9)
        for radius in ARRIVAL_RADII_M:
            assert not zone.buffer(-radius).is_empty


def test_scenarios_load_and_pass_route_clearance_at_radius_035() -> None:
    """G5: the fail-closed pose check loads every cell; route preflight passes at 0.35 m."""
    scenarios = [dict(s) for s in load_scenarios(ns.NORM_SET_MATRIX)]
    assert [s["name"] for s in scenarios] == CELL_NAMES
    assert {float(s["robot_config"]["radius"]) for s in scenarios} == {0.35}
    warnings = _build_route_clearance_warnings(scenarios)
    _assert_route_clearance_feasible(warnings)


def test_door_route_keeps_ten_centimetres_per_side() -> None:
    """The 0.90 m door leaves 0.10 m per side of the 0.70 m robot on its route."""
    norm = next(n for n in ns.NORM_TYPES if n.key == "D090")
    route = ns.robot_route(norm)
    door_lo = ns.centre_y(norm) - norm.width_m / 2.0
    assert all(y == pytest.approx(ns.centre_y(norm)) for _, y in route)
    assert ns.centre_y(norm) - ns.ROBOT_RADIUS_M - door_lo == pytest.approx(0.10)


def test_horizons_meet_the_release_rule() -> None:
    """Horizon >= 1.5 x free driving time at 1.67 m/s on the robot route."""
    schedule = yaml.safe_load(ns.NORM_SET_HORIZONS.read_text(encoding="utf-8"))["scenarios"]
    assert sorted(schedule) == sorted(CELL_NAMES)
    for cell in ns.cells():
        route = ns.robot_route(cell.norm)
        length = sum(
            ((bx - ax) ** 2 + (by - ay) ** 2) ** 0.5
            for (ax, ay), (bx, by) in itertools.pairwise(route)
        )
        steps = schedule[cell.name]["recommended_horizon_steps"]
        assert steps * 0.1 >= 1.5 * length / 1.67


def test_campaign_differs_from_main_only_in_registered_keys() -> None:
    """_norm_set is _main except name, matrix, horizons + digest, and count."""
    main = yaml.safe_load(MAIN.read_text(encoding="utf-8"))
    norm = yaml.safe_load(NORM_SET.read_text(encoding="utf-8"))
    for key in ("name", "scenario_matrix", "scenario_horizons", "scenario_horizons_sha256"):
        assert norm.pop(key) != main.pop(key)
    assert norm["episode_inventory"].pop("expected_count") == 6300
    main["episode_inventory"].pop("expected_count")
    assert norm["scenario_overrides"]["robot_config"]["radius"] == 0.35
    assert norm == main
    assert len(norm["planners"]) == 10
    assert norm["seed_policy"]["seed_set"] == "release_eval_0_2_0"


def test_campaign_paths_and_digest_resolve() -> None:
    """The campaign pins the generated free-travel schedule for its scenario matrix."""
    import hashlib

    from scripts.tools.generate_authored_horizon_schedule import free_travel_schedule_bytes

    norm = yaml.safe_load(NORM_SET.read_text(encoding="utf-8"))
    assert (REPO / norm["scenario_matrix"]).resolve() == ns.NORM_SET_MATRIX
    schedule = (REPO / norm["scenario_horizons"]).read_bytes()
    assert schedule == free_travel_schedule_bytes(NORM_SET, repository_root=REPO)
    assert hashlib.sha256(schedule).hexdigest() == norm["scenario_horizons_sha256"]


def test_campaign_expected_count_is_cells_times_planners_times_seeds() -> None:
    """6,300 = 21 cells x 10 planners x 30 seeds."""
    norm = yaml.safe_load(NORM_SET.read_text(encoding="utf-8"))
    count = (
        len(CELL_NAMES) * len(norm["planners"]) * int(norm["seed_policy"]["expected_seed_set_size"])
    )
    assert count == norm["episode_inventory"]["expected_count"] == 6300


def _render_into(tmp_path: Path) -> Path:
    """Write the generated maps and matrix into a scratch tree; return the matrix path."""
    for path, text in ns.render_all().items():
        target = tmp_path / path.relative_to(ns.REPO_ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")
    return tmp_path / ns.NORM_SET_MATRIX.relative_to(ns.REPO_ROOT)


def test_spawn_gate_refuses_a_pedestrian_start_next_to_the_robot_spawn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Mutation: the first-draft same-direction start (x = 7.0) fails the load-time gate."""
    monkeypatch.setattr(ns, "SAME_DIRECTION_STARTS", (7.0, 9.3, 11.6))
    with pytest.raises(Exception, match="robot start clearance"):
        load_scenarios(_render_into(tmp_path))


def test_route_gate_refuses_a_door_pedestrian_leg_that_cuts_the_frame(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Mutation: the first-draft door leg (x = 18 straight to the lane at x = 15) is refused."""
    original = ns.pedestrians

    def first_draft(cell):
        peds = original(cell)
        for ped in peds:
            if len(ped.get("trajectory", [])) > 1:
                ped.pop("wait_at", None)
                ped["trajectory"] = [
                    ped["trajectory"][0],
                    (15.0, ns.lane_y()),
                    ped["trajectory"][-1],
                ]
        return peds

    monkeypatch.setattr(ns, "pedestrians", first_draft)
    with pytest.raises(Exception, match="too little room to the nearest wall"):
        load_scenarios(_render_into(tmp_path))
