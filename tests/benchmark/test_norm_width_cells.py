"""NORM-WIDTH comparison arm: derived cells, measured widths and the campaign config."""

from __future__ import annotations

import copy
from dataclasses import replace
from pathlib import Path

import pytest
import yaml
from shapely.geometry import Polygon, box
from shapely.ops import unary_union

from robot_sf.benchmark.camera_ready._route_clearance import (
    _assert_route_clearance_feasible,
    _build_route_clearance_warnings,
)
from robot_sf.benchmark.scenario import norm_width_cells as nw
from robot_sf.nav.svg_map_parser import convert_map
from robot_sf.training.scenario_loader import load_scenarios

REPO = Path(__file__).resolve().parents[2]
CAMPAIGNS = REPO / "configs" / "benchmarks"
MAIN = CAMPAIGNS / "paper_experiment_matrix_v2_h600_s30_benchmark_data_v0_2_0_main.yaml"
NORM = CAMPAIGNS / "paper_experiment_matrix_v2_h600_s30_benchmark_data_v0_2_0_norm_width.yaml"

EXPECTED_WIDTH = {
    **{nw.norm_cell_name(cell, nw.NORM_WIDTHS[0]): 1.80 for cell in nw.PARENT_CELLS},
    **{nw.norm_cell_name(cell, nw.NORM_WIDTHS[1]): 1.22 for cell in nw.PARENT_CELLS},
}
# Openings of the parents, docs/scenario_matrix_v0_2_0.md "Width-scaled confinement cells".
PARENT_WIDTH = {
    "classic_doorway_low_scaled_v1": 1.96,
    "classic_doorway_medium_scaled_v1": 1.96,
    "classic_doorway_high_scaled_v1": 1.96,
    "classic_bottleneck_low_scaled_v1": 2.97,
    "classic_bottleneck_medium_scaled_v1": 2.97,
    "classic_bottleneck_high_scaled_v1": 2.97,
    "francis2023_narrow_hallway_scaled_v1": 2.66,
}


def _zone(points) -> Polygon:
    (ax, ay), (bx, by), (cx, cy) = points
    return Polygon([(ax, ay), (bx, by), (cx, cy), (ax + cx - bx, ay + cy - by)])


def narrowest_passage_width(map_path: Path) -> float:
    """Measure the widest disc that can travel from the spawn zone to the goal zone.

    Twice that radius is the width of the narrowest passage that every start-to-goal path
    must cross. The disc starts and ends overlapping the zones (the hallway spawns inside
    its passage, off the centreline). Bisection on the radius; free space for the disc
    centre is the map box minus walls and frame inflated by the radius.

    Returns:
        The narrowest passage width in metres (bisection tolerance 1e-4 m).
    """
    map_def = convert_map(str(map_path))
    walls = unary_union(
        [poly for obstacle in map_def.obstacles for poly in obstacle.iter_polygons()]
    )
    frame = box(0.0, 0.0, float(map_def.width), float(map_def.height))
    spawn = unary_union([_zone(z) for z in map_def.robot_spawn_zones])
    goal = unary_union([_zone(z) for z in map_def.robot_goal_zones])

    def connected(radius: float) -> bool:
        blocked = walls.buffer(radius).union(frame.exterior.buffer(radius))
        free = frame.difference(blocked)
        parts = getattr(free, "geoms", [free])
        return any(
            p.intersects(spawn.buffer(radius)) and p.intersects(goal.buffer(radius)) for p in parts
        )

    lo, hi = 0.0, 5.0
    assert connected(lo)
    while hi - lo > 1e-4:
        mid = (lo + hi) / 2.0
        lo, hi = (mid, hi) if connected(mid) else (lo, mid)
    return 2.0 * lo


def _matrix_entries(path: Path) -> dict[str, dict]:
    return {e["name"]: e for e in yaml.safe_load(path.read_text(encoding="utf-8"))["scenarios"]}


def test_generated_files_match_generator_output() -> None:
    """Maps, matrix and horizons are the generator's byte-exact output (no hand edits)."""
    for path, text in nw.render_all().items():
        assert path.is_file(), path
        assert path.read_text(encoding="utf-8") == text, f"regenerate {path.name}"


def test_fourteen_cells_with_registered_names() -> None:
    names = nw.norm_cell_names()
    assert len(names) == 14 == len(set(names))
    assert all(n.endswith(("_norm180_v1", "_norm122_v1")) for n in names)
    assert list(_matrix_entries(nw.NORM_MATRIX)) == names


@pytest.mark.parametrize("cell", sorted(PARENT_WIDTH))
def test_parent_widths_measure_as_documented(cell: str) -> None:
    """The measurement reproduces the documented parent openings (premise check)."""
    entry = _matrix_entries(nw.PARENT_MATRIX)[cell]
    path = (nw.PARENT_MATRIX.parent / entry["map_file"]).resolve()
    assert narrowest_passage_width(path) == pytest.approx(PARENT_WIDTH[cell], abs=0.01)


@pytest.mark.parametrize("cell", sorted(EXPECTED_WIDTH))
def test_norm_cell_narrowest_passage_width(cell: str) -> None:
    """Each derived cell's narrowest start-to-goal passage equals its norm width +- 0.01 m."""
    entry = _matrix_entries(nw.NORM_MATRIX)[cell]
    path = (nw.NORM_MATRIX.parent / entry["map_file"]).resolve()
    assert narrowest_passage_width(path) == pytest.approx(EXPECTED_WIDTH[cell], abs=0.01)
    assert entry["metadata"]["norm_width"]["clear_width_m"] == EXPECTED_WIDTH[cell]


def test_route_feasibility_preflight_at_robot_radius() -> None:
    """The campaign route-clearance preflight passes every derived cell at radius 0.35 m."""
    parent = yaml.safe_load(nw.PARENT_MATRIX.read_text(encoding="utf-8"))
    assert parent["scenario_overrides"]["robot_config"]["radius"] == nw.ROBOT_RADIUS_M == 0.35
    scenarios = [dict(s) for s in load_scenarios(nw.NORM_MATRIX)]
    assert len(scenarios) == 14
    assert {float(s["robot_config"]["radius"]) for s in scenarios} == {0.35}
    warnings = _build_route_clearance_warnings(scenarios)
    _assert_route_clearance_feasible(warnings)
    for warning in warnings:
        assert warning["robot_radius_m"] == pytest.approx(0.35)
        assert warning["min_clearance_margin_m"] >= 0.10 - 1e-6


def test_preflight_refuses_the_parent_route_in_the_narrowest_doorway(tmp_path: Path) -> None:
    """Mutation: the 1.22 m doorway with the unmoved parent route (0.17 m to a wall) fails."""
    from robot_sf.benchmark.camera_ready._route_clearance import (
        RouteClearanceError,
    )

    scenarios = [dict(s) for s in load_scenarios(nw.NORM_MATRIX)]
    cell = next(s for s in scenarios if s["name"] == "classic_doorway_low_norm122_v1")
    text = (nw.NORM_MATRIX.parent / cell["map_file"]).read_text(encoding="utf-8")
    assert 'd="M 31 13.73 L 8 13.73"' in text
    mutated = tmp_path / "doorway_parent_route.svg"
    mutated.write_text(text.replace('d="M 31 13.73 L 8 13.73"', 'd="M 31 13.45 L 8 13.45"'))
    with pytest.raises(RouteClearanceError):
        _assert_route_clearance_feasible(
            _build_route_clearance_warnings([{**cell, "map_file": str(mutated)}])
        )
    passage = nw.PASSAGE_MAPS["classic_doorway_low_scaled_v1.svg"]
    assert nw.robot_lateral_offset(passage, 1.80, 13.45) == pytest.approx(0.0)
    assert nw.robot_lateral_offset(passage, 1.22, 13.45) == pytest.approx(0.28)


def test_norm_cells_differ_from_parents_only_in_geometry() -> None:
    """Except name, map, lane coordinates and the norm metadata, a cell equals its parent."""
    parents = _matrix_entries(nw.PARENT_MATRIX)
    for name, entry in _matrix_entries(nw.NORM_MATRIX).items():
        meta = entry["metadata"]["norm_width"]
        parent = copy.deepcopy(parents[meta["parent_scenario"]])
        derived = copy.deepcopy(entry)
        del derived["metadata"]["norm_width"]
        for row in (parent, derived):
            row.pop("name")
            row.pop("map_file")
            for ped in row.get("single_pedestrians", []):
                for key in ("start", "goal", "trajectory"):
                    ped.pop(key, None)
        assert derived == parent, name
        assert meta["clearance_ratio"] == pytest.approx(meta["clear_width_m"] / 0.70, abs=1e-4)


def test_matrix_wide_settings_equal_the_release_matrix() -> None:
    parent = yaml.safe_load(nw.PARENT_MATRIX.read_text(encoding="utf-8"))
    norm = yaml.safe_load(nw.NORM_MATRIX.read_text(encoding="utf-8"))
    for key in ("scenario_overrides", "authored_pose_check", "map_search_paths"):
        assert norm[key] == parent[key], key
    assert "scenario_overrides_by_name" not in norm
    assert not set(parent.get("scenario_overrides_by_name", {})) & set(nw.PARENT_CELLS)


def test_horizons_equal_the_parent_horizons() -> None:
    parent = yaml.safe_load(nw.PARENT_HORIZONS.read_text(encoding="utf-8"))["scenarios"]
    norm = yaml.safe_load(nw.NORM_HORIZONS.read_text(encoding="utf-8"))["scenarios"]
    assert len(norm) == 14
    for name, row in norm.items():
        parent_name = name.rsplit("_norm", 1)[0] + "_scaled_v1"
        assert row == parent[parent_name]


def test_authored_pose_check_passes() -> None:
    """Loading the matrix runs the fail-closed authored pose check (#10673)."""
    assert len(load_scenarios(nw.NORM_MATRIX)) == 14


def _campaign(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


ALLOWED_DIFF = {
    "name",
    "scenario_matrix",
    "scenario_horizons",
    "scenario_horizons_sha256",
    "episode_inventory.expected_count",
}
# The 1.22 m hallway has no goal that leaves 0.35 m between the 0.35 m robot and both walls, so this
# campaign keeps the goal rule of its scene file.
GOAL_RULE = "scenario_overrides.simulation_config.robot_goal_sampling_policy"


def _flat(payload: dict, prefix: str = "") -> dict[str, object]:
    out: dict[str, object] = {}
    for key, value in payload.items():
        path = f"{prefix}{key}"
        if isinstance(value, dict):
            out.update(_flat(value, f"{path}."))
        else:
            out[path] = value
    return out


def test_campaign_differs_from_main_only_in_name_count_and_scenario_list() -> None:
    from hashlib import sha256

    from scripts.tools.generate_authored_horizon_schedule import free_travel_schedule_bytes

    main, norm = _flat(_campaign(MAIN)), _flat(_campaign(NORM))
    assert main.pop(GOAL_RULE) == "footprint_clearance_v2"
    assert set(main) == set(norm)
    changed = {key for key in main if main[key] != norm[key]}
    assert changed == ALLOWED_DIFF
    assert norm["name"] == "paper_experiment_matrix_v2_h600_s30_benchmark_data_v0_2_0_norm_width"
    assert (REPO / str(norm["scenario_matrix"])) == nw.NORM_MATRIX
    schedule = (REPO / str(norm["scenario_horizons"])).read_bytes()
    assert schedule == free_travel_schedule_bytes(NORM, repository_root=REPO)
    assert sha256(schedule).hexdigest() == norm["scenario_horizons_sha256"]


def test_campaign_diff_test_catches_a_changed_planner_key() -> None:
    """Mutation: any change outside the allowed keys shows up in the diff."""
    norm = _campaign(NORM)
    norm["seed_policy"]["seed_set"] = "other"
    changed = {k for k, v in _flat(_campaign(MAIN)).items() if _flat(norm).get(k) != v}
    assert changed - ALLOWED_DIFF == {"seed_policy.seed_set", GOAL_RULE}


def test_campaign_expected_count_is_cells_times_planners_times_seeds() -> None:
    norm = _campaign(NORM)
    planners = norm["planners"]
    assert len(planners) == 10
    assert [p["key"] for p in planners] == [p["key"] for p in _campaign(MAIN)["planners"]]
    assert norm["seed_policy"]["expected_seed_set_size"] == 30
    assert norm["episode_inventory"]["expected_count"] == 14 * 10 * 30 == 4200


def test_campaign_config_resolves_the_fourteen_cells() -> None:
    """The camera-ready loader resolves exactly the 14 cells with the pinned horizons."""
    from robot_sf.benchmark.camera_ready._config import (
        _load_campaign_scenarios,
        load_campaign_config,
    )

    cfg = load_campaign_config(NORM)
    # Development seed in place of the sealed set, as in test_episode_inventory_v0_2_0.py.
    cfg = replace(cfg, seed_policy=replace(cfg.seed_policy, mode="fixed-list", seeds=(1001,)))
    scenarios = _load_campaign_scenarios(cfg)
    assert sorted(s["name"] for s in scenarios) == sorted(nw.norm_cell_names())
