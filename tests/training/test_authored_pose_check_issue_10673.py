"""Load-time refusal of invalid authored pedestrian poses and the 0.2.0 matrix (#10673)."""

from __future__ import annotations

import hashlib
from concurrent.futures import ThreadPoolExecutor
from importlib.util import find_spec
from pathlib import Path

import pytest
import yaml
from shapely.geometry import LineString
from shapely.ops import unary_union

from robot_sf import api
from robot_sf.training.authored_pose_check import (
    AuthoredPoseError,
    check_scenario_authored_poses,
)
from robot_sf.common.robot_defaults import DEFAULT_ROBOT_RADIUS
from robot_sf.training.scenario_loader import build_robot_config_from_scenario, load_scenarios

REPO = Path(__file__).resolve().parents[2]
SCALED_FOR_ROBOT_RADIUS_M = 0.45
MATRIX_V0_2_0 = REPO / "configs/scenarios/classic_interactions_francis2023_release_v0_2_0.yaml"
MATRIX_0_0_8 = REPO / "configs/scenarios/classic_interactions_francis2023_release_0_0_8_v1.yaml"
# Published 0.0.8 matrix bytes (benchmark_data_release_s30_h600.template.yaml, scenario section).
MATRIX_0_0_8_SHA256 = "af4e9a7a22f9d5f373eb4a3323984e0de6d79edd4263f1c023e9efddff2fd25f"

# 20 x 10 corridor (walls 1 m) with a sealed 4 x 4 room whose inside (15..17, 4..6) is
# unreachable from the corridor, and a robot spawn zone at the left end.
_FIXTURE_SVG = """<?xml version="1.0" encoding="UTF-8" standalone="no"?>
<svg width="20" height="10" viewBox="0 0 20 10" version="1.1"
  xmlns="http://www.w3.org/2000/svg"
  xmlns:inkscape="http://www.inkscape.org/namespaces/inkscape">
  <g inkscape:label="obstacles">
    <rect x="0" y="0" width="20" height="1" inkscape:label="obstacle" />
    <rect x="0" y="9" width="20" height="1" inkscape:label="obstacle" />
    <rect x="0" y="0" width="1" height="10" inkscape:label="obstacle" />
    <rect x="19" y="0" width="1" height="10" inkscape:label="obstacle" />
    <rect x="14" y="3" width="4" height="1" inkscape:label="obstacle" />
    <rect x="14" y="6" width="4" height="1" inkscape:label="obstacle" />
    <rect x="14" y="3" width="1" height="4" inkscape:label="obstacle" />
    <rect x="17" y="3" width="1" height="4" inkscape:label="obstacle" />
  </g>
  <g inkscape:label="robot">
    <rect x="1.5" y="1.5" width="2" height="2" inkscape:label="robot_spawn_zone" />
    <rect x="16" y="7.5" width="2" height="1" inkscape:label="robot_goal_zone" />
    <path d="M 2.5 2.5 L 10 8 L 17 8" inkscape:label="robot_route_0_0" />
  </g>
  <g inkscape:label="single_pedestrians">
    <circle cx="8" cy="5" r="0.3" inkscape:label="single_ped_a_start" />
    <circle cx="12" cy="5" r="0.3" inkscape:label="single_ped_a_goal" />
    <circle cx="8" cy="7" r="0.3" inkscape:label="single_ped_b_start" />
    <circle cx="4" cy="7" r="0.3" inkscape:label="single_ped_b_goal" />
  </g>
</svg>
"""


def _write_matrix(tmp_path: Path, single_pedestrians: list[dict] | None) -> Path:
    (tmp_path / "fixture.svg").write_text(_FIXTURE_SVG)
    scenario: dict = {
        "name": "fixture_cell",
        "map_file": "fixture.svg",
        "simulation_config": {"max_episode_steps": 100, "ped_density": 0.0, "ped_radius": 0.28},
    }
    if single_pedestrians is not None:
        scenario["single_pedestrians"] = single_pedestrians
    matrix = tmp_path / "matrix.yaml"
    matrix.write_text(
        yaml.safe_dump({"authored_pose_check": "fail_closed_v1", "scenarios": [scenario]})
    )
    return matrix


def _refusals(matrix: Path) -> list:
    with pytest.raises(AuthoredPoseError) as excinfo:
        load_scenarios(matrix)
    return list(excinfo.value.refusals)


def test_valid_fixture_loads_and_poses_stay_as_authored(tmp_path: Path) -> None:
    """A valid fixture passes and the loader keeps the authored values untouched."""
    authored = [{"id": "a", "start": [8.0, 5.0], "goal": [12.0, 5.0]}]
    (scenario,) = load_scenarios(_write_matrix(tmp_path, authored))
    assert scenario["single_pedestrians"] == authored
    report = check_scenario_authored_poses(scenario, scenario_path=tmp_path / "matrix.yaml")
    assert report.refusals == ()
    assert report.checked_actors == 2


def test_overlapping_starts_are_refused_with_scenario_and_actor(tmp_path: Path) -> None:
    """Two authored bodies closer than 0.56 m refuse the matrix; nothing is moved."""
    refusals = _refusals(_write_matrix(tmp_path, [{"id": "b", "start": [8.3, 5.2]}]))
    assert [(r.scenario, r.actor, r.rule) for r in refusals] == [
        ("fixture_cell", "a+b", "start_overlaps_body")
    ]
    assert refusals[0].distance_m == pytest.approx(0.3606, abs=1e-3)
    assert refusals[0].required_m == pytest.approx(0.56)


def test_goal_behind_a_wall_is_refused(tmp_path: Path) -> None:
    """A goal inside a sealed room has no line of sight and no route for the body."""
    refusals = _refusals(_write_matrix(tmp_path, [{"id": "a", "goal": [16.0, 5.0]}]))
    assert [(r.actor, r.rule) for r in refusals] == [("a", "target_unreachable")]
    assert "fixture_cell" in str(refusals[0].describe())


@pytest.mark.parametrize(
    ("pedestrian", "label", "clearance"),
    [
        ({"goal": [18.5, 5.0]}, "goal", 0.0),
        ({"goal": None, "trajectory": [[12.0, 5.0], [18.5, 5.0]]}, "waypoint 1", 0.0),
        ({"start": [8.0, 2.8], "goal": [18.5, 2.8]}, "goal", 0.2),
    ],
    ids=["detour-to-goal", "detour-between-waypoints", "body-clips-wall"],
)
def test_blocked_scripted_leg_is_refused_even_when_endpoints_are_reachable(
    tmp_path: Path, pedestrian: dict, label: str, clearance: float
) -> None:
    """The room can be bypassed, but the scripted leg must clear it at body radius."""
    (refusal,) = _refusals(_write_matrix(tmp_path, [{"id": "a", **pedestrian}]))
    assert (refusal.scenario, refusal.actor, refusal.rule) == (
        "fixture_cell",
        "a",
        "target_unreachable",
    )
    assert f"leg to {label}" in refusal.detail
    assert refusal.distance_m == pytest.approx(clearance)
    assert refusal.required_m == pytest.approx(0.28)


def test_goal_and_start_inside_walls_are_refused(tmp_path: Path) -> None:
    """Targets and starts need a body radius of room to the nearest wall."""
    refusals = _refusals(
        _write_matrix(
            tmp_path,
            [{"id": "a", "goal": [14.5, 5.0]}, {"id": "b", "start": [8.0, 1.1]}],
        )
    )
    assert {(r.actor, r.rule) for r in refusals} == {
        ("a", "target_in_wall"),
        ("b", "start_in_wall"),
    }


def test_start_overlapping_robot_spawn_is_refused(tmp_path: Path) -> None:
    """An authored start within one robot radius plus body radius of the spawn zone fails."""
    refusals = _refusals(_write_matrix(tmp_path, [{"id": "b", "start": [3.8, 3.8]}]))
    assert [(r.actor, r.rule) for r in refusals] == [("b", "start_overlaps_robot_spawn")]


def test_unknown_policy_value_is_rejected(tmp_path: Path) -> None:
    """Only the declared policy name opts in."""
    matrix = _write_matrix(tmp_path, None)
    data = yaml.safe_load(matrix.read_text())
    data["authored_pose_check"] = "lenient"
    matrix.write_text(yaml.safe_dump(data))
    with pytest.raises(ValueError, match="authored_pose_check must be 'fail_closed_v1'"):
        load_scenarios(matrix)


def test_release_v0_2_0_matrix_loads_with_zero_refusals() -> None:
    """The 0.2.0 matrix opts in, loads with 0 refusals and has 57 uniquely named cells."""
    data = yaml.safe_load(MATRIX_V0_2_0.read_text())
    assert data["authored_pose_check"] == "fail_closed_v1"
    scenarios = load_scenarios(MATRIX_V0_2_0)
    names = [scenario["name"] for scenario in scenarios]
    assert len(names) == 57
    assert len(set(names)) == 57


def test_release_v0_2_0_matrix_loads_with_refusing_spawn_guard() -> None:
    """All release cells pass the foundation speed model's load-time spawn guard."""
    if find_spec("robot_sf.sim.pedestrian_speed_model") is None:
        pytest.skip("The refusing authored spawn guard from PR #10687 is not installed yet")

    assert len(load_scenarios(MATRIX_V0_2_0)) == 57


def test_scaled_confinement_keeps_legacy_joint_margin() -> None:
    """Measure the loaded gaps across the passages with the foundation footprints (#10722)."""
    scenarios = {row["name"]: row for row in load_scenarios(MATRIX_V0_2_0)}
    passages = [
        ("classic_doorway", ((22, 11), (22, 17)), 0.50, (1, 2, 3)),
        ("classic_bottleneck", ((17, 20), (23, 20)), 1.51, (1, 1, 3)),
        ("francis2023_narrow_hallway", ((15, 0), (15, 6)), 1.20, (1,)),
    ]
    for family, endpoints, margin, counts in passages:
        bands = ("_low", "_medium", "_high") if len(counts) == 3 else ("",)
        section = LineString(endpoints)
        across = 0 if endpoints[0][1] == endpoints[1][1] else 1
        for band, count in zip(bands, counts, strict=True):
            name = f"{family}{band}_scaled_v1"
            assert name in scenarios, f"Missing scaled confinement cell {name}"
            cfg = build_robot_config_from_scenario(scenarios[name], scenario_path=MATRIX_V0_2_0)
            (map_def,) = cfg.map_pool.map_defs.values()
            walls = unary_union([wall.geometry for wall in map_def.obstacles])
            opening = section.difference(walls)
            assert opening.geom_type == "LineString"
            assert opening.covers(section.interpolate(0.5, normalized=True)), name
            assert cfg.robot_config.radius == pytest.approx(DEFAULT_ROBOT_RADIUS), name
            assert cfg.sim_config.ped_radius == pytest.approx(0.28), name
            # The cells were scaled for the 0.45 m disc; the 0.35 m amendment keeps their geometry.
            joint_margin = opening.length - 2 * (
                SCALED_FOR_ROBOT_RADIUS_M + cfg.sim_config.ped_radius
            )
            assert joint_margin == pytest.approx(margin), name
            assert len(map_def.single_pedestrians) == count, name
            # The straight approach admits the entire spawn zone at the robot footprint.
            low_face, high_face = opening.bounds[across], opening.bounds[across + 2]
            for zone in map_def.robot_spawn_zones:
                lateral = [corner[across] for corner in zone]
                assert min(lateral) >= low_face + cfg.robot_config.radius, name
                assert max(lateral) <= high_face - cfg.robot_config.radius, name


def test_release_join_group_keeps_authored_roles_and_relocated_start() -> None:
    """The relocated joining pedestrian still approaches the two waiting anchors."""
    (scenario,) = (
        scenario
        for scenario in load_scenarios(MATRIX_V0_2_0)
        if scenario["name"] == "francis2023_join_group"
    )
    config = build_robot_config_from_scenario(scenario, scenario_path=MATRIX_V0_2_0)
    (map_def,) = config.map_pool.map_defs.values()
    pedestrians = {ped.id: ped for ped in map_def.single_pedestrians}

    assert {ped_id: ped.role for ped_id, ped in pedestrians.items()} == {
        "h1": "wait",
        "h2": "wait",
        "h3": "join",
    }
    assert pedestrians["h1"].initial_group_id == pedestrians["h2"].initial_group_id == "anchors"
    assert all(ped.goal is None for ped in pedestrians.values())
    joiner = pedestrians["h3"]
    assert joiner.role_target_id == "h1"
    assert joiner.join_radius_m == pytest.approx(0.8)
    assert joiner.start == pytest.approx((5.80, 13.39))


def test_release_0_0_8_matrix_is_unchanged_and_still_loads() -> None:
    """The published 0.0.8 matrix keeps its bytes, its 48 cells and does not opt in."""
    assert hashlib.sha256(MATRIX_0_0_8.read_bytes()).hexdigest() == MATRIX_0_0_8_SHA256
    scenarios = load_scenarios(MATRIX_0_0_8)
    assert len(scenarios) == 48
    assert "authored_pose_check" not in yaml.safe_load(MATRIX_0_0_8.read_text())


def test_check_finds_the_known_0_0_8_defects_only_in_two_scenarios() -> None:
    """Run report-only on 0.0.8: the wall and overlap defects of GOALLOS are found."""
    refused: dict[str, set[str]] = {}
    for scenario in load_scenarios(MATRIX_0_0_8):
        report = check_scenario_authored_poses(scenario, scenario_path=MATRIX_0_0_8)
        for finding in report.refusals:
            refused.setdefault(finding.scenario, set()).add(f"{finding.actor}:{finding.rule}")
    assert set(refused) == {
        "classic_realworld_double_bottleneck_high",
        "classic_station_platform_medium",
    }
    assert "p3:target_in_wall" in refused["classic_station_platform_medium"]
    assert "l1:start_in_wall" in refused["classic_realworld_double_bottleneck_high"]
    assert "l1+l2:start_overlaps_body" in refused["classic_realworld_double_bottleneck_high"]


CAMPAIGN_V0_2_0 = (
    REPO / "configs/benchmarks/paper_experiment_matrix_v2_h600_s30_benchmark_data_v0_2_0.yaml"
)
NAMES_V0_2_0 = REPO / "configs/scenarios/classic_interactions_francis2023_release_v0_2_0_names.yaml"


def _load_script(name: str):
    import importlib.util

    path = REPO / "scripts/validation" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_matrix_runner_propagates_unexpected_episode_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An unexpected worker error must reach the caller with its traceback."""
    checks = _load_script("run_issue_10673_matrix_checks")
    matrix = _write_matrix(tmp_path, None)

    def broken_episode(_task: dict) -> dict:
        raise AttributeError("unexpected episode implementation error")

    monkeypatch.setattr(checks, "ProcessPoolExecutor", ThreadPoolExecutor)
    monkeypatch.setattr(checks, "run_episode", broken_episode)
    with pytest.raises(AttributeError, match="unexpected episode implementation error"):
        checks.main(
            [
                "--matrix",
                str(matrix),
                "--seeds",
                "1001",
                "--planners",
                "goal",
                "--workers",
                "1",
                "--out",
                str(tmp_path / "rows.jsonl"),
            ]
        )


def test_campaign_records_the_resolved_matrix_hashes() -> None:
    """The 0.2.0 campaign points at the 0.2.0 matrix and records its resolved identity."""
    certify = _load_script("certify_issue_10673_horizons")
    campaign = yaml.safe_load(CAMPAIGN_V0_2_0.read_text())
    assert campaign["scenario_matrix"] == (
        "configs/scenarios/classic_interactions_francis2023_release_v0_2_0.yaml"
    )
    resolved = certify.resolved_matrix_hashes(CAMPAIGN_V0_2_0)
    assert campaign["expected_scenario_matrix_hash"] == resolved["expected_scenario_matrix_hash"]
    assert (
        campaign["scenario_matrix_resolved_sha256"] == resolved["scenario_matrix_resolved_sha256"]
    )
    schedule = REPO / campaign["scenario_horizons"]
    assert hashlib.sha256(schedule.read_bytes()).hexdigest() == campaign["scenario_horizons_sha256"]


def test_release_matrix_resolves_the_foundation_wall_law_for_every_cell() -> None:
    """The release-wide override reaches the runtime, including inherited cells."""
    scenarios = load_scenarios(MATRIX_V0_2_0)
    assert len(scenarios) == 57
    wall_laws = {
        build_robot_config_from_scenario(
            scenario, scenario_path=MATRIX_V0_2_0
        ).sim_config.obstacle_force_law_version
        for scenario in scenarios
    }
    assert wall_laws == {"moussaid_2009_nearest_v1"}


def test_every_horizon_is_at_least_one_and_a_half_free_driving_times() -> None:
    """Re-certified horizons: >= 1.5 x route length / 1.67 m/s (or the cell's lower cap)."""
    certify = _load_script("certify_issue_10673_horizons")
    rows = certify.certify(MATRIX_V0_2_0)
    assert len(rows) == 57
    short = [row["cell"] for row in rows if not row["pass"]]
    assert short == []
    schedule = yaml.safe_load(
        (REPO / "configs/benchmarks/horizon_schedules/release_v0_2_0_authored_v1.yaml").read_text()
    )["scenarios"]
    assert {row["cell"]: row["horizon_steps"] for row in rows} == {
        cell: entry["recommended_horizon_steps"] for cell, entry in schedule.items()
    }


def test_name_table_keeps_every_0_0_8_id_as_join_key() -> None:
    """Every 0.2.0 cell has one row; the 48 0.0.8 ids are unchanged so rows join."""
    cells = yaml.safe_load(NAMES_V0_2_0.read_text())["cells"]
    matrix_ids = {scenario["name"] for scenario in load_scenarios(MATRIX_V0_2_0)}
    assert {row["scenario_id"] for row in cells} == matrix_ids
    legacy = [row for row in cells if row["legacy_0_0_8_id"] is not None]
    assert len(legacy) == 48
    assert all(row["legacy_0_0_8_id"] == row["scenario_id"] for row in legacy)
    old_ids = {scenario["name"] for scenario in load_scenarios(MATRIX_0_0_8)}
    assert {row["legacy_0_0_8_id"] for row in legacy} == old_ids
    assert len({row["name"] for row in cells}) == len(cells)


def test_release_bottleneck_cells_have_zero_one_and_three_pedestrians() -> None:
    """The low release cell controls for geometry and the denser cells retain actors."""
    scenarios = {scenario["name"]: scenario for scenario in load_scenarios(MATRIX_V0_2_0)}
    for band, expected_count in (("low", 0), ("medium", 1), ("high", 3)):
        scenario = scenarios[f"classic_bottleneck_{band}"]
        config = build_robot_config_from_scenario(scenario, scenario_path=MATRIX_V0_2_0)
        (map_def,) = config.map_pool.map_defs.values()
        assert len(map_def.single_pedestrians) == expected_count, band
        assert config.sim_config.ped_density_by_difficulty[config.sim_config.difficulty] == 0.0

    cells = yaml.safe_load(NAMES_V0_2_0.read_text())["cells"]
    (low_row,) = (row for row in cells if row["scenario_id"] == "classic_bottleneck_low")
    assert low_row["role"] == "empty control"
    assert scenarios["classic_bottleneck_low"]["metadata"]["interaction_role"] == "empty_control"


def test_bottleneck_summary_keeps_control_visible_without_pooling_its_rows() -> None:
    """Report all three cells while zeroing the control's contribution to pooled rates."""
    checks = _load_script("run_issue_10673_matrix_checks")
    base = {
        "planner": "goal",
        "termination": "success",
        "robot_max_x": 0.0,
        "robot_pillar_crossing_y": None,
    }
    rows = [
        {
            **base,
            "cell": f"classic_bottleneck_{band}",
            "encounter": band == "medium",
            "pedestrians": [],
        }
        for band in ("low", "medium", "high")
    ]
    rows[0]["interaction_role"] = "empty_control"

    summary = {item["cell"]: item for item in checks.summarize(rows)}

    assert summary.keys() == {row["cell"] for row in rows}
    assert summary["classic_bottleneck_low"]["episodes"] == 1
    assert sum(item.get("interaction_episodes", item["episodes"]) for item in summary.values()) == 2
    assert sum(item["interaction_encounters"] for item in summary.values()) == 1


def test_stuck_detector_flags_a_still_walker_and_ignores_start_delay() -> None:
    """A walker that waits at its start and then stops short of its goal is stuck once."""
    checks = _load_script("run_issue_10673_matrix_checks")
    track = [(0.0, 0.0)] * 30 + [(0.1 * i, 0.0) for i in range(1, 21)] + [(2.0, 0.0)] * 80
    stuck = checks.stuck_intervals(
        track, [5.0] * len(track), target=(10.0, 0.0), wait_points=[], dt=0.1
    )
    assert len(stuck) == 1
    assert stuck[0]["x"] == pytest.approx(2.0, abs=0.15)
    blocked = checks.stuck_intervals(
        track, [1.0] * len(track), target=(10.0, 0.0), wait_points=[], dt=0.1
    )
    assert blocked == []


def test_discovery_lists_an_opted_in_matrix_without_running_the_check(tmp_path: Path) -> None:
    """Listing manifests stays import-light; runtime loads still refuse the bad pose."""
    from robot_sf.training.scenario_loader import load_scenarios_for_discovery

    matrix = _write_matrix(tmp_path, [{"id": "b", "start": [8.3, 5.2]}])
    listed = load_scenarios_for_discovery(matrix)
    assert listed is not None
    assert [scenario["name"] for scenario in listed] == ["fixture_cell"]
    with pytest.raises(AuthoredPoseError):
        load_scenarios(matrix)


def test_load_scenario_by_id_refuses_overlapping_authored_poses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An ID found inside a manifest runs the same pose check as a file load."""
    scenarios_dir = tmp_path / "configs" / "scenarios"
    scenarios_dir.mkdir(parents=True)
    _write_matrix(scenarios_dir, [{"id": "b", "start": [8.3, 5.2]}])
    monkeypatch.setattr(api, "_find_repo_root", lambda: tmp_path)

    with pytest.raises(AuthoredPoseError, match="fixture_cell.*start_overlaps_body"):
        api.load_scenario("fixture_cell")


@pytest.mark.parametrize("load_by_id", [False, True], ids=["path", "id"])
def test_runtime_load_refuses_leg_at_configured_pedestrian_radius(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, load_by_id: bool
) -> None:
    """A 0.33 m leg clearance is insufficient for a configured 0.40 m radius."""
    scenarios_dir = tmp_path / "configs" / "scenarios"
    scenarios_dir.mkdir(parents=True)
    matrix = _write_matrix(scenarios_dir, [{"id": "a", "start": [8.0, 2.67], "goal": [18.5, 2.67]}])
    manifest = yaml.safe_load(matrix.read_text())
    manifest["scenario_overrides"] = {"simulation_config": {"ped_radius": 0.40}}
    matrix.write_text(yaml.safe_dump(manifest))
    monkeypatch.setattr(api, "_find_repo_root", lambda: tmp_path)

    with pytest.raises(AuthoredPoseError) as excinfo:
        api.load_scenario("fixture_cell" if load_by_id else matrix)

    (refusal,) = excinfo.value.refusals
    assert (refusal.scenario, refusal.actor, refusal.rule) == (
        "fixture_cell",
        "a",
        "target_unreachable",
    )
    assert refusal.distance_m == pytest.approx(0.33)
    assert refusal.required_m == pytest.approx(0.40)
