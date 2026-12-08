"""Tests for the issue #5596 blind-corner zero-success diagnostic.

These tests exercise the new diagnostic capability introduced for issue #5596:
  * the route-follow intervention lane (registered ``route_follow`` policy) that drives
    the certified A* route instead of beelining at the goal,
  * the ``build_issue_5596_blind_corner_diagnostic`` report that isolates the failure
    mechanism across the three competing explanations from the issue,
  * the straight-line vs certified-route clearance comparison.

They do NOT duplicate the issue #5574 feasibility-oracle tests: #5574 has no
route-follow intervention and no mechanism classification. Unit tests inject
deterministic certifier/runner stubs; one real end-to-end test runs the diagnostic on
the committed ``francis2023_blind_corner`` scenario (marked slow; diagnostic-only).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from robot_sf.nav.navigation import RouteNavigator
from robot_sf.robot.differential_drive import DifferentialDriveRobot, DifferentialDriveSettings
from robot_sf.robot.holonomic_drive import HolonomicDriveRobot, HolonomicDriveSettings
from robot_sf.scenario_certification import feasibility_oracle
from robot_sf.scenario_certification.feasibility_oracle import (
    ISSUE_5596_BLIND_CORNER_SCENARIO_ID,
    ISSUE_5596_DIAGNOSTIC_SCHEMA,
    ROUTE_FOLLOW_ALGO,
    _scenario_id,
    build_issue_5596_blind_corner_diagnostic,
    planned_path_clearance_verdict,
)
from robot_sf.scenario_certification.v1 import (
    CERT_SCHEMA_VERSION,
    VALID,
    RouteCertificate,
    ScenarioCertificate,
)
from robot_sf.training.scenario_loader import load_scenarios

_REPO_ROOT = Path(__file__).resolve().parents[2]


def _route_certificate(
    *,
    classification: str = VALID,
    eligibility: str = "eligible",
    minimum_static_clearance_m: float | None = 1.0,
    shortest_path_length_m: float | None = 20.0,
    inflated_path: bool = True,
) -> RouteCertificate:
    """Build a route certificate with controlled geometric checks."""
    checks: dict[str, Any] = {"robot_radius_m": 1.0}
    if minimum_static_clearance_m is not None:
        checks["minimum_static_clearance_m"] = minimum_static_clearance_m
    if shortest_path_length_m is not None:
        checks["shortest_path_length_m"] = shortest_path_length_m
    checks["inflated_collision_free_path"] = inflated_path
    return RouteCertificate(
        route_id="route_0",
        spawn_id=0,
        goal_id=0,
        classification=classification,
        benchmark_eligibility=eligibility,
        reasons=[],
        checks=checks,
    )


def _certificate(
    classification: str = VALID,
    *,
    eligibility: str = "eligible",
    minimum_static_clearance_m: float | None = 1.0,
    shortest_path_length_m: float | None = 20.0,
    inflated_path: bool = True,
) -> ScenarioCertificate:
    """Build a scenario certificate wrapping one controlled route certificate."""
    return ScenarioCertificate(
        schema_version=CERT_SCHEMA_VERSION,
        scenario_id="francis2023_blind_corner",
        source="fixture",
        classification=classification,
        benchmark_eligibility=eligibility,
        reasons=[],
        checks={"route_count": 1},
        route_certificates=[
            _route_certificate(
                classification=classification,
                eligibility=eligibility,
                minimum_static_clearance_m=minimum_static_clearance_m,
                shortest_path_length_m=shortest_path_length_m,
                inflated_path=inflated_path,
            )
        ],
    )


def _scenario(
    *,
    name: str = "francis2023_blind_corner",
    archetype: str = "blind_corner",
    max_episode_steps: int = 400,
    robot_config: dict[str, Any] | None = None,
    seed: int = 219,
) -> dict[str, Any]:
    """Build a minimal blind-corner scenario fixture."""
    return {
        "name": name,
        "simulation_config": {"max_episode_steps": max_episode_steps, "ped_density": 0.0},
        "robot_config": dict(robot_config or {}),
        "metadata": {"archetype": archetype},
        "seeds": [seed],
    }


def _manifest(tmp_path: Path, scenario: dict[str, Any]) -> Path:
    """Write a single-cell manifest and return its path."""
    path = tmp_path / "blind_corner.yaml"
    path.write_text(
        "scenarios:\n  - name: " + scenario["name"] + "\n"
        "    simulation_config:\n"
        "      max_episode_steps: " + str(scenario["simulation_config"]["max_episode_steps"]) + "\n"
        "    robot_config: {}\n"
        "    metadata:\n"
        "      archetype: blind_corner\n"
        "    seeds: [219]\n",
        encoding="utf-8",
    )
    return path


def test_route_follow_action_matches_default_differential_drive_contract() -> None:
    """The default route-follow action is acceleration, not Cartesian velocity."""
    robot = DifferentialDriveRobot(DifferentialDriveSettings())
    action = feasibility_oracle._route_follow_action(
        robot,
        np.asarray((0.0, 0.0)),
        np.asarray((1.0, 0.0)),
        0.1,
    )

    assert action is not None
    assert action.shape == (2,)
    assert float(action[0]) == pytest.approx(robot.config.max_linear_accel)
    assert float(action[1]) == pytest.approx(0.0)
    assert np.all(action <= robot.action_space.high)
    assert np.all(action >= robot.action_space.low)


def test_stateful_rollout_advances_each_waypoint_once() -> None:
    """The simulator's navigator update must not be duplicated by the rollout loop."""

    class _FakeSimulator:
        def __init__(self) -> None:
            self.config = SimpleNamespace(time_per_step_in_secs=1.0)
            self.robots = [HolonomicDriveRobot(HolonomicDriveSettings(max_speed=1.0))]
            self.robot_pos = np.zeros((1, 2), dtype=float)

    class _FakeEnv:
        def __init__(self) -> None:
            self.simulator = _FakeSimulator()

        def step(self, action: np.ndarray):
            robot = self.simulator.robots[0]
            robot.apply_action(tuple(float(value) for value in action), 1.0)
            self.simulator.robot_pos[0] = robot.pos
            nav.update_position(robot.pos)
            return None, 0.0, nav.reached_destination, False, {}

    nav = RouteNavigator(
        waypoints=[(0.0, 0.0), (1.0, 0.0), (2.0, 0.0)],
        proximity_threshold=0.05,
    )
    env = _FakeEnv()
    result = feasibility_oracle._run_stateful_route_follow_rollout(env, nav, 10)

    assert result["status"] == "passed"
    assert result["steps_used"] == 3
    assert result["final_pos"] == pytest.approx([2.0, 0.0])


def test_route_follow_report_rejects_reset_per_waypoint_as_continuous(tmp_path: Path) -> None:
    """A reset-per-waypoint runner must NOT be reported as a continuous intervention.

    The fail-closed contract (issue #5636) requires that a runner which restarts the
    episode at every waypoint cannot be surfaced as ``stateful`` continuous route-follow
    evidence. The diagnostic report must therefore reject (mark non-stateful) any
    route-follow result that does not preserve pose/horizon across the certified route.
    """

    def reset_per_waypoint_runner(_s, _seed, _horizon, _algo):
        # Mimics the pre-#5636 bug: resets the episode at every waypoint and beelines at
        # the goal, producing a falsely green result because each sub-episode starts at
        # the original spawn.
        return {
            "algo": ROUTE_FOLLOW_ALGO,
            "route_complete": True,
            "steps": 5,
            "status": "passed",
            "stateful": False,
        }

    manifest = _manifest(tmp_path, _scenario())
    report = build_issue_5596_blind_corner_diagnostic(
        manifest,
        envelope_radii_m=(1.0, 0.5),
        episode_runner=reset_per_waypoint_runner,
        certifier=lambda _s, _p: _certificate(VALID),
    )
    results = report["route_follow_intervention_verdict"]["results"]
    for result in results:
        # The diagnostic must not present a non-stateful (reset-per-waypoint) runner as
        # continuous route-follow evidence: it is blocked, never passed.
        assert result["stateful"] is not True
        assert result["status"] != "passed"


def test_issue_5596_report_scopes_to_issue_5596_and_blind_corner(tmp_path: Path) -> None:
    """The diagnostic report is scoped to issue #5596 and the blind-corner cell."""
    manifest = _manifest(tmp_path, _scenario())

    def runner(_s, _seed, _horizon, _algo):
        return {
            "steps": 100,
            "outcome": {"route_complete": False},
            "termination_reason": "collision",
        }

    report = build_issue_5596_blind_corner_diagnostic(
        manifest,
        envelope_radii_m=(1.0, 0.5),
        episode_runner=runner,
        certifier=lambda _s, _p: _certificate(VALID),
    )

    assert report["schema_version"] == ISSUE_5596_DIAGNOSTIC_SCHEMA
    assert report["issue"] == "5596"
    assert report["scenario_id"] == ISSUE_5596_BLIND_CORNER_SCENARIO_ID
    assert report["claim_boundary"] == "diagnostic_only_not_benchmark_evidence"
    assert report["oracle_verdict"]["issue"] == "5596"
    assert report["route_follow_intervention_verdict"]["issue"] == "5596"


def test_issue_5596_clearance_establishment_is_independent_of_clipping(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fully validated clear paths establish clearance without claiming clipping."""
    manifest = _manifest(tmp_path, _scenario())
    monkeypatch.setattr(
        feasibility_oracle,
        "planned_path_clearance_verdict",
        lambda *_a, **_k: {
            "planned_path_clearance_m": 0.25,
            "planned_path_vertex_clearance_m": 0.25,
            "planned_path_vertex_clipped_count": 0,
            "planned_path_length_m": 10.0,
            "planned_path_vertex_count": 2,
            "planned_path_validated": True,
            "planned_path_clips_corner": False,
            "status": "clear",
            "claim_boundary": "diagnostic_only_not_benchmark_evidence",
        },
    )

    report = build_issue_5596_blind_corner_diagnostic(
        manifest,
        envelope_radii_m=(1.0, 0.5),
        episode_runner=lambda *_a: {
            "route_complete": False,
            "status": "failed",
            "stateful": True,
        },
        certifier=lambda _s, _p: _certificate(VALID),
    )

    assert report["mechanism"]["planner_path_clearance_established"] is True
    assert report["mechanism"]["planned_path_clips_corner"] is False


def test_issue_5596_report_rejects_missing_blind_corner_cell(tmp_path: Path) -> None:
    """A manifest without the blind-corner cell fails closed."""
    manifest = tmp_path / "no_blind_corner.yaml"
    manifest.write_text("scenarios:\n  - name: other\n    seeds: [219]\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing from manifest"):
        build_issue_5596_blind_corner_diagnostic(manifest, envelope_radii_m=(1.0, 0.5))


def test_issue_5596_report_rejects_missing_manifest(tmp_path: Path) -> None:
    """A missing manifest fails closed before diagnostic selection."""
    with pytest.raises(FileNotFoundError, match="Scenario manifest file not found"):
        build_issue_5596_blind_corner_diagnostic(
            tmp_path / "missing.yaml", envelope_radii_m=(1.0, 0.5)
        )


def test_issue_5596_report_requires_reduced_radius_after_nominal(tmp_path: Path) -> None:
    """The sensitivity axis must place the nominal radius first and include a reduced probe."""
    manifest = _manifest(tmp_path, _scenario())
    with pytest.raises(ValueError, match="nominal radius first"):
        build_issue_5596_blind_corner_diagnostic(
            manifest, envelope_radii_m=(0.5, 1.0), episode_runner=lambda *_a: {}
        )


def test_issue_5596_mechanism_blocks_when_route_intervention_is_unavailable(
    tmp_path: Path,
) -> None:
    """An unavailable (blocked) route-follow lane cannot support a route-geometry conclusion."""
    manifest = _manifest(tmp_path, _scenario())

    def runner(_s, _seed, _horizon, _algo):
        return {
            "algo": ROUTE_FOLLOW_ALGO,
            "route_complete": None,
            "steps": None,
            "status": "blocked",
            "stateful": None,
        }

    report = build_issue_5596_blind_corner_diagnostic(
        manifest,
        envelope_radii_m=(1.0, 0.5),
        episode_runner=runner,
        certifier=lambda _s, _p: _certificate(VALID),
    )
    mechanism = report["mechanism"]
    assert mechanism["explanation_1_scripted_controller_incomplete"] is False
    assert mechanism["explanation_2_route_geometry_or_config_cause"] is False
    assert mechanism["oracle_nominal_feasible"] is False
    assert mechanism["route_follow_intervention_feasible"] is None
    assert mechanism["supported_explanation"] == "route_follow_intervention_blocked"


def test_issue_5596_mechanism_does_not_promote_unavailable_intervention(
    tmp_path: Path,
) -> None:
    """The diagnostic remains unresolved when the intervention lane is blocked."""
    manifest = _manifest(tmp_path, _scenario())

    def runner(_scenario, _seed, _horizon, _algo):
        return {
            "algo": ROUTE_FOLLOW_ALGO,
            "route_complete": None,
            "steps": None,
            "status": "blocked",
            "stateful": None,
        }

    report = build_issue_5596_blind_corner_diagnostic(
        manifest,
        envelope_radii_m=(1.0, 0.5),
        episode_runner=runner,
        certifier=lambda _s, _p: _certificate(VALID),
    )
    mechanism = report["mechanism"]
    assert mechanism["explanation_1_scripted_controller_incomplete"] is False
    assert mechanism["supported_explanation"] == "route_follow_intervention_blocked"


@pytest.mark.slow
def test_issue_5596_diagnostic_end_to_end_on_committed_blind_corner() -> None:
    """The diagnostic produces a coherent, reproducible verdict on the committed cell.

    Integration test: it loads ``francis2023.yaml``, runs the real certifier, the real
    ``goal`` oracle rollout, and the real route-follow intervention, and checks the report
    is internally consistent and diagnostic-scoped. Marked slow because it builds the
    simulator. It does NOT make any benchmark claim.
    """
    pytest.importorskip("robot_sf.benchmark.map_runner.map_runner")
    manifest = _REPO_ROOT / "configs/scenarios/francis2023.yaml"

    report = build_issue_5596_blind_corner_diagnostic(manifest, envelope_radii_m=(1.0, 0.5))

    assert report["schema_version"] == ISSUE_5596_DIAGNOSTIC_SCHEMA
    assert report["scenario_id"] == ISSUE_5596_BLIND_CORNER_SCENARIO_ID
    # The detour establishes geometry. The rollout has its own evidence gate.
    oracle = report["oracle_verdict"]
    nominal = oracle["nominal_verdict"]
    assert nominal["geometric"]["route_geometrically_feasible"] is True
    if nominal["feasible"] is None:
        completion = nominal["completion"]
        assert nominal["status"] == "blocked"
        assert completion["blocker"] == "rollout_fallback_or_degraded"
        assert completion["observed_route_completion_feasible"] in (True, False)
        assert completion["fallback_marker"] == (
            "metrics.distributional_disruption.missing_data.slow_speed_tier.status=unavailable"
        )
    else:
        assert nominal["feasible"] in (True, False)
    assert oracle["reduced_verdicts"]
    # Clearance comparison is present for each radius.
    assert len(report["straight_line_vs_route_clearance"]) == 2
    for entry in report["straight_line_vs_route_clearance"]:
        assert entry["envelope_radius_m"] in (1.0, 0.5)
    # Corrected planner-path clearance check is present for each radius (issue #5596 finding #3).
    assert len(report["planned_path_clearance_verdict"]) == 2
    for entry in report["planned_path_clearance_verdict"]:
        assert entry["envelope_radius_m"] in (1.0, 0.5)
        assert entry["claim_boundary"] == "diagnostic_only_not_benchmark_evidence"
    # Mechanism is bounded and diagnostic.
    assert "supported_explanation" in report["mechanism"]
    assert report["mechanism"]["claim_boundary"] == "diagnostic_only_not_benchmark_evidence"


@pytest.mark.slow
def test_issue_5596_diagnostic_is_deterministic_across_repeated_runs() -> None:
    """Issue #5596 DoD: rerun the canonical diagnostic twice and compare normalized output.

    The diagnostic must be reproducible: building the report twice on the committed
    blind-corner cell (real certifier, oracle rollout, stateful route-follow, and the
    corrected planner-path clearance check) yields byte-identical normalized verdicts.
    ``source_commit`` legitimately varies per run and is excluded from the comparison.
    It does NOT make any benchmark claim.
    """
    pytest.importorskip("robot_sf.benchmark.map_runner.map_runner")
    manifest = _REPO_ROOT / "configs/scenarios/francis2023.yaml"

    def normalized_sha(report: dict[str, Any]) -> str:
        comparable = {k: v for k, v in report.items() if k != "source_commit"}
        serialized = json.dumps(comparable, sort_keys=True, indent=2)
        return hashlib.sha256(serialized.encode("utf-8")).hexdigest()

    first = build_issue_5596_blind_corner_diagnostic(manifest, envelope_radii_m=(1.0, 0.5))
    second = build_issue_5596_blind_corner_diagnostic(manifest, envelope_radii_m=(1.0, 0.5))

    # The non-source_commit verdict payload must be reproducible.
    assert normalized_sha(first) == normalized_sha(second)
    # Every verdict block is present in both runs (sanity on structure).
    for key in (
        "oracle_verdict",
        "route_follow_intervention_verdict",
        "straight_line_vs_route_clearance",
        "planned_path_clearance_verdict",
        "mechanism",
    ):
        assert key in first and key in second
    # Provenance fields are consistent and diagnostic-scoped.
    assert first["claim_boundary"] == "diagnostic_only_not_benchmark_evidence"
    assert first["scenario_id"] == ISSUE_5596_BLIND_CORNER_SCENARIO_ID


def test_measure_planned_path_clearance_flags_clipped_vertices() -> None:
    """The clearance measurer flags clipped vertices and reports negative min clearance.

    Pure unit check of the corrected-path core (finding #3): a vertex inside the
    inflated obstacle yields negative clearance and is counted as clipped, while a
    far-away vertex keeps positive clearance.
    """
    from shapely.geometry import Polygon

    from robot_sf.scenario_certification.feasibility_oracle import (
        _measure_planned_path_clearance,
    )

    obstacle = Polygon([(0.0, 0.0), (2.0, 0.0), (2.0, 2.0), (0.0, 2.0)])
    path = [
        (1.0, 1.0),  # inside the 1.0 m obstacle (clearance -1.0, clipped)
        (10.0, 10.0),  # far away (clearance ~8.0)
    ]
    clipped, min_vertex_clearance, min_path_clearance = _measure_planned_path_clearance(
        path, obstacle, robot_radius=1.0
    )
    assert clipped == 1
    assert min_vertex_clearance is not None
    assert min_vertex_clearance < 0.0
    assert min_path_clearance is not None
    assert min_path_clearance < 0.0

    # A path entirely clear of the obstacle reports no clipped vertices and positive min.
    clear_path = [(5.0, 5.0), (10.0, 10.0)]
    clipped2, min_vertex2, min_path2 = _measure_planned_path_clearance(
        clear_path, obstacle, robot_radius=1.0
    )
    assert clipped2 == 0
    assert min_vertex2 is not None
    assert min_vertex2 > 0.0
    assert min_path2 is not None
    assert min_path2 > 0.0


def test_measure_planned_path_clearance_detects_segment_corner_cut() -> None:
    """A segment crossing an obstacle must fail even when both vertices are clear."""
    from shapely.geometry import Polygon

    from robot_sf.scenario_certification.feasibility_oracle import (
        _measure_planned_path_clearance,
    )

    obstacle = Polygon([(0.0, 0.0), (2.0, 0.0), (2.0, 2.0), (0.0, 2.0)])
    path = [(-1.0, 1.0), (3.0, 1.0)]

    clipped, min_vertex_clearance, min_path_clearance = _measure_planned_path_clearance(
        path, obstacle, robot_radius=0.25
    )

    assert clipped == 0
    assert min_vertex_clearance is not None and min_vertex_clearance > 0.0
    assert min_path_clearance is not None and min_path_clearance < 0.0


@pytest.mark.parametrize("invalid_radius", [float("nan"), float("inf"), -0.1])
def test_planned_path_clearance_verdict_rejects_invalid_radius(invalid_radius: float) -> None:
    """Invalid radii must block before planning and remain strict-JSON serializable."""
    verdict = planned_path_clearance_verdict(
        {}, scenario_path=Path("unused.yaml"), robot_radius=invalid_radius
    )

    assert verdict["status"] == "blocked"
    assert verdict["planned_path_validated"] is False
    assert "invalid robot_radius" in verdict["blocker"]
    json.dumps(verdict, allow_nan=False)


def test_planned_path_clearance_verdict_uses_scenario_selected_route(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Configured spawn/goal identifiers must select the matching robot route."""
    from shapely.geometry import Polygon

    route_1 = SimpleNamespace(spawn_id=1, goal_id=2, waypoints=[(0.0, 0.0), (1.0, 0.0)])
    route_2 = SimpleNamespace(spawn_id=3, goal_id=4, waypoints=[(10.0, 10.0), (11.0, 10.0)])
    map_def = SimpleNamespace(
        robot_routes=[route_1, route_2],
        find_route=lambda spawn_id, goal_id: route_2 if (spawn_id, goal_id) == (3, 4) else None,
    )
    config = SimpleNamespace(
        map_id="selected",
        map_pool=SimpleNamespace(map_defs={"selected": map_def}),
    )
    planned_endpoints: dict[str, tuple[float, float]] = {}

    monkeypatch.setattr(
        feasibility_oracle, "build_robot_config_from_scenario", lambda *_a, **_k: config
    )
    monkeypatch.setattr(
        feasibility_oracle,
        "_obstacle_union",
        lambda _map: Polygon([(20.0, 20.0), (21.0, 20.0), (21.0, 21.0), (20.0, 21.0)]),
    )

    def fake_replan(_map, *, start, goal, robot_radius):
        planned_endpoints.update(start=start, goal=goal)
        return [start, goal]

    monkeypatch.setattr(feasibility_oracle, "_replan_astar_path", fake_replan)

    verdict = planned_path_clearance_verdict(
        {"robot_spawn_id": 3, "robot_goal_id": 4},
        scenario_path=Path("unused.yaml"),
        robot_radius=0.5,
    )

    assert verdict["planned_path_validated"] is True
    assert planned_endpoints == {"start": (10.0, 10.0), "goal": (11.0, 10.0)}


def test_planned_path_clearance_verdict_blocks_non_finite_measurement(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Non-finite geometry results must produce a blocked strict-JSON verdict."""
    from shapely.geometry import Polygon

    route = SimpleNamespace(spawn_id=1, goal_id=2, waypoints=[(0.0, 0.0), (1.0, 0.0)])
    map_def = SimpleNamespace(robot_routes=[route], find_route=lambda *_a: route)
    config = SimpleNamespace(
        map_id="selected",
        map_pool=SimpleNamespace(map_defs={"selected": map_def}),
    )
    monkeypatch.setattr(
        feasibility_oracle, "build_robot_config_from_scenario", lambda *_a, **_k: config
    )
    monkeypatch.setattr(
        feasibility_oracle,
        "_obstacle_union",
        lambda _map: Polygon([(20.0, 20.0), (21.0, 20.0), (21.0, 21.0), (20.0, 21.0)]),
    )
    monkeypatch.setattr(
        feasibility_oracle,
        "_replan_astar_path",
        lambda *_a, **_k: [(0.0, 0.0), (1.0, 0.0)],
    )
    monkeypatch.setattr(
        feasibility_oracle,
        "_measure_planned_path_clearance",
        lambda *_a, **_k: (0, None, None),
    )

    verdict = planned_path_clearance_verdict(
        {"robot_spawn_id": 1, "robot_goal_id": 2},
        scenario_path=Path("unused.yaml"),
        robot_radius=0.5,
    )

    assert verdict["status"] == "blocked"
    assert verdict["planned_path_validated"] is False
    assert verdict["blocker"] == "clearance_measurement_is_non_finite"
    json.dumps(verdict, allow_nan=False)


def test_planned_path_clearance_verdict_reports_negative_clearance_on_clipped_path() -> None:
    """The committed blind-corner cell's A* planned path clips the inner corner.

    This is the corrected-path check (finding #3): the A* planned path clips the inner
    corner at the nominal envelope even though the authored route line keeps nominal
    clearance, exposing the inconsistency between ``inflated_collision_free_path=True``
    and the path geometry the oracle consumes.
    """
    manifest = _REPO_ROOT / "configs/scenarios/francis2023.yaml"
    if not manifest.exists():
        pytest.skip("committed francis2023.yaml manifest not available")
    pytest.importorskip("robot_sf.benchmark.map_runner.map_runner")

    # Load the real blind-corner scenario cell so the planner uses its own map/route.
    scenarios = load_scenarios(manifest)
    cell = next(s for s in scenarios if _scenario_id(s) == ISSUE_5596_BLIND_CORNER_SCENARIO_ID)

    verdict = planned_path_clearance_verdict(cell, scenario_path=manifest, robot_radius=1.0)
    assert verdict["planned_path_validated"] is True
    assert verdict["planned_path_clips_corner"] is True
    assert verdict["status"] == "clipped"
    assert verdict["planned_path_vertex_clipped_count"] is not None
    assert verdict["planned_path_vertex_clipped_count"] >= 1
    # Negative clearance means a vertex sits inside the inflated obstacle.
    assert verdict["planned_path_clearance_m"] is not None
    assert verdict["planned_path_clearance_m"] < 0.0
