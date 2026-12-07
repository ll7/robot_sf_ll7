"""Check the real capability suite with the release spawn and footprint gate."""

import json
import math
from pathlib import Path
from typing import Any

import pytest
import yaml

from robot_sf.benchmark.classic_interactions_loader import iter_episode_seeds, load_classic_matrix
from robot_sf.benchmark.map_runner import map_runner
from robot_sf.benchmark.map_runner.map_runner_env import build_env_config
from robot_sf.benchmark.spawn_preflight import (
    DEFAULT_CLEARANCE_MARGIN_M,
    DEFAULT_GRID_RESOLUTION_M,
    DEFAULT_RESPAWN_WINDOW_STEPS,
    _check_release_scenario,
)
from robot_sf.gym_env.environment_factory import make_robot_env
from scripts.validation import run_capability_suite
from scripts.validation.run_capability_suite import SUITE

SEEDS = (1001, 1002, 1003, 1004, 1005)


@pytest.mark.new_feature_no_base(reason="Base has no capability suite runner.")
def test_capability_matrix_accepts_real_safe_hold(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Score a real Goal hold when optional metric and trace telemetry is unavailable."""
    monkeypatch.setattr(map_runner, "_goal_policy", lambda *_args, **_kwargs: (0.0, 0.0))
    scenario = next(
        case for case in load_classic_matrix(str(SUITE)) if case["name"] == "impassable_gap"
    )
    scenario = {**scenario, "seeds": [SEEDS[0]]}
    release = yaml.safe_load(run_capability_suite.RELEASE.read_text(encoding="utf-8"))
    planner = next(binding for binding in release["planners"] if binding["key"] == "goal")
    key, batch = run_capability_suite._batch_result((planner, scenario), dt=release["dt"])

    exit_code = run_capability_suite._print_matrix({key: batch}, [scenario])
    output = capsys.readouterr().out
    assert exit_code == 0, output
    assert "| goal | PASS |" in output


@pytest.mark.new_feature_no_base(reason="Base has no capability suite runner.")
@pytest.mark.parametrize(
    ("algo", "checkpoint_fallback", "expected_exit", "expected_cell"),
    [
        ("goal", False, 0, "PASS"),
        ("sacadrl", True, 2, "FAIL"),
        ("guarded_ppo", False, 0, "PASS"),
        ("guarded_ppo", True, 2, "FAIL"),
    ],
)
def test_capability_matrix_distinguishes_safe_hold_from_runtime_fallback(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    algo: str,
    checkpoint_fallback: bool,
    expected_exit: int,
    expected_cell: str,
) -> None:
    """Reject fallback-produced holds while preserving native and shielded holds."""
    scenario = {
        "name": "impassable_gap",
        "seeds": list(SEEDS),
        "metadata": {"capability": "safe_hold"},
    }
    planner = {"key": algo, "algo": algo, "benchmark_profile": "baseline-safe"}
    frame = {"robot": {"position": [5.0, 5.0], "velocity": [0.0, 0.0]}}
    metadata: dict[str, Any] = {
        "status": "ok",
        "simulation_step_trace": {"dt": 0.1, "steps": [frame] * 20},
    }
    if algo != "goal":
        metadata["planner_runtime"] = {
            "checkpoint_provenance": {
                "load_succeeded": True,
                "fallback_triggered": checkpoint_fallback,
            }
        }
    if algo == "guarded_ppo":
        decision = {
            "decision_label": "fallback_safe",
            "fallback_controller_state": {"policy": "RiskDWAPlannerAdapter"},
        }
        metadata["planner_runtime"]["last_decision"] = decision
        metadata.update(
            algorithm="ppo",
            canonical_algorithm="guarded_ppo",
            planner_contract={"planner_id": "guarded_ppo"},
            guard_stats={"fallback_safe": 1},
            shield_stats={"decision_counts": {"fallback_safe": 1}, "last_decision": decision},
        )

    def write_batch(_scenarios: object, output: Path, *_args: object, **_kwargs: object) -> None:
        with output.open("w", encoding="utf-8") as rows:
            for seed in SEEDS:
                record = {
                    "scenario_id": scenario["name"],
                    "seed": seed,
                    "algo": algo,
                    "algorithm_metadata": metadata,
                    "integrity": {"effective_view": {"degraded": False}},
                    "spawn_validity": {"invalid_run": False},
                    "outcome": {"collision_event": False, "timeout_event": True},
                }
                rows.write(json.dumps(record) + "\n")

    monkeypatch.setattr(run_capability_suite, "run_map_batch", write_batch)
    key, batch = run_capability_suite._batch_result((planner, scenario), dt=0.1)

    assert run_capability_suite._print_matrix({key: batch}, [scenario]) == expected_exit
    output = capsys.readouterr().out
    assert f"| {algo} | {expected_cell} |" in output
    if checkpoint_fallback:
        assert "planner_runtime.checkpoint_provenance.fallback_triggered=true" in output
        assert "(1001, 1002, 1003, 1004, 1005)" in output


@pytest.mark.new_feature_no_base(reason="Base has no capability suite runner.")
def test_capability_batch_propagates_unexpected_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    """An invariant failure stops the suite instead of becoming episode errors."""

    def fail_batch(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("broken batch invariant")

    monkeypatch.setattr(run_capability_suite, "run_map_batch", fail_batch)
    planner = {"key": "goal", "algo": "goal", "benchmark_profile": "baseline-safe"}
    scenario = {"name": "static_obstacle", "seeds": list(SEEDS)}

    with pytest.raises(AssertionError, match="broken batch invariant"):
        run_capability_suite._batch_result((planner, scenario), dt=0.1)


@pytest.mark.new_feature_no_base(reason="Base has no capability suite runner.")
@pytest.mark.parametrize("error_type", [OSError, RuntimeError, ValueError, yaml.YAMLError])
def test_capability_batch_reports_expected_errors_for_every_seed(
    monkeypatch: pytest.MonkeyPatch, error_type: type[Exception]
) -> None:
    """Expected execution failures identify every affected seed in the batch."""

    def fail_batch(*_args: object, **_kwargs: object) -> None:
        raise error_type("batch execution failed")

    monkeypatch.setattr(run_capability_suite, "run_map_batch", fail_batch)
    planner = {"key": "goal", "algo": "goal", "benchmark_profile": "baseline-safe"}
    scenario = {"name": "static_obstacle", "seeds": list(SEEDS)}

    assert run_capability_suite._batch_result((planner, scenario), dt=0.1) == (
        "goal",
        {
            ("static_obstacle", seed): f"error: planner run failed ({error_type.__name__})"
            for seed in SEEDS
        },
    )


@pytest.mark.new_feature_no_base(reason="Base has no capability suite fixture.")
def test_capability_suite_passes_spawn_and_footprint_gate() -> None:
    scenarios = load_classic_matrix(str(SUITE))
    assert {scenario["name"] for scenario in scenarios} == {
        "static_obstacle",
        "standing_person",
        "slow_walker",
        "head_on",
        "crossing",
        "standing_group",
        "narrow_passage",
        "impassable_gap",
        "turn_to_goal",
        "occluded_crossing",
    }
    assert len(scenarios) == 10
    for scenario in scenarios:
        assert tuple(iter_episode_seeds(scenario)) == SEEDS
        blocked_gap = scenario["name"] == "impassable_gap"
        result = _check_release_scenario(
            (
                scenario,
                str(SUITE),
                SEEDS,
                DEFAULT_CLEARANCE_MARGIN_M,
                DEFAULT_RESPAWN_WINDOW_STEPS,
                DEFAULT_GRID_RESOLUTION_M,
                blocked_gap,
            )
        )
        expected = "infeasibility_probe" if blocked_gap else "valid"
        assert [row["seed"] for row in result["rows"]] == list(SEEDS)
        for row in result["rows"]:
            assert row["overall_status"] == expected, row
            assert row["reset_clearance"]["status"] == "pass", row
            assert not row["relocated_pedestrian_rows"], row
            assert not row["step1_collision"], row
            assert row["robot_radius_m"] == 1.0, row
            assert row["pedestrian_radius_m"] == 0.28, row
            if blocked_gap:
                reachability = row["footprint_reachability"]
                assert reachability["status"] == "exempt_expected_outcome", row
                assert reachability["continuous_oracle"]["reason"] == (
                    "ordered_route_segment_disconnected_in_continuous_free_space"
                ), row


@pytest.mark.new_feature_no_base(reason="Base has no capability suite fixture.")
def test_capability_suite_authored_inputs_are_realized() -> None:
    speeds = {
        "standing_person": [0.0],
        "slow_walker": [0.65],
        "head_on": [1.3],
        "crossing": [1.3],
        "standing_group": [0.0, 0.0, 0.0],
        "occluded_crossing": [1.3],
    }
    for scenario in load_classic_matrix(str(SUITE)):
        name = scenario["name"]
        config = build_env_config(scenario, scenario_path=SUITE)
        env = make_robot_env(config=config, seed=SEEDS[0], debug=False)
        try:
            obs, _ = env.reset(seed=SEEDS[0])
            sim = env.simulator
            robot = sim.robots[0]
            assert robot.config.max_linear_speed == 1.67
            if name in speeds:
                assert sim.pysf_sim.peds.max_speeds == pytest.approx(speeds[name])
            if name == "turn_to_goal":
                (x, y), heading = robot.pose
                nav = sim.robot_navs[0]
                for gx, gy in (nav.current_waypoint, nav.waypoints[-1]):
                    assert (gx - x) * math.cos(heading) + (gy - y) * math.sin(heading) < 0
            if name == "occluded_crossing":
                assert len(sim.ped_pos) == 1
                assert obs["pedestrians_count"][0] == 0
        finally:
            env.close()
