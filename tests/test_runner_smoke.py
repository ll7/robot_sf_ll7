"""Smoke test for benchmark runner.

Runs a single tiny episode and validates JSON record against schema.
"""

from __future__ import annotations

import json
import shlex
import sys
from typing import TYPE_CHECKING

import numpy as np
import pytest

from robot_sf.benchmark import runner as runner_mod
from robot_sf.benchmark.analysis_trace import trace_coverage
from robot_sf.benchmark.runner import run_batch, run_episode, validate_and_write
from robot_sf.benchmark.schema_validator import load_schema, validate_episode

if TYPE_CHECKING:
    from pathlib import Path

SCHEMA_PATH = "robot_sf/benchmark/schemas/episode.schema.v1.json"


class _ObservationCapture:
    """Minimal Observation stand-in used to inspect runner payload radii."""

    def __init__(self, **payload):
        self.payload = payload


def test_runner_observation_and_episode_data_share_resolved_radii():
    """Synthetic runner helpers should use the same radii for planners and metrics."""
    scenario = {
        "robot_config": {"radius": 0.42},
        "simulation_config": {"ped_radius": 0.24},
    }
    robot_radius = runner_mod._scenario_robot_radius_m(scenario)
    ped_radius = runner_mod._scenario_ped_radius_m(scenario)
    obs = runner_mod._build_observation(
        _ObservationCapture,
        np.zeros(2),
        np.zeros(2),
        np.ones(2),
        np.array([[1.0, 0.0], [2.0, 0.0]], dtype=float),
        0.1,
        robot_radius=robot_radius,
        ped_radius=ped_radius,
    )
    ep = runner_mod._build_episode_data(
        [np.zeros(2)],
        [np.zeros(2)],
        [np.zeros(2)],
        [np.array([[1.0, 0.0], [2.0, 0.0]], dtype=float)],
        [np.zeros((2, 2), dtype=float)],
        obstacles=None,
        goal=np.ones(2),
        dt=0.1,
        reached_goal_step=None,
        robot_radius=robot_radius,
        ped_radius=ped_radius,
    )

    assert obs.payload["robot"]["radius"] == 0.42
    assert [agent["radius"] for agent in obs.payload["agents"]] == [0.24, 0.24]
    assert ep.robot_radius == 0.42
    assert ep.ped_radius == 0.24


@pytest.mark.parametrize("record_timing", [False, True])
def test_runner_single_episode_tmp(tmp_path: Path, record_timing: bool):
    """Run one benchmark episode and validate schema-compliant JSONL persistence.

    Args:
        tmp_path: Temporary directory for writing the smoke output JSONL.
        record_timing: Whether to record the planner decision summary and step durations.
    """
    scenario = {
        "id": "smoke-uni-low-open",
        "density": "low",
        "flow": "uni",
        "obstacle": "open",
        "groups": 0.0,
        "speed_var": "low",
        "goal_topology": "point",
        "robot_context": "embedded",
        "repeats": 1,
    }
    if record_timing:
        scenario["telemetry"] = {"planner_decision_timing": "all"}
    record = run_episode(scenario, seed=1013, horizon=15, dt=0.1, record_forces=False)
    # Basic field presence
    assert record["scenario_id"] == scenario["id"]
    assert record["dt_s"] == 0.1
    assert "metrics" in record
    assert "metric_parameters" in record
    assert "threshold_signature" in record["metric_parameters"]
    # Validate schema
    schema = load_schema(SCHEMA_PATH)
    validate_episode(record, schema)
    # Write and re-read
    out_file = tmp_path / "episode.jsonl"
    validate_and_write(record, SCHEMA_PATH, out_file)
    with out_file.open("r", encoding="utf-8") as f:
        line = f.readline().strip()
    reloaded = json.loads(line)
    assert reloaded["episode_id"] == record["episode_id"]
    if record_timing:
        timing = reloaded["planner_decision_timing"]
        assert timing["count"] == record["steps"] == 15
        assert 0.0 <= timing["median_ms"] <= timing["p95_ms"] <= timing["max_ms"]
        durations = reloaded["planner_decision_step_durations_ns"]
        assert len(durations) == timing["count"]
        assert all(type(duration) is int and duration >= 0 for duration in durations)
        assert max(durations) / 1e6 == pytest.approx(timing["max_ms"])
    else:
        assert "planner_decision_timing" not in reloaded
        assert "planner_decision_step_durations_ns" not in reloaded


def test_runner_surfaces_child_planner_fallback_diagnostics(monkeypatch):
    """Forked baseline diagnostics must preserve FastPysfWrapper fallback state."""

    class FallbackWrapper:
        """Small wrapper double that models one observed force-kernel fallback."""

        def __init__(self, _sim):
            pass

        def get_forces_at(self, *_args, **_kwargs):
            return np.zeros(2, dtype=float)

        def diagnostics(self):
            return {
                "planner_type": "FastPysfWrapper",
                "fallback": True,
                "fallback_count": 1,
                "fallback_reason": "social_force_inverse_square",
                "fallback_reasons": {"social_force_inverse_square": 1},
            }

    monkeypatch.setattr(
        "robot_sf.baselines.social_force.FastPysfWrapper",
        FallbackWrapper,
    )
    scenario = {
        "id": "smoke-social-force-fallback",
        "density": "low",
        "flow": "uni",
        "obstacle": "open",
        "groups": 0.0,
        "speed_var": "low",
        "goal_topology": "point",
        "robot_context": "embedded",
    }

    record = run_episode(
        scenario, seed=1013, horizon=1, dt=0.1, record_forces=False, algo="social_force"
    )

    assert record["algorithm_metadata"]["status"] == "fallback"
    diagnostics = record["algorithm_metadata"]["planner_diagnostics"]
    assert diagnostics["fallback"] is True
    assert diagnostics["fallback_reason"] == "social_force_inverse_square"


@pytest.mark.parametrize(
    ("batch_telemetry", "scenario_telemetry", "timing_enabled"),
    [
        pytest.param({"analysis_trace": "all"}, None, False, id="batch-trace"),
        pytest.param(
            None,
            {"analysis_trace": "all", "planner_decision_timing": "off"},
            False,
            id="scenario-control",
        ),
        pytest.param(
            {"planner_decision_timing": "all"},
            {"analysis_trace": "all", "planner_decision_timing": "off"},
            False,
            id="scenario-timing-off",
        ),
        pytest.param(
            {"planner_decision_timing": "all"},
            {"analysis_trace": "all"},
            True,
            id="inherits-batch-timing",
        ),
        pytest.param(
            {"analysis_trace": "all"},
            {"planner_decision_timing": "all"},
            True,
            id="scenario-opt-in",
        ),
    ],
)
def test_run_batch_analysis_trace_telemetry_is_provenance_bound(
    tmp_path: Path,
    batch_telemetry: dict[str, str] | None,
    scenario_telemetry: dict[str, str] | None,
    timing_enabled: bool,
) -> None:
    """Keep the synthetic analysis trace and its provenance when selecting timing."""

    scenario = {
        "id": "smoke-telemetry",
        "density": "low",
        "flow": "uni",
        "obstacle": "open",
        "groups": 0.0,
        "speed_var": "low",
        "goal_topology": "point",
        "robot_context": "embedded",
        "repeats": 1,
    }
    if scenario_telemetry is not None:
        scenario["metadata"] = {"telemetry": scenario_telemetry}
    output = tmp_path / "telemetry.jsonl"
    summary = run_batch(
        [scenario],
        out_path=output,
        schema_path=SCHEMA_PATH,
        base_seed=1013,
        horizon=3,
        dt=0.1,
        record_forces=False,
        append=False,
        workers=1,
        resume=False,
        telemetry=batch_telemetry,
    )

    assert summary["written"] == 1
    record = json.loads(output.read_text(encoding="utf-8").splitlines()[0])
    assert (
        "analysis_trace" in record["algorithm_metadata"],
        "planner_decision_timing" in record,
    ) == (True, timing_enabled)
    if timing_enabled:
        assert record["planner_decision_timing"]["count"] == 3
    trace = record["algorithm_metadata"]["analysis_trace"]
    assert trace["steps"][0]["time_s"] == 0.0
    assert record["algorithm_metadata"]["telemetry"]["analysis_trace"] == "all"
    assert record["provenance"]["artifact_sha256"] == trace["artifact_sha256"]
    coverage = trace_coverage(record)
    assert coverage["status"] == "unavailable"
    assert "stable_actor_ids" in coverage["reasons"] or "controls" in coverage["reasons"]
    assert record["algorithm_metadata"]["analysis_trace_unavailable"]["status"] == "unavailable"


def test_run_episode_analysis_trace_reuses_episode_commit_lookup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The opt-in trace reuses the episode commit and canonical trace digest."""

    scenario = {
        "id": "smoke-trace-commit-reuse",
        "density": "low",
        "flow": "uni",
        "obstacle": "open",
        "groups": 0.0,
        "speed_var": "low",
        "goal_topology": "point",
        "robot_context": "embedded",
        "repeats": 1,
    }
    git_calls: list[None] = []
    monkeypatch.setattr(
        runner_mod,
        "_git_hash_fallback",
        lambda: git_calls.append(None) or "a" * 40,
    )

    record = run_episode(
        scenario,
        seed=1013,
        horizon=5,
        dt=0.1,
        record_forces=False,
        telemetry={"analysis_trace": "all", "planner_debug_trace": "none"},
    )
    trace = record["algorithm_metadata"]["analysis_trace"]

    assert git_calls == [None]
    assert trace["git_hash"] == record["git_hash"] == "a" * 40
    assert record["provenance"]["artifact_sha256"] == trace["artifact_sha256"]


def test_runner_goal_alias_executes_like_simple_policy(tmp_path: Path):
    """The ``goal`` alias resolves to the built-in simple goal-seeking policy.

    Historical benchmark bundles (e.g. #5263) label the naive goal planner
    ``goal`` rather than ``simple_policy``. The runner must construct and execute
    it end-to-end instead of raising ``ValueError: Unknown algorithm 'goal'``.

    Args:
        tmp_path: Temporary directory (unused, keeps signature uniform).
    """
    scenario = {
        "id": "smoke-goal-alias",
        "density": "low",
        "flow": "uni",
        "obstacle": "open",
        "groups": 0.0,
        "speed_var": "low",
        "goal_topology": "point",
        "robot_context": "embedded",
        "repeats": 1,
    }
    goal_record = run_episode(
        scenario, seed=7, horizon=15, dt=0.1, record_forces=False, algo="goal"
    )
    schema = load_schema(SCHEMA_PATH)
    validate_episode(goal_record, schema)
    assert "metrics" in goal_record
    assert goal_record["algo"] == "goal"

    simple_record = run_episode(
        {**scenario, "id": "smoke-simple-policy"},
        seed=7,
        horizon=15,
        dt=0.1,
        record_forces=False,
        algo="simple_policy",
    )
    # The alias must drive the same policy: identical outcome and metrics.
    assert goal_record["outcome"] == simple_record["outcome"]
    assert goal_record["metrics"] == simple_record["metrics"]


def _normalize_episode_record(record: dict[str, object]) -> dict[str, object]:
    """Remove runtime-only fields before comparing deterministic episode records."""
    normalized = dict(record)
    normalized.pop("timestamps", None)
    normalized.pop("wall_time_sec", None)
    normalized.pop("timing", None)
    if "provenance" in normalized and isinstance(normalized["provenance"], dict):
        prov = dict(normalized["provenance"])
        prov.pop("run_id", None)
        normalized["provenance"] = prov
    return normalized


def test_run_batch_repeated_runs_produce_stable_metrics(tmp_path: Path) -> None:
    """Repeat a deterministic run and assert stable episode record contents except runtime metadata."""
    scenario = {
        "id": "repro-sample",
        "density": "low",
        "flow": "uni",
        "obstacle": "open",
        "groups": 0.0,
        "speed_var": "low",
        "goal_topology": "point",
        "robot_context": "embedded",
        "repeats": 1,
    }
    out1 = tmp_path / "run1.jsonl"
    out2 = tmp_path / "run2.jsonl"
    run_batch(
        [scenario],
        out_path=out1,
        schema_path=SCHEMA_PATH,
        base_seed=1013,
        horizon=5,
        dt=0.1,
        record_forces=False,
        append=False,
        workers=1,
        resume=False,
    )
    run_batch(
        [scenario],
        out_path=out2,
        schema_path=SCHEMA_PATH,
        base_seed=1013,
        horizon=5,
        dt=0.1,
        record_forces=False,
        append=False,
        workers=1,
        resume=False,
    )
    # Parse both outputs
    raw1 = out1.read_text(encoding="utf-8").splitlines()[0]
    raw2 = out2.read_text(encoding="utf-8").splitlines()[0]
    rec1 = json.loads(raw1)
    rec2 = json.loads(raw2)

    # Verify JSON key ordering is consistent (deterministic serialization)
    # by comparing the key order at the top level
    keys1 = list(rec1.keys())
    keys2 = list(rec2.keys())
    assert keys1 == keys2, (
        f"Top-level key order differs (JSON serialization may be non-deterministic):\n"
        f"Run 1 keys: {keys1}\n"
        f"Run 2 keys: {keys2}"
    )

    # Then verify semantic equality (ignoring runtime metadata)
    assert _normalize_episode_record(rec1) == _normalize_episode_record(rec2)


def test_run_batch_provenance_fields_present(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Validate that provenance fields are generated correctly on a run_batch run."""
    scenario = {
        "id": "repro-sample",
        "density": "low",
        "flow": "uni",
        "obstacle": "open",
        "groups": 0.0,
        "speed_var": "low",
        "goal_topology": "point",
        "robot_context": "embedded",
        "repeats": 1,
    }
    out = tmp_path / "provenance_run.jsonl"
    invocation = ["runner smoke", "--label", "value with spaces"]
    monkeypatch.setattr(sys, "argv", invocation)
    run_batch(
        [scenario],
        out_path=out,
        schema_path=SCHEMA_PATH,
        base_seed=1013,
        horizon=5,
        dt=0.1,
        record_forces=False,
        append=False,
        workers=1,
        resume=False,
    )
    raw = out.read_text(encoding="utf-8").splitlines()[0]
    rec = json.loads(raw)

    assert "provenance" in rec
    prov = rec["provenance"]
    assert "protocol_version" in prov
    assert "commit_hash" in prov
    assert prov["base_seed"] == 1013
    assert "run_id" in prov
    assert len(prov["run_id"]) > 0
    assert "python_version" in prov
    assert prov["invocation"] == shlex.join(invocation)
    config_identity = prov["config_identity"]
    assert config_identity["schema_path"] == str(SCHEMA_PATH)
    assert config_identity["algo"] == "simple_policy"
    assert config_identity["algo_config_path"] is None
    assert config_identity["scenario_count"] == 1
    assert isinstance(config_identity["scenario_matrix_hash"], str)
    assert len(config_identity["scenario_matrix_hash"]) == 16
