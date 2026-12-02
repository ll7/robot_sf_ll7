"""Boundary checks for the issue 10539 study's trajectory and interval rules."""

import math

import pytest

from scripts.benchmark.run_issue_10539_static_deadlock import trace_speeds, wilson


def make_trace(speeds, dt=0.1):
    return {
        "dt": dt,
        "steps": [
            {"step": i, "time_s": (i + 1) * dt, "robot": {"velocity": [speed, 0.0]}}
            for i, speed in enumerate(speeds)
        ],
    }


def test_low_speed_requires_five_consecutive_seconds_and_is_strict():
    _, _, before = trace_speeds(make_trace([0.01] * 49), 49)
    _, _, at_boundary = trace_speeds(make_trace([0.01] * 50), 50)
    _, _, interrupted = trace_speeds(make_trace([0.01] * 30 + [0.05] + [0.01] * 30), 61)
    assert before < 5.0
    assert at_boundary >= 5.0
    assert interrupted < 5.0


def test_trace_rejects_missing_nonfinite_or_noncontiguous_steps():
    with pytest.raises(ValueError):
        trace_speeds(make_trace([0.01]), 2)
    with pytest.raises(ValueError):
        trace_speeds(make_trace([math.nan]), 1)
    trace = make_trace([0.01, 0.01])
    trace["steps"][1]["step"] = 3
    with pytest.raises(ValueError):
        trace_speeds(trace, 2)


def test_wilson_interval_handles_zero_all_and_no_observations():
    assert wilson(0, 0) is None
    low, high = wilson(0, 30)
    assert low == pytest.approx(0.0)
    assert high == pytest.approx(0.113513, abs=1e-6)
    low, high = wilson(30, 30)
    assert low == pytest.approx(1 - 0.113513, abs=1e-6)
    assert high == pytest.approx(1.0)
    with pytest.raises(ValueError):
        wilson(2, 1)


def test_episode_outcome_uses_the_registered_boundary():
    from scripts.benchmark.run_issue_10539_static_deadlock import PREDICTOR, _episode_receipt

    case_id = object()
    model_id = "test_model"
    contract = {
        "source_commit": "test-source",
        "models": {model_id: "model-hash", PREDICTOR: "predictor-hash"},
    }
    record = {
        "scenario_id": "case",
        "seed": case_id,
        "git_hash": "test-source",
        "row_status": "completed",
        "algo": "ppo",
        "spawn_validity": {"invalid_run": False, "reset_clearance_status": "available"},
        "integrity": {"effective_view": {"degraded": False}},
        "steps": 50,
        "algorithm_metadata": {
            "status": "ok",
            "planner_runtime": {
                "checkpoint_provenance": {
                    "model_id": model_id,
                    "load_succeeded": True,
                    "fallback_triggered": False,
                }
            },
            "foresight_prediction": {
                "load_status": "loaded",
                "fallback_used": False,
                "evidence_eligible": True,
                "observed_checkpoint_sha256": "predictor-hash",
            },
            "simulation_step_trace": make_trace([0.01] * 50),
        },
    }
    result = _episode_receipt(record, "case", case_id, 0, contract, "contract-hash")
    assert result["valid"] is True
    assert result["deadlock"] is True
    record["algorithm_metadata"]["simulation_step_trace"] = make_trace([0.05] * 50)
    result = _episode_receipt(record, "case", case_id, 0, contract, "contract-hash")
    assert result["valid"] is True
    assert result["deadlock"] is False
    del record["algorithm_metadata"]["simulation_step_trace"]
    result = _episode_receipt(record, "case", case_id, 0, contract, "contract-hash")
    assert result["valid"] is False
    assert result["deadlock"] is None
    assert "missing_or_invalid_trace" in result["invalid_reasons"]


def test_worker_silences_python_and_native_streams():
    import subprocess
    import sys

    code = (
        "from scripts.benchmark.run_issue_10539_static_deadlock import _silence_worker; "
        "import os; _silence_worker(); print('hidden'); os.write(2, b'hidden')"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, check=True)
    assert result.stdout == b""
    assert result.stderr == b""


def test_held_out_guard_failure_does_not_expose_seed(monkeypatch):
    from robot_sf.benchmark import runtime_seed_guard
    from scripts.benchmark.run_issue_10539_static_deadlock import _seed_selection

    def reject(_value, *, boundary):
        raise ValueError("sensitive guard detail")

    monkeypatch.setattr(runtime_seed_guard, "check_simulation_seed", reject)
    with pytest.raises(ValueError, match="Development band contains a prohibited seed") as error:
        _seed_selection()
    assert "sensitive guard detail" not in str(error.value)
