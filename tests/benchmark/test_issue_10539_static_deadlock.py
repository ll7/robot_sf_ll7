"""Boundary checks for the issue 10539 study's trajectory and interval rules."""

import hashlib
import json
import math
import sys
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures.process import BrokenProcessPool

import pytest

from scripts.benchmark import run_issue_10539_static_deadlock as study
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

    code = (
        "from scripts.benchmark.run_issue_10539_static_deadlock import _silence_worker; "
        "import os; _silence_worker(); print('hidden'); os.write(2, b'hidden')"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, check=True)
    assert result.stdout == b""
    assert result.stderr == b""


@pytest.fixture
def study_output(monkeypatch, tmp_path):
    out_dir = tmp_path / "export"
    monkeypatch.setattr(study, "_contract", lambda: {"source_commit": "test-source"})
    monkeypatch.setattr(
        study.concurrent.futures,
        "ProcessPoolExecutor",
        lambda max_workers, **_: ThreadPoolExecutor(max_workers=max_workers),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "study",
            "--output-dir",
            str(out_dir),
            "--scratch-dir",
            str(tmp_path / "scratch"),
            "--workers",
            "1",
            "--max-new",
            "3",
        ],
    )
    return out_dir


def test_worker_failure_exports_only_a_fixed_code(monkeypatch, study_output, capsys):
    worker_label = ".".join(("synthetic-worker", "invalid"))
    private_path = str(study_output.parent / "scratch" / "private-artifact")

    def fail_case(*_args):
        raise ValueError(f"{worker_label} could not read {private_path}")

    monkeypatch.setattr(study, "_run_case", fail_case)

    assert study.main() == 1
    events = (study_output / "events.jsonl").read_bytes()
    output = capsys.readouterr()
    for private_text in (worker_label, private_path):
        assert private_text.encode() not in events, "worker detail leaked into the public export"
        assert private_text not in output.out + output.err
    _, failure, stop = map(json.loads, events.splitlines())
    failure.pop("time_utc")
    assert failure == {
        "event": "error",
        "scenario": "classic_bottleneck_low",
        "sample_index": 0,
        "code": "case_failed",
    }
    assert stop["state"] == "error"
    checksum = f"{hashlib.sha256(events).hexdigest()}  events.jsonl"
    assert checksum in (study_output / "SHA256SUMS").read_text().splitlines()


def test_unexpected_worker_error_propagates(monkeypatch, study_output):
    def fail_case(*_args):
        raise AssertionError("broken worker invariant")

    monkeypatch.setattr(study, "_run_case", fail_case)

    with pytest.raises(AssertionError, match="broken worker invariant"):
        study.main()
    assert "broken worker invariant" not in (study_output / "events.jsonl").read_text()


@pytest.mark.parametrize("failure_at", ["result", "submit"])
def test_broken_pool_stops_refilling_and_preserves_receipts(monkeypatch, study_output, failure_at):
    completed, failed, _ = study.SCENARIOS
    submitted = []

    class FailingPool(ThreadPoolExecutor):
        def submit(self, fn, /, *args, **kwargs):
            scenario = args[0]
            submitted.append(scenario)
            if scenario == failed and failure_at == "submit":
                raise BrokenProcessPool("private pool detail")
            return super().submit(fn, *args, **kwargs)

    def run_case(scenario, index, _out_dir, _scratch, _contract, contract_sha):
        if scenario == failed:
            raise BrokenProcessPool("private pool detail")
        receipt = {
            "scenario": scenario,
            "sample_index": index,
            "contract_sha256": contract_sha,
            "valid": True,
            "deadlock": False,
        }
        (study_output / "episodes" / f"{scenario}-sample-{index:02d}.json").write_text(
            json.dumps(receipt)
        )
        return "valid"

    monkeypatch.setattr(
        study.concurrent.futures,
        "ProcessPoolExecutor",
        lambda max_workers, **_: FailingPool(max_workers=max_workers),
    )
    monkeypatch.setattr(study, "_run_case", run_case)

    assert study.main() == 1
    assert submitted == [completed, failed]
    _, success, error, stop = map(
        json.loads, (study_output / "events.jsonl").read_text().splitlines()
    )
    assert success["scenario"] == completed
    error.pop("time_utc")
    assert error == {"event": "error", "scenario": failed, "sample_index": 0, "code": "pool_failed"}
    assert stop["state"] == "error"
    manifest = json.loads((study_output / "manifest.json").read_text())
    assert manifest["state"] == "error"
    assert manifest["recorded_episodes"] == 1


def test_held_out_guard_failure_does_not_expose_seed(monkeypatch):
    from robot_sf.benchmark import runtime_seed_guard
    from scripts.benchmark.run_issue_10539_static_deadlock import _seed_selection

    def reject(_value, *, boundary):
        raise ValueError("sensitive guard detail")

    monkeypatch.setattr(runtime_seed_guard, "check_simulation_seed", reject)
    with pytest.raises(ValueError, match="Development band contains a prohibited seed") as error:
        _seed_selection()
    assert "sensitive guard detail" not in str(error.value)
