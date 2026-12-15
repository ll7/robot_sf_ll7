"""Exercise the worker-determinism preflight against controlled batch output."""

from __future__ import annotations

import json
import sys
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from robot_sf import _numerical_thread_env
from robot_sf.benchmark.seed_bands import DEV_SEEDS
from tests.support.script_loader import load_script_module

SCRIPT = Path(__file__).resolve().parents[2] / "scripts/validation/check_map_worker_determinism.py"
SCENARIO_ID = "fixture"
COHORT_SEEDS = DEV_SEEDS[:2]
REFUSALS = {
    "failed-jobs": "did not write the complete episode cohort",
    "duplicate-identity": "emitted an invalid episode row",
    "missing-identity": "emitted unexpected episode identities",
    "fallback-marker": "emitted an invalid episode row",
    "empty-trace": "emitted an invalid episode row",
    "non-wall-clock-difference": "1 episode rows differ in status",
}


def _episode_rows() -> list[dict[str, Any]]:
    """Make complete native rows that match at both worker counts."""
    return [
        {
            "scenario_id": SCENARIO_ID,
            "seed": seed,
            "status": "success",
            "algorithm_metadata": {"simulation_step_trace": {"steps": [{"step": 0}]}},
            "timestamps": {
                "start": "2026-01-01T00:00:00Z",
                "end": "2026-01-01T00:00:01Z",
            },
            "wall_time_sec": 1.0,
            "timing": {"steps_per_second": 1.0},
        }
        for seed in COHORT_SEEDS
    ]


@pytest.fixture
def run_preflight(monkeypatch):
    """Load the CLI and replace simulation with synthetic JSONL and a batch summary."""
    monkeypatch.setattr(_numerical_thread_env, "pin_thread_env_for_determinism", lambda: {})
    script = load_script_module(SCRIPT, register=False)
    monkeypatch.setattr(script, "logger", SimpleNamespace(remove=lambda: None))
    monkeypatch.setattr(script, "load_scenario_matrix", lambda _: [{"scenario_id": SCENARIO_ID}])
    monkeypatch.setattr(sys, "argv", [SCRIPT.name, "--scenario-id", SCENARIO_ID])

    def run(serial_rows, parallel_rows, *, failed_jobs=0):
        batches = {1: serial_rows, 2: parallel_rows}

        def fake_run_map_batch(_scenarios, *, out_path, workers, **_kwargs):
            out_path.write_text(
                "".join(f"{json.dumps(row)}\n" for row in batches[workers]), encoding="utf-8"
            )
            # Keep the reported count complete so malformed JSONL reaches the row checks.
            return {"written": len(COHORT_SEEDS), "failed_jobs": failed_jobs}

        monkeypatch.setattr(script, "run_map_batch", fake_run_map_batch)
        return script.main()

    return run


@pytest.mark.parametrize("fault", REFUSALS)
def test_refuses_invalid_batch(fault, run_preflight, capsys) -> None:
    """Reject incomplete cohorts, invalid rows, and differences in episode data."""
    parallel_rows = _episode_rows()
    serial_rows = parallel_rows
    failed_jobs = 0
    match fault:
        case "failed-jobs":
            failed_jobs = 1
        case "duplicate-identity":
            parallel_rows.append(deepcopy(parallel_rows[0]))
        case "missing-identity":
            parallel_rows.pop()
        case "fallback-marker":
            parallel_rows[0]["algorithm_metadata"]["fallback_used"] = True
        case "empty-trace":
            parallel_rows[0]["algorithm_metadata"]["simulation_step_trace"]["steps"] = []
        case "non-wall-clock-difference":
            serial_rows = deepcopy(parallel_rows)
            serial_rows[0]["status"] = "collision"

    with pytest.raises(SystemExit) as exc_info:
        run_preflight(serial_rows, parallel_rows, failed_jobs=failed_jobs)

    assert exc_info.value.code == 1
    assert REFUSALS[fault] in capsys.readouterr().err


def test_accepts_rows_with_only_wall_clock_differences(run_preflight, capsys) -> None:
    """Ignore both timestamp endpoints, elapsed wall time, and derived throughput."""
    serial_rows = _episode_rows()
    parallel_rows = deepcopy(serial_rows)
    for row in parallel_rows:
        row["timestamps"] = {
            "start": "2026-01-01T00:01:00Z",
            "end": "2026-01-01T00:01:02Z",
        }
        row["wall_time_sec"] = 2.0
        row["timing"]["steps_per_second"] = 0.5
        row["planner_decision_step_durations_ns"] = [42]

    assert run_preflight(serial_rows, parallel_rows) == 0
    assert f"{len(serial_rows)} episode rows match at 1 and 2 workers." in capsys.readouterr().out
