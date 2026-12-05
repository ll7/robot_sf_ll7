"""Tests for robot_sf.benchmark.map_runner.map_runner_batch_runner — job execution helpers."""

from __future__ import annotations

import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from importlib.util import find_spec
from multiprocessing import get_all_start_methods, get_context
from typing import TYPE_CHECKING, Any

import pytest

from robot_sf.benchmark.map_runner.map_runner_batch_runner import (
    BatchExecutionResult,
    _initial_feasibility_totals,
    execute_map_jobs,
)
from robot_sf.common.optional_import import try_import

if TYPE_CHECKING:
    from pathlib import Path


def _read_worker_threads(args: tuple) -> dict[str, Any]:
    """Measure thread settings inside a real map batch worker."""
    import numba
    from threadpoolctl import threadpool_info

    torch = try_import("torch")
    return {
        **_noop_run_map_job(args),
        "pid": os.getpid(),
        "env": [
            os.getenv(name)
            for name in (
                "OMP_NUM_THREADS",
                "MKL_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "NUMBA_NUM_THREADS",
            )
        ],
        "torch": [torch.get_num_threads(), torch.get_num_interop_threads()] if torch else None,
        "numba": numba.get_num_threads(),
        "blas": sorted(
            {pool["num_threads"] for pool in threadpool_info() if pool["user_api"] == "blas"}
        ),
    }


def _execute_thread_probe(out_path: Path, workers: int = 2) -> BatchExecutionResult:
    """Execute a thread probe through the normal map job callback."""
    return execute_map_jobs(
        jobs=[({"name": "probe"}, 1001)],
        fixed_params={},
        out_path=out_path,
        schema={},
        workers=workers,
        run_map_job=_read_worker_threads,
        write_validated_to_handle=_write_record,
        apply_worker_metadata_bridge=_noop_bridge,
        scenario_id=_scenario_id,
        executor_cls=ProcessPoolExecutor,
        as_completed_fn=as_completed,
        multiprocessing_context=get_context("fork") if workers > 1 else None,
    )


def _probe_preconfigured_torch(out_path: Path, workers: int) -> BatchExecutionResult:
    """Configure Torch once in a fresh process before running a map batch."""
    import torch

    torch.set_num_interop_threads(2)
    if workers == 1:
        from robot_sf.benchmark.map_runner.map_runner_batch_runner import (
            initialize_map_worker_threads,
        )

        initialize_map_worker_threads()
    return _execute_thread_probe(out_path, workers)


@pytest.mark.parametrize("workers", [1, 2], ids=["in-process", "forked"])
def test_preconfigured_torch_interop_allows_map_jobs(tmp_path, monkeypatch, workers) -> None:
    """Complete the batch and cap available pools when Torch inter-op is fixed."""
    if workers > 1 and "fork" not in get_all_start_methods():
        pytest.skip("This regression exercises inherited Torch state via fork")
    pytest.importorskip("torch")
    monkeypatch.delenv("ROBOT_SF_PIN_WORKER_THREADS", raising=False)
    with ProcessPoolExecutor(max_workers=1, mp_context=get_context("spawn")) as executor:
        result = executor.submit(
            _probe_preconfigured_torch, tmp_path / "probe.jsonl", workers
        ).result(timeout=30)

    assert result.failures == []
    (record,) = result.episode_records
    assert record["torch"] == [1, 2]
    assert record["blas"] == [1]


@pytest.mark.parametrize("opt_out", [False, True])
def test_parallel_worker_defaults_to_one_compute_thread(
    tmp_path: Path, monkeypatch, *, opt_out: bool
) -> None:
    """Override inherited BLAS and Torch capacity before executing a parallel job."""
    if "fork" not in get_all_start_methods():
        pytest.skip("This regression exercises inherited native pools via fork")
    from threadpoolctl import threadpool_limits

    monkeypatch.delenv("ROBOT_SF_PIN_WORKER_THREADS", raising=False)
    if opt_out:
        monkeypatch.setenv("ROBOT_SF_PIN_WORKER_THREADS", "0")
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        monkeypatch.setenv(name, "2")
    with threadpool_limits(limits=2, user_api="blas"):
        result = _execute_thread_probe(tmp_path / "probe.jsonl")
    assert result.failures == []
    (record,) = result.episode_records
    assert record["pid"] != os.getpid()
    if opt_out:
        assert record["env"][:3] == ["2"] * 3
        assert record["blas"] == [2]
        return
    assert record["env"][:3] == ["1"] * 3
    assert record["numba"] == 1
    assert record["blas"] == [1]
    assert record["torch"] == ([1, 1] if find_spec("torch") is not None else None)


def _noop_run_map_job(args: tuple) -> dict[str, Any]:
    """A stub run_map_job that returns a minimal episode record."""
    scenario, seed, _fixed = args
    return {
        "scenario_id": scenario.get("name", "unknown"),
        "seed": seed,
        "metrics": {"success": 1.0},
    }


def _write_record(handle: Any, schema: dict, record: dict) -> None:
    """A lightweight writer stub that preserves the batch append contract."""
    handle.write(json.dumps(record, sort_keys=True) + "\n")


class _NoopBridgeUpdate:
    """Minimal bridge update stub."""

    adapter_requested_seen = False
    adapter_native_steps = 0
    adapter_adapted_steps = 0
    runtime_algorithm_contract: dict[str, Any] = {}


def _noop_bridge(
    rec: dict, *, feasibility_totals: dict, runtime_algorithm_contract: dict | None
) -> _NoopBridgeUpdate:
    """A stub apply_worker_metadata_bridge."""
    return _NoopBridgeUpdate()


def _scenario_id(scenario: dict) -> str:
    """Extract scenario id for logging."""
    return scenario.get("name", "unknown")


class TestInitialFeasibilityTotals:
    """Tests for _initial_feasibility_totals."""

    def test_all_keys_present(self) -> None:
        """The initial totals must contain all expected accumulator keys."""
        totals = _initial_feasibility_totals()
        expected_keys = {
            "commands_evaluated",
            "infeasible_native_count",
            "projected_count",
            "sum_abs_delta_linear",
            "sum_abs_delta_angular",
            "max_abs_delta_linear",
            "max_abs_delta_angular",
            "ammv_commands_evaluated",
            "ammv_episode_count",
            "ammv_feasible_episode_count",
            "ammv_tip_over_episode_count",
            "ammv_curvature_violation_count",
            "ammv_min_stability_margin",
        }
        assert expected_keys.issubset(set(totals.keys()))

    def test_initial_values_zero(self) -> None:
        """Counters must start at zero (or inf for min_stability_margin)."""
        totals = _initial_feasibility_totals()
        assert totals["commands_evaluated"] == 0
        assert totals["infeasible_native_count"] == 0
        assert totals["projected_count"] == 0
        assert totals["ammv_min_stability_margin"] == float("inf")


class TestBatchExecutionResult:
    """Tests for BatchExecutionResult NamedTuple."""

    def test_fields_accessible(self) -> None:
        """All NamedTuple fields must be accessible."""
        result = BatchExecutionResult(
            wrote=5,
            episode_records=[],
            failures=[],
            adapter_native_steps=10,
            adapter_adapted_steps=2,
            adapter_samples_seen=True,
            runtime_algorithm_contract=None,
            feasibility_totals={},
            batch_runtime_sec=1.5,
            abort_metadata=None,
        )
        assert result.wrote == 5
        assert result.adapter_native_steps == 10
        assert result.adapter_samples_seen is True
        assert result.batch_runtime_sec == 1.5
        assert result.abort_metadata is None


class TestExecuteMapJobsSerial:
    """Tests for execute_map_jobs in serial mode (workers=1)."""

    def test_serial_execution_writes_all(self, tmp_path: Path) -> None:
        """Serial execution must write all successful jobs."""
        jobs = [({"name": f"sc-{i}"}, i) for i in range(3)]
        out_path = tmp_path / "episodes.jsonl"
        result = execute_map_jobs(
            jobs=jobs,
            fixed_params={},
            out_path=out_path,
            schema={},
            workers=1,
            run_map_job=_noop_run_map_job,
            write_validated_to_handle=_write_record,
            apply_worker_metadata_bridge=_noop_bridge,
            scenario_id=_scenario_id,
            executor_cls=None,
            as_completed_fn=None,
        )
        assert result.wrote == 3
        assert len(result.episode_records) == 3
        assert result.failures == []
        assert result.batch_runtime_sec >= 0.0
        assert len(out_path.read_text(encoding="utf-8").splitlines()) == 3

    def test_serial_execution_records_failures(self, tmp_path: Path) -> None:
        """Serial execution must record failures without crashing."""

        def failing_job(args: tuple) -> dict:
            raise RuntimeError("sim failed")

        jobs = [({"name": "sc-0"}, 0)]
        out_path = tmp_path / "episodes.jsonl"
        result = execute_map_jobs(
            jobs=jobs,
            fixed_params={},
            out_path=out_path,
            schema={},
            workers=1,
            run_map_job=failing_job,
            write_validated_to_handle=_write_record,
            apply_worker_metadata_bridge=_noop_bridge,
            scenario_id=_scenario_id,
            executor_cls=None,
            as_completed_fn=None,
        )
        assert result.wrote == 0
        assert len(result.failures) == 1
        assert "sim failed" in result.failures[0]["error"]

    def test_empty_jobs_list(self, tmp_path: Path) -> None:
        """An empty job list must produce zero writes."""
        out_path = tmp_path / "episodes.jsonl"
        result = execute_map_jobs(
            jobs=[],
            fixed_params={},
            out_path=out_path,
            schema={},
            workers=1,
            run_map_job=_noop_run_map_job,
            write_validated_to_handle=_write_record,
            apply_worker_metadata_bridge=_noop_bridge,
            scenario_id=_scenario_id,
            executor_cls=None,
            as_completed_fn=None,
        )
        assert result.wrote == 0
        assert result.episode_records == []

    def test_feasibility_totals_initialized(self, tmp_path: Path) -> None:
        """Feasibility totals must be initialized in the result."""
        out_path = tmp_path / "episodes.jsonl"
        result = execute_map_jobs(
            jobs=[],
            fixed_params={},
            out_path=out_path,
            schema={},
            workers=1,
            run_map_job=_noop_run_map_job,
            write_validated_to_handle=_write_record,
            apply_worker_metadata_bridge=_noop_bridge,
            scenario_id=_scenario_id,
            executor_cls=None,
            as_completed_fn=None,
        )
        assert result.feasibility_totals["commands_evaluated"] == 0
