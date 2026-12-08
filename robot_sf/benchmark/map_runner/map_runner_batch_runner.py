"""Job execution and writeback helpers for map-based benchmark batches."""

from __future__ import annotations

import gc
import os
import sys
import time
from concurrent.futures import Future
from concurrent.futures.process import BrokenProcessPool
from itertools import islice
from pathlib import Path
from typing import Any, NamedTuple

from loguru import logger

from robot_sf.benchmark.circuit_breaker import (
    build_abort_metadata,
    error_signature,
    normalize_circuit_breaker_threshold,
)
from robot_sf.benchmark.map_runner.map_runner_jsonl import (
    EpisodeJournal,
    EpisodeRows,
    repair_jsonl_tail,
)

# Set PyTorch allocator configuration early before torch is loaded.
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")

FeasibilityTotals = dict[str, float | int]


class BatchExecutionResult(NamedTuple):
    """Counters and metadata accumulated while executing map-runner jobs."""

    wrote: int
    episode_records: EpisodeRows
    failures: list[dict[str, Any]]
    adapter_native_steps: int
    adapter_adapted_steps: int
    adapter_samples_seen: bool
    runtime_algorithm_contract: dict[str, Any] | None
    feasibility_totals: FeasibilityTotals
    batch_runtime_sec: float
    abort_metadata: dict[str, Any] | None


def _initial_feasibility_totals() -> FeasibilityTotals:
    """Return the mutable feasibility accumulator used by batch summaries."""
    return {
        "commands_evaluated": 0,
        "infeasible_native_count": 0,
        "projected_count": 0,
        "sum_abs_delta_linear": 0.0,
        "sum_abs_delta_angular": 0.0,
        "max_abs_delta_linear": 0.0,
        "max_abs_delta_angular": 0.0,
        "ammv_commands_evaluated": 0,
        "ammv_episode_count": 0,
        "ammv_feasible_episode_count": 0,
        "ammv_tip_over_episode_count": 0,
        "ammv_curvature_violation_count": 0,
        "ammv_min_stability_margin": float("inf"),
    }


def _fold_worker_metadata(
    rec: dict[str, Any],
    *,
    apply_worker_metadata_bridge,
    feasibility_totals: FeasibilityTotals,
    runtime_algorithm_contract: dict[str, Any] | None,
    adapter_samples_seen: bool,
    adapter_native_steps: int,
    adapter_adapted_steps: int,
) -> tuple[bool, int, int, dict[str, Any]]:
    """Fold one episode record into batch-level adapter and contract counters.

    Returns:
        Updated adapter-sample flag, native/adapted step counters, and runtime contract.
    """
    bridge_update = apply_worker_metadata_bridge(
        rec,
        feasibility_totals=feasibility_totals,
        runtime_algorithm_contract=runtime_algorithm_contract,
    )
    return (
        adapter_samples_seen or bridge_update.adapter_requested_seen,
        adapter_native_steps + bridge_update.adapter_native_steps,
        adapter_adapted_steps + bridge_update.adapter_adapted_steps,
        bridge_update.runtime_algorithm_contract,
    )


def _serial_execute_map_jobs(  # noqa: PLR0913
    *,
    jobs: list[tuple[dict[str, Any], int]],
    fixed_params: dict[str, Any],
    out_path: Path,
    schema: dict[str, Any],
    run_map_job,
    write_validated_to_handle,
    apply_worker_metadata_bridge,
    scenario_id,
    feasibility_totals: FeasibilityTotals,
    circuit_breaker_threshold: int | None = None,
    resume_order: dict[str, int] | None = None,
) -> tuple[
    int,
    EpisodeRows,
    list[dict[str, Any]],
    bool,
    int,
    int,
    dict[str, Any] | None,
    dict[str, Any] | None,
]:
    """Execute map-runner jobs serially and append successful records.

    Returns:
        Write count, failures, adapter counters, and runtime algorithm contract.
    """
    circuit_breaker_threshold = normalize_circuit_breaker_threshold(circuit_breaker_threshold)
    wrote = 0
    journal = EpisodeJournal(out_path, resume_order)
    failures: list[dict[str, Any]] = []
    adapter_native_steps = 0
    adapter_adapted_steps = 0
    adapter_samples_seen = False
    runtime_algorithm_contract: dict[str, Any] | None = None
    abort_metadata: dict[str, Any] | None = None
    last_signature: tuple[str, str] | None = None
    consecutive_failures = 0
    first_fail_index: int | None = None
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("a", encoding="utf-8") as handle:
        initial_size = handle.tell()
        for idx, (scenario, seed) in enumerate(jobs, start=1):
            writing = False
            try:
                rec = run_map_job((scenario, seed, fixed_params))
                (
                    adapter_samples_seen,
                    adapter_native_steps,
                    adapter_adapted_steps,
                    runtime_algorithm_contract,
                ) = _fold_worker_metadata(
                    rec,
                    apply_worker_metadata_bridge=apply_worker_metadata_bridge,
                    feasibility_totals=feasibility_totals,
                    runtime_algorithm_contract=runtime_algorithm_contract,
                    adapter_samples_seen=adapter_samples_seen,
                    adapter_native_steps=adapter_native_steps,
                    adapter_adapted_steps=adapter_adapted_steps,
                )
                writing = True
                journal.append(handle, schema, rec, idx, write_validated_to_handle)
                wrote += 1
                last_signature = None
                consecutive_failures = 0
                first_fail_index = None
            except Exception as exc:  # pragma: no cover
                if writing and isinstance(exc, OSError):
                    raise
                logger.exception(
                    "Map batch worker failed in serial execution: scenario={} seed={}",
                    scenario_id(scenario),
                    seed,
                )
                failures.append(
                    {
                        "scenario_id": scenario.get("name", "unknown"),
                        "seed": seed,
                        "error": repr(exc),
                    }
                )
                if circuit_breaker_threshold > 0:
                    signature = error_signature(exc)
                    if signature == last_signature:
                        consecutive_failures += 1
                    else:
                        last_signature = signature
                        consecutive_failures = 1
                        first_fail_index = idx
                    if consecutive_failures >= circuit_breaker_threshold:
                        abort_metadata = build_abort_metadata(
                            signature=signature,
                            consecutive_failures=consecutive_failures,
                            first_fail_index=first_fail_index or idx,
                            episodes_completed_before_onset=wrote,
                            total_jobs=len(jobs),
                        )
                        logger.warning(
                            "Map circuit breaker tripped after {} consecutive identical "
                            "failures at {}/{} jobs",
                            consecutive_failures,
                            idx,
                            len(jobs),
                        )
                        break
            finally:
                # Force garbage collection to clean up model/env refs between consecutive arms
                gc.collect()
                if "torch" in sys.modules:
                    import torch  # noqa: PLC0415

                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
        handle.flush()
        os.fsync(handle.fileno())
    return (
        wrote,
        journal.finish(initial_size),
        failures,
        adapter_samples_seen,
        adapter_native_steps,
        adapter_adapted_steps,
        runtime_algorithm_contract,
        abort_metadata,
    )


def _parallel_execute_map_jobs(  # noqa: PLR0913
    *,
    jobs: list[tuple[dict[str, Any], int]],
    fixed_params: dict[str, Any],
    out_path: Path,
    schema: dict[str, Any],
    run_map_job,
    write_validated_to_handle,
    apply_worker_metadata_bridge,
    scenario_id,
    feasibility_totals: FeasibilityTotals,
    workers: int,
    executor_cls,
    as_completed_fn,
    multiprocessing_context: Any | None = None,
    resume_order: dict[str, int] | None = None,
) -> tuple[int, EpisodeRows, list[dict[str, Any]], bool, int, int, dict[str, Any] | None]:
    """Append completed jobs immediately, then restore their original job order.

    Returns:
        Write count, disk-backed rows, failures, adapter counters, and runtime contract.
    """
    wrote = 0
    journal = EpisodeJournal(out_path, resume_order)
    failures: list[dict[str, Any]] = []
    adapter_native_steps = 0
    adapter_adapted_steps = 0
    adapter_samples_seen = False
    runtime_algorithm_contract: dict[str, Any] | None = None
    executor_kwargs: dict[str, Any] = {"max_workers": int(workers)}
    if multiprocessing_context is not None:
        executor_kwargs["mp_context"] = multiprocessing_context
    out_path.parent.mkdir(parents=True, exist_ok=True)
    job_iter = enumerate(jobs, start=1)
    with executor_cls(**executor_kwargs) as ex, out_path.open("a", encoding="utf-8") as handle:
        initial_size = handle.tell()
        pending: dict[Any, tuple[int, dict[str, Any], int]] = {}
        while True:
            # At most one result per worker can sit in the executor awaiting writeback.
            for idx, (scenario, seed) in islice(job_iter, workers - len(pending)):
                try:
                    future = ex.submit(run_map_job, (scenario, seed, fixed_params))
                except BrokenProcessPool as exc:
                    future = Future()
                    future.set_exception(exc)
                pending[future] = (idx, scenario, seed)
            if not pending:
                break
            future = next(as_completed_fn(pending))
            idx, scenario, seed = pending.pop(future)
            rec = None
            writing = False
            try:
                rec = future.result()
                (
                    adapter_samples_seen,
                    adapter_native_steps,
                    adapter_adapted_steps,
                    runtime_algorithm_contract,
                ) = _fold_worker_metadata(
                    rec,
                    apply_worker_metadata_bridge=apply_worker_metadata_bridge,
                    feasibility_totals=feasibility_totals,
                    runtime_algorithm_contract=runtime_algorithm_contract,
                    adapter_samples_seen=adapter_samples_seen,
                    adapter_native_steps=adapter_native_steps,
                    adapter_adapted_steps=adapter_adapted_steps,
                )
                writing = True
                journal.append(handle, schema, rec, idx, write_validated_to_handle)
                wrote += 1
            except Exception as exc:
                if writing and isinstance(exc, OSError):
                    raise  # A torn append must be the last row, for resume to repair.
                if writing and rec is not None:
                    failed_id = rec.get("scenario_id") or rec.get("scenario", {}).get(
                        "name", "unknown"
                    )
                    seed = rec.get("seed", -1)
                    logger.exception(
                        "Map batch write/validation failed for scenario={} seed={}; "
                        "preserving fail-closed batch status.",
                        failed_id,
                        seed,
                    )
                else:
                    failed_id = scenario.get("name", "unknown")
                    logger.exception(
                        "Map batch worker failed in parallel execution: scenario={} seed={}",
                        scenario_id(scenario),
                        seed,
                    )
                failures.append(
                    {
                        "scenario_id": failed_id,
                        "seed": seed,
                        "error": repr(exc),
                    }
                )
            finally:
                # The Future owns the result too. Drop both references after writeback.
                del rec, future
        handle.flush()
        os.fsync(handle.fileno())
    return (
        wrote,
        journal.finish(initial_size),
        failures,
        adapter_samples_seen,
        adapter_native_steps,
        adapter_adapted_steps,
        runtime_algorithm_contract,
    )


def execute_map_jobs(  # noqa: PLR0913
    *,
    jobs: list[tuple[dict[str, Any], int]],
    fixed_params: dict[str, Any],
    out_path: str | Path,
    schema: dict[str, Any],
    workers: int,
    run_map_job,
    write_validated_to_handle,
    apply_worker_metadata_bridge,
    scenario_id,
    executor_cls,
    as_completed_fn,
    multiprocessing_context: Any | None = None,
    circuit_breaker_threshold: int | None = None,
    resume_order: dict[str, int] | None = None,
) -> BatchExecutionResult:
    """Execute map-runner jobs and append validated JSONL records.

    Returns:
        Batch execution counters and metadata accumulators.
    """
    circuit_breaker_threshold = normalize_circuit_breaker_threshold(circuit_breaker_threshold)
    out_path = Path(out_path)
    repair_jsonl_tail(out_path)
    fixed_params = {**fixed_params, "episode_output": str(out_path)}
    feasibility_totals = _initial_feasibility_totals()
    batch_started = time.perf_counter()
    if workers <= 1:
        (
            wrote,
            episode_records,
            failures,
            adapter_samples_seen,
            adapter_native_steps,
            adapter_adapted_steps,
            runtime_algorithm_contract,
            abort_metadata,
        ) = _serial_execute_map_jobs(
            jobs=jobs,
            fixed_params=fixed_params,
            out_path=out_path,
            schema=schema,
            run_map_job=run_map_job,
            write_validated_to_handle=write_validated_to_handle,
            apply_worker_metadata_bridge=apply_worker_metadata_bridge,
            scenario_id=scenario_id,
            feasibility_totals=feasibility_totals,
            circuit_breaker_threshold=circuit_breaker_threshold,
            resume_order=resume_order,
        )
    else:
        abort_metadata = None
        (
            wrote,
            episode_records,
            failures,
            adapter_samples_seen,
            adapter_native_steps,
            adapter_adapted_steps,
            runtime_algorithm_contract,
        ) = _parallel_execute_map_jobs(
            jobs=jobs,
            fixed_params=fixed_params,
            out_path=out_path,
            schema=schema,
            run_map_job=run_map_job,
            write_validated_to_handle=write_validated_to_handle,
            apply_worker_metadata_bridge=apply_worker_metadata_bridge,
            scenario_id=scenario_id,
            feasibility_totals=feasibility_totals,
            workers=workers,
            executor_cls=executor_cls,
            as_completed_fn=as_completed_fn,
            multiprocessing_context=multiprocessing_context,
            resume_order=resume_order,
        )
    return BatchExecutionResult(
        wrote=wrote,
        episode_records=episode_records,
        failures=failures,
        adapter_native_steps=adapter_native_steps,
        adapter_adapted_steps=adapter_adapted_steps,
        adapter_samples_seen=adapter_samples_seen,
        runtime_algorithm_contract=runtime_algorithm_contract,
        feasibility_totals=feasibility_totals,
        batch_runtime_sec=float(max(time.perf_counter() - batch_started, 0.0)),
        abort_metadata=(abort_metadata if workers <= 1 else None),
    )
