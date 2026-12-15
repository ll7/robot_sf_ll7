#!/usr/bin/env python3
"""Check that a small map-runner cohort emits identical episodes at two worker counts."""

from __future__ import annotations

import argparse
import copy
import json
import tempfile
from pathlib import Path
from typing import Any

from loguru import logger

from robot_sf._numerical_thread_env import pin_thread_env_for_determinism

# Match the camera-ready launcher before importing the numerical stack.
pin_thread_env_for_determinism()

from robot_sf.benchmark.fallback_policy import algorithm_metadata_runtime_marker  # noqa: E402
from robot_sf.benchmark.map_runner.map_runner import run_map_batch  # noqa: E402
from robot_sf.benchmark.runner import load_scenario_matrix  # noqa: E402
from robot_sf.benchmark.seed_bands import DEV_SEEDS  # noqa: E402


class WorkerCheckError(RuntimeError):
    """An incomplete or invalid batch whose diagnostic is safe to show."""


def _canonical(value: Any) -> bytes:
    """Encode a JSON value without rounding numbers or depending on object key order."""
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _without_wall_clock(row: dict[str, Any]) -> dict[str, Any]:
    """Ignore the recorded UTC endpoints, real elapsed time, and derived throughput."""
    data = copy.deepcopy(row)
    for key in ("start", "end"):
        data.get("timestamps", {}).pop(key, None)
    data.pop("wall_time_sec", None)
    data.get("timing", {}).pop("steps_per_second", None)
    return data


def _run(
    args: argparse.Namespace, scenario: dict[str, Any], workers: int, output: Path
) -> dict[tuple[str, int], dict[str, Any]]:
    """Run the real map batch and require exactly the intended native episodes."""
    summary = run_map_batch(
        [copy.deepcopy(scenario)],
        out_path=output,
        schema_path=args.schema_path,
        scenario_path=args.scenario_path,
        horizon=args.horizon,
        algo=args.algo,
        algo_config_path=str(args.algo_config) if args.algo_config else None,
        benchmark_profile=args.benchmark_profile,
        observation_mode=args.observation_mode,
        socnav_missing_prereq_policy="fail-fast",
        record_simulation_step_trace=True,
        workers=workers,
        resume=False,
    )
    expected = {(args.scenario_id, seed) for seed in scenario["seeds"]}
    if summary.get("failed_jobs") != 0 or summary.get("written") != len(expected):
        message = f"The batch with {workers} workers did not write the complete episode cohort."
        raise WorkerCheckError(message)
    rows = {}
    with output.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            identity = (row["scenario_id"], row["seed"])
            metadata = row["algorithm_metadata"]
            # Missing optional metric evidence is distinct from planner fallback.
            runtime = {
                key: value
                for key, value in metadata.items()
                if key not in {"simulation_step_trace", "paired_effect_metric_producer"}
            }
            if (
                identity in rows
                or identity not in expected
                or row["status"] not in {"success", "collision", "failure"}
                or algorithm_metadata_runtime_marker(runtime, expected_algorithm=args.algo)
                or not metadata.get("simulation_step_trace", {}).get("steps")
            ):
                message = f"The batch with {workers} workers emitted an invalid episode row."
                raise WorkerCheckError(message)
            rows[identity] = _without_wall_clock(row)
    if rows.keys() != expected:
        message = f"The batch with {workers} workers emitted unexpected episode identities."
        raise WorkerCheckError(message)
    return rows


def main() -> int:
    """Run the selected cohort and exit nonzero when execution or byte equality fails."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scenario-path", default="configs/scenarios/archetypes/classic_crossing.yaml"
    )
    parser.add_argument("--scenario-id", default="classic_crossing_low")
    parser.add_argument(
        "--schema-path",
        type=Path,
        default=Path("robot_sf/benchmark/schemas/episode.schema.v1.json"),
    )
    parser.add_argument("--algo", default="goal")
    parser.add_argument("--algo-config", type=Path)
    parser.add_argument("--benchmark-profile", default="baseline-safe")
    parser.add_argument("--observation-mode")
    parser.add_argument("--horizon", type=int, default=30)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if args.workers < 2 or args.horizon < 1:
        parser.error("--workers must be at least two and --horizon must be positive")
    # The runner can include raw episode metadata in exception logs.
    logger.remove()
    selected = [
        scenario
        for scenario in load_scenario_matrix(args.scenario_path)
        if str(scenario.get("scenario_id", scenario.get("name", ""))) == args.scenario_id
    ]
    if len(selected) != 1:
        parser.error("--scenario-id must match exactly one scenario")
    scenario = {**selected[0], "seeds": list(DEV_SEEDS[:2])}
    try:
        with tempfile.TemporaryDirectory() as work_dir:
            work = Path(work_dir)
            parallel = _run(args, scenario, args.workers, work / "parallel.jsonl")
            serial = _run(args, scenario, 1, work / "serial.jsonl")
    except WorkerCheckError as exc:
        parser.exit(1, f"{exc}\n")
    except (OSError, RuntimeError, ValueError) as exc:
        parser.exit(1, f"Episode worker check failed ({type(exc).__name__}).\n")
    mismatches = [
        identity
        for identity, row in serial.items()
        if _canonical(row) != _canonical(parallel[identity])
    ]
    if mismatches:
        fields = sorted(
            {
                key
                for identity in mismatches
                for key in serial[identity].keys() | parallel[identity].keys()
                if key not in serial[identity]
                or key not in parallel[identity]
                or _canonical(serial[identity][key]) != _canonical(parallel[identity][key])
            }
        )
        parser.exit(1, f"{len(mismatches)} episode rows differ in {', '.join(fields)}.\n")
    print(f"{len(serial)} episode rows match at 1 and {args.workers} workers.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
