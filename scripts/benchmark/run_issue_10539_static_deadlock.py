#!/usr/bin/env python3
"""Run the opt-in issue 10539 frozen-PPO baseline study with resumable receipts.

The development band is read from the repository at runtime. Seed values are
never printed or included in the exported study files. Private scratch episode
records contain the runner's ordinary provenance and must not be published.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import fcntl
import hashlib
import importlib.metadata
import io
import json
import math
import multiprocessing
import os
import subprocess
import sys
from concurrent.futures.process import BrokenProcessPool
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import yaml

ROOT = Path(__file__).resolve().parents[2]
RESEARCH = ROOT / "configs/research/issue_4205_static_constriction_codesign_loop_v1.yaml"
BENCHMARK = ROOT / "configs/benchmarks/issue_4205_static_constriction_codesign_loop_v1.yaml"
REGISTRY = ROOT / "model/registry.yaml"
SEED_BANDS = ROOT / "robot_sf/benchmark/seed_bands.py"
SCENARIOS = ("classic_bottleneck_low", "classic_head_on_corridor_low", "narrow_passage")
EXPECTED_SAMPLES = 30
SPEED_THRESHOLD = 0.05
DURATION_THRESHOLD = 5.0
Z95 = 1.959963984540054
PREDICTOR = "predictive_proxy_selected_v2_full"


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _write_json(path: Path, data: Any) -> None:
    _atomic_write(path, json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n")


def _git(*args: str) -> str:
    return subprocess.check_output(["git", "-C", str(ROOT), *args], text=True).strip()


def _seed_selection() -> list[int]:
    from robot_sf.benchmark.runtime_seed_guard import check_simulation_seed
    from robot_sf.benchmark.seed_bands import DEV_SEEDS

    previous = set(yaml.safe_load(RESEARCH.read_text())["seeds"])
    selected = [value for value in DEV_SEEDS if value not in previous]
    if len(selected) != EXPECTED_SAMPLES or len(set(selected)) != EXPECTED_SAMPLES:
        raise ValueError("Development band does not contain the expected number of fresh seeds")
    try:
        for value in selected:
            check_simulation_seed(value, boundary="issue 10539 study")
    except ValueError:
        raise ValueError("Development band contains a prohibited seed") from None
    return selected


def _model_entries(research: dict[str, Any]) -> dict[str, dict[str, Any]]:
    registry = yaml.safe_load(REGISTRY.read_text())["models"]
    ids = (research["frozen_ppo_lineage"]["model_id"], PREDICTOR)
    found = {row["model_id"]: row for row in registry if row.get("model_id") in ids}
    if set(found) != set(ids):
        raise ValueError("Required model registry entries are missing")
    for row in found.values():
        local = ROOT / row["local_path"]
        if not local.is_file() or _sha(local) != row["github_release"]["sha256"]:
            raise ValueError("Required model is missing or does not match the registry digest")
    return found


def _contract() -> dict[str, Any]:
    if _git("status", "--porcelain", "--untracked-files=no"):
        raise ValueError("Tracked worktree modifications prevent a reproducible run")
    research = yaml.safe_load(RESEARCH.read_text())
    benchmark = yaml.safe_load(BENCHMARK.read_text())
    if tuple(research["scenario_family"]["scenario_ids"]) != SCENARIOS:
        raise ValueError("Earlier trial scenario contract changed")
    if tuple(benchmark["scenario_ids"]) != SCENARIOS:
        raise ValueError("Benchmark scenario contract changed")
    arm = next(a for a in research["arms"] if a["key"] == "ppo_frozen")
    if (
        arm["algo"] != "ppo"
        or arm["safety_wrapper"]["enabled"]
        or arm["cbf_safety_filter"]["enabled"]
    ):
        raise ValueError("Earlier trial baseline arm changed")
    algo_path = ROOT / research["frozen_ppo_lineage"]["algo_config"]
    algo_sha = _sha(algo_path)
    if algo_sha != research["frozen_ppo_lineage"]["algo_config_sha256"]:
        raise ValueError("Earlier trial algorithm configuration digest does not match")
    models = _model_entries(research)
    _seed_selection()
    return {
        "schema": "issue-10539-study-contract.v1",
        "source_commit": _git("rev-parse", "HEAD"),
        "study_script_sha256": _sha(Path(__file__)),
        "research_contract_sha256": _sha(RESEARCH),
        "benchmark_contract_sha256": _sha(BENCHMARK),
        "scenario_matrix_sha256": _sha(ROOT / benchmark["scenario_matrix"]),
        "algorithm_config_sha256": algo_sha,
        "seed_band_source_sha256": _sha(SEED_BANDS),
        "lockfile_sha256": _sha(ROOT / "uv.lock"),
        "models": {name: row["github_release"]["sha256"] for name, row in models.items()},
        "python": sys.version.split()[0],
        "packages": {
            name: importlib.metadata.version(name)
            for name in ("numpy", "torch", "stable-baselines3", "gymnasium")
        },
        "scenarios": list(SCENARIOS),
        "samples_per_scenario": EXPECTED_SAMPLES,
        "speed_threshold_m_per_s_exclusive": SPEED_THRESHOLD,
        "minimum_duration_s_inclusive": DURATION_THRESHOLD,
        "baseline": "ppo_frozen",
        "wrapper_enabled": False,
        "cbf_enabled": False,
        "seed_selection": "ordered development band minus earlier trial, checked by the held-out guard",
        "horizon_and_dt": "scenario and runner defaults; no overrides",
    }


def wilson(successes: int, n: int) -> tuple[float, float] | None:
    """Return the two-sided Wilson score interval for a binomial proportion."""
    if n < 0 or successes < 0 or successes > n:
        raise ValueError("Invalid count")
    if not n:
        return None
    proportion = successes / n
    denominator = 1.0 + Z95 * Z95 / n
    center = (proportion + Z95 * Z95 / (2 * n)) / denominator
    radius = (
        Z95 * math.sqrt(proportion * (1 - proportion) / n + Z95 * Z95 / (4 * n * n)) / denominator
    )
    return max(0.0, center - radius), min(1.0, center + radius)


def trace_speeds(trace: dict[str, Any], expected_steps: int) -> tuple[list[float], float, float]:
    """Validate complete trace intervals and return speeds, dt, and longest slow run."""
    dt = float(trace["dt"])
    steps = trace["steps"]
    if (
        not math.isfinite(dt)
        or dt <= 0
        or not isinstance(steps, list)
        or len(steps) != expected_steps
        or expected_steps <= 0
    ):
        raise ValueError("Missing or incomplete simulation trace")
    speeds: list[float] = []
    longest = run = 0
    for index, item in enumerate(cast("list[dict[str, Any]]", steps)):
        if item["step"] != index or not math.isclose(
            float(item["time_s"]), (index + 1) * dt, rel_tol=1e-7, abs_tol=1e-7
        ):
            raise ValueError("Simulation trace has noncontiguous steps")
        velocity = item["robot"]["velocity"]
        if not isinstance(velocity, list) or len(velocity) != 2:
            raise ValueError("Simulation velocity is missing")
        speed = math.hypot(float(velocity[0]), float(velocity[1]))
        if not math.isfinite(speed):
            raise ValueError("Simulation velocity is nonfinite")
        speeds.append(speed)
        run = run + 1 if speed < SPEED_THRESHOLD else 0
        longest = max(longest, run)
    return speeds, dt, longest * dt


def _episode_receipt(
    record: dict[str, Any],
    scenario: str,
    selected_seed: int,
    index: int,
    contract: dict[str, Any],
    contract_sha: str,
) -> dict[str, Any]:
    if record.get("scenario_id") != scenario or record.get("seed") != selected_seed:
        raise ValueError("Episode identity does not match the planned case")
    if record.get("git_hash") != contract["source_commit"]:
        raise ValueError("Episode source commit does not match the study contract")
    metadata = record.get("algorithm_metadata") or {}
    runtime = metadata.get("planner_runtime") or {}
    checkpoint = runtime.get("checkpoint_provenance") or {}
    prediction = metadata.get("foresight_prediction") or {}
    model_id = next(name for name in contract["models"] if name != PREDICTOR)
    failures = []
    if record.get("row_status") != "completed" or record.get("algo") != "ppo":
        failures.append("episode_not_completed_as_ppo")
    if (
        metadata.get("status") != "ok"
        or checkpoint.get("model_id") != model_id
        or checkpoint.get("load_succeeded") is not True
        or checkpoint.get("fallback_triggered") is not False
    ):
        failures.append("ppo_checkpoint_unavailable_or_fallback")
    if (
        prediction.get("load_status") != "loaded"
        or prediction.get("fallback_used") is not False
        or prediction.get("evidence_eligible") is not True
        or prediction.get("observed_checkpoint_sha256") != contract["models"][PREDICTOR]
    ):
        failures.append("prediction_checkpoint_unavailable_or_fallback")
    spawn = record.get("spawn_validity") or {}
    if spawn.get("invalid_run") is not False or spawn.get("reset_clearance_status") != "available":
        failures.append("invalid_or_unverified_spawn")
    integrity = (record.get("integrity") or {}).get("effective_view") or {}
    if integrity.get("degraded") is not False:
        failures.append("degraded_or_unverified_execution")
    receipt: dict[str, Any] = {
        "schema": "issue-10539-episode.v1",
        "contract_sha256": contract_sha,
        "scenario": scenario,
        "sample_index": index,
        "valid": not failures,
        "invalid_reasons": failures,
        "termination_reason": record.get("termination_reason"),
        "outcome": record.get("outcome"),
        "horizon_steps": record.get("horizon"),
        "steps": record.get("steps"),
        "planner_execution_mode": (metadata.get("planner_kinematics") or {}).get("execution_mode"),
    }
    try:
        speeds, dt, longest = trace_speeds(metadata["simulation_step_trace"], int(record["steps"]))
        receipt.update(
            {
                "dt_s": dt,
                "speeds_m_per_s": speeds,
                "longest_below_threshold_s": longest,
                "deadlock": longest + 1e-12 >= DURATION_THRESHOLD,
            }
        )
    except (KeyError, TypeError, ValueError, OverflowError):
        receipt["valid"] = False
        receipt["invalid_reasons"].append("missing_or_invalid_trace")
        receipt["deadlock"] = None
    return receipt


def _record_name(scenario: str, index: int) -> str:
    return f"{scenario}-sample-{index:02d}.json"


def _silence_worker() -> None:
    """Keep simulator libraries from writing seed-bearing output to the console."""
    sink = os.open(os.devnull, os.O_WRONLY)
    try:
        os.dup2(sink, 1)
        os.dup2(sink, 2)
    finally:
        os.close(sink)


def _run_case(
    scenario: str,
    index: int,
    out_dir: str,
    scratch_dir: str,
    contract: dict[str, Any],
    contract_sha: str,
) -> str:
    _silence_worker()
    output = Path(out_dir) / "episodes" / _record_name(scenario, index)
    work = Path(scratch_dir) / scenario / f"sample-{index:02d}"
    work.mkdir(parents=True, exist_ok=True)
    with (work / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if output.exists():
            return "already_written"
        selected_seed = _seed_selection()[index]
        raw_path = work / "episodes/ppo_frozen.jsonl"
        record = None
        if raw_path.exists():
            try:
                rows = [
                    json.loads(line) for line in raw_path.read_text().splitlines() if line.strip()
                ]
                if len(rows) == 1:
                    candidate = rows[0]
                    _episode_receipt(
                        candidate, scenario, selected_seed, index, contract, contract_sha
                    )
                    record = candidate
            except (ValueError, KeyError, TypeError, json.JSONDecodeError):
                pass
            if record is None:
                archive = raw_path.with_name(f"incomplete-{os.getpid()}.jsonl")
                os.replace(raw_path, archive)
        if record is None:
            from scripts.benchmark.run_issue_4205_codesign_loop_campaign import (
                _arm_runtime_by_key,
                _campaign_scenarios,
                _run_arm,
            )

            research = yaml.safe_load(RESEARCH.read_text())
            benchmark = yaml.safe_load(BENCHMARK.read_text())
            matrix = ROOT / benchmark["scenario_matrix"]
            scenarios = _campaign_scenarios(matrix, [scenario], [selected_seed])
            _run_arm(
                arm_key="ppo_frozen",
                arm_runtime=_arm_runtime_by_key(research)["ppo_frozen"],
                scenarios=scenarios,
                scenario_path=matrix,
                output_root=work,
                benchmark_profile="experimental",
                workers=1,
                horizon=None,
                dt=None,
                resume=True,
            )
            rows = [json.loads(line) for line in raw_path.read_text().splitlines() if line.strip()]
            if len(rows) != 1:
                raise ValueError("Runner did not produce exactly one episode")
            record = rows[0]
        receipt = _episode_receipt(record, scenario, selected_seed, index, contract, contract_sha)
        _write_json(output, receipt)
        return "valid" if receipt["valid"] else "invalid"


def _event(out_dir: Path, event: dict[str, Any]) -> None:
    path = out_dir / "events.jsonl"
    with path.open("a", encoding="utf-8") as handle:
        handle.write(
            json.dumps({"time_utc": datetime.now(UTC).isoformat(), **event}, sort_keys=True) + "\n"
        )
        handle.flush()
        os.fsync(handle.fileno())


def _refresh(out_dir: Path, contract: dict[str, Any], contract_sha: str, state: str) -> None:
    receipts = []
    for path in sorted((out_dir / "episodes").glob("*.json")):
        row = json.loads(path.read_text())
        if row.get("contract_sha256") != contract_sha or path.name != _record_name(
            row["scenario"], row["sample_index"]
        ):
            raise ValueError("Episode receipt does not match the study contract")
        receipts.append(row)
    buf = io.StringIO(newline="")
    writer = csv.writer(buf)
    writer.writerow(
        [
            "scenario",
            "planned",
            "valid",
            "invalid",
            "deadlocks",
            "proportion",
            "wilson_95_low",
            "wilson_95_high",
        ]
    )
    table = []
    for scenario in SCENARIOS:
        rows = [row for row in receipts if row["scenario"] == scenario]
        valid = [row for row in rows if row["valid"]]
        count = sum(bool(row["deadlock"]) for row in valid)
        interval = wilson(count, len(valid))
        result = {
            "scenario": scenario,
            "planned": EXPECTED_SAMPLES,
            "valid": len(valid),
            "invalid": len(rows) - len(valid),
            "deadlocks": count,
            "proportion": count / len(valid) if valid else None,
            "wilson_95_low": interval[0] if interval else None,
            "wilson_95_high": interval[1] if interval else None,
        }
        table.append(result)
        writer.writerow([result[k] if result[k] is not None else "" for k in result])
    _atomic_write(out_dir / "summary.csv", buf.getvalue())
    manifest = {
        "schema": "issue-10539-study-manifest.v1",
        "state": state,
        "contract_sha256": contract_sha,
        "source_commit": contract["source_commit"],
        "planned_episodes": EXPECTED_SAMPLES * len(SCENARIOS),
        "recorded_episodes": len(receipts),
        "summary": table,
        "interval_note": "Wilson intervals are per scenario; repeated seeds make pooled cases dependent.",
        "claim_boundary": "Diagnostic low-speed indicator; not proof of static causation or hardening efficacy.",
    }
    _write_json(out_dir / "manifest.json", manifest)
    paths = [out_dir / "contract.json", out_dir / "manifest.json", out_dir / "summary.csv"]
    if (out_dir / "events.jsonl").exists():
        paths.append(out_dir / "events.jsonl")
    paths.extend(sorted((out_dir / "episodes").glob("*.json")))
    _atomic_write(
        out_dir / "SHA256SUMS",
        "".join(f"{_sha(path)}  {path.relative_to(out_dir).as_posix()}\n" for path in paths),
    )


def main() -> int:  # noqa: C901, PLR0915
    """Run the resumable study, preserving completed cases on worker failure."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--scratch-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--max-new", type=int, default=None, help="Optional bound on new episodes this invocation"
    )
    args = parser.parse_args()
    if not 1 <= args.workers <= 12 or (args.max_new is not None and args.max_new < 0):
        parser.error("Workers must be between 1 and 12 and max-new must be nonnegative")
    out_dir = args.output_dir.resolve()
    scratch = args.scratch_dir.resolve()
    if out_dir == scratch or out_dir in scratch.parents or scratch in out_dir.parents:
        parser.error("Output and private scratch directories must be separate")
    out_dir.mkdir(parents=True, exist_ok=True)
    scratch.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(scratch, 0o700)
    (out_dir / "episodes").mkdir(exist_ok=True)
    with (out_dir / ".study.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("A study runner already owns this output directory.", file=sys.stderr)
            return 2
        contract = _contract()
        contract_bytes = (
            json.dumps(contract, indent=2, sort_keys=True, allow_nan=False) + "\n"
        ).encode()
        contract_sha = hashlib.sha256(contract_bytes).hexdigest()
        contract_path = out_dir / "contract.json"
        if contract_path.exists() and contract_path.read_bytes() != contract_bytes:
            raise ValueError("Existing output belongs to a different study contract")
        if not contract_path.exists():
            _atomic_write(contract_path, contract_bytes.decode())
        pending = [
            (scenario, index)
            for index in range(EXPECTED_SAMPLES)
            for scenario in SCENARIOS
            if not (out_dir / "episodes" / _record_name(scenario, index)).exists()
        ]
        if args.max_new is not None:
            pending = pending[: args.max_new]
        _event(out_dir, {"event": "start", "queued_cases": len(pending), "workers": args.workers})
        _refresh(out_dir, contract, contract_sha, "running" if pending else "idle")
        failed = False
        context = multiprocessing.get_context("spawn")
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=args.workers, mp_context=context
        ) as pool:
            jobs: dict[concurrent.futures.Future[str], tuple[str, int]] = {}
            iterator = iter(pending)

            def record_failure(scenario: str, index: int, code: str) -> None:
                nonlocal failed
                failed = True
                _event(
                    out_dir,
                    {"event": "error", "scenario": scenario, "sample_index": index, "code": code},
                )

            def submit_next() -> None:
                try:
                    scenario, index = next(iterator)
                except StopIteration:
                    return
                try:
                    future = pool.submit(
                        _run_case,
                        scenario,
                        index,
                        str(out_dir),
                        str(scratch),
                        contract,
                        contract_sha,
                    )
                except (BrokenProcessPool, OSError):
                    record_failure(scenario, index, "pool_failed")
                else:
                    jobs[future] = (scenario, index)

            for _ in range(min(args.workers, len(pending))):
                submit_next()
                if failed:
                    break
            while jobs:
                done, _ = concurrent.futures.wait(
                    jobs, return_when=concurrent.futures.FIRST_COMPLETED
                )
                for future in done:
                    scenario, index = jobs.pop(future)
                    try:
                        result = future.result()
                    except BrokenProcessPool:
                        record_failure(scenario, index, "pool_failed")
                    except (OSError, RuntimeError, ValueError, yaml.YAMLError):
                        record_failure(scenario, index, "case_failed")
                    else:
                        _event(
                            out_dir,
                            {
                                "event": "case",
                                "scenario": scenario,
                                "sample_index": index,
                                "result": result,
                            },
                        )
                    _refresh(out_dir, contract, contract_sha, "error" if failed else "running")
                    if not failed:
                        submit_next()
        recorded = len(list((out_dir / "episodes").glob("*.json")))
        state = (
            "error"
            if failed
            else "complete"
            if recorded == EXPECTED_SAMPLES * len(SCENARIOS)
            else "partial"
        )
        _event(out_dir, {"event": "stop", "state": state, "recorded_cases": recorded})
        _refresh(out_dir, contract, contract_sha, state)
        print(f"Study {state}: {recorded} of {EXPECTED_SAMPLES * len(SCENARIOS)} cases recorded.")
        return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
