"""Run the frozen DIVERG1b smoke and paired development-seed acquisition."""

from __future__ import annotations

import argparse
import gzip
import json
import os
import platform
import subprocess
import traceback
from copy import deepcopy
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from loguru import logger

from experiments.diverg1b.perturbation import InvalidStart, apply_shift
from robot_sf.benchmark.camera_ready._config import _apply_scenario_horizon_schedule
from robot_sf.benchmark.classic_interactions_loader import load_classic_matrix, select_scenario
from robot_sf.benchmark.fallback_policy import algorithm_metadata_runtime_marker
from robot_sf.benchmark.map_runner.map_runner import _run_map_episode
from robot_sf.benchmark.map_runner.map_runner_view_integrity import DegeneratePlannerViewError
from robot_sf.benchmark.three_width_doorway_application import _receipt_digest
from robot_sf.common.seed import set_global_seed
from robot_sf.models.registry import get_registry_entry, sha256_of_file

ROOT = Path(__file__).resolve().parents[2]


def git_head() -> str:
    """Read the exact execution revision."""
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()


def load_inputs(contract: dict, checkpoint: Path) -> dict:  # noqa: C901
    """Verify frozen hashes and stage the release checkpoint for offline inference."""
    cells = contract["cells"]
    for path, digest in contract["input_sha256"].items():
        if sha256_of_file(ROOT / path) != digest:
            raise ValueError(f"input digest mismatch: {path}")
    if contract["seeds"] != list(range(1001, 1031)) or contract["environment"]["workers"] != 1:
        raise ValueError("outside the frozen seed or worker roster")
    if git_head() != contract["code"]["execution_commit"]:
        raise ValueError("execution commit mismatch")
    if contract["environment"]["python"] != platform.python_version():
        raise ValueError("Python version mismatch")
    if any(
        os.environ.get(key) != value for key, value in contract["environment"]["variables"].items()
    ):
        raise ValueError("required process environment mismatch")
    model = get_registry_entry(contract["checkpoint"]["id"])
    digest = contract["checkpoint"]["sha256"]
    if model["github_release"]["sha256"] != digest or sha256_of_file(checkpoint) != digest:
        raise ValueError("release checkpoint digest mismatch")
    target = ROOT / model["local_path"]
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        target.symlink_to(checkpoint.resolve())
    if sha256_of_file(target) != digest:
        raise ValueError("model path resolved to a different checkpoint")

    matrix = ROOT / cells["matrix"]
    loaded = load_classic_matrix(str(matrix))
    scenarios = [select_scenario(loaded, name) for name in cells["scenarios"]]
    schedule = ROOT / cells["schedule"]
    patched = _apply_scenario_horizon_schedule(
        scenarios,
        schedule_path=schedule,
        expected_sha256=contract["input_sha256"][cells["schedule"]],
        protocol_version="0.0.8",
    )
    for scenario in patched:
        expected_map = ROOT / cells["scenarios"][scenario["name"]]
        actual_map = (matrix.parent / scenario["map_file"]).resolve()
        if actual_map != expected_map:
            raise ValueError(f"map identity differs for {scenario['name']}")
        if scenario["simulation_config"]["max_episode_steps"] != cells["horizon"]:
            raise ValueError(f"horizon differs for {scenario['name']}")
    return {scenario["name"]: scenario for scenario in patched}


def trace_record(record: dict) -> dict:
    """Read the runner's simulation trace."""
    return record["algorithm_metadata"]["simulation_step_trace"]


def trace_frames(record: dict) -> list:
    """Validate the trace clock, identities and coordinates, then prepend reset."""
    trace = trace_record(record)
    steps = trace["steps"]
    if not steps or [frame["step"] for frame in steps] != list(range(len(steps))):
        raise ValueError("missing or nonconsecutive native frames")
    if record["steps"] != len(steps) or len(steps) > record["horizon"]:
        raise ValueError("trace length disagrees with episode")
    expected_times = (np.arange(len(steps)) + 1) * trace["dt"]
    if not np.array_equal([frame["time_s"] for frame in steps], expected_times):
        raise ValueError("trace step clock differs")
    frames = [trace["reset"], *steps]
    expected_ids = tuple(ped["actor_id"] for ped in frames[0]["pedestrians"])
    if not expected_ids or len(set(expected_ids)) != len(expected_ids):
        raise ValueError("missing or duplicate reset pedestrian identities")
    for frame in frames:
        peds = frame["pedestrians"]
        if tuple(ped["actor_id"] for ped in peds) != expected_ids:
            raise ValueError("pedestrian identity lost or reordered in trace")
        positions = [frame["robot"]["position"], *(ped["position"] for ped in peds)]
        if not np.isfinite(positions).all() or not all(
            np.isfinite(ped["surface_clearance_m"]) for ped in peds
        ):
            raise ValueError("missing or nonfinite position or clearance")
    return frames


def outcome_name(record: dict) -> str:
    """Apply the frozen priority order to the runner's outcome flags."""
    flags = record["outcome"]
    for flag, name in (
        ("collision_event", "collision"),
        ("route_complete", "success"),
        ("timeout_event", "timeout"),
    ):
        if flags[flag]:
            return name
    raise ValueError("unclassified terminal outcome")


def trace_digest(record: dict) -> str:
    """Hash the complete deterministic simulation trace, outcome and count."""
    return _receipt_digest(
        {
            "trace": trace_record(record),
            "outcome": record["outcome"],
            "termination_reason": record["termination_reason"],
            "near_misses": record["metrics"]["near_misses"],
        }
    )


def pair_reset_verified(control: dict, treated: dict, shift: float) -> None:
    """Verify independent reset fields and the prescribed coordinate change."""
    base = control["algorithm_metadata"]["doorway_pair_receipt"]
    test = treated["algorithm_metadata"]["doorway_pair_receipt"]
    for field in ("actor_id", "before_xy", "unchanged_state", "initial_observation", "rng"):
        if base[field] != test[field]:
            raise ValueError(f"pair reset differs in {field}")
    base_step = trace_record(control)["reset"]
    test_step = trace_record(treated)["reset"]
    if _receipt_digest(base_step["robot"]) != _receipt_digest(test_step["robot"]):
        raise ValueError("robot reset drift")
    for index, (left, right) in enumerate(
        zip(base_step["pedestrians"], test_step["pedestrians"], strict=True)
    ):
        expected = deepcopy(left)
        if index == 0:
            if left["actor_id"] != test["actor_id"]:
                raise ValueError("shift targeted a different reset actor")
            expected["position"][0] += shift
            expected["surface_clearance_m"] = right["surface_clearance_m"]
            if _receipt_digest(right["position"]) != test["after_xy"]:
                raise ValueError("step zero differs from measured simulator position")
        if _receipt_digest(expected) != _receipt_digest(right):
            raise ValueError("step zero differs from prescribed perturbation")


def execution_marker(record: dict, planner: str) -> tuple[str, str] | None:
    """Check execution markers separately from two optional reset provenance blocks."""
    metadata = dict(record["algorithm_metadata"])
    # This block describes paired-effect metric availability, not planner execution.
    metadata.pop("paired_effect_metric_producer", None)
    trace = dict(metadata.get("simulation_step_trace", {}))
    reset = dict(trace.get("reset", {}))
    for key, reason in (
        ("spawn", "spawn_sampler_decision_not_retained"),
        ("routes", "route_objects_not_retained_per_episode"),
    ):
        optional = reset.get(key, {})
        if optional.get("status") == "unavailable" and optional.get("reason") == reason:
            reset.pop(key)
    trace["reset"] = reset
    metadata["simulation_step_trace"] = trace
    return algorithm_metadata_runtime_marker(metadata, expected_algorithm=planner)


def episode(contract: dict, scenario: dict, planner: str, seed: int, arm: str) -> dict:
    """Run one fresh planner and simulator, preserving any failure in its row."""
    identity = {"seed": seed, "scenario": scenario["name"], "planner": planner, "arm": arm}
    if not 1001 <= seed <= 1030:
        raise ValueError("seed outside this development panel")
    row: dict[str, Any] = {**identity, "mode": "native", "mode_detail": None, "record": None}
    shift = contract["arms"][arm]
    config_path = contract["cells"]["planners"][planner]
    scenario = deepcopy(scenario)
    scenario["seeds"] = [seed]
    try:
        set_global_seed(seed)
        record = _run_map_episode(
            scenario,
            seed,
            horizon=contract["cells"]["horizon"],
            dt=contract["cells"]["dt_s"],
            record_forces=True,
            snqi_weights=None,
            snqi_baseline=None,
            algo=planner,
            algo_config_path=config_path,
            adapter_impact_eval=planner == "ppo",
            scenario_path=ROOT / contract["cells"]["matrix"],
            observation_noise={"enabled": False},
            record_simulation_step_trace=True,
            pair_reset_hook=partial(apply_shift, shift_m=shift),
        )
        row["record"] = record
        marker = execution_marker(record, planner)
        if marker:
            row["mode"] = "fallback" if "fallback" in " ".join(marker).lower() else "degraded"
            row["mode_detail"] = list(marker)
        else:
            trace_frames(record)
            row["outcome"] = outcome_name(record)
            row["trace_sha256"] = trace_digest(record)
    except Exception as exc:  # noqa: BLE001 - preserve a raw failure row per episode
        row["mode"] = (
            "degraded" if isinstance(exc, (InvalidStart, DegeneratePlannerViewError)) else "error"
        )
        row["mode_detail"] = f"{type(exc).__name__}: {exc}"
        row["error_trace"] = traceback.format_exc()
    return row


def write_json(path: Path, row: dict) -> None:
    """Persist each episode independently and atomically."""
    temporary = path.with_suffix(".tmp")
    with (
        temporary.open("wb") as stream,
        gzip.GzipFile(fileobj=stream, mode="wb", mtime=0) as compressed,
    ):
        compressed.write(json.dumps(row, sort_keys=True, default=json_value).encode())
    temporary.replace(path)


def json_value(value: Any) -> Any:
    """Encode NumPy values without rounding the original data."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"unhandled raw record type: {type(value)}")


def smoke_gate(rows: list[dict], contract: dict, out: Path) -> bool:
    """Record whether the smoke satisfied the predeclared launch criteria."""
    receipt = {"modes": [row["mode"] for row in rows], "pass": False}
    try:
        if any(row["mode"] != "native" for row in rows):
            raise ValueError("smoke requires three complete native runs")
        control, replay, shift = rows
        for row in rows:
            if trace_digest(row["record"]) != row["trace_sha256"]:
                raise ValueError("stored smoke trace digest differs")
        receipt["control_equal"] = control["trace_sha256"] == replay["trace_sha256"]
        if not receipt["control_equal"]:
            raise ValueError("unchanged replay differs; full acquisition stopped")
        for tested in (replay, shift):
            pair_reset_verified(
                control["record"], tested["record"], contract["arms"][tested["arm"]]
            )
        receipt["step_zero_verified"] = True
        receipt["pass"] = True
    except ValueError as exc:
        receipt["reason"] = str(exc)
    (out / "smoke_gate.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt), flush=True)
    return receipt["pass"]


def run_smoke(contract: dict, scenario: dict, out: Path, *, reuse: bool) -> bool:
    """Acquire or read the three smoke rows and evaluate the launch gate."""
    smoke = contract["smoke"]
    selected = scenario
    smoke_rows = []
    smoke_dir = out / "raw" / "smoke"
    if not reuse:
        smoke_dir.mkdir(parents=True)
    for arm in smoke["arms"]:
        path = smoke_dir / f"{arm}.json.gz"
        if reuse:
            with gzip.open(path, "rt") as stream:
                row = json.load(stream)
        else:
            row = episode(contract, selected, smoke["planner"], smoke["seed"], arm)
            write_json(path, row)
        smoke_rows.append(row)
    return smoke_gate(smoke_rows, contract, out)


def main() -> int:
    """Run static preflight, smoke, and the admitted campaign."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("contract", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--preflight", action="store_true")
    phase = parser.add_mutually_exclusive_group()
    phase.add_argument("--smoke-only", action="store_true")
    phase.add_argument("--full-only", action="store_true")
    args = parser.parse_args()
    contract = yaml.safe_load(args.contract.read_text())
    scenarios = load_inputs(contract, args.checkpoint)
    if args.preflight:
        print("Static input verification passed")
        return 0
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    logger.remove()
    logger.add(args.output / "benchmark.log", level="WARNING")
    if not run_smoke(
        contract, scenarios[contract["smoke"]["scenario"]], args.output, reuse=args.full_only
    ):
        return 2
    if args.smoke_only:
        return 0

    full = args.output / "raw" / "full"
    full.mkdir()
    for scenario, selected in scenarios.items():
        for planner in contract["cells"]["planners"]:
            for seed in contract["seeds"]:
                for arm in contract["arms"]:
                    row = episode(contract, selected, planner, seed, arm)
                    write_json(full / f"{scenario}--{planner}--{seed}--{arm}.json.gz", row)
            print(f"Finished {scenario}, {planner}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
