"""Compare development planner episodes from two source checkouts.

Run explicitly with the project's Python, using both checkouts with the same
locked dependencies. Logged rows remain local. The JSON summary contains
scenario names, source commits, deterministic digests and measured timing.
"""

import argparse
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

MATRIX = (
    "configs/benchmarks/"
    "paper_experiment_matrix_v2_h600_s30_benchmark_data_v0_0_8_candidate_authored.yaml"
)
HYBRID_ARMS = (
    "hybrid_rule_v4_fast_progress_static_escape",
    "hybrid_rule_v4_fast_progress_static_escape_continuous",
    "scenario_adaptive_hybrid_orca_v2_bottleneck_yield_v4",
    "scenario_adaptive_hybrid_orca_v2_collision_guard_v4",
)
COMPONENTS = {
    "predictive-mppi": ("predictive_mppi",),
    "prediction-grid": ("prediction_planner",),
    "hybrid-route-grid": HYBRID_ARMS,
}
BENCHMARKS = {
    "predictive-mppi": ("predictive_mppi", "francis2023_blind_corner"),
    "prediction-grid": ("prediction_planner", "classic_urban_crossing_medium"),
    "hybrid-route-grid": (HYBRID_ARMS[0], "classic_urban_crossing_medium"),
}
THREAD_VARS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "NUMBA_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)
ROW_FIELDS = (
    "scenario_id",
    "seed",
    "algo",
    "horizon",
    "steps",
    "outcome",
    "status",
    "termination_reason",
    "metrics",
    "metric_values",
    "safety_predicates",
)
TRACE_FIELDS = (
    "simulation_step_trace",
    "planner_decision_trace",
    "robot_force_samples",
)


def evidence(row: dict) -> dict:
    """Hash the outcome, metrics, and all three captured trace streams."""
    metadata = row["algorithm_metadata"]
    streams = {field: metadata[field] for field in TRACE_FIELDS}
    if not all(streams.values()) or not streams["simulation_step_trace"]["steps"]:
        raise RuntimeError("Episode evidence is missing a trace or force stream")
    normalized = {field: row[field] for field in ROW_FIELDS}
    normalized["traces"] = streams
    ledger = dict(row["event_ledger"])
    ledger.pop("software_commit", None)
    normalized["event_ledger"] = ledger
    encoded = json.dumps(normalized, sort_keys=True, separators=(",", ":"))
    return {
        "scenario": row["scenario_id"],
        "outcome": row["outcome"],
        "steps": row["steps"],
        "sha256": hashlib.sha256(encoded.encode()).hexdigest(),
        "wall_seconds": row["wall_time_sec"],
    }


def checked_rows(path, summary, selected, expected_source, benchmark):
    """Read the exact episode set from a successful native batch."""
    if summary["written"] != len(selected) or summary["successful_jobs"] != len(
        selected
    ):
        raise RuntimeError("Incomplete episode coverage")
    with path.open() as stream:
        rows = [json.loads(line) for line in stream]
    if sorted(row["scenario_id"] for row in rows) != selected:
        raise RuntimeError("Unexpected episode identities")
    for row in rows:
        if row["git_hash"] != expected_source:
            raise RuntimeError("Unexpected runtime source")
        metadata = row["algorithm_metadata"]
        prediction = metadata.get("foresight_prediction") or {}
        if metadata.get("status") != "ok" or prediction.get("fallback_used") is True:
            raise RuntimeError("Non-native or failed runtime")
        if not benchmark and row["horizon"] > 20:
            raise RuntimeError("Unexpected smoke horizon")
    return rows


def acquire(args: argparse.Namespace) -> None:
    """Run the canonical map runner inside the selected checkout."""
    import torch

    from robot_sf.benchmark.camera_ready._config import (
        _load_campaign_scenarios,
        _scenario_with_kinematics,
        load_campaign_config,
    )
    from robot_sf.benchmark.camera_ready._summaries import (
        _scenario_family_from_scenario,
    )
    from robot_sf.benchmark.camera_ready.campaign import (
        DEFAULT_EPISODE_SCHEMA_PATH,
        _resolve_arm_safety_wrapper,
    )
    from robot_sf.benchmark.map_runner.map_runner import run_map_batch
    from robot_sf.benchmark.seed_bands import DEV_SEEDS

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    root = Path.cwd()
    cfg = load_campaign_config(root / MATRIX, repository_root=root)
    all_scenarios = {row["name"]: row for row in _load_campaign_scenarios(cfg, root)}
    reps = {}
    for name in sorted(all_scenarios):
        reps.setdefault(_scenario_family_from_scenario(all_scenarios[name]), name)
    # Cover the authored family taxonomy plus the original benchmark map.
    arm, named = BENCHMARKS[args.component]
    if args.benchmark:
        selected, arms = [named], [arm]
    else:
        selected = sorted({*reps.values(), named})
        arms = COMPONENTS[args.component]
    output = {
        "families": reps,
        "workers": args.workers,
        "benchmark": args.benchmark,
        "rows": {},
    }
    expected_source = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], text=True
    ).strip()
    for arm in arms:
        planner = next(spec for spec in cfg.planners if spec.key == arm)
        scenarios = []
        for name in selected:
            scenario = _scenario_with_kinematics(
                all_scenarios[name],
                kinematics="differential_drive",
                holonomic_command_mode=cfg.holonomic_command_mode,
            )
            scenario["seeds"] = [DEV_SEEDS[0]]
            if not args.benchmark:
                # This is a bounded diagnostic episode, with no release schedule claim.
                scenario["simulation_config"]["max_episode_steps"] = 20
                scenario["metadata"].pop("scenario_horizon", None)
                scenario["metadata"]["campaign_horizon"] = {"mode": "fixed"}
            scenarios.append(scenario)
        path = args.output / f"{arm}.jsonl"
        elapsed = time.perf_counter()
        summary = run_map_batch(
            scenarios,
            path,
            root / DEFAULT_EPISODE_SCHEMA_PATH,
            scenario_path=root / "scoped_scenarios.json",
            provenance_scenario_path=cfg.scenario_matrix_path,
            horizon=planner.horizon_override or cfg.horizon or 0,
            dt=planner.dt_override or cfg.dt or 0.0,
            record_forces=True,
            record_planner_decision_trace=True,
            record_simulation_step_trace=True,
            algo=planner.algo,
            algo_config_path=str(planner.algo_config_path)
            if planner.algo_config_path
            else None,
            benchmark_profile=planner.benchmark_profile,
            socnav_missing_prereq_policy="fail-fast",
            adapter_impact_eval=planner.adapter_impact_eval,
            observation_mode=planner.observation_mode or cfg.observation_mode,
            observation_noise=cfg.observation_noise,
            safety_wrapper=_resolve_arm_safety_wrapper(cfg=cfg, planner=planner),
            workers=args.workers,
            resume=False,
        )
        rows = checked_rows(path, summary, selected, expected_source, args.benchmark)
        output["rows"][arm] = {
            "batch_wall_seconds": time.perf_counter() - elapsed,
            "episodes": sorted(map(evidence, rows), key=lambda row: row["scenario"]),
        }
    output["source"] = expected_source
    (args.output / "summary.json").write_text(json.dumps(output, indent=2) + "\n")


def compare(args: argparse.Namespace) -> None:
    """Check baseline versus candidate and repeat at a second worker count."""
    reports = [
        json.loads((folder / "summary.json").read_text()) for folder in args.inputs
    ]
    reference = reports[0]
    for report in reports[1:]:
        if (
            report["families"] != reference["families"]
            or report["rows"].keys() != reference["rows"].keys()
        ):
            raise SystemExit("Unequal scenario families or arm coverage")
        for arm, runs in reference["rows"].items():
            expected = {row["scenario"]: row["sha256"] for row in runs["episodes"]}
            actual = {
                row["scenario"]: row["sha256"]
                for row in report["rows"][arm]["episodes"]
            }
            mismatched = sorted(
                key
                for key in expected.keys() | actual.keys()
                if expected.get(key) != actual.get(key)
            )
            if mismatched:
                raise SystemExit(
                    f"Deterministic episode bytes differ for {arm}: {mismatched}"
                )
    print(json.dumps({"byte_identical": True, "runs": reports}, indent=2))


def main() -> None:
    """Acquire one side or compare previously completed acquisitions."""
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    capture = subparsers.add_parser("acquire")
    capture.add_argument("component", choices=COMPONENTS)
    capture.add_argument("output", type=Path)
    capture.add_argument("--workers", type=int, choices=range(1, 9), required=True)
    capture.add_argument("--benchmark", action="store_true")
    comparison = subparsers.add_parser("compare")
    comparison.add_argument("inputs", type=Path, nargs="+")
    args = parser.parse_args()
    if args.command == "compare":
        if len(args.inputs) < 2:
            parser.error("compare requires two or more acquisitions")
        compare(args)
    else:
        if any(os.environ.get(key) != "1" for key in THREAD_VARS):
            parser.error(
                "set each native thread-pool environment variable to 1 before Python"
            )
        args.output.mkdir(parents=True, exist_ok=False)
        acquire(args)


if __name__ == "__main__":
    main()
