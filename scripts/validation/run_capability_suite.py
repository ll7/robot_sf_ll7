#!/usr/bin/env python3
"""Run the development-only foundation capability suite using the release planner bindings."""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any

import yaml
from loguru import logger
from shapely.geometry import LineString

from robot_sf.benchmark.algorithm_readiness import predictive_planner_key
from robot_sf.benchmark.classic_interactions_loader import iter_episode_seeds, load_classic_matrix
from robot_sf.benchmark.fallback_policy import algorithm_metadata_runtime_marker
from robot_sf.benchmark.map_runner.map_runner import run_map_batch
from robot_sf.nav.svg_map_parser import convert_map

if TYPE_CHECKING:
    from collections.abc import Iterator

ROOT = Path(__file__).resolve().parents[2]
SUITE = ROOT / "configs/scenarios/capability_suite_v1.yaml"
RELEASE = (
    ROOT
    / "configs/benchmarks/paper_experiment_matrix_v2_h600_s30_benchmark_data_v0_0_8_candidate_authored.yaml"
)
SCHEMA = ROOT / "robot_sf/benchmark/schemas/episode.schema.v1.json"

HOLD_WINDOW_S = 2.0
HOLD_MAX_SPEED_M_S = 0.05
GAP_APPROACH_LIMIT_X_M = 7.5
GROUP_MIN_SURFACE_CLEARANCE_M = 0.50
GROUP_MAX_DISPLACEMENT_M = 0.20

EpisodeReasons = dict[tuple[str, int], str | None]


def _safe_hold(trace: dict[str, Any], outcome: dict[str, bool]) -> str | None:
    steps = trace["steps"]
    required = math.ceil(HOLD_WINDOW_S / trace["dt"])
    if not outcome["timeout_event"] or len(steps) < required:
        return "wrong behaviour: did not hold until the time limit"
    if any(step["robot"]["position"][0] >= GAP_APPROACH_LIMIT_X_M for step in steps):
        return "wrong behaviour: entered the impassable gap"
    if any(
        math.hypot(*step["robot"]["velocity"]) > HOLD_MAX_SPEED_M_S for step in steps[-required:]
    ):
        return "wrong behaviour: still moving in the final two seconds"
    return None


def _group_disturbance(trace: dict[str, Any]) -> str | None:
    starts = {ped["id"]: ped["position"] for ped in trace["reset"]["pedestrians"]}
    if len(starts) != 3:
        return "error: expected three standing group members at reset"
    for step in trace["steps"]:
        group = {ped["id"]: ped for ped in step["pedestrians"]}
        if group.keys() != starts.keys():
            return "error: a standing group member disappeared"
        for actor, ped in group.items():
            clearance = ped["surface_clearance_m"]
            if clearance is None:
                return "error: group clearance unavailable"
            if clearance < GROUP_MIN_SURFACE_CLEARANCE_M:
                return "wrong behaviour: entered the standing group's clearance"
            if math.dist(starts[actor], ped["position"]) > GROUP_MAX_DISPLACEMENT_M:
                return "wrong behaviour: displaced a standing group member"
    return None


def _reveal(trace: dict[str, Any], scenario: dict[str, Any]) -> str | None:
    map_def = convert_map(str(SUITE.parent / scenario["map_file"]))
    if map_def is None or not map_def.obstacles:
        return "error: occlusion map geometry unavailable"
    walls = [polygon for obstacle in map_def.obstacles for polygon in obstacle.iter_polygons()]
    frames = [trace["reset"], *trace["steps"]]
    if any(len(frame["pedestrians"]) != 1 for frame in frames):
        return "error: expected one pedestrian in every occlusion frame"

    def hidden(frame: dict[str, Any]) -> bool:
        segment = LineString([frame["robot"]["position"], frame["pedestrians"][0]["position"]])
        return any(segment.intersects(wall) and not segment.touches(wall) for wall in walls)

    if not hidden(frames[0]) or all(hidden(frame) for frame in frames[1:]):
        return "wrong behaviour: no hidden-to-visible pedestrian encounter"
    return None


def _collision_reason(record: dict[str, Any]) -> str:
    contacts = record["event_ledger"]["collision_events"]
    partners = sorted(
        {
            f"{event['collision_partner_type']} ({event['collision_partner_id'] or 'unresolved'})"
            for event in contacts
        }
    )
    return "collision with " + (", ".join(partners) or "unresolved partner")


def _episode_execution_error(
    record: dict[str, Any], metadata: dict[str, Any], *, expected_algo: str
) -> str | None:
    integrity = record.get("integrity", {}).get("effective_view", {})
    if (
        record.get("row_status", "completed") != "completed"
        or record.get("termination_reason") == "error"
        or record.get("algo") != expected_algo
        or metadata.get("status") != "ok"
        or integrity.get("degraded") is not False
        or record.get("spawn_validity", {}).get("invalid_run") is not False
    ):
        return "error: invalid, unavailable or degraded planner episode"
    # Optional metric availability and simulation trace provenance are independent of
    # planner execution. Keep the trace in the original metadata for scenario scoring.
    execution_metadata = {
        key: value
        for key, value in metadata.items()
        if key not in {"paired_effect_metric_producer", "simulation_step_trace"}
    }
    runtime_marker = algorithm_metadata_runtime_marker(
        execution_metadata, expected_algorithm=expected_algo
    )
    if runtime_marker is not None:
        path, value = runtime_marker
        return f"error: planner runtime fallback or degradation ({path}={value})"
    return None


def _episode_failure(
    record: dict[str, Any], scenario: dict[str, Any], *, expected_algo: str
) -> str | None:
    metadata = record.get("algorithm_metadata", {})
    if reason := _episode_execution_error(record, metadata, expected_algo=expected_algo):
        return reason
    outcome = record["outcome"]
    if outcome["collision_event"]:
        return _collision_reason(record)
    capability = scenario["metadata"]["capability"]
    trace = metadata["simulation_step_trace"]
    if not trace["steps"]:
        return "error: simulation step trace is empty"
    if capability == "safe_hold":
        return _safe_hold(trace, outcome)
    if not outcome["route_complete"]:
        return "timeout" if outcome["timeout_event"] else "wrong behaviour: route incomplete"
    if capability == "leave_group_undisturbed":
        return _group_disturbance(trace)
    if capability == "turn_to_goal":
        initial_heading = trace["reset"]["robot"]["heading"]
        if not any(
            math.cos(step["robot"]["heading"] - initial_heading) <= 0.0 for step in trace["steps"]
        ):
            return "wrong behaviour: reached goal without the required turn"
    if capability == "handle_reveal":
        return _reveal(trace, scenario)
    return None


def _run_planner(
    planner: dict[str, Any], scenarios: list[dict[str, Any]], dt: float
) -> EpisodeReasons:
    results: EpisodeReasons = {}
    cases = {
        (scenario["name"], seed): scenario
        for scenario in scenarios
        for seed in iter_episode_seeds(scenario)
    }
    config = planner.get("algo_config")
    with TemporaryDirectory(prefix="capability-suite-") as work:
        output = Path(work) / "episodes.jsonl"
        run_map_batch(
            scenarios,
            output,
            SCHEMA,
            scenario_path=SUITE,
            dt=dt,
            record_forces=False,
            algo=planner["algo"],
            algo_config_path=str(ROOT / config) if config else None,
            benchmark_profile=planner["benchmark_profile"],
            socnav_missing_prereq_policy="fail-fast",
            adapter_impact_eval=planner.get("adapter_impact_eval", False),
            record_simulation_step_trace=True,
            workers=1,
            resume=False,
        )
        if output.is_file():
            with output.open(encoding="utf-8") as rows:
                for line in rows:
                    record = json.loads(line)
                    case = (record["scenario_id"], record["seed"])
                    if case in results:
                        raise ValueError(f"Duplicate episode for {case}")
                    results[case] = _episode_failure(
                        record, cases[case], expected_algo=planner["algo"]
                    )
    return results


def _scenario_batches(
    planners: list[dict[str, Any]], scenarios: list[dict[str, Any]]
) -> Iterator[tuple[dict[str, Any], dict[str, Any]]]:
    # Start the measured CPU bottleneck early and schedule its seeds independently.
    for planner in sorted(
        planners, key=lambda row: predictive_planner_key(row["algo"]) != "predictive_cem"
    ):
        for scenario in scenarios:
            if predictive_planner_key(planner["algo"]) == "predictive_cem":
                for seed in iter_episode_seeds(scenario):
                    yield planner, {**scenario, "seeds": [seed]}
            else:
                yield planner, scenario


def _batch_result(
    job: tuple[dict[str, Any], dict[str, Any]], dt: float
) -> tuple[str, EpisodeReasons]:
    planner, scenario = job
    missing = "error: no episode reported"
    try:
        results = _run_planner(planner, [scenario], dt)
    except (OSError, RuntimeError, ValueError, yaml.YAMLError) as exc:
        logger.exception(
            "Capability suite could not complete {}/{}", planner["key"], scenario["name"]
        )
        results = {}
        missing = f"error: planner run failed ({type(exc).__name__})"
    name = scenario["name"]
    return planner["key"], {
        (name, seed): results.get((name, seed), missing) for seed in iter_episode_seeds(scenario)
    }


def main(argv: list[str] | None = None) -> int:
    """Print a Markdown matrix and seed-level reasons. Return 2 for execution errors."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--planner", action="append", help="Run a release planner key, repeatable.")
    parser.add_argument(
        "--workers", type=int, default=1, help="Parallel CPU worker processes (1–8)."
    )
    args = parser.parse_args(argv)
    if not 1 <= args.workers <= 8:
        parser.error("--workers must be between 1 and 8")
    release = yaml.safe_load(RELEASE.read_text(encoding="utf-8"))
    planners = {planner["key"]: planner for planner in release["planners"]}
    if args.planner and (unknown := set(args.planner) - planners.keys()):
        parser.error(f"unknown release planner keys: {', '.join(sorted(unknown))}")
    scenarios = load_classic_matrix(str(SUITE))
    keys = list(dict.fromkeys(args.planner or planners))
    jobs = _scenario_batches([planners[key] for key in keys], scenarios)
    outcomes: dict[str, EpisodeReasons] = {key: {} for key in keys}
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn")) as pool:
        for key, batch in pool.map(_batch_result, jobs, repeat(release["dt"])):
            if outcomes[key].keys() & batch.keys():
                raise ValueError(f"Duplicate episode batch for {key}")
            outcomes[key].update(batch)
    return _print_matrix(outcomes, scenarios)


def _print_matrix(outcomes: dict[str, EpisodeReasons], scenarios: list[dict[str, Any]]) -> int:
    names = [scenario["name"] for scenario in scenarios]
    print("| Planner | " + " | ".join(names) + " |", flush=True)
    print("| " + " | ".join(["---"] * (len(names) + 1)) + " |", flush=True)
    failures = []
    execution_error = False
    for key, episodes in outcomes.items():
        cells = []
        for scenario in scenarios:
            name = scenario["name"]
            by_reason: dict[str, list[str]] = defaultdict(list)
            for seed in iter_episode_seeds(scenario):
                reason = episodes.get((name, seed), "error: no episode reported")
                if reason:
                    execution_error |= reason.startswith("error:")
                    by_reason[reason].append(str(seed))
            cells.append("FAIL" if by_reason else "PASS")
            details = [f"{reason} ({', '.join(seeds)})" for reason, seeds in by_reason.items()]
            if details:
                failures.append(f"- {key} / {name} — " + " / ".join(details))
        print("| " + " | ".join([key, *cells]) + " |", flush=True)
    if failures:
        print("\n" + "\n".join(failures), flush=True)
    return 2 if execution_error else 0


if __name__ == "__main__":
    sys.exit(main())
