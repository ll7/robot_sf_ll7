#!/usr/bin/env python3
"""Build, execute and verify the opt-in matched continuous hybrid-v4 campaign."""

from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import re
import subprocess
import sys
import time
from collections import defaultdict
from copy import deepcopy
from pathlib import Path

import yaml

from robot_sf.common.robot_defaults import DEFAULT_ROBOT_RADIUS
from tests.validation import issue_10536_hybrid_aids as reviewed

ROOT = reviewed.ROOT
CONFIG = Path("configs/benchmarks/issue_10536_hybrid_aids_v1.yaml")
CAMPAIGN_ID = "issue_10536_hybrid_aids_v1"
CHECKSUMS = "SHA256SUMS.json"
THREAD_VARS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMBA_NUM_THREADS",
)
require = reviewed.require


def _yaml(path: Path) -> dict:
    return yaml.safe_load(path.read_text())


def _write_yaml(path: Path, payload: dict) -> None:
    path.write_text(yaml.safe_dump(payload, sort_keys=False))


def _write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n")


def load_plan() -> dict:
    """Load the versioned plan and verify the reviewed source inputs."""
    plan = _yaml(ROOT / CONFIG)
    require(plan["schema"] == "robot_sf.issue_10536_hybrid_aids.v1", "Unexpected plan schema")
    for relative, expected in plan["input_sha256"].items():
        path = (ROOT / relative).resolve()
        require(path.is_relative_to(ROOT) and path.is_file(), f"Missing pinned input: {relative}")
        require(reviewed.digest(path) == expected, f"Pinned input changed: {relative}")
    require(plan["arms"] == reviewed.ARMS, "Named switches differ from reviewed diagnostics")
    require(plan["historical_exposure"] == {"steps": 30, "dt_s": 0.1}, "Eligibility rule changed")
    resources = plan["resources"]
    require(
        1 <= resources["workers"] <= 8
        and resources["cpus"] == resources["workers"]
        and resources["threads_per_worker"] == 1,
        "Invalid worker, CPU or thread cap",
    )
    return plan


def _roster(plan: dict) -> tuple[dict, list[dict], dict]:
    study, _, matrix = reviewed.load_study()
    seeds = plan["development_seeds"]
    require(
        all(type(seed) is int for seed in seeds) and seeds == study["seeds"],
        "Expected the 30 reviewed development identities",
    )
    require(plan["retained_groups"] == ["static_constriction", "portal"], "Wrong source groups")
    groups = {name: list(study["groups"][name]) for name in plan["retained_groups"]}
    retained = set(groups["static_constriction"]) | set(groups["portal"])
    names = [cell["name"] for cell in plan["added_cells"]]
    require(
        len(set(names)) == len(names) and not (set(names) & set().union(*study["groups"].values())),
        "Unexpected or duplicate confinement cell",
    )
    scenarios = [item for item in matrix["scenarios"] if item["name"] in retained]
    original_schedule = _yaml(ROOT / study["horizon"]["schedule"])
    schedule = {name: original_schedule["scenarios"][name] for name in retained}
    settings = {
        "goal_completion_policy": "goal_zone_entry_v1",
        "social_force_kernel_version": "wrapped_v2",
        "robot_goal_sampling_policy": "footprint_clearance_v1",
    }
    sources = {}
    for extra in plan["added_cells"]:
        name = extra["name"]
        source = extra["source"]
        require(
            source in plan["input_sha256"] and extra["map_file"] in plan["input_sha256"],
            "Unpinned confinement input",
        )
        if source not in sources:
            sources[source] = {row["name"]: row for row in _yaml(ROOT / source)["scenarios"]}
        item = deepcopy(sources[source][name])
        item.pop("map_id", None)
        item["map_file"] = extra["map_file"]
        item["seeds"] = list(seeds)
        # Keep authored geometry, dynamics and budget. Apply the same study policies.
        item["simulation_config"].update(settings)
        budget = item["simulation_config"]["max_episode_steps"]
        schedule[name] = original_schedule["scenarios"].get(
            name, {"recommended_horizon_steps": budget, "status": "authored"}
        )
        require(schedule[name]["recommended_horizon_steps"] == budget, "Authored horizon mismatch")
        scenarios.append(item)
    groups["static_constriction"].extend(names)
    cells = {item["name"] for item in scenarios}
    counts = {
        "cells": len(cells),
        "identities_per_cell": len(seeds),
        "rows_per_arm": len(cells) * len(seeds),
        "rows": len(cells) * len(seeds) * len(reviewed.ARMS),
    }
    require(
        len(scenarios) == len(cells) and counts == plan["inventory"], "Campaign inventory drift"
    )
    require(
        counts == {"cells": 18, "identities_per_cell": 30, "rows_per_arm": 540, "rows": 2160},
        "Expected the complete 18-cell, 2,160-row inventory",
    )
    study["groups"] = groups
    study["horizon"]["selected_budgets"] = {
        name: values["recommended_horizon_steps"] for name, values in schedule.items()
    }
    return study, scenarios, {"schema_version": 1, "scenarios": schedule}


def prepare(output: Path, plan: dict, *, pilot: bool) -> tuple[dict, list[dict]]:
    """Reuse the reviewed arms, then bind the corrected confinement-only matrix."""
    study, matrix, schedule = _roster(plan)
    if pilot:
        cell, seed = plan["pilot"]["cell"], plan["pilot"]["seed"]
        require(
            cell in {item["name"] for item in matrix} and seed in study["seeds"], "Invalid pilot"
        )
        matrix = [item for item in matrix if item["name"] == cell]
        matrix[0]["seeds"] = [seed]
        study.update(groups={"pilot": [cell]}, seeds=[seed])
        schedule["scenarios"] = {cell: schedule["scenarios"][cell]}
    output = output.resolve()
    workers = plan["pilot"]["workers"] if pilot else plan["resources"]["workers"]
    reviewed.prepare(output, workers=workers)
    maps = {}
    for row in matrix:
        svg = (ROOT / row["map_file"]).resolve()
        require(svg.is_relative_to(ROOT / "maps") and svg.is_file(), "Missing scenario map")
        maps[row["name"]] = reviewed.digest(svg)
        row["map_file"] = str(svg)
    _write_json(output / "map_hashes.json", maps)
    _write_yaml(output / "scenarios.yaml", {"scenarios": matrix})
    horizon_file = output / "horizons.yaml"
    _write_yaml(horizon_file, schedule)
    campaign_file = output / "campaign.yaml"
    campaign = _yaml(campaign_file)
    campaign.update(
        name=CAMPAIGN_ID,
        seed_policy={"mode": "fixed-list", "seeds": study["seeds"]},
        scenario_horizons=str(horizon_file),
        scenario_horizons_sha256=reviewed.digest(horizon_file),
        bootstrap_seed=study["seeds"][0],
        record_simulation_step_trace=pilot,
        record_planner_decision_trace=pilot,
    )
    campaign["snqi_contract"]["calibration_seed"] = study["seeds"][0]
    _write_yaml(campaign_file, campaign)
    return study, matrix


def resolved_configs(inputs: Path, matrix: list[dict]) -> dict:
    """Verify baseline parity and each singleton intervention for every authored cell."""
    from robot_sf.benchmark.map_runner_policies.map_runner_policy_resolution import (
        _resolve_policy_search_candidate_runtime,
    )

    def resolve(path: str, scenario: dict) -> dict:
        return _resolve_policy_search_candidate_runtime(
            default_algo="hybrid_rule_local_planner",
            algo_config_path=path,
            scenario=scenario,
            config_root=ROOT,
        )[1]

    arms = _yaml(inputs / "campaign.yaml")["planners"]
    require([arm["key"] for arm in arms] == list(reviewed.ARMS), "Prepared arm roster mismatch")
    configs = {}
    for scenario in matrix:
        full = resolve(str(reviewed.CANDIDATE), scenario)
        actual = {arm["key"]: resolve(arm["algo_config"], scenario) for arm in arms}
        for arm, switches in reviewed.ARMS.items():
            require(
                all(key in full and full[key] != value for key, value in switches.items())
                and actual[arm] == full | switches,
                f"Resolved baseline or intervention mismatch in {arm}",
            )
        configs[scenario["name"]] = actual
    return configs


def _check_execution(row: dict, effective: dict) -> None:
    from robot_sf.benchmark.fallback_policy import runtime_fallback_or_degraded_marker

    meta = row["algorithm_metadata"]
    binding = meta["planner_kinematics"]
    require(
        meta.get("status") == "ok"
        and binding.get("execution_mode") == "adapter"
        and binding.get("adapter_name") == "HybridRuleLocalPlannerAdapter"
        and meta["planner_runtime"].get("fallback_count") == 0,
        "Invalid adapter execution or fallback count",
    )
    examined = {
        key: value
        for key, value in meta.items()
        if key not in {"simulation_step_trace", "paired_effect_metric_producer"}
    }
    require(
        runtime_fallback_or_degraded_marker(
            examined, expected_algorithm="hybrid_rule_local_planner"
        )
        is None
        and not row.get("integrity", {}).get("effective_view", {}).get("degraded", False),
        "Fallback or degraded episode",
    )
    require(meta.get("config") == effective, "Applied baseline or intervention mismatch")


def _check_outcome(row: dict, budget: int) -> None:
    endpoint = {
        "success": "route_complete",
        "collision": "collision_event",
        "max_steps": "timeout_event",
    }
    outcomes = row["outcome"]
    require(
        type(row["steps"]) is int
        and 0 < row["steps"] <= budget == row["effective_budget_steps"]
        and all(type(outcomes.get(key)) is bool for key in endpoint.values())
        and sum(outcomes[key] for key in endpoint.values()) == 1
        and row["termination_reason"] in endpoint
        and outcomes[endpoint[row["termination_reason"]]],
        "Invalid horizon, steps or endpoint",
    )
    stall = row["metrics"]["stalled_time"]
    require(
        type(stall) in (float, int) and math.isfinite(stall) and 0 <= stall,
        "Missing or invalid stalled-time metric",
    )


def _check_scenario_and_physics(row: dict, scenario: dict, *, dt: float, budget: int) -> None:
    from robot_sf.benchmark.map_runner.map_runner_identity import (
        _scenario_with_episode_seed_defaults,
    )
    from robot_sf.robot.differential_drive import DifferentialDriveRobot

    authored = _scenario_with_episode_seed_defaults(scenario, seed=row["seed"])
    authored.pop("seeds")
    authored.pop("map_file")  # The selected map is bound by its digest.
    authored["robot_config"]["type"] = "differential_drive"
    authored["simulation_config"]["max_episode_steps"] = budget

    # The canonical runner adds these record fields to the applied scenario.
    run_fields = {
        "algo",
        "algo_config_hash",
        "id",
        "map_file",
        "observation_level",
        "observation_mode",
        "record_forces",
        "record_planner_decision_trace",
        "record_simulation_step_trace",
        "run_dt",
        "run_horizon",
    }
    applied = {key: value for key, value in row["scenario_params"].items() if key not in run_fields}
    applied["metadata"] = {
        key: value for key, value in applied["metadata"].items() if key != "scenario_horizon"
    }
    require(applied == authored, "Applied scenario settings mismatch")

    physics = row["effective_physics"]
    require(
        physics["integration"]["dt_s"] == dt
        and physics["robot_kinematics"] == DifferentialDriveRobot.__name__
        and physics["clearance_definition"]["robot_radius_m"]
        == authored["robot_config"].get("radius", DEFAULT_ROBOT_RADIUS)
        and physics["pedestrian_contact_law"]["social_kernel"]["kernel_version"]
        == authored["simulation_config"]["social_force_kernel_version"],
        "Applied physics settings mismatch",
    )


def collect(run: Path, inputs: Path, study: dict, matrix: list[dict], sha: str) -> dict:
    """Admit only complete pairs with matching map, budget, plant and applied switches."""
    manifest = json.loads((run / "campaign_manifest.json").read_text())
    require(
        manifest["git"]["commit"] == sha and bool(manifest.get("finished_at_utc")),
        "Incomplete campaign or mismatched execution source",
    )
    configs = resolved_configs(inputs, matrix)
    hashes = json.loads((inputs / "map_hashes.json").read_text())
    require(
        hashes == {row["name"]: reviewed.digest(Path(row["map_file"])) for row in matrix},
        "Prepared map census mismatch",
    )
    scenarios = {row["name"]: row for row in matrix}
    expected = {(cell, seed) for cell in scenarios for seed in study["seeds"]}
    runs = run / "runs"
    streams = {arm: runs / f"{arm}__differential_drive" / "episodes.jsonl" for arm in reviewed.ARMS}
    require(
        set(runs.glob("*/episodes.jsonl")) == set(streams.values()),
        "Unexpected episode stream census",
    )
    records = {}
    for arm, path in streams.items():
        slots = {}
        for row in reviewed._rows(path):
            cell, seed = identity = (row["scenario_id"], row["seed"])
            require(
                type(seed) is int and identity in expected and identity not in slots,
                "Unexpected or duplicate episode slot",
            )
            map_identity = row["selected_map_identity"]
            require(
                row["git_hash"] == sha
                and map_identity["status"] == "available"
                and map_identity["sha256"] == hashes[cell],
                "Episode source or map digest mismatch",
            )
            budget = study["horizon"]["selected_budgets"][cell]
            _check_scenario_and_physics(row, scenarios[cell], dt=study["dt"], budget=budget)
            _check_execution(row, configs[cell][arm])
            _check_outcome(row, budget)
            slots[identity] = row
        require(set(slots) == expected, f"Incomplete paired inventory in {arm}")
        records[arm] = slots
    reviewed._validate_pairs(records, expected)
    return records


def recovery_exposure(rows: list[dict], window: dict, stalled: list[float] | None) -> list[dict]:
    """Summarize early endings and eligible cumulative low-speed observations by reason."""
    if stalled is not None:
        require(len(stalled) == len(rows), "Stalled-time and trace inventory mismatch")
    groups = defaultdict(list)
    for index, row in enumerate(rows):
        steps, budget = row["steps"], row["effective_budget_steps"]
        seconds = None if stalled is None else stalled[index]
        require(
            seconds is None or 0 <= seconds <= steps * window["dt_s"] + 1e-9,
            "Stalled time exceeds observed exposure",
        )
        if steps < budget:
            groups[row["termination_reason"]].append((steps, budget, seconds))
    result = []
    min_steps = window["steps"]
    threshold = min_steps * window["dt_s"]
    for reason, members in sorted(groups.items()):
        eligible = [(steps, seconds) for steps, _, seconds in members if steps >= min_steps]
        hits = None if stalled is None else sum(seconds >= threshold for _, seconds in eligible)
        result.append(
            {
                "termination_reason": reason,
                "episodes": len(members),
                "eligible_episodes": len(eligible),
                "ended_before_window": len(members) - len(eligible),
                "lost_window_steps": sum(
                    max(0, min(budget, min_steps) - steps) for steps, budget, _ in members
                ),
                "observed_steps": sum(steps for steps, _, _ in members),
                "lost_budget_steps": sum(budget - steps for steps, budget, _ in members),
                "stalled_eligible_episodes": hits,
                "eligible_stall_fraction": hits / len(eligible)
                if hits is not None and eligible
                else None,
            }
        )
    return result


def historical(plan: dict, raw_root: Path | None) -> dict:
    """Use the archived guard-off episodes without acquiring guard/escape runs."""
    from hashlib import sha256

    study, _, _ = reviewed.load_study()
    overall = reviewed.historical_exposure(study)
    # Verify complete producer files, their line identities and execution with the reviewed reader.
    if raw_root is not None:
        reviewed.historical_stalls(raw_root)
    by_arm = defaultdict(list)
    with gzip.open(reviewed.PACKET / "evidence/episodes.jsonl.gz", "rt") as stream:
        for line in stream:
            row = json.loads(line)
            if row["planner_key"] in {"G0E0", "G0E1"}:
                by_arm[row["planner_key"]].append(row)
    result = {}
    for arm, rows in sorted(by_arm.items()):
        stalled = None
        if raw_root is not None:
            relative = rows[0]["source_path"]
            require(all(row["source_path"] == relative for row in rows), "Mixed historical files")
            compact = {row["source_line"]: row for row in rows}
            values = {}
            with (raw_root / relative).open("rb") as stream:
                for number, line in enumerate(stream, 1):
                    if number in compact:
                        require(
                            sha256(line).hexdigest() == compact[number]["source_line_sha256"],
                            "Historical raw line changed after verification",
                        )
                        values[number] = json.loads(line)["metrics"]["stalled_time"]
            require(values.keys() == compact.keys(), "Historical trace census mismatch")
            stalled = [values[row["source_line"]] for row in rows]
        result[arm] = recovery_exposure(rows, plan["historical_exposure"], stalled)
    return {
        "status": "verified_raw" if raw_root is not None else "stall_count_unavailable",
        "window": plan["historical_exposure"],
        "compact_sha256": reviewed.digest(reviewed.PACKET / "evidence/episodes.jsonl.gz"),
        "producer_inventory_sha256": reviewed.digest(
            reviewed.PACKET / "provenance/producer_files.json"
        ),
        "overall_exposure": overall,
        "guard_off_early_endings": result,
    }


def _checksums(output: Path) -> dict:
    files = {}
    for path in sorted(output.rglob("*")):
        require(not path.is_symlink(), "Unexpected symlink in durable output")
        if path.is_file() and path != output / CHECKSUMS:
            files[path.relative_to(output).as_posix()] = reviewed.digest(path)
    require("result.json" in files, "Missing completed result")
    return files


def seal(output: Path) -> None:
    """Write a completion inventory only after all result files are closed."""
    require(not (output / CHECKSUMS).exists(), "Already sealed")
    _write_json(output / CHECKSUMS, _checksums(output))


def verify(output: Path) -> int:
    """Read back every durable payload and refuse missing, extra or changed files."""
    require(not (output / CHECKSUMS).is_symlink(), "Unexpected checksum symlink")
    expected = json.loads((output / CHECKSUMS).read_text())
    require(expected == _checksums(output), "Durable checksum or file census mismatch")
    return len(expected)


def _assert_source(sha: str) -> None:
    def git(*args: str) -> str:
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()

    require(
        re.fullmatch(r"[a-f0-9]{40}", sha) is not None and git("rev-parse", "HEAD") == sha,
        "Execution source is not the committed requested SHA",
    )
    require(
        not git("status", "--porcelain", "--untracked-files=all"), "Execution checkout is dirty"
    )


def _run_stage(inputs: Path, output: Path, scratch: Path, stage: str) -> float:
    # Let the standard runner handle scenarios, adapter selection, budgets and episode output.
    # Its verbose streams may expose machine paths, so the public-safe stage record keeps the exit.
    env_keys = {"PATH", "HOME", "LANG", "LC_ALL"}
    env = {key: value for key, value in os.environ.items() if key in env_keys}
    env.update(dict.fromkeys(THREAD_VARS, "1"))
    env.update(
        PYTHONPATH=os.pathsep.join(map(str, (ROOT, ROOT / "fast-pysf"))),
        TMPDIR=str(scratch),
        XDG_CACHE_HOME=str(scratch / "cache"),
        MPLCONFIGDIR=str(scratch / "matplotlib"),
        WANDB_MODE="disabled",
        PYTHONDONTWRITEBYTECODE="1",
    )
    started = time.monotonic()
    status = subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.tools.run_camera_ready_benchmark",
            "--config",
            str(inputs / "campaign.yaml"),
            "--output-root",
            str(output),
            "--campaign-id",
            CAMPAIGN_ID,
            "--skip-publication-bundle",
            "--mode",
            stage,
        ],
        cwd=ROOT,
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    ).returncode
    require(status == 0, f"Canonical campaign {stage} exited {status}")
    return time.monotonic() - started


def execute(output: Path, scratch: Path, plan: dict, *, sha: str, pilot: bool) -> None:
    """Run the canonical campaign, admit the inventory, and seal the durable result."""
    _assert_source(sha)
    require(scratch.is_dir() and not (scratch.stat().st_mode & 0o077), "Scratch must be private")
    require(
        not output.resolve().is_relative_to(ROOT)
        and not output.resolve().is_relative_to(scratch.resolve()),
        "Results must live outside the checkout and job scratch",
    )
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    inputs = output / "inputs"
    study, matrix = prepare(inputs, plan, pilot=pilot)
    resolved_configs(inputs, matrix)
    preflight_s = _run_stage(inputs, output / "preflight", scratch, "preflight")
    wall_s = _run_stage(inputs, output / "campaign", scratch, "run")
    run = output / "campaign" / CAMPAIGN_ID
    records = collect(run, inputs, study, matrix, sha)
    rates, paired = reviewed.summarize(records, study)
    for row in paired:
        row["variant_minus_baseline_pp"] = 100 * (row["gained"] - row["lost"]) / row["pairs"]
    reviewed.write_csv(output / "rates.csv", rates)
    reviewed.write_csv(output / "paired.csv", paired)
    reviewed.write_csv(output / "observed_exposure.csv", reviewed.exposure(records, study))
    _write_json(output / "historical_exposure.json", historical(plan, None))
    _write_json(
        output / "result.json",
        {
            "scope": "smoke" if pilot else "development_diagnostic",
            "execution_sha": sha,
            "config_sha256": reviewed.digest(ROOT / CONFIG),
            "input_sha256": plan["input_sha256"],
            "rows_by_arm": {arm: len(rows) for arm, rows in records.items()},
            "cells": [item["name"] for item in matrix],
            "development_seeds": study["seeds"],
            "preflight_wall_seconds": preflight_s,
            "acquisition_wall_seconds": wall_s,
            "workers": plan["pilot"]["workers"] if pilot else plan["resources"]["workers"],
            "threads_per_worker": plan["resources"]["threads_per_worker"],
            "checkpoint": None,
        },
    )
    seal(output)
    print(f"Verified {verify(output)} files and {sum(map(len, records.values()))} matched rows")


def main(argv: list[str] | None = None) -> None:
    """Run a development pilot, full acquisition, inventory or archived exposure analysis."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("plan")
    for name in ("pilot", "acquire"):
        launch = commands.add_parser(name)
        launch.add_argument("--source-sha", required=True)
        launch.add_argument("--output", required=True, type=Path)
        launch.add_argument("--scratch", required=True, type=Path)
    readback = commands.add_parser("verify")
    readback.add_argument("--output", required=True, type=Path)
    history = commands.add_parser("history")
    history.add_argument("--raw-root", type=Path)
    args = parser.parse_args(argv)
    # Keep errors from lower-level subprocesses and file handling out of scheduler logs.
    os.umask(0o077)
    try:
        if args.command == "verify":
            print(f"Verified {verify(args.output)} files")
            return
        plan = load_plan()
        if args.command == "plan":
            study, matrix, _ = _roster(plan)
            print(
                json.dumps(
                    plan["inventory"]
                    | {
                        "cells": [row["name"] for row in matrix],
                        "seeds": study["seeds"],
                        "arms": list(reviewed.ARMS),
                    },
                    sort_keys=True,
                )
            )
        elif args.command == "history":
            print(json.dumps(historical(plan, args.raw_root), sort_keys=True))
        else:
            execute(
                args.output, args.scratch, plan, sha=args.source_sha, pilot=args.command == "pilot"
            )
    except (OSError, KeyError, TypeError, subprocess.SubprocessError) as error:
        parser.exit(2, f"Campaign refused ({type(error).__name__})\n")
    except ValueError as error:
        # Project-owned refusals are safe stage labels. External exceptions can embed paths.
        if error.args and str(error).startswith("Canonical campaign "):
            parser.exit(2, f"{error}\n")
        parser.exit(2, "Campaign refused (invalid or incompatible evidence)\n")


if __name__ == "__main__":
    main()
