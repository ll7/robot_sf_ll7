"""Prepare and summarize the continuous-v4 aid ablation on the custody roster.

This is a development diagnostic, not release or safety evidence. The command
uses the existing campaign runner and does not change planner or simulator code.
"""

from __future__ import annotations

import argparse
import copy
import csv
import gzip
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import yaml

from scripts.validation.run_empty_world_sweep import assert_dev_seeds
from scripts.validation.summarize_hybdiag import wilson as _wilson

ROOT = Path(__file__).resolve().parents[2]
PACKET = ROOT / "docs/context/guard_escape_ablation"
CANDIDATE = ROOT / (
    "configs/policy_search/candidates/"
    "hybrid_rule_v4_fast_progress_static_escape_continuous_s30_h600_release_0_0_8_frozen.yaml"
)
ARMS = {
    "full": {},
    "route_guide_off": {"route_guide_enabled": False},
    "anti_standstill_off": {"freezing_weight": 0.0},
    "anti_oscillation_off": {"oscillation_weight": 0.0},
}
ENDPOINTS = {
    "success": "route_complete",
    "collision": "collision_event",
    "timeout": "timeout_event",
}


def require(condition: bool, message: str) -> None:
    """Reject incomplete or incompatible evidence rather than silently excluding it."""
    if not condition:
        raise ValueError(message)


def digest(path: Path) -> str:
    """Return the SHA-256 digest of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_study() -> tuple[dict, dict, dict]:
    """Load the previously reviewed roster, campaign, and their study contract."""
    study = yaml.safe_load((PACKET / "inputs/study.yaml").read_text())
    campaign = yaml.safe_load((PACKET / "inputs/full.yaml").read_text())
    matrix = yaml.safe_load((PACKET / "inputs/full_scenarios.yaml").read_text())
    roster = {name for cells in study["groups"].values() for name in cells}
    require(len(roster) == 18, "Expected the complete 18-cell custody roster")
    require(
        len(matrix["scenarios"]) == len(roster)
        and {s["name"] for s in matrix["scenarios"]} == roster,
        "Scenario roster mismatch",
    )
    seeds = study["seeds"]
    require(len(seeds) == 30 and len(set(seeds)) == 30, "Invalid development split")
    require(assert_dev_seeds(seeds) == seeds, "Unexpected development seed types")
    require(campaign["seed_policy"]["seeds"] == seeds, "Campaign split differs from study")
    require(all(s["seeds"] == seeds for s in matrix["scenarios"]), "Scenario split differs")
    return study, campaign, matrix


def prepare(output: Path, *, workers: int = 6) -> None:
    """Create four opt-in arm inputs without changing any registered defaults."""
    require(1 <= workers <= 8, "Simulation workers must be between one and eight")
    output = output.resolve()
    require(not output.exists() or not any(output.iterdir()), "Output inputs must be empty")
    output.mkdir(parents=True, exist_ok=True)
    study, campaign, matrix = load_study()
    candidate = yaml.safe_load(CANDIDATE.read_text())
    hashes = {}
    for scenario in matrix["scenarios"]:
        path = (ROOT / scenario["map_file"]).resolve()
        require(path.is_file() and path.is_relative_to(ROOT / "maps"), "Scenario map missing")
        hashes[scenario["name"]] = digest(path)
        # The generated matrix lives outside the repository. Absolute map paths
        # avoid loader ambiguity; selected-map digests are checked on analysis.
        scenario["map_file"] = str(path)
    (output / "scenarios.yaml").write_text(yaml.safe_dump(matrix, sort_keys=False))
    (output / "map_hashes.json").write_text(json.dumps(hashes, indent=2, sort_keys=True) + "\n")
    planners = []
    for name, changes in ARMS.items():
        if changes:
            arm = copy.deepcopy(candidate)
            arm.pop("release_parameter_freeze", None)
            arm["name"] = "issue_10536_" + name
            arm["base_config_path"] = str(ROOT / arm["base_config_path"])
            arm["params"].update(changes)
            path = output / f"{name}.yaml"
            path.write_text(yaml.safe_dump(arm, sort_keys=False))
        else:
            path = CANDIDATE
        planners.append(
            {
                "key": name,
                "algo": "hybrid_rule_local_planner",
                "planner_group": "experimental",
                "algo_config": str(path),
                "benchmark_profile": "experimental",
            }
        )
    campaign.update(
        name="issue_10536_hybrid_aids",
        scenario_matrix=str(output / "scenarios.yaml"),
        workers=workers,
        planners=planners,
    )
    for key in ("comparability_mapping", "route_clearance_certifications", "scenario_horizons"):
        campaign[key] = str(ROOT / campaign[key])
    (output / "campaign.yaml").write_text(yaml.safe_dump(campaign, sort_keys=False))
    require(len(study["groups"]) == 3, "Unexpected group contract")


def wilson(count: int, total: int) -> tuple[float, float]:
    """Wilson score interval for a proportion, at the two-sided 95% level."""
    require(
        type(count) is int and type(total) is int and total > 0 and 0 <= count <= total,
        "Invalid Wilson inputs",
    )
    return _wilson(count, total)


def paired(base: dict, variant: dict) -> tuple[int, int]:
    """Return events lost and gained against the full arm on matched identities."""
    require(base.keys() == variant.keys(), "Pairing mismatch")
    return (
        sum(bool(base[k]) and not bool(variant[k]) for k in base),
        sum(not bool(base[k]) and bool(variant[k]) for k in base),
    )


def compare_identity(left: dict, right: dict) -> dict:
    """Compare complete recorded command/state traces and matching outcome fields."""
    for key in (
        "scenario_id",
        "seed",
        "git_hash",
        "effective_budget_steps",
        "steps",
        "outcome",
        "termination_reason",
    ):
        require(left.get(key) == right.get(key) and key in left, f"Identity field mismatch: {key}")
    require(
        left["algorithm_metadata"]["config"] == right["algorithm_metadata"]["config"],
        "Default planner configurations differ",
    )
    require(
        left["selected_map_identity"]["sha256"] == right["selected_map_identity"]["sha256"],
        "Identity map mismatch",
    )
    digests = {}
    for section in ("simulation_step_trace", "planner_decision_trace"):
        trace_left = left["algorithm_metadata"].get(section)
        trace_right = right["algorithm_metadata"].get(section)
        require(
            isinstance(trace_left, dict) and isinstance(trace_right, dict), f"Missing {section}"
        )
        require(len(trace_left.get("steps", [])) == left["steps"], f"Incomplete {section}")
        encoded_left = json.dumps(
            trace_left, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
        encoded_right = json.dumps(
            trace_right, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
        require(encoded_left == encoded_right, f"Different {section} bytes")
        digests[section] = hashlib.sha256(encoded_left).hexdigest()
    return {"status": "byte-identical", "steps": left["steps"], "trace_sha256": digests}


def _rows(path: Path):
    with path.open() as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def collect(run: Path, inputs: Path) -> tuple[dict, dict]:
    """Validate slots, maps, the frozen baseline, factors, and adapter execution."""
    from robot_sf.benchmark.fallback_policy import runtime_fallback_or_degraded_marker
    from robot_sf.benchmark.map_runner_policies.map_runner_policy_resolution import (
        _resolve_policy_search_candidate_runtime,
    )

    study, _, matrix = load_study()
    hashes = json.loads((inputs / "map_hashes.json").read_text())
    expected_hashes = {
        scenario["name"]: digest(ROOT / scenario["map_file"]) for scenario in matrix["scenarios"]
    }
    expected_scenarios = {scenario["name"]: scenario for scenario in matrix["scenarios"]}
    require(hashes == expected_hashes, "Map digest inventory differs from the roster")
    frozen_configs = {
        cell: _resolve_policy_search_candidate_runtime(
            default_algo="hybrid_rule_local_planner",
            algo_config_path=str(CANDIDATE),
            scenario=scenario,
            config_root=ROOT,
        )[1]
        for cell, scenario in expected_scenarios.items()
    }
    manifest = json.loads((run / "campaign_manifest.json").read_text())
    source_sha = manifest.get("git", {}).get("commit")
    require(
        isinstance(source_sha, str)
        and len(source_sha) == 40
        and all(character in "0123456789abcdef" for character in source_sha),
        "Campaign has no valid execution source",
    )
    require(bool(manifest.get("finished_at_utc")), "Campaign has not finished")
    roster = {s for cells in study["groups"].values() for s in cells}
    expected = {(cell, seed) for cell in roster for seed in study["seeds"]}
    by_arm = {}
    git_hashes = set()
    for arm, changes in ARMS.items():
        path = run / "runs" / f"{arm}__differential_drive" / "episodes.jsonl"
        require(path.is_file(), f"Missing episode file for {arm}")
        records = {}
        for row in _rows(path):
            key = row["scenario_id"], row["seed"]
            require(
                key in expected and key not in records, f"Unexpected or duplicate slot in {arm}"
            )
            meta = row["algorithm_metadata"]
            require(meta.get("status") == "ok", f"Invalid planner status in {arm}")
            binding = meta.get("planner_kinematics", {})
            require(
                binding.get("execution_mode") == "adapter", f"Unexpected execution mode in {arm}"
            )
            require(
                binding.get("adapter_name") == "HybridRuleLocalPlannerAdapter", "Adapter mismatch"
            )
            runtime = meta.get("planner_runtime", {})
            require(runtime.get("fallback_count") == 0, f"Fallback count in {arm}")
            checked = {
                k: v
                for k, v in meta.items()
                if k not in {"simulation_step_trace", "paired_effect_metric_producer"}
            }
            require(
                runtime_fallback_or_degraded_marker(
                    checked, expected_algorithm="hybrid_rule_local_planner"
                )
                is None,
                f"Fallback or degraded execution in {arm}",
            )
            identity = row.get("selected_map_identity", {})
            require(
                identity.get("status") == "available" and identity.get("sha256") == hashes[key[0]],
                f"Map identity mismatch in {arm}",
            )
            require(
                row.get("effective_budget_steps") == study["horizon"]["selected_budgets"][key[0]],
                f"Authored budget mismatch in {arm}",
            )
            require(
                row["effective_physics"]["integration"]["dt_s"] == study["dt"],
                f"Timestep mismatch in {arm}",
            )
            require(
                row["scenario_params"]["simulation_config"]["social_force_kernel_version"]
                == expected_scenarios[key[0]]["simulation_config"]["social_force_kernel_version"],
                f"Pedestrian kernel mismatch in {arm}",
            )
            steps = row["steps"]
            require(
                type(steps) is int and 0 < steps <= row["effective_budget_steps"], "Invalid steps"
            )
            outcome = row["outcome"]
            require(
                all(type(outcome.get(k)) is bool for k in ENDPOINTS.values()), "Missing endpoint"
            )
            require(sum(outcome[k] for k in ENDPOINTS.values()) == 1, "Nonexclusive endpoint")
            require(
                row["termination_reason"] in {"success", "collision", "max_steps"},
                "Unexpected termination reason",
            )
            reason = {
                "success": "route_complete",
                "collision": "collision_event",
                "max_steps": "timeout_event",
            }
            require(outcome[reason[row["termination_reason"]]], "Termination/outcome mismatch")
            if arm == "full":
                require(
                    meta.get("config") == frozen_configs[key[0]],
                    f"Frozen candidate configuration mismatch in {key[0]}",
                )
            for k, value in changes.items():
                require(meta["config"].get(k) == value, f"Intervention mismatch in {arm}")
            stall = row["metrics"].get("stalled_time")
            require(
                isinstance(stall, int | float) and math.isfinite(stall) and stall >= 0,
                "Missing or invalid stalled-time metric",
            )
            require(
                not row.get("integrity", {}).get("effective_view", {}).get("degraded", False),
                "Degraded episode",
            )
            records[key] = row
            git_hashes.add(row.get("git_hash"))
        require(records.keys() == expected, f"Incomplete paired roster in {arm}")
        by_arm[arm] = records
    require(git_hashes == {source_sha}, "Mixed or mismatched execution source")
    _validate_pairs(by_arm, expected)
    return by_arm, study


def _validate_pairs(by_arm: dict, expected: set) -> None:
    """Keep scenario and plant settings fixed apart from each named aid."""
    for arm, changes in ARMS.items():
        for key in expected:
            full_row = by_arm["full"][key]
            actual_row = by_arm[arm][key]
            full = full_row["algorithm_metadata"]["config"]
            actual = actual_row["algorithm_metadata"]["config"]
            difference = {
                k: actual.get(k)
                for k in full.keys() | actual.keys()
                if full.get(k) != actual.get(k)
            }
            require(difference == changes, f"Nonfactor configuration changed in {arm}")
            for field in (
                "effective_physics",
                "development_pedestrian_model",
                "evaluation_pedestrian_model",
                "observation_mode",
                "observation_noise",
                "tracking_precision",
            ):
                require(field in full_row and field in actual_row, f"Missing paired field: {field}")
                require(full_row[field] == actual_row[field], f"Paired field differs: {field}")
            full_scenario = full_row["scenario_params"]
            actual_scenario = actual_row["scenario_params"]
            require(
                {k: v for k, v in full_scenario.items() if k != "algo_config_hash"}
                == {k: v for k, v in actual_scenario.items() if k != "algo_config_hash"},
                "Paired scenario parameters differ",
            )


def _scopes(study: dict) -> dict[str, set]:
    """Separate confinement, crowding controls, and individual cells."""
    groups = {"all": {c for cells in study["groups"].values() for c in cells}}
    groups.update({g: set(cells) for g, cells in study["groups"].items()})
    if {"static_constriction", "portal"} <= groups.keys():
        groups["confinement"] = groups["static_constriction"] | groups["portal"]
    groups.update({f"cell:{cell}": {cell} for cell in sorted(groups["all"])})
    return groups


def summarize(by_arm: dict, study: dict) -> tuple[list[dict], list[dict]]:
    """Compute pointwise Wilson intervals and within-cell matched transitions."""
    groups = _scopes(study)
    rates, transitions = [], []
    for group, cells in groups.items():
        for arm, records in by_arm.items():
            chosen = {k: r for k, r in records.items() if k[0] in cells}
            for endpoint, field in ENDPOINTS.items():
                n = len(chosen)
                count = sum(r["outcome"][field] for r in chosen.values())
                lo, hi = wilson(count, n)
                rates.append(
                    {
                        "group": group,
                        "arm": arm,
                        "endpoint": endpoint,
                        "count": count,
                        "total": n,
                        "rate": count / n,
                        "wilson_low": lo,
                        "wilson_high": hi,
                    }
                )
                if arm != "full":
                    base = {k: by_arm["full"][k]["outcome"][field] for k in chosen}
                    variant = {k: r["outcome"][field] for k, r in chosen.items()}
                    lost, gained = paired(base, variant)
                    transitions.append(
                        {
                            "group": group,
                            "arm": arm,
                            "endpoint": endpoint,
                            "pairs": n,
                            "lost": lost,
                            "gained": gained,
                        }
                    )
            early = [r for r in chosen.values() if r["steps"] < r["effective_budget_steps"]]
            for reason in ("any", "success", "collision", "max_steps"):
                count = sum(reason == "any" or r["termination_reason"] == reason for r in early)
                lo, hi = wilson(count, len(chosen))
                rates.append(
                    {
                        "group": group,
                        "arm": arm,
                        "endpoint": "early_" + reason,
                        "count": count,
                        "total": len(chosen),
                        "rate": count / len(chosen),
                        "wilson_low": lo,
                        "wilson_high": hi,
                    }
                )
    return rates, transitions


def exposure(by_arm: dict, study: dict) -> list[dict]:
    """Record observed and budgeted time plus the existing low-speed metric."""
    groups = _scopes(study)
    result = []
    for group, cells in groups.items():
        for arm, records in by_arm.items():
            rows = [r for (cell, _), r in records.items() if cell in cells]
            stalls = [float(r["metrics"]["stalled_time"]) for r in rows]
            result.append(
                {
                    "group": group,
                    "arm": arm,
                    "episodes": len(rows),
                    "ended_early": sum(r["steps"] < r["effective_budget_steps"] for r in rows),
                    "observed_steps": sum(r["steps"] for r in rows),
                    "budget_steps": sum(r["effective_budget_steps"] for r in rows),
                    "stalled_any": sum(stall > 0 for stall in stalls),
                    "stalled_at_least_3s_cumulative": sum(stall >= 3 for stall in stalls),
                    "observed_stalled_seconds": sum(stalls),
                }
            )
    return result


def render_summary(rates: list[dict], transitions: list[dict]) -> str:
    """Render exact counts, pointwise intervals and matched success changes."""
    indexed = {(r["group"], r["arm"], r["endpoint"]): r for r in rates}
    paired_index = {(r["group"], r["arm"], r["endpoint"]): r for r in transitions}
    require(len(indexed) == len(rates), "Duplicate summary rate")
    require(len(paired_index) == len(transitions), "Duplicate summary transition")
    groups = ("confinement", "static_constriction", "portal", "crowding_control", "all")
    lines = [
        "| Group | Arm | Success, 95% Wilson | Collision, 95% Wilson | Timeout, 95% Wilson | Success lost/gained | Early (collision) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for group in groups:
        if (group, "full", "success") not in indexed:
            continue
        for arm in ARMS:

            def interval(endpoint: str) -> str:
                row = indexed[group, arm, endpoint]
                return (
                    f"{row['count']}/{row['total']} ({100 * row['rate']:.1f}%; "
                    f"{100 * row['wilson_low']:.1f}–{100 * row['wilson_high']:.1f}%)"
                )

            change = paired_index.get((group, arm, "success"))
            require(
                (arm == "full" and change is None) or (arm != "full" and change is not None),
                "Missing or unexpected paired success contrast",
            )
            contrast = "—" if change is None else f"{change['lost']}/{change['gained']}"
            early = indexed[group, arm, "early_any"]["count"]
            early_collision = indexed[group, arm, "early_collision"]["count"]
            lines.append(
                f"| {group} | {arm} | {interval('success')} | {interval('collision')} | "
                f"{interval('timeout')} | {contrast} | {early} ({early_collision}) |"
            )
    return "\n".join(lines) + "\n"


def historical_exposure(study: dict) -> list[dict]:
    """Count observed steps and early endings; compact rows do not retain stalls."""
    path = PACKET / "evidence/episodes.jsonl.gz"
    rows = defaultdict(list)
    with gzip.open(path, "rt") as stream:
        for line in stream:
            row = json.loads(line)
            rows[row["planner_key"]].append(row)
    result = []
    for arm in ("G0E0", "G0E1", "G1E0", "G1E1"):
        chosen = rows[arm]
        expected = {
            (c, s) for cells in study["groups"].values() for c in cells for s in study["seeds"]
        }
        identities = {(r["scenario_id"], r["seed"]) for r in chosen}
        require(
            len(chosen) == len(expected) and identities == expected, "Historical roster mismatch"
        )
        require(
            all(
                r["mode"] == "adapter"
                and r["status"] == "ok"
                and r["fallback_count"] == 0
                and r["fallback_or_degraded_marker"] is None
                for r in chosen
            ),
            "Invalid historical row",
        )
        require(
            all(
                type(r["steps"]) is int
                and 0 < r["steps"] <= r["effective_budget_steps"]
                and r["effective_budget_steps"]
                == study["horizon"]["selected_budgets"][r["scenario_id"]]
                and r["termination_reason"] in {"success", "collision", "max_steps"}
                for r in chosen
            ),
            "Invalid historical termination or budget",
        )
        early = [r for r in chosen if r["steps"] < r["effective_budget_steps"]]
        reasons = Counter(r["termination_reason"] for r in early)
        observed, budget = (
            sum(r["steps"] for r in chosen),
            sum(r["effective_budget_steps"] for r in chosen),
        )
        result.append(
            {
                "arm": arm,
                "episodes": len(chosen),
                "ended_early": len(early),
                "early_success": reasons["success"],
                "early_collision": reasons["collision"],
                "observed_at_least_3s": sum(r["steps"] * study["dt"] >= 3.0 for r in chosen),
                "early_collision_before_3s": sum(
                    r["termination_reason"] == "collision" and r["steps"] * study["dt"] < 3.0
                    for r in early
                ),
                "observed_steps": observed,
                "budget_steps": budget,
                "observed_fraction": observed / budget,
                "stall_measurement": "unavailable_in_compact_packet",
            }
        )
    return result


def historical_stalls(raw_root: Path, packet: Path | None = None) -> list[dict]:
    """Count recorded stalled time in digest-verified original producer rows.

    The three-second threshold is cumulative low-speed time, not necessarily a
    continuous stall. Nothing is inferred about the unobserved remainder after
    an early termination.
    """
    packet = PACKET if packet is None else packet
    source = json.loads((packet / "provenance/producer_files.json").read_text())
    projected = {}
    with gzip.open(packet / "evidence/episodes.jsonl.gz", "rt") as stream:
        for line in stream:
            row = json.loads(line)
            identity = row["source_path"], row["source_line"]
            require(identity not in projected, "Duplicate projected source line")
            projected[identity] = row
    grouped = defaultdict(list)
    seen = set()
    for file_info in source["files"]:
        relative = file_info["path"]
        path = (raw_root / relative).resolve()
        require(path.is_relative_to(raw_root.resolve()) and path.is_file(), "Raw producer missing")
        require(digest(path) == file_info["sha256"], "Raw producer digest mismatch")
        line_count = 0
        with path.open("rb") as stream:
            for line_number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                identity = relative, line_number
                compact = projected.get(identity)
                require(compact is not None, "Unmatched raw source line")
                require(
                    compact["mode"] == "adapter"
                    and compact["status"] == "ok"
                    and compact["fallback_count"] == 0
                    and compact["fallback_or_degraded_marker"] is None,
                    "Invalid historical producer execution",
                )
                require(
                    hashlib.sha256(line).hexdigest() == compact["source_line_sha256"],
                    "Raw line mismatch",
                )
                raw = json.loads(line)
                for key in (
                    "scenario_id",
                    "seed",
                    "steps",
                    "effective_budget_steps",
                    "termination_reason",
                    "outcome",
                ):
                    require(raw.get(key) == compact[key], "Raw and compact identities differ")
                stall = raw.get("metrics", {}).get("stalled_time")
                require(
                    isinstance(stall, int | float) and math.isfinite(stall) and stall >= 0,
                    "Raw producer lacks a valid stalled-time metric",
                )
                grouped[compact["planner_key"]].append((compact, float(stall)))
                seen.add(identity)
                line_count += 1
        require(line_count == file_info["rows"], "Incomplete raw producer")
    require(seen == projected.keys(), "Raw producer set is incomplete")
    result = []
    for arm in ("G0E0", "G0E1", "G1E0", "G1E1"):
        rows = grouped[arm]
        require(rows, "Missing historical arm")
        result.append(
            {
                "arm": arm,
                "episodes": len(rows),
                "stalled_any": sum(stall > 0 for _, stall in rows),
                "stalled_at_least_3s_cumulative": sum(stall >= 3 for _, stall in rows),
                "early_collision_stalled_any": sum(
                    r["termination_reason"] == "collision"
                    and r["steps"] < r["effective_budget_steps"]
                    and stall > 0
                    for r, stall in rows
                ),
                "observed_stalled_seconds": sum(stall for _, stall in rows),
                "observed_steps": sum(r["steps"] for r, _ in rows),
                "budget_steps": sum(r["effective_budget_steps"] for r, _ in rows),
            }
        )
    return result


def write_csv(path: Path, rows: list[dict]) -> None:
    """Write stable tabular results."""
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--output", type=Path, required=True)
    prep.add_argument("--workers", type=int, default=6)
    analyze = sub.add_parser("analyze")
    analyze.add_argument("--run", type=Path, required=True)
    analyze.add_argument("--inputs", type=Path, required=True)
    analyze.add_argument("--output", type=Path, required=True)
    identity = sub.add_parser("identity")
    identity.add_argument("--left", type=Path, required=True)
    identity.add_argument("--right", type=Path, required=True)
    identity.add_argument("--output", type=Path, required=True)
    historical = sub.add_parser("historical-stalls")
    historical.add_argument("--raw-root", type=Path, required=True)
    historical.add_argument("--packet", type=Path, default=PACKET)
    historical.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.output, workers=args.workers)
        return
    if args.command == "identity":
        left, right = list(_rows(args.left)), list(_rows(args.right))
        require(len(left) == len(right) == 1, "Identity comparison requires one episode per input")
        args.output.write_text(json.dumps(compare_identity(left[0], right[0]), indent=2) + "\n")
        return
    if args.command == "historical-stalls":
        write_csv(args.output, historical_stalls(args.raw_root, args.packet))
        return
    records, study = collect(args.run, args.inputs)
    rates, transitions = summarize(records, study)
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "rates.csv", rates)
    write_csv(args.output / "paired.csv", transitions)
    write_csv(args.output / "exposure.csv", exposure(records, study))
    (args.output / "summary.md").write_text(render_summary(rates, transitions))
    write_csv(args.output / "historical_exposure.csv", historical_exposure(study))
    (args.output / "analysis_manifest.json").write_text(
        json.dumps(
            {
                "status": "diagnostic-only",
                "arms": list(ARMS),
                "cells": 18,
                "development_blocks": 30,
                "episodes": sum(len(v) for v in records.values()),
                "execution_sha": next(iter(records["full"].values()))["git_hash"],
                "wilson_note": "Pointwise binomial intervals do not account for dependence across cells sharing a development block.",
                "early_definition": "steps strictly below authored budget; includes early successes",
                "route_dependency": "Guide-off also disables route-dependent corridor subgoal behavior.",
                "historical_stall": "Unavailable in compact source; observed steps are exposure, not a stall count.",
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
