"""Write paired contact sides from ordinary campaigns and the mirrored side test."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import yaml

from robot_sf.benchmark.analysis_trace import map_digest
from robot_sf.benchmark.fallback_policy import (
    algorithm_metadata_runtime_marker,
    runtime_fallback_or_degraded_marker,
)
from robot_sf.benchmark.map_runner.map_runner_env import build_env_config
from robot_sf.benchmark.mirrored_side import MIRROR, check_paths, side_row
from robot_sf.benchmark.release_map_mirror import reflect_map_definition
from scripts.tools.build_counter_experiment_parts import REPO, conditions
from scripts.validation.compare_trips import load, recording
from scripts.validation.trip_version import add_expected_version, check_version


def _originals(folders, wanted):
    found = {}
    planners = {key[0] for key in wanted}
    for folder in folders:
        for path in folder.rglob("episodes.jsonl"):
            planner = path.parent.name.split("__")[0]
            if planner not in planners:
                continue
            with path.open(encoding="utf-8") as file:
                for line in file:
                    row = json.loads(line)
                    key = (planner, row["scenario_id"], row["seed"])
                    if key not in wanted:
                        continue
                    if key in found:
                        raise ValueError("Duplicate original trip")
                    found[key] = (row, path.parent)
    if found.keys() != wanted:
        raise ValueError("Missing original trip")
    return found


def _check_planner(row):
    # Keep physics configuration (e.g. contact_fallback) out of planner diagnostics.
    flags = {key: value for key, value in row.items() if not isinstance(value, (dict, list))}
    if runtime_fallback_or_degraded_marker(flags) or algorithm_metadata_runtime_marker(
        row["algorithm_metadata"], expected_algorithm=row["algo"]
    ):
        raise ValueError("Planner fallback or degraded execution in side test")


def _recordings(original, mirror):
    a, b = original[0], mirror[0]
    commit = a.get("git_hash")
    if not re.fullmatch(r"[0-9a-f]{40}", str(commit)) or any(
        row.get("git_hash") != commit or row.get("provenance", {}).get("git_hash") != commit
        for row in (a, b)
    ):
        raise ValueError("Missing or different simulator commits")
    first, second = recording(*original), recording(*mirror)
    digest = map_digest(a["scenario_params"])
    for row, trace in ((a, first), (b, second)):
        if trace.get("git_hash") != commit:
            raise ValueError("Recording has a different simulator commit")
        if (
            not digest
            or trace["map_digest"] != digest
            or trace["episode_id"] != row["episode_id"]
            or trace["seed"] != row["seed"]
            or trace["scenario_id"] != row["scenario_id"]
        ):
            raise ValueError("Wrong map or recording")
    return first, second


def _pair(original, mirror):
    a, b = original[0], mirror[0]
    params = a["scenario_params"]
    if "side_test" in params or b["scenario_params"] != {**params, "side_test": MIRROR}:
        raise ValueError("The pair differs in settings or orientation")
    for row in (a, b):
        _check_planner(row)
    if params.get("backward_driving") != (a["algo"] == "orca"):
        raise ValueError("Unexpected backward driving setting")
    if "encounter" in params["metadata"]:
        draws = [r["algorithm_metadata"]["encounter"]["variation"] for r in (a, b)]
        if draws[0] != draws[1]:
            raise ValueError("Different encounter draws")
    first, second = _recordings(original, mirror)
    config = build_env_config(params, scenario_path=REPO / "scoped_scenarios.json")
    (world,) = config.map_pool.map_defs.values()
    check_paths(first["steps"], second["steps"], world.height)
    left = side_row(a, first, world)
    right = side_row(b, second, reflect_map_definition(world, "y"))
    if b["side_test"] != right:
        raise ValueError("Recorded side disagrees with path")
    return left, right


def _label(row):
    return " + ".join(f"{c['partner']} {c['side']}" for c in row["contacts"]) or "none"


def main(argv=None):
    """Write one row per orientation, with a complete inventory and checked partners.

    Returns:
        Zero when all pairs have been written.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    add_expected_version(parser)
    parser.add_argument("--original", type=Path, nargs="+", required=True)
    parser.add_argument("--mirrored", type=Path, nargs="+", required=True)
    parser.add_argument("--starts-file", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    starts = yaml.safe_load(args.starts_file.read_text(encoding="utf-8"))
    if (
        not isinstance(starts, list)
        or not 1 <= len(starts) <= 30
        or len(starts) != len(set(starts))
    ):
        raise ValueError("Expected a list of 1 to 30 distinct starts")
    wanted = {
        (planner, scene, seed)
        for condition in conditions().values()
        if condition.get("side_test") == MIRROR
        for planner in condition["planners"]
        for scene in condition["scenarios"]
        for seed in starts
    }
    mirrors = load(*args.mirrored)
    if mirrors.keys() != wanted:
        raise ValueError("Wrong mirrored trip inventory")
    originals = _originals(args.original, wanted)
    for trips in (originals, mirrors):
        for row, _ in trips.values():
            check_version(row, args.expected_version)
    totals = {}
    with args.out.open("x", encoding="utf-8") as out:
        for key in sorted(wanted):
            pair = _pair(originals[key], mirrors[key])
            if any(row["planner"] != key[0] for row in pair):
                raise ValueError("Planner differs from campaign arm")
            for row in pair:
                print(json.dumps(row, allow_nan=False), file=out, flush=True)
            count = totals.setdefault(key[:2], Counter())
            count[tuple(_label(row) for row in pair)] += 1
    for (planner, scene), count in totals.items():
        print(planner, scene, dict(count))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
