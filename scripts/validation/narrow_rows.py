"""Export private, complete trial panels from narrow passage campaign output."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path

import yaml

from robot_sf.benchmark.campaign_v0_2_0_analysis import episode_values
from robot_sf.benchmark.fallback_policy import (
    algorithm_metadata_runtime_marker,
    runtime_fallback_or_degraded_marker,
)
from robot_sf.benchmark.scenario import narrow_courses as courses
from robot_sf.benchmark.seed_bands import DEV_SEEDS
from scripts.validation.trip_version import add_expected_version, check_version


def _ending(row: dict) -> str:
    values = episode_values(row)
    if values["wall_collision"]:
        return "wall"
    if values["completion"]:
        return "arrival"
    if row["steps"] == row["horizon"]:
        return "timeout"
    raise ValueError("Unexplained ending")


def _check_targets(frames: list[dict], targets: list, switch: float) -> None:
    active = 0
    for after in frames[1:]:
        if after["goal"]["current"] != targets[active]:
            raise ValueError("Active waypoint disagrees with route or release distance")
        if (
            active + 1 < len(targets)
            and math.dist(after["robot"]["position"], targets[active]) <= switch
        ):
            active += 1


def trial(row: dict, planner: str, index: int, *, fresh: bool) -> dict:
    """Return one counting row with the route, commands and live settings for audit."""
    meta = row["algorithm_metadata"]
    flags = {k: v for k, v in row.items() if not isinstance(v, (dict, list))}
    # Missing optional paired metrics and pedestrian routes are not planner failures.
    runtime = {
        k: v
        for k, v in meta.items()
        if k not in {"paired_effect_metric_producer", "simulation_step_trace"}
    }
    if runtime_fallback_or_degraded_marker(flags) or algorithm_metadata_runtime_marker(
        runtime, expected_algorithm=row["algo"]
    ):
        raise ValueError("Planner fallback or degraded execution")
    params = row["scenario_params"]
    sim = params["simulation_config"]
    kind = params["narrow_course"]
    cm = params["metadata"]["passage_set"]["width_cm"]
    trace = meta["simulation_step_trace"]
    frames = [trace["reset"], *trace["steps"]]
    live = meta["narrow_course"]
    switch = live["completion"]["proximity_threshold_m"]
    radius = trace["drive_limits"]["radius"]
    reverse = planner in {"orca", "social_force"}
    if (
        len(frames) != row["steps"] + 1
        or not 0 < row["steps"] <= row["horizon"] == sim["max_episode_steps"] == 492
        or trace["dt"] != 0.1
        or radius != 0.35
        or switch != 1.35
        or live["completion"]["policy"] != "goal_zone_entry_v1"
        or sim["robot_goal_sampling_policy"] != "footprint_clearance_v2"
        or params["backward_driving"] is not reverse
        or live["min_speed_m_s"] != (-0.5 if reverse else 0.0)
        or any(f["pedestrians"] for f in frames)
        or row["scenario_id"] != courses.name(kind, cm)
        or row["event_ledger"]["exact_events"]["invalid_run"]
    ):
        raise ValueError("Invalid passage trace or settings")
    targets = live["targets"]
    _check_targets(frames, targets, switch)
    path = [
        [*f["robot"]["position"], f["robot"]["heading"], f["robot"].get("forward_speed_m_s")]
        for f in frames
    ]
    if path[0][2] != 0 or any((p[3] or 0) < live["min_speed_m_s"] - 1e-6 for p in path):
        raise ValueError("Invalid initial heading or reverse speed")
    end = _ending(row)
    return {
        "condition": "narrow_courses",
        "key": courses.KEYS[planner],
        "kind": kind,
        "cm": cm,
        "i": index,
        "arm": "base",
        "switch": switch,
        "end": end,
        "steps": row["steps"],
        "path": path,
        "arrival_s": row["steps"] / 10 if end == "arrival" else None,
        "arrived_by_20s": end == "arrival" and row["steps"] <= 200,
        "dt": trace["dt"],
        "limit_steps": row["horizon"],
        "fresh": fresh,
        "people": [],
        "radius_m": radius,
        "map": {
            "file": Path(params["map_file"]).name,
            "reflect_y": kind == "right",
            "sha256": row["selected_map_identity"]["sha256"],
        },
        "route": [path[0][:2], *targets],
        "version": row["git_hash"],
        "settings": {**live, **trace["drive_limits"], "profile": params["algo_config_hash"]},
        "events": row["event_ledger"]["exact_events"],
        "controls": [
            {
                "target": f["goal"]["current"],
                "requested": f["planner"]["selected_action"],
                "applied": f["planner"]["applied_plant_velocity"],
                "wall": f["collision"]["obstacle"],
            }
            for f in trace["steps"]
        ],
    }


def _records(folders: list[Path], panel: list[int], *, fresh: bool, expected_version: str):
    """Yield a checked result and a digest of its original private record."""
    for folder in folders:
        for file in sorted(folder.rglob("episodes.jsonl")):
            planner = file.parent.name.split("__")[0]
            with file.open("rb") as source:
                for raw in source:
                    row = json.loads(raw)
                    check_version(row, expected_version)
                    if row["seed"] not in panel:
                        raise ValueError("Unexpected trial")
                    i = panel.index(row["seed"])
                    sim = row["scenario_params"]["simulation_config"]
                    if sim["narrow_course_offset_m"] != courses.displacement(i, len(panel)):
                        raise ValueError("Mismatched passage trial displacement")
                    data = trial(row, planner, i, fresh=fresh)
                    data["record_sha256"] = hashlib.sha256(raw).hexdigest()
                    yield planner, i, data


def export(
    folders: list[Path], panel: list[int], out: Path, *, fresh: bool, expected_version: str
) -> None:
    """Require one complete panel and one simulator revision before publishing rows."""
    size = 10 if fresh else 3
    if len(panel) != size or any(type(n) is not int for n in panel) or len(set(panel)) != size:
        raise ValueError("Invalid trial panel")
    if fresh and set(panel).intersection(DEV_SEEDS):
        raise ValueError("Development trials cannot be marked fresh")
    pending = {
        (planner, kind, cm, i)
        for planner, cells in courses.cells().items()
        for kind, cm in cells
        for i in range(size)
    }
    tmp = out.with_suffix(".partial")
    with tmp.open("w", encoding="utf-8") as sink:
        for planner, i, data in _records(
            folders, panel, fresh=fresh, expected_version=expected_version
        ):
            key = planner, data["kind"], data["cm"], i
            if key not in pending:
                raise ValueError("Duplicate or unexpected passage cell")
            pending.remove(key)
            print(json.dumps(data, allow_nan=False), file=sink, flush=True)
        if pending:
            raise ValueError(f"Missing {len(pending)} passage trips")
    tmp.replace(out)


def main() -> None:
    """Read campaign folders without echoing private identifiers."""
    parser = argparse.ArgumentParser(description=__doc__)
    add_expected_version(parser)
    parser.add_argument("folders", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--fresh-panel", type=Path)
    choice.add_argument("--development", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    panel = (
        list(DEV_SEEDS[:3]) if args.development else yaml.safe_load(args.fresh_panel.read_text())
    )
    export(
        args.folders,
        panel,
        args.out,
        fresh=not args.development,
        expected_version=args.expected_version,
    )


if __name__ == "__main__":
    main()
