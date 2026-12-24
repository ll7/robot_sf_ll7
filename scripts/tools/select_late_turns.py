"""Build private turn queues from a complete set of finished late-route trips.

Run as python -m scripts.tools.select_late_turns. A successful call is silent,
including when no trip qualifies. Keep the output directory and queues private.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
import tempfile
import zlib
from pathlib import Path

import yaml
from loguru import logger
from shapely import Point, box

from robot_sf.benchmark.fallback_policy import (
    algorithm_metadata_runtime_marker,
    runtime_fallback_or_degraded_marker,
)
from robot_sf.benchmark.scenario.counter_scene_cells import DOORWAYS
from robot_sf.benchmark.termination_reason import (
    TERMINATION_REASONS,
    status_from_termination_reason,
)
from robot_sf.nav.standing import stands
from scripts.tools import build_counter_experiment_parts as parts
from scripts.validation.compare_trips import load, recording
from scripts.validation.trip_version import TripInputError, add_expected_version, check_version

LATE = "doorway_route_again_after_standing"
CEM = "predictive_cem"
# Inner edges of the two rectangles in the three scaled doorway maps.
OPENING = box(21.0, 12.91, 23.0, 14.87)


def _outside(position, radius):
    if len(position) != 2 or not all(map(math.isfinite, position)) or not 0 < radius < math.inf:
        raise TripInputError("Invalid body geometry")
    # A body that just touches the opening is not outside, also after rounding.
    return Point(position).distance(OPENING) > radius + 1e-9


def eligible(row, trace):
    """Return whether the late route took effect and the timeout ended outside an empty door."""
    rule = row["algorithm_metadata"]["robot_route_again"]
    frames = trace["steps"]
    step = rule["started_step"]
    installed = next((r["step"] for r in rule["routes"] if r["points"]), None)
    if installed != step or (step is not None and not 0 < step < len(frames)):
        raise TripInputError("Inconsistent route change")
    if step is None or step == len(frames) - 1:
        return False
    if (
        rule["targets"][0]["step"] != step
        or rule["targets"][0]["point"] != frames[step + 1]["goal"]["current"]
    ):
        raise TripInputError("New target missing from the first command")
    if not row["outcome"]["timeout_event"]:
        return False
    places = [frame["robot"]["position"] for frame in frames]
    sizes = trace["actor_geometry"]
    return (
        stands(places, dt=trace["dt"])
        and _outside(places[-1], sizes["robot_radius_m"])
        and all(
            _outside(p["position"], sizes["pedestrian_radius_m"]) for p in frames[-1]["pedestrians"]
        )
    )


def _checked_trace(row, directory, *, digest, horizon, profile):
    reason = row.get("termination_reason")
    if (
        reason not in TERMINATION_REASONS
        or reason == "error"
        or row.get("status") != status_from_termination_reason(reason)
    ):
        raise TripInputError("Invalid trip status or ending")
    metadata = row["algorithm_metadata"]
    rule = metadata["robot_route_again"]
    config = metadata["config"]
    simulation = row["scenario_params"]["simulation_config"]
    flags = {k: v for k, v in row.items() if not isinstance(v, (dict, list))}
    if row["algo"] != CEM or metadata["status"] != "ok":
        raise TripInputError("Unexpected planner or planner status")
    if row["spawn_validity"]["invalid_run"] or row["integrity"]["contradictions"]:
        raise TripInputError("Invalid spawn or inconsistent trip")
    if runtime_fallback_or_degraded_marker(flags) or algorithm_metadata_runtime_marker(
        metadata, expected_algorithm=CEM
    ):
        raise TripInputError("Planner fallback or degraded execution")
    if (
        config.get("late_route_turn", "off") != "off"
        or config.get("execute_best_plan", False) is not False
        or metadata["planner_runtime"]["foresight_prediction"]["load_status"] != "loaded"
        or "late_route_turn" in metadata["planner_runtime"]
        or any(config.get(k) != v for k, v in profile.items())
        or rule["after_standing"] is not True
        or rule["margin_m"] != 0.35
        or simulation["robot_route_again_after_standing"] is not True
        or simulation["robot_route_again_margin_m"] != 0.35
    ):
        raise TripInputError("Expected ordinary late-route CEM")
    try:
        trace = recording(row, directory)
    except (OSError, EOFError, zlib.error, ValueError, LookupError, TypeError) as exc:
        raise TripInputError("Missing or damaged trip recording") from exc
    if (
        any(
            row[k] != trace[k]
            for k in (
                "episode_id",
                "seed",
                "scenario_id",
                "git_hash",
                "horizon",
                "termination_reason",
            )
        )
        or row["provenance"]["git_hash"] != row["git_hash"]
        or trace["planner"] != CEM
        or trace["map_digest"] != digest
        or trace["dt"] != 0.1
        or trace["horizon"] != horizon
        or not 0 < row["steps"] <= horizon
        or (row["outcome"]["timeout_event"] and row["steps"] != horizon)
        or any(s["step"] != i for i, s in enumerate(trace["steps"]))
    ):
        raise TripInputError("Wrong or unfinished recording")
    return trace


def select(trips, pool, campaign, limits, *, expected_version):
    """Return all qualifying cases in scene and draw order, including ties."""
    wanted = [(CEM, scene, seed) for scene in DOORWAYS for seed in pool]
    rows = {k: v for k, v in trips.items() if k[0] == CEM}
    if set(rows) != set(wanted) or len(rows) != len(wanted):
        raise TripInputError("Incomplete or unexpected CEM inventory")
    for row, _ in rows.values():
        check_version(row, expected_version)
    entry = next(p for p in campaign["planners"] if p["key"] == CEM)
    profile = yaml.safe_load((parts.REPO / entry["algo_config"].strip()).read_text())
    # The runner binds the forward limit to the plant at reset.
    if campaign["scenario_overrides"]["planner_speed_profile"] == "plant_bound":
        profile["max_linear_speed"] = campaign["scenario_defaults"]["robot_config"][
            "max_linear_speed"
        ]
    maps = parts.REPO / "maps/successor_svg_maps"
    digests = {s: hashlib.sha256((maps / f"{s}.svg").read_bytes()).hexdigest() for s in DOORWAYS}
    selected = {scene: [] for scene in DOORWAYS}
    for key in wanted:
        _, scene, seed = key
        row, directory = rows[key]
        trace = _checked_trace(
            row, directory, digest=digests[scene], horizon=limits[scene], profile=profile
        )
        if eligible(row, trace):
            selected[scene].append(seed)
    return selected


def _build(args):
    condition = parts.conditions()[LATE]
    pool = yaml.safe_load(args.starts_file.read_text())
    if (
        not isinstance(pool, list)
        or len(pool) != condition["starts"]
        or not all(type(v) is int for v in pool)
        or len(set(pool)) != len(pool)
    ):
        raise TripInputError("Invalid draw")
    campaign, limits = parts.campaign_for(LATE, condition)
    try:
        trips = load(*args.trips)
    except (json.JSONDecodeError, UnicodeError, LookupError, TypeError) as exc:
        raise TripInputError("Malformed trip inventory") from exc
    except ValueError as exc:
        raise TripInputError("Duplicate or empty trip inventory") from exc
    selected = select(trips, pool, campaign, limits, expected_version=args.expected_version)
    profiles = yaml.safe_load(parts.TABLE.read_text())["late_turn_profiles"]
    if set(profiles) != {"offer", "no_penalty", "both", "priority"}:
        raise TripInputError("Missing turn profile")
    jobs = []
    for mode, profile in profiles.items():
        name = f"late_{mode}"
        changed = {**condition, "planners": {CEM: profile}}
        arm, _ = parts.campaign_for(name, changed)
        for i, (scene, starts) in enumerate(selected.items()):
            if starts:
                one = {**arm, "scenario_candidates": [scene]}
                jobs.extend(
                    parts.parts_of(f"r{args.round}_{name}_{i}", one, limits, starts, args.hours)
                )
    if args.out.exists():
        raise TripInputError("Output directory already exists")
    with tempfile.TemporaryDirectory(dir=args.out.parent) as tmp:
        folder = Path(tmp) / "queue"
        folder.mkdir(mode=0o700)
        parts.write_parts(
            jobs,
            out=folder,
            at=args.at or str(args.out.resolve()),
            label=args.round,
            hosts=args.hosts,
            empty_queue="",
        )
        folder.rename(args.out)


def main(argv=None):
    """Return a technical exit status without exposing case counts or identifiers."""
    parser = argparse.ArgumentParser(description=__doc__)
    add_expected_version(parser)
    parser.add_argument("--trips", type=Path, nargs="+", required=True)
    parser.add_argument("--starts-file", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--round", default="turn")
    parser.add_argument("--hosts", default="here")
    parser.add_argument("--hours", type=float, default=0.8)
    parser.add_argument("--at")
    args = parser.parse_args(argv)
    try:
        if not math.isfinite(args.hours) or args.hours <= 0:
            raise TripInputError("Invalid queue duration")
        if not all(
            re.fullmatch(r"[a-zA-Z0-9_-]+", s) for s in [args.round, *args.hosts.split(",")]
        ):
            raise TripInputError("Invalid queue label")
        logger.disable("robot_sf")
        try:
            _build(args)
        finally:
            logger.enable("robot_sf")
    except TripInputError as exc:
        print(exc, file=sys.stderr)
        return 1
    except OSError as exc:
        print(f"Queue file access failed ({type(exc).__name__})", file=sys.stderr)
        return 1
    except yaml.YAMLError:
        print("Invalid draw or campaign YAML", file=sys.stderr)
        return 1
    except LookupError:
        print("Missing field or entry in trip or campaign", file=sys.stderr)
        return 1
    except (ValueError, TypeError, AttributeError, StopIteration, OverflowError):
        print("Malformed trip or campaign settings", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
