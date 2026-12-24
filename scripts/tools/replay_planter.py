"""Replay all planter conditions together, with one solo walk per matched set."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

from robot_sf.benchmark.map_runner.episode_interventions import parse_interventions
from scripts.tools import build_counter_experiment_parts as parts
from scripts.tools import drive_people_without_robot as alone
from scripts.validation.trip_version import add_expected_version


def planter_conditions() -> set[str]:
    """Return the names of all planter conditions in the table."""
    return {name for name in parts.conditions() if name.startswith("planter_")}


def _response(sc: dict[str, Any]) -> str:
    """Name how the person responds to the robot, in the words of the condition table."""
    if not sc.get("prf_config", {}).get("is_active", True):
        return "off"
    steers = sc.get("pedestrian_robot_steering", True)
    brakes = sc.get("pedestrian_robot_braking", True)
    return {
        (True, True): "on",
        (False, True): "only_brake",
        (True, False): "only_step_aside",
        (False, False): "neither",
    }[steers, brakes]


def replay_input(row: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """Return a condition label and a replay copy without the already applied speed cap.

    Raises:
        ValueError: For other scenes, other interventions or an absent decision record.
    """
    scene = row["scenario_params"]
    sc = scene["simulation_config"]
    part = parse_interventions(sc["interventions"]).get("planter_stop")
    if part is None or row["scenario_id"] not in {
        "counter_planter_1p00",
        "counter_planter_1p18",
        "counter_planter_1p30",
    }:
        raise ValueError("expected a planter trip")
    if "release" not in row["algorithm_metadata"]["episode_interventions"]["planter_stop"]:
        raise ValueError("missing release record")
    place = "short" if part.gap_m == 2.25 else "turn"
    settings = {k: v for k, v in sc.items() if k != "interventions"}
    name = f"planter_{place}_{part.rule}_{_response(sc)}"
    return name, {**row, "scenario_params": {**scene, "simulation_config": settings}}


def recording(row: dict[str, Any], path: Path) -> alone.Recording:
    """Return a checked recording bound to its original row, labelled by condition."""
    if alone.planner_of(path) != "goal":
        raise ValueError("expected the goal driver")
    label, copy = replay_input(row)
    checked = alone.read_recording(copy, path)
    digest = hashlib.sha256((checked.digest + json.dumps(row, sort_keys=True)).encode()).hexdigest()
    return replace(checked, planner=label, digest=digest)


class _PlanterShare(alone._Share):
    """Reuse the standard solo and continuation checks with one key per condition."""

    def _read(
        self, scene: str, start: int, rows: list[tuple[dict[str, Any], Path]]
    ) -> list[alone.Recording]:
        items = [recording(row, path) for row, path in rows]
        if sorted(item.planner for item in items) != sorted(planter_conditions()):
            raise ValueError("missing, duplicate or unknown planter condition")
        return sorted(items, key=lambda item: item.planner)


def main() -> int:
    """Return success only for intact sets and accepted replays."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recorded", nargs="+", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    add_expected_version(parser)
    args = parser.parse_args()
    trips, damaged = alone.recorded_trips(args.recorded, expected_version=args.expected_version)
    if damaged or not trips:
        raise ValueError("missing or damaged planter records")
    share = _PlanterShare(args.out, "0/1")
    for (scene, start), rows in sorted(trips.items()):
        share.start(scene, start, rows)
    share.finish()
    return int(bool(share.refused))


if __name__ == "__main__":
    raise SystemExit(main())
