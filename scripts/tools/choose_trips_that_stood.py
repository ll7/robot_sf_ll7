"""Choose the reference trips that the late start of the new route drives again.

The question is why a robot stops outside an opening that is free. The trips are chosen by rule, not
by hand: the planner is one of three, the place one of the three narrowed doorways, the time ran out,
the robot stands at the end (``robot_sf.nav.standing``), and at the last sample no part of the robot
or of a person is in the opening::

    uv run python scripts/tools/choose_trips_that_stood.py --reference OUT ... --out TRIPS.yaml
    uv run python scripts/tools/build_counter_experiment_parts.py --trips TRIPS.yaml ...

OUT are the outputs of campaign ``main`` for these planners and doorways. The file names starts and
says which trips failed. It is readable for its owner only, and the tool prints neither starts nor
counts. The number of trips in the parts made from it is a result as well.
"""

from __future__ import annotations

import argparse
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import yaml
from shapely.geometry import Point, box

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from robot_sf.benchmark.scenario.counter_scene_cells import (  # noqa: E402
    DOORWAY_OPENING,
    DOORWAYS,
)
from robot_sf.nav.standing import stands  # noqa: E402
from scripts.validation.compare_trips import load, recording  # noqa: E402

RULE = "stood_outside_an_empty_opening_v1"
#: The planners that stop outside, in the order of the campaign file.
PLANNERS = ("prediction_planner", "predictive_cem", "risk_dwa")


def stood_outside(row: dict[str, Any], recorded: dict[str, Any]) -> bool:
    """Return whether a trip ended by time with the robot standing outside an empty opening."""
    if not row["outcome"]["timeout_event"]:
        return False
    frames = recorded["steps"]
    if not stands([frame["robot"]["position"] for frame in frames], dt=float(recorded["dt"])):
        return False
    size, opening = row["effective_physics"]["clearance_definition"], box(*DOORWAY_OPENING)
    bodies = [(frames[-1]["robot"]["position"], size["robot_radius_m"])]
    bodies += [
        (person["position"], size["pedestrian_radius_m"]) for person in frames[-1]["pedestrians"]
    ]
    return all(Point(place).distance(opening) >= radius for place, radius in bodies)


def choose(folders: list[Path], starts: int) -> dict[str, dict[str, list[int]]]:
    """Return the chosen starts by planner and doorway, after checking the reference.

    Raises:
        ValueError: If a planner or doorway lacks a start, or a trip is not one of the reference.
    """
    kept = {
        key: trip
        for key, trip in load(*folders).items()
        if key[0] in PLANNERS and key[1] in DOORWAYS
    }
    have: dict[tuple[str, str], set[int]] = defaultdict(set)
    chosen: dict[str, dict[str, list[int]]] = {}
    for (planner, scene, start), (row, folder) in sorted(kept.items()):
        have[planner, scene].add(start)
        if row["algorithm_metadata"].get("robot_route_again") is not None:
            raise ValueError("a trip already has a new route; give the outputs of campaign main")
        if stood_outside(row, recording(row, folder)):
            chosen.setdefault(planner, {}).setdefault(scene, []).append(start)
    cells = [(planner, scene) for planner in PLANNERS for scene in DOORWAYS]
    if any(len(have[cell]) != starts or have[cell] != have[cells[0]] for cell in cells):
        raise ValueError("not every planner and doorway has the same starts, as many as asked for")
    return chosen


def main(argv: list[str] | None = None) -> int:
    """Write the list.

    Returns:
        Process exit code.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--reference", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--starts", type=int, default=30, help="starts per planner and doorway")
    args = parser.parse_args(argv)
    text = yaml.safe_dump({"rule": RULE, "trips": choose(args.reference, args.starts)})
    handle = os.open(args.out, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(handle, "w", encoding="utf-8") as file:
        file.write(text)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
