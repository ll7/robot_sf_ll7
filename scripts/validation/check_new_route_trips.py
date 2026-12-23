"""Check trips that plan the robot's route again against their reference with a fixed route.

    uv run python scripts/validation/check_new_route_trips.py --reference OUT ... --trips OUT ...

Each OUT is a folder with ``episodes.jsonl`` files at any depth. For every trip of a condition with
``robot_route_again_margin_m`` the check does the following:

* From the places and route points of the reference it works out after which step a wall was in the
  robot's way for the first time, for the late start with the robot standing. The record must name
  this step, or none if there was none. A rule that stayed idle although it had to act is found.
* Up to this step every column of the path, the forces on the robot and the events must be equal,
  and without a change the whole trip and its outcome.
* The record must agree with the settings of the trip and with itself.

A trip without a reference fails; references without a trip are ignored. Numbers may differ by at
most ``--tolerance``. Starts are never printed. Exit code 1 means a finding.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from functools import cache
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from loguru import logger

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from robot_sf.nav.route_again import RouteAgain  # noqa: E402
from robot_sf.nav.svg_map_parser import convert_map  # noqa: E402
from scripts.validation.compare_trips import (  # noqa: E402
    Trips,
    difference,
    first_difference,
    load,
    recording,
)

KEY = "robot_route_again"
#: Parts of the path file that hold for the whole trip.
WHOLE = ("dt", "horizon", "map_digest", "actor_geometry")


@cache
def _world(map_file: str, digest: str) -> Any:
    """Return the map of the checkout, after checking that the trip used the same one."""
    path = REPO / map_file
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"{map_file}: the trip used another map than this checkout has")
    world = convert_map(str(path))
    return next(iter(world.map_defs.values())) if hasattr(world, "map_defs") else world


@cache
def _rule(map_file: str, digest: str, radius: float, margin: float, late: bool, dt: float) -> Any:
    world = _world(map_file, digest)
    walls = SimpleNamespace(width=world.width, height=world.height, obstacles=world.obstacles)
    return RouteAgain(walls, radius=radius, margin=margin, after_standing=late, dt=dt)


def expected_step(rule: RouteAgain, frames: list[dict[str, Any]]) -> int | None:
    """Return the step after which the rule had to act first on the path of the reference.

    A step records the route point that its command was made for, which is the one after the step
    before. The one after the last step is not recorded; the last known one stands for it.
    """
    places = [tuple(frame["robot"]["position"]) for frame in frames]
    for step in range(1, len(frames)):
        target = frames[min(step + 1, len(frames) - 1)]["goal"]["current"]
        if rule.due(places[: step + 1], tuple(target)):
            return step
    return None


def _record_problem(record: dict[str, Any], settings: dict[str, Any]) -> str | None:
    late = settings.get("robot_route_again_after_standing", False)
    asked = (settings.get("robot_route_again_margin_m"), late)
    if (record["margin_m"], record["after_standing"]) != asked:
        return "the record is not of the rule that the trip asked for"
    changed = next((route["step"] for route in record["routes"] if route["points"]), None)
    if record["started_step"] != (changed if late else 0):
        return "started_step does not fit the recorded routes"
    return None


def finding(
    first: tuple[dict[str, Any], Path], second: tuple[dict[str, Any], Path], tolerance: float
) -> str | None:
    """Return what is wrong with a trip, or None.

    Raises:
        ValueError: If the sides are mixed up, or a trip used another map.
    """
    scene, params = second[0]["scenario_id"], second[0]["scenario_params"]
    if first[0]["algorithm_metadata"].get(KEY) is not None:
        raise ValueError(f"{scene}: the reference has a new route")
    record = second[0]["algorithm_metadata"].get(KEY)
    if record is None:
        raise ValueError(f"{scene}: no record of a new route")
    if problem := _record_problem(record, params["simulation_config"]):
        return problem
    x, y = recording(*first), recording(*second)
    radius = second[0]["effective_physics"]["clearance_definition"]["robot_radius_m"]
    rule = _rule(
        params["map_file"],
        y["map_digest"],
        radius,
        record["margin_m"],
        record["after_standing"],
        y["dt"],
    )
    expected = expected_step(rule, x["steps"])
    acted = record["routes"][0]["step"] if record["routes"] else None
    if acted != expected:
        when = "never acted" if acted is None else f"acted after step {acted}"
        had = "had no reason to" if expected is None else f"had to after step {expected}"
        return f"the rule {when} and {had}"
    step = next((route["step"] for route in record["routes"] if route["points"]), None)
    if step is None:
        place = first_difference(first, second, tolerance, paths=True)
        return None if place is None else f"no new route, but step {place[0]}, {place[1]} differs"
    return _difference_before(x, y, step, tolerance)


def _difference_before(
    x: dict[str, Any], y: dict[str, Any], step: int, tolerance: float
) -> str | None:
    """Return the first difference up to the step after which the route changed."""
    if len(y["steps"]) <= step:
        return "the trip ends before its route changed"
    for index in range(step + 1):
        if place := difference(x["steps"][index], y["steps"][index], tolerance):
            return f"step {index}, {place.lstrip('.')} differs before the route changed"
    for name in WHOLE:
        if place := difference(x.get(name), y.get(name), tolerance, name):
            return f"{place} differs"
    forces = [side["robot_force_samples"][:step] for side in (x, y)]
    if place := difference(*forces, tolerance, "robot_force_samples"):
        return f"{place} differs before the route changed"
    until = step * y["dt"] + 1e-9
    events = [[e for e in side["events"] if e["time_s"] <= until] for side in (x, y)]
    if place := difference(*events, tolerance, "events"):
        return f"{place} differs before the route changed"
    return None


def check(reference: Trips, trips: Trips, *, tolerance: float = 0.0) -> dict[str, Any]:
    """Check every trip that has a reference.

    Returns:
        Counts, and the planner, scene and text of each finding.
    """
    findings = []
    for key in sorted(reference.keys() & trips.keys()):
        if text := finding(reference[key], trips[key], tolerance):
            findings.append((*key[:2], text))
    return {
        "trips": len(reference.keys() & trips.keys()),
        "alone": len(trips.keys() - reference.keys()),
        "findings": findings,
    }


def main(argv: list[str] | None = None) -> int:
    """Print the findings.

    Returns:
        1 for a finding or a trip without a reference, otherwise 0.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--reference", type=Path, nargs="+", required=True)
    parser.add_argument("--trips", type=Path, nargs="+", required=True)
    parser.add_argument("--tolerance", type=float, default=0.0)
    args = parser.parse_args(argv)
    logger.disable("robot_sf")  # the map loader
    result = check(load(*args.reference), load(*args.trips), tolerance=args.tolerance)
    print(
        f"{result['trips']} trips checked, {len(result['findings'])} with a finding, "
        f"{result['alone']} without a reference"
    )
    for planner, scene, text in result["findings"][:20]:
        print(f"  {planner}, {scene}: {text}")
    return int(bool(result["findings"] or result["alone"] or not result["trips"]))


if __name__ == "__main__":
    sys.exit(main())
