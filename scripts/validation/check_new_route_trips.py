"""Check trips that plan the robot's route again against their reference with a fixed route.

    uv run python scripts/validation/check_new_route_trips.py --reference OUT ... --trips OUT ... \\
        --expected-version COMMIT

Each OUT is a folder with ``episodes.jsonl`` files at any depth. For every trip of a condition with
``robot_route_again_margin_m`` the check does the following:

* It drives the rule again over the trip's recorded places, with the settings that the trip asked for
  and the fixed route of the reference. The record of the trip must be exactly what the rule writes, and
  every route point that a command was made for must be the one that the rule gives.
* Up to the step after which the route changed first, every column of the path, the forces on the robot
  and the events must equal the reference, and without a change the whole trip and its outcome.

A record that belongs to another path, an idle rule, a missing or added entry and a wrong step are found
in this way. A trip without a reference fails; references without a trip are ignored. Numbers may differ
by at most ``--tolerance``, in the record by 1e-9. Starts are never printed. Exit code 1 means a finding.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from functools import cache
from pathlib import Path
from typing import Any

from loguru import logger

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from robot_sf.nav.navigation import RouteNavigator  # noqa: E402
from robot_sf.nav.route_again import RouteAgain  # noqa: E402
from robot_sf.nav.svg_map_parser import convert_map  # noqa: E402
from robot_sf.sim.sim_config import SimulationSettings  # noqa: E402
from scripts.validation.compare_trips import (  # noqa: E402
    Trips,
    difference,
    first_difference,
    load,
    recording,
)
from scripts.validation.trip_version import add_expected_version, check_version  # noqa: E402

KEY = "robot_route_again"
RECORD_TOLERANCE = 1e-9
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


def _fixed_route(frames: list[dict[str, Any]]) -> list[list[float]]:
    """Return the route points of a trip whose route never changed, the goal last."""
    route: list[list[float]] = []
    for frame in frames[1:]:
        if not route or route[-1] != frame["goal"]["current"]:
            route.append(frame["goal"]["current"])
    last = frames[-1]["goal"]["next"]
    return [*route, last] if last is not None else route


def replay(
    row: dict[str, Any], recorded: dict[str, Any], route: list[list[float]]
) -> tuple[dict[str, Any], list[list[float]]]:
    """Drive the rule over the recorded places.

    Returns:
        The rule's record, and the route point after each step.
    """
    params = row["scenario_params"]
    settings, radius = params["simulation_config"], params["robot_config"]["radius"]
    world = _world(params["map_file"], recorded["map_digest"])
    (way,) = world.robot_routes
    places = [tuple(frame["robot"]["position"]) for frame in recorded["steps"]]
    nav = RouteNavigator(
        waypoints=[tuple(point) for point in route],
        pos=places[0],
        proximity_threshold=radius + settings.get("goal_radius", SimulationSettings.goal_radius),
        completion_policy=settings["goal_completion_policy"],
        goal_zone=way.goal_zone,
    )
    rule = RouteAgain(
        world,
        radius=radius,
        margin=settings["robot_route_again_margin_m"],
        after_standing=settings.get("robot_route_again_after_standing", False),
        dt=recorded["dt"],
        start=places[0],
    )
    points = []
    for place in places[1:]:
        nav.update_position(place)
        rule.update(nav)
        points.append([float(value) for value in nav.current_waypoint])
    return rule.record(), points


def finding(
    first: tuple[dict[str, Any], Path], second: tuple[dict[str, Any], Path], tolerance: float
) -> str | None:
    """Return what is wrong with a trip, or None.

    Raises:
        ValueError: If the sides are mixed up, or a trip used another map.
    """
    scene = second[0]["scenario_id"]
    if first[0]["algorithm_metadata"].get(KEY) is not None:
        raise ValueError(f"{scene}: the reference has a new route")
    record = second[0]["algorithm_metadata"].get(KEY)
    if record is None:
        raise ValueError(f"{scene}: no record of a new route")
    x, y = recording(*first), recording(*second)
    if x.get("git_hash") != first[0]["git_hash"] or y.get("git_hash") != second[0]["git_hash"]:
        raise ValueError("Recording has a different simulator version")
    expected, points = replay(second[0], y, _fixed_route(x["steps"]))
    if place := difference(json.loads(json.dumps(expected)), record, RECORD_TOLERANCE, "record"):
        return f"{place} is not what the rule does on this path"
    # A step records the point that its command was made for: the one after the step before.
    for step, frame in enumerate(y["steps"][2:], start=2):
        if difference(points[step - 2], frame["goal"]["current"], RECORD_TOLERANCE):
            return f"step {step} was driven to another point than the rule gives"
    step = expected["targets"][0]["step"] if expected["targets"] else None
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
    add_expected_version(parser)
    parser.add_argument("--reference", type=Path, nargs="+", required=True)
    parser.add_argument("--trips", type=Path, nargs="+", required=True)
    parser.add_argument("--tolerance", type=float, default=0.0)
    args = parser.parse_args(argv)
    reference, trips = load(*args.reference), load(*args.trips)
    for key, (row, _) in trips.items():
        check_version(row, args.expected_version)
        if key in reference:
            check_version(reference[key][0], args.expected_version)
    result = check(reference, trips, tolerance=args.tolerance)
    print(
        f"{result['trips']} trips checked, {len(result['findings'])} with a finding, "
        f"{result['alone']} without a reference"
    )
    for planner, scene, text in result["findings"][:20]:
        print(f"  {planner}, {scene}: {text}")
    return int(bool(result["findings"] or result["alone"] or not result["trips"]))


if __name__ == "__main__":
    logger.disable("robot_sf")  # Silence the map loader only in the standalone process.
    sys.exit(main())
