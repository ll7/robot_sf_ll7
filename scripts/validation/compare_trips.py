"""Compare the trips of two campaign outputs start by start.

Use it for repeated trips and for two settings that must behave alike::

    uv run python scripts/validation/compare_trips.py --first OUT_A ... --second OUT_B ...

Each OUT is a folder with ``episodes.jsonl`` files at any depth. Trips are matched by planner,
scene and start; a trip that occurs twice on one side is an error, also across folders. Every
column of every recorded step is compared, the forces on the robot, the events, and the outcome,
metrics and event list of the row. A path must hold the reset and every step of its row. Numbers may
differ by at most ``--tolerance``. Left out are commits, checksums, file names and computing
times. ``--no-paths`` compares only the rows, for outputs without recorded paths. Starts are
never printed. Exit code 1 means a difference, or a trip that only one side has.

``--until-new-route`` checks a condition that plans the robot's route again against its reference::

    uv run python scripts/validation/compare_trips.py --until-new-route --common \\
        --first REFERENCE ... --second NEW_ROUTE ...

Each trip must equal its reference up to the step after which its route changed for the first time,
and to the end if it never changed. A late start must have begun in every trip.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import sys
from collections import Counter
from math import isnan
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Iterable

#: What a row says about the trip itself.
ROW_FIELDS = ("termination_reason", "steps", "status", "outcome", "metrics", "safety_predicates")
#: Parts of the path file beside the steps that describe the trip.
FILE_FIELDS = ("dt", "horizon", "map_digest", "actor_geometry", "events", "robot_force_samples")
Key = tuple[str, str, int]
Trips = dict[Key, tuple[dict[str, Any], Path]]


def load(*folders: Path) -> Trips:
    """Return the rows of one side by planner, scene and start."""
    rows: Trips = {}
    for file in sorted(file for folder in folders for file in folder.rglob("episodes.jsonl")):
        planner = file.parent.name.split("__")[0]
        for line in file.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            key = (planner, row["scenario_id"], row["seed"])
            if key in rows:
                raise ValueError(f"{planner}, {row['scenario_id']}: the same trip twice")
            rows[key] = (row, file.parent)
    if not rows:
        raise ValueError("no trips")
    return rows


def recording(row: dict[str, Any], folder: Path) -> dict[str, Any]:
    """Return the recorded trip, after checking the file against its row."""
    entry = row.get("episode_trajectory")
    if not entry:
        raise ValueError("a trip has no recorded path; use --no-paths")
    content = (folder / entry["path"]).read_bytes()
    if hashlib.sha256(content).hexdigest() != entry["sha256"]:
        raise ValueError(f"damaged path file in {row['scenario_id']}")
    recorded = json.loads(gzip.decompress(content))
    if len(recorded["steps"]) != row["steps"] + 1:  # the state at the reset, then every step
        raise ValueError(f"incomplete path in {row['scenario_id']}")
    return recorded


def difference(a: Any, b: Any, tolerance: float, where: str = "") -> str | None:
    """Return the place of the first difference, or None."""
    if isinstance(a, dict) and isinstance(b, dict):
        for key in sorted({*a, *b}):
            if key not in a or key not in b:
                return f"{where}.{key}"
            if found := difference(a[key], b[key], tolerance, f"{where}.{key}"):
                return found
        return None
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return f"{where} (length)"
        return next(
            (f for x, y in zip(a, b, strict=True) if (f := difference(x, y, tolerance, where))),
            None,
        )
    numbers = all(isinstance(v, int | float) and not isinstance(v, bool) for v in (a, b))
    same = abs(a - b) <= tolerance if numbers else a == b
    if numbers and isnan(a) and isnan(b):
        return None
    return None if same else where or "value"


def _events(row: dict[str, Any]) -> Any:
    """Return the event list of a row without the commit it names."""
    ledger = row.get("event_ledger")
    if not isinstance(ledger, dict):
        return ledger
    return {key: value for key, value in ledger.items() if key != "software_commit"}


def first_difference(
    first: tuple[dict[str, Any], Path],
    second: tuple[dict[str, Any], Path],
    tolerance: float,
    *,
    paths: bool,
) -> tuple[int | None, str] | None:
    """Return the step and column where two trips differ first. Row fields have no step."""
    a, b = first[0], second[0]
    if paths:
        x, y = recording(*first), recording(*second)
        for index, (p, q) in enumerate(zip(x["steps"], y["steps"], strict=False)):
            if place := difference(p, q, tolerance):
                return index, place.lstrip(".")
        if len(x["steps"]) != len(y["steps"]):
            return min(len(x["steps"]), len(y["steps"])), "number of recorded steps"
        for name in FILE_FIELDS:
            if place := difference(x.get(name), y.get(name), tolerance, name):
                return None, place
    for name in ROW_FIELDS:
        if place := difference(a.get(name), b.get(name), tolerance, name):
            return None, place
    place = difference(_events(a), _events(b), tolerance, "event_ledger")
    return (None, place) if place else None


def _new_route_step(first: dict[str, Any], second: dict[str, Any]) -> int | None:
    """Return the step after which the second trip's route changed first, or None if it never did.

    Raises:
        ValueError: If the reference has the rule too, or the second trip has no record of it.
    """
    key = "robot_route_again"
    if first.get("algorithm_metadata", {}).get(key) is not None:
        raise ValueError(f"{first['scenario_id']}: the reference has a new route")
    record = second.get("algorithm_metadata", {}).get(key)
    if record is None:
        raise ValueError(f"{second['scenario_id']}: no new-route record on the second side")
    return next((route["step"] for route in record["routes"] if route["points"]), None)


def first_difference_before_new_route(
    first: tuple[dict[str, Any], Path], second: tuple[dict[str, Any], Path], tolerance: float
) -> tuple[int | None, str] | None:
    """Return where a trip leaves its reference although its route had not changed yet."""
    step = _new_route_step(first[0], second[0])
    started = second[0]["algorithm_metadata"]["robot_route_again"]["started_step"]
    if started is None:
        return None, "the late start never began"
    if step is None:
        return first_difference(first, second, tolerance, paths=True)
    if step < started:
        return step, "a new route before the late start began"
    x, y = recording(*first), recording(*second)
    if min(len(x["steps"]), len(y["steps"])) <= step:
        return step, "a trip that ends before its route changed"
    for index in range(step + 1):
        if place := difference(x["steps"][index], y["steps"][index], tolerance):
            return index, place.lstrip(".")
    return None


def compare(
    left: Trips,
    right: Trips,
    *,
    tolerance: float,
    paths: bool = True,
    until_new_route: bool = False,
) -> dict[str, Any]:
    """Compare two sides.

    Returns:
        Counts, and for each differing trip its planner, scene, first step and field.
    """
    result: dict[str, Any] = {
        "trips": len(left.keys() & right.keys()),
        "only_first": len(left.keys() - right.keys()),
        "only_second": len(right.keys() - left.keys()),
        "different": [],
    }
    for key in sorted(left.keys() & right.keys()):
        if until_new_route:
            found = first_difference_before_new_route(left[key], right[key], tolerance)
        else:
            found = first_difference(left[key], right[key], tolerance, paths=paths)
        if found:
            ending = " -> ".join(side[key][0]["termination_reason"] for side in (left, right))
            result["different"].append((*key[:2], *found, ending))
    return result


def report(result: dict[str, Any]) -> Iterable[str]:
    """Return the lines to print."""
    different = result["different"]
    yield (
        f"{result['trips']} trips on both sides, {len(different)} different, "
        f"{result['only_first']} only in the first, {result['only_second']} only in the second"
    )
    for planner, count in sorted(Counter(d[0] for d in different).items()):
        yield f"  {planner}: {count}"
    for planner, scene, step, place, ending in different[:20]:
        yield f"  {planner}, {scene}: step {step}, {place}, {ending}"


def main(argv: list[str] | None = None) -> int:
    """Print the comparison.

    Returns:
        1 when anything differs, otherwise 0.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--first", type=Path, nargs="+", required=True)
    parser.add_argument("--second", type=Path, nargs="+", required=True)
    parser.add_argument("--tolerance", type=float, default=0.0)
    parser.add_argument("--no-paths", action="store_true")
    parser.add_argument("--common", action="store_true", help="ignore trips that one side lacks")
    parser.add_argument("--until-new-route", action="store_true", help="see above")
    args = parser.parse_args(argv)
    if args.until_new_route and args.no_paths:
        parser.error("--until-new-route needs the recorded paths")
    result = compare(
        load(*args.first),
        load(*args.second),
        tolerance=args.tolerance,
        paths=not args.no_paths,
        until_new_route=args.until_new_route,
    )
    print("\n".join(report(result)))
    lacking = result["only_first"] + result["only_second"]
    failed = result["different"] or not result["trips"] or (lacking and not args.common)
    return int(bool(failed))


if __name__ == "__main__":
    sys.exit(main())
