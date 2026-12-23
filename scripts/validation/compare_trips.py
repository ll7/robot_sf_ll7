"""Compare the trips of two campaign outputs start by start.

Use it for repeated trips and for two settings that must behave alike::

    uv run python scripts/validation/compare_trips.py OUT_A OUT_B

Each OUT is a folder with ``episodes.jsonl`` files at any depth. Trips are matched by planner,
scene and start. Endings, step counts and answers must be equal, and so must every recorded
command, position, goal and event of the paths; numbers may differ by at most ``--tolerance``.
``--endings-only`` leaves the paths out, for outputs without recorded paths. Starts are never
printed. Exit code 1 means a difference, or a trip that only one side has.
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

#: What happened in a step. Planner diagnostics and rewards are left out.
STEP_FIELDS = (
    "robot",
    "pedestrians",
    "pedestrian_groups",
    "goal",
    "controls",
    "collision",
    "events",
)
Key = tuple[str, str, int]


def load(folder: Path) -> dict[Key, tuple[dict[str, Any], Path]]:
    """Return the rows of an output by planner, scene and start."""
    rows: dict[Key, tuple[dict[str, Any], Path]] = {}
    for file in sorted(folder.rglob("episodes.jsonl")):
        planner = file.parent.name.split("__")[0]
        for line in file.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            key = (planner, row["scenario_id"], row["seed"])
            if key in rows:
                raise ValueError(f"{planner}, {row['scenario_id']}: the same trip twice")
            rows[key] = (row, file.parent)
    if not rows:
        raise ValueError(f"no trips in {folder}")
    return rows


def path_of(row: dict[str, Any], folder: Path) -> list[dict[str, Any]]:
    """Return the recorded steps of a trip."""
    entry = row.get("episode_trajectory")
    if not entry:
        raise ValueError("a trip has no recorded path; use --endings-only")
    payload = json.loads(gzip.decompress((folder / entry["path"]).read_bytes()))
    return [{key: step.get(key) for key in STEP_FIELDS} for step in payload["steps"]]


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
    return None if same else where or "value"


def compare(first: Path, second: Path, *, tolerance: float, endings_only: bool) -> dict[str, Any]:
    """Compare two outputs.

    Returns:
        Counts, and for each differing trip its planner, scene, first step and field.
    """
    left, right = load(first), load(second)
    result: dict[str, Any] = {
        "trips": len(left.keys() & right.keys()),
        "only_first": len(left.keys() - right.keys()),
        "only_second": len(right.keys() - left.keys()),
        "different": [],
    }
    for key in sorted(left.keys() & right.keys()):
        (a, folder_a), (b, folder_b) = left[key], right[key]
        found = None
        for name in ("termination_reason", "steps", "outcome"):
            if difference(a[name], b[name], tolerance):
                found = (None, name)
                break
        if not endings_only:
            steps = zip(path_of(a, folder_a), path_of(b, folder_b), strict=False)
            for index, (x, y) in enumerate(steps):
                if place := difference(x, y, tolerance):
                    found = (index, place.lstrip("."))
                    break
        if found:
            ending = f"{a['termination_reason']} -> {b['termination_reason']}"
            result["different"].append((*key[:2], *found, ending))
    return result


def main(argv: list[str] | None = None) -> int:
    """Print the comparison.

    Returns:
        1 when anything differs, otherwise 0.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("first", type=Path)
    parser.add_argument("second", type=Path)
    parser.add_argument("--tolerance", type=float, default=0.0)
    parser.add_argument("--endings-only", action="store_true")
    parser.add_argument("--common", action="store_true", help="ignore trips that one side lacks")
    args = parser.parse_args(argv)
    result = compare(
        args.first, args.second, tolerance=args.tolerance, endings_only=args.endings_only
    )
    different = result["different"]
    print(
        f"{result['trips']} trips on both sides, {len(different)} different, "
        f"{result['only_first']} only in the first, {result['only_second']} only in the second"
    )
    for planner, count in sorted(Counter(d[0] for d in different).items()):
        print(f"  {planner}: {count}")
    for planner, scene, step, place, ending in different[:20]:
        print(f"  {planner}, {scene}: step {step}, {place}, {ending}")
    lacking = result["only_first"] + result["only_second"]
    return int(bool(different) or (bool(lacking) and not args.common) or not result["trips"])


if __name__ == "__main__":
    sys.exit(main())
