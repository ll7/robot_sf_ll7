"""Check the radius that ORCA's solver held for every person in every recorded decision.

    uv run python -m scripts.validation.check_solver_radii --trips OUT ... --radius 0.40 \\
        --expected-version COMMIT

Each OUT is a folder with ``episodes.jsonl`` files at any depth. The conditions ``orca_walking_gap`` and
``orca_walking_gap_events`` give people who walk the margin that people who stand already have, so the
solver must hold the same radius for everybody. A trip gets a finding if

* its settings name no margin to people who walk,
* a decision has no radius for somebody whom the planner observed, or one too many,
* a radius is another one than ``--radius``,
* the counts in the row are not those of the path.

Starts are never printed. Exit code 1 means a finding: such a trip does not count.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from itertools import pairwise
from pathlib import Path
from typing import Any

from scripts.validation.compare_trips import load, recording
from scripts.validation.trip_version import add_expected_version, check_version

#: The solver works in single precision and the record rounds to six digits.
TOLERANCE_M = 1e-6


def finding(row: dict[str, Any], recorded: dict[str, Any], radius: float) -> str | None:
    """Return what is wrong with a trip, or None."""
    metadata = row["algorithm_metadata"]
    runtime = metadata.get("planner_runtime") or {}
    margin = (metadata.get("config") or {}).get("orca_walking_margin_m", 0.0)
    if not margin or runtime.get("walking_margin_m") != margin:
        return "no margin to people who walk"
    counts: dict[str, Counter[str]] = {}
    frames = recorded["steps"]
    # Frame k holds the decision that the planner made on what it saw in frame k - 1.
    for step, (before, frame) in enumerate(pairwise(frames), start=1):
        radii = frame["planner"].get("solver_radius_m") or []
        stands = frame["planner"].get("solver_stands") or []
        seen = sum(person["observed_row"] is not None for person in before["pedestrians"])
        if not len(radii) == len(stands) == seen:
            return f"step {step}: {len(radii)} radii for {seen} observed people"
        for value, standing in zip(radii, stands, strict=True):
            if value is None or abs(value - radius) > TOLERANCE_M:
                return f"step {step}: radius {value}"
            counts.setdefault("stands" if standing else "walks", Counter())[str(value)] += 1
    if runtime["solver_radius_person_steps"] != counts:
        return "the counts of the row are not those of the path"
    return None


def main(argv: list[str] | None = None) -> int:
    """Print the findings and the person-steps by group.

    Returns:
        1 for a finding, otherwise 0.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_expected_version(parser)
    parser.add_argument("--trips", type=Path, nargs="+", required=True)
    parser.add_argument("--radius", type=float, required=True, help="in metres, for everybody")
    args = parser.parse_args(argv)
    findings, total = [], {"walks": Counter(), "stands": Counter()}
    trips = load(*args.trips)
    for (planner, scene, _), (row, folder) in trips.items():
        check_version(row, args.expected_version)
        if text := finding(row, recording(row, folder), args.radius):
            findings.append((planner, scene, text))
            continue
        for group, counts in row["algorithm_metadata"]["planner_runtime"][
            "solver_radius_person_steps"
        ].items():
            total[group].update(counts)
    print(f"{len(trips)} trips checked, {len(findings)} with a finding")
    print(json.dumps({group: dict(counts) for group, counts in total.items()}))
    for planner, scene, text in findings[:20]:
        print(f"  {planner}, {scene}: {text}")
    return int(bool(findings))


if __name__ == "__main__":
    sys.exit(main())
