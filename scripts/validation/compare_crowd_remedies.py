"""Paired native development trials against the grouped wall-contact profile."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from time import process_time

import numpy as np
from pysocialforce.config import GROUPED_WALL_V1, GroupedWallConfig

from robot_sf.benchmark.runtime_seed_guard import check_simulation_seed
from scripts.validation.calibrate_grouped_walls import BASELINES, HELD_OUT, TRAIN, Case, _measure
from scripts.validation.crowd_remedies import Opening, remedy_factory

SPLITS = {"train": TRAIN, "held-out": HELD_OUT}
SEED_RANGE = range(4461, 4561)
WALL_PROFILE = GroupedWallConfig(aggregation="cap")


@dataclass(frozen=True)
class Remedy:
    """One explicit native force treatment."""

    fluctuation: float = 0.0
    anticipation: bool = False
    contact: bool = False
    yielding: bool = False


SINGLES = {
    "released": Remedy(),
    "grouped-wall": Remedy(),
    "O1-0.05": Remedy(fluctuation=0.05),
    "O1-0.15": Remedy(fluctuation=0.15),
    "O1-0.30": Remedy(fluctuation=0.30),
    "O2": Remedy(anticipation=True),
    "O3": Remedy(contact=True),
    "O4": Remedy(yielding=True),
}
COMBINATIONS = {
    "O1-0.05+O3": Remedy(fluctuation=0.05, contact=True),
    "O2+O3": Remedy(anticipation=True, contact=True),
    "O2+O3+O4": Remedy(anticipation=True, contact=True, yielding=True),
}
PROFILES = SINGLES | COMBINATIONS


def _seeds(path: Path) -> dict[str, list[int]]:
    data = json.loads(path.read_text())
    if not isinstance(data, dict) or set(data) != set(SPLITS):
        raise ValueError(f"Expected development seed lists for {', '.join(SPLITS)}")
    seen: set[int] = set()
    for seeds in data.values():
        if not isinstance(seeds, list) or not seeds:
            raise ValueError("Both splits require at least one development seed")
        for seed in seeds:
            if type(seed) is not int or seed not in SEED_RANGE or seed in seen:
                raise ValueError("Development seeds must be unique integers in the authorized band")
            check_simulation_seed(seed, boundary="crowd remedies")
            seen.add(seed)
    return data


def _trial(profile: str, remedy: Remedy, case: Case, seed: int) -> dict:
    released = profile == "released"
    opening = (
        Opening(case.width, case.depth) if remedy.yielding and case.kind == "counter" else None
    )
    return _measure(
        BASELINES["released"] if released else GROUPED_WALL_V1,
        None if released else WALL_PROFILE,
        case,
        seed,
        force_factory=remedy_factory(
            seed=seed,
            fluctuation=remedy.fluctuation,
            anticipation=remedy.anticipation,
            contact=remedy.contact,
            opening=opening,
        ),
        extra_metrics=True,
    )


def main() -> None:
    """Run one frozen split and save a deterministic receipt plus CPU timings on stderr."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development-manifest", type=Path, required=True)
    parser.add_argument("--split", choices=SPLITS, required=True)
    parser.add_argument("--profiles", nargs="+", choices=PROFILES, default=list(PROFILES))
    parser.add_argument("--first-seed-only", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        seeds = _seeds(args.development_manifest)[args.split]
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    if args.first_seed_only:
        seeds = seeds[:1]
    if len(set(args.profiles)) != len(args.profiles):
        parser.error("Choose each profile once")
    result = {
        "split": args.split,
        "numpy_version": np.__version__,
        "seeds": seeds,
        "cases": [asdict(case) for case in SPLITS[args.split]],
        "wall_profile": asdict(WALL_PROFILE),
        "profiles": {},
    }
    start = process_time()
    for name in args.profiles:
        profile_start = process_time()
        remedy = PROFILES[name]
        rows = {
            case.name: [_trial(name, remedy, case, seed) for seed in seeds]
            for case in SPLITS[args.split]
        }
        result["profiles"][name] = {"remedy": asdict(remedy), "rows": rows}
        print(f"{name}: {process_time() - profile_start:.3f} CPU s", file=sys.stderr, flush=True)
    print(f"Total: {process_time() - start:.3f} CPU s", file=sys.stderr)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
