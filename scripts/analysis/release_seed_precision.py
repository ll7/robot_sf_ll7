#!/usr/bin/env python3
"""Size release seed blocks from the published Robot SF 0.0.8 episode rows."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
import tarfile
from collections import defaultdict
from pathlib import Path, PurePosixPath
from statistics import NormalDist
from typing import ClassVar, NamedTuple

import numpy as np
from scipy.stats import t

PILOT_SHA256 = "0b4585705c0655982ac64e94ff09bb3e65340c26494cb386c4ff0c0c21f1bbfc"
PILOT_SHAPE = (14, 48, 30)
DT_SECONDS = 0.1
MAX_SEEDS = 600
Z = NormalDist().inv_cdf(0.975)


class Metric(NamedTuple):
    """A named precision target in the stored metric's units."""

    key: str
    label: str
    unit: str
    cell_target: float
    pool_target: float
    rate: bool = False


METRICS = (
    Metric("success", "Success", "fraction", 0.10, 0.02, True),
    Metric("collision", "Any collision", "fraction", 0.10, 0.02, True),
    Metric("ped_collisions", "Pedestrian contacts", "events/episode", 0.10, 0.05),
    Metric("wall_collisions", "Obstacle contacts", "events/episode", 0.10, 0.05),
    Metric("min_clearance", "Minimum pedestrian surface clearance", "m", 0.10, 0.10),
    Metric("exposure", "Close-clearance exposure", "s", 0.50, 0.25),
    Metric("time_all", "Time to goal with failures at the limit", "fraction", 0.05, 0.025),
    Metric("time_success", "Time to goal among successes", "fraction", 0.05, 0.025),
)


class Estimate(NamedTuple):
    """Pilot estimate, supporting episodes, half-width at 30 and required seeds."""

    mean: float | None = None
    support: int = 0
    half_width: float | None = None
    required: int | None = None


class Result(NamedTuple):
    """Precision estimates for one cell, planner pool or full matrix."""

    scope: str
    planner: str
    scenario: str
    estimates: tuple[Estimate, ...]


class Pilot:
    """Load only the fields used for sizing and enforce the published matrix shape."""

    # The archive has a single named root, then payload/runs/<arm>/episodes.jsonl.
    PATH_TAIL: ClassVar[tuple[str, str]] = ("payload", "runs")

    def __init__(self, path: Path) -> None:
        """Verify the archive identity, then read the members without extracting files."""
        with path.open("rb") as source:
            if hashlib.file_digest(source, "sha256").hexdigest() != PILOT_SHA256:
                raise ValueError("archive SHA-256 differs from the published 0.0.8 main bundle")
            source.seek(0)
            with tarfile.open(fileobj=source, mode="r|gz") as archive:
                self.cells = self._read_cells(archive)
        planners, scenarios, seed_count = PILOT_SHAPE
        self.planners = sorted({planner for planner, _ in self.cells})
        self.scenarios = sorted({scenario for _, scenario in self.cells})
        seed_sets = {tuple(sorted(rows)) for rows in self.cells.values()}
        if (
            len(self.planners) != planners
            or len(self.scenarios) != scenarios
            or len(self.cells) != planners * scenarios
            or len(seed_sets) != 1
            or len(next(iter(seed_sets))) != seed_count
        ):
            raise ValueError("expected a complete 14 × 48 × 30 grid of aligned seed blocks")
        self.seeds = next(iter(seed_sets))

    @classmethod
    def _read_cells(cls, archive: tarfile.TarFile) -> dict:
        cells = defaultdict(dict)
        for member in archive:
            parts = PurePosixPath(member.name).parts
            if len(parts) != 5 or parts[1:3] != cls.PATH_TAIL or parts[-1] != "episodes.jsonl":
                continue
            episode_file = archive.extractfile(member)
            if episode_file is None:
                raise ValueError("episode archive member has no file content")
            with episode_file:
                for line in episode_file:
                    row = json.loads(line)
                    cell = cells[row["planner_key"], row["scenario_id"]]
                    if row["kinematics"] != "differential_drive" or row["seed"] in cell:
                        raise ValueError("unexpected kinematics or duplicate planner/scenario/seed")
                    cell[row["seed"]] = metric_values(row)
        return cells

    def array(self, planner: str, scenario: str) -> np.ndarray:
        """Return aligned seed-by-metric data for a planner and scenario."""
        return np.asarray([self.cells[planner, scenario][seed] for seed in self.seeds])


def metric_values(row: dict) -> tuple[float, ...]:
    """Keep zeros for observed events and use NaN for undefined distances or times."""
    metrics = row["metrics"]
    success = metrics["success"]
    collision = row["outcome"]["collision_event"]
    if collision != (metrics["total_collision_count"] > 0) or (success and collision):
        raise ValueError("inconsistent collision or success flags")
    no_pedestrians = (
        row["interaction_exposure"]["interaction_exposure_status"] == "not_derivable_no_pedestrians"
    )
    return (
        float(success),
        float(collision),
        metrics["ped_collision_count"],
        metrics["obstacle_collision_count"],
        math.nan if no_pedestrians else metrics["min_clearance"],
        metrics["near_misses"] * DT_SECONDS,
        metrics["time_to_goal_norm"],
        metrics["time_to_goal_norm_success_only"] if success else math.nan,
    )


def wilson_half_width(probability: float, count: int) -> float:
    """Return half the total 95% Wilson score interval width."""
    variance = probability * (1 - probability)
    return Z * math.sqrt(variance / count + Z**2 / (4 * count**2)) / (1 + Z**2 / count)


SEED_COUNTS = np.arange(2, MAX_SEEDS + 1)
T_FACTORS = t.ppf(0.975, SEED_COUNTS - 1) / np.sqrt(SEED_COUNTS)
OVER_BAND = MAX_SEEDS + 1


def first_t_size(sd: float, target: float) -> int:
    """Find the first Student-t half-width at or below target."""
    index = np.searchsorted(-T_FACTORS, -target / sd) if sd else 0
    return min(int(index) + 2, OVER_BAND)


def cell_estimate(values: np.ndarray, metric: Metric) -> Estimate:
    """Size a single cell, accounting for unavailable outcomes at the pilot support rate."""
    observed = values[np.isfinite(values)]
    count = len(observed)
    if count < 2:
        return Estimate(float(observed[0]) if count else None, count)
    mean = float(observed.mean())
    if metric.rate:
        required = next(
            (
                n
                for n in range(2, MAX_SEEDS + 1)
                if wilson_half_width(mean, n) <= metric.cell_target
            ),
            OVER_BAND,
        )
        return Estimate(mean, count, wilson_half_width(mean, count), required)
    sd = float(observed.std(ddof=1))
    half_width = float(T_FACTORS[count - 2] * sd)
    required_supported = first_t_size(sd, metric.cell_target)
    required = math.ceil(required_supported * len(values) / count)
    return Estimate(mean, count, half_width, min(required, OVER_BAND))


def pooled_estimate(values: np.ndarray, metric: Metric) -> Estimate:
    """Size a pooled mean using the seed-level contributions to its ratio of sums."""
    # Rows are seeds and columns are fixed cells. A missing value adds to neither sum.
    eligible = np.isfinite(values)
    per_seed_total = np.where(eligible, values, 0).sum(axis=1)
    per_seed_count = eligible.sum(axis=1)
    support = int(per_seed_count.sum())
    if np.count_nonzero(per_seed_count) < 2:
        return Estimate(float(per_seed_total.sum() / support) if support else None, support)
    mean = float(per_seed_total.sum() / support)
    influence = (per_seed_total - mean * per_seed_count) / per_seed_count.mean()
    sd = float(influence.std(ddof=1))
    return Estimate(
        mean, support, float(T_FACTORS[len(values) - 2] * sd), first_t_size(sd, metric.pool_target)
    )


def analyse(pilot: Pilot) -> list[Result]:
    """Compute each cell, each fixed-scenario planner pool and the full matrix pool."""
    results = []
    planner_data = []
    for planner in pilot.planners:
        cells = []
        for scenario in pilot.scenarios:
            data = pilot.array(planner, scenario)
            cells.append(data)
            estimates = tuple(cell_estimate(data[:, i], metric) for i, metric in enumerate(METRICS))
            results.append(Result("cell", planner, scenario, estimates))
        data = np.stack(cells, axis=1)
        planner_data.append(data)
        results.append(pooled_result(data, "planner", planner))
    results.append(pooled_result(np.concatenate(planner_data, axis=1), "matrix", ""))
    return results


def pooled_result(data: np.ndarray, scope: str, planner: str) -> Result:
    """Reduce a seed × cell × metric array to one pooled result row."""
    estimates = tuple(pooled_estimate(data[:, :, i], metric) for i, metric in enumerate(METRICS))
    return Result(scope, planner, "", estimates)


def show_count(count: int | None) -> str:
    """Label estimates outside the candidate seed band and unavailable estimates."""
    if count is None:
        return "—"
    return f">{MAX_SEEDS}" if count == OVER_BAND else str(count)


def write_csv(results: list[Result]) -> None:
    """Write a compact row for each planner/scenario and each pool."""
    writer = csv.writer(sys.stdout, lineterminator="\n")
    fields = [
        f"{metric.key}_{stat}"
        for metric in METRICS
        for stat in ("mean", "support", "half_width_at_30", "seeds_needed")
    ]
    writer.writerow(["scope", "planner", "scenario", *fields])
    for result in results:
        stats = []
        for mean, support, width, count in result.estimates:
            stats.extend(
                [
                    "" if mean is None else f"{mean:.8g}",
                    support,
                    "" if width is None else f"{width:.8g}",
                    show_count(count),
                ]
            )
        writer.writerow([*result[:3], *stats])


def write_summary(results: list[Result]) -> None:
    """Write the seed-count and boundary tables for the campaign planning note."""
    cells = [row for row in results if row.scope == "cell"]
    planners = [row for row in results if row.scope == "planner"]
    print(
        "| Metric (unit) | Target cell / pool | Cell n median / p90 / max | Cells at ≤30 |"
        " Undefined | Planner pool n min–max | Matrix n |"
    )
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for i, metric in enumerate(METRICS):
        counts = [row.estimates[i].required for row in cells]
        defined = sorted(n for n in counts if n is not None)
        cell_quantiles = [defined[math.ceil(q * len(defined)) - 1] for q in (0.5, 0.9, 1)]
        pooled = [row.estimates[i].required for row in planners]
        pool_range = f"{show_count(min(pooled))}–{show_count(max(pooled))}"
        print(
            f"| {metric.label} ({metric.unit}) | {metric.cell_target:g} / {metric.pool_target:g} | "
            f"{' / '.join(map(show_count, cell_quantiles))} | {sum(n <= 30 for n in defined)} | "
            f"{counts.count(None)} | {pool_range} | {show_count(results[-1].estimates[i].required)} |"
        )
    print("\n| Pilot rate | 0/30 | 1/30 | 2–28/30 | 29/30 | 30/30 |")
    print("| --- | ---: | ---: | ---: | ---: | ---: |")
    for i, metric in enumerate(METRICS):
        if metric.rate:
            events = []
            for row in cells:
                mean = row.estimates[i].mean
                assert mean is not None, "Rate metrics are defined for every pilot episode"
                events.append(round(mean * PILOT_SHAPE[2]))
            interior = sum(1 < k < PILOT_SHAPE[2] - 1 for k in events)
            print(
                f"| {metric.label} | {events.count(0)} | {events.count(1)} | {interior} | "
                f"{events.count(29)} | {events.count(30)} |"
            )


def main() -> None:
    """Print the release planning tables or the full table as CSV."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="published 0.0.8 main bundle tar.gz")
    parser.add_argument("--format", choices=("markdown", "csv"), default="markdown")
    args = parser.parse_args()
    results = analyse(Pilot(args.archive))
    if args.format == "csv":
        write_csv(results)
    else:
        write_summary(results)


if __name__ == "__main__":
    main()
