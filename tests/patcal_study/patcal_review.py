"""Replay only PATCAL diagnostics that need additional review evidence."""

import argparse
import hashlib
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import patcal_run as run
from density_check import patcal_density_check as reservoir
from patcal_analysis import factorial_design
from patcal_design import SWEEPS

BODY_EDGE = "body_edge_exponential_v3"


def batches():
    """Choose original geometry cells and matched controls on the development roster."""
    original = list(run.study_cases())
    fixed_cases = {
        label: [(pattern, case) for pattern, case in original if pattern == label]
        for label in ("fundamental", "head_on")
    }
    settings = [setting for sweep in SWEEPS.values() for setting in sweep]
    yield "fundamental", [*settings, *factorial_design()], fixed_cases["fundamental"]

    # Every old fixed-disc-positive arm, plus both side-swap reference arms.
    pair_settings = [
        {},
        {"angular_n": 1},
        {"relative_velocity_weight": 1.0},
        {"wall_factor": 5.0},
        {"wall_law": BODY_EDGE},
        *(setting for setting in factorial_design() if setting["wall_law"] == BODY_EDGE),
    ]
    yield "head_on", pair_settings, fixed_cases["head_on"]

    lane_cases = [case for name, case in original if name == "lanes"]
    lane_nulls = [
        replace(case, name=f"{case.name}_force_off")
        for case in run.lanes.null_cases()
        if case.speed == "released"
    ]
    yield "lanes-default", [{}], [("lanes", case) for case in lane_cases + lane_nulls]
    yield (
        "lanes-double",
        [{"social_factor": 10.2}],
        [("lanes", case) for case in lane_cases + lane_nulls if case.name.startswith("16x3.5")],
    )

    exits = [case for pattern, case in original if pattern == "arching"]
    narrow = next(case for case in exits if case.name == "door_0.8")
    wide = next(case for case in exits if case.name == "door_2.4")
    yield (
        "exit-default",
        [{}],
        [("arching", case) for case in (narrow, wide, *run.arching.control_cases())],
    )
    yield "exit-faster", [{"mean": 1.34, "std": 0.26}], [("arching", narrow)]


def acquire_batch(output, provenance, settings, cases, workers):
    """Reuse the original atomic cell checkpoints and episode-level summaries."""
    pending, complete = run.make_jobs(output, provenance, settings, cases=cases)
    if pending:
        with ProcessPoolExecutor(
            max_workers=workers, mp_context=multiprocessing.get_context("fork")
        ) as executor:
            complete.extend(executor.map(run.run_cell, pending))
    complete.sort(
        key=lambda cell: (settings.index(cell["design"]["setting"]), cell["design"]["case"]["name"])
    )
    count = sum(len(cell["episodes"]) for cell in complete)
    summary = {
        "sweep": output.name,
        "provenance": provenance,
        "settings": settings,
        "episode_count": count,
        "cells": [run.summarize(cell) for cell in complete],
    }
    if summary["cells"][0]["pattern"] == "lanes":
        summary["paired_force_on_minus_off"] = lane_lifts(complete)
    run.write_json(output / "summary.json", summary)
    print(f"{output.name}: {len(complete)} cells, {count} episodes", flush=True)


def lane_lifts(cells):
    """Use matched replicate indices and only pairs with eligible overlap in both runs."""
    by_name = {cell["design"]["case"]["name"]: cell["episodes"] for cell in cells}
    measures = ("overlap_lane_index", "overlap_band_purity")
    result = {}
    for name in sorted(name for name in by_name if not name.endswith("_force_off")):
        pairs = list(zip(by_name[name], by_name[f"{name}_force_off"], strict=True))
        if any(on["replicate"] != off["replicate"] for on, off in pairs):
            raise ValueError(f"Mismatched lane control replicates for {name}")
        result[name] = {
            measure: run.core.average(
                [
                    on["metrics"][measure] - off["metrics"][measure]
                    for on, off in pairs
                    if on["metrics"][measure] is not None and off["metrics"][measure] is not None
                ]
            )
            for measure in measures
        }
    return result


def vortex_controls():
    """Use the rotation fixture from #10550 at the default development cap."""
    directions = np.tile([[1.0, 0.0], [0.0, 1.0]], (4, 1))
    radii = np.tile([1.01, 1.03], 4)
    start_angles = np.repeat(np.pi / 4 + np.arange(4) * np.pi / 2, 2)
    times = np.arange(22) * 0.1
    results = []
    for omega, expected in ((0.0, False), (0.15, False), (0.20, True), (-0.20, True)):
        angles = start_angles + omega * times[:, None]
        positions = radii[None, :, None] * np.stack((np.cos(angles), np.sin(angles)), axis=-1)
        if omega == 0:
            velocities = np.broadcast_to(0.1 * directions, positions.shape)
            positions += times[:, None, None] * velocities
        else:
            velocities = omega * np.stack((-positions[..., 1], positions[..., 0]), axis=-1)
        trace = run.TrajectoryRecord(positions, velocities, directions, times, 0.1)
        metrics = run.vortex.measure(trace, 0.65)
        if metrics["eligible_crossing_s"] < 2 or metrics["vortex_hit"] is not expected:
            raise ValueError(f"Vortex control failed at {omega} rad/s")
        results.append({"angular_speed_rad_s": omega, **metrics})
    return results


def main():
    """Run a bounded batch or all review batches while retaining restartable cells."""
    named = {name: (settings, cases) for name, settings, cases in batches()}
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("batch", choices=[*named, "reservoir", "vortex", "all"])
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--workers", type=int, default=2, choices=(1, 2))
    args = cli.parse_args()
    run.verify_imports()
    provenance = {
        **run.identity(),
        "review_runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    for name, (settings, cases) in named.items():
        if args.batch in (name, "all"):
            acquire_batch(args.out / name, provenance, settings, cases, args.workers)
    if args.batch in ("reservoir", "all"):
        reservoir_provenance = {
            **provenance,
            "reservoir_geometry_sha256": hashlib.sha256(
                Path(reservoir.__file__).read_bytes()
            ).hexdigest(),
            "initial_lattice_length_m": reservoir.LENGTH_M,
        }
        with patch.object(run.fundamental, "LENGTH_M", reservoir.LENGTH_M):
            acquire_batch(
                args.out / "reservoir",
                reservoir_provenance,
                [{}, *factorial_design()],
                list(reservoir.cases()),
                args.workers,
            )
    if args.batch in ("vortex", "all"):
        records = vortex_controls()
        run.write_json(
            args.out / "vortex" / "controls.json",
            {
                "provenance": provenance,
                "cases": records,
            },
        )
        print(f"vortex: {len(records)} constructed controls", flush=True)


if __name__ == "__main__":
    main()
