"""Repeat the corridor metric with an upstream walking reservoir."""

import argparse
import hashlib
import json
import multiprocessing
import resource
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch

import patcal_run as run

LENGTH_M = 32.0
POPULATIONS = (120, 154, 184)


def cases():
    """Target the three nominal densities of the comparable historical cells."""
    for population in POPULATIONS:
        yield (
            "fundamental",
            run.core.Case(f"reservoir_n{population}", 100, 10, settings={"population": population}),
        )


def main():
    """Run the reservoir check for the reference and the frozen factorial arms."""
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--factorial", type=Path, required=True)
    cli.add_argument("--workers", type=int, default=8, choices=range(1, 13))
    args = cli.parse_args()
    run.verify_imports()
    started = time.monotonic()
    provenance = {
        **run.identity(),
        "density_check_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "initial_lattice_length_m": LENGTH_M,
    }
    settings = [{}, *json.loads(args.factorial.read_text())]
    output = args.out / "density-check"
    with (
        patch.object(run.fundamental, "LENGTH_M", LENGTH_M),
        patch.object(run, "study_cases", cases),
    ):
        pending, complete = run.make_jobs(output, provenance, settings)
        if pending:
            with ProcessPoolExecutor(
                max_workers=args.workers, mp_context=multiprocessing.get_context("fork")
            ) as executor:
                complete.extend(executor.map(run.run_cell, pending))
    complete.sort(
        key=lambda cell: (
            settings.index(cell["design"]["setting"]),
            cell["design"]["case"]["name"],
        )
    )
    summary = {
        "provenance": provenance,
        "sweep": "density-check",
        "settings": settings,
        "episode_count": sum(len(cell["episodes"]) for cell in complete),
        "cells": [run.summarize(cell) for cell in complete],
    }
    run.write_json(output / "summary.json", summary)
    children = resource.getrusage(resource.RUSAGE_CHILDREN)
    cpu = children.ru_utime + children.ru_stime + time.process_time()
    print(
        f"density-check: {len(complete)} cells, {summary['episode_count']} episodes, "
        f"{cpu:.1f} CPU s, {time.monotonic() - started:.1f} wall s"
    )


if __name__ == "__main__":
    main()
