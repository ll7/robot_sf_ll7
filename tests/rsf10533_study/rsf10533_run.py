"""Run and archive the opt-in RSF10533 release-plant campaign."""

import argparse
import hashlib
import json
import multiprocessing
import os
import resource
import subprocess
import sys
import time
import tomllib
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, fields
from importlib.metadata import version
from pathlib import Path

PLANT_SHA = "373dbfde4f39667cf9e8732dabe7df5118bdeab1"
PACKAGES = ("numpy", "scipy", "numba", "llvmlite")
THREAD_SETTINGS = (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMBA_NUM_THREADS",
)
MAX_WORKERS = 6
WORKER_CPU_SECONDS = 1050
BINARY_METRICS = {
    "passed",
    "departed",
    "passed_on_opposite_side",
    "overlap_collision_disc",
    "overlap_force_disc",
    "other_encounter_criteria_met",
    "arch_hit",
    "vortex_hit",
    "doorway_hit",
}


def git(root, *args):
    """Read Git metadata without updating the detached worktree index."""
    return subprocess.check_output(
        ["git", "--no-optional-locks", "-C", str(root), *args],
        text=True,
    ).strip()


def activate_plant(plant):
    """Require the clean release and fail if either simulator package comes from elsewhere."""
    if git(plant, "rev-parse", "HEAD") != PLANT_SHA or git(plant, "status", "--porcelain"):
        raise ValueError("A clean worktree at the exact 0.0.8 plant SHA is required")
    if git(plant, "rev-parse", "--show-toplevel") != str(plant):
        raise ValueError("Plant must be the worktree root")
    sys.dont_write_bytecode = True
    sys.path[0:0] = [str(plant), str(plant / "fast-pysf")]
    from pysocialforce import simulator

    from robot_sf.research import emergent_phenomena

    origins = {
        module.__name__: str(Path(module.__file__).resolve().relative_to(plant))
        for module in (simulator, emergent_phenomena)
    }
    environment = {name: version(name) for name in PACKAGES}
    lock = tomllib.loads((plant / "uv.lock").read_text())
    for name in PACKAGES:
        locked = {p["version"] for p in lock["package"] if p["name"] == name}
        if environment[name] not in locked:
            raise ValueError(f"{name} must match the release lock")
    return origins, environment


def registry():
    """Load case plans only after binding the experiment to the release checkout."""
    import rsf10533_arching as arch
    import rsf10533_fundamental as fd
    import rsf10533_head_on as head
    import rsf10533_lanes as lanes
    import rsf10533_supplement as extra
    import rsf10533_vortex as vortex

    studies = {
        name: (module.cases(), module.execute, module.verdict)
        for name, module in (
            ("fundamental", fd),
            ("head_on", head),
            ("arching", arch),
            ("lanes", lanes),
            ("vortex", vortex),
        )
    }
    studies["doorway"] = extra.doorway_cases(), extra.doorway_execute, None
    studies["doorway_null"] = extra.doorway_null_cases(), extra.doorway_execute, None
    studies["group"] = extra.group_cases(), extra.group_execute, None
    studies["lanes_null"] = lanes.null_cases(), lanes.execute, None
    studies["arching_controls"] = arch.control_cases(), arch.execute, None
    return studies


def write_json(path, value):
    """Write strict JSON, refusing NaN and infinity."""
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def limit_worker():
    """Enforce the per-process share of the aggregate study CPU budget."""
    resource.setrlimit(resource.RLIMIT_CPU, (WORKER_CPU_SECONDS, WORKER_CPU_SECONDS))


def run_episode(job):
    """Acquire one episode, save its native trace, and return its measured row."""
    import numpy as np

    name, case, replicate, seed, execute, out = job
    episode = f"{name}__{case.speed}__{case.name}__{replicate:02d}"
    start = time.process_time()
    trace, metrics = execute(case, seed)
    relpath = Path("trajectories") / f"{episode}.npz"
    np.savez_compressed(
        out / relpath,
        times=trace.times,
        positions=trace.positions,
        velocities=trace.velocities,
        directions=trace.desired_directions,
    )
    return {
        "pattern": name,
        "cell": case.name,
        "speed": case.speed,
        "replicate": replicate,
        "seed": seed,
        "trajectory": str(relpath),
        "worker_cpu_s": time.process_time() - start,
        "metrics": metrics,
    }


def summarize(rows, studies):
    """Aggregate episode-level uncertainty within each geometry and speed."""
    from rsf10533_core import average, fraction
    from rsf10533_supplement import doorway_verdict

    summary = {}
    for name, (cases, _, verdict) in studies.items():
        cells = []
        for case in cases:
            subset = [
                row["metrics"]
                for row in rows
                if (row["pattern"], row["speed"], row["cell"]) == (name, case.speed, case.name)
            ]
            if not subset:
                continue
            metrics = {
                metric: (fraction if metric in BINARY_METRICS else average)(
                    [item[metric] for item in subset]
                )
                for metric in subset[0]
            }
            cells.append(
                {
                    "case": asdict(case),
                    "n": len(subset),
                    "metrics": metrics,
                    "verdict": verdict(metrics) if verdict is not None else "descriptive",
                }
            )
        summary[name] = cells
    doorway_nulls = {
        (cell["case"]["speed"], cell["case"]["name"]): cell
        for cell in summary.get("doorway_null", [])
    }
    for cell in summary.get("doorway", []):
        case = cell["case"]
        control = doorway_nulls.get((case["speed"], case["name"]))
        if control is None or cell["n"] != control["n"]:
            cell["verdict"] = "not measurable"
        else:
            cell["verdict"] = doorway_verdict(cell["metrics"], control["metrics"])
    for cell in summary.get("lanes", []):
        case = cell["case"]
        rows_by_pattern = {
            pattern: {
                row["replicate"]: row["metrics"]
                for row in rows
                if (row["pattern"], row["speed"], row["cell"])
                == (pattern, case["speed"], case["name"])
            }
            for pattern in ("lanes", "lanes_null")
        }
        interaction, null = rows_by_pattern["lanes"], rows_by_pattern["lanes_null"]
        pairs = [(interaction[index], null[index]) for index in sorted(interaction.keys() & null)]
        cell["paired_minus_null"] = {
            metric: average(
                [
                    full[metric] - control[metric]
                    for full, control in pairs
                    if full[metric] is not None and control[metric] is not None
                ]
            )
            for metric in ("overlap_lane_index", "overlap_band_purity")
        }
    return summary


def checksum(path):
    """Hash a file's exact bytes."""
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def write_checksums(out):
    """Bind all completed bundle files to a standard SHA256SUMS inventory."""
    files = sorted(path for path in out.rglob("*") if path.is_file() and path.name != "SHA256SUMS")
    (out / "SHA256SUMS").write_text(
        "".join(f"{checksum(path)}  {path.relative_to(out)}\n" for path in files)
    )


def parse_args():
    """Parse explicit plant, seed-roster, output and worker inputs."""
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--plant", type=Path, required=True)
    cli.add_argument("--seed-file", type=Path, required=True, help="Approved development roster")
    cli.add_argument("--output", type=Path, required=True, help="New run directory")
    cli.add_argument("--workers", type=int, choices=range(1, MAX_WORKERS + 1), default=4)
    cli.add_argument(
        "--pilot", action="store_true", help="Run one replicate per cell for runtime checks"
    )
    cli.add_argument(
        "--doorway-only", action="store_true", help="Run doorway cells and their matched nulls only"
    )
    return cli.parse_args()


def main():
    """Acquire the fixed campaign and write its manifest and verified inputs."""
    args = parse_args()
    start = time.perf_counter()
    for setting in THREAD_SETTINGS:
        os.environ[setting] = "1"
    plant = args.plant.resolve()
    origins, versions = activate_plant(plant)
    from pysocialforce.config import SimulatorConfig

    studies = registry()
    if args.doorway_only:
        studies = {name: studies[name] for name in ("doorway", "doorway_null")}
    seeds = [int(value) for value in args.seed_file.read_text().split()]
    required = max(case.replicates for cases, _, _ in studies.values() for case in cases)
    if len(seeds) != required or len(set(seeds)) != required:
        raise ValueError(f"Provide exactly {required} distinct approved development seeds")
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    (out / "trajectories").mkdir()
    jobs = [
        (name, case, replicate, seed, execute, out)
        for name, (cases, execute, _) in studies.items()
        for case in cases
        for replicate, seed in enumerate(seeds[: 1 if args.pilot else case.replicates], 1)
    ]
    script_dir = Path(__file__).resolve().parent
    plant_config = SimulatorConfig()
    manifest = {
        "status": "in_progress",
        "source_commit": PLANT_SHA,
        "pedestrian_kernel": plant_config.social_force_config.kernel_version,
        "core_package_sources": origins,
        "scenario_config": {name: [asdict(c) for c in value[0]] for name, value in studies.items()},
        "plant_defaults": {
            field.name: asdict(getattr(plant_config, field.name))
            for field in fields(SimulatorConfig)
            if field.name == "scene_config" or field.name.endswith("_force_config")
        },
        "script_sha256": {
            path.name: checksum(path) for path in sorted(script_dir.glob("rsf10533_*.py"))
        },
        "command": [sys.executable, "-B", *sys.argv],
        "command_cwd": str(Path.cwd()),
        "python": sys.version.split()[0],
        "runtime_versions": versions,
        "release_lock_sha256": checksum(plant / "uv.lock"),
        "seed_file": "development_roster.txt",
        "workers": args.workers,
        "threads_per_worker": 1,
        "cpu_limit_s_per_worker": WORKER_CPU_SECONDS,
        "pilot": args.pilot,
        "episodes_expected": len(jobs),
    }
    (out / "development_roster.txt").write_text("".join(f"{seed}\n" for seed in seeds))
    write_json(out / "manifest.json", manifest)
    rows = []
    with (
        (out / "episodes.jsonl").open("w") as log,
        ProcessPoolExecutor(
            max_workers=args.workers,
            mp_context=multiprocessing.get_context("fork"),
            initializer=limit_worker,
        ) as executor,
    ):
        for row in executor.map(run_episode, jobs, chunksize=1):
            log.write(json.dumps(row, allow_nan=False, sort_keys=True) + "\n")
            rows.append(row)
            if len(rows) % 50 == 0:
                print(f"{len(rows)}/{len(jobs)} episodes recorded", flush=True)
    if git(plant, "rev-parse", "HEAD") != PLANT_SHA or git(plant, "status", "--porcelain"):
        raise RuntimeError("Plant SHA or cleanliness changed during acquisition")
    write_json(out / "summary.json", summarize(rows, studies))
    parent = resource.getrusage(resource.RUSAGE_SELF)
    children = resource.getrusage(resource.RUSAGE_CHILDREN)
    manifest.update(
        status="complete",
        episodes_completed=len(rows),
        acquisition_wall_s=time.perf_counter() - start,
        cpu_s=parent.ru_utime + parent.ru_stime + children.ru_utime + children.ru_stime,
    )
    write_json(out / "manifest.json", manifest)
    write_checksums(out)


if __name__ == "__main__":
    main()
