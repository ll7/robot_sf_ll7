"""Run PATCAL cells on the checkout's native development force stack."""

# Scientific runtimes read thread limits at import time.
# ruff: noqa: E402

import argparse
import hashlib
import json
import multiprocessing
import os
import resource
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from unittest.mock import patch

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import rsf10533_arching as arching
import rsf10533_core as core
import rsf10533_fundamental as fundamental
import rsf10533_head_on as head_on
import rsf10533_lanes as lanes
import rsf10533_vortex as vortex
from patcal_design import DEVELOPMENT_BASE, HARNESS_COMMIT, SWEEPS
from pysocialforce import Simulator
from pysocialforce.config import SimulatorConfig
from pysocialforce.forces import DesiredForce
from pysocialforce.scene import sample_truncated_normal_speeds
from pysocialforce.simulator import make_forces

from robot_sf.benchmark.seed_bands import DEV_SEEDS
from robot_sf.research.emergent_phenomena import TrajectoryRecord

MODULES = {
    "fundamental": fundamental,
    "head_on": head_on,
    "arching": arching,
    "lanes": lanes,
    "vortex": vortex,
}
ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent


def digest(value):
    """Hash a portable JSON payload."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def write_json(path, payload):
    """Publish a complete checkpoint with an atomic rename."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".partial")
    with temporary.open("w") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def force_factory(target, multiplier):
    """Keep the original drive force while testing a looser integration cap."""

    def make(sim, config):
        force_list = make_forces(sim, config)
        drive = force_list[0]
        if not isinstance(drive, DesiredForce):
            raise TypeError("Unexpected native drive force")

        def drive_with_original_target():
            cap = sim.peds.max_speeds
            sim.peds.max_speeds = target
            try:
                return drive()
            finally:
                sim.peds.max_speeds = cap

        sim.peds.assign_desired_speeds(target * multiplier)
        return [drive_with_original_target, *force_list[1:]]

    return make


def acquire(state, walls, directions, steps, groups, setting, seed, *, pedestrian_interaction=True):
    """Apply one setting and record the native semi-implicit trajectory."""
    config = SimulatorConfig()
    scene = config.scene_config
    native_dt = scene.dt_secs
    scene.dt_secs = setting.get("dt", native_dt)
    scene.agent_radius = setting.get("radius", scene.agent_radius)
    desired = config.desired_force_config
    desired.relaxation_time = setting.get("tau", desired.relaxation_time)
    social = config.social_force_config
    social.factor = setting.get("social_factor", social.factor)
    social.gamma = setting.get("gamma", social.gamma)
    social.n = setting.get("angular_n", social.n)
    social.lambda_importance = setting.get("relative_velocity_weight", social.lambda_importance)
    if "kernel" in setting:
        social.kernel_version = setting["kernel"]
    if not pedestrian_interaction:
        social.factor = 0.0
    obstacle = config.obstacle_force_config
    obstacle.factor = setting.get("wall_factor", obstacle.factor)
    if "wall_law" in setting:
        obstacle.law_version = setting["wall_law"]
    target = np.linalg.norm(state[:, 2:4], axis=1) * scene.max_speed_multiplier
    if "mean" in setting or "std" in setting:
        # Draw from a stream independent of the harness's geometry RNG.
        speed_stream = np.random.SeedSequence(seed).spawn(1)[0]
        target = sample_truncated_normal_speeds(
            len(state),
            setting.get("mean", float(target.mean())),
            setting.get("std", 0.0),
            scene.desired_speed_high,
            seed=int(speed_stream.generate_state(1)[0]),
        )
    multiplier = setting.get("cap_multiplier", 1.0)
    factory = force_factory(target, multiplier) if multiplier != 1.0 else make_forces
    sim = Simulator(
        state.copy(), groups=groups, obstacles=walls, config=config, make_forces=factory
    )
    if multiplier == 1.0 and ("mean" in setting or "std" in setting):
        sim.peds.assign_desired_speeds(target)
    count = round(steps * native_dt / scene.dt_secs)
    positions = np.empty((count + 1, len(state), 2))
    velocities = np.empty_like(positions)
    for index in range(count + 1):
        positions[index] = sim.peds.pos()
        velocities[index] = sim.peds.vel()
        if index < count:
            sim.step()
    if not (np.isfinite(positions).all() and np.isfinite(velocities).all()):
        raise ValueError("Non-finite plant trajectory")
    dt = scene.dt_secs
    trace = TrajectoryRecord(positions, velocities, directions, np.arange(count + 1) * dt, dt)
    return trace, target


def episode(pattern, case, setting, seed):
    """Keep the upstream geometry, sampling, episode duration and measurements."""
    module = MODULES[pattern]

    def record(state, walls, directions, steps, groups=None, *, pedestrian_interaction=True):
        nonlocal target
        trace, target = acquire(
            state,
            walls,
            directions,
            steps,
            groups,
            setting,
            seed,
            pedestrian_interaction=pedestrian_interaction,
        )
        return trace

    target = None
    recorder_module = core if pattern in {"arching", "lanes"} else module
    with patch.object(recorder_module, "record", record):
        trace, metrics = module.execute(case, seed)
    if pattern == "fundamental":
        position = trace.positions[
            (trace.times >= fundamental.MEASURE_S[0]) & (trace.times <= fundamental.MEASURE_S[1])
        ]
        inside = (np.abs(position[..., 0]) < fundamental.WINDOW_M / 2) & (
            np.abs(position[..., 1]) < fundamental.WIDTH_M / 2
        )
        occupancy = inside.sum(axis=0)
        drive = np.average(target, weights=occupancy) if occupancy.any() else 0
        speed = metrics["forward_speed_m_s"]
        metrics["speed_over_cap"] = (
            None
            if speed is None or drive == 0
            else speed / (drive * setting.get("cap_multiplier", 1.0))
        )
        metrics["forward_speed_over_v0"] = None if speed is None or drive == 0 else speed / drive
    if pattern == "head_on":
        diameter = 2 * setting["radius"] if "radius" in setting else head_on.COLLISION_DIAMETER_M
        adapted_overlap = max(0.0, diameter - metrics["closest_center_distance_m"])
        other_criteria = metrics["other_encounter_criteria_met"]
        metrics["fixed_overlap"] = metrics["overlap_collision_disc"]
        metrics["safe_avoidance"] = other_criteria and not metrics["fixed_overlap"]
        metrics["adapted_disc_overlap_m"] = adapted_overlap
        metrics["adapted_overlap"] = adapted_overlap > 0
        metrics["adapted_safe_avoidance"] = other_criteria and not metrics["adapted_overlap"]
    if pattern == "vortex" and setting:
        # Preserve the diagnostic with the actual per-pedestrian cap. Also
        # quantify cap-only arms with the drive-speed denominator held fixed.
        metrics = vortex.measure(trace, target * setting.get("cap_multiplier", 1.0))
        metrics["drive_normalized_coherence"] = vortex.measure(trace, target)[
            "persistent_coherence"
        ]
    return trace, metrics


def roster():
    """Use only the repository-approved development roster."""
    return sorted(DEV_SEEDS)


def run_cell(job):
    """Run one setting and geometry and retain only seed-free episode metrics."""
    pattern, case, setting, output, fingerprint = job
    started = time.process_time()
    rows = []
    for index, seed in enumerate(roster()[: case.replicates], 1):
        _, metrics = episode(pattern, case, setting, seed)
        rows.append({"replicate": index, "metrics": metrics})
    payload = {
        "fingerprint": fingerprint,
        "design": {"pattern": pattern, "case": asdict(case), "setting": setting},
        "episodes": rows,
        "episode_cpu_s": round(time.process_time() - started, 6),
    }
    write_json(output, payload)
    return payload


def study_cases():
    """Select the original released-keyed geometry cases once per setting."""
    for name, module in MODULES.items():
        for case in module.cases():
            if case.speed == "released":
                yield name, case


def verify_imports():
    """Reject installed copies of either plant package."""
    for module_name, relative in (
        ("robot_sf", "robot_sf"),
        ("pysocialforce", "fast-pysf/pysocialforce"),
    ):
        location = Path(sys.modules[module_name].__file__).resolve()
        if not location.is_relative_to(ROOT / relative):
            raise RuntimeError(f"Unexpected {module_name} checkout")


def check_baseline():
    """Compare native trace bytes with the pinned harness for every geometry."""
    for pattern, case in study_cases():
        seed = roster()[0]
        native, _ = MODULES[pattern].execute(case, seed)
        wrapped, _ = episode(pattern, case, {}, seed)
        for key in ("positions", "velocities", "desired_directions", "times"):
            if getattr(native, key).tobytes() != getattr(wrapped, key).tobytes():
                raise RuntimeError(f"Baseline differs for {pattern}/{case.name}/{key}")
    print("Default recorder traces match the pinned harness byte for byte in all 20 geometries.")


def git(*args):
    """Read tracked provenance without exposing machine-specific paths."""
    return subprocess.check_output(["git", "-C", ROOT, *args], text=True).strip()


def identity():
    """Bind resumable cells to native code and acquisition source bytes."""
    if git("diff", DEVELOPMENT_BASE, "--name-only", "--", "fast-pysf", "robot_sf", "uv.lock"):
        raise RuntimeError("Plant or lockfile differs from the declared development base")
    source = {
        source.name: hashlib.sha256(source.read_bytes()).hexdigest()
        for source in sorted(HERE.glob("*.py"))
        if source.name not in {"patcal_analysis.py"}
    }
    dependencies = {name: version(name) for name in ("numpy", "scipy", "numba", "llvmlite")}
    return {
        "development_base": DEVELOPMENT_BASE,
        "harness_commit": HARNESS_COMMIT,
        "acquisition_sha256": source,
        "dependencies": dependencies,
        "python": sys.version.split()[0],
        "development_replicates": len(roster()),
    }


def summarize(cell):
    """Apply the upstream episode-level interval and verdict conventions."""
    rows = [row["metrics"] for row in cell["episodes"]]
    result = {}
    for key in rows[0]:
        items = [row[key] for row in rows]
        is_event = key in {"vortex_hit", "passed_on_opposite_side"} or any(
            isinstance(item, bool) for item in items
        )
        result[key] = core.fraction(items) if is_event else core.average(items)
    name = cell["design"]["pattern"]
    summary = {**cell["design"], "n": len(rows), "metrics": result}
    summary["verdict"] = MODULES[name].verdict(result)
    if name == "head_on":
        summary["adapted_verdict"] = core.threshold_verdict(
            result["adapted_safe_avoidance"]["ci95"], 0.5
        )
    return summary


def make_jobs(output, provenance, settings, *, cases=None):
    """Find complete valid checkpoints and schedule only missing cells."""
    pending = []
    complete = []
    cases = tuple(study_cases() if cases is None else cases)
    for arm, setting in enumerate(settings):
        for pattern, case in cases:
            path = output / "cells" / f"{arm:02d}-{pattern}-{case.name}.json"
            fingerprint = digest([provenance, setting, pattern, asdict(case)])
            if path.exists():
                payload = json.loads(path.read_text())
                if (
                    payload["fingerprint"] != fingerprint
                    or len(payload["episodes"]) != case.replicates
                    or payload["design"]
                    != {"pattern": pattern, "case": asdict(case), "setting": setting}
                ):
                    raise ValueError(f"Checkpoint identity mismatch in {path.name}")
                complete.append(payload)
            else:
                pending.append((pattern, case, setting, path, fingerprint))
    return pending, complete


def main():
    """Acquire one named sweep and publish its aggregate summary."""
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("sweep", choices=[*SWEEPS, "factorial", "check-baseline"])
    cli.add_argument("--out", type=Path)
    cli.add_argument("--workers", type=int, default=8, choices=range(1, 13))
    cli.add_argument("--factorial", type=Path)
    args = cli.parse_args()
    verify_imports()
    if args.sweep == "check-baseline":
        check_baseline()
        return
    if args.out is None:
        cli.error("--out is required")
    if args.sweep == "factorial" and args.factorial is None:
        cli.error("--factorial is required for the factorial")
    started = time.monotonic()
    provenance = identity()
    settings = (
        json.loads(args.factorial.read_text()) if args.sweep == "factorial" else SWEEPS[args.sweep]
    )
    output = args.out / args.sweep
    pending, complete = make_jobs(output, provenance, settings)
    initial = len(complete)
    if pending:
        with ProcessPoolExecutor(
            max_workers=args.workers, mp_context=multiprocessing.get_context("fork")
        ) as executor:
            complete.extend(executor.map(run_cell, pending))
    complete.sort(
        key=lambda cell: (
            settings.index(cell["design"]["setting"]),
            cell["design"]["pattern"],
            cell["design"]["case"]["name"],
        )
    )
    summary = {
        "provenance": provenance,
        "sweep": args.sweep,
        "settings": settings,
        "episode_count": sum(len(cell["episodes"]) for cell in complete),
        "cells": [summarize(cell) for cell in complete],
    }
    write_json(output / "summary.json", summary)
    children = resource.getrusage(resource.RUSAGE_CHILDREN)
    cpu = children.ru_utime + children.ru_stime + time.process_time()
    print(
        f"{args.sweep}: {len(complete)} cells, {initial} resumed, "
        f"{summary['episode_count']} episodes, {cpu:.1f} CPU s, {time.monotonic() - started:.1f} wall s"
    )


if __name__ == "__main__":
    main()
