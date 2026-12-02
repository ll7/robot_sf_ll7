"""Weight current episode profiles using a released publication bundle's arm inventory."""

import argparse
import json
import math
import statistics
from collections import Counter
from pathlib import Path

from scripts.benchmark.perfplan.profile_episode import profile_breakdown

PHASES = (
    "decision_boundary",
    "pedestrian",
    "robot_dynamics",
    "sensing",
    "runner_and_navigation_residual",
)
KERNELS = (
    "exact_static_clearance",
    "native_drive_rollout",
    "prediction_native_drive_rollout",
    "prediction_static_footprint",
    "path_occupancy",
    "grid_index",
    "route_grid_inflation",
    "route_grid_clearance",
    "fast_pysf_forces",
    "pair_force_including_search",
    "wall_force",
)


SAMPLED_KERNELS = {
    "exact_static_clearance": ("clearance_geometry.py", "clearance"),
    "native_drive_rollout": ("drive_rollout.py", "native_drive_rollout"),
    "prediction_native_drive_rollout": ("socnav_prediction.py", "_bound_drive_rollout"),
    "prediction_static_footprint": ("socnav_prediction.py", "_static_footprint_clearance"),
    "path_occupancy": ("socnav_occupancy.py", "_path_penalty"),
    "grid_index": ("socnav_occupancy.py", "_world_to_grid"),
    "route_grid_inflation": ("grid_route.py", "_inflate_obstacles"),
    "route_grid_clearance": ("grid_route.py", "_compute_clearance_map"),
}


def sampled_profile(path: Path, stages: dict) -> dict:
    """Scale py-spy's active rollout-stack sample shares by measured loop CPU."""
    data = json.loads(path.read_text())
    frames = data["shared"]["frames"]
    signature_to_kernel = {signature: key for key, signature in SAMPLED_KERNELS.items()}
    kernel_frames = {}
    loop_frames = set()
    for index, frame in enumerate(frames):
        file = frame.get("file", "").rsplit("/", 1)[-1]
        name = frame["name"].rsplit(".", 1)[-1]
        signature = (file, name)
        if signature == ("map_runner_episode.py", "_execute_step_loop"):
            loop_frames.add(index)
        if signature in signature_to_kernel:
            kernel_frames[index] = signature_to_kernel[signature]

    weight = 0.0
    count = 0
    kernels: Counter = Counter()
    for profile in data["profiles"]:
        if profile["type"] != "sampled":
            raise ValueError("Expected a py-spy sampled speedscope recording")
        samples = zip(profile["samples"], profile["weights"], strict=True)
        for stack, sample_weight in samples:
            if loop_frames.isdisjoint(stack):
                continue
            weight += sample_weight
            count += 1
            hits = {kernel_frames[index] for index in stack if index in kernel_frames}
            for hit in hits:
                kernels[hit] += sample_weight

    if weight <= 0 or stages["loop"] <= 0:
        raise ValueError("The sampling capture has no active episode loop frames")
    profile = {key: stages["loop"] * kernels[key] / weight for key in SAMPLED_KERNELS}
    profile.update({key: stages.get(key, 0.0) for key in KERNELS if key not in profile})
    profile.update({key: stages.get(key, 0.0) for key in PHASES})
    profile.update(
        method="py-spy-active-frames-scaled-to-stage-cpu",
        valid_top_level=True,
        loop=stages["loop"],
        sample_count=count,
    )
    return profile


def archive_timings(runs: Path) -> dict:
    """Read published episode counts and worker occupancy from actual rows."""
    data = {}
    for episodes in sorted(runs.glob("*/episodes.jsonl")):
        key, separator, _ = episodes.parent.name.rpartition("__")
        if not separator or key in data:
            raise ValueError("The study expects exactly one released kinematics per arm")
        with episodes.open() as stream:
            seconds = sorted(float(json.loads(line)["wall_time_sec"]) for line in stream)
        if not seconds:
            raise ValueError(f"No released rows for {key}")
        data[key] = {
            "count": len(seconds),
            "mean_seconds": statistics.mean(seconds),
            "p95_nearest_rank_seconds": seconds[math.ceil(0.95 * len(seconds)) - 1],
            "worker_hours": sum(seconds) / 3600,
        }
    if not data:
        raise ValueError("The bundle directory has no released episode files")
    return data


def _warm_profile(raw: dict) -> dict:
    result = raw.copy()
    cold = min(raw["pedestrian_cold_compile"], raw["pedestrian"])
    result["pedestrian"] -= cold
    result["fast_pysf_forces"] = max(0.0, raw["fast_pysf_forces"] - raw["fast_pysf_cold_compile"])
    for kernel, compile_key in (
        ("pair_force_including_search", "pair_force_cold_compile"),
        ("wall_force", "wall_force_cold_compile"),
    ):
        result[kernel] = max(0.0, raw[kernel] - raw[compile_key])
    if result["loop"] is not None:
        result["loop"] -= cold
    return result


def weight_profiles(archive: dict, profiles: Path, stage_runs: list[Path]) -> dict:
    """Return profiled arm costs and archive-scaled diagnostic hotspot estimates."""
    stage_by_arm = {}
    for stage_summary in stage_runs:
        timed = json.loads(stage_summary.read_text())
        if timed.get("variant") != "baseline":
            raise ValueError("Stage replacement requires a baseline capture")
        stage_by_arm[timed["arm"]] = timed

    aggregate_phases: Counter = Counter()
    aggregate_kernels: Counter = Counter()
    count_scaled_phases: Counter = Counter()
    count_scaled_kernels: Counter = Counter()
    count_scaled_span_hours = 0.0
    arms = {}
    for arm, historical in archive.items():
        directory = profiles / arm
        if not (directory / "summary.json").is_file():
            arms[arm] = {"status": "missing"}
            continue
        episode = json.loads((directory / "summary.json").read_text())
        stages = episode.get("stage_seconds")
        sampled = directory / "episode.speedscope.json"
        if sampled.exists():
            if stages is None:
                raise ValueError(f"{arm} sampling capture requires direct stage timers")
            profile = sampled_profile(sampled, stages)
        else:
            profile = _warm_profile(profile_breakdown(directory / "episode.prof"))
            profile["method"] = "cProfile-process-cpu"
        if arm in stage_by_arm:
            timed = stage_by_arm[arm]
            if any(timed[key] != episode[key] for key in ("scenario", "steps", "outcome")):
                raise ValueError(f"Stage capture differs from the profiled {arm} workload")
            stages = timed["stage_seconds"]
        phase_seconds = stages or profile
        weight = historical["worker_hours"]
        profiled_span = profile["loop"] or episode["batch_seconds"]["cpu"]
        kernels = {key: weight * profile[key] / profiled_span for key in KERNELS}
        episode_count = historical["count"]
        loop_cpu = phase_seconds["loop"] or profiled_span
        count_scaled_span_hours += episode_count * loop_cpu / 3600
        count_scaled_kernels.update(
            {key: episode_count * loop_cpu * profile[key] / profiled_span / 3600 for key in KERNELS}
        )
        phases = {}
        if phase_seconds["loop"] is not None:
            phases = {
                key: weight * phase_seconds.get(key, 0.0) / phase_seconds["loop"] for key in PHASES
            }
            count_scaled_phases.update(
                {key: episode_count * phase_seconds.get(key, 0.0) / 3600 for key in PHASES}
            )
        aggregate_phases.update(phases)
        aggregate_kernels.update(kernels)
        arms[arm] = {
            "scenario": episode["scenario"],
            "steps": episode["steps"],
            "status": episode["status"],
            "outcome": episode["outcome"],
            "profile": profile,
            "stage_seconds": stages,
            "archive_scaled_phase_hours": phases,
            "archive_scaled_kernel_hours": kernels,
        }
    return {
        "arms": arms,
        "archive_scaled_phase_hours": dict(aggregate_phases.most_common()),
        "archive_scaled_kernel_hours": dict(aggregate_kernels.most_common()),
        "count_scaled_profiled_span_hours": count_scaled_span_hours,
        "count_scaled_phase_cpu_hours": dict(count_scaled_phases.most_common()),
        "count_scaled_kernel_cpu_hours": dict(count_scaled_kernels.most_common()),
    }


def main() -> None:
    """Emit the raw archive premise and optionally the current-main projection."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive_runs", type=Path)
    parser.add_argument("--profiles", type=Path)
    parser.add_argument("--stage-summary", type=Path, action="append", default=[])
    args = parser.parse_args()
    archive = archive_timings(args.archive_runs)
    data = {
        "archive": archive,
        "total_archive_worker_hours": sum(item["worker_hours"] for item in archive.values()),
    }
    if args.profiles is not None:
        data.update(weight_profiles(archive, args.profiles, args.stage_summary))
    print(json.dumps(data, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
