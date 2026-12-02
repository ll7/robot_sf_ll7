"""Profile one released-matrix arm on the current checkout using the map runner."""

import argparse
import cProfile
import json
import pstats
import time
from contextlib import nullcontext
from pathlib import Path

from pysocialforce import forces

from robot_sf.benchmark.camera_ready._config import (
    _load_campaign_scenarios,
    _scenario_with_kinematics,
    load_campaign_config,
)
from robot_sf.benchmark.camera_ready.campaign import (
    DEFAULT_EPISODE_SCHEMA_PATH,
    _resolve_arm_safety_wrapper,
)
from robot_sf.benchmark.map_runner.map_runner import run_map_batch

MATRIX = Path(
    "configs/benchmarks/paper_experiment_matrix_v2_h600_s30_benchmark_data_v0_0_8_candidate_authored.yaml"
)


def profile_breakdown(profile: Path) -> dict[str, float]:
    """Return profiled loop CPU seconds and nonoverlapping top-level subtotals."""
    stats = pstats.Stats(str(profile)).stats

    def total(file_suffix: str, function: str, caller: str | None = None) -> float:
        seconds = 0.0
        for (file, _, name), (_, _, _, cumulative, callers) in stats.items():
            if file.endswith(file_suffix) and name == function:
                seconds += (
                    cumulative
                    if caller is None
                    else sum(
                        edge[3]
                        for (_, _, parent_name), edge in callers.items()
                        if parent_name == caller
                    )
                )
        return seconds

    loop = total("map_runner_episode.py", "_execute_step_loop")
    inference = total("map_runner_episode.py", "_step_policy_inference", "_execute_step_loop")
    policy_prep = sum(
        total("py", name, "_step_policy_inference")
        for name in (
            "apply_observation_noise",
            "merge_observation_noise_stats",
            "_apply_tracking_precision_to_observation",
            "evaluate_effective_view_integrity",
            "minimum_separation",
        )
    )
    sim = total("/sim/simulator.py", "step_once", "step")
    robot = total("/robot/differential_drive.py", "apply_action", "step_once")
    nav = total("py", "update_position", "step_once")
    force = total("/pysocialforce/simulator.py", "compute_forces", "step_once")
    env_steps = {
        key for key in stats if key[0].endswith("/gym_env/robot_env.py") and key[2] == "step"
    }
    state = sum(
        edge[3]
        for (file, _, name), (_, _, _, _, callers) in stats.items()
        for parent, edge in callers.items()
        if parent in env_steps
        and (
            (
                name == "step"
                and ("/sensor/" in file or "/gym_env/" in file or file.endswith("robot_state.py"))
            )
            or name
            in {
                "generate",
                "to_observation",
                "metadata_observation",
                "_flatten_occupancy_grid_metadata",
                "_attach_asymmetric_critic_state",
            }
        )
    )

    def force_time(force_type: type) -> float:
        code = force_type.__call__.__code__
        _, _, _, _, callers = stats.get(
            (code.co_filename, code.co_firstlineno, code.co_name), (0, 0, 0, 0, {})
        )
        return sum(
            edge[3] for (_, _, name), edge in callers.items() if name == "_sum_forces_explicitly"
        )

    pedestrian = sim - robot - nav
    sensing = state + policy_prep
    planner = inference - policy_prep
    return {
        "loop": loop,
        "decision_boundary": planner,
        "pedestrian": pedestrian,
        "fast_pysf_forces": force,
        "pedestrian_pair_force_including_neighbor_search": force_time(forces.SocialForce),
        "wall_force": force_time(forces.ObstacleForce),
        "robot_dynamics": robot,
        "sensing": sensing,
        "runner_and_navigation_residual": loop - planner - pedestrian - sensing - robot,
        "exact_static_clearance": total("clearance_geometry.py", "clearance"),
        "native_drive_rollout": total("drive_rollout.py", "native_drive_rollout"),
    }


def run_episode(args: argparse.Namespace) -> dict:
    """Run one native, source-bound diagnostic episode through the usual batch entry."""
    root = Path.cwd()
    cfg = load_campaign_config(args.matrix, repository_root=root)
    planner = next(spec for spec in cfg.planners if spec.key == args.arm)
    scenario = next(
        item for item in _load_campaign_scenarios(cfg, root) if item["name"] == args.scenario
    )
    scenario = _scenario_with_kinematics(
        scenario,
        kinematics="differential_drive",
        holonomic_command_mode=cfg.holonomic_command_mode,
    )
    scenario["seeds"] = [args.seed]
    output = args.output / "episode.jsonl"
    cpu = time.process_time()
    wall = time.perf_counter()
    summary = run_map_batch(
        [scenario],
        output,
        root / DEFAULT_EPISODE_SCHEMA_PATH,
        scenario_path=root / "scoped_scenarios.json",
        provenance_scenario_path=cfg.scenario_matrix_path,
        horizon=planner.horizon_override or cfg.horizon or 0,
        dt=planner.dt_override or cfg.dt or 0.0,
        record_forces=cfg.record_forces,
        record_planner_decision_trace=args.trace,
        record_simulation_step_trace=args.trace,
        algo=planner.algo,
        algo_config_path=str(planner.algo_config_path) if planner.algo_config_path else None,
        benchmark_profile=planner.benchmark_profile,
        socnav_missing_prereq_policy="fail-fast",
        adapter_impact_eval=planner.adapter_impact_eval,
        observation_mode=planner.observation_mode or cfg.observation_mode,
        observation_noise=cfg.observation_noise,
        safety_wrapper=_resolve_arm_safety_wrapper(cfg=cfg, planner=planner),
        workers=1,
        resume=False,
    )
    elapsed = {"cpu": time.process_time() - cpu, "wall": time.perf_counter() - wall}
    if summary["written"] != 1 or summary["successful_jobs"] != 1:
        raise RuntimeError(f"Native episode did not complete successfully: {summary!r}")
    with output.open() as stream:
        row = json.loads(stream.readline())
    return {
        "arm": args.arm,
        "scenario": args.scenario,
        "source": row["git_hash"],
        "steps": row["steps"],
        "horizon": row["horizon"],
        "status": row["status"],
        "outcome": row["outcome"],
        "termination_reason": row["termination_reason"],
        "episode_wall": row["wall_time_sec"],
        "batch_seconds": elapsed,
    }


def main() -> None:
    """Write a profile and diagnostic summary to a caller-owned directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix", type=Path, default=MATRIX)
    parser.add_argument("--arm", required=True)
    parser.add_argument("--scenario", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--trace", action="store_true")
    parser.add_argument("--variant", choices=("baseline", "numpy"), default="baseline")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)

    activation = nullcontext()
    if args.variant == "numpy":
        from unittest.mock import patch

        from scripts.benchmark.perfplan.geometry import VectorizedGeometryMPPI

        activation = patch(
            "robot_sf.benchmark.map_runner.map_runner.PredictiveMPPIAdapter",
            VectorizedGeometryMPPI,
        )
    with activation:
        if args.profile:
            profile = cProfile.Profile(timer=time.process_time)
            try:
                result = profile.runcall(run_episode, args)
            finally:
                profile.dump_stats(str(args.output / "episode.prof"))
            result["profile_seconds"] = profile_breakdown(args.output / "episode.prof")
        else:
            result = run_episode(args)
    result["variant"] = args.variant
    (args.output / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
