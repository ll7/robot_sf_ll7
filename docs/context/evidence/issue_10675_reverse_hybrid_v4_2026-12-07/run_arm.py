"""One process per (variant, arm); run from the repository root. Dev seeds 1001-1010 only.

Usage: python run_arm.py <variant> <off|on|on_nodwell> <outdir>
"""

import os

os.environ.update(
    OMP_NUM_THREADS="1",
    OPENBLAS_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
    SDL_VIDEODRIVER="dummy",
    CUDA_VISIBLE_DEVICES="",
)
import copy
import json
import sys
import time
import traceback
from pathlib import Path

import yaml
from loguru import logger

variant, arm, outdir = sys.argv[1], sys.argv[2], Path(sys.argv[3])
outdir.mkdir(parents=True, exist_ok=True)
logger.remove()
logger.add(outdir / f"{variant}_{arm}.log", level="WARNING")
# Thread and display variables must be set before robot_sf imports its dependencies.
from robot_sf.benchmark.map_runner.map_runner import run_map_batch  # noqa: E402
from robot_sf.training.scenario_loader import load_scenarios  # noqa: E402

C = "configs/policy_search/candidates/"
VARIANTS = {
    "fast_progress_static_escape": C
    + "hybrid_rule_v4_fast_progress_static_escape_s30_h600_release_0_0_8_frozen.yaml",
    "fast_progress_static_escape_continuous": C
    + "hybrid_rule_v4_fast_progress_static_escape_continuous_s30_h600_release_0_0_8_frozen.yaml",
    "bottleneck_yield_v4": C
    + "scenario_adaptive_hybrid_orca_v2_bottleneck_yield_v4_s30_h600_release_0_0_8_frozen.yaml",
    "collision_guard_v4": C
    + "scenario_adaptive_hybrid_orca_v2_collision_guard_v4_s30_h600_release_0_0_8_frozen.yaml",
}
cfg = VARIANTS[variant]
if arm in {"on", "on_nodwell"}:
    d = yaml.safe_load(Path(cfg).read_text())
    params = d.setdefault("params", {})
    params["v4_reverse_candidates_enabled"] = True
    if arm == "on_nodwell":
        params["reverse_direction_dwell_s"] = 0.0
    cfg = str(outdir / f"{variant}_{arm}.yaml")
    Path(cfg).write_text(yaml.safe_dump(d))
M = (
    "configs/scenarios/classic_interactions_francis2023_release_0_0_8_v1.yaml"
    if arm == "off"
    else "configs/scenarios/classic_interactions_francis2023_foundation_reverse_v1.yaml"
)
NAMES = [
    "francis2023_narrow_hallway",
    "francis2023_narrow_doorway",
    "francis2023_frontal_approach",
    "francis2023_pedestrian_obstruction",
]
base = {s["name"]: s for s in load_scenarios(M)}
rows = []
for name in NAMES:
    for seed in range(1001, 1011):
        sc = copy.deepcopy(dict(base[name]))
        sc["seeds"] = [seed]
        if arm == "off":
            rc = dict(sc.get("robot_config") or {})
            rc.setdefault("max_linear_speed", 1.67)
            sc["robot_config"] = rc
        out = outdir / f"{variant}_{arm}_{name}_{seed}.jsonl"
        out.unlink(missing_ok=True)
        t0 = time.time()
        err = None
        try:
            run_map_batch(
                [sc],
                out,
                "robot_sf/benchmark/schemas/episode.schema.v1.json",
                scenario_path=M,
                horizon=600,
                dt=0.1,
                algo="hybrid_rule_local_planner",
                algo_config_path=cfg,
                benchmark_profile="experimental",
                socnav_missing_prereq_policy="fail-fast",
                workers=1,
                resume=False,
            )
        except Exception as e:
            err = f"{type(e).__name__}: {e}"
            traceback.print_exc()
        rec = {}
        if out.exists():
            lines = [json.loads(line) for line in out.read_text().splitlines() if line.strip()]
            rec = lines[-1] if lines else {}
        m = rec.get("metrics", {}) or {}
        row = {
            "variant": variant,
            "arm": arm,
            "scenario": name,
            "seed": seed,
            "status": rec.get("status"),
            "termination": rec.get("termination_reason"),
            **{
                k: m.get(k)
                for k in (
                    "success",
                    "collisions",
                    "timeout",
                    "time_to_goal",
                    "path_length",
                    "curvature_mean",
                    "min_distance",
                    "reverse_time_s",
                    "reverse_distance_m",
                    "direction_changes",
                )
            },
            "error": err,
            "wall_s": round(time.time() - t0, 1),
        }
        rows.append(row)
        print(json.dumps(row), flush=True)
(outdir / f"rows_{variant}_{arm}.json").write_text(json.dumps(rows, indent=1))
