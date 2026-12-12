"""Development-seed pilot of the feasibility gates of the norm-based 0.2.0 set.

Gates and their rules are fixed in ``docs/scenario_norm_set_v0_2_0.md`` (Section 5) before
any run. This script checks the run-time gates:

* ``--control``: G1, pedestrians-only control. Every cell runs with the robot held still at
  its spawn (the ``goal`` planner with its command replaced by zero) through the ordinary benchmark
  episode, with the campaign settings of ``--campaign``. It also records the robot's sampled
  target point per seed (the target is drawn at reset and does not depend on the planner),
  which G3 needs.
* ``--summarize``: G2 (at least one planner completes on >= 5/10 seeds) and G3 (zero
  goal-zone artefacts, #10776 definition) from a campaign run directory, plus the G1 rows.

Usage::

    uv run python scripts/validation/run_norm_set_pilot.py --control \
        --campaign <pilot campaign yaml> --seeds 1001-1010 --out control.jsonl
    uv run python scripts/validation/run_norm_set_pilot.py --summarize <campaign dir> \
        --control-rows control.jsonl

Only development seeds (1001-1200) are accepted.
"""

from __future__ import annotations

import argparse
import gzip
import importlib.util
import json
import math
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1].parent
ROLE_CHECKS = REPO / "scripts" / "validation" / "run_issue_10673_matrix_checks.py"
TARGET_NEAR_M = 0.5
TARGET_END_M = 1.5
PED_ARRIVAL_M = 0.5
COMPLETION_SEEDS_REQUIRED = 5


def _role_checks():
    spec = importlib.util.spec_from_file_location("issue_10673_checks", ROLE_CHECKS)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def parse_dev_seeds(text: str) -> list[int]:
    """Parse ``1001-1010`` or ``1001,1002`` into development seeds.

    Returns:
        Seed list.

    Raises:
        ValueError: If a seed lies outside the development band 1001-1200.
    """
    seeds: list[int] = []
    for part in text.split(","):
        if "-" in part:
            low, high = (int(v) for v in part.split("-"))
            seeds.extend(range(low, high + 1))
        else:
            seeds.append(int(part))
    for seed in seeds:
        if not 1001 <= seed <= 1200:
            raise ValueError(f"seed {seed} is outside the development band 1001-1200")
    return seeds


def _campaign_scenarios(campaign: Path) -> dict[str, dict[str, Any]]:
    from robot_sf.benchmark.camera_ready._config import (
        _load_campaign_scenarios_with_sources,
        load_campaign_config,
    )

    cfg = load_campaign_config(campaign)
    scenarios, _ = _load_campaign_scenarios_with_sources(cfg)
    return {str(s["name"]): dict(s) for s in scenarios}


def run_control(task: dict[str, Any]) -> dict[str, Any]:
    """Run one pedestrians-only control episode and summarise G1 for it.

    Returns:
        Compact row with per-pedestrian checks and the sampled robot target.
    """
    from robot_sf.benchmark.map_runner.map_runner import _run_map_episode
    from robot_sf.nav import navigation

    checks = _role_checks()
    scenario = _campaign_scenarios(Path(task["campaign"]))[task["cell"]]
    # The campaign resolves map paths against the repository root (campaign.py passes
    # ``<repo>/scoped_scenarios.json`` as the scenario path); do the same.
    matrix = REPO / "scoped_scenarios.json"
    peds, _, _ = checks.authored_pedestrians(scenario, matrix)
    captured: list[tuple[float, float]] = []
    original = navigation._sample_robot_goal

    def capture(*args, **kwargs):
        goal = original(*args, **kwargs)
        captured.append((float(goal[0]), float(goal[1])))
        return goal

    from robot_sf.benchmark.map_runner import map_runner

    original_policy = map_runner._goal_policy
    navigation._sample_robot_goal = capture
    # Hold the robot still: the goal planner's command is replaced by zero. A max_speed of 0
    # is not enough, because the campaign's plant-bound speed profile rebinds the cap.
    map_runner._goal_policy = lambda obs, max_speed: (0.0, 0.0)
    try:
        record = _run_map_episode(
            scenario,
            task["seed"],
            horizon=None,
            dt=None,
            record_forces=False,
            snqi_weights=None,
            snqi_baseline=None,
            algo="goal",
            algo_config={},
            scenario_path=matrix,
            record_simulation_step_trace=True,
        )
    finally:
        navigation._sample_robot_goal = original
        map_runner._goal_policy = original_policy
    trace = record["algorithm_metadata"]["simulation_step_trace"]
    reset = trace["reset"]["pedestrians"]
    frames = [{"robot": trace["reset"]["robot"], "pedestrians": reset}, *trace["steps"]]
    robot_start = tuple(trace["reset"]["robot"]["position"])
    robot_moved = max(math.dist(robot_start, f["robot"]["position"]) for f in frames)
    rows = []
    for ped in peds:
        slot, offset = checks._slot_for(ped["start"], reset)
        track = [tuple(f["pedestrians"][slot]["position"]) for f in frames]
        free = [math.inf] * len(track)
        stuck = checks.stuck_intervals(
            track, free, target=ped["target"], wait_points=ped["wait_points"], dt=0.1
        )
        final = math.dist(track[-1], ped["target"])
        rows.append(
            {
                "id": ped["id"],
                "moved_m": round(offset, 4),
                "stuck": stuck,
                "final_to_target_m": round(final, 3),
                "pass": offset <= checks.MOVED_TOLERANCE_M and not stuck and final <= PED_ARRIVAL_M,
            }
        )
    return {
        "cell": task["cell"],
        "seed": task["seed"],
        "robot_start": [round(v, 6) for v in robot_start],
        "robot_moved_m": round(robot_moved, 4),
        "target": [round(v, 6) for v in captured[-1]] if captured else None,
        "initial_goal_distance_m": trace.get("initial_goal_distance_m"),
        "pedestrians": rows,
        "pass": all(r["pass"] for r in rows),
    }


def _goal_rect(map_file: str) -> tuple[float, float, float, float]:
    from robot_sf.nav.svg_map_parser import convert_map

    map_def = convert_map(str(REPO / map_file))
    (zone,) = map_def.robot_goal_zones
    xs = [p[0] for p in zone] + [zone[0][0] + zone[2][0] - zone[1][0]]
    ys = [p[1] for p in zone] + [zone[0][1] + zone[2][1] - zone[1][1]]
    return min(xs), min(ys), max(xs), max(ys)


def _inside(point, rect) -> bool:
    return rect[0] <= point[0] <= rect[2] and rect[1] <= point[1] <= rect[3]


def _goal_zone_artefact(
    run_dir: Path,
    episode: dict[str, Any],
    control: dict[str, Any] | None,
    rect_cache: dict[str, tuple[float, float, float, float]],
) -> dict[str, Any] | None:
    """Return the artefact row of a timeout episode, or ``None`` (#10776 definition).

    An artefact is a timeout in which the robot came within 0.5 m of its sampled target and
    ended within 1.5 m of it, outside the goal rectangle.

    Returns:
        Artefact row or ``None``.
    """
    if control is None or not control.get("target"):
        return None
    with gzip.open(path_for(run_dir, episode), "rt", encoding="utf-8") as handle:
        traj = json.load(handle)
    rect = rect_cache.setdefault(traj["map_file"], _goal_rect(traj["map_file"]))
    robot = [tuple(s["robot"]["position"]) for s in traj["steps"]]
    target = tuple(control["target"])
    near = min(math.dist(p, target) for p in robot)
    end = math.dist(robot[-1], target)
    if near > TARGET_NEAR_M or end > TARGET_END_M or _inside(robot[-1], rect):
        return None
    return {
        "cell": episode["scenario_id"],
        "planner": episode.get("_arm", episode["algo"]),
        "seed": int(episode["seed"]),
        "min_to_target_m": round(near, 3),
        "end_to_target_m": round(end, 3),
        "target_depth_in_zone_m": round(target[0] - rect[0], 3),
        "robot_start_matches_control": math.dist(robot[0], control["robot_start"]) < 1e-6,
    }


def summarize(run_dir: Path, control_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Return per-cell gate results for G1, G2 and G3.

    Returns:
        Mapping with one row per cell and the artefact episodes.
    """
    targets = {(r["cell"], r["seed"]): r for r in control_rows}
    episodes: list[dict[str, Any]] = []
    for path in sorted(run_dir.glob("runs/*/episodes.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                episode = json.loads(line)
                # Two hybrid arms share one algo; the run directory names the arm.
                episode["_arm"] = path.parent.name.split("__")[0]
                episodes.append(episode)
    rect_cache: dict[str, tuple[float, float, float, float]] = {}
    success = defaultdict(set)
    per_cell_planner = defaultdict(lambda: defaultdict(lambda: defaultdict(int)))
    artefacts: list[dict[str, Any]] = []
    for ep in episodes:
        cell, seed, planner = ep["scenario_id"], int(ep["seed"]), ep["_arm"]
        status = ep.get("termination_reason") or ep.get("status")
        per_cell_planner[cell][planner][status] += 1
        if (ep.get("outcome") or {}).get("route_complete"):
            success[cell].add(seed)
        if status == "max_steps":
            artefact = _goal_zone_artefact(run_dir, ep, targets.get((cell, seed)), rect_cache)
            if artefact is not None:
                artefacts.append(artefact)
    g1 = defaultdict(lambda: [0, 0])
    for row in control_rows:
        g1[row["cell"]][0] += int(row["pass"])
        g1[row["cell"]][1] += 1
    cells = sorted({*per_cell_planner, *g1})
    rows = []
    for cell in cells:
        n_art = sum(1 for a in artefacts if a["cell"] == cell)
        rows.append(
            {
                "cell": cell,
                "g1_control_pass": f"{g1[cell][0]}/{g1[cell][1]}",
                "g2_seeds_with_a_success": len(success[cell]),
                "g2_pass": len(success[cell]) >= COMPLETION_SEEDS_REQUIRED,
                "g3_artefacts": n_art,
                "per_planner": {p: dict(v) for p, v in per_cell_planner[cell].items()},
            }
        )
    return {"episodes": len(episodes), "cells": rows, "artefacts": artefacts}


def path_for(run_dir: Path, episode: dict[str, Any]) -> Path:
    """Return the trajectory file of a campaign episode."""
    rel = episode["episode_trajectory"]["path"]
    matches = list(run_dir.glob(f"runs/*/{rel}"))
    if len(matches) != 1:
        raise FileNotFoundError(rel)
    return matches[0]


def main(argv: list[str] | None = None) -> int:
    """Run the control episodes or summarise a pilot.

    Returns:
        Process exit code.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--control", action="store_true")
    parser.add_argument("--campaign", type=Path)
    parser.add_argument("--seeds", default="1001-1010")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--summarize", type=Path)
    parser.add_argument("--control-rows", type=Path)
    args = parser.parse_args(argv)
    if args.control:
        import yaml

        seeds = parse_dev_seeds(args.seeds)
        cfg = yaml.safe_load(args.campaign.read_text(encoding="utf-8"))
        matrix = (REPO / cfg["scenario_matrix"]).resolve()
        cells = list(_campaign_scenarios(args.campaign))
        tasks = [
            {"campaign": str(args.campaign), "matrix": str(matrix), "cell": c, "seed": s}
            for c in cells
            for s in seeds
        ]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            rows = list(pool.map(run_control, tasks))
        args.out.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        return 0
    if args.summarize:
        control = [
            json.loads(line)
            for line in args.control_rows.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        json.dump(summarize(args.summarize, control), sys.stdout, indent=1)
        return 0
    parser.error("choose --control or --summarize")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
