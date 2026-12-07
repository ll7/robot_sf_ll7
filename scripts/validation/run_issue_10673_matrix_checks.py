"""Role checks and smoke for the 0.2.0 scenario matrix (issue #10673).

The rules are fixed in ``docs/scenario_matrix_v0_2_0.md`` ("Role checks: analysis fixed
before the runs"). Each episode runs through the ordinary benchmark episode
(``_run_map_episode``) with the step trace; only a compact summary per episode is kept.

Usage::

    uv run python scripts/validation/run_issue_10673_matrix_checks.py \
        --matrix configs/scenarios/classic_interactions_francis2023_release_v0_2_0.yaml \
        --seeds 1001-1030 --cells corridor_8m_pillar_offset_1p2m__oncoming_3 --out rows.jsonl

``--cells all`` runs every cell. ``--summarize rows.jsonl`` prints the per-cell table.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
PLANNERS: dict[str, str | None] = {
    "goal": None,
    "orca": "configs/algos/orca_release_v0_0_8.yaml",
}
ENCOUNTER_SURFACE_M = 1.0
STUCK_WINDOW_S = 5.0
STUCK_MOVE_M = 0.10
STUCK_TARGET_M = 0.5
STUCK_ROBOT_FREE_M = 1.5
MOVED_TOLERANCE_M = 1e-3
PILLAR_X_M = 15.0
MAX_WORKERS = 10


def parse_seeds(text: str) -> list[int]:
    """Parse ``1001-1030`` or ``1001,1002`` into a seed list.

    Returns:
        Seeds in the development bands only.

    Raises:
        ValueError: If a seed lies outside 1001-1200 or 4001-4600.
    """
    seeds: list[int] = []
    for part in text.split(","):
        if "-" in part:
            low, high = (int(v) for v in part.split("-"))
            seeds.extend(range(low, high + 1))
        else:
            seeds.append(int(part))
    for seed in seeds:
        if not (1001 <= seed <= 1200 or 4001 <= seed <= 4600):
            raise ValueError(f"seed {seed} is outside the development bands")
    return seeds


def authored_pedestrians(scenario: dict, matrix: Path) -> tuple[list[dict], float, float]:
    """Resolve the scripted pedestrians and the robot and pedestrian radii of one cell.

    Returns:
        Scripted pedestrians (id, start, final target, waits), robot radius, pedestrian radius.
    """
    from robot_sf.training.scenario_loader import build_robot_config_from_scenario

    config = build_robot_config_from_scenario(scenario, scenario_path=matrix)
    (map_def,) = config.map_pool.map_defs.values()
    peds = []
    for ped in map_def.single_pedestrians:
        target = None
        if ped.trajectory:
            target = tuple(ped.trajectory[-1])
        elif ped.goal is not None:
            target = tuple(ped.goal)
        wait_points = []
        for rule in ped.wait_at or []:
            if ped.trajectory and 0 <= rule.waypoint_index < len(ped.trajectory):
                wait_points.append(tuple(ped.trajectory[rule.waypoint_index]))
        peds.append(
            {
                "id": ped.id,
                "start": tuple(ped.start),
                "target": target,
                "role": ped.role,
                "wait_points": wait_points,
            }
        )
    return peds, float(config.robot_config.radius), float(config.sim_config.ped_radius)


def _slot_for(start: tuple[float, float], reset: list[dict]) -> tuple[int, float]:
    """Find the trace slot nearest to an authored start.

    Returns:
        Slot index and its distance to the authored start.
    """
    best, best_d = -1, math.inf
    for index, ped in enumerate(reset):
        d = math.dist(start, ped["position"])
        if d < best_d:
            best, best_d = index, d
    return best, best_d


def stuck_intervals(
    track: list[tuple[float, float]],
    robot_clearance: list[float],
    *,
    target: tuple[float, float],
    wait_points: list[tuple[float, float]],
    dt: float,
) -> list[dict[str, float]]:
    """Find windows in which a scripted pedestrian makes no progress on a free route.

    A window of ``STUCK_WINDOW_S`` counts when the centre moves less than ``STUCK_MOVE_M``,
    the last target is farther than ``STUCK_TARGET_M``, the pedestrian has already started
    moving (start delays and holds are excluded), it is not at an authored wait point, and
    the robot stays farther than ``STUCK_ROBOT_FREE_M`` (surface) during the whole window.

    Returns:
        One entry per stuck stretch with its start time and position.
    """
    window = round(STUCK_WINDOW_S / dt)
    first_move = next(
        (i for i, xy in enumerate(track) if math.dist(xy, track[0]) > STUCK_MOVE_M), None
    )
    if first_move is None:
        return []
    found: list[dict[str, float]] = []
    index = first_move
    while index + window < len(track):
        a, b = track[index], track[index + window]
        free = min(robot_clearance[index : index + window + 1]) > STUCK_ROBOT_FREE_M
        far = math.dist(b, target) > STUCK_TARGET_M
        waiting = any(math.dist(b, wp) < 0.5 for wp in wait_points)
        if math.dist(a, b) < STUCK_MOVE_M and free and far and not waiting:
            found.append({"t_s": round(index * dt, 2), "x": round(a[0], 2), "y": round(a[1], 2)})
            index += window
        else:
            index += 1
    return found


def _crossing_y(track: list[tuple[float, float]], x_line: float) -> float | None:
    """Return y at the first crossing of a vertical line, if the track crosses it.

    Returns:
        Interpolated y, or ``None`` without a crossing.
    """
    for (x0, y0), (x1, y1) in itertools.pairwise(track):
        if (x0 - x_line) * (x1 - x_line) <= 0 and x0 != x1:
            t = (x_line - x0) / (x1 - x0)
            return round(y0 + t * (y1 - y0), 3)
    return None


def run_episode(task: dict[str, Any]) -> dict[str, Any]:
    """Run one benchmark episode and summarise it.

    Returns:
        Compact episode row.
    """
    from robot_sf.benchmark.map_runner.map_runner import _run_map_episode
    from robot_sf.benchmark.map_runner.map_runner_episode import _parse_algo_config
    from robot_sf.training.scenario_loader import load_scenarios

    matrix = Path(task["matrix"])
    scenarios = {s["name"]: dict(s) for s in load_scenarios(matrix)}
    scenario = scenarios[task["cell"]]
    peds, robot_radius, ped_radius = authored_pedestrians(scenario, matrix)
    config_path = PLANNERS[task["planner"]]
    algo_config = _parse_algo_config(str(REPO / config_path)) if config_path else {}
    record = _run_map_episode(
        scenario,
        task["seed"],
        horizon=None,
        dt=None,
        record_forces=False,
        snqi_weights=None,
        snqi_baseline=None,
        algo=task["planner"],
        algo_config=algo_config,
        scenario_path=matrix,
        record_simulation_step_trace=True,
    )
    trace = record["algorithm_metadata"]["simulation_step_trace"]
    reset = trace["reset"]["pedestrians"]
    frames = [{"robot": trace["reset"]["robot"], "pedestrians": reset}, *trace["steps"]]
    dt = 0.1
    if len(frames) > 2 and "time_s" in frames[1] and "time_s" in frames[2]:
        dt = round(frames[2]["time_s"] - frames[1]["time_s"], 6)
    robot_track = [tuple(f["robot"]["position"]) for f in frames]
    ped_rows = []
    encounter = False
    min_clearance = math.inf
    for ped in peds:
        if ped["target"] is None:
            continue
        slot, offset = _slot_for(ped["start"], reset)
        track, clearance = [], []
        for frame in frames:
            entry = frame["pedestrians"][slot] if slot < len(frame["pedestrians"]) else None
            if entry is None:
                break
            track.append(tuple(entry["position"]))
            clearance.append(float(entry.get("surface_clearance_m", math.inf)))
        min_c = min(clearance) if clearance else math.inf
        min_clearance = min(min_clearance, min_c)
        encounter = encounter or min_c <= ENCOUNTER_SURFACE_M
        ped_rows.append(
            {
                "id": ped["id"],
                "moved_m": round(offset, 4),
                "moved": offset > MOVED_TOLERANCE_M,
                "stuck": stuck_intervals(
                    track,
                    clearance,
                    target=ped["target"],
                    wait_points=ped["wait_points"],
                    dt=dt,
                ),
                "final_to_target_m": round(math.dist(track[-1], ped["target"]), 3),
                "min_surface_clearance_m": round(min_c, 3),
                "pillar_crossing_y": _crossing_y(track, PILLAR_X_M),
            }
        )
    return {
        "cell": task["cell"],
        "planner": task["planner"],
        "seed": task["seed"],
        "interaction_role": (scenario.get("metadata") or {}).get("interaction_role"),
        "termination": record["termination_reason"],
        "steps": len(trace["steps"]),
        "dt": dt,
        "robot_radius_m": robot_radius,
        "ped_radius_m": ped_radius,
        "robot_max_x": round(max(x for x, _ in robot_track), 3),
        "robot_pillar_crossing_y": _crossing_y(robot_track, PILLAR_X_M),
        "encounter": encounter,
        "min_surface_clearance_m": round(min_clearance, 3) if peds else None,
        "pedestrians": ped_rows,
    }


def summarize(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Aggregate rows per cell and planner.

    Sum the interaction counts for pooled rates. Empty-control episodes remain
    in the per-cell totals but contribute zero to those counts.

    Returns:
        One summary per (cell, planner).
    """
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in rows:
        if "error" in row:
            continue
        groups.setdefault((row["cell"], row["planner"]), []).append(row)
    out = []
    for (cell, planner), items in sorted(groups.items()):
        interaction_items = [row for row in items if row.get("interaction_role") != "empty_control"]
        terminations: dict[str, int] = {}
        for row in items:
            terminations[row["termination"]] = terminations.get(row["termination"], 0) + 1
        stuck = sorted(
            {
                f"{p['id']}@{s['x']},{s['y']}"
                for row in items
                for p in row["pedestrians"]
                for s in p["stuck"]
            }
        )
        out.append(
            {
                "cell": cell,
                "planner": planner,
                "episodes": len(items),
                "encounters": sum(row["encounter"] for row in items),
                "stuck_episodes": sum(any(p["stuck"] for p in row["pedestrians"]) for row in items),
                "interaction_episodes": len(interaction_items),
                "interaction_encounters": sum(row["encounter"] for row in interaction_items),
                "interaction_stuck_episodes": sum(
                    any(p["stuck"] for p in row["pedestrians"]) for row in interaction_items
                ),
                "stuck_where": stuck[:6],
                "moved_episodes": sum(any(p["moved"] for p in row["pedestrians"]) for row in items),
                "terminations": terminations,
                "robot_reached_pillar": sum(row["robot_max_x"] >= 12.6 for row in items),
                "robot_side_low": sum(
                    1
                    for row in items
                    if row["robot_pillar_crossing_y"] is not None
                    and row["robot_pillar_crossing_y"] < 5.0
                ),
                "robot_side_high": sum(
                    1
                    for row in items
                    if row["robot_pillar_crossing_y"] is not None
                    and row["robot_pillar_crossing_y"] >= 5.0
                ),
            }
        )
    return out


def main(argv: list[str] | None = None) -> int:
    """Run tasks in parallel or summarise an existing row file.

    Returns:
        Process exit code.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--matrix", type=Path)
    parser.add_argument("--seeds", default="1001-1005")
    parser.add_argument("--cells", default="all")
    parser.add_argument("--planners", default="goal,orca")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--summarize", type=Path)
    args = parser.parse_args(argv)
    if args.summarize:
        rows = [json.loads(line) for line in args.summarize.read_text().splitlines() if line]
        for item in summarize(rows):
            print(json.dumps(item))
        return 0
    from robot_sf.training.scenario_loader import load_scenarios

    matrix = args.matrix.resolve()
    names = [s["name"] for s in load_scenarios(matrix)]
    cells = names if args.cells == "all" else args.cells.split(",")
    unknown = sorted(set(cells) - set(names))
    if unknown:
        raise SystemExit(f"unknown cells: {unknown}")
    tasks = [
        {"matrix": str(matrix), "cell": cell, "planner": planner, "seed": seed}
        for cell in cells
        for planner in args.planners.split(",")
        for seed in parse_seeds(args.seeds)
    ]
    workers = max(1, min(args.workers, MAX_WORKERS))
    failures = 0
    with args.out.open("w") as stream, ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(run_episode, task): task for task in tasks}
        for future in as_completed(futures):
            task = futures[future]
            try:
                row = future.result()
            except Exception as exc:  # noqa: BLE001 - keep the batch, record the failure
                failures += 1
                row = {**task, "error": f"{type(exc).__name__}: {exc}"}
            stream.write(json.dumps(row) + "\n")
            stream.flush()
    print(f"{len(tasks)} tasks, {failures} failures -> {args.out}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
