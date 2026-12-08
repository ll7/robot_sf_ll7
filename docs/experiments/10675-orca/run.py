"""Replay the preregistered ORCA development experiment with the map runner."""

import argparse as ap
import json
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from functools import partial
from itertools import product
from math import cos, isfinite, sin
from pathlib import Path
from statistics import median

import numpy as np
from loguru import logger

from robot_sf.benchmark.map_runner.map_runner import _run_map_episode
from robot_sf.planner import socnav
from robot_sf.planner.clearance_geometry import StaticObstacleClearance
from robot_sf.training.scenario_loader import load_scenarios

RELEASE = Path("configs/scenarios/classic_interactions_francis2023_release_0_0_8_v1.yaml")
STANDING = "standing_person"
HALLWAY = "francis2023_narrow_hallway"
DOORWAY = "francis2023_narrow_doorway"
A_CASES = (
    STANDING,
    "francis2023_join_group",
    "francis2023_leave_group",
    "francis2023_pedestrian_obstruction",
)
B_CASES = (*A_CASES, HALLWAY, DOORWAY, "francis2023_frontal_approach", "slow_walker")
TRANSFER_CASES = (STANDING, HALLWAY, DOORWAY)
A_SETTINGS = tuple(product((0.5, 1.0), (False, True), (0.28, 0.40)))
DEV_SEEDS = range(1001, 1031)
TRANSFER_SEEDS = range(4001, 4011)
PLANT = {
    "radius": 0.45,
    "max_linear_speed": 1.67,
    "max_linear_accel": 1.0,
    "max_linear_decel": 2.5,
    "max_angular_speed": 1.0,
    "max_angular_accel": 3.2,
    "limited_reverse": True,
    "max_reverse_speed": 1.67,
}
PED_RADIUS = 0.28


class DryStop(Exception):
    """Stop the map runner after reset and before the first planner action."""


def prepare(inputs):
    """Read the fixed fixtures and apply the common plant settings in memory."""
    suite = inputs / "configs/scenarios/capability_suite_v1.yaml"
    doorway = inputs / "maps/successor_svg_maps/francis2023_narrow_doorway_foundation_v1.svg"
    available = {
        row["name"]: (dict(row), path)
        for path in (RELEASE, suite)
        for row in load_scenarios(path)
        if row["name"] in B_CASES
    }
    for case, (row, _path) in available.items():
        row["robot_config"] = {**row.get("robot_config", {}), **PLANT}
        row["simulation_config"].update(
            ped_radius=PED_RADIUS, peds_speed_mult=1.0, social_force_kernel_version="wrapped_v2"
        )
        if case == DOORWAY:
            row["map_file"] = str(doorway.resolve())
            row["infeasibility_probe"].update(
                map_sha256="ec98c9dd6bea4c394a7e22139877bab2f59a27ec6cceef9fe815ed47decde108",
                opening_width_m=0.80,
                robot_diameter_m=0.90,
                required_width_with_margin_m=1.10,
            )
    return available


def run_job(available, job, *, preflight=False):
    """Run one frozen scenario/seed/setting and extract the declared outcome rows."""
    case, seed, setting, conversion = job
    share, brake, radius = setting
    scenario, path = available[case]
    geometry = None

    def inspect_reset(env, _obs):
        nonlocal geometry
        config = env.env_config
        for key, expected in PLANT.items():
            effective = getattr(config.robot_config, key)
            if effective != expected:
                raise ValueError(f"{case}: {key} resolved to {effective}, expected {expected}")
        if config.sim_config.ped_radius != PED_RADIUS:
            raise ValueError(f"{case}: wrong physical pedestrian radius")
        if preflight:
            raise DryStop(case)
        geometry = StaticObstacleClearance(*env._get_static_grid_obstacles())
        return {}

    result = _run_map_episode(
        deepcopy(scenario),
        seed,
        horizon=None,
        dt=None,
        record_forces=False,
        algo="orca",
        scenario_path=path,
        algo_config={
            "max_linear_speed": PLANT["max_linear_speed"],
            "max_angular_speed": PLANT["max_angular_speed"],
            "orca_stationary_share": share,
            "orca_stationary_braking": brake,
            "orca_pedestrian_radius_m": radius,
            "orca_velocity_conversion": conversion,
        },
        snqi_weights=None,
        snqi_baseline=None,
        pair_reset_hook=inspect_reset,
        record_simulation_step_trace=True,
    )
    trace = result["algorithm_metadata"]["simulation_step_trace"]
    if geometry is None or not trace["steps"]:
        raise ValueError(f"{case}: missing reset or motion trace")
    outcome = result["outcome"]
    success = outcome["route_complete"]
    collision = outcome["collision_event"]
    timeout = outcome["timeout_event"]
    if sum((success, collision, timeout)) != 1:
        raise ValueError(f"{case}: unexpected termination {result['termination_reason']}")

    frames = [trace["reset"], *trace["steps"]]
    wall = min(geometry.clearance(frame["robot"]["position"], PLANT["radius"]) for frame in frames)
    pedestrian = min(
        (ped["surface_clearance_m"] for frame in frames for ped in frame["pedestrians"]),
        default=float("inf"),
    )
    clearance = min(wall, pedestrian)
    if not isfinite(clearance):
        raise ValueError(f"{case}: missing measured clearance")
    signed_speeds = [
        sum(
            np.asarray(step["robot"]["velocity"])
            * [cos(step["robot"]["heading"]), sin(step["robot"]["heading"])]
        )
        for step in trace["steps"]
    ]
    reverse_steps = sum(float(speed) < -1e-6 for speed in signed_speeds)
    if conversion == "forward_only" and reverse_steps:
        raise ValueError(f"{case}: unexpected reverse steps")
    return {
        "scenario": case,
        "seed": seed,
        "setting": setting,
        "conversion": conversion,
        "success": success,
        "collision": collision,
        "timeout": timeout,
        "clearance_m": clearance,
        "reverse_steps": reverse_steps,
        "steps": len(trace["steps"]),
    }


def aggregate(rows):
    """Count outcomes and summarize episode minima in metres."""
    return {
        "episodes": len(rows),
        "success": sum(row["success"] for row in rows),
        "collision": sum(row["collision"] for row in rows),
        "timeout": sum(row["timeout"] for row in rows),
        "minimum_m": min(row["clearance_m"] for row in rows),
        "median_m": median(row["clearance_m"] for row in rows),
        "reverse_episodes": sum(row["reverse_steps"] > 0 for row in rows),
        "reverse_steps": sum(row["reverse_steps"] for row in rows),
    }


def winner(path):
    """Apply the preregistered rule after proving every factorial row is present."""
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    expected = set(product(A_CASES, DEV_SEEDS, A_SETTINGS, ("forward_only",)))
    actual = {
        (row["scenario"], row["seed"], tuple(row["setting"]), row["conversion"]) for row in rows
    }
    if actual != expected or len(rows) != len(expected):
        raise ValueError("Part A rows are incomplete or duplicated")
    summary = {
        setting: aggregate([row for row in rows if tuple(row["setting"]) == setting])
        for setting in A_SETTINGS
    }
    best_success = max(row["success"] for row in summary.values())
    return min(
        (
            setting
            for setting, row in summary.items()
            if 100 * (best_success - row["success"]) <= 2 * row["episodes"]
        ),
        key=lambda setting: (summary[setting]["collision"], setting),
    )


def main():
    """Dry-stop all cases, or run the requested part and write one JSON row per episode."""
    parser = ap.ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures", type=Path, required=True)
    parser.add_argument("--part", choices=("a", "b", "preflight"), required=True)
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=1)
    parser.add_argument("--part-a", type=Path)
    args = parser.parse_args()
    logger.remove()
    native = socnav.rvo2
    if native is None or not hasattr(native.PyRVOSimulator, "getAgentORCALine"):
        raise RuntimeError("The bundled native RVO2 solver and its half-plane API are required")
    available = prepare(args.fixtures)
    if args.part == "preflight":
        for case in B_CASES:
            try:
                run_job(available, (case, 1001, A_SETTINGS[0], "reverse_capable"), preflight=True)
            except DryStop:
                print(f"{case}: native RVO2, live plant verified, stopped at reset")
            else:
                raise RuntimeError(f"{case}: dry stop did not fire")
        return
    if args.part == "a":
        jobs = product(A_CASES, DEV_SEEDS, A_SETTINGS, ("forward_only",))
    else:
        if args.part_a is None:
            parser.error("--part b requires --part-a")
        chosen = winner(args.part_a)
        modes = ("forward_only", "reverse_capable")
        jobs = [
            *product(B_CASES, DEV_SEEDS, (chosen,), modes),
            *product(TRANSFER_CASES, TRANSFER_SEEDS, (chosen,), modes),
        ]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for result in pool.map(partial(run_job, available), jobs, chunksize=1):
            print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
