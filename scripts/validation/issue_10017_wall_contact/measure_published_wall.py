"""Measure legacy and published wall forces on matched development-only fixtures.

Run once per law with a fresh --output path. Each JSONL row refers to a compressed
trajectory in the adjacent .traces directory. The measurements are report-only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from loguru import logger
from pysocialforce import Simulator
from pysocialforce.forces import ObstacleForce
from scipy.spatial.distance import pdist, squareform

from robot_sf.benchmark.runtime_seed_guard import check_simulation_seed
from robot_sf.common.pysf_geometry import endpoint_segments_to_pysf
from robot_sf.ped_npc.ped_robot_force import PedRobotForce, PedRobotForceConfig
from robot_sf.research.emergent_phenomena import released_default_config

DT = 0.1
RADIUS = 0.28
LEGACY = "legacy_shifted_gradient_v1"
CANDIDATE = "moussaid_2009_nearest_wall"
ROBOT_XY = (1.2, 0.0)
ROBOT_RADIUS = 0.35
OVERLAP_TOLERANCE = 1e-8
DURATION = {
    "door": 15,
    "robot": 15,
    "corner": 20,
    "corridor": 10,
    "corridor_offset": 10,
    "crowd": 65,
}


def _door_walls(width, *, long_neck):
    half = width / 2
    edges = [(0, -5, 0, -half), (0, half, 0, 5)]
    if long_neck:
        edges.extend([(0, -half, 2.8, -half), (0, half, 2.8, half)])
        edges.extend([(-15, -3, 0, -3), (-15, 3, 0, 3)])
    return edges


def _geometry(probe, width, rng):
    if probe == "crowd":
        # Hexagonal lattice at 3.3 people/m², with sub-centimetre position jitter.
        spacing = np.sqrt(2 / (np.sqrt(3) * 3.3))
        positions = np.array(
            [
                (-2.5 - row * spacing * np.sqrt(3) / 2, (col - 2.75 + 0.5 * (row % 2)) * spacing)
                for row in range(10)
                for col in range(6)
            ]
        )
        positions += rng.uniform(-0.003, 0.003, positions.shape)
        return positions, (0.25, 0), _door_walls(width, long_neck=True)
    jitter = rng.uniform(-0.07, 0.07)
    if probe in {"door", "robot"}:
        return np.array([[-3.0, jitter]]), (10, 0), _door_walls(width, long_neck=False)
    if probe in {"corridor", "corridor_offset"}:
        y = (0.36 if probe == "corridor" else 0.66) + jitter
        return np.array([[-3.9, y]]), (8, y), [(-4, 0, 4, 0), (-4, width, 4, width)]
    if probe == "corner":
        return (
            np.array([[-5.0, jitter]]),
            (0, 0),
            [(-7, -1, 1, -1), (1, -1, 1, 9), (-7, 1, -1, 1), (-1, 1, -1, 9)],
        )
    raise ValueError(f"Unknown probe: {probe}")


def _wall_clearance(positions, segments):
    distances = []
    for x1, y1, x2, y2 in segments:
        delta = np.array([x2 - x1, y2 - y1])
        relative = positions - (x1, y1)
        projection = np.clip(relative @ delta / (delta @ delta), 0, 1)
        distances.append(np.linalg.norm(relative - projection[:, None] * delta, axis=1))
    return np.min(distances, axis=0) - RADIUS


def _crossing_times(positions, plane, half_width, margin):
    # First forward crossing per walker, interpolated between recorded frames.
    before, after = positions[:-1], positions[1:]
    crosses = (before[:, :, 0] < plane) & (after[:, :, 0] >= plane)
    frame, walker = np.where(crosses)
    fraction = (plane - before[frame, walker, 0]) / (
        after[frame, walker, 0] - before[frame, walker, 0]
    )
    y = before[frame, walker, 1] + fraction * (after[frame, walker, 1] - before[frame, walker, 1])
    inside = abs(y) + margin <= half_width + OVERLAP_TOLERANCE
    times = np.full(positions.shape[1], np.inf)
    np.minimum.at(times, walker[inside], (frame[inside] + fraction[inside]) * DT)
    return times


def _make_simulator(state, edges, law):
    config = released_default_config()
    config.scene_config.enable_group = False
    config.scene_config.agent_radius = RADIUS
    config.obstacle_force_config.law_version = law
    config.social_force_config.kernel_version = "wrapped_v2"
    simulator = Simulator(state.copy(), obstacles=endpoint_segments_to_pysf(edges), config=config)
    np.testing.assert_allclose(simulator.get_raw_obstacles()[:, :4], edges)
    simulator.peds.assign_desired_speeds(np.full(len(state), 1.3))
    return simulator


def _robot_terms(simulator, initial_position, enabled):
    wall_force = next(term for term in simulator.forces if isinstance(term, ObstacleForce))
    robot_force = PedRobotForce(
        PedRobotForceConfig(robot_radius=ROBOT_RADIUS), simulator.peds, lambda: ROBOT_XY
    )
    simulator.peds.state[0, :2] = [-0.5, 0]
    terms = {"fixed_wall_x": float(wall_force()[0, 0]), "fixed_robot_x": float(robot_force()[0, 0])}
    simulator.peds.state[0, :2] = initial_position
    if enabled:
        simulator.forces.append(robot_force)
    return terms


def _simulate(simulator, start, probe, width):
    positions = [start.copy()]
    pair_steps = 0
    first_pair_overlap = np.full(len(start), np.inf)
    turned = False
    for step in range(round(DURATION[probe] / DT)):
        walkers = simulator.peds.pos()
        if probe == "crowd":
            # Switch to a downstream goal once the disc is aligned near the entrance.
            in_lane = (walkers[:, 0] >= -0.5) & (abs(walkers[:, 1]) <= width / 2 - RADIUS)
            simulator.peds.state[in_lane, 4:6] = (120, 0)
        if probe == "corner" and not turned and walkers[0, 0] >= -0.5:
            turned = True
            simulator.peds.state[0, 4:6] = (0, 8)
        simulator.step_once()
        current = simulator.peds.pos().copy()
        if not np.all(np.isfinite(current)):
            raise ValueError("Nonfinite pedestrian position")
        positions.append(current)
        if len(start) > 1:
            contacts = pdist(current) < 2 * RADIUS - OVERLAP_TOLERANCE
            pair_steps += int(contacts.sum())
            first_contact = squareform(contacts).any(axis=1) & np.isinf(first_pair_overlap)
            first_pair_overlap[first_contact] = (step + 1) * DT
    return np.asarray(positions), pair_steps, first_pair_overlap


def _flow_metrics(times, actor_count, width, clear_exits):
    whole_cohort = len(times) == actor_count
    return {
        "n60_specific_flow": float(actor_count / ((times[-1] - times[0]) * width))
        if whole_cohort
        else None,
        "full_window_clear_specific_flow": float(clear_exits / (DURATION["crowd"] * width)),
        "middle_headway_specific_flow": float(39 / ((times[49] - times[10]) * width))
        if len(times) >= 50
        else None,
        "observed_partial_headway_flow": float((len(times) - 1) / ((times[-1] - times[0]) * width))
        if len(times) > 1
        else None,
    }


def _passage_metrics(positions, width, probe, wall_gap, first_pair_overlap):
    station = 1.4 if probe == "crowd" else 0
    far_plane = 2.8 if probe == "crowd" else 0
    center = _crossing_times(positions, station, width / 2, 0)
    body = _crossing_times(positions, station, width / 2, RADIUS)
    exited = _crossing_times(positions, far_plane + RADIUS, width / 2, 0)
    wall_clear = np.zeros(len(exited), dtype=bool)
    for walker in np.flatnonzero(np.isfinite(exited)):
        end = int(np.ceil(exited[walker] / DT)) + 1
        wall_clear[walker] = not np.any(wall_gap[:end, walker] < -OVERLAP_TOLERANCE)
    valid = np.isfinite(body) & np.isfinite(exited) & wall_clear
    times = np.sort(center[np.isfinite(center)])
    metrics = {
        "center_crossings": len(times),
        "body_crossings": int(np.isfinite(body).sum()),
        "clear_exit_count": int(valid.sum()),
        "pair_and_wall_clear_exit_count": int((valid & (first_pair_overlap > exited)).sum()),
        "peak_x_m": float(positions[:, :, 0].max()),
        "first_cross_s": float(times[0]) if len(times) else None,
        "last_cross_s": float(times[-1]) if len(times) else None,
    }
    if probe == "crowd":
        metrics.update(_flow_metrics(times, positions.shape[1], width, valid.sum()))
    if probe == "robot":
        metrics["min_robot_distance_m"] = float(
            np.linalg.norm(positions[:, 0, :] - ROBOT_XY, axis=1).min()
        )
        metrics["final_x_m"] = float(positions[-1, 0, 0])
    return metrics


def _corner_metrics(path):
    finished = np.flatnonzero(path[:, 1] > 4)
    end = int(finished[0]) if len(finished) else len(path) - 1
    turns = np.flatnonzero(path[: end + 1, 0] >= -0.5)
    split = int(turns[0]) if len(turns) else end
    approach, departure = path[: split + 1], path[split : end + 1]
    progress = np.r_[np.diff(approach[:, 0]), np.diff(departure[:, 1])]
    flips = []
    for lateral_positions in (approach[:, 1], departure[:, 0]):
        lateral_speed = np.diff(lateral_positions) / DT
        directions = np.sign(lateral_speed[abs(lateral_speed) > 0.02])
        flips.append(int(np.count_nonzero(np.diff(directions))))
    speed = np.linalg.norm(np.diff(path[: end + 1], axis=0), axis=1) / DT
    longest_stop = streak = 0
    for slow in speed < 0.1:
        streak = streak + 1 if slow else 0
        longest_stop = max(longest_stop, streak)
    return {
        "completed": bool(len(finished)),
        "backsteps": int((progress < -0.001).sum()),
        "lateral_flips_by_leg": flips,
        "max_stop_s": longest_stop * DT,
    }


def _measure(law, probe, width, seed, robot_on, trace_dir):
    if not (1001 <= seed <= 1200 or 4001 <= seed <= 4600):
        raise ValueError("Development seeds required")
    check_simulation_seed(seed, boundary="wall diagnostic")
    start, goal, edges = _geometry(probe, width, np.random.default_rng(seed))
    state = np.zeros((len(start), 7))
    state[:, :2], state[:, 4:6], state[:, 6] = start, goal, 0.5
    initial_pairs = pdist(start)
    initial_pair_gap = float(initial_pairs.min() - 2 * RADIUS) if len(initial_pairs) else None
    initial_wall_gap = float(_wall_clearance(start, edges).min())
    if initial_wall_gap < 0 or (initial_pair_gap is not None and initial_pair_gap < 0):
        raise ValueError("Initial pedestrian overlap")
    simulator = _make_simulator(state, edges, law)
    terms = _robot_terms(simulator, start[0], robot_on) if probe == "robot" else {}
    positions, pair_steps, first_pair_overlap = _simulate(simulator, start, probe, width)
    trace = trace_dir / f"{law}_{probe}_{width}_{seed}_{int(robot_on)}.npz"
    np.savez_compressed(trace, positions=positions, walls=edges, dt=DT)
    wall_gap = _wall_clearance(positions.reshape(-1, 2), edges).reshape(len(positions), len(start))
    row = {
        "law": law,
        "probe": probe,
        "width_m": width,
        "seed": seed,
        "robot_on": robot_on,
        "n": len(start),
        "initial_hash": hashlib.sha256(state.tobytes()).hexdigest(),
        "duration_s": DURATION[probe],
        "initial_wall_gap_m": initial_wall_gap,
        "initial_pair_gap_m": initial_pair_gap,
        "min_wall_gap_m": float(wall_gap.min()),
        "wall_overlap_actor_steps": int((wall_gap[1:] < -OVERLAP_TOLERANCE).sum()),
        "pair_overlap_pair_steps": pair_steps,
        "actors_with_pair_overlap": int(np.isfinite(first_pair_overlap).sum()),
        **terms,
    }
    if probe in {"door", "robot", "crowd"}:
        row.update(_passage_metrics(positions, width, probe, wall_gap, first_pair_overlap))
    elif probe == "corner":
        row.update(_corner_metrics(positions[:, 0]))
    else:
        region = (positions[:, 0, 0] >= -2) & (positions[:, 0, 0] <= 2)
        row["median_center_wall_m"] = (
            float(np.median(wall_gap[region, 0] + RADIUS)) if region.any() else None
        )
    return row


def main():
    """Write all diagnostic rows and traces for the selected wall law."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--law", choices=[LEGACY, CANDIDATE], required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    trace_dir = args.output.with_suffix(".traces")
    trace_dir.mkdir()
    start = perf_counter()
    arms = [("door", width, False) for width in (0.8, 0.9, 1.0)]
    arms.extend(
        [("corner", 2.0, False), ("corridor", 1.75, False), ("corridor_offset", 1.75, False)]
    )
    arms.extend(("robot", 2.0, enabled) for enabled in (False, True))
    arms.extend(("crowd", width, False) for width in (1.0, 1.2))
    with args.output.open("x", encoding="utf-8") as destination:
        for probe, width, robot_on in arms:
            seeds = range(4001, 4006) if probe == "crowd" else range(1001, 1011)
            for seed in seeds:
                row = _measure(args.law, probe, width, seed, robot_on, trace_dir)
                destination.write(json.dumps(row, allow_nan=False) + "\n")
                destination.flush()
            logger.info(
                "Finished {} at width {} m, robot push {}, elapsed {:.2f} s",
                probe,
                width,
                robot_on,
                perf_counter() - start,
            )


if __name__ == "__main__":
    main()
