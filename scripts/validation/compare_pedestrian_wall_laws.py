"""Run paired, bounded development diagnostics on pedestrian wall laws."""

from __future__ import annotations

import argparse
import hashlib
import json
from itertools import chain
from pathlib import Path

import numpy as np
from pysocialforce.config import (
    CAPPED_SEGMENT_SUM_V1,
    HELBING_MOLNAR_1995_BORDER_V1,
    LEGACY_SHIFTED_GRADIENT_V1,
    MERGED_COLLINEAR_SEGMENTS_V1,
    NEAREST_WALL_POINT_V1,
)
from pysocialforce.forces import ObstacleForce
from pysocialforce.simulator import Simulator

from robot_sf.benchmark import seed_bands
from robot_sf.benchmark.runtime_seed_guard import check_simulation_seed
from robot_sf.research.emergent_phenomena import released_default_config

WALL_LAWS = (
    LEGACY_SHIFTED_GRADIENT_V1,
    MERGED_COLLINEAR_SEGMENTS_V1,
    NEAREST_WALL_POINT_V1,
    CAPPED_SEGMENT_SUM_V1,
    HELBING_MOLNAR_1995_BORDER_V1,
)
CASES = (("lone_1.2", 1.2, True), ("counterflow_1.2", 1.2, False), ("counterflow_2.2", 2.2, False))
HORIZON_S = 100.0
HALF_CORRIDOR_M = 2.5


def _simulator(law, state, borders):
    config = released_default_config()
    if law != LEGACY_SHIFTED_GRADIENT_V1:
        config.obstacle_force_config.law_version = law
    return Simulator(
        state.copy(),
        obstacles=list(chain.from_iterable(borders)),
        config=config,
        obstacle_group_sizes=tuple(map(len, borders)),
    )


def _initial_state(rng, lone):
    if lone:
        x = np.array([-4.5 + rng.uniform(-0.15, 0.15)])
        y = np.zeros(1)
        direction = np.ones(1)
    else:
        direction = np.repeat([1.0, -1.0], 10)
        offset = np.tile(np.repeat(np.arange(5) * 0.85 + 2.5, 2), 2)
        x = -direction * offset + rng.uniform(-0.06, 0.06, 20)
        y = direction * np.tile([-0.60, 0.60], 10) + rng.uniform(-0.06, 0.06, 20)
    return np.column_stack((x, y, direction * 0.5, y * 0, direction * 8, y * 0, y * 0 + 0.5))


def _door_geometry(width):
    half_door = width / 2
    return [
        [(-10.0, 10.0, HALF_CORRIDOR_M, HALF_CORRIDOR_M)],
        [(-10.0, 10.0, -HALF_CORRIDOR_M, -HALF_CORRIDOR_M)],
        [(0.0, 0.0, half_door, HALF_CORRIDOR_M)],
        [(0.0, 0.0, -HALF_CORRIDOR_M, -half_door)],
    ]


def _force_probes(law, rng):
    x = np.r_[0.0, 0.3, -1.0, rng.uniform(-2.5, 2.5, 12)]
    y = np.r_[0.5, 0.5, 0.5, rng.uniform(0.35, 1.0, 12)]
    state = np.column_stack((x, y, x * 0, x * 0 + 0.5, x, y + 5.0, x * 0 + 0.5))
    straight = [[(-3.0, 3.0, 0.0, 0.0)]]
    split = [[(-3.0, 0.0, 0.0, 0.0), (0.0, 1.0, 0.0, 0.0), (1.0, 3.0, 0.0, 0.0)]]
    overlap = [split[0] + [(2.5, -2.0, 0.0, 0.0)]]
    stacks = straight + [[(-3.0, 3.0, height, height)] for height in (-0.3, -0.6)]
    opposing = straight + [[(-3.0, 3.0, 1.0, 1.0)]]

    def force(borders):
        sim = _simulator(law, state, borders)
        return next(force for force in sim.forces if isinstance(force, ObstacleForce))()

    reference = force(straight)
    split_delta = np.linalg.norm(force(split) - reference, axis=1)
    overlap_delta = np.linalg.norm(force(overlap) - reference, axis=1)
    return {
        "max_split_delta": float(split_delta.max()),
        "max_overlap_delta": float(overlap_delta.max()),
        "single_normal": float(reference[0, 1]),
        "split_normal": float(force(split)[0, 1]),
        "stack_2_normal": float(force(stacks[:2])[0, 1]),
        "stack_3_normal": float(force(stacks)[0, 1]),
        "opposing_normal": float(force(opposing)[0, 1]),
    }


def _crossings(positions, direction, width, radius, dt):
    """Return each body's first valid centre-plane and full-body crossing times."""
    signed_x = positions[:, :, 0] * direction
    y = positions[:, :, 1]
    directed = (signed_x[:-1] < 0) & (signed_x[1:] >= 0)
    fraction = np.zeros_like(signed_x[:-1])
    np.divide(-signed_x[:-1], np.diff(signed_x, axis=0), out=fraction, where=directed)
    within_gap = np.abs(y[:-1] + fraction * np.diff(y, axis=0)) <= width / 2 - radius
    centre_times = np.full(len(direction), np.nan)
    passage_times = np.full(len(direction), np.nan)
    for ped in range(len(direction)):
        for centre in np.flatnonzero(directed[:, ped] & within_gap[:, ped]):
            after = signed_x[centre + 1 :, ped]
            reached = np.flatnonzero((after >= radius) | (after < 0))
            if len(reached) and after[reached[0]] >= radius:
                step = centre + reached[0]
                full_fraction = (radius - signed_x[step, ped]) / (
                    signed_x[step + 1, ped] - signed_x[step, ped]
                )
                centre_times[ped] = dt * (centre + fraction[centre, ped])
                passage_times[ped] = dt * (step + full_fraction)
                break
    return centre_times, passage_times


def _run_door(law, state, width, *, with_walls=True):
    sim = _simulator(law, state, _door_geometry(width) if with_walls else [])
    dt = sim.config.scene_config.dt_secs
    radius = sim.peds.agent_radius
    steps = round(HORIZON_S / dt)
    track = np.empty((steps + 1, len(state), 4))
    track[0] = sim.peds.state[:, :4]
    for step in range(1, steps + 1):
        sim.step()
        track[step] = sim.peds.state[:, :4]
    if not np.all(np.isfinite(track)):
        raise ValueError(f"non-finite trajectory under {law}")
    positions = track[:, :, :2]
    direction = np.sign(state[:, 2])
    centre_times, passage_times = _crossings(positions, direction, width, radius, dt)
    passed = np.isfinite(passage_times)
    centre_times = centre_times[passed]
    span = max(centre_times) - min(centre_times) if len(centre_times) >= 2 else 0.0

    x, y = positions[:, :, 0], np.abs(positions[:, :, 1])
    jamb_distance = np.hypot(x, np.maximum(width / 2 - y, 0))
    clearance = np.minimum(jamb_distance, np.abs(HALF_CORRIDOR_M - y)) - radius
    side = positions[-1, :, 0] * direction
    late_speed = np.linalg.norm(track[-round(10 / dt) :, :, 2:], axis=2).mean(axis=0)
    stalled = ~passed & (side < 0.0) & (side >= -2.0) & (late_speed < 0.05)
    return {
        "passage_times_s": passage_times[passed].tolist(),
        "stalled_upstream_count": int(stalled.sum()),
        "window_specific_flow": int(passed.sum()) / (steps * dt * width),
        "crossing_span_specific_flow": (len(centre_times) - 1) / (span * width) if span else None,
        "sampled_penetration_count": (
            int(np.count_nonzero(clearance.min(axis=0) < -1e-9)) if with_walls else 0
        ),
        "final_signed_x_m": side.tolist(),
        "final_speed_mps": np.linalg.norm(track[-1, :, 2:], axis=1).tolist(),
        "trajectory_sha256": hashlib.sha256(track.tobytes()).hexdigest(),
    }


def main():
    """Run the same input placements for all laws and write a private receipt."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development-seed-file", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    raw_seeds = json.loads(args.development_seed_file.read_text())
    if not isinstance(raw_seeds, list) or not 1 <= len(raw_seeds) <= len(seed_bands.DEV_SEEDS):
        parser.error("Provide a JSON list of up to 30 unique development seeds.")
    seeds: list[int] = []
    for raw_seed in raw_seeds:
        if not isinstance(raw_seed, int) or isinstance(raw_seed, bool):
            parser.error("Development seeds must be integers.")
        seed = int(raw_seed)
        if seed not in seed_bands.DEV_SEEDS:
            parser.error("Development seeds must belong to the reserved development band.")
        check_simulation_seed(seed, boundary="wall-law comparison")
        seeds.append(seed)
    if len(set(seeds)) != len(seeds):
        parser.error("Development seeds must be unique.")

    probes, doorway_trials, no_wall_controls = [], [], []
    for index, seed in enumerate(seeds):
        rng = np.random.default_rng(seed)
        cases = [(name, width, _initial_state(rng, lone)) for name, width, lone in CASES]
        _, width, lone_state = cases[0]
        no_wall_controls.append(
            _run_door(LEGACY_SHIFTED_GRADIENT_V1, lone_state, width, with_walls=False)
        )
        for law in WALL_LAWS:
            probes.append(
                {"law": law, "trial": index, **_force_probes(law, np.random.default_rng(seed))}
            )
            for name, width, state in cases:
                doorway_trials.append(
                    {
                        "law": law,
                        "trial": index,
                        "case": name,
                        "n": len(state),
                        **_run_door(law, state, width),
                    }
                )
    args.output.write_text(
        json.dumps(
            {
                "force_probes": probes,
                "doorway_trials": doorway_trials,
                "lone_no_wall_controls": no_wall_controls,
            },
            allow_nan=False,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
