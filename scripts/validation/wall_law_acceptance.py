#!/usr/bin/env python3
"""Acceptance cases for a pedestrian wall law, built from published pedestrian data.

The cases run the pysocialforce simulator alone, so the robot is absent unless a
case adds it, held still, to measure its share. Every case accepts the wall law
as a name, which lets the same table be printed for the released law and for a
candidate. Only development seeds (1001-1200 and 4001-4600) are accepted.

Cases and their published reference values:

- ``door``: one walker passes a door of 0.8-1.0 m. People pass apertures down to
  0.9 shoulder widths, and slow by about 0.12-0.16 m/s at 1.3-2.1 shoulder
  widths (Wilmut et al. 2015, PLOS ONE 10(4):e0124695, Fig. 3).
- ``flow``: 60 walkers pass a bottleneck 2.8 m long. Measured flow is 1.61,
  1.86, 1.90, 1.93 and 1.97 persons/(m s) at widths of 0.8, 0.9, 1.0, 1.1 and
  1.2 m (Seyfried et al. 2009, Transportation Science 43(3):395-406, Table 2).
- ``corridor``: a walker next to a corridor wall keeps a body-edge distance of
  some decimetres and is not pushed to the corridor middle.
- ``corner``: a walker rounds a wall corner without stopping or oscillating.
- ``robot``: the door case with the robot held still behind the door, robot
  push on and off, to separate the robot's share from the wall's share.

The flow case needs bodies that cannot overlap. Until the contact rule of
decision D-008 lands, this script applies its own one-step velocity projection
for that case and says so in the output; it is a stand-in, not the release rule.
"""

from __future__ import annotations

import argparse
import json
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from numba import njit
from pysocialforce import Simulator, forces
from pysocialforce.config import SimulatorConfig

from robot_sf.ped_npc.ped_robot_force import ped_robot_force

DEV_SEED_RANGES = ((1001, 1200), (4001, 4600))
STEP_S = 0.1
DOOR_X = 10.0
DOOR_THICKNESS_M = 0.2
SEYFRIED_2009_SPECIFIC_FLOW = {0.8: 1.61, 0.9: 1.86, 1.0: 1.90, 1.1: 1.93, 1.2: 1.97}
SEYFRIED_2009_START_DENSITY = 3.3  # persons/m^2
BOTTLENECK_LENGTH_M = 2.8
BOTTLENECK_PEOPLE = 60
HOLDING_HALF_WIDTH_M = 3.5


def check_dev_seed(seed: int) -> int:
    """Return ``seed`` when it is a development seed and refuse every other seed."""
    if not any(low <= seed <= high for low, high in DEV_SEED_RANGES):
        raise ValueError(f"seed {seed} is not a development seed {DEV_SEED_RANGES}")
    return seed


def rectangle(x0: float, y0: float, x1: float, y1: float) -> list[tuple[float, ...]]:
    """Return a wall block as four pysocialforce lines ``(x_start, x_end, y_start, y_end)``."""
    return [(x0, x1, y0, y0), (x1, x1, y0, y1), (x1, x0, y1, y1), (x0, x0, y1, y0)]


def door_walls(width: float, half_extent: float = 6.0) -> list[tuple[float, ...]]:
    """Return two wall blocks that leave a door of ``width`` centred on y = 0."""
    return rectangle(DOOR_X, width / 2, DOOR_X + DOOR_THICKNESS_M, half_extent) + rectangle(
        DOOR_X, -half_extent, DOOR_X + DOOR_THICKNESS_M, -width / 2
    )


class _RobotPush:
    """The released pedestrian-robot force for a robot that is held still."""

    def __init__(self, sim: Simulator, robot_xy: tuple[float, float]) -> None:
        self.sim = sim
        self.robot_xy = (float(robot_xy[0]), float(robot_xy[1]))
        # Released settings: activation 2.0 m, robot radius 1.0 m, multiplier 10.
        self.threshold = 2.0 + sim.peds.agent_radius + 1.0

    def __call__(self) -> np.ndarray:
        positions = self.sim.peds.pos()
        out = np.zeros((positions.shape[0], 2))
        ped_robot_force(out, positions, self.robot_xy, self.threshold)
        return out * 10.0


def make_simulator(
    positions: Any,
    goals: Any,
    desired_speed: Any,
    walls: list[tuple[float, ...]],
    law: str | None,
    radius: float,
    robot_xy: tuple[float, float] | None = None,
) -> Simulator:
    """Build a group-free simulator with one wall law and one body radius.

    ``law`` is an obstacle-law name, or ``None`` for no wall force at all.

    Returns:
        A simulator whose forces are goal drive, pair force, wall force and,
        when ``robot_xy`` is given, the push of a robot held still.
    """
    positions = np.asarray(positions, dtype=float)
    count = positions.shape[0]
    state = np.zeros((count, 6))
    state[:, :2] = positions
    state[:, 4:6] = np.asarray(goals, dtype=float)
    config = SimulatorConfig()
    config.scene_config.enable_group = False
    config.scene_config.agent_radius = radius
    config.scene_config.dt_secs = STEP_S
    if law is not None:
        config.obstacle_force_config.law_version = law

    def factory(sim: Simulator, cfg: SimulatorConfig) -> list[Any]:
        force_list: list[Any] = [
            forces.DesiredForce(cfg.desired_force_config, sim.peds),
            forces.SocialForce(cfg.social_force_config, sim.peds),
        ]
        if law is not None:
            force_list.append(forces.ObstacleForce(cfg.obstacle_force_config, sim))
        if robot_xy is not None:
            force_list.append(_RobotPush(sim, robot_xy))
        return force_list

    simulator = Simulator(state, obstacles=list(walls), config=config, make_forces=factory)
    speeds = np.broadcast_to(np.asarray(desired_speed, dtype=float), (count,)).copy()
    simulator.peds.assign_desired_speeds(speeds)
    return simulator


@njit(cache=True)
def _segment_distance(segment: np.ndarray, point: np.ndarray) -> tuple[float, float, float]:
    x1, y1, x2, y2 = segment[0], segment[1], segment[2], segment[3]
    seg_x, seg_y = x2 - x1, y2 - y1
    denom = seg_x * seg_x + seg_y * seg_y
    along = 0.0
    if denom > 0.0:
        along = ((point[0] - x1) * seg_x + (point[1] - y1) * seg_y) / denom
        along = min(1.0, max(0.0, along))
    dx = point[0] - (x1 + along * seg_x)
    dy = point[1] - (y1 + along * seg_y)
    return math.hypot(dx, dy), dx, dy


@njit(cache=True)
def wall_distances(positions: np.ndarray, segments: np.ndarray) -> np.ndarray:
    """Return each centre's distance to the nearest wall segment."""
    out = np.full(positions.shape[0], np.inf)
    for i in range(positions.shape[0]):
        for k in range(segments.shape[0]):
            distance, _, _ = _segment_distance(segments[k], positions[i])
            out[i] = min(out[i], distance)
    return out


@njit(cache=True)
def _project_contacts(
    positions: np.ndarray,
    velocities: np.ndarray,
    segments: np.ndarray,
    radius: float,
    step_s: float,
    passes: int,
) -> np.ndarray:
    """Stand-in for D-008: remove approach speed that would end the step in overlap."""
    count = positions.shape[0]
    for _ in range(passes):
        for i in range(count):
            for j in range(i + 1, count):
                dx = positions[i, 0] - positions[j, 0]
                dy = positions[i, 1] - positions[j, 1]
                distance = math.hypot(dx, dy)
                if distance > 2 * radius + 0.6 or distance < 1e-9:
                    continue
                nx, ny = dx / distance, dy / distance
                closing = (velocities[i, 0] - velocities[j, 0]) * nx + (
                    velocities[i, 1] - velocities[j, 1]
                ) * ny
                gap = distance - 2 * radius + closing * step_s
                if gap < 0.0:
                    change = -gap / step_s * 0.5
                    velocities[i, 0] += change * nx
                    velocities[i, 1] += change * ny
                    velocities[j, 0] -= change * nx
                    velocities[j, 1] -= change * ny
        for i in range(count):
            for k in range(segments.shape[0]):
                distance, dx, dy = _segment_distance(segments[k], positions[i])
                if distance > radius + 0.4 or distance < 1e-9:
                    continue
                nx, ny = dx / distance, dy / distance
                gap = distance - radius + (velocities[i, 0] * nx + velocities[i, 1] * ny) * step_s
                if gap < 0.0:
                    velocities[i, 0] += -gap / step_s * nx
                    velocities[i, 1] += -gap / step_s * ny
    return velocities


def advance(simulator: Simulator, *, contact_stand_in: bool = False, passes: int = 5) -> None:
    """Advance one step; optionally apply the stand-in contact projection first."""
    peds = simulator.peds
    force = simulator.compute_forces()
    if not contact_stand_in:
        peds.step(force)
        simulator.t += 1
        return
    velocity = peds.capped_velocity(peds.vel().copy() + peds.d_t * force, peds.max_speeds)
    raw = simulator.get_raw_obstacles()
    segments = raw[:, :4].copy() if len(raw) else np.zeros((0, 4))
    velocity = _project_contacts(
        peds.pos().copy(), velocity, segments, peds.agent_radius, peds.d_t, passes
    )
    state = peds.state
    state[:, 0:2] += velocity * peds.d_t
    state[:, 2:4] = velocity
    peds.update(state, peds.groups)
    simulator.t += 1


def door_case(
    law: str | None,
    width: float,
    seed: int,
    *,
    radius: float = 0.28,
    desired_speed: float = 1.3,
    robot_xy: tuple[float, float] | None = None,
    duration_s: float = 40.0,
) -> dict[str, Any]:
    """Walk one person through a door from a random lateral start.

    Returns:
        Whether the body cleared the door, when, the largest speed dip within
        2 m of the door, the smallest body-edge wall clearance, the final x, and
        the largest braking by the wall and by the robot.
    """
    rng = np.random.default_rng(check_dev_seed(seed))
    start_y = rng.uniform(-1.5, 1.5)
    walls = door_walls(width)
    simulator = make_simulator(
        [[4.0, start_y]], [[DOOR_X + 0.1, 0.0]], desired_speed, walls, law, radius, robot_xy
    )
    segments = simulator.get_raw_obstacles()[:, :4].copy()
    wall_force = next((f for f in simulator.forces if isinstance(f, forces.ObstacleForce)), None)
    robot_force = next((f for f in simulator.forces if isinstance(f, _RobotPush)), None)
    xs, speeds, clearances = [], [], []
    wall_brake = robot_brake = 0.0
    passed_at = None
    for step in range(round(duration_s / STEP_S)):
        position = simulator.peds.pos()[0]
        if position[0] > DOOR_X - 0.5:
            # The door centre is only a via point: aim past the door before reaching it.
            simulator.peds.state[0, 4:6] = (DOOR_X + 6.0, 0.0)
        if wall_force is not None:
            wall_brake = max(wall_brake, -float(wall_force()[0, 0]))
        if robot_force is not None:
            robot_brake = max(robot_brake, -float(robot_force()[0, 0]))
        advance(simulator)
        position = simulator.peds.pos()[0]
        xs.append(float(position[0]))
        speeds.append(float(np.hypot(*simulator.peds.vel()[0])))
        clearances.append(float(wall_distances(simulator.peds.pos(), segments)[0]) - radius)
        if passed_at is None and position[0] > DOOR_X + DOOR_THICKNESS_M + radius:
            passed_at = (step + 1) * STEP_S
        if position[0] > DOOR_X + 4.0:
            break
    xs_arr, speeds_arr = np.asarray(xs), np.asarray(speeds)
    near = (xs_arr > DOOR_X - 2.0) & (xs_arr < DOOR_X + 2.0)
    slowest = float(speeds_arr[near].min()) if near.any() else float(speeds_arr[-1])
    return {
        "passed": passed_at is not None,
        "passed_at_s": passed_at,
        "speed_dip_m_s": desired_speed - slowest,
        "min_clearance_m": float(min(clearances)),
        "final_x_m": xs[-1],
        "stop_before_door_m": DOOR_X - xs[-1],
        "wall_brake_max_m_s2": wall_brake,
        "robot_brake_max_m_s2": robot_brake,
        "final_speed_m_s": speeds[-1],
    }


def _holding_lattice(count: int, radius: float) -> np.ndarray:
    """Place people 3 m in front of the bottleneck at the published 3.3 persons/m^2.

    The hexagonal spacing follows from that density; it is widened to keep 0.02 m
    between bodies when the radius is too large for it.
    """
    spacing = max(
        math.sqrt(2.0 / (math.sqrt(3.0) * SEYFRIED_2009_START_DENSITY)), 2 * radius + 0.02
    )
    points: list[tuple[float, float]] = []
    row = 0
    x = DOOR_X - 3.0
    while len(points) < count:
        offset = spacing / 2 if row % 2 else 0.0
        for y in np.arange(
            -HOLDING_HALF_WIDTH_M + radius + 0.15 + offset,
            HOLDING_HALF_WIDTH_M - radius - 0.15,
            spacing,
        ):
            points.append((x, float(y)))
        x -= spacing * math.sqrt(3) / 2
        row += 1
    return np.asarray(points[:count])


def flow_case(
    law: str | None,
    width: float,
    seed: int,
    *,
    radius: float = 0.28,
    contact_stand_in: bool = True,
    goal_on_entrance_plane: bool = False,
    duration_s: float = 120.0,
) -> dict[str, Any]:
    """Send 60 people through a 2.8 m long bottleneck (Seyfried et al. 2009).

    Each person aims at the nearest point of the opening, kept one radius plus
    0.05 m away from the jambs, at a line 0.3 m past the entrance plane; then
    straight through; then away. With ``goal_on_entrance_plane`` everyone
    instead aims at the centre point of the entrance plane until within the
    goal threshold of 0.2 m, which shows the cost of a goal on the plane.

    Returns:
        The flow between the first and the last entrance crossing, per second
        and per second and metre of width, the count that crossed, the deepest
        wall overlap and the smallest centre distance between two people.
    """
    rng = np.random.default_rng(check_dev_seed(seed))
    count = BOTTLENECK_PEOPLE
    positions = _holding_lattice(count, radius)
    desired = np.clip(rng.normal(1.3, 0.2, count), 0.8, 1.8)
    walls = (
        rectangle(DOOR_X, width / 2, DOOR_X + BOTTLENECK_LENGTH_M, HOLDING_HALF_WIDTH_M)
        + rectangle(DOOR_X, -HOLDING_HALF_WIDTH_M, DOOR_X + BOTTLENECK_LENGTH_M, -width / 2)
        + [
            (DOOR_X - 14.0, DOOR_X, HOLDING_HALF_WIDTH_M, HOLDING_HALF_WIDTH_M),
            (DOOR_X - 14.0, DOOR_X, -HOLDING_HALF_WIDTH_M, -HOLDING_HALF_WIDTH_M),
        ]
    )
    simulator = make_simulator(positions, positions + [1.0, 0.0], desired, walls, law, radius)
    segments = simulator.get_raw_obstacles()[:, :4].copy()
    half_opening = max(width / 2 - radius - 0.05, 0.0)
    crossed_at = np.full(count, np.nan)
    released = np.zeros(count, dtype=bool)
    deepest_wall_overlap = 0.0
    smallest_pair_distance = np.inf
    for step in range(round(duration_s / STEP_S)):
        position = simulator.peds.pos()
        state = simulator.peds.state
        lateral = np.clip(position[:, 1], -half_opening, half_opening)
        if goal_on_entrance_plane:
            released |= np.hypot(position[:, 0] - DOOR_X, position[:, 1]) <= 0.2
            upstream = ~released
            state[:, 4] = np.where(upstream, DOOR_X, DOOR_X + 30.0)
            state[:, 5] = np.where(upstream, 0.0, lateral)
        else:
            upstream = position[:, 0] < DOOR_X
            inside = position[:, 0] < DOOR_X + BOTTLENECK_LENGTH_M
            state[:, 4] = np.where(
                upstream,
                DOOR_X + 0.3,
                np.where(inside, DOOR_X + BOTTLENECK_LENGTH_M + 0.5, DOOR_X + 30.0),
            )
            state[:, 5] = np.where(
                position[:, 0] < DOOR_X + BOTTLENECK_LENGTH_M + 0.5, lateral, position[:, 1]
            )
        advance(simulator, contact_stand_in=contact_stand_in)
        position = simulator.peds.pos()
        crossed_at[np.isnan(crossed_at) & (position[:, 0] >= DOOR_X)] = (step + 1) * STEP_S
        near_walls = position[:, 0] < DOOR_X + BOTTLENECK_LENGTH_M + 1.0
        if near_walls.any():
            overlap = radius - wall_distances(position[near_walls], segments)
            deepest_wall_overlap = max(deepest_wall_overlap, float(overlap.max()))
        pair = np.linalg.norm(position[:, None, :] - position[None, :, :], axis=-1)
        pair[np.diag_indices(count)] = np.inf
        smallest_pair_distance = min(smallest_pair_distance, float(pair.min()))
        if not np.isnan(crossed_at).any():
            break
    times = np.sort(crossed_at[~np.isnan(crossed_at)])
    flow = (len(times) - 1) / (times[-1] - times[0]) if len(times) > 1 else 0.0
    return {
        "crossed": len(times),
        "flow_persons_s": float(flow),
        "specific_flow_persons_m_s": float(flow / width),
        "deepest_wall_overlap_m": max(deepest_wall_overlap, 0.0),
        "smallest_pair_distance_m": smallest_pair_distance,
    }


def corridor_case(
    law: str | None,
    start_clearance: float,
    *,
    width: float = 5.0,
    radius: float = 0.28,
    desired_speed: float = 1.3,
    length: float = 20.0,
) -> dict[str, Any]:
    """Walk 20 m along a corridor wall with the goal straight ahead.

    Returns:
        The body-edge clearance to the nearer wall at the end and the lateral
        shift away from that wall.
    """
    walls = [(0.0, length + 5.0, 0.0, 0.0), (0.0, length + 5.0, width, width)]
    start_y = radius + start_clearance
    simulator = make_simulator(
        [[1.0, start_y]], [[length + 4.0, start_y]], desired_speed, walls, law, radius
    )
    while simulator.peds.pos()[0, 0] < length and simulator.t < 600:
        simulator.peds.state[0, 5] = simulator.peds.pos()[0, 1]
        advance(simulator)
    end_y = float(simulator.peds.pos()[0, 1])
    return {
        "end_clearance_m": end_y - radius,
        "lateral_shift_m": end_y - start_y,
        "reached_end": bool(simulator.peds.pos()[0, 0] >= length),
    }


def corner_case(
    law: str | None,
    seed: int,
    *,
    radius: float = 0.28,
    desired_speed: float = 1.3,
    via_clearance: float = 0.3,
) -> dict[str, Any]:
    """Walk east along the south face of a block, round its corner and walk north.

    Returns:
        Whether the walker got round, its lowest speed, the smallest body-edge
        clearance and the count of reversals of the turning direction.
    """
    rng = np.random.default_rng(check_dev_seed(seed))
    walls = rectangle(5.0, 0.0, 10.0, 5.0)
    start_y = -(radius + rng.uniform(0.1, 1.0))
    diagonal = (radius + via_clearance) / math.sqrt(2.0)
    via = np.array([10.0 + diagonal, -diagonal])
    simulator = make_simulator([[4.0, start_y]], [via], desired_speed, walls, law, radius)
    segments = simulator.get_raw_obstacles()[:, :4].copy()
    speeds, clearances, headings = [], [], []
    turned = False
    position = simulator.peds.pos()[0]
    for _ in range(400):
        if not turned and np.hypot(*(position - via)) < 0.4:
            turned = True
            simulator.peds.state[0, 4:6] = (10.0 + radius + via_clearance, 8.0)
        advance(simulator)
        position = simulator.peds.pos()[0]
        velocity = simulator.peds.vel()[0]
        speeds.append(float(np.hypot(*velocity)))
        clearances.append(float(wall_distances(simulator.peds.pos(), segments)[0]) - radius)
        headings.append(math.atan2(velocity[1], velocity[0]))
        if position[1] > 4.0:
            break
    turning = np.diff(np.unwrap(np.asarray(headings)))
    turning = turning[np.abs(turning) > 0.02]
    return {
        "rounded": bool(position[1] > 4.0),
        "min_speed_m_s": float(min(speeds[5:])),
        "min_clearance_m": float(min(clearances)),
        "turn_reversals": int(np.sum(np.diff(np.sign(turning)) != 0)),
    }


def wall_approach_case(
    law: str | None,
    *,
    radius: float = 0.28,
    desired_speed: float = 1.3,
    contact_stand_in: bool = False,
) -> dict[str, Any]:
    """Walk head-on at a wall whose far side holds the goal, for 20 s.

    No wall law in this family is free of oscillation by the criterion of Kretz
    (2015, Physica A 438:272-285), so the case measures what happens: how far
    the body enters the wall and how much it still moves at the end.

    Returns:
        The deepest body overlap with the wall, the body-edge clearance at the
        end and the largest speed during the last 5 s.
    """
    walls = rectangle(DOOR_X, -6.0, DOOR_X + 1.0, 6.0)
    simulator = make_simulator(
        [[DOOR_X - 5.0, 0.0]], [[DOOR_X + 5.0, 0.0]], desired_speed, walls, law, radius
    )
    segments = simulator.get_raw_obstacles()[:, :4].copy()
    clearances, speeds = [], []
    for _ in range(200):
        advance(simulator, contact_stand_in=contact_stand_in)
        inside_block = DOOR_X < simulator.peds.pos()[0, 0] < DOOR_X + 1.0
        distance = float(wall_distances(simulator.peds.pos(), segments)[0])
        clearances.append((-distance if inside_block else distance) - radius)
        speeds.append(float(np.hypot(*simulator.peds.vel()[0])))
    return {
        "deepest_overlap_m": max(0.0, -min(clearances)),
        "end_clearance_m": clearances[-1],
        "late_max_speed_m_s": max(speeds[-50:]),
        "got_through_wall": bool(simulator.peds.pos()[0, 0] > DOOR_X + 1.0),
    }


def parse_seeds(spec: str) -> list[int]:
    """Parse ``1001-1030`` or ``1001,1005`` into checked development seeds.

    Returns:
        The seeds in the order given.
    """
    seeds: list[int] = []
    for part in spec.split(","):
        if "-" in part:
            low, high = (int(value) for value in part.split("-", 1))
            seeds.extend(range(low, high + 1))
        elif part:
            seeds.append(int(part))
    return [check_dev_seed(seed) for seed in seeds]


def _flow_job(job: tuple[Any, ...]) -> dict[str, Any]:
    law, width, seed, radius, contact, on_plane = job
    result = flow_case(
        law,
        width,
        seed,
        radius=radius,
        contact_stand_in=contact,
        goal_on_entrance_plane=on_plane,
    )
    result.update(width=width, seed=seed)
    return result


def run_suite(
    law: str | None,
    *,
    radius: float,
    desired_speed: float,
    seeds: list[int],
    flow_seeds: list[int],
    workers: int,
) -> dict[str, Any]:
    """Run every case for one law and return medians, counts and extremes.

    Returns:
        A JSON-safe mapping with one entry per case.
    """
    out: dict[str, Any] = {"law": law, "radius_m": radius, "desired_speed_m_s": desired_speed}
    door: dict[str, Any] = {}
    for width in (0.8, 0.9, 1.0, 1.2, 2.0):
        rows = [
            door_case(law, width, seed, radius=radius, desired_speed=desired_speed)
            for seed in seeds
        ]
        door[f"{width:.1f}"] = {
            "passed": sum(row["passed"] for row in rows),
            "trials": len(rows),
            "median_speed_dip_m_s": float(np.median([row["speed_dip_m_s"] for row in rows])),
            "min_clearance_m": min(row["min_clearance_m"] for row in rows),
            "median_stop_before_door_m": float(
                np.median([row["stop_before_door_m"] for row in rows])
            ),
        }
    out["door"] = door

    jobs = [
        (law, width, seed, radius, True, False)
        for width in SEYFRIED_2009_SPECIFIC_FLOW
        for seed in flow_seeds
    ]
    jobs += [(law, 1.0, seed, radius, False, False) for seed in flow_seeds]
    jobs += [(law, 1.0, seed, radius, True, True) for seed in flow_seeds]
    with ProcessPoolExecutor(workers) as pool:
        results = list(pool.map(_flow_job, jobs))
    per_variant = len(flow_seeds)
    main_rows = results[: len(SEYFRIED_2009_SPECIFIC_FLOW) * per_variant]
    flow: dict[str, Any] = {}
    for width, target in SEYFRIED_2009_SPECIFIC_FLOW.items():
        rows = [row for row in main_rows if row["width"] == width]
        mean = float(np.mean([row["specific_flow_persons_m_s"] for row in rows]))
        flow[f"{width:.1f}"] = {
            "specific_flow_persons_m_s": mean,
            "published_persons_m_s": target,
            "ratio": mean / target,
            "mean_crossed": float(np.mean([row["crossed"] for row in rows])),
            "deepest_wall_overlap_m": max(row["deepest_wall_overlap_m"] for row in rows),
            "smallest_pair_distance_m": min(row["smallest_pair_distance_m"] for row in rows),
        }
    for name, rows in (
        ("1.0_without_contact_stand_in", results[-2 * per_variant : -per_variant]),
        ("1.0_goal_on_entrance_plane", results[-per_variant:]),
    ):
        flow[name] = {
            "specific_flow_persons_m_s": float(
                np.mean([row["specific_flow_persons_m_s"] for row in rows])
            ),
            "mean_crossed": float(np.mean([row["crossed"] for row in rows])),
            "deepest_wall_overlap_m": max(row["deepest_wall_overlap_m"] for row in rows),
            "smallest_pair_distance_m": min(row["smallest_pair_distance_m"] for row in rows),
        }
    out["flow"] = flow

    out["corridor"] = {
        f"width_{width:.0f}_start_{start:.2f}": corridor_case(
            law, start, width=width, radius=radius, desired_speed=desired_speed
        )
        for width, start in ((5.0, 0.05), (5.0, 0.30), (5.0, 1.00), (2.0, 0.05))
    }

    out["wall_approach"] = {
        "law_alone": wall_approach_case(law, radius=radius, desired_speed=desired_speed),
        "with_contact_stand_in": wall_approach_case(
            law, radius=radius, desired_speed=desired_speed, contact_stand_in=True
        ),
    }

    corner_rows = [
        corner_case(law, seed, radius=radius, desired_speed=desired_speed) for seed in seeds
    ]
    out["corner"] = {
        "rounded": sum(row["rounded"] for row in corner_rows),
        "trials": len(corner_rows),
        "min_speed_m_s": min(row["min_speed_m_s"] for row in corner_rows),
        "min_clearance_m": min(row["min_clearance_m"] for row in corner_rows),
        "max_turn_reversals": max(row["turn_reversals"] for row in corner_rows),
    }

    robot: dict[str, Any] = {}
    for label, robot_xy in (
        ("no_robot", None),
        ("robot_2.5_m_beside_path", (DOOR_X + 3.0, 2.5)),
        ("robot_1.6_m_beside_path", (DOOR_X + 2.0, 1.6)),
    ):
        rows = [
            door_case(law, 1.0, seed, radius=radius, desired_speed=desired_speed, robot_xy=robot_xy)
            for seed in seeds
        ]
        robot[label] = {
            "passed": sum(row["passed"] for row in rows),
            "trials": len(rows),
            "median_final_x_m": float(np.median([row["final_x_m"] for row in rows])),
            "median_wall_brake_max_m_s2": float(
                np.median([row["wall_brake_max_m_s2"] for row in rows])
            ),
            "median_robot_brake_max_m_s2": float(
                np.median([row["robot_brake_max_m_s2"] for row in rows])
            ),
        }
    out["robot"] = robot
    return out


def render(result: dict[str, Any]) -> str:
    """Render one suite result as a Markdown table.

    Returns:
        The table text.
    """
    lines = [
        f"### {result['law']} (radius {result['radius_m']} m, "
        f"desired speed {result['desired_speed_m_s']} m/s)",
        "",
        "| Case | Published reference | Simulated |",
        "| --- | --- | --- |",
    ]
    for width, row in result["door"].items():
        lines.append(
            f"| door {width} m, one walker | passes; slows about 0.12-0.16 m/s | "
            f"{row['passed']}/{row['trials']} pass; dip {row['median_speed_dip_m_s']:.2f} m/s; "
            f"clearance {row['min_clearance_m']:.2f} m; stops "
            f"{max(row['median_stop_before_door_m'], 0.0):.2f} m before the door |"
        )
    for width, row in result["flow"].items():
        reference = (
            f"{row['published_persons_m_s']:.2f} persons/(m s)"
            if "published_persons_m_s" in row
            else "diagnostic"
        )
        lines.append(
            f"| bottleneck {width} | {reference} | "
            f"{row['specific_flow_persons_m_s']:.2f} persons/(m s); "
            f"{row['mean_crossed']:.0f}/60 cross; wall overlap "
            f"{row['deepest_wall_overlap_m']:.2f} m; closest pair "
            f"{row['smallest_pair_distance_m']:.2f} m |"
        )
    for name, row in result["corridor"].items():
        lines.append(
            f"| corridor {name} | stays near its line | end clearance "
            f"{row['end_clearance_m']:.2f} m; shift {row['lateral_shift_m']:+.2f} m |"
        )
    for name, row in result["wall_approach"].items():
        lines.append(
            f"| head-on at a wall, {name} | stops at the wall | overlap "
            f"{row['deepest_overlap_m']:.2f} m; end clearance {row['end_clearance_m']:.2f} m; "
            f"late speed {row['late_max_speed_m_s']:.2f} m/s; through the wall: "
            f"{row['got_through_wall']} |"
        )
    corner = result["corner"]
    lines.append(
        f"| corner | rounds without stop or oscillation | {corner['rounded']}/{corner['trials']}; "
        f"min speed {corner['min_speed_m_s']:.2f} m/s; clearance {corner['min_clearance_m']:.2f} m; "
        f"turn reversals {corner['max_turn_reversals']} |"
    )
    for name, row in result["robot"].items():
        lines.append(
            f"| door 1.0 m, {name} | separates wall and robot share | "
            f"{row['passed']}/{row['trials']} pass; ends at x = {row['median_final_x_m']:.2f} m; "
            f"max braking wall {row['median_wall_brake_max_m_s2']:.2f}, "
            f"robot {row['median_robot_brake_max_m_s2']:.2f} m/s^2 |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    """Run the suite for the named laws and print one table per law."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--laws", default="legacy_shifted_gradient_v1,wall_point_exponential_v4")
    parser.add_argument("--radius", type=float, default=0.28)
    parser.add_argument("--desired-speed", type=float, default=1.3)
    parser.add_argument("--seeds", default="1001-1030")
    parser.add_argument("--flow-seeds", default="4001-4010")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    results = [
        run_suite(
            None if law == "none" else law,
            radius=args.radius,
            desired_speed=args.desired_speed,
            seeds=parse_seeds(args.seeds),
            flow_seeds=parse_seeds(args.flow_seeds),
            workers=args.workers,
        )
        for law in args.laws.split(",")
    ]
    for result in results:
        print(render(result))
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
