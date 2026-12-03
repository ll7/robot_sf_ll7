"""Fit and compare opt-in pedestrian wall laws on disjoint development fixtures."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
from pysocialforce.config import (
    BODY_EDGE_EXPONENTIAL_V3_CONTACT_STIFF,
    CAPPED_SEGMENT_SUM_V1,
    GROUPED_WALL_V1,
    HELBING_MOLNAR_1995_BORDER_V1,
    LEGACY_SHIFTED_GRADIENT_V1,
    MERGED_COLLINEAR_SEGMENTS_V1,
    NEAREST_WALL_POINT_V1,
    GroupedWallConfig,
)
from pysocialforce.forces import ObstacleForce
from pysocialforce.simulator import ForceFactory, Simulator, make_forces

from robot_sf.benchmark.runtime_seed_guard import check_simulation_seed
from robot_sf.research.emergent_phenomena import released_default_config

RADIUS = 0.35
PENETRATION_TOLERANCE = 0.001
LONE_SPEED = 0.65
CROWD_SPEED = 1.30
CLEARANCE_REFERENCE = 0.10
FLOW_REFERENCE = 1.77
FLOW_BAND = (1.42, 2.12)  # Protocol allowance of roughly 20%, not a confidence interval.
Segment = tuple[float, float, float, float]
Borders = list[list[Segment]]


@dataclass(frozen=True)
class Case:
    """One route or flow fixture with a fixed observed horizon."""

    kind: str
    width: float = 0.0
    corridor: float = 4.0
    depth: float = 0.0
    dt: float = 0.1
    reverse: bool = False
    offset_fraction: float = 0.0
    representation: str = "plain"

    @property
    def name(self) -> str:
        """Stable key for the private receipt."""
        return (
            f"{self.kind}/{self.width:g}/{self.corridor:g}/{self.depth:g}/"
            f"{self.dt:g}/{int(self.reverse)}/{self.offset_fraction:g}/{self.representation}"
        )


TRAIN = (
    Case("lone", 1.10, 4.0, offset_fraction=0.45),
    Case("blocked", 0.62, 4.0),
    Case("wall"),
    Case("clearance", corridor=2.2),
    Case("counter", 1.40, 4.0),
    Case("counter", 1.80, 4.0),
    Case("flow", 1.10, 4.0, depth=0.40),
)
HELD_OUT = (
    Case("lone", 1.20, 3.4, offset_fraction=0.85),
    Case("lone", 1.00, 3.0, depth=0.40, reverse=True, offset_fraction=0.80),
    Case("lone", 1.00, 3.0, depth=0.40, dt=0.05, reverse=True, offset_fraction=0.80),
    Case("lone", 0.80, 3.0, offset_fraction=0.50),
    Case("lone", 0.751, 3.0, offset_fraction=0.04),
    Case("threshold", 0.750, 3.0),
    Case("threshold", 0.749, 3.0),
    Case("blocked", 0.65, 3.0),
    Case("wall", dt=0.05),
    Case("clearance", corridor=1.35),
    Case("corner"),
    Case("elbow"),
    Case("counter", 1.20, 4.6),
    Case("counter", 2.20, 4.6, depth=0.40),
    Case("flow", 1.20, 4.0, depth=0.40),
    Case("clearance", corridor=1.35, representation="split"),
    Case("clearance", corridor=1.35, representation="stack"),
)

BASELINES = {
    "released": LEGACY_SHIFTED_GRADIENT_V1,
    "merged": MERGED_COLLINEAR_SEGMENTS_V1,
    "nearest": NEAREST_WALL_POINT_V1,
    "segment-cap": CAPPED_SEGMENT_SUM_V1,
    "hm-1995": HELBING_MOLNAR_1995_BORDER_V1,
    "existing-stiff": BODY_EDGE_EXPONENTIAL_V3_CONTACT_STIFF,
}


def _rectangle(x1, x2, y1, y2) -> list[Segment]:
    return [(x1, x2, y1, y1), (x2, x2, y1, y2), (x2, x1, y2, y2), (x1, x1, y2, y1)]


def _corridor(width: float) -> Borders:
    return [[(-15, 15, edge, edge)] for edge in (-width / 2, width / 2)]


def _door(case: Case) -> Borders:
    if case.depth:
        return [
            *_corridor(case.corridor),
            _rectangle(-case.depth / 2, case.depth / 2, -case.corridor / 2, -case.width / 2),
            _rectangle(-case.depth / 2, case.depth / 2, case.width / 2, case.corridor / 2),
        ]
    return [
        *_corridor(case.corridor),
        [(0, 0, -case.corridor / 2, -case.width / 2)],
        [(0, 0, case.width / 2, case.corridor / 2)],
    ]


def _route(case: Case, rng: np.random.Generator) -> tuple[Borders, np.ndarray, list, float]:
    start = -3.5 + rng.uniform(-0.15, 0.15)
    if case.kind == "wall":
        walls: Borders = [[(0, 0, -3, 3)]]
        return walls, np.array([[start, 0]]), [(3.5, 0)], 24.0
    if case.kind == "clearance":
        width = case.corridor
        height = -width / 2 + RADIUS + 0.025 + rng.uniform(0, 0.01)
        walls = _corridor(width)
        edge = -width / 2
        if case.representation == "split":
            walls[0] = [(15, 1, edge, edge), (1, -15, edge, edge), (-2, 4, edge, edge)]
        if case.representation == "stack":
            walls.append([(-15, 15, edge - 0.12, edge - 0.12)])
        return walls, np.array([[start, height]]), [(9, height)], 20.0
    if case.kind == "corner":
        walls = [_rectangle(0, 1.0, -1.0, 0.4)]
        return walls, np.array([[start, 0]]), [(-0.65, 0.85), (1.55, 0.85), (5, 0)], 30.0
    if case.kind == "elbow":
        walls = [
            [(-8.0, 0.8, -0.8, -0.8), (0.8, 0.8, -0.8, 7.0)],
            [(-8.0, -0.7, 0.7, 0.7), (-0.7, -0.7, 0.7, 7.0)],
        ]
        return walls, np.array([[start, 0]]), [(0, 0), (0, 5)], 30.0
    direction = -1 if case.reverse else 1
    offset = case.offset_fraction * max(0.0, case.width / 2 - RADIUS)
    offset *= rng.choice((-1, 1))
    return _door(case), np.array([[direction * start, offset]]), [(direction * 4, offset)], 25.0


def _crowd_start(case: Case, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    if case.kind == "counter":
        direction = np.repeat([1.0, -1.0], 10)
        lanes = direction * np.tile([-0.50, 0.50], 10)
        ranks = np.tile(np.repeat(np.arange(5) * 0.77 + 1.5, 2), 2)
    else:
        direction = np.ones(24)
        lanes = np.tile([-1.155, -0.385, 0.385, 1.155], 6)
        ranks = np.repeat(np.arange(6) * 0.77 + 0.7, 4)
    start = np.column_stack((-direction * ranks, lanes))
    start += rng.uniform(-0.02, 0.02, start.shape)
    return start, direction


def _simulator(
    law,
    options,
    start,
    goals,
    walls: Borders,
    dt,
    speed,
    *,
    force_factory: ForceFactory = make_forces,
) -> Simulator:
    config = released_default_config()
    config.scene_config.dt_secs = dt
    config.obstacle_force_config.law_version = law
    config.obstacle_force_config.grouped_wall = options
    heading = goals - start
    velocity = 0.5 * speed * heading / np.linalg.norm(heading, axis=1, keepdims=True)
    state = np.column_stack((start, velocity, goals, np.full(len(start), 0.5)))
    sim = Simulator(
        state,
        obstacles=list(itertools.chain.from_iterable(walls)),
        config=config,
        make_forces=force_factory,
        obstacle_group_sizes=tuple(map(len, walls)),
    )
    sim.peds.assign_desired_speeds(np.full(len(start), speed))
    return sim


def _point_distance(points: np.ndarray, start: np.ndarray, end: np.ndarray) -> np.ndarray:
    direction = end - start
    denominator = np.sum(direction**2, axis=-1)
    along = np.sum((points - start) * direction, axis=-1) / np.maximum(denominator, 1e-30)
    closest = start + np.clip(along, 0, 1)[..., None] * direction
    return np.linalg.norm(points - closest, axis=-1)


def _cross(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def _swept_clearance(track: np.ndarray, walls: Borders) -> np.ndarray:
    """Compute chord-to-edge distances independently of runtime capsule intersections."""
    start, end = track[:-1, :, :2], track[1:, :, :2]
    delta = end - start
    minimum = np.full(start.shape[:2], np.inf)
    for x1, x2, y1, y2 in itertools.chain.from_iterable(walls):
        a, b = np.array([x1, y1]), np.array([x2, y2])
        denominator = _cross(delta, b - a)
        nonparallel = np.abs(denominator) > 1e-15
        safe_denominator = np.where(nonparallel, denominator, 1.0)
        t = _cross(a - start, b - a) / safe_denominator
        s = _cross(a - start, delta) / safe_denominator
        hit = nonparallel & (t >= 0) & (t <= 1) & (s >= 0) & (s <= 1)
        distance = np.minimum.reduce(
            [
                _point_distance(start, a, b),
                _point_distance(end, a, b),
                _point_distance(a, start, end),
                _point_distance(b, start, end),
            ]
        )
        minimum = np.minimum(minimum, np.where(hit, 0.0, distance))
    return minimum - RADIUS


def _passage_events(track, case, direction):
    """Count first directed centre crossings followed by whole-disc departure."""
    x = track[:, :, 0] * np.asarray(direction)
    crossing = (x[:-1] < 0) & (x[1:] >= 0)
    events = []
    successful = np.zeros(len(direction), dtype=bool)
    recross = 0
    for i in range(len(direction)):
        for t in np.flatnonzero(crossing[:, i]):
            fraction = -x[t, i] / (x[t + 1, i] - x[t, i])
            y = track[t, i, 1] + fraction * (track[t + 1, i, 1] - track[t, i, 1])
            if abs(y) > case.width / 2 - RADIUS + PENETRATION_TOLERANCE:
                continue
            downstream = x[t + 1 :, i]
            first_departure = np.flatnonzero(downstream >= RADIUS + case.depth / 2)
            if not len(first_departure) or np.any(downstream[: first_departure[0]] < 0):
                continue
            successful[i] = True
            events.append(((t + fraction) * case.dt, i))
            recross += int(np.any(downstream[first_departure[0] :] < 0))
            break
    return sorted(events), successful, recross


def _passages(track, case, direction):
    events, successful, recross = _passage_events(track, case, direction)
    return [time for time, _ in events], successful, recross


def _measure_passage(
    result, track, swept, case, direction, horizon, approach_force_max, extra_metrics
):
    events, success, recross = _passage_events(track, case, direction)
    times = [time for time, _ in events]
    if extra_metrics and case.kind == "counter":
        ordered = [int(direction[i]) for _, i in events]
        bursts = []
        for side, walkers in itertools.groupby(ordered):
            bursts.append([side, sum(1 for _ in walkers)])
        result.update(direction_switches=max(0, len(bursts) - 1), directional_bursts=bursts)
    x = track[:, :, 0] * np.asarray(direction)
    late_speed = result["late_speed"]
    stopped = (
        not success.any()
        and late_speed < 0.03
        and x[:, 0].max() < -case.depth / 2
        and swept.min() >= -PENETRATION_TOLERANCE
    )
    result.update(
        passed=len(times),
        recross=recross,
        stopped=bool(stopped),
        final_x=float(x[-1, 0]),
        approach_force_max=approach_force_max,
        deadlock=bool(
            case.kind in {"counter", "flow"}
            and not success.all()
            and (not times or horizon - times[-1] > 10)
        ),
        specific_flow=(len(times) - 1) / ((times[-1] - times[0]) * case.width)
        if len(times) > 1 and times[-1] > times[0]
        else 0.0,
    )
    if case.kind in {"counter", "flow"}:
        separation = np.linalg.norm(track[:, :, None, :2] - track[:, None, :, :2], axis=-1)
        pairs = np.triu_indices(track.shape[1], k=1)
        result["overlap_fraction"] = float(
            (separation[:, pairs[0], pairs[1]] < 2 * RADIUS - PENETRATION_TOLERANCE).mean()
        )


def _measure(
    law,
    options,
    case: Case,
    seed: int,
    *,
    force_factory: ForceFactory = make_forces,
    extra_metrics: bool = False,
) -> dict:
    rng = np.random.default_rng(seed)
    crowd = case.kind in {"flow", "counter"}
    if crowd:
        walls = _door(case)
        start, direction = _crowd_start(case, rng)
        goals = np.column_stack((30 * direction, start[:, 1]))
        route = []
        horizon = 60.0
    else:
        walls, start, route, horizon = _route(case, rng)
        goals = np.array([route[0]])
        direction = np.sign(goals[:, 0] - start[:, 0])
    sim = _simulator(
        law,
        options,
        start,
        goals,
        walls,
        case.dt,
        CROWD_SPEED if crowd else LONE_SPEED,
        force_factory=force_factory,
    )
    track = np.empty((1 + round(horizon / case.dt), len(start), 4))
    track[0] = sim.peds.state[:, :4]
    goal_index = 0
    approach_force_max = 0.0
    obstacle = next(force for force in sim.forces if isinstance(force, ObstacleForce))
    for step in range(1, len(track)):
        if case.kind in {"lone", "threshold"} and abs(sim.peds.state[0, 0]) < 2:
            approach_force_max = max(approach_force_max, float(-direction[0] * obstacle()[0, 0]))
        sim.step()
        track[step] = sim.peds.state[:, :4]
        if (
            goal_index + 1 < len(route)
            and np.linalg.norm(track[step, 0, :2] - route[goal_index]) < 0.25
        ):
            goal_index += 1
            sim.peds.state[0, 4:6] = route[goal_index]
    if not np.all(np.isfinite(track)):
        raise ValueError(f"Nonfinite trajectory in {case.name}")
    swept = _swept_clearance(track, walls)
    speed = np.linalg.norm(track[:, :, 2:4], axis=-1)
    late_speed = float(speed[-round(5 / case.dt) :].mean())
    result = {
        "n": len(start),
        "min_clearance": float(swept.min()),
        "pen": int(np.count_nonzero(swept.min(axis=0) < -PENETRATION_TOLERANCE)),
        "late_speed": late_speed,
        "speed_jitter": float(np.quantile(np.abs(np.diff(speed, n=2, axis=0)) / 2, 0.95)),
        "lateral_jitter": float(
            np.quantile(np.abs(np.diff(track[:, :, 3], n=2, axis=0)) / 2, 0.95)
        ),
        "trajectory_sha256": hashlib.sha256(track.tobytes()).hexdigest(),
    }
    if extra_metrics:
        result["mean_speed"] = float(speed.mean())
    if case.kind in {"lone", "threshold", "blocked", "counter", "flow"}:
        _measure_passage(
            result, track, swept, case, direction, horizon, approach_force_max, extra_metrics
        )
    elif case.kind == "wall":
        result.update(final_clearance=float(-track[-1, 0, 0] - RADIUS))
    elif case.kind == "clearance":
        cruise = (track[:-1, 0, 0] >= 1.0) & (track[:-1, 0, 0] <= 5.0)
        result["cruise_clearance"] = float(np.median(swept[cruise, 0])) if cruise.any() else None
    else:
        result["route_passed"] = bool(
            goal_index == len(route) - 1
            and np.any(np.linalg.norm(track[:, 0, :2] - route[-1], axis=1) < 0.25)
        )
    return result


def _probes(law, options, seed, *, held: bool) -> dict:
    rng = np.random.default_rng(seed)
    x = np.r_[0.15, rng.uniform(-0.7, 0.7, 12)]
    y = np.r_[0.38, rng.uniform(0.36, 0.65, 12)]
    start = np.column_stack((x, y))
    edge = 0.0 if not held else -0.12
    single = [[(-2, 2, edge, edge)]]
    subdivided = [[(2, 0, edge, edge), (0, -2, edge, edge), (-1, 1, edge, edge)]]
    duplicate_group = [*single, [(-1.5, 1.5, edge, edge)]]
    stacked = [*single, [(-2, 2, edge - 0.10, edge - 0.10)], [(-2, 2, edge - 0.18, edge - 0.18)]]
    oblique = [[(-1, 1, edge - 0.18, edge - 0.08)]]

    def force(walls):
        sim = _simulator(law, options, start, start + [4, 0], walls, 0.1, LONE_SPEED)
        return next(force for force in sim.forces if isinstance(force, ObstacleForce))()

    reference = force(single)
    return {
        label: float(np.linalg.norm(force(walls) - reference, axis=1).max())
        for label, walls in {
            "split_delta": subdivided,
            "duplicate_delta": duplicate_group,
            "stack_delta": stacked,
            "oblique_delta": [*single, *oblique],
        }.items()
    }


def _fit(seeds: list[int]) -> tuple[GroupedWallConfig, GroupedWallConfig, list[dict]]:
    trials: list[dict[str, Any]] = []
    for amplitude, decay, stiffness in itertools.product(
        (1.6, 2.5, 3.5, 5.0), (0.025, 0.04, 0.06), (0.0, 40.0, 160.0, 500.0)
    ):
        options = GroupedWallConfig(
            amplitude=amplitude, decay_m=decay, stiffness=stiffness, project_contact=False
        )
        rows = [
            _measure(GROUPED_WALL_V1, options, case, seed)
            for seed in seeds[:2]
            for case in TRAIN[:4]
        ]
        trials.append({"options": asdict(options), "rows": rows})

    # Screen the penalty law independently: near-wall motion and stopping can
    # depend on stiffness, whereas feasible projected trajectories rarely activate it.
    def score(rows):
        lone, blocked, wall, clearance = rows[:4]
        lone_2, blocked_2, wall_2, clearance_2 = rows[4:]
        return (
            -(lone["passed"] + lone_2["passed"]),
            -int(blocked["stopped"]) - int(blocked_2["stopped"]),
            sum(row["pen"] for row in rows),
            abs(
                np.mean([clearance["cruise_clearance"] or 0, clearance_2["cruise_clearance"] or 0])
                - CLEARANCE_REFERENCE
            ),
            sum(abs(row["final_clearance"] - 0.025) for row in (wall, wall_2)),
            sum(row["speed_jitter"] for row in rows),
        )

    winner = min(trials, key=lambda row: score(row["rows"]))
    penalty = GroupedWallConfig(**winner["options"])
    shortlist: list[dict[str, Any]] = []
    for amplitude, decay in itertools.product((1.6, 2.5, 3.5, 5.0), (0.025, 0.04, 0.06)):
        options = replace(penalty, amplitude=amplitude, decay_m=decay, project_contact=True)
        rows = [
            _measure(GROUPED_WALL_V1, options, case, seed)
            for seed in seeds[:2]
            for case in TRAIN[:4]
        ]
        shortlist.append({"options": asdict(options), "rows": rows})
    shortlisted = sorted(shortlist, key=lambda row: score(row["rows"]))[:3]
    for trial in shortlisted:
        options = GroupedWallConfig(**trial["options"])
        trial["flow"] = [_measure(GROUPED_WALL_V1, options, TRAIN[-1], seed) for seed in seeds[:2]]

    # Retain geometry/stop invariants as hard gates, then fit clearance, flow and
    # head-on proximity together among the screened candidates.
    def projected_score(trial):
        errors = score(trial["rows"])
        flow_error = abs(np.mean([row["specific_flow"] for row in trial["flow"]]) - FLOW_REFERENCE)
        return (*errors[:3], errors[3] / 0.05 + errors[4] / 0.05 + flow_error / FLOW_REFERENCE)

    projected = GroupedWallConfig(**min(shortlisted, key=projected_score)["options"])
    return penalty, projected, [*trials, *shortlist]


def _candidates(penalty, projected):
    yield from ((name, law, None) for name, law in BASELINES.items())
    yield "grouped-inverse-sum", GROUPED_WALL_V1, replace(projected, kernel="inverse_power")
    yield (
        "grouped-inverse-cap",
        GROUPED_WALL_V1,
        replace(projected, kernel="inverse_power", aggregation="cap"),
    )
    for aggregation in ("sum", "cap"):
        yield (
            f"exp-penalty-{aggregation}",
            GROUPED_WALL_V1,
            replace(penalty, aggregation=aggregation),
        )
        for side in (1.0, 0.45):
            label = f"exp-projection-{aggregation}" + ("-directional" if side < 1 else "")
            yield (
                label,
                GROUPED_WALL_V1,
                replace(projected, aggregation=aggregation, side_weight=side),
            )


def _read_manifest(path: Path) -> dict[str, list[int]]:
    raw = json.loads(path.read_text())
    band = raw["authorized_interval"]
    train, held = raw["train"], raw["held_out"]
    flat = train + held
    if (
        len(band) != 2
        or any(type(n) is not int for n in band)
        or not 1 <= band[1] - band[0] < 100
        or any(type(n) is not int or not band[0] <= n <= band[1] or n >= 50_000 for n in flat)
        or len(flat) != len(set(flat))
        or not 2 <= len(train) <= 24
        or not 2 <= len(held) <= 24
    ):
        raise ValueError("Provide unique development inputs in the separately authorized interval.")
    for value in flat:
        check_simulation_seed(value, boundary="grouped wall development")
    return {"train": train, "held_out": held}


def _forward_drive_witnesses(options: GroupedWallConfig) -> dict:
    """Bound stationary opposition and preserve traces and zero-net-drive witnesses."""
    # For paths with >=25 mm lateral body clearance at each jamb, the
    # exponential and normal component both decrease with that lateral distance.
    # Within each longitudinal interval, evaluate the exponential at its near
    # endpoint and the increasing normal component at its far endpoint.
    lateral = RADIUS + 0.025
    max_approach = np.sqrt((RADIUS + options.cutoff_m) ** 2 - lateral**2)
    edges = np.linspace(0.0, max_approach, 401)
    distance = np.hypot(edges, lateral)
    terms = (
        options.amplitude
        * np.maximum(
            0.0,
            np.exp(-(distance[:-1] - RADIUS) / options.decay_m)
            - np.exp(-options.cutoff_m / options.decay_m),
        )
        * edges[1:]
        / distance[1:]
    )
    bound = float(2 * terms.max())
    records = {}
    for width in (0.751, 0.8, 1.0, 1.2):
        for aggregation in ("sum", "cap"):
            config = replace(options, aggregation=aggregation)
            case = Case("lone", width)
            start = np.array([[-3.5, 0.0]])
            goal = np.array([[4.0, 0.0]])
            walls = _door(case)
            sim = _simulator(GROUPED_WALL_V1, config, start, goal, walls, 0.1, LONE_SPEED)
            desired, _, wall, *_ = sim.forces
            trace = []
            for step in range(250):
                x, _, vx, _ = sim.peds.state[0, :4]
                if -1.0 <= x <= 0.6:
                    trace.append(
                        [
                            step * 0.1,
                            float(x),
                            float(vx),
                            float(desired()[0, 0]),
                            float(wall()[0, 0]),
                        ]
                    )
                sim.step()
            # At the desired speed the net drive from the relaxation term is zero.
            sim.peds.state[0, :4] = [-0.15, 0.0, LONE_SPEED, 0.0]
            witness = [float(desired()[0, 0]), float(wall()[0, 0])]
            records[f"{width:g}/{aggregation}"] = {"trace": trace, "zero_drive": witness}
    for name in ("closed_wall", "jamb_free", "exit_plane_goal"):
        case = Case("lone", 1.2)
        walls = _door(case) if name == "exit_plane_goal" else _corridor(case.corridor)
        if name == "closed_wall":
            walls.append([(0, 0, -2, 2)])
        goal = np.array([[0.0 if name == "exit_plane_goal" else 4.0, 0.0]])
        sim = _simulator(
            GROUPED_WALL_V1, options, np.array([[-3.5, 0.0]]), goal, walls, 0.1, LONE_SPEED
        )
        track = np.empty((251, 1, 4))
        for step in range(len(track)):
            track[step] = sim.peds.state[:, :4]
            sim.step()
        times, _, recross = _passages(track, case, [1.0])
        records[name] = {
            "pass": bool(times),
            "recross": recross,
            "final_x": float(track[-1, 0, 0]),
            "min_clearance": float(_swept_clearance(track, walls).min()),
        }
    return {
        "straight_jamb_opposition_upper_mps2": bound,
        "minimum_stationary_drive_mps2": LONE_SPEED / 0.5,
        "records": records,
    }


def main() -> None:
    """Write a deterministic private receipt from the bounded paired comparison."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--repeat-only", type=Path, help="Reuse fitted options and repeat two paired trials."
    )
    parser.add_argument("--witness-only", type=Path, help="Reuse fitted options for force traces.")
    args = parser.parse_args()
    seeds = _read_manifest(args.development_manifest)
    if args.witness_only:
        options = GroupedWallConfig(**json.loads(args.witness_only.read_text())["projected"])
        args.output.write_text(
            json.dumps(_forward_drive_witnesses(options), allow_nan=False) + "\n"
        )
        return
    if args.repeat_only:
        previous = json.loads(args.repeat_only.read_text())
        penalty = GroupedWallConfig(**previous["penalty"])
        projected = GroupedWallConfig(**previous["projected"])
        fit_trials = []
    else:
        penalty, projected, fit_trials = _fit(seeds["train"])
    results = {}
    for name, law, options in _candidates(penalty, projected):
        result = {}
        for split, cases in (("train", TRAIN), ("held_out", HELD_OUT)):
            inputs = seeds[split][:2] if args.repeat_only else seeds[split]
            result[split] = {
                "trials": {
                    case.name: [_measure(law, options, case, seed) for seed in inputs]
                    for case in cases
                },
                "probes": [
                    _probes(law, options, seed, held=split == "held_out") for seed in inputs
                ],
            }
        results[name] = result
    payload = {
        "penalty": asdict(penalty),
        "projected": asdict(projected),
        "fit_trials": fit_trials,
        "results": results,
    }
    args.output.write_text(json.dumps(payload, allow_nan=False, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
