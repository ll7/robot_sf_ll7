"""Measure and verify a stationary-robot census on the pinned legacy producer."""

from __future__ import annotations

import argparse
import fcntl
import io
import json
import math
import os
import platform
import re
import subprocess
import sys
import tempfile
import time
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from itertools import pairwise
from pathlib import Path
from unittest.mock import patch
from zipfile import BadZipFile, ZipFile

import numpy as np
import shapely
import yaml
from shapely.geometry import LineString, Point
from shapely.ops import unary_union

SCHEMA = "legacy-wall-census.v1"
ROW_SCHEMA = "legacy-wall-census-row.v1"
COVERAGE_SCHEMA = "legacy-wall-census-coverage.v1"
LEGACY_LAW = "legacy_shifted_gradient_v1"
PRODUCER = "66f402ba176b13e45210d0da0b2cf20fcdc0cc02"
MANIFEST = "configs/scenarios/classic_interactions_francis2023_release_0_0_8_v1.yaml"
EPS = 1e-8
SMOKE_CELL = "classic_doorway_high"
SMOKE_SEED = 1011
CENSUS_SEEDS = tuple(range(1001, 1011))


@dataclass(frozen=True)
class Gap:
    """A cross-section or throat bounded by two parallel faces and jambs."""

    name: str
    axis: int
    low_face: float
    high_face: float
    low_jamb: float
    high_jamb: float

    @property
    def middle(self) -> float:
        """Return the centre-crossing plane along the longitudinal axis."""
        return (self.low_face + self.high_face) * 0.5


SMOKE_FIXTURE_GATE = Gap("lone_door", 0, 4.9, 5.1, 3.4, 4.6)


@dataclass(frozen=True)
class Assignment:
    """The first continuous trip from the actual spawn towards its assigned targets."""

    kind: str
    points: list[tuple[float, float]]
    delay_s: float = 0.0


def require(condition, reason):
    """Refuse an invalid configuration, source or execution receipt."""
    if not condition:
        raise ValueError(reason)


def json_bytes(value):
    """Serialize evidence without allowing non-finite numeric values."""
    return (
        json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n"
    ).encode()


def file_sha(path):
    """Hash a bounded input or a complete slot archive."""
    return sha256(path.read_bytes()).hexdigest()


def read_json(raw):
    """Read JSON while refusing duplicate keys and non-finite values."""

    def unique(pairs):
        result = dict(pairs)
        require(len(result) == len(pairs), "duplicate JSON key")
        return result

    def nonfinite(_value):
        raise ValueError("nonfinite JSON value")

    return json.loads(raw, object_pairs_hook=unique, parse_constant=nonfinite)


def expected_slots(spec):
    """Enumerate the locked scenario-major, seed-minor development denominator."""
    scenarios, seeds = spec["scenarios"], spec["seeds"]
    require(
        len(scenarios) == len(set(scenarios)) == 48
        and all(re.fullmatch(r"[a-z0-9_]+", name) for name in scenarios),
        "expected 48 unique release scenario names",
    )
    require(
        len(seeds) == len(set(seeds)) == 10
        and all(
            type(seed) is int and (1001 <= seed <= 1200 or 4001 <= seed <= 4600) for seed in seeds
        ),
        "expected ten unique development seeds",
    )
    return [(scenario, seed) for scenario in scenarios for seed in seeds]


def read_spec(path):
    """Read the v1 source pin, observation design and approved gap inventory."""
    spec = yaml.safe_load(path.read_bytes())
    require(spec["schema"] == SCHEMA, "unsupported census contract")
    require(spec["producer"] == PRODUCER and spec["release_manifest"] == MANIFEST, "producer pin")
    require((spec["steps"], spec["dt_s"]) == (700, 0.1), "v1 observation interval")
    require(tuple(spec["seeds"]) == CENSUS_SEEDS, "v1 seed schedule mismatch")
    require(spec["legacy_force"]["law"] == LEGACY_LAW, "v1 legacy law required")
    require(set(spec["gaps"]) <= set(spec["scenarios"]), "gap names an unknown scenario")
    expected_slots(spec)
    return spec


def paired_id(scenario, seed):
    """Give each cell/seed one comparison identity independent of wall-law results."""
    return f"wall-census.v1/{scenario}/{seed}"


def gaps_for(spec, scenario, solid):
    """Build registered gates and check their jambs against the producer map."""
    result = []
    for name, (axis, low, high, left, right) in spec["gaps"].get(scenario, {}).items():
        require(axis in {"x", "y"} and low <= high and left < right, "invalid registered gap")
        gate = Gap(name, int(axis == "y"), low, high, left, right)
        ends = [(gate.middle, side) for side in (left, right)]
        if gate.axis:
            ends = [(transverse, longitudinal) for longitudinal, transverse in ends]
        require(all(solid.distance(Point(end)) <= EPS for end in ends), f"{name}: jamb off wall")
        require(
            solid.distance(LineString(ends).interpolate(0.5, normalized=True)) > EPS,
            f"{name}: gap midpoint inside wall",
        )
        result.append(gate)
    return result


def route_clearance(points, walls, radius):
    """Give the proposed polyline's minimum swept disk clearance."""
    path = LineString(points)
    return float(path.distance(walls) - radius)


def wall_clearance(positions, solid, radius, walls=None):
    """Return contact clearance and signed body-edge depth at sample centres."""
    points = shapely.points(positions)
    walls = solid if walls is None else walls
    contact = shapely.distance(points, walls) - radius
    if solid.is_empty:
        return contact, contact.copy()
    interior = shapely.contains(solid, points)
    signed = np.where(interior, -shapely.distance(points, solid.boundary) - radius, contact)
    return contact, signed


def gap_direction(points, gap, radius):
    """Find a continuous intended passage from the initial side through the aperture."""
    if not points or abs(points[0][gap.axis] - gap.middle) <= EPS:
        return None
    direction = 1 if points[0][gap.axis] < gap.middle else -1
    exit_face = gap.high_face if direction == 1 else gap.low_face
    plane = direction * gap.middle
    clear_at = direction * exit_face + radius
    lateral = 1 - gap.axis
    in_aperture = False
    for start, end in pairwise(points):
        before, after = direction * start[gap.axis], direction * end[gap.axis]
        lateral_delta = end[lateral] - start[lateral]
        if before < plane <= after:
            at_plane = start[lateral] + (plane - before) / (after - before) * lateral_delta
            in_aperture = gap.low_jamb <= at_plane <= gap.high_jamb
        if not in_aperture or after < plane:
            in_aperture = False
            continue

        cleared = after >= clear_at - EPS
        at_end = end[lateral]
        if after > clear_at:
            at_end = start[lateral] + (clear_at - before) / (after - before) * lateral_delta
        in_aperture = gap.low_jamb <= at_end <= gap.high_jamb
        if in_aperture and cleared:
            return direction
    return None


def measure_gap(positions, swept, gap, direction, radius, dt, stalled):
    """Measure directed clearance through the assigned throat and censored exposure."""
    long = direction * positions[:, gap.axis]
    lateral = positions[:, 1 - gap.axis]
    entry, exit_ = sorted((direction * gap.low_face, direction * gap.high_face))
    plane = direction * gap.middle
    inside = (long >= entry - radius) & (long <= exit_ + radius)
    crossing = None
    for index in np.flatnonzero((long[:-1] < plane) & (long[1:] >= plane)):
        along = long[index + 1] - long[index]
        jamb = lateral[index] + (plane - long[index]) / along * (
            lateral[index + 1] - lateral[index]
        )
        if not gap.low_jamb <= jamb <= gap.high_jamb:
            continue
        next_indices = np.flatnonzero(
            (long[index + 1 :] >= exit_ + radius) | (long[index + 1 :] < plane)
        )
        if not next_indices.size:
            continue
        end = index + 1 + int(next_indices[0])
        if long[end] < exit_ + radius:
            continue
        # The body must leave the far face within the aperture, not adjacent to a jamb.
        clear_fraction = (exit_ + radius - long[end - 1]) / (long[end] - long[end - 1])
        at_clear = lateral[end - 1] + clear_fraction * (lateral[end] - lateral[end - 1])
        if not gap.low_jamb <= at_clear <= gap.high_jamb:
            continue
        start = int(index)
        while start > 0 and inside[start]:
            start -= 1
        overlap = bool(np.any(swept[start:end] < -EPS))
        crossing = (
            "crossing_with_overlap" if overlap else "clean_crossing",
            (end - 1 + clear_fraction) * dt,
        )
        break
    outcome = "upstream_stall" if stalled and long[-1] < entry else "unfinished"
    risk_s = (len(long) - 1) * dt
    if crossing is not None:
        outcome, risk_s = crossing
    return {
        "gap": gap.name,
        "direction": direction,
        "outcome": outcome,
        "risk_s": risk_s,
        "final_progress_from_exit_m": float(long[-1] - exit_),
        "final_jamb_margin_m": float(min(lateral[-1] - gap.low_jamb, gap.high_jamb - lateral[-1])),
        "initial_body_at_throat": bool(inside[0]),
    }


def git_bytes(root, *args):
    """Read pinned source state without retaining checkout-specific paths."""
    return subprocess.check_output(["git", "-C", str(root), *args], stderr=subprocess.DEVNULL)


def clean_source(root, expected):
    """Refuse the wrong revision and any tracked or unignored working-tree changes."""
    require(
        git_bytes(root, "rev-parse", "--verify", "HEAD").decode().strip() == expected,
        "source HEAD does not match pin",
    )
    require(
        not git_bytes(root, "status", "--porcelain", "--untracked-files=normal"),
        "source checkout is dirty",
    )


def scenario_inputs(producer, spec, config):
    """Resolve the release inventory using the isolated historical scenario loader."""
    import pysocialforce

    import robot_sf
    from robot_sf.training.scenario_loader import load_scenarios

    clean_source(producer, spec["producer"])
    require(
        Path(robot_sf.__file__).resolve().is_relative_to(producer / "robot_sf"),
        "robot_sf import outside producer",
    )
    require(
        Path(pysocialforce.__file__).resolve().is_relative_to(producer / "fast-pysf"),
        "fast-pysf import outside producer",
    )
    require(
        Path(sys.prefix).resolve() == (producer / ".venv").resolve(),
        "run with the producer's locked virtual environment",
    )
    require(
        all(
            os.environ.get(name) == "1"
            for name in (
                "OMP_NUM_THREADS",
                "MKL_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "NUMBA_NUM_THREADS",
            )
        ),
        "numeric thread caps must all equal one",
    )
    path = producer / MANIFEST
    loaded = load_scenarios(path)
    scenarios = {row["name"]: row for row in loaded}
    require(len(scenarios) == len(loaded), "duplicated producer scenario")
    require(list(scenarios) == spec["scenarios"], "producer scenario inventory mismatch")
    closure = git_bytes(
        producer,
        "ls-tree",
        "-r",
        spec["producer"],
        "--",
        "robot_sf",
        "fast-pysf",
        "configs",
        "maps",
        "pyproject.toml",
        "uv.lock",
    )
    common = {
        "source": spec["producer"],
        "source_sha256": sha256(closure).hexdigest(),
        "spec_sha256": file_sha(config),
        "observer_sha256": file_sha(Path(__file__)),
        "lock_sha256": file_sha(producer / "uv.lock"),
        "steps": spec["steps"],
        "dt_s": spec["dt_s"],
        "legacy_force": spec["legacy_force"],
    }
    resolved = {}
    bindings = {}
    for scenario, seed in expected_slots(spec):
        if scenario not in resolved:
            resolved[scenario] = cell_input(producer, path, scenarios[scenario], spec)
        _, map_digest, scenario_digest = resolved[scenario]
        bindings[f"{scenario}/{seed}"] = {
            **common,
            "scenario": scenario,
            "seed": seed,
            "paired_id": paired_id(scenario, seed),
            "map_sha256": map_digest,
            "scenario_sha256": scenario_digest,
        }
    return scenarios, bindings


def cell_input(producer, path, scenario, spec):
    """Validate map/gate geometry without stepping, and hash the materialized cell."""
    from robot_sf.training.scenario_loader import build_robot_config_from_scenario

    cfg = build_robot_config_from_scenario(scenario, scenario_path=path)
    (map_def,) = cfg.map_pool.map_defs.values()
    solid = unary_union([p for obstacle in map_def.obstacles for p in obstacle.iter_polygons()])
    gaps_for(spec, scenario["name"], solid)
    digest = sha256(shapely.to_wkb(solid, byte_order=1)).hexdigest()

    def relative_paths(value):
        if isinstance(value, dict):
            return {key: relative_paths(item) for key, item in value.items()}
        if isinstance(value, (tuple, list)):
            return [relative_paths(item) for item in value]
        if isinstance(value, (str, Path)):
            return str(value).replace(f"{producer}/", "")
        return value

    return cfg, digest, sha256(json_bytes(relative_paths(scenario))).hexdigest()


def assignments(sim, initial):
    """Read existing route and single-actor intent without changing behaviour."""
    from robot_sf.ped_npc.ped_behavior import FollowRouteBehavior, SinglePedestrianBehavior

    intent = [Assignment("unassigned", []) for _ in initial]
    for behavior in sim.peds_behaviors:
        if isinstance(behavior, FollowRouteBehavior):
            for gid, route in behavior.route_assignments.items():
                target = behavior.navigators[gid].waypoint_id
                for local_id in behavior.groups.groups[gid]:
                    pid = int(local_id) + int(behavior.global_ped_offset)
                    intent[pid] = Assignment(
                        "route", [tuple(initial[pid, :2]), *route.waypoints[target:]]
                    )
        if isinstance(behavior, SinglePedestrianBehavior):
            for runtime in behavior._runtimes:
                pid, definition = runtime.ped_id, runtime.definition
                targets = runtime.trajectory or ([definition.goal] if definition.goal else [])
                kind = "route" if runtime.trajectory else "goal_only"
                if (
                    definition.role
                    or definition.wait_at
                    or definition.hold_until_robot_within_m
                    or definition.speed_m_s == 0
                ):
                    kind = "scripted"
                elif not targets:
                    kind = "unassigned"
                intent[pid] = Assignment(
                    kind, [tuple(initial[pid, :2]), *targets], float(definition.start_delay_s)
                )
    return intent


def legacy_force(sim):
    """Record active force defaults from the pinned PySF instance."""
    force = sim.pysf_sim.config.obstacle_force_config
    return {
        "law": str(force.law_version),
        "factor": force.factor,
        "threshold": force.threshold,
        "sigma": force.sigma,
        "force_radius_m": float(sim.pysf_sim.peds.agent_radius),
        "body_radius_m": float(sim.config.ped_radius),
    }


def observe(sim, steps):
    """Observe native first respawns directly so no teleport can count as a crossing."""
    from robot_sf.ped_npc.ped_behavior import FollowRouteBehavior

    initial = np.asarray(sim.pysf_state.pysf_states(), dtype=float).copy()
    intent = assignments(sim, initial)
    poses = list(sim.robot_poses)
    state = np.empty((steps + 1, len(initial), 4))
    state[0] = initial[:, :4]
    last_tick = np.full(len(initial), steps, dtype=int)
    native_respawn = FollowRouteBehavior.respawn_group_at_start

    def observe_respawn(behavior, group_id, **kwargs):
        for pid in behavior.groups.groups[group_id]:
            row = int(pid) + behavior.global_ped_offset
            last_tick[row] = min(last_tick[row], tick - 1)
        return native_respawn(behavior, group_id, **kwargs)

    with patch.object(FollowRouteBehavior, "respawn_group_at_start", observe_respawn):
        for tick in range(1, steps + 1):
            sim.step_once([(0.0, 0.0)] * len(poses))
            state[tick] = sim.pysf_state.pysf_states()[:, :4]
    require(list(sim.robot_poses) == poses, "stationary robot control moved")
    require(bool(np.isfinite(state).all()), "nonfinite episode state")
    return initial, intent, state, last_tick


def actor_metrics(track, intent, solid, walls, gates, spec, *, censored):
    """Summarize route validity, first-trip progress and independent contact geometry."""
    dt, radius = spec["dt_s"], spec["legacy_force"]["body_radius_m"]
    positions = track[:, :2]
    contact, signed = wall_clearance(positions, solid, radius, walls)
    swept = (
        shapely.distance(
            shapely.linestrings(np.stack((positions[:-1], positions[1:]), axis=1)), walls
        )
        - radius
    )
    delay = min(len(track) - 1, math.ceil(intent.delay_s / dt - EPS))
    positions_at_risk = positions[delay:]
    window = round(spec["stall"]["window_s"] / dt)
    stalled = (
        len(positions_at_risk) > window
        and np.linalg.norm(positions[-1] - positions[-1 - window])
        < spec["stall"]["net_displacement_m"]
        and np.linalg.norm(track[-window:, 2:], axis=1).mean() < spec["stall"]["mean_speed_m_s"]
    )
    clearance = None
    risk_s = 0.0
    gaps = []
    outcome = intent.kind
    reached = None
    if intent.kind in {"route", "goal_only"} and len(intent.points) >= 2:
        clearance = route_clearance(intent.points, walls, radius)
        goal_dist = np.linalg.norm(positions_at_risk - intent.points[-1], axis=1)
        reach_ticks = np.flatnonzero(goal_dist <= 1.0)
        if reach_ticks.size:
            reached = int(reach_ticks[0]) * dt
        risk_s = (len(positions_at_risk) - 1) * dt if reached is None else reached
        outcome = "unfinished"
        if clearance < -EPS:
            outcome = "no_route"
        elif reached is not None:
            outcome = "goal_reached"
        elif stalled:
            outcome = "stalled"
        for gate in gates:
            direction = gap_direction(intent.points, gate, radius)
            if direction is not None:
                gap = measure_gap(
                    positions_at_risk,
                    swept[delay:],
                    gate,
                    direction,
                    radius,
                    dt,
                    outcome == "stalled",
                )
                if outcome == "no_route" and gap["outcome"] == "unfinished":
                    gap["outcome"] = "no_route"
                gaps.append(gap)
    minimum = min(float(contact.min()), float(swept.min(initial=np.inf)))
    return {
        "assignment": intent.kind,
        "planned_points": intent.points,
        "route_outcome": outcome,
        "planned_clearance_m": clearance,
        "gaps": gaps,
        "trip_censored_by_respawn": censored,
        "risk_s": risk_s,
        "first_goal_within_1m_s": reached,
        "initial_wall_clearance_m": float(signed[0]),
        "final_wall_clearance_m": float(signed[-1]),
        "minimum_sampled_signed_wall_clearance_m": float(signed.min()),
        "minimum_swept_wall_clearance_m": minimum,
        "wall_overlap": minimum < -EPS,
    }


def run_slot(producer, scenario, binding, spec, scratch, *, fixture=False):
    """Acquire one complete isolated trace using the unchanged legacy simulator."""
    from robot_sf.sim.simulator import init_simulators

    require(binding["seed"] in (*CENSUS_SEEDS, SMOKE_SEED), "unexpected development seed")
    np.random.seed(binding["seed"])
    if fixture:
        sim = aperture_fixture(binding["seed"], spec)
    else:
        cfg, _, _ = cell_input(producer, producer / MANIFEST, scenario, spec)
        settings = cfg.sim_config
        settings.pedestrian_seed = settings.route_spawn_seed = binding["seed"]
        settings.sim_time_in_secs = spec["steps"] * spec["dt_s"]
        require(settings.time_per_step_in_secs == spec["dt_s"], "producer timestep mismatch")
        (map_def,) = cfg.map_pool.map_defs.values()
        (sim,) = init_simulators(cfg, map_def, num_robots=1, random_start_pos=False)
    force = legacy_force(sim)
    require(force == spec["legacy_force"], "historical force defaults mismatch")
    require(sim.obstacle_force_law_metadata()["enabled"] is True, "obstacle force disabled")
    solid = unary_union([p for o in sim.map_def.obstacles for p in o.iter_polygons()])
    walls = unary_union(
        [solid, *[LineString(edge[:4].reshape(2, 2)) for edge in sim.get_obstacle_lines()]]
    )
    gates = [SMOKE_FIXTURE_GATE] if fixture else gaps_for(spec, binding["scenario"], solid)
    started = time.monotonic()
    initial, intent, state, last_tick = observe(sim, spec["steps"])
    if len(initial):
        require(
            sim.obstacle_force_law_metadata()["applied"] is True, "obstacle force was not applied"
        )
    require(
        not any(getattr(behavior, "respawn_overlap_events", ()) for behavior in sim.peds_behaviors),
        "unguarded native respawn fallback",
    )
    actors = [
        {
            "pedestrian": pid,
            **actor_metrics(
                state[: end + 1, pid],
                intent[pid],
                solid,
                walls,
                gates,
                spec,
                censored=bool(end < spec["steps"]),
            ),
        }
        for pid, end in enumerate(last_tick)
    ]
    trace = io.BytesIO()
    np.savez_compressed(trace, state=state, last_tick=last_tick, initial=initial)
    raw = trace.getvalue()
    row = {
        **binding,
        "schema": ROW_SCHEMA,
        "status": "complete",
        "fallback": False,
        "trace_sha256": sha256(raw).hexdigest(),
        "geometry_sha256": sha256(shapely.to_wkb(walls, byte_order=1)).hexdigest(),
        "initial_state_sha256": sha256(np.asarray(initial, dtype="<f8").tobytes()).hexdigest(),
        "law": LEGACY_LAW,
        "legacy_force": force,
        "steps": spec["steps"],
        "dt_s": spec["dt_s"],
        "gates": [gate.name for gate in gates],
        "actors": actors,
        "simulation_and_metrics_wall_s": time.monotonic() - started,
        "execution": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "shapely": shapely.__version__,
            "numeric_threads": 1,
            "array_job": os.environ.get("SLURM_ARRAY_JOB_ID"),
            "array_index": os.environ.get("SLURM_ARRAY_TASK_ID"),
        },
    }
    with tempfile.TemporaryFile(dir=scratch) as staged:
        with ZipFile(staged, "w") as archive:
            archive.writestr("row.json", json_bytes(row))
            archive.writestr("trace.npz", raw)
        staged.seek(0)
        return staged.read()


def aperture_fixture(seed, spec):
    """Recreate #10295's deterministic no-robot, one-walker aperture control."""
    from robot_sf.nav.global_route import GlobalRoute
    from robot_sf.nav.map_config import MapDefinition, SinglePedestrianDefinition
    from robot_sf.nav.obstacle import Obstacle
    from robot_sf.sim.sim_config import SimulationSettings
    from robot_sf.sim.simulator import Simulator

    spawn = ((0.2, 0.2), (0.8, 0.2), (0.2, 0.8))
    goal = ((9.2, 7.2), (9.8, 7.2), (9.2, 7.8))
    jitter = float(np.random.default_rng(seed).uniform(-0.04, 0.04))
    map_def = MapDefinition(
        width=10,
        height=8,
        robot_spawn_zones=[spawn],
        robot_goal_zones=[goal],
        ped_spawn_zones=[],
        ped_goal_zones=[],
        ped_crowded_zones=[],
        ped_routes=[],
        bounds=[((0, 0), (10, 0)), ((10, 0), (10, 8)), ((10, 8), (0, 8)), ((0, 8), (0, 0))],
        obstacles=[
            Obstacle([(4.9, 0), (5.1, 0), (5.1, 3.4), (4.9, 3.4)]),
            Obstacle([(4.9, 4.6), (5.1, 4.6), (5.1, 8), (4.9, 8)]),
        ],
        robot_routes=[GlobalRoute(0, 0, [(0.5, 0.5), (9.5, 7.5)], spawn, goal)],
        single_pedestrians=[
            SinglePedestrianDefinition(
                id="lone-aperture",
                start=(2, 4 + jitter),
                trajectory=[(8, 4 + jitter)],
                speed_m_s=0.65,
            )
        ],
    )
    settings = SimulationSettings(
        sim_time_in_secs=spec["steps"] * spec["dt_s"],
        time_per_step_in_secs=spec["dt_s"],
        difficulty=0,
        ped_density_by_difficulty=[0.0],
        pedestrian_seed=seed,
        route_spawn_seed=seed,
        max_total_pedestrians=1,
    )
    return Simulator(
        settings,
        map_def,
        robots=[],
        goal_proximity_threshold=0.0,
        random_start_pos=False,
        peds_have_obstacle_forces=True,
    )


def archive_row(payload, binding, spec, *, fixture=False):
    """Check the identity bindings, raw trace, actor inventory and registered gates."""
    with ZipFile(io.BytesIO(payload)) as archive:
        require(
            sorted(archive.namelist()) == ["row.json", "trace.npz"], "unexpected archive members"
        )
        row = read_json(archive.read("row.json"))
        raw = archive.read("trace.npz")
    for field, value in binding.items():
        require(row.get(field) == value, f"row {field} does not match expected binding")
    require(row.get("schema") == ROW_SCHEMA and row.get("status") == "complete", "incomplete row")
    require(
        row.get("law") == LEGACY_LAW and row.get("fallback") is False, "non-legacy or degraded row"
    )
    require(sha256(raw).hexdigest() == row.get("trace_sha256"), "trace digest mismatch")
    require(
        isinstance(row.get("geometry_sha256"), str)
        and re.fullmatch(r"[a-f0-9]{64}", row["geometry_sha256"]),
        "invalid geometry digest",
    )
    registered_gates = (
        [SMOKE_FIXTURE_GATE.name] if fixture else list(spec["gaps"].get(binding["scenario"], {}))
    )
    require(
        row.get("gates") == registered_gates,
        "row gate inventory does not match the preregistered cell",
    )
    with np.load(io.BytesIO(raw), allow_pickle=False) as trace:
        state, stop, initial = trace["state"], trace["last_tick"], trace["initial"]
        require(
            state.shape == (row["steps"] + 1, len(row["actors"]), 4)
            and stop.shape == (state.shape[1],)
            and np.issubdtype(stop.dtype, np.integer)
            and bool(((stop >= 0) & (stop <= row["steps"])).all())
            and bool(np.isfinite(state).all()),
            "incomplete or nonfinite trace",
        )
        require(
            initial.ndim == 2
            and initial.shape[1] >= 4
            and bool(np.array_equal(initial[:, :4], state[0]))
            and sha256(np.asarray(initial, dtype="<f8").tobytes()).hexdigest()
            == row.get("initial_state_sha256"),
            "initial identity digest mismatch",
        )
        require(
            [actor["pedestrian"] for actor in row["actors"]] == list(range(len(stop))),
            "missing or duplicate actor",
        )
    for actor in row["actors"]:
        gaps = actor.get("gaps")
        require(isinstance(gaps, list), "invalid actor gap records")
        require(
            all(isinstance(gap, dict) and gap.get("gap") in registered_gates for gap in gaps),
            "actor gap record names an unregistered gate",
        )
    return row


def inspect_coverage(root, bindings, receipt, spec):
    """Read each referenced archive without changing its bytes."""
    require(receipt.get("schema") == COVERAGE_SCHEMA, "unsupported coverage receipt")
    require(isinstance(receipt.get("rows"), dict), "coverage receipt has no row inventory")
    for key, digest in receipt["rows"].items():
        require(key in bindings, "unexpected slot in coverage receipt")
        require(
            isinstance(digest, str) and re.fullmatch(r"[a-f0-9]{64}", digest),
            "invalid archive digest",
        )
        archive = root / "rows" / f"{key}.zip"
        payload = archive.read_bytes()
        require(sha256(payload).hexdigest() == digest, "archive digest mismatch")
        archive_row(payload, bindings[key], spec)
    return receipt["rows"]


def publish(path, payload):
    """Publish a complete file exclusively, then verify its durable bytes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent) as staged:
        staged.write(payload)
        staged.flush()
        os.fsync(staged.fileno())
        os.link(staged.name, path)
        require(file_sha(path) == sha256(payload).hexdigest(), "durable readback digest mismatch")
        fd = os.open(path.parent, os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def create_plan(args, bindings, spec):
    """Stage verified custody rows and publish the frozen missing-slot plan."""
    root = args.output
    root.mkdir(parents=True, exist_ok=True)
    with (root / "plan.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        require(not (root / "plan.json").exists(), "campaign plan already exists")
        existing = present_slots(root)
        reused = {}
        custody = {"status": "reviewed_no_matching_rows"}
        if args.prior:
            payload = args.prior.read_bytes()
            require(
                args.prior_sha256 == sha256(payload).hexdigest(), "prior receipt digest mismatch"
            )
            reused = inspect_coverage(args.prior.parent, bindings, read_json(payload), spec)
            require(existing <= reused.keys(), "unplanned rows already exist")
            for key, digest in reused.items():
                path = Path("rows") / f"{key}.zip"
                if key in existing:
                    require(file_sha(root / path) == digest, "staged row digest mismatch")
                else:
                    raw = (args.prior.parent / path).read_bytes()
                    require(sha256(raw).hexdigest() == digest, "prior archive changed during copy")
                    publish(root / path, raw)
            custody = {"status": "reused", "receipt_sha256": args.prior_sha256}
        else:
            require(args.prior_sha256 is None, "prior digest supplied without receipt")
            require(not existing, "unplanned rows already exist")
        cells = list(dict.fromkeys(row["scenario"] for row in bindings.values()))
        missing_cells = {row["scenario"] for key, row in bindings.items() if key not in reused}
        array = [i for i, cell in enumerate(cells) if cell in missing_cells]
        plan = {
            "schema": SCHEMA,
            "bindings": bindings,
            "cells": cells,
            "reused_rows": reused,
            "custody": custody,
            "array_indices": array,
        }
        publish(root / "plan.json", json_bytes(plan))
    print(
        json_bytes(
            {"expected": len(bindings), "reused": len(reused), "array_indices": array}
        ).decode(),
        end="",
    )


def read_plan(output, bindings):
    """Rebind persisted plan bytes and verify the missing-slot partition."""
    plan = read_json((output / "plan.json").read_bytes())
    require(plan.get("schema") == SCHEMA and plan["bindings"] == bindings, "plan source mismatch")
    require(plan["reused_rows"].keys() <= bindings.keys(), "unexpected prior slot in plan")
    cells = list(dict.fromkeys(binding["scenario"] for binding in bindings.values()))
    require(plan["cells"] == cells, "plan cell order mismatch")
    missing_cells = {
        row["scenario"] for key, row in bindings.items() if key not in plan["reused_rows"]
    }
    require(
        plan["array_indices"] == [i for i, cell in enumerate(cells) if cell in missing_cells],
        "plan array does not match missing slots",
    )
    return plan


def run_cell(args, plan, spec, scenarios):
    """Run only the currently missing keys in a scheduled cell."""
    require(args.index in plan["array_indices"], "cell outside planned missing coverage")
    name = plan["cells"][args.index]
    lock_file = args.output / f"cell-{args.index}.lock"
    with lock_file.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for key, binding in plan["bindings"].items():
            if binding["scenario"] != name:
                continue
            path = args.output / "rows" / f"{key}.zip"
            if path.exists():
                payload = path.read_bytes()
                if key in plan["reused_rows"]:
                    require(
                        sha256(payload).hexdigest() == plan["reused_rows"][key],
                        "verified prior archive changed",
                    )
                archive_row(payload, binding, spec)
                continue
            require(key not in plan["reused_rows"], "verified prior row disappeared")
            raw = run_slot(args.producer, scenarios[name], binding, spec, args.scratch)
            archive_row(raw, binding, spec)
            publish(path, raw)
    print(f"verified cell index {args.index}")


def present_slots(root):
    """Read the identity of each archive at its durable relative path."""
    directory = root / "rows"
    return {
        path.relative_to(directory).with_suffix("").as_posix() for path in directory.rglob("*.zip")
    }


def coverage(args, plan, spec):
    """Read back the exact campaign denominator and report validated counts by cell."""
    root = args.output
    bindings = plan["bindings"]
    rows = {}
    counts = {name: Counter() for name in plan["cells"]}
    missing = []
    actual = present_slots(root)
    require(plan["reused_rows"].keys() <= actual, "verified prior row disappeared")
    require(actual <= bindings.keys(), "unexpected slot in campaign output")
    for key, binding in bindings.items():
        if key not in actual:
            missing.append(key)
            continue
        payload = (root / "rows" / f"{key}.zip").read_bytes()
        row = archive_row(payload, binding, spec)
        rows[key] = sha256(payload).hexdigest()
        if key in plan["reused_rows"]:
            require(rows[key] == plan["reused_rows"][key], "verified prior archive changed")
        tally = counts[binding["scenario"]]
        tally["episodes"] += 1
        for gap in row["gates"]:
            tally[f"gap:{gap}:observed_episodes"] += 1
        for actor in row["actors"]:
            tally["pedestrians"] += 1
            tally[f"assignment:{actor['assignment']}"] += 1
            tally[f"route:{actor['route_outcome']}"] += 1
            tally["wall_overlap"] += int(actor["wall_overlap"])
            tally["actor_risk_s"] += actor["risk_s"]
            for gap in actor["gaps"]:
                prefix = f"gap:{gap['gap']}"
                tally[f"{prefix}:assigned"] += 1
                tally[f"{prefix}:{gap['outcome']}"] += 1
                tally[f"{prefix}:risk_s"] += gap["risk_s"]
    require(not missing or args.allow_partial, f"incomplete coverage: {len(missing)} missing")
    result = {
        "schema": COVERAGE_SCHEMA,
        "status": "partial" if missing else "complete",
        "expected": len(bindings),
        "rows": rows,
        "missing": missing,
        "by_cell": counts,
        "plan_sha256": file_sha(root / "plan.json"),
    }
    publish(root / args.receipt, json_bytes(result))
    print(
        json_bytes(
            {
                "expected": len(bindings),
                "verified": len(rows),
                "missing": len(missing),
                "receipt_sha256": file_sha(root / args.receipt),
            }
        ).decode(),
        end="",
    )


def smoke(args, bindings, spec, scenarios):
    """Run one separate-seed release cell and one deterministic aperture control."""
    seed = SMOKE_SEED
    for name in (SMOKE_CELL, "fixture"):
        require(not (args.output / f"{name}.zip").exists(), "smoke slot already exists")
        fixture = name == "fixture"
        source_cell = SMOKE_CELL if fixture else name
        binding = dict(bindings[f"{source_cell}/{CENSUS_SEEDS[0]}"])
        binding.update(seed=seed, paired_id=paired_id(source_cell, seed))
        if fixture:
            binding.update(
                scenario="fixture",
                paired_id=paired_id("fixture", seed),
                map_sha256=None,
                scenario_sha256=None,
            )
        raw = run_slot(
            args.producer, scenarios[source_cell], binding, spec, args.scratch, fixture=fixture
        )
        row = archive_row(raw, binding, spec, fixture=fixture)
        if fixture:
            require(len(row["actors"]) == 1, "lone-walker fixture identity mismatch")
            actor = row["actors"][0]
            require(
                actor["route_outcome"] == "stalled"
                and actor["gaps"][0]["outcome"] == "upstream_stall"
                and actor["final_wall_clearance_m"] > 0
                and not actor["wall_overlap"],
                "legacy lone walker did not reproduce stand-off",
            )
        publish(args.output / f"{name}.zip", raw)
        print(
            json_bytes(
                {
                    "scenario": name,
                    "actors": len(row["actors"]),
                    "observed_wall_s": row["simulation_and_metrics_wall_s"],
                    "sha256": file_sha(args.output / f"{name}.zip"),
                }
            ).decode(),
            end="",
        )


def main(argv=None):
    """Expose planning, bounded development smoke, missing-cell execution and intake."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--producer", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    commands = parser.add_subparsers(dest="command", required=True)
    plan = commands.add_parser("plan")
    custody = plan.add_mutually_exclusive_group(required=True)
    custody.add_argument("--prior", type=Path)
    custody.add_argument("--custody-reviewed-no-matching-rows", action="store_true")
    plan.add_argument("--prior-sha256")
    cell = commands.add_parser("cell")
    cell.add_argument("--index", type=int, required=True)
    cell.add_argument("--scratch", type=Path, required=True)
    pilot = commands.add_parser("smoke")
    pilot.add_argument("--scratch", type=Path, required=True)
    verify = commands.add_parser("verify")
    verify.add_argument("--allow-partial", action="store_true")
    verify.add_argument("--receipt", default="coverage.json")
    args = parser.parse_args(argv)
    try:
        # Keep native diagnostics and exception paths out of portable job output.
        from loguru import logger

        logger.remove()
        args.producer = args.producer.resolve()
        args.output = args.output.resolve()
        package = Path(__file__).resolve().parents[3]
        require(
            not any(args.output.is_relative_to(root) for root in (package, args.producer)),
            "artifact root must be outside source checkouts",
        )
        if args.command in {"cell", "smoke"}:
            require(
                args.scratch.is_dir()
                and not any(
                    args.scratch.resolve().is_relative_to(root) for root in (package, args.producer)
                ),
                "private scratch directory required",
            )
        spec = read_spec(args.config)
        scenarios, bindings = scenario_inputs(args.producer, spec, args.config)
        if args.command == "plan":
            create_plan(args, bindings, spec)
        elif args.command == "smoke":
            smoke(args, bindings, spec, scenarios)
        elif args.command == "cell":
            run_cell(args, read_plan(args.output, bindings), spec, scenarios)
        else:
            require(
                re.fullmatch(r"[a-z0-9_-]+\.json", args.receipt) and args.receipt != "plan.json",
                "invalid coverage receipt name",
            )
            coverage(args, read_plan(args.output, bindings), spec)
    except ValueError as exc:
        # Own refusal strings are stable. Parser/third-party errors can contain private paths.
        if (
            len(exc.args) == 1
            and isinstance(exc.args[0], str)
            and re.fullmatch(r"[A-Za-z0-9 _:(-]+", exc.args[0])
        ):
            print(f"census refused: {exc.args[0]}", file=sys.stderr)
        else:
            print("census refused: invalid configuration, row or producer value", file=sys.stderr)
        return 2
    except (
        OSError,
        KeyError,
        TypeError,
        RuntimeError,
        BadZipFile,
        subprocess.CalledProcessError,
        yaml.YAMLError,
    ) as exc:
        print(f"census refused: {type(exc).__name__}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
