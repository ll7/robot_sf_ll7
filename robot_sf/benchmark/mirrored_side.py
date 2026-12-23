"""Paired left and right checks on scripted maps."""

from __future__ import annotations

import math
from copy import copy
from dataclasses import asdict
from typing import TYPE_CHECKING, Any

import numpy as np

from robot_sf.benchmark.analysis_trace import telemetry_from_scenario
from robot_sf.benchmark.release_map_mirror import reflect_map_definition

if TYPE_CHECKING:
    from robot_sf.nav.map_config import MapDefinition

MIRROR = {"condition": "mirrored_side_test", "orientation": "mirrored"}


def _points(a: Any, b: Any, height: float, field: str, tolerance: float = 1e-9) -> None:
    if a is None and b is None:
        return
    left, right = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    expected = left * [1, -1] + [0, height]
    if left.shape != right.shape or not np.allclose(expected, right, rtol=0, atol=tolerance):
        raise ValueError(f"Unreflected {field}")


def _check_actor(a: dict, b: dict, height: float) -> None:
    if a.get("role") == "accompany" and a.get("role_offset") is None:
        raise ValueError("Mirrored accompany requires an explicit role_offset")
    for key in ("start", "goal", "trajectory", "hold_ref_point", "centroid", "o_space_polygon"):
        _points(a.pop(key, None), b.pop(key, None), height, key)
    _points(a.pop("role_offset", None), b.pop("role_offset", None), 0, "role offset")
    first, second = (actor["metadata"].pop("approach_event", {}) for actor in (a, b))
    _points(first.pop("exit", None), second.pop("exit", None), height, "exit")
    if first.get("clear_y") is not None:
        if not math.isclose(first.pop("clear_y") + second.pop("clear_y", math.nan), height):
            raise ValueError("Unreflected release threshold")
        if first.pop("clear_above", False) == second.pop("clear_above", False):
            raise ValueError("Unreflected release direction")
    if first != second or a != b:
        raise ValueError("Changed trigger, group or pedestrian settings")


def check_world(original: MapDefinition, mirror: MapDefinition) -> None:
    """Reject incomplete reflections before starting a trip."""
    h = original.height
    if (original.width, h) != (mirror.width, mirror.height):
        raise ValueError("Changed map size")
    for field in ("robot_spawn_zones", "robot_goal_zones"):
        _points(getattr(original, field), getattr(mirror, field), h, field)
    for route, other in zip(original.robot_routes, mirror.robot_routes, strict=True):
        for key in ("waypoints", "spawn_zone", "goal_zone"):
            _points(getattr(route, key), getattr(other, key), h, key)
    for field in ("single_pedestrians", "social_groups"):
        for a, b in zip(getattr(original, field), getattr(mirror, field), strict=True):
            _check_actor(asdict(a), asdict(b), h)

    def lines(world: MapDefinition, flip: bool) -> list[list[tuple[float, float]]]:
        def point(x: float, y: float) -> tuple[float, float]:
            return round(x, 9), round(h - y if flip else y, 9)

        return sorted(
            sorted((point(x, y), point(u, v)))
            for x, u, y, v in [*world.bounds, *world.obstacles_pysf]
        )

    if lines(original, True) != lines(mirror, False):
        raise ValueError("Unreflected walls")


def apply_side_test(config: Any, scenario: dict) -> None:
    """Reflect the resolved script once, before sampling the robot pose from its route."""
    if "side_test" not in scenario:
        return
    if telemetry_from_scenario(scenario).analysis_trace != "gzip":
        raise ValueError("The side test requires a recorded path")
    if scenario["side_test"] != MIRROR:
        raise ValueError("Invalid side test")
    maps = config.map_pool.map_defs
    (key,) = maps
    world = maps[key]
    if len(world.robot_routes) != 1 or world.ped_routes or world.ped_crowded_zones:
        raise ValueError("The side test requires one robot route and scripted pedestrians")
    if getattr(world, "_mirror_route_source", None) is not None:
        return
    mirror = reflect_map_definition(world, "y")
    check_world(world, mirror)
    mirror._mirror_route_source = copy(world)
    maps[key] = mirror


def check_frame(original: dict, mirror: dict, height: float) -> None:
    """Check a paired reset or a step taken with reflected controls."""
    if original.get("pedestrian_groups") != mirror.get("pedestrian_groups"):
        raise ValueError("Changed pedestrian groups")
    for a, b in zip(
        [original["robot"], *original["pedestrians"]],
        [mirror["robot"], *mirror["pedestrians"]],
        strict=True,
    ):
        if a.get("id") != b.get("id") or a["radius_m"] != b["radius_m"]:
            raise ValueError("Changed actor")
        _points(a["position"], b["position"], height, "position", 1e-6)
        _points(a["velocity"], b["velocity"], 0, "velocity", 1e-6)
        if any(p.get("heading") is None or not math.isfinite(p["heading"]) for p in (a, b)):
            raise ValueError("Missing heading")
        if abs(math.remainder(a["heading"] + b["heading"], math.tau)) > 1e-6:
            raise ValueError("Unreflected heading")


def _command(frame: dict) -> tuple[float, float]:
    try:
        applied = frame["controls"]["applied"]
        speed, turn = applied["linear_m_s"], applied["turn_rate_rad_s"]
        if math.isfinite(speed) and math.isfinite(turn):
            return speed, turn
    except (KeyError, TypeError):
        pass
    raise ValueError("Missing or invalid applied robot command")


def check_paths(original: list[dict], mirror: list[dict], height: float) -> None:
    """Check pedestrians through the first step with different applied commands."""
    check_frame(original[0], mirror[0], height)
    for step, (a, b) in enumerate(zip(original[1:], mirror[1:], strict=True), 1):
        for p, q in zip(a["pedestrians"], b["pedestrians"], strict=True):
            if p["id"] != q["id"]:
                raise ValueError(f"Changed pedestrian at step {step}")
            _points(
                p["position"], q["position"], height, f"pedestrian position at step {step}", 1e-6
            )
        # Simulator.step_once advances pedestrians before applying this step's robot action.
        speed, turn = _command(a)
        other_speed, other_turn = _command(b)
        if abs(speed - other_speed) > 1e-9 or abs(turn + other_turn) > 1e-9:
            break


def _wall_delta(segments, start, end):
    lines = np.asarray(segments, dtype=float)
    origin = lines[:, [0, 2]]
    edge = lines[:, [1, 3]] - origin
    length_sq = (edge * edge).sum(axis=1)
    if np.any(length_sq == 0):
        raise ValueError("Zero length wall")

    def delta(t: float) -> np.ndarray:
        robot = start + t * (end - start)
        u = np.clip(((robot - origin) * edge).sum(axis=1) / length_sq, 0, 1)
        offsets = origin + u[:, None] * edge - robot
        return offsets[(offsets * offsets).sum(axis=1).argmin()]

    return delta


def _touch(event, a, b, world):
    start, end = (np.asarray(f["robot"]["position"]) for f in (a, b))
    radius = a["robot"]["radius_m"]
    partner = event["collision_partner_type"]
    if partner == "pedestrian":
        actor = f"simulator-slot-{event['collision_partner_id']}"
        p, q = (next(p for p in f["pedestrians"] if p["id"] == actor) for f in (a, b))
        radius += p["radius_m"]
        before = np.asarray(p["position"]) - start
        after = np.asarray(q["position"]) - end

        def delta(t: float) -> np.ndarray:
            return before + t * (after - before)

    elif partner in ("static_geometry", "boundary"):
        segments = world.bounds if partner == "boundary" else world.obstacles_pysf
        delta = _wall_delta(segments, start, end)
    else:
        raise ValueError("Unsupported side test contact")
    if np.linalg.norm(delta(0)) < radius - 1e-7 or np.linalg.norm(delta(1)) > radius + 1e-7:
        raise ValueError("Recorded step does not bracket first contact")
    lo, hi = 0.0, 1.0
    for _ in range(32):
        mid = (lo + hi) / 2
        if np.linalg.norm(delta(mid)) > radius:
            lo = mid
        else:
            hi = mid
    dx, dy = delta(hi)
    yaw = a["robot"]["heading"]
    yaw += hi * math.remainder(b["robot"]["heading"] - yaw, math.tau)
    angle = math.degrees(math.remainder(math.atan2(dy, dx) - yaw, math.tau))
    side = "front" if abs(angle) <= 45 else "rear"
    if 45 < abs(angle) <= 135:
        side = "left" if angle > 0 else "right"
    return {"partner": partner, "side": side, "bearing_deg": angle, "step_fraction": hi}


def side_row(row: dict, trace: dict, world: MapDefinition) -> dict:
    """Return first touch per partner type, retaining both for a simultaneous collision step."""
    events = row["event_ledger"]["collision_events"]
    contacts = {}
    for event in events:
        partner = event["collision_partner_type"]
        if partner in contacts:
            continue
        step = round(event["collision_time"] / trace["dt"])
        a, b = trace["steps"][step - 1 : step + 1]
        contacts[partner] = {"step": step, **_touch(event, a, b, world)}
    ordered = sorted(contacts.values(), key=lambda c: (c["step"], c["step_fraction"]))
    return {
        "condition": MIRROR["condition"],
        "original_scene": row["scenario_id"],
        "planner": row["algo"],
        "start": row["seed"],
        "orientation": "mirrored" if "side_test" in row["scenario_params"] else "original",
        "first_contact_side": ordered[0]["side"] if ordered else None,
        "contacts": ordered,
    }
