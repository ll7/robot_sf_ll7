"""Compute the 0.2.0 scenario time limit before any episode is run."""

from __future__ import annotations

from math import ceil, dist, isfinite
from typing import TYPE_CHECKING

from robot_sf.training.scenario_loader import build_robot_config_from_scenario

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path
    from typing import Any

    from robot_sf.common.types import Rect, Vec2D
    from robot_sf.nav.global_route import GlobalRoute

FREE_TRAVEL_TIME_STATUS = "free_travel_time"
REFERENCE_SPEED_M_S = 1.67


def _zone_center(zone: Rect) -> Vec2D:
    """Return the midpoint of the opposite corners of the zone."""
    (ax, ay), _, (cx, cy) = zone
    return ((ax + cx) / 2.0, (ay + cy) / 2.0)


def _route_length(route: GlobalRoute) -> float:
    """Return the map polyline length from spawn center to goal center."""
    return (
        dist(_zone_center(route.spawn_zone), route.waypoints[0])
        + route.total_length
        + dist(route.waypoints[-1], _zone_center(route.goal_zone))
    )


def free_travel_time_seconds(scenario: Mapping[str, Any], *, matrix_path: Path) -> float:
    """Divide the longest authored robot route by the scenario's reference speed.

    Use the Foundation speed cap or a lower authored scenario cap. The reference
    is shared across planner and plant arms so the budget is a scenario property.

    Returns:
        Free driving time in seconds.
    """
    config = build_robot_config_from_scenario(scenario, scenario_path=matrix_path)
    (map_def,) = config.map_pool.map_defs.values()
    route_m = max(_route_length(route) for route in map_def.robot_routes)
    cap = float((scenario.get("robot_config") or {}).get("max_linear_speed", REFERENCE_SPEED_M_S))
    if not isfinite(cap) or cap <= 0:
        raise ValueError(f"Invalid robot speed cap for {scenario['name']}: {cap}")
    return route_m / min(REFERENCE_SPEED_M_S, cap)


def free_travel_budget_steps(free_seconds: float, dt: float | None) -> int:
    """Return the first whole simulator step at or after the episode time limit."""
    if dt is None or not isfinite(dt) or dt <= 0:
        raise ValueError(f"Invalid simulator step duration: {dt}")
    return ceil(max(3.0 * free_seconds, free_seconds + 45.0) / dt)
