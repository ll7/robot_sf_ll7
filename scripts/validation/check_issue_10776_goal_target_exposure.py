"""List the cells whose goal geometry is exposed to the issue #10776 completion change.

Under ``goal_zone_entry_v1`` a route now also completes when the robot centre comes
within ``GOAL_ZONE_TARGET_TOLERANCE_M`` of its sampled target point. An episode can only
end differently from before when the robot is within that distance of the target while
still outside the goal rectangle. This script measures, per scenario, the share of the
admissible target area (the goal rectangle minus the footprint-clearance exclusion that
``footprint_clearance_v1`` sampling applies) that lies within that distance of free space
outside the rectangle. A share above zero means some seeds can be affected, so the cell
must be rerun; a share of zero means no seed can be affected.

It reads only scenario matrices and maps; it never reads seed sets.

Usage:
    uv run python scripts/validation/check_issue_10776_goal_target_exposure.py \
        --matrix configs/scenarios/classic_interactions_francis2023_release_v0_2_0.yaml \
        --robot-radius 0.45
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

from shapely.geometry import Polygon, box

from robot_sf.nav.map_config import GOAL_COMPLETION_POLICY_GOAL_ZONE_ENTRY_V1
from robot_sf.nav.navigation import GOAL_ZONE_TARGET_TOLERANCE_M, _goal_zone_polygon
from robot_sf.nav.spawn_clearance import SPAWN_CLEARANCE_MARGIN_M, _blocked_geometry
from robot_sf.training.scenario_loader import build_robot_config_from_scenario, load_scenarios


def goal_zone_exposure(
    map_def: Any,
    goal_zone: Any,
    robot_radius: float,
    tolerance_m: float = GOAL_ZONE_TARGET_TOLERANCE_M,
) -> dict[str, float]:
    """Return the admissible target area of one goal rectangle and its exposed share.

    Returns:
        dict[str, float]: ``short_side_m``, ``long_side_m``, ``target_area_m2`` and
        ``exposed_share`` (0..1) of the admissible target area.
    """
    rect: Polygon = _goal_zone_polygon(goal_zone)
    a, b, c = goal_zone
    sides = sorted((math.dist(a, b), math.dist(b, c)))
    target_region = rect.difference(
        _blocked_geometry(map_def, float(robot_radius) + SPAWN_CLEARANCE_MARGIN_M)
    )
    x_min, x_max, y_min, y_max = map_def.get_map_bounds()
    centre_free = box(x_min, y_min, x_max, y_max).difference(
        _blocked_geometry(map_def, float(robot_radius))
    )
    outside = centre_free.difference(rect)
    exposed = target_region.intersection(outside.buffer(float(tolerance_m)))
    area = float(target_region.area)
    return {
        "short_side_m": round(sides[0], 3),
        "long_side_m": round(sides[1], 3),
        "target_area_m2": round(area, 4),
        "exposed_share": round(float(exposed.area) / area, 4) if area > 0 else 0.0,
    }


def scenario_exposure(
    matrix: Path, robot_radius: float, tolerance_m: float
) -> list[dict[str, Any]]:
    """Return one exposure row per scenario of ``matrix``."""
    rows: list[dict[str, Any]] = []
    for scenario in load_scenarios(matrix):
        config = build_robot_config_from_scenario(scenario, scenario_path=matrix)
        policy = config.sim_config.goal_completion_policy
        shares: list[dict[str, float]] = []
        if policy == GOAL_COMPLETION_POLICY_GOAL_ZONE_ENTRY_V1:
            for map_def in config.map_pool.map_defs.values():
                for route in map_def.robot_routes:
                    shares.append(
                        goal_zone_exposure(map_def, route.goal_zone, robot_radius, tolerance_m)
                    )
        rows.append(
            {
                "scenario": scenario.get("name"),
                "goal_completion_policy": policy,
                "robot_goal_sampling_policy": config.sim_config.robot_goal_sampling_policy,
                "routes": shares,
                "max_exposed_share": max((s["exposed_share"] for s in shares), default=0.0),
            }
        )
    return rows


def main() -> int:
    """Print the exposure table as JSON lines.

    Returns:
        int: Process exit code.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--matrix", type=Path, required=True)
    parser.add_argument("--robot-radius", type=float, required=True)
    parser.add_argument("--tolerance", type=float, default=GOAL_ZONE_TARGET_TOLERANCE_M)
    args = parser.parse_args()
    for row in scenario_exposure(args.matrix, args.robot_radius, args.tolerance):
        print(json.dumps(row, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
