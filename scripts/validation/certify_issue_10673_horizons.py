"""Re-certify scenario horizons against the free driving time (issue #10673, F-21 #10644).

Rule: horizon >= 1.5 x free driving time, where the free driving time is the longest robot
route of the cell (spawn-zone centre, route waypoints, goal-zone centre) divided by the
robot speed cap: 1.67 m/s (F-09, #10637), or the cell's own lower ``max_linear_speed``.
A cell that falls short gets the smallest multiple of 50 steps that meets the rule.

Usage::

    uv run python scripts/validation/certify_issue_10673_horizons.py \
        --matrix configs/scenarios/classic_interactions_francis2023_release_v0_2_0.yaml \
        [--schedule-out configs/benchmarks/horizon_schedules/release_v0_2_0_authored_v1.yaml]

    uv run python scripts/validation/certify_issue_10673_horizons.py \
        --campaign configs/benchmarks/paper_experiment_matrix_v2_h600_s30_benchmark_data_v0_2_0.yaml

The ``--campaign`` form recomputes the resolved-matrix hashes (the release acceptance
normalisation over ``_load_campaign_scenarios``) and compares them with
``expected_scenario_matrix_hash`` and ``scenario_matrix_resolved_sha256`` in the campaign file.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
from pathlib import Path

ROBOT_SPEED_CAP_M_S = 1.67
HORIZON_FACTOR = 1.5
STEP_ROUNDING = 50


def _centre(zone) -> tuple[float, float]:
    """Centre of a three-corner rectangle zone (A, B, C; D = A + C - B).

    Returns:
        Zone centre.
    """
    (ax, ay), _, (cx, cy) = zone
    return ((ax + cx) / 2.0, (ay + cy) / 2.0)


def route_length(route) -> float:
    """Length of spawn centre -> waypoints -> goal centre.

    Returns:
        Polyline length in metres.
    """
    points = [_centre(route.spawn_zone), *[tuple(p) for p in route.waypoints]]
    points.append(_centre(route.goal_zone))
    return sum(math.dist(a, b) for a, b in itertools.pairwise(points))


def certify(matrix: Path) -> list[dict]:
    """Compute the horizon ratio for every cell.

    Returns:
        One row per cell.
    """
    from robot_sf.training.scenario_loader import build_robot_config_from_scenario, load_scenarios

    rows = []
    for scenario in load_scenarios(matrix):
        config = build_robot_config_from_scenario(scenario, scenario_path=matrix)
        (map_def,) = config.map_pool.map_defs.values()
        length = max(route_length(route) for route in map_def.robot_routes)
        cap = (scenario.get("robot_config") or {}).get("max_linear_speed")
        speed = min(ROBOT_SPEED_CAP_M_S, float(cap)) if cap is not None else ROBOT_SPEED_CAP_M_S
        steps = int(scenario["simulation_config"]["max_episode_steps"])
        dt = float(config.sim_config.time_per_step_in_secs)
        free_s = length / speed
        ratio = steps * dt / free_s
        needed = math.ceil(HORIZON_FACTOR * free_s / dt / STEP_ROUNDING) * STEP_ROUNDING
        rows.append(
            {
                "cell": scenario["name"],
                "route_m": round(length, 2),
                "speed_m_s": speed,
                "free_time_s": round(free_s, 2),
                "horizon_steps": steps,
                "ratio": round(ratio, 3),
                "pass": ratio >= HORIZON_FACTOR,
                "raised_to": None if ratio >= HORIZON_FACTOR else max(needed, steps),
            }
        )
    return rows


def resolved_matrix_hashes(campaign: Path) -> dict[str, str]:
    """Hash the campaign's resolved scenarios with the release acceptance normalisation.

    Returns:
        ``expected_scenario_matrix_hash`` (the 12-hex identity that the release acceptance
        check compares) and ``scenario_matrix_resolved_sha256`` (full SHA-256 of the same
        normalised payload, for the register).
    """
    import hashlib

    from robot_sf.benchmark.camera_ready._config import _load_campaign_scenarios
    from robot_sf.benchmark.camera_ready._preflight import (
        _scenario_hash_payload,
        _scenario_matrix_hash,
    )
    from robot_sf.benchmark.camera_ready._util import _stable_json_bytes
    from robot_sf.benchmark.camera_ready_campaign import load_campaign_config

    scenarios = _load_campaign_scenarios(load_campaign_config(campaign))
    payload = _stable_json_bytes(_scenario_hash_payload(scenarios))
    return {
        "expected_scenario_matrix_hash": _scenario_matrix_hash(scenarios),
        "scenario_matrix_resolved_sha256": hashlib.sha256(payload).hexdigest(),
    }


def _campaign_main(campaign: Path) -> int:
    """Compare the recorded resolved-matrix hashes with a fresh resolution.

    Returns:
        0 when both recorded values match, 1 otherwise.
    """
    import yaml

    recorded = yaml.safe_load(campaign.read_text()) or {}
    actual = resolved_matrix_hashes(campaign)
    print(json.dumps({"recorded": {k: recorded.get(k) for k in actual}, "resolved": actual}))
    return 0 if all(recorded.get(k) == v for k, v in actual.items()) else 1


def main(argv: list[str] | None = None) -> int:
    """Print the certification rows; optionally write the horizon schedule.

    Returns:
        0 when every cell passes as authored, 1 when a cell needs a raise.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--matrix", type=Path)
    parser.add_argument("--schedule-out", type=Path)
    parser.add_argument("--campaign", type=Path)
    args = parser.parse_args(argv)
    if args.campaign:
        return _campaign_main(args.campaign.resolve())
    if args.matrix is None:
        parser.error("--matrix or --campaign is required")
    rows = certify(args.matrix.resolve())
    for row in rows:
        print(json.dumps(row))
    if args.schedule_out:
        lines = [
            "# Generated by scripts/validation/certify_issue_10673_horizons.py from the authored",
            "# max_episode_steps of the 0.2.0 matrix; each is >= 1.5 x the free driving time at",
            "# 1.67 m/s. Do not infer budgets from episode outcomes.",
            "schema_version: 1",
            "scenarios:",
        ]
        for row in sorted(rows, key=lambda r: r["cell"]):
            lines += [
                f"  {row['cell']}:",
                f"    recommended_horizon_steps: {row['raised_to'] or row['horizon_steps']}",
                "    status: authored",
            ]
        args.schedule_out.write_text("\n".join(lines) + "\n")
    return 0 if all(row["pass"] for row in rows) else 1


if __name__ == "__main__":
    sys.exit(main())
