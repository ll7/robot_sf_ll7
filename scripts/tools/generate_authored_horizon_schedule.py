"""Generate an explicit campaign schedule from the resolved authored scenario limits."""

from __future__ import annotations

import argparse
import hashlib
from dataclasses import replace
from pathlib import Path

import yaml

from robot_sf.benchmark.camera_ready._config import _load_campaign_scenarios, load_campaign_config
from robot_sf.benchmark.scenario_time_budget import (
    FREE_TRAVEL_TIME_STATUS,
    free_travel_budget_steps,
    free_travel_time_seconds,
)
from robot_sf.training.scenario_loader import load_scenarios


def authored_schedule_bytes(template: Path, *, repository_root: Path) -> bytes:
    """Return deterministic schedule bytes from the template's authored scenario closure."""
    cfg = load_campaign_config(template, repository_root=repository_root)
    cfg = replace(
        cfg,
        horizon=None,
        scenario_horizons_path=None,
        scenario_horizons_sha256=None,
        planners=tuple(replace(p, horizon_override=None) for p in cfg.planners),
    )
    scenarios = _load_campaign_scenarios(cfg, repository_root=repository_root)
    budgets = {}
    for scenario in sorted(scenarios, key=lambda s: s["name"]):
        budget = scenario.get("simulation_config", {}).get("max_episode_steps")
        if type(budget) is not int or budget <= 0:
            raise ValueError(f"Scenario {scenario['name']} lacks a positive authored step budget")
        budgets[scenario["name"]] = {
            "recommended_horizon_steps": budget,
            "status": "authored",
        }
    return (
        "# Generated from authored limits; do not infer budgets from episode outcomes.\n"
        + yaml.safe_dump({"schema_version": 1, "scenarios": budgets}, sort_keys=False)
    ).encode("utf-8")


def free_travel_schedule_bytes(template: Path, *, repository_root: Path) -> bytes:
    """Return the scenario time limits from map routes and the campaign step duration."""
    cfg = load_campaign_config(template, repository_root=repository_root)
    matrix_path = cfg.scenario_matrix_path
    scenarios = load_scenarios(matrix_path, base_dir=matrix_path.parent)
    budgets = {
        scenario["name"]: {
            "recommended_horizon_steps": free_travel_budget_steps(
                free_travel_time_seconds(scenario, matrix_path=matrix_path), cfg.dt
            ),
            "status": FREE_TRAVEL_TIME_STATUS,
        }
        for scenario in sorted(scenarios, key=lambda scenario: scenario["name"])
    }
    return (
        "# Generated with generate_authored_horizon_schedule.py --free-travel-time.\n"
        "# The longer of three times the free travel time and free travel time plus 45 seconds.\n"
        + yaml.safe_dump({"schema_version": 1, "scenarios": budgets}, sort_keys=False)
    ).encode("utf-8")


def main() -> None:
    """Write or verify a schedule and print its SHA-256 for the campaign declaration."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--template", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--free-travel-time", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    generate = free_travel_schedule_bytes if args.free_travel_time else authored_schedule_bytes
    payload = generate(args.template.resolve(), repository_root=root)
    if args.check:
        if args.output.read_bytes() != payload:
            raise SystemExit("Schedule differs from the generated limits")
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_bytes(payload)
    print(hashlib.sha256(payload).hexdigest())


if __name__ == "__main__":
    main()
