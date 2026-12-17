"""List the 0.2.0 scenarios in which the speed-spread arm changes a desired speed.

The spread arm differs from the main arm only in ``pedestrian_speed_arm``. A scenario is
*treated* when, at the same seed, at least one pedestrian's desired speed in the spread
world differs from the main world. In every other scenario the two arms build the same
pedestrians with the same desired speeds, so the spread arm equals the main run there.

The script builds and resets each world of both campaign files (the scenario matrix with
the campaign's defaults, overrides and horizons) at the given development seeds. A scenario
whose treated status differs between seeds makes the script fail, because the secondary
reading needs one fixed list.

Usage::

    uv run python scripts/validation/list_speed_spread_treated_scenarios.py \
        [--seeds 1001 1002 1003] [--json-out <path>]
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
STEM = "configs/benchmarks/paper_experiment_matrix_v2_h600_s30_benchmark_data_v0_2_0"
DEFAULT_SEEDS = (1001, 1002, 1003)


def _campaign_scenarios(suffix: str, seeds: tuple[int, ...]) -> dict[str, dict]:
    """Return the campaign's resolved scenarios by name, restricted to development seeds.

    Returns:
        Scenario rows keyed by name.
    """
    from robot_sf.benchmark.camera_ready._config import (
        _load_campaign_scenarios,
        load_campaign_config,
    )

    cfg = load_campaign_config(ROOT / f"{STEM}{suffix}.yaml")
    cfg = replace(cfg, seed_policy=replace(cfg.seed_policy, mode="fixed-list", seeds=seeds))
    return {row["name"]: row for row in _load_campaign_scenarios(cfg)}


def _desired_speeds(scenario: dict, seed: int) -> tuple[np.ndarray, list[str]]:
    """Build and reset one world and return its per-pedestrian desired speeds and sources.

    Returns:
        Desired speeds in m/s and the speed source of each pedestrian row.
    """
    from robot_sf.benchmark.map_runner.map_runner_env import build_env_config
    from robot_sf.benchmark.map_runner.map_runner_identity import (
        _scenario_with_episode_seed_defaults,
    )
    from robot_sf.gym_env.environment_factory import make_robot_env

    row = _scenario_with_episode_seed_defaults(scenario, seed=seed)
    config = build_env_config(row, scenario_path=ROOT / "scoped_scenarios.json")
    env = make_robot_env(config, seed=seed)
    try:
        env.reset(seed=seed)
        record = env.simulator.pysf_sim.peds.speed_model_record
        return (
            np.asarray(record["per_agent_desired_speeds_m_s"], dtype=float),
            list(record["per_agent_speed_sources"]),
        )
    finally:
        env.close()


def derive(seeds: tuple[int, ...] = DEFAULT_SEEDS) -> dict:
    """Compare main and spread worlds per scenario and seed.

    Returns:
        A JSON-safe payload with the treated and untreated scenario names.

    Raises:
        ValueError: When the two campaigns resolve different scenario names or a
            scenario's treated status depends on the seed.
    """
    main = _campaign_scenarios("_main", seeds)
    spread = _campaign_scenarios("_speed_spread", seeds)
    if main.keys() != spread.keys():
        raise ValueError("main and speed-spread campaigns resolve different scenarios")
    rows = []
    for name in sorted(main):
        changed_per_seed = []
        for seed in seeds:
            main_speeds, _ = _desired_speeds(main[name], seed)
            spread_speeds, sources = _desired_speeds(spread[name], seed)
            if main_speeds.shape != spread_speeds.shape:
                raise ValueError(f"{name}: arms build different pedestrian counts at seed {seed}")
            changed = int(np.count_nonzero(main_speeds != spread_speeds))
            changed_per_seed.append(changed)
            if changed != sources.count("spread_draw"):
                raise ValueError(f"{name}: changed speeds do not match spread draws at {seed}")
        if len({count > 0 for count in changed_per_seed}) != 1:
            raise ValueError(f"{name}: treated status depends on the seed {changed_per_seed}")
        rows.append({"scenario": name, "changed_desired_speeds": changed_per_seed})
    treated = [row["scenario"] for row in rows if row["changed_desired_speeds"][0] > 0]
    return {
        "schema_version": "speed-spread-treated-scenarios.v1",
        "seeds": list(seeds),
        "scenario_count": len(rows),
        "treated": treated,
        "untreated": [row["scenario"] for row in rows if row["scenario"] not in treated],
        "rows": rows,
    }


def main(argv: list[str] | None = None) -> int:
    """Print the treated scenarios and optionally write the full payload.

    Returns:
        Process exit code.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args(argv)
    payload = derive(tuple(args.seeds))
    if args.json_out:
        args.json_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"treated {len(payload['treated'])} of {payload['scenario_count']}")
    for name in payload["treated"]:
        print(name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
