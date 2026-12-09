"""Write the nine opt-in 0.2.0 radius and pedestrian-speed campaign manifests."""

from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path

import yaml

RELEASE_CAMPAIGN = (
    Path(__file__).resolve().parents[2]
    / "configs/benchmarks/paper_experiment_matrix_v2_h600_s30_benchmark_data_v0_2_0_main.yaml"
)
SCENARIO = "francis2023_robot_crowding"
PLANNERS = ("goal", "orca", "social_force", "hybrid_rule_v4_fast_progress_static_escape")
RADII_M = (0.30, 0.45, 0.50)
SPEEDS_MPS = (1.00, 1.30, 1.60)


def main() -> None:
    """Materialize inputs for the existing runner without starting episodes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path, help="New directory for the nine manifests")
    parser.add_argument("--smoke", action="store_true", help="Use only development seed 1001")
    args = parser.parse_args()

    campaign = yaml.safe_load(RELEASE_CAMPAIGN.read_text(encoding="utf-8"))
    by_key = {planner["key"]: planner for planner in campaign["planners"]}
    campaign.update(
        scenario_candidates=[SCENARIO],
        seed_policy={
            "mode": "fixed-list",
            "seeds": [1001] if args.smoke else list(range(1002, 1201)),
        },
        planners=[by_key[key] for key in PLANNERS],
        workers=1,
    )
    del campaign["episode_inventory"]

    args.output_dir.mkdir(parents=True, exist_ok=False)
    simulation = campaign["scenario_overrides"]["simulation_config"]
    for radius, speed in product(RADII_M, SPEEDS_MPS):
        campaign["name"] = f"grid_v0_2_0_r{radius:.2f}_v{speed:.2f}"
        campaign["scenario_overrides"]["robot_config"]["radius"] = radius
        simulation["foundation_wall_speed_override_m_s"] = speed
        path = args.output_dir / f"{campaign['name']}.yaml"
        path.write_text(yaml.safe_dump(campaign, sort_keys=False), encoding="utf-8")


if __name__ == "__main__":
    main()
