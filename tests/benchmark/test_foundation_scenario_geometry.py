"""Geometry regressions through the 0.2.0 benchmark scenario loader."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from shapely.geometry import LineString, Point
from shapely.ops import unary_union

from robot_sf.benchmark.camera_ready._config import (
    _load_campaign_scenarios_with_sources,
    load_campaign_config,
)
from robot_sf.benchmark.camera_ready._config_types import SeedPolicy
from robot_sf.benchmark.map_runner.map_runner_env import build_env_config
from robot_sf.benchmark.map_runner.map_runner_identity import _scenario_with_episode_seed_defaults
from robot_sf.gym_env.environment_factory import make_robot_env
from robot_sf.nav.navigation import _goal_zone_polygon

ROOT = Path(__file__).resolve().parents[2]
CAMPAIGN = ROOT / (
    "configs/benchmarks/paper_experiment_matrix_v2_h600_s30_benchmark_data_v0_2_0_main.yaml"
)


@pytest.fixture(scope="module")
def scenarios():
    """Resolve the same map and footprint inputs that the benchmark dispatches."""
    campaign = load_campaign_config(CAMPAIGN, repository_root=ROOT)
    dev = replace(campaign, seed_policy=SeedPolicy(mode="fixed-list", seeds=(1001, 1002)))
    rows, _ = _load_campaign_scenarios_with_sources(dev, repository_root=ROOT)
    return {
        row["name"]: {**row, "map_file": str((ROOT / row["map_file"]).resolve())} for row in rows
    }


@pytest.mark.parametrize(("density", "seed"), [("low", 1001), ("high", 1002)])
def test_doorway_offset_spawns_keep_the_first_leg_clear(scenarios, density, seed):
    """A pedestrian starting either side of the door can walk to its first waypoint."""
    scenario = _scenario_with_episode_seed_defaults(
        scenarios[f"classic_doorway_{density}"], seed=seed
    )
    config = build_env_config(scenario, scenario_path=CAMPAIGN)
    env = make_robot_env(config=config, seed=seed, debug=False)
    try:
        env.reset(seed=seed)
        sim = env.simulator
        wall = unary_union([poly for obs in sim.map_def.obstacles for poly in obs.iter_polygons()])
        peds = sim.pysf_sim.peds.state
        assert len(peds) > 0
        for x, y, _, _, goal_x, goal_y, *_ in peds:
            clearance = wall.distance(LineString(((x, y), (goal_x, goal_y))))
            assert clearance > config.sim_config.ped_radius
    finally:
        env.close()


@pytest.mark.parametrize("density", ["low", "medium"])
def test_t_intersection_routes_and_goal_zone_fit_release_footprints(scenarios, density):
    """The simulator uses the drawn routes and the whole goal zone fits a 0.45 m robot."""
    config = build_env_config(
        scenarios[f"classic_t_intersection_{density}"], scenario_path=CAMPAIGN
    )
    (map_def,) = config.map_pool.map_defs.values()
    # The source drawing translated both routes by (0.36645698, -0.15705299) metres.
    np.testing.assert_allclose(
        map_def.robot_routes[0].waypoints,
        [(22.65827898, 30.91129101), (22.76907198, 20.57005201), (37.25642198, 18.62725301)],
        atol=1e-8,
        rtol=0.0,
    )
    np.testing.assert_allclose(
        map_def.ped_routes[0].waypoints,
        [(15.43384098, 19.36016601), (33.85360898, 19.34172101)],
        atol=1e-8,
        rtol=0.0,
    )
    walls = unary_union([poly for obs in map_def.obstacles for poly in obs.iter_polygons()])
    goal = _goal_zone_polygon(map_def.robot_goal_zones[0])
    assert goal.area == pytest.approx(16.0)
    assert walls.distance(goal) >= 0.55
    assert goal.covers(Point(map_def.robot_routes[0].waypoints[-1]))
    assert walls.distance(_goal_zone_polygon(map_def.ped_goal_zones[0])) > 0.28
