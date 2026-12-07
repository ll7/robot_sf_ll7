"""Check the real capability suite with the release spawn and footprint gate."""

import math

import pytest

from robot_sf.benchmark.classic_interactions_loader import iter_episode_seeds, load_classic_matrix
from robot_sf.benchmark.map_runner.map_runner_env import build_env_config
from robot_sf.benchmark.spawn_preflight import (
    DEFAULT_CLEARANCE_MARGIN_M,
    DEFAULT_GRID_RESOLUTION_M,
    DEFAULT_RESPAWN_WINDOW_STEPS,
    _check_release_scenario,
)
from robot_sf.gym_env.environment_factory import make_robot_env
from scripts.validation.run_capability_suite import SUITE

SEEDS = (1001, 1002, 1003, 1004, 1005)


@pytest.mark.new_feature_no_base(reason="Base has no capability suite fixture.")
def test_capability_suite_passes_spawn_and_footprint_gate() -> None:
    scenarios = load_classic_matrix(str(SUITE))
    assert {scenario["name"] for scenario in scenarios} == {
        "static_obstacle",
        "standing_person",
        "slow_walker",
        "head_on",
        "crossing",
        "standing_group",
        "narrow_passage",
        "impassable_gap",
        "turn_to_goal",
        "occluded_crossing",
    }
    assert len(scenarios) == 10
    for scenario in scenarios:
        assert tuple(iter_episode_seeds(scenario)) == SEEDS
        blocked_gap = scenario["name"] == "impassable_gap"
        result = _check_release_scenario(
            (
                scenario,
                str(SUITE),
                SEEDS,
                DEFAULT_CLEARANCE_MARGIN_M,
                DEFAULT_RESPAWN_WINDOW_STEPS,
                DEFAULT_GRID_RESOLUTION_M,
                blocked_gap,
            )
        )
        expected = "infeasibility_probe" if blocked_gap else "valid"
        assert [row["seed"] for row in result["rows"]] == list(SEEDS)
        for row in result["rows"]:
            assert row["overall_status"] == expected, row
            assert row["reset_clearance"]["status"] == "pass", row
            assert not row["relocated_pedestrian_rows"], row
            assert not row["step1_collision"], row
            assert row["robot_radius_m"] == 1.0, row
            assert row["pedestrian_radius_m"] == 0.28, row
            if blocked_gap:
                reachability = row["footprint_reachability"]
                assert reachability["status"] == "exempt_expected_outcome", row
                assert reachability["continuous_oracle"]["reason"] == (
                    "ordered_route_segment_disconnected_in_continuous_free_space"
                ), row


@pytest.mark.new_feature_no_base(reason="Base has no capability suite fixture.")
def test_capability_suite_authored_inputs_are_realized() -> None:
    speeds = {
        "standing_person": [0.0],
        "slow_walker": [0.65],
        "head_on": [1.3],
        "crossing": [1.3],
        "standing_group": [0.0, 0.0, 0.0],
        "occluded_crossing": [1.3],
    }
    for scenario in load_classic_matrix(str(SUITE)):
        name = scenario["name"]
        config = build_env_config(scenario, scenario_path=SUITE)
        env = make_robot_env(config=config, seed=SEEDS[0], debug=False)
        try:
            obs, _ = env.reset(seed=SEEDS[0])
            sim = env.simulator
            robot = sim.robots[0]
            assert robot.config.max_linear_speed == 1.67
            if name in speeds:
                assert sim.pysf_sim.peds.max_speeds == pytest.approx(speeds[name])
            if name == "turn_to_goal":
                (x, y), heading = robot.pose
                nav = sim.robot_navs[0]
                for gx, gy in (nav.current_waypoint, nav.waypoints[-1]):
                    assert (gx - x) * math.cos(heading) + (gy - y) * math.sin(heading) < 0
            if name == "occluded_crossing":
                assert len(sim.ped_pos) == 1
                assert obs["pedestrians_count"][0] == 0
        finally:
            env.close()
