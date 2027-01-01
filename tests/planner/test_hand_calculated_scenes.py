"""Single-decision scenes in metres, with positive y to the robot's left.

Use the same discs for all planners. Both forecast planners load the public
predictive_proxy_selected_v1 checkpoint for the input schema, even when
constant-velocity prediction keeps the pedestrian stationary.
"""

import os

import numpy as np
import pytest

from robot_sf.benchmark.map_runner.map_runner import _goal_policy
from robot_sf.models.registry import resolve_model_path
from robot_sf.planner import socnav
from robot_sf.planner.hybrid_rule_local_planner import (
    HybridRuleLocalPlannerAdapter,
    build_hybrid_rule_local_planner_config,
)
from robot_sf.planner.predictive_mppi import PredictiveMPPIAdapter, build_predictive_mppi_config
from robot_sf.planner.risk_dwa import RiskDWAPlannerAdapter, build_risk_dwa_config
from tests.planner.hybrid_rule_closed_loop_helpers import load_planner_config


def _scene(*, goal=(6.0, 0.0), people=()):
    """Return a straight-ahead observation at rest with stationary pedestrians."""
    positions = np.asarray(people, dtype=float).reshape(-1, 2)
    return {
        "robot": {"position": np.zeros(2), "heading": [0.0], "speed": [0.0], "radius": [0.35]},
        "goal": {"current": goal, "next": goal},
        "pedestrians": {
            "positions": positions,
            "velocities": np.zeros_like(positions),
            "count": [len(positions)],
            "radius": [0.28],
        },
        "sim": {"timestep": [0.1]},
    }


def test_goal_policy_quarter_turns_and_waiting_disc():
    """A right angle halves the speed limit and saturates yaw in either direction."""
    for side in (-1, 1):
        command = _goal_policy(_scene(goal=(0.0, side * 5.0)), max_speed=1.67)
        assert command == pytest.approx((0.835, side))
    assert _goal_policy(_scene(people=[(1.95, 0.0)])) == _goal_policy(_scene()) == (1.0, 0.0)


def test_social_force_reflects_away_from_a_standing_person():
    """Mirroring a single lateral repulsion reverses yaw and preserves speed."""
    config = socnav.SocNavPlannerConfig(
        social_force_planner_version="resolution_independent_v2",
        social_force_ped_version="surface_v3",
    )
    left = socnav.SocialForcePlannerAdapter(config).plan(_scene(people=[(1.25, 0.78)]))
    right = socnav.SocialForcePlannerAdapter(config).plan(_scene(people=[(1.25, -0.78)]))
    assert left[1] < 0.0
    assert right == pytest.approx((left[0], -left[1]))


@pytest.mark.skipif(socnav.rvo2 is None, reason="requires the native RVO2 solver")
def test_orca_splits_the_closing_speed_at_a_waiting_disc():
    """Before wheel conversion each agent takes half the gap over six seconds."""
    planner = socnav.ORCAPlannerAdapter(socnav.SocNavPlannerConfig(orca_time_horizon=6.0))
    velocity = planner.plan_velocity_world(_scene(people=[(1.95, 0.0)]))
    assert velocity[0] == pytest.approx((1.95 - 0.35 - 0.28) / (2 * 6.0))


def _sampler(*, predict=False):
    """Return a footprint sampler without extra repulsion or clearance."""
    config = socnav.SocNavPlannerConfig(
        socnav_sampling_version="bounded_v2",
        sampling_repulsion_weight=0.0,
        sampling_footprint_margin=0.0,
        sampling_pedestrian_prediction=predict,
        max_linear_speed=1.5,
    )
    return socnav.SamplingPlannerAdapter(config)


def test_sampling_screens_a_disc_on_the_forward_rollout():
    """Two seconds of acceleration and cruise cover more than the 1.32 m gap."""
    assert _sampler().plan(_scene()) == (1.5, 0.0)
    speed, yaw = _sampler().plan(_scene(people=[(1.95, 0.0)]))
    assert speed < 1.5 or abs(yaw) > 0.0


def test_sampling_crossing_depends_on_motion_prediction():
    """At 1.8 s the walker is 0.46 m off the ray near the cruising robot."""
    crossing = _scene(people=[(2.6, -2.8)])
    crossing["robot"]["speed"] = [1.2]
    crossing["pedestrians"]["velocities"][0] = [0.0, 1.3]

    assert _sampler().plan(crossing) == (1.5, 0.0)
    speed, yaw = _sampler(predict=True).plan(crossing)
    assert speed < 1.5 or abs(yaw) > 0.0


def test_cadrl_input_distinguishes_people_but_has_no_wall_channel():
    """A wall across the ray is invisible to the network. A waiting disc is visible."""
    planner = socnav.SACADRLPlannerAdapter()
    wall = _scene()
    grid = np.zeros((3, 60, 60), dtype=np.float32)
    grid[0, :, 42:44] = 1.0  # Near face at x = -6 + 42 * 0.2 = 2.4 m.
    wall.update(
        occupancy_grid=grid,
        occupancy_grid_meta_origin=[-6.0, -6.0],
        occupancy_grid_meta_resolution=[0.2],
        occupancy_grid_meta_size=[12.0, 12.0],
        occupancy_grid_meta_channel_indices=[0, 1, 2],
    )
    # Positive control for the same wall in a planner that reads the grid.
    force = socnav.SocNavPlannerConfig(social_force_planner_version="resolution_independent_v2")
    assert (
        socnav.SocialForcePlannerAdapter(force).plan(wall)[0]
        < (socnav.SocialForcePlannerAdapter(force).plan(_scene())[0])
    )
    clear, _, _ = planner._build_network_input(_scene())
    blocked, _, _ = planner._build_network_input(wall)
    waiting, _, _ = planner._build_network_input(_scene(people=[(1.95, 0.0)]))
    np.testing.assert_array_equal(blocked, clear)
    assert clear[0, 0] == 0 and waiting[0, 0] == 1
    assert waiting[0, 5] == pytest.approx(1.95)


@pytest.mark.parametrize("side", [-1, 1])
def test_risk_dwa_turns_inside_the_reachable_window(side):
    """From rest a 0.1 s step allows at most 0.1 m/s and 0.32 rad/s."""
    planner = RiskDWAPlannerAdapter(
        build_risk_dwa_config(
            {
                "dynamic_window_version": "drive_limited_v2",
                "dynamic_window_dt": 0.1,
                "max_linear_accel": 1.0,
                "max_angular_accel": 3.2,
            }
        )
    )
    speed, yaw = planner.plan(_scene(goal=(0.0, side * 5.0)))
    assert 0.0 <= speed <= 0.1
    assert 0.0 < side * yaw <= 3.2 * 0.1


@pytest.mark.parametrize("algorithm", ["prediction_planner", "predictive_mppi"])
def test_forecast_speed_cap_includes_a_person_behind(algorithm):
    """A stationary rear track is within the near band even on a clear forward ray."""
    model_id = "predictive_proxy_selected_v1"
    if os.environ.get("ROBOT_SF_DISABLE_MODEL_DOWNLOADS") == "1":
        try:
            resolve_model_path(model_id, allow_download=False)
        except FileNotFoundError as exc:
            pytest.skip(str(exc))

    options = {
        "predictive_model_id": model_id,
        "forecast_variant": "cv",
        "predictive_rollout_dt": 0.1,
        "predictive_near_field_speed_cap": 0.65,
        "max_linear_speed": 1.5,
    }

    def command(obs):
        if algorithm == "prediction_planner":
            return socnav.PredictionPlannerAdapter(socnav.SocNavPlannerConfig(**options)).plan(obs)
        config = build_predictive_mppi_config({**options, "sample_count": 8, "iterations": 1})
        return PredictiveMPPIAdapter(config).plan(obs)

    assert command(_scene())[0] > 0.65 * 1.5
    assert 0.0 < command(_scene(people=[(-1.15, 0.0)]))[0] <= 0.65 * 1.5


@pytest.mark.parametrize("corridor", [False, True], ids=["standard", "corridor"])
def test_hybrid_rear_clearance_band_and_turn_direction(corridor):
    """Both profiles limit speed at a 0.52 m rear gap and turn toward a side goal."""
    variant = "_continuous" if corridor else ""
    path = (
        "configs/policy_search/candidates/hybrid_rule_v4_fast_progress_static_escape"
        f"{variant}_s30_h600_release.yaml"
    )
    config = build_hybrid_rule_local_planner_config(load_planner_config(path, "open"))
    assert config.corridor_subgoal_enabled is corridor
    assert HybridRuleLocalPlannerAdapter(config).plan(_scene())[0] > 0.6
    rear = _scene(people=[(-1.15, 0.0)])
    assert 0.0 < HybridRuleLocalPlannerAdapter(config).plan(rear)[0] <= 0.6
    left = _scene(goal=(0.0, 5.0))
    assert HybridRuleLocalPlannerAdapter(config).plan(left)[1] > 0.0
