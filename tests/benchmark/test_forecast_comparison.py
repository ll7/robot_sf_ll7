"""Two forecasts are only compared when nothing but the forecast differs."""

from __future__ import annotations

import copy

import pytest

from robot_sf.benchmark.forecast_comparison import (
    look_ahead,
    require_comparable_forecasts,
    require_usable_forecast,
)
from robot_sf.benchmark.map_runner_policies.map_runner_policy_resolution import _parse_algo_config

PLANNERS = ("prediction_planner", "predictive_cem")
LOADED = {
    "effective_prediction_mode": "predictive_foresight",
    "requested_model_id": "predictive_v0_2_0_world_v3_h20",
    "fallback_used": False,
    "fallback_reason": None,
    "load_status": "loaded",
    "observed_checkpoint_sha256": "a",
    "requested_checkpoint_sha256": "a",
}
CONSTANT = {"fallback_used": False, "effective_prediction_mode": "constant_velocity"}


def _row(planner, tail="h20", seed=1, runtime=None, limit=1.67, **settings):
    config = _parse_algo_config(f"configs/algos/{planner}_release_v0_2_0_{tail}.yaml")
    config = {**config, "max_linear_speed": 1.67, **settings}
    used = {"pedestrian_predictor": CONSTANT} if "cv" in tail else {"foresight_prediction": LOADED}
    return {
        "algo": planner,
        "scenario_id": "s",
        "seed": seed,
        "scenario_params": {"robot_config": {"max_linear_speed": limit}},
        "algorithm_metadata": {"config": config, "planner_runtime": runtime or used},
    }


@pytest.mark.parametrize("planner", PLANNERS)
def test_matching_trips_are_accepted(planner):
    learned = [_row(planner, seed=n) for n in (1, 2)]
    reference = [_row(planner, "h20_pred_cv", seed=n) for n in (2, 1)]
    assert set(look_ahead(planner, learned[0]["algorithm_metadata"]["config"]).values()) == {
        (20, 0.1)
    }
    assert require_comparable_forecasts(learned, reference) == 2


SHORT = {"predictive_horizon_steps": 8, "horizon_steps": 8}


@pytest.mark.parametrize("planner", PLANNERS)
def test_equally_short_forecasts_are_refused_too(planner):
    with pytest.raises(ValueError, match="8 x 0.1 s ahead"):
        require_comparable_forecasts(
            [_row(planner, **SHORT)], [_row(planner, "h20_pred_cv", **SHORT)]
        )
    with pytest.raises(ValueError, match="8 x 0.1 s ahead"):
        require_comparable_forecasts([_row(planner)], [_row(planner, "pred_cv")])


def test_each_part_of_the_cem_counts():
    for key, part in (("horizon_steps", "rollout"), ("predictive_horizon_steps", "forecast")):
        with pytest.raises(ValueError, match=part):
            require_usable_forecast(_row("predictive_cem", **{key: 8}))


@pytest.mark.parametrize("planner", PLANNERS)
def test_other_speed_limits_are_refused(planner):
    slow = {"max_linear_speed": 0.4}
    with pytest.raises(ValueError, match="speed limit differs"):
        require_comparable_forecasts(
            [_row(planner, **slow)], [_row(planner, "h20_pred_cv", **slow)]
        )
    # Each trip keeps its robot's limit, but the two robots differ.
    pair = [_row(planner)], [_row(planner, "h20_pred_cv", limit=0.4, **slow)]
    with pytest.raises(ValueError, match="other settings differ: max_linear_speed"):
        require_comparable_forecasts(*pair)


@pytest.mark.parametrize(
    "change",
    [
        {"fallback_used": True},
        {"fallback_reason": "load"},
        {"load_status": "failed"},
        {"observed_checkpoint_sha256": "b"},
        {"observed_checkpoint_sha256": None},
    ],
)
def test_a_forecast_that_was_not_asked_for_is_refused(change):
    row = _row("prediction_planner", runtime={"foresight_prediction": {**LOADED, **change}})
    with pytest.raises(ValueError, match="fallback|not loaded"):
        require_usable_forecast(row)
    with pytest.raises(ValueError, match="does not say"):
        require_usable_forecast(_row("prediction_planner", runtime={"other": 1}))


@pytest.mark.parametrize("planner", PLANNERS)
@pytest.mark.parametrize("mode", ["constant_velocity", None])
def test_the_recorded_mode_counts_not_the_load_flags(planner, mode):
    runtime = {"foresight_prediction": {**LOADED, "effective_prediction_mode": mode}}
    with pytest.raises(ValueError, match="predicted with"):
        require_comparable_forecasts(
            [_row(planner, runtime=runtime)], [_row(planner, "h20_pred_cv")]
        )
    learned = {"pedestrian_predictor": {**CONSTANT, "effective_prediction_mode": "x"}}
    with pytest.raises(ValueError, match="predicted with x"):
        require_usable_forecast(_row(planner, "h20_pred_cv", runtime=learned))
    other = {"foresight_prediction": {**LOADED, "requested_model_id": "older_model"}}
    with pytest.raises(ValueError, match="another learned model"):
        require_usable_forecast(_row(planner, runtime=other))


def test_wrong_sides_and_missing_partners_are_refused():
    learned, reference = _row("prediction_planner"), _row("prediction_planner", "h20_pred_cv")
    for sides, message in (
        (([learned], [learned]), "reference side: expected constant"),
        (([reference], [reference]), "learned side: expected learned"),
        (([learned, copy.deepcopy(learned)], [reference]), "a trip twice"),
        (([learned], [{**reference, "seed": 2}]), "without a partner: 2"),
        (([], []), "without a partner"),
        (([learned], [_row("predictive_cem", "h20_pred_cv")]), "different planners"),
        (([_row("prediction_planner", predictive_goal_weight=1.0)], [reference]), "goal_weight"),
    ):
        with pytest.raises(ValueError, match=message):
            require_comparable_forecasts(*sides)
