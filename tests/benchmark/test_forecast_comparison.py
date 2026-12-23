"""Two forecasts are only compared when the planner looks ahead equally far with both."""

from __future__ import annotations

import pytest

from robot_sf.benchmark.forecast_comparison import look_ahead, require_comparable_forecasts
from robot_sf.benchmark.map_runner_policies.map_runner_policy_resolution import _parse_algo_config

PLANNERS = ("prediction_planner", "predictive_cem")


def _row(planner, tail, **changes):
    settings = _parse_algo_config(f"configs/algos/{planner}_release_v0_2_0_{tail}.yaml")
    return {"algo": planner, "algorithm_metadata": {"config": {**settings, **changes}}}


@pytest.mark.parametrize("planner", PLANNERS)
def test_matching_profiles_are_accepted(planner):
    learned, reference = _row(planner, "h20"), _row(planner, "h20_pred_cv")
    assert set(look_ahead(planner, learned["algorithm_metadata"]["config"]).values()) == {(20, 0.1)}
    require_comparable_forecasts([learned, learned], [reference])


@pytest.mark.parametrize("planner", PLANNERS)
def test_eight_steps_against_twenty_are_refused(planner):
    with pytest.raises(ValueError, match="look ahead differently"):
        require_comparable_forecasts([_row(planner, "h20")], [_row(planner, "pred_cv")])


@pytest.mark.parametrize("key", ["horizon_steps", "predictive_horizon_steps"])
def test_each_part_of_the_cem_counts(key):
    changed = _row("predictive_cem", "h20_pred_cv", **{key: 8})
    with pytest.raises(ValueError, match="look ahead differently"):
        require_comparable_forecasts([_row("predictive_cem", "h20")], [changed])


def test_another_difference_or_no_difference_is_refused():
    learned = _row("prediction_planner", "h20")
    with pytest.raises(ValueError, match="other settings differ too: predictive_goal_weight"):
        require_comparable_forecasts(
            [learned], [_row("prediction_planner", "h20_pred_cv", predictive_goal_weight=1.0)]
        )
    with pytest.raises(ValueError, match="expected a learned and a constant"):
        require_comparable_forecasts([learned], [learned])
    with pytest.raises(ValueError, match="0 planner settings"):
        require_comparable_forecasts([learned], [])
