"""Contracts for the opt-in fitted pedestrian forecast."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from robot_sf.planner.obstacle_features import (
    PREDICTIVE_EGO_FEATURE_SCHEMA,
    PREDICTIVE_EGO_MOTION_PRODUCER_RUNTIME,
    predictive_feature_schema_metadata,
)
from robot_sf.planner.predictive_model import load_predictive_checkpoint
from robot_sf.planner.predictive_mppi import PredictiveMPPIAdapter, PredictiveMPPIConfig
from robot_sf.planner.socnav import PredictionPlannerAdapter, SocNavPlannerConfig

pytestmark = pytest.mark.new_feature_no_base(
    reason="The parent has no fitted interaction forecast checkpoint."
)


def _config(tmp_path, weights, **options):
    path = tmp_path / "response.pt"
    torch.save(
        {
            "config": {
                "input_dim": 9,
                "horizon_steps": 8,
                "feature_schema_name": PREDICTIVE_EGO_FEATURE_SCHEMA,
            },
            "feature_schema": predictive_feature_schema_metadata(
                model_family=PREDICTIVE_EGO_FEATURE_SCHEMA,
                ego_motion_channel_producer=PREDICTIVE_EGO_MOTION_PRODUCER_RUNTIME,
            ),
            "interaction_residual_version": 1,
            "state_dict": {"coefficients": weights},
        },
        path,
    )
    return SocNavPlannerConfig(
        predictive_checkpoint_path=str(path),
        predictive_feature_schema_name=PREDICTIVE_EGO_FEATURE_SCHEMA,
        predictive_max_agents=3,
        predictive_horizon_steps=8,
        predictive_rollout_dt=0.1,
        **options,
    )


def _obs(position, velocity, heading=0.0):
    return {
        "robot": {"position": [0.0, 0.0], "heading": [heading], "speed": [0.0, 0.0]},
        "goal": {"current": [2.0, 0.0]},
        "pedestrians": {"positions": position, "velocities": velocity, "count": [len(position)]},
    }


def _predict(adapter, obs):
    state, mask, *_ = adapter._build_model_input(obs)
    return adapter._predict_trajectories(state, mask)


@pytest.mark.parametrize("mppi", [False, True])
def test_velocity_change_follows_the_walker_across_sort_and_turn(tmp_path, mppi):
    weights = torch.zeros(8, 6)
    weights[:, 4:] = 0.1
    config = _config(tmp_path, weights)
    if mppi:
        mppi_adapter = PredictiveMPPIAdapter(PredictiveMPPIConfig(socnav=config, rollout_dt=0.1))

        def predict(obs):
            return mppi_adapter._predict_future(obs)[0]
    else:
        adapter = PredictionPlannerAdapter(config)

        def predict(obs):
            return _predict(adapter, obs)

    first = predict(_obs([[1, 0], [3, 0]], [[0.5, 0], [1, 0]]))
    # No history on the first frame. The first walker covers 0.4 m in 0.8 s.
    np.testing.assert_allclose(first[0, -1], [1.4, 0], atol=1e-6)
    second = predict(_obs([[3.1, 0], [1.1, 0]], [[0, -1], [0, -1]], np.pi / 2))
    # The second row accelerated east by 5 m/s². East is now negative ego y.
    np.testing.assert_allclose(second[:, -1], [[0, -3.9], [0, -2.4], [0, 0]], atol=1e-6)


def test_single_frame_spacing_ignores_padding_and_preserves_a_stop(tmp_path):
    weights = torch.zeros(8, 4)
    weights[:, 3] = 1
    adapter = PredictionPlannerAdapter(_config(tmp_path, weights))
    out = _predict(adapter, _obs([[0, 0], [0.7, 0]], [[1, 0], [0, 0]]))
    np.testing.assert_allclose(out[:, -1, 0], [0.8 - np.exp(-2), 0.7, 0], atol=1e-6)


def test_invalid_coefficients_fail_closed(tmp_path):
    config = _config(tmp_path, torch.full((8, 4), torch.nan))
    with pytest.raises(ValueError, match="coefficients"):
        load_predictive_checkpoint(config.predictive_checkpoint_path)


def test_reset_and_empty_frame_do_not_transfer_velocity(tmp_path):
    weights = torch.zeros(8, 6)
    weights[:, 4:] = 1.0
    adapter = PredictionPlannerAdapter(_config(tmp_path, weights))
    previous = _obs([[1, 0]], [[0.5, 0]])
    current = _obs([[1.1, 0]], [[1, 0]])
    _predict(adapter, previous)
    adapter.reset_prediction_history()
    np.testing.assert_allclose(_predict(adapter, current)[0, -1], [1.9, 0], atol=1e-6)
    _predict(adapter, previous)
    _predict(adapter, _obs([], []))
    np.testing.assert_allclose(_predict(adapter, current)[0, -1], [1.9, 0], atol=1e-6)


def test_wrong_time_grid_is_rejected_by_both_planners(tmp_path):
    config = _config(tmp_path, torch.zeros(8, 4))
    obs = _obs([[0, 0]], [[1, 0]])
    with pytest.raises(ValueError, match="rollout_dt"):
        PredictiveMPPIAdapter(PredictiveMPPIConfig(socnav=config, rollout_dt=0.2))._predict_future(
            obs
        )
    config.predictive_rollout_dt = 0.2
    with pytest.raises(ValueError, match="0.1 s"):
        _predict(PredictionPlannerAdapter(config), obs)


def test_robot_approach_depends_on_linear_speed(tmp_path):
    weights = torch.zeros(8, 4)
    weights[:, 1] = 1
    adapter = PredictionPlannerAdapter(_config(tmp_path, weights))
    obs = _obs([[1, 0.5]], [[0.5, 0]])
    np.testing.assert_allclose(_predict(adapter, obs)[0, -1], [1.4, 0.5], atol=1e-6)
    obs["robot"]["speed"] = [1.5, 0]
    # The closest approach is 0.5 m sideways in one second.
    np.testing.assert_allclose(
        _predict(adapter, obs)[0, -1], [1.4, 0.5 + np.exp(-1 / 0.85)], atol=1e-6
    )


def test_ambiguous_previous_positions_contribute_no_acceleration(tmp_path):
    weights = torch.zeros(8, 6)
    weights[:, 4:] = 1.0
    adapter = PredictionPlannerAdapter(_config(tmp_path, weights))
    _predict(adapter, _obs([[1, 0], [1, 0]], [[0.5, 0], [-1, 0]]))
    current = _obs([[1.1, 0]], [[1, 0]])
    np.testing.assert_allclose(_predict(adapter, current)[0, -1], [1.9, 0], atol=1e-6)


def test_requested_horizon_cannot_exceed_fitted_leads(tmp_path):
    config = _config(tmp_path, torch.zeros(8, 6))
    config.predictive_horizon_steps = 20
    with pytest.raises(ValueError, match="fitted horizon"):
        _predict(PredictionPlannerAdapter(config), _obs([[1, 0]], [[1, 0]]))


def test_mppi_anchor_reuses_the_same_frame_acceleration(tmp_path):
    """MPPI asks for the forecast twice, once for scoring and once for its anchor."""
    weights = torch.zeros(8, 6)
    weights[:, 4:] = 0.1
    config = _config(tmp_path, weights)
    mppi = PredictiveMPPIAdapter(PredictiveMPPIConfig(socnav=config, rollout_dt=0.1))
    mppi._predict_future(_obs([[1, 0]], [[0.5, 0]]))
    current = _obs([[1.1, 0]], [[1, 0]])
    forecast = mppi._predict_future(current)[0]
    np.testing.assert_allclose(forecast[0, -1], [2.4, 0], atol=1e-6)
    np.testing.assert_allclose(_predict(mppi._predictor, current), forecast)
