"""Constant-velocity pedestrian predictor for the prediction planner and predictive MPPI.

``predictive_pedestrian_predictor: constant_velocity`` replaces the learned checkpoint with the
planner's own constant-velocity rollout. The learned checkpoint is then never loaded, and the
foresight provenance records a configured predictor, not a degraded fallback.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from robot_sf.benchmark.algorithm_metadata import (
    PREDICTIVE_FORESIGHT_MODEL_FALLBACK_STATUS,
    enrich_algorithm_metadata,
)
from robot_sf.benchmark.camera_ready.campaign import _runtime_checkpoint_record
from robot_sf.benchmark.map_runner.map_runner import _build_socnav_config as runner_socnav_config
from robot_sf.benchmark.map_runner_policies.map_runner_policy_resolution import (
    _build_socnav_config as policy_socnav_config,
)
from robot_sf.planner.predictive_mppi import PredictiveMPPIAdapter, build_predictive_mppi_config
from robot_sf.planner.socnav import PredictionPlannerAdapter, SocNavPlannerConfig

pytestmark = pytest.mark.new_feature_no_base(
    reason="The parent has no configurable constant-velocity pedestrian predictor."
)

CV = "constant_velocity"
LEARNED = "learned_checkpoint"
# A model id that cannot resolve: any load attempt would fail loudly.
UNRESOLVABLE_MODEL_ID = "predictive_model_that_must_not_be_loaded"


def _observation(heading: float = 0.0) -> dict[str, Any]:
    """Two pedestrians in world coordinates with ego-frame velocities."""
    return {
        "robot": {
            "position": np.array([1.0, 2.0], dtype=np.float32),
            "heading": np.array([heading], dtype=np.float32),
            "speed": np.array([0.0, 0.0], dtype=np.float32),
            "radius": np.array([0.35], dtype=np.float32),
        },
        "goal": {
            "current": np.array([8.0, 2.0], dtype=np.float32),
            "next": np.array([8.0, 2.0], dtype=np.float32),
        },
        "pedestrians": {
            "positions": np.array([[3.0, 2.0], [1.0, 4.0]], dtype=np.float32),
            "velocities": np.array([[-1.0, 0.0], [0.5, -0.5]], dtype=np.float32),
            "count": np.array([2.0], dtype=np.float32),
            "radius": np.array([0.28], dtype=np.float32),
        },
        "map": {},
        "sim": {"time_s": np.array([0.0], dtype=np.float32)},
    }


def _forbid_model_load(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("the constant-velocity predictor must not load a checkpoint")

    monkeypatch.setattr(PredictionPlannerAdapter, "_build_model", refuse)
    monkeypatch.setattr(PredictionPlannerAdapter, "_compute_checkpoint_sha256", refuse)


def _cv_config(**overrides: Any) -> SocNavPlannerConfig:
    return SocNavPlannerConfig(
        predictive_model_id=UNRESOLVABLE_MODEL_ID,
        predictive_pedestrian_predictor=CV,
        predictive_horizon_steps=8,
        predictive_rollout_dt=0.1,
        **overrides,
    )


# ---------------------------------------------------------------- selector and identity


def test_default_selector_is_the_learned_checkpoint_and_keeps_config_identity() -> None:
    """Omitting the selector keeps the historical serialized config (no new hash key)."""
    default = SocNavPlannerConfig()
    explicit = SocNavPlannerConfig(predictive_pedestrian_predictor=LEARNED)
    assert default.predictive_pedestrian_predictor == LEARNED
    assert "predictive_pedestrian_predictor" not in default.to_dict()
    assert "predictive_pedestrian_predictor" not in explicit.to_dict()
    assert default == explicit


def test_constant_velocity_selector_enters_config_identity() -> None:
    """A constant-velocity config serializes and compares differently from the default."""
    cv = SocNavPlannerConfig(predictive_pedestrian_predictor=CV)
    assert cv.to_dict()["predictive_pedestrian_predictor"] == CV
    assert cv != SocNavPlannerConfig()


def test_unknown_predictor_is_refused() -> None:
    with pytest.raises(ValueError, match="predictive_pedestrian_predictor"):
        SocNavPlannerConfig(predictive_pedestrian_predictor="cv")


@pytest.mark.parametrize("builder", [runner_socnav_config, policy_socnav_config])
def test_runner_config_builders_pass_the_selector(builder) -> None:
    """The map-runner builders keep the selector; they drop unknown keys silently."""
    config = builder({"predictive_pedestrian_predictor": CV})
    assert config.predictive_pedestrian_predictor == CV


def test_constant_velocity_refuses_a_forecast_variant() -> None:
    """Two prediction sources at once would leave the effective one ambiguous."""
    with pytest.raises(ValueError, match="forecast_variant"):
        PredictionPlannerAdapter(_cv_config(forecast_variant="cv"))


# ---------------------------------------------------------------- prediction planner


def test_prediction_planner_rolls_out_constant_velocity_without_a_checkpoint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each step k predicts position + (k+1) * dt * velocity in the robot frame."""
    _forbid_model_load(monkeypatch)
    adapter = PredictionPlannerAdapter(_cv_config(), allow_fallback=False)
    heading = 0.7
    state, mask, _pos, _heading = adapter._build_model_input(_observation(heading))
    future = adapter._predict_trajectories(state, mask)

    assert state.shape[1] == 4
    assert future.shape == (16, 8, 2)
    taus = 0.1 * np.arange(1, 9, dtype=np.float32)
    expected = state[:2, None, :2] + taus[None, :, None] * state[:2, None, 2:4]
    np.testing.assert_allclose(future[:2], expected, atol=1e-6)
    assert np.all(future[2:] == 0.0)


def test_constant_velocity_matches_the_world_frame_rollout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The robot-frame rollout equals the world-frame constant-velocity path, rotated."""
    _forbid_model_load(monkeypatch)
    heading = -1.1
    obs = _observation(heading)
    adapter = PredictionPlannerAdapter(_cv_config(), allow_fallback=False)
    state, mask, robot_pos, robot_heading = adapter._build_model_input(obs)
    future = adapter._predict_trajectories(state, mask)[:2]

    cos_h, sin_h = np.cos(robot_heading), np.sin(robot_heading)
    rotate_to_world = np.array([[cos_h, -sin_h], [sin_h, cos_h]])
    velocities_world = obs["pedestrians"]["velocities"] @ rotate_to_world.T
    final_world = obs["pedestrians"]["positions"] + 0.8 * velocities_world
    final_from_planner = robot_pos + future[:, -1, :] @ rotate_to_world.T
    np.testing.assert_allclose(final_from_planner, final_world, atol=1e-5)


def test_configured_constant_velocity_is_recorded_as_configured_not_degraded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _forbid_model_load(monkeypatch)
    adapter = PredictionPlannerAdapter(_cv_config(), allow_fallback=False)
    state, mask, _pos, _heading = adapter._build_model_input(_observation())
    adapter._predict_trajectories(state, mask)

    provenance = adapter.foresight_diagnostics()["foresight_prediction"]
    assert provenance["pedestrian_predictor"] == CV
    assert provenance["load_status"] == "not_required"
    assert provenance["effective_prediction_mode"] == CV
    assert provenance["fallback_used"] is False
    assert provenance["fallback_reason"] is None
    assert provenance["requested_model_id"] is None
    assert provenance["requested_checkpoint_sha256"] is None
    assert adapter.foresight_degraded() is False

    metadata = enrich_algorithm_metadata(
        algo="prediction_planner", metadata=adapter.foresight_diagnostics()
    )
    assert metadata["foresight_prediction"]["evidence_eligible"] is True
    assert metadata.get("status") != PREDICTIVE_FORESIGHT_MODEL_FALLBACK_STATUS


def test_learned_fallback_stays_evidence_ineligible() -> None:
    """The configured case must not whitelist a constant-velocity fallback."""
    fallback = {
        "foresight_prediction": {
            "pedestrian_predictor": LEARNED,
            "load_status": "failed",
            "effective_prediction_mode": CV,
            "fallback_used": True,
        }
    }
    metadata = enrich_algorithm_metadata(algo="prediction_planner", metadata=fallback)
    assert metadata["foresight_prediction"]["evidence_eligible"] is False
    forged = {
        "foresight_prediction": {
            "load_status": "not_required",
            "effective_prediction_mode": CV,
            "fallback_used": False,
        }
    }
    metadata = enrich_algorithm_metadata(algo="prediction_planner", metadata=forged)
    assert metadata["foresight_prediction"]["evidence_eligible"] is False


def test_learned_default_still_loads_the_checkpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    """The default path is unchanged: a prediction asks for the checkpoint."""
    calls: list[str] = []

    def record(self: PredictionPlannerAdapter) -> None:
        calls.append("build")
        raise FileNotFoundError("test: no checkpoint")

    monkeypatch.setattr(PredictionPlannerAdapter, "_build_model", record)
    adapter = PredictionPlannerAdapter(
        SocNavPlannerConfig(predictive_model_id=UNRESOLVABLE_MODEL_ID), allow_fallback=False
    )
    state = np.zeros((2, 4), dtype=np.float32)
    with pytest.raises(FileNotFoundError):
        adapter._predict_trajectories(state, np.ones(2, dtype=np.float32))
    assert calls == ["build"]


# ---------------------------------------------------------------- predictive MPPI


def test_predictive_mppi_uses_the_constant_velocity_predictor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _forbid_model_load(monkeypatch)
    config = build_predictive_mppi_config(
        {
            "predictive_model_id": UNRESOLVABLE_MODEL_ID,
            "predictive_pedestrian_predictor": CV,
            "predictive_horizon_steps": 8,
            "predictive_rollout_dt": 0.1,
            "horizon_steps": 8,
            "rollout_dt": 0.1,
        }
    )
    adapter = PredictiveMPPIAdapter(config, allow_fallback=False)
    future, mask, steps = adapter._predict_future(_observation(0.3))
    state, _mask, _pos, _heading = adapter._predictor._build_model_input(_observation(0.3))
    taus = 0.1 * np.arange(1, 9, dtype=np.float32)
    expected = state[:2, None, :2] + taus[None, :, None] * state[:2, None, 2:4]
    assert steps == 8
    np.testing.assert_allclose(future[:2, :8], expected, atol=1e-6)
    assert mask[:2].tolist() == [1.0, 1.0]
    assert adapter.foresight_degraded() is False
    assert adapter.foresight_diagnostics()["foresight_prediction"]["load_status"] == (
        "not_required"
    )


# ---------------------------------------------------------------- campaign manifest


def test_campaign_runtime_record_does_not_call_a_configured_predictor_a_failed_load() -> None:
    foresight = {
        "pedestrian_predictor": CV,
        "requested_model_id": None,
        "requested_checkpoint_sha256": None,
        "observed_checkpoint_sha256": None,
        "load_status": "not_required",
        "effective_prediction_mode": CV,
        "fallback_used": False,
        "load_error": None,
    }
    entry = {
        "status": "ok",
        "planner": {"key": "prediction_planner", "kinematics": "differential_drive"},
        "summary": {"algorithm_metadata_contract": {"foresight_prediction": foresight}},
    }
    record = _runtime_checkpoint_record(entry, {})
    assert record is not None
    assert record["load_status"] == "not_required"
    assert record["load_succeeded"] is None
    assert record["fallback_triggered"] is False
    assert record["checkpoint_sha256"] is None
