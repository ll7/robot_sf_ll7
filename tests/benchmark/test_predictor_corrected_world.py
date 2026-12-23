"""Release bindings and physical time grid of the two predictive planners."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from robot_sf.benchmark.camera_ready._config import load_campaign_config
from robot_sf.benchmark.camera_ready.episode_inventory import staged_weight_hashes
from robot_sf.benchmark.campaign.campaign_checkpoint_preflight import (
    iter_campaign_arm_checkpoint_references,
    resolve_arm_checkpoint,
)
from robot_sf.benchmark.map_runner_policies.map_runner_policy_resolution import _build_socnav_config
from robot_sf.models.registry import get_registry_entry, resolve_model_path
from robot_sf.planner.predictive_cem import PredictiveCEMAdapter, build_predictive_cem_config
from robot_sf.planner.predictive_model import PredictiveModelConfig, PredictiveTrajectoryModel
from robot_sf.planner.socnav import PredictionPlannerAdapter
from tests.benchmark.test_wave_retrained_predictor_v0_2_0 import (
    BENCHMARKS,
    CV_REFERENCE_ADDENDA,
    FINAL_WAVE,
    PREDICTIVE,
    ROOT,
    STEM,
)

MODEL = "predictive_v0_2_0_world_v3_h20"


def test_loaded_campaigns_bind_one_checkpoint_or_no_checkpoint(monkeypatch):
    """Check all parents and both worker variants using the campaign loader and preflight."""
    monkeypatch.chdir(ROOT)
    expected = set(FINAL_WAVE)
    expected.update(CV_REFERENCE_ADDENDA)
    assert len(expected) == 36
    found = set()
    references = []
    for path in sorted(BENCHMARKS.glob(f"{STEM}_*.yaml")):
        suffix = path.stem.removeprefix(STEM)
        if suffix in {"_legacy_plant", "_rq3_P0r"}:
            continue
        cfg = load_campaign_config(path)
        keys = [p.key for p in cfg.planners if p.enabled]
        if suffix not in expected:
            assert set(PREDICTIVE).isdisjoint(keys)
            continue
        assert cfg.dt == 0.1
        found.add(suffix)
        cv = suffix in CV_REFERENCE_ADDENDA
        assert len(keys) == len(set(keys)) == (2 if cv else 10)
        assert set(PREDICTIVE) <= set(keys)
        arms = [
            r for r in iter_campaign_arm_checkpoint_references(cfg) if r.planner_key in PREDICTIVE
        ]
        references.extend(arms)
        refs = [(r.planner_key, r.value) for r in arms]
        assert sorted(refs) == ([] if cv else [(key, MODEL) for key in PREDICTIVE]), suffix
        for arm in cfg.planners:
            if arm.key in PREDICTIVE:
                variant = "h20_pred_cv" if cv else "h20"
                assert arm.algo == arm.key
                assert arm.dt_override in (None, 0.1)
                assert (
                    arm.algo_config_path
                    == ROOT / "configs/algos" / f"{arm.key}_release_v0_2_0_{variant}.yaml"
                )
    assert found == expected
    assert len(references) == 64
    entry = get_registry_entry(MODEL)
    if Path(entry["local_path"]).exists():
        data = resolve_model_path(MODEL, allow_download=False).read_bytes()
        assert len(data) == entry["size_bytes"]
        assert hashlib.sha256(data).hexdigest() == entry["sha256"]
        for ref in references:
            resolved = resolve_arm_checkpoint(ref)
            assert resolved.resolvable and resolved.hash_source == "computed_file"
            assert resolved.checkpoint_sha256 == entry["sha256"]


@pytest.mark.parametrize("planner", PREDICTIVE)
@pytest.mark.parametrize("with_weights", [False, True])
def test_release_refuses_proportional_cv(planner, with_weights, tmp_path):
    profile = tmp_path / "profile.yaml"
    profile.write_text("forecast_variant: cv\n", encoding="utf-8")
    measured = {"hash_source": "computed_file", "checkpoint_sha256": "a" * 64}
    arm = {
        "key": planner,
        "algo": planner,
        "enabled": True,
        "algo_config_path": profile,
        "checkpoint_provenance": {"references": [measured] if with_weights else []},
    }
    with pytest.raises(ValueError, match="forecast_variant"):
        staged_weight_hashes([arm])


@pytest.mark.parametrize("planner", PREDICTIVE)
def test_forecast_clocks(planner, monkeypatch):
    """A zero-residual learned model and CV must give exactly the physical time grid."""
    base = ROOT / "configs/algos" / f"{planner}_release_v0_2_0"
    learned = yaml.safe_load(base.with_suffix(".yaml").read_text())
    assert learned["predictive_horizon_steps"] == 20
    assert learned == yaml.safe_load(Path(f"{base}_h20.yaml").read_text())
    state = np.array([[0, 0, 1, 0]], dtype=np.float32)
    mask = np.ones(1, dtype=np.float32)
    for variant, steps in [("h20", 20), ("h20_pred_cv", 20), ("pred_cv", 8)]:
        raw = yaml.safe_load(Path(f"{base}_{variant}.yaml").read_text())
        cem = None
        if planner == "predictive_cem":
            cem = PredictiveCEMAdapter(build_predictive_cem_config(raw))
            adapter = cem._predictor
            assert cem.config.rollout_dt == 0.1
            monkeypatch.setattr(adapter, "_build_model_input", lambda obs: (state, mask, None, 0))
        else:
            adapter = PredictionPlannerAdapter(_build_socnav_config(raw))
        assert adapter.config.predictive_rollout_dt == 0.1
        assert adapter.config.predictive_horizon_steps == steps
        if variant == "h20":
            assert adapter.config.predictive_model_id == MODEL
            model = PredictiveTrajectoryModel(
                PredictiveModelConfig(
                    max_agents=1, horizon_steps=steps, velocity_residual=True, hidden_dim=8
                )
            )
            torch.nn.init.zeros_(model.decoder[-1].weight)
            torch.nn.init.zeros_(model.decoder[-1].bias)
            monkeypatch.setattr(adapter, "_ensure_model", lambda: model)
        else:
            assert raw["predictive_pedestrian_predictor"] == "constant_velocity"
            assert "predictive_model_id" not in raw
            monkeypatch.setattr(adapter, "_ensure_model", lambda: pytest.fail("CV loaded a model"))
        if cem is not None:
            future, _, count = cem._predict_future({})
            assert count == steps
        else:
            future = adapter._predict_trajectories(state, mask)
            assert adapter._effective_rollout_steps(future_peds=future, mask=mask) == steps
        expected = np.column_stack((np.arange(1, steps + 1) / 10, np.zeros(steps)))
        np.testing.assert_allclose(future[0], expected, atol=1e-6, rtol=0)
