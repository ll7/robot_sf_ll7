"""Campaign arms run a 0.2.0-world PPO checkpoint with the action limits it was trained on.

``train_ppo.py`` records ``campaign_action_schema`` in checkpoints trained on a frozen campaign
world. The registry declares the same schema for such a checkpoint, and the ordinary ``ppo`` arm
then binds the scene's forward, angular and reverse limits as the training wrapper did.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from robot_sf.baselines import ppo as ppo_module
from robot_sf.baselines.ppo import CAMPAIGN_DELTA_SCHEMA, PPOPlanner, PPOPlannerConfig
from robot_sf.robot.differential_drive import DifferentialDriveSettings
from robot_sf.training import ppo_campaign_world

pytestmark = pytest.mark.new_feature_no_base(
    reason="The parent has no registry-declared campaign action schema."
)

MODEL_ID = "fixture_campaign_checkpoint"


def _registry(entry: dict) -> callable:
    def lookup(model_id: str) -> dict:
        if model_id != MODEL_ID:
            raise KeyError(model_id)
        return {"model_id": MODEL_ID, **entry}

    return lookup


def _planner(monkeypatch, entry: dict, raw: list[float]) -> PPOPlanner:
    monkeypatch.setattr(ppo_module, "get_registry_entry", _registry(entry))
    planner = PPOPlanner(
        PPOPlannerConfig(
            model_id=MODEL_ID,
            action_space="unicycle",
            obs_mode="dict",
            v_max=2.0,
            omega_max=1.0,
            fallback_to_goal=False,
        ),
        defer_model_loading=True,
    )
    planner._initialized = True
    planner._model = SimpleNamespace(predict=lambda *args, **kwargs: (np.asarray(raw), None))
    planner._pinned_actor = SimpleNamespace(predict=lambda *args, **kwargs: np.asarray(raw))
    return planner


def _env() -> SimpleNamespace:
    drive = DifferentialDriveSettings(
        max_linear_speed=1.67,
        max_angular_speed=0.8,
        limited_reverse=True,
        max_reverse_speed=0.5,
    )
    return SimpleNamespace(
        env_config=SimpleNamespace(robot_config=drive),
        simulator=SimpleNamespace(robots=[SimpleNamespace(config=drive)]),
    )


CAMPAIGN_ENTRY = {"action_semantics": "velocity_delta", "action_schema": CAMPAIGN_DELTA_SCHEMA}


def test_training_adapter_and_planner_share_one_schema_name():
    assert ppo_campaign_world.CAMPAIGN_DELTA_SCHEMA == CAMPAIGN_DELTA_SCHEMA


def test_declared_campaign_checkpoint_binds_scene_limits_and_reverse(monkeypatch):
    planner = _planner(monkeypatch, CAMPAIGN_ENTRY, [-3.0, -3.0])
    planner.bind_env(_env())
    action = planner.step({"robot_speed": [0.0, 0.0]})
    assert action["v"] == pytest.approx(-0.5)
    assert action["omega"] == pytest.approx(-0.8)
    forward = _planner(monkeypatch, CAMPAIGN_ENTRY, [3.0, 0.0])
    forward.bind_env(_env())
    assert forward.step({"robot_speed": [0.0, 0.0]})["v"] == pytest.approx(1.67)


def test_undeclared_delta_checkpoint_keeps_the_forward_clamp(monkeypatch):
    planner = _planner(monkeypatch, {"action_semantics": "velocity_delta"}, [-3.0, -3.0])
    planner.bind_env(_env())
    action = planner.step({"robot_speed": [0.0, 0.0]})
    assert action["v"] == 0.0
    assert action["omega"] == pytest.approx(-1.0)


def test_campaign_schema_requires_velocity_delta_semantics(monkeypatch):
    with pytest.raises(ValueError, match="velocity_delta"):
        _planner(monkeypatch, {"action_schema": CAMPAIGN_DELTA_SCHEMA}, [0.0, 0.0])


def test_unknown_action_schema_is_refused(monkeypatch):
    with pytest.raises(ValueError, match="action_schema"):
        _planner(
            monkeypatch,
            {"action_semantics": "velocity_delta", "action_schema": "other_v1"},
            [0.0, 0.0],
        )


def test_loaded_checkpoint_must_carry_the_declared_schema(monkeypatch):
    planner = _planner(monkeypatch, CAMPAIGN_ENTRY, [0.0, 0.0])
    with pytest.raises(ValueError, match="campaign_action_schema"):
        planner._require_campaign_action_schema(SimpleNamespace(campaign_action_schema=None))
    planner._require_campaign_action_schema(
        SimpleNamespace(campaign_action_schema=CAMPAIGN_DELTA_SCHEMA)
    )
