"""PPO commands reverse only when its checkpoint was trained with reverse (#10675).

Learned planners are evaluated as trained: the adapter stops clamping negative
speed only for checkpoints whose recorded training action contract accepted
negative linear speed, and only when the bound benchmark plant accepts reverse as
well. The contract is the campaign action schema stored in the checkpoint, or
the registry training config of a registered checkpoint. A checkpoint with
neither is refused. The weights are never changed.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from robot_sf.baselines.ppo import (
    CAMPAIGN_DELTA_SCHEMA,
    PPOPlanner,
    registry_training_allows_reverse,
)
from robot_sf.benchmark.map_runner import map_runner
from robot_sf.models import get_registry_entry
from robot_sf.robot.differential_drive import DifferentialDriveSettings

REPO = Path(__file__).resolve().parents[2]
CAP = 1.67
GUARDED_CONFIGS = (
    "configs/algos/guarded_ppo_release_v0_0_8.yaml",
    "configs/algos/guarded_ppo_release_v0_1_0.yaml",
)
PLAIN_PPO_CONFIG = "configs/baselines/ppo_release_robot_0_0_8_cpu.yaml"


def _training_config_reverse(config_path: Path) -> bool:
    """Independent oracle: resolve ``robot_config`` reverse flags through ``base_config``."""
    payload = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    robot = (payload.get("env_overrides") or {}).get("robot_config") or {}
    for key in ("allow_backwards", "limited_reverse"):
        if key in robot:
            return bool(robot[key]) or bool(robot.get("limited_reverse", False))
    base = payload.get("base_config")
    if not base:
        return False
    return _training_config_reverse(config_path.parent / base)


def _training_config(model_id: str) -> Path:
    return REPO / get_registry_entry(model_id)["config_path"]


def _model_id(config: str) -> str:
    return yaml.safe_load((REPO / config).read_text(encoding="utf-8"))["model_id"]


@pytest.mark.parametrize("config", GUARDED_CONFIGS)
def test_guarded_release_checkpoint_contract_allows_reverse(config: str) -> None:
    model_id = _model_id(config)
    assert registry_training_allows_reverse(model_id) is True
    assert _training_config_reverse(_training_config(model_id)) is True


def test_plain_release_ppo_contract_is_forward_only() -> None:
    model_id = _model_id(PLAIN_PPO_CONFIG)
    assert registry_training_allows_reverse(model_id) is False
    assert _training_config_reverse(_training_config(model_id)) is False


def _env(*, reverse: bool) -> SimpleNamespace:
    drive = (
        DifferentialDriveSettings(max_linear_speed=CAP, limited_reverse=True, max_reverse_speed=CAP)
        if reverse
        else DifferentialDriveSettings(max_linear_speed=CAP)
    )
    return SimpleNamespace(
        env_config=SimpleNamespace(robot_config=drive),
        simulator=SimpleNamespace(robots=[SimpleNamespace(config=drive)]),
    )


def _stub(config: str, raw: list[float]) -> PPOPlanner:
    """Stub inference only; production config, semantics and action wrapper stay."""
    payload = yaml.safe_load((REPO / config).read_text(encoding="utf-8"))
    planner = PPOPlanner(map_runner._ppo_planner_config(payload), defer_model_loading=True)
    planner._initialized = True
    planner._model = SimpleNamespace(predict=lambda *args, **kwargs: (np.asarray(raw), None))
    # Pinned float64 profiles call the compiled actor instead of the SB3 model.
    planner._pinned_actor = SimpleNamespace(predict=lambda *args, **kwargs: np.asarray(raw))
    return planner


@pytest.mark.parametrize("config", GUARDED_CONFIGS)
def test_guarded_checkpoint_reverses_within_the_plant_cap(config: str) -> None:
    planner = _stub(config, [-2.5, 0.0])
    planner.bind_env(_env(reverse=True))
    action = planner.step({"robot_speed": [0.0, 0.0]})
    assert action["v"] == pytest.approx(-CAP)


@pytest.mark.parametrize("config", GUARDED_CONFIGS)
def test_guarded_checkpoint_never_reverses_on_a_forward_only_plant(config: str) -> None:
    planner = _stub(config, [-2.5, 0.0])
    planner.bind_env(_env(reverse=False))
    assert planner.step({"robot_speed": [0.0, 0.0]})["v"] == 0.0
    unbound = _stub(config, [-2.5, 0.0])
    assert unbound.step({"robot_speed": [0.0, 0.0]})["v"] == 0.0


def test_forward_trained_ppo_keeps_its_clamp_on_a_reverse_plant() -> None:
    planner = _stub(PLAIN_PPO_CONFIG, [-2.5, 0.0])
    planner.bind_env(_env(reverse=True))
    assert planner.step({"robot_speed": [0.0, 0.0]})["v"] == 0.0


def _unregistered(raw: list[float], **model_attrs: object) -> PPOPlanner:
    """A checkpoint loaded by path only, as a retrained campaign checkpoint is."""
    planner = PPOPlanner(
        {
            "model_path": "model/retrained_campaign_checkpoint.zip",
            "action_space": "unicycle",
            "action_semantics": "velocity_delta",
            "obs_mode": "dict",
            "v_max": CAP,
            "fallback_to_goal": False,
        },
        defer_model_loading=True,
    )
    planner._initialized = True
    planner._model = SimpleNamespace(
        predict=lambda *args, **kwargs: (np.asarray(raw), None), **model_attrs
    )
    planner._pinned_actor = SimpleNamespace(predict=lambda *args, **kwargs: np.asarray(raw))
    return planner


def test_retrained_campaign_checkpoint_reverses_as_in_training() -> None:
    """Audit case: v=0.2 m/s and delta -0.5 gave -0.30 in training and 0.00 in evaluation."""
    planner = _unregistered([-0.5, 0.0], campaign_action_schema=CAMPAIGN_DELTA_SCHEMA)
    planner.bind_env(_env(reverse=True))
    assert planner.step({"robot_speed": [0.2, 0.0]})["v"] == pytest.approx(-0.3)


def test_retrained_campaign_checkpoint_stays_forward_on_a_forward_only_plant() -> None:
    planner = _unregistered([-0.5, 0.0], campaign_action_schema=CAMPAIGN_DELTA_SCHEMA)
    planner.bind_env(_env(reverse=False))
    assert planner.step({"robot_speed": [0.2, 0.0]})["v"] == 0.0


def test_checkpoint_without_action_contract_is_refused() -> None:
    planner = _unregistered([-0.5, 0.0])
    with pytest.raises(ValueError, match="training action contract"):
        planner.bind_env(_env(reverse=True))


def test_reverse_contract_has_no_hard_coded_checkpoint_list() -> None:
    assert not hasattr(PPOPlanner, "REVERSE_TRAINED_CHECKPOINT_IDS")
