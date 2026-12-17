"""PPO commands reverse only when its checkpoint was trained with reverse (#10675).

Learned planners are evaluated as trained: the adapter stops clamping negative
speed only for checkpoints whose training plant accepted negative linear
speed, and only when the bound benchmark plant accepts reverse as well. The
weights are never changed.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from robot_sf.baselines.ppo import PPOPlanner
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


def _training_reverse(config_path: Path) -> bool:
    """Resolve ``robot_config.allow_backwards`` through the ``base_config`` chain."""
    payload = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    robot = (payload.get("env_overrides") or {}).get("robot_config") or {}
    for key in ("allow_backwards", "limited_reverse"):
        if key in robot:
            return bool(robot[key]) or bool(robot.get("limited_reverse", False))
    base = payload.get("base_config")
    if not base:
        return False
    return _training_reverse(config_path.parent / base)


def _training_config(model_id: str) -> Path:
    return REPO / get_registry_entry(model_id)["config_path"]


def _model_id(config: str) -> str:
    return yaml.safe_load((REPO / config).read_text(encoding="utf-8"))["model_id"]


@pytest.mark.parametrize("model_id", sorted(PPOPlanner.REVERSE_TRAINED_CHECKPOINT_IDS))
def test_reverse_trained_ids_match_their_training_plant(model_id: str) -> None:
    assert _training_reverse(_training_config(model_id)) is True


@pytest.mark.parametrize("config", GUARDED_CONFIGS)
def test_guarded_release_checkpoint_was_trained_with_reverse(config: str) -> None:
    model_id = _model_id(config)
    assert model_id in PPOPlanner.REVERSE_TRAINED_CHECKPOINT_IDS
    assert _training_reverse(_training_config(model_id)) is True


def test_plain_release_ppo_was_trained_forward_only() -> None:
    model_id = _model_id(PLAIN_PPO_CONFIG)
    assert model_id not in PPOPlanner.REVERSE_TRAINED_CHECKPOINT_IDS
    assert _training_reverse(_training_config(model_id)) is False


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
