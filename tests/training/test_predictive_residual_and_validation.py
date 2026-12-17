"""Residual (constant-velocity skip) head, whole-episode validation file and early stopping.

The residual head predicts only the deviation from constant velocity:
``future_k = p + sum_{j<=k} (v * dt + delta_j)``. It is a model config flag stored in the
checkpoint, so training and serving agree; the default keeps old checkpoints unchanged.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import numpy as np
import pytest
import torch

from robot_sf.planner.predictive_model import (
    PredictiveModelConfig,
    PredictiveTrajectoryModel,
    load_predictive_checkpoint,
    save_predictive_checkpoint,
)
from robot_sf.planner.socnav import PredictionPlannerAdapter, SocNavPlannerConfig
from robot_sf.training.predictive_supervision import supervision_metadata
from scripts.training import train_predictive_planner as trainer

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.new_feature_no_base(
    reason="The parent has no residual head, validation file or early stopping."
)

HORIZON = 4
AGENTS = 3


def _model(*, residual: bool) -> PredictiveTrajectoryModel:
    torch.manual_seed(0)
    return PredictiveTrajectoryModel(
        PredictiveModelConfig(
            max_agents=AGENTS,
            horizon_steps=HORIZON,
            input_dim=4,
            hidden_dim=8,
            message_passing_steps=1,
            velocity_residual=residual,
            residual_dt=0.1,
        )
    )


def _zero_decoder(model: PredictiveTrajectoryModel) -> None:
    last = model.decoder[-1]
    torch.nn.init.zeros_(last.weight)
    torch.nn.init.zeros_(last.bias)


def _state() -> tuple[torch.Tensor, torch.Tensor]:
    state = torch.tensor([[[1.0, 0.5, 1.2, -0.3], [-2.0, 1.0, 0.0, 0.8], [0.0, 0.0, 0.0, 0.0]]])
    mask = torch.tensor([[1.0, 1.0, 0.0]])
    return state, mask


# ---------------------------------------------------------------- model


def test_residual_head_defaults_off_and_old_configs_load() -> None:
    assert PredictiveModelConfig().velocity_residual is False
    old_payload_config = {"max_agents": 16, "horizon_steps": 8, "input_dim": 4}
    assert PredictiveModelConfig(**old_payload_config).velocity_residual is False


def test_zero_residual_is_exactly_constant_velocity() -> None:
    model = _model(residual=True)
    _zero_decoder(model)
    state, mask = _state()
    future = model(state, mask)["future_positions"]
    taus = 0.1 * torch.arange(1, HORIZON + 1, dtype=torch.float32)
    expected = state[:, :, None, :2] + taus[None, None, :, None] * state[:, :, None, 2:4]
    expected = expected * mask[:, :, None, None]
    torch.testing.assert_close(future, expected)


def test_absolute_head_is_unchanged_by_the_flag() -> None:
    """With the flag off a zero decoder holds the current position, as before."""
    model = _model(residual=False)
    _zero_decoder(model)
    state, mask = _state()
    future = model(state, mask)["future_positions"]
    expected = state[:, :, None, :2].expand(-1, -1, HORIZON, -1) * mask[:, :, None, None]
    torch.testing.assert_close(future, expected)


def test_residual_flag_survives_the_checkpoint_and_reaches_the_planner(tmp_path: Path) -> None:
    """A residual checkpoint served by the prediction planner predicts what it was trained on."""
    model = _model(residual=True)
    _zero_decoder(model)
    path = tmp_path / "residual.pt"
    save_predictive_checkpoint(path, model=model, optimizer=None, epoch=1)
    loaded, payload = load_predictive_checkpoint(path)
    assert payload["config"]["velocity_residual"] is True
    assert loaded.config.velocity_residual is True

    adapter = PredictionPlannerAdapter(
        SocNavPlannerConfig(
            predictive_checkpoint_path=str(path),
            predictive_max_agents=AGENTS,
            predictive_horizon_steps=HORIZON,
            predictive_rollout_dt=0.1,
        ),
        allow_fallback=False,
    )
    state, mask = _state()
    served = adapter._predict_trajectories(state[0].numpy(), mask[0].numpy())
    cv = adapter._constant_velocity_prediction(state[0].numpy(), mask[0].numpy())
    np.testing.assert_allclose(served, cv, atol=1e-6)


# ---------------------------------------------------------------- trainer


def _dataset(path: Path, rows: int, *, seed: int, collector: str = "hardcase") -> Path:
    rng = np.random.default_rng(seed)
    state = rng.normal(size=(rows, AGENTS, 4)).astype(np.float32)
    taus = 0.1 * np.arange(1, HORIZON + 1, dtype=np.float32)
    target = state[:, :, None, :2] + taus[None, None, :, None] * state[:, :, None, 2:4]
    np.savez_compressed(
        path,
        state=state,
        target=target.astype(np.float32),
        mask=np.ones((rows, AGENTS), dtype=np.float32),
        target_mask=np.ones((rows, AGENTS, HORIZON), dtype=np.float32),
        supervision_metadata_json=json.dumps(supervision_metadata(collector), sort_keys=True),
    )
    return path


def _train(tmp_path: Path, *extra: str) -> dict:
    train = _dataset(tmp_path / "train.npz", 40, seed=1)
    code = trainer.main(
        [
            "--dataset",
            str(train),
            "--output-dir",
            str(tmp_path / "out"),
            "--epochs",
            "3",
            "--batch-size",
            "8",
            "--hidden-dim",
            "8",
            "--message-passing-steps",
            "1",
            "--max-val-ade",
            "100",
            "--max-val-fde",
            "100",
            "--allow-degenerate-dataset",
            *extra,
        ]
    )
    assert code == 0
    return json.loads((tmp_path / "out/training_summary.json").read_text())


def test_validation_file_replaces_the_random_window_split(tmp_path: Path) -> None:
    val = _dataset(tmp_path / "val.npz", 12, seed=2)
    summary = _train(tmp_path, "--val-dataset", str(val))
    assert summary["validation"] == {"mode": "dataset", "dataset": str(val), "num_samples": 12}
    assert summary["history"][0]["train_examples"] == 40
    assert summary["history"][0]["val_examples"] == 12


def test_random_split_stays_the_default(tmp_path: Path) -> None:
    summary = _train(tmp_path)
    assert summary["validation"]["mode"] == "random_window_split"
    assert summary["history"][0]["train_examples"] + summary["history"][0]["val_examples"] == 40


def test_validation_file_must_share_the_supervision_contract(tmp_path: Path) -> None:
    val = _dataset(tmp_path / "val.npz", 12, seed=2, collector="base")
    with pytest.raises(ValueError, match="supervision"):
        _train(tmp_path, "--val-dataset", str(val))


def test_velocity_residual_flag_reaches_the_checkpoint(tmp_path: Path) -> None:
    summary = _train(tmp_path, "--velocity-residual")
    assert summary["config"]["velocity_residual"] is True
    payload = torch.load(tmp_path / "out/predictive_model.pt", weights_only=True)
    assert payload["config"]["velocity_residual"] is True


def test_early_stopping_ends_after_patience_epochs_without_improvement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    val_losses = iter([1.0, 0.8, 0.9, 0.85, 0.95, 0.5])

    def scripted_epoch(*, optimizer, **_kwargs):
        if optimizer is not None:
            return 1.0, 1.0, 1.0
        loss = next(val_losses)
        return loss, loss, loss

    monkeypatch.setattr(trainer, "_run_epoch", scripted_epoch)
    monkeypatch.setattr(trainer, "_loader_train_order_sha256", lambda _loader: "scripted")
    train = _dataset(tmp_path / "train.npz", 40, seed=1)
    trainer.main(
        [
            "--dataset",
            str(train),
            "--output-dir",
            str(tmp_path / "out"),
            "--epochs",
            "6",
            "--early-stop-patience",
            "3",
            "--hidden-dim",
            "8",
            "--message-passing-steps",
            "1",
            "--allow-degenerate-dataset",
        ]
    )
    summary = json.loads((tmp_path / "out/training_summary.json").read_text())
    assert len(summary["history"]) == 5
    assert summary["best"]["epoch"] == 2
    assert summary["early_stopping"] == {
        "patience": 3,
        "stopped": True,
        "stopped_after_epoch": 5,
    }


def test_early_stopping_refuses_proxy_selection(tmp_path: Path) -> None:
    train = _dataset(tmp_path / "train.npz", 40, seed=1)
    with pytest.raises(SystemExit):
        trainer.main(
            [
                "--dataset",
                str(train),
                "--output-dir",
                str(tmp_path / "out"),
                "--early-stop-patience",
                "3",
                "--select-by-proxy",
            ]
        )
