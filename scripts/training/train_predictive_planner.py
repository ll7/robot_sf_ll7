#!/usr/bin/env python3
"""Train the predictive planner trajectory model from collected rollout data."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import subprocess
import time
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from loguru import logger
from torch.utils.data import DataLoader, RandomSampler, TensorDataset

from robot_sf import common
from robot_sf.benchmark.map_runner.map_runner import run_map_batch
from robot_sf.benchmark.predictive.predictive_planner_config import (
    build_predictive_planner_algo_config,
)
from robot_sf.models.registry import upsert_registry_entry
from robot_sf.planner.obstacle_features import (
    PREDICTIVE_OBSTACLE_FEATURE_SCHEMA,
    infer_predictive_feature_schema,
    validate_predictive_feature_schema_metadata,
)
from robot_sf.planner.predictive_model import (
    PredictiveModelConfig,
    PredictiveTrajectoryModel,
    compute_ade_fde,
    masked_trajectory_loss,
    save_predictive_checkpoint,
)
from robot_sf.training.predictive_supervision import validate_supervision_metadata
from robot_sf.training.scenario_loader import load_scenarios

_CONTRACT_VERSION = "benchmark-reset-v2"
_TRAINING_FAMILY = "prediction_planner"
_DEFAULT_PREFETCH_FACTOR = 2


def _is_near_constant(arr: np.ndarray, *, tol: float = 1e-6) -> bool:
    """Return True when array spread is effectively zero."""
    if arr.size == 0:
        return True
    return float(np.nanmax(arr) - np.nanmin(arr)) <= float(tol)


def _dataset_diagnostics(
    *,
    state: np.ndarray,
    target: np.ndarray,
    mask: np.ndarray,
    target_mask: np.ndarray,
) -> dict[str, Any]:
    """Compute dataset integrity diagnostics used for fail-fast validation."""
    flat_target = target.reshape(-1, target.shape[-1])
    valid_target = target_mask > 0.0
    disp = np.linalg.norm(target[:, :, -1, :] - target[:, :, 0, :], axis=-1)
    disp_valid = disp[target_mask[:, :, 0] > 0.0] if target_mask.ndim == 3 else disp.reshape(-1)

    diagnostics = {
        "num_samples": int(state.shape[0]),
        "max_agents": int(state.shape[1]),
        "horizon_steps": int(target.shape[2]),
        "active_agent_ratio": float(np.mean(mask)),
        "active_target_ratio": float(np.mean(target_mask)),
        "target_std": float(np.std(flat_target)),
        "target_near_constant": bool(_is_near_constant(flat_target)),
        "displacement_mean": float(np.mean(disp_valid)) if disp_valid.size > 0 else 0.0,
        "displacement_p95": float(np.percentile(disp_valid, 95)) if disp_valid.size > 0 else 0.0,
        "valid_target_entries": int(np.count_nonzero(valid_target)),
        "fail_reasons": [],
        "warnings": [],
    }

    fail_reasons: list[str] = []
    warnings: list[str] = []
    if diagnostics["num_samples"] < 64:
        fail_reasons.append("num_samples_below_64")
    if diagnostics["active_target_ratio"] <= 0.02:
        fail_reasons.append("active_target_ratio_too_low")
    if diagnostics["target_std"] <= 1e-6 or diagnostics["target_near_constant"]:
        fail_reasons.append("target_values_near_constant")
    if diagnostics["displacement_mean"] <= 1e-3:
        fail_reasons.append("trajectory_displacement_near_zero")
    if diagnostics["displacement_p95"] <= 1e-2:
        warnings.append("very_low_trajectory_spread")

    diagnostics["fail_reasons"] = fail_reasons
    diagnostics["warnings"] = warnings
    diagnostics["is_degenerate"] = bool(fail_reasons)
    return diagnostics


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI args for predictive model training."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("output/tmp/predictive_planner/datasets/predictive_rollouts.npz"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("output/tmp/predictive_planner/training/run_latest"),
    )
    parser.add_argument("--model-id", type=str, default="predictive_rgl_v1")
    parser.add_argument(
        "--model-family",
        choices=("predictive_legacy_v1", "predictive_ego_v1", PREDICTIVE_OBSTACLE_FEATURE_SCHEMA),
        default="",
        help="Optional expected predictive feature schema; defaults to dataset metadata.",
    )
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument(
        "--allow-legacy-supervision",
        action="store_true",
        help=(
            "Historical reproduction only; v1 labels do not satisfy identity-corrected retraining."
        ),
    )
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--val-split", type=float, default=0.2)
    parser.add_argument(
        "--val-dataset",
        type=Path,
        default=None,
        help=(
            "Validation dataset of whole episodes (same supervision contract and shapes). "
            "Replaces the random window split of --dataset, which leaks between windows of "
            "one episode; the whole --dataset is then used for training."
        ),
    )
    parser.add_argument(
        "--early-stop-patience",
        type=int,
        default=0,
        help=(
            "Stop after this many epochs without a lower validation loss; the best checkpoint "
            "is kept. 0 disables early stopping."
        ),
    )
    parser.add_argument(
        "--velocity-residual",
        action="store_true",
        help=(
            "Residual head: the model predicts only the deviation from constant velocity. "
            "Stored in the checkpoint config, so the planner serves it the same way."
        ),
    )
    parser.add_argument(
        "--residual-dt",
        type=float,
        default=0.1,
        help="Step length in seconds of the constant-velocity term of the residual head.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--num-workers",
        type=int,
        default=0,
        help=(
            "DataLoader worker processes per loader. 0 keeps the legacy "
            "single-process CPU path and is the safe default."
        ),
    )
    parser.add_argument(
        "--pin-memory",
        action="store_true",
        help=(
            "Enable DataLoader pinned (page-locked) memory. Only the CUDA "
            "transfer path benefits; on CPU it stays a no-op-safe opt-in."
        ),
    )
    parser.add_argument(
        "--persistent-workers",
        action="store_true",
        help=(
            "Keep DataLoader worker processes alive across epochs. Only applied "
            "when --num-workers > 0."
        ),
    )
    parser.add_argument(
        "--prefetch-factor",
        type=int,
        default=_DEFAULT_PREFETCH_FACTOR,
        help="Batches prefetched per worker. Only applied when --num-workers > 0.",
    )
    parser.add_argument("--hidden-dim", type=int, default=96)
    parser.add_argument("--message-passing-steps", type=int, default=2)
    parser.add_argument("--max-val-ade", type=float, default=1.2)
    parser.add_argument("--max-val-fde", type=float, default=2.0)
    parser.add_argument("--register-model", action="store_true")
    parser.add_argument("--checkpoint-only-register", type=Path, default=None)
    parser.add_argument("--training-summary", type=Path, default=None)
    parser.add_argument("--proxy-scenario-matrix", type=Path, default=None)
    parser.add_argument("--proxy-seed-manifest", type=Path, default=None)
    parser.add_argument("--proxy-every-epochs", type=int, default=0)
    parser.add_argument("--proxy-horizon", type=int, default=120)
    parser.add_argument("--proxy-dt", type=float, default=0.1)
    parser.add_argument("--proxy-workers", type=int, default=1)
    parser.add_argument("--select-by-proxy", action="store_true")
    parser.add_argument("--wandb-enabled", action="store_true")
    parser.add_argument("--wandb-project", type=str, default="robot_sf")
    parser.add_argument("--wandb-entity", type=str, default="")
    parser.add_argument("--wandb-group", type=str, default="predictive-training")
    parser.add_argument("--wandb-job-type", type=str, default="train")
    parser.add_argument("--wandb-name", type=str, default="")
    parser.add_argument("--wandb-tags", nargs="*", default=())
    parser.add_argument(
        "--wandb-mode",
        type=str,
        default=os.environ.get("WANDB_MODE", "online"),
    )
    parser.add_argument(
        "--allow-degenerate-dataset",
        action="store_true",
        help="Allow training to continue even when dataset diagnostics detect degeneration.",
    )
    parser.add_argument(
        "--amp",
        action="store_true",
        help=(
            "Opt-in automatic mixed-precision (AMP) training. When set and a CUDA device is "
            "available, the forward/loss region runs under torch.autocast(float16) and the "
            "backward/optimizer step runs through a CUDA GradScaler. No effect on CPU or when "
            "CUDA is unavailable; defaults to off so the float32 path is unchanged."
        ),
    )
    args = parser.parse_args(argv)
    if int(args.early_stop_patience) < 0:
        parser.error("--early-stop-patience must be >= 0")
    if int(args.early_stop_patience) > 0 and bool(args.select_by_proxy):
        parser.error("--early-stop-patience selects by validation loss; drop --select-by-proxy")
    return args


def _resolve_amp_enabled(*, requested: bool, device: torch.device) -> bool:
    """Resolve the effective automatic mixed-precision (AMP) flag.

    AMP is opt-in and CUDA-gated: it is active only when the operator explicitly requests it
    (``--amp``) AND the selected device is CUDA AND ``torch.cuda.is_available()`` is True. On
    CPU, or when CUDA is unavailable, this returns False so the training loop stays on the
    float32 path with no GradScaler interaction.
    """
    if not requested:
        return False
    if device.type != "cuda":
        return False
    return bool(torch.cuda.is_available())


def _git_commit() -> str:
    """Resolve current git commit hash for provenance metadata."""
    try:
        out = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        return out
    except Exception:
        return "unknown"


def _episode_success(row: dict) -> bool:
    """Resolve episode success with collision-aware fallback semantics."""
    metrics = row.get("metrics", {})
    if "success_rate" in metrics:
        value = metrics.get("success_rate")
        if value is None or value == "":
            return False
        return float(value) >= 0.5
    value = metrics.get("success", False)
    if isinstance(value, bool):
        return value
    if value is None or value == "":
        return False
    return float(value) >= 0.5


def _load_seed_manifest(path: Path) -> dict[str, list[int]]:
    """Load scenario->seed map for hard-case proxy evaluation."""
    payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(payload, dict):
        raise TypeError(f"Seed manifest must be a mapping: {path}")
    out: dict[str, list[int]] = {}
    for key, value in payload.items():
        if isinstance(value, list):
            out[str(key)] = [int(v) for v in value]
    return out


def _make_subset_scenarios(
    scenario_matrix: Path, seed_manifest: dict[str, list[int]]
) -> list[dict]:
    """Load scenarios and apply explicit seed sets for proxy evaluation."""
    scenarios = load_scenarios(scenario_matrix)
    selected: list[dict] = []
    base_dir = scenario_matrix.parent.resolve()
    for scenario in scenarios:
        scenario_id = str(
            scenario.get("name") or scenario.get("scenario_id") or scenario.get("id") or "unknown"
        )
        if scenario_id not in seed_manifest:
            continue
        scenario_copy = dict(scenario)
        map_file = scenario_copy.get("map_file")
        if isinstance(map_file, str):
            map_path = Path(map_file)
            if not map_path.is_absolute():
                scenario_copy["map_file"] = str((base_dir / map_path).resolve())
        scenario_copy["seeds"] = list(seed_manifest[scenario_id])
        selected.append(scenario_copy)
    return selected


def _proxy_better(current: dict[str, float], best: dict[str, float] | None) -> bool:
    """Return True when current proxy metrics should replace best selection."""
    if best is None:
        return True
    if current["success_rate"] != best["success_rate"]:
        return current["success_rate"] > best["success_rate"]
    current_clearance = (
        current["mean_min_distance"] if np.isfinite(current["mean_min_distance"]) else float("-inf")
    )
    best_clearance = (
        best["mean_min_distance"] if np.isfinite(best["mean_min_distance"]) else float("-inf")
    )
    if current_clearance != best_clearance:
        return current_clearance > best_clearance
    return current["val_loss"] < best["val_loss"]


def _run_proxy_eval(
    *,
    checkpoint_path: Path,
    args: argparse.Namespace,
    epoch: int,
) -> dict[str, float]:
    """Run hard-case proxy benchmark on a checkpoint and return compact metrics."""
    if args.proxy_scenario_matrix is None:
        raise ValueError("Proxy scenario matrix is required for proxy evaluation.")
    scenarios_or_path: Path | list[dict]
    if args.proxy_seed_manifest is not None:
        seed_manifest = _load_seed_manifest(args.proxy_seed_manifest)
        scenarios_or_path = _make_subset_scenarios(args.proxy_scenario_matrix, seed_manifest)
        if not scenarios_or_path:
            raise RuntimeError(
                "Proxy seed manifest did not match any scenarios in "
                f"{args.proxy_scenario_matrix}: {args.proxy_seed_manifest}",
            )
    else:
        scenarios_or_path = args.proxy_scenario_matrix

    proxy_dir = args.output_dir / "proxy_eval"
    proxy_dir.mkdir(parents=True, exist_ok=True)
    algo_cfg_path = proxy_dir / f"proxy_epoch_{epoch:04d}_algo.yaml"
    jsonl_path = proxy_dir / f"proxy_epoch_{epoch:04d}.jsonl"
    algo_cfg = build_predictive_planner_algo_config(
        checkpoint_path=checkpoint_path,
        device="cpu",
    )
    algo_cfg_path.write_text(yaml.safe_dump(algo_cfg, sort_keys=False), encoding="utf-8")
    if jsonl_path.exists():
        jsonl_path.unlink()

    run_map_batch(
        scenarios_or_path,
        jsonl_path,
        schema_path=Path("robot_sf/benchmark/schemas/episode.schema.v1.json"),
        algo="prediction_planner",
        algo_config_path=str(algo_cfg_path),
        horizon=int(args.proxy_horizon),
        dt=float(args.proxy_dt),
        workers=int(args.proxy_workers),
        resume=False,
        benchmark_profile="experimental",
    )
    if not jsonl_path.exists():
        raise RuntimeError(f"Proxy evaluation expected JSONL was not created: {jsonl_path}")
    rows = [
        json.loads(line)
        for line in jsonl_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not rows:
        raise RuntimeError(f"Proxy evaluation produced no episode rows: {jsonl_path}")
    success_vals = [1.0 if _episode_success(row) else 0.0 for row in rows]
    min_dist_vals = [
        float(row.get("metrics", {}).get("min_distance"))
        for row in rows
        if "min_distance" in row.get("metrics", {})
    ]
    return {
        "epoch": float(epoch),
        "episodes": float(len(rows)),
        "success_rate": float(np.mean(success_vals)),
        "mean_min_distance": float(np.mean(min_dist_vals)) if min_dist_vals else float("nan"),
        "jsonl_path": str(jsonl_path),
        "algo_config_path": str(algo_cfg_path),
    }


@dataclass(frozen=True)
class LoaderSettings:
    """Effective DataLoader worker and pinned-memory settings.

    Fields hold the *resolved* values that ``DataLoader`` actually uses and that
    are recorded in the training summary manifest. They are not the raw CLI
    args: ``persistent_workers`` and ``prefetch_factor`` are dropped to safe
    values when ``num_workers == 0``, and ``non_blocking`` is gated on both
    ``pin_memory`` and a CUDA device.
    """

    num_workers: int
    pin_memory: bool
    persistent_workers: bool
    prefetch_factor: int | None
    non_blocking: bool
    device: str

    def as_manifest(self) -> dict[str, Any]:
        """Return a JSON-serializable view of the effective loader settings."""
        return {
            "num_workers": int(self.num_workers),
            "pin_memory": bool(self.pin_memory),
            "persistent_workers": bool(self.persistent_workers),
            "prefetch_factor": (
                None if self.prefetch_factor is None else int(self.prefetch_factor)
            ),
            "non_blocking": bool(self.non_blocking),
            "device": str(self.device),
        }


def _resolve_loader_settings(
    *,
    num_workers: int,
    pin_memory: bool,
    persistent_workers: bool,
    prefetch_factor: int | None,
    device: torch.device,
) -> LoaderSettings:
    """Resolve effective loader settings with safe ``num_workers=0`` behavior.

    ``persistent_workers`` and ``prefetch_factor`` are only valid on the
    multi-worker path, so they are forced off when ``num_workers == 0``.
    Pinned memory is enabled only for a CUDA target. On CPU, a requested
    ``pin_memory`` flag is normalized off so PyTorch does not attempt an
    unavailable accelerator pinning path or report a misleading manifest value.
    Non-blocking host-to-device transfer is enabled only on that CUDA path.
    """
    if num_workers < 0:
        raise ValueError(f"--num-workers must be >= 0, got {num_workers}")
    if prefetch_factor is not None and prefetch_factor < 1:
        raise ValueError(f"--prefetch-factor must be >= 1, got {prefetch_factor}")
    use_workers = num_workers > 0
    effective_prefetch: int | None = None
    if use_workers:
        # ``DataLoader`` uses 2 when a positive-worker loader receives no
        # explicit factor. Resolve that default here so the manifest records
        # the effective value instead of claiming that prefetching is absent.
        effective_prefetch = (
            _DEFAULT_PREFETCH_FACTOR if prefetch_factor is None else int(prefetch_factor)
        )
    effective_pin_memory = bool(pin_memory) and device.type == "cuda"
    return LoaderSettings(
        num_workers=int(num_workers),
        pin_memory=effective_pin_memory,
        persistent_workers=bool(persistent_workers and use_workers),
        prefetch_factor=effective_prefetch,
        non_blocking=effective_pin_memory,
        device=str(device),
    )


def _seeded_worker_init_fn(_worker_id: int) -> None:
    """Seed each DataLoader worker deterministically from the base torch seed.

    ``torch.initial_seed()`` inside a worker returns the per-worker seed that
    ``DataLoader`` derives from the main process seed (or generator), so the
    numpy/random RNG inside worker processes stays reproducible across runs.
    """
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


class _RecordingRandomSampler(RandomSampler):
    """RandomSampler that records the exact order materialized for one epoch."""

    def __init__(self, data_source: Any, *, generator: torch.Generator) -> None:
        super().__init__(data_source, replacement=False, generator=generator)
        self.last_order_sha256: str | None = None

    def __iter__(self):
        """Yield one permutation and retain a digest for the completed epoch."""
        indices: list[int] = []
        for index in super().__iter__():
            index_int = int(index)
            indices.append(index_int)
            yield index_int
        payload = np.asarray(indices, dtype="<i8")
        self.last_order_sha256 = hashlib.sha256(payload.tobytes()).hexdigest()


def _index_split_sha256(*, train_idx: np.ndarray, val_idx: np.ndarray) -> str:
    """Digest the exact train/validation split indices used by both loaders."""
    digest = hashlib.sha256()
    for name, values in (("train", train_idx), ("validation", val_idx)):
        encoded_name = name.encode("utf-8")
        normalized = np.asarray(values, dtype="<i8")
        digest.update(len(encoded_name).to_bytes(8, "little"))
        digest.update(encoded_name)
        digest.update(len(normalized).to_bytes(8, "little"))
        digest.update(normalized.tobytes())
    return digest.hexdigest()


def _loader_train_order_sha256(loader: DataLoader) -> str:
    """Return the recorded train-sampler order digest for the completed epoch."""
    digest = getattr(loader.sampler, "last_order_sha256", None)
    if not isinstance(digest, str) or not digest:
        raise RuntimeError("training loader did not record a complete sampler order")
    return digest


def _loader_split_sha256(loader: DataLoader) -> str:
    """Return the split digest attached when the train/validation loaders were built."""
    digest = getattr(loader, "_robot_sf_split_sha256", None)
    if not isinstance(digest, str) or not digest:
        raise RuntimeError("training loader is missing the split provenance digest")
    return digest


def _dataloader_kwargs(
    *,
    batch_size: int,
    settings: LoaderSettings,
    seed: int,
) -> dict[str, Any]:
    """Build DataLoader kwargs honoring safe single-process behavior.

    ``persistent_workers``, ``prefetch_factor``, the seeded ``worker_init_fn``,
    and a seeded ``generator`` are added only when ``num_workers > 0`` so the
    default ``num_workers=0`` path is unchanged.
    """
    kwargs: dict[str, Any] = {
        "batch_size": batch_size,
        "pin_memory": bool(settings.pin_memory),
    }
    if settings.num_workers > 0:
        kwargs["num_workers"] = int(settings.num_workers)
        kwargs["persistent_workers"] = bool(settings.persistent_workers)
        if settings.prefetch_factor is not None:
            kwargs["prefetch_factor"] = int(settings.prefetch_factor)
        kwargs["worker_init_fn"] = _seeded_worker_init_fn
        worker_generator = torch.Generator()
        worker_generator.manual_seed(int(seed))
        kwargs["generator"] = worker_generator
    return kwargs


def _prepare_loaders(  # noqa: PLR0913 - four arrays, split and loader settings
    *,
    state: np.ndarray,
    target: np.ndarray,
    mask: np.ndarray,
    target_mask: np.ndarray,
    val_split: float,
    batch_size: int,
    seed: int,
    settings: LoaderSettings,
    val_count: int | None = None,
) -> tuple[DataLoader, DataLoader]:
    """Create train/val dataloaders from numpy arrays.

    With ``val_count`` the last ``val_count`` rows are the validation set (a separate
    whole-episode dataset appended by the caller) and every other row trains.
    """
    n = state.shape[0]
    if val_count is not None:
        if not 0 < int(val_count) < n:
            raise ValueError("validation dataset must be nonempty and leave training rows")
        train_idx = np.arange(n - int(val_count))
        val_idx = np.arange(n - int(val_count), n)
    else:
        rng = np.random.default_rng(seed)
        idx = np.arange(n)
        rng.shuffle(idx)

        val_n = int(max(1, round(n * val_split)))
        val_idx = idx[:val_n]
        train_idx = idx[val_n:]
        if train_idx.size == 0:
            train_idx = val_idx

    split_sha256 = _index_split_sha256(train_idx=train_idx, val_idx=val_idx)

    def _ds(sel: np.ndarray) -> TensorDataset:
        """Build one tensor dataset slice from selected row indices.

        Returns:
            TensorDataset: Dataset containing state, target, mask, and target mask tensors.
        """
        return TensorDataset(
            torch.from_numpy(state[sel]).float(),
            torch.from_numpy(target[sel]).float(),
            torch.from_numpy(mask[sel]).float(),
            torch.from_numpy(target_mask[sel]).float(),
        )

    sampler_generator = torch.Generator()
    sampler_generator.manual_seed(int(seed))
    train_sampler = _RecordingRandomSampler(_ds(train_idx), generator=sampler_generator)
    train_loader = DataLoader(
        train_sampler.data_source,
        sampler=train_sampler,
        drop_last=False,
        **_dataloader_kwargs(batch_size=batch_size, settings=settings, seed=seed),
    )
    val_loader = DataLoader(
        _ds(val_idx),
        shuffle=False,
        drop_last=False,
        **_dataloader_kwargs(batch_size=batch_size, settings=settings, seed=seed),
    )
    train_loader._robot_sf_split_sha256 = split_sha256
    val_loader._robot_sf_split_sha256 = split_sha256
    return train_loader, val_loader


def _load_validation_dataset(
    path: Path,
    *,
    supervision: dict | None,
    feature_schema: dict,
    allow_legacy: bool,
    shape: tuple[int, ...],
    horizon: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load a whole-episode validation dataset that matches the training contract.

    Returns:
        ``(state, target, mask, target_mask)`` arrays.
    """
    with np.load(path) as raw:
        val_supervision = validate_supervision_metadata(
            raw, path=Path(path), allow_legacy=allow_legacy
        )
        if val_supervision != supervision:
            raise ValueError(
                f"validation dataset {path} has a different supervision contract than training"
            )
        if _load_feature_schema_metadata(Path(path), raw) != feature_schema:
            raise ValueError(f"validation dataset {path} has a different feature schema")
        arrays = (
            np.asarray(raw["state"], dtype=np.float32),
            np.asarray(raw["target"], dtype=np.float32),
            np.asarray(raw["mask"], dtype=np.float32),
            np.asarray(raw["target_mask"], dtype=np.float32),
        )
    if arrays[0].shape[1:] != shape or arrays[1].shape[2] != horizon:
        raise ValueError(f"validation dataset {path} has different agent, feature or horizon size")
    return arrays


def _run_epoch(
    *,
    model: PredictiveTrajectoryModel,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer | None,
    device: torch.device,
    non_blocking: bool = False,
    scaler: torch.amp.GradScaler | None = None,
) -> tuple[float, float, float]:
    """Run one train/eval epoch and return ``(loss, ade, fde)``.

    ``non_blocking`` is forwarded to every host-to-device batch transfer. It
    must be ``True`` only on the pinned-memory CUDA path; on CPU it stays
    ``False`` so transfers remain blocking and deterministic.

    When ``scaler`` is provided (AMP enabled on CUDA), the forward/loss computation runs under
    ``torch.autocast(device_type="cuda", dtype=torch.float16)`` and the backward/optimizer step
    is routed through the ``GradScaler`` (with gradient clipping applied after ``unscale_``).
    When ``scaler`` is ``None`` (AMP off or CPU), the loop is identical to the float32 path.
    """
    training = optimizer is not None
    if training:
        model.train()
    else:
        model.eval()

    losses: list[float] = []
    ade_vals: list[float] = []
    fde_vals: list[float] = []

    horizon_weights = torch.linspace(1.5, 1.0, steps=model.config.horizon_steps, device=device)
    amp_enabled = scaler is not None
    autocast_ctx = (
        torch.autocast(device_type="cuda", dtype=torch.float16) if amp_enabled else nullcontext()
    )

    for state_b, target_b, mask_b, target_mask_b in loader:
        state_b = state_b.to(device, non_blocking=non_blocking)
        target_b = target_b.to(device, non_blocking=non_blocking)
        mask_b = mask_b.to(device, non_blocking=non_blocking)
        target_mask_b = target_mask_b.to(device, non_blocking=non_blocking)

        if training:
            assert optimizer is not None
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):
            with autocast_ctx:
                out = model(state_b, mask_b)
                pred = out["future_positions"]
                loss = masked_trajectory_loss(
                    pred,
                    target_b,
                    mask_b,
                    target_mask_b,
                    horizon_weights=horizon_weights,
                )
            if training:
                if amp_enabled:
                    assert scaler is not None
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                    optimizer.step()

        ade, fde = compute_ade_fde(
            pred.detach(),
            target_b.detach(),
            mask_b.detach(),
            target_mask_b.detach(),
        )
        losses.append(float(loss.item()))
        ade_vals.append(ade)
        fde_vals.append(fde)

    return float(np.mean(losses)), float(np.mean(ade_vals)), float(np.mean(fde_vals))


def _serialize_for_wandb(value: Any) -> Any:
    """Recursively convert dataclasses/paths into W&B-serializable primitives."""
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _serialize_for_wandb(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_serialize_for_wandb(v) for v in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _init_wandb(args: argparse.Namespace, cfg: PredictiveModelConfig):
    """Initialize W&B run when enabled, otherwise return ``None``."""
    if not bool(args.wandb_enabled):
        return None
    try:
        import wandb  # type: ignore
    except Exception as exc:  # pragma: no cover - dependency/runtime dependent
        raise RuntimeError(
            "W&B logging requested, but wandb is unavailable. Install extras and retry."
        ) from exc

    output_dir = Path(args.output_dir).resolve()
    wandb_dir = output_dir / "wandb"
    wandb_dir.mkdir(parents=True, exist_ok=True)
    run_name = str(args.wandb_name).strip() or str(args.model_id)
    entity = str(args.wandb_entity).strip() or None
    tags = [str(tag) for tag in args.wandb_tags if str(tag).strip()]
    config_payload = {
        "model_id": str(args.model_id),
        "dataset": str(args.dataset),
        "output_dir": str(args.output_dir),
        "epochs": int(args.epochs),
        "batch_size": int(args.batch_size),
        "lr": float(args.lr),
        "weight_decay": float(args.weight_decay),
        "val_split": float(args.val_split),
        "seed": int(args.seed),
        "select_by_proxy": bool(args.select_by_proxy),
        "proxy_scenario_matrix": str(args.proxy_scenario_matrix)
        if args.proxy_scenario_matrix
        else "",
        "proxy_seed_manifest": str(args.proxy_seed_manifest) if args.proxy_seed_manifest else "",
        "proxy_every_epochs": int(args.proxy_every_epochs),
        "model_config": asdict(cfg),
    }
    return wandb.init(
        project=str(args.wandb_project),
        entity=entity,
        group=str(args.wandb_group),
        job_type=str(args.wandb_job_type),
        name=run_name,
        mode=str(args.wandb_mode),
        dir=str(wandb_dir),
        tags=tags,
        config=_serialize_for_wandb(config_payload),
    )


def _selection_decision(
    *,
    select_by_proxy: bool,
    best: dict[str, float],
    best_proxy: dict[str, float] | None,
) -> dict[str, Any]:
    """Build deterministic checkpoint-selection metadata."""
    if bool(select_by_proxy) and best_proxy is not None:
        return {
            "selection_mode": "proxy",
            "selected_checkpoint_reason": (
                "Selected by proxy campaign ranking: success_rate, then mean_min_distance, "
                "then validation loss."
            ),
            "selected_epoch": int(best["epoch"]),
            "proxy_metrics": dict(best_proxy),
            "validation_metrics": {
                "val_loss": float(best["val_loss"]),
                "val_ade": float(best["val_ade"]),
                "val_fde": float(best["val_fde"]),
            },
        }
    return {
        "selection_mode": "val_loss",
        "selected_checkpoint_reason": "Selected by minimum validation loss.",
        "selected_epoch": int(best["epoch"]),
        "proxy_metrics": None,
        "validation_metrics": {
            "val_loss": float(best["val_loss"]),
            "val_ade": float(best["val_ade"]),
            "val_fde": float(best["val_fde"]),
        },
    }


def _should_update_val_loss_best(
    *,
    select_by_proxy: bool,
    proxy_selected: bool,
    val_loss: float,
    best_val_loss: float,
) -> bool:
    """Return whether the val-loss path should replace the current best checkpoint."""
    if bool(select_by_proxy) and bool(proxy_selected):
        return False
    return float(val_loss) < float(best_val_loss)


def _register_model_entry(
    *,
    model_id: str,
    checkpoint_path: Path,
    dataset: Path,
    summary_path: Path,
    selection: dict[str, Any],
    registry_wandb_provenance: dict[str, str] | None = None,
    replacement_model_id: str | None = None,
) -> None:
    """Upsert registry metadata for a promoted predictive checkpoint."""
    rel_checkpoint = checkpoint_path
    try:
        rel_checkpoint = checkpoint_path.relative_to(Path.cwd())
    except ValueError:
        rel_checkpoint = checkpoint_path

    portable_provenance: dict[str, str] = {}
    if isinstance(registry_wandb_provenance, dict):
        candidate_provenance = {
            key: str(registry_wandb_provenance.get(key, "") or "").strip()
            for key in (
                "wandb_run_id",
                "wandb_run_path",
                "wandb_entity",
                "wandb_project",
                "wandb_file",
            )
        }
        has_run_path = bool(candidate_provenance.get("wandb_run_path"))
        has_split_ids = all(
            candidate_provenance.get(key)
            for key in ("wandb_entity", "wandb_project", "wandb_run_id")
        )
        if has_run_path or has_split_ids:
            candidate_provenance["wandb_file"] = (
                candidate_provenance.get("wandb_file") or "model.zip"
            )
            portable_provenance = candidate_provenance
    local_only = not portable_provenance

    upsert_registry_entry(
        {
            "model_id": model_id,
            "display_name": f"Predictive planner model ({model_id})",
            "local_path": str(rel_checkpoint),
            "config_path": "",
            "commit": _git_commit(),
            "wandb_run_id": portable_provenance.get("wandb_run_id", ""),
            "wandb_run_path": portable_provenance.get("wandb_run_path", ""),
            "wandb_entity": portable_provenance.get("wandb_entity", ""),
            "wandb_project": portable_provenance.get("wandb_project", ""),
            "wandb_file": portable_provenance.get("wandb_file", ""),
            "local_only": local_only,
            "replacement_model_id": str(replacement_model_id or ""),
            "tags": ["predictive", "rgl", "planner", "trajectory", "benchmark-reset-v2"],
            "notes": [
                f"Dataset: {dataset}",
                f"Training summary: {summary_path}",
                f"Selection mode: {selection.get('selection_mode', 'unknown')}",
                (
                    "Portable W&B provenance recorded in registry."
                    if portable_provenance
                    else "Local-only registry entry; portable W&B provenance not recorded."
                ),
                "Promoted by scripts/training/train_predictive_planner.py",
            ],
        }
    )


def _dataset_manifest_path(dataset_path: Path) -> Path:
    """Return the expected dataset-manifest path for a generated NPZ dataset."""
    return dataset_path.with_suffix(dataset_path.suffix + ".manifest.json")


def _load_feature_schema_metadata(
    dataset_path: Path, raw: np.lib.npyio.NpzFile
) -> dict[str, object]:
    """Load predictive feature-schema metadata from NPZ or sibling manifest."""
    if "feature_schema_json" in raw:
        raw_value = raw["feature_schema_json"]
        text = str(raw_value.item() if getattr(raw_value, "shape", ()) == () else raw_value)
        payload = json.loads(text)
        if isinstance(payload, dict):
            return payload
    manifest_path = _dataset_manifest_path(dataset_path)
    if manifest_path.exists():
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        if isinstance(payload, dict) and isinstance(payload.get("feature_schema"), dict):
            return dict(payload["feature_schema"])
    return infer_predictive_feature_schema(int(raw["state"].shape[2]))


def _source_dataset_ids(dataset_path: Path) -> list[str]:
    """Resolve dataset provenance ids from the sibling manifest when available."""
    manifest_path = _dataset_manifest_path(dataset_path)
    if manifest_path.exists():
        try:
            payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("Failed to parse dataset manifest {}: {}", manifest_path, exc)
        else:
            if not isinstance(payload, dict):
                logger.warning(
                    "Dataset manifest {} must be a JSON object, got {}",
                    manifest_path,
                    type(payload).__name__,
                )
                return [f"{_TRAINING_FAMILY}:{dataset_path.stem}"]
            dataset_id = str(payload.get("dataset_id", "")).strip()
            if dataset_id:
                return [f"{_TRAINING_FAMILY}:{dataset_id}"]
            logger.warning("Dataset manifest {} is missing dataset_id", manifest_path)
    else:
        logger.warning("Dataset manifest missing next to dataset: {}", manifest_path)
    return [f"{_TRAINING_FAMILY}:{dataset_path.stem}"]


def _summary_path_candidates(
    summary: dict[str, object],
    *keys: str,
    summary_path: Path | None = None,
) -> list[Path]:
    """Return normalized path candidates from top-level summary keys and nested selection fields."""
    candidates: list[Path] = []
    selection = summary.get("selection", {})
    nested = selection if isinstance(selection, dict) else {}
    base_dir = summary_path.parent.resolve() if summary_path is not None else None
    for key in keys:
        for value in (summary.get(key), nested.get(key)):
            text = str(value or "").strip()
            if text:
                path = Path(text)
                if not path.is_absolute() and base_dir is not None:
                    path = (base_dir / path).resolve()
                else:
                    path = path.resolve()
                candidates.append(path)
    return candidates


def _validate_checkpoint_registration_inputs(
    *,
    summary: dict[str, object],
    checkpoint_path: Path,
    dataset_path: Path,
    model_id: str,
    summary_path: Path | None = None,
) -> None:
    """Ensure checkpoint-only registration matches the training summary provenance."""
    summary_checkpoints = _summary_path_candidates(
        summary,
        "checkpoint",
        "checkpoint_path",
        summary_path=summary_path,
    )
    if not summary_checkpoints:
        raise RuntimeError("Training summary missing checkpoint provenance for registration.")
    if checkpoint_path.resolve() not in summary_checkpoints:
        raise RuntimeError(
            "Checkpoint does not match training summary provenance: "
            f"{checkpoint_path} not in {summary_checkpoints}"
        )

    summary_datasets = _summary_path_candidates(summary, "dataset", summary_path=summary_path)
    if not summary_datasets:
        raise RuntimeError("Training summary missing dataset provenance for registration.")
    if dataset_path.resolve() not in summary_datasets:
        raise RuntimeError(
            "Dataset does not match training summary provenance: "
            f"{dataset_path} not in {summary_datasets}"
        )

    selection = summary.get("selection", {})
    selection_dict = selection if isinstance(selection, dict) else {}
    summary_model_id = str(summary.get("model_id") or selection_dict.get("model_id") or "").strip()
    if not summary_model_id:
        raise RuntimeError("Training summary missing model_id provenance for registration.")
    if summary_model_id != model_id:
        raise RuntimeError(
            f"Model id does not match training summary provenance: {model_id} != {summary_model_id}"
        )


def main(argv: list[str] | None = None) -> int:  # noqa: C901, PLR0912, PLR0915
    """Train predictive trajectory model and persist checkpoint + metrics."""
    args = parse_args(argv)

    if args.checkpoint_only_register is not None:
        if args.training_summary is None:
            raise ValueError("--training-summary is required with --checkpoint-only-register")
        if not bool(args.register_model):
            raise ValueError("--register-model is required with --checkpoint-only-register")
        if not args.checkpoint_only_register.exists():
            raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint_only_register}")
        if not args.training_summary.exists():
            raise FileNotFoundError(f"Training summary not found: {args.training_summary}")
        if not args.dataset.exists():
            raise FileNotFoundError(f"Dataset not found: {args.dataset}")
        with np.load(args.dataset) as registration_data:
            registration_supervision = validate_supervision_metadata(
                registration_data,
                path=Path(args.dataset),
                allow_legacy=bool(args.allow_legacy_supervision),
            )
        summary = json.loads(args.training_summary.read_text(encoding="utf-8"))
        if not isinstance(summary, dict):
            raise TypeError(f"Expected JSON object at {args.training_summary}")
        if summary.get("supervision_metadata") != registration_supervision:
            raise ValueError("Registration summary supervision does not match dataset contract")
        _validate_checkpoint_registration_inputs(
            summary=summary,
            checkpoint_path=args.checkpoint_only_register,
            dataset_path=args.dataset,
            model_id=str(args.model_id),
            summary_path=args.training_summary,
        )
        gates = summary.get("quality_gates", {})
        if not isinstance(gates, dict) or not bool(gates.get("pass_all", False)):
            raise RuntimeError("Refusing to register predictive model with failing training gates.")
        selection = summary.get("selection", {})
        if not isinstance(selection, dict):
            selection = {}
        registry_wandb_provenance = summary.get("registry_wandb_provenance")
        if not isinstance(registry_wandb_provenance, dict):
            registry_wandb_provenance = None
        replacement_model_id = summary.get("replacement_model_id")
        if replacement_model_id is not None:
            replacement_model_id = str(replacement_model_id)
        _register_model_entry(
            model_id=str(args.model_id),
            checkpoint_path=args.checkpoint_only_register,
            dataset=args.dataset,
            summary_path=args.training_summary,
            selection=selection,
            registry_wandb_provenance=registry_wandb_provenance,
            replacement_model_id=replacement_model_id,
        )
        print(
            json.dumps(
                {
                    "status": "ok",
                    "return_code": 0,
                    "model_id": str(args.model_id),
                    "checkpoint": str(args.checkpoint_only_register),
                }
            )
        )
        return 0

    if not args.dataset.exists():
        raise FileNotFoundError(f"Dataset not found: {args.dataset}")

    started_at_utc = datetime.now(UTC)

    common.set_global_seed(args.seed)

    raw = np.load(args.dataset)
    supervision = validate_supervision_metadata(
        raw,
        path=Path(args.dataset),
        allow_legacy=bool(args.allow_legacy_supervision),
    )
    state = np.asarray(raw["state"], dtype=np.float32)
    target = np.asarray(raw["target"], dtype=np.float32)
    mask = np.asarray(raw["mask"], dtype=np.float32)
    target_mask = (
        np.asarray(raw["target_mask"], dtype=np.float32)
        if "target_mask" in raw
        else np.repeat(mask[:, :, None], target.shape[2], axis=2).astype(np.float32)
    )

    if state.ndim != 3 or state.shape[-1] < 4:
        raise ValueError("Expected state shape (N, max_agents, F) with F >= 4")
    if target.ndim != 4 or target.shape[-1] != 2:
        raise ValueError("Expected target shape (N, max_agents, horizon, 2)")
    feature_schema = _load_feature_schema_metadata(Path(args.dataset), raw)
    expected_schema_name = str(args.model_family).strip() or str(feature_schema.get("name", ""))
    if expected_schema_name:
        validate_predictive_feature_schema_metadata(
            feature_schema,
            input_dim=int(state.shape[2]),
            expected_schema_name=expected_schema_name,
        )

    diagnostics = _dataset_diagnostics(
        state=state,
        target=target,
        mask=mask,
        target_mask=target_mask,
    )
    diagnostics_path = args.output_dir / "dataset_diagnostics.json"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    diagnostics_path.write_text(json.dumps(diagnostics, indent=2), encoding="utf-8")
    if diagnostics["warnings"]:
        logger.warning("Dataset diagnostics warnings: {}", diagnostics["warnings"])
    if diagnostics["is_degenerate"] and not bool(args.allow_degenerate_dataset):
        raise RuntimeError(
            "Dataset diagnostics flagged degeneracy: "
            f"{diagnostics['fail_reasons']}. "
            "Pass --allow-degenerate-dataset to bypass for debugging only."
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loader_settings = _resolve_loader_settings(
        num_workers=int(args.num_workers),
        pin_memory=bool(args.pin_memory),
        persistent_workers=bool(args.persistent_workers),
        prefetch_factor=int(args.prefetch_factor),
        device=device,
    )

    val_count: int | None = None
    validation: dict[str, object] = {"mode": "random_window_split", "val_split": args.val_split}
    loader_arrays = (state, target, mask, target_mask)
    if args.val_dataset is not None:
        val_arrays = _load_validation_dataset(
            args.val_dataset,
            supervision=supervision,
            feature_schema=feature_schema,
            allow_legacy=bool(args.allow_legacy_supervision),
            shape=tuple(state.shape[1:]),
            horizon=int(target.shape[2]),
        )
        val_count = int(val_arrays[0].shape[0])
        validation = {
            "mode": "dataset",
            "dataset": str(args.val_dataset),
            "num_samples": val_count,
        }
        loader_arrays = tuple(
            np.concatenate([train_part, val_part], axis=0)
            for train_part, val_part in zip(loader_arrays, val_arrays, strict=True)
        )
    train_loader, val_loader = _prepare_loaders(
        state=loader_arrays[0],
        target=loader_arrays[1],
        mask=loader_arrays[2],
        target_mask=loader_arrays[3],
        val_split=float(args.val_split),
        batch_size=int(args.batch_size),
        seed=int(args.seed),
        settings=loader_settings,
        val_count=val_count,
    )

    cfg = PredictiveModelConfig(
        max_agents=int(state.shape[1]),
        horizon_steps=int(target.shape[2]),
        input_dim=int(state.shape[2]),
        hidden_dim=int(args.hidden_dim),
        message_passing_steps=int(args.message_passing_steps),
        feature_schema_name=str(feature_schema["name"]),
        velocity_residual=bool(args.velocity_residual),
        residual_dt=float(args.residual_dt),
    )

    model = PredictiveTrajectoryModel(cfg).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(args.lr),
        weight_decay=float(args.weight_decay),
    )

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    use_amp = _resolve_amp_enabled(requested=bool(args.amp), device=device)
    scaler = torch.amp.GradScaler("cuda") if use_amp else None
    if use_amp:
        logger.info("Mixed-precision (AMP) training enabled on CUDA with float16 autocast.")
    elif bool(args.amp):
        logger.warning(
            "AMP requested via --amp but CUDA is unavailable; falling back to the float32 path.",
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = args.output_dir / "predictive_model.pt"
    wandb_run = _init_wandb(args, cfg)
    history: list[dict[str, float]] = []
    proxy_history: list[dict[str, float | str]] = []
    best = {
        "val_loss": float("inf"),
        "val_ade": float("inf"),
        "val_fde": float("inf"),
        "epoch": -1,
    }
    best_proxy: dict[str, float] | None = None
    proxy_selected = False
    proxy_enabled = args.proxy_scenario_matrix is not None and int(args.proxy_every_epochs) > 0
    patience = int(args.early_stop_patience)
    early_stopping = {"patience": patience, "stopped": False, "stopped_after_epoch": None}

    for epoch in range(1, int(args.epochs) + 1):
        train_started = time.perf_counter()
        train_loss, train_ade, train_fde = _run_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            device=device,
            non_blocking=loader_settings.non_blocking,
            scaler=scaler,
        )
        train_order_sha256 = _loader_train_order_sha256(train_loader)
        train_runtime_sec = float(time.perf_counter() - train_started)
        val_started = time.perf_counter()
        val_loss, val_ade, val_fde = _run_epoch(
            model=model,
            loader=val_loader,
            optimizer=None,
            device=device,
            non_blocking=loader_settings.non_blocking,
            scaler=scaler,
        )
        val_runtime_sec = float(time.perf_counter() - val_started)

        row = {
            "epoch": float(epoch),
            "train_loss": train_loss,
            "train_ade": train_ade,
            "train_fde": train_fde,
            "val_loss": val_loss,
            "val_ade": val_ade,
            "val_fde": val_fde,
            "train_runtime_sec": train_runtime_sec,
            "val_runtime_sec": val_runtime_sec,
            "train_steps": float(len(train_loader)),
            "val_steps": float(len(val_loader)),
            "train_examples": float(len(train_loader.dataset)),
            "val_examples": float(len(val_loader.dataset)),
            "train_order_sha256": train_order_sha256,
        }
        history.append(row)

        if _should_update_val_loss_best(
            select_by_proxy=bool(args.select_by_proxy),
            proxy_selected=proxy_selected,
            val_loss=val_loss,
            best_val_loss=float(best["val_loss"]),
        ):
            best = {
                "val_loss": val_loss,
                "val_ade": val_ade,
                "val_fde": val_fde,
                "epoch": int(epoch),
            }
            save_predictive_checkpoint(
                checkpoint_path,
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                metrics={
                    "val_loss": val_loss,
                    "val_ade": val_ade,
                    "val_fde": val_fde,
                },
                extra={
                    "dataset": str(args.dataset),
                    "model_id": args.model_id,
                    "selection_mode": "val_loss_fallback"
                    if bool(args.select_by_proxy)
                    else "val_loss",
                    "feature_schema": feature_schema,
                },
                feature_schema_metadata=feature_schema,
            )
        logger.info(
            "epoch={} train_loss={:.4f} val_loss={:.4f} val_ade={:.3f} val_fde={:.3f}",
            epoch,
            train_loss,
            val_loss,
            val_ade,
            val_fde,
        )
        if wandb_run is not None:
            wandb_run.log(
                {
                    "epoch": int(epoch),
                    "train/loss": float(train_loss),
                    "train/ade": float(train_ade),
                    "train/fde": float(train_fde),
                    "val/loss": float(val_loss),
                    "val/ade": float(val_ade),
                    "val/fde": float(val_fde),
                    "best/val_loss": float(best["val_loss"]),
                    "best/val_ade": float(best["val_ade"]),
                    "best/val_fde": float(best["val_fde"]),
                },
                step=int(epoch),
            )

        if proxy_enabled and epoch % int(args.proxy_every_epochs) == 0:
            epoch_ckpt_dir = args.output_dir / "proxy_checkpoints"
            epoch_ckpt_dir.mkdir(parents=True, exist_ok=True)
            epoch_ckpt = epoch_ckpt_dir / f"epoch_{epoch:04d}.pt"
            save_predictive_checkpoint(
                epoch_ckpt,
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                metrics={
                    "val_loss": val_loss,
                    "val_ade": val_ade,
                    "val_fde": val_fde,
                },
                extra={
                    "dataset": str(args.dataset),
                    "model_id": args.model_id,
                    "feature_schema": feature_schema,
                },
                feature_schema_metadata=feature_schema,
            )
            try:
                proxy_metrics = _run_proxy_eval(checkpoint_path=epoch_ckpt, args=args, epoch=epoch)
            except Exception as exc:
                logger.exception(
                    "Proxy evaluation failed at epoch={} checkpoint={}",
                    epoch,
                    epoch_ckpt,
                )
                if bool(args.select_by_proxy):
                    raise RuntimeError(
                        "Proxy evaluation is required when --select-by-proxy is enabled; "
                        f"failed at epoch={epoch} checkpoint={epoch_ckpt}: {exc}"
                    ) from exc
                continue
            proxy_metrics["val_loss"] = float(val_loss)
            proxy_metrics["val_ade"] = float(val_ade)
            proxy_metrics["val_fde"] = float(val_fde)
            proxy_history.append(proxy_metrics)
            logger.info(
                "proxy epoch={} success_rate={:.3f} mean_min_distance={:.3f}",
                epoch,
                proxy_metrics["success_rate"],
                proxy_metrics["mean_min_distance"],
            )
            if wandb_run is not None:
                wandb_run.log(
                    {
                        "epoch": int(epoch),
                        "proxy/success_rate": float(proxy_metrics["success_rate"]),
                        "proxy/mean_min_distance": float(proxy_metrics["mean_min_distance"]),
                        "proxy/episodes": float(proxy_metrics["episodes"]),
                    },
                    step=int(epoch),
                )
            if bool(args.select_by_proxy) and _proxy_better(proxy_metrics, best_proxy):
                best_proxy = {
                    "success_rate": float(proxy_metrics["success_rate"]),
                    "mean_min_distance": float(proxy_metrics["mean_min_distance"]),
                    "val_loss": float(val_loss),
                    "epoch": float(epoch),
                }
                proxy_selected = True
                best = {
                    "val_loss": val_loss,
                    "val_ade": val_ade,
                    "val_fde": val_fde,
                    "epoch": int(epoch),
                }
                save_predictive_checkpoint(
                    checkpoint_path,
                    model=model,
                    optimizer=optimizer,
                    epoch=epoch,
                    metrics={
                        "val_loss": val_loss,
                        "val_ade": val_ade,
                        "val_fde": val_fde,
                        "proxy_success_rate": float(proxy_metrics["success_rate"]),
                        "proxy_mean_min_distance": float(proxy_metrics["mean_min_distance"]),
                    },
                    extra={
                        "dataset": str(args.dataset),
                        "model_id": args.model_id,
                        "selection_mode": "proxy",
                        "feature_schema": feature_schema,
                    },
                    feature_schema_metadata=feature_schema,
                )
        if patience > 0 and epoch - int(best["epoch"]) >= patience:
            early_stopping.update(stopped=True, stopped_after_epoch=int(epoch))
            logger.info(
                "Early stopping after epoch {}: no lower validation loss since epoch {}",
                epoch,
                best["epoch"],
            )
            break

    if not checkpoint_path.exists():
        save_predictive_checkpoint(
            checkpoint_path,
            model=model,
            optimizer=optimizer,
            epoch=int(best["epoch"]) if best["epoch"] >= 0 else int(args.epochs),
            metrics={
                "val_loss": float(best["val_loss"]),
                "val_ade": float(best["val_ade"]),
                "val_fde": float(best["val_fde"]),
            },
            extra={
                "dataset": str(args.dataset),
                "model_id": args.model_id,
                "selection_mode": "post_train_fallback",
                "feature_schema": feature_schema,
            },
            feature_schema_metadata=feature_schema,
        )

    gates = {
        "max_val_ade": float(args.max_val_ade),
        "max_val_fde": float(args.max_val_fde),
        "pass_val_ade": bool(best["val_ade"] <= float(args.max_val_ade)),
        "pass_val_fde": bool(best["val_fde"] <= float(args.max_val_fde)),
    }
    gates["pass_all"] = bool(gates["pass_val_ade"] and gates["pass_val_fde"])
    selection = _selection_decision(
        select_by_proxy=bool(args.select_by_proxy),
        best=best,
        best_proxy=best_proxy,
    )

    finished_at_utc = datetime.now(UTC)
    total_runtime_sec = float((finished_at_utc - started_at_utc).total_seconds())
    peak_cuda_memory_allocated_bytes = (
        int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else None
    )
    peak_cuda_memory_reserved_bytes = (
        int(torch.cuda.max_memory_reserved(device)) if device.type == "cuda" else None
    )

    summary = {
        "contract_version": _CONTRACT_VERSION,
        "training_family": _TRAINING_FAMILY,
        "artifact_role": "predictive_training_summary",
        "generated_at": finished_at_utc.isoformat(),
        "started_at_utc": started_at_utc.isoformat(),
        "finished_at_utc": finished_at_utc.isoformat(),
        "total_runtime_sec": total_runtime_sec,
        "peak_cuda_memory_allocated_bytes": peak_cuda_memory_allocated_bytes,
        "peak_cuda_memory_reserved_bytes": peak_cuda_memory_reserved_bytes,
        "model_id": args.model_id,
        "dataset": str(args.dataset),
        "supervision_metadata": supervision,
        "supervision_status": "identity_corrected" if supervision else "legacy_unverified",
        "checkpoint": str(checkpoint_path),
        "split_sha256": _loader_split_sha256(train_loader),
        "device": str(device),
        "data_loader": loader_settings.as_manifest(),
        "amp": {
            "enabled": use_amp,
            "requested": bool(args.amp),
            "dtype": "float16" if use_amp else None,
        },
        "config": asdict(cfg),
        "feature_schema": feature_schema,
        "best": best,
        "best_checkpoint": {
            "path": str(checkpoint_path),
            "epoch": int(best["epoch"]),
        },
        "quality_gates": gates,
        "epochs": int(args.epochs),
        "batch_size": int(args.batch_size),
        "learning_rate": float(args.lr),
        "weight_decay": float(args.weight_decay),
        "val_split": float(args.val_split),
        "validation": validation,
        "early_stopping": early_stopping,
        "seed": int(args.seed),
        "optimizer": {
            "class": "torch.optim.AdamW",
            "learning_rate": float(args.lr),
            "weight_decay": float(args.weight_decay),
        },
        "objective": {"name": "masked_trajectory_loss"},
        "git_commit": _git_commit(),
        "selection_mode": selection["selection_mode"],
        "selection": selection,
        "selected_checkpoint_reason": selection["selected_checkpoint_reason"],
        "source_dataset_ids": _source_dataset_ids(Path(args.dataset)),
        "proxy": {
            "enabled": bool(proxy_enabled),
            "scenario_matrix": str(args.proxy_scenario_matrix)
            if args.proxy_scenario_matrix
            else "",
            "seed_manifest": str(args.proxy_seed_manifest) if args.proxy_seed_manifest else "",
            "every_epochs": int(args.proxy_every_epochs),
            "horizon": int(args.proxy_horizon),
            "dt": float(args.proxy_dt),
            "workers": int(args.proxy_workers),
            "history": proxy_history,
            "best_proxy": best_proxy,
        },
        "dataset_stats": {
            "num_samples": int(state.shape[0]),
            "active_agent_ratio": float(np.mean(mask)),
            "active_target_ratio": float(np.mean(target_mask)),
        },
        "dataset_diagnostics_path": str(diagnostics_path),
        "dataset_diagnostics": diagnostics,
        "wandb": (
            {
                "run_id": str(getattr(wandb_run, "id", "") or ""),
                "run_path": "/".join(getattr(wandb_run, "path", []) or ()),
                "entity": str(getattr(wandb_run, "entity", "") or ""),
                "project": str(getattr(wandb_run, "project", "") or ""),
                "name": str(getattr(wandb_run, "name", "") or ""),
                "job_type": str(getattr(wandb_run, "job_type", "") or ""),
            }
            if wandb_run is not None
            else None
        ),
        "registry_wandb_provenance": None,
        "replacement_model_id": None,
        "history": history,
    }

    summary_path = args.output_dir / "training_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info("Saved training summary to {}", summary_path)
    if wandb_run is not None:
        wandb_run.summary["training_summary_path"] = str(summary_path)
        wandb_run.summary["dataset_diagnostics_path"] = str(diagnostics_path)
        wandb_run.summary["dataset_is_degenerate"] = bool(diagnostics["is_degenerate"])
        wandb_run.summary["checkpoint_path"] = str(checkpoint_path)
        wandb_run.summary["best_epoch"] = int(best["epoch"])
        wandb_run.summary["best_val_loss"] = float(best["val_loss"])
        wandb_run.summary["best_val_ade"] = float(best["val_ade"])
        wandb_run.summary["best_val_fde"] = float(best["val_fde"])
        wandb_run.summary["quality_gate_pass"] = bool(gates["pass_all"])

    if not gates["pass_all"]:
        logger.error("Quality gates failed: {}", gates)
        if wandb_run is not None:
            wandb_run.finish(exit_code=2)
        return 2
    logger.success("Quality gates passed: {}", gates)
    if bool(args.register_model):
        _register_model_entry(
            model_id=str(args.model_id),
            checkpoint_path=checkpoint_path,
            dataset=args.dataset,
            summary_path=summary_path,
            selection=selection,
        )
        logger.info("Updated model registry entry '{}'", args.model_id)
    if wandb_run is not None:
        wandb_run.finish()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
