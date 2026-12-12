"""PPO rollout buffer that keeps dict observations in one contiguous store.

Stable-Baselines3's ``DictRolloutBuffer`` allocates new observation arrays for every rollout,
copies each observation twice when it is added, and copies the whole observation store once
more (``swap_and_flatten``) before the first minibatch. Each minibatch is then gathered into a
new array and copied again into a tensor. With the occupancy-grid observation
(3 x 160 x 160 float32 per step) the store holds about 11 GB per rollout of 36 864 steps, so
these copies cost memory and a large share of every PPO update.

``ContiguousDictRolloutBuffer`` returns the same minibatches, value for value and in the same
order, with fewer copies:

- the observation store is allocated once and reused by every rollout;
- an observation is written once, straight into its slot;
- minibatches are gathered from the store in its collection layout, so the store is never
  flattened into a second copy;
- with a CUDA policy, the store either lives on the GPU (the gather is a GPU index) or stays on
  the host and is gathered into reused pinned memory before one transfer.

The random minibatch order still comes from ``np.random.permutation`` exactly as in SB3, so the
global random state advances identically and training is unchanged.

Placement is set by the ``ROBOT_SF_PPO_ROLLOUT_STORAGE`` environment variable:
``auto`` (default) keeps observations on the GPU when its free memory holds the store plus a
reserve, else on the host; ``host`` and ``device`` force one placement; ``sb3`` keeps SB3's own
buffer unchanged.
"""

from __future__ import annotations

import math
import os
from typing import TYPE_CHECKING, Any

import numpy as np
import torch as th
from gymnasium import spaces
from loguru import logger
from stable_baselines3.common.buffers import BaseBuffer, DictRolloutBuffer
from stable_baselines3.common.type_aliases import DictRolloutBufferSamples

if TYPE_CHECKING:
    from collections.abc import Generator

    from stable_baselines3.common.vec_env import VecNormalize

ROLLOUT_STORAGE_ENV = "ROBOT_SF_PPO_ROLLOUT_STORAGE"
_STORAGE_CHOICES = ("auto", "host", "device", "sb3")
# GPU memory left free for the policy, optimizer and evaluation after placing the store there.
_DEVICE_RESERVE_BYTES = 4 * 2**30


def _free_device_bytes(device: th.device) -> int:
    """Return the free memory of a CUDA device in bytes."""
    free, _total = th.cuda.mem_get_info(device)
    return int(free)


def resolve_observation_storage(requested: str, device: th.device, *, needed_bytes: int) -> str:
    """Decide where the observation store lives.

    Args:
        requested: ``auto``, ``host`` or ``device``.
        device: Device of the policy that consumes the minibatches.
        needed_bytes: Size of the observation store.

    Returns:
        ``device`` to keep the store on the policy's CUDA device, else ``host``.
    """
    if requested not in ("auto", "host", "device"):
        raise ValueError(f"observation storage must be auto, host or device, got {requested!r}")
    if device.type != "cuda":
        return "host"
    if requested != "auto":
        return requested
    reserve = max(_DEVICE_RESERVE_BYTES, needed_bytes // 4)
    return "device" if _free_device_bytes(device) >= needed_bytes + reserve else "host"


class ContiguousDictRolloutBuffer(DictRolloutBuffer):
    """``DictRolloutBuffer`` with one reused observation store and fewer copies.

    See the module docstring for the copies it removes. Only the observations change storage;
    actions, values, log-probabilities, advantages and returns follow SB3 unchanged.
    """

    def __init__(
        self,
        buffer_size: int,
        observation_space: spaces.Dict,
        action_space: spaces.Space,
        device: th.device | str = "auto",
        gae_lambda: float = 1,
        gamma: float = 0.99,
        n_envs: int = 1,
        observation_storage: str = "auto",
    ) -> None:
        """Create the buffer; the observation store is allocated by the first ``reset``."""
        self._observation_storage_request = observation_storage
        self._observation_store: dict[str, Any] | None = None
        self._staging: dict[str, list[list[Any]]] = {}
        self._staging_turn: dict[str, int] = {}
        self.observation_storage = "host"
        super().__init__(
            buffer_size,
            observation_space,
            action_space,
            device=device,
            gae_lambda=gae_lambda,
            gamma=gamma,
            n_envs=n_envs,
        )

    def _allocate_observation_store(self) -> dict[str, Any]:
        """Allocate the observation store once, on the host or on the policy's device.

        Returns:
            Mapping of observation key to its ``(buffer_size, n_envs, *shape)`` array or tensor.
        """
        shapes = {
            key: (self.buffer_size, self.n_envs, *shape) for key, shape in self.obs_shape.items()
        }
        dtypes = {key: np.dtype(self.observation_space[key].dtype) for key in shapes}
        needed = sum(math.prod(shapes[key]) * dtypes[key].itemsize for key in shapes)
        self.observation_storage = resolve_observation_storage(
            self._observation_storage_request, self.device, needed_bytes=needed
        )
        logger.info(
            "PPO rollout observations: {:.2f} GiB stored on {} (policy device {})",
            needed / 2**30,
            self.observation_storage,
            self.device,
        )
        if self.observation_storage == "device":
            return {
                key: th.zeros(
                    shapes[key],
                    dtype=th.from_numpy(np.empty(0, dtype=dtypes[key])).dtype,
                    device=self.device,
                )
                for key in shapes
            }
        return {key: np.zeros(shapes[key], dtype=dtypes[key]) for key in shapes}

    def reset(self) -> None:
        """Start a new rollout, reusing the observation store of the previous one.

        Every slot is overwritten before ``get`` may read it (``get`` requires a full buffer),
        so the store is not cleared.
        """
        if self._observation_store is None:
            self._observation_store = self._allocate_observation_store()
        self.observations = self._observation_store
        self.actions = np.zeros(
            (self.buffer_size, self.n_envs, self.action_dim), dtype=self.action_space.dtype
        )
        self.rewards = np.zeros((self.buffer_size, self.n_envs), dtype=np.float32)
        self.returns = np.zeros((self.buffer_size, self.n_envs), dtype=np.float32)
        self.episode_starts = np.zeros((self.buffer_size, self.n_envs), dtype=np.float32)
        self.values = np.zeros((self.buffer_size, self.n_envs), dtype=np.float32)
        self.log_probs = np.zeros((self.buffer_size, self.n_envs), dtype=np.float32)
        self.advantages = np.zeros((self.buffer_size, self.n_envs), dtype=np.float32)
        self.generator_ready = False
        BaseBuffer.reset(self)

    def add(  # type: ignore[override]
        self,
        obs: dict[str, np.ndarray],
        action: np.ndarray,
        reward: np.ndarray,
        episode_start: np.ndarray,
        value: th.Tensor,
        log_prob: th.Tensor,
    ) -> None:
        """Write one vector step; each observation is copied once, into its slot."""
        if len(log_prob.shape) == 0:
            log_prob = log_prob.reshape(-1, 1)

        for key, store in self.observations.items():
            obs_ = obs[key]
            if isinstance(self.observation_space.spaces[key], spaces.Discrete):
                obs_ = np.asarray(obs_).reshape((self.n_envs, *self.obs_shape[key]))
            if isinstance(store, th.Tensor):
                # Cast on the host with NumPy, as the host store's assignment does.
                host = np.ascontiguousarray(obs_, dtype=self.observation_space[key].dtype)
                store[self.pos].copy_(th.from_numpy(host))
            else:
                store[self.pos] = obs_

        action = action.reshape((self.n_envs, self.action_dim))
        self.actions[self.pos] = np.array(action)
        self.rewards[self.pos] = np.array(reward)
        self.episode_starts[self.pos] = np.array(episode_start)
        self.values[self.pos] = value.clone().cpu().numpy().flatten()
        self.log_probs[self.pos] = log_prob.clone().cpu().numpy()
        self.pos += 1
        if self.pos == self.buffer_size:
            self.full = True

    def get(  # type: ignore[override]
        self,
        batch_size: int | None = None,
    ) -> Generator[DictRolloutBufferSamples]:
        """Yield minibatches in the same order and with the same content as SB3."""
        if not self.full:
            raise RuntimeError("get() needs a full rollout; collect buffer_size steps first")
        indices = np.random.permutation(self.buffer_size * self.n_envs)
        if not self.generator_ready:
            for name in ("actions", "values", "log_probs", "advantages", "returns"):
                self.__dict__[name] = self.swap_and_flatten(self.__dict__[name])
            self.generator_ready = True

        if batch_size is None:
            batch_size = self.buffer_size * self.n_envs

        start_idx = 0
        while start_idx < self.buffer_size * self.n_envs:
            yield self._get_samples(indices[start_idx : start_idx + batch_size])
            start_idx += batch_size

    def _get_samples(  # type: ignore[override]
        self,
        batch_inds: np.ndarray,
        env: VecNormalize | None = None,
    ) -> DictRolloutBufferSamples:
        # SB3 numbers samples env-major (sample i is env i // buffer_size at step
        # i % buffer_size). The store keeps the collection layout (step, env), where
        # that sample is row (i % buffer_size) * n_envs + i // buffer_size.
        rows = (batch_inds % self.buffer_size) * self.n_envs + batch_inds // self.buffer_size
        return DictRolloutBufferSamples(
            observations={
                key: self._gather(key, store, rows) for key, store in self.observations.items()
            },
            actions=self.to_torch(self.actions[batch_inds].astype(np.float32, copy=False)),
            old_values=self.to_torch(self.values[batch_inds].flatten()),
            old_log_prob=self.to_torch(self.log_probs[batch_inds].flatten()),
            advantages=self.to_torch(self.advantages[batch_inds].flatten()),
            returns=self.to_torch(self.returns[batch_inds].flatten()),
        )

    def _gather(self, key: str, store: Any, rows: np.ndarray) -> th.Tensor:
        """Return the rows of one observation key as a new tensor on the policy device.

        Returns:
            Tensor of shape ``(len(rows), *obs_shape)`` that shares no memory with the store.
        """
        if isinstance(store, th.Tensor):
            flat = store.view(-1, *store.shape[2:])
            return flat.index_select(0, th.as_tensor(rows, device=self.device))
        flat = store.reshape(-1, *store.shape[2:])
        if self.device.type != "cuda":
            # Indices are in range, so mode="clip" only skips NumPy's checked, buffered path.
            return th.from_numpy(np.take(flat, rows, axis=0, mode="clip"))
        return self._gather_pinned(key, flat, rows)

    def _gather_pinned(self, key: str, flat: np.ndarray, rows: np.ndarray) -> th.Tensor:
        """Gather into reused pinned host memory and start one asynchronous transfer.

        Two pinned buffers per key alternate. Before a buffer is refilled, the transfer that
        last read it is waited for, so a pending copy never sees new data.

        Returns:
            Tensor on the policy's CUDA device.
        """
        slots = self._staging.setdefault(key, [[None, None], [None, None]])
        turn = self._staging_turn[key] = 1 - self._staging_turn.get(key, 1)
        slot = slots[turn]
        if slot[0] is None or slot[0].shape[0] < len(rows):
            slot[0] = th.empty(
                (len(rows), *flat.shape[1:]),
                dtype=th.from_numpy(flat[:0]).dtype,
                pin_memory=True,
            )
            slot[1] = None
        if slot[1] is not None:
            slot[1].synchronize()
        staged = slot[0][: len(rows)]
        np.take(flat, rows, axis=0, out=staged.numpy(), mode="clip")
        on_device = staged.to(self.device, non_blocking=True)
        done = th.cuda.Event()
        done.record()
        slot[1] = done
        return on_device


def install_contiguous_rollout_buffer(model: Any) -> None:
    """Replace a PPO model's stock ``DictRolloutBuffer`` with the contiguous buffer.

    The replacement keeps the size, environment count, device, ``gamma`` and ``gae_lambda`` of
    the stock buffer. ``rollout_buffer_class`` is left untouched, so saved checkpoints keep
    their format. Models without dict observations, or with the ``sb3`` setting of
    ``ROBOT_SF_PPO_ROLLOUT_STORAGE``, keep their buffer.
    """
    requested = os.environ.get(ROLLOUT_STORAGE_ENV, "auto").strip().lower() or "auto"
    if requested not in _STORAGE_CHOICES:
        raise ValueError(
            f"{ROLLOUT_STORAGE_ENV} must be one of {', '.join(_STORAGE_CHOICES)}, got {requested!r}"
        )
    stock = getattr(model, "rollout_buffer", None)
    if requested == "sb3" or type(stock) is not DictRolloutBuffer:
        return
    model.rollout_buffer = ContiguousDictRolloutBuffer(
        stock.buffer_size,
        stock.observation_space,
        stock.action_space,
        device=stock.device,
        gae_lambda=stock.gae_lambda,
        gamma=stock.gamma,
        n_envs=stock.n_envs,
        observation_storage=requested,
    )


__all__ = [
    "ROLLOUT_STORAGE_ENV",
    "ContiguousDictRolloutBuffer",
    "install_contiguous_rollout_buffer",
    "resolve_observation_storage",
]
