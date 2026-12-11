"""The contiguous PPO rollout buffer yields the same minibatches as SB3's DictRolloutBuffer.

The stock buffer is the oracle: both buffers receive the same rollouts, and with the same
NumPy random state every minibatch tensor must be equal in value, dtype and shape.
"""

from __future__ import annotations

import gymnasium as gym
import numpy as np
import pytest
import torch as th
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.buffers import DictRolloutBuffer

from robot_sf.training import rollout_buffer as rb
from robot_sf.training.rollout_buffer import (
    ContiguousDictRolloutBuffer,
    install_contiguous_rollout_buffer,
)

_N_STEPS = 6
_N_ENVS = 3
_OBS_SPACE = spaces.Dict(
    {
        "grid": spaces.Box(0.0, 1.0, shape=(2, 5, 5), dtype=np.float32),
        "goal": spaces.Box(-10.0, 10.0, shape=(4,), dtype=np.float32),
        "mode": spaces.Discrete(3),
    }
)
_ACTION_SPACE = spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)
_CUDA = pytest.mark.skipif(not th.cuda.is_available(), reason="needs a CUDA device")


def _fill(buffers: list[DictRolloutBuffer], rng: np.random.Generator) -> None:
    """Add one identical rollout to every buffer and finish it with returns."""
    for buffer in buffers:
        buffer.reset()
    for _ in range(_N_STEPS):
        obs = {
            # float64 input checks that both buffers cast to float32 the same way.
            "grid": rng.random((_N_ENVS, 2, 5, 5)),
            "goal": rng.normal(size=(_N_ENVS, 4)).astype(np.float32),
            "mode": rng.integers(0, 3, size=(_N_ENVS,)),
        }
        action = rng.uniform(-1, 1, size=(_N_ENVS, 2)).astype(np.float32)
        reward = rng.normal(size=_N_ENVS).astype(np.float32)
        start = (rng.random(_N_ENVS) < 0.2).astype(np.float32)
        value = th.as_tensor(rng.normal(size=(_N_ENVS, 1)).astype(np.float32))
        log_prob = th.as_tensor(rng.normal(size=_N_ENVS).astype(np.float32))
        for buffer in buffers:
            buffer.add(
                {k: v.copy() for k, v in obs.items()}, action, reward, start, value, log_prob
            )
    last_values = th.as_tensor(rng.normal(size=(_N_ENVS, 1)).astype(np.float32))
    dones = (rng.random(_N_ENVS) < 0.3).astype(np.float32)
    for buffer in buffers:
        buffer.compute_returns_and_advantage(last_values=last_values, dones=dones)


def _minibatches(buffer: DictRolloutBuffer, seed: int, batch_size: int | None) -> list:
    np.random.seed(seed)
    return list(buffer.get(batch_size))


def _assert_same(expected, actual) -> None:
    assert len(expected) == len(actual)
    for exp, act in zip(expected, actual, strict=True):
        for key, tensor in exp.observations.items():
            other = act.observations[key]
            assert other.dtype == tensor.dtype
            assert other.device == tensor.device
            assert th.equal(other, tensor), key
        for name in ("actions", "old_values", "old_log_prob", "advantages", "returns"):
            assert th.equal(getattr(act, name), getattr(exp, name)), name


def _pair(device: str, storage: str) -> tuple[DictRolloutBuffer, ContiguousDictRolloutBuffer]:
    kwargs = {"device": device, "gae_lambda": 0.95, "gamma": 0.99, "n_envs": _N_ENVS}
    stock = DictRolloutBuffer(_N_STEPS, _OBS_SPACE, _ACTION_SPACE, **kwargs)
    lean = ContiguousDictRolloutBuffer(
        _N_STEPS, _OBS_SPACE, _ACTION_SPACE, observation_storage=storage, **kwargs
    )
    return stock, lean


@pytest.mark.parametrize(
    ("device", "storage"),
    [
        ("cpu", "host"),
        pytest.param("cuda", "host", marks=_CUDA),
        pytest.param("cuda", "device", marks=_CUDA),
    ],
)
@pytest.mark.parametrize("batch_size", [4, 7, None])
def test_minibatches_match_stock_buffer(device: str, storage: str, batch_size: int | None) -> None:
    """Every minibatch equals the stock buffer's, across two rollouts in one buffer."""
    stock, lean = _pair(device, storage)
    rng = np.random.default_rng(1001)
    for rollout in range(2):
        _fill([stock, lean], rng)
        expected = _minibatches(stock, seed=rollout, batch_size=batch_size)
        actual = _minibatches(lean, seed=rollout, batch_size=batch_size)
        _assert_same(expected, actual)
        # A second pass over the same rollout (the next PPO epoch) must agree as well.
        _assert_same(
            _minibatches(stock, seed=10 + rollout, batch_size=batch_size),
            _minibatches(lean, seed=10 + rollout, batch_size=batch_size),
        )


def test_observation_store_is_allocated_once() -> None:
    """Later rollouts write into the first rollout's arrays instead of new ones."""
    _, lean = _pair("cpu", "host")
    rng = np.random.default_rng(1002)
    _fill([lean], rng)
    first = {key: id(array) for key, array in lean.observations.items()}
    list(lean.get(4))
    _fill([lean], rng)
    assert {key: id(array) for key, array in lean.observations.items()} == first


class _DictEnv(gym.Env):
    observation_space = _OBS_SPACE
    action_space = _ACTION_SPACE

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        return self.observation_space.sample(), {}

    def step(self, action):
        return self.observation_space.sample(), 0.0, False, False, {}


class _BoxEnv(_DictEnv):
    observation_space = spaces.Box(-1.0, 1.0, shape=(3,), dtype=np.float32)


def test_install_replaces_stock_dict_buffer(monkeypatch: pytest.MonkeyPatch) -> None:
    """PPO with dict observations gets the contiguous buffer with the same settings."""
    monkeypatch.delenv(rb.ROLLOUT_STORAGE_ENV, raising=False)
    model = PPO("MultiInputPolicy", _DictEnv(), n_steps=8, batch_size=4, device="cpu")
    stock = model.rollout_buffer

    install_contiguous_rollout_buffer(model)

    lean = model.rollout_buffer
    assert isinstance(lean, ContiguousDictRolloutBuffer)
    assert (lean.buffer_size, lean.n_envs) == (stock.buffer_size, stock.n_envs)
    assert (lean.gamma, lean.gae_lambda) == (stock.gamma, stock.gae_lambda)
    assert model.rollout_buffer_class is DictRolloutBuffer


def test_install_honours_stock_switch(monkeypatch: pytest.MonkeyPatch) -> None:
    """Setting the switch to ``sb3`` keeps SB3's own buffer."""
    monkeypatch.setenv(rb.ROLLOUT_STORAGE_ENV, "sb3")
    model = PPO("MultiInputPolicy", _DictEnv(), n_steps=8, batch_size=4, device="cpu")
    stock = model.rollout_buffer
    install_contiguous_rollout_buffer(model)
    assert model.rollout_buffer is stock


def test_install_leaves_box_observation_buffer(monkeypatch: pytest.MonkeyPatch) -> None:
    """Non-dict observation spaces keep the stock buffer."""
    monkeypatch.delenv(rb.ROLLOUT_STORAGE_ENV, raising=False)
    model = PPO("MlpPolicy", _BoxEnv(), n_steps=8, batch_size=4, device="cpu")
    stock = model.rollout_buffer
    install_contiguous_rollout_buffer(model)
    assert model.rollout_buffer is stock


def test_auto_storage_stays_on_host_without_room(monkeypatch: pytest.MonkeyPatch) -> None:
    """Automatic placement keeps observations on the host when the GPU lacks room."""
    monkeypatch.setattr(rb, "_free_device_bytes", lambda device: 1024)
    assert rb.resolve_observation_storage("auto", th.device("cuda"), needed_bytes=10**9) == "host"
    assert rb.resolve_observation_storage("auto", th.device("cpu"), needed_bytes=1) == "host"
    monkeypatch.setattr(rb, "_free_device_bytes", lambda device: 64 * 2**30)
    assert rb.resolve_observation_storage("auto", th.device("cuda"), needed_bytes=10**9) == (
        "device"
    )


def test_tensor_store_matches_stock_buffer_on_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """The tensor store (GPU placement) gives the stock minibatches, checked here on the CPU.

    The placement rule never picks a tensor store for a CPU policy, so the rule is forced;
    the store, write and gather code is the same as on a CUDA device.
    """
    monkeypatch.setattr(rb, "resolve_observation_storage", lambda *_args, **_kwargs: "device")
    stock, lean = _pair("cpu", "auto")
    assert all(isinstance(store, th.Tensor) for store in lean.observations.values())
    rng = np.random.default_rng(1003)
    for rollout in range(2):
        _fill([stock, lean], rng)
        _assert_same(
            _minibatches(stock, seed=rollout, batch_size=7),
            _minibatches(lean, seed=rollout, batch_size=7),
        )


def test_get_refuses_partial_rollout() -> None:
    """Minibatches are only drawn from a complete rollout."""
    _, lean = _pair("cpu", "host")
    with pytest.raises(RuntimeError, match="full rollout"):
        next(lean.get(4))
