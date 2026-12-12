"""Reproduce the training data seen by PPO with independently scheduled workers."""

from __future__ import annotations

import hashlib
import random
import sqlite3
from contextlib import closing
from dataclasses import replace
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest
import torch

from robot_sf.sensor.range_sensor import range_postprocessing
from robot_sf.training import layout_seed_journal
from robot_sf.training.imitation_config import (
    ConvergenceCriteria,
    EvaluationSchedule,
    ExpertTrainingConfig,
)
from scripts.training import train_ppo


def _config(path, master=1001):
    return ExpertTrainingConfig(
        scenario_config=path.parent / "scenarios.yaml",
        seeds=(),
        training_master_seed=master,
        training_seed_journal=path,
        total_timesteps=2048,
        policy_id="worker_replay",
        convergence=ConvergenceCriteria(0.9, 0.1, 1),
        evaluation=EvaluationSchedule(1, 1),
        num_envs=2,
        worker_mode="subproc",
        policy_net_arch=(16, 16),
        ppo_hyperparams={"n_steps": 256, "batch_size": 64, "n_epochs": 2},
    )


def _workers(config, *, resume=False):
    return train_ppo._resolve_training_worker_seeds(
        config, config.num_envs, config.worker_mode, "replay", resume=resume
    )[2]


def test_worker_draws_ignore_order_and_resume_past_unconfirmed_draws(tmp_path):
    """The same rank owns each draw even with skew, a failed reset and a restart."""
    reference = _workers(_config(tmp_path / "reference.sqlite3"))
    expected = [worker.reserve("scene") for _ in range(3) for worker in reference]
    config = _config(tmp_path / "skew.sqlite3")
    workers = _workers(config)
    assert workers[1].reserve("scene") == expected[1]
    assert workers[1].reserve("scene") == expected[3]
    assert workers[0].reserve("scene") == expected[0]
    workers = _workers(config, resume=True)
    assert workers[1].reserve("scene") == expected[5]
    assert workers[0].reserve("scene") == expected[2]
    assert workers[0].reserve("scene") == expected[4]
    with pytest.raises(ValueError, match="worker count"):
        _workers(replace(config, num_envs=3), resume=True)


def test_skewed_workers_preserve_each_pass_permutation(tmp_path, monkeypatch):
    """The fast worker can cross an uneven pass boundary before its peer starts."""
    monkeypatch.setattr(layout_seed_journal, "TRAINING_LAYOUT_RANGE", (100000, 100004))
    monkeypatch.setattr(layout_seed_journal, "_PASS_SIZE", 5)
    config = _config(tmp_path / "small.sqlite3")
    workers = _workers(config)
    draws = [workers[i].reserve("scene") for i in (1, 1, 1, 0, 0, 0)]
    assert [draw.ordinal for draw in draws] == [1, 3, 5, 0, 2, 4]
    with closing(sqlite3.connect(config.training_seed_journal)) as conn:
        first = conn.execute("SELECT seed FROM draws WHERE pass_index = 0").fetchall()
    assert {row[0] for row in first} == set(range(100000, 100005))
    assert 100000 <= draws[2].seed <= 100004


def test_legacy_journal_starts_streams_after_the_last_global_reservation(tmp_path):
    """Old ordinals were assigned by arrival, even when the last reset failed."""
    config = _config(tmp_path / "old.sqlite3")
    with closing(sqlite3.connect(config.training_seed_journal)) as conn, conn:
        conn.executescript(
            """
            PRAGMA user_version = 1;
            CREATE TABLE run (run_id TEXT, master_seed INTEGER, attempt INTEGER);
            INSERT INTO run VALUES ('replay', 1001, 0);
            CREATE TABLE passes (pass_index INTEGER PRIMARY KEY, name TEXT, inventory BLOB);
            CREATE TABLE draws (ordinal INTEGER PRIMARY KEY, pass_index INTEGER, worker INTEGER,
                                seed INTEGER, scenario TEXT, reset_ok INTEGER DEFAULT 0,
                                attempt INTEGER, UNIQUE (pass_index, seed));
            INSERT INTO draws VALUES (0, 0, 1, 100000, 'old', 1, 0), (1, 0, 0, 100001, 'old', 0, 0);
            """
        )
        inventory = np.arange(100000, 200000, dtype="<u4")
        conn.execute("INSERT INTO passes VALUES (0, 'layout/pass-1', ?)", (inventory.tobytes(),))
    workers = _workers(config, resume=True)
    assert workers[1].reserve("scene").seed == 100003
    assert workers[0].reserve("scene").seed == 100002
    workers = _workers(config, resume=True)
    assert workers[1].reserve("scene").seed == 100005


def test_master_enables_deterministic_learner(tmp_path, monkeypatch):
    """Journal configs have no legacy seeds but still need deterministic optimization."""
    calls = []

    def record(seed, *, deterministic):
        calls.append((seed, deterministic))
        return SimpleNamespace(torch_deterministic=True)

    monkeypatch.setattr(train_ppo.common, "set_global_seed", record)
    config = _config(tmp_path / "run.sqlite3")
    train_ppo._prepare_seed_state(config)
    learner, *_ = train_ppo._resolve_training_worker_seeds(
        config, 2, "subproc", "replay", resume=False
    )
    assert calls == [(learner, True)]


def test_worker_seeds_compiled_lidar_and_step_randomness(tmp_path):
    """A seeded reset alone cannot seed the compiled noise generator used after reset."""

    def sample(path):
        config = _config(path)
        _, seeds, workers = train_ppo._resolve_training_worker_seeds(
            config, 2, "subproc", "replay", resume=False
        )
        factory = train_ppo._make_training_env(
            seeds[0],
            scenario={"name": "a"},
            scenario_definitions=None,
            scenario_path=config.scenario_config,
            exclude_scenarios=(),
            suite_name="training",
            algorithm_name="ppo",
            env_overrides={},
            env_factory_kwargs={},
            scenario_sampling={},
            layout_journal=workers[0],
        )
        with closing(factory()):
            ranges = np.ones(16)
            range_postprocessing(ranges, np.array([0.0, 1.0]), 10.0)
            return ranges.tobytes(), random.random(), np.random.random()

    assert sample(tmp_path / "a.sqlite3") == sample(tmp_path / "b.sqlite3")


def test_run_notes_record_resolved_layout_stream(tmp_path):
    """Auto sizing must leave enough information to reconstruct the worker stride."""
    config = replace(_config(tmp_path / "run.sqlite3"), num_envs="auto", worker_mode="auto")
    outputs = SimpleNamespace(
        vec_env=SimpleNamespace(num_envs=4),
        tensorboard_log=None,
        startup_sec=0.0,
        per_checkpoint_perf=[],
        model=None,
        best_checkpoint=None,
        snqi_context=train_ppo.TrainingSNQIContext({}, {}, "", "", ()),
    )
    notes = train_ppo._build_training_notes(
        config=config,
        scenario_ctx=train_ppo.ScenarioContext(None, "test", (), ()),
        eval_steps=[],
        outputs=outputs,
        scenario_coverage={},
        dry_run=False,
    )
    assert "training_master_seed=1001" in notes
    assert "training_layout_stride=4" in notes
    assert any("worker + episode * stride" in note for note in notes)


def test_journal_refuses_silent_torch_fallback(tmp_path, monkeypatch):
    """A missing determinism flag must not silently weaken the replay contract."""
    monkeypatch.setattr(
        train_ppo.common,
        "set_global_seed",
        lambda *args, **kwargs: SimpleNamespace(torch_deterministic=None, notes="unavailable"),
    )
    with pytest.raises(RuntimeError, match="unavailable"):
        train_ppo._prepare_seed_state(_config(tmp_path / "run.sqlite3"))


class _Rollouts(train_ppo.BaseCallback):
    """Capture each array before PPO reshapes or reuses the buffer for an update."""

    def __init__(self):
        super().__init__()
        self.digests = []

    def _on_step(self):
        return True

    def _on_rollout_end(self):
        buffer = self.model.rollout_buffer
        arrays = {
            **buffer.observations,
            "actions": buffer.actions,
            "rewards": buffer.rewards,
            "episode_starts": buffer.episode_starts,
            "values": buffer.values,
            "log_probs": buffer.log_probs,
            "advantages": buffer.advantages,
            "returns": buffer.returns,
        }
        self.digests.append(
            {key: hashlib.sha256(value.tobytes()).hexdigest() for key, value in arrays.items()}
        )


def _train(config):
    train_ppo._ensure_cuda_determinism_env()
    train_ppo._prepare_seed_state(config)
    scenes = [{"name": "short"}, {"name": "long"}]
    model, vec, *_ = train_ppo._init_training_model(
        config,
        scenario=None,
        scenario_definitions=scenes,
        exclude_scenarios=(),
        run_id="replay",
        tensorboard_log=None,
        resume_from=None,
    )
    with closing(vec):
        assert isinstance(vec.venv, train_ppo.SubprocVecEnv)
        trace = _Rollouts()
        model.learn(config.total_timesteps, callback=trace)
        assert len(trace.digests) == 4
        params = {
            name: tensor.detach().cpu().numpy().tobytes()
            for name, tensor in model.policy.named_parameters()
        }
    with closing(sqlite3.connect(config.training_seed_journal)) as conn:
        resets = conn.execute(
            "SELECT worker, scenario, seed FROM draws WHERE reset_ok = 1 ORDER BY worker, ordinal"
        ).fetchall()
    assert len(resets) > config.num_envs
    return resets, trace.digests, params


@pytest.mark.slow
def test_subproc_ppo_replays_every_rollout_and_parameter(tmp_path, monkeypatch):
    """Exercise both automatic and initial resets through the production spawn path."""
    make_factory = train_ppo._make_training_env

    def make_pendulum(*, scenario_name, **kwargs):
        # Keep the real sampler, journal, receipts and PPO, with cheap seeded dynamics.
        horizon = 64 if scenario_name == "short" else 96
        env = gym.make("Pendulum-v1", max_episode_steps=horizon)
        return gym.wrappers.TransformObservation(
            env, lambda obs: {"state": obs}, gym.spaces.Dict({"state": env.observation_space})
        )

    def small_factory(*args, **kwargs):
        factory = make_factory(*args, **kwargs)

        def spawn():
            train_ppo.make_robot_env = make_pendulum
            return factory()

        return spawn

    monkeypatch.setattr(train_ppo, "_make_training_env", small_factory)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    first = _train(_config(tmp_path / "first.sqlite3"))
    second = _train(_config(tmp_path / "second.sqlite3"))
    assert first[0] == second[0]
    assert first[1] == second[1]
    assert first[2] == second[2]
    other = _train(_config(tmp_path / "other.sqlite3", master=1002))
    assert first[0] != other[0]
    assert first[1] != other[1]
    assert first[2] != other[2]
