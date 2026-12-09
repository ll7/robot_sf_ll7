"""Exercise the campaign seed policy through PPO environment setup."""

from __future__ import annotations

import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from threading import Event

import numpy as np
import pytest
import yaml
from gymnasium import Env, spaces

from robot_sf.gym_env.unified_config import RobotSimulationConfig
from robot_sf.training.imitation_config import (
    ConvergenceCriteria,
    EvaluationSchedule,
    ExpertTrainingConfig,
)
from robot_sf.training.layout_seed_journal import WorkerLayoutJournal, prepare_layout_journal
from scripts.training import train_ppo

MASTER = 4208001
SCENARIO = {"name": "a"}


class _CampaignConfig(ExpertTrainingConfig):
    """Supply the campaign fields when running the tests against earlier code."""


class _EpisodeEnv(Env):
    observation_space = spaces.Dict({"agent_obs": spaces.Box(-1, 1, (1,), dtype=np.float32)})
    action_space = spaces.Box(-1, 1, (1,), dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        self.applied_seed = seed
        return {"agent_obs": np.zeros(1, dtype=np.float32)}, {"seed_used": seed}

    def step(self, action):
        return {"agent_obs": np.zeros(1, dtype=np.float32)}, 0.0, True, False, {}


@pytest.fixture
def campaign(tmp_path, monkeypatch):
    """Build real PPO vector environments with a reset that reports its actual seed."""
    config = _CampaignConfig(
        scenario_config=tmp_path / "scenarios.yaml",
        seeds=(),
        total_timesteps=16,
        policy_id="test",
        convergence=ConvergenceCriteria(0.9, 0.1, 1),
        evaluation=EvaluationSchedule(1, 1),
        num_envs=2,
        worker_mode="dummy",
        ppo_hyperparams={"n_steps": 2, "batch_size": 2},
    )
    config.training_master_seed = MASTER
    config.training_seed_journal = tmp_path / "layouts.sqlite3"

    def make_episode(**kwargs):
        return _EpisodeEnv()

    original_init = train_ppo.ScenarioSwitchingEnv.__init__

    def init_switcher(env, **kwargs):
        kwargs.setdefault("env_factory", make_episode)
        original_init(env, **kwargs)

    monkeypatch.setattr(train_ppo, "make_robot_env", make_episode)
    monkeypatch.setattr(train_ppo.ScenarioSwitchingEnv, "__init__", init_switcher)
    monkeypatch.setattr(
        train_ppo, "build_robot_config_from_scenario", lambda *a, **k: RobotSimulationConfig()
    )
    return config


def _start(config, *, sampled=False, checkpoint=None):
    """Start PPO and return its model and real vector environment."""
    model, vec, *_ = train_ppo._init_training_model(
        config,
        scenario=None if sampled else SCENARIO,
        scenario_definitions=[SCENARIO],
        exclude_scenarios=(),
        run_id="campaign",
        tensorboard_log=None,
        resume_from=checkpoint,
    )
    return model, vec


def _query(config, query):
    assert config.training_seed_journal.is_file(), "PPO did not create its layout journal"
    with closing(sqlite3.connect(config.training_seed_journal)) as conn:
        return conn.execute(query).fetchall()


def test_training_config_loads_master_and_journal(tmp_path):
    """A YAML campaign can select and locate its durable seed stream."""
    path = tmp_path / "config.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "scenario_config": "scenarios.yaml",
                "training_master_seed": MASTER,
                "training_seed_journal": "layouts.sqlite3",
                "total_timesteps": 16,
                "policy_id": "test",
                "convergence": {"success_rate": 0.9, "collision_rate": 0.1, "plateau_window": 1},
                "evaluation": {"evaluation_episodes": 1, "step_schedule": [{"every_steps": 16}]},
            }
        ),
        encoding="utf-8",
    )
    config = train_ppo.load_expert_training_config(path)
    assert config.training_master_seed == MASTER
    assert config.training_seed_journal == tmp_path / "layouts.sqlite3"


def test_training_resets_stay_in_range(campaign):
    """The learner seed can never reach a training simulator reset."""
    _, vec = _start(campaign)
    with closing(vec):
        vec.reset()
        used = [info["seed_used"] for info in vec.venv.reset_infos]
    assert all(seed is not None and 100000 <= seed <= 199999 for seed in used)


@pytest.mark.parametrize("sampled", [False, True])
def test_training_resets_use_distinct_seeds_and_record_workers(campaign, sampled):
    """Constructor and automatic resets must share one in-range inventory across workers."""
    _, vec = _start(campaign, sampled=sampled)
    with closing(vec):
        used = []
        vec.reset()
        used.extend(info["seed_used"] for info in vec.venv.reset_infos)
        for _ in range(15):
            vec.step(np.zeros((2, 1), dtype=np.float32))
            used.extend(info["seed_used"] for info in vec.venv.reset_infos)
    assert len(set(used)) == len(used)
    receipts = _query(
        campaign,
        "SELECT worker, seed FROM draws WHERE reset_ok = 1 ORDER BY ordinal",
    )
    assert receipts == list(zip([0, 1] * 16, used, strict=True))
    assert _query(campaign, "SELECT master_seed FROM run") == [(MASTER,)]


@pytest.mark.parametrize("seed", [1001, 99999, 200000])
def test_training_rejects_out_of_band_reset_before_simulation(campaign, seed):
    """The range check must run before either kind of environment resets."""
    _, vec = _start(campaign, sampled=True)
    with closing(vec):
        with pytest.raises(ValueError, match="100000.*199999"):
            vec.venv.envs[0].reset(seed=seed)
        assert _query(campaign, "SELECT COUNT(*) FROM draws") == [(2,)]


def test_resume_keeps_draws_after_the_checkpoint(campaign, tmp_path):
    """Loading an older checkpoint still skips every reservation in the journal."""
    checkpoint = tmp_path / "model.zip"
    model, vec = _start(campaign)
    with closing(vec):
        vec.reset()
        model.save(checkpoint)
        before = {info["seed_used"] for info in vec.venv.reset_infos}
        vec.reset()
        before.update(info["seed_used"] for info in vec.venv.reset_infos)
    _, vec = _start(campaign, checkpoint=checkpoint)
    with closing(vec):
        vec.reset()
        after = {info["seed_used"] for info in vec.venv.reset_infos}
    assert before.isdisjoint(after)
    assert _query(campaign, "SELECT COUNT(DISTINCT seed) FROM draws") == [(6,)]


def test_training_exhaustion_logs_second_named_pass(campaign):
    """The allocator opens a new pass only after all seeds in the first are reserved."""
    _, vec = _start(campaign)
    with closing(vec):
        vec.reset()
        assert _query(campaign, "SELECT name FROM passes") == [("layout/pass-1",)]
        with closing(sqlite3.connect(campaign.training_seed_journal)) as conn, conn:
            (inventory,) = conn.execute("SELECT inventory FROM passes").fetchone()
            first = np.frombuffer(inventory, dtype="<u4")
            assert np.array_equal(np.sort(first), np.arange(100000, 200000))
            conn.executemany(
                "INSERT INTO draws (ordinal, pass_index, worker, seed, scenario, reset_ok)"
                " VALUES (?, 0, 0, ?, 'a', 1)",
                enumerate(map(int, first[2:]), start=2),
            )
        vec.reset()
        assert _query(campaign, "SELECT name FROM passes ORDER BY pass_index") == [
            ("layout/pass-1",),
            ("layout/pass-2",),
        ]
        rows = _query(campaign, "SELECT pass_index, seed FROM draws ORDER BY ordinal DESC LIMIT 2")
        assert all(pass_index == 1 and 100000 <= seed <= 199999 for pass_index, seed in rows)
        with closing(sqlite3.connect(campaign.training_seed_journal)) as conn:
            (inventory,) = conn.execute(
                "SELECT inventory FROM passes WHERE pass_index = 1"
            ).fetchone()
        second = np.frombuffer(inventory, dtype="<u4")
        assert np.array_equal(np.sort(second), np.arange(100000, 200000))
        assert not np.array_equal(first, second)
        assert _query(campaign, "SELECT COUNT(DISTINCT seed) FROM draws WHERE pass_index = 0") == [
            (100000,),
        ]


def test_journal_worker_waits_for_a_contended_write(tmp_path):
    """A second worker waits through a write lock longer than SQLite's default timeout."""
    journal = tmp_path / "layouts.sqlite3"
    attempt = prepare_layout_journal(journal, master=100101, run_id="lock-test", resume=False)
    worker = WorkerLayoutJournal(journal, master=100101, worker=1, attempt=attempt)
    started = Event()

    def reserve():
        started.set()
        return worker.reserve("scene")

    with closing(sqlite3.connect(journal)) as holder, ThreadPoolExecutor(max_workers=1) as pool:
        holder.execute("BEGIN EXCLUSIVE")
        reservation = pool.submit(reserve)
        try:
            assert started.wait(timeout=5)
            with pytest.raises(TimeoutError):
                reservation.result(timeout=6)
        finally:
            holder.rollback()
        result = reservation.result(timeout=30)
    assert 100000 <= result.seed <= 199999
