"""Write-ahead seed reservations at the real training simulator boundary."""

import hashlib
import json
import multiprocessing
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from threading import Event, current_thread

import numpy as np
import pytest
import torch
import yaml

from robot_sf.sim import simulator
from robot_sf.training.imitation_config import (
    ConvergenceCriteria,
    EvaluationSchedule,
    ExpertTrainingConfig,
)
from robot_sf.training.layout_seed_journal import (
    _prepare_workers,
    prepare_layout_workers,
    write_layout_checkpoint_watermark,
)
from scripts.training import train_ppo

ROOT = Path(__file__).resolve().parents[2]
MASTER = 4208001
SCENARIO = {
    "name": "journal-crossing",
    "map_file": "maps/svg_maps/classic_crossing.svg",
}


class _TrainingConfig(ExpertTrainingConfig):
    """Supply the opt-in field even on the adopted pre-fix trainer."""


def test_training_reserves_distinct_seeds_before_construction_and_first_reset(
    tmp_path, monkeypatch
):
    """The journal is readable before either simulator population draw occurs."""
    journal_path = tmp_path / "worker-0.jsonl"
    observed = []
    original = simulator._build_pysf_simulation

    def observe(**kwargs):
        seed = kwargs["config"].pedestrian_seed
        rows = (
            [json.loads(line) for line in journal_path.read_text().splitlines()]
            if journal_path.exists()
            else []
        )
        observed.append((seed, rows))
        return original(**kwargs)

    monkeypatch.setattr(simulator, "_build_pysf_simulation", observe)
    config = _config(tmp_path)
    _, vec, *_ = _start(config)
    try:
        vec.reset()
    finally:
        vec.close()

    assert [len(rows) for _, rows in observed] == [1, 2]
    first, second = [seed for seed, _ in observed]
    assert 100000 <= first <= 199999 and 100000 <= second <= 199999
    assert first != second
    assert [rows[-1]["layout_seed"] for _, rows in observed] == [first, second]
    assert [rows[-1]["phase"] for _, rows in observed] == ["construction", "reset"]


def _config(directory, *, workers=1):
    """Build the same minimal CPU trainer configuration for each runtime."""
    config = _TrainingConfig(
        scenario_config=ROOT / "scenarios.yaml",
        seeds=(),
        total_timesteps=4,
        policy_id="journal-test",
        convergence=ConvergenceCriteria(1.0, 0.0, 1),
        evaluation=EvaluationSchedule(0, 0),
        ppo_hyperparams={"n_steps": 2, "batch_size": 2},
        training_seed_range=(100000, 199999),
        training_master_seed=MASTER,
        randomize_seeds=True,
        num_envs=workers,
        env_overrides={"sim_config": {"episode_step_limit": 1}},
    )
    config.training_seed_journal = {"directory": directory, "attempt": 0}
    return config


def _start(config, *, checkpoint=None):
    """Use the production SB3 construction or trainer resume path."""
    return train_ppo._init_training_model(
        config,
        scenario=SCENARIO,
        scenario_definitions=(SCENARIO,),
        exclude_scenarios=(),
        run_id="test",
        tensorboard_log=None,
        resume_from=checkpoint,
    )


def _rows(directory, worker=0):
    """Read durable reservations from one worker."""
    return [
        json.loads(line) for line in (directory / f"worker-{worker}.jsonl").read_text().splitlines()
    ]


def _die_after_reservation(plan):
    """Exit a spawned worker before the reserved draw can complete."""
    journal = plan.open()
    journal.reserve("abandoned", "construction")
    os._exit(17)


def test_crashed_reservation_advances_and_exhausts_without_recycling(tmp_path):
    """A fresh lease starts beyond a dead worker and refuses an exhausted synthetic pool."""
    raw = {"directory": tmp_path, "attempt": 0}
    args = (MASTER, 1, "interrupted")
    (plan,) = _prepare_workers(raw, *args, None, seed_range=(1, 2))
    checkpoint = tmp_path / "fake.zip"
    checkpoint.write_bytes(b"checkpoint")
    with plan.path.open("rb") as handle:
        assert handle.read() == b""
    journal = plan.open()
    watermark = write_layout_checkpoint_watermark(checkpoint, [journal.cursor()])
    with pytest.raises(ValueError, match="live writer"):
        _prepare_workers(
            {**raw, "attempt": 1, "resume_watermark": watermark},
            *args,
            checkpoint,
            seed_range=(1, 2),
        )
    journal.close()
    process = multiprocessing.get_context("spawn").Process(
        target=_die_after_reservation, args=(plan,)
    )
    process.start()
    process.join(20)
    try:
        assert process.exitcode == 17
    finally:
        if process.is_alive():
            process.terminate()
            process.join()
        process.close()
    prior = _rows(tmp_path)[0]
    with pytest.raises(ValueError, match="stale layout seed journal cursor"):
        plan.open()
    resume = {**raw, "attempt": 1, "resume_watermark": watermark}
    (resumed,) = _prepare_workers(resume, *args, checkpoint, seed_range=(1, 2))
    with pytest.raises(ValueError, match="stale layout seed journal attempt"):
        plan.open()
    worker = resumed.open()
    try:
        reserved = worker.reserve("resumed", "reset")
        assert {prior["layout_seed"], reserved} == {1, 2}
        assert [(row["ordinal"], row["attempt"]) for row in _rows(tmp_path)] == [(0, 0), (1, 1)]
        with pytest.raises(ValueError, match="exhausted"):
            worker.reserve("resumed", "reset")
    finally:
        worker.close()


def test_training_spawn_autoreset_and_checkpoint_resume(tmp_path):
    """Real SB3 workers reserve on autoreset and continue beyond rolled-back draws."""
    directory = tmp_path / "journal"
    config = _config(directory, workers=2)
    model, vec, *_ = _start(config)
    checkpoint = tmp_path / "policy.zip"
    try:
        with pytest.raises(ValueError, match="explicit VecEnv seed refused"):
            vec.seed(MASTER)
        vec.reset()
        for worker in range(2):
            assert vec.get_attr("applied_seed", indices=worker) == [
                _rows(directory, worker)[-1]["layout_seed"]
            ]
        model.save(str(checkpoint))
        watermark = write_layout_checkpoint_watermark(
            checkpoint, vec.env_method("layout_seed_cursor")
        )
        _, _, dones, infos = vec.step(np.zeros((2, *vec.action_space.shape), dtype=np.float32))
        assert np.all(dones)
        assert all("terminal_observation" in info for info in infos)
        before = [_rows(directory, worker) for worker in range(2)]
        for rows in before:
            assert [row["phase"] for row in rows] == ["construction", "reset"] * 2
    finally:
        vec.close()

    config.training_seed_journal.update(attempt=1, resume_watermark=watermark)
    wrong = tmp_path / "another.zip"
    wrong.write_bytes(b"different checkpoint")
    with pytest.raises(ValueError, match="checkpoint watermark mismatch"):
        _start(config, checkpoint=wrong)
    replay, vec, *_ = _start(config, checkpoint=checkpoint)
    try:
        assert replay.seed == model.seed != MASTER
        vec.reset()
        after = [_rows(directory, worker) for worker in range(2)]
        for worker, rows in enumerate(after):
            assert rows[:4] == before[worker]
            assert [row["ordinal"] for row in rows] == list(range(6))
            assert [row["attempt"] for row in rows] == [0] * 4 + [1] * 2
        all_seeds = [row["layout_seed"] for rows in after for row in rows]
        assert len(set(all_seeds)) == len(all_seeds) == 12
        assert all(100000 <= seed <= 199999 for seed in all_seeds)
    finally:
        vec.close()


@pytest.mark.parametrize("master", [4208001, 4208002, 4208003])
def test_manifest_commits_a_reproducible_permutation_and_disjoint_worker_slices(tmp_path, master):
    """The bank and both digest layers can be reconstructed independently."""
    plans = prepare_layout_workers(
        {"directory": tmp_path / "a", "attempt": 0},
        master=master,
        worker_count=3,
        run_id="a",
        checkpoint=None,
    )
    replay = prepare_layout_workers(
        {"directory": tmp_path / "b", "attempt": 0},
        master=master,
        worker_count=3,
        run_id="b",
        checkpoint=None,
    )
    manifest = json.loads((tmp_path / "a" / "manifest.json").read_text())
    perm = np.random.default_rng(np.random.SeedSequence(master, spawn_key=(2,))).permutation(100000)
    assert sorted(seed for plan in plans for seed in plan.seeds) == list(range(100000, 199999 + 1))
    for worker, plan in enumerate(plans):
        assert plan.seeds == tuple((perm[worker::3] + 100000).tolist()) == replay[worker].seeds
    with pytest.raises(ValueError, match="worker slice mismatch"):
        replace(plans[0], seeds=plans[0].seeds[::-1]).open()

    def digest(values):
        return hashlib.sha256(json.dumps(values, separators=(",", ":")).encode()).hexdigest()

    assert manifest["permutation_sha256"] == digest((perm + 100000).tolist())
    assert manifest["worker_slice_sha256"] == [digest(plan.seeds) for plan in plans]
    assert manifest["roles"]["layout"] == 2
    assert manifest["master_seed"] == master
    expected_learner = np.random.SeedSequence(master, spawn_key=(0,)).generate_state(1)[0]
    assert manifest["learner_seed"] == expected_learner
    journal = plans[0].open()
    try:
        rng = np.random.default_rng(np.random.SeedSequence(master, spawn_key=(1, 0, 0)))
        assert journal.scenario_rng().integers(2**31) == rng.integers(2**31)
    finally:
        journal.close()


def test_single_gym_worker_refuses_explicit_base_plus_rank_and_preserves_learner_rng(tmp_path):
    """Explicit Gym overrides cannot consume a layout or alter learner Torch state."""
    plans = prepare_layout_workers(
        {"directory": tmp_path, "attempt": 0},
        master=MASTER,
        worker_count=2,
        run_id="gym",
        checkpoint=None,
    )
    factory = train_ppo._make_training_env(
        None,
        scenario=SCENARIO,
        scenario_definitions=None,
        scenario_path=ROOT / "scenarios.yaml",
        exclude_scenarios=(),
        suite_name="test",
        algorithm_name="journal-test",
        env_overrides={},
        env_factory_kwargs={},
        scenario_sampling={},
        layout_plan=plans[1],
    )
    before = torch.get_rng_state()
    env = factory()
    try:
        with pytest.raises(ValueError, match="explicit reset seed refused"):
            env.reset(seed=MASTER + 1)
        assert len(_rows(tmp_path, 1)) == 1
        env.reset()
        assert len(_rows(tmp_path, 1)) == 2
        assert torch.equal(torch.get_rng_state(), before)
    finally:
        env.close()


def test_journal_config_disables_inline_evaluation(tmp_path):
    """The YAML opt-in refuses inline evaluation and retains checkpoint scheduling."""
    path = tmp_path / "training.yaml"
    raw = {
        "scenario_config": "scenarios.yaml",
        "policy_id": "journal-test",
        "total_timesteps": 4,
        "convergence": {"success_rate": 1.0, "collision_rate": 0.0, "plateau_window": 1},
        "training_seed_range": [100000, 199999],
        "training_master_seed": MASTER,
        "training_seed_journal": {"directory": "journal", "attempt": 0},
        "evaluation": {"evaluation_episodes": 0, "step_schedule": [{"every_steps": 4}]},
    }
    path.write_text(yaml.safe_dump(raw))
    config = train_ppo.load_expert_training_config(path)
    assert config.evaluation.evaluation_episodes == 0
    assert config.evaluation.step_schedule == ((None, 4),)
    assert config.training_seed_journal["directory"] == tmp_path / "journal"

    raw["evaluation"]["evaluation_episodes"] = 1
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match="inline evaluation disabled"):
        train_ppo.load_expert_training_config(path)


def test_legacy_single_scenario_factory_keeps_explicit_reset(tmp_path):
    """Existing single-scenario callers can still select their factory and reset seeds."""
    config = _config(tmp_path)
    config.training_seed_journal = None
    config.training_seed_range = None
    config.training_master_seed = None
    config.randomize_seeds = False
    config.seeds = (100000,)
    _, vec, *_ = _start(config)
    try:
        assert vec.get_attr("applied_seed") == [100000]
        vec.seed(100001)
        vec.reset()
        assert vec.get_attr("applied_seed") == [100001]
        assert not (tmp_path / "manifest.json").exists()
    finally:
        vec.close()


def test_explicit_crowd_spawn_seed_cannot_bypass_journal(tmp_path, monkeypatch):
    """Refuse the override before any simulator draw or layout reservation."""
    config = _config(tmp_path)
    config.env_overrides = {"sim_config": {"route_spawn_seed": 100001}}

    def population_started(**kwargs):
        pytest.fail(
            f"explicit spawn RNG seed {kwargs['config'].route_spawn_seed} reached population creation"
        )

    monkeypatch.setattr(simulator, "_build_pysf_simulation", population_started)
    with pytest.raises(ValueError, match="layout seed override.*route_spawn_seed"):
        _start(config)
    assert _rows(tmp_path) == []


def test_journal_dry_run_manifests_omit_inline_evaluation(tmp_path, monkeypatch):
    """Read both real manifests without running PPO or an evaluator."""
    scenario_path = tmp_path / "scenarios.yaml"
    scenario_path.write_text(yaml.safe_dump([SCENARIO]))
    monkeypatch.setenv("ROBOT_SF_ARTIFACT_ROOT", str(tmp_path / "artifacts"))
    config = _config(tmp_path / "journal")
    config.scenario_config = scenario_path
    result = train_ppo.run_expert_training(config, dry_run=True, run_id="journal-test")

    expert = json.loads(result.expert_manifest_path.read_bytes())
    training = json.loads(result.training_run_manifest_path.read_bytes())
    assert (
        set(expert["metrics"])
        == set(training["metrics"])
        == {
            "total_timesteps_executed",
            "timesteps_to_convergence",
        }
    )
    assert not result.expert_artifact.metrics_synthetic
    assert expert["validation_state"] == "draft"
    assert training["metadata"]["inline_evaluation"] == "disabled"
    assert training["eval_timeline_path"] is None
    assert training["eval_per_scenario_path"] is None
    assert training["evaluation_scenario_config"] is None


def test_new_journal_ancestors_are_synced_before_worker_plans_are_returned(tmp_path, monkeypatch):
    """Observe all directory entries needed to recover an externally nested journal."""
    from robot_sf.training import layout_seed_journal

    directory = tmp_path / "run" / "attempts" / "journal"
    synced = []
    real_sync = layout_seed_journal._sync_directory

    def track_sync(path):
        real_sync(path)
        synced.append(path)

    monkeypatch.setattr(layout_seed_journal, "_sync_directory", track_sync)
    prepare_layout_workers(
        {"directory": directory, "attempt": 0},
        master=MASTER,
        worker_count=1,
        run_id="nested",
        checkpoint=None,
    )
    assert synced[:4] == [directory, directory.parent, directory.parent.parent, tmp_path]


def test_checkpoint_sync_failure_prevents_watermark_publication(tmp_path, monkeypatch):
    """A watermark must never be published following a failed ZIP sync."""
    config = {"directory": tmp_path / "journal", "attempt": 0}
    (plan,) = prepare_layout_workers(
        config, master=MASTER, worker_count=1, run_id="zip-sync", checkpoint=None
    )
    checkpoint = tmp_path / "model.zip"
    checkpoint.write_bytes(b"checkpoint")
    real_fsync = os.fsync

    def fail_checkpoint_sync(fd):
        if os.path.samestat(os.fstat(fd), checkpoint.stat()):
            raise OSError("injected checkpoint sync failure")
        real_fsync(fd)

    journal = plan.open()
    try:
        monkeypatch.setattr(os, "fsync", fail_checkpoint_sync)
        with pytest.raises(OSError, match="checkpoint sync failure"):
            write_layout_checkpoint_watermark(checkpoint, [journal.cursor()])
        assert not checkpoint.with_suffix(".layout-seeds.json").exists()
    finally:
        journal.close()


def test_winning_initializer_syncs_directories_created_by_competing_launcher(tmp_path, monkeypatch):
    """The launcher that publishes the attempt must sync an already-visible directory chain."""
    from robot_sf.training import layout_seed_journal

    directory = tmp_path / "run" / "attempts" / "journal"
    initializer_waiting = Event()
    release_initializer = Event()
    synced = []
    real_lock = layout_seed_journal._lock
    real_sync = layout_seed_journal._sync_directory

    def pause_first_launcher(handle):
        if (
            current_thread().name.startswith("journal-first")
            and Path(handle.name).name == ".attempt.lock"
        ):
            initializer_waiting.set()
            assert release_initializer.wait(10)
        real_lock(handle)

    def sync(path):
        real_sync(path)
        synced.append(path)

    def prepare():
        return prepare_layout_workers(
            {"directory": directory, "attempt": 0},
            master=MASTER,
            worker_count=1,
            run_id="competing",
            checkpoint=None,
        )

    monkeypatch.setattr(layout_seed_journal, "_lock", pause_first_launcher)
    monkeypatch.setattr(layout_seed_journal, "_sync_directory", sync)
    with ThreadPoolExecutor(1, thread_name_prefix="journal-first") as executor:
        first = executor.submit(prepare)
        try:
            assert initializer_waiting.wait(10)
            assert directory.is_dir() and not synced
            prepare()
        finally:
            release_initializer.set()
        with pytest.raises(ValueError, match="already exists"):
            first.result(timeout=10)
    assert synced[:4] == [directory, directory.parent, directory.parent.parent, tmp_path]


def test_fresh_checkpoint_parent_chain_is_durable_before_watermark(tmp_path, monkeypatch):
    """Check that the checkpoint and its sidecar remain reachable after publication."""
    from robot_sf.training import layout_seed_journal

    (plan,) = prepare_layout_workers(
        {"directory": tmp_path / "journal", "attempt": 0},
        master=MASTER,
        worker_count=1,
        run_id="nested-checkpoint",
        checkpoint=None,
    )
    checkpoint = tmp_path / "artifacts" / "checkpoints" / "policy" / "model.zip"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"checkpoint")
    synced = []
    real_sync = layout_seed_journal._sync_directory
    real_publish = layout_seed_journal.atomic_write_json

    def sync(path):
        real_sync(path)
        synced.append(path)

    def publish(path, data):
        assert synced[:4] == [checkpoint.parent, *list(checkpoint.parents)[1:4]]
        assert synced[-1].is_mount()
        real_publish(path, data)

    monkeypatch.setattr(layout_seed_journal, "_sync_directory", sync)
    monkeypatch.setattr(layout_seed_journal, "atomic_write_json", publish)
    journal = plan.open()
    try:
        assert write_layout_checkpoint_watermark(checkpoint, [journal.cursor()]).is_file()
    finally:
        journal.close()
