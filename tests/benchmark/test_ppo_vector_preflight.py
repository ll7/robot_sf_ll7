"""Vector checkpoint admission at both benchmark entry points."""

import multiprocessing as mp
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import yaml
from gymnasium import spaces

from robot_sf.baselines import ppo
from robot_sf.benchmark import runner
from robot_sf.benchmark.cli import cli_main
from robot_sf.benchmark.map_runner.map_runner import _preflight_policy
from robot_sf.common.errors import PPOObservationError

CONFIG = Path("configs/baselines/ppo.yaml")
DIAGNOSTIC = Path("configs/baselines/ppo_goal_diagnostic.yaml")
requires_fork = pytest.mark.skipif("fork" not in mp.get_all_start_methods(), reason="needs fork")


@requires_fork
def test_cli_refuses_bundled_checkpoint_before_output(tmp_path, capsys, monkeypatch):
    """The CLI must surface the mismatch even with resume and retries enabled."""
    pytest.importorskip("stable_baselines3")
    out = tmp_path / "rows.jsonl"
    monkeypatch.setattr(runner, "_prepare_batch_setup", lambda *_: pytest.fail("opened output"))
    code = cli_main(
        [
            "run",
            "--matrix",
            "configs/baselines/example_matrix.yaml",
            "--algo",
            "ppo",
            "--algo-config",
            str(CONFIG),
            "--out",
            str(out),
            "--base-seed",
            "1001",
            "--quiet",
        ]
    )
    assert code == 2
    assert not out.exists()
    message = capsys.readouterr().err
    for part in ("vector", "14", "drive_state", "rays", "272"):
        assert part in message


def _model(monkeypatch, space):
    model = SimpleNamespace(observation_space=space, predict=Mock(return_value=(np.zeros(2), None)))
    monkeypatch.setattr(ppo, "PPO", SimpleNamespace(load=lambda *args, **kwargs: model))
    return model


def test_vector_shape_and_explicit_opt_in(monkeypatch):
    """A shape mismatch fails closed when the fallback option is omitted."""
    model = _model(monkeypatch, spaces.Box(-1, 1, (12,)))
    with pytest.raises(PPOObservationError, match=r"14.*12"):
        ppo.PPOPlanner({})
    planner = ppo.PPOPlanner({"nearest_k": 4})
    obs = ppo.Observation(
        dt=0.1,
        robot={"position": [1, 2], "goal": [4, 6], "velocity": [0, 1]},
        agents=[],
        obstacles=[],
    )
    planner.step(obs)
    np.testing.assert_array_equal(model.predict.call_args.args[0], [3, 4, 0, 1] + [0] * 8)


@requires_fork
def test_diagnostic_record_identifies_fallback(monkeypatch):
    """The parent sees the child process's reason, even when no prediction runs."""
    _model(monkeypatch, spaces.Dict({"rays": spaces.Box(0, 1, (3, 272))}))
    record = runner.run_episode(
        runner.load_scenario_matrix("configs/baselines/example_matrix.yaml")[0],
        1001,
        horizon=2,
        algo="ppo",
        algo_config_path=str(DIAGNOSTIC),
    )
    meta = record["algorithm_metadata"]
    assert meta["status"] == "fallback"
    assert meta["fallback_reason"] == "observation_space_mismatch"
    assert meta["policy_step_timeout"]["worker_errors"] == 0


def test_map_preflight_checks_checkpoint_before_rollout(monkeypatch):
    """An experimental map probe can opt into the same labeled diagnostic."""
    _model(monkeypatch, spaces.Dict({"rays": spaces.Box(0, 1, (3, 272))}))
    kwargs = {
        "algo": "ppo",
        "benchmark_profile": "experimental",
        "missing_prereq_policy": "fail-fast",
    }
    with pytest.raises(PPOObservationError, match="rays"):
        _preflight_policy(**kwargs, algo_config=yaml.safe_load(CONFIG.read_text()))
    _, check = _preflight_policy(**kwargs, algo_config=yaml.safe_load(DIAGNOSTIC.read_text()))
    assert check["status"] == "ok"


def test_map_diagnostic_requires_goal_and_pedestrian_fields(monkeypatch, tmp_path):
    """The sensor-fusion producer lacks the structured fields used by the adapter."""
    from robot_sf.benchmark.cli import DEFAULT_SCHEMA_PATH
    from robot_sf.benchmark.map_runner.map_runner import run_map_batch

    _model(monkeypatch, spaces.Dict({"rays": spaces.Box(0, 1, (3, 272))}))
    scene = runner.load_scenario_matrix(
        "configs/scenarios/single/issue_4207_interacting_smoke.yaml"
    )[0]
    scene["seeds"] = [1001]
    with pytest.raises(PPOObservationError, match="socnav_state"):
        run_map_batch(
            [scene],
            tmp_path / "rows.jsonl",
            DEFAULT_SCHEMA_PATH,
            algo="ppo",
            algo_config_path=str(DIAGNOSTIC),
            benchmark_profile="experimental",
            observation_mode="sensor_fusion_state",
        )
