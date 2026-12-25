"""A time limit ends a robot episode as truncation, not termination.

Gymnasium separates ``terminated`` (a terminal state of the task: goal, collision)
from ``truncated`` (an outside cut such as a time limit). Stable-Baselines3 bootstraps
the value of the last state only for truncation, via ``info["TimeLimit.truncated"]``.
"""

from pathlib import Path

import numpy as np
import pytest
from stable_baselines3.common.vec_env import DummyVecEnv

from robot_sf.benchmark.termination_reason import resolve_termination_reason
from robot_sf.training.scenario_loader import load_scenarios
from robot_sf.training.threaded_vec_env import ThreadedVecEnv
from scripts.training.train_ppo import _make_training_env, load_expert_training_config

STEP_LIMIT = 3


def _training_env_fn(step_limit: int = STEP_LIMIT):
    recipe = load_expert_training_config(
        "configs/training/ppo/expert_ppo_release_contract_b_seed1002.yaml"
    )
    path = Path("configs/scenarios/archetypes/issue_596_frame_consistency.yaml")
    scenario = next(s for s in load_scenarios(path) if s["name"] == "empty_map_8_directions_east")
    overrides = dict(recipe.env_overrides)
    overrides["sim_config"] = {**overrides.get("sim_config", {}), "episode_step_limit": step_limit}
    return _make_training_env(
        1001,
        scenario=scenario,
        scenario_definitions=None,
        scenario_path=path,
        exclude_scenarios=(),
        suite_name="contract",
        algorithm_name="ppo",
        env_overrides=overrides,
        env_factory_kwargs=recipe.env_factory_kwargs,
        scenario_sampling={},
    )


def test_time_limit_returns_truncated_not_terminated():
    """A robot that stands still reaches the step limit: truncated=True, terminated=False."""
    env = _training_env_fn()()
    try:
        env.reset(seed=1001)
        flags = []
        for _ in range(STEP_LIMIT):
            _obs, _reward, terminated, truncated, info = env.step(np.zeros(2, dtype=np.float32))
            flags.append((terminated, truncated))
        assert flags[:-1] == [(False, False)] * (STEP_LIMIT - 1)
        assert flags[-1] == (False, True)
        # The outcome flag that benchmark labels read is unchanged.
        assert info["meta"]["is_timesteps_exceeded"] is True
    finally:
        env.close()


@pytest.mark.parametrize("vec_cls", [DummyVecEnv, ThreadedVecEnv])
def test_sb3_vec_env_receives_time_limit_truncation(vec_cls):
    """The training vec envs mark the time-limit step so PPO bootstraps its value."""
    vec_env = vec_cls([_training_env_fn()])
    try:
        vec_env.seed(1001)
        vec_env.reset()
        for _ in range(STEP_LIMIT):
            _obs, _rewards, dones, infos = vec_env.step(np.zeros((1, 2), dtype=np.float32))
        assert bool(dones[0]) is True
        assert infos[0]["TimeLimit.truncated"] is True
        assert "terminal_observation" in infos[0]
    finally:
        vec_env.close()


@pytest.mark.parametrize("reached_max_steps", [True, False])
def test_termination_reason_for_time_limit_truncation(reached_max_steps):
    """Reasons match historical rows: ``max_steps`` at the runner budget, else ``terminated``."""
    reason = resolve_termination_reason(
        terminated=False,
        truncated=True,
        success=False,
        collision=False,
        timeout=True,
        reached_max_steps=reached_max_steps,
    )
    assert reason == ("max_steps" if reached_max_steps else "terminated")
