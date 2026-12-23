"""Smoke tests for the bundled PPO policy behind the benchmark's vector input."""

from __future__ import annotations

import pytest

from robot_sf.benchmark.runner import run_episode
from robot_sf.common.errors import PPOObservationError

SCENARIO = {
    "id": "smoke",
    "width": 10.0,
    "height": 6.0,
    "n_peds": 5,
    "ped_speed": 1.0,
    "repeats": 1,
}


def _run(algo_config_path: str | None) -> dict:
    """Run a short episode in a sparse crowd.

    Returns:
        The episode record.
    """
    return run_episode(
        scenario_params=SCENARIO,
        seed=1013,
        horizon=20,
        dt=0.1,
        record_forces=False,
        algo="ppo",
        algo_config_path=algo_config_path,
    )


@pytest.mark.timeout(60)
def test_default_settings_refuse_the_bundled_weights():
    """The bundled weights read LiDAR, so the default vector input must not run them."""
    with pytest.raises(PPOObservationError, match="drive_state"):
        _run(None)


@pytest.mark.timeout(60)
def test_the_goal_diagnostic_runs_and_names_itself():
    """Goal seeking in place of the policy yields a valid record that says so."""
    record = _run("configs/baselines/ppo_goal_diagnostic.yaml")
    assert record["scenario_id"] == "smoke"
    assert isinstance(record["metrics"], dict)
    assert record["algorithm_metadata"]["status"] == "fallback"
