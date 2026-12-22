"""The sight mark answers who was in the planner's observation, with full view as well."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from robot_sf.benchmark.camera_ready._config import (
    _load_campaign_scenarios_with_sources,
    load_campaign_config,
)
from robot_sf.benchmark.camera_ready._config_types import SeedPolicy
from robot_sf.benchmark.map_runner.map_runner import _run_map_episode
from robot_sf.benchmark.map_runner.map_runner_episode import _visibility_evidence_for_step
from robot_sf.sim.pedestrian_speed_model import FOUNDATION_SPEED_MODEL, LEGACY_SPEED_MODEL

ROOT = Path(__file__).resolve().parents[2]
STEM = "configs/benchmarks/paper_experiment_matrix_v2_h600_s30_benchmark_data_v0_2_0"
SCENE = "francis2023_blind_corner"


def _steps(arm: str) -> list[dict]:
    """Return the recorded steps of a short development episode under the settings of one arm."""
    campaign = load_campaign_config(ROOT / f"{STEM}{arm}.yaml", repository_root=ROOT)
    dev = replace(campaign, seed_policy=SeedPolicy(mode="fixed-list", seeds=(1001,)))
    loaded, _ = _load_campaign_scenarios_with_sources(dev, repository_root=ROOT)
    row = next(entry for entry in loaded if entry["name"] == SCENE)
    row["simulation_config"]["max_episode_steps"] = 40
    record = _run_map_episode(
        row,
        1001,
        horizon=None,
        dt=None,
        record_forces=False,
        snqi_weights=None,
        snqi_baseline=None,
        algo="goal",
        scenario_path=ROOT / "scoped_scenarios.json",
        record_simulation_step_trace=True,
    )
    return record["algorithm_metadata"]["simulation_step_trace"]["steps"]


def test_full_view_marks_everyone_visible_and_leaves_the_motion_alone():
    """The person around the corner is seen with full view and hidden without it."""
    full, limited = _steps("_perfect_perception"), _steps("_main")
    marks = {ped["visibility_state"] for step in full for ped in step["pedestrians"]}
    assert marks == {"visible"}
    assert {ped["visibility_evidence_status"] for ped in full[0]["pedestrians"]} == {"available"}
    assert "occluded" in {
        ped["visibility_state"] for step in limited for ped in step["pedestrians"]
    }
    # The goal baseline reads no people, so the two views must share one path.
    assert [s["robot"]["position"] for s in full] == [s["robot"]["position"] for s in limited]


def _evidence(model: str, observed: list[list[float]] | None):
    peds = np.array([[1.0, 2.0], [3.0, 4.0]])
    config = SimpleNamespace(
        observation_visibility=SimpleNamespace(enabled=False, tracking_noise_std_m=0.0),
        sim_config=SimpleNamespace(pedestrian_speed_model=model),
    )
    obs = {} if observed is None else {"pedestrians": {"positions": np.array(observed)}}
    return _visibility_evidence_for_step(peds=peds, obs=obs, config=config)


def test_a_person_missing_from_the_observation_is_not_called_visible():
    """An observation that holds one of two people marks exactly that one."""
    visible, _, status, reason = _evidence(FOUNDATION_SPEED_MODEL, [[3.0, 4.0]])
    assert visible.tolist() == [False, True]
    assert (status, reason) == ("available", None)


@pytest.mark.parametrize(
    ("model", "observed"),
    [(LEGACY_SPEED_MODEL, [[3.0, 4.0]]), (FOUNDATION_SPEED_MODEL, None)],
)
def test_frozen_records_and_rows_without_positions_keep_the_old_text(model, observed):
    """The 0.0.8 record stays as published; no position in the observation means no answer."""
    visible, _, status, reason = _evidence(model, observed)
    assert visible is None
    assert (status, reason) == ("not_applicable", "observation_visibility_disabled")
