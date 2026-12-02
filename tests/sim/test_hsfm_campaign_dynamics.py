"""Regression tests for translational effects of the campaign pedestrian selector."""

import json
from pathlib import Path

import numpy as np
import yaml

from robot_sf.benchmark.camera_ready._config import _load_campaign_scenarios, load_campaign_config
from robot_sf.benchmark.map_runner.map_runner import _build_policy
from robot_sf.benchmark.map_runner.map_runner_episode import run_map_episode
from robot_sf.benchmark.seed_bands import DEV_SEEDS
from robot_sf.sim.pedestrian_model_variants import HSFM_TOTAL_FORCE_V1, SOCIAL_FORCE_DEFAULT

CORRIDOR_MAP = (
    Path(__file__).resolve().parents[2]
    / "maps/successor_svg_maps/issue_9762_classic_head_on_corridor_goal_zone_entry_v2.svg"
)
HORIZON = 12


def _run_corridor_campaign(tmp_path, pedestrian_model):
    """Run a single native goal-planner episode from authored campaign files."""
    settings = {
        "max_episode_steps": HORIZON,
        "ped_density": 0.02,
        "desired_speed_mean": 0.65,
        "desired_speed_std": 0.0,
        "goal_completion_policy": "goal_zone_entry_v1",
        "robot_goal_sampling_policy": "footprint_clearance_v1",
        "social_force_kernel_version": "wrapped_v2",
    }
    if pedestrian_model is not None:
        settings["pedestrian_model"] = pedestrian_model
    matrix = tmp_path / "scenarios.yaml"
    matrix.write_text(
        yaml.safe_dump(
            {
                "scenarios": [
                    {
                        "name": "corridor",
                        "map_file": str(CORRIDOR_MAP),
                        "simulation_config": settings,
                        "seeds": [DEV_SEEDS[0]],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    campaign_file = tmp_path / "campaign.yaml"
    campaign_file.write_text(
        yaml.safe_dump(
            {
                "scenario_matrix": matrix.name,
                "horizon": HORIZON,
                "dt": 0.1,
                "workers": 1,
                "planners": [{"key": "goal", "algo": "goal"}],
                "record_forces": True,
                "record_simulation_step_trace": True,
            }
        ),
        encoding="utf-8",
    )
    config = load_campaign_config(campaign_file)
    [scenario] = _load_campaign_scenarios(config, repository_root=tmp_path)
    [seed] = scenario["seeds"]
    episode = run_map_episode(
        scenario,
        seed,
        horizon=config.horizon,
        dt=config.dt,
        record_forces=config.record_forces,
        snqi_weights=None,
        snqi_baseline=None,
        algo=config.planners[0].algo,
        scenario_path=config.scenario_matrix_path,
        record_simulation_step_trace=config.record_simulation_step_trace,
        policy_builder=_build_policy,
    )
    assert episode["effective_physics"]["pedestrian_model"] == (
        pedestrian_model or SOCIAL_FORCE_DEFAULT
    )
    assert episode["steps"] == HORIZON
    return episode["algorithm_metadata"]["simulation_step_trace"]


def _positions(trace):
    """Extract the initial and per-step positions from recorded pedestrian states."""
    return np.array(
        [
            [actor["position"] for actor in frame["pedestrians"]]
            for frame in [trace["reset"], *trace["steps"]]
        ]
    )


def test_opt_in_total_force_hsfm_changes_pedestrian_trajectories(tmp_path):
    """An authored HSFM selection must change motion from the same spawn."""
    sf = _positions(_run_corridor_campaign(tmp_path, SOCIAL_FORCE_DEFAULT))
    hsfm = _positions(_run_corridor_campaign(tmp_path, HSFM_TOTAL_FORCE_V1))
    assert sf.shape == hsfm.shape and sf.shape[1] > 0
    np.testing.assert_array_equal(sf[0], hsfm[0])
    assert not np.allclose(sf[1:], hsfm[1:], rtol=0.0, atol=1e-8), (
        "HSFM selected at runtime but pedestrian trajectories match Social Force"
    )


def test_omitted_model_matches_explicit_social_force_byte_for_byte(tmp_path):
    """Omitting the model preserves the explicit SF episode trace, including forces."""
    implicit = _run_corridor_campaign(tmp_path, None)
    explicit = _run_corridor_campaign(tmp_path, SOCIAL_FORCE_DEFAULT)
    assert (
        json.dumps(implicit, sort_keys=True).encode()
        == json.dumps(explicit, sort_keys=True).encode()
    )
