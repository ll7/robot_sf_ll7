"""Check the speed limit that ORCA receives in every 0.2.0 campaign."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from robot_sf.benchmark.camera_ready._config import _load_campaign_scenarios, load_campaign_config
from robot_sf.benchmark.camera_ready._config_types import SeedPolicy
from robot_sf.benchmark.map_runner_policies.map_runner_policy_resolution import (
    resolve_episode_policy_runtime,
)
from robot_sf.benchmark.map_runner_policies.planner_speed_profile import (
    resolve_planner_speed_profile,
)
from robot_sf.training.scenario_loader import build_robot_config_from_scenario
from scripts.validation.run_issue_10673_matrix_checks import PLANNERS

ROOT = Path(__file__).resolve().parents[2]
STEM = "paper_experiment_matrix_v2_h600_s30_benchmark_data_v0_2_0"
CAMPAIGNS = sorted((ROOT / "configs/benchmarks").glob(f"{STEM}*.yaml"))
# These two campaigns compare against the 0.0.8 speed limits on purpose.
OLD_LIMITS = {f"{STEM}_legacy_planner_caps.yaml", f"{STEM}_legacy_plant.yaml"}
# Here a person walking at 0.8 m/s overtakes the robot, so the scenario itself slows it down.
SLOW_ROBOT = {"francis2023_pedestrian_overtaking": 0.7}


def _speed(config_path: str, scenario: dict) -> float:
    """Resolve the planner file, the release defaults and the limit of the scenario's robot."""
    _, config = resolve_episode_policy_runtime(
        default_algo="orca",
        algo_config_path=config_path,
        scenario=scenario,
        seed=1001,
        config_root=ROOT,
    )
    profile = scenario.get("planner_speed_profile")
    if profile is not None:
        robot = build_robot_config_from_scenario(
            scenario, scenario_path=ROOT / "scoped_scenarios.json"
        ).robot_config
        env = SimpleNamespace(simulator=SimpleNamespace(robots=[SimpleNamespace(config=robot)]))
        config, _ = resolve_planner_speed_profile("orca", config, env=env, profile=profile)
    return config["max_linear_speed"]


@pytest.mark.parametrize("path", CAMPAIGNS, ids=lambda path: path.stem.removeprefix(STEM) or "base")
def test_campaign_speed(path: Path) -> None:
    """A planner file may not raise ORCA above the 1.67 m/s of the 0.2.0 robot."""
    campaign = replace(
        load_campaign_config(path), seed_policy=SeedPolicy(mode="fixed-list", seeds=(1001,))
    )
    files = {str(p.algo_config_path) for p in campaign.planners if p.algo == "orca"}
    if not files:
        assert "orca" not in {p.key for p in campaign.planners}
        return
    wrong = {}
    for scenario in _load_campaign_scenarios(campaign):
        name = scenario.get("name") or scenario["id"]
        expected = 2.0 if path.name in OLD_LIMITS else 1.67
        if scenario.get("planner_speed_profile") == "plant_bound":
            expected = SLOW_ROBOT.get(name, expected)
        speeds = {_speed(file, scenario) for file in files}
        if speeds != {expected}:
            wrong[name] = speeds
    assert wrong == {}


def test_role_check_speed() -> None:
    """The role checks drive ORCA with the same limit as the campaigns."""
    scenario = {"robot_config": {"legacy_release_0_0_8": False}}
    assert _speed(str(ROOT / PLANNERS["orca"]), scenario) == 1.67
