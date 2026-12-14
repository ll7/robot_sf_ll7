"""Verify the runtime planner tolerances used by the 0.2.0 campaigns."""

from pathlib import Path

import pytest
import yaml

from robot_sf.benchmark.map_runner_policies.map_runner_policy_resolution import (
    _build_socnav_config,
    _resolve_policy_search_candidate_runtime,
    resolve_episode_policy_runtime,
)
from robot_sf.planner.guarded_ppo import build_guarded_ppo_config, build_guarded_ppo_fallback
from robot_sf.planner.hybrid_rule_local_planner import build_hybrid_rule_local_planner_config
from robot_sf.planner.predictive_mppi import build_predictive_mppi_config
from robot_sf.planner.risk_dwa import build_risk_dwa_config

ROOT = Path(__file__).resolve().parents[2]
CAMPAIGN_STEM = "paper_experiment_matrix_v2_h600_s30_benchmark_data_v0_2_0"
CONFIG_BUILDERS = {
    "guarded_ppo": build_guarded_ppo_config,
    "hybrid_rule_local_planner": build_hybrid_rule_local_planner_config,
    "prediction_planner": _build_socnav_config,
    "predictive_mppi": build_predictive_mppi_config,
    "risk_dwa": build_risk_dwa_config,
    "sacadrl": _build_socnav_config,
    "social_force": _build_socnav_config,
    "socnav_sampling": _build_socnav_config,
}


def _roster_profiles() -> list:
    """Collect each distinct planner profile referenced by a current campaign."""
    roster = {}
    for campaign in sorted((ROOT / "configs/benchmarks").glob(f"{CAMPAIGN_STEM}*.yaml")):
        if campaign.stem.endswith("_frozen"):
            continue
        config = yaml.safe_load(campaign.read_text(encoding="utf-8"))
        scenario = config.get("scenario_overrides", {})
        for planner in config["planners"]:
            profile = planner.get("algo_config")
            roster[planner["algo"], profile] = (planner["key"], scenario)
    return [
        pytest.param(algo, profile, scenario, id=key)
        for (algo, profile), (key, scenario) in roster.items()
    ]


@pytest.mark.parametrize(("algo", "profile", "scenario"), _roster_profiles())
def test_release_planner_arrival_tolerance(algo: str, profile: str | None, scenario: dict) -> None:
    """The configured planner and its fallback must keep going until 0.20 m."""
    resolved_algo, config = resolve_episode_policy_runtime(
        default_algo=algo,
        algo_config_path=str(ROOT / profile) if profile else None,
        scenario=scenario,
        seed=1001,
        config_root=ROOT,
    )
    if resolved_algo in {"goal", "orca", "ppo"}:
        assert "goal_tolerance" not in config
        return
    assert CONFIG_BUILDERS[resolved_algo](config).goal_tolerance == 0.20
    if resolved_algo == "guarded_ppo":
        assert build_guarded_ppo_fallback(config).config.goal_tolerance == 0.20


def test_release_sacadrl_goal_lookahead() -> None:
    """The 0.2.0 campaign opts in and its inherited 0.0.8 profile keeps the default."""
    campaign = ROOT / "configs/benchmarks" / f"{CAMPAIGN_STEM}_main.yaml"
    planner = next(
        planner
        for planner in yaml.safe_load(campaign.read_text(encoding="utf-8"))["planners"]
        if planner["algo"] == "sacadrl"
    )
    for path, expected in (
        (planner["algo_config"], 5.0),
        ("configs/algos/socnav_release_v0_0_8.yaml", None),
    ):
        algo, config = _resolve_policy_search_candidate_runtime(
            default_algo="sacadrl", algo_config_path=str(ROOT / path), scenario={}, config_root=ROOT
        )
        assert algo == "sacadrl"
        settings = _build_socnav_config(config)
        assert getattr(settings, "goal_lookahead_m", None) == expected
