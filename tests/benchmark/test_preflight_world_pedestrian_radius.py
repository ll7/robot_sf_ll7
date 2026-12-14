"""Check that batch preflight builds each planner with the world's pedestrian radius.

The release presets for the 0.2.0 world carry no pedestrian radius; each episode binds
``simulation_config.ped_radius`` from its scenario. The batch preflight builds the planner
once before any episode, so it must bind the same radius or the planner either fails
(Guarded PPO, surface clearance with radius 0.0) or builds with a second, default radius.
"""

from dataclasses import replace
from pathlib import Path

import pytest

from robot_sf.benchmark.camera_ready._config import _load_campaign_scenarios, load_campaign_config
from robot_sf.benchmark.camera_ready._config_types import SeedPolicy
from robot_sf.benchmark.map_runner import map_runner
from robot_sf.benchmark.map_runner.map_runner import _preflight_policy, run_map_batch
from robot_sf.benchmark.map_runner_policies.map_runner_policy_resolution import (
    _PLANNER_PEDESTRIAN_RADIUS_FIELDS,
    _parse_algo_config,
)
from robot_sf.planner.guarded_ppo import build_guarded_ppo_config, build_guarded_ppo_fallback

ROOT = Path(__file__).resolve().parents[2]
SCOPED_SCENARIO_PATH = ROOT / "scoped_scenarios.json"
CAMPAIGN = (
    ROOT
    / "configs/benchmarks/paper_experiment_matrix_v2_h600_s30_benchmark_data_v0_2_0_main_w28.yaml"
)
SCHEMA = ROOT / "robot_sf/benchmark/schemas/episode.schema.v1.json"
WORLD_PED_RADIUS = 0.28


class _StopAfterPreflight(Exception):
    """Stop the batch once the preflight planner build has passed."""


class _FixedPPO:
    """Stand in for the PPO checkpoint so the test needs no model file."""

    def __init__(self, config, *, seed):
        self.config = config

    def step(self, _obs):
        return {"v": 0.0, "omega": 0.0}

    def close(self):
        pass


def _campaign():
    """Load the real campaign scenarios with one public development seed."""
    campaign = replace(
        load_campaign_config(CAMPAIGN), seed_policy=SeedPolicy(mode="fixed-list", seeds=(1001,))
    )
    return campaign, _load_campaign_scenarios(campaign)


def _world_radius_planners():
    """Campaign arms whose planner config takes its body radius from the world."""
    campaign, _ = _campaign()
    return [
        planner
        for planner in campaign.planners
        if planner.enabled and planner.algo in _PLANNER_PEDESTRIAN_RADIUS_FIELDS
    ]


def _bound_radii(algo: str, cfg: dict) -> list[float | None]:
    """Read every pedestrian radius slot the planner builder will use."""
    radii = [cfg.get(_PLANNER_PEDESTRIAN_RADIUS_FIELDS[algo])]
    if algo == "guarded_ppo":
        radii.append(cfg["fallback_risk_dwa"].get("pedestrian_radius_m"))
    return radii


@pytest.mark.parametrize("planner", _world_radius_planners(), ids=lambda planner: planner.key)
def test_batch_preflight_builds_planner_with_world_pedestrian_radius(
    planner, monkeypatch, tmp_path
):
    """Run the batch entry on 0.2.0 scenarios up to the end of the planner preflight."""
    _, scenarios = _campaign()
    assert scenarios[0]["simulation_config"]["ped_radius"] == WORLD_PED_RADIUS
    built = []
    real_build_policy = map_runner._build_policy

    def build_policy(algo, cfg, **kwargs):
        """Record the preflight config; build Guarded PPO for real, the others as stubs."""
        built.append(dict(cfg))
        if algo != "guarded_ppo":
            return (lambda _obs: (0.0, 0.0)), {}
        return real_build_policy(algo, cfg, **kwargs)

    def stop_after_preflight(_ctx):
        raise _StopAfterPreflight

    monkeypatch.setattr(map_runner, "PPOPlanner", _FixedPPO)
    monkeypatch.setattr(map_runner, "_build_policy", build_policy)
    monkeypatch.setattr(map_runner, "_validate_per_scenario_compatibility", stop_after_preflight)

    with pytest.raises(_StopAfterPreflight):
        run_map_batch(
            scenarios,
            tmp_path / "episodes.jsonl",
            SCHEMA,
            scenario_path=SCOPED_SCENARIO_PATH,
            algo=planner.algo,
            algo_config_path=str(planner.algo_config_path) if planner.algo_config_path else None,
            benchmark_profile=planner.benchmark_profile,
            socnav_missing_prereq_policy="fail-fast",
            resume=False,
        )

    assert len(built) == 1
    cfg = built[0]
    radii = _bound_radii(planner.algo, cfg)
    assert radii == [WORLD_PED_RADIUS] * len(radii)
    if planner.algo == "guarded_ppo":
        assert build_guarded_ppo_config(cfg).pedestrian_radius_m == WORLD_PED_RADIUS
        assert build_guarded_ppo_fallback(cfg).config.pedestrian_radius_m == WORLD_PED_RADIUS


@pytest.mark.parametrize(
    ("algo", "preset", "missing"),
    [
        ("guarded_ppo", "guarded_ppo_release_v0_2_0.yaml", "guard_pedestrian_radius_m"),
        ("risk_dwa", "risk_dwa_release_v0_2_0.yaml", "pedestrian_radius_m"),
        (
            "prediction_planner",
            "prediction_planner_release_v0_2_0.yaml",
            "predictive_pedestrian_radius",
        ),
        ("predictive_mppi", "predictive_mppi_release_v0_2_0.yaml", "predictive_pedestrian_radius"),
    ],
)
def test_preflight_refuses_surface_clearance_without_a_bound_radius(
    algo, preset, missing, monkeypatch
):
    """A release preset built without a 0.2.0 scenario fails before the planner is built."""

    def unexpected_build(*_args, **_kwargs):
        pytest.fail("Preflight built a planner without a pedestrian radius")

    monkeypatch.setattr(map_runner, "_build_policy", unexpected_build)
    config = _parse_algo_config(str(ROOT / "configs/algos" / preset))
    with pytest.raises(ValueError, match=f"no pedestrian radius.*{missing}"):
        _preflight_policy(
            algo=algo,
            algo_config=config,
            benchmark_profile="experimental",
            missing_prereq_policy="skip-with-warning",
            robot_kinematics="differential_drive",
        )
