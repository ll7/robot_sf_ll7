"""Check the pedestrian body size used by the foundation campaign planners."""

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from robot_sf.benchmark.camera_ready._config import _load_campaign_scenarios, load_campaign_config
from robot_sf.benchmark.camera_ready._config_types import SeedPolicy
from robot_sf.benchmark.map_runner.map_runner import _run_map_episode
from robot_sf.benchmark.map_runner_policies.map_runner_policy_resolution import (
    _build_socnav_config,
    _resolve_policy_search_candidate_runtime,
    resolve_episode_policy_runtime,
)
from robot_sf.planner import socnav_sampling_v2
from robot_sf.planner.guarded_ppo import build_guarded_ppo_config, build_guarded_ppo_fallback
from robot_sf.planner.hybrid_rule_local_planner import (
    HybridRuleLocalPlannerAdapter,
    build_hybrid_rule_local_planner_config,
)
from robot_sf.planner.predictive_mppi import build_predictive_mppi_config
from robot_sf.planner.risk_dwa import build_risk_dwa_config
from robot_sf.planner.socnav import (
    ORCAPlannerAdapter,
    SACADRLPlannerAdapter,
    SamplingPlannerAdapter,
)
from robot_sf.training.scenario_loader import (
    FROZEN_ROBOT_PLANT_SOURCE,
    build_robot_config_from_scenario,
)

ROOT = Path(__file__).resolve().parents[2]
SCOPED_SCENARIO_PATH = ROOT / "scoped_scenarios.json"
CAMPAIGNS = ROOT / "configs/benchmarks"
STEM = "paper_experiment_matrix_v2_h600_s30_benchmark_data"
LEGACY = CAMPAIGNS / f"{STEM}_v0_0_8_candidate_authored.yaml"
FOUNDATION_ARMS = ("main", "legacy_planner_caps", "speed_spread")
LEGACY_PLANT = CAMPAIGNS / f"{STEM}_v0_2_0_legacy_plant.yaml"


def _load_test_campaign(path: Path):
    """Apply the real campaign scenario settings with a public development seed."""
    campaign = replace(
        load_campaign_config(path), seed_policy=SeedPolicy(mode="fixed-list", seeds=(1001,))
    )
    return campaign, _load_campaign_scenarios(campaign)


def _resolve(planner, scenario: dict) -> tuple[str, dict]:
    """Resolve the same per-scenario contract used for an episode and for resume."""
    return resolve_episode_policy_runtime(
        default_algo=planner.algo,
        algo_config_path=str(planner.algo_config_path) if planner.algo_config_path else None,
        scenario=scenario,
        seed=1001,
        config_root=ROOT,
    )


def _sampling_radii(config: dict, observation: dict, monkeypatch) -> tuple[float, ...]:
    """Record the observed body radius that enters the sampling rollout."""
    used_radii = []
    repulsion_direction = socnav_sampling_v2._repulsion_direction

    def capture_radius(cfg, robot_pos, goal_dir, peds, robot_radius, ped_radius):
        used_radii.append(ped_radius)
        return repulsion_direction(cfg, robot_pos, goal_dir, peds, robot_radius, ped_radius)

    with monkeypatch.context() as patch:
        patch.setattr(socnav_sampling_v2, "_repulsion_direction", capture_radius)
        SamplingPlannerAdapter(_build_socnav_config(config)).plan(observation)
    assert used_radii
    return tuple(used_radii)


def _native_orca_radii(config: dict, observation: dict, *, env=None) -> tuple[float, ...]:
    """Read the actual pedestrian radii from the native simulator after one ORCA step."""
    adapter = ORCAPlannerAdapter(_build_socnav_config(config), allow_fallback=False)
    if env is not None:
        adapter.bind_env(env)
    adapter.plan(observation)
    simulator = adapter._rvo2_sim
    assert simulator is not None
    return tuple(simulator.getAgentRadius(ped_id) for ped_id in adapter._rvo2_ped_ids)


def _planning_radii(algo: str, config: dict, observation: dict) -> tuple[float, ...]:
    """Read radius inputs used by the selected planners and fallback paths."""
    if algo == "prediction_planner":
        return (_build_socnav_config(config).predictive_pedestrian_radius,)
    if algo == "predictive_mppi":
        return (build_predictive_mppi_config(config).socnav.predictive_pedestrian_radius,)
    if algo == "risk_dwa":
        return (build_risk_dwa_config(config).pedestrian_radius_m,)
    if algo == "guarded_ppo":
        return (
            build_guarded_ppo_config(config).pedestrian_radius_m,
            build_guarded_ppo_fallback(config).config.pedestrian_radius_m,
        )
    if algo == "social_force":
        return (_build_socnav_config(config).social_force_ped_v3_default_ped_radius,)
    if algo == "hybrid_rule_local_planner":
        hybrid = HybridRuleLocalPlannerAdapter(build_hybrid_rule_local_planner_config(config))
        return (hybrid._extract_state(observation)["ped_radius"],)
    if algo == "orca":
        return _native_orca_radii(config, observation)
    if algo == "sacadrl":
        return (SACADRLPlannerAdapter()._normalize_pedestrians(observation["pedestrians"])[2],)
    if algo in {"goal", "ppo"}:
        # Goal has no pedestrian geometry. PPO consumes the checkpoint's sensor payload.
        return ()
    pytest.fail(f"Classify the pedestrian geometry for new foundation planner {algo!r}")


@pytest.mark.parametrize("arm", FOUNDATION_ARMS)
def test_foundation_planners_use_world_pedestrian_radius(arm, monkeypatch):
    """Use the actual scenarios and roster for each world arm."""
    campaign, scenarios = _load_test_campaign(CAMPAIGNS / f"{STEM}_v0_2_0_{arm}.yaml")
    for scenario in scenarios:
        try:
            world = build_robot_config_from_scenario(scenario, scenario_path=SCOPED_SCENARIO_PATH)
        except ValueError as exc:
            if arm == "speed_spread" and str(exc) == (
                "simulation_config contains unknown keys: desired_speed_high, "
                "desired_speed_low, desired_speed_sampling"
            ):
                pytest.xfail("#10707: the speed-spread world must build before campaign admission")
            raise
        assert world.sim_config.ped_radius == 0.28
        obs = {
            "robot": {"position": [0.0, 0.0], "heading": [0.0], "radius": [0.45]},
            "goal": {"current": [5.0, 0.0]},
            "pedestrians": {
                "count": [1],
                "positions": [[2.0, 1.3]],
                "velocities": [[0.2, 0.0]],
                "radius": [world.sim_config.ped_radius],
            },
            "sim": {"timestep": [world.sim_config.time_per_step_in_secs]},
        }
        for planner in campaign.planners:
            if not planner.enabled:
                continue
            algo, config = _resolve(planner, scenario)
            radii = (
                _sampling_radii(config, obs, monkeypatch)
                if algo == "socnav_sampling"
                else _planning_radii(algo, config, obs)
            )
            for radius in radii:
                assert radius == pytest.approx(0.28), (scenario["name"], planner.key, algo)


def _run_radius_override_episode(algo, scenario, config, *, horizon=None, **kwargs):
    """Run one benchmark episode through policy construction and row serialization."""
    return _run_map_episode(
        scenario,
        1001,
        horizon=horizon,
        dt=None,
        record_forces=False,
        snqi_weights=None,
        snqi_baseline=None,
        algo=algo,
        scenario_path=SCOPED_SCENARIO_PATH,
        algo_config=config,
        **kwargs,
    )


def test_diagnostic_planner_radius_override_records_supplied_and_effective_values():
    """An allowed explicit override reaches the planner and appears in the row."""
    _, scenarios = _load_test_campaign(LEGACY_PLANT)
    scenario = dict(scenarios[0])
    # Use the same authored map in an ad hoc episode without the frozen matrix binding.
    scenario.pop(FROZEN_ROBOT_PLANT_SOURCE)
    scenario["metadata"] = {
        key: value for key, value in scenario["metadata"].items() if key != "scenario_horizon"
    }
    config = {"pedestrian_radius_m": 0.4, "planner_pedestrian_radius_override_m": 0.33}
    episode = _run_radius_override_episode("risk_dwa", scenario, config, horizon=1)

    metadata = episode["algorithm_metadata"]
    assert build_risk_dwa_config(metadata["config"]).pedestrian_radius_m == 0.33
    assert metadata["planner_pedestrian_radius_overrides"] == {
        "pedestrian_radius_m": {
            "supplied_m": 0.33,
            "effective_m": 0.33,
            "source": "planner_pedestrian_radius_override_m",
        }
    }


@pytest.mark.parametrize(
    ("algo", "config"),
    [
        ("risk_dwa", {"planner_pedestrian_radius_override_m": 0.33}),
        (
            "guarded_ppo",
            {"fallback_risk_dwa": {"planner_pedestrian_radius_override_m": 0.33}},
        ),
    ],
)
@pytest.mark.parametrize("arm", ["main", "legacy_plant"])
def test_foundation_release_rejects_radius_override_before_planner_construction(arm, algo, config):
    """Reject explicit inputs on the release world, including a nested fallback."""
    _, scenarios = _load_test_campaign(CAMPAIGNS / f"{STEM}_v0_2_0_{arm}.yaml")

    def unexpected_builder(*_args, **_kwargs):
        pytest.fail("Release radius override reached planner construction")

    with pytest.raises(ValueError, match="planner pedestrian radius override.*release"):
        _run_radius_override_episode(algo, scenarios[0], config, policy_builder=unexpected_builder)


@pytest.mark.parametrize("arm", FOUNDATION_ARMS)
@pytest.mark.parametrize(
    "planner_key", ["orca", "scenario_adaptive_hybrid_orca_v2_bottleneck_yield_v4"]
)
@pytest.mark.parametrize("world_radius", [0.28, 0.25], ids=["nominal", "sensitivity"])
def test_foundation_orca_uses_native_body_radius_and_stationary_margin(
    arm, planner_key, world_radius
):
    """Check both ORCA entry points against moving and stationary native agents."""
    campaign, scenarios = _load_test_campaign(CAMPAIGNS / f"{STEM}_v0_2_0_{arm}.yaml")
    scenario = next(row for row in scenarios if row["name"] == "francis2023_leave_group")
    if world_radius != 0.28:
        scenario["simulation_config"]["ped_radius"] = world_radius
    planner = next(spec for spec in campaign.planners if spec.key == planner_key)
    algo, config = _resolve(planner, scenario)
    assert algo == "orca"
    observation = {
        "robot": {"position": [0.0, 0.0], "heading": [0.0], "radius": [0.45]},
        "goal": {"current": [5.0, 0.0]},
        "pedestrians": {
            "count": [2],
            "positions": [[2.0, 1.3], [3.0, -0.5]],
            "velocities": [[0.2, 0.0], [0.0, 0.0]],
            # Distinct from the world so an ignored configured radius fails.
            "radius": [0.41],
        },
        "sim": {"timestep": [0.1]},
    }
    assert _native_orca_radii(config, observation) == pytest.approx(
        (world_radius, world_radius + 0.12)
    )
    adapter_config = _build_socnav_config(config)
    assert adapter_config.orca_stationary_share == 0.5
    assert adapter_config.orca_stationary_braking is False
    assert adapter_config.orca_velocity_conversion == "forward_only"
    if arm == "legacy_planner_caps":
        assert adapter_config.max_linear_speed == (2.0 if planner_key == "orca" else 1.15)


def test_frozen_legacy_orca_keeps_standing_pedestrian_as_an_agent():
    """Keep the original stationary-agent model for the verified frozen comparator."""
    campaign, scenarios = _load_test_campaign(LEGACY_PLANT)
    scenario = next(row for row in scenarios if row["name"] == "francis2023_leave_group")
    world = build_robot_config_from_scenario(scenario, scenario_path=SCOPED_SCENARIO_PATH)
    planner = next(spec for spec in campaign.planners if spec.key == "orca")
    _, config = _resolve(planner, scenario)
    observation = {
        "robot": {"position": [0.0, 0.0], "heading": [0.0], "radius": [1.0]},
        "goal": {"current": [5.0, 0.0]},
        "pedestrians": {
            "count": [1],
            "positions": [[2.0, 1.3]],
            "velocities": [[0.0, 0.0]],
            "radius": [0.4],
        },
        "sim": {"timestep": [0.1]},
    }
    assert _native_orca_radii(
        config, observation, env=SimpleNamespace(env_config=world)
    ) == pytest.approx((0.4,))


def test_legacy_replay_config_bytes():
    """Keep the frozen roster's effective configuration serialization byte-identical."""

    def dump(value):
        return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()

    for path in (LEGACY, LEGACY_PLANT):
        campaign, scenarios = _load_test_campaign(path)
        for scenario in scenarios:
            for planner in campaign.planners:
                planner_path = planner.algo_config_path
                original = _resolve_policy_search_candidate_runtime(
                    default_algo=planner.algo,
                    algo_config_path=str(planner_path) if planner_path else None,
                    scenario=scenario,
                    config_root=ROOT,
                )
                assert dump(_resolve(planner, scenario)) == dump(original)
