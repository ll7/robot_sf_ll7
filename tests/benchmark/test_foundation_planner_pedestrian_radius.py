"""Check the pedestrian body size used by the foundation campaign planners."""

import json
from pathlib import Path

import pytest
import yaml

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
from robot_sf.training.scenario_loader import build_robot_config_from_scenario, load_scenarios

ROOT = Path(__file__).resolve().parents[2]
CAMPAIGNS = ROOT / "configs/benchmarks"
STEM = "paper_experiment_matrix_v2_h600_s30_benchmark_data"
LEGACY = CAMPAIGNS / f"{STEM}_v0_0_8_candidate_authored.yaml"
FOUNDATION = CAMPAIGNS / f"{STEM}_v0_2_0_main.yaml"
RADIUS_SWITCH = "planner_pedestrian_radius_from_world"


def _read(path: Path) -> dict:
    """Return the YAML mapping under test."""
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _scenario(path: Path, **overrides) -> dict:
    """Use a real crossing scenario and override only its simulation settings."""
    scenario = load_scenarios(path)[0]
    return {**scenario, "simulation_config": {**scenario["simulation_config"], **overrides}}


def _resolve(planner: dict, scenario: dict) -> tuple[str, dict]:
    """Resolve the same per-scenario contract used for an episode and for resume."""
    path = planner.get("algo_config")
    return resolve_episode_policy_runtime(
        default_algo=planner["algo"],
        algo_config_path=str(ROOT / path) if path else None,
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
        observed_radius = ORCAPlannerAdapter._extract_pedestrians(observation["pedestrians"])[3]
        return (config.get("orca_pedestrian_radius_m", observed_radius),)
    if algo == "sacadrl":
        return (SACADRLPlannerAdapter()._normalize_pedestrians(observation["pedestrians"])[2],)
    if algo in {"goal", "ppo"}:
        # Goal has no pedestrian geometry. PPO consumes the checkpoint's sensor payload.
        return ()
    pytest.fail(f"Classify the pedestrian geometry for new foundation planner {algo!r}")


@pytest.mark.parametrize("campaign_path", [FOUNDATION if FOUNDATION.is_file() else LEGACY])
@pytest.mark.parametrize("radius_override", [None, 0.25], ids=["nominal", "sensitivity"])
def test_foundation_planners_use_world_pedestrian_radius(
    campaign_path, radius_override, monkeypatch
):
    """Bind physical radii for the 14 campaign arms, including scenario-switched ORCA."""
    campaign = _read(campaign_path)
    legacy = _read(LEGACY)
    if campaign_path == LEGACY:
        # Until the successor campaign lands, it uses the authored 0.0.8 roster.
        overrides = {RADIUS_SWITCH: True, "ped_radius": 0.28}
    else:
        overrides = campaign["scenario_overrides"]["simulation_config"]
        assert overrides[RADIUS_SWITCH] is True
    if radius_override is not None:
        overrides = {**overrides, "ped_radius": radius_override}
    scenario_path = ROOT / legacy["scenario_matrix"]
    scenario = _scenario(scenario_path, **overrides)
    # Exercise the actual world-loader path independently of policy resolution.
    world = build_robot_config_from_scenario(
        _scenario(scenario_path, ped_radius=overrides["ped_radius"]), scenario_path=scenario_path
    )
    assert world.sim_config.ped_radius == (0.28 if radius_override is None else radius_override)
    obs = {
        "robot": {"position": [0.0, 0.0], "heading": [0.0], "radius": [0.45]},
        "goal": {"current": [5.0, 0.0]},
        "pedestrians": {
            "count": [1],
            "positions": [[2.0, 1.3]],
            "velocities": [[0.0, 0.0]],
            "radius": [world.sim_config.ped_radius],
        },
        "sim": {"timestep": [world.sim_config.time_per_step_in_secs]},
    }
    for planner in campaign["planners"]:
        scenarios = [scenario]
        if path := planner.get("algo_config"):
            switches = _read(ROOT / path).get("scenario_algo_overrides", {})
            scenarios.extend({**scenario, "name": name} for name in switches)
        for case in scenarios:
            algo, config = _resolve(planner, case)
            radii = (
                _sampling_radii(config, obs, monkeypatch)
                if algo == "socnav_sampling"
                else _planning_radii(algo, config, obs)
            )
            for radius in radii:
                assert radius == pytest.approx(world.sim_config.ped_radius), (planner["key"], algo)
    configured_world = build_robot_config_from_scenario(scenario, scenario_path=scenario_path)
    assert configured_world.sim_config.ped_radius == world.sim_config.ped_radius


def test_foundation_world_radius_replaces_explicit_orca_radius():
    """The versioned ORCA selector follows an authored sensitivity radius."""
    source = {"orca_pedestrian_radius_m": 0.28, "orca_obstacle_margin": 0.12}
    _, config = resolve_episode_policy_runtime(
        default_algo="orca",
        algo_config_path=None,
        algo_config=source,
        scenario={"simulation_config": {RADIUS_SWITCH: True, "ped_radius": 0.25}},
        seed=1001,
    )
    assert config == {"orca_pedestrian_radius_m": 0.25, "orca_obstacle_margin": 0.12}
    assert source["orca_pedestrian_radius_m"] == 0.28


def test_legacy_replay_config_bytes():
    """Keep the frozen roster's effective configuration serialization byte-identical."""
    campaign = _read(LEGACY)
    scenario_path = ROOT / campaign["scenario_matrix"]

    def dump(value):
        return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()

    for scenario in load_scenarios(scenario_path):
        for planner in campaign["planners"]:
            path = planner.get("algo_config")
            original = _resolve_policy_search_candidate_runtime(
                default_algo=planner["algo"],
                algo_config_path=str(ROOT / path) if path else None,
                scenario=scenario,
                config_root=ROOT,
            )
            assert dump(_resolve(planner, scenario)) == dump(original)
