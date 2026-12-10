"""Candidate regression tests for robot footprint and drive limits."""

import json
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest
from numba import njit

from robot_sf.benchmark.camera_ready._route_clearance import (
    RouteClearanceError,
    _assert_route_clearance_feasible,
    _build_route_clearance_warnings,
)
from robot_sf.benchmark.map_runner import map_runner_episode
from robot_sf.benchmark.map_runner.map_runner import _build_policy
from robot_sf.benchmark.map_runner.map_runner_env import build_env_config
from robot_sf.benchmark.spawn_preflight import (
    DEFAULT_CLEARANCE_MARGIN_M,
    DEFAULT_GRID_RESOLUTION_M,
    DEFAULT_RESPAWN_WINDOW_STEPS,
    _check_release_scenario,
    _verified_main_grid_probe,
)
from robot_sf.benchmark.step_trace_comparator import canonical_step_trace_digest
from robot_sf.gym_env.environment_factory import make_robot_env
from robot_sf.planner.risk_dwa import RiskDWAPlannerAdapter, build_risk_dwa_config
from robot_sf.robot.differential_drive import (
    DifferentialDriveMotion,
    DifferentialDriveSettings,
    DifferentialDriveState,
)
from robot_sf.training.scenario_loader import load_scenarios

SCENARIO = Path("configs/scenarios/single/francis2023_blind_corner.yaml")
SEED = 1001


@pytest.fixture
def observed_radii(monkeypatch):
    """Read the default radius through five production consumers."""
    scenario = load_scenarios(SCENARIO)[0]
    assert "radius" not in scenario.get("robot_config", {})
    config = build_env_config(scenario, scenario_path=SCENARIO)
    env = make_robot_env(config=config, seed=SEED, debug=False)
    try:
        observation, _ = env.reset(seed=SEED)
        simulator_radius = env.simulator.robots[0].config.radius
        observation_radius = observation["robot_radius"][0]
    finally:
        env.close()

    metric_radii = []
    original_compute = map_runner_episode.compute_all_metrics

    def capture_metric_input(episode, **kwargs):
        metric_radii.append(episode.robot_radius)
        return original_compute(episode, **kwargs)

    monkeypatch.setattr(map_runner_episode, "compute_all_metrics", capture_metric_input)
    row = map_runner_episode.run_map_episode(
        scenario,
        SEED,
        horizon=2,
        dt=0.1,
        algo="goal",
        record_forces=False,
        snqi_weights=None,
        snqi_baseline=None,
        scenario_path=SCENARIO,
        policy_builder=_build_policy,
        record_simulation_step_trace=True,
    )
    assert row["algorithm_metadata"]["simulation_step_trace"]["drive_limits"] == {
        "radius": 0.45,
        "max_angular_speed": 1.0,
        "max_angular_accel": 3.2,
        "max_linear_speed": 2.0,
        "max_linear_accel": 1.0,
        "max_linear_decel": 2.5,
    }
    spawn_row = _check_release_scenario(
        (
            scenario,
            str(SCENARIO),
            (SEED,),
            DEFAULT_CLEARANCE_MARGIN_M,
            DEFAULT_RESPAWN_WINDOW_STEPS,
            DEFAULT_GRID_RESOLUTION_M,
            False,
        )
    )["rows"][0]
    assert len(metric_radii) == 1
    return {
        "simulator": simulator_radius,
        "metrics": metric_radii[0],
        "spawn": spawn_row["robot_radius_m"],
        "observation": observation_radius,
        "episode row": row["effective_physics"]["clearance_definition"]["robot_radius_m"],
    }


@pytest.mark.parametrize("surface", ["simulator", "metrics", "spawn", "observation", "episode row"])
def test_foundation_radius_reaches_live_surfaces(observed_radii, surface):
    """An unoverridden scenario propagates the default radius."""
    assert observed_radii[surface] == pytest.approx(0.45)


def test_trace_rejects_missing_robot_radius():
    """Trace clearance cannot substitute a radius when configuration is absent."""
    malformed_config = SimpleNamespace(
        robot_config=SimpleNamespace(),
        sim_config=SimpleNamespace(ped_radius=0.28),
    )
    with pytest.raises(ValueError, match="radius"):
        map_runner_episode._trace_surface_radii_m(malformed_config)


def test_foundation_drive_brakes_faster_than_it_accelerates():
    """The loaded default binds its acceleration and braking to different caps."""
    config = DifferentialDriveSettings()
    motion = DifferentialDriveMotion(config)
    accelerating = DifferentialDriveState(velocity=(0.5, 0.0))
    braking = DifferentialDriveState(velocity=(0.5, 0.0))
    motion.move(accelerating, (100.0, 100.0), 0.1)
    motion.move(braking, (-100.0, 0.0), 0.1)
    assert accelerating.velocity[0] == pytest.approx(0.60)
    assert braking.velocity[0] == pytest.approx(0.25)
    assert accelerating.velocity[1] == pytest.approx(0.32)
    assert config.max_angular_speed == pytest.approx(1.0)


def test_release_planner_radius_follows_environment_on_each_bind():
    """Reusing a surface-clearance planner takes the current body dimensions."""
    config = build_risk_dwa_config({"clearance_model": "surface_v2"})
    planner = RiskDWAPlannerAdapter(config)
    for radius in (0.45, 0.60, 1.0):
        planner.bind_env(
            SimpleNamespace(
                config=SimpleNamespace(robot_config=DifferentialDriveSettings(radius=radius))
            )
        )
        assert planner.config.robot_radius_m == radius
    assert config.robot_radius_m is None

    invalid_env = SimpleNamespace(config=SimpleNamespace(robot_config=SimpleNamespace()))
    with pytest.raises(ValueError, match="radius is missing"):
        planner.bind_env(invalid_env)

    conflicting = RiskDWAPlannerAdapter(build_risk_dwa_config({"robot_radius_m": 1.0}))
    env = SimpleNamespace(config=SimpleNamespace(robot_config=DifferentialDriveSettings()))
    with pytest.raises(ValueError, match="radius .* differs from environment"):
        conflicting.bind_env(env)


@pytest.mark.parametrize(
    "matrix_name",
    [
        "classic_interactions_francis2023_foundation_v1.yaml",
        "classic_interactions_francis2023_release_v0_2_0.yaml",
    ],
)
def test_doorway_route_exception_requires_the_pinned_declaration(matrix_name):
    """The same impassable opening is rejected without its exact probe declaration."""
    matrix = Path("configs/scenarios") / matrix_name
    probe = next(
        row for row in load_scenarios(matrix) if row["name"] == "francis2023_narrow_doorway"
    )
    assert _verified_main_grid_probe(probe, matrix)
    # Campaign preflight resolves manifest-relative map paths before this check.
    probe["map_file"] = str((matrix.parent / probe["map_file"]).resolve())
    warnings = _build_route_clearance_warnings([probe])
    assert warnings[0]["min_clearance_margin_m"] == pytest.approx(-0.05)
    _assert_route_clearance_feasible(warnings)

    undeclared = deepcopy(probe)
    undeclared["infeasibility_probe"]["opening_width_m"] = 0.85
    assert not _verified_main_grid_probe(undeclared, matrix)
    with pytest.raises(RouteClearanceError, match="geometrically impossible"):
        _assert_route_clearance_feasible(_build_route_clearance_warnings([undeclared]))


def test_frozen_doorway_replays_the_historical_state_digest():
    """Seed 1001 reproduces the Goal trace with observation evidence enabled."""

    # Other simulators can compile a strict square before the legacy wall force runs.
    @njit
    def strict_square(value: float) -> float:
        return pow(value, 2)

    strict_square(2.0)
    matrix = Path("configs/scenarios/classic_interactions_francis2023_release_0_0_8_v1.yaml")
    scenario = next(
        row for row in load_scenarios(matrix) if row["name"] == "francis2023_narrow_doorway"
    )
    # Campaign workers receive the scoped scenario as serialized JSON.
    scenario = json.loads(json.dumps(scenario))
    row = map_runner_episode.run_map_episode(
        scenario,
        SEED,
        horizon=400,
        dt=0.1,
        algo="goal",
        record_forces=False,
        snqi_weights=None,
        snqi_baseline=None,
        scenario_path=matrix,
        policy_builder=_build_policy,
        record_simulation_step_trace=True,
    )
    assert row["steps"] == 107
    assert row["episode_id"] == "francis2023_narrow_doorway--1001--915f9e781540d671"
    assert row["config_hash"] == "915f9e781540d671"
    assert row["effective_physics"]["clearance_definition"]["robot_radius_m"] == 1.0
    trace = row["algorithm_metadata"]["simulation_step_trace"]
    # Exclude applied plant velocity, which the historical digest did not cover.
    # The reference now includes the action kind and units added in #10749.
    for step in trace["steps"]:
        step["planner"].pop("applied_plant_velocity", None)
    assert canonical_step_trace_digest(trace) == (
        "8dbf2cc8194227a08317498c5511207cad7da0e0a95cdcf058f54b5cccd43c90"
    )


def test_frozen_wall_rounding_stays_out_of_serialized_settings():
    """The verified replay selects its rounding without changing the saved configuration."""
    matrix = Path("configs/scenarios/classic_interactions_francis2023_release_0_0_8_v1.yaml")
    scenario = next(
        row for row in load_scenarios(matrix) if row["name"] == "francis2023_narrow_doorway"
    )
    settings = build_env_config(dict(scenario), scenario_path=matrix).sim_config

    assert settings.frozen_wall_distance is True
    assert "frozen_wall_distance" not in settings.to_dict()
