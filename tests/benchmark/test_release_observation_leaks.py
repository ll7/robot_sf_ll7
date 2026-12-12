"""Protect the observation boundary for each configured release planner."""

from copy import deepcopy
from functools import wraps
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from robot_sf.baselines.ppo import PPOPlanner
from robot_sf.benchmark.map_runner import map_runner, map_runner_env
from robot_sf.benchmark.map_runner.observation_digest import record_policy_observations
from robot_sf.common.robot_defaults import LEGACY_0_0_8_ROBOT_RADIUS
from robot_sf.gym_env.unified_config import RobotSimulationConfig
from robot_sf.nav.global_route import GlobalRoute
from robot_sf.nav.map_config import MapDefinition, MapDefinitionPool
from robot_sf.nav.obstacle import Obstacle
from robot_sf.planner.guarded_ppo import GuardedPPOAdapter
from robot_sf.planner.socnav_prediction import PredictionPlannerAdapter
from robot_sf.planner.socnav_sacadrl import SACADRLPlannerAdapter
from robot_sf.robot.differential_drive import DifferentialDriveSettings
from robot_sf.sensor.socnav_observation import SocNavObservationFusion
from robot_sf.sim.simulator import Simulator
from robot_sf.training.scenario_loader import resolve_observation_visibility

CAMPAIGN = Path(
    "configs/benchmarks/paper_experiment_matrix_v2_h600_s30_benchmark_data_v0_0_8_candidate_authored.yaml"
)
RELEASE_ARMS = yaml.safe_load(CAMPAIGN.read_text())["planners"]
ORIGIN = ((15.0, 15.0), 0.0)
FRONT = (18.0, 15.0)
REAR = (11.0, 15.0)
# Respectively behind the wall, outside 10 m, and behind FRONT.
HIDDEN = ((15.0, 20.0), (15.0, 3.0), (21.0, 15.0))


def _staged_map() -> MapDefinition:
    """Give the fixture a wall, a known route and an out-of-range goal."""
    square = ((14.9, 14.9), (15.1, 14.9), (15.1, 15.1))
    goal = ((27.0, 14.0), (28.0, 14.0), (28.0, 15.0))
    return MapDefinition(
        width=32.0,
        height=32.0,
        obstacles=[Obstacle([(14.0, 17.0), (16.0, 17.0), (16.0, 17.5), (14.0, 17.5)])],
        robot_spawn_zones=[square],
        ped_spawn_zones=[],
        robot_goal_zones=[goal],
        bounds=[(0, 32, 0, 0), (0, 32, 32, 32), (0, 0, 0, 32), (32, 32, 0, 32)],
        robot_routes=[
            GlobalRoute(
                spawn_id=0,
                goal_id=0,
                waypoints=[(15.0, 15.0), (21.0, 14.0), (27.5, 14.5)],
                spawn_zone=square,
                goal_zone=goal,
            )
        ],
        ped_goal_zones=[],
        ped_crowded_zones=[],
        ped_routes=[],
    )


@pytest.fixture
def scene(monkeypatch, tmp_path):
    """Provide deterministic ground truth and keep each two-step pair on one robot pose."""
    map_def = _staged_map()
    state = SimpleNamespace(
        positions=np.empty((0, 2)), inside_policy=False, inputs=[], detections=0
    )
    reset = Simulator.reset_state
    raw_position = Simulator.ped_pos
    raw_velocity = Simulator.ped_vel

    def reset_world(simulator):
        with monkeypatch.context() as setup:
            setup.setattr(Simulator, "ped_pos", raw_position)
            setup.setattr(Simulator, "ped_vel", raw_velocity)
            reset(simulator)
        simulator.robots[0].reset_state(ORIGIN)
        simulator.ped_radii = np.full(len(state.positions), 0.28)

    def build_config(scenario, **_kwargs):
        return RobotSimulationConfig(
            robot_config=DifferentialDriveSettings(radius=LEGACY_0_0_8_ROBOT_RADIUS),
            map_pool=MapDefinitionPool(map_defs={"leak_fixture": map_def}),
            map_id="leak_fixture",
            include_route_waypoints=True,
            observation_visibility=resolve_observation_visibility(
                scenario["observation_visibility"]
            ),
        )

    def positions(_simulator):
        assert not state.inside_policy, "planner read simulator pedestrian positions"
        return state.positions

    def velocities(_simulator):
        assert not state.inside_policy, "planner read simulator pedestrian velocities"
        return np.full_like(state.positions, 0.25)

    detect = SocNavObservationFusion._visible_pedestrian_mask

    def count_detection(fusion, *args, **kwargs):
        state.detections += 1
        return detect(fusion, *args, **kwargs)

    compute_metrics = map_runner.compute_all_metrics

    def check_metric_input(trajectory, **kwargs):
        # Even the hidden actors still contribute to ground-truth metrics.
        assert trajectory.peds_pos.shape[1] == len(state.positions)
        np.testing.assert_array_equal(
            trajectory.peds_pos, np.broadcast_to(state.positions, trajectory.peds_pos.shape)
        )
        return compute_metrics(trajectory, **kwargs)

    monkeypatch.setattr(map_runner, "compute_all_metrics", check_metric_input)
    monkeypatch.setattr(map_runner_env, "build_robot_config_from_scenario", build_config)
    monkeypatch.setattr(Simulator, "reset_state", reset_world)
    monkeypatch.setattr(Simulator, "step_once", lambda *_: None)
    monkeypatch.setattr(Simulator, "ped_pos", property(positions))
    monkeypatch.setattr(Simulator, "ped_vel", property(velocities))
    monkeypatch.setattr(SocNavObservationFusion, "_visible_pedestrian_mask", count_detection)
    _install_model_probes(monkeypatch, tmp_path, state)
    return state


def _install_model_probes(monkeypatch, tmp_path, state) -> None:
    """Capture model and guard inputs with deterministic inference."""
    extract_guard_state = GuardedPPOAdapter._extract_state

    def load_ppo(planner):
        # Keep the real PPO dictionary adapter and guard, with a deterministic network.
        def predict(observation, **_kwargs):
            state.inputs.append(deepcopy(observation))
            return np.zeros(2), None

        planner._model = SimpleNamespace(observation_space=None, predict=predict)

    def cadrl_model(_adapter):
        def predict(data):
            state.inputs.append(data.copy())
            return np.ones((1, 1))

        return SimpleNamespace(actions=np.zeros((1, 2)), predict=predict)

    def forecast(adapter, observations, mask):
        state.inputs.append((observations.copy(), mask.copy()))
        return np.repeat(observations[:, None, :2], adapter.config.predictive_horizon_steps, axis=1)

    def guard_input(adapter, observation):
        extracted = extract_guard_state(adapter, observation)
        if extracted is not None:
            state.inputs.append(tuple(array.copy() for array in extracted[-2:]))
        return extracted

    monkeypatch.setattr(PPOPlanner, "_load_model", load_ppo)
    monkeypatch.setattr(GuardedPPOAdapter, "_extract_state", guard_input)
    monkeypatch.setattr(SACADRLPlannerAdapter, "_ensure_model", cadrl_model)
    monkeypatch.setattr(PredictionPlannerAdapter, "_ensure_model", lambda _: None)
    monkeypatch.setattr(PredictionPlannerAdapter, "_predict_trajectories", forecast)
    # Checkpoint metadata may hash this path even when model inference is stubbed.
    checkpoint = tmp_path / "predictor.pt"
    checkpoint.touch()
    monkeypatch.setattr(PredictionPlannerAdapter, "_resolve_checkpoint_path", lambda _: checkpoint)


def _input_receipt(inputs):
    """Hash the tensors consumed by the forecast, PPO and guard boundaries."""
    record, receipt = record_policy_observations(lambda _: None, visibility=None)
    for payload in inputs:
        record(payload)
    return receipt


@pytest.mark.parametrize("arm", RELEASE_ARMS, ids=[arm["key"] for arm in RELEASE_ARMS])
@pytest.mark.parametrize("narrow", [False, True], ids=["default", "90deg"])
def test_release_arm_hidden_pedestrians_do_not_change_digest(scene, arm, narrow) -> None:
    """Compare every planner input with the same scene after removing hidden actors."""
    checkpoint_config = arm.get("algo_config")
    policy_config = yaml.safe_load(Path(checkpoint_config).read_text()) if checkpoint_config else {}
    visibility = {"fov_degrees": 90.0} if narrow else {}
    delivered = []

    def build_policy(*args, **kwargs):
        policy, metadata = map_runner.build_map_policy(*args, **kwargs)

        @wraps(policy)
        def record(observation):
            delivered.append(deepcopy(observation))
            scene.inside_policy = True
            try:
                return policy(observation)
            finally:
                scene.inside_policy = False

        return record, metadata

    def run(pedestrians, settings):
        scene.positions = np.array(pedestrians, dtype=np.float64)
        scene.inputs.clear()
        scene.detections = 0
        delivered.clear()
        row = map_runner._run_map_episode(
            {
                "name": "classic_doorway_medium",
                "map_id": "classic_doorway_medium",
                "ped_density": 0.0,
                "observation_visibility": settings,
                "include_route_waypoints": True,
            },
            1001,
            horizon=2,
            dt=0.1,
            record_forces=False,
            snqi_weights=None,
            snqi_baseline=None,
            algo=arm["algo"],
            algo_config=policy_config,
            algo_config_path=checkpoint_config,
            scenario_path=Path(yaml.safe_load(CAMPAIGN.read_text())["scenario_matrix"]),
            policy_builder=build_policy,
        )
        assert scene.detections == row["steps"] + 1  # Reset and each physics step.
        return row, list(delivered), deepcopy(scene.inputs)

    expected = [FRONT] if narrow else [FRONT, REAR]
    actual, observations, downstream = run([FRONT, REAR, *HIDDEN], visibility)
    reference, reference_obs, reference_downstream = run(expected, visibility)
    receipt = actual["algorithm_metadata"]["observation_digest"]
    assert receipt["steps"] == len(observations) == 2
    assert receipt["visibility"]["fov_degrees"] == (90.0 if narrow else 360.0)
    for received, clean in zip(observations, reference_obs, strict=True):
        count = int(received["pedestrians_count"][0])
        assert count == len(expected)
        assert sorted(map(tuple, received["pedestrians_positions"][:count])) == sorted(expected)
        np.testing.assert_array_equal(received["occupancy_grid"], clean["occupancy_grid"])
    assert receipt["sha256"] == reference["algorithm_metadata"]["observation_digest"]["sha256"]
    if arm["algo"] in {"prediction_planner", "predictive_mppi", "ppo", "guarded_ppo", "sacadrl"}:
        assert downstream
    assert _input_receipt(downstream) == _input_receipt(reference_downstream)

    # Prove the fixture can distinguish visibility from deletion. Static input and
    # ground-truth metrics for the same staged motion are identical.
    control, control_obs, _ = run([FRONT, REAR, *HIDDEN], {"enabled": False})
    assert control["algorithm_metadata"]["observation_digest"]["sha256"] != receipt["sha256"]
    for received, full in zip(observations, control_obs, strict=True):
        assert full["pedestrians_count"][0] == 5
        for key in (
            "goal_current",
            "goal_next",
            "robot_position",
            "robot_heading",
            "map_size",
            "route_waypoints",
        ):
            np.testing.assert_array_equal(received[key], full[key])
        np.testing.assert_array_equal(received["occupancy_grid"][0], full["occupancy_grid"][0])
        assert not np.array_equal(received["occupancy_grid"][1], full["occupancy_grid"][1])
    assert actual["termination_reason"] == control["termination_reason"]
    assert actual["metrics"]["min_distance"] == control["metrics"]["min_distance"]
