"""Tests for predictive MPPI planner wiring and deterministic behavior."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import yaml

from robot_sf.planner.predictive_mppi import (
    PredictiveMPPIAdapter,
    build_predictive_mppi_config,
)
from robot_sf.robot.differential_drive import DifferentialDriveRobot, DifferentialDriveSettings


def _obs(
    *,
    robot=(0.0, 0.0),
    heading=0.0,
    speed=0.2,
    goal=(2.0, 0.0),
    ped_positions=None,
    ped_velocities=None,
) -> dict[str, object]:
    """Build the compact observation payload consumed by predictive MPPI tests."""
    ped_positions = [] if ped_positions is None else ped_positions
    ped_velocities = [] if ped_velocities is None else ped_velocities
    return {
        "robot": {
            "position": np.asarray(robot, dtype=float),
            "heading": np.asarray([heading], dtype=float),
            "speed": np.asarray([speed], dtype=float),
            "radius": np.asarray([0.25], dtype=float),
        },
        "goal": {
            "current": np.asarray(goal, dtype=float),
            "next": np.asarray(goal, dtype=float),
        },
        "pedestrians": {
            "positions": np.asarray(ped_positions, dtype=float),
            "velocities": np.asarray(ped_velocities, dtype=float),
            "count": np.asarray([len(ped_positions)], dtype=float),
            "radius": 0.25,
        },
    }


class _StubPredictor:
    """Predictor test double exposing the subset used by the MPPI adapter."""

    def __init__(
        self,
        future: np.ndarray,
        *,
        anchor: tuple[float, float] = (0.3, 0.0),
        path_penalty_scale: float = 0.0,
    ) -> None:
        self.future = future
        self.anchor = anchor
        self.path_penalty_scale = path_penalty_scale
        self.config = type("Cfg", (), {"predictive_rollout_dt": 0.2})

    def _socnav_fields(self, observation: dict[str, object]) -> tuple[dict, dict, dict]:
        """Return robot, goal, and pedestrian dictionaries from the observation."""
        return observation["robot"], observation["goal"], observation["pedestrians"]  # type: ignore[index]

    def _as_1d_float(self, values: object, *, pad: int | None = None) -> np.ndarray:
        """Convert values to a one-dimensional float array with optional padding."""
        arr = np.atleast_1d(np.asarray(values, dtype=float))
        if pad is not None and arr.size < pad:
            arr = np.pad(arr, (0, pad - arr.size), constant_values=0.0)
        return arr

    def _build_model_input(
        self, observation: dict[str, object]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        """Build zeroed model inputs sized to the pedestrian count."""
        ped = observation["pedestrians"]  # type: ignore[index]
        count = int(np.asarray(ped["count"], dtype=float)[0])  # type: ignore[index]
        return (
            np.zeros((count, 4), dtype=np.float32),
            np.ones((count,), dtype=np.float32),
            np.zeros(2, dtype=float),
            0.0,
        )

    def _predict_trajectories(self, state: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """Return the configured future trajectories."""
        del state, mask
        return self.future

    def _effective_rollout_steps(self, *, future_peds: np.ndarray, mask: np.ndarray) -> int:
        """Use the full configured future horizon."""
        del mask
        return int(future_peds.shape[1])

    def _risk_speed_cap_ratio(self, *, future_peds: np.ndarray, mask: np.ndarray) -> float:
        """Disable speed capping in tests unless the adapter applies it."""
        del future_peds, mask
        return 1.0

    def _min_obstacle_clearance(self, point: np.ndarray, observation: dict[str, object]) -> float:
        """Return a large obstacle clearance for pedestrian-focused tests."""
        del point, observation
        return 10.0

    def _path_penalty(
        self,
        *,
        robot_pos: np.ndarray,
        direction: np.ndarray,
        observation: dict[str, object],
        base_distance: float,
        num_samples: int,
    ) -> tuple[float, float]:
        """Return no path penalty for deterministic candidate scoring."""
        del robot_pos, observation, base_distance, num_samples
        return self.path_penalty_scale * float(np.linalg.norm(direction)), 0.0

    def plan(self, observation: dict[str, object]) -> tuple[float, float]:
        """Return the configured fallback anchor command."""
        del observation
        return self.anchor


def test_predictive_mppi_exposes_nested_predictor_provenance() -> None:
    """Campaign metadata can prove that the nested learned predictor loaded."""
    planner = PredictiveMPPIAdapter(build_predictive_mppi_config({}), allow_fallback=True)

    class _DiagnosticPredictor:
        def foresight_diagnostics(self) -> dict[str, object]:
            return {
                "foresight_prediction": {
                    "load_status": "loaded",
                    "fallback_used": False,
                }
            }

        def foresight_degraded(self) -> bool:
            return False

    planner._predictor = _DiagnosticPredictor()  # type: ignore[assignment]

    assert planner.foresight_diagnostics() == {
        "foresight_prediction": {"load_status": "loaded", "fallback_used": False}
    }
    assert planner.foresight_degraded() is False


def test_predictive_mppi_is_deterministic_for_fixed_seed() -> None:
    """Two planners with identical seed and predictor should return same action."""
    cfg = build_predictive_mppi_config({"random_seed": 7, "sample_count": 24, "iterations": 2})
    planner_a = PredictiveMPPIAdapter(cfg, allow_fallback=True)
    planner_b = PredictiveMPPIAdapter(cfg, allow_fallback=True)
    future = np.zeros((2, 8, 2), dtype=np.float32)
    future[0, :, :] = np.array([0.9, 0.2], dtype=np.float32)
    future[1, :, :] = np.array([1.1, -0.2], dtype=np.float32)
    planner_a._predictor = _StubPredictor(future, anchor=(0.35, 0.0))
    planner_b._predictor = _StubPredictor(future, anchor=(0.35, 0.0))
    observation = _obs(ped_positions=[(0.9, 0.2), (1.1, -0.2)])
    assert planner_a.plan(observation) == planner_b.plan(observation)


@pytest.mark.parametrize("allow_backwards", [False, True], ids=["forward-only", "reverse-enabled"])
def test_predictive_mppi_plans_with_tiny_forward_acceleration(allow_backwards: bool) -> None:
    """Forward commands remain viable even when a reverse stop would be impractical."""
    config = build_predictive_mppi_config(
        {"clearance_model": "surface_v2", "rollout_dt": 0.1, "sample_count": 8, "iterations": 1}
    )
    planner = PredictiveMPPIAdapter(config)
    planner._predictor = _StubPredictor(np.zeros((0, 8, 2), dtype=np.float32))
    settings = DifferentialDriveSettings(
        allow_backwards=allow_backwards, max_linear_accel=1e-310, max_linear_decel=1.0
    )
    planner.bind_env(
        SimpleNamespace(
            simulator=SimpleNamespace(robots=[SimpleNamespace(config=settings)]),
            _get_static_grid_obstacles=lambda: ([], []),
        )
    )
    command = planner.plan(_obs(speed=0.0))

    assert 0.0 < command[0] <= settings.max_linear_speed
    assert abs(command[1]) <= settings.max_angular_speed


def test_predictive_mppi_reverse_command_matches_scalar_drive(monkeypatch) -> None:
    """Unequal drive limits preserve the scalar command when backing near a wall."""
    config = build_predictive_mppi_config(
        {"clearance_model": "surface_v2", "rollout_dt": 0.1, "sample_count": 16, "iterations": 2}
    )
    settings = DifferentialDriveSettings(
        allow_backwards=True, max_linear_accel=0.5, max_linear_decel=0.8
    )
    env = SimpleNamespace(
        simulator=SimpleNamespace(robots=[SimpleNamespace(config=settings)]),
        _get_static_grid_obstacles=lambda: ([[(-0.65, -2.0), (-0.65, 2.0)]], []),
    )
    candidate = PredictiveMPPIAdapter(config)
    reference = PredictiveMPPIAdapter(config)
    for planner in (candidate, reference):
        planner._predictor = _StubPredictor(np.zeros((0, 8, 2), dtype=np.float32))
        planner.bind_env(env)

    def scalar_rollouts(batch, observation, robot_pos, heading):
        return [
            reference._recovery_drive_rollout(sequence, observation, robot_pos, heading)
            for sequence in batch
        ]

    monkeypatch.setattr(reference, "_batch_native_rollouts", scalar_rollouts)
    observation = _obs(speed=-0.2)

    assert candidate.plan(observation) == reference.plan(observation)


def test_predictive_mppi_caches_absent_grid_payload_and_accepts_full_elite_fraction(
    monkeypatch,
) -> None:
    """Predictive MPPI should cache a missing grid and keep full-elite configs valid."""
    cfg = build_predictive_mppi_config(
        {"sample_count": 8, "elite_fraction": 1.0, "iterations": 1, "horizon_steps": 4}
    )
    planner = PredictiveMPPIAdapter(cfg, allow_fallback=True)
    planner._predictor = _StubPredictor(np.zeros((0, 4, 2), dtype=np.float32))
    calls = 0

    def _extract_grid_payload(_observation):
        nonlocal calls
        calls += 1

    monkeypatch.setattr(planner, "_extract_grid_payload", _extract_grid_payload)

    linear, angular = planner.plan(_obs())

    assert calls == 1
    assert 0.0 <= linear <= planner.config.max_linear_speed
    assert abs(angular) <= planner.config.max_angular_speed


def test_predictive_mppi_stops_at_goal() -> None:
    """Planner should stop immediately when already within goal tolerance."""
    cfg = build_predictive_mppi_config({"goal_tolerance": 0.3})
    planner = PredictiveMPPIAdapter(cfg, allow_fallback=True)
    planner._predictor = _StubPredictor(np.zeros((0, 8, 2), dtype=np.float32))
    assert planner.plan(_obs(goal=(0.1, 0.0))) == (0.0, 0.0)


def test_predictive_mppi_goal_target_versions_follow_route_contract() -> None:
    """MPPI's optimizer tracks the current stage, including a final zero sentinel."""
    legacy = PredictiveMPPIAdapter(
        build_predictive_mppi_config({"sample_count": 8, "iterations": 1, "horizon_steps": 4}),
        allow_fallback=True,
    )
    corrected = PredictiveMPPIAdapter(
        build_predictive_mppi_config(
            {
                "goal_target_version": "active_waypoint_v2",
                "sample_count": 8,
                "iterations": 1,
                "horizon_steps": 4,
            }
        ),
        allow_fallback=True,
    )
    for planner in (legacy, corrected):
        planner._predictor = _StubPredictor(np.zeros((0, 4, 2), dtype=np.float32))

    first_stage = _obs(robot=(5.0, 5.0), goal=(8.0, 5.0))
    first_stage["goal"]["next"] = np.asarray([8.0, 8.0])
    final_stage = _obs(robot=(5.0, 5.0), goal=(8.0, 5.0))
    final_stage["goal"]["next"] = np.zeros(2)

    np.testing.assert_array_equal(legacy._extract_state(first_stage)[3], [8.0, 8.0])
    np.testing.assert_array_equal(corrected._extract_state(first_stage)[3], [8.0, 5.0])
    np.testing.assert_array_equal(legacy._extract_state(final_stage)[3], [0.0, 0.0])
    np.testing.assert_array_equal(corrected._extract_state(final_stage)[3], [8.0, 5.0])

    first_stage["goal"]["current"] = np.asarray([8.0, 8.0])
    first_stage["goal"]["next"] = np.zeros(2)
    np.testing.assert_array_equal(corrected._extract_state(first_stage)[3], [8.0, 8.0])

    flat_final = {
        "robot_position": np.asarray([5.0, 5.0]),
        "robot_heading": np.asarray([0.0]),
        "robot_speed": np.asarray([0.0]),
        "goal_current": np.asarray([8.0, 5.0]),
        "goal_next": np.zeros(2),
        "pedestrians_positions": np.zeros((0, 2)),
        "pedestrians_velocities": np.zeros((0, 2)),
        "pedestrians_count": np.asarray([0]),
    }
    flat_legacy = PredictiveMPPIAdapter(build_predictive_mppi_config({}), allow_fallback=True)
    flat_corrected = PredictiveMPPIAdapter(
        build_predictive_mppi_config({"goal_target_version": "active_waypoint_v2"}),
        allow_fallback=True,
    )
    np.testing.assert_array_equal(flat_legacy._extract_state(flat_final)[3], [0.0, 0.0])
    np.testing.assert_array_equal(flat_corrected._extract_state(flat_final)[3], [8.0, 5.0])

    at_stage = _obs(robot=(8.0, 5.0), goal=(8.0, 5.0))
    at_stage["goal"]["next"] = np.asarray([8.0, 8.0])
    assert corrected.plan(at_stage) == (0.0, 0.0)
    assert legacy.plan(at_stage)[0] > 0.0


def test_predictive_mppi_v2_config_changes_only_route_selector() -> None:
    """The new YAML binds the correction without mutating historical settings."""
    legacy_path = Path("configs/algos/predictive_mppi_camera_ready.yaml")
    corrected_path = Path("configs/algos/predictive_mppi_camera_ready_goal_v2.yaml")
    legacy = yaml.safe_load(legacy_path.read_text())
    corrected = yaml.safe_load(corrected_path.read_text())
    assert corrected.pop("goal_target_version") == "active_waypoint_v2"
    assert corrected == legacy
    assert build_predictive_mppi_config(legacy).goal_target_version == "legacy_next_goal_v1"


def test_predictive_mppi_goal_target_version_fails_closed() -> None:
    """An unknown release selector cannot silently fall back to historical behavior."""
    with pytest.raises(ValueError, match="Unsupported goal_target_version"):
        build_predictive_mppi_config({"goal_target_version": "unknown"})


def test_predictive_mppi_falls_back_to_stop_for_immediate_conflict() -> None:
    """Unsafe immediate sequences should be rejected in favor of stop."""
    cfg = build_predictive_mppi_config(
        {
            "random_seed": 7,
            "sample_count": 24,
            "iterations": 2,
            "hard_ped_clearance": 0.6,
            "first_step_ped_clearance": 0.7,
        }
    )
    planner = PredictiveMPPIAdapter(cfg, allow_fallback=True)
    future = np.zeros((1, 8, 2), dtype=np.float32)
    future[0, :, :] = np.array([0.35, 0.0], dtype=np.float32)
    planner._predictor = _StubPredictor(future, anchor=(0.4, 0.0))
    linear, angular = planner.plan(_obs(ped_positions=[(0.35, 0.0)]))
    assert linear == 0.0
    assert abs(angular) <= cfg.max_angular_speed


def test_predictive_mppi_prefers_obstacle_channel_for_clearance(monkeypatch) -> None:
    """Obstacle clearance should use the obstacles channel before combined occupancy."""
    cfg = build_predictive_mppi_config({"obstacle_threshold": 0.5})
    planner = PredictiveMPPIAdapter(cfg, allow_fallback=True)
    planner._predictor = _StubPredictor(np.zeros((0, 8, 2), dtype=np.float32))

    grid = np.zeros((2, 5, 5), dtype=float)
    grid[0, 2, 2] = 1.0  # combined channel occupied by pedestrians
    meta = {"resolution": [0.5], "channel_indices": [1, 0, -1, 0]}
    monkeypatch.setattr(planner, "_extract_grid_payload", lambda observation: (grid, meta))
    monkeypatch.setattr(planner, "_world_to_grid", lambda point, meta, grid_shape: (2, 2))

    clearance = planner._min_obstacle_clearance(np.asarray([0.0, 0.0], dtype=float), _obs())
    assert clearance == float("inf")


def test_predictive_mppi_obstacle_clearance_requires_observation_without_grid_payload() -> None:
    """Malformed clearance calls fail explicitly when no payload source is supplied."""
    cfg = build_predictive_mppi_config({"sample_count": 8, "iterations": 1})
    planner = PredictiveMPPIAdapter(cfg, allow_fallback=True)

    with pytest.raises(
        ValueError,
        match=(
            "Predictive MPPI obstacle clearance requires observation when grid_payload is absent"
        ),
    ):
        planner._min_obstacle_clearance(np.zeros(2, dtype=float))


def test_predictive_mppi_obstacle_clearance_accepts_grid_without_observation(monkeypatch) -> None:
    """A supplied grid payload remains sufficient without an observation mapping."""
    cfg = build_predictive_mppi_config({"obstacle_threshold": 0.5})
    planner = PredictiveMPPIAdapter(cfg, allow_fallback=True)

    grid = np.zeros((2, 5, 5), dtype=float)
    grid[0, 2, 2] = 1.0
    meta = {"resolution": [0.5], "channel_indices": [1, 0, -1, 0]}
    monkeypatch.setattr(planner, "_world_to_grid", lambda point, meta, grid_shape: (2, 2))

    clearance = planner._min_obstacle_clearance(
        np.asarray([0.0, 0.0], dtype=float),
        grid_payload=(grid, meta),
    )
    assert clearance == float("inf")


def test_build_predictive_mppi_config_preserves_root_and_predictive_fields() -> None:
    """Builder should preserve both MPPI-root and predictive-root configuration values."""
    cfg = build_predictive_mppi_config(
        {
            "random_seed": 13,
            "sample_count": 88,
            "goal_progress_weight": 7.7,
            "predictive_goal_weight": 9.1,
            "predictive_model_id": "predictive_proxy_selected_v2",
        }
    )
    assert cfg.random_seed == 13
    assert cfg.sample_count == 88
    assert abs(cfg.goal_progress_weight - 7.7) < 1e-9
    assert abs(cfg.socnav.predictive_goal_weight - 9.1) < 1e-9
    assert cfg.socnav.predictive_model_id == "predictive_proxy_selected_v2"
    assert abs(cfg.hard_ped_clearance - 0.62) < 1e-9


def test_predictive_mppi_batch_cost_parity_against_scalar() -> None:
    """Batched sequence rollout must match scalar costs within float tolerance."""
    from robot_sf.planner.predictive_mppi import PredictiveMPPIAdapter

    cfg = build_predictive_mppi_config(
        {"random_seed": 42, "sample_count": 16, "iterations": 1, "horizon_steps": 6}
    )
    planner = PredictiveMPPIAdapter(cfg, allow_fallback=True)
    future = np.zeros((3, 8, 2), dtype=np.float32)
    future[0, :, :] = np.array([1.0, 0.3], dtype=np.float32)
    future[1, :, :] = np.array([1.3, -0.1], dtype=np.float32)
    planner._predictor = _StubPredictor(
        future,
        anchor=(0.3, 0.0),
        path_penalty_scale=0.7,
    )

    obs = _obs(
        robot=(0.0, 0.0),
        heading=0.0,
        goal=(3.0, 1.0),
        ped_positions=[(1.0, 0.3), (1.3, -0.1), (2.5, 0.5)],
        ped_velocities=[(0.2, 0.0), (-0.1, 0.1), (0.0, 0.2)],
    )

    rng = np.random.default_rng(5412)
    horizon = max(1, int(cfg.horizon_steps))
    batch = rng.normal(0.3, 0.2, size=(8, horizon, 2))
    batch[:, :, 0] = np.clip(batch[:, :, 0], 0.0, cfg.max_linear_speed)
    batch[:, :, 1] = np.clip(batch[:, :, 1], -cfg.max_angular_speed, cfg.max_angular_speed)
    batch[0] = 0.0

    robot_pos, heading, _speed, goal = planner._extract_state(obs)
    future_full, mask, _steps = planner._predict_future(obs)
    grid_payload = planner._cache_grid_payload(obs)

    scalar_costs = np.array(
        [
            planner._sequence_rollout(
                batch[i],
                robot_pos=robot_pos,
                heading=heading,
                goal=goal,
                future=future_full,
                mask=mask,
                observation=obs,
                anchor_action=(0.3, 0.0),
                grid_payload=grid_payload,
            )
            for i in range(8)
        ]
    )
    batch_costs = planner._batch_sequence_rollout(
        batch,
        robot_pos=robot_pos,
        heading=heading,
        goal=goal,
        future=future_full,
        mask=mask,
        observation=obs,
        anchor_action=(0.3, 0.0),
        grid_payload=grid_payload,
    )

    np.testing.assert_allclose(scalar_costs, batch_costs, atol=1e-9, rtol=0)


def test_mppi_social_batch_cost_parity_against_scalar() -> None:
    """Batched MPPI social sequences must match scalar costs within float tolerance."""
    from robot_sf.planner.mppi_social import MPPISocialConfig, MPPISocialPlannerAdapter

    cfg = MPPISocialConfig(
        random_seed=42,
        sample_count=16,
        iterations=1,
        horizon_steps=6,
        prediction_backend="stationary",
    )
    planner = MPPISocialPlannerAdapter(cfg)

    obs = _obs(
        robot=(0.0, 0.0),
        heading=0.0,
        goal=(3.0, 1.0),
        ped_positions=[(1.0, 0.3), (1.3, -0.1), (2.5, 0.5)],
        ped_velocities=[(0.2, 0.0), (-0.1, 0.1), (0.0, 0.2)],
    )

    rng = np.random.default_rng(5412)
    horizon = max(1, int(cfg.horizon_steps))
    batch = rng.normal(0.3, 0.2, size=(8, horizon, 2))
    batch[:, :, 0] = np.clip(batch[:, :, 0], 0.0, cfg.max_linear_speed)
    batch[:, :, 1] = np.clip(batch[:, :, 1], -cfg.max_angular_speed, cfg.max_angular_speed)

    robot_pos, heading, speed, goal, ped_pos, ped_vel = planner._extract_state(obs)
    grid_payload = planner._cache_grid_payload(obs)

    scalar_costs = np.array(
        [
            planner._sequence_cost(
                sequence=batch[i],
                robot_pos=robot_pos,
                heading=heading,
                current_speed=speed,
                goal=goal,
                ped_pos=ped_pos,
                ped_vel=ped_vel,
                observation=obs,
                grid_payload=grid_payload,
            )
            for i in range(8)
        ]
    )
    batch_costs = planner._batch_sequence_cost(
        batch=batch,
        robot_pos=robot_pos,
        heading=heading,
        current_speed=speed,
        goal=goal,
        ped_pos=ped_pos,
        ped_vel=ped_vel,
        observation=obs,
        grid_payload=grid_payload,
    )

    np.testing.assert_allclose(scalar_costs, batch_costs, atol=1e-9, rtol=0)


def test_mppi_social_batch_empty_pedestrians() -> None:
    """Batched cost should handle zero pedestrians without error."""
    from robot_sf.planner.mppi_social import MPPISocialConfig, MPPISocialPlannerAdapter

    cfg = MPPISocialConfig(random_seed=42, sample_count=8, iterations=1, horizon_steps=4)
    planner = MPPISocialPlannerAdapter(cfg)

    obs = _obs(robot=(0.0, 0.0), heading=0.0, goal=(2.0, 0.0))

    rng = np.random.default_rng(42)
    batch = rng.normal(0.3, 0.15, size=(4, 4, 2))
    batch[:, :, 0] = np.clip(batch[:, :, 0], 0.0, cfg.max_linear_speed)
    batch[:, :, 1] = np.clip(batch[:, :, 1], -cfg.max_angular_speed, cfg.max_angular_speed)

    robot_pos, heading, speed, goal, ped_pos, ped_vel = planner._extract_state(obs)
    grid_payload = planner._cache_grid_payload(obs)

    costs = planner._batch_sequence_cost(
        batch=batch,
        robot_pos=robot_pos,
        heading=heading,
        current_speed=speed,
        goal=goal,
        ped_pos=ped_pos,
        ped_vel=ped_vel,
        observation=obs,
        grid_payload=grid_payload,
    )

    assert costs.shape == (4,)
    assert np.all(np.isfinite(costs))


def test_surface_v2_mppi_rejects_center_distance_that_overlaps_bodies() -> None:
    """Scalar and batched MPPI gates consume the same surface separation."""
    config = build_predictive_mppi_config(
        {
            "clearance_model": "surface_v2",
            "predictive_clearance_model": "surface_v2",
            "predictive_robot_radius": 1.0,
            "predictive_pedestrian_radius": 0.4,
            "rollout_dt": 0.1,
            "hard_ped_clearance": 0.62,
            "first_step_ped_clearance": 0.75,
            "sample_count": 8,
            "iterations": 1,
        }
    )
    planner = PredictiveMPPIAdapter(config, allow_fallback=True)
    planner._predictor = _StubPredictor(np.asarray([[[2.0, 0.0]]], dtype=float))
    sequence = np.zeros((1, 2), dtype=float)
    scalar_cost = planner._sequence_rollout(
        sequence,
        robot_pos=np.asarray([0.0, 0.0]),
        heading=0.0,
        goal=np.asarray([3.0, 0.0]),
        future=np.asarray([[[2.0, 0.0]]], dtype=float),
        mask=np.asarray([1.0]),
        observation=_obs(goal=(3.0, 0.0)),
        anchor_action=(0.0, 0.0),
    )
    costs = planner._batch_sequence_rollout(
        sequence[None, ...],
        robot_pos=np.asarray([0.0, 0.0]),
        heading=0.0,
        goal=np.asarray([3.0, 0.0]),
        future=np.asarray([[[2.0, 0.0]]], dtype=float),
        mask=np.asarray([1.0]),
        observation=_obs(goal=(3.0, 0.0)),
        anchor_action=(0.0, 0.0),
    )

    assert costs.shape == (1,)
    assert scalar_cost == pytest.approx(float(costs[0]))
    assert scalar_cost >= config.invalid_sequence_cost
    assert costs[0] >= config.invalid_sequence_cost


def test_surface_v2_mppi_requires_positive_body_radii() -> None:
    """The MPPI surface mode rejects absent radii instead of treating points as bodies."""
    with pytest.raises(ValueError, match="robot_radius must be finite and positive"):
        build_predictive_mppi_config(
            {
                "predictive_clearance_model": "surface_v2",
                "predictive_robot_radius": 0.0,
                "predictive_pedestrian_radius": 0.4,
            }
        )


def test_prediction_planner_surface_clearance_subtracts_both_body_radii_once() -> None:
    """Prediction hard clearance reports the surface gap, not the centre distance."""
    from robot_sf.planner.socnav import PredictionPlannerAdapter, SocNavPlannerConfig

    planner = PredictionPlannerAdapter(
        SocNavPlannerConfig(
            predictive_clearance_model="surface_v2",
            predictive_robot_radius=1.0,
            predictive_pedestrian_radius=0.4,
        ),
        allow_fallback=True,
    )
    clearance = planner._min_clearance(
        future_peds=np.asarray([[[2.0, 0.0]]], dtype=float),
        mask=np.asarray([1.0]),
        v=0.0,
        w=0.0,
        steps=1,
        valid_dists=np.asarray([[2.0]], dtype=float),
    )
    assert clearance == pytest.approx(0.6)


def _stop_search(**options):
    """Keep the sampled and anchor commands at zero to isolate turn arbitration."""
    config = build_predictive_mppi_config(
        {
            "iterations": 1,
            "sample_count": 8,
            "init_linear_std": 0.0,
            "init_angular_std": 0.0,
            "rollout_dt": 0.1,
            "max_angular_speed": 1.0,
            "progress_escape_enabled": False,
            **options,
        }
    )
    planner = PredictiveMPPIAdapter(config)
    planner._predictor = _StubPredictor(np.zeros((0, 8, 2)), anchor=(0.0, 0.0))
    return planner


@pytest.mark.parametrize("side", [-1.0, 1.0])
def test_turn_at_rest_competes_with_stop(side):
    """A separate turn can improve heading when all search samples are stops."""
    obs = _obs(speed=0.0, goal=(-2.8, side * 1.35))

    def command(**options):
        return _stop_search(**options).plan(obs)

    # Over 0.8 s the heading gain is about 0.47. It covers the 0.2
    # smoothness cost, but not another 8 * 0.08 for departing from stop.
    assert command() == (0.0, 0.0)
    assert command(turn_at_rest_enabled=True) == (0.0, side)
    assert command(turn_at_rest_enabled=True, heading_weight=0.0) == (0.0, 0.0)
    obs["robot"]["angular_velocity"] = np.array([0.2])
    assert command(turn_at_rest_enabled=True) == (0.0, side)
    for speed in (-0.0005, 0.0005):
        obs["robot"]["speed"] = np.array([speed])
        assert command(turn_at_rest_enabled=True) == (0.0, side)
    for speed in (-0.1, 0.001):
        obs["robot"]["speed"] = np.array([speed])
        assert command(turn_at_rest_enabled=True) == (0.0, 0.0)


def test_turn_at_rest_continues_until_facing_goal():
    """Feed drive yaw back on every step with a stationary person ahead and a goal behind."""
    planner = _stop_search(turn_at_rest_enabled=True)
    robot = DifferentialDriveRobot(DifferentialDriveSettings(max_angular_speed=1.0))
    goal = (-6.0, 3.0)
    dt = planner.config.rollout_dt
    turns = []
    for _ in range(60):
        position, heading = robot.pose
        speed, yaw = robot.current_speed
        obs = _obs(
            robot=position, heading=heading, speed=speed, goal=goal, ped_positions=[(1.6, 0.0)]
        )
        obs["robot"]["angular_velocity"] = np.array([yaw])
        # The robot only rotates. Express the fixed person in its current frame.
        relative = 1.6 * np.array([np.cos(heading), -np.sin(heading)])
        planner._predictor.future = np.tile(relative, (1, 8, 1))
        forward, turn = planner.plan(obs)
        assert forward == 0.0
        turns.append(turn)
        robot.apply_action((0.0, (turn - yaw) / dt), dt)

    assert all(turn > 0.0 for turn in turns[:10])
    # The smoothness cost can outweigh the remaining heading gain.
    assert robot.pose[1] == pytest.approx(np.arctan2(goal[1], goal[0]), abs=np.deg2rad(20))
    assert turns[-5:] == [0.0] * 5
    assert robot.current_speed == (0.0, 0.0)


def test_turn_at_rest_stops_when_aligned():
    """Residual yaw alone is no reason to keep turning."""
    obs = _obs(speed=0.0, goal=(2.0, 0.0))
    obs["robot"]["angular_velocity"] = np.array([0.2])
    assert _stop_search(turn_at_rest_enabled=True).plan(obs) == (0.0, 0.0)


def test_turn_at_rest_leaves_static_recovery_in_charge():
    """A feasible recovery stop facing the goal must skip the extra turn comparison."""
    planner = _stop_search(
        turn_at_rest_enabled=True,
        clearance_model="surface_v2",
        predictive_robot_radius=0.3,
        hard_obstacle_clearance=0.3,
    )
    wall = [(-0.5, -2.0), (-0.5, 2.0)]
    planner.bind_env(SimpleNamespace(_get_static_grid_obstacles=lambda: ([wall], [])))
    with patch.object(planner, "_goal_rotation", wraps=planner._goal_rotation) as rotation:
        assert planner.plan(_obs(speed=0.0)) == (0.0, 0.0)
    assert planner.diagnostics()["recovery_command"]
    # Recovery proposes the aligned turn once. Reopening arbitration would repeat it.
    rotation.assert_called_once()


@pytest.mark.parametrize("distance", [0.8, 0.7])
def test_turn_at_rest_respects_first_step_clearance(distance):
    """The escape advances 0.055 m. Only the farther disc permits a stationary turn."""
    config = build_predictive_mppi_config(
        {
            "turn_at_rest_enabled": True,
            "iterations": 1,
            "sample_count": 8,
            "init_linear_std": 0.0,
            "init_angular_std": 0.0,
            "rollout_dt": 0.1,
            "first_step_ped_clearance": 0.75,
        }
    )
    planner = PredictiveMPPIAdapter(config)
    future = np.tile([distance, 0.0], (1, 8, 1))
    planner._predictor = _StubPredictor(future, anchor=(0.0, 0.0))
    command = planner.plan(_obs(speed=0.0, goal=(-2.8, 1.35), ped_positions=[(distance, 0.0)]))
    if distance > 0.75:
        assert command == (0.0, config.max_angular_speed)
        assert not planner.diagnostics()["no_admissible_command"]
    else:
        assert planner.diagnostics()["no_admissible_command"]
        assert command == (0.0, 0.0)
