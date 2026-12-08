"""Bit-for-bit comparisons with the scalar clearance and native drive."""

from types import SimpleNamespace

import numpy as np
import pytest
from shapely.geometry import Polygon

from robot_sf.benchmark.seed_bands import DEV_SEEDS
from robot_sf.common.robot_defaults import LEGACY_0_0_8_ROBOT_RADIUS
from robot_sf.planner import drive_rollout
from robot_sf.planner.clearance_geometry import StaticObstacleClearance
from robot_sf.planner.drive_rollout import native_drive_rollout
from robot_sf.robot.differential_drive import DifferentialDriveSettings


def _historical_drive(**overrides):
    """Keep the original kernel test's drive limits despite changes to defaults."""
    kwargs = {
        "radius": LEGACY_0_0_8_ROBOT_RADIUS,
        "max_angular_accel": 1.0,
        "max_linear_decel": None,
        **overrides,
    }
    return DifferentialDriveSettings(**kwargs)


@pytest.mark.parametrize("empty", [False, True])
@pytest.mark.parametrize("include_endpoint", [False, True])
def test_exact_clearance_matches_scalar_sweeps(empty, include_endpoint):
    square = Polygon([(1, 1), (2, 1), (2, 2), (1, 2)])
    wall = [(3, -1), (3, 3)]
    geometry = StaticObstacleClearance([] if empty else [wall], [] if empty else [square])
    points = np.array([[1.5, 1.5], [2, 1.5], [3, 0], [4, 0], [3.001, 2.45], [0, 0], [2, 0]])
    previous = np.array([[2.5, 1.5], [0, 0], [3, 0], [2, 0], [3.001, 2.45], [0, 0], [2, 0]])
    radius = 0.125
    expected = []
    for point, prior in zip(points, previous, strict=True):
        swept = geometry.clearance(point, radius, prior)
        if include_endpoint:
            swept = min(geometry.clearance(point, radius), swept)
        expected.append(swept)
    actual = geometry.clearance_batch(points, previous, radius, include_endpoint=include_endpoint)
    assert actual.tobytes() == np.asarray(expected).tobytes()


@pytest.mark.parametrize("compiled", [True, False], ids=["jit", "python"])
@pytest.mark.parametrize(
    ("settings", "speed", "angular", "dt"),
    [
        (_historical_drive(), 0.0, -0.5, 0.1),
        (_historical_drive(max_linear_accel=0.35), 1.25, 0.7, 0.2),
        (_historical_drive(allow_backwards=True), -1.0, 0.4, 0.13),
        (_historical_drive(limited_reverse=True), -0.3, -0.2, 0.1),
    ],
)
def test_batched_drive_preserves_native_odometry_and_stop(
    settings, speed, angular, dt, compiled, monkeypatch
):
    if not compiled:
        # Coverage can trace the original Python kernel as well as verify its output.
        kernel = drive_rollout._integrate_batch
        monkeypatch.setattr(drive_rollout, "_integrate_batch", getattr(kernel, "py_func", kernel))
    commands = np.random.default_rng(DEV_SEEDS[0]).uniform(-2.0, 2.0, (25, 8, 2))
    commands[0] = 0
    commands[1, :, 0] = 1.25
    commands[2, :, 0] = -1.25
    rollouts = drive_rollout.batch_native_drive_rollout(commands, settings, speed, angular, dt)
    assert rollouts is not None
    states, lengths = rollouts
    for i, sequence in enumerate(commands):
        positions, headings, velocity = native_drive_rollout(sequence, settings, speed, angular, dt)
        length = len(headings)
        assert lengths[i] == length
        assert states[i, :length, :2].tobytes() == positions.tobytes()
        assert states[i, :length, 2].tobytes() == headings.tobytes()
        assert states[i, :length, 3:].tobytes() == velocity.tobytes()


@pytest.mark.parametrize(
    ("speed", "settings"),
    [
        (0.85, _historical_drive()),
        (0.85, _historical_drive(max_linear_decel=0.35)),
        (
            -0.2,
            _historical_drive(allow_backwards=True, max_linear_accel=0.5, max_linear_decel=0.8),
        ),
        (0.85, DifferentialDriveSettings()),
    ],
    ids=["symmetric", "forward-asymmetric", "reverse-asymmetric", "foundation-default"],
)
def test_mppi_batch_preserves_world_coast_clearance(speed, settings):
    from robot_sf.planner.predictive_mppi import PredictiveMPPIAdapter, build_predictive_mppi_config

    config = build_predictive_mppi_config({"clearance_model": "surface_v2"})
    planner = PredictiveMPPIAdapter(config)
    planner.bind_env(
        SimpleNamespace(
            simulator=SimpleNamespace(
                robots=[
                    SimpleNamespace(config=settings),
                ]
            )
        )
    )
    assert planner._drive_settings is settings
    assert planner.config.socnav.predictive_robot_radius == settings.radius
    planner._static_clearance = StaticObstacleClearance(
        [[(1.0, -4.0), (1.0, 4.0)]],
        [Polygon([(2, 1), (3, 1), (3, 2), (2, 2)])],
    )
    robot_pos = np.array([0.38, -0.75])
    observation = {
        "robot": {
            "position": robot_pos,
            "heading": [-0.173],
            "speed": [speed],
            "angular_velocity": [0.2],
        },
        "goal": {"current": [3.0, 2.0]},
        "pedestrians": {},
    }
    commands = np.array(
        [
            [[0.0, -0.4], [0.0, 0.6], [0.0, 0.6], [0.0, 0.6], [0.0, 0.6]],
            [[0.8, 0.5], [0.9, 0.5], [1.2, 0.4], [1.1, 0.1], [1.0, 0.0]],
            [[1.1, 0.4], [1.1, 0.4], [1.1, 0.4], [1.1, 0.4], [1.1, 0.4]],
        ]
    )
    heading = -0.173
    expected = [
        planner._recovery_drive_rollout(sequence, observation, robot_pos, heading)
        for sequence in commands
    ]
    actual = planner._batch_native_rollouts(commands, observation, robot_pos, heading)
    for result, reference in zip(actual, expected, strict=True):
        for result_field, reference_field in zip(result, reference, strict=True):
            assert np.asarray(result_field).tobytes() == np.asarray(reference_field).tobytes()
