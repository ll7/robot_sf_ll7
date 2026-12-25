"""Observation v2: the SocNav pedestrian list in the robot frame (issue #9752)."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from robot_sf.benchmark.map_runner.map_runner_env import (
    apply_map_runner_socnav_observation_version,
)
from robot_sf.benchmark.map_runner.map_runner_observations import (
    normalize_map_observation,
    pedestrians_in_robot_frame,
    pedestrians_to_world_frame,
)
from robot_sf.gym_env.observation_mode import ObservationMode
from robot_sf.gym_env.robot_env import _FlatteningObservationWrapper
from robot_sf.gym_env.unified_config import RobotSimulationConfig
from robot_sf.sensor.socnav_observation import SocNavObservationFusion, socnav_observation_space

# The flat SOCNAV leaves of observation v1, copied from the layout that predates v2.
_V1_FLAT_KEYS = {
    "robot_position",
    "robot_heading",
    "robot_speed",
    "robot_velocity_xy",
    "robot_angular_velocity",
    "robot_radius",
    "goal_current",
    "goal_next",
    "pedestrians_positions",
    "pedestrians_velocities",
    "pedestrians_radius",
    "pedestrians_count",
    "map_size",
    "sim_timestep",
}


def _simulator(heading: float) -> SimpleNamespace:
    """Two pedestrians around a robot at (4, 3); the map is 10 m x 10 m.

    Returns:
        SimpleNamespace: Minimal simulator surface read by the producer.
    """
    return SimpleNamespace(
        ped_pos=np.array([[5.0, 4.0], [2.0, 3.0]], dtype=np.float32),
        ped_vel=np.array([[1.2, -0.4], [0.0, 1.0]], dtype=np.float32),
        robots=[
            SimpleNamespace(
                pose=((4.0, 3.0), heading),
                current_speed=np.array([0.8, 0.0], dtype=np.float32),
                config=SimpleNamespace(radius=0.35),
            )
        ],
        goal_pos=[np.array([8.0, 7.0], dtype=np.float32)],
        next_goal_pos=[None],
        map_def=SimpleNamespace(width=10.0, height=10.0, obstacles=[]),
        config=SimpleNamespace(time_per_step_in_secs=0.1),
    )


def _flat_obs(version: str, heading: float = np.pi / 2.0) -> dict:
    """Return one flat SOCNAV observation for the given observation version.

    Returns:
        dict: Flat observation as the map runner receives it.
    """
    config = RobotSimulationConfig(socnav_observation_version=version)
    fusion = SocNavObservationFusion(
        simulator=_simulator(heading), env_config=config, max_pedestrians=3
    )
    return _FlatteningObservationWrapper(fusion).next_obs()


def test_v1_default_keeps_the_historical_world_frame_layout() -> None:
    """v1 stays the default and publishes world positions without a version leaf."""
    config = RobotSimulationConfig()
    assert config.socnav_observation_version == "v1"
    obs = _flat_obs("v1")

    assert set(obs) == _V1_FLAT_KEYS
    assert not pedestrians_in_robot_frame(obs)
    # Rows are sorted nearest first; both pedestrians are about 1.4 m and 2 m away.
    np.testing.assert_array_equal(obs["pedestrians_positions"][:2], [[5.0, 4.0], [2.0, 3.0]])
    np.testing.assert_array_equal(obs["pedestrians_positions"][2], [0.0, 0.0])
    space = socnav_observation_space(SimpleNamespace(width=10.0, height=10.0), config, 3)
    assert "observation_version" not in space["pedestrians"].spaces
    np.testing.assert_array_equal(space["pedestrians"]["positions"].low, np.zeros((3, 2)))


def test_v2_publishes_positions_in_the_robot_frame() -> None:
    """At heading pi/2 the robot's forward axis is world +y and its left is world -x."""
    v1 = _flat_obs("v1")
    v2 = _flat_obs("v2")

    assert set(v2) == _V1_FLAT_KEYS | {"pedestrians_observation_version"}
    np.testing.assert_array_equal(v2["pedestrians_observation_version"], [2.0])
    # Pedestrian (5, 4) is 1 m ahead (+y) and 1 m to the right (+x) of the robot at (4, 3).
    # Pedestrian (2, 3) is 2 m to the left (-x) of the robot.
    np.testing.assert_allclose(
        v2["pedestrians_positions"][:2], [[1.0, -1.0], [0.0, 2.0]], atol=1e-6
    )
    np.testing.assert_array_equal(v2["pedestrians_positions"][2], [0.0, 0.0])
    np.testing.assert_array_equal(v2["pedestrians_velocities"], v1["pedestrians_velocities"])
    for key in _V1_FLAT_KEYS - {"pedestrians_positions"}:
        np.testing.assert_array_equal(v2[key], v1[key], err_msg=key)


def test_v2_observation_lies_in_its_declared_space() -> None:
    """Robot-frame rows are negative; the v2 space admits them and declares the version leaf."""
    config = RobotSimulationConfig(socnav_observation_version="v2")
    fusion = SocNavObservationFusion(
        simulator=_simulator(np.pi / 2.0), env_config=config, max_pedestrians=3
    )
    obs = fusion.next_obs()
    space = socnav_observation_space(SimpleNamespace(width=10.0, height=10.0), config, 3)

    assert space.contains(obs)
    np.testing.assert_array_equal(
        fusion.current_world_pedestrian_positions, [[5.0, 4.0], [2.0, 3.0]]
    )


@pytest.mark.parametrize("heading", [0.0, 0.7, np.pi / 2.0, -2.9, np.pi])
def test_back_converter_restores_the_v1_layout(heading: float) -> None:
    """The map-runner back-converter returns v1 keys, dtypes and world rows."""
    v1 = _flat_obs("v1", heading)
    v2 = _flat_obs("v2", heading)

    back = pedestrians_to_world_frame(v2)

    assert set(back) == set(v1)
    for key in v1:
        assert back[key].dtype == v1[key].dtype, key
        assert back[key].shape == v1[key].shape, key
    # One float32 rounding step at 8 m is 9.5e-7 m; positions here are below 8 m.
    np.testing.assert_allclose(
        back["pedestrians_positions"], v1["pedestrians_positions"], atol=1e-6
    )
    np.testing.assert_array_equal(back["pedestrians_positions"][2], [0.0, 0.0])
    assert pedestrians_to_world_frame(v1) is v1


def test_back_converter_handles_the_normalized_nested_mirror() -> None:
    """A normalized v2 payload converts its flat and nested pedestrian blocks together."""
    v1 = _flat_obs("v1")
    normalized = normalize_map_observation(_flat_obs("v2"))
    assert pedestrians_in_robot_frame(normalized)

    back = pedestrians_to_world_frame(normalized)

    assert "observation_version" not in back["pedestrians"]
    np.testing.assert_allclose(
        back["pedestrians"]["positions"], v1["pedestrians_positions"], atol=1e-6
    )
    assert back["pedestrians"]["positions"] is back["pedestrians_positions"]


def test_back_converter_refuses_an_unknown_version_marker() -> None:
    """A marker other than 2 is a contract break, not a silent world-frame list."""
    obs = _flat_obs("v2")
    obs["pedestrians_observation_version"] = np.array([3.0], dtype=np.float32)
    with pytest.raises(ValueError, match="unsupported pedestrian list version"):
        pedestrians_to_world_frame(obs)


def test_unknown_observation_version_is_rejected() -> None:
    """Only v1 and v2 exist."""
    with pytest.raises(ValueError, match="socnav_observation_version"):
        RobotSimulationConfig(socnav_observation_version="v3")


@pytest.mark.parametrize(
    ("scenario", "mode", "expected"),
    [
        ({"robot_config": {"legacy_release_0_0_8": False}}, ObservationMode.SOCNAV_STRUCT, "v2"),
        ({"robot_config": {"legacy_release_0_0_8": True}}, ObservationMode.SOCNAV_STRUCT, "v1"),
        ({}, ObservationMode.SOCNAV_STRUCT, "v1"),
        ({"robot_config": {"legacy_release_0_0_8": False}}, ObservationMode.DEFAULT_GYM, "v1"),
        (
            {"robot_config": {"legacy_release_0_0_8": False}, "socnav_observation_version": "v1"},
            ObservationMode.SOCNAV_STRUCT,
            "v1",
        ),
        ({"socnav_observation_version": "v2"}, ObservationMode.SOCNAV_STRUCT, "v2"),
    ],
)
def test_map_runner_default_is_v2_on_the_0_2_0_world_only(
    scenario: dict, mode: ObservationMode, expected: str
) -> None:
    """The 0.2.0 world defaults to v2; older worlds keep v1; an explicit key wins."""
    config = RobotSimulationConfig(observation_mode=mode)
    assert apply_map_runner_socnav_observation_version(config, scenario) == expected
    assert config.socnav_observation_version == expected


@pytest.mark.parametrize("heading", [0.7, -2.9])
def test_back_converter_uses_the_producer_world_rows_bit_for_bit(heading: float) -> None:
    """The map runner passes the producer's world rows, so its readers get v1 exactly."""
    v1 = _flat_obs("v1", heading)
    config = RobotSimulationConfig(socnav_observation_version="v2")
    sensors = _FlatteningObservationWrapper(
        SocNavObservationFusion(simulator=_simulator(heading), env_config=config, max_pedestrians=3)
    )
    v2 = sensors.next_obs()

    exact = pedestrians_to_world_frame(v2, world_rows=sensors.current_world_pedestrian_positions)

    np.testing.assert_array_equal(exact["pedestrians_positions"], v1["pedestrians_positions"])


def test_back_converter_ignores_world_rows_that_do_not_match_the_observation() -> None:
    """Stale or foreign world rows fall back to the float64 inverse instead of leaking in."""
    v1 = _flat_obs("v1")
    v2 = _flat_obs("v2")
    stale = np.array([[9.0, 9.0], [1.0, 1.0]], dtype=np.float32)

    back = pedestrians_to_world_frame(v2, world_rows=stale)

    np.testing.assert_allclose(
        back["pedestrians_positions"], v1["pedestrians_positions"], atol=1e-6
    )
    assert not np.array_equal(back["pedestrians_positions"][:2], stale)
