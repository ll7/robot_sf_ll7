"""Tests for SocNav observation bounds and clipping."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from robot_sf.gym_env.robot_env import _FlatteningObservationWrapper
from robot_sf.gym_env.unified_config import ObservationVisibilitySettings, RobotSimulationConfig
from robot_sf.nav.map_config import MapDefinition
from robot_sf.nav.obstacle import Obstacle
from robot_sf.sensor.socnav_observation import SocNavObservationFusion, socnav_observation_space


def _build_map_def(width: float, height: float) -> MapDefinition:
    """Build a map definition sized for SocNav observation bound tests."""
    obstacles = [Obstacle([(0, 0), (width, 0), (width, 1), (0, 1)])]
    robot_spawn_zones = [((1, 1), (2, 1), (2, 2))]
    ped_spawn_zones = [((3, 3), (4, 3), (4, 4))]
    robot_goal_zones = [((width - 2, height - 2), (width - 1, height - 2), (width - 1, height - 1))]
    bounds = [
        (0, width, 0, 0),
        (0, width, height, height),
        (0, 0, 0, height),
        (width, width, 0, height),
    ]
    ped_goal_zones = [((6, 6), (7, 6), (7, 7))]
    ped_crowded_zones: list = []
    robot_routes: list = []
    ped_routes: list = []
    single_pedestrians: list = []
    return MapDefinition(
        width,
        height,
        obstacles,
        robot_spawn_zones,
        ped_spawn_zones,
        robot_goal_zones,
        bounds,
        robot_routes,
        ped_goal_zones,
        ped_crowded_zones,
        ped_routes,
        single_pedestrians,
    )


def _build_socnav_simulator(
    ped_positions: list[list[float]],
    ped_velocities: list[list[float]] | None = None,
) -> SimpleNamespace:
    """Build a minimal simulator fixture for ordering and tracker tests."""
    positions = np.asarray(ped_positions, dtype=np.float32)
    velocities = (
        np.zeros_like(positions)
        if ped_velocities is None
        else np.asarray(ped_velocities, dtype=np.float32)
    )
    return SimpleNamespace(
        ped_pos=positions,
        ped_vel=velocities,
        robots=[
            SimpleNamespace(
                pose=((0.0, 0.0), 0.0),
                current_speed=np.array([0.0, 0.0], dtype=np.float32),
                config=SimpleNamespace(radius=1.0),
            )
        ],
        goal_pos=[np.array([5.0, 0.0], dtype=np.float32)],
        next_goal_pos=[None],
        map_def=SimpleNamespace(width=10.0, height=10.0, obstacles=[]),
        config=SimpleNamespace(time_per_step_in_secs=0.1),
    )


def test_socnav_observation_space_uses_map_aware_cap() -> None:
    """SocNav observation space should preserve coordinates on maps larger than 50 m."""
    map_def = _build_map_def(120.0, 80.0)
    env_config = RobotSimulationConfig()
    space = socnav_observation_space(map_def, env_config, max_pedestrians=4)

    robot_pos_high = space["robot"]["position"].high
    map_size_high = space["map"]["size"].high

    assert robot_pos_high[0] == pytest.approx(120.0)
    assert robot_pos_high[1] == pytest.approx(80.0)
    assert map_size_high[0] == pytest.approx(120.0)
    assert map_size_high[1] == pytest.approx(80.0)


def test_socnav_observation_clips_positions_to_map_aware_cap() -> None:
    """SocNav observations should not clip valid large-map coordinates at 50 m."""
    env_config = RobotSimulationConfig()
    simulator = SimpleNamespace(
        ped_pos=np.array([[100.0, 100.0]], dtype=np.float32),
        ped_vel=np.array([[1.0, 0.0]], dtype=np.float32),
        robots=[
            SimpleNamespace(
                pose=((100.0, 100.0), 0.0),
                current_speed=np.array([0.0, 0.0], dtype=np.float32),
                config=SimpleNamespace(radius=1.0),
            )
        ],
        goal_pos=[np.array([120.0, 80.0], dtype=np.float32)],
        next_goal_pos=[np.array([70.0, 70.0], dtype=np.float32)],
        map_def=SimpleNamespace(width=120.0, height=80.0),
        config=SimpleNamespace(time_per_step_in_secs=0.1),
    )

    fusion = SocNavObservationFusion(simulator=simulator, env_config=env_config, max_pedestrians=4)
    obs = fusion.next_obs()

    assert obs["robot"]["position"].tolist() == pytest.approx([100.0, 80.0])
    assert obs["goal"]["current"].tolist() == pytest.approx([120.0, 80.0])
    assert obs["goal"]["next"].tolist() == pytest.approx([70.0, 70.0])
    assert obs["pedestrians"]["positions"][0].tolist() == pytest.approx([100.0, 80.0])
    assert obs["map"]["size"].tolist() == pytest.approx([120.0, 80.0])


def test_socnav_observation_rotates_pedestrian_velocities_to_ego_frame() -> None:
    """Pedestrian velocities should be rotated into the robot heading frame."""
    env_config = RobotSimulationConfig()
    simulator = SimpleNamespace(
        ped_pos=np.array([[2.0, 0.0], [0.0, 3.0]], dtype=np.float32),
        ped_vel=np.array([[1.0, 0.0], [0.0, 2.0]], dtype=np.float32),
        robots=[
            SimpleNamespace(
                pose=((0.0, 0.0), np.pi / 2.0),
                current_speed=np.array([0.0, 0.0], dtype=np.float32),
                config=SimpleNamespace(radius=1.0),
            )
        ],
        goal_pos=[np.array([5.0, 0.0], dtype=np.float32)],
        next_goal_pos=[None],
        map_def=SimpleNamespace(width=10.0, height=10.0, obstacles=[]),
        config=SimpleNamespace(time_per_step_in_secs=0.1),
    )

    obs = SocNavObservationFusion(
        simulator=simulator,
        env_config=env_config,
        max_pedestrians=4,
    ).next_obs()

    np.testing.assert_allclose(
        obs["pedestrians"]["velocities"][:2],
        np.array([[0.0, -1.0], [2.0, 0.0]], dtype=np.float32),
        atol=1e-6,
    )


def test_flat_socnav_observation_preserves_declared_frames() -> None:
    """Production flat SOCNAV leaves preserve source frames and declared units."""
    heading = np.pi / 2.0
    source_ped_velocity = np.array([1.2, -0.4], dtype=np.float32)
    source_robot_velocity = np.array([0.75, 1.25], dtype=np.float32)
    simulator = _build_socnav_simulator(
        [[5.0, 4.0]],
        [source_ped_velocity.tolist()],
    )
    robot = simulator.robots[0]
    robot.pose = ((4.0, 3.0), heading)
    robot.current_speed = np.array([0.8, 0.15], dtype=np.float32)
    source_robot_speed = robot.current_speed.copy()
    robot.state = SimpleNamespace(velocity_xy=source_robot_velocity)
    simulator.goal_pos = [np.array([8.0, 7.0], dtype=np.float32)]
    simulator.next_goal_pos = [np.array([6.0, 6.0], dtype=np.float32)]

    flat_obs = _FlatteningObservationWrapper(
        SocNavObservationFusion(
            simulator=simulator,
            env_config=RobotSimulationConfig(),
            max_pedestrians=2,
        )
    ).next_obs()

    assert set(flat_obs) == {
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
    np.testing.assert_allclose(flat_obs["robot_position"], [4.0, 3.0])
    np.testing.assert_allclose(flat_obs["goal_current"], [8.0, 7.0])
    np.testing.assert_allclose(flat_obs["goal_next"], [6.0, 6.0])
    np.testing.assert_allclose(flat_obs["pedestrians_positions"][0], [5.0, 4.0])
    np.testing.assert_array_equal(flat_obs["pedestrians_positions"][1], [0.0, 0.0])
    np.testing.assert_array_equal(flat_obs["robot_speed"], source_robot_speed)
    np.testing.assert_allclose(flat_obs["robot_velocity_xy"], source_robot_velocity)

    cos_h = np.cos(heading)
    sin_h = np.sin(heading)
    expected_ped_ego_velocity = np.array(
        [
            cos_h * source_ped_velocity[0] + sin_h * source_ped_velocity[1],
            -sin_h * source_ped_velocity[0] + cos_h * source_ped_velocity[1],
        ],
        dtype=np.float32,
    )
    np.testing.assert_allclose(
        flat_obs["pedestrians_velocities"][0],
        expected_ped_ego_velocity,
        atol=1e-6,
    )
    np.testing.assert_array_equal(flat_obs["pedestrians_velocities"][1], [0.0, 0.0])
    relative_ped_ego_velocity = np.array(
        [
            cos_h * (source_ped_velocity[0] - source_robot_velocity[0])
            + sin_h * (source_ped_velocity[1] - source_robot_velocity[1]),
            -sin_h * (source_ped_velocity[0] - source_robot_velocity[0])
            + cos_h * (source_ped_velocity[1] - source_robot_velocity[1]),
        ],
        dtype=np.float32,
    )
    assert not np.allclose(
        flat_obs["pedestrians_velocities"][0],
        relative_ped_ego_velocity,
    )


def test_socnav_default_ordering_preserves_legacy_exact_tie_behavior() -> None:
    """The default slot order remains source-stable for equal-distance rows.

    This characterization protects existing benchmark observations while the
    opt-in canonical ordering is introduced separately.
    """
    env_config = RobotSimulationConfig()
    simulator = SimpleNamespace(
        ped_pos=np.array([[1.0, 0.0], [0.0, 1.0], [2.0, 0.0]], dtype=np.float32),
        ped_vel=np.zeros((3, 2), dtype=np.float32),
        robots=[
            SimpleNamespace(
                pose=((0.0, 0.0), 0.0),
                current_speed=np.array([0.0, 0.0], dtype=np.float32),
                config=SimpleNamespace(radius=1.0),
            )
        ],
        goal_pos=[np.array([5.0, 0.0], dtype=np.float32)],
        next_goal_pos=[None],
        map_def=SimpleNamespace(width=10.0, height=10.0, obstacles=[]),
        config=SimpleNamespace(time_per_step_in_secs=0.1),
    )

    fusion = SocNavObservationFusion(simulator=simulator, env_config=env_config, max_pedestrians=4)
    obs = fusion.next_obs()

    np.testing.assert_array_equal(
        obs["pedestrians"]["positions"][:3],
        simulator.ped_pos,
    )
    assert "track_id" not in obs["pedestrians"]
    assert (
        "track_id"
        not in socnav_observation_space(
            simulator.map_def,
            env_config,
            max_pedestrians=4,
        )["pedestrians"]
    )


def test_socnav_stable_ordering_is_permutation_invariant_for_ties() -> None:
    """The opt-in content-key order should survive simulator row permutations."""
    env_config = RobotSimulationConfig()
    env_config.observation_visibility = ObservationVisibilitySettings(
        ordering_tie_break="stable",
        include_track_ids=True,
        tracking_config={"confirmation_steps": 1},
    )
    positions = [[2.0, 0.0], [0.0, 2.0], [1.0, 1.0]]
    velocities = [[0.2, 0.0], [0.0, 0.4], [0.1, 0.1]]
    simulator_a = _build_socnav_simulator(positions, velocities)
    simulator_b = _build_socnav_simulator(
        [positions[2], positions[0], positions[1]],
        [velocities[2], velocities[0], velocities[1]],
    )

    obs_a = SocNavObservationFusion(
        simulator=simulator_a,
        env_config=env_config,
        max_pedestrians=4,
    ).next_obs()
    obs_b = SocNavObservationFusion(
        simulator=simulator_b,
        env_config=env_config,
        max_pedestrians=4,
    ).next_obs()

    np.testing.assert_array_equal(
        obs_a["pedestrians"]["positions"],
        obs_b["pedestrians"]["positions"],
    )
    np.testing.assert_array_equal(
        obs_a["pedestrians"]["velocities"],
        obs_b["pedestrians"]["velocities"],
    )
    np.testing.assert_array_equal(
        obs_a["pedestrians"]["track_id"],
        obs_b["pedestrians"]["track_id"],
    )
    np.testing.assert_array_equal(
        obs_a["pedestrians"]["positions"][:3],
        np.array([[1.0, 1.0], [0.0, 2.0], [2.0, 0.0]], dtype=np.float32),
    )


def test_socnav_track_id_channel_is_declared_and_padded() -> None:
    """Opt-in track IDs have a fixed int64 channel and ``-1`` padding."""
    env_config = RobotSimulationConfig()
    env_config.observation_visibility = ObservationVisibilitySettings(
        ordering_tie_break="stable",
        include_track_ids=True,
        tracking_config={"confirmation_steps": 1},
    )
    simulator = _build_socnav_simulator([[1.0, 0.0], [3.0, 0.0]])
    fusion = SocNavObservationFusion(simulator=simulator, env_config=env_config, max_pedestrians=4)
    space = socnav_observation_space(simulator.map_def, env_config, max_pedestrians=4)
    obs = fusion.next_obs()

    track_space = space["pedestrians"]["track_id"]
    assert track_space.dtype == np.dtype(np.int64)
    np.testing.assert_array_equal(obs["pedestrians"]["track_id"], [1, 2, -1, -1])
    assert space.contains(obs)

    fusion.reset_cache()
    reset_obs = fusion.next_obs()
    np.testing.assert_array_equal(reset_obs["pedestrians"]["track_id"], [1, 2, -1, -1])
    assert space.contains(reset_obs)


def test_socnav_track_ids_follow_physical_rows_after_nearest_rank_swap() -> None:
    """Stable sorting and tracker association should preserve IDs across a rank swap."""
    env_config = RobotSimulationConfig()
    env_config.observation_visibility = ObservationVisibilitySettings(
        ordering_tie_break="stable",
        include_track_ids=True,
        tracking_config={"confirmation_steps": 1},
    )
    simulator = _build_socnav_simulator([[1.0, 0.0], [3.0, 0.0]])
    fusion = SocNavObservationFusion(simulator=simulator, env_config=env_config, max_pedestrians=4)

    first = fusion.next_obs()
    first_ids = first["pedestrians"]["track_id"][:2].copy()
    simulator.ped_pos = np.array([[3.1, 0.0], [0.9, 0.0]], dtype=np.float32)
    second = fusion.next_obs()
    np.testing.assert_allclose(
        second["pedestrians"]["positions"][:2],
        np.array([[0.9, 0.0], [3.1, 0.0]], dtype=np.float32),
    )
    np.testing.assert_array_equal(second["pedestrians"]["track_id"][:2], first_ids)


def test_socnav_track_ids_survive_short_visibility_occlusion() -> None:
    """A temporarily out-of-range pedestrian should reacquire its episode-local ID."""
    env_config = RobotSimulationConfig()
    env_config.observation_visibility = ObservationVisibilitySettings(
        enabled=True,
        max_range_m=2.5,
        ordering_tie_break="stable",
        include_track_ids=True,
        tracking_config={"confirmation_steps": 1},
    )
    simulator = _build_socnav_simulator([[1.0, 0.0], [2.0, 0.0]])
    fusion = SocNavObservationFusion(simulator=simulator, env_config=env_config, max_pedestrians=4)

    first = fusion.next_obs()
    first_ids = first["pedestrians"]["track_id"][:2].copy()
    simulator.ped_pos = np.array([[1.0, 0.0], [3.0, 0.0]], dtype=np.float32)
    occluded = fusion.next_obs()
    assert occluded["pedestrians"]["count"][0] == pytest.approx(1.0)
    assert int(occluded["pedestrians"]["track_id"][0]) == int(first_ids[0])

    simulator.ped_pos = np.array([[1.0, 0.0], [2.0, 0.0]], dtype=np.float32)
    reacquired = fusion.next_obs()
    np.testing.assert_array_equal(reacquired["pedestrians"]["track_id"][:2], first_ids)


def test_socnav_observation_visibility_filters_fov_without_mutating_ground_truth() -> None:
    """Planner-facing pedestrian observations should honor opt-in FOV settings only."""
    env_config = RobotSimulationConfig()
    env_config.observation_visibility = ObservationVisibilitySettings(
        enabled=True,
        fov_degrees=90.0,
    )
    simulator = SimpleNamespace(
        ped_pos=np.array([[3.0, 0.0], [0.0, 3.0]], dtype=np.float32),
        ped_vel=np.zeros((2, 2), dtype=np.float32),
        robots=[
            SimpleNamespace(
                pose=((0.0, 0.0), 0.0),
                current_speed=np.array([0.0, 0.0], dtype=np.float32),
                config=SimpleNamespace(radius=1.0),
            )
        ],
        goal_pos=[np.array([5.0, 0.0], dtype=np.float32)],
        next_goal_pos=[None],
        map_def=SimpleNamespace(width=10.0, height=10.0, obstacles=[]),
        config=SimpleNamespace(time_per_step_in_secs=0.1),
    )

    obs = SocNavObservationFusion(
        simulator=simulator,
        env_config=env_config,
        max_pedestrians=4,
    ).next_obs()

    assert obs["pedestrians"]["count"][0] == pytest.approx(1.0)
    assert obs["pedestrians"]["positions"][0].tolist() == pytest.approx([3.0, 0.0])
    assert simulator.ped_pos.shape == (2, 2)


def test_socnav_observation_visibility_filters_range() -> None:
    """Planner-facing pedestrian observations should honor opt-in range settings."""
    env_config = RobotSimulationConfig()
    env_config.observation_visibility = ObservationVisibilitySettings(
        enabled=True,
        max_range_m=2.5,
    )
    simulator = SimpleNamespace(
        ped_pos=np.array([[2.0, 0.0], [3.0, 0.0]], dtype=np.float32),
        ped_vel=np.zeros((2, 2), dtype=np.float32),
        robots=[
            SimpleNamespace(
                pose=((0.0, 0.0), 0.0),
                current_speed=np.array([0.0, 0.0], dtype=np.float32),
                config=SimpleNamespace(radius=1.0),
            )
        ],
        goal_pos=[np.array([5.0, 0.0], dtype=np.float32)],
        next_goal_pos=[None],
        map_def=SimpleNamespace(width=10.0, height=10.0, obstacles=[]),
        config=SimpleNamespace(time_per_step_in_secs=0.1),
    )

    obs = SocNavObservationFusion(
        simulator=simulator,
        env_config=env_config,
        max_pedestrians=4,
    ).next_obs()

    assert obs["pedestrians"]["count"][0] == pytest.approx(1.0)
    np.testing.assert_allclose(
        obs["pedestrians"]["positions"][0],
        np.array([2.0, 0.0], dtype=np.float32),
    )


def test_socnav_observation_visibility_360_keeps_current_pedestrian_contract() -> None:
    """Full-FOV visibility should reproduce the unfiltered pedestrian observation."""
    env_config = RobotSimulationConfig()
    env_config.observation_visibility = ObservationVisibilitySettings(
        enabled=True,
        fov_degrees=360.0,
        max_range_m=None,
    )
    simulator = SimpleNamespace(
        ped_pos=np.array([[3.0, 0.0], [0.0, 3.0]], dtype=np.float32),
        ped_vel=np.zeros((2, 2), dtype=np.float32),
        robots=[
            SimpleNamespace(
                pose=((0.0, 0.0), 0.0),
                current_speed=np.array([0.0, 0.0], dtype=np.float32),
                config=SimpleNamespace(radius=1.0),
            )
        ],
        goal_pos=[np.array([5.0, 0.0], dtype=np.float32)],
        next_goal_pos=[None],
        map_def=SimpleNamespace(width=10.0, height=10.0, obstacles=[]),
        config=SimpleNamespace(time_per_step_in_secs=0.1),
    )

    obs = SocNavObservationFusion(
        simulator=simulator,
        env_config=env_config,
        max_pedestrians=4,
    ).next_obs()

    assert obs["pedestrians"]["count"][0] == pytest.approx(2.0)
    np.testing.assert_allclose(
        obs["pedestrians"]["positions"][:2],
        np.array([[3.0, 0.0], [0.0, 3.0]], dtype=np.float32),
    )


def test_socnav_lost_pedestrian_memory_predicts_then_drops_after_horizon() -> None:
    """Lost pedestrians should persist with constant velocity only within the configured horizon."""
    env_config = RobotSimulationConfig()
    env_config.observation_visibility = ObservationVisibilitySettings(
        enabled=True,
        fov_degrees=90.0,
        memory_for_lost_pedestrians=True,
        lost_pedestrian_memory_horizon_s=1.0,
    )
    simulator = SimpleNamespace(
        ped_pos=np.array([[2.0, 0.0]], dtype=np.float32),
        ped_vel=np.array([[1.0, 0.0]], dtype=np.float32),
        robots=[
            SimpleNamespace(
                pose=((0.0, 0.0), 0.0),
                current_speed=np.array([0.0, 0.0], dtype=np.float32),
                config=SimpleNamespace(radius=1.0),
            )
        ],
        goal_pos=[np.array([5.0, 0.0], dtype=np.float32)],
        next_goal_pos=[None],
        map_def=SimpleNamespace(width=10.0, height=10.0, obstacles=[]),
        config=SimpleNamespace(time_per_step_in_secs=0.5),
    )
    fusion = SocNavObservationFusion(
        simulator=simulator,
        env_config=env_config,
        max_pedestrians=4,
    )

    first = fusion.next_obs()
    assert first["pedestrians"]["count"][0] == pytest.approx(1.0)

    simulator.ped_pos = np.array([[0.0, 2.0]], dtype=np.float32)
    remembered = fusion.next_obs()
    assert remembered["pedestrians"]["count"][0] == pytest.approx(1.0)
    np.testing.assert_allclose(
        remembered["pedestrians"]["positions"][0],
        np.array([2.5, 0.0], dtype=np.float32),
    )

    remembered_again = fusion.next_obs()
    assert remembered_again["pedestrians"]["count"][0] == pytest.approx(1.0)
    np.testing.assert_allclose(
        remembered_again["pedestrians"]["positions"][0],
        np.array([3.0, 0.0], dtype=np.float32),
    )

    dropped = fusion.next_obs()
    assert dropped["pedestrians"]["count"][0] == pytest.approx(0.0)


def test_socnav_observation_visibility_filters_static_occluded_pedestrian() -> None:
    """Static obstacle geometry should hide pedestrians behind an occluding polygon."""
    env_config = RobotSimulationConfig()
    env_config.observation_visibility = ObservationVisibilitySettings(
        enabled=True,
        static_occlusion=True,
    )
    obstacle = Obstacle([(1.0, -0.5), (2.0, -0.5), (2.0, 0.5), (1.0, 0.5)])
    simulator = SimpleNamespace(
        ped_pos=np.array([[3.0, 0.0], [0.0, 3.0]], dtype=np.float32),
        ped_vel=np.zeros((2, 2), dtype=np.float32),
        robots=[
            SimpleNamespace(
                pose=((0.0, 0.0), 0.0),
                current_speed=np.array([0.0, 0.0], dtype=np.float32),
                config=SimpleNamespace(radius=1.0),
            )
        ],
        goal_pos=[np.array([5.0, 0.0], dtype=np.float32)],
        next_goal_pos=[None],
        map_def=SimpleNamespace(width=10.0, height=10.0, obstacles=[obstacle]),
        config=SimpleNamespace(time_per_step_in_secs=0.1),
    )

    obs = SocNavObservationFusion(
        simulator=simulator,
        env_config=env_config,
        max_pedestrians=4,
    ).next_obs()

    assert obs["pedestrians"]["count"][0] == pytest.approx(1.0)
    assert obs["pedestrians"]["positions"][0].tolist() == pytest.approx([0.0, 3.0])
    np.testing.assert_allclose(
        simulator.ped_pos,
        np.array([[3.0, 0.0], [0.0, 3.0]], dtype=np.float32),
    )


def test_socnav_observation_visibility_filters_dynamic_occluded_pedestrian() -> None:
    """Opt-in dynamic occlusion should hide pedestrians blocked by nearer pedestrians."""
    env_config = RobotSimulationConfig()
    env_config.observation_visibility = ObservationVisibilitySettings(
        enabled=True,
        dynamic_occlusion=True,
    )
    simulator = SimpleNamespace(
        ped_pos=np.array([[2.0, 0.0], [4.0, 0.0], [4.0, 1.0]], dtype=np.float32),
        ped_vel=np.zeros((3, 2), dtype=np.float32),
        robots=[
            SimpleNamespace(
                pose=((0.0, 0.0), 0.0),
                current_speed=np.array([0.0, 0.0], dtype=np.float32),
                config=SimpleNamespace(radius=1.0),
            )
        ],
        goal_pos=[np.array([5.0, 0.0], dtype=np.float32)],
        next_goal_pos=[None],
        map_def=SimpleNamespace(width=10.0, height=10.0, obstacles=[]),
        config=SimpleNamespace(time_per_step_in_secs=0.1),
    )

    obs = SocNavObservationFusion(
        simulator=simulator,
        env_config=env_config,
        max_pedestrians=4,
    ).next_obs()

    assert obs["pedestrians"]["count"][0] == pytest.approx(2.0)
    assert obs["pedestrians"]["positions"][0].tolist() == pytest.approx([2.0, 0.0])
    assert obs["pedestrians"]["positions"][1].tolist() == pytest.approx([4.0, 1.0])


def test_socnav_observation_no_stale_pedestrian_data_on_shrink() -> None:
    """Stale padded values from prior next_obs() calls must not leak into unfilled
    buffer rows when simulated pedestrian count shrinks."""
    env_config = RobotSimulationConfig()
    simulator = SimpleNamespace(
        ped_pos=np.array([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]], dtype=np.float32),
        ped_vel=np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]], dtype=np.float32),
        robots=[
            SimpleNamespace(
                pose=((0.0, 0.0), 0.0),
                current_speed=np.array([0.0, 0.0], dtype=np.float32),
                config=SimpleNamespace(radius=1.0),
            )
        ],
        goal_pos=[np.array([5.0, 0.0], dtype=np.float32)],
        next_goal_pos=[None],
        map_def=SimpleNamespace(width=10.0, height=10.0, obstacles=[]),
        config=SimpleNamespace(time_per_step_in_secs=0.1),
    )
    fusion = SocNavObservationFusion(
        simulator=simulator,
        env_config=env_config,
        max_pedestrians=4,
    )

    obs1 = fusion.next_obs()
    assert obs1["pedestrians"]["count"][0] == pytest.approx(3.0)
    pos1_row2 = obs1["pedestrians"]["positions"][2].copy()
    vel1_row2 = obs1["pedestrians"]["velocities"][2].copy()

    # Shrink from 3 pedestrians to 1 for the second call
    simulator.ped_pos = np.array([[1.0, 1.0]], dtype=np.float32)
    simulator.ped_vel = np.array([[1.0, 0.0]], dtype=np.float32)
    obs2 = fusion.next_obs()

    assert obs2["pedestrians"]["count"][0] == pytest.approx(1.0)
    np.testing.assert_array_equal(
        obs2["pedestrians"]["positions"][0],
        np.array([1.0, 1.0], dtype=np.float32),
    )
    for i in range(1, 4):
        np.testing.assert_array_equal(
            obs2["pedestrians"]["positions"][i],
            np.zeros(2, dtype=np.float32),
            err_msg=f"Stale position leaked at padded row {i}",
        )
        np.testing.assert_array_equal(
            obs2["pedestrians"]["velocities"][i],
            np.zeros(2, dtype=np.float32),
            err_msg=f"Stale velocity leaked at padded row {i}",
        )

    # Verify snapshot semantics: first observation arrays must not be mutated
    np.testing.assert_array_equal(
        obs1["pedestrians"]["positions"][2],
        pos1_row2,
        err_msg="Snapshot semantics violated: first observation position mutated",
    )
    np.testing.assert_array_equal(
        obs1["pedestrians"]["velocities"][2],
        vel1_row2,
        err_msg="Snapshot semantics violated: first observation velocity mutated",
    )


def test_static_occlusion_cache_refresh_on_map_def_change() -> None:
    """Static-occlusion cache should rebuild when simulator.map_def identity changes."""
    env_config = RobotSimulationConfig()
    env_config.observation_visibility = ObservationVisibilitySettings(
        enabled=True,
        static_occlusion=True,
    )
    obstacle = Obstacle([(1.0, -0.5), (2.0, -0.5), (2.0, 0.5), (1.0, 0.5)])
    simulator = SimpleNamespace(
        ped_pos=np.array([[3.0, 0.0], [0.0, 3.0]], dtype=np.float32),
        ped_vel=np.zeros((2, 2), dtype=np.float32),
        robots=[
            SimpleNamespace(
                pose=((0.0, 0.0), 0.0),
                current_speed=np.array([0.0, 0.0], dtype=np.float32),
                config=SimpleNamespace(radius=1.0),
            )
        ],
        goal_pos=[np.array([5.0, 0.0], dtype=np.float32)],
        next_goal_pos=[None],
        map_def=SimpleNamespace(width=10.0, height=10.0, obstacles=[obstacle]),
        config=SimpleNamespace(time_per_step_in_secs=0.1),
    )
    fusion = SocNavObservationFusion(
        simulator=simulator,
        env_config=env_config,
        max_pedestrians=4,
    )

    obs1 = fusion.next_obs()
    assert obs1["pedestrians"]["count"][0] == pytest.approx(1.0)

    # Replace map_def with a new object containing different obstacles
    new_obstacle = Obstacle([(3.5, -0.5), (4.5, -0.5), (4.5, 0.5), (3.5, 0.5)])
    simulator.map_def = SimpleNamespace(width=10.0, height=10.0, obstacles=[new_obstacle])

    obs2 = fusion.next_obs()
    assert obs2["pedestrians"]["count"][0] == pytest.approx(2.0)


def test_static_occlusion_cache_refresh_on_obstacles_change() -> None:
    """Static-occlusion cache should rebuild when obstacles list identity changes on same map_def."""
    env_config = RobotSimulationConfig()
    env_config.observation_visibility = ObservationVisibilitySettings(
        enabled=True,
        static_occlusion=True,
    )
    obstacle = Obstacle([(1.0, -0.5), (2.0, -0.5), (2.0, 0.5), (1.0, 0.5)])
    map_def = SimpleNamespace(width=10.0, height=10.0, obstacles=[obstacle])
    simulator = SimpleNamespace(
        ped_pos=np.array([[3.0, 0.0], [0.0, 3.0]], dtype=np.float32),
        ped_vel=np.zeros((2, 2), dtype=np.float32),
        robots=[
            SimpleNamespace(
                pose=((0.0, 0.0), 0.0),
                current_speed=np.array([0.0, 0.0], dtype=np.float32),
                config=SimpleNamespace(radius=1.0),
            )
        ],
        goal_pos=[np.array([5.0, 0.0], dtype=np.float32)],
        next_goal_pos=[None],
        map_def=map_def,
        config=SimpleNamespace(time_per_step_in_secs=0.1),
    )
    fusion = SocNavObservationFusion(
        simulator=simulator,
        env_config=env_config,
        max_pedestrians=4,
    )

    obs1 = fusion.next_obs()
    assert obs1["pedestrians"]["count"][0] == pytest.approx(1.0)

    # Replace obstacles on the same map_def object
    map_def.obstacles = []

    obs2 = fusion.next_obs()
    assert obs2["pedestrians"]["count"][0] == pytest.approx(2.0)


def test_static_occlusion_edge_touch_not_occluded() -> None:
    """A line segment that only touches the obstacle boundary should not occlude."""
    env_config = RobotSimulationConfig()
    env_config.observation_visibility = ObservationVisibilitySettings(
        enabled=True,
        static_occlusion=True,
    )
    obstacle = Obstacle([(1.0, -0.5), (2.0, -0.5), (2.0, 0.5), (1.0, 0.5)])
    simulator = SimpleNamespace(
        ped_pos=np.array([[3.0, 0.5], [3.0, 0.0]], dtype=np.float32),
        ped_vel=np.zeros((2, 2), dtype=np.float32),
        robots=[
            SimpleNamespace(
                pose=((0.0, 0.5), 0.0),
                current_speed=np.array([0.0, 0.0], dtype=np.float32),
                config=SimpleNamespace(radius=1.0),
            )
        ],
        goal_pos=[np.array([5.0, 0.5], dtype=np.float32)],
        next_goal_pos=[None],
        map_def=SimpleNamespace(width=10.0, height=10.0, obstacles=[obstacle]),
        config=SimpleNamespace(time_per_step_in_secs=0.1),
    )
    fusion = SocNavObservationFusion(
        simulator=simulator,
        env_config=env_config,
        max_pedestrians=4,
    )

    obs = fusion.next_obs()

    # Robot at (0, 0.5)
    # ped at (3, 0.5): line at y=0.5 only touches obstacle top edge -> visible
    # ped at (3, 0.0): line goes through obstacle interior -> occluded
    assert obs["pedestrians"]["count"][0] == pytest.approx(1.0)
    np.testing.assert_allclose(obs["pedestrians"]["positions"][0], [3.0, 0.5], atol=1e-6)


def test_position_cap_cache_refreshes_on_map_def_change() -> None:
    """Position cap should refresh when map_def identity or width/height changes."""
    env_config = RobotSimulationConfig()
    simulator = SimpleNamespace(
        ped_pos=np.zeros((1, 2), dtype=np.float32),
        ped_vel=np.zeros((1, 2), dtype=np.float32),
        robots=[
            SimpleNamespace(
                pose=((0.0, 0.0), 0.0),
                current_speed=np.array([0.0, 0.0], dtype=np.float32),
                config=SimpleNamespace(radius=1.0),
            )
        ],
        goal_pos=[np.array([0.0, 0.0], dtype=np.float32)],
        next_goal_pos=[None],
        map_def=SimpleNamespace(width=120.0, height=80.0),
        config=SimpleNamespace(time_per_step_in_secs=0.1),
    )
    fusion = SocNavObservationFusion(
        simulator=simulator,
        env_config=env_config,
        max_pedestrians=4,
    )

    cap1 = fusion._position_cap()
    cap1_id = id(cap1)
    assert cap1.tolist() == pytest.approx([120.0, 80.0])

    cap1_again = fusion._position_cap()
    assert id(cap1_again) == cap1_id, "Same map_def should reuse cached array"

    # Mutate width on same map_def object — should refresh
    simulator.map_def.width = 200.0
    cap2 = fusion._position_cap()
    assert cap2.tolist() == pytest.approx([200.0, 80.0])
    assert id(cap2) != cap1_id, "Width change should produce new cached array"

    # Replace map_def entirely — should refresh
    simulator.map_def = SimpleNamespace(width=60.0, height=60.0)
    cap3 = fusion._position_cap()
    assert cap3.tolist() == pytest.approx([60.0, 60.0])
    assert id(cap3) != id(cap2), "Map def replacement should produce new cached array"

    # reset_cache should clear position cap too
    fusion.reset_cache()
    cap4 = fusion._position_cap()
    assert cap4.tolist() == pytest.approx([60.0, 60.0])

    # Verify next_obs() also respects refreshed caps
    cap_via_obs = fusion.next_obs()["map"]["size"]
    np.testing.assert_array_equal(cap_via_obs, np.array([60.0, 60.0], dtype=np.float32))


def _memory_scene() -> tuple[SimpleNamespace, SimpleNamespace, SocNavObservationFusion]:
    """Place one persistent pedestrian and one recyclable route slot in view."""
    config = RobotSimulationConfig()
    config.observation_visibility = ObservationVisibilitySettings(
        enabled=True,
        fov_degrees=90.0,
        memory_for_lost_pedestrians=True,
        lost_pedestrian_memory_horizon_s=1.0,
    )
    sim = _build_socnav_simulator([[2, 0], [3, 0]], [[1, 0], [0, 0]])
    route = SimpleNamespace(global_ped_offset=1, respawn_epochs={})
    sim.peds_behaviors = [SimpleNamespace(), route]
    fusion = SocNavObservationFusion(simulator=sim, env_config=config, max_pedestrians=4)
    assert fusion.next_obs()["pedestrians"]["count"][0] == 2
    sim.ped_pos[:] = [[0, 4], [0, 5]]
    return sim, route, fusion


def test_replaced_slot_preserves_only_other_occluded_track() -> None:
    """A second replacement must also invalidate the last sighting in that slot."""
    sim, route, fusion = _memory_scene()
    for epoch, expected_x in ((1, 2.1), (2, 2.3)):
        route.respawn_epochs[0] = epoch
        rows = fusion.next_obs()["pedestrians"]
        assert rows["count"][0] == 1
        np.testing.assert_allclose(rows["positions"][0], [expected_x, 0], atol=1e-6)
        sim.ped_pos[1] = [4 + epoch, 0]
        rows = fusion.next_obs()["pedestrians"]
        assert rows["count"][0] == 2
        np.testing.assert_allclose(rows["positions"][1], sim.ped_pos[1])
        sim.ped_pos[1] = [0, 5]


def test_replaced_slot_absent_from_forecast(monkeypatch: pytest.MonkeyPatch) -> None:
    """Only the still-present walker may occupy a forecast input row."""
    from robot_sf.planner.socnav_prediction import PredictionPlannerAdapter

    _, route, fusion = _memory_scene()
    route.respawn_epochs[0] = 1
    planner = PredictionPlannerAdapter()
    monkeypatch.setattr(planner, "_ensure_model", lambda: None)
    state, mask, _, _ = planner._build_model_input(fusion.next_obs())
    assert mask.sum() == 1
    np.testing.assert_allclose(state[0, :2], [2.1, 0])


def test_replaced_slot_reset_forgets_same_epoch() -> None:
    """An episode reset must discard even tracks whose epoch matches again."""
    _, _, fusion = _memory_scene()
    fusion.reset_cache()
    assert fusion.next_obs()["pedestrians"]["count"][0] == 0


def test_replaced_slot_leaves_no_nearby_grid_or_list_entry(monkeypatch: pytest.MonkeyPatch) -> None:
    """Compare the live grid and flattened list when a visible walker respawns far away."""
    from robot_sf.gym_env.environment_factory import make_robot_env
    from robot_sf.gym_env.observation_mode import ObservationMode
    from robot_sf.nav.occupancy_grid import GridChannel, GridConfig

    config = RobotSimulationConfig(
        observation_mode=ObservationMode.SOCNAV_STRUCT,
        observation_visibility=ObservationVisibilitySettings(
            enabled=True,
            max_range_m=5.0,
            fov_degrees=360.0,
            memory_for_lost_pedestrians=True,
            lost_pedestrian_memory_horizon_s=1.0,
        ),
        use_occupancy_grid=True,
        include_grid_in_observation=True,
        grid_config=GridConfig(
            use_ego_frame=True,
            width=10,
            height=10,
            resolution=0.2,
            channels=[GridChannel.OBSTACLES, GridChannel.PEDESTRIANS],
        ),
    )
    env = make_robot_env(config=config)
    try:
        env.reset()
        sim = env.simulator
        positions = np.array([sim.robot_poses[0][0]], dtype=float) + [2, 0]
        route = SimpleNamespace(global_ped_offset=0, respawn_epochs={})
        monkeypatch.setattr(sim, "peds_behaviors", [route])
        monkeypatch.setattr(sim, "step_once", lambda actions: None)
        monkeypatch.setattr(type(sim), "ped_pos", property(lambda _: positions))
        monkeypatch.setattr(type(sim), "ped_vel", property(lambda _: np.zeros_like(positions)))
        first = env.step(np.zeros(2))[0]
        assert first["occupancy_grid"][1].any()
        assert first["pedestrians_count"][0] == 1
        positions[0, 0] += 20
        route.respawn_epochs[0] = 1
        replaced = env.step(np.zeros(2))[0]
        assert not replaced["occupancy_grid"][1].any()
        assert replaced["pedestrians_count"][0] == 0
    finally:
        env.close()


@pytest.mark.parametrize("remember", [False, True])
def test_full_tracker_does_not_reuse_lost_id(remember: bool) -> None:
    """An unmatched detection and its later extrapolation must stay unidentified."""
    config = RobotSimulationConfig()
    config.observation_visibility = ObservationVisibilitySettings(
        enabled=True,
        max_range_m=8.0,
        memory_for_lost_pedestrians=remember,
        lost_pedestrian_memory_horizon_s=1.0,
        include_track_ids=True,
        tracking_config={"enabled": True, "max_tracks": 1, "confirmation_steps": 1},
    )
    sim = _build_socnav_simulator([[2, 0]])
    route = SimpleNamespace(global_ped_offset=0, respawn_epochs={})
    sim.peds_behaviors = [route]
    fusion = SocNavObservationFusion(simulator=sim, env_config=config, max_pedestrians=1)
    first_id = fusion.next_obs()["pedestrians"]["track_id"][0]
    assert first_id > 0
    sim.ped_pos[0] = [0, 10]
    occluded = fusion.next_obs()["pedestrians"]
    assert occluded["track_id"][0] == (first_id if remember else -1)
    sim.ped_pos[0] = [0, 7]
    route.respawn_epochs[0] = 1
    newcomer = fusion.next_obs()["pedestrians"]
    assert newcomer["count"][0] == 1
    assert newcomer["track_id"][0] == -1
    sim.ped_pos[0] = [0, 10]
    hidden = fusion.next_obs()["pedestrians"]
    assert hidden["count"][0] == int(remember)
    assert hidden["track_id"][0] == -1


def test_intermediate_sighting_survives_hidden_turn() -> None:
    """A sighting between decisions updates memory, a later hidden turn cannot."""
    config = RobotSimulationConfig(
        observation_visibility=ObservationVisibilitySettings(
            enabled=True,
            fov_degrees=90.0,
            memory_for_lost_pedestrians=True,
            lost_pedestrian_memory_horizon_s=0.1,
        )
    )
    sim = _build_socnav_simulator([[0.0, 2.0]], [[1.0, 0.0]])
    sim.config.time_per_step_in_secs = 0.05
    fusion = SocNavObservationFusion(simulator=sim, env_config=config, max_pedestrians=1)
    assert fusion.next_obs()["pedestrians"]["count"][0] == 0
    sim.ped_pos[0] = (2.0, 0.0)
    assert fusion.next_obs()["pedestrians"]["count"][0] == 1
    sim.ped_pos[0] = (0.0, 2.0)
    sim.ped_vel[0] = (0.0, 1.0)
    for x in (2.05, 2.1):
        remembered = fusion.next_obs()["pedestrians"]
        np.testing.assert_allclose(remembered["positions"][0], (x, 0.0), atol=1e-6)
        np.testing.assert_array_equal(remembered["velocities"][0], (1.0, 0.0))
    assert fusion.next_obs()["pedestrians"]["count"][0] == 0
