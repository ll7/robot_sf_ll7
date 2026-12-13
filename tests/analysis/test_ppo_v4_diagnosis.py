"""Test the v4 A diagnosis with small, independently calculated inputs."""

from types import SimpleNamespace

import numpy as np
import pytest
from gymnasium.spaces import Box

from robot_sf.baselines.ppo import PPOPlanner
from robot_sf.robot.differential_drive import DifferentialDriveRobot, DifferentialDriveSettings
from scripts.analysis.ppo_v4_diagnosis import map_command, perturb_observation


def test_command_stages_keep_clip_and_drive_limits_distinct():
    """Signed deltas cross zero, and turn acceleration takes effect after target clipping."""
    drive = DifferentialDriveSettings(
        max_linear_speed=0.7,
        max_angular_speed=1.0,
        max_linear_accel=1.0,
        max_linear_decel=2.5,
        max_angular_accel=3.2,
        limited_reverse=True,
        max_reverse_speed=0.5,
    )
    robot = DifferentialDriveRobot(drive)
    robot.state.velocity = (0.10, 0.20)
    planner = PPOPlanner(
        {
            "model_id": "ppo_release_contract_b_v0_2_0_impulse_selected_a",
            "action_space": "unicycle",
        },
        defer_model_loading=True,
    )
    planner.bind_env(SimpleNamespace(simulator=SimpleNamespace(robots=[robot])))
    box = Box(np.array([-1.67, -1.0], np.float32), np.array([1.67, 1.0], np.float32))

    stages = map_command(np.array([-0.15, 2.0]), box, planner, robot, 0.1)

    assert stages.delta == pytest.approx([-0.15, 1.0])
    assert stages.target == pytest.approx([-0.05, 1.0])
    assert stages.acceleration == pytest.approx([-2.0, 8.0])
    assert stages.reachable == pytest.approx([-0.05, 0.52])
    assert robot.current_speed == (0.10, 0.20)


def test_perturbations_are_independent_and_preserve_padding_and_frames():
    """Each intervention starts from the same observation and keeps other fields intact."""
    obs = {
        "occupancy_grid_meta_channel_indices": np.array([1, 2, -1, 0]),
        "occupancy_grid": np.array([[[1, 1]], [[1, 0]], [[0, 1]]], dtype=np.float32),
        "pedestrians_positions": np.array([[1.0, 2.0], [3.0, 4.0], [0.0, 0.0]]),
        "pedestrians_velocities": np.array([[1.0, -2.0], [3.0, -4.0], [9.0, 9.0]]),
        "pedestrians_count": np.array([2.0]),
        "robot_position": np.array([4.0, 5.0]),
        "goal_current": np.array([6.0, 7.0]),
        "goal_next": np.zeros(2),
        "occupancy_grid_meta_robot_pose": np.array([4.0, 5.0, 0.2]),
    }
    original = {key: value.copy() for key, value in obs.items()}
    wall = perturb_observation(obs, "walls")
    np.testing.assert_array_equal(wall["occupancy_grid"], [[[0, 1]], [[0, 0]], [[0, 1]]])
    people = perturb_observation(obs, "people")
    np.testing.assert_array_equal(people["occupancy_grid"], [[[1, 0]], [[1, 0]], [[0, 0]]])
    assert not people["pedestrians_positions"].any()
    assert not people["pedestrians_velocities"].any()
    assert not people["pedestrians_count"].any()
    listed = perturb_observation(obs, "list")
    np.testing.assert_array_equal(listed["occupancy_grid"], original["occupancy_grid"])
    assert not listed["pedestrians_count"].any()
    reversed_vel = perturb_observation(obs, "reverse_velocities")
    np.testing.assert_array_equal(
        reversed_vel["pedestrians_velocities"], [[-1, 2], [-3, 4], [9, 9]]
    )
    zero_vel = perturb_observation(obs, "velocities")
    np.testing.assert_array_equal(zero_vel["pedestrians_velocities"], [[0, 0], [0, 0], [9, 9]])
    swapped = perturb_observation(obs, "swap")
    np.testing.assert_array_equal(swapped["pedestrians_positions"], [[3, 4], [1, 2], [0, 0]])
    np.testing.assert_array_equal(swapped["pedestrians_velocities"], [[3, -4], [1, -2], [9, 9]])
    shifted = perturb_observation(obs, "translate", shift=np.array([0.5, 1.0]))
    np.testing.assert_array_equal(shifted["goal_next"], [0, 0])
    np.testing.assert_array_equal(shifted["goal_current"], [6.5, 8])
    np.testing.assert_array_equal(shifted["pedestrians_positions"], [[1.5, 3], [3.5, 5], [0, 0]])
    np.testing.assert_array_equal(shifted["occupancy_grid_meta_robot_pose"], [4.5, 6, 0.2])
    noop = perturb_observation(obs, "noop")
    for key, value in original.items():
        np.testing.assert_array_equal(obs[key], value)
        np.testing.assert_array_equal(noop[key], value)
        assert not np.shares_memory(noop[key], obs[key])


def test_episode_config_binds_route_sampling_to_development_seed():
    """A comparison must use the same route-sampling seed as the map runner."""
    from scripts.analysis.ppo_v4_diagnosis import episode_config, experiment_scenarios

    matrix, dt, scenes = experiment_scenarios()
    scene = next(scene for scene in scenes if scene["name"] == "classic_doorway_high")
    config = episode_config(matrix, dt, scene, 1001)
    assert config.sim_config.route_spawn_seed == 1001
