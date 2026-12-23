"""Regression checks for scanner streams across Gymnasium resets."""

from contextlib import closing

import numpy as np

from robot_sf.gym_env.environment_factory import make_robot_env
from robot_sf.gym_env.unified_config import EnvSettings
from robot_sf.sensor.range_sensor import LidarScannerSettings, range_postprocessing
from robot_sf.sensor.sensor_fusion import OBS_RAYS


def test_seeded_scans_replay_with_interleaved_environments():
    """Fixed geometry separates different noise from different crowd draws."""
    settings = LidarScannerSettings(scan_noise=[0.0, 1.0])
    with (
        closing(make_robot_env(EnvSettings(lidar_config=settings), seed=1001)) as first,
        closing(make_robot_env(EnvSettings(lidar_config=settings), seed=1002)) as second,
    ):

        def scan(env):
            return env.state.sensors.lidar_sensor().copy()

        initial = first.reset(seed=1001)[0][OBS_RAYS].copy()
        expected = [scan(first), scan(first)]
        np.testing.assert_array_equal(first.reset(seed=1001)[0][OBS_RAYS], initial)
        second.reset(seed=1002)
        for reference in expected:
            scan(second)
            np.testing.assert_array_equal(scan(first), reference)

        # Compare the same unit ranges in both workers after equal numbers of draws.
        def corrupt(env, seed):
            env.reset(seed=seed)
            values = np.ones(32)
            range_postprocessing(
                values, settings.scan_noise_array, 10.0, env.state.occupancy.lidar_rng
            )
            return values

        reference = corrupt(first, 1001)
        assert not np.array_equal(reference, corrupt(second, 1002))
        np.testing.assert_array_equal(reference, corrupt(second, 1001))


def test_disabled_noise_preserves_clipped_ranges():
    """Both the legacy call and private stream leave valid ranges unchanged."""
    for rng in (None, np.random.default_rng(42)):
        values = np.array([0.0, 1.25, 10.0, 12.0, np.inf])
        range_postprocessing(values, np.zeros(2), 10.0, rng)
        np.testing.assert_array_equal(values, [0.0, 1.25, 10.0, 10.0, 10.0])


def test_vector_workers_use_their_own_reset_seeds():
    """Compare equal input ranges after SB3 distributes consecutive worker seeds."""
    from robot_sf.training.threaded_vec_env import ThreadedVecEnv

    with closing(ThreadedVecEnv([make_robot_env, make_robot_env])) as vec:

        def sample():
            vec.seed(1001)
            vec.reset()
            values = np.ones((2, 32))
            for row, env in zip(values, vec.envs, strict=True):
                range_postprocessing(row, np.array([0.0, 1.0]), 10.0, env.state.occupancy.lidar_rng)
            return values

        first = sample()
        assert not np.array_equal(*first)
        np.testing.assert_array_equal(first, sample())


def test_shared_world_scanners_repeat_and_differ():
    """Several robots in one world each keep a stream from the world's seed."""
    from robot_sf.gym_env.shared_world import SharedWorldRunner

    config = EnvSettings(lidar_config=LidarScannerSettings(scan_noise=[0.0, 1.0]))
    world = SharedWorldRunner.create(world_id="noise", env_config=config, num_robots=2, seed=1001)

    def noise(seed):
        if seed is not None:
            world.reset(seed=seed)
        rows = np.ones((2, 32))
        for row, state in zip(rows, world._states, strict=True):
            range_postprocessing(row, np.array([0.0, 1.0]), 10.0, state.occupancy.lidar_rng)
        return rows

    first = noise(1001)
    assert not np.array_equal(*first)
    assert not np.array_equal(first, noise(None))
    np.testing.assert_array_equal(first, noise(1001))


def test_drawing_a_frame_leaves_the_sensor_noise_alone():
    """A recorded episode and an unrecorded one see the same scans."""
    settings = LidarScannerSettings(scan_noise=[0.0, 1.0])

    def rays(draw):
        with closing(make_robot_env(EnvSettings(lidar_config=settings), seed=1001)) as env:
            seen = [env.reset(seed=1001)[0][OBS_RAYS].copy()]
            for _ in range(3):
                if draw:
                    assert len(env._prepare_visualizable_state().ray_vecs)
                seen.append(env.step(np.zeros(2, dtype=np.float32))[0][OBS_RAYS].copy())
        return seen

    np.testing.assert_array_equal(rays(draw=False), rays(draw=True))
