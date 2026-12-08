"""Regression tests for the release pedestrian observation settings."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from robot_sf.gym_env.unified_config import ObservationVisibilitySettings, RobotSimulationConfig
from robot_sf.sensor.socnav_observation import SocNavObservationFusion
from robot_sf.training.scenario_loader import load_scenarios, resolve_observation_visibility

PROFILE_DIR = Path("configs/scenarios/sets")


@pytest.fixture
def fusion():
    """A fixed world with a rear detection and an out-of-range goal."""
    simulator = SimpleNamespace(
        ped_pos=np.array([[7.0, 10.0]], dtype=np.float32),
        ped_vel=np.array([[1.0, 0.0]], dtype=np.float32),
        robots=[
            SimpleNamespace(
                pose=((10.0, 10.0), 0.0),
                current_speed=(0.0, 0.0),
                config=SimpleNamespace(radius=0.5),
            )
        ],
        goal_pos=[np.array([22.0, 10.0], dtype=np.float32)],
        next_goal_pos=[np.array([24.0, 10.0], dtype=np.float32)],
        map_def=SimpleNamespace(width=30.0, height=30.0, obstacles=[]),
        config=SimpleNamespace(time_per_step_in_secs=0.1, pedestrian_seed=1001),
    )
    return SocNavObservationFusion(
        simulator=simulator, env_config=RobotSimulationConfig(), max_pedestrians=4
    )


def test_default_rear_detection_and_goal_visibility(fusion) -> None:
    """The main profile detects behind the robot and preserves both route targets."""
    main = fusion.next_obs()
    fusion.env_config.observation_visibility = ObservationVisibilitySettings(enabled=False)
    fusion.reset_cache()
    control = fusion.next_obs()

    assert main["pedestrians"]["count"][0] == 1
    assert main["pedestrians"]["positions"][0].tolist() == [7.0, 10.0]
    for key, goal in (("current", [22.0, 10.0]), ("next", [24.0, 10.0])):
        np.testing.assert_array_equal(main["goal"][key], goal)
        np.testing.assert_array_equal(main["goal"][key], control["goal"][key])


@pytest.mark.parametrize("level", [0.05, 0.10, 0.20])
def test_noise_changes_both_measurements_and_replays(fusion, level) -> None:
    """Named levels perturb both channels without changing simulator draws or state."""
    fusion.simulator.ped_pos[0] = [13.0, 10.0]
    clean = fusion.next_obs()["pedestrians"]
    profile = PROFILE_DIR / f"foundation_observation_noise_{round(level * 100):02d}_v1.yaml"
    scenarios = load_scenarios(profile)
    settings = resolve_observation_visibility(scenarios[0]["observation_visibility"])
    assert settings.tracking_noise_std_m == settings.tracking_noise_std_mps == level
    assert len(scenarios) == 3
    fusion.env_config.observation_visibility = settings
    state = np.random.get_state()

    def measurements():
        fusion.reset_cache()
        return [fusion.next_obs()["pedestrians"] for _ in range(2)]

    first, replay = measurements(), measurements()
    for before, after in zip(state, np.random.get_state(), strict=True):
        np.testing.assert_array_equal(before, after)
    for channel in ("positions", "velocities"):
        assert not np.array_equal(first[0][channel][0], clean[channel][0]), channel
        assert not np.array_equal(first[0][channel][0], first[1][channel][0]), channel
        for drawn, repeated in zip(first, replay, strict=True):
            np.testing.assert_array_equal(drawn[channel], repeated[channel])
    np.testing.assert_array_equal(fusion.simulator.ped_pos, [[13.0, 10.0]])
    np.testing.assert_array_equal(fusion.simulator.ped_vel, [[1.0, 0.0]])


def test_coasting_uses_only_last_detection_and_expires(fusion) -> None:
    """A coast advances a stored measurement and expires on the registered tick."""
    config = fusion.env_config.observation_visibility
    # The fixture uses 0.1 s steps, as does the derivation.
    fusion.simulator.ped_pos[0] = [13.0, 10.0]
    assert fusion.next_obs()["pedestrians"]["count"][0] == 1

    # The hidden truth is deliberately inconsistent with the last detection.
    fusion.simulator.ped_pos[0] = [25.0, 10.0]
    fusion.simulator.ped_vel[0] = [0.0, 9.0]
    first = fusion.next_obs()["pedestrians"]
    assert first["count"][0] == 1
    np.testing.assert_allclose(first["positions"][0], [13.1, 10.0])
    np.testing.assert_array_equal(first["velocities"][0], [1.0, 0.0])

    # The observation register derives 0.5 s from seeds 1001–1030.
    assert config.lost_pedestrian_memory_horizon_s == 0.5
    steps = 5
    for tick in range(2, steps + 1):
        coast = fusion.next_obs()["pedestrians"]
        assert coast["count"][0] == 1
        np.testing.assert_allclose(coast["positions"][0], [13.0 + 0.1 * tick, 10.0])
    assert fusion.next_obs()["pedestrians"]["count"][0] == 0
    fusion.reset_cache()
    assert fusion.next_obs()["pedestrians"]["count"][0] == 0


@pytest.mark.parametrize(("name", "horizon"), [("off", 0.0), ("double", 1.0)])
def test_coasting_profiles_resolve_the_registered_multiples(name, horizon) -> None:
    """The scenario loader applies the declared zero and double horizons."""
    scenarios = load_scenarios(PROFILE_DIR / f"foundation_observation_coast_{name}_v1.yaml")
    assert len(scenarios) == 3
    settings = resolve_observation_visibility(scenarios[0]["observation_visibility"])
    assert settings.effective_metadata()["lost_pedestrian_memory_horizon_s"] == horizon
