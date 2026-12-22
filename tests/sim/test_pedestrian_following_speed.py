"""The optional slowing behind people ahead, seen from the robot simulation."""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pytest

from robot_sf.benchmark.effective_physics import capture_effective_physics
from robot_sf.benchmark.map_runner.map_runner_env import build_env_config
from robot_sf.benchmark.map_runner.map_runner_identity import (
    _scenario_with_episode_seed_defaults,
)
from robot_sf.gym_env.environment_factory import make_robot_env
from robot_sf.sim.sim_config import SimulationSettings
from robot_sf.training.scenario_loader import load_scenarios

MATRIX = Path("configs/scenarios/classic_interactions_francis2023_release_v0_2_0.yaml")
FIELD = "pedestrian_following_speed"


def _env(name: str, following: bool | None, seed: int = 1001):
    rows = {row["name"]: row for row in load_scenarios(MATRIX)}
    scenario = copy.deepcopy(dict(rows[name]))
    if following is not None:
        scenario.setdefault("simulation_config", {})[FIELD] = following
    scenario = _scenario_with_episode_seed_defaults(scenario, seed=seed)
    env = make_robot_env(
        config=build_env_config(scenario, scenario_path=MATRIX), seed=seed, debug=False
    )
    env.reset(seed=seed)
    return env


def _walk(env, steps: int = 150) -> np.ndarray:
    trace = []
    for _ in range(steps):
        env.step(np.zeros(2))
        trace.append(env.simulator.pysf_sim.peds.state.copy())
    return np.array(trace)


def test_default_keeps_settings_identity():
    """The switch is off by default and changes the identity only when it is on."""
    default = SimulationSettings()
    assert default.pedestrian_following_speed is False
    assert FIELD not in default.to_dict()
    active = SimulationSettings(pedestrian_following_speed=True)
    assert active.to_dict()[FIELD] is True
    assert active != default


@pytest.mark.parametrize("value", [1, "yes", None])
def test_switch_must_be_a_flag(value):
    """Anything but true or false is refused."""
    with pytest.raises(TypeError, match=FIELD):
        SimulationSettings(pedestrian_following_speed=value)


def test_scenario_switch_reaches_the_goal_force_and_the_physics_record():
    """The scenario setting installs the published law and is written to the run record."""
    off, on = (
        _env("classic_doorway_high_scaled_v1", None),
        _env("classic_doorway_high_scaled_v1", True),
    )
    assert off.simulator.pysf_sim.config.desired_force_config.following is None
    law = on.simulator.pysf_sim.config.desired_force_config.following
    assert (law.standstill_spacing_m, law.time_gap_s, law.lateral_reach_m) == (0.36, 1.06, 0.36)
    assert "following_speed" not in capture_effective_physics(off)["pedestrian_speed_model"]
    assert capture_effective_physics(on)["pedestrian_speed_model"]["following_speed"] == {
        "standstill_spacing_m": 0.36,
        "time_gap_s": 1.06,
        "lateral_reach_m": 0.36,
    }


def test_single_pedestrian_scenario_is_unchanged():
    """With one pedestrian the switch changes no position at all."""
    off, on = (_walk(_env("francis2023_entering_room", value)) for value in (False, True))
    assert off.shape[1] == 1
    assert np.array_equal(off, on)


def test_crowded_scenario_changes():
    """With people walking behind one another the switch changes the motion."""
    off, on = (_walk(_env("francis2023_crowd_navigation", value)) for value in (False, True))
    assert not np.array_equal(off, on)
