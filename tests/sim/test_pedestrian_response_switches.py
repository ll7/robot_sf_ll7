"""Stepping aside and braking for the robot can be switched off one at a time.

People adjust path and speed separately when they avoid someone (Huber et al. 2014,
https://doi.org/10.1371/journal.pone.0089589). The switches serve counter-experiments.
"""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from robot_sf.gym_env.unified_config import RobotSimulationConfig
from robot_sf.nav.map_config import SinglePedestrianDefinition
from robot_sf.sim.sim_config import SimulationSettings
from robot_sf.sim.simulator import init_simulators
from robot_sf.training.scenario_loader import _apply_simulation_overrides
from tests.sim.test_pedestrian_desired_speed import _minimal_map
from tests.sim.test_pedestrian_robot_velocity import WALL

BODIES = 0.35 + 0.28


def _walk(overrides, robot_x, robot_speed, seconds=8.0):
    """One walker heading to -x along y = 10 and a robot 0.2 m beside that line."""
    config = RobotSimulationConfig(
        sim_config=SimulationSettings(obstacle_force_law=WALL, pedestrian_seed=1001)
    )
    config.sim_config.ped_density_by_difficulty = [0.0]
    config.sim_config.difficulty = 0
    config.robot_config.radius = 0.35
    _apply_simulation_overrides(config, overrides)
    walker = SinglePedestrianDefinition("h1", (15.0, 10.0), goal=(2.0, 10.0))
    world = replace(_minimal_map(), single_pedestrians=[walker])
    sim = init_simulators(config, world, random_start_pos=False)[0]
    robot, peds = sim.robots[0], sim.pysf_sim.peds
    path, gap = [peds.pos()[0].copy()], np.inf
    for step in range(round(seconds / 0.1)):
        robot.state.pose = ((robot_x + robot_speed * step * 0.1, 9.8), 0.0)
        robot.state.velocity = (robot_speed, 0.0)
        sim.step_once([(0.0, 0.0)])
        robot.state.pose = ((robot_x + robot_speed * (step + 1) * 0.1, 9.8), 0.0)
        path.append(peds.pos()[0].copy())
        gap = min(gap, np.linalg.norm(path[-1] - robot.pos) - BODIES)
    path = np.array(path)
    return path, np.linalg.norm(np.diff(path, axis=0), axis=1) / 0.1, gap


ENCOUNTERS = pytest.mark.parametrize(
    ("robot_x", "robot_speed"), [(4.0, 0.8), (9.0, 0.0)], ids=["oncoming", "resting"]
)


@ENCOUNTERS
def test_without_steering_people_only_change_speed(robot_x, robot_speed):
    path, speed, _ = _walk({"pedestrian_robot_steering": False}, robot_x, robot_speed)

    np.testing.assert_allclose(path[:, 1], 10.0, atol=1e-9)
    assert speed.min() < 0.7


@ENCOUNTERS
def test_without_braking_people_only_step_aside(robot_x, robot_speed):
    path, speed, gap = _walk({"pedestrian_robot_braking": False}, robot_x, robot_speed)

    assert path[:, 1].max() > 10.2
    assert speed[path[1:, 0] > 5.0].min() > 1.2
    assert path[-1, 0] < robot_x + robot_speed * 8.0  # the walker went past
    assert gap > 0.0


@ENCOUNTERS
def test_without_both_people_ignore_the_robot(robot_x, robot_speed):
    """The two parts add up to the whole response."""
    neither, _, gap = _walk(
        {"pedestrian_robot_steering": False, "pedestrian_robot_braking": False},
        robot_x,
        robot_speed,
    )
    inactive, _, _ = _walk({"prf_config": {"is_active": False}}, robot_x, robot_speed)

    np.testing.assert_array_equal(neither, inactive)
    assert gap < 0.0


@ENCOUNTERS
def test_explicit_defaults_change_nothing(robot_x, robot_speed):
    written, _, _ = _walk(
        {"pedestrian_robot_steering": True, "pedestrian_robot_braking": True}, robot_x, robot_speed
    )
    np.testing.assert_array_equal(written, _walk({}, robot_x, robot_speed)[0])


@pytest.mark.parametrize("name", ["pedestrian_robot_steering", "pedestrian_robot_braking"])
def test_switch_is_checked_and_enters_the_settings_only_when_off(name):
    with pytest.raises(TypeError, match=name):
        SimulationSettings(**{name: 0})
    assert name not in SimulationSettings().to_dict()
    assert SimulationSettings(**{name: False}).to_dict()[name] is False


@pytest.mark.parametrize(
    ("switch", "steering", "braking"),
    [({}, True, True), ("steering", False, True), ("braking", True, False)],
)
def test_episode_record_names_the_switched_part(switch, steering, braking):
    from robot_sf.benchmark.map_runner.map_runner import _run_map_episode
    from robot_sf.training.scenario_loader import load_scenarios

    path = Path("configs/scenarios/canary_corridor.yaml")
    scenario = load_scenarios(path)[0]
    scenario["simulation_config"].update(obstacle_force_law=WALL)
    if switch:
        scenario["simulation_config"][f"pedestrian_robot_{switch}"] = False
    row = _run_map_episode(
        scenario,
        1001,
        horizon=4,
        dt=0.1,
        record_forces=True,
        snqi_weights=None,
        snqi_baseline=None,
        algo="goal",
        scenario_path=path,
    )
    parameters = row["release_design_parameters"]
    law = parameters["pedestrian_robot_force_law"]
    assert law["enabled"] is True
    assert law.get("steering", True) is steering
    assert law.get("braking", True) is braking
    assert parameters["pedestrian_robot_steering_enabled"] is steering
    assert (law["ttc_register"]["resting_robot_passing_rule"] != "off") is steering
    assert law["ttc_register"]["stopped_robot_braking_enabled"] is braking
