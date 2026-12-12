"""Pedestrian reaction to the robot: reaction delay and wall line of sight.

Both settings default off. With the defaults the robot force reads the true robot state and
ignores walls, as before.
"""

from __future__ import annotations

import numpy as np
import pytest

from robot_sf.common.types import Line2D, Rect
from robot_sf.gym_env.unified_config import RobotSimulationConfig
from robot_sf.nav.global_route import GlobalRoute
from robot_sf.nav.map_config import MapDefinition, MapDefinitionPool
from robot_sf.nav.obstacle import Obstacle
from robot_sf.ped_npc.ped_robot_force import (
    PedRobotForce,
    PerceivedRobotState,
    reaction_delay_steps,
    wall_hides_robot,
)
from robot_sf.sim.sim_config import SimulationSettings
from robot_sf.sim.simulator import init_simulators
from robot_sf.training.scenario_loader import _apply_simulation_overrides

WALL_LAW = "moussaid_2009_nearest_v1"


def _map(*, wall: bool) -> MapDefinition:
    width = height = 20.0
    spawn_zone: Rect = ((1.0, 1.0), (2.0, 1.0), (1.0, 2.0))
    goal_zone: Rect = ((16.0, 16.0), (17.0, 16.0), (16.0, 17.0))
    bounds: list[Line2D] = [
        ((0.0, 0.0), (width, 0.0)),
        ((width, 0.0), (width, height)),
        ((width, height), (0.0, height)),
        ((0.0, height), (0.0, 0.0)),
    ]
    route = GlobalRoute(
        spawn_id=0,
        goal_id=0,
        waypoints=[(1.2, 1.2), (16.8, 16.8)],
        spawn_zone=spawn_zone,
        goal_zone=goal_zone,
    )
    # A thin wall between x = 6.4 and 6.6, off the robot route, that hides a robot at
    # (8, 10) from a pedestrian at (5, 10).
    obstacles = [Obstacle([(6.4, 8.0), (6.6, 8.0), (6.6, 12.0), (6.4, 12.0)])] if wall else []
    return MapDefinition(
        width=width,
        height=height,
        obstacles=obstacles,
        robot_spawn_zones=[spawn_zone],
        ped_spawn_zones=[spawn_zone],
        robot_goal_zones=[goal_zone],
        bounds=bounds,
        robot_routes=[route],
        ped_goal_zones=[goal_zone],
        ped_crowded_zones=[],
        ped_routes=[route],
        single_pedestrians=[],
    )


def _simulator(overrides: dict | None = None, *, wall: bool = False):
    settings = SimulationSettings(
        obstacle_force_law=WALL_LAW, pedestrian_seed=1001, population_size=1
    )
    config = RobotSimulationConfig(sim_config=settings)
    if overrides:
        _apply_simulation_overrides(config, overrides)
    map_def = _map(wall=wall)
    config.map_pool = MapDefinitionPool(map_defs={"test": map_def})
    return init_simulators(
        config, map_def, num_robots=1, random_start_pos=False, peds_have_obstacle_forces=True
    )[0]


def _robot_force(sim) -> PedRobotForce:
    return next(force for force in sim.pysf_sim.forces if isinstance(force, PedRobotForce))


def _head_on_force(sim, robot_x: float) -> np.ndarray:
    robot = sim.robots[0]
    robot.state.pose = ((robot_x, 10.0), np.pi)
    robot.state.velocity = (0.0, 0.0)
    sim.pysf_sim.peds.state[0, :4] = (5.0, 10.0, 0.8, 0.0)
    sim.pysf_sim.compute_forces()
    return _robot_force(sim).last_forces[0].copy()


# ---------------------------------------------------------------- settings


def test_defaults_leave_settings_identity_unchanged():
    settings = SimulationSettings()
    assert settings.pedestrian_robot_reaction_delay_s == 0.0
    assert settings.pedestrian_robot_line_of_sight is False
    payload = settings.to_dict()
    assert "pedestrian_robot_reaction_delay_s" not in payload
    assert "pedestrian_robot_line_of_sight" not in payload


def test_explicit_settings_enter_the_identity():
    delayed = SimulationSettings(pedestrian_robot_reaction_delay_s=0.5)
    sighted = SimulationSettings(pedestrian_robot_line_of_sight=True)
    assert delayed.to_dict()["pedestrian_robot_reaction_delay_s"] == 0.5
    assert sighted.to_dict()["pedestrian_robot_line_of_sight"] is True
    assert delayed != SimulationSettings()
    assert sighted != SimulationSettings()


@pytest.mark.parametrize("value", [-0.1, float("nan"), float("inf"), "0.5", True])
def test_invalid_delay_is_refused(value):
    with pytest.raises((TypeError, ValueError), match="reaction_delay"):
        SimulationSettings(pedestrian_robot_reaction_delay_s=value)


def test_line_of_sight_must_be_bool():
    with pytest.raises(TypeError, match="line_of_sight"):
        SimulationSettings(pedestrian_robot_line_of_sight=1)


def test_scenario_overrides_reach_the_settings():
    config = RobotSimulationConfig()
    _apply_simulation_overrides(
        config,
        {"pedestrian_robot_reaction_delay_s": 0.5, "pedestrian_robot_line_of_sight": True},
    )
    assert config.sim_config.pedestrian_robot_reaction_delay_s == 0.5
    assert config.sim_config.pedestrian_robot_line_of_sight is True


def test_delay_must_be_whole_steps():
    assert reaction_delay_steps(0.5, 0.1) == 5
    assert reaction_delay_steps(0.0, 0.1) == 0
    with pytest.raises(ValueError, match="whole number of"):
        reaction_delay_steps(0.25, 0.1)


# ---------------------------------------------------------------- perceived robot state


def test_perceived_state_lags_by_the_delay_and_starts_at_the_first_state():
    true = {"pos": (0.0, 0.0), "vel": (1.0, 0.0)}
    seen = PerceivedRobotState(lambda: true["pos"], lambda: true["vel"], delay_steps=2)
    trail = []
    for step in range(5):
        trail.append(seen.pos())
        true["pos"] = (float(step + 1), 0.0)
        seen.record()
    assert trail == [(0.0, 0.0), (0.0, 0.0), (0.0, 0.0), (1.0, 0.0), (2.0, 0.0)]
    assert seen.velocity() == (1.0, 0.0)
    seen.clear()
    assert seen.pos() == true["pos"]


def test_simulator_force_reads_the_robot_state_half_a_second_late():
    sim = _simulator({"pedestrian_robot_reaction_delay_s": 0.5})
    force = _robot_force(sim)
    robot = sim.robots[0]
    start = tuple(float(v) for v in robot.pos)
    seen = []
    true = []
    for _ in range(8):
        seen.append(tuple(float(v) for v in force.get_robot_pos()))
        true.append(tuple(float(v) for v in robot.pos))
        sim.step_once([(1.0, 0.0)])
    assert seen[:6] == [start] * 6
    assert seen[6:] == true[1:3]
    assert true[1] != start


def test_reset_clears_the_delay_history():
    sim = _simulator({"pedestrian_robot_reaction_delay_s": 0.5})
    for _ in range(8):
        sim.step_once([(1.0, 0.0)])
    sim.reset_state()
    robot_now = tuple(float(v) for v in sim.robots[0].pos)
    assert tuple(float(v) for v in _robot_force(sim).get_robot_pos()) == robot_now


def test_default_force_reads_the_true_robot_state():
    sim = _simulator()
    force = _robot_force(sim)
    for _ in range(3):
        sim.step_once([(1.0, 0.0)])
        assert tuple(force.get_robot_pos()) == tuple(sim.robots[0].pos)


def test_delay_is_deterministic():
    def run():
        sim = _simulator({"pedestrian_robot_reaction_delay_s": 0.5})
        for _ in range(20):
            sim.step_once([(1.0, 0.2)])
        return np.asarray(sim.pysf_sim.peds.state, dtype=float).tobytes()

    assert run() == run()


# ---------------------------------------------------------------- line of sight


def test_wall_hides_only_pedestrians_behind_it():
    segments = np.array([[6.5, 3.0, 6.5, 7.0]])
    peds = np.array([[5.0, 5.0], [7.0, 8.0], [5.0, 0.0]])
    hidden = wall_hides_robot(peds, np.array([8.0, 5.0]), segments)
    assert hidden.tolist() == [True, False, False]
    assert wall_hides_robot(peds, np.array([8.0, 5.0]), np.zeros((0, 4))).tolist() == [False] * 3


def test_line_of_sight_removes_the_force_through_a_wall():
    hidden = _head_on_force(_simulator({"pedestrian_robot_line_of_sight": True}, wall=True), 8.0)
    seen = _head_on_force(_simulator(wall=True), 8.0)
    assert np.linalg.norm(seen) > 0.0
    np.testing.assert_array_equal(hidden, [0.0, 0.0])


def test_line_of_sight_keeps_the_force_in_the_open():
    with_switch = _head_on_force(_simulator({"pedestrian_robot_line_of_sight": True}), 8.0)
    without = _head_on_force(_simulator(), 8.0)
    np.testing.assert_array_equal(with_switch, without)
    assert np.linalg.norm(without) > 0.0
