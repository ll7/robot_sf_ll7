"""A person who walks beside the robot keeps to the route, not to where the robot's front points."""

from dataclasses import replace
from math import pi

import numpy as np
import pytest

from robot_sf.gym_env.unified_config import RobotSimulationConfig
from robot_sf.nav.map_config import GlobalRoute, SinglePedestrianDefinition
from robot_sf.sim.sim_config import SimulationSettings
from robot_sf.sim.simulator import init_simulators
from tests.sim.test_pedestrian_desired_speed import _minimal_map
from tests.sim.test_pedestrian_robot_velocity import WALL


def _companion(along_route):
    """A robot whose route runs to the right and then up, with a companion 1.0 m to its left."""
    metadata = {"offset_along_route": True} if along_route else {}
    walker = SinglePedestrianDefinition(
        "h1",
        (6.0, 8.0),
        role="accompany",
        role_target_id="robot:0",
        role_offset=(0.0, 1.0),
        metadata=metadata,
    )
    plain = _minimal_map()
    zones = plain.robot_routes[0]
    route = GlobalRoute(
        0, 0, [(2.0, 5.0), (12.0, 5.0), (12.0, 15.0)], zones.spawn_zone, zones.goal_zone
    )
    world = replace(plain, robot_routes=[route], ped_routes=[], single_pedestrians=[walker])
    settings = SimulationSettings(obstacle_force_law=WALL, pedestrian_seed=1001)
    settings.ped_density_by_difficulty = [0.0]
    settings.difficulty = 0
    return init_simulators(
        RobotSimulationConfig(sim_config=settings), world, random_start_pos=False
    )[0]


def _place(sim, x, y, heading):
    """Return where the companion wants to be for one pose of the robot."""
    sim.robots[0].state.pose = ((x, y), heading)
    sim.peds_behaviors[-1].step()
    return sim.pysf_sim.peds.goal()[0]


@pytest.mark.parametrize("heading", [0.0, 0.4, -pi / 2, pi])
def test_companion_keeps_its_place_while_the_robot_turns(heading):
    """The place is 1.0 m to the left of the route: above the first leg, left of the second."""
    sim = _companion(along_route=True)
    np.testing.assert_allclose(_place(sim, 7.0, 5.2, heading), (7.0, 6.2), atol=1e-12)
    np.testing.assert_allclose(_place(sim, 12.1, 10.0, heading), (11.1, 10.0), atol=1e-12)


def test_without_the_switch_the_place_turns_with_the_robot():
    """Every scene that does not ask for the route keeps the robot's own frame."""
    sim = _companion(along_route=False)
    np.testing.assert_allclose(_place(sim, 7.0, 5.0, 0.0), (7.0, 6.0), atol=1e-12)
    np.testing.assert_allclose(_place(sim, 7.0, 5.0, pi), (7.0, 4.0), atol=1e-12)
