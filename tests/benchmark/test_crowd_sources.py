"""Where a walker of a route crowd starts again, in every 0.2.0 scenario.

A group that has finished its route starts again in the source of the route. For the robot these are
new people. They must not appear in front of it, so a source keeps away from the robot's way.
"""

import pytest
from shapely.geometry import LineString, MultiPoint

from robot_sf.benchmark import spawn_preflight as preflight
from robot_sf.ped_npc.ped_behavior import FollowRouteBehavior
from robot_sf.sim.simulator import init_simulators
from robot_sf.training.scenario_loader import build_robot_config_from_scenario
from tests.benchmark.test_scripted_people import MATRICES, ROOT


def _corners(zone):
    """Return the four corners of a zone that is stored as three."""
    a, b, c = zone
    return [a, b, c, (a[0] + c[0] - b[0], a[1] + c[1] - b[1])]


@pytest.mark.parametrize("matrix", MATRICES)
def test_nobody_starts_again_on_the_robots_way(matrix):
    """A source lies at least as far from the robot's route as a restart keeps from the robot.

    That distance covers both bodies and one second of walking. On its route the robot then never
    comes so close to a source that the restart has to wait or to look for another place.
    """
    too_close = {}
    for row in preflight._load_matrix(ROOT / matrix):
        config = build_robot_config_from_scenario(row, scenario_path=ROOT / matrix)
        (world,) = config.map_pool.map_defs.values()
        if not world.ped_routes or not (row.get("simulation_config") or {}).get("ped_density"):
            continue
        simulator = init_simulators(config, world, random_start_pos=False)[0]
        crowd = next(b for b in simulator.peds_behaviors if isinstance(b, FollowRouteBehavior))
        for route in world.ped_routes:
            source = MultiPoint(_corners(route.spawn_zone)).convex_hull
            gap = min(LineString(way.waypoints).distance(source) for way in world.robot_routes)
            if gap < crowd.robot_exclusion_radius:
                too_close[row["name"], route.source_label or route.spawn_id] = round(gap, 2)
    assert not too_close
