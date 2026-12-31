"""Route renewal can be independent of the robot after a guarded reset."""

from math import dist

import pytest
from pysocialforce.config import FOUNDATION_WALL_DEFAULT

from robot_sf.gym_env.robot_env import _stable_config_hash
from robot_sf.gym_env.unified_config import RobotSimulationConfig
from robot_sf.nav.svg_map_parser import convert_map
from robot_sf.ped_npc.ped_behavior import FollowRouteBehavior
from robot_sf.sim.simulator import init_simulators
from robot_sf.training.scenario_loader import _apply_simulation_overrides


@pytest.mark.parametrize("rebuild", [False, True])
@pytest.mark.parametrize(
    ("reactive", "opt_in", "admitted"),
    [(False, True, True), (False, False, False), (True, True, False)],
)
def test_route_entry_inside_reaction_buffer(
    reactive: bool, opt_in: bool, admitted: bool, rebuild: bool
) -> None:
    """Only explicit nonreactive renewal admits a clear body inside the buffer."""
    config = RobotSimulationConfig(peds_have_robot_repulsion=reactive)
    config.robot_config.radius = 0.35
    config.sim_config.population_size = 1
    config.sim_config.obstacle_force_law = FOUNDATION_WALL_DEFAULT
    if opt_in:
        config.sim_config.ignore_robot_on_nonreactive_respawn = True
    corridor = convert_map("maps/svg_maps/classic_head_on_corridor.svg")
    sim = init_simulators(config, corridor, random_start_pos=False)[0]
    if rebuild:
        sim.repopulate_crowd()
    else:
        sim.reset_state()
        # Even the opt-in still relocates an overlapping initial placement.
        sim.ped_pos[0] = sim.robot_pos[0]
        sim._enforce_reset_spawn_clearance()
        assert dist(sim.ped_pos[0], sim.robot_pos[0]) > 1.0
    route = next(b for b in sim.peds_behaviors if isinstance(b, FollowRouteBehavior))
    gid = next(iter(route.route_assignments))
    # Every candidate clears the 0.63 m combined radii but lies inside the
    # reaction buffer. No random draw can change the expected decision.
    route.route_assignments[gid].spawn_zone = ((16.0, 20.0), (16.1, 20.0), (16.1, 20.1))
    sim.robots[0].reset_state(((15.0, 20.0), 0.0))
    sim.ped_pos[0] = (20.0, 20.0)
    route.respawn_group_at_start(gid)
    assert route.contact_respawn_deferrals == (0 if admitted else 1)
    if admitted:
        assert 16.0 <= sim.ped_pos[0, 0] <= 16.1
    else:
        assert tuple(sim.ped_pos[0]) == (20.0, 20.0)


def test_scenario_opt_in_is_validated_and_identifiable() -> None:
    """A scenario can request the policy without aliasing the default run."""
    config = RobotSimulationConfig(peds_have_robot_repulsion=False)
    default = _stable_config_hash(config)
    key = "ignore_robot_on_nonreactive_respawn"
    with pytest.raises(ValueError, match="must be a boolean"):
        _apply_simulation_overrides(config, {key: "sometimes"})
    _apply_simulation_overrides(config, {key: True})
    assert config.sim_config.ignore_robot_on_nonreactive_respawn is True
    assert _stable_config_hash(config) != default
    assert config.sim_config.to_dict()[key] is True
