"""Partial SocNav observations must not reveal hidden positions through the grid."""

from contextlib import closing
from unittest.mock import patch

import numpy as np
import pytest
from pysocialforce.config import FOUNDATION_WALL_DEFAULT

from robot_sf.benchmark.effective_physics import capture_effective_physics
from robot_sf.gym_env.environment_factory import make_robot_env
from robot_sf.gym_env.observation_mode import ObservationMode
from robot_sf.gym_env.unified_config import ObservationVisibilitySettings, RobotSimulationConfig
from robot_sf.nav.map_config import MapDefinitionPool, SinglePedestrianDefinition
from robot_sf.nav.occupancy_grid import GridChannel, GridConfig
from robot_sf.nav.svg_map_parser import convert_map
from robot_sf.sim.sim_config import SimulationSettings


def _environment(*, memory: bool = False, foundation: bool = False):
    """Cover the whole corridor with a world grid so range filtering is observable."""
    corridor = convert_map("maps/svg_maps/classic_head_on_corridor.svg")
    assert corridor is not None
    corridor.single_pedestrians = [
        SinglePedestrianDefinition(id="walker", start=(15.0, 20.0), role="wait")
    ]
    config = RobotSimulationConfig(
        map_pool=MapDefinitionPool(map_defs={"corridor": corridor}),
        sim_config=SimulationSettings(population_size=1),
        peds_have_static_obstacle_forces=False,
        peds_have_robot_repulsion=False,
        observation_mode=ObservationMode.SOCNAV_STRUCT,
        observation_visibility=ObservationVisibilitySettings(
            enabled=True,
            max_range_m=3.0,
            memory_for_lost_pedestrians=memory,
            lost_pedestrian_memory_horizon_s=0.1,
        ),
        use_occupancy_grid=True,
        include_grid_in_observation=True,
        grid_config=GridConfig(
            width=32.0,
            height=40.0,
            resolution=0.2,
            channels=[GridChannel.OBSTACLES, GridChannel.PEDESTRIANS, GridChannel.COMBINED],
        ),
    )
    if foundation:
        config.sim_config.obstacle_force_law = FOUNDATION_WALL_DEFAULT
    return make_robot_env(config=config)


def test_reset_grid_omits_person_beyond_sensor_range() -> None:
    """The pedestrian is on the map, over ten metres from every possible robot start."""
    with closing(_environment()) as env:
        obs, _ = env.reset()
        assert len(env.simulator.ped_pos) == 1
        assert obs["pedestrians_count"][0] == 0
        walls, people, combined = obs["occupancy_grid"]
        assert not people.any()
        np.testing.assert_array_equal(combined, walls)


@pytest.mark.parametrize("memory", [False, True])
def test_step_grid_uses_reported_position_until_expiry(memory: bool) -> None:
    """A hidden displacement must not move any pedestrian cells to the true position."""
    with closing(_environment(memory=memory)) as env:
        env.reset()
        env.simulator.robots[0].reset_state(((13.0, 20.0), 0.0))
        visible = env.step(np.zeros(2))[0]
        assert visible["pedestrians_count"][0] == 1
        footprint = visible["occupancy_grid"][1].copy()
        assert footprint.any()

        env.simulator.ped_pos[0] = (21.0, 20.0)
        hidden = env.step(np.zeros(2))[0]
        assert hidden["pedestrians_count"][0] == int(memory)
        np.testing.assert_array_equal(hidden["occupancy_grid"][1], footprint if memory else 0)
        expired = env.step(np.zeros(2))[0]
        assert expired["pedestrians_count"][0] == 0
        assert not expired["occupancy_grid"][1].any()
        np.testing.assert_array_equal(env.simulator.ped_pos[0], (21.0, 20.0))


@pytest.mark.parametrize("explicit_radius", [None, 0.42])
def test_grid_physics_is_independent_of_visible_rows(explicit_radius: float | None) -> None:
    """Only observed cells change when a stationary person enters and leaves range."""
    with closing(_environment(foundation=True)) as env:
        if explicit_radius is not None:
            env.simulator.ped_radii = np.array([explicit_radius])
        initial, _ = env.reset()
        assert not initial["occupancy_grid"][1].any()
        snapshots = [capture_effective_physics(env)]
        for x, visible in ((13.0, True), (5.0, False)):
            env.simulator.robots[0].reset_state(((x, 20.0), 0.0))
            grid = env.occupancy_grid
            with patch.object(grid, "generate", wraps=grid.generate) as draw:
                obs = env.step(np.zeros(2))[0]
            drawn = draw.call_args.kwargs["pedestrians"][1]
            radius = 0.35 if explicit_radius is None else obs["pedestrians_radius"][0]
            np.testing.assert_allclose(drawn, [radius] if visible else [])
            assert bool(obs["occupancy_grid"][1].any()) is visible
            assert obs["pedestrians_count"][0] == int(visible)
            snapshots.append(capture_effective_physics(env))

        for snapshot in snapshots:
            assert snapshot["radius_roles"]["occupancy_grid"]["radii_m"] == [
                0.35 if explicit_radius is None else explicit_radius
            ]
            parameters = snapshot["release_design_parameters"]
            assert parameters["pedestrian_radius_convention"] == "role_specific_radii_v1"
