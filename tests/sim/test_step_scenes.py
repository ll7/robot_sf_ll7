"""Small hand-computed scenes for the robot environment's sampling contract."""

from contextlib import contextmanager
from math import hypot, sqrt

import numpy as np
import pytest

from robot_sf.gym_env.environment_factory import make_robot_env
from robot_sf.gym_env.observation_mode import ObservationMode
from robot_sf.gym_env.unified_config import RobotSimulationConfig
from robot_sf.nav.map_config import MapDefinitionPool, SinglePedestrianDefinition
from robot_sf.nav.occupancy import circle_collides_any_lines
from robot_sf.nav.svg_map_parser import convert_map
from robot_sf.robot.differential_drive import DifferentialDriveSettings
from robot_sf.sim.sim_config import SimulationSettings


@contextmanager
def _corridor(*, dt=0.1, latency=0, radius=0.35, reactive=False, walking=False):
    """Run one robot and one prescribed person on a straight, empty stretch."""
    corridor = convert_map("maps/svg_maps/classic_head_on_corridor.svg")
    corridor.single_pedestrians = [
        SinglePedestrianDefinition(
            id="walker", start=(15.0, 20.0), goal=(24.0, 20.0), role=None if walking else "wait"
        )
    ]
    config = RobotSimulationConfig(
        map_pool=MapDefinitionPool(map_defs={"corridor": corridor}),
        robot_config=DifferentialDriveSettings(radius=radius),
        sim_config=SimulationSettings(
            time_per_step_in_secs=dt,
            action_latency_steps=latency,
            ped_radius=0.28,
            population_size=1,
        ),
        peds_have_robot_repulsion=reactive,
        peds_have_static_obstacle_forces=False,
        observation_mode=ObservationMode.SOCNAV_STRUCT,
    )
    env = make_robot_env(config=config)
    try:
        env.reset()
        sim = env.simulator
        sim.robot_navs[0].new_route([(24.0, 20.0)], start_pos=(10.0, 20.0))
        sim.robots[0].reset_state(((10.0, 20.0), 0.0))
        sim.ped_pos[0] = (15.0, 20.0)
        yield env
    finally:
        env.close()


@pytest.mark.parametrize(("dt", "hit"), [(0.1, False), (0.05, True)])
def test_grazing_contact_depends_on_sample_interval(dt: float, hit: bool) -> None:
    """At 1.6 m/s the midpoint penetrates by 2 mm while both endpoints are clear."""
    assert hypot(0.08, 0.628) > 0.63
    with _corridor(dt=dt) as env:
        sim = env.simulator
        sim.ped_pos[0] = (10.08, 20.628)
        robot = sim.robots[0]
        robot.state.velocity = (1.6, 0.0)
        robot.state.wheel_speeds = (1.6 / robot.config.wheel_radius,) * 2
        _, _, terminated, _, info = env.step(np.zeros(2))
        assert robot.pos[0] == pytest.approx(10.0 + 1.6 * dt)
        np.testing.assert_allclose(sim.ped_pos[0], (10.08, 20.628), atol=1e-10, rtol=0)
        assert info["meta"]["is_pedestrian_collision"] is hit
        assert bool(terminated) is hit


@pytest.mark.parametrize(("offset", "contact"), [(-1e-6, True), (1e-6, False)])
def test_person_wall_and_corner_contact_band(offset: float, contact: bool) -> None:
    """Probe either side of tangency without assuming exact decimal arithmetic."""
    with _corridor() as env:
        env.simulator.ped_pos[0] = (10.63 + offset, 20.0)
        info = env.step(np.zeros(2))[-1]
        assert info["collision"] is contact
    gap = 0.35 + offset
    edge = np.array([[0.0, 0.0, 1.0, 0.0]])
    assert circle_collides_any_lines(((0.5, gap), 0.35), edge) is contact
    corner = (-gap / sqrt(2), gap / sqrt(2))
    assert circle_collides_any_lines((corner, 0.35), edge) is contact


@pytest.mark.parametrize(("dt", "latency"), [(0.1, 0), (0.05, 0), (0.1, 2)])
def test_delayed_acceleration_over_one_tenth_second(dt: float, latency: int) -> None:
    """A held unit acceleration travels half a centimetre after the queued zeros."""
    with _corridor(dt=dt, latency=latency) as env:
        robot = env.simulator.robots[0]
        for tick in range(latency + round(0.1 / dt)):
            env.step(np.array([1.0, 0.0]))
            if tick < latency:
                assert robot.pos[0] == 10.0
        assert robot.current_speed[0] == pytest.approx(0.1)
        assert robot.pos[0] == pytest.approx(10.005)


@pytest.mark.parametrize(("radius", "index"), [(0.35, 0), (0.45, 1)])
def test_bend_switch_includes_body_radius(radius: float, index: int) -> None:
    """A bend 1.36 m away is inside only the larger switching circle."""
    with _corridor(radius=radius) as env:
        nav = env.simulator.robot_navs[0]
        nav.new_route([(11.36, 20.0), (19.0, 21.0)], start_pos=(8.0, 20.0))
        env.step(np.zeros(2))
        assert nav.waypoint_id == index


def _walk(acceleration: float, *, reactive: bool):
    """Return two consecutive force and position samples for a nearby walker."""
    with _corridor(reactive=reactive, walking=True) as env:
        sim = env.simulator
        sim.ped_pos[0] = (8.6, 20.1)
        sim.ped_vel[0] = (1.0, 0.0)
        samples = []
        for _ in range(2):
            obs = env.step(np.array([acceleration, 0.0]))[0]
            np.testing.assert_allclose(
                obs["pedestrians"]["positions"][0], sim.ped_pos[0], atol=1e-6
            )
            samples.append((sim.robot_pos[0][0], sim.ped_pos.copy(), sim.last_ped_forces.copy()))
        return samples


@pytest.mark.parametrize("reactive", [False, True])
def test_walker_responds_to_the_previous_robot_pose(reactive: bool) -> None:
    """Commands move the robot immediately and can affect the walker one tick later."""
    moving = _walk(1.0, reactive=reactive)
    stopped = _walk(0.0, reactive=reactive)
    assert moving[0][0] > stopped[0][0]
    np.testing.assert_array_equal(moving[0][1], stopped[0][1])
    np.testing.assert_array_equal(moving[0][2], stopped[0][2])
    assert np.array_equal(moving[1][2], stopped[1][2]) is not reactive
