"""Scripted people brake to a stop at the measured rate and stand where the script says."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from robot_sf.gym_env.unified_config import RobotSimulationConfig
from robot_sf.nav.map_config import PedestrianWaitRule, SinglePedestrianDefinition
from robot_sf.ped_npc.ped_robot_force import STOPPED_ROBOT_MAX_DECELERATION_M_S2
from robot_sf.sim.sim_config import SimulationSettings
from robot_sf.sim.simulator import init_simulators
from tests.sim.test_pedestrian_desired_speed import _minimal_map

DT = 0.1
WAIT_S = 2.0


def _walk(
    people: list[SinglePedestrianDefinition], steps: int = 160, **settings
) -> tuple[np.ndarray, np.ndarray]:
    """Return positions and speeds of scripted people while the robot rests in a far corner."""
    config = RobotSimulationConfig(
        sim_config=SimulationSettings(
            difficulty=0, ped_density_by_difficulty=[0.0], pedestrian_seed=1001, **settings
        )
    )
    world = replace(_minimal_map(), ped_routes=[], single_pedestrians=people)
    simulator = init_simulators(config, world, random_start_pos=False)[0]
    peds = simulator.pysf_sim.peds
    places, speeds = [], []
    for _ in range(steps):
        places.append(np.array(peds.pos(), copy=True))
        speeds.append(np.linalg.norm(peds.vel(), axis=1))
        simulator.step_once([(0.0, 0.0)])
    return np.asarray(places), np.asarray(speeds)


def _waiting_walker(**extra) -> SinglePedestrianDefinition:
    return SinglePedestrianDefinition(
        "walker",
        (4.0, 12.0),
        trajectory=[(9.0, 12.0), (15.0, 12.0)],
        wait_at=[PedestrianWaitRule(0, WAIT_S)],
        **extra,
    )


@pytest.mark.parametrize("speed", [0.6, 1.3, 2.25])
def test_walker_brakes_at_the_measured_rate_and_waits_at_the_authored_point(speed):
    """The walk to a wait ends at its waypoint without a drop above 2.5 m/s²."""
    places, speeds = _walk(
        [_waiting_walker(speed_m_s=speed, metadata={"preserve_authored_speed": True})],
        obstacle_force_law="moussaid_2009_nearest_v1",
    )
    rest = np.flatnonzero(speeds[:, 0] < 1e-9)
    assert speeds[:, 0].max() == pytest.approx(speed, abs=0.05)
    drop = (speeds[: rest[0], 0] - speeds[1 : rest[0] + 1, 0]) / DT
    assert drop.max() <= STOPPED_ROBOT_MAX_DECELERATION_M_S2 + 1e-9
    assert np.linalg.norm(places[rest[0], 0] - (9.0, 12.0)) <= 0.03
    # The full wait happens at rest, in one piece, and the walk goes on afterwards.
    assert len(rest) == rest[-1] - rest[0] + 1 == round(WAIT_S / DT)
    assert places[-1, 0, 0] > 11.0


@pytest.mark.parametrize("step", [0.05, 0.0125])
def test_the_speed_that_counts_as_standing_does_not_shrink_with_the_step(step):
    """At 0.1 s a planned pause starts below 0.25 m/s, and it does so at a finer step too."""
    _, speeds = _walk(
        [_waiting_walker(speed_m_s=1.3, metadata={"preserve_authored_speed": True})],
        steps=round(16 / step),
        obstacle_force_law="moussaid_2009_nearest_v1",
        time_per_step_in_secs=step,
    )
    rest = np.flatnonzero(speeds[:, 0] < 1e-9)
    assert 0.2 < speeds[rest[0] - 1, 0] <= 0.25
    assert len(rest) * step == pytest.approx(WAIT_S)


def test_walker_who_waits_at_the_start_stands_from_the_first_step():
    """Braking applies to a walk. A wait at the start leaves nobody rolling away."""
    walker = SinglePedestrianDefinition(
        "walker",
        (9.0, 12.0),
        trajectory=[(9.0, 12.0), (15.0, 12.0)],
        wait_at=[PedestrianWaitRule(0, WAIT_S)],
    )
    places, _ = _walk([walker], steps=15, obstacle_force_law="moussaid_2009_nearest_v1")
    assert np.abs(places[:, 0] - (9.0, 12.0)).max() < 0.02


def test_the_frozen_model_keeps_its_stop():
    """The 0.0.8 pedestrian still stops from walking speed to zero inside the arrival radius."""
    places, speeds = _walk([_waiting_walker()], steps=200)
    rest = np.flatnonzero(speeds[:, 0] < 0.05)[0]
    assert speeds[rest - 1, 0] > 0.6
    assert 0.1 < np.linalg.norm(places[rest, 0] - (9.0, 12.0)) <= 0.2


def _group(joiner_start=(3.0, 12.0), **host) -> list[SinglePedestrianDefinition]:
    """Two people 1.8 m apart with an empty middle at (10, 12), and one who joins them."""
    person = SinglePedestrianDefinition
    return [
        person("a", (10.0, 12.9), initial_group_id="talk", **host),
        person("b", (10.0, 11.1), initial_group_id="talk", **host),
        person("c", joiner_start, role="join", role_target_id="a", join_radius_m=0.8),
    ]


def test_joining_person_stands_at_the_group_and_leaves_its_middle_empty():
    """The walk ends at the joining radius with ordinary braking, and then nobody moves."""
    places, speeds = _walk(
        _group(role="wait"), steps=250, obstacle_force_law="moussaid_2009_nearest_v1"
    )
    rest = np.flatnonzero(speeds[1:, 2] < 1e-9)[0] + 1
    velocities = np.diff(places[:, 2], axis=0) / DT
    pull = np.linalg.norm(np.diff(velocities, axis=0), axis=1) / DT
    assert pull[rest - 12 :].max() <= STOPPED_ROBOT_MAX_DECELERATION_M_S2 + 1e-6
    assert np.ptp(places[rest:, 2], axis=0).max() < 1e-9
    distance = np.linalg.norm(places[-1, 2] - (10.0, 12.0))
    assert 0.75 <= distance <= 0.85


def test_joined_person_walks_on_with_a_group_that_leaves():
    """Standing with the group ends when the group walks away."""
    people = _group()
    for person, y in zip(people[:2], (12.9, 11.1), strict=True):
        person.goal = (17.0, y)
        person.start_delay_s = 9.0
    places, speeds = _walk(people, steps=170, obstacle_force_law="moussaid_2009_nearest_v1")
    assert speeds[85, 2] < 1e-9
    assert places[-1, 2, 0] > 13.0
