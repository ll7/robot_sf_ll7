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
