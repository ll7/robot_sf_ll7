"""Exercise the shared comfort definition with forces from real simulator steps."""

import numpy as np
import pytest

from robot_sf.benchmark.metrics import EpisodeData, comfort_exposure, force_exceed_events
from robot_sf.gym_env.snqi_proxy import StepSNQIProxy
from robot_sf.ped_npc.ped_robot_force import POSITION_ONLY_ROBOT_FORCE
from robot_sf.sim.sim_config import SimulationSettings
from tests.sim.test_pedestrian_desired_speed import _build_simulator


@pytest.mark.parametrize(
    ("robot_x", "expected_robot_x", "expected_events"),
    [(-1000.0, 0.0, 0.0), (11.5, -10.0 / 1.5**3, 1.0)],
    ids=["isolated-start-from-rest", "robot-force-opposes-goal-drive"],
)
def test_comfort_uses_interaction_force_from_simulator(robot_x, expected_robot_x, expected_events):
    """An isolated start is free of discomfort and an opposing robot force counts."""
    sim = _build_simulator(
        SimulationSettings(
            population_size=1,
            pedestrian_seed=1001,
            desired_speed_mean=1.30,
            pedestrian_robot_force_law=POSITION_ONLY_ROBOT_FORCE,
        )
    )
    sim.peds_behaviors.clear()
    sim.robots[0].reset_state(((robot_x, 10.0), 0.0))
    sim.pysf_sim.peds.state[0, :6] = (10.0, 10.0, 0.0, 0.0, 16.0, 10.0)
    sim.step_once([(0.0, 0.0)])

    np.testing.assert_allclose(sim.last_robot_ped_forces, [[expected_robot_x, 0.0]])
    assert bool(np.linalg.norm(sim.last_ped_forces) > 2.0) is (expected_events == 0.0)
    dt = sim.config.time_per_step_in_secs
    proxy = StepSNQIProxy().compute_step_metrics(sim, dt=dt)
    assert (proxy["force_exceed_events"], proxy["comfort_exposure"]) == (
        expected_events,
        expected_events,
    )

    pos = np.asarray(sim.robot_pos)
    data = EpisodeData(
        robot_pos=pos,
        robot_vel=np.zeros_like(pos),
        robot_acc=np.zeros_like(pos),
        peds_pos=sim.ped_pos[None, ...],
        ped_forces=sim.last_ped_forces[None, ...],
        ped_interaction_forces=sim.last_ped_interaction_forces[None, ...],
        goal=pos[0],
        dt=dt,
        reached_goal_step=None,
    )
    assert (force_exceed_events(data), comfort_exposure(data)) == (expected_events, expected_events)
