"""In "following a person" the person leads on a walk of their own.

Francis et al. 2023, Table III: robot task "Follow human", human behavior "Lead robot".
"""

import numpy as np
import pytest

from robot_sf.benchmark import spawn_preflight as preflight
from robot_sf.common.artifact_paths import get_repository_root
from robot_sf.gym_env.environment_factory import make_robot_env
from robot_sf.training.scenario_loader import build_robot_config_from_scenario

MATRIX = (
    get_repository_root() / "configs/scenarios/classic_interactions_francis2023_release_v0_2_0.yaml"
)


def _walk(name, drive, seconds=30.0):
    """Path of the person while the robot is moved along the corridor by ``drive(t)``."""
    row = next(row for row in preflight._load_matrix(MATRIX) if row["name"] == name)
    env = make_robot_env(
        config=build_robot_config_from_scenario(row, scenario_path=MATRIX), seed=1001
    )
    try:
        env.reset(seed=1001)
        sim = env.simulator
        path = [sim.ped_pos[0].copy()]
        for step in range(round(seconds / 0.1)):
            sim.robots[0].state.pose = ((float(drive(step * 0.1)), 4.5), 0.0)
            sim.robots[0].state.velocity = (0.0, 0.0)
            sim.step_once([(0.0, 0.0)])
            path.append(sim.ped_pos[0].copy())
        return np.array(path)
    finally:
        env.close()


def test_person_walks_ahead_even_when_the_robot_stays_behind():
    waiting = _walk("francis2023_following_human", lambda t: 5.0)
    creeping = _walk("francis2023_following_human", lambda t: 5.0 + 0.05 * t)

    np.testing.assert_allclose(waiting[-1], [35.0, 7.0], atol=0.25)
    np.testing.assert_allclose(waiting, creeping, atol=1e-9)
    # On the robot's line up to the bend before the arrival area, at the walking speed.
    straight = waiting[(waiting[:, 0] > 10.0) & (waiting[:, 0] < 32.0)]
    np.testing.assert_allclose(straight[:, 1], 3.0, atol=0.05)
    assert np.median(np.diff(straight[:, 0])) / 0.1 == pytest.approx(1.30, abs=0.01)


@pytest.mark.parametrize(
    ("name", "offset"),
    [("francis2023_leading_human", -1.5), ("francis2023_accompanying_peer", 0.0)],
)
def test_person_who_follows_the_robot_stays_tied_to_it(name, offset):
    """Here the source has the person follow or accompany the robot."""
    path = _walk(name, lambda t: 5.0 + min(0.8 * t, 15.0), seconds=40.0)

    assert path[-1, 0] == pytest.approx(20.0 + offset, abs=0.5)
