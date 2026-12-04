"""Regression coverage for the robot yaw at the start of a route."""

from math import pi

import pytest

from robot_sf.gym_env.unified_config import PedestrianSimulationConfig, RobotSimulationConfig
from robot_sf.sim import simulator


@pytest.mark.parametrize("with_ego_pedestrian", [False, True], ids=["robot", "ego-pedestrian"])
@pytest.mark.parametrize(
    ("targets", "enabled", "expected_yaw"),
    [
        pytest.param([(3.0, 0.0), (3.0, 3.0)], True, 0.0, id="turn"),
        pytest.param([(3.0, 0.0), (3.0, 3.0)], False, pi / 2, id="legacy"),
        pytest.param([(0.0, 3.0)], True, pi / 2, id="single"),
        pytest.param(
            [(0.0, 0.0), (0.0, 0.0), (0.0, -0.5)],
            True,
            -pi / 2,
            id="coincident-with-outgoing-segment",
        ),
        pytest.param([(0.0, 0.0), (0.0, 0.0)], True, 0.0, id="all-coincident"),
    ],
)
def test_robot_reset_heading(
    test_map, monkeypatch, with_ego_pedestrian, targets, enabled, expected_yaw
):
    """Face the first target or the first available direction when the target is at spawn."""
    spawn = (0.0, 0.0)
    monkeypatch.setattr(simulator, "sample_route", lambda *_args, **_kwargs: [spawn, *targets])
    if with_ego_pedestrian:
        config = PedestrianSimulationConfig(spawn_near_robot=False)
        make_simulators = simulator.init_ped_simulators
    else:
        config = RobotSimulationConfig()
        make_simulators = simulator.init_simulators
    config.seed = 1001
    config.sim_config.population_size = 0
    if enabled:
        config.sim_config.reset_heading_toward_target = True

    (sim,) = make_simulators(config, test_map)

    assert sim.goal_pos[0] == targets[0]
    assert sim.robot_poses[0][0] == spawn
    assert sim.robot_poses[0][1] == pytest.approx(expected_yaw)
