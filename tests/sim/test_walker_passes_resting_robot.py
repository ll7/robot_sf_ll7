"""Walkers go around a resting robot instead of standing in front of it to the end.

Measured walkers pass a person who stands still in a 1.75 m corridor (Moussaid et al. 2009,
condition 2, 148 of 148 recorded paths). The geometry below is worked out by hand: the robot
body is 0.70 m wide, the walker's 0.56 m.
"""

from dataclasses import replace

import numpy as np
import pytest

from robot_sf.gym_env.unified_config import RobotSimulationConfig
from robot_sf.nav.map_config import PedestrianWaitRule, SinglePedestrianDefinition
from robot_sf.nav.obstacle import Obstacle
from robot_sf.ped_npc.ped_robot_force import STOPPED_ROBOT_MAX_DECELERATION_M_S2
from robot_sf.sim.sim_config import SimulationSettings
from robot_sf.sim.simulator import init_simulators
from tests.sim.test_pedestrian_desired_speed import _minimal_map
from tests.sim.test_pedestrian_robot_velocity import WALL

LOW, HIGH = 6.0, 7.8  # the two walls of a 1.80 m footway
BODIES = 0.35 + 0.28


def _wall(x0, x1, y0, y1):
    return Obstacle([(x0, y0), (x1, y0), (x1, y1), (x0, y1)])


def _footway(low=LOW, high=HIGH):
    return [_wall(1.0, 19.0, low - 0.5, low), _wall(1.0, 19.0, high, high + 0.5)]


def _scene(robot, start, trajectory=None, goal=None, walls=(), **kwargs):
    settings = SimulationSettings(obstacle_force_law=WALL, pedestrian_seed=1001)
    settings.ped_density_by_difficulty = [0.0]
    settings.difficulty = 0
    config = RobotSimulationConfig(sim_config=settings)
    config.robot_config.radius = 0.35
    walker = SinglePedestrianDefinition("h1", start, goal=goal, trajectory=trajectory, **kwargs)
    world = replace(_minimal_map(), obstacles=list(walls), single_pedestrians=[walker])
    sim = init_simulators(config, world, random_start_pos=False)[0]
    sim.robots[0].state.pose = (robot, 0.0)
    assert sim.pysf_sim.peds.size() == 1
    return sim


def _walk(sim, seconds, speed=0.0):
    """Path of the walker and its smallest gap to the robot, whose speed is held."""
    robot, peds = sim.robots[0], sim.pysf_sim.peds
    path, gaps = [peds.pos()[0].copy()], []
    for _ in range(round(seconds / 0.1)):
        robot.state.velocity = (speed, 0.0)
        sim.step_once([(0.0, 0.0)])
        path.append(peds.pos()[0].copy())
        gaps.append(np.linalg.norm(path[-1] - robot.pos) - BODIES)
    return np.array(path), min(gaps)


def _beside(path, x):
    """Lateral place where a walker heading to -x comes level with x."""
    return path[np.argmax(path[:, 0] <= x), 1]


@pytest.mark.parametrize("narrow", [0.20, 0.35])
@pytest.mark.parametrize("mirrored", [False, True])
def test_walker_takes_the_side_where_the_body_fits(narrow, mirrored):
    """One side leaves 0.20 or 0.35 m, the other 0.90 or 0.75 m. The body needs 0.56 m."""
    robot_y, lean = LOW + narrow + 0.35, LOW + 0.45
    if mirrored:
        robot_y, lean = LOW + HIGH - robot_y, LOW + HIGH - lean
    sim = _scene((9.0, robot_y), (15.0, lean), goal=(2.0, lean), walls=_footway())
    path, gap = _walk(sim, 15.0)

    assert path[-1, 0] < 8.0, f"the walker stands at {path[-1].round(2)}"
    assert gap > 0.0
    assert bool(_beside(path, 9.0) < robot_y) is mirrored


def test_walker_wedged_between_wall_and_robot_steps_back_out():
    """The robot came to rest beside a walker who touches the wall, 0.03 m from both bodies."""
    robot = (9.0, LOW + 0.35 + 0.35)
    place = (robot[0] + 0.51, LOW + 0.28 + 1e-6)
    sim = _scene(robot, (15.0, 6.5), goal=(2.0, 6.5), walls=_footway())
    sim.pysf_sim.peds.state[0, :4] = (*place, 0.0, 0.0)
    path, gap = _walk(sim, 15.0)

    assert path[-1, 0] < 8.0, f"the walker stands at {path[-1].round(2)}"
    assert gap > 0.0


def test_walker_passes_a_robot_in_its_exact_line_on_the_right():
    """The tie is broken as people do beside a standing person: slightly more often right."""
    path, gap = _walk(_scene((9.0, 10.0), (15.0, 10.0), goal=(2.0, 10.0)), 15.0)

    assert path[-1, 0] < 8.0, f"the walker stands at {path[-1].round(2)}"
    assert _beside(path, 9.0) > 10.0  # right of a walker heading to -x
    assert gap == pytest.approx(0.36, abs=0.05)  # there is room for the registered distance


@pytest.mark.parametrize("room", [0.76, 0.62, 0.58])
def test_walker_passes_where_the_body_just_fits(room):
    """The body needs 0.56 m. What is left is shared between robot and wall."""
    robot_y = HIGH - room - 0.35
    sim = _scene((9.0, robot_y), (15.0, 6.9), goal=(2.0, 6.9), walls=_footway(LOW))
    path, gap = _walk(sim, 15.0)

    assert path[-1, 0] < 8.0, f"the walker stands at {path[-1].round(2)}"
    assert 0.0 < gap < room - 0.56 + 1e-3  # all of it when the walker grazes the wall


def test_walker_waits_when_the_body_fits_on_neither_side():
    """0.55 m remain on both sides of the robot, one centimetre less than the body."""
    middle = (LOW + HIGH) / 2
    sim = _scene((9.0, middle), (15.0, middle), goal=(2.0, middle), walls=_footway())
    path, gap = _walk(sim, 15.0)

    assert path[-1, 0] > 9.0
    assert gap == pytest.approx(0.36, abs=0.03)


@pytest.mark.parametrize("offset", [0.0, 0.35, 0.60])
def test_waypoint_occupied_by_a_resting_robot_counts_as_passed(offset):
    """The walker cannot stand on the waypoint, so it goes on to the next one."""
    sim = _scene((9.0 - offset, 10.0), (15.0, 10.0), trajectory=[(9.0, 10.0), (9.0, 3.0)])
    path, gap = _walk(sim, 15.0)

    assert path[-1, 1] < 5.0, f"the walker stands at {path[-1].round(2)}"
    assert gap > 0.0


def test_walker_waits_out_its_dwell_beside_an_occupied_waypoint():
    """A dwell at the waypoint still happens, at the closest place the walker can take."""
    sim = _scene(
        (9.0, 10.0),
        (13.0, 10.0),
        trajectory=[(9.0, 10.0), (9.0, 3.0)],
        wait_at=[PedestrianWaitRule(waypoint_index=0, wait_s=3.0)],
    )
    path, _ = _walk(sim, 15.0)
    still = np.linalg.norm(np.diff(path, axis=0), axis=1) < 1e-9

    assert 29 <= still.sum() <= 31
    assert path[-1, 1] < 5.0


@pytest.mark.parametrize("robot", [(9.0, 12.0), (9.7, 12.0), (9.0, 12.45), (9.0, 12.7)])
def test_walker_brakes_for_a_wait_beside_an_occupied_waypoint(robot):
    """A robot on the waypoint moves the stop, but neither the braking rate nor the wait."""
    wait = [PedestrianWaitRule(waypoint_index=0, wait_s=2.0)]
    sim = _scene(robot, (4.0, 12.0), trajectory=[(9.0, 12.0), (15.0, 12.0)], wait_at=wait)
    path, _ = _walk(sim, 12.0)
    speeds = np.linalg.norm(np.diff(path, axis=0), axis=1) / 0.1
    rest = np.flatnonzero(speeds < 1e-6)

    assert speeds[: rest[0]].max() > 1.2
    drop = (speeds[: rest[0]] - speeds[1 : rest[0] + 1]) / 0.1
    assert drop.max() <= STOPPED_ROBOT_MAX_DECELERATION_M_S2 + 1e-6
    # The walker stands within the arrival radius of the 0.36 m gap for the whole wait, in one
    # piece, and then goes on.
    gap = np.linalg.norm(path[rest[0]] - robot) - BODIES
    assert 0.36 - 1e-6 <= gap <= 0.36 + 0.2
    assert 20 <= len(rest) == rest[-1] - rest[0] + 1 <= 21
    assert path[-1, 0] > 9.5


def test_a_braking_point_is_not_a_stop_beside_a_robot():
    """A wait of 0 s slows a turn down. A robot on the point leaves the walk as it is without it."""
    way = [(9.0, 12.0), (15.0, 12.0)]
    point = [PedestrianWaitRule(waypoint_index=0, wait_s=0.0)]
    occupied = [
        _walk(_scene((9.0, 12.45), (4.0, 12.0), trajectory=way, wait_at=wait), 12.0)[0]
        for wait in (None, point)
    ]
    np.testing.assert_array_equal(*occupied)

    free, _ = _walk(_scene((9.0, 17.0), (4.0, 12.0), trajectory=way, wait_at=point), 12.0)
    speeds = np.linalg.norm(np.diff(free, axis=0), axis=1) / 0.1
    rest = np.flatnonzero(speeds < 1e-6)
    assert 1 <= len(rest) <= 2
    assert np.linalg.norm(free[rest[0]] - way[0]) < 0.03


def test_walker_does_not_brake_at_an_occupied_waypoint_without_a_wait():
    """A waypoint to pass through stays one when a robot rests beside the way."""
    sim = _scene((9.0, 12.7), (4.0, 12.0), trajectory=[(9.0, 12.0), (15.0, 12.0)])
    path, _ = _walk(sim, 8.0)
    speeds = np.linalg.norm(np.diff(path, axis=0), axis=1) / 0.1
    assert speeds[10:].min() > 1.0


def test_walker_pauses_after_a_crossing_beside_an_occupied_end():
    """The authored 2 s pause happens beside the robot, then the walker goes on.

    The pause begins at arrival, while the walker still slows down.
    """
    event = {"action": "release", "linger": {"waypoint_index": 1, "seconds": 2.0}}
    sim = _scene(
        (9.0, 10.0),
        (13.0, 10.0),
        trajectory=[(13.0, 10.0), (9.0, 10.0), (9.0, 3.0)],
        hold_until_robot_within_m=50.0,
        hold_ref_point=(9.0, 10.0),
        metadata={"approach_event": event},
    )
    path, _ = _walk(sim, 18.0)
    beside = path[: np.argmax(path[:, 1] < 9.5)]
    still = np.linalg.norm(np.diff(beside, axis=0), axis=1) < 0.01

    assert 10 <= still.sum() <= 20, still.sum()
    assert path[-1, 1] < 5.0, f"the walker stands at {path[-1].round(2)}"


def test_walker_who_turned_back_walks_out_past_a_robot_on_its_start():
    """A robot that rests on the start must not end the way out."""
    event = {
        "action": "turn_back",
        "headway_s": 0.0,
        "contact_distance_m": 2.0,
        "planned_speed_m_s": 1.0,
        "exit": [(13.0, 3.0)],
    }
    sim = _scene(
        (8.0, 10.0),
        (13.0, 10.0),
        trajectory=[(2.0, 10.0)],
        metadata={"approach_event": event},
    )
    path, _ = _walk(sim, 4.0)
    assert path[:, 0].min() < 11.0
    sim.robots[0].state.pose = ((13.0, 10.0), 0.0)
    path, _ = _walk(sim, 15.0)

    assert path[-1, 1] < 5.0, f"the walker stands at {path[-1].round(2)}"


def test_occupied_waypoint_at_a_corner_is_not_skipped():
    """The next waypoint lies behind a wall. Skipping would send the walker into it."""
    corner = [_wall(1.0, 8.0, 5.0, 9.0)]
    sim = _scene((8.4, 10.0), (15.0, 10.0), trajectory=[(8.4, 10.0), (3.0, 3.0)], walls=corner)
    _walk(sim, 8.0)

    np.testing.assert_allclose(sim.pysf_sim.peds.goal()[0], (8.4, 10.0))


@pytest.mark.parametrize("waypoint_x", [8.0, 7.0])
@pytest.mark.parametrize(
    "robot", [(8.2, 6.0), (8.2, 6.05), (8.4, 6.05), (8.4, 6.1), (8.4, 6.15), (8.6, 6.15)]
)
def test_walker_leaves_a_narrow_opening_with_a_robot_before_it(robot, waypoint_x):
    """The opening is 1.50 m wide. Between its corner and the robot 0.63 to 0.78 m stay free."""
    low, high = 5.25, 6.75
    walls = [_wall(9.0, 13.0, 1.0, low), _wall(9.0, 13.0, high, 11.0)]
    way = [(waypoint_x, 6.0), (6.0, 2.1)]
    path, gap = _walk(_scene(robot, (12.0, 6.0), trajectory=way, walls=walls), 20.0)

    assert np.linalg.norm(path[-1] - way[-1]) < 0.5, f"the walker stands at {path[-1].round(2)}"
    assert gap > 0.0
    inside = path[path[:, 0] >= 9.0]
    assert inside[:, 1].min() >= low + 0.28 - 1e-6
    beyond = np.maximum((9.0 - path[:, 0], path[:, 1] - low), 0.0)
    assert np.hypot(*beyond).min() >= 0.28 - 1e-6


def test_walker_goes_on_to_a_goal_behind_the_wall_it_touches():
    """The walker slides along the wall, so the robot blocks that way and not the straight one."""
    walls = [_wall(9.0, 13.0, 1.0, 5.65), _wall(9.0, 13.0, 6.59, 11.0)]
    goal = (5.13, 9.84)
    path, gap = _walk(_scene((8.07, 6.23), (9.51, 6.01), goal=goal, walls=walls), 20.0)

    assert np.linalg.norm(path[-1] - goal) < 0.5, f"the walker stands at {path[-1].round(2)}"
    assert gap > 0.0


def test_walker_reaches_a_waiting_point_just_outside_the_reach_of_a_resting_robot():
    """The point lies 0.27 m from the robot's surface. The walker must not circle the robot."""
    way = [(9.0, 10.0), (12.2, 13.8)]
    wait = [PedestrianWaitRule(waypoint_index=0, wait_s=2.0)]
    path, gap = _walk(_scene((8.1, 10.0), (4.0, 10.0), trajectory=way, wait_at=wait), 20.0)

    assert np.linalg.norm(path[-1] - way[-1]) < 0.5, f"the walker is at {path[-1].round(2)}"
    assert gap > 0.0


MOUTH = [_wall(9.0, 13.0, 1.0, 4.95), _wall(9.0, 13.0, 7.05, 11.0)]


@pytest.mark.parametrize(
    ("robot", "start", "way"),
    [
        ((8.77, 5.87), (9.53, 6.38), [(8.0, 6.0), (6.0, 2.1)]),
        ((8.77, 6.13), (11.0, 6.3), [(8.0, 6.0), (6.0, 2.1)]),
        ((8.77, 6.13), (9.6, 5.24), [(8.5, 5.1), (6.0, 2.1)]),
        ((8.79, 5.97), (10.57, 6.2), [(8.0, 5.84), (5.41, 9.69)]),
    ],
    ids=["beside the robot", "from afar", "along the wall", "waypoint just off the robot"],
)
def test_walker_leaves_a_corridor_past_a_robot_at_its_mouth(robot, start, way):
    """The corridor is 2.10 m wide. A walker who slides along its wall has a clear path."""
    path, gap = _walk(_scene(robot, start, trajectory=way, walls=MOUTH), 20.0)

    assert np.linalg.norm(path[-1] - way[-1]) < 0.3, f"the walker stands at {path[-1].round(2)}"
    assert gap > 0.0


def test_walker_pressed_to_the_wall_beside_the_robot_walks_on():
    """Only the last target is left. It lies around the corner of the wall."""
    sim = _scene((8.77, 6.13), (9.6, 5.24), goal=(6.0, 2.1), walls=MOUTH)
    path, gap = _walk(sim, 20.0)

    assert np.linalg.norm(path[-1] - (6.0, 2.1)) < 0.3, f"the walker stands at {path[-1].round(2)}"
    assert gap > 0.0


def test_walker_with_an_occupied_final_target_stays_there():
    sim = _scene((9.0, 10.0), (15.0, 10.0), trajectory=[(12.0, 10.0), (9.0, 10.0)])
    path, gap = _walk(sim, 15.0)

    assert np.linalg.norm(path[-1] - path[-20]) < 0.01
    assert gap == pytest.approx(0.36, abs=0.05)


def test_side_does_not_carry_over_to_the_next_episode():
    """The second robot stands a little to the other side of the same walk."""

    def side(sim, robot_y):
        sim.robots[0].state.pose = ((9.0, robot_y), 0.0)
        path, _ = _walk(sim, 1.0)  # ends while the walker is on its way around
        return np.sign(path[-1, 1] - path[0, 1])

    sim = _scene((9.0, 9.9), (12.0, 10.0), goal=(2.0, 10.0))
    assert side(sim, 9.9) == 1
    sim.reset_state()
    assert side(sim, 10.1) == -1


@pytest.mark.parametrize(
    ("robot", "speed"),
    [((9.0, 11.2), 0.0), ((9.0, 10.0), 0.06), ((17.0, 10.0), 0.0)],
    ids=["beside the way", "moving slowly", "behind the walker"],
)
def test_rule_leaves_other_encounters_alone(monkeypatch, robot, speed):
    """A free way, a robot that is not at rest and one behind the walker change nothing."""

    def run(rule):
        sim = _scene(robot, (15.0, 10.0), goal=(2.0, 10.0))
        if not rule:
            sim.pysf_sim.peds.resting_robot_passing = None
        return _walk(sim, 8.0, speed)[0]

    np.testing.assert_array_equal(run(True), run(False))
