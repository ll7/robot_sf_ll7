"""Walking speed behind another person: the optional spacing law of the goal force."""

import numpy as np
import pytest
from pysocialforce.config import (
    FOUNDATION_PED_INTERACTION_AMPLITUDE_M_S2,
    FOUNDATION_WALL_DEFAULT,
    DesiredForceConfig,
    FollowingSpeedConfig,
    SimulatorConfig,
)
from pysocialforce.force_trace import stable_config_hash
from pysocialforce.forces import DesiredForce, social_force
from pysocialforce.scene import PedState
from pysocialforce.simulator import Simulator

FREE_SPEED = 1.3
RADIUS = 0.28
#: Seyfried et al. (2005), Table 1, manual procedure: people per metre, number of people,
#: mean walking speed and its standard deviation in m/s.
SINGLE_FILE = (
    (0.77, 15, 0.90, 0.05),
    (1.07, 20, 0.56, 0.05),
    (1.39, 25, 0.35, 0.04),
    (1.71, 30, 0.23, 0.03),
    (1.76, 34, 0.17, 0.03),
)


def _config(following: FollowingSpeedConfig | None) -> SimulatorConfig:
    config = SimulatorConfig()
    config.scene_config.agent_radius = RADIUS
    config.scene_config.enable_group = False
    config.social_force_config.kernel_version = "wrapped_v2"
    config.social_force_config.factor = FOUNDATION_PED_INTERACTION_AMPLITUDE_M_S2
    config.obstacle_force_config.law_version = FOUNDATION_WALL_DEFAULT
    config.pedestrian_contact_rule = "projection_v2"
    config.desired_force_config.following = following
    return config


def _simulator(positions, goals, following) -> Simulator:
    positions = np.asarray(positions, dtype=float)
    state = np.column_stack((positions, np.zeros_like(positions), np.asarray(goals, dtype=float)))
    sim = Simulator(state, config=_config(following))
    people = len(positions)
    sim.peds.assign_speed_model(np.full(people, FREE_SPEED), np.full(people, 1.3 * FREE_SPEED))
    return sim


def _goal_speeds(positions, following=None) -> np.ndarray:
    """Return the speed each resting person aims at while walking in +x."""
    following = FollowingSpeedConfig() if following is None else following
    positions = np.asarray(positions, dtype=float)
    sim = _simulator(positions, positions + [50.0, 0.0], following)
    relaxation = sim.config.desired_force_config.relaxation_time
    return DesiredForce(sim.config.desired_force_config, sim.peds)()[:, 0] * relaxation


def test_law_is_off_by_default_and_keeps_the_configuration_identity():
    """Existing configurations keep their goal force and their hash."""
    default = DesiredForceConfig()
    assert default.following is None
    assert stable_config_hash(default) == stable_config_hash(
        {"factor": 1.0, "relaxation_time": 0.5, "goal_threshold": 0.2}
    )
    assert stable_config_hash(DesiredForceConfig(following=FollowingSpeedConfig())) != (
        stable_config_hash(default)
    )


def test_pair_force_alone_cannot_slow_an_evenly_spaced_line():
    """The pushes from the front and from behind cancel, whatever the spacing."""
    x = np.column_stack((np.arange(41) * 0.6, np.zeros(41)))
    force = social_force(x, np.full((41, 2), [1.3, 0.0]), 3.0, 2, 3, 2.0, 0.35, True)
    assert abs(force[20, 0]) < 1e-12


@pytest.mark.parametrize("spacing", [0.6, 0.9, 1.3])
def test_follower_aims_at_the_speed_measured_for_the_spacing(spacing):
    """The law inverts the published fit: spacing = 0.36 m + 1.06 s x speed."""
    follower, leader = _goal_speeds([(0.0, 0.0), (spacing, 0.0)])
    assert follower == pytest.approx((spacing - 0.36) / 1.06)
    assert leader == pytest.approx(FREE_SPEED)


def test_only_people_ahead_and_in_the_way_count():
    """People behind, beside, or far ahead leave the desired speed unchanged."""
    assert _goal_speeds([(0.0, 0.0), (-0.6, 0.0)])[0] == pytest.approx(FREE_SPEED)
    assert _goal_speeds([(0.0, 0.0), (0.6, 0.37)])[0] == pytest.approx(FREE_SPEED)
    assert _goal_speeds([(0.0, 0.0), (0.6, 0.35)])[0] < 0.5
    assert _goal_speeds([(0.0, 0.0), (1.75, 0.0)])[0] == pytest.approx(FREE_SPEED)


def test_nearest_person_ahead_sets_the_speed_and_it_never_turns_negative():
    """The closest of several people ahead decides; below the standstill spacing the aim is zero."""
    assert _goal_speeds([(0.0, 0.0), (1.4, 0.0), (0.8, 0.1)])[0] == pytest.approx(
        (np.hypot(0.8, 0.1) - 0.36) / 1.06
    )
    peds = PedState(
        np.array([[0.0, 0.0, 0.0, 0.0, 50.0, 0.0], [0.3, 0.0, 0.0, 0.0, 50.0, 0.0]]),
        [],
        SimulatorConfig().scene_config,
    )
    peds.assign_desired_speeds(np.array([1.3, 1.3]))
    force = DesiredForce(DesiredForceConfig(following=FollowingSpeedConfig()), peds)()
    assert force[0, 0] == 0.0


def test_person_at_the_goal_still_brakes():
    """The law leaves the braking term at the goal alone."""
    peds = PedState(
        np.array([[0.0, 0.0, 0.8, 0.0, 0.1, 0.0], [0.7, 0.0, 0.0, 0.0, 50.0, 0.0]]),
        [],
        SimulatorConfig().scene_config,
    )
    force = DesiredForce(DesiredForceConfig(following=FollowingSpeedConfig()), peds)()
    assert force[0, 0] == pytest.approx(-1.6)


def test_lone_walker_moves_exactly_as_before():
    """Without anybody ahead the trajectory is equal bit for bit."""
    states = []
    for following in (None, FollowingSpeedConfig()):
        sim = _simulator([(0.0, 0.0)], [(30.0, 7.0)], following)
        trace = []
        for _ in range(200):
            sim.step()
            trace.append(sim.peds.state.copy())
        states.append(np.array(trace))
    assert np.array_equal(states[0], states[1])


@pytest.mark.parametrize("field", ["standstill_spacing_m", "time_gap_s", "lateral_reach_m"])
@pytest.mark.parametrize("value", [0.0, -1.0, float("nan"), float("inf")])
def test_invalid_parameters_are_refused(field, value):
    """Every length and time must be positive and finite."""
    with pytest.raises(ValueError, match=field):
        FollowingSpeedConfig(**{field: value})


def _closed_line_speed(density: float, people: int, following) -> float:
    """Walk a closed line without overtaking and return the mean speed of seconds 20 to 60."""
    length = people / density
    x = np.arange(people) * length / people
    x += np.random.default_rng(1001).uniform(-0.2, 0.2, people) * (length / people - 2 * RADIUS)
    v = np.zeros(people)
    ahead = np.array([3.0, 0.0])
    start = np.column_stack((np.concatenate((x - length, x, x + length)), np.zeros(3 * people)))
    sim = _simulator(start, start + ahead, following)
    goal_force, pair_force = sim.forces[:2]
    middle = slice(people, 2 * people)
    speeds = []
    for step in range(600):
        sim.peds.state[:, 0] = np.concatenate((x - length, x, x + length))
        sim.peds.state[:, 2] = np.tile(v, 3)
        sim.peds.state[:, 4:6] = sim.peds.pos() + ahead
        # The middle copy sees complete neighbourhoods; the outer copies repeat its forces.
        total = goal_force() + pair_force()
        total[:, 1] = 0.0  # The experiment's 0.8 m passage kept people in line.
        sim.peds.step(np.tile(total[middle], (3, 1)))
        x = sim.peds.pos()[middle, 0].copy()
        v = sim.peds.vel()[middle, 0].copy()
        if step >= 200:
            speeds.append(v.mean())
    return float(np.mean(speeds))


@pytest.mark.parametrize(("density", "people", "speed", "deviation"), SINGLE_FILE)
def test_single_file_speed_matches_the_experiment(density, people, speed, deviation):
    """The law reproduces the measured slowing; without it nobody slows down."""
    assert _closed_line_speed(density, people, None) == pytest.approx(FREE_SPEED, abs=0.01)
    walked = _closed_line_speed(density, people, FollowingSpeedConfig())
    assert abs(walked - speed) <= deviation
