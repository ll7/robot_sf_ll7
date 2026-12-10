"""Start-delay and wait timers last exactly duration/dt steps (no float-subtraction drift)."""

import numpy as np
import pytest

from robot_sf.nav.map_config import PedestrianWaitRule, SinglePedestrianDefinition
from robot_sf.ped_npc.ped_behavior import TIMER_STEP_TOLERANCE, SinglePedestrianBehavior
from robot_sf.ped_npc.ped_grouping import PedestrianGroupings, PedestrianStates

DT = 0.1
DURATIONS_S = (1.0, 2.0, 3.2, 5.0, 9.0, 12.0)


def _behavior(ped: SinglePedestrianDefinition, start: tuple[float, float]):
    ped_states = np.zeros((1, 7))
    ped_states[0, 0:2] = start
    ped_states[0, 4:6] = (1.0, 0.0)
    states = PedestrianStates(lambda: ped_states)
    behavior = SinglePedestrianBehavior(
        states,
        PedestrianGroupings(states),
        [ped],
        single_offset=0,
        time_step_s=DT,
        goal_proximity_threshold=0.1,
    )
    return behavior, ped_states


def _steps_until_goal(behavior, ped_states, goal: tuple[float, float], limit: int = 1000) -> int:
    for step in range(1, limit + 1):
        behavior.step()
        if np.allclose(ped_states[0, 4:6], goal):
            return step
    raise AssertionError("goal never released")


@pytest.mark.parametrize("duration_s", DURATIONS_S)
def test_start_delay_releases_after_whole_steps(duration_s: float) -> None:
    """A start delay of d seconds releases the trajectory on step round(d/dt)."""
    ped = SinglePedestrianDefinition(
        id="ped1",
        start=(0.0, 0.0),
        trajectory=[(1.0, 0.0), (2.0, 0.0)],
        start_delay_s=duration_s,
    )
    behavior, ped_states = _behavior(ped, (0.0, 0.0))
    assert _steps_until_goal(behavior, ped_states, (1.0, 0.0)) == round(duration_s / DT)


@pytest.mark.parametrize("duration_s", DURATIONS_S)
def test_waypoint_wait_lasts_whole_steps(duration_s: float) -> None:
    """A waypoint wait of d seconds advances round(d/dt) steps after the wait engages."""
    ped = SinglePedestrianDefinition(
        id="ped1",
        start=(0.0, 0.0),
        trajectory=[(1.0, 0.0), (2.0, 0.0)],
        wait_at=[PedestrianWaitRule(waypoint_index=0, wait_s=duration_s)],
    )
    behavior, ped_states = _behavior(ped, (1.0, 0.0))
    # Step 1 engages the wait at waypoint 0; the countdown runs on the following steps.
    assert _steps_until_goal(behavior, ped_states, (2.0, 0.0)) == 1 + round(duration_s / DT)


@pytest.mark.parametrize("duration_s", (0.05, 0.15, 0.25))
def test_fractional_timers_still_round_up(duration_s: float) -> None:
    """Durations between step boundaries keep the existing ceil(d/dt) behaviour."""
    ped = SinglePedestrianDefinition(
        id="ped1",
        start=(0.0, 0.0),
        trajectory=[(1.0, 0.0), (2.0, 0.0)],
        start_delay_s=duration_s,
    )
    behavior, ped_states = _behavior(ped, (0.0, 0.0))
    assert _steps_until_goal(behavior, ped_states, (1.0, 0.0)) == int(np.ceil(duration_s / DT))


@pytest.mark.parametrize(
    ("duration_s", "steps"),
    [(0.1000000005, 2), (1.0, 10), (0.15, 2), (0.25, 3), (0.1, 1), (3.2, 32)],
)
def test_timer_steps_are_ceil_of_duration_over_dt_minus_tolerance(
    duration_s: float, steps: int
) -> None:
    """Whole multiples of dt count whole steps; a fraction past a boundary adds a step (B2)."""
    assert steps == int(np.ceil(duration_s / DT - TIMER_STEP_TOLERANCE))
    start = SinglePedestrianDefinition(
        id="ped1",
        start=(0.0, 0.0),
        trajectory=[(1.0, 0.0), (2.0, 0.0)],
        start_delay_s=duration_s,
    )
    behavior, ped_states = _behavior(start, (0.0, 0.0))
    assert _steps_until_goal(behavior, ped_states, (1.0, 0.0)) == steps

    wait = SinglePedestrianDefinition(
        id="ped1",
        start=(0.0, 0.0),
        trajectory=[(1.0, 0.0), (2.0, 0.0)],
        wait_at=[PedestrianWaitRule(waypoint_index=0, wait_s=duration_s)],
    )
    behavior, ped_states = _behavior(wait, (1.0, 0.0))
    assert _steps_until_goal(behavior, ped_states, (2.0, 0.0)) == 1 + steps
