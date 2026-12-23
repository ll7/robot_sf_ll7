"""The one rule for "the robot stands", used while driving and when trips are counted."""

from __future__ import annotations

import pytest

from robot_sf.nav.standing import places_needed, stands


def test_standing_needs_the_places_of_the_last_4_9_seconds() -> None:
    """Fifty places in steps of 0.1 s span 4.9 s; halving the step keeps the time."""
    assert places_needed(0.1) == 50
    assert places_needed(0.05) == 99
    assert stands([(1.0, 2.0)] * 50, dt=0.1)
    assert not stands([(1.0, 2.0)] * 49, dt=0.1)
    assert not stands([(1.0, 2.0)] * 98, dt=0.05)


@pytest.mark.parametrize(
    ("step_m", "expected"),
    [(0.0010, True), (0.0011, False), (0.004, False)],
)
def test_a_robot_that_creeps_further_than_5_cm_does_not_stand(step_m, expected) -> None:
    """The distance to the last place counts, not the speed in a single step."""
    assert stands([(step_m * i, 0.0) for i in range(60)], dt=0.1) is expected


def test_only_the_last_places_count_and_a_short_twitch_does_not_matter() -> None:
    """Driving before, or a jerk of 3 cm that ends where it began, leaves the robot standing."""
    drove = [(5.0 - 0.1 * i, 0.0) for i in range(20)]
    still = [(3.0, 0.0)] * 50
    assert stands([*drove, *still], dt=0.1)
    still[25] = (3.03, 0.0)
    assert stands([*drove, *still], dt=0.1)
    still[25] = (3.06, 0.0)
    assert not stands([*drove, *still], dt=0.1)
