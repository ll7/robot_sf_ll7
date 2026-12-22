"""The memory from which both hybrid planners read a standstill."""

from __future__ import annotations

from unittest.mock import patch

import numpy as np
import pytest

from tests.planner import test_release_planner_inputs as inputs
from tests.planner.test_starts_beside_a_wall import HYBRIDS, _start, _tick

base = inputs.base


def _verdicts(fn):
    """Record the stall verdict behind every candidate score."""
    adapter, seen = fn._planner_adapter, []
    original = adapter._static_recenter_term

    def term(**kwargs):
        seen.append(bool(kwargs["stalled_progress"]))
        return original(**kwargs)

    return patch.object(adapter, "_static_recenter_term", term), seen


@pytest.mark.parametrize("key", HYBRIDS)
def test_new_target_and_empty_memory_are_no_standstill(base, key):
    """An empty room with a corner in the route: the robot never stands, so nothing stalls."""
    fn, passage, robot, obs = _start(key, base, 7.0, width=16.0)
    start = np.array(robot.pos)
    obs["goal_current"], obs["goal_next"] = start + [3.0, 0.0], start + [3.0, 5.0]
    recording, seen = _verdicts(fn)
    recovery = 0
    with recording:
        for _ in range(60):
            _tick(fn, base, passage, robot, obs)
            recovery += bool(fn._planner_adapter._last_decision["corridor_subgoal"]["active"])

    assert robot.pos[1] - start[1] > 1.0  # the corner lies behind
    assert not any(seen)
    assert recovery == 0


@pytest.mark.parametrize("key", HYBRIDS)
def test_real_standstill_is_still_recognised(base, key):
    """A robot held in place stalls once the 3 s of the setting have passed."""
    fn, passage, robot, obs = _start(key, base, 7.0, width=16.0)
    recording, seen = _verdicts(fn)
    stalled = []
    with recording:
        for _ in range(35):
            seen.clear()
            _tick(fn, base, passage, robot, obs, held=True)
            stalled.append(all(seen) and bool(seen))

    assert not any(stalled[:30])
    assert all(stalled[31:])
