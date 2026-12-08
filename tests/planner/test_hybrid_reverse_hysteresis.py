"""Hybrid v4 reverse hysteresis: a minimum dwell per travel direction (issue #10675)."""

from __future__ import annotations

import itertools
from types import SimpleNamespace

import numpy as np
import pytest

from robot_sf.planner.hybrid_rule_local_planner import (
    HYBRID_RULE_V4_CLEARANCE_BRAKING_VARIANT,
    HybridRuleCandidate,
    HybridRuleLocalPlannerAdapter,
    build_hybrid_rule_local_planner_config,
)
from robot_sf.robot.differential_drive import DifferentialDriveSettings


def _env(drive):
    return SimpleNamespace(
        env_config=SimpleNamespace(robot_config=drive),
        simulator=SimpleNamespace(robots=[SimpleNamespace(config=drive)]),
    )


def _planner(drive, *, experimental_reverse=True, **config):
    params = {
        "planner_variant": HYBRID_RULE_V4_CLEARANCE_BRAKING_VARIANT,
        "max_linear_speed": 2.0,
        **config,
    }
    if experimental_reverse:
        params["v4_reverse_candidates_enabled"] = True
    planner = HybridRuleLocalPlannerAdapter(build_hybrid_rule_local_planner_config(params))
    planner.bind_env(_env(drive))
    planner._v4_last_dt = 0.1
    return planner


def _items(*linears):
    return [{"candidate": HybridRuleCandidate(v, 0.0, "test"), "score": 0.0} for v in linears]


REVERSING = DifferentialDriveSettings(
    max_linear_speed=1.67,
    max_linear_accel=1.0,
    max_linear_decel=1.0,
    limited_reverse=True,
    max_reverse_speed=1.67,
)


@pytest.mark.parametrize(
    ("drive", "experimental_reverse", "expect_reverse"),
    [
        (REVERSING, False, False),
        (REVERSING, True, True),
        (DifferentialDriveSettings(), True, False),
    ],
    ids=["main-profile", "experiment", "plant-without-reverse"],
)
def test_v4_admits_reverse_candidates_only_for_the_experiment_on_a_reversing_plant(
    drive, experimental_reverse, expect_reverse
):
    planner = _planner(
        drive, experimental_reverse=experimental_reverse, static_clearance_escape_enabled=True
    )
    state = {
        "current_speed": 0.0,
        "robot_pos": np.zeros(2),
        "heading": 0.0,
        "goal": np.array([4.0, 0.0]),
        "observation": {},
    }

    candidates = planner._generate_candidates(state, speed_cap=1.67)

    assert any(candidate.linear > 0.0 for candidate in candidates)
    assert any(candidate.linear < 0.0 for candidate in candidates) is expect_reverse
    assert (planner._v4_reverse_dwell_s() > 0.0) is expect_reverse


def test_dwell_is_derived_from_the_plant():
    # Stop from the reverse cap and restart to it: 1.67/1.0 + 1.67/1.0 seconds.
    assert _planner(REVERSING)._v4_reverse_dwell_s() == pytest.approx(3.34)
    asymmetric = DifferentialDriveSettings(
        max_linear_speed=1.2,
        max_linear_accel=0.5,
        max_linear_decel=0.8,
        limited_reverse=True,
        max_reverse_speed=1.2,
    )
    assert _planner(asymmetric)._v4_reverse_dwell_s() == pytest.approx(1.2 / 0.8 + 1.2 / 0.5)


def test_dwell_is_inactive_on_a_forward_only_plant_and_when_disabled():
    assert _planner(DifferentialDriveSettings())._v4_reverse_dwell_s() == 0.0
    assert _planner(REVERSING, reverse_direction_dwell_s=0.0)._v4_reverse_dwell_s() == 0.0


def test_reverse_is_held_until_the_dwell_expires_then_released():
    planner = _planner(REVERSING)
    planner._v4_update_travel_sign(-0.4)  # reversal starts
    for _ in range(32):  # 3.2 s < 3.34 s
        kept = planner._v4_apply_direction_dwell(_items(0.5, 0.0, -0.3))
        assert [item["candidate"].linear for item in kept] == [0.0, -0.3]
        planner._v4_update_travel_sign(-0.3)
    planner._v4_update_travel_sign(0.0)
    planner._v4_update_travel_sign(0.0)  # 3.4 s since the reversal began
    kept = planner._v4_apply_direction_dwell(_items(0.5, 0.0, -0.3))
    assert [item["candidate"].linear for item in kept] == [0.5, 0.0, -0.3]


def test_forward_commitment_blocks_an_immediate_new_reversal():
    planner = _planner(REVERSING)
    planner._v4_update_travel_sign(0.5)
    kept = planner._v4_apply_direction_dwell(_items(0.5, -0.3))
    assert [item["candidate"].linear for item in kept] == [0.5]


def test_rocking_sequence_collapses_to_one_reversal():
    """The traced smoke episode switched sign every 0.5-1 s; the dwell forbids that."""
    planner = _planner(REVERSING)
    wanted = ([-0.4] * 6 + [0.4] * 6) * 5  # what the scorer would pick each step
    executed = []
    for linear in wanted:
        kept = planner._v4_apply_direction_dwell(_items(linear, 0.0))
        chosen = float(kept[0]["candidate"].linear)
        executed.append(chosen)
        planner._v4_update_travel_sign(chosen)
    signs = [1 if v > 0 else -1 for v in executed if v != 0.0]
    changes = sum(1 for a, b in itertools.pairwise(signs) if a != b)
    raw_changes = 9
    assert changes < raw_changes
    assert changes <= 2


def test_safety_never_loses_its_only_option():
    planner = _planner(REVERSING)
    planner._v4_update_travel_sign(0.5)
    only_reverse = _items(-0.3)
    assert planner._v4_apply_direction_dwell(only_reverse) == only_reverse
