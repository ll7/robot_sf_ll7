"""Known costs for a stationary robot with a point two radians to its left."""

from types import SimpleNamespace

import numpy as np
import pytest

from robot_sf.planner.predictive_cem import PredictiveCEMAdapter, build_predictive_cem_config
from tests.planner.test_predictive_cem_planner import _obs, _StubPredictor


def _planner(mode, anchor=(0.0, 0.0)):
    # With zero spread only an explicitly added candidate can beat the mean.
    cfg = build_predictive_cem_config(
        {
            "late_route_turn": mode,
            "horizon_steps": 20,
            "rollout_dt": 0.1,
            "max_angular_speed": 1.0,
            "sample_count": 8,
            "iterations": 2,
            "init_linear_std": 0,
            "init_angular_std": 0,
            "min_linear_std": 0,
            "min_angular_std": 0,
            "progress_escape_enabled": False,
        }
    )
    planner = PredictiveCEMAdapter(cfg, allow_fallback=True)
    planner._predictor = _StubPredictor(np.zeros((0, 20, 2)), anchor=anchor)
    planner._route_rule = SimpleNamespace(late_command_step=None, standing=True)
    return planner


def _point(angle=2.0):
    return _obs(speed=0, goal=(np.cos(angle), np.sin(angle)))


@pytest.mark.parametrize("mode", ["offer", "no_penalty", "both", "priority"])
def test_first_decision_after_late_route(mode):
    planner = _planner(mode)
    assert planner.plan(_point()) == (0, 0)
    planner._route_rule.late_command_step = 51
    command = planner.plan(_point())
    assert command == ((0, 1) if mode in ("priority", "both") else (0, 0))
    log = planner.diagnostics()["late_route_turn"]
    assert log["acted_steps"] == [51]
    first = log["first"]
    assert first["step"] == 51 and first["command"] == list(command)
    assert first["anchor_weight"] == (0 if mode in ("both", "no_penalty") else 0.08)
    assert first["finalists"]["stop"]["cost"] == pytest.approx(-9.2 - 0.8 * np.cos(2))
    for batch in first["rounds"]:
        if mode in ("offer", "both"):
            assert len(batch["commands"]) == len(batch["costs"]) == 9
            assert batch["commands"][-1] == [0, 1]
            assert batch["costs"][-1] == pytest.approx(-10 + 0.2 + 20 * first["anchor_weight"])
        else:
            assert len(batch["commands"]) == 8
    if mode == "priority":
        assert first["ordinary"] == [0, 0]
        assert first["finalists"]["priority"]["cost"] == pytest.approx(-8.2)


def test_dropping_penalty_changes_only_the_cost_of_leaving_the_anchor():
    costs = []
    for mode in ("offer", "no_penalty"):
        planner = _planner(mode, anchor=(0, 0.5))
        planner._route_rule.late_command_step = 51
        planner.plan(_point())
        costs.append(planner.diagnostics()["late_route_turn"]["first"]["finalists"])
    assert costs[0]["stop"]["cost"] - costs[1]["stop"]["cost"] == pytest.approx(0.8)
    assert costs[0]["anchor"] == costs[1]["anchor"]


def test_priority_needs_standing_a_rear_point_and_clearance():
    planner = _planner("priority")
    rule = planner._route_rule
    rule.late_command_step = 51
    rule.standing = False
    assert planner.plan(_point()) == (0, 0)
    rule.standing = True
    assert planner.plan(_point(1)) == (0, 0)
    assert planner.plan(_point()) == (0, 1)
    assert planner.plan(_point(1)) == (0, 0)  # target changed
    planner._predictor = _StubPredictor(np.zeros((1, 20, 2)), anchor=(0, 0))
    obs = _point()
    obs["pedestrians"]["count"] = np.ones(1)
    assert planner.plan(obs) == (0, 0)
    assert len(planner.diagnostics()["late_route_turn"]["acted_steps"]) == 1


def test_unknown_mode_is_refused():
    with pytest.raises(ValueError, match="late_route_turn"):
        build_predictive_cem_config({"late_route_turn": "yes"})


@pytest.mark.parametrize("late", [None, False, True])
def test_turn_profile_requires_a_late_route_at_binding(late):
    from robot_sf.nav.route_again import RouteAgain
    from robot_sf.robot.differential_drive import DifferentialDriveSettings
    from tests.nav.test_route_again import _door

    rules = []
    if late is not None:
        rules.append(
            RouteAgain(
                _door()[0], radius=0.35, margin=0.35, after_standing=late, start=(25.0, 20.0)
            )
        )
    env = SimpleNamespace(
        simulator=SimpleNamespace(
            robots=[SimpleNamespace(config=DifferentialDriveSettings())], routes_again=rules
        ),
        _get_static_grid_obstacles=lambda: ([], []),
    )
    planner = _planner("offer")
    if late:
        planner.bind_env(env)
        assert planner.diagnostics()["late_route_turn"]["acted_steps"] == []
    else:
        with pytest.raises(ValueError, match="late_route_turn requires"):
            planner.bind_env(env)
