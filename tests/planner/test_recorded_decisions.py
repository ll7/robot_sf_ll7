"""What the forecasting planners record about a decision, and that recording changes nothing."""

from __future__ import annotations

import numpy as np
import pytest

from robot_sf.benchmark.map_runner.map_runner_episode import _simulation_trace_decision_fields
from robot_sf.planner.clearance_geometry import smallest_surface_gap
from robot_sf.planner.predictive_cem import PredictiveCEMAdapter, build_predictive_cem_config
from robot_sf.planner.socnav import PredictionPlannerAdapter, SocNavPlannerConfig
from tests.planner.test_predictive_cem_planner import _obs, _StubPredictor

NEW = ("forecast_gap_m", "moves_tried", "moves_rejected_pedestrian", "moves_rejected_wall_only")
STEPS, DT, R, P = 6, 0.2, 0.35, 0.28


def _cem(future, **changes):
    settings = {"sample_count": 32, "iterations": 3, "horizon_steps": STEPS, "rollout_dt": DT}
    settings |= {"clearance_model": "surface_v2", "hard_ped_clearance": 0.05}
    settings |= {"first_step_ped_clearance": 0.05, "hard_obstacle_clearance": 0.05}
    settings |= {"first_step_obstacle_clearance": 0.05, "progress_escape_enabled": False}
    settings |= {"predictive_robot_radius": R, "predictive_pedestrian_radius": P}
    adapter = PredictiveCEMAdapter(build_predictive_cem_config(settings | changes))
    adapter._predictor = _StubPredictor(future)
    return adapter


def _standing(*places):
    return np.repeat(np.asarray(places, dtype=float)[:, None, :], STEPS, axis=1)


def _path(command, steps, *, turn_first):
    """Hold a command, one step after the other, as the planner without a bound drive does."""
    x = y = heading = 0.0
    places = []
    for _ in range(steps):
        heading += command[1] * DT if turn_first else 0.0
        x, y = x + command[0] * np.cos(heading) * DT, y + command[0] * np.sin(heading) * DT
        heading += 0.0 if turn_first else command[1] * DT
        places.append((x, y))
    return np.array(places)


def test_smallest_gap_is_between_surfaces_at_the_same_step():
    path = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]])
    # The first person is where the robot was before; the second overlaps it at the last step.
    people = np.array([[[3.0, 0.0], [0.0, 0.0], [0.0, 0.0]], [[2.0, 4.0], [2.0, 2.0], [2.0, 0.5]]])
    size = {"robot_radius": R, "pedestrian_radius": P}
    assert smallest_surface_gap(people[:1], path, **size) == pytest.approx(1.0 - R - P)
    assert smallest_surface_gap(people, path, **size) == pytest.approx(0.5 - R - P)
    assert smallest_surface_gap(people, path[:2], **size) == pytest.approx(1.0 - R - P)
    assert smallest_surface_gap(people[:0], path, **size) is None
    assert smallest_surface_gap(people, path, robot_radius=None, pedestrian_radius=P) is None


def test_prediction_planner_records_the_gap_of_its_command():
    config = SocNavPlannerConfig(
        predictive_pedestrian_predictor="constant_velocity",
        predictive_clearance_model="surface_v2",
        predictive_robot_radius=R,
        predictive_pedestrian_radius=P,
        predictive_rollout_dt=DT,
        predictive_horizon_steps=STEPS,
    )
    adapter = PredictionPlannerAdapter(config=config)
    assert adapter.diagnostics()["last_decision"] == {"forecast_gap_m": None}
    walker, pace = np.array([1.6, 0.9]), np.array([-0.5, 0.0])
    observation = _obs(goal=(6.0, 0.0), ped_positions=[walker], ped_velocities=[pace])
    command = adapter.plan(observation)
    path = _path(command, STEPS, turn_first=True)
    walked = walker + pace * DT * np.arange(1, STEPS + 1)[:, None]
    expected = np.hypot(*(walked - path).T).min() - R - P
    gap = adapter.diagnostics()["last_decision"]["forecast_gap_m"]
    assert gap == pytest.approx(expected, abs=1e-6)
    # Nobody there, then nothing to decide.
    adapter.plan(_obs(goal=(6.0, 0.0)))
    assert adapter.diagnostics()["last_decision"]["forecast_gap_m"] is None
    adapter.plan(observation)
    adapter.plan(_obs(goal=(0.0, 0.0), ped_positions=[walker], ped_velocities=[pace]))
    assert adapter.diagnostics()["last_decision"]["forecast_gap_m"] is None


def test_cem_records_the_gap_of_its_command():
    people = ((1.2, 0.8), (3.0, -1.0))
    adapter = _cem(_standing(*people))
    observation = _obs(ped_positions=people, ped_velocities=[(0.0, 0.0)] * 2)
    path = _path(adapter.plan(observation), STEPS, turn_first=False)
    expected = min(np.hypot(*(np.array(p) - path).T).min() for p in people) - R - P
    decision = adapter.diagnostics()["last_decision"]
    assert decision["forecast_gap_m"] == pytest.approx(expected, abs=1e-9)


def test_cem_counts_what_a_person_rejects_apart_from_what_only_a_wall_rejects(monkeypatch):
    people = ((0.9, 0.35),)
    adapter = _cem(_standing(*people))
    # A wall that every path touches which ends up to the right of the robot.
    monkeypatch.setattr(
        adapter,
        "_batch_obstacle_clearances",
        lambda points, *_: np.where(points[:, 1] < -0.02, 0.0, 9.0),
    )
    seen, inside = [], []
    batch, judge = adapter._batch_sequence_rollout, adapter._hard_constraint_cost

    def in_the_search(*args, **kwargs):
        inside.append(True)
        try:
            return batch(*args, **kwargs)
        finally:
            inside.pop()

    def judged(**values):
        cost = judge(**values)
        if inside:
            near = values["min_clear"] < 0.05 or values["first_clear"] < 0.05
            seen.append("person" if near else "wall" if cost is not None else "kept")
        return cost

    monkeypatch.setattr(adapter, "_batch_sequence_rollout", in_the_search)
    monkeypatch.setattr(adapter, "_hard_constraint_cost", judged)
    observation = _obs(ped_positions=people, ped_velocities=[(0.0, 0.0)])
    adapter.plan(observation)
    first = [adapter.diagnostics()["last_decision"][name] for name in NEW[1:]]
    assert first == [len(seen), seen.count("person"), seen.count("wall")]
    assert first[0] == 32 * 3 and first[1] > 0 and first[2] > 0 and "kept" in seen
    # The numbers belong to one decision. At the goal there is none.
    seen.clear()
    adapter.plan(observation)
    assert adapter.diagnostics()["last_decision"]["moves_tried"] == len(seen) == 32 * 3
    adapter.plan(_obs(goal=(0.0, 0.0), ped_positions=people, ped_velocities=[(0.0, 0.0)]))
    assert [adapter.diagnostics()["last_decision"][n] for n in NEW] == [None, 0, 0, 0]


def test_asking_for_the_record_changes_no_command():
    people = ((1.2, 0.8), (2.0, -0.3))
    asked, silent = _cem(_standing(*people)), _cem(_standing(*people))
    for k in range(6):
        observation = _obs(robot=(0.1 * k, 0.0), ped_positions=people, ped_velocities=[(0, 0)] * 2)
        command = asked.plan(observation)
        assert asked.diagnostics() == asked.diagnostics()
        assert command == silent.plan(observation)


def test_the_values_reach_every_step_of_the_recording():
    decision = dict.fromkeys(NEW, 1) | {"something_else": 2, "recovery_kind": None}
    assert _simulation_trace_decision_fields(decision) == dict.fromkeys(NEW, 1) | {
        "recovery_kind": None
    }
