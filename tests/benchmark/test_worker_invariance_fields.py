"""Wall and CPU measurements may vary while the simulated trace stays fixed."""

from scripts.ci.behaviour_receipt_array import _deterministic_digest


def test_execution_clocks_only():
    from robot_sf.benchmark.worker_invariance import invariant_view

    row = {
        "timestamps": {"start": 1, "end": 2, "simulation": 3},
        "timing": {"steps_per_second": 4, "dt": 5},
        "wall_time_sec": 6,
        "planner_decision_timing": {},
        "planner_decision_step_durations_ns": [7],
        "planner_decision_cpu_step_durations_ns": [8],
        "trace": [1],
    }
    expected = {"timestamps": {"simulation": 3}, "timing": {"dt": 5}, "trace": [1]}
    assert invariant_view(row) == expected
    assert row["timestamps"]["start"] == 1
    assert _deterministic_digest(row) == _deterministic_digest(expected)
    assert _deterministic_digest(row) != _deterministic_digest({**expected, "timing": {"dt": 6}})
    assert invariant_view(row) != invariant_view({**row, "trace": [2]})
