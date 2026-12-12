"""Regression tests for the planner decision timing telemetry contract."""

import pytest

from robot_sf.benchmark.analysis_trace import (
    normalize_telemetry_profile,
    summarize_planner_decision_timing,
)


def test_planner_decision_timing_rejects_an_unsupported_selector() -> None:
    """Reject an unsupported timing selector at configuration load."""
    with pytest.raises(ValueError, match=r"telemetry\.planner_decision_timing"):
        normalize_telemetry_profile({"planner_decision_timing": "sampled"})


def test_planner_decision_timing_opt_in_survives_profile_serialization() -> None:
    """Preserve the opt-in selector when a normalized profile is written and read."""
    profile = normalize_telemetry_profile({"planner_decision_timing": "all"})

    serialized = profile.to_mapping()

    assert serialized["planner_decision_timing"] == "all"
    assert normalize_telemetry_profile(serialized) == profile


def test_planner_decision_timing_reports_null_durations_without_completed_calls() -> None:
    """Report an empty sample as zero calls with unavailable durations."""
    assert summarize_planner_decision_timing([]) == {
        "count": 0,
        "mean_ms": None,
        "median_ms": None,
        "p95_ms": None,
        "max_ms": None,
    }


def test_planner_decision_timing_reports_the_arithmetic_mean() -> None:
    """An outlier must affect mean decision time without changing the median."""
    summary = summarize_planner_decision_timing([1_000_000, 1_000_000, 7_000_000])

    assert summary["mean_ms"] == pytest.approx(3.0)
    assert summary["median_ms"] == pytest.approx(1.0)
    assert summary["p95_ms"] == pytest.approx(6.4)
    assert summary["max_ms"] == pytest.approx(7.0)
