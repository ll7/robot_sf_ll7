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
        "median_ms": None,
        "p95_ms": None,
        "max_ms": None,
    }
