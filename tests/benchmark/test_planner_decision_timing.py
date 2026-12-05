"""Regression tests for the planner decision timing telemetry contract."""

import pytest

from robot_sf.benchmark.analysis_trace import normalize_telemetry_profile


def test_planner_decision_timing_rejects_an_unsupported_selector() -> None:
    """Reject an unsupported timing selector at configuration load."""
    with pytest.raises(ValueError, match=r"telemetry\.planner_decision_timing"):
        normalize_telemetry_profile({"planner_decision_timing": "sampled"})
