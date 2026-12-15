"""Compare simulated results independently of the clocks used to measure execution."""

from typing import Any

EXECUTION_CLOCK_FIELDS = (
    "timestamps.start",
    "timestamps.end",
    "timing.steps_per_second",
    "wall_time_sec",
    "planner_decision_timing",
    "planner_decision_step_durations_ns",
    "planner_decision_cpu_step_durations_ns",
)


def invariant_view(row: dict[str, Any]) -> dict[str, Any]:
    """Remove only measured times, preserving simulation time and nested diagnostics.

    Returns:
        A comparison view that leaves the input row intact.
    """
    result = row.copy()
    for path in EXECUTION_CLOCK_FIELDS:
        key, _, child = path.partition(".")
        if not child:
            result.pop(key, None)
        elif isinstance(result.get(key), dict):
            result[key] = {k: v for k, v in result[key].items() if k != child}
    return result
