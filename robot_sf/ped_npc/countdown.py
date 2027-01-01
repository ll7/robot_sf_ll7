"""Time remaining on a scripted pedestrian's start delay or waypoint wait."""

from math import isclose


def remaining_after_tick(remaining_s: float, time_step_s: float) -> float:
    """Subtract one tick, ignoring roundoff at expiration.

    Returns:
        Seconds left, or zero when only a rounding residue would remain.
    """
    # Subtracting 0.05 four times from 0.2 leaves a tiny positive residue.
    if remaining_s <= time_step_s or isclose(remaining_s, time_step_s):
        return 0.0
    return remaining_s - time_step_s
