"""Bidirectional lane segregation across a corridor width-by-length design."""

from dataclasses import replace

import numpy as np
from rsf10533_core import Case, legacy_scene, threshold_verdict


def cases():
    """Return the four width-by-length cells at both historical speed inputs."""
    return [
        Case(
            f"{length:g}x{width:g}",
            400,
            30,
            speed,
            {
                "length": length,
                "width": width,
                "population": 24,
            },
        )
        for speed in ("released", "faster")
        for length in (16.0, 24.0)
        for width in (3.5, 5.0)
    ]


def null_cases():
    """Repeat each corridor with only the pedestrian-pedestrian force disabled."""
    return [
        replace(case, settings={**case.settings, "pedestrian_interaction": False})
        for case in cases()
    ]


def execute(case, seed):
    """Use the corrected release builder and measure actually interacting flows."""
    from robot_sf.research.emergent_phenomena import build_bidirectional_corridor

    trace = legacy_scene(case, seed, "bidirectional_corridor", build_bidirectional_corridor)
    return trace, measure(trace, case.settings["length"], case.settings["width"])


def measure(trace, length, width):
    """Compute |corr(direction, lateral offset)| in locally overlapping moving flows."""
    from robot_sf.research.emergent_phenomena import lane_purity, lane_segregation_index

    direction = trace.desired_directions[:, 0]
    values = []
    pure_count = 0
    eligible_count = 0
    bands = np.linspace(-width / 2, width / 2, 7)[1:-1]
    for frame, v in zip(trace.positions, trace.velocities, strict=True):
        x, y = frame.T
        eligible = (
            (np.abs(x - length / 2) <= 4.0) & (np.abs(y) < width / 2) & (v[:, 0] * direction > 0.10)
        )
        plus = eligible & (direction > 0)
        minus = eligible & (direction < 0)
        if plus.sum() < 3 or minus.sum() < 3:
            continue
        if max(x[plus].min(), x[minus].min()) >= min(x[plus].max(), x[minus].max()):
            continue
        values.append(
            abs(np.corrcoef(direction[eligible], y[eligible])[0, 1]) if y[eligible].std() else 0
        )
        band = np.digitize(y[eligible], bands)
        plus_counts = np.bincount(band[direction[eligible] > 0], minlength=6)
        minus_counts = np.bincount(band[direction[eligible] < 0], minlength=6)
        pure_count += int(np.abs(plus_counts - minus_counts).sum())
        eligible_count += int(eligible.sum())
    count = len(values)
    enough_overlap = count * trace.dt >= 1.0
    return {
        "legacy_second_half_lane_index": lane_segregation_index(trace),
        "legacy_second_half_purity": lane_purity(trace),
        "overlap_lane_index": float(np.mean(values)) if enough_overlap else None,
        "overlap_band_purity": pure_count / eligible_count if enough_overlap else None,
        "eligible_overlap_s": count * trace.dt,
    }


def verdict(metrics):
    """Compare the overlap-conditioned mean to the existing clear-lane threshold."""
    from robot_sf.research.emergent_phenomena import LANE_SEGREGATION_CLEAR

    if metrics["overlap_lane_index"]["n"] < 15:
        return "not measurable"
    return threshold_verdict(metrics["overlap_lane_index"]["ci95"], LANE_SEGREGATION_CLEAR)
