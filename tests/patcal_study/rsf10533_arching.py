"""One-way exit concentration, upstream front curvature, and aperture passage."""

from dataclasses import replace

import numpy as np
from rsf10533_core import Case, legacy_scene, threshold_verdict


def cases():
    """Return four exit widths, at each of the two historical speed inputs."""
    return [
        Case(
            f"door_{width:.1f}",
            500,
            30,
            speed,
            {
                "length": 10.0,
                "width": 8.0,
                "population": 40,
                "extra": {"exit_half_width": width / 2},
            },
        )
        for speed in ("released", "faster")
        for width in (0.8, 1.2, 1.8, 2.4)
    ]


def control_cases():
    """Run matched ablations of the released-speed 2.4 m aperture."""
    reference = next(
        case for case in cases() if case.speed == "released" and case.name == "door_2.4"
    )
    return [
        replace(
            reference,
            name="without_jambs",
            settings={**reference.settings, "remove_exit_jambs": True},
        ),
        replace(
            reference,
            name="without_pedestrian_force",
            settings={**reference.settings, "pedestrian_interaction": False},
        ),
    ]


def aperture_passes(trace, x, half_width):
    """Return directed aperture crossings using interpolated lateral position."""
    p = trace.positions
    before, after = p[:-1, :, 0] - x, p[1:, :, 0] - x
    right = (before < 0) & (after >= 0)
    left = (before > 0) & (after <= 0)
    crossing = right | left
    alpha = np.divide(-before, after - before, out=np.zeros_like(before), where=crossing)
    crossing_y = p[:-1, :, 1] + alpha * np.diff(p[..., 1], axis=0)
    return (right.astype(int) - left.astype(int)) * (np.abs(crossing_y) <= half_width)


def execute(case, seed):
    """Reuse the released corrected walls and measure the resulting exit shape."""
    from robot_sf.research.emergent_phenomena import build_high_density_exit

    trace = legacy_scene(case, seed, "high_density_exit", build_high_density_exit)
    settings = case.settings
    return trace, measure(trace, settings["length"], settings["extra"]["exit_half_width"])


def measure(trace, exit_x, half_width):
    """Check upstream front curvature independently of the legacy density proxy."""
    from robot_sf.research.emergent_phenomena import exit_arching

    legacy = exit_arching(trace, exit_x=exit_x)
    p = trace.positions[len(trace.times) // 2 :]
    dx, y = exit_x - p[..., 0], p[..., 1]
    near = (dx >= 0) & (dx <= 4) & (np.abs(y) < 3)
    # A queue in a single lateral band cannot supply an arc measurement.
    center_half = max(0.35, half_width)
    center = np.min(np.where(near & (np.abs(y) <= center_half), dx, np.inf), axis=1)
    left = np.min(np.where(near & (y < -center_half), dx, np.inf), axis=1)
    right = np.min(np.where(near & (y > center_half), dx, np.inf), axis=1)
    covered = np.isfinite(center) & np.isfinite(left) & np.isfinite(right)
    curved = covered & (left >= center + 0.20) & (right >= center + 0.20)
    pass_log = aperture_passes(trace, exit_x, half_width)
    upstream = (dx[-1] >= 0) & (np.abs(y[-1]) <= half_width)
    return {
        **legacy,
        "three_band_fraction": float(covered.mean()),
        "curved_frame_fraction": float(curved.mean()),
        "unique_exit_passes": int((pass_log > 0).any(axis=0).sum()),
        "late_forward_crossings": int((pass_log[len(trace.times) // 2 :] > 0).sum()),
        "final_upstream_aperture_gap_m": float(dx[-1, upstream].min()) if upstream.any() else None,
        "arch_hit": bool(legacy["exit_density_ratio"] >= 2.0 and curved.mean() >= 0.5),
    }


def verdict(metrics):
    """Require a majority of episodes to exhibit both concentration and curvature."""
    return threshold_verdict(metrics["arch_hit"]["ci95"], 0.5)
