"""Supplementary doorway oscillation and three-person group shape diagnostics."""

from dataclasses import replace

import numpy as np
from rsf10533_arching import aperture_passes
from rsf10533_core import (
    Case,
    corridor,
    legacy_scene,
    pedestrians,
    record,
    speed_input,
)


def doorway_cases():
    """Return four bidirectional apertures at each of the two historical speeds."""
    return [
        Case(
            f"door_{width:.1f}",
            500,
            30,
            speed,
            {
                "length": 16.0,
                "width": 5.0,
                "population": 24,
                "extra": {"door_x": 8.0, "door_half_width": width / 2},
            },
        )
        for speed in ("released", "faster")
        for width in (0.8, 1.2, 1.8, 2.4)
    ]


def doorway_null_cases():
    """Match each doorway geometry and speed with the pedestrian force disabled."""
    return [
        replace(case, settings={**case.settings, "pedestrian_interaction": False})
        for case in doorway_cases()
    ]


def doorway_execute(case, seed):
    """Count sign reversals across one-second bins of aperture crossings."""
    from robot_sf.research.emergent_phenomena import build_narrow_doorway

    trace = legacy_scene(case, seed, "narrow_doorway", build_narrow_doorway)
    settings = case.settings["extra"]
    return trace, doorway_measure(trace, settings["door_x"], settings["door_half_width"])


def doorway_measure(trace, door_x, half_width):
    """Measure directed crossing reversals in one-second bins."""
    passes = aperture_passes(trace, door_x, half_width)
    counts = passes.reshape(-1, round(1 / trace.dt), passes.shape[1]).sum(axis=(1, 2))
    signs = np.sign(counts[counts != 0])
    flips = int((signs[1:] != signs[:-1]).sum())
    return {
        "reversals": flips,
        "crossings_per_s": float(np.abs(passes).sum() / trace.times[-1]),
        "doorway_hit": flips >= 2,
    }


def doorway_verdict(metrics, null_metrics):
    """Require the interacting and null hit rates to resolve opposite sides of 50%."""
    interaction = metrics["doorway_hit"]["ci95"]
    null = null_metrics["doorway_hit"]["ci95"]
    if interaction is None or null is None:
        return "not measurable"
    if interaction[0] > 0.5 and null[1] < 0.5:
        return "criterion met above matched null"
    if interaction[1] < 0.5 or null[0] > 0.5:
        return "not established on the experiment code"
    return "not measurable"


def group_cases():
    """Return a three-person walking group at each initial speed."""
    return [Case("triplet", 150, 30, speed) for speed in ("released", "faster")]


def group_execute(case, seed):
    """Measure middle-walker apex and center-to-wing angle of a registered group."""
    rng = np.random.default_rng(seed)
    pos = np.column_stack((np.zeros(3), [-0.9, 0.0, 0.9])) + rng.uniform(-0.12, 0.12, (3, 2))
    directions = np.tile([1.0, 0.0], (3, 1))
    state = pedestrians(pos, directions, 20.0, speed_input(case.speed))
    trace = record(state, corridor(30.0, 8.0), directions, case.steps, groups=[[0, 1, 2]])
    return trace, group_measure(trace)


def group_measure(trace):
    """Measure the center walker relative to the two wings."""
    positions = trace.positions[(trace.times >= 4) & (trace.times <= 12)]
    sorted_xy = np.take_along_axis(
        positions, np.argsort(positions[..., 1], axis=1)[..., None], axis=1
    )
    left = sorted_xy[:, 0] - sorted_xy[:, 1]
    right = sorted_xy[:, 2] - sorted_xy[:, 1]
    angle = np.degrees(
        np.arccos(
            np.clip(
                (left * right).sum(axis=1)
                / (np.linalg.norm(left, axis=1) * np.linalg.norm(right, axis=1)),
                -1,
                1,
            )
        )
    )
    return {
        "apex_forward_m": float((-0.5 * (left[:, 0] + right[:, 0])).mean()),
        "apex_angle_deg": float(angle.mean()),
        "abreast_fraction": float(
            (np.max(np.abs(np.column_stack((left[:, 0], right[:, 0]))), axis=1) <= 0.20).mean()
        ),
    }
