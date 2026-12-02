"""Two-person head-on passing distance, deviation, overlap and departure."""

import numpy as np
from rsf10533_core import Case, corridor, pedestrians, record, speed_input, threshold_verdict

OFFSETS_M = (0.0, 0.15, 0.30, 0.45, 0.60)
DIAMETER_M = 0.8
MIN_DEFLECTION_M = 0.1


def cases():
    """Return five preselected initial lateral offsets."""
    return [
        Case(f"offset_{offset:.2f}", 300, 10, settings={"offset_m": offset}) for offset in OFFSETS_M
    ]


def execute(case, seed):
    """Run a mirrored pair on parallel collision-course headings."""
    rng = np.random.default_rng(seed)
    offset = case.settings["offset_m"] * rng.choice([-1, 1])
    x = np.array([-6.0, 6.0]) + rng.uniform(-0.25, 0.25, 2)
    y = np.array([-offset / 2, offset / 2]) + rng.uniform(-0.10, 0.10)
    directions = np.array([[1.0, 0.0], [-1.0, 0.0]])
    state = pedestrians(np.column_stack((x, y)), directions, 14.0, speed_input(case.speed))
    trace = record(state, corridor(10.0, 5.0), directions, case.steps)
    return trace, measure(trace)


def measure(trace):
    """Interpolate the pass and continuous closest approach between adjacent states."""
    p = trace.positions
    relative = p[:, 0] - p[:, 1]
    delta = np.diff(relative, axis=0)
    lengths2 = (delta**2).sum(axis=1)
    along = np.divide(
        -(relative[:-1] * delta).sum(axis=1),
        lengths2,
        out=np.zeros_like(lengths2),
        where=lengths2 > 0,
    ).clip(0, 1)
    minimum = float(np.linalg.norm(relative[:-1] + along[:, None] * delta, axis=1).min())
    crossing = np.flatnonzero((relative[:-1, 0] < 0) & (relative[1:, 0] >= 0))
    separation, deviation = None, None
    if crossing.size:
        index = crossing[0]
        alpha = -relative[index, 0] / delta[index, 0]
        passing_y = p[index, :, 1] + alpha * (p[index + 1, :, 1] - p[index, :, 1])
        separation = float(abs(passing_y[0] - passing_y[1]))
        deviation = float(np.mean(np.abs(passing_y - p[0, :, 1])))
    departed = bool(((p[:, 0, 0] >= 6) & (p[:, 1, 0] <= -6)).any())
    left_walls = bool((np.abs(p[..., 1]) > 2.5).any())
    return {
        "passed": bool(crossing.size),
        "passing_lateral_m": separation,
        "mean_lateral_deflection_m": deviation,
        "closest_center_distance_m": minimum,
        "disc_overlap_m": max(0.0, DIAMETER_M - minimum),
        "departed": departed,
        "safe_avoidance": (
            deviation is not None
            and deviation >= MIN_DEFLECTION_M
            and minimum >= DIAMETER_M
            and departed
            and not left_walls
        ),
    }


def verdict(metrics):
    """Assess whether a majority safely avoid and leave."""
    return threshold_verdict(metrics["safe_avoidance"]["ci95"], 0.5)
