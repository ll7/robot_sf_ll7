"""Coherent circulation in two orthogonal crossing streams."""

import numpy as np
from rsf10533_core import Case, pedestrians, record, speed_input, threshold_verdict

RADIUS_M = 2.5
MIN_COHERENCE = 0.15
PERSISTENCE_S = 2.0


def cases():
    """Return two crossing-flow cells, one at each initial speed."""
    return [Case("orthogonal", 300, 30, speed) for speed in ("released", "faster")]


def execute(case, seed):
    """Launch two centered orthogonal streams in an open crossing area."""
    rng = np.random.default_rng(seed)
    stream = np.column_stack(
        (np.repeat([-7, -6, -5, -4], 4), np.tile(np.linspace(-1.35, 1.35, 4), 4))
    )
    pos = np.vstack((stream, stream[:, ::-1])) + rng.uniform(-0.15, 0.15, (32, 2))
    directions = np.repeat([[1.0, 0.0], [0.0, 1.0]], 16, axis=0)
    initial_speed = speed_input(case.speed)
    state = pedestrians(pos, directions, 15.0, initial_speed)
    trace = record(state, [], directions, case.steps)
    return trace, measure(trace, 1.3 * initial_speed)


def measure(trace, speed_cap):
    """Compare tangential motion with a same-position straight-heading null."""
    xy = trace.positions
    r = np.linalg.norm(xy, axis=-1)
    quadrant = (xy[..., 0] > 0).astype(int) + 2 * (xy[..., 1] > 0)
    inside = (r < RADIUS_M) & (r > 0.25)
    directions = trace.desired_directions
    velocity = trace.velocities
    forward = (velocity * directions).sum(axis=-1, keepdims=True) * directions
    lateral = velocity - forward
    angular = xy[..., 0] * lateral[..., 1] - xy[..., 1] * lateral[..., 0]
    scores = []
    eligible = ((inside & (directions[:, 0] == 1)).sum(axis=1) >= 2) & (
        (inside & (directions[:, 1] == 1)).sum(axis=1) >= 2
    )
    for q in range(4):
        mask = inside & (quadrant == q)
        eligible &= mask.any(axis=1)
        denominator = (mask * r * speed_cap).sum(axis=1)
        scores.append(
            np.divide(
                (mask * angular).sum(axis=1),
                denominator,
                out=np.zeros(len(xy)),
                where=denominator > 0,
            )
        )
    scores = np.asarray(scores)
    # One common sign in all quadrants, held throughout a contiguous window.
    agreement = np.maximum(scores.min(axis=0), (-scores).min(axis=0))
    sign = np.where(scores.min(axis=0) > 0, 1, np.where(scores.max(axis=0) < 0, -1, 0))
    window = int(np.ceil(PERSISTENCE_S / trace.dt)) + 1
    windows = np.lib.stride_tricks.sliding_window_view(eligible, window).all(axis=1)
    coherence = None
    if windows.any():
        minima = []
        for direction in (-1, 1):
            aligned = np.where(sign == direction, agreement, 0)
            minima.extend(
                np.lib.stride_tricks.sliding_window_view(aligned, window).min(axis=1)[windows]
            )
        coherence = float(max(minima))
    return {
        "eligible_crossing_s": float(eligible.sum() * trace.dt),
        "persistent_coherence": coherence,
        "vortex_hit": None if coherence is None else coherence >= MIN_COHERENCE,
    }


def verdict(metrics):
    """Use a majority criterion on the preregistered circulation diagnostic."""
    if metrics["vortex_hit"]["n"] < 15:
        return "not measurable"
    return threshold_verdict(metrics["vortex_hit"]["ci95"], 0.5)
