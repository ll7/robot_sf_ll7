"""Two-person head-on passing, lateral crossover, overlap and departure."""

import numpy as np
from rsf10533_core import Case, corridor, pedestrians, record, speed_input, threshold_verdict

OFFSETS_M = (0.0, 0.15, 0.30, 0.45, 0.60)
COLLISION_DIAMETER_M = 0.8  # Twice release SimulationSettings.ped_radius.
FORCE_DIAMETER_M = 0.7  # Twice release SceneConfig.agent_radius.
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


def interpolate_first_crossing(coordinate, values, target):
    """Interpolate values at the first downward crossing of a target."""
    crossings = np.flatnonzero((coordinate[:-1] > target) & (coordinate[1:] <= target))
    if not crossings.size:
        return None
    index = crossings[0]
    weight = (target - coordinate[index]) / (coordinate[index + 1] - coordinate[index])
    return values[index] + weight * (values[index + 1] - values[index])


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
    longitudinal_gap = -relative[:, 0]
    passing_y = interpolate_first_crossing(longitudinal_gap, p[:, :, 1], 0)
    passed = passing_y is not None
    separation = float(abs(passing_y[0] - passing_y[1])) if passed else None
    deviation = float(np.mean(np.abs(passing_y - p[0, :, 1]))) if passed else None
    signed_lateral_gap = relative[:, 1] * np.sign(relative[0, 1])
    same_side_gap = (
        float((passing_y[0] - passing_y[1]) * np.sign(relative[0, 1]))
        if passed and relative[0, 1] != 0
        else None
    )
    crossover = same_side_gap is not None and same_side_gap < 0
    gap_at_crossover = (
        interpolate_first_crossing(signed_lateral_gap, longitudinal_gap, 0) if crossover else None
    )
    # A centered start has no reference side.
    approach = {}
    for distance in (11, 6, 3):
        gap = (
            interpolate_first_crossing(longitudinal_gap, signed_lateral_gap, distance)
            if relative[0, 1] != 0
            else None
        )
        approach[f"signed_lateral_at_{distance}m"] = None if gap is None else float(gap)
    departed = bool(((p[:, 0, 0] >= 6) & (p[:, 1, 0] <= -6)).any())
    left_walls = bool((np.abs(p[..., 1]) > 2.5).any())
    return {
        **approach,
        "passed": passed,
        "passing_lateral_m": separation,
        "signed_passing_lateral_m": same_side_gap,
        "passed_on_opposite_side": crossover if same_side_gap is not None else None,
        "longitudinal_gap_at_crossover_m": (
            None if gap_at_crossover is None else float(gap_at_crossover)
        ),
        "mean_lateral_deflection_m": deviation,
        "closest_center_distance_m": minimum,
        "disc_overlap_m": max(0.0, COLLISION_DIAMETER_M - minimum),
        "overlap_collision_disc": minimum < COLLISION_DIAMETER_M,
        "overlap_force_disc": minimum < FORCE_DIAMETER_M,
        "departed": departed,
        "other_encounter_criteria_met": (
            passed and deviation >= MIN_DEFLECTION_M and departed and not left_walls
        ),
    }


def verdict(metrics):
    """Assess whether a majority pass without overlap under the collision convention."""
    overlap_ci = metrics["overlap_collision_disc"]["ci95"]
    return threshold_verdict([1 - overlap_ci[1], 1 - overlap_ci[0]], 0.5)
