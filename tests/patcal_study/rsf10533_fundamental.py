"""Speed and attained areal density in a fixed corridor observation window."""

import numpy as np
from rsf10533_core import Case, corridor, pedestrians, record
from scipy.optimize import brentq

LENGTH_M = 16.0
WIDTH_M = 4.0
WINDOW_M = 5.0
MEASURE_S = (3.0, 10.0)
MIDPOINT_S = 6.5
POPULATIONS = (10, 28, 46, 64, 82, 100)


def cases():
    """Return six density populations with 10 replicates at released speed."""
    return [Case(f"n{n}", 100, 10, settings={"population": n}) for n in POPULATIONS]


def seyfried_band(rho):
    """Invert the Fig. 8 envelope within the published density and speed domains."""
    if not 1.0 < rho < 5.0:
        return None

    def residual(speed, beta):
        return (0.36 + 1.06 * speed) * (0.46 + beta * speed) - 1 / rho

    if residual(0.1, 0.30) > 0 or residual(1.0, 0.05) < 0:
        # Either or both width curves may have a solution in the fitted domain.
        if residual(0.1, 0.05) > 0 or residual(1.0, 0.30) < 0:
            return None
    fastest = 1.0 if residual(1.0, 0.05) <= 0 else brentq(residual, 0.1, 1.0, args=(0.05,))
    slowest = 0.1 if residual(0.1, 0.30) >= 0 else brentq(residual, 0.1, 1.0, args=(0.30,))
    return [float(slowest), float(fastest)]


def weidmann_speed(rho):
    """Evaluate the Weidmann planar speed relation as a point comparator."""
    if rho <= 0:
        return 1.34
    return float(1.34 * -np.expm1(-1.913 * max(0.0, 1 / rho - 1 / 5.4)))


def execute(case, seed):
    """Acquire the unidirectional corridor and measure its occupied section."""
    from robot_sf.research.emergent_phenomena import INITIAL_SPEED_RELEASED

    rng = np.random.default_rng(seed)
    n = case.settings["population"]
    # Independently phase the longitudinal grid and perturb each spawn slightly.
    n_rows = max(1, round(np.sqrt(n * WIDTH_M / LENGTH_M)))
    n_cols = int(np.ceil(n / n_rows))
    xs = (np.arange(n_cols) + rng.uniform(0.15, 0.85)) * LENGTH_M / n_cols - LENGTH_M / 2
    ys = np.linspace(-1.6, 1.6, n_rows) if n_rows > 1 else np.zeros(1)
    grid = np.column_stack([a.ravel() for a in np.meshgrid(xs, ys)])
    positions = grid[rng.permutation(len(grid))[:n]] + rng.uniform(-0.02, 0.02, (n, 2))
    directions = np.tile([1.0, 0.0], (n, 1))
    state = pedestrians(positions, directions, 36.0, INITIAL_SPEED_RELEASED)
    trace = record(state, corridor(40.0, WIDTH_M), directions, case.steps)
    return trace, measure(trace, n)


def measure(trace, population):
    """Use counts per area and person-time-weighted forward speed, with no recycling."""
    from scipy.spatial.distance import pdist

    from robot_sf.research.emergent_phenomena import DEFAULT_RELEASED_DESIRED_SPEED

    period = (trace.times >= MEASURE_S[0]) & (trace.times <= MEASURE_S[1])
    pos = trace.positions[period]
    inside = (np.abs(pos[..., 0]) < WINDOW_M / 2) & (np.abs(pos[..., 1]) < WIDTH_M / 2)
    counts = inside.sum(axis=1) / (WINDOW_M * WIDTH_M)
    forward = trace.velocities[period, :, 0]
    density = float(counts.mean())
    speed = float(forward[inside].mean()) if inside.any() else None
    early = trace.times[period] < MIDPOINT_S
    late = ~early
    early_speed = forward[early][inside[early]]
    late_speed = forward[late][inside[late]]
    band = seyfried_band(density)
    low = None if speed is None or band is None else speed - band[0]
    high = None if speed is None or band is None else speed - band[1]
    weidmann = weidmann_speed(density)
    return {
        "nominal_density_m2": population / (LENGTH_M * WIDTH_M),
        "density_m2": density,
        "forward_speed_m_s": speed,
        "speed_over_cap": None if speed is None else speed / DEFAULT_RELEASED_DESIRED_SPEED,
        "late_minus_early_density_m2": (
            float(counts[late].mean() - counts[early].mean())
            if early.any() and late.any()
            else None
        ),
        "late_minus_early_speed_m_s": (
            float(late_speed.mean() - early_speed.mean())
            if early_speed.size and late_speed.size
            else None
        ),
        "seyfried_lower_m_s": None if band is None else band[0],
        "seyfried_upper_m_s": None if band is None else band[1],
        "delta_lower_m_s": low,
        "delta_upper_m_s": high,
        "weidmann_m_s": weidmann,
        "delta_weidmann_m_s": None if speed is None else speed - weidmann,
        "initial_disc_overlap_fraction": float(np.mean(pdist(trace.positions[0]) < 0.8)),
        "occupied_person_steps": int(inside.sum()),
    }


def verdict(metrics):
    """Reject outside-band cells, admit in-band cells, and retain unresolved cells."""
    lo, hi = (metrics[name]["ci95"] for name in ("delta_lower_m_s", "delta_upper_m_s"))
    complete = metrics["delta_lower_m_s"]["n"] == metrics["density_m2"]["n"]
    if not complete or lo is None or hi is None:
        return "not measurable"
    if lo[1] < 0 or hi[0] > 0:
        return "not established on the experiment code"
    if lo[0] >= 0 and hi[1] <= 0:
        return "reproduced"
    return "not measurable"
