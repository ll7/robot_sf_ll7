"""Shared release-plant trajectory acquisition and episode-level summaries."""

from dataclasses import dataclass, field

import numpy as np
from scipy.stats import t


@dataclass(frozen=True)
class Case:
    """One geometry and speed cell in the acquisition grid."""

    name: str
    steps: int
    replicates: int
    speed: str = "released"
    settings: dict = field(default_factory=dict)


def record(state, walls, directions, steps, groups=None, *, pedestrian_interaction=True):
    """Step the plant's pedestrian-only default force stack at its native timestep."""
    from pysocialforce import Simulator
    from pysocialforce.config import SimulatorConfig

    from robot_sf.research.emergent_phenomena import TrajectoryRecord

    config = SimulatorConfig()
    if not pedestrian_interaction:
        config.social_force_config.factor = 0.0
    sim = Simulator(state.copy(), groups=groups, obstacles=walls, config=config)
    positions = np.empty((steps + 1, len(state), 2))
    velocities = np.empty_like(positions)
    for index in range(steps + 1):
        positions[index] = sim.peds.pos()
        velocities[index] = sim.peds.vel()
        if index < steps:
            sim.step()
    if not (np.isfinite(positions).all() and np.isfinite(velocities).all()):
        raise ValueError("Non-finite plant trajectory")
    dt = config.scene_config.dt_secs
    return TrajectoryRecord(positions, velocities, directions, np.arange(steps + 1) * dt, dt)


def corridor(length, width):
    """Return a straight corridor in the release plant's axis-grouped wall order."""
    from robot_sf.common.pysf_geometry import endpoint_segments_to_pysf

    half = width / 2
    return endpoint_segments_to_pysf([(-length, y, length, y) for y in (-half, half)])


def pedestrians(positions, directions, goal, speed):
    """Build release-format state rows with straight-ahead goals."""
    from pysocialforce.config import SimulatorConfig

    scene = SimulatorConfig().scene_config
    return np.column_stack(
        (
            positions,
            directions * speed,
            positions + directions * goal,
            np.full(len(positions), scene.tau),
        )
    )


def legacy_scene(case, seed, name, builder):
    """Use the corrected release builder with its two established speed inputs."""
    from robot_sf.research.emergent_phenomena import (
        LITERATURE_CALIBRATION,
        RELEASED_DEFAULT_CALIBRATION,
        ScenarioConfig,
    )

    settings = case.settings
    config = ScenarioConfig(
        name,
        settings["length"],
        settings["width"] / 2,
        settings["population"],
        seed,
        case.steps,
        settings.get("extra", {}),
    )
    calibration = (
        RELEASED_DEFAULT_CALIBRATION if case.speed == "released" else LITERATURE_CALIBRATION
    )
    state, walls, directions = builder(config, calibration)
    if settings.get("remove_exit_jambs", False):
        exit_x = settings["length"]
        walls = [wall for wall in walls if not (wall[0] == wall[1] == exit_x)]
    return record(
        state,
        walls,
        directions,
        case.steps,
        pedestrian_interaction=settings.get("pedestrian_interaction", True),
    )


def speed_input(speed):
    """Use the released spawn speed or a homogeneous faster sensitivity input."""
    from robot_sf.research.emergent_phenomena import INITIAL_SPEED_RELEASED, MAX_SPEED_MULTIPLIER

    return INITIAL_SPEED_RELEASED if speed == "released" else 1.3 / MAX_SPEED_MULTIPLIER


def average(values):
    """Return a mean and pointwise 95% Student interval across episodes."""
    values = np.asarray([value for value in values if value is not None], dtype=float)
    n = len(values)
    if n == 0:
        return {"n": 0, "mean": None, "ci95": None}
    center = float(values.mean())
    interval = None
    if n > 1:
        half = float(t.ppf(0.975, n - 1) * values.std(ddof=1) / np.sqrt(n))
        interval = [center - half, center + half]
    return {"n": n, "mean": center, "ci95": interval}


def fraction(values):
    """Return an event fraction with a pointwise 95% Wilson interval."""
    observed = [value for value in values if value is not None]
    n = len(observed)
    if n == 0:
        return {"n": 0, "hits": 0, "mean": None, "ci95": None}
    hits = sum(bool(value) for value in observed)
    p = hits / n
    z = 1.959963984540054
    scale = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / scale
    half = z * np.sqrt((p * (1 - p) + z**2 / (4 * n)) / n) / scale
    return {
        "n": n,
        "hits": hits,
        "mean": p,
        "ci95": [max(0.0, center - half), min(1.0, center + half)],
    }


def threshold_verdict(interval, threshold):
    """Require the interval to resolve the threshold for either verdict."""
    if interval is None:
        return "not measurable"
    if interval[0] > threshold:
        return "reproduced"
    if interval[1] < threshold:
        return "not established on the experiment code"
    return "not measurable"
