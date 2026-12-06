"""Opt-in real-track measurements for pedestrian calibration pattern studies."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from itertools import pairwise
from typing import TYPE_CHECKING, Literal

import numpy as np

if TYPE_CHECKING:
    from pathlib import Path

    from robot_sf.data.external.eth_ucy_trajectories import EthUcyTrackSet

Axis = Literal["x", "y"]
Direction = Literal[-1, 1]

# Archive defaults for headerless files. File headers take precedence.
_FORMATS = {
    "BaSiGo_unidirectional_corridor": (16, 1.0),
    "BaSiGo_bidirectional_corridor": (25, 0.01),
    "BaSiGo_Crossing_90": (16, 0.01),
    "BaSiGo_Crossing_120": (16, 0.01),
    "Hermes_Messe_Bottleneck": (16, 0.01),
}


@dataclass(frozen=True)
class RunGeometry:
    """Published geometry in source coordinates, with per-run settings and notes."""

    wkt_m: str
    parameters: dict[str, str]
    notes: str | None = None


@dataclass(frozen=True)
class TrajectoryRun:
    """Flat observations sorted by pedestrian ID and frame, in metres and seconds."""

    run_name: str
    pedestrian_id: np.ndarray
    frame: np.ndarray
    xy_m: np.ndarray
    fps: float
    geometry: RunGeometry | None

    @property
    def t_s(self) -> np.ndarray:
        """Return observation times relative to source frame zero."""
        return self.frame / self.fps

    @classmethod
    def from_samples(
        cls, run_name: str, samples: np.ndarray, *, fps: float, geometry: RunGeometry | None = None
    ) -> TrajectoryRun:
        """Validate and sort a nonempty matrix with columns ID, frame, x [m], y [m].

        Returns:
            One run with unique observations grouped by pedestrian.
        """
        rows = np.asarray(samples, dtype=float)
        if rows.ndim != 2 or rows.shape[1] != 4 or len(rows) == 0:
            raise ValueError(f"{run_name}: expected nonempty ID, frame, x, y rows")
        if not np.isfinite(rows).all() or not np.isfinite(fps) or fps <= 0:
            raise ValueError(f"{run_name}: observations must be finite and fps must be positive")
        keys = rows[:, :2]
        if (keys < 0).any() or (keys >= 2**53).any() or (keys != np.floor(keys)).any():
            raise ValueError(f"{run_name}: ID and frame must be nonnegative exact integers")
        ids, frames = keys.astype(np.int64).T
        order = np.lexsort((frames, ids))
        ids, frames = ids[order], frames[order]
        if np.any((ids[1:] == ids[:-1]) & (frames[1:] == frames[:-1])):
            raise ValueError(f"{run_name}: duplicate pedestrian ID and frame")
        return cls(run_name, ids, frames, rows[order, 2:], fps, geometry)


def load_juelich_run(trajectory_path: Path, metadata_path: Path) -> TrajectoryRun:
    """Read one extracted PeTrack text file and its publisher JSON sidecar.

    Returns:
        Normalized samples with geometry from the matching run entry.
    """
    run_name = trajectory_path.stem
    experiment = json.loads(metadata_path.read_text(encoding="utf-8"))["experiment"]
    experiment_name = experiment["experiment_name"]
    if experiment_name not in _FORMATS:
        raise ValueError(f"Unsupported Jülich trajectory experiment {experiment_name!r}")
    matching = [run for run in experiment["run"] if run["run_name"] == run_name]
    if len(matching) != 1:
        raise ValueError(f"{run_name}: expected one matching metadata run")
    entry = matching[0]
    geometry = RunGeometry(entry["wkt_geometry"], entry["parameter"], entry["notes"])
    fps, scale = _FORMATS[experiment_name]
    with trajectory_path.open(encoding="utf-8-sig") as source:
        for line in source:
            line = line.strip()
            if not line:
                continue
            if not line.startswith("#"):
                break
            if rate := re.search(r"framerate:\s*([\d.]+)\s*fps", line, re.IGNORECASE):
                fps = float(rate[1])
            if "x/m" in line or "<x> [in m]" in line:
                scale = 1.0
            elif "x/cm" in line or "<x> [in cm]" in line:
                scale = 0.01
        source.seek(0)
        rows = np.loadtxt(source, usecols=(0, 1, 2, 3), ndmin=2)
    rows[:, 2:] *= scale
    return TrajectoryRun.from_samples(run_name, rows, fps=fps, geometry=geometry)


def from_eth_ucy_tracks(
    track_set: EthUcyTrackSet, *, geometry: RunGeometry | None = None
) -> TrajectoryRun:
    """Adapt already-parsed staged tracks to the same observation format.

    Returns:
        Normalized samples with caller-supplied geometry, when available.
    """
    if not track_set.tracks or track_set.skipped_formats:
        raise ValueError(f"{track_set.split}: expected parsed tracks without skipped formats")
    rows = np.concatenate(
        [
            np.column_stack(
                (
                    np.full(len(track.time_s), track.pedestrian_id),
                    np.rint(track.time_s / track_set.frame_period_s),
                    track.positions,
                )
            )
            for track in track_set.tracks
        ]
    )
    return TrajectoryRun.from_samples(
        track_set.split, rows, fps=1 / track_set.frame_period_s, geometry=geometry
    )


@dataclass(frozen=True)
class MeasurementArea:
    """Axis-aligned rectangle in metres with inclusive lows and exclusive highs."""

    x_m: tuple[float, float]
    y_m: tuple[float, float]

    def __post_init__(self) -> None:
        """Require finite ordered bounds and a positive finite area."""
        if (
            not np.isfinite([*self.x_m, *self.y_m, self.area_m2]).all()
            or self.x_m[0] >= self.x_m[1]
            or self.y_m[0] >= self.y_m[1]
            or self.area_m2 <= 0
        ):
            raise ValueError("measurement area requires finite, strictly ordered bounds")

    @property
    def area_m2(self) -> float:
        """Return the area of the measurement rectangle in square metres."""
        return (self.x_m[1] - self.x_m[0]) * (self.y_m[1] - self.y_m[0])

    def contains(self, xy_m: np.ndarray) -> np.ndarray:
        """Return one mask entry per position in the rectangle."""
        x, y = xy_m.T
        return (self.x_m[0] <= x) & (x < self.x_m[1]) & (self.y_m[0] <= y) & (y < self.y_m[1])


@dataclass(frozen=True)
class SpeedDensity:
    """One fundamental-diagram point with the frame and velocity sample counts."""

    density_ped_m2: float
    forward_speed_m_s: float | None
    observed_frames: int
    speed_samples: int


@dataclass(frozen=True)
class BottleneckFlow:
    """Directional throughput and mean density in the specified measurement area."""

    crossing_count: int
    flow_ped_s: float
    density_ped_m2: float


@dataclass(frozen=True)
class LaneOrder:
    """Overlap-conditioned lane-segregation index and eligible observation time."""

    index: float | None
    eligible_overlap_s: float


def _window(run: TrajectoryRun, time_s: tuple[float, float]) -> tuple[np.ndarray, int]:
    """Select a complete half-open measurement window in the observed recording.

    Returns:
        Observation mask and number of observed frames.
    """
    start, stop = time_s
    t_s = run.t_s
    if not np.isfinite(time_s).all() or not (
        t_s.min() <= start < stop <= (run.frame.max() + 1) / run.fps
    ):
        raise ValueError("measurement window must be finite, ordered, and inside the recording")
    mask = (start <= t_s) & (t_s < stop)
    frames = np.unique(run.frame[mask])
    if not frames.size or frames.size != frames[-1] - frames[0] + 1:
        raise ValueError("measurement window has no observations or spans unobserved frames")
    if (frames[0] - 1) / run.fps >= start or (frames[-1] + 1) / run.fps < stop:
        raise ValueError("measurement window spans unobserved frames at its boundary")
    return mask, len(frames)


def _consecutive(run: TrajectoryRun) -> np.ndarray:
    """Select adjacent observations for velocity and crossing calculations.

    Returns:
        Mask of pairs from the same pedestrian one frame apart.
    """
    return (run.pedestrian_id[1:] == run.pedestrian_id[:-1]) & (np.diff(run.frame) == 1)


def _axis_index(axis: Axis) -> int:
    if axis not in ("x", "y"):
        raise ValueError("axis must be x or y")
    return int(axis == "y")


def _longitudinal(run: TrajectoryRun, axis: Axis) -> tuple[np.ndarray, np.ndarray]:
    idx = _axis_index(axis)
    return run.xy_m[:, idx], run.xy_m[:, 1 - idx]


def speed_density(
    run: TrajectoryRun,
    area: MeasurementArea,
    time_s: tuple[float, float],
    *,
    axis: Axis,
    direction: Direction,
) -> SpeedDensity:
    """Return mean count/area and person-time-weighted forward speed in the rectangle.

    Forward differences start at an in-area observation and use consecutive samples
    of the same pedestrian. A missing velocity leaves its occupancy contribution intact.
    """
    if direction not in (-1, 1):
        raise ValueError("direction must be -1 or +1")
    window, n_frames = _window(run, time_s)
    inside = window & area.contains(run.xy_m)
    x, _ = _longitudinal(run, axis)
    samples = np.diff(x)[_consecutive(run) & inside[:-1]] * (direction * run.fps)
    return SpeedDensity(
        float(inside.sum() / (n_frames * area.area_m2)),
        float(samples.mean()) if samples.size else None,
        n_frames,
        len(samples),
    )


def bottleneck_flow(
    run: TrajectoryRun,
    area: MeasurementArea,
    time_s: tuple[float, float],
    *,
    axis: Axis,
    direction: Direction,
    plane_m: float,
    aperture_m: tuple[float, float],
) -> BottleneckFlow:
    """Measure directed passages through a finite aperture and density in the rectangle.

    Crossing time and lateral position are linearly interpolated between consecutive
    observations. Reaching the plane from upstream counts toward the downstream side.

    Returns:
        Crossing count, crossings per second, and mean occupancy per square metre.
    """
    if direction not in (-1, 1):
        raise ValueError("direction must be -1 or +1")
    if not np.isfinite([plane_m, *aperture_m]).all() or aperture_m[0] >= aperture_m[1]:
        raise ValueError("bottleneck gate requires a finite plane and ordered aperture")
    window, n_frames = _window(run, time_s)
    longitudinal, lateral = _longitudinal(run, axis)
    signed = (longitudinal - plane_m) * direction
    pairs = np.flatnonzero(_consecutive(run) & (signed[:-1] < 0) & (signed[1:] >= 0))
    fraction = -signed[pairs] / (signed[pairs + 1] - signed[pairs])
    crossing_t = (run.frame[pairs] + fraction) / run.fps
    crossing_y = lateral[pairs] + fraction * (lateral[pairs + 1] - lateral[pairs])
    start, stop = time_s
    count = int(
        np.count_nonzero(
            (start <= crossing_t)
            & (crossing_t < stop)
            & (aperture_m[0] <= crossing_y)
            & (crossing_y < aperture_m[1])
        )
    )
    density = np.count_nonzero(window & area.contains(run.xy_m)) / (n_frames * area.area_m2)
    return BottleneckFlow(count, count / (stop - start), float(density))


def lane_order(
    run: TrajectoryRun, area: MeasurementArea, time_s: tuple[float, float], *, axis: Axis
) -> LaneOrder:
    """Measure mean absolute direction/lateral correlation in overlapping moving flows.

    The sign of each track's net longitudinal displacement proxies its intended
    direction. Use frames with at least three agents in each direction moving above
    0.10 m/s along their direction and with overlapping longitudinal extents.

    This two-band measure can under-score multi-lane segregation. For a local order
    parameter that captures multiple lanes, see Rex and Löwen (2007),
    https://doi.org/10.1103/PhysRevE.75.051402.
    NumPy covers the adapter's fixed-geometry measurements, so the adapter omits
    a PedPy dependency and skips Voronoi density and speed.

    Returns:
        Mean absolute correlation if at least one second is eligible, and overlap duration.
    """
    window, _ = _window(run, time_s)
    longitudinal, lateral = _longitudinal(run, axis)
    breaks = np.flatnonzero(np.diff(run.pedestrian_id)) + 1
    starts = np.r_[0, breaks]
    ends = np.r_[breaks, len(run.frame)]
    directions = np.repeat(np.sign(longitudinal[ends - 1] - longitudinal[starts]), ends - starts)
    moving_forward = np.diff(longitudinal) * run.fps * directions[:-1] > 0.10
    inside = window & area.contains(run.xy_m)
    eligible = np.flatnonzero(inside[:-1] & _consecutive(run) & moving_forward)
    eligible = eligible[np.argsort(run.frame[eligible])]
    frame_breaks = np.flatnonzero(np.diff(run.frame[eligible])) + 1
    correlations = []
    for lo, hi in pairwise([0, *frame_breaks, len(eligible)]):
        rows = eligible[lo:hi]
        dirs = directions[rows]
        x = longitudinal[rows]
        plus, minus = x[dirs > 0], x[dirs < 0]
        if min(plus.size, minus.size) < 3 or max(plus.min(), minus.min()) >= min(
            plus.max(), minus.max()
        ):
            continue
        y = lateral[rows]
        correlations.append(abs(float(np.corrcoef(dirs, y)[0, 1])) if y.std() else 0.0)
    duration = len(correlations) / run.fps
    return LaneOrder(float(np.mean(correlations)) if duration >= 1.0 else None, duration)
