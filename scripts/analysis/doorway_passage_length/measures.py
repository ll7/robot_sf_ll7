"""Measure passage events offline from opt-in simulation traces."""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import pairwise
from math import hypot, inf
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from collections.abc import Iterator

WALL_CENTER_X_M = 22.0
GAP_LOW_Y_M = 12.240171
GAP_HIGH_Y_M = 15.537233
WAIT_DISTANCE_M = 1.0
WAIT_SPEED_M_S = 0.1
# Factory traces use stable simulator slots, which can teleport when a pedestrian respawns.
# This bound exceeds the configured robot and walking speeds.
MAX_CONTINUOUS_SPEED_M_S = 10.0
EPS = 1e-9

type Position = tuple[float, float]
type Sample = tuple[float, Position]
type Bounds = tuple[float, float, float, float]
type Side = Literal["left", "right"]
type Clearer = Literal["robot", "pedestrian", "tie", "neither"]


@dataclass
class _Visit:
    start_s: float
    end_s: float
    entry: Side | None
    exit: Side | None


@dataclass(frozen=True)
class Overlap:
    """One pair of robot and pedestrian visits with positive shared passage time."""

    pedestrian: str
    start_s: float
    end_s: float
    first_clearer: Clearer


@dataclass
class PassageReport:
    """Measurements for agents and overlapping passage visits in one episode."""

    waiting_s: dict[str, float] = field(default_factory=dict)
    robot_backed_out: bool = False
    robot_entered: bool = False
    overlaps: list[Overlap] = field(default_factory=list)


def _clip(start: Position, end: Position, box: Bounds) -> tuple[float, float] | None:
    """Return the portion of a straight step inside an axis-aligned rectangle."""
    first, last = 0.0, 1.0
    for before, after, low, high in zip(start, end, box[:2], box[2:], strict=True):
        delta = after - before
        if delta == 0:
            if not low <= before <= high:
                return None
            continue
        crossings = sorted(((low - before) / delta, (high - before) / delta))
        first = max(first, crossings[0])
        last = min(last, crossings[1])
        if first > last:
            return None
    return first, last


def _tracks(trace: dict) -> dict[str, list[Sample]]:
    tracks: dict[str, list[Sample]] = {}
    frames = [{"time_s": 0.0, **trace["reset"]}, *trace["steps"]]
    for frame in frames:
        positions = {"robot": frame["robot"]["position"]}
        positions.update(
            {f"pedestrian:{actor['id']}": actor["position"] for actor in frame["pedestrians"]}
        )
        for name, pos in positions.items():
            tracks.setdefault(name, []).append((frame["time_s"], tuple(pos)))
    return tracks


def _entry_band(passage: Bounds, *, from_right: bool) -> Bounds:
    left, low, right, high = passage
    if from_right:
        return right, low, right + WAIT_DISTANCE_M, high
    return left - WAIT_DISTANCE_M, low, left, high


def _continuous_steps(
    samples: list[Sample], dt: float
) -> Iterator[tuple[float, float, Position, Position, float]]:
    for (before, start), (after, end) in pairwise(samples):
        duration = after - before
        distance = hypot(end[0] - start[0], end[1] - start[1])
        if 0 < duration <= dt + EPS and distance <= MAX_CONTINUOUS_SPEED_M_S * duration:
            yield before, duration, start, end, distance


def _interior_interval(
    start: Position, end: Position, passage: Bounds
) -> tuple[float, float] | None:
    clipped = _clip(start, end, passage)
    if clipped is None or clipped[1] <= clipped[0]:
        return None
    mid = (clipped[0] + clipped[1]) / 2
    x = start[0] + mid * (end[0] - start[0])
    y = start[1] + mid * (end[1] - start[1])
    if passage[0] < x < passage[2] and passage[1] < y < passage[3]:
        return clipped
    return None


def _waiting(samples: list[Sample], dt: float, passage: Bounds, entry: Bounds) -> float | None:
    """Accumulate slow time on the approach before the first passage occupancy."""
    reached = any(_clip(pos, pos, entry) or _clip(pos, pos, passage) for _, pos in samples)
    waiting = 0.0
    for _, duration, start, end, distance in _continuous_steps(samples, dt):
        approach = _clip(start, end, entry)
        inside = _interior_interval(start, end, passage)
        reached |= approach is not None or inside is not None
        if approach is not None and distance < WAIT_SPEED_M_S * duration:
            wait_start, wait_end = approach
            if inside is not None:
                wait_end = min(wait_end, inside[0])
            waiting += duration * max(0.0, wait_end - wait_start)
        if inside is not None:
            break
    return waiting if reached else None


def _side_at(x: float, passage: Bounds) -> Side | None:
    if abs(x - passage[0]) <= EPS:
        return "left"
    if abs(x - passage[2]) <= EPS:
        return "right"
    return None


def _visits(samples: list[Sample], dt: float, passage: Bounds) -> list[_Visit]:
    visits: list[_Visit] = []
    for before, duration, start, end, _ in _continuous_steps(samples, dt):
        interval = _interior_interval(start, end, passage)
        if interval is None:
            continue
        first, last = interval
        offset = end[0] - start[0]
        visit = _Visit(
            start_s=before + duration * first,
            end_s=before + duration * last,
            entry=_side_at(start[0] + first * offset, passage),
            exit=_side_at(start[0] + last * offset, passage),
        )
        if visits and abs(visit.start_s - visits[-1].end_s) <= EPS:
            visits[-1].end_s = visit.end_s
            visits[-1].exit = visit.exit
        else:
            visits.append(visit)
    return visits


def _far_exit(visit: _Visit, nominal_entry: Side) -> float:
    return visit.end_s if visit.exit and visit.exit != (visit.entry or nominal_entry) else inf


def _first_clearer(robot: _Visit, pedestrian: _Visit) -> Clearer:
    robot_time = _far_exit(robot, "right")
    ped_time = _far_exit(pedestrian, "left")
    if robot_time == ped_time == inf:
        return "neither"
    if abs(robot_time - ped_time) <= EPS:
        return "tie"
    return "robot" if robot_time < ped_time else "pedestrian"


def measure_passage(trace: dict, *, length_m: float) -> PassageReport:
    """Measure approach waits, robot back-outs and the order of far-edge exits."""
    left = WALL_CENTER_X_M - length_m / 2
    right = WALL_CENTER_X_M + length_m / 2
    passage = left, GAP_LOW_Y_M, right, GAP_HIGH_Y_M
    report = PassageReport()
    tracks = _tracks(trace)
    robot_visits = _visits(tracks["robot"], trace["dt"], passage)
    for actor, samples in tracks.items():
        entry = _entry_band(passage, from_right=actor == "robot")
        waiting = _waiting(samples, trace["dt"], passage, entry)
        if waiting is not None:
            report.waiting_s[actor] = waiting
        if actor != "robot":
            for pedestrian in _visits(samples, trace["dt"], passage):
                for robot in robot_visits:
                    start = max(robot.start_s, pedestrian.start_s)
                    end = min(robot.end_s, pedestrian.end_s)
                    if end - start > EPS:
                        report.overlaps.append(
                            Overlap(actor, start, end, _first_clearer(robot, pedestrian))
                        )
    report.robot_entered = any(visit.entry is not None for visit in robot_visits)
    report.robot_backed_out = any(
        visit.entry is not None and visit.entry == visit.exit for visit in robot_visits
    )
    return report
