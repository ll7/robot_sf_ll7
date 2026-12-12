"""Measure passive safety diagnostics independently of the collision outcome."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from robot_sf.ped_npc.ped_robot_force import ROBOT_REST_SPEED_M_S, ttc_robot_force_register

if TYPE_CHECKING:
    from robot_sf.benchmark.types import FirstPedestrianContact


# The one rest speed of the system: below it the simulator gives the robot its stopped-robot
# disc and attribution calls a contact passive. Kept under this name for importers.
REST_SPEED_M_S = ROBOT_REST_SPEED_M_S


@dataclass(frozen=True, slots=True)
class _RestFrame:
    index: int
    robot_position: np.ndarray
    pedestrian_positions: np.ndarray
    pedestrian_velocities: np.ndarray | None


def _pedestrian_speed(velocities: np.ndarray | None, slot: int | None) -> float | None:
    """Return the pedestrian's speed when the selected slot has a velocity sample."""
    if slot is None or velocities is None or not 0 <= slot < len(velocities):
        return None
    speed = float(np.linalg.norm(velocities[slot]))
    return speed if math.isfinite(speed) else None


class ContactAttribution:
    """Keep the recent robot speeds and the first frame of the current stop."""

    def __init__(self, dt: float) -> None:
        """Start a record for an episode with time step ``dt`` in seconds."""
        self.dt = dt
        self.result: FirstPedestrianContact | None = None
        self._speeds: deque[float | None] = deque(maxlen=math.ceil(1.0 / dt) + 1)
        self._index = -1
        self._rest: _RestFrame | None = None
        self._pedestrian_velocities: np.ndarray | None = None
        self._respawned_since_rest: set[str] = set()

    def sample(
        self,
        robot_speed: float | None,
        robot_position: np.ndarray,
        pedestrian_positions: np.ndarray,
        pedestrian_velocities: np.ndarray | None,
    ) -> None:
        """Observe reset or a post-step frame with positions owned by the runner."""
        self._index += 1
        self._speeds.append(robot_speed)
        self._pedestrian_velocities = pedestrian_velocities
        if robot_speed is None or robot_speed >= REST_SPEED_M_S:
            self._rest = None
            self._respawned_since_rest.clear()
        elif self._rest is None:
            self._rest = _RestFrame(
                self._index, robot_position, pedestrian_positions, pedestrian_velocities
            )

    def observe_respawns(self, slots: set[str]) -> None:
        """Invalidate stop-frame evidence for pedestrians respawned after that frame."""
        if self._rest is not None and self._rest.index < self._index:
            self._respawned_since_rest.update(slots)

    def record(self, partner: str | None, contact_distance: float) -> None:
        """Record the selected contact using the sum of the two collision radii."""
        slot = int(partner) if partner is not None else None
        speed = self._speeds[-1]
        self.result = {
            "classification": "active" if speed is not None else None,
            "robot_speed_at_contact_m_s": speed,
            "robot_rest_duration_s": 0.0 if speed is not None else None,
            "robot_deceleration_last_1s_m_s2": self._deceleration(),
            "pedestrian_speed_at_contact_m_s": _pedestrian_speed(self._pedestrian_velocities, slot),
            "pedestrian_speed_at_robot_stop_m_s": None,
        }
        rest = self._rest
        if rest is None:
            return
        self.result["classification"] = "passive"
        self.result["robot_rest_duration_s"] = (self._index - rest.index) * self.dt
        if slot is None or partner in self._respawned_since_rest:
            return
        speed_at_stop = _pedestrian_speed(rest.pedestrian_velocities, slot)
        self.result["pedestrian_speed_at_robot_stop_m_s"] = speed_at_stop
        if speed_at_stop is None or slot >= len(rest.pedestrian_positions):
            return
        clearance = float(np.linalg.norm(rest.pedestrian_positions[slot] - rest.robot_position))
        clearance -= contact_distance
        # Match the projection's pedestrian braking limit (Parisi et al., 2016, Table II).
        braking_limit = ttc_robot_force_register()["stopped_robot_max_deceleration_m_s2"]
        if math.isfinite(clearance) and speed_at_stop**2 / (2 * braking_limit) < clearance:
            self.result["classification"] = "passive_friendly"

    def _deceleration(self) -> float | None:
        """Return mean speed loss over one second or the available interval since reset."""
        last_index = len(self._speeds) - 1
        window_steps = min(last_index, 1.0 / self.dt)
        start = last_index - window_steps
        start_floor = math.floor(start)
        before, after = self._speeds[start_floor], self._speeds[math.ceil(start)]
        end = self._speeds[-1]
        if not window_steps or before is None or after is None or end is None:
            return None
        start_speed = before + (start - start_floor) * (after - before)
        return (start_speed - end) / (window_steps * self.dt)
