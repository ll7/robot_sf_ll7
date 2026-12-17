"""Reachable forward commands for adapted ORCA on the differential drive.

Use the plant's own midpoint odometry for each control interval. Test the
relative segment between consecutive poses, including the queued prefix and
a full braking tail. Observed pedestrians keep their measured velocity.
"""

from dataclasses import dataclass, replace
from math import atan2, cos, sin

from robot_sf.robot.action_adapters import unicycle_velocity_target_to_acceleration
from robot_sf.robot.differential_drive import DifferentialDriveMotion, DifferentialDriveState

Pair = tuple[float, float]
# A velocity tolerance for the native float32 lines, separate from geometric margins.
_LINE_EPS = 1e-6


def _distance_sq(x: float, y: float, dx: float, dy: float) -> float:
    """Return squared distance from the origin to a segment with the given increment."""
    length_sq = dx * dx + dy * dy
    t = min(1.0, max(0.0, -(x * dx + y * dy) / length_sq)) if length_sq else 0.0
    return (x + t * dx) ** 2 + (y + t * dy) ** 2


@dataclass(frozen=True)
class Sweep:
    """Observed discs and the same inflated grid squares sent to the native solver."""

    people: list[tuple[float, float, float, float, float]]
    walls: list[tuple[float, float, float]]
    radius: float

    def clear(self, start: Pair, end: Pair, time: float, dt: float) -> bool:
        """Check the whole relative segment, including contacts between sample times.

        Returns:
            True if the drive clears all observed discs and inflated squares.
        """
        x, y = start
        dx, dy = end[0] - x, end[1] - y
        for px, py, vx, vy, clearance in self.people:
            if (
                _distance_sq(x - px - time * vx, y - py - time * vy, dx - dt * vx, dy - dt * vy)
                <= clearance**2
            ):
                return False
        for wx, wy, half in self.walls:
            # The square already includes the wall margin. Expand only by the body.
            limit = half + self.radius
            if abs(x - wx) > limit + abs(dx) or abs(y - wy) > limit + abs(dy):
                continue
            if _crosses_box(x - wx, y - wy, dx, dy, limit):
                return False
        return True


def _crosses_box(x: float, y: float, dx: float, dy: float, half: float) -> bool:
    """Intersect a segment with both slabs of a conservatively expanded square.

    Returns:
        True if the two intersection intervals overlap within the segment.
    """
    lo, hi = 0.0, 1.0
    for start, delta in ((x, dx), (y, dy)):
        if delta == 0:
            if abs(start) > half:
                return False
            continue
        a, b = (-half - start) / delta, (half - start) / delta
        lo, hi = max(lo, min(a, b)), min(hi, max(a, b))
    return lo <= hi


@dataclass
class DriveWindow:
    """A snapshot of the actuation state after the known command queue."""

    motion: DifferentialDriveMotion
    state: DifferentialDriveState
    dt: float
    sweep: Sweep
    elapsed: float = 0.0
    prefix_clear: bool = True

    def _step(self, state: DifferentialDriveState, target: Pair, time: float) -> bool:
        start = state.pose[0]
        action = unicycle_velocity_target_to_acceleration(
            target, state.velocity, self.dt, drive=self.motion.config
        )
        self.motion.move(state, (float(action[0]), float(action[1])), self.dt)
        return self.sweep.clear(start, state.pose[0], time, self.dt)

    def advance_queue(self, queue: tuple[Pair, ...]) -> None:
        """Project all queued setpoints even if a contact is already inevitable."""
        for target in queue:
            if not self._step(self.state, target, self.elapsed):
                self.prefix_clear = False
            self.elapsed += self.dt

    def _can_stop(self, target: Pair) -> bool:
        state = replace(self.state)
        if not self._step(state, target, self.elapsed):
            return False
        time = self.elapsed + self.dt
        while abs(state.velocity[0]) > 1e-9:
            if not self._step(state, (0.0, 0.0), time):
                return False
            time += self.dt
        return True

    def choose(
        self,
        requested: Pair,
        planes: list[tuple[float, float, float]],
        speed_cap: float,
        turn_cap: float,
        gain: float,
    ) -> tuple[Pair, bool]:
        """Minimize velocity error over reachable samples, then absolute turn.

        For each turn the final heading is independent of translation. Intersect
        that ray with all ORCA half-planes and sample from the nearest speed
        down to the slowest admissible one. At rest turn toward the request.

        Returns:
            The setpoint and whether a checked candidate was available.
        """
        drive = self.motion.config
        v, omega = self.state.velocity
        heading = self.state.pose[1]
        lower = max(0.0, v - self.dt * drive.max_linear_decel)
        upper = min(speed_cap, drive.max_linear_speed, v + self.dt * drive.max_linear_accel)
        limit = min(turn_cap, drive.max_angular_speed)
        delta = self.dt * drive.max_angular_accel
        left, right = max(-limit, omega - delta), min(limit, omega + delta)
        vx, vy = requested
        error = atan2(vy * cos(heading) - vx * sin(heading), vx * cos(heading) + vy * sin(heading))
        align = min(right, max(left, gain * error)) if vx or vy else min(right, max(left, 0.0))
        brake = (lower, align)
        if not self.prefix_clear or lower > upper:
            return brake, False
        turns = {left, right, align, (left + right) / 2, min(right, max(left, 0.0))}
        candidates = []
        for turn in turns:
            angle = heading + (omega + turn) * self.dt / 2
            ux, uy = cos(angle), sin(angle)
            lo, hi = _speed_interval(planes, ux, uy, lower, upper)
            if lo > hi:
                continue
            nearest = min(hi, max(lo, vx * ux + vy * uy))
            for fraction in (1.0, 0.75, 0.5, 0.25, 0.0):
                speed = lo + fraction * (nearest - lo)
                cost = (speed * ux - vx) ** 2 + (speed * uy - vy) ** 2
                candidates.append((cost, abs(turn), speed, turn))
                if nearest == lo:
                    break
        for _, _, speed, turn in sorted(candidates):
            command = (speed, turn if speed else align)
            if self._can_stop(command):
                return command, True
        return brake, False


def _speed_interval(planes, ux, uy, lo, hi) -> Pair:
    """Clip the speed interval by n dot (speed * heading) >= offset.

    Returns:
        Lower and upper bounds, inverted if the ray is infeasible.
    """
    for nx, ny, offset in planes:
        slope = nx * ux + ny * uy
        if slope > 0:
            lo = max(lo, (offset - _LINE_EPS) / slope)
        elif slope < 0:
            hi = min(hi, (offset - _LINE_EPS) / slope)
        elif offset > _LINE_EPS:
            return 1.0, 0.0
    return lo, hi
