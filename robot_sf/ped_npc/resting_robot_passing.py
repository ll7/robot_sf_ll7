"""How a walker goes on when a resting robot stands in the way or on the next waypoint.

The avoidance force pushes a walker sideways, but it cannot choose a side. Without this rule a
walker entered a gap narrower than its body, or tried to reach a waypoint under the robot, and
stood there until the episode ended. Measured walkers go around a standing person and on
(Moussaid et al. 2009, https://doi.org/10.1098/rspb.2009.0405, condition 2). They take the most
direct way that is free of obstacles (Moussaid et al. 2011,
https://doi.org/10.1073/pnas.1016507108, first rule).

The rule adds no number of its own. It uses the body radii, the prediction horizon, the clearance
margin of the avoidance force and the registered surface gap to a resting robot.
"""

from __future__ import annotations

from math import acos, asin, atan2, ceil, cos, dist, hypot, inf, pi, sin, sqrt
from typing import TYPE_CHECKING

import numba
import numpy as np
from pysocialforce.contact import sweep_hits_wall
from pysocialforce.kernel_cache import DISK_CACHE

from robot_sf.ped_npc.ped_robot_force import (
    TTC_CLEARANCE_MARGIN_M,
    TTC_HORIZON_S,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from robot_sf.common.types import Vec2D

PASSING_RULE = "free_side_around_resting_robot_v1"
#: Resolution of the wall test along the way around the robot. Chords drawn outside the arc in
#: steps of 5 degrees leave it by less than 1 mm.
_ARC_STEP_RAD = pi / 36.0
#: A body that touches a wall within rounding does not collide with it.
_TOUCH_M = 1e-6


@numba.njit(cache=DISK_CACHE)
def _straight_way_free(
    place: tuple[float, float], goal: tuple[float, float], walls: np.ndarray, body: float
) -> bool:
    """Return whether the walker's body clears every wall on the straight way."""
    for wall in walls:
        segment = (wall[0], wall[1], wall[2], wall[3])
        if sweep_hits_wall((place[0], place[1], goal[0], goal[1]), segment, body - _TOUCH_M):
            return False
    return True


@numba.njit(cache=DISK_CACHE)
def _way_round(
    place: tuple[float, float],
    goal: tuple[float, float],
    robot: tuple[float, float],
    reach: float,
    side: int,
    walls: np.ndarray,
    body: float,
) -> tuple[float, float]:
    """Return length and first heading of the shortest way around the robot on one side.

    The way is a tangent to the circle of radius ``reach`` around the robot, an arc and a tangent
    to the goal. A walker already inside the circle walks out of it at a right angle to the robot.
    ``side`` is 1 to pass with the robot on the right and -1 for the left.

    Returns:
        Length in metres and heading in radians. The length is infinite when a wall is closer to
        the way than the walker's body radius, up to the end of the arc.
    """
    distance = hypot(robot[0] - place[0], robot[1] - place[1])
    heading = atan2(robot[1] - place[1], robot[0] - place[0])
    heading += side * asin(min(1.0, reach / max(distance, 1e-9)))
    goal_distance = hypot(robot[0] - goal[0], robot[1] - goal[1])
    back = atan2(robot[1] - goal[1], robot[0] - goal[0])
    back -= side * asin(min(1.0, reach / max(goal_distance, 1e-9)))
    # Where the straight parts meet the circle, as angles seen from the robot.
    first = heading + side * (pi / 2 - acos(min(1.0, distance / reach)))
    last = back - side * (pi / 2 - acos(min(1.0, goal_distance / reach)))
    arc = (side * (first - last)) % (2 * pi)
    if arc > 1.5 * pi:  # rounding just below zero
        arc = 0.0
    count = ceil(arc / _ARC_STEP_RAD)
    outside = 1.0 / cos(0.5 * arc / count) if count else 1.0
    x, y = place
    length = 0.0
    for k in range(count + 1):
        angle = first - side * arc * (k / count if count else 0.0)
        radius = reach * (outside if 0 < k < count else 1.0)
        nx, ny = robot[0] + radius * cos(angle), robot[1] + radius * sin(angle)
        for wall in walls:
            segment = (wall[0], wall[1], wall[2], wall[3])
            if sweep_hits_wall((x, y, nx, ny), segment, body - _TOUCH_M):
                return inf, heading
        if k == 0:
            length = hypot(nx - x, ny - y)
        x, y = nx, ny
    return length + reach * arc + sqrt(abs(goal_distance**2 - reach**2)), heading


@numba.njit(cache=DISK_CACHE)
def _choose_way(
    place: tuple[float, float],
    goal: tuple[float, float],
    robot: tuple[float, float],
    bodies: float,
    preferred_gap: float,
    side: int,
    walls: np.ndarray,
    body: float,
) -> tuple[int, float, float]:
    """Choose the shorter way around the robot on which the body fits.

    A walker already on its way keeps its ``side`` while the body fits there.

    Returns:
        Side (1 with the robot on the right, -1 on the left, 0 without a way), the surface gap
        the walker aims for, and the heading.
    """
    left = _way_round(place, goal, robot, bodies, 1, walls, body)[0]
    right = _way_round(place, goal, robot, bodies, -1, walls, body)[0]
    if left == inf and right == inf:
        return 0, 0.0, 0.0
    if side == 0 or (left if side == 1 else right) == inf:
        # A tie goes to the right, as beside a standing person (Moussaid et al. 2009).
        side = 1 if left < right - _TOUCH_M else -1
    # Find how far out the way still clears the walls, then share the room evenly.
    low, high = 0.0, 2.0 * preferred_gap
    if _way_round(place, goal, robot, bodies + high, side, walls, body)[0] < inf:
        low = high
    else:
        for _ in range(8):  # to 3 mm
            middle = 0.5 * (low + high)
            if _way_round(place, goal, robot, bodies + middle, side, walls, body)[0] < inf:
                low = middle
            else:
                high = middle
    # A target closer to the robot than that stays reachable.
    gap = min(0.5 * low, hypot(robot[0] - goal[0], robot[1] - goal[1]) - bodies)
    return side, gap, _way_round(place, goal, robot, bodies + gap, side, walls, body)[1]


@numba.njit(cache=DISK_CACHE)
def _turn_towards_free_side(  # noqa: PLR0913
    directions: np.ndarray,
    sides: np.ndarray,
    positions: np.ndarray,
    goals: np.ndarray,
    speeds: np.ndarray,
    responds: np.ndarray,
    robots: np.ndarray,
    walls: np.ndarray,
    body: float,
    preferred_gap: float,
) -> None:
    """Replace the direction of each walker whose straight way meets a resting robot.

    ``sides`` holds the side each walker has chosen, or 0. A walker starts around the robot when
    its straight way comes closer than the clearance margin, and returns to the straight way
    when that way keeps the gap it aims for.
    """
    for i in range(positions.shape[0]):
        side, sides[i] = sides[i], 0
        px, py, gx, gy = positions[i, 0], positions[i, 1], goals[i, 0], goals[i, 1]
        distance = hypot(gx - px, gy - py)
        if distance == 0.0 or not responds[i]:
            continue
        ux, uy = (gx - px) / distance, (gy - py) / distance
        nearest, blocking = min(distance, TTC_HORIZON_S * speeds[i]), -1
        for j in range(robots.shape[0]):
            bodies = body + robots[j, 2]
            rx, ry = robots[j, 0] - px, robots[j, 1] - py
            ahead, beside = rx * ux + ry * uy, rx * uy - ry * ux
            gap = (
                TTC_CLEARANCE_MARGIN_M if side == 0 else max(TTC_CLEARANCE_MARGIN_M, preferred_gap)
            )
            if ahead <= 0.0 or abs(beside) >= bodies + gap:
                continue
            # No way around leads to a target under the robot.
            if hypot(robots[j, 0] - gx, robots[j, 1] - gy) <= bodies + TTC_CLEARANCE_MARGIN_M:
                continue
            contact = ahead - sqrt((bodies + gap) ** 2 - beside**2)
            if contact < nearest:
                nearest, blocking = contact, j
        if blocking < 0:
            continue
        bodies = body + robots[blocking, 2]
        side, gap, heading = _choose_way(
            (px, py),
            (gx, gy),
            (robots[blocking, 0], robots[blocking, 1]),
            bodies,
            preferred_gap,
            side,
            walls,
            body,
        )
        rx, ry = robots[blocking, 0] - px, robots[blocking, 1] - py
        # The way counts until the robot lies behind, also on its last straight part.
        sides[i] = side
        if side != 0 and abs(rx * uy - ry * ux) < bodies + gap:
            directions[i, 0], directions[i, 1] = cos(heading), sin(heading)


class RestingRobotPassing:
    """Lead walkers around resting robots and past waypoints that a robot occupies."""

    def __init__(
        self,
        sim,
        get_robots: Callable[[], np.ndarray],
        surface_gap: float,
        get_response: Callable[[], np.ndarray | None] | None = None,
    ) -> None:
        """Bind the live pedestrian state, walls and resting robots.

        Args:
            sim: Pedestrian simulator that owns the state and the wall segments.
            get_robots: Rows ``(x, y, radius)`` of the robots that walkers see at rest.
            surface_gap: Registered surface gap to a resting robot in metres.
            get_response: Optional response multiplier per walker. Zero switches the rule off.
        """
        self._sim = sim
        self._get_robots = get_robots
        self._surface_gap = float(surface_gap)
        self._get_response = get_response
        self._sides = np.zeros(0, dtype=np.int64)

    def clear(self) -> None:
        """Forget which side each walker chose in the previous episode."""
        self._sides = np.zeros(0, dtype=np.int64)

    def _walls(self) -> np.ndarray:
        walls = np.asarray(self._sim.get_raw_obstacles(), dtype=float)
        return np.ascontiguousarray(walls.reshape(-1, walls.shape[-1])[:, :4])

    def _responds(self) -> np.ndarray:
        count = self._sim.peds.size()
        response = None if self._get_response is None else self._get_response()
        if response is None or np.shape(response)[0] != count:
            return np.ones(count, dtype=np.bool_)
        return np.asarray(response, dtype=float) != 0.0

    def __call__(self, directions: np.ndarray) -> np.ndarray:
        """Return walking directions that lead around a resting robot in the way.

        Args:
            directions: Unit vectors from each walker to its target.

        Returns:
            The same array when no robot rests, otherwise a corrected copy.
        """
        robots = self._get_robots()
        if not len(robots):
            self.clear()
            return directions
        peds = self._sim.peds
        if len(self._sides) != peds.size():
            self._sides = np.zeros(peds.size(), dtype=np.int64)
        directions = np.array(directions, dtype=float)
        _turn_towards_free_side(
            directions,
            self._sides,
            np.ascontiguousarray(peds.pos()),
            np.ascontiguousarray(peds.goal()),
            np.asarray(peds.desired_speeds, dtype=float),
            self._responds(),
            robots,
            self._walls(),
            float(peds.agent_radius),
            self._surface_gap,
        )
        return directions

    def distance_to_occupied_waypoint(
        self, row: int, waypoint: Vec2D, following: Vec2D, arrival_radius: float
    ) -> float:
        """Return how far the walker is from the stop that replaces an occupied waypoint.

        A walker keeps the registered gap to the robot. A waypoint whose whole arrival circle lies
        closer than that cannot be reached, so the walk to it ends at the gap.

        Returns:
            Distance in metres, zero inside the gap. It is infinite when no resting robot occupies
            the waypoint or when a wall lies between the walker and the following waypoint.
        """
        body = float(self._sim.peds.agent_radius)
        place = self._sim.peds.pos()[row]
        remaining = inf
        for x, y, radius in self._get_robots():
            closest = body + radius + self._surface_gap
            if dist((x, y), waypoint) + arrival_radius < closest:
                remaining = min(remaining, max(0.0, dist((x, y), place) - closest))
        if remaining == inf or not self._responds()[row]:
            return inf
        free = _straight_way_free(
            (place[0], place[1]), (float(following[0]), float(following[1])), self._walls(), body
        )
        return remaining if free else inf
