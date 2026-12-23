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
from pysocialforce.contact import slide_along_touched_walls, sweep_hits_wall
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
#: Marks a straight way that a wall cuts, until a way past one of its corners is found.
_BLOCKED_M = 1e6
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
def _arc_free(
    centre: tuple[float, float],
    radius: float,
    start: float,
    turn: float,
    walls: np.ndarray,
    body: float,
) -> bool:
    """Return whether the body clears every wall on an arc, tested on chords just outside it."""
    count = ceil(abs(turn) / _ARC_STEP_RAD)
    if count == 0:
        return True
    outside = radius / cos(0.5 * turn / count)
    x, y = centre[0] + radius * cos(start), centre[1] + radius * sin(start)
    for k in range(count + 1):  # each chord touches the arc and stays outside it
        angle = start + turn * min(k + 0.5, count) / count
        reach = outside if k < count else radius
        nx, ny = centre[0] + reach * cos(angle), centre[1] + reach * sin(angle)
        if not _straight_way_free((x, y), (nx, ny), walls, body):
            return False
        x, y = nx, ny
    return True


@numba.njit(cache=DISK_CACHE)
def _around_corner(
    place: tuple[float, float],
    corner: tuple[float, float],
    robot: tuple[float, float],
    reach: float,
    side: int,
    walls: np.ndarray,
    body: float,
) -> tuple[float, float, float]:
    """Lead the way past one wall corner that lies between the walker and the robot's circle.

    The body turns around the corner at contact distance and then crosses over to the circle, so
    corner and robot lie on different sides of the walker.

    Returns:
        Length up to the circle, first heading, and heading at the circle. The length is infinite
        when the body does not fit between corner and robot or another wall is in the way.
    """
    near = hypot(corner[0] - place[0], corner[1] - place[1])
    room = hypot(robot[0] - corner[0], robot[1] - corner[1])
    if near < body - _TOUCH_M or room < body + reach:
        return inf, 0.0, 0.0
    start = atan2(corner[1] - place[1], corner[0] - place[0])
    start -= side * asin(min(1.0, body / near))
    end = atan2(robot[1] - corner[1], robot[0] - corner[0]) + side * asin((body + reach) / room)
    turn = (side * (end - start)) % (2 * pi)
    if turn > pi:  # the corner is not on the way
        return inf, 0.0, 0.0
    entry = (corner[0] + side * body * sin(start), corner[1] - side * body * cos(start))
    leave = (corner[0] + side * body * sin(end), corner[1] - side * body * cos(end))
    meet = (robot[0] - side * reach * sin(end), robot[1] + side * reach * cos(end))
    if not (
        _straight_way_free(place, entry, walls, body)
        and _arc_free(corner, body, start - side * pi / 2, side * turn, walls, body)
        and _straight_way_free(leave, meet, walls, body)
    ):
        return inf, 0.0, 0.0
    length = hypot(entry[0] - place[0], entry[1] - place[1]) + body * turn
    return length + hypot(meet[0] - leave[0], meet[1] - leave[1]), start, end


@numba.njit(cache=DISK_CACHE)
def _way_to_circle(
    place: tuple[float, float],
    robot: tuple[float, float],
    reach: float,
    side: int,
    walls: np.ndarray,
    body: float,
) -> tuple[float, float, float]:
    """Return length, first heading and angle at which the way meets the circle around the robot.

    The way is straight, or leads past one corner of a wall that cuts the straight way. A walker
    already inside the circle walks out of it at a right angle to the robot.
    """
    distance = hypot(robot[0] - place[0], robot[1] - place[1])
    heading = atan2(robot[1] - place[1], robot[0] - place[0])
    heading += side * asin(min(1.0, reach / max(distance, 1e-9)))
    first = heading + side * (pi / 2 - acos(min(1.0, distance / reach)))
    meet = (robot[0] + reach * cos(first), robot[1] + reach * sin(first))
    best, best_heading, best_first = inf, heading, first
    for wall in walls:
        segment = (wall[0], wall[1], wall[2], wall[3])
        if not sweep_hits_wall((*place, *meet), segment, body - _TOUCH_M):
            continue
        if distance < reach:
            return inf, heading, first
        best = min(best, _BLOCKED_M)
        for corner in ((wall[0], wall[1]), (wall[2], wall[3])):
            length, start, end = _around_corner(place, corner, robot, reach, side, walls, body)
            if length < best:
                best, best_heading, best_first = length, start, end + side * pi / 2
    if best == inf:
        return hypot(meet[0] - place[0], meet[1] - place[1]), heading, first
    return (inf if best == _BLOCKED_M else best), best_heading, best_first


@numba.njit(cache=DISK_CACHE)
def _way_round(
    place: tuple[float, float],
    goal: tuple[float, float],
    robot: tuple[float, float],
    reach: float,
    side: int,
    walls: np.ndarray,
    body: float,
    to_goal: bool = False,
) -> tuple[float, float]:
    """Return length and first heading of the shortest way around the robot on one side.

    The way leads to the circle of radius ``reach`` around the robot, along an arc and on a tangent
    to the goal. ``side`` is 1 to pass with the robot on the right and -1 for the left.

    Returns:
        Length in metres and heading in radians. The length is infinite when a wall is closer to
        the way than the walker's body radius, up to the end of the arc or, with ``to_goal``, up to
        the goal.
    """
    length, heading, first = _way_to_circle(place, robot, reach, side, walls, body)
    if length == inf:
        return inf, heading
    goal_distance = hypot(robot[0] - goal[0], robot[1] - goal[1])
    back = atan2(robot[1] - goal[1], robot[0] - goal[0])
    back -= side * asin(min(1.0, reach / max(goal_distance, 1e-9)))
    # Where the last straight part leaves the circle, as an angle seen from the robot.
    last = back - side * (pi / 2 - acos(min(1.0, goal_distance / reach)))
    arc = (side * (first - last)) % (2 * pi)
    if arc > 1.5 * pi:  # rounding just below zero, or the goal comes into view before the circle
        arc = 0.0
    if not _arc_free(robot, reach, first, -side * arc, walls, body):
        return inf, heading
    last = first - side * arc
    leave = (robot[0] + reach * cos(last), robot[1] + reach * sin(last))
    if to_goal and not _straight_way_free(leave, goal, walls, body):
        return inf, heading
    return length + reach * arc + sqrt(abs(goal_distance**2 - reach**2)), heading


@numba.njit(cache=DISK_CACHE)
def _way_onward_free(
    place: tuple[float, float],
    goal: tuple[float, float],
    robot: tuple[float, float],
    reach: float,
    walls: np.ndarray,
    body: float,
) -> bool:
    """Return whether the body can go to the goal, straight or around the robot."""
    return (
        _straight_way_free(place, goal, walls, body)
        or _way_round(place, goal, robot, reach, 1, walls, body, True)[0] < inf
        or _way_round(place, goal, robot, reach, -1, walls, body, True)[0] < inf
    )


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
def _blocking_robot(
    place: tuple[float, float],
    goal: tuple[float, float],
    ahead: tuple[float, float],
    horizon: float,
    robots: np.ndarray,
    body: float,
    wanted_gap: float,
) -> int:
    """Return the first resting robot closer than the wanted gap to the way ahead, or -1."""
    nearest, blocking = horizon, -1
    for j in range(robots.shape[0]):
        bodies = body + robots[j, 2]
        room = hypot(robots[j, 0] - goal[0], robots[j, 1] - goal[1]) - bodies
        # No way around leads to a target under the robot.
        if room <= TTC_CLEARANCE_MARGIN_M:
            continue
        reach = bodies + min(wanted_gap, room)  # the target may lie closer than the wanted gap
        rx, ry = robots[j, 0] - place[0], robots[j, 1] - place[1]
        along, beside = rx * ahead[0] + ry * ahead[1], rx * ahead[1] - ry * ahead[0]
        if along <= 0.0 or abs(beside) >= reach:
            continue
        contact = along - sqrt(reach**2 - beside**2)
        if contact < nearest:
            nearest, blocking = contact, j
    return blocking


@numba.njit(cache=DISK_CACHE)
def _turn_towards_free_side(  # noqa: PLR0913
    directions: np.ndarray,
    sides: np.ndarray,
    gaps: np.ndarray,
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
    when that way keeps the gap it aims for. ``gaps`` receives the surface gap that each walker
    keeps to a resting robot: the one its way leaves, or the preferred one.
    """
    for i in range(positions.shape[0]):
        side, sides[i], gaps[i] = sides[i], 0, preferred_gap
        place, goal = (positions[i, 0], positions[i, 1]), (goals[i, 0], goals[i, 1])
        distance = hypot(goal[0] - place[0], goal[1] - place[1])
        if distance == 0.0 or not responds[i]:
            continue
        ux, uy = (goal[0] - place[0]) / distance, (goal[1] - place[1]) / distance
        # Towards a goal behind the wall it touches, the walker moves along that wall.
        ux, uy = slide_along_touched_walls(*place, ux, uy, walls, body)
        speed = hypot(ux, uy)
        if speed < _TOUCH_M:
            continue
        ux, uy = ux / speed, uy / speed
        wanted_gap = TTC_CLEARANCE_MARGIN_M
        if side != 0:
            wanted_gap = max(wanted_gap, preferred_gap)
        horizon = min(distance, TTC_HORIZON_S * speeds[i])
        blocking = _blocking_robot(place, goal, (ux, uy), horizon, robots, body, wanted_gap)
        if blocking < 0:
            continue
        robot = (robots[blocking, 0], robots[blocking, 1])
        bodies = body + robots[blocking, 2]
        side, gap, heading = _choose_way(
            place, goal, robot, bodies, preferred_gap, side, walls, body
        )
        # The way counts until the robot lies behind, also on its last straight part.
        sides[i] = side
        if side != 0:
            gaps[i] = gap
        beside = (robot[0] - place[0]) * uy - (robot[1] - place[1]) * ux
        if side != 0 and abs(beside) < bodies + gap:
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
        self._gaps = np.zeros(0)

    def clear(self) -> None:
        """Forget which side each walker chose in the previous episode."""
        self._sides = np.zeros(0, dtype=np.int64)
        self._gaps = np.zeros(0)

    def forget_side(self, row: int) -> bool:
        """Clear the side one walker has chosen. For counter-experiments only.

        Returns:
            Whether the walker had chosen a side.
        """
        if row >= len(self._sides) or self._sides[row] == 0:
            return False
        self._sides[row] = 0
        return True

    def surface_gaps(self) -> np.ndarray:
        """Return the gap that each walker keeps to a resting robot, in metres.

        It is the registered gap, or less on a way around the robot that leaves less room.
        """
        if len(self._gaps) != self._sim.peds.size():
            return np.full(self._sim.peds.size(), self._surface_gap)
        return self._gaps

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
        self._gaps = np.full(peds.size(), self._surface_gap)
        directions = np.array(directions, dtype=float)
        _turn_towards_free_side(
            directions,
            self._sides,
            self._gaps,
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
            the waypoint, or when walls close the way to the following waypoint, straight or around the
            robot.
        """
        body = float(self._sim.peds.agent_radius)
        x, y = (float(value) for value in self._sim.peds.pos()[row])
        goal, walls = (float(following[0]), float(following[1])), self._walls()
        remaining = inf
        if not self._responds()[row]:
            return remaining
        for *robot, radius in self._get_robots().tolist():
            closest = body + radius + self._surface_gap
            if dist(robot, waypoint) + arrival_radius < closest and _way_onward_free(
                (x, y), goal, (robot[0], robot[1]), body + radius, walls, body
            ):
                remaining = min(remaining, max(0.0, dist(robot, (x, y)) - closest))
        return remaining
