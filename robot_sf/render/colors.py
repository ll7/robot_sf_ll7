"""Display roles shared by raster, plot and web renderers. No GUI imports."""

from __future__ import annotations

import re
from itertools import pairwise
from math import hypot
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator

ROBOT = (31, 95, 168)
PEDESTRIAN = (217, 120, 26)
WALL = (43, 43, 43)
WHITE = (255, 255, 255)
GRAY = (115, 115, 115)
LIGHT_GRAY = (200, 200, 200)

ROBOT_DASH = (5, 2)
PEDESTRIAN_DASH = (2, 1.5)


def body_fill(color: tuple[int, ...]) -> tuple[int, int, int]:
    """Return the body and start fill by mixing the outline with white."""
    weight = 0.38 if color == PEDESTRIAN else 0.28
    red, green, blue = (round(w + (c - w) * weight) for c, w in zip(color[:3], WHITE, strict=True))
    return red, green, blue


ROBOT_FILL = body_fill(ROBOT)
PEDESTRIAN_FILL = body_fill(PEDESTRIAN)
ROBOT_FILL_HEX = "#" + bytes(ROBOT_FILL).hex()
PEDESTRIAN_FILL_HEX = "#" + bytes(PEDESTRIAN_FILL).hex()

# Default occupancy overlays use half opacity over the scene background.
GRID_WALL = tuple((w + c) // 2 for w, c in zip(WHITE, WALL, strict=True))
GRID_PEDESTRIAN = tuple((w + c) // 2 for w, c in zip(WHITE, PEDESTRIAN, strict=True))

ROBOT_HEX = "#" + bytes(ROBOT).hex()
PEDESTRIAN_HEX = "#" + bytes(PEDESTRIAN).hex()
WALL_HEX = "#" + bytes(WALL).hex()
WHITE_HEX = "#" + bytes(WHITE).hex()
GRAY_HEX = "#" + bytes(GRAY).hex()
LIGHT_GRAY_HEX = "#" + bytes(LIGHT_GRAY).hex()

WEB_COLORS = {
    "robot": ROBOT_HEX,
    "robotFill": ROBOT_FILL_HEX,
    "pedestrianFill": PEDESTRIAN_FILL_HEX,
    "pedestrian": PEDESTRIAN_HEX,
    "wall": WALL_HEX,
    "gray": GRAY_HEX,
    "background": WHITE_HEX,
}

# Frozen for old recordings and image observations, independent of display roles.
LEGACY_COLORS: dict[str, tuple[int, ...]] = {
    "background": (255, 255, 255),
    "grid": (200, 200, 200),
    "obstacle": (20, 30, 20, 128),
    "ped_spawn_zone": (255, 204, 203),
    "ped_goal_zone": (144, 238, 144),
    "pedestrian": (255, 50, 50),
    "ego_ped": (108, 70, 117),
    "ego_ped_action": (108, 70, 117),
    "ped_route": (0, 0, 255),
    "robot_route": (30, 30, 255),
    "robot": (0, 0, 200),
    "robot_action": (65, 105, 225),
    "robot_speed": (65, 105, 225),
    "robot_accel": (255, 215, 0),
    "robot_rotation": (255, 165, 0),
    "pedestrian_action": (255, 50, 50),
    "pedestrian_speed": (255, 50, 50),
    "robot_goal": (0, 204, 102),
    "lidar": (238, 160, 238, 128),
    "grid_obstacle": (255, 255, 0),
    "grid_pedestrian": (255, 0, 0),
    "planned_path": (0, 180, 0),
    "waypoint": (0, 120, 0),
    "robot_trail": (0, 100, 255),
    "ped_trail": (255, 100, 100),
    "ego_ped_trail": (200, 0, 200),
}

# The roles that color overrides could change before the shared palette. Overrides of these
# roles are part of the image observation. Later roles only change the display.
SENSOR_OVERRIDE_ROLES = (
    "background",
    "obstacle",
    "robot",
    "robot_action",
    "pedestrian",
    "pedestrian_action",
    "ego_ped",
    "robot_goal",
    "robot_route",
    "ped_route",
    "ped_spawn_zone",
    "ped_goal_zone",
)


def sensor_colors(overrides: dict[str, tuple[int, ...]] | None) -> dict[str, tuple[int, ...]]:
    """Return the original colors with the overrides that belong to image observations."""
    custom = overrides or {}
    return LEGACY_COLORS | {role: custom[role] for role in SENSOR_OVERRIDE_ROLES if role in custom}


def contact(target: str) -> str:
    """Return the touched object's color. Keep unspecified contacts neutral."""
    words = set(re.findall("[a-z]+", target.lower()))
    if words & {"ped", "pedestrian", "pedestrians", "person", "human"}:
        return PEDESTRIAN_HEX
    if words & {"wall", "obstacle", "static", "boundary"}:
        return WALL_HEX
    return GRAY_HEX


Point = tuple[float, float]


def dashes(
    points: Iterable[Point], length: float = 10, gap: float = 4
) -> Iterator[tuple[Point, Point]]:
    """Yield visible segments, carrying dash phase across short polyline edges."""
    if length <= 0 or gap <= 0:
        raise ValueError("Dash length and gap must be positive")
    phase = 0.0
    for (x, y), (end_x, end_y) in pairwise(points):
        dx, dy = end_x - x, end_y - y
        distance = hypot(dx, dy)
        offset = 0.0
        while offset < distance:
            boundary = length if phase < length else length + gap
            step = min(boundary - phase, distance - offset)
            if phase < length:
                start, end = offset / distance, (offset + step) / distance
                yield (x + dx * start, y + dy * start), (x + dx * end, y + dy * end)
            offset += step
            phase = (phase + step) % (length + gap)


def matches(pixel: tuple[int, int, int], role: tuple[int, int, int], tolerance: int = 30) -> bool:
    """Return whether a compressed video pixel is close to a display role."""
    return all(abs(a - b) <= tolerance for a, b in zip(pixel, role, strict=True))
