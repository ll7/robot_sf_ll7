"""Robot-centered wall distances computed from the prior static map."""

from __future__ import annotations

from math import cos, sin
from typing import TYPE_CHECKING

import numba
import numpy as np
from pysocialforce.kernel_cache import DISK_CACHE

from robot_sf.planner.obstacle_features import obstacle_lines_from_map

if TYPE_CHECKING:
    from robot_sf.nav.map_config import MapDefinition

WALL_DISTANCE_KEY = "wall_distances"
WALL_DISTANCE_SHAPE = (3, 144)
_MAX_RANGE_M = 10.0
_ANGLES = np.linspace(0.0, 2 * np.pi, WALL_DISTANCE_SHAPE[1], endpoint=False)


@numba.njit(nogil=True, cache=DISK_CACHE)
def _raycast_wall_segments(
    distances: np.ndarray,
    position: tuple[float, float],
    segments: np.ndarray,
    angles: np.ndarray,
) -> None:
    """Update each ray with its nearest forward intersection with a map segment."""
    origin_x, origin_y = position
    for index, angle in enumerate(angles):
        ray_x, ray_y = cos(angle), sin(angle)
        for start_x, start_y, end_x, end_y in segments:
            segment_x, segment_y = end_x - start_x, end_y - start_y
            denominator = ray_x * segment_y - ray_y * segment_x
            if denominator == 0.0:
                continue

            offset_x, offset_y = start_x - origin_x, start_y - origin_y
            # Cross products preserve the signed distance even for vertical rays.
            distance = (offset_x * segment_y - offset_y * segment_x) / denominator
            fraction = (offset_x * ray_y - offset_y * ray_x) / denominator
            if distance >= 0.0 and 0.0 <= fraction <= 1.0:
                distances[index] = min(distances[index], distance)


class MapWallDistances:
    """Cast 144 evenly spaced rays, starting at the vehicle's forward axis."""

    def __init__(self, map_definition: MapDefinition, *, robot_radius: float) -> None:
        """Cache exact map segments, including the outer map boundary."""
        self._segments = np.array(obstacle_lines_from_map(map_definition), dtype=float).reshape(
            -1, 4
        )
        self._radius = robot_radius

    def __call__(self, position: tuple[float, float], heading: float) -> np.ndarray:
        """Return normalized center distances, hit indicators and signed body clearances."""
        distances = np.full(WALL_DISTANCE_SHAPE[1], _MAX_RANGE_M + 1.0)
        _raycast_wall_segments(distances, position, self._segments, _ANGLES + heading)
        hits = distances <= _MAX_RANGE_M
        distances = np.minimum(distances, _MAX_RANGE_M)
        return np.asarray(
            [distances / _MAX_RANGE_M, hits, (distances - self._radius) / _MAX_RANGE_M],
            dtype=np.float32,
        )
