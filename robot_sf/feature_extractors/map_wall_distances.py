"""Robot-centered wall distances computed from the prior static map."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from robot_sf.planner.obstacle_features import obstacle_lines_from_map
from robot_sf.sensor.range_sensor import raycast_obstacles

if TYPE_CHECKING:
    from robot_sf.nav.map_config import MapDefinition

WALL_DISTANCE_KEY = "wall_distances"
WALL_DISTANCE_SHAPE = (3, 144)
_MAX_RANGE_M = 10.0
_ANGLES = np.linspace(0.0, 2 * np.pi, WALL_DISTANCE_SHAPE[1], endpoint=False)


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
        raycast_obstacles(distances, position, self._segments, _ANGLES + heading)
        hits = distances <= _MAX_RANGE_M
        distances = np.minimum(distances, _MAX_RANGE_M)
        return np.asarray(
            [distances / _MAX_RANGE_M, hits, (distances - self._radius) / _MAX_RANGE_M],
            dtype=np.float32,
        )
