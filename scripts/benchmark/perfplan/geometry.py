"""Vectorized Shapely queries with the original GEOS clearance semantics."""

import numpy as np
import shapely

from robot_sf.planner.clearance_geometry import StaticObstacleClearance
from robot_sf.planner.predictive_mppi import PredictiveMPPIAdapter


def batch_clearance(
    geometry: StaticObstacleClearance,
    points: np.ndarray,
    previous: np.ndarray,
    radius: float,
    *,
    include_endpoint: bool = True,
) -> np.ndarray:
    """Return one signed distance per movement, preserving the solid-interior rule."""
    if geometry.geometry.is_empty:
        return np.full(len(points), np.inf)
    endpoints = shapely.points(points)
    inside = shapely.contains(geometry.solid, endpoints)
    result = np.empty(len(points), dtype=float)
    if np.any(inside):
        result[inside] = -shapely.distance(endpoints[inside], geometry.solid.boundary) - radius
    outside = ~inside
    queries = endpoints[outside]
    if include_endpoint:
        endpoint_distance = shapely.distance(queries, geometry.geometry)
    moving = np.any(previous[outside] != points[outside], axis=1)
    if np.any(moving):
        queries[moving] = shapely.linestrings(
            np.stack((previous[outside][moving], points[outside][moving]), axis=1)
        )
    swept_distance = shapely.distance(queries, geometry.geometry)
    if include_endpoint:
        swept_distance = np.minimum(endpoint_distance, swept_distance)
    result[outside] = swept_distance - radius
    return result


class VectorizedGeometryMPPI(PredictiveMPPIAdapter):
    """Use vector GEOS for bound surface geometry and retain raster fallback."""

    def _batch_obstacle_clearances(self, points, previous, observation, grid_payload):
        geometry = getattr(self, "_static_clearance", None)
        if geometry is None or self.config.clearance_model != "surface_v2":
            return super()._batch_obstacle_clearances(points, previous, observation, grid_payload)
        return batch_clearance(
            geometry, points, previous, float(self.config.socnav.predictive_robot_radius)
        )
