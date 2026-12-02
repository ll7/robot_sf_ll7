"""Equivalent compiled grid inflation and Manhattan clearance experiments."""

import numpy as np
from scipy.ndimage import distance_transform_cdt, maximum_filter

from robot_sf.planner.grid_route import GridRoutePlannerAdapter

_reference_inflation = GridRoutePlannerAdapter._inflate_obstacles


def compiled_inflation(
    planner: GridRoutePlannerAdapter, blocked: np.ndarray, *, inflation_cells: int | None = None
) -> np.ndarray:
    """Dilate a binary grid with the original clipped square neighbourhood."""
    radius = max(
        int(
            planner.config.obstacle_inflation_cells if inflation_cells is None else inflation_cells
        ),
        0,
    )
    if radius == 0 or blocked.size == 0:
        return blocked
    if blocked.ndim != 2 or blocked.dtype != np.bool_:
        return _reference_inflation(planner, blocked, inflation_cells=inflation_cells)
    size = tuple(2 * min(radius, length - 1) + 1 for length in blocked.shape)
    return maximum_filter(blocked, size=size, mode="constant", cval=0)


def compiled_clearance_map(blocked: np.ndarray) -> np.ndarray:
    """Return the reference BFS's four-connected distance to blocked cells."""
    if not np.any(blocked):
        return np.full(blocked.shape, np.inf, dtype=float)
    return distance_transform_cdt(~blocked, metric="taxicab").astype(float)
