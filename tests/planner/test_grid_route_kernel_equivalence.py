"""Independent oracles for the binary route-grid kernels."""

import numpy as np
import pytest

from robot_sf.planner.grid_route import GridRoutePlannerAdapter


@pytest.mark.parametrize(
    "blocked",
    [
        np.array([[True, False, False, False], [False, False, True, False]]),
        np.array([[False, True, False]]).T,
        np.ones((3, 5), dtype=bool),
        np.zeros((3, 5), dtype=bool),
        np.zeros((0, 5), dtype=bool),
        np.eye(7, dtype=bool)[::2, ::-2],
    ],
)
def test_route_grid_kernels_match_cell_distances(blocked: np.ndarray) -> None:
    occupied = np.argwhere(blocked)
    row, col = np.indices(blocked.shape)
    clearance = np.full(blocked.shape, np.inf)
    for r, c in occupied:
        clearance = np.minimum(clearance, np.abs(row - r) + np.abs(col - c))
    planner = GridRoutePlannerAdapter()

    actual = planner._compute_clearance_map(blocked)
    assert actual.dtype == clearance.dtype
    assert actual.tobytes() == clearance.tobytes()
    for radius in (-1, 0, 1, 2, 20):
        expected = np.zeros_like(blocked)
        for r, c in occupied:
            expected |= (np.abs(row - r) <= max(radius, 0)) & (np.abs(col - c) <= max(radius, 0))
        inflated = planner._inflate_obstacles(blocked, inflation_cells=radius)
        assert inflated.dtype == expected.dtype
        assert inflated.tobytes() == expected.tobytes()
