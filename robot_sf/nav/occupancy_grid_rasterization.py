"""Rasterization functions for occupancy grid generation.

This module provides core rasterization algorithms to convert continuous
geometric primitives (line segments, circles) into discrete grid cells.

Functions:
- rasterize_line_segment: Convert line segment to occupied grid cells
- rasterize_circle: Convert circle to occupied grid cells
- rasterize_obstacles: Batch process obstacle line segments
- rasterize_pedestrians: Batch process pedestrian circles

Performance:
- Bresenham's algorithm for line rasterization: O(max(dx, dy))
- Discrete disk for circle rasterization: O(π * r²)
- Vectorized operations where possible via NumPy
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
from loguru import logger
from shapely import contains_xy as _shp_contains_xy
from shapely.geometry import MultiPolygon as _ShapelyMultiPolygon
from shapely.geometry import Polygon as _ShapelyPolygon

from robot_sf.common.types import Circle2D, Line2D, RobotPose  # noqa: TC001
from robot_sf.nav.occupancy_grid_utils import get_affected_cells, world_to_grid_indices

if TYPE_CHECKING:
    from robot_sf.nav.occupancy_grid import GridConfig


def rasterize_line_segment(
    line: Line2D,
    grid_array: np.ndarray,
    config: GridConfig,
    grid_origin_x: float = 0.0,
    grid_origin_y: float = 0.0,
    value: float = 1.0,
) -> bool:
    """Rasterize a line segment into the occupancy grid.

    Trace actual crossings for square-distance queries, or use legacy Bresenham.

    Args:
        line: Line segment (start, end) coordinates
        grid_array: 2D grid array to modify [H, W]
        config: Grid configuration
        grid_origin_x: Grid origin X in world frame
        grid_origin_y: Grid origin Y in world frame
        value: Occupancy value to set (default: 1.0)

    Modifies:
        grid_array: Sets cells along the line to `value`

    Returns:
        Whether the line intersected the grid and was rasterized.

    Performance:
        O(max(|dx|, |dy|)) where dx, dy are grid cell distances

    Example:
        >>> from robot_sf.nav.occupancy_grid import GridConfig
        >>> grid = np.zeros((100, 100))
        >>> config = GridConfig(resolution=0.1, width=10.0, height=10.0)
        >>> line = ((1.0, 1.0), (9.0, 9.0))
        >>> _ = rasterize_line_segment(line, grid, config)
        >>> int(np.sum(grid > 0))  # Count occupied cells
        81
    """
    start, end = line

    # Clip the segment to the grid rectangle so that partially overlapping lines are rasterized
    min_x = grid_origin_x
    max_x = grid_origin_x + config.width
    min_y = grid_origin_y
    max_y = grid_origin_y + config.height
    clipped = _clip_line_to_rect(start, end, min_x, max_x, min_y, max_y)
    if clipped is None:
        return False
    start_clipped, end_clipped = clipped

    if config.intersected_wall_cells:
        origin = np.array([grid_origin_x, grid_origin_y])
        start_cell, end_cell = (np.asarray(clipped) - origin) / config.resolution
        rows, cols = _crossed_cells(start_cell, end_cell, grid_array.shape)
        grid_array[rows, cols] = np.maximum(grid_array[rows, cols], value)
        return True

    try:
        # Convert endpoints to grid indices
        row0, col0 = world_to_grid_indices(
            start_clipped[0], start_clipped[1], config, grid_origin_x, grid_origin_y
        )
        row1, col1 = world_to_grid_indices(
            end_clipped[0], end_clipped[1], config, grid_origin_x, grid_origin_y
        )
    except ValueError:
        # Endpoint outside grid bounds after clipping (should not happen but defend anyway)
        return False

    # Bresenham's line algorithm (vectorized)
    rows, cols = _bresenham_line(row0, col0, row1, col1)

    # Set occupancy for all cells on the line, skipping cells outside the grid
    valid = (rows >= 0) & (rows < config.grid_height) & (cols >= 0) & (cols < config.grid_width)
    if np.any(valid):
        rows_valid = rows[valid]
        cols_valid = cols[valid]
        grid_array[rows_valid, cols_valid] = np.maximum(grid_array[rows_valid, cols_valid], value)
    return True


def _crossed_cells(
    start: np.ndarray, end: np.ndarray, shape: tuple[int, int]
) -> tuple[np.ndarray, np.ndarray]:
    """Return cells traversed by a clipped segment in fractional grid coordinates.

    Between consecutive vertical or horizontal crossings the whole open
    interval lies in one cell. Include both endpoints for short and degenerate
    lines. Clipping assigns the outer grid edge to its last cell.
    """
    delta = end - start
    times = [np.array([0.0, 1.0])]
    for a, b, step in zip(start, end, delta, strict=True):
        if step != 0:
            boundaries = np.arange(math.floor(min(a, b)) + 1, math.ceil(max(a, b)))
            times.append((boundaries - a) / step)
    t = np.sort(np.concatenate(times))
    midpoints = (t[:-1] + t[1:]) / 2
    points = start + midpoints[:, None] * delta
    cells = np.floor(np.vstack((start, points, end))).astype(int)
    cols, rows = np.clip(cells, 0, (shape[1] - 1, shape[0] - 1)).T
    return rows, cols


def _bresenham_line(row0: int, col0: int, row1: int, col1: int) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized Bresenham's line algorithm for discrete line rasterization.

    Produces exactly the cell sequence of the classic all-octant integer
    Bresenham walk (error term ``err = dx - dy``; step along the dominant axis
    every iteration, step along the minor axis when ``2 * err < dx``
    respectively ``2 * err > -dy``), but computes all cells with NumPy instead
    of a per-cell Python loop (issue #6460).

    Args:
        row0: Starting row index.
        col0: Starting column index.
        row1: Ending row index.
        col1: Ending column index.

    Returns:
        Tuple of ``(rows, cols)`` integer arrays along the line.

    References:
        https://en.wikipedia.org/wiki/Bresenham%27s_line_algorithm
    """
    dx = abs(col1 - col0)
    dy = abs(row1 - row0)
    sx = 1 if col0 < col1 else -1
    sy = 1 if row0 < row1 else -1

    if dx == 0 and dy == 0:
        return np.array([row0], dtype=np.int64), np.array([col0], dtype=np.int64)

    if dx >= dy:
        # Column-dominant: one column step per iteration.
        steps = np.arange(dx + 1, dtype=np.int64)
        cols = col0 + sx * steps
        rows = row0 + sy * ((2 * steps * dy + dx - 1) // (2 * dx))
    else:
        # Row-dominant: one row step per iteration.
        steps = np.arange(dy + 1, dtype=np.int64)
        rows = row0 + sy * steps
        cols = col0 + sx * ((2 * steps * dx + dy - 1) // (2 * dy))

    return rows, cols


def _clip_line_to_rect(
    start: tuple[float, float],
    end: tuple[float, float],
    min_x: float,
    max_x: float,
    min_y: float,
    max_y: float,
) -> tuple[tuple[float, float], tuple[float, float]] | None:
    """Clip a line segment to an axis-aligned rectangle using Liang-Barsky.

    Returns the clipped segment (start, end) if it intersects the rectangle, otherwise None.

    Returns:
        tuple[tuple[float, float], tuple[float, float]] | None: Clipped line endpoints in world
        coordinates when the segment intersects the rectangle; ``None`` if fully outside.
    """
    x0, y0 = start
    x1, y1 = end
    dx = x1 - x0
    dy = y1 - y0

    p = (-dx, dx, -dy, dy)
    q = (x0 - min_x, max_x - x0, y0 - min_y, max_y - y0)

    u1, u2 = 0.0, 1.0
    for pi, qi in zip(p, q, strict=False):
        if pi == 0:
            if qi < 0:
                return None  # Parallel and outside
            continue
        r = qi / pi
        if pi < 0:
            if r > u2:
                return None
            u1 = max(u1, r)
        else:
            if r < u1:
                return None
            u2 = min(u2, r)

    clipped_start = (x0 + u1 * dx, y0 + u1 * dy)
    clipped_end = (x0 + u2 * dx, y0 + u2 * dy)
    return clipped_start, clipped_end


def rasterize_circle(
    circle: Circle2D,
    grid_array: np.ndarray,
    config: GridConfig,
    grid_origin_x: float = 0.0,
    grid_origin_y: float = 0.0,
    value: float = 1.0,
) -> None:
    """Rasterize a circle into the occupancy grid.

    Uses discrete disk algorithm to fill all cells within the circle.
    Correctly handles circles whose centers are outside the grid bounds
    but which partially overlap the grid.

    Args:
        circle: Circle (center_x, center_y, radius)
        grid_array: 2D grid array to modify [H, W]
        config: Grid configuration
        grid_origin_x: Grid origin X in world frame
        grid_origin_y: Grid origin Y in world frame
        value: Occupancy value to set (default: 1.0)

    Modifies:
        grid_array: Sets cells within circle to `value`

    Performance:
        O(π * (radius/resolution)²)

    Note:
        The function correctly rasterizes circles even when their centers
        are outside the grid, as long as they partially overlap the grid.
        This is handled by `get_affected_cells()` which performs proper
        bounding box intersection testing.

    Example:
        >>> from robot_sf.nav.occupancy_grid import GridConfig
        >>> grid = np.zeros((100, 100))
        >>> config = GridConfig(resolution=0.1, width=10.0, height=10.0)
        >>> # Circle fully inside
        >>> circle = ((5.0, 5.0), 0.5)
        >>> rasterize_circle(circle, grid, config)
        >>> int(np.sum(grid > 0))  # Count occupied cells
        88
        >>> # Circle center outside but overlapping
        >>> grid2 = np.zeros((100, 100))
        >>> circle2 = ((10.5, 5.0), 1.0)
        >>> rasterize_circle(circle2, grid2, config)
        >>> int(np.sum(grid2 > 0))  # Some cells from overlap
        78
    """
    center, radius = circle

    # Get all cells affected by the circle
    # The helper function handles bounds checking and clipping internally,
    # correctly detecting overlap even when circle center is outside grid
    try:
        row_indices, col_indices = get_affected_cells(
            center[0], center[1], radius, config, grid_origin_x, grid_origin_y
        )
    except ValueError as e:
        logger.debug(f"Circle {circle} does not intersect grid: {e}")
        return

    # Set occupancy for all affected cells using vectorized indexing
    if len(row_indices) > 0:
        grid_array[row_indices, col_indices] = np.maximum(
            grid_array[row_indices, col_indices], value
        )


def rasterize_obstacles(
    obstacles: list[Line2D],
    grid_array: np.ndarray,
    config: GridConfig,
    grid_origin_x: float = 0.0,
    grid_origin_y: float = 0.0,
    value: float = 1.0,
) -> int:
    """Rasterize multiple obstacle line segments into grid.

    Args:
        obstacles: List of line segment obstacles
        grid_array: 2D grid array to modify [H, W]
        config: Grid configuration
        grid_origin_x: Grid origin X in world frame
        grid_origin_y: Grid origin Y in world frame
        value: Occupancy value to set (default: 1.0)

    Returns:
        Number of obstacles successfully rasterized

    Modifies:
        grid_array: Sets cells along obstacle lines to `value`

    Performance:
        O(N * max_line_length) where N = number of obstacles
    """
    count = 0
    skipped_out_of_bounds = 0
    for obstacle in obstacles:
        try:
            rasterized = rasterize_line_segment(
                obstacle, grid_array, config, grid_origin_x, grid_origin_y, value
            )
            if rasterized:
                count += 1
            else:
                skipped_out_of_bounds += 1
        except (ValueError, IndexError, TypeError) as e:
            logger.warning(f"Failed to rasterize obstacle {obstacle}: {e}")

    logger.debug("Rasterized {}/{} obstacles", count, len(obstacles))
    if skipped_out_of_bounds:
        logger.debug(
            "Skipped {}/{} obstacle segments outside grid bounds",
            skipped_out_of_bounds,
            len(obstacles),
        )
    return count


def rasterize_pedestrians(
    pedestrians: list[Circle2D],
    grid_array: np.ndarray,
    config: GridConfig,
    grid_origin_x: float = 0.0,
    grid_origin_y: float = 0.0,
    value: float = 1.0,
) -> int:
    """Rasterize multiple pedestrian circles into grid.

    Args:
        pedestrians: List of circular pedestrian objects
        grid_array: 2D grid array to modify [H, W]
        config: Grid configuration
        grid_origin_x: Grid origin X in world frame
        grid_origin_y: Grid origin Y in world frame
        value: Occupancy value to set (default: 1.0)

    Returns:
        Number of pedestrians successfully rasterized

    Modifies:
        grid_array: Sets cells within pedestrian circles to `value`

    Performance:
        O(N * π * (max_radius/resolution)²) where N = number of pedestrians
    """
    count = 0
    for pedestrian in pedestrians:
        try:
            rasterize_circle_fast(
                pedestrian, grid_array, config, grid_origin_x, grid_origin_y, value
            )
            count += 1
        except (ValueError, IndexError, TypeError) as e:
            logger.warning(f"Failed to rasterize pedestrian {pedestrian}: {e}")

    logger.debug(f"Rasterized {count}/{len(pedestrians)} pedestrians")
    return count


def rasterize_pedestrians_array(
    positions: np.ndarray,
    radii: np.ndarray,
    grid_array: np.ndarray,
    config: GridConfig,
    grid_origin_x: float = 0.0,
    grid_origin_y: float = 0.0,
    value: float = 1.0,
) -> int:
    """Rasterize pedestrian circles from NumPy arrays without list materialization.

    Accepts position and radius arrays directly so callers (e.g. ``RobotEnv``)
    can skip the per-step ``[(tuple(pos), r) for ...]`` list comprehension
    (issue #6493).

    Args:
        positions: Pedestrian center positions with shape ``(N, 2)``.
        radii: Pedestrian radii with shape ``(N,)``.
        grid_array: 2D grid array to modify ``[H, W]``.
        config: Grid configuration.
        grid_origin_x: Grid origin X in world frame.
        grid_origin_y: Grid origin Y in world frame.
        value: Occupancy value to set (default: 1.0).

    Returns:
        Number of pedestrians successfully rasterized.
    """
    if not isinstance(positions, np.ndarray) or not isinstance(radii, np.ndarray):
        raise TypeError("positions and radii must be NumPy arrays")
    if positions.ndim != 2 or positions.shape[1] != 2:
        raise ValueError(f"positions must have shape (N, 2), got {positions.shape}")
    if radii.ndim != 1 or radii.shape[0] != positions.shape[0]:
        raise ValueError(
            "radii must have shape (N,) matching positions, "
            f"got {radii.shape} for {positions.shape}"
        )

    count = 0
    num_peds = positions.shape[0]
    for i in range(num_peds):
        try:
            rasterize_circle_fast(
                ((float(positions[i, 0]), float(positions[i, 1])), float(radii[i])),
                grid_array,
                config,
                grid_origin_x,
                grid_origin_y,
                value,
            )
            count += 1
        except (ValueError, IndexError, TypeError) as e:
            logger.warning("Failed to rasterize pedestrian {}: {}", i, e)

    logger.debug("Rasterized {}/{} pedestrians", count, num_peds)
    return count


def rasterize_robot(
    robot_pose: RobotPose,
    robot_radius: float,
    grid_array: np.ndarray,
    config: GridConfig,
    grid_origin_x: float = 0.0,
    grid_origin_y: float = 0.0,
    value: float = 1.0,
) -> bool:
    """Rasterize robot as a circle into grid.

    Args:
        robot_pose: Robot's pose (x, y, theta)
        robot_radius: Robot's radius (meters)
        grid_array: 2D grid array to modify [H, W]
        config: Grid configuration
        grid_origin_x: Grid origin X in world frame
        grid_origin_y: Grid origin Y in world frame
        value: Occupancy value to set (default: 1.0)

    Returns:
        True if robot was successfully rasterized, False otherwise

    Modifies:
        grid_array: Sets cells within robot circle to `value`
    """
    # Extract position from RobotPose tuple ((x, y), theta)
    robot_position, _robot_orientation = robot_pose
    # Create Circle2D as tuple (center, radius)
    robot_circle: Circle2D = (robot_position, robot_radius)
    try:
        rasterize_circle_fast(robot_circle, grid_array, config, grid_origin_x, grid_origin_y, value)
        return True
    except (ValueError, IndexError, TypeError) as e:
        logger.warning(f"Failed to rasterize robot at {robot_pose}: {e}")
        return False


def rasterize_circle_fast(
    circle: Circle2D,
    grid_array: np.ndarray,
    config: GridConfig,
    grid_origin_x: float = 0.0,
    grid_origin_y: float = 0.0,
    value: float = 1.0,
) -> None:
    """Vectorized circle rasterization for performance-sensitive paths."""
    (cx, cy), radius = circle
    res = config.resolution
    if radius <= 0:
        return

    col_c = (cx - grid_origin_x) / res
    row_c = (cy - grid_origin_y) / res

    rad_cells = math.ceil(radius / res)
    row_min = max(0, math.floor(row_c - rad_cells))
    row_max = min(config.grid_height - 1, math.ceil(row_c + rad_cells))
    col_min = max(0, math.floor(col_c - rad_cells))
    col_max = min(config.grid_width - 1, math.ceil(col_c + rad_cells))

    if row_min > row_max or col_min > col_max:
        return

    y_idx, x_idx = np.ogrid[row_min : row_max + 1, col_min : col_max + 1]
    if config.cell_centered_circles:
        dist_sq = (y_idx + 0.5 - row_c) ** 2 + (x_idx + 0.5 - col_c) ** 2
    else:
        dist_sq = (y_idx - row_c) ** 2 + (x_idx - col_c) ** 2
    mask = dist_sq <= (radius / res) ** 2
    if not np.any(mask):
        return

    region = grid_array[row_min : row_max + 1, col_min : col_max + 1]
    np.maximum(region, value, out=region, where=mask)


def rasterize_polygon(
    polygon: list[tuple[float, float]] | _ShapelyPolygon | _ShapelyMultiPolygon,
    grid_array: np.ndarray,
    config: GridConfig,
    grid_origin_x: float = 0.0,
    grid_origin_y: float = 0.0,
    value: float = 1.0,
) -> int:
    """Rasterize a filled polygon into the occupancy grid.

    Args:
        polygon (list[tuple[float, float]]): List of (x, y) vertices in world coordinates. The polygon is closed automatically if not already.
        grid_array (np.ndarray): 2D grid array to modify, shape [H, W].
        config (GridConfig): Grid configuration object (resolution, width, height, etc.).
        grid_origin_x (float, optional): Grid origin X in world frame. Defaults to 0.0.
        grid_origin_y (float, optional): Grid origin Y in world frame. Defaults to 0.0.
        value (float, optional): Occupancy value to set for covered cells. Defaults to 1.0.

    Returns:
        int: Number of grid cells marked as occupied (i.e., set to at least `value`).

    Notes:
        - The polygon is closed automatically if the first and last vertex differ.
        - World coordinates are assumed for all vertices and grid origin.
        - If the polygon is partially outside the grid, only the overlapping region is rasterized.
        - Cells are marked as occupied if their center lies inside the polygon.
    """
    if isinstance(polygon, _ShapelyMultiPolygon):
        return sum(
            rasterize_polygon(poly, grid_array, config, grid_origin_x, grid_origin_y, value)
            for poly in polygon.geoms
            if not poly.is_empty
        )

    if isinstance(polygon, _ShapelyPolygon):
        shape = polygon if polygon.is_valid else polygon.buffer(0)
        if shape.is_empty:
            return 0
        # buffer(0) can return a MultiPolygon for self-intersecting inputs
        if isinstance(shape, _ShapelyMultiPolygon):
            return sum(
                rasterize_polygon(poly, grid_array, config, grid_origin_x, grid_origin_y, value)
                for poly in shape.geoms
                if not poly.is_empty
            )
        polygon = shape
        coords = list(shape.exterior.coords)
    else:
        if len(polygon) < 3:
            return 0
        coords = list(polygon)
        if coords[0] != coords[-1]:
            coords = [*coords, coords[0]]

    xs, ys = zip(*coords, strict=False)
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)

    grid_min_x = grid_origin_x
    grid_max_x = grid_origin_x + config.width
    grid_min_y = grid_origin_y
    grid_max_y = grid_origin_y + config.height

    if max_x < grid_min_x or min_x > grid_max_x or max_y < grid_min_y or min_y > grid_max_y:
        return 0

    col_start = max(int((min_x - grid_origin_x) / config.resolution), 0)
    col_end = min(int((max_x - grid_origin_x) / config.resolution) + 1, config.grid_width)
    row_start = max(int((min_y - grid_origin_y) / config.resolution), 0)
    row_end = min(int((max_y - grid_origin_y) / config.resolution) + 1, config.grid_height)

    if col_start >= col_end or row_start >= row_end:
        return 0

    cols = np.arange(col_start, col_end)
    rows = np.arange(row_start, row_end)
    xv = grid_origin_x + (cols + 0.5) * config.resolution
    yv = grid_origin_y + (rows + 0.5) * config.resolution
    mesh_x, mesh_y = np.meshgrid(xv, yv)

    inside_mask = _points_in_polygon(mesh_x, mesh_y, polygon)
    if not inside_mask.any():
        return 0

    subgrid = grid_array[row_start:row_end, col_start:col_end]
    subgrid[inside_mask] = np.maximum(subgrid[inside_mask], value)
    return int(np.count_nonzero(inside_mask))


def _points_in_polygon(
    mesh_x: np.ndarray,
    mesh_y: np.ndarray,
    polygon: list[tuple[float, float]] | _ShapelyPolygon,
) -> np.ndarray:
    """Return a boolean mask of points inside a polygon."""
    if isinstance(polygon, _ShapelyPolygon):
        poly = polygon if polygon.is_valid else polygon.buffer(0)
    else:
        poly = _ShapelyPolygon(polygon)
        if not poly.is_valid:  # pragma: no cover - defensive
            poly = poly.buffer(0)
    if poly.is_empty:
        return np.zeros_like(mesh_x, dtype=bool)

    flat_x = mesh_x.ravel()
    flat_y = mesh_y.ravel()
    flat_mask = _shp_contains_xy(poly, flat_x, flat_y)
    return flat_mask.reshape(mesh_x.shape)


__all__ = [
    "_bresenham_line",
    "rasterize_circle",
    "rasterize_circle_fast",
    "rasterize_line_segment",
    "rasterize_obstacles",
    "rasterize_pedestrians",
    "rasterize_pedestrians_array",
    "rasterize_polygon",
    "rasterize_robot",
]
