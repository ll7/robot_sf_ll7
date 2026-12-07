"""Utility functions for occupancy grid operations.

This module provides foundational grid utilities:
1. Coordinate transformations (world ↔ grid, world ↔ ego)
2. Cell indexing and bounds checking
3. Distance computations for rasterization
4. Grid value interpolation and smoothing

These utilities support the core grid generation and query operations
while maintaining high performance (Numba JIT compilation where beneficial).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, overload

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from robot_sf.common.types import RobotPose
    from robot_sf.nav.occupancy_grid import GridConfig


def _extract_pose(robot_pose: RobotPose) -> tuple[float, float, float]:
    """Return x, y, theta from a RobotPose tuple-like structure."""
    position, theta = robot_pose
    x, y = position
    return float(x), float(y), float(theta)


def world_to_grid_indices(
    world_x: float,
    world_y: float,
    config: GridConfig,
    grid_origin_x: float = 0.0,
    grid_origin_y: float = 0.0,
) -> tuple[int, int]:
    """Convert world coordinates to grid indices.

    Args:
        world_x: X coordinate in world frame
        world_y: Y coordinate in world frame
        config: Grid configuration
        grid_origin_x: Grid origin X in world frame (default: 0.0)
        grid_origin_y: Grid origin Y in world frame (default: 0.0)

    Returns:
        Tuple of (row, col) grid indices (0-based)

    Raises:
        ValueError: If coordinates are out of grid bounds

    Notes:
        - World frame origin is at (grid_origin_x, grid_origin_y)
        - Grid frame has origin at top-left (0, 0)
        - Row index increases downward (Y+ in world → row+ in grid)
        - Col index increases rightward (X+ in world → col+ in grid)

    Example:
        >>> from robot_sf.nav.occupancy_grid import GridConfig
        >>> config = GridConfig(resolution=0.1, width=10.0, height=10.0)
        >>> row, col = world_to_grid_indices(5.0, 5.0, config, 0.0, 0.0)
        >>> row, col
        (50, 50)
    """
    # Translate to grid origin
    local_x = world_x - grid_origin_x
    local_y = world_y - grid_origin_y

    # Check bounds
    if local_x < 0 or local_x > config.width:
        raise ValueError(
            f"X coordinate {world_x} out of bounds "
            f"[{grid_origin_x}, {grid_origin_x + config.width}]"
        )
    if local_y < 0 or local_y > config.height:
        raise ValueError(
            f"Y coordinate {world_y} out of bounds "
            f"[{grid_origin_y}, {grid_origin_y + config.height}]"
        )

    # Convert to grid indices
    col = int(local_x / config.resolution)
    row = int(local_y / config.resolution)

    # Clamp to valid range
    row = min(row, config.grid_height - 1)
    col = min(col, config.grid_width - 1)

    return row, col


def grid_indices_to_world(
    row: int,
    col: int,
    config: GridConfig,
    grid_origin_x: float = 0.0,
    grid_origin_y: float = 0.0,
) -> tuple[float, float]:
    """Convert grid indices to world coordinates.

    Args:
        row: Grid row index (0-based)
        col: Grid column index (0-based)
        config: Grid configuration
        grid_origin_x: Grid origin X in world frame (default: 0.0)
        grid_origin_y: Grid origin Y in world frame (default: 0.0)

    Returns:
        Tuple of (world_x, world_y) coordinates

    Raises:
        ValueError: If indices are out of bounds

    Notes:
        - Converts grid cell center to world coordinates
        - Returns center of the cell at (row, col)

    Example:
        >>> from robot_sf.nav.occupancy_grid import GridConfig
        >>> config = GridConfig(resolution=0.1, width=10.0, height=10.0)
        >>> x, y = grid_indices_to_world(50, 50, config, 0.0, 0.0)
        >>> round(x, 2), round(y, 2)
        (5.05, 5.05)
    """
    if not (0 <= row < config.grid_height):
        raise ValueError(f"Row index {row} out of bounds [0, {config.grid_height - 1}]")
    if not (0 <= col < config.grid_width):
        raise ValueError(f"Col index {col} out of bounds [0, {config.grid_width - 1}]")

    # Convert to world coordinates (cell center)
    local_x = (col + 0.5) * config.resolution
    local_y = (row + 0.5) * config.resolution

    world_x = local_x + grid_origin_x
    world_y = local_y + grid_origin_y

    return world_x, world_y


def is_within_grid(
    world_x: float,
    world_y: float,
    config: GridConfig,
    grid_origin_x: float = 0.0,
    grid_origin_y: float = 0.0,
) -> bool:
    """Check if world coordinates are within grid bounds.

    Args:
        world_x: X coordinate in world frame
        world_y: Y coordinate in world frame
        config: Grid configuration
        grid_origin_x: Grid origin X in world frame (default: 0.0)
        grid_origin_y: Grid origin Y in world frame (default: 0.0)

    Returns:
        True if coordinates are within grid bounds, False otherwise

    Example:
        >>> from robot_sf.nav.occupancy_grid import GridConfig
        >>> config = GridConfig(resolution=0.1, width=10.0, height=10.0)
        >>> is_within_grid(5.0, 5.0, config, 0.0, 0.0)
        True
        >>> is_within_grid(15.0, 5.0, config, 0.0, 0.0)
        False
    """
    local_x = world_x - grid_origin_x
    local_y = world_y - grid_origin_y

    return (0 <= local_x <= config.width) and (0 <= local_y <= config.height)


@overload
def world_to_ego(
    world_x: float,
    world_y: float,
    robot_pose: RobotPose,
) -> tuple[float, float]: ...


@overload
def world_to_ego(
    world_x: NDArray[np.float64],
    world_y: NDArray[np.float64],
    robot_pose: RobotPose,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...


def world_to_ego(
    world_x: float | NDArray[np.float64],
    world_y: float | NDArray[np.float64],
    robot_pose: RobotPose,
) -> tuple[float | NDArray[np.float64], float | NDArray[np.float64]]:
    """Transform world coordinates to robot's ego frame.

    Args:
        world_x: X coordinate or float64 array of X coordinates in world frame
        world_y: Y coordinate or matching float64 array of Y coordinates in world frame
        robot_pose: Robot's pose (x, y, theta)

    Returns:
        Tuple of (ego_x, ego_y) in robot's local frame

    Notes:
        - Rotation: θ = -robot_pose.theta (inverse rotation)
        - Translation: Center at robot position
        - Ego frame: X+ forward, Y+ left, origin at robot center

    Example:
        >>> pose = ((1.0, 2.0), 0.0)
        >>> ego_x, ego_y = world_to_ego(2.0, 2.0, pose)
        >>> round(float(ego_x), 1), round(float(ego_y), 1)
        (1.0, 0.0)
    """
    robot_x, robot_y, theta = _extract_pose(robot_pose)

    # Translate to robot position
    dx = world_x - robot_x
    dy = world_y - robot_y

    # Rotate by -theta
    cos_theta = np.cos(-theta)
    sin_theta = np.sin(-theta)

    ego_x = dx * cos_theta - dy * sin_theta
    ego_y = dx * sin_theta + dy * cos_theta

    return ego_x, ego_y


def ego_to_world(
    ego_x: float,
    ego_y: float,
    robot_pose: RobotPose,
) -> tuple[float, float]:
    """Transform ego frame coordinates to world frame.

    Args:
        ego_x: X coordinate in robot's ego frame
        ego_y: Y coordinate in robot's ego frame
        robot_pose: Robot's pose (x, y, theta)

    Returns:
        Tuple of (world_x, world_y) in world frame

    Notes:
        - Inverse of world_to_ego
        - Rotation: θ = robot_pose.theta (forward rotation)

    Example:
        >>> pose = ((1.0, 2.0), 0.0)
        >>> world_x, world_y = ego_to_world(1.0, 0.0, pose)
        >>> round(float(world_x), 1), round(float(world_y), 1)
        (2.0, 2.0)
    """
    robot_x, robot_y, theta = _extract_pose(robot_pose)

    # Rotate by theta
    cos_theta = np.cos(theta)
    sin_theta = np.sin(theta)

    dx = ego_x * cos_theta - ego_y * sin_theta
    dy = ego_x * sin_theta + ego_y * cos_theta

    world_x = dx + robot_x
    world_y = dy + robot_y

    return world_x, world_y


def get_grid_bounds(
    config: GridConfig,
    grid_origin_x: float = 0.0,
    grid_origin_y: float = 0.0,
) -> tuple[float, float, float, float]:
    """Get the world-frame bounds of the grid.

    Args:
        config: Grid configuration
        grid_origin_x: Grid origin X in world frame (default: 0.0)
        grid_origin_y: Grid origin Y in world frame (default: 0.0)

    Returns:
        Tuple of (min_x, max_x, min_y, max_y) in world frame

    Example:
        >>> from robot_sf.nav.occupancy_grid import GridConfig
        >>> config = GridConfig(resolution=0.1, width=10.0, height=10.0)
        >>> bounds = get_grid_bounds(config, 0.0, 0.0)
        >>> bounds
        (0.0, 10.0, 0.0, 10.0)
    """
    min_x = grid_origin_x
    max_x = grid_origin_x + config.width
    min_y = grid_origin_y
    max_y = grid_origin_y + config.height

    return min_x, max_x, min_y, max_y


def clip_to_grid(
    world_x: float,
    world_y: float,
    config: GridConfig,
    grid_origin_x: float = 0.0,
    grid_origin_y: float = 0.0,
) -> tuple[float, float]:
    """Clip world coordinates to grid bounds.

    Args:
        world_x: X coordinate in world frame
        world_y: Y coordinate in world frame
        config: Grid configuration
        grid_origin_x: Grid origin X in world frame (default: 0.0)
        grid_origin_y: Grid origin Y in world frame (default: 0.0)

    Returns:
        Tuple of clipped (world_x, world_y)

    Example:
        >>> from robot_sf.nav.occupancy_grid import GridConfig
        >>> config = GridConfig(resolution=0.1, width=10.0, height=10.0)
        >>> x, y = clip_to_grid(15.0, 5.0, config, 0.0, 0.0)
        >>> float(x), float(y)
        (10.0, 5.0)
    """
    min_x, max_x, min_y, max_y = get_grid_bounds(config, grid_origin_x, grid_origin_y)

    clipped_x = np.clip(world_x, min_x, max_x)
    clipped_y = np.clip(world_y, min_y, max_y)

    return clipped_x, clipped_y


def get_affected_cells(
    world_x: float,
    world_y: float,
    radius: float,
    config: GridConfig,
    grid_origin_x: float = 0.0,
    grid_origin_y: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Get grid cells affected by a circular region.

    Correctly handles circles whose centers are outside the grid bounds
    but which partially overlap the grid. Uses proper circle-rectangle
    intersection test (checking closest point on cell square to circle center).

    Args:
        world_x: Center X coordinate
        world_y: Center Y coordinate
        radius: Radius of the circular region
        config: Grid configuration
        grid_origin_x: Grid origin X (default: 0.0)
        grid_origin_y: Grid origin Y (default: 0.0)

    Returns:
        Tuple of ``(row_indices, col_indices)`` NumPy integer arrays for
        affected cells (issue #6493).

    Notes:
        - Uses circle-rectangle intersection (proper geometric overlap)
        - Performance: O(π * (radius/resolution)²)
        - Centers outside grid are clamped for iteration, closest point checked for overlap

    Example:
        >>> from robot_sf.nav.occupancy_grid import GridConfig
        >>> config = GridConfig(resolution=0.1, width=10.0, height=10.0)
        >>> # Circle fully inside
        >>> rows, cols = get_affected_cells(5.0, 5.0, 0.3, config)
        >>> len(rows)
        36
        >>> # Circle center outside but overlapping
        >>> rows2, cols2 = get_affected_cells(10.5, 5.0, 1.0, config)
        >>> len(rows2)
        78
    """
    if radius <= 0:
        return np.empty(0, dtype=np.intp), np.empty(0, dtype=np.intp)

    # Clamp center coordinates to grid bounds for iteration purposes
    # This ensures we can compute a valid starting cell even when center is outside
    # Grid bounds are [origin, origin + size) so we clamp to slightly less than max
    grid_min_x = grid_origin_x
    grid_max_x = grid_origin_x + config.width - config.resolution * 0.5
    grid_min_y = grid_origin_y
    grid_max_y = grid_origin_y + config.height - config.resolution * 0.5

    clamped_x = np.clip(world_x, grid_min_x, grid_max_x)
    clamped_y = np.clip(world_y, grid_min_y, grid_max_y)

    cell_radius = int(np.ceil(radius / config.resolution))
    center_row, center_col = world_to_grid_indices(
        clamped_x, clamped_y, config, grid_origin_x, grid_origin_y
    )

    row_min = max(0, center_row - cell_radius)
    row_max = min(config.grid_height - 1, center_row + cell_radius)
    col_min = max(0, center_col - cell_radius)
    col_max = min(config.grid_width - 1, center_col + cell_radius)

    if row_min > row_max or col_min > col_max:
        return np.empty(0, dtype=np.intp), np.empty(0, dtype=np.intp)

    rows = np.arange(row_min, row_max + 1)
    cols = np.arange(col_min, col_max + 1)
    half_res = config.resolution * 0.5

    row_centers = grid_origin_y + (rows.astype(float) + 0.5) * config.resolution
    col_centers = grid_origin_x + (cols.astype(float) + 0.5) * config.resolution
    cell_min_y = row_centers[:, None] - half_res
    cell_max_y = row_centers[:, None] + half_res
    cell_min_x = col_centers[None, :] - half_res
    cell_max_x = col_centers[None, :] + half_res

    # Circle-rectangle intersection for every candidate cell in one bounded slice.
    closest_x = np.clip(world_x, cell_min_x, cell_max_x)
    closest_y = np.clip(world_y, cell_min_y, cell_max_y)
    dist_sq = (closest_x - world_x) ** 2 + (closest_y - world_y) ** 2
    mask = dist_sq <= radius**2

    row_indices, col_indices = np.nonzero(mask)
    return rows[row_indices], cols[col_indices]


__all__ = [
    "clip_to_grid",
    "ego_to_world",
    "get_affected_cells",
    "get_grid_bounds",
    "grid_indices_to_world",
    "is_within_grid",
    "world_to_ego",
    "world_to_grid_indices",
]
