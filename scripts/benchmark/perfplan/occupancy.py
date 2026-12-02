"""Vectorized path occupancy with the scalar grid boundary conventions."""

from typing import Any

import numpy as np

from robot_sf.nav.occupancy_grid_utils import world_to_ego
from robot_sf.planner.socnav_occupancy import OccupancyAwarePlannerMixin

_reference = OccupancyAwarePlannerMixin._path_penalty


def vectorized_path_penalty(
    planner: OccupancyAwarePlannerMixin,
    robot_pos: np.ndarray,
    direction: np.ndarray,
    observation: dict,
    base_distance: float,
    num_samples: int,
    grid_payload: tuple[np.ndarray, dict[str, Any]] | None = None,
) -> tuple[float, float]:
    """Sample both occupancy channels using one batched coordinate conversion."""
    if grid_payload is None:
        grid_payload = planner._extract_grid_payload(observation)
    norm = np.linalg.norm(direction)
    if grid_payload is None or norm < 1e-6:
        return 0.0, 0.0
    grid, meta = grid_payload
    if grid.ndim < 3:
        return 0.0, 0.0
    if (
        grid.ndim != 3
        or num_samples <= 0
        or not np.isfinite(norm)
        or not np.isfinite(base_distance)
    ):
        return _reference(
            planner, robot_pos, direction, observation, base_distance, num_samples, grid_payload
        )

    channels, height, width = grid.shape
    obstacle = planner._preferred_channel(meta)
    pedestrian = planner._grid_channel_index(meta, "pedestrians")
    origin = planner._as_1d_float(meta.get("origin", [0.0, 0.0]), pad=2)
    size = planner._as_1d_float(meta.get("size", [0.0, 0.0]), pad=2)
    res = planner._as_1d_float(meta.get("resolution", [0.0]))
    if res.size == 0 or res[0] <= 0 or not np.isfinite(res[0]):
        return _reference(
            planner, robot_pos, direction, observation, base_distance, num_samples, grid_payload
        )
    direction = direction / (norm + 1e-9)
    samples = np.linspace(base_distance / num_samples, base_distance, num_samples)
    points = robot_pos + samples[:, None] * direction
    if planner._as_1d_float(meta.get("use_ego_frame", [0.0]), pad=1)[0] > 0.5:
        pose = planner._as_1d_float(meta.get("robot_pose", [0.0, 0.0, 0.0]), pad=3)
        x, y = world_to_ego(points[:, 0], points[:, 1], ((pose[0], pose[1]), pose[2]))
        points = np.column_stack((x, y))
    local = points - origin[:2]
    if not np.all(np.isfinite(local)) or not np.all(np.isfinite(size)) or min(height, width) == 0:
        return _reference(
            planner, robot_pos, direction, observation, base_distance, num_samples, grid_payload
        )
    valid = np.all((local >= 0.0) & (local <= size[:2]), axis=1)
    cells = (local[valid] / res[0]).astype(np.intp)
    cols = np.clip(cells[:, 0], 0, width - 1)
    rows = np.clip(cells[:, 1], 0, height - 1)

    channel_ids = np.array([obstacle, pedestrian])
    values = np.ones((2, num_samples))
    values[channel_ids < 0] = 0.0
    present = np.flatnonzero((channel_ids >= 0) & (channel_ids < channels))
    values[np.ix_(present, np.flatnonzero(valid))] = grid[channel_ids[present, None], rows, cols]
    obstacle_penalty, pedestrian_penalty = np.mean(values, axis=1)
    return float(obstacle_penalty), float(pedestrian_penalty)
