"""Check the batch occupancy query against the historical scalar reduction."""

import numpy as np
import pytest

from robot_sf.planner.socnav_occupancy import OccupancyAwarePlannerMixin


@pytest.mark.parametrize("ego_frame", [False, True])
@pytest.mark.parametrize("channels", [[0, 1, 2], [-1, -1, 1], [9, 8, 7], [-1, -1, -1]])
@pytest.mark.parametrize("resolution", [0.0, 0.125])
def test_batched_path_matches_scalar_grid_lookup(ego_frame, channels, resolution):
    planner = OccupancyAwarePlannerMixin()
    grid = np.linspace(0.0, 1.0, 3 * 16 * 14, dtype=np.float32).reshape(3, 16, 14)
    metadata = {
        "origin": [-1.0, -0.75],
        "size": [1.75, 2.0],
        "resolution": [resolution],
        "channel_indices": channels,
        "use_ego_frame": [ego_frame],
        "robot_pose": [0.125, 0.125, np.pi / 4],
    }
    for position, direction in (
        ([0.0, 0.0], [1.0, 0.0]),
        ([0.75, 1.25], [-1.0, -1.0]),
        ([-1.0, -0.75], [0.0, 1.0]),
        ([0.75, 1.25], [0.0, 0.0]),
    ):
        for samples in (1, 5, 8, 17):
            args = (
                np.asarray(position),
                np.asarray(direction),
                {},
                1.0,
                samples,
                (grid, metadata),
            )
            expected = planner._path_penalty(*args)
            actual = planner._batched_path_penalty(*args)
            assert np.asarray(actual).tobytes() == np.asarray(expected).tobytes()


def test_batched_grid_preserves_closed_upper_edge():
    planner = OccupancyAwarePlannerMixin()
    grid = np.array([[[0.0, 0.0], [0.0, 0.25]]])
    metadata = {
        "origin": [0.0, 0.0],
        "size": [2.0, 2.0],
        "resolution": [1.0],
        "channel_indices": [0, -1, -1],
    }
    payload = (grid, metadata)
    direction = np.array([1.0, 0.0])
    edge = np.array([2.0, 2.0])
    outside = np.nextafter(edge, np.inf)
    assert planner._batched_path_penalty(edge, direction, {}, 0.0, 1, payload) == (0.25, 0.0)
    assert planner._batched_path_penalty(outside, direction, {}, 0.0, 1, payload) == (1.0, 0.0)
