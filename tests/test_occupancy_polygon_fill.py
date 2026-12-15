"""Ensure polygon obstacles mark interior occupancy cells."""

import numpy as np
from shapely import contains_xy
from shapely.geometry import Polygon

from robot_sf.nav.obstacle import Obstacle
from robot_sf.nav.occupancy_grid import (
    GridChannel,
    GridConfig,
    OccupancyGrid,
    POIQuery,
    POIQueryType,
)
from robot_sf.nav.occupancy_grid_rasterization import rasterize_polygon


def test_polygon_fill_marks_interior_cells():
    """Occupancy grid should fill polygon interiors, not just edges."""
    config = GridConfig(
        resolution=1.0,
        width=5.0,
        height=5.0,
        channels=[GridChannel.OBSTACLES],
    )
    grid = OccupancyGrid(config)

    square = Obstacle([(0.0, 0.0), (2.0, 0.0), (2.0, 2.0), (0.0, 2.0)])
    obstacle_lines = [((x1, y1), (x2, y2)) for x1, x2, y1, y2 in square.lines]

    grid.generate(
        obstacles=obstacle_lines,
        obstacle_polygons=[square.vertices],
        pedestrians=[],
        robot_pose=((0.0, 0.0), 0.0),
    )

    inside = grid.query(POIQuery(x=1.0, y=1.0, query_type=POIQueryType.POINT))
    outside = grid.query(POIQuery(x=4.0, y=4.0, query_type=POIQueryType.POINT))

    assert inside.occupancy > 0.0
    assert outside.occupancy == 0.0


def test_polygon_hole_remains_free() -> None:
    """Occupancy grid should respect polygon holes when filling interiors."""
    config = GridConfig(
        resolution=1.0,
        width=6.0,
        height=6.0,
        channels=[GridChannel.OBSTACLES],
    )
    grid = OccupancyGrid(config)

    obstacle = Obstacle.from_geometry(
        Polygon(
            [(0.0, 0.0), (4.0, 0.0), (4.0, 4.0), (0.0, 4.0)],
            holes=[[(1.0, 1.0), (3.0, 1.0), (3.0, 3.0), (1.0, 3.0)]],
        )
    )
    obstacle_lines = [((x1, y1), (x2, y2)) for x1, x2, y1, y2 in obstacle.lines]

    grid.generate(
        obstacles=obstacle_lines,
        obstacle_polygons=obstacle.iter_polygons(),
        pedestrians=[],
        robot_pose=((0.0, 0.0), 0.0),
    )

    solid = grid.query(POIQuery(x=0.5, y=0.5, query_type=POIQueryType.POINT))
    hole = grid.query(POIQuery(x=2.0, y=2.0, query_type=POIQueryType.POINT))

    assert solid.occupancy > 0.0
    assert hole.occupancy == 0.0


def test_large_polygon_fill_matches_strict_containment_at_every_cell_center() -> None:
    """Block classification preserves holes, exact edges, and partial blocks."""
    config = GridConfig(resolution=1.0, width=61.0, height=61.0)
    polygon = Polygon(
        [(-10.0, 0.5), (70.0, 0.5), (70.0, 70.0), (40.5, 70.0), (-10.0, 39.5)],
        holes=[[(20.5, 20.5), (36.5, 20.5), (36.5, 36.5), (20.5, 36.5)]],
    )
    x, y = np.meshgrid(np.arange(61) + 0.5, np.arange(61) + 0.5)
    inside = contains_xy(polygon, x, y)
    actual = np.full((61, 61), 0.25, dtype=np.float32)
    actual[10, 10] = 1.0
    expected = actual.copy()
    expected[inside & (expected < 0.75)] = 0.75

    count = rasterize_polygon(polygon, actual, config, value=0.75)

    assert count == np.count_nonzero(inside)
    assert actual.tobytes() == expected.tobytes()
