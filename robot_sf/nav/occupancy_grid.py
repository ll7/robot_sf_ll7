"""Occupancy Grid Extension for robot_sf Navigation Module.

This module extends the collision-checking capabilities of `occupancy.py`
with a rasterized occupancy grid representation. It provides:

1. Grid Generation: Convert continuous obstacles and pedestrians to discrete grid
2. Gymnasium Integration: Support Box observations with occupancy channels
3. POI Queries: Query specific points or regions for occupancy information
4. Visualization: Pygame rendering of occupancy grids
5. Multi-channel Support: Obstacle, pedestrian, robot occupancy channels

The implementation maintains backward compatibility with existing `occupancy.py`
collision checking while adding new grid-based functionality.

Architecture:
- OccupancyGrid: Main container managing multiple occupancy layers
- GridChannel: Individual occupancy layer (obstacles, peds, robot, etc.)
- GridConfig: Configuration specification for grid parameters
- POIQuery / POIResult: Query API for occupancy information

Performance Targets:
- Grid generation: <5ms per frame
- POI queries: <1ms for single-point queries
- Rendering: 30+ FPS on typical hardware

Constitution Compliance:
- Principle I (Deterministic): All grid generation seeded from global RNG
- Principle II (Factory): Factory-provided via environment_factory
- Principle IV (Config): Unified config integration
- Principle VII (Backward Compat): Extends occupancy.py without modifying existing API
- Principle XII (Logging): Structured logging via Loguru

Example Usage:
```python
from robot_sf.nav.occupancy_grid import OccupancyGrid, GridConfig
from robot_sf.common.types import RobotPose

# Create a grid
config = GridConfig(
    resolution=0.1,  # 10cm per cell
    width=10.0,  # 10m width
    height=10.0,  # 10m height
    channels=["obstacles", "pedestrians", "robot"],
)
grid = OccupancyGrid(config=config)

# Update with obstacles and pedestrians
obstacles = [...]  # List of line segments
pedestrians = [...]  # List of (x, y, r) circles
robot_pose = RobotPose(x=5.0, y=5.0, theta=0.0)

occupancy_array = grid.generate(
    obstacles=obstacles, pedestrians=pedestrians, robot_pose=robot_pose, ego_frame=False
)

# Query a point of interest
from robot_sf.nav.occupancy_grid import POIQuery, POIQueryType

query = POIQuery(x=5.5, y=5.5, query_type=POIQueryType.POINT)
result = grid.query(query)
print(f"Occupancy at (5.5, 5.5): {result.occupancy}")

# Render visualization
grid.render_pygame(surface=my_pygame_surface, robot_pose=robot_pose)
```
"""

from __future__ import annotations

import importlib
import math
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Any

import numpy as np
from loguru import logger
from shapely.geometry import MultiPolygon as _ShapelyMultiPolygon
from shapely.geometry import Point as _ShapelyPoint
from shapely.geometry import Polygon as _ShapelyPolygon
from shapely.prepared import PreparedGeometry, prep

from robot_sf.common.validation import _require_finite

if TYPE_CHECKING:
    from robot_sf.common.types import Circle2D, Line2D, RobotPose

from robot_sf.nav import occupancy_grid_rasterization as rasterization
from robot_sf.nav import occupancy_grid_utils as grid_utils

# Threshold below which a cell/region is treated as free for spawning or visualization.
OCCUPANCY_FREE_THRESHOLD = 0.05
_PYGAME_UNLOADED = object()
pygame: Any = _PYGAME_UNLOADED
_StaticObstacleLayerCacheKey = tuple[Any, ...]


def _load_pygame():
    """Import pygame only when optional occupancy-grid rendering is requested.

    Returns:
        module | None: Imported pygame module, or ``None`` when unavailable.
    """
    global pygame
    if pygame is not _PYGAME_UNLOADED:
        return pygame
    try:
        pygame = importlib.import_module("pygame")
    except ImportError:  # pragma: no cover - handled at runtime
        pygame = None
        return None
    return pygame


class GridChannel(Enum):
    """Occupancy grid channel identifiers."""

    OBSTACLES = "obstacles"
    PEDESTRIANS = "pedestrians"
    ROBOT = "robot"
    COMBINED = "combined"  # Aggregated occupancy


OBSERVATION_CHANNEL_ORDER: tuple[GridChannel, ...] = (
    GridChannel.OBSTACLES,
    GridChannel.PEDESTRIANS,
    GridChannel.ROBOT,
    GridChannel.COMBINED,
)
"""Canonical order for occupancy grid observation channels."""


class POIQueryType(Enum):
    """Types of point-of-interest queries."""

    POINT = "point"  # Single point query
    CIRCLE = "circle"  # Circular region query
    RECT = "rect"  # Rectangular region query
    LINE = "line"  # Line segment query


@dataclass
class GridConfig:
    """Configuration for occupancy grid generation.

    Attributes:
        resolution: Grid cell size in world units (default: 0.1m)
        width: Grid width in world units (default: 20.0m)
        height: Grid height in world units (default: 20.0m)
        channels: List of channels to generate (default: obstacles, pedestrians)
        dtype: NumPy data type for grid values (default: float32)
        max_distance: Max distance for continuous occupancy (default: 0.5m)
        use_ego_frame: Whether to use robot's ego frame (default: False)
        robot_radius: Radius for rasterizing the robot channel (default: 0.3m).
            This only affects the optional ``robot`` grid channel and does not
            inflate obstacle cells or change collision checks. If the ``robot``
            channel is not included in ``channels``, this value is unused.
        center_on_robot: When False (default), world-frame grids start at (0,0); when True,
            grids translate to keep the robot near center without rotating axes.
        cell_centered_circles: When True, test circular occupancy at cell centres;
            False retains the legacy corner-aligned circle rasterizer.
        intersected_wall_cells: Trace walls through the cells they cross
            instead of rounding both ends first. Current planners use this.
            False retains the legacy lines.
        pedestrian_observation_version: v1 uses the frozen pedestrian grid radius.
            v2 uses the configured pedestrian body radius.

    Invariants:
        - resolution is finite and > 0
        - width is finite and > 0
        - height is finite and > 0
        - max_distance is finite
        - len(channels) > 0
        - dtype in (float16, float32, float64, uint8)
        - robot_radius is finite and > 0
    """

    resolution: float = 0.1
    width: float = 20.0
    height: float = 20.0
    channels: list[GridChannel] = field(
        default_factory=lambda: [
            GridChannel.OBSTACLES,
            GridChannel.PEDESTRIANS,
        ]
    )
    dtype: type = np.float32
    max_distance: float = 0.5
    use_ego_frame: bool = False
    # Standalone robot-channel rasterization uses a 0.3 m marker.
    # Collision geometry comes from the configured robot, independent of this channel.
    robot_radius: float = 0.3
    center_on_robot: bool = False
    cell_centered_circles: bool = False
    pedestrian_observation_version: str = "v1"
    intersected_wall_cells: bool = False

    def __post_init__(self):
        """Validate configuration parameters."""
        _require_finite("resolution", self.resolution)
        _require_finite("width", self.width)
        _require_finite("height", self.height)
        _require_finite("max_distance", self.max_distance)
        _require_finite("robot_radius", self.robot_radius)
        if self.resolution <= 0:
            raise ValueError(f"resolution must be > 0, got {self.resolution}")
        if self.width <= 0:
            raise ValueError(f"width must be > 0, got {self.width}")
        if self.height <= 0:
            raise ValueError(f"height must be > 0, got {self.height}")
        if not self.channels:
            raise ValueError("channels must not be empty")
        if self.robot_radius <= 0:
            raise ValueError(f"robot_radius must be > 0, got {self.robot_radius}")
        if not isinstance(self.center_on_robot, bool):
            raise ValueError("center_on_robot must be a boolean")
        if not isinstance(self.cell_centered_circles, bool):
            raise ValueError("cell_centered_circles must be a boolean")

        if self.pedestrian_observation_version not in ("v1", "v2"):
            raise ValueError("pedestrian_observation_version must be v1 or v2")

        # Validate dtype
        valid_dtypes = (np.float16, np.float32, np.float64, np.uint8)
        if self.dtype not in valid_dtypes:
            raise ValueError(f"dtype must be one of {valid_dtypes}, got {self.dtype}")

        logger.debug(
            "GridConfig initialized: "
            f"resolution={self.resolution}, "
            f"size=({self.width}x{self.height}), "
            f"channels={[c.value for c in self.channels]}"
        )

    @property
    def grid_width(self) -> int:
        """Number of cells in width direction (columns)."""
        return int(np.ceil(self.width / self.resolution))

    @property
    def grid_height(self) -> int:
        """Number of cells in height direction (rows)."""
        return int(np.ceil(self.height / self.resolution))

    @property
    def num_channels(self) -> int:
        """Number of occupancy channels."""
        return len(self.channels)


@dataclass
class POIQuery:
    """Point-of-Interest query specification.

    Attributes:
        x: X coordinate (world units or ego frame)
        y: Y coordinate (world units or ego frame)
        query_type: Type of query (POINT, CIRCLE, RECT, LINE)
        radius: Radius for CIRCLE query (default: 0.1m)
        width: Width for RECT query (default: 0.1m)
        height: Height for RECT query (default: 0.1m)
        x2: End X for LINE query
        y2: End Y for LINE query
        channels: Specific channels to query (default: all)

    Invariants:
        - x, y are finite numbers
        - radius, width, height > 0 for their respective query types
    """

    x: float
    y: float
    query_type: POIQueryType = POIQueryType.POINT
    radius: float = 0.1
    width: float = 0.1
    height: float = 0.1
    x2: float | None = None
    y2: float | None = None
    channels: list[GridChannel] | None = None

    def __post_init__(self):
        """Validate query parameters."""
        if not (np.isfinite(self.x) and np.isfinite(self.y)):
            raise ValueError(f"Invalid coordinates: ({self.x}, {self.y})")

        if self.query_type == POIQueryType.CIRCLE and self.radius <= 0:
            raise ValueError(f"radius must be > 0 for CIRCLE query, got {self.radius}")

        if self.query_type == POIQueryType.RECT and (self.width <= 0 or self.height <= 0):
            raise ValueError(
                f"width and height must be > 0 for RECT query, got ({self.width}, {self.height})"
            )

        if self.query_type == POIQueryType.LINE:
            if self.x2 is None or self.y2 is None:
                raise ValueError("x2 and y2 required for LINE query")
            if not (np.isfinite(self.x2) and np.isfinite(self.y2)):
                raise ValueError(f"Invalid end coordinates: ({self.x2}, {self.y2})")


@dataclass
class POIResult:
    """Result of a point-of-interest query.

    Attributes:
        occupancy: Occupancy value for the query (per channel or aggregated)
        query_type: Type of query that produced this result
        num_cells: Number of cells affected by the query
        min_occupancy: Minimum occupancy value in query region
        max_occupancy: Maximum occupancy value in query region
        mean_occupancy: Mean occupancy value in query region
        channel_results: Per-channel occupancy values if channels were specified

    Invariants:
        - 0 <= occupancy <= 1 (for typical binary/continuous grids)
        - 0 <= min_occupancy <= mean_occupancy <= max_occupancy <= 1
        - num_cells >= 0
    """

    occupancy: float
    query_type: POIQueryType
    num_cells: int = 0
    min_occupancy: float = 0.0
    max_occupancy: float = 0.0
    mean_occupancy: float = 0.0
    channel_results: dict[GridChannel, float] = field(default_factory=dict)

    def __post_init__(self):
        """Validate result parameters."""
        if not np.isfinite(self.occupancy):
            raise ValueError(f"occupancy must be finite, got {self.occupancy}")
        if self.num_cells < 0:
            raise ValueError(f"num_cells must be >= 0, got {self.num_cells}")

    @property
    def is_occupied(self) -> bool:
        """Check if query region is occupied (occupancy > 0.1 threshold)."""
        return self.occupancy > 0.1

    @property
    def safe_to_spawn(self) -> bool:
        """Check if safe to spawn based on the free-space threshold."""
        return self.occupancy < OCCUPANCY_FREE_THRESHOLD

    @property
    def occupancy_fraction(self) -> float:
        """Return occupancy as a fraction [0, 1]."""
        return float(np.clip(self.occupancy, 0.0, 1.0))

    @property
    def per_channel_results(self) -> dict[GridChannel, float]:
        """Return per-channel occupancy breakdown."""
        return self.channel_results.copy()


@dataclass(frozen=True)
class RobotPoseRecord:
    """Lightweight wrapper to store the last robot pose with safe equality semantics."""

    position: tuple[float, float]
    theta: float

    def __iter__(self):
        """Iterate position and heading for tuple unpacking."""
        yield self.position
        yield self.theta

    def __eq__(self, other: object) -> bool:
        """Compare pose using tolerance to absorb floating-point noise.

        Returns:
            bool: True if positions and headings match within tolerance.
        """
        try:
            pos, theta = other  # type: ignore[misc]
            pos_tuple = tuple(float(v) for v in pos)
            if len(pos_tuple) != 2:
                return False
            return math.isclose(float(theta), self.theta) and all(
                math.isclose(a, b) for a, b in zip(pos_tuple, self.position, strict=False)
            )
        except (TypeError, ValueError):
            return False

    def __hash__(self) -> int:
        """Hash pose consistently with approximate equality semantics.

        Returns:
            int: Hash derived from rounded position and heading.
        """
        return hash((round(self.position[0], 9), round(self.position[1], 9), round(self.theta, 9)))


class OccupancyGrid:
    """Main occupancy grid container and API.

    Manages generation, querying, and visualization of rasterized occupancy
    representation of the environment.

    Attributes:
        config: GridConfig specifying grid parameters
        _grid_data: NumPy array of shape [C, H, W] containing occupancy values
        _last_robot_pose: Last robot pose used for ego-frame transforms

    Invariants:
        - _grid_data has shape [C, H, W] matching config
        - All values in _grid_data are valid dtype and in [0, 1] range
    """

    def __init__(self, config: GridConfig):
        """Initialize occupancy grid.

        Args:
            config: Grid configuration parameters

        Raises:
            ValueError: If configuration is invalid
        """
        self.config = config
        self._grid_data: np.ndarray | None = None
        # Private reusable rasterization buffer (issue #6460). Kept separate from
        # ``_grid_data`` so ``is_initialized`` stays False until the first generate().
        self._grid_buffer: np.ndarray | None = None
        self._last_robot_pose: RobotPoseRecord | None = None
        self._grid_origin: tuple[float, float] | None = None
        self._last_use_ego_frame: bool = False
        self._prepared_obstacles: list[PreparedGeometry] | None = None
        self._obstacle_polygons: list[Any] = []
        self._obstacle_polygons_cache_key: tuple[Any, ...] | None = None
        self._static_obstacle_layer_cache_key: _StaticObstacleLayerCacheKey | None = None
        self._static_obstacle_layer_cache: np.ndarray | None = None

        logger.debug(
            f"OccupancyGrid initialized: "
            f"{self.config.grid_width}x{self.config.grid_height}x"
            f"{self.config.num_channels} cells"
        )

    @staticmethod
    def _parse_robot_pose(robot_pose: RobotPose) -> tuple[float, float, float]:
        """Return finite ``(x, y, theta)`` values from a RobotPose tuple-like value."""
        try:
            position, theta = robot_pose
            x, y = position
        except (TypeError, ValueError) as exc:
            raise TypeError(
                "robot_pose must be a tuple like ((x, y), theta) or (array, theta)"
            ) from exc

        pose = (float(x), float(y), float(theta))
        if not all(np.isfinite(value) for value in pose):
            raise ValueError(f"robot_pose values must be finite, got {pose}")
        return pose

    @staticmethod
    def _line_cache_signature(obstacles: list[Line2D]) -> tuple[Any, ...]:
        """Return a stable signature for obstacle line input."""

        signature: list[Any] = []
        for obstacle in obstacles:
            try:
                start, end = obstacle
                signature.append(
                    (
                        (float(start[0]), float(start[1])),
                        (float(end[0]), float(end[1])),
                    )
                )
            except (TypeError, ValueError, IndexError):
                signature.append(repr(obstacle))
        return tuple(signature)

    @staticmethod
    def _polygon_cache_signature(obstacle_polygons: list[Any] | None) -> tuple[Any, ...]:
        """Return a stable signature for optional filled obstacle geometry."""

        if not obstacle_polygons:
            return ()

        signature: list[Any] = []
        for polygon in obstacle_polygons:
            if isinstance(polygon, (_ShapelyPolygon, _ShapelyMultiPolygon)):
                signature.append(("shapely", polygon.wkb))
                continue
            try:
                signature.append(tuple((float(vertex[0]), float(vertex[1])) for vertex in polygon))
            except (TypeError, ValueError, IndexError):
                signature.append(repr(polygon))
        return tuple(signature)

    def _build_static_obstacle_layer_cache_key(
        self,
        obstacles: list[Line2D],
        obstacle_polygons: list[Any] | None,
        grid_origin_x: float,
        grid_origin_y: float,
    ) -> _StaticObstacleLayerCacheKey:
        """Build the cache key for fixed-origin world-frame obstacle layers.

        Returns:
            Tuple key describing grid geometry and static obstacle inputs.
        """

        return (
            self.config.grid_height,
            self.config.grid_width,
            self.config.width,
            self.config.height,
            self.config.resolution,
            self.config.intersected_wall_cells,
            np.dtype(self.config.dtype).str,
            grid_origin_x,
            grid_origin_y,
            self._line_cache_signature(obstacles),
            self._polygon_cache_signature(obstacle_polygons),
        )

    def _get_or_create_static_obstacle_layer(
        self,
        obstacles: list[Line2D],
        obstacle_polygons: list[Any] | None,
        grid_origin_x: float,
        grid_origin_y: float,
    ) -> np.ndarray:
        """Return a cached fixed-origin obstacle layer, rasterizing on cache miss."""

        cache_key = self._build_static_obstacle_layer_cache_key(
            obstacles,
            obstacle_polygons,
            grid_origin_x,
            grid_origin_y,
        )
        if (
            self._static_obstacle_layer_cache_key == cache_key
            and self._static_obstacle_layer_cache is not None
        ):
            logger.debug("Reused cached static obstacle layer")
            return self._static_obstacle_layer_cache

        layer = np.zeros((self.config.grid_height, self.config.grid_width), dtype=self.config.dtype)
        num_rasterized = rasterization.rasterize_obstacles(
            obstacles,
            layer,
            self.config,
            grid_origin_x,
            grid_origin_y,
            value=1.0,
        )
        logger.debug(f"Rasterized {num_rasterized} obstacles")
        if obstacle_polygons:
            filled = 0
            for polygon in obstacle_polygons:
                filled += rasterization.rasterize_polygon(
                    polygon,
                    layer,
                    self.config,
                    grid_origin_x,
                    grid_origin_y,
                    value=1.0,
                )
            logger.debug("Filled {} obstacle cells via polygon rasterization", filled)

        self._static_obstacle_layer_cache_key = cache_key
        self._static_obstacle_layer_cache = layer
        return layer

    @staticmethod
    def _validate_generate_inputs(
        obstacles: list[Line2D],
        pedestrians: list[Circle2D] | tuple[np.ndarray, np.ndarray],
    ) -> None:
        """Validate types of generate inputs.

        Raises:
            TypeError: If obstacles or pedestrians are not lists or array tuples.
        """
        if not isinstance(obstacles, list):
            logger.error("Invalid obstacles type: {}, expected list", type(obstacles).__name__)
            raise TypeError(f"obstacles must be list, got {type(obstacles)}")
        if isinstance(pedestrians, tuple) and len(pedestrians) == 2:
            positions, radii = pedestrians
            if not isinstance(positions, np.ndarray) or not isinstance(radii, np.ndarray):
                logger.error(
                    "Invalid pedestrians array tuple: positions and radii must be np.ndarray"
                )
                raise TypeError(
                    "pedestrians tuple must contain (np.ndarray positions, np.ndarray radii)"
                )
            if positions.ndim != 2 or positions.shape[1] != 2:
                raise ValueError(
                    f"pedestrians positions must have shape (N, 2), got {positions.shape}"
                )
            if radii.ndim != 1 or radii.shape[0] != positions.shape[0]:
                raise ValueError(
                    "pedestrians radii must have shape (N,) matching positions, "
                    f"got {radii.shape} for {positions.shape}"
                )
        elif not isinstance(pedestrians, list):
            logger.error("Invalid pedestrians type: {}, expected list", type(pedestrians).__name__)
            raise TypeError(f"pedestrians must be list, got {type(pedestrians)}")

    def _compute_grid_origin(
        self, use_ego_frame: bool, robot_x: float, robot_y: float
    ) -> tuple[float, float]:
        """Compute grid origin based on frame mode and robot position.

        Returns:
            tuple[float, float]: Grid origin (x, y) in world coordinates.
        """
        if use_ego_frame:
            grid_origin_x = -self.config.width / 2
            grid_origin_y = -self.config.height / 2
            logger.debug("Ego-frame grid origin: ({:.2f}, {:.2f})", grid_origin_x, grid_origin_y)
        elif self.config.center_on_robot:
            grid_origin_x = robot_x - self.config.width / 2
            grid_origin_y = robot_y - self.config.height / 2
            logger.debug(
                "World-frame grid centered on robot: origin=({:.2f}, {:.2f})",
                grid_origin_x,
                grid_origin_y,
            )
        else:
            grid_origin_x = 0.0
            grid_origin_y = 0.0
        return grid_origin_x, grid_origin_y

    def _transform_to_ego_frame(  # noqa: C901
        self,
        obstacles: list[Line2D],
        obstacle_polygons: list[Any] | None,
        pedestrians: list[Circle2D] | tuple[np.ndarray, np.ndarray],
    ) -> tuple[list[Line2D], list[Any] | None, list[Circle2D] | tuple[np.ndarray, np.ndarray]]:
        """Transform obstacles, polygons, and pedestrians into the robot ego frame.

        Uses a vectorized NumPy transform with precomputed trigonometric values
        instead of per-endpoint scalar ``world_to_ego`` calls (issue #6493).

        Returns:
            Tuple of (transformed_obstacles, transformed_polygons, transformed_pedestrians).
        """
        robot_x, robot_y = self._last_robot_pose.position  # type: ignore[union-attr]
        theta = self._last_robot_pose.theta  # type: ignore[union-attr]
        cos_t = np.cos(-theta)
        sin_t = np.sin(-theta)

        def _transform_xy(pts: np.ndarray) -> np.ndarray:
            """Apply the ego-frame rotation+translation to an (N, 2) point array.

            Returns:
                Transformed (N, 2) array in ego-frame coordinates.
            """
            dx = pts[:, 0] - robot_x
            dy = pts[:, 1] - robot_y
            out = np.empty_like(pts)
            out[:, 0] = dx * cos_t - dy * sin_t
            out[:, 1] = dx * sin_t + dy * cos_t
            return out

        def _to_ego_polygon(polygon: Any) -> Any:
            """Transform polygonal obstacle geometry into the robot ego frame.

            Returns:
                Polygon-like geometry in ego-frame coordinates.
            """
            if isinstance(polygon, _ShapelyMultiPolygon):
                return _ShapelyMultiPolygon(
                    [_to_ego_polygon(poly) for poly in polygon.geoms if not poly.is_empty]
                )
            if isinstance(polygon, _ShapelyPolygon):
                shape = polygon if polygon.is_valid else polygon.buffer(0)
                if shape.is_empty:
                    return shape
                if isinstance(shape, _ShapelyMultiPolygon):
                    return _ShapelyMultiPolygon(
                        [_to_ego_polygon(poly) for poly in shape.geoms if not poly.is_empty]
                    )
                ext_coords = np.asarray(shape.exterior.coords[:-1], dtype=float)
                ext_ego = _transform_xy(ext_coords)
                exterior = [tuple(row) for row in ext_ego]
                interiors = []
                for ring in shape.interiors:
                    ring_coords = np.asarray(ring.coords[:-1], dtype=float)
                    ring_ego = _transform_xy(ring_coords)
                    interiors.append([tuple(row) for row in ring_ego])
                return _ShapelyPolygon(exterior, interiors)
            verts = np.asarray(polygon, dtype=float)
            ego_verts = _transform_xy(verts)
            return _ShapelyPolygon([tuple(row) for row in ego_verts])

        # Vectorized obstacle endpoint transform
        if obstacles:
            obs_pts = np.array(
                [(seg[0][0], seg[0][1], seg[1][0], seg[1][1]) for seg in obstacles],
                dtype=float,
            )
            starts = _transform_xy(obs_pts[:, :2])
            ends = _transform_xy(obs_pts[:, 2:])
            transformed_obstacles: list[Line2D] = [
                ((float(starts[i, 0]), float(starts[i, 1])), (float(ends[i, 0]), float(ends[i, 1])))
                for i in range(len(obstacles))
            ]
        else:
            transformed_obstacles = []

        transformed_polygons: list[Any] | None = None
        if obstacle_polygons is not None:
            transformed_polygons = [_to_ego_polygon(polygon) for polygon in obstacle_polygons]

        # Vectorized pedestrian center transform
        if isinstance(pedestrians, tuple):
            positions, radii = pedestrians
            if positions.shape[0] > 0:
                ped_ego = _transform_xy(np.asarray(positions, dtype=float))
                transformed_pedestrians: list[Circle2D] | tuple[np.ndarray, np.ndarray] = (
                    ped_ego,
                    np.asarray(radii, dtype=float),
                )
            else:
                transformed_pedestrians = (positions, radii)
        elif pedestrians:
            ped_pts = np.array(
                [(circ[0][0], circ[0][1]) for circ in pedestrians],
                dtype=float,
            )
            ped_ego = _transform_xy(ped_pts)
            transformed_pedestrians = [
                ((float(ped_ego[i, 0]), float(ped_ego[i, 1])), pedestrians[i][1])
                for i in range(len(pedestrians))
            ]
        else:
            transformed_pedestrians = []

        return transformed_obstacles, transformed_polygons, transformed_pedestrians

    def _rasterize_channels(
        self,
        transformed_obstacles: list[Line2D],
        transformed_polygons: list[Any] | None,
        transformed_pedestrians: list[Circle2D] | tuple[np.ndarray, np.ndarray],
        robot_pose: RobotPose,
        use_ego_frame: bool,
        grid_origin_x: float,
        grid_origin_y: float,
    ) -> None:
        """Rasterize all configured channels into ``self._grid_data``."""
        for channel_idx, channel in enumerate(self.config.channels):
            if channel == GridChannel.COMBINED:
                continue

            if channel == GridChannel.OBSTACLES:
                self._rasterize_obstacle_channel(
                    channel_idx,
                    transformed_obstacles,
                    transformed_polygons,
                    use_ego_frame,
                    grid_origin_x,
                    grid_origin_y,
                )
            elif channel == GridChannel.PEDESTRIANS:
                if isinstance(transformed_pedestrians, tuple):
                    positions, radii = transformed_pedestrians
                    num_rasterized = rasterization.rasterize_pedestrians_array(
                        positions,
                        radii,
                        self._grid_data[channel_idx],
                        self.config,
                        grid_origin_x,
                        grid_origin_y,
                        value=1.0,
                    )
                else:
                    num_rasterized = rasterization.rasterize_pedestrians(
                        transformed_pedestrians,
                        self._grid_data[channel_idx],
                        self.config,
                        grid_origin_x,
                        grid_origin_y,
                        value=1.0,
                    )
                logger.debug("Rasterized {} pedestrians", num_rasterized)
            elif channel == GridChannel.ROBOT:
                self._rasterize_robot_channel(
                    channel_idx, robot_pose, use_ego_frame, grid_origin_x, grid_origin_y
                )

    def _rasterize_obstacle_channel(
        self,
        channel_idx: int,
        transformed_obstacles: list[Line2D],
        transformed_polygons: list[Any] | None,
        use_ego_frame: bool,
        grid_origin_x: float,
        grid_origin_y: float,
    ) -> None:
        """Rasterize obstacle lines and polygons into one channel layer."""
        if not use_ego_frame and not self.config.center_on_robot:
            self._grid_data[channel_idx] = self._get_or_create_static_obstacle_layer(
                transformed_obstacles,
                transformed_polygons,
                grid_origin_x,
                grid_origin_y,
            )
        else:
            num_rasterized = rasterization.rasterize_obstacles(
                transformed_obstacles,
                self._grid_data[channel_idx],
                self.config,
                grid_origin_x,
                grid_origin_y,
                value=1.0,
            )
            logger.debug("Rasterized {} obstacles", num_rasterized)
            if transformed_polygons:
                filled = 0
                for polygon in transformed_polygons:
                    filled += rasterization.rasterize_polygon(
                        polygon,
                        self._grid_data[channel_idx],
                        self.config,
                        grid_origin_x,
                        grid_origin_y,
                        value=1.0,
                    )
                logger.debug("Filled {} obstacle cells via polygon rasterization", filled)

    def _rasterize_robot_channel(
        self,
        channel_idx: int,
        robot_pose: RobotPose,
        use_ego_frame: bool,
        grid_origin_x: float,
        grid_origin_y: float,
    ) -> None:
        """Rasterize the robot as a circle into one channel layer."""
        robot_radius = self.config.robot_radius
        robot_pose_for_grid = robot_pose
        if use_ego_frame and self._last_robot_pose is not None:
            ego_x, ego_y = grid_utils.world_to_ego(
                robot_pose[0][0], robot_pose[0][1], self._last_robot_pose
            )  # type: ignore[arg-type]
            robot_pose_for_grid = ((ego_x, ego_y), robot_pose[1])
        success = rasterization.rasterize_robot(
            robot_pose_for_grid,
            robot_radius,
            self._grid_data[channel_idx],
            self.config,
            grid_origin_x,
            grid_origin_y,
            value=1.0,
        )
        logger.debug("Rasterized robot: {}", success)

    def _compute_combined_channel(self) -> None:
        """Compute the combined channel as the element-wise max of all other channels."""
        if GridChannel.COMBINED not in self.config.channels:
            return
        combined_idx = self.config.channels.index(GridChannel.COMBINED)
        source_indices = [
            idx for idx, ch in enumerate(self.config.channels) if ch != GridChannel.COMBINED
        ]
        if source_indices:
            np.maximum.reduce(
                self._grid_data[source_indices],
                axis=0,
                out=self._grid_data[combined_idx],
            )
        else:
            self._grid_data[combined_idx].fill(0)
        logger.debug("Generated combined channel from {} indices", source_indices)

    def _update_prepared_obstacle_cache(self, transformed_polygons: list[Any] | None) -> None:
        """Cache prepared obstacle geometries, re-preparing only when input changes."""
        new_polygons = transformed_polygons or []
        new_polygons_key = self._polygon_cache_signature(transformed_polygons)
        if new_polygons_key != self._obstacle_polygons_cache_key or (
            new_polygons and self._prepared_obstacles is None
        ):
            self._obstacle_polygons = new_polygons
            self._prepared_obstacles = self._prepare_obstacles(new_polygons)
            self._obstacle_polygons_cache_key = new_polygons_key
        else:
            self._obstacle_polygons = new_polygons
            logger.debug("Reused cached prepared obstacle geometries")

    def generate(
        self,
        obstacles: list[Line2D],
        pedestrians: list[Circle2D] | tuple[np.ndarray, np.ndarray],
        robot_pose: RobotPose,
        ego_frame: bool = False,
        obstacle_polygons: list[Any] | None = None,
    ) -> np.ndarray:
        """Generate occupancy grid from obstacles and pedestrians.

        Args:
            obstacles: List of line segment obstacles
            obstacle_polygons: Optional list of polygon vertices for filled obstacles
            pedestrians: List of circular pedestrian objects, or a tuple of
                ``(positions, radii)`` NumPy arrays with shapes ``(N, 2)`` and
                ``(N,)`` respectively (issue #6493).
            robot_pose: Robot's current pose
            ego_frame: If True, generate grid in robot's ego frame;
                      if False, use world frame

        Returns:
            Occupancy array of shape [C, H, W] with values in [0, 1]

        Raises:
            ValueError: If inputs are invalid or incompatible

        Performance:
            - O(N*M) where N = grid cells, M = obstacles+pedestrians
            - Target: <5ms for typical 200x200 grid with 10-20 obstacles
        """
        self._validate_generate_inputs(obstacles, pedestrians)

        use_ego_frame = ego_frame or self.config.use_ego_frame
        self._last_use_ego_frame = use_ego_frame
        robot_x, robot_y, robot_theta = self._parse_robot_pose(robot_pose)
        self._last_robot_pose = RobotPoseRecord((robot_x, robot_y), robot_theta)

        grid_origin_x, grid_origin_y = self._compute_grid_origin(use_ego_frame, robot_x, robot_y)
        self._grid_origin = (grid_origin_x, grid_origin_y)

        shape = (
            self.config.num_channels,
            self.config.grid_height,
            self.config.grid_width,
        )
        if not all(dim > 0 for dim in shape):
            raise ValueError(f"Invalid grid shape: {shape}")
        # Reuse a pre-allocated buffer across steps; the grid shape is fixed for
        # the instance lifetime, so only the first call allocates (issue #6460).
        if (
            self._grid_buffer is None
            or self._grid_buffer.shape != shape
            or self._grid_buffer.dtype != self.config.dtype
        ):
            self._grid_buffer = np.zeros(shape, dtype=self.config.dtype)
        else:
            self._grid_buffer.fill(0)
        self._grid_data = self._grid_buffer

        num_peds = pedestrians[0].shape[0] if isinstance(pedestrians, tuple) else len(pedestrians)
        logger.debug(
            "Generating grid: shape={}, obstacles={}, pedestrians={}, "
            "ego_frame={}, origin=({:.2f}, {:.2f})",
            shape,
            len(obstacles),
            num_peds,
            use_ego_frame,
            grid_origin_x,
            grid_origin_y,
        )

        if use_ego_frame:
            transformed_obstacles, transformed_polygons, transformed_pedestrians = (
                self._transform_to_ego_frame(obstacles, obstacle_polygons, pedestrians)
            )
        else:
            transformed_obstacles = obstacles
            transformed_polygons = obstacle_polygons
            transformed_pedestrians = pedestrians

        self._rasterize_channels(
            transformed_obstacles,
            transformed_polygons,
            transformed_pedestrians,
            robot_pose,
            use_ego_frame,
            grid_origin_x,
            grid_origin_y,
        )
        self._compute_combined_channel()
        self._update_prepared_obstacle_cache(transformed_polygons)

        return self._grid_data

    def query(self, query: POIQuery) -> POIResult:  # noqa: C901,PLR0912,PLR0915
        """Query occupancy at point(s) of interest.

        Point queries map world or ego-frame coordinates into cells with
        floor-style indexing. Coordinates outside the generated grid are
        clamped to the nearest edge cell; region and line queries only include
        cells that intersect the grid. Non-finite query coordinates are rejected
        by :class:`POIQuery` before this method runs.

        Args:
            query: POI query specification

        Returns:
            POIResult with occupancy information for the query

        Raises:
            ValueError: If query is invalid or grid not generated
            RuntimeError: If grid has not been generated

        Performance:
            - Single point: O(1)
            - Circular region: O(π * r²)
            - Rectangular region: O(w * h)
            - Line segment: O(length / resolution)
        """
        if self._grid_data is None:
            logger.error("Query called before grid generation")
            raise RuntimeError("Grid has not been generated yet. Call generate() first.")

        origin_x, origin_y = self._grid_origin or (0.0, 0.0)

        # Convert query coordinates into grid frame (ego/world)
        query_x, query_y = query.x, query.y
        if self._last_use_ego_frame:
            if self._last_robot_pose is None:
                raise RuntimeError("Cannot query ego-frame grid without a robot pose.")
            query_x, query_y = grid_utils.world_to_ego(query.x, query.y, self._last_robot_pose)  # type: ignore[arg-type]

        local_x = query_x - origin_x
        local_y = query_y - origin_y
        grid_col = int(local_x / self.config.resolution)
        grid_row = int(local_y / self.config.resolution)

        grid_col = int(np.clip(grid_col, 0, self.config.grid_width - 1))
        grid_row = int(np.clip(grid_row, 0, self.config.grid_height - 1))

        # Track cells to query based on query type
        cells_to_check: list[tuple[int, int]] = []

        contains_obstacle = False
        if query.query_type == POIQueryType.POINT:
            self._ensure_prepared_obstacles()
            if self._prepared_obstacles:
                pt = _ShapelyPoint(query_x, query_y)
                contains_obstacle = any(poly.contains(pt) for poly in self._prepared_obstacles)

        if query.query_type == POIQueryType.POINT:
            # Single cell query
            cells_to_check = [(grid_row, grid_col)]

        elif query.query_type == POIQueryType.CIRCLE:
            # Circular AOI: find all cells within radius
            radius_cells = int(query.radius / self.config.resolution) + 1
            for dx in range(-radius_cells, radius_cells + 1):
                for dy in range(-radius_cells, radius_cells + 1):
                    dist = math.sqrt(dx**2 + dy**2) * self.config.resolution
                    if dist <= query.radius:
                        row = grid_row + dy
                        col = grid_col + dx
                        if 0 <= col < self.config.grid_width and 0 <= row < self.config.grid_height:
                            cells_to_check.append((row, col))

        elif query.query_type == POIQueryType.RECT:
            # Rectangular AOI: find all cells in rectangle
            half_width = query.width / (2 * self.config.resolution)
            half_height = query.height / (2 * self.config.resolution)
            for dx in range(-int(half_width) - 1, int(half_width) + 2):
                for dy in range(-int(half_height) - 1, int(half_height) + 2):
                    row = grid_row + dy
                    col = grid_col + dx
                    if 0 <= col < self.config.grid_width and 0 <= row < self.config.grid_height:
                        cells_to_check.append((row, col))

        elif query.query_type == POIQueryType.LINE:
            # Line segment query: use Bresenham's line
            if query.x2 is None or query.y2 is None:
                raise ValueError("x2 and y2 required for LINE query")
            x2, y2 = query.x2, query.y2
            if self._last_use_ego_frame and self._last_robot_pose is not None:
                x2, y2 = grid_utils.world_to_ego(query.x2, query.y2, self._last_robot_pose)  # type: ignore[arg-type]
            grid_x2 = int((x2 - origin_x) / self.config.resolution)
            grid_y2 = int((y2 - origin_y) / self.config.resolution)
            line_rows, line_cols = rasterization._bresenham_line(
                row0=grid_row,
                col0=grid_col,
                row1=grid_y2,
                col1=grid_x2,
            )
            cells_to_check = [
                (row, col)
                for row, col in zip(line_rows.tolist(), line_cols.tolist(), strict=True)
                if 0 <= col < self.config.grid_width and 0 <= row < self.config.grid_height
            ]

        # Compute occupancy statistics
        if not cells_to_check:
            return POIResult(
                occupancy=0.0,
                query_type=query.query_type,
                num_cells=0,
                min_occupancy=0.0,
                max_occupancy=0.0,
                mean_occupancy=0.0,
            )

        # Respect optional channel filter
        selected_channels = query.channels or self.config.channels
        selected_channels = [ch for ch in selected_channels if ch in self.config.channels]
        channel_indices = [self.config.channels.index(ch) for ch in selected_channels]
        if not channel_indices:
            return POIResult(
                occupancy=0.0,
                query_type=query.query_type,
                num_cells=len(cells_to_check),
                min_occupancy=0.0,
                max_occupancy=0.0,
                mean_occupancy=0.0,
                channel_results={},
            )

        if contains_obstacle and GridChannel.OBSTACLES in selected_channels:
            channel_results = {
                ch: (1.0 if ch == GridChannel.OBSTACLES else 0.0) for ch in selected_channels
            }
            return POIResult(
                occupancy=1.0,
                query_type=query.query_type,
                num_cells=len(cells_to_check),
                min_occupancy=1.0,
                max_occupancy=1.0,
                mean_occupancy=1.0,
                channel_results=channel_results,
            )

        # Extract occupancy values from all channels (aggregate)
        rows = np.array([r for r, _c in cells_to_check], dtype=int)
        cols = np.array([c for _r, c in cells_to_check], dtype=int)

        channel_values = self._grid_data[channel_indices][:, rows, cols].astype(float, copy=False)
        per_cell_max = channel_values.max(axis=0)
        per_cell_max = np.clip(per_cell_max, 0.0, 1.0)

        channel_results = {
            ch: float(np.clip(channel_values[idx], 0.0, 1.0).mean())
            for idx, ch in enumerate(selected_channels)
        }

        # Compute statistics
        min_occ = float(per_cell_max.min()) if per_cell_max.size > 0 else 0.0
        max_occ = float(per_cell_max.max()) if per_cell_max.size > 0 else 0.0
        mean_occ = float(per_cell_max.mean()) if per_cell_max.size > 0 else 0.0

        logger.debug(
            f"Query {query.query_type.value} at ({query.x}, {query.y}): "
            f"occupancy={mean_occ:.3f}, cells={len(cells_to_check)}"
        )

        return POIResult(
            occupancy=mean_occ,
            query_type=query.query_type,
            num_cells=len(cells_to_check),
            min_occupancy=min_occ,
            max_occupancy=max_occ,
            mean_occupancy=mean_occ,
            channel_results=channel_results,
        )

    def _prepare_obstacles(self, polygons: list[Any]) -> list[PreparedGeometry] | None:
        """Prepare Shapely obstacle geometries for repeated containment queries.

        Returns:
            list[PreparedGeometry] | None: Prepared polygon geometries, or ``None``
            when no polygons are available.
        """
        if not polygons:
            return None
        prepared: list[PreparedGeometry] = []
        for poly in polygons:
            if isinstance(poly, PreparedGeometry):
                prepared.append(poly)
                continue
            elif isinstance(poly, _ShapelyMultiPolygon):
                shape = poly if poly.is_valid else poly.buffer(0)
            elif isinstance(poly, _ShapelyPolygon):
                shape = poly if poly.is_valid else poly.buffer(0)
            else:
                shape = _ShapelyPolygon(poly)
            if not shape.is_empty:
                prepared.append(prep(shape))
        return prepared

    def _ensure_prepared_obstacles(self) -> None:
        """Lazily build prepared obstacle geometry cache when polygons exist."""
        if self._prepared_obstacles is None and self._obstacle_polygons:
            self._prepared_obstacles = self._prepare_obstacles(self._obstacle_polygons)

    def __getstate__(self):
        """Customize pickling to drop non-serializable prepared geometries.

        Returns:
            dict: Serializable state without prepared geometries.
        """
        state = self.__dict__.copy()
        # Drop shapely prepared geometries to keep pickling safe
        state["_prepared_obstacles"] = None
        state["_obstacle_polygons_cache_key"] = None
        return state

    def __setstate__(self, state):
        """Restore pickled state."""
        self.__dict__.update(state)
        self._prepared_obstacles = None

    def render_pygame(
        self,
        surface,  # pygame.Surface
        robot_pose: RobotPose,
        scale: float = 1.0,
        alpha: int = 128,
    ) -> None:
        """Render occupancy grid using Pygame.

        Args:
            surface: Pygame surface to render to
            robot_pose: Robot's pose for visualization reference
            scale: Scale factor for rendering (pixels per cell)
            alpha: Alpha transparency [0-255]

        Raises:
            ValueError: If surface is invalid or grid not generated
            RuntimeError: If grid has not been generated

        Performance:
            - O(C * H * W) where C = channels, H = height, W = width
            - Target: 30+ FPS on typical 200x200 grid
        """
        if self._grid_data is None:
            raise RuntimeError("Grid has not been generated yet. Call generate() first.")

        pygame = _load_pygame()
        if pygame is None:
            raise RuntimeError("Pygame is required for occupancy grid rendering")

        if not (0 <= alpha <= 255):
            raise ValueError("alpha must be between 0 and 255")

        cell_size: int = max(1, round(scale))
        overlay = pygame.Surface(
            (self.config.grid_width * cell_size, self.config.grid_height * cell_size),
            pygame.SRCALPHA,
        )

        color_map: dict[GridChannel, tuple[int, int, int, int]] = {
            GridChannel.OBSTACLES: (255, 235, 128, alpha),  # light yellow
            GridChannel.PEDESTRIANS: (220, 80, 80, alpha),  # red tint
            GridChannel.ROBOT: (80, 140, 255, alpha),  # blue tint
            GridChannel.COMBINED: (255, 170, 120, alpha),  # orange overlay
        }

        for channel_idx, channel in enumerate(self.config.channels):
            channel_data = self._grid_data[channel_idx]
            rows, cols = np.nonzero(channel_data > 0)
            if rows.size == 0:
                continue

            color = color_map.get(channel, (200, 200, 200, alpha))
            for row, col in zip(rows, cols, strict=True):
                rect = pygame.Rect(int(col * cell_size), int(row * cell_size), cell_size, cell_size)
                overlay.fill(color, rect)

        surface.blit(overlay, (0, 0))
        logger.debug(
            "Rendered occupancy grid overlay: shape={} scale={} alpha={}",
            overlay.get_size(),
            scale,
            alpha,
        )

    def reset(self) -> None:
        """Reset the occupancy grid.

        Clears grid data and stored poses. Next call to generate() will
        regenerate the grid (reusing the pre-allocated buffer).
        """
        self._grid_data = None
        self._last_robot_pose = None
        logger.debug("Occupancy grid reset")

    @property
    def is_initialized(self) -> bool:
        """Check if grid has been generated."""
        return self._grid_data is not None

    @property
    def shape(self) -> tuple[int, int, int]:
        """Get grid shape [C, H, W]."""
        if self._grid_data is None:
            return (self.config.num_channels, self.config.grid_height, self.config.grid_width)
        return self._grid_data.shape

    def get_channel(self, channel: GridChannel) -> np.ndarray:
        """Get a specific channel data.

        Args:
            channel: Channel to retrieve

        Returns:
            2D numpy array of shape [H, W] for the channel

        Raises:
            RuntimeError: If grid not generated
            ValueError: If channel not in grid
        """
        if self._grid_data is None:
            logger.error(f"Attempted to get channel {channel.value} before grid generation")
            raise RuntimeError("Grid has not been generated yet.")

        if channel not in self.config.channels:
            logger.error(
                f"Invalid channel request: {channel.value}, available: "
                f"{[c.value for c in self.config.channels]}"
            )
            raise ValueError(f"Channel {channel.value} not in grid")

        channel_idx = self.config.channels.index(channel)
        return self._grid_data[channel_idx]

    def to_observation(self) -> np.ndarray:
        """Convert occupancy grid to gymnasium observation array.

        Returns grid data as numpy array suitable for gymnasium observation spaces.
        Array has shape [C, H, W] with dtype float32 and values in [0, 1].

        Returns:
            numpy array of shape [C, H, W] with dtype float32, values in [0, 1]

        Raises:
            RuntimeError: If grid has not been generated yet

        Example:
            >>> from robot_sf.nav.occupancy_grid import GridChannel, GridConfig, OccupancyGrid
            >>> config = GridConfig(
            ...     resolution=0.1,
            ...     width=10.0,
            ...     height=10.0,
            ...     channels=[
            ...         GridChannel.OBSTACLES,
            ...         GridChannel.PEDESTRIANS,
            ...         GridChannel.ROBOT,
            ...     ],
            ... )
            >>> grid = OccupancyGrid(config)
            >>> _ = grid.generate(obstacles=[], pedestrians=[], robot_pose=((5.0, 5.0), 0.0))
            >>> obs_array = grid.to_observation()
            >>> obs_array.shape  # (num_channels, height, width)
            (3, 100, 100)
            >>> obs_array.dtype
            dtype('float32')
            >>> float(obs_array.min()), float(obs_array.max())
            (0.0, 1.0)

        Notes:
            - This method is optimized for gymnasium/StableBaselines3 compatibility
            - Output is always float32 regardless of internal grid dtype
            - Values are guaranteed to be in [0, 1] range (clipped if necessary)
            - Channel order matches config.channels (e.g., [obstacles, pedestrians, combined])
        """
        if self._grid_data is None:
            raise RuntimeError(
                "Grid has not been generated yet. Call generate() before to_observation()."
            )

        # Convert to float32 if needed
        if self._grid_data.dtype != np.float32:
            obs_array = self._grid_data.astype(np.float32)
        else:
            # Make a copy to avoid modifying internal state
            obs_array = self._grid_data.copy()

        # Ensure values are in [0, 1] range (clip if needed)
        np.clip(obs_array, 0.0, 1.0, out=obs_array)

        logger.debug(
            f"Grid to observation: shape={obs_array.shape}, "
            f"dtype={obs_array.dtype}, "
            f"range=[{obs_array.min():.3f}, {obs_array.max():.3f}]"
        )

        return obs_array

    def metadata(self) -> dict[str, Any]:
        """Return metadata describing the most recently generated grid.

        Includes origin, resolution, physical size, frame flags, channel indices,
        and the robot pose used for rasterization.

        Raises:
            RuntimeError: If the grid has not been generated yet.

        Returns:
            dict[str, Any]: Metadata with origin, size, channel indices, and robot pose.
        """
        if self._grid_origin is None or self._last_robot_pose is None:
            raise RuntimeError("Grid has not been generated yet. Call generate() first.")

        def _channel_index(channel: GridChannel) -> int:
            """Return configured channel index, or ``-1`` when absent."""
            return self.config.channels.index(channel) if channel in self.config.channels else -1

        channel_indices = [_channel_index(channel) for channel in OBSERVATION_CHANNEL_ORDER]

        return {
            "origin": self._grid_origin,
            "resolution": self.config.resolution,
            "size": (self.config.width, self.config.height),
            "use_ego_frame": self._last_use_ego_frame,
            "center_on_robot": self.config.center_on_robot,
            "channels": [c.value for c in self.config.channels],
            "channel_indices": channel_indices,
            "robot_pose": (
                self._last_robot_pose.position[0],
                self._last_robot_pose.position[1],
                self._last_robot_pose.theta,
            ),
        }

    def metadata_observation(self) -> dict[str, np.ndarray]:
        """Convert grid metadata to observation-friendly numpy arrays.

        Returns:
            dict[str, np.ndarray]: Metadata fields converted to ndarray for gym observations.
        """
        meta = self.metadata()
        return {
            "origin": np.asarray(meta["origin"], dtype=np.float32),
            "resolution": np.asarray([meta["resolution"]], dtype=np.float32),
            "size": np.asarray(meta["size"], dtype=np.float32),
            "use_ego_frame": np.asarray([float(meta["use_ego_frame"])], dtype=np.float32),
            "center_on_robot": np.asarray([float(meta["center_on_robot"])], dtype=np.float32),
            "channel_indices": np.asarray(meta["channel_indices"], dtype=np.int32),
            "robot_pose": np.asarray(meta["robot_pose"], dtype=np.float32),
        }

    def __repr__(self) -> str:
        """String representation of occupancy grid.

        Returns:
            str: String representation including config, shape, and initialization status.
        """
        status = "initialized" if self.is_initialized else "not initialized"
        return f"OccupancyGrid(config={self.config}, shape={self.shape}, status={status})"


__all__ = [
    "OBSERVATION_CHANNEL_ORDER",
    "OCCUPANCY_FREE_THRESHOLD",
    "GridChannel",
    "GridConfig",
    "OccupancyGrid",
    "POIQuery",
    "POIQueryType",
    "POIResult",
    "RobotPoseRecord",
]
