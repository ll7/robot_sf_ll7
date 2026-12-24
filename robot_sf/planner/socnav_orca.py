"""ORCA + HRVO planner-family implementation extracted from the SocNav facade."""

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from itertools import pairwise
from math import acos, atan2, cos, isfinite, pi, sin, sqrt
from typing import Any

import numpy as np
from loguru import logger
from shapely import LineString, Polygon, get_parts, orient_polygons, union_all

from robot_sf.nav.occupancy_grid_utils import world_to_ego
from robot_sf.planner import socnav as _socnav
from robot_sf.robot.reverse_drive import bound_drive_settings

SamplingPlannerAdapter = _socnav.SamplingPlannerAdapter
SocNavPlannerConfig = _socnav.SocNavPlannerConfig
SocNavPlannerPolicy = _socnav.SocNavPlannerPolicy

_ORCA_ADAPTER_TRACE_SCHEMA_VERSION = "orca_adapter_trace.v1"
_REVERSE_CAPABLE = "reverse_capable"
_FORWARD_ONLY = "forward_only"
_FOUNDATION_SPEED_CAP_MPS = 1.67
# RVO2 computes in single precision. A half-plane is broken only beyond this rounding.
_RVO2_ROUNDING_MPS = 1e-4

# RVO2 accepts polygonal obstacles. This counterclockwise octagon encloses a unit disc.
_STATIONARY_PEDESTRIAN_ANGLES = np.arange(8) * (pi / 4)
_STATIONARY_PEDESTRIAN_RADIUS_SCALE = 1.0 / cos(pi / 8)
_STATIONARY_PEDESTRIAN_VERTICES = _STATIONARY_PEDESTRIAN_RADIUS_SCALE * np.column_stack(
    (np.cos(_STATIONARY_PEDESTRIAN_ANGLES), np.sin(_STATIONARY_PEDESTRIAN_ANGLES))
)


_Vertices = tuple[tuple[float, float], ...]


def _wall_outlines(env: Any, margin: float) -> tuple[_Vertices, ...]:
    """Build the static RVO2 obstacles once per map binding, in world coordinates.

    Returns:
        Open vertex lists with solid material on the left, or two-point walls.
    """
    if not isfinite(margin) or margin < 0:
        raise ValueError("ORCA obstacle margin must be finite and non-negative")
    segments, polygons = env._get_static_grid_obstacles()
    # MapDefinition stores bounds as (x1, x2, y1, y2). The grid helper accepts
    # endpoint pairs and skips these flat bounds. Never edit its cached lists.
    bounds = getattr(getattr(env, "map_def", None), "bounds", ())
    lines = [LineString(line) for line in segments]
    for bound in bounds:
        if len(bound) == 4:
            x1, x2, y1, y2 = bound
            lines.append(LineString(((x1, y1), (x2, y2))))
    # Union removes duplicate polygon edges and internal seams. Round joins and
    # caps keep the same clearance around corners and free ends as on a face.
    walls = union_all([*polygons, *(line for line in lines if line.length > 0)])
    if margin:
        walls = walls.buffer(margin, quad_segs=16)
    outlines: list[_Vertices] = []
    for part in get_parts(orient_polygons(walls.simplify(0))):
        if isinstance(part, Polygon):
            for ring in (part.exterior, *part.interiors):
                # RVO2 closes the loop itself and normalizes every edge in float32.
                coords = np.asarray(ring.coords, dtype=np.float32)
                vertices = tuple(tuple(a) for a, b in pairwise(coords.tolist()) if a != b)
                if len(vertices) >= 2:
                    outlines.append(vertices)
        elif isinstance(part, LineString):
            # A zero buffer would erase a line. Each segment is two-sided in RVO2.
            points = np.asarray(part.coords, dtype=np.float32).tolist()
            outlines.extend((tuple(a), tuple(b)) for a, b in pairwise(points) if a != b)
    return tuple(outlines)


def _breaks_half_plane(
    velocity: np.ndarray, half_planes: Iterable[tuple[float, float, float, float]]
) -> bool:
    """Return whether a velocity lies outside one of RVO2's half-planes, beyond its rounding."""
    return any(
        dx * (y - velocity[1]) - dy * (x - velocity[0]) > _RVO2_ROUNDING_MPS
        for x, y, dx, dy in half_planes
    )


class ORCAPlannerAdapter(SamplingPlannerAdapter):
    """ORCA planner adapter using rvo2 when available.

    Set ``allow_fallback=True`` to use the heuristic implementation when rvo2 is unavailable.
    """

    @dataclass
    class _OrcaLine:
        """ORCA half-plane constraint line."""

        point: np.ndarray
        direction: np.ndarray

    @dataclass
    class _Rvo2Scene:
        """Immutable simulator parameters plus mutable agent state for one ORCA step."""

        time_step: float
        neighbor_dist: float
        max_neighbors: int
        time_horizon: float
        time_horizon_obst: float
        robot_radius: float
        max_speed: float
        robot_pos: np.ndarray
        robot_velocity_world: np.ndarray
        ped_positions: np.ndarray
        ped_vel_world: np.ndarray
        ped_radius: float
        ped_max_speeds: tuple[float, ...]
        obstacle_vertices: tuple[tuple[tuple[float, float], ...], ...]

    _EPS = 1e-6

    def __init__(self, config: SocNavPlannerConfig | None = None, *, allow_fallback: bool = False):
        """Initialize the ORCA adapter with optional rvo2 fallback."""
        self.config = config or SocNavPlannerConfig()
        if self.config.orca_velocity_conversion not in (None, _FORWARD_ONLY, _REVERSE_CAPABLE):
            raise ValueError("orca_velocity_conversion must be forward_only or reverse_capable")
        if self.config.orca_stationary_share not in (None, 0.5, 1.0):
            raise ValueError("orca_stationary_share must be 0.5 or 1.0")
        radius = self.config.orca_pedestrian_radius_m
        if radius is not None and (not isfinite(radius) or radius <= 0.0):
            raise ValueError("orca_pedestrian_radius_m must be finite and positive")
        braking = self.config.orca_stationary_braking
        if braking is not None and not isinstance(braking, bool):
            raise ValueError("orca_stationary_braking must be a boolean")
        self._reverse_drive: Any | None = None
        self._braking_drive: Any | None = None
        self._frozen_stationary_agents = False
        self._wall_outlines: tuple[_Vertices, ...] | None = None
        self._allow_fallback = allow_fallback
        self._fallback_warned = False
        self._adapter_trace: list[dict[str, Any]] = []
        self._adapter_trace_step = 0
        self._bound_static_obstacle_points = np.zeros((0, 2), dtype=float)
        self._bound_static_obstacle_spacing = 0.0
        self._rvo2_sim: Any | None = None
        self._rvo2_signature: tuple[Any, ...] | None = None
        self._rvo2_robot_id: int | None = None
        self._rvo2_ped_ids: list[int] = []
        self.reset()

    def reset(self, *, seed: int | None = None) -> None:
        """Clear per-episode commitment and stall tracking state."""
        del seed
        self._stall_cycles = 0
        self._last_goal_distance: float | None = None
        self._commit_side = 0
        self._commit_side_ttl = 0
        self._adapter_trace.clear()
        self._adapter_trace_step = 0
        self._no_free_velocity = False
        self._no_free_velocity_stops = 0
        # What the solver held for each person, kept only with a margin to people who walk.
        self._solver_people: dict[str, list[Any] | None] = {}
        self._solver_radius_counts: dict[str, Counter[str]] = {}
        self._walking_margin_steps = 0
        self._wall_half_planes: tuple[tuple[float, float, float, float], ...] = ()
        self._solved_speed = 0.0
        self._clear_rvo2_simulator()
        self._reverse_mode = False
        self._reverse_blocked_steps = 0
        self._reverse_clear_steps = 0

    def _clear_rvo2_simulator(self) -> None:
        """Discard cached rvo2 state at an explicit lifecycle boundary."""
        self._rvo2_sim = None
        self._rvo2_signature = None
        self._rvo2_robot_id = None
        self._rvo2_ped_ids = []

    def bind_static_obstacle_points(self, points: Any, *, spacing: float) -> None:
        """Bind sampled exact static obstacle points for use during planning."""
        previous_points = self._bound_static_obstacle_points
        previous_spacing = self._bound_static_obstacle_spacing
        arr = np.asarray(points, dtype=float)
        if arr.size == 0:
            self._bound_static_obstacle_points = np.zeros((0, 2), dtype=float)
            self._bound_static_obstacle_spacing = 0.0
            if previous_points.size or previous_spacing != 0.0:
                self._clear_rvo2_simulator()
            return
        if arr.ndim == 1:
            if arr.size % 2 != 0:
                raise ValueError("Static obstacle points must have an even number of coordinates.")
            arr = arr.reshape(-1, 2)
        elif arr.ndim != 2 or arr.shape[1] < 2:
            raise ValueError("Static obstacle points must be convertible to an (N, 2) array.")
        self._bound_static_obstacle_points = np.asarray(arr[:, :2], dtype=float)
        self._bound_static_obstacle_spacing = float(max(spacing, self._EPS))
        if (
            not np.array_equal(previous_points, self._bound_static_obstacle_points)
            or previous_spacing != self._bound_static_obstacle_spacing
        ):
            self._clear_rvo2_simulator()

    def _extract_bound_static_obstacle_points(
        self,
        robot_pos: np.ndarray,
        robot_heading: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Extract nearby obstacle points from bound exact map geometry.

        Returns:
            tuple[np.ndarray, np.ndarray]: World-space obstacle centers and per-point radii.
        """
        points = self._bound_static_obstacle_points
        if points.size == 0:
            return np.zeros((0, 2), dtype=float), np.zeros((0,), dtype=float)

        centers, _dist_sq = self._select_nearby_points(
            points,
            robot_pos,
            float(self.config.orca_obstacle_range),
            max(int(self.config.orca_obstacle_max_points), 0),
        )
        if centers.size == 0:
            return np.zeros((0, 2), dtype=float), np.zeros((0,), dtype=float)

        spacing = float(max(self._bound_static_obstacle_spacing, self._EPS))
        base_radius = 0.5 * spacing * float(self.config.orca_obstacle_radius_scale)
        radii = np.full(
            (centers.shape[0],),
            base_radius + float(self.config.orca_obstacle_margin),
            dtype=float,
        )
        corner_mask = self._orca_corner_obstacle_mask(
            centers=centers,
            robot_pos=robot_pos,
            robot_heading=robot_heading,
        )
        if np.any(corner_mask):
            radii[corner_mask] *= float(self.config.orca_corner_clearance_scale)
        return self._coalesce_static_obstacle_points(
            centers=centers,
            radii=radii,
            robot_pos=robot_pos,
            robot_heading=robot_heading,
            resolution=spacing,
        )

    def _ensure_rvo2(self) -> bool:
        """Return True when rvo2 is available, else handle fallback/error behavior.

        Returns:
            bool: True when rvo2 is available, False when falling back.
        """
        if _socnav.rvo2 is not None:
            return True
        if self._allow_fallback:
            if not self._fallback_warned:
                logger.warning(
                    "rvo2 not available; falling back to heuristic ORCA behavior. "
                    "Install rvo2 externally (e.g. `pip install third_party/python-rvo2`) for the benchmark-ready implementation.",
                )
                self._fallback_warned = True
            return False
        raise RuntimeError(
            "rvo2 is required for the benchmark-ready ORCA planner. "
            "ORCA is an external optional dependency excluded from supported release extras. "
            "Install rvo2 (e.g. `pip install third_party/python-rvo2` or `pip install git+https://github.com/mit-acl/Python-RVO2`) or set allow_fallback=True."
        )

    @staticmethod
    def _det(a: np.ndarray, b: np.ndarray) -> float:
        """2D determinant (cross product z-component).

        Returns:
            float: Determinant value for the 2D vectors.
        """
        return float(a[0] * b[1] - a[1] * b[0])

    @classmethod
    def _normalize(cls, vec: np.ndarray) -> np.ndarray:
        """Return a unit vector (or zeros when norm is too small).

        Returns:
            np.ndarray: Normalized 2D vector or zeros when norm is near zero.
        """
        norm = np.linalg.norm(vec)
        if norm < cls._EPS:
            return np.zeros(2, dtype=float)
        return vec / norm

    @classmethod
    def _linear_program_interval(
        cls,
        lines: list[_OrcaLine],
        line_no: int,
        radius: float,
    ) -> tuple[bool, float, float]:
        """Compute the feasible interval on a constraint line.

        Returns:
            tuple[bool, float, float]: (success, t_left, t_right).
        """
        line = lines[line_no]
        dot = float(np.dot(line.point, line.direction))
        discriminant = dot * dot + radius * radius - float(np.dot(line.point, line.point))
        if discriminant < 0.0:
            return False, 0.0, 0.0
        sqrt_discriminant = float(np.sqrt(discriminant))
        t_left = -dot - sqrt_discriminant
        t_right = -dot + sqrt_discriminant

        for i in range(line_no):
            denom = cls._det(line.direction, lines[i].direction)
            numer = cls._det(lines[i].direction, line.point - lines[i].point)
            if abs(denom) <= cls._EPS:
                if numer < 0.0:
                    return False, 0.0, 0.0
                continue
            t = numer / denom
            if denom >= 0.0:
                t_right = min(t_right, t)
            else:
                t_left = max(t_left, t)
            if t_left > t_right:
                return False, 0.0, 0.0
        return True, t_left, t_right

    @classmethod
    def _linear_program1(
        cls,
        lines: list[_OrcaLine],
        line_no: int,
        radius: float,
        opt_velocity: np.ndarray,
        direction_opt: bool,
    ) -> tuple[bool, np.ndarray]:
        """Solve a 1D linear program on a single constraint line.

        Returns:
            tuple[bool, np.ndarray]: (success, resulting velocity) tuple.
        """
        success, t_left, t_right = cls._linear_program_interval(lines, line_no, radius)
        if not success:
            return False, opt_velocity
        line = lines[line_no]

        if direction_opt:
            if np.dot(opt_velocity, line.direction) > 0.0:
                result = line.point + t_right * line.direction
            else:
                result = line.point + t_left * line.direction
        else:
            t = float(np.dot(line.direction, opt_velocity - line.point))
            if t < t_left:
                result = line.point + t_left * line.direction
            elif t > t_right:
                result = line.point + t_right * line.direction
            else:
                result = line.point + t * line.direction
        return True, result

    @classmethod
    def _linear_program2(
        cls,
        lines: list[_OrcaLine],
        radius: float,
        opt_velocity: np.ndarray,
        direction_opt: bool,
    ) -> tuple[int, np.ndarray]:
        """Solve a 2D linear program with circular bound and half-plane constraints.

        Returns:
            tuple[int, np.ndarray]: (violating line index, resulting velocity).
        """
        if direction_opt:
            result = cls._normalize(opt_velocity) * radius
        elif np.linalg.norm(opt_velocity) > radius:
            result = cls._normalize(opt_velocity) * radius
        else:
            result = opt_velocity.copy()

        for i, line in enumerate(lines):
            if cls._det(line.direction, line.point - result) > 0.0:
                temp = result.copy()
                success, result = cls._linear_program1(
                    lines, i, radius, opt_velocity, direction_opt
                )
                if not success:
                    return i, temp
        return len(lines), result

    @classmethod
    def _linear_program3(
        cls,
        lines: list[_OrcaLine],
        num_obst_lines: int,
        begin_line: int,
        radius: float,
        result: np.ndarray,
    ) -> np.ndarray:
        """Resolve infeasible constraints via projection (ORCA fallback).

        Returns:
            np.ndarray: Adjusted velocity satisfying constraints when possible.
        """
        distance = 0.0
        for i in range(begin_line, len(lines)):
            if cls._det(lines[i].direction, lines[i].point - result) > distance:
                proj_lines = list(lines[:num_obst_lines])
                for j in range(num_obst_lines, i):
                    determinant = cls._det(lines[i].direction, lines[j].direction)
                    if abs(determinant) <= cls._EPS:
                        if np.dot(lines[i].direction, lines[j].direction) > 0.0:
                            continue
                        point = 0.5 * (lines[i].point + lines[j].point)
                    else:
                        point = (
                            lines[i].point
                            + (
                                cls._det(lines[j].direction, lines[i].point - lines[j].point)
                                / determinant
                            )
                            * lines[i].direction
                        )
                    direction = cls._normalize(lines[j].direction - lines[i].direction)
                    proj_lines.append(cls._OrcaLine(point=point, direction=direction))
                temp_result = result.copy()
                perp_direction = np.array([-lines[i].direction[1], lines[i].direction[0]])
                _idx, result = cls._linear_program2(proj_lines, radius, perp_direction, True)
                if cls._det(lines[i].direction, lines[i].point - result) > distance:
                    result = temp_result
                distance = cls._det(lines[i].direction, lines[i].point - result)
        return result

    @staticmethod
    def _ego_to_world(vec: np.ndarray, heading: float) -> np.ndarray:
        """Rotate an ego-frame vector into world coordinates.

        Returns:
            np.ndarray: Vector expressed in world coordinates.
        """
        cos_h = np.cos(heading)
        sin_h = np.sin(heading)
        return np.array([cos_h * vec[0] - sin_h * vec[1], sin_h * vec[0] + cos_h * vec[1]])

    @staticmethod
    def _world_to_ego_vec(vec: np.ndarray, heading: float) -> np.ndarray:
        """Rotate a world-frame vector into ego coordinates.

        Returns:
            np.ndarray: Vector expressed in ego coordinates.
        """
        cos_h = np.cos(heading)
        sin_h = np.sin(heading)
        return np.array([cos_h * vec[0] + sin_h * vec[1], -sin_h * vec[0] + cos_h * vec[1]])

    @staticmethod
    def _side_sign(value: float) -> int:
        """Return deterministic sign for a scalar."""
        if value > 0.0:
            return 1
        if value < 0.0:
            return -1
        return 1

    @classmethod
    def _preferred_velocity(
        cls, goal: np.ndarray, robot_pos: np.ndarray, robot_heading: float, max_speed: float
    ) -> np.ndarray:
        """Compute the preferred velocity toward the goal in ego coordinates.

        Returns:
            np.ndarray: Preferred velocity in ego coordinates.
        """
        goal_ego = np.asarray(
            world_to_ego(float(goal[0]), float(goal[1]), (robot_pos, robot_heading)),
            dtype=float,
        )
        return cls._normalize(goal_ego) * max_speed

    @classmethod
    def _extract_pedestrians(cls, ped_state: dict) -> tuple[np.ndarray, np.ndarray, int, float]:
        """Extract pedestrian positions/velocities and metadata.

        Returns:
            tuple[np.ndarray, np.ndarray, int, float]: Positions, velocities, count, radius.
        """
        raw_positions = ped_state.get("positions")
        if raw_positions is None:
            ped_positions = np.zeros((0, 2), dtype=float)
        else:
            ped_positions = np.asarray(raw_positions, dtype=float)
        raw_velocities = ped_state.get("velocities")
        if raw_velocities is None:
            ped_velocities = np.zeros_like(ped_positions, dtype=float)
        else:
            ped_velocities = np.asarray(raw_velocities, dtype=float)
        ped_count = int(np.asarray(ped_state.get("count", [0]), dtype=float)[0])
        ped_positions = ped_positions[:ped_count]
        if ped_velocities.size == 0:
            ped_velocities = np.zeros_like(ped_positions, dtype=float)
        ped_velocities = ped_velocities[:ped_count]
        ped_radius_arr = np.asarray(ped_state.get("radius", [0.3]), dtype=float)
        ped_radius = float(ped_radius_arr[0] if ped_radius_arr.ndim > 0 else ped_radius_arr)
        return ped_positions, ped_velocities, ped_count, ped_radius

    def _build_orca_lines(  # noqa: PLR0913
        self,
        *,
        robot_pos: np.ndarray,
        robot_heading: float,
        robot_velocity: np.ndarray,
        ped_positions: np.ndarray,
        ped_velocities: np.ndarray,
        robot_radius: float,
        ped_radius: float | np.ndarray,
        time_step: float,
        time_horizon: float | None = None,
        neighbor_dist: float | None = None,
        handle_stationary_pedestrians: bool = False,
        walking_margin: float = 0.0,
    ) -> list[_OrcaLine]:
        """Build ORCA half-plane constraints for nearby pedestrians/obstacles.

        Returns:
            list[_OrcaLine]: ORCA half-plane constraints.
        """
        lines: list[self._OrcaLine] = []
        effective_time_horizon = max(
            time_horizon if time_horizon is not None else self.config.orca_time_horizon,
            self._EPS,
        )
        effective_neighbor_dist = max(
            neighbor_dist if neighbor_dist is not None else self.config.orca_neighbor_dist,
            0.0,
        )
        neighbor_dist_sq = effective_neighbor_dist**2
        inv_time_horizon = 1.0 / effective_time_horizon
        inv_time_step = 1.0 / max(time_step, self._EPS)

        use_radius_array = isinstance(ped_radius, np.ndarray)
        for index, (ped_pos_world, ped_vel) in enumerate(
            zip(ped_positions, ped_velocities, strict=False)
        ):
            ped_pos_ego = np.asarray(
                world_to_ego(
                    float(ped_pos_world[0]),
                    float(ped_pos_world[1]),
                    (robot_pos, robot_heading),
                ),
                dtype=float,
            )
            if np.dot(ped_pos_ego, ped_pos_ego) > neighbor_dist_sq:
                continue

            rel_pos = ped_pos_ego
            rel_vel = robot_velocity - ped_vel
            dist_sq = float(np.dot(rel_pos, rel_pos))
            ped_radius_value = float(ped_radius[index]) if use_radius_array else float(ped_radius)
            stationary_pedestrian = handle_stationary_pedestrians and not np.any(ped_vel)
            if walking_margin and np.any(ped_vel):
                ped_radius_value += walking_margin
            responsibility = 0.5
            if stationary_pedestrian:
                ped_radius_value = max(0.0, ped_radius_value + self.config.orca_obstacle_margin)
                share = self.config.orca_stationary_share
                if share is None:
                    # Enclose the octagon used by the default native path.
                    ped_radius_value *= _STATIONARY_PEDESTRIAN_RADIUS_SCALE
                    share = 1.0
                responsibility = share
            combined_radius = robot_radius + ped_radius_value
            combined_radius_sq = combined_radius**2

            if dist_sq > combined_radius_sq:
                w = rel_vel - inv_time_horizon * rel_pos
                w_length_sq = float(np.dot(w, w))
                dot = float(np.dot(w, rel_pos))
                if dot < 0.0 and dot * dot > combined_radius_sq * w_length_sq:
                    w_length = float(np.sqrt(w_length_sq))
                    unit_w = w / max(w_length, self._EPS)
                    direction = np.array([unit_w[1], -unit_w[0]])
                    u = (combined_radius * inv_time_horizon - w_length) * unit_w
                else:
                    leg = float(np.sqrt(max(dist_sq - combined_radius_sq, 0.0)))
                    if self._det(rel_pos, w) > 0.0:
                        direction = np.array(
                            [
                                rel_pos[0] * leg - rel_pos[1] * combined_radius,
                                rel_pos[1] * leg + rel_pos[0] * combined_radius,
                            ]
                        ) / max(dist_sq, self._EPS)
                    else:
                        direction = -np.array(
                            [
                                rel_pos[0] * leg + rel_pos[1] * combined_radius,
                                rel_pos[1] * leg - rel_pos[0] * combined_radius,
                            ]
                        ) / max(dist_sq, self._EPS)
                    u = float(np.dot(rel_vel, direction)) * direction - rel_vel
            else:
                w = rel_vel - inv_time_step * rel_pos
                w_length = float(np.linalg.norm(w))
                unit_w = w / max(w_length, self._EPS)
                direction = np.array([unit_w[1], -unit_w[0]])
                u = (combined_radius * inv_time_step - w_length) * unit_w

            lines.append(
                self._OrcaLine(point=robot_velocity + responsibility * u, direction=direction)
            )
        return lines

    @staticmethod
    def _grid_cell_centers(
        indices: np.ndarray, origin: np.ndarray, resolution: float
    ) -> np.ndarray:
        """Convert grid indices to grid-frame centers.

        Returns:
            np.ndarray: Grid-frame centers for the provided indices.
        """
        rows = indices[:, 0].astype(float)
        cols = indices[:, 1].astype(float)
        x = origin[0] + (cols + 0.5) * resolution
        y = origin[1] + (rows + 0.5) * resolution
        return np.stack([x, y], axis=1)

    @staticmethod
    def _ego_centers_to_world(
        centers: np.ndarray, robot_pos: np.ndarray, robot_heading: float
    ) -> np.ndarray:
        """Rotate/translate ego-frame centers into world coordinates.

        Returns:
            np.ndarray: World-space centers.
        """
        cos_h = float(np.cos(robot_heading))
        sin_h = float(np.sin(robot_heading))
        x_world = cos_h * centers[:, 0] - sin_h * centers[:, 1]
        y_world = sin_h * centers[:, 0] + cos_h * centers[:, 1]
        return np.stack([x_world, y_world], axis=1) + np.asarray(robot_pos, dtype=float)

    @staticmethod
    def _select_nearby_points(
        centers: np.ndarray,
        robot_pos: np.ndarray,
        max_range: float,
        max_points: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Filter centers by range and cap to the closest points.

        Returns:
            tuple[np.ndarray, np.ndarray]: Filtered centers and squared distances.
        """
        offsets = centers - np.asarray(robot_pos, dtype=float)
        dist_sq = np.einsum("ij,ij->i", offsets, offsets)
        keep = dist_sq <= max_range**2
        if not np.any(keep):
            return np.zeros((0, 2), dtype=float), np.zeros((0,), dtype=float)
        centers = centers[keep]
        dist_sq = dist_sq[keep]
        if max_points > 0 and centers.shape[0] > max_points:
            order = np.argsort(dist_sq)[:max_points]
            centers = centers[order]
            dist_sq = dist_sq[order]
        return centers, dist_sq

    @staticmethod
    def _forward_lateral_components(
        centers: np.ndarray,
        robot_pos: np.ndarray,
        robot_heading: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Project world-space obstacle centers onto robot-forward and lateral axes.

        Returns:
            tuple[np.ndarray, np.ndarray]: Forward and lateral distances.
        """
        forward = np.array([np.cos(robot_heading), np.sin(robot_heading)], dtype=float)
        lateral = np.array([-forward[1], forward[0]], dtype=float)
        offsets = centers - robot_pos[None, :]
        return offsets @ forward, offsets @ lateral

    def _coalesce_static_obstacle_points(
        self,
        *,
        centers: np.ndarray,
        radii: np.ndarray,
        robot_pos: np.ndarray,
        robot_heading: float,
        resolution: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Reduce dense occupied-cell clouds into a smaller static obstacle set.

        Returns:
            tuple[np.ndarray, np.ndarray]: Coalesced obstacle centers and radii.
        """
        if centers.shape[0] <= 1:
            return centers, radii

        forward_dist, lateral_dist = self._forward_lateral_components(
            centers,
            robot_pos,
            robot_heading,
        )
        ahead_mask = forward_dist >= -resolution
        if np.any(ahead_mask):
            centers = centers[ahead_mask]
            radii = radii[ahead_mask]
            forward_dist = forward_dist[ahead_mask]
            lateral_dist = lateral_dist[ahead_mask]
        if centers.shape[0] <= 1:
            return centers, radii

        forward_bin = max(resolution * 2.0, float(self.config.orca_forward_probe_distance) * 0.5)
        lateral_bin = max(resolution * 2.0, float(self.config.orca_side_probe_offset) * 1.5)
        clusters: dict[tuple[int, int], list[int]] = {}
        for index, (forward_value, lateral_value) in enumerate(
            zip(forward_dist, lateral_dist, strict=False)
        ):
            key = (
                int(np.floor(forward_value / max(forward_bin, self._EPS))),
                int(np.floor(lateral_value / max(lateral_bin, self._EPS))),
            )
            clusters.setdefault(key, []).append(index)

        coalesced_centers: list[np.ndarray] = []
        coalesced_radii: list[float] = []
        for member_indices in clusters.values():
            cluster_centers = centers[member_indices]
            cluster_radii = radii[member_indices]
            center = np.mean(cluster_centers, axis=0)
            spread = (
                float(np.max(np.linalg.norm(cluster_centers - center[None, :], axis=1)))
                if cluster_centers.shape[0] > 1
                else 0.0
            )
            radius = float(np.max(cluster_radii) + spread)
            coalesced_centers.append(center)
            coalesced_radii.append(radius)

        result_centers = np.asarray(coalesced_centers, dtype=float)
        result_radii = np.asarray(coalesced_radii, dtype=float)
        if result_centers.shape[0] <= 1:
            return result_centers, result_radii

        offsets = result_centers - robot_pos[None, :]
        dist_sq = np.einsum("ij,ij->i", offsets, offsets)
        max_points = max(int(self.config.orca_obstacle_max_points), 0)
        if max_points > 0 and result_centers.shape[0] > max_points:
            order = np.argsort(dist_sq)[:max_points]
            result_centers = result_centers[order]
            result_radii = result_radii[order]
        return result_centers, result_radii

    def _extract_obstacles_from_grid(
        self, observation: dict, robot_pos: np.ndarray, robot_heading: float
    ) -> tuple[np.ndarray, np.ndarray]:
        """Extract nearby obstacle points from the occupancy grid.

        Returns:
            tuple[np.ndarray, np.ndarray]: World-space obstacle centers and per-point radii.
        """
        bound_centers, bound_radii = self._extract_bound_static_obstacle_points(
            robot_pos,
            robot_heading,
        )
        if bound_centers.size:
            return bound_centers, bound_radii

        payload = self._obstacle_grid_payload(observation)
        if payload is None:
            return np.zeros((0, 2), dtype=float), np.zeros((0,), dtype=float)
        grid, meta, channel_idx, resolution = payload

        obstacle_mask = grid[channel_idx] >= float(self.config.orca_obstacle_threshold)
        if not np.any(obstacle_mask):
            return np.zeros((0, 2), dtype=float), np.zeros((0,), dtype=float)

        indices = np.argwhere(obstacle_mask)
        if indices.size == 0:
            return np.zeros((0, 2), dtype=float), np.zeros((0,), dtype=float)

        origin = self._as_1d_float(meta.get("origin", [0.0, 0.0]), pad=2)
        centers = self._grid_cell_centers(indices, origin, resolution)
        use_ego = bool(self._as_1d_float(meta.get("use_ego_frame", [0.0]), pad=1)[0] > 0.5)
        if use_ego:
            centers = self._ego_centers_to_world(centers, robot_pos, robot_heading)

        centers, _dist_sq = self._select_nearby_points(
            centers,
            robot_pos,
            float(self.config.orca_obstacle_range),
            max(int(self.config.orca_obstacle_max_points), 0),
        )
        if centers.size == 0:
            return np.zeros((0, 2), dtype=float), np.zeros((0,), dtype=float)

        base_radius = (
            0.5 * np.sqrt(2.0) * resolution * float(self.config.orca_obstacle_radius_scale)
        )
        radii = np.full(
            (centers.shape[0],),
            base_radius + float(self.config.orca_obstacle_margin),
            dtype=float,
        )
        corner_mask = self._orca_corner_obstacle_mask(
            centers=centers,
            robot_pos=robot_pos,
            robot_heading=robot_heading,
        )
        if np.any(corner_mask):
            radii[corner_mask] *= float(self.config.orca_corner_clearance_scale)
        return self._coalesce_static_obstacle_points(
            centers=centers,
            radii=radii,
            robot_pos=robot_pos,
            robot_heading=robot_heading,
            resolution=resolution,
        )

    def _orca_corner_obstacle_mask(
        self,
        *,
        centers: np.ndarray,
        robot_pos: np.ndarray,
        robot_heading: float,
    ) -> np.ndarray:
        """Return a mask for obstacle points that should receive corner-clearance inflation.

        Returns:
            np.ndarray: Boolean mask aligned with ``centers``.
        """
        if centers.shape[0] == 0:
            return np.zeros((0,), dtype=bool)
        forward = self._normalize(np.array([np.cos(robot_heading), np.sin(robot_heading)]))
        offsets = centers - robot_pos[None, :]
        forward_dist = offsets @ forward
        lateral = np.abs(offsets[:, 0] * forward[1] - offsets[:, 1] * forward[0])
        return (
            (forward_dist > 0.0)
            & (
                forward_dist
                <= float(self.config.orca_forward_probe_distance)
                * float(self.config.orca_corner_probe_forward_scale)
            )
            & (
                lateral
                <= float(self.config.orca_side_probe_offset)
                * float(self.config.orca_corner_probe_side_scale)
            )
        )

    def _direct_path_blocked(
        self,
        *,
        robot_pos: np.ndarray,
        robot_heading: float,
        goal_direction_world: np.ndarray,
        observation: dict,
    ) -> bool:
        """Check whether the immediate forward corridor looks blocked.

        Returns:
            bool: True when the occupancy probe ahead of the robot is blocked.
        """
        payload = self._extract_grid_payload(observation)
        if payload is None:
            return False
        grid, meta = payload
        channel = self._preferred_channel(meta)
        if channel < 0 or channel >= grid.shape[0]:
            return False
        forward = self._normalize(goal_direction_world)
        if np.linalg.norm(forward) < self._EPS:
            forward = np.array([np.cos(robot_heading), np.sin(robot_heading)], dtype=float)
        lateral = np.array([-forward[1], forward[0]], dtype=float)
        probe_distance = float(self.config.orca_forward_probe_distance)
        side_offset = float(self.config.orca_side_probe_offset)
        probe_points = (
            robot_pos + forward * probe_distance,
            robot_pos + forward * probe_distance + lateral * side_offset,
            robot_pos + forward * probe_distance - lateral * side_offset,
        )
        values = [self._grid_value(point, grid, meta, channel) for point in probe_points]
        return max(values, default=0.0) >= float(self.config.orca_obstacle_threshold)

    def _select_commit_side(
        self,
        *,
        robot_pos: np.ndarray,
        robot_heading: float,
        ped_positions: np.ndarray,
        goal_direction_world: np.ndarray,
        observation: dict,
    ) -> int:
        """Choose a deterministic lateral side for bypassing stalls or symmetry.

        Returns:
            int: ``1`` for left-bias, ``-1`` for right-bias.
        """
        if self._commit_side_ttl > 0 and self._commit_side != 0:
            return self._commit_side

        forward = self._normalize(goal_direction_world)
        if np.linalg.norm(forward) < self._EPS:
            forward = np.array([np.cos(robot_heading), np.sin(robot_heading)], dtype=float)
        lateral = np.array([-forward[1], forward[0]], dtype=float)
        score = float(self.config.orca_symmetry_bias)

        if ped_positions.size:
            offsets = ped_positions - robot_pos[None, :]
            forward_dist = offsets @ forward
            near = (forward_dist > 0.0) & (forward_dist <= float(self.config.orca_commit_distance))
            if np.any(near):
                lateral_offsets = offsets[near] @ lateral
                score += -float(np.sum(lateral_offsets))

        payload = self._extract_grid_payload(observation)
        if payload is not None:
            grid, meta = payload
            channel = self._preferred_channel(meta)
            if channel >= 0:
                probe_distance = float(self.config.orca_forward_probe_distance)
                side_offset = float(self.config.orca_side_probe_offset)
                left_point = robot_pos + forward * probe_distance + lateral * side_offset
                right_point = robot_pos + forward * probe_distance - lateral * side_offset
                left_occ = self._grid_value(left_point, grid, meta, channel)
                right_occ = self._grid_value(right_point, grid, meta, channel)
                score += right_occ - left_occ

        side = self._side_sign(score)
        self._commit_side = side
        self._commit_side_ttl = max(int(self.config.orca_commit_persistence_steps), 1)
        return side

    def _update_stall_state(
        self, *, goal_distance: float, current_speed: float, blocked: bool
    ) -> bool:
        """Track repeated low-progress cycles and return whether commit mode should activate.

        Returns:
            bool: True when the stall counter has crossed the commit threshold.
        """
        progress = 0.0
        if self._last_goal_distance is not None:
            progress = self._last_goal_distance - goal_distance
        stalled = current_speed <= float(
            self.config.orca_stall_speed_threshold
        ) and progress <= float(self.config.orca_stall_progress_epsilon)
        if stalled:
            self._stall_cycles += 1
        else:
            self._stall_cycles = 0
            if self._commit_side_ttl > 0:
                self._commit_side_ttl -= 1
            if self._commit_side_ttl <= 0:
                self._commit_side = 0
        self._last_goal_distance = goal_distance
        return self._stall_cycles >= int(self.config.orca_stall_cycles_before_commit)

    def _apply_commit_bias(
        self,
        *,
        preferred_velocity_world: np.ndarray,
        robot_pos: np.ndarray,
        robot_heading: float,
        ped_positions: np.ndarray,
        observation: dict,
        current_speed: float,
        goal: np.ndarray,
    ) -> np.ndarray:
        """Adjust preferred world velocity for head-on, symmetry, and stall cases.

        Returns:
            np.ndarray: Bias-adjusted preferred world velocity.
        """
        goal_direction_world = self._normalize(goal - robot_pos)
        if np.linalg.norm(goal_direction_world) < self._EPS:
            return preferred_velocity_world
        # A robot that backs up is not standing still, although its speed is below the threshold.
        current_speed = abs(current_speed)

        blocked = self._direct_path_blocked(
            robot_pos=robot_pos,
            robot_heading=robot_heading,
            goal_direction_world=goal_direction_world,
            observation=observation,
        )
        goal_distance = float(np.linalg.norm(goal - robot_pos))
        commit_active = self._update_stall_state(
            goal_distance=goal_distance,
            current_speed=current_speed,
            blocked=blocked,
        )
        lateral = np.array([-goal_direction_world[1], goal_direction_world[0]], dtype=float)
        side_sign = 0

        if ped_positions.size:
            offsets = ped_positions - robot_pos[None, :]
            forward_dist = offsets @ goal_direction_world
            lateral_dist = np.abs(offsets @ lateral)
            head_on = (
                (forward_dist > 0.0)
                & (forward_dist <= float(self.config.orca_commit_distance))
                & (
                    lateral_dist
                    <= float(self.config.orca_side_probe_offset)
                    * float(self.config.orca_head_on_probe_side_scale)
                )
            )
            if np.any(head_on):
                side_sign = self._select_commit_side(
                    robot_pos=robot_pos,
                    robot_heading=robot_heading,
                    ped_positions=ped_positions,
                    goal_direction_world=goal_direction_world,
                    observation=observation,
                )
                preferred_velocity_world = preferred_velocity_world + (
                    lateral
                    * side_sign
                    * float(self.config.orca_head_on_bias)
                    * float(self.config.max_linear_speed)
                )

        if blocked or commit_active:
            side_sign = side_sign or self._select_commit_side(
                robot_pos=robot_pos,
                robot_heading=robot_heading,
                ped_positions=ped_positions,
                goal_direction_world=goal_direction_world,
                observation=observation,
            )
            preferred_velocity_world = preferred_velocity_world + (
                lateral
                * side_sign
                * float(self.config.orca_commit_lateral_gain)
                * float(self.config.max_linear_speed)
            )
            if current_speed <= float(self.config.orca_stall_speed_threshold):
                preferred_velocity_world = preferred_velocity_world + (
                    goal_direction_world
                    * float(self.config.orca_stall_nudge_factor)
                    * float(self.config.max_linear_speed)
                )

        speed = np.linalg.norm(preferred_velocity_world)
        max_speed = float(self.config.max_linear_speed)
        if speed > max_speed:
            preferred_velocity_world = preferred_velocity_world / max(speed, self._EPS) * max_speed
        return preferred_velocity_world

    def _solve_orca_velocity(
        self,
        lines: list[_OrcaLine],
        preferred_velocity: np.ndarray,
        *,
        num_obstacle_lines: int = 0,
    ) -> np.ndarray:
        """Solve ORCA constraints for the new velocity.

        Returns:
            np.ndarray: Resulting velocity that satisfies the constraints.
        """
        if not lines:
            return preferred_velocity
        line_fail, new_velocity = self._linear_program2(
            lines,
            self.config.max_linear_speed,
            preferred_velocity,
            False,
        )
        self._no_free_velocity = line_fail < len(lines)
        if self._no_free_velocity:
            new_velocity = self._linear_program3(
                lines,
                num_obst_lines=num_obstacle_lines,
                begin_line=line_fail,
                radius=self.config.max_linear_speed,
                result=new_velocity,
            )
        return new_velocity

    def bind_env(self, env: Any) -> None:
        """Bind static walls and drive limits after the environment resets."""
        super().bind_env(env)
        drive = bound_drive_settings(env)
        self._braking_drive = drive
        config = getattr(env, "env_config", None) or getattr(env, "config", None)
        sim_config = getattr(config, "sim_config", None)
        # The scenario loader sets this flag only for the verified frozen 0.0.8 plant.
        frozen = getattr(sim_config, "frozen_wall_distance", False)
        self._frozen_stationary_agents = frozen and self.config.orca_stationary_share is None
        # Only the frozen plant and observation-only callers need grid boxes.
        self._wall_outlines = None
        if (
            not frozen
            and not isinstance(self, HRVOPlannerAdapter)
            and callable(getattr(env, "_get_static_grid_obstacles", None))
        ):
            self._wall_outlines = _wall_outlines(env, float(self.config.orca_obstacle_margin))
        signed_drive = getattr(drive, "limited_reverse", False) or (
            self.config.orca_velocity_conversion == _REVERSE_CAPABLE
            and getattr(drive, "allow_backwards", False)
        )
        self._reverse_drive = drive if signed_drive else None
        self._reverse_mode = False
        self._reverse_blocked_steps = 0
        self._reverse_clear_steps = 0
        if self._reverse_drive is not None:
            self._bind_static_obstacles(env)

    def _use_reverse_escape(self, heading_error, robot_pos, robot_heading, observation) -> bool:
        """Latch reverse after three stationary, occupancy-blocked forward steps.

        Grid occupancy, bound static geometry and observed pedestrians can
        establish the obstruction. Enter at 110 degrees and leave when forward
        alignment is no worse than rear alignment (90 degrees), preventing
        heading-boundary chatter. Rear-aligned rotation increases forward error;
        the angular exit responds to a changing world target. Three consecutive
        clear forward probes also leave escape mode.
        Heading slowdown alone never counts as an obstruction.

        Returns:
            Whether the opt-in adapter should attempt a rear-checked escape.
        """
        drive = self._reverse_drive
        if drive is None:
            return False
        robot, _, _ = self._socnav_fields(observation)
        radius = float(self._as_1d_float(robot.get("radius", [drive.radius]))[0])
        forward = np.array([cos(robot_heading), sin(robot_heading)])
        obstacle, pedestrian = self._path_penalty(
            robot_pos + radius * forward,
            forward,
            observation,
            min(0.3, self.config.occupancy_lookahead),
            2,
        )
        occupied = obstacle + 0.5 * pedestrian >= 0.95
        probe = robot_pos + min(0.3, self.config.occupancy_lookahead) * forward
        geometry = getattr(self, "_static_clearance", None)
        if geometry is not None:
            occupied |= geometry.clearance(probe, radius, robot_pos) <= 0.0
        _, _, pedestrians = self._socnav_fields(observation)
        count = int(self._as_1d_float(pedestrians.get("count", [0]))[0])
        positions = np.asarray(pedestrians.get("positions", []), dtype=float).reshape(-1, 2)[:count]
        ped_radius = float(self._as_1d_float(pedestrians.get("radius", [0.4]))[0])
        if positions.size:
            occupied |= bool(
                np.any(
                    ((positions - robot_pos) @ forward > self._EPS)
                    & (np.linalg.norm(positions - probe, axis=1) <= radius + ped_radius)
                )
            )
        stationary = abs(float(self._as_1d_float(robot.get("speed", [0.0]))[0])) < 0.05
        self._reverse_blocked_steps = (
            self._reverse_blocked_steps + 1 if occupied and stationary else 0
        )
        self._reverse_clear_steps = 0 if occupied else self._reverse_clear_steps + 1
        if self._reverse_mode:
            reverse_error = abs(self._wrap_angle(heading_error + pi))
            if abs(heading_error) <= reverse_error + self._EPS or self._reverse_clear_steps >= 3:
                self._reverse_mode = False
                self._reverse_blocked_steps = 0
        elif (
            abs(heading_error) >= np.deg2rad(110.0) - self._EPS and self._reverse_blocked_steps >= 3
        ):
            self._reverse_mode = True
        return self._reverse_mode

    def _reverse_command_clear(
        self,
        linear: float,
        angular: float,
        robot_pos: np.ndarray,
        robot_heading: float,
        observation: dict,
    ) -> bool:
        """Check the rear swept footprint and pedestrian prediction through braking.

        Uses observed pedestrians and bound static geometry or the local grid.
        At each predicted sample, only pedestrians at or behind the centre in
        the travel heading count as rear obstructions. A person blocking the
        nose must not prevent movement away from them; predicted rear crossings
        and lateral pedestrians still participate in the clearance check.
        Missing rear geometry refuses translation. This is a conservative adapter
        guard, not a proof of preservation of ORCA's world-velocity half-planes.

        Returns:
            Whether the rear translation is clear through the braking horizon.
        """
        drive = self._reverse_drive
        if drive is None:
            return False
        dt = self._simulation_timestep(observation)
        accel = float(getattr(drive, "max_linear_accel", getattr(drive, "max_accel", 1.0)))
        decel = float(getattr(drive, "max_linear_decel", getattr(drive, "max_decel", 1.0)))
        robot, _, pedestrians = self._socnav_fields(observation)
        current = float(self._as_1d_float(robot.get("speed", [0.0]))[0])
        # Check the requested speed as well as residual reverse speed: the latter
        # may take several control periods to brake after a cap change.
        peak = max(abs(min(current, 0.0)), abs(linear))
        horizon = dt + peak / min(accel, decel)
        radius = float(self._as_1d_float(robot.get("radius", [drive.radius]))[0])
        count = int(self._as_1d_float(pedestrians.get("count", [0]))[0])
        positions = np.asarray(pedestrians.get("positions", []), dtype=float).reshape(-1, 2)[:count]
        velocities = np.asarray(
            pedestrians.get("velocities", np.zeros_like(positions)), dtype=float
        ).reshape(-1, 2)[:count]
        rotation = np.array(
            [[cos(robot_heading), -sin(robot_heading)], [sin(robot_heading), cos(robot_heading)]]
        )
        velocities = velocities @ rotation.T
        ped_radius = float(self._as_1d_float(pedestrians.get("radius", [0.4]))[0])
        geometry = getattr(self, "_static_clearance", None)
        payload = self._extract_grid_payload(observation)
        previous = np.asarray(robot_pos, dtype=float)
        # <= 0.025 m centre increments, plus a half-step spatial safety margin.
        steps = max(1, int(np.ceil(horizon * max(peak, 0.1) / 0.025)))
        margin = peak * horizon / steps
        for elapsed in np.linspace(0.0, horizon, steps + 1):
            heading = robot_heading + angular * elapsed
            forward = np.array([cos(heading), sin(heading)])
            if self.config.orca_velocity_conversion == _REVERSE_CAPABLE:
                # The centre follows a circular arc under a constant turn rate.
                half_turn = angular * elapsed / 2.0
                tangent = np.array([cos(robot_heading + half_turn), sin(robot_heading + half_turn)])
                point = robot_pos - peak * elapsed * np.sinc(half_turn / pi) * tangent
            else:
                point = robot_pos - peak * elapsed * forward
            if positions.size and np.any(
                ((positions + velocities * elapsed - point) @ forward <= self._EPS)
                & (
                    np.linalg.norm(positions + velocities * elapsed - point, axis=1)
                    <= radius + ped_radius + margin
                )
            ):
                return False
            if geometry is not None:
                if geometry.clearance(point, radius + margin, previous) <= 0.0:
                    return False
            elif payload is not None:
                grid, meta = payload
                channel = self._grid_channel_index(meta, "obstacles")
                if channel < 0:
                    return False
                if not self._reverse_grid_footprint_clear(
                    point, radius + margin, grid, meta, channel
                ):
                    return False
            else:
                return False
            previous = point
        return True

    def _reverse_grid_footprint_clear(self, point, radius, grid, meta, channel) -> bool:
        """Check the rear footprint against the static observation channel.

        Returns:
            Whether all sampled footprint cells are free.
        """
        for offset in np.linspace(-radius, radius, 9):
            for lateral in np.linspace(-radius, radius, 9):
                if offset**2 + lateral**2 > radius**2:
                    continue
                if self._grid_value(point + [offset, lateral], grid, meta, channel) > 0.0:
                    return False
        return True

    def _reverse_projection(
        self,
        speed: float,
        speed_cap: float,
        angular_limit: float,
        heading_error: float,
        occupancy_penalty: float,
        robot_pos: np.ndarray,
        robot_heading: float,
        observation: dict,
    ) -> tuple[float, float] | None:
        """Return a rear-checked command for the selected reverse strategy."""
        drive = self._reverse_drive
        conversion = self.config.orca_velocity_conversion
        if drive is None or conversion == _FORWARD_ONLY:
            return None
        if conversion == _REVERSE_CAPABLE:
            if abs(heading_error) <= pi / 2:
                return None
            reverse_cap = (
                min(speed_cap, drive.max_reverse_speed) if drive.limited_reverse else speed_cap
            )
        else:
            if not self._use_reverse_escape(heading_error, robot_pos, robot_heading, observation):
                return None
            reverse_cap = drive.max_reverse_speed

        reverse_angular = float(
            np.clip(
                1.5 * self.config.angular_gain * self._wrap_angle(heading_error + pi),
                -angular_limit,
                angular_limit,
            )
        )
        aligned = max(0.0, -cos(heading_error))
        if conversion == _REVERSE_CAPABLE:
            # Limit the speed first, then slow down for the angle, as the forward conversion
            # does. The other way round the robot keeps its full backward speed far off the
            # wanted direction and circles a goal beside it.
            along = min(speed, reverse_cap) * aligned
        else:
            along = min(speed * aligned, reverse_cap)
        reverse_linear = -along * max(0.0, 1.0 - occupancy_penalty)
        if self._reverse_command_clear(
            reverse_linear, reverse_angular, robot_pos, robot_heading, observation
        ):
            return reverse_linear, reverse_angular
        self._reverse_mode = False
        self._reverse_blocked_steps = 0
        return None

    def _stationary_forward_speed_limit(
        self, robot_pos: np.ndarray, robot_heading: float, observation: dict
    ) -> float:
        """Return the stopping-distance speed bound ahead of standing pedestrians."""
        if self._braking_drive is None:
            return 0.0
        robot, _, pedestrians = self._socnav_fields(observation)
        positions, velocities, _, ped_radius = self._extract_pedestrians(pedestrians)
        stationary = positions.reshape(-1, 2)[np.all(velocities.reshape(-1, 2) == 0.0, axis=1)]
        stationary = stationary - robot_pos
        radius = float(self._as_1d_float(robot.get("radius", [self._braking_drive.radius]))[0])
        forward = stationary @ np.array([cos(robot_heading), sin(robot_heading)])
        lateral = stationary @ np.array([-sin(robot_heading), cos(robot_heading)])
        hits = (forward > 0.0) & (np.abs(lateral) <= radius + ped_radius)
        if not np.any(hits):
            return float("inf")
        entry = forward[hits] - np.sqrt((radius + ped_radius) ** 2 - lateral[hits] ** 2)
        distance = max(0.0, float(entry.min()))
        decel = self._braking_drive.max_linear_decel
        reaction = decel * self._simulation_timestep(observation)
        return sqrt(reaction**2 + 2.0 * decel * distance) - reaction

    def _heading_permitted(self, direction: np.ndarray) -> bool:
        """Return whether the walls permit the solver's speed in this direction.

        The wall constraints of ORCA are hard (van den Berg et al., section 5.4). The check uses the
        full speed of the solver. Where every limit contains standing still, a lower speed in a
        permitted direction is permitted as well. Beside a rounded wall end within the margin a
        moving robot can meet a limit that forbids standing still; there this does not follow.
        """
        return not _breaks_half_plane(self._solved_speed * direction, self._wall_half_planes)

    def _velocity_world_to_command(
        self,
        *,
        velocity_world: np.ndarray,
        robot_pos: np.ndarray,
        robot_heading: float,
        observation: dict,
    ) -> tuple[float, float]:
        """Convert world velocity to a versioned differential-drive command.

        The forward variant projects onto the forward axis. The signed variant
        tracks an aft target with reverse translation and uses the smaller
        rear-aligned turn before checking clearance through braking. This uses
        the bounded tracking idea of Alonso-Mora et al. (DARS 2010, §§2–3,
        doi:10.1007/978-3-642-32723-0_15). It does not impose their bounded
        tracking-error set in the velocity solve.

        Returns:
            tuple[float, float]: Linear and angular velocity command.
        """
        conversion = self.config.orca_velocity_conversion
        speed_cap = self.config.max_linear_speed
        angular_limit = self.config.max_angular_speed
        if conversion == _REVERSE_CAPABLE:
            speed_cap = min(speed_cap, _FOUNDATION_SPEED_CAP_MPS)
            if self._braking_drive is not None:
                speed_cap = min(speed_cap, self._braking_drive.max_linear_speed)
                angular_limit = min(angular_limit, self._braking_drive.max_angular_speed)
        speed = float(np.linalg.norm(velocity_world))
        self._solved_speed = speed
        if speed < self._EPS:
            self._record_adapter_trace(
                velocity_world=velocity_world,
                robot_heading=robot_heading,
                linear=0.0,
                angular=0.0,
            )
            return 0.0, 0.0
        world_dir = self._normalize(np.asarray(velocity_world, dtype=float))
        world_dir, occ_penalty = self._get_safe_heading(robot_pos, world_dir, observation)
        desired_heading = atan2(world_dir[1], world_dir[0])
        heading_error = self._wrap_angle(desired_heading - robot_heading)
        angular = float(
            np.clip(
                1.5 * self.config.angular_gain * heading_error,
                -angular_limit,
                angular_limit,
            )
        )
        heading_scale = 1.0 - min(1.0, abs(heading_error) / (pi / 2)) * float(
            self.config.orca_heading_slowdown
        )
        heading_scale = min(max(0.0, cos(heading_error)), max(0.0, heading_scale))
        linear = float(min(speed, speed_cap) * max(0.0, 1.0 - occ_penalty) * heading_scale)
        if self.config.orca_stationary_braking and linear > 0.0:
            linear = min(
                linear, self._stationary_forward_speed_limit(robot_pos, robot_heading, observation)
            )

        reverse = self._reverse_projection(
            speed,
            speed_cap,
            angular_limit,
            heading_error,
            occ_penalty,
            robot_pos,
            robot_heading,
            observation,
        )
        if reverse is not None:
            linear, angular = reverse
        self._record_adapter_trace(
            velocity_world=velocity_world,
            robot_heading=robot_heading,
            linear=linear,
            angular=angular,
        )
        return linear, angular

    def _record_adapter_trace(
        self,
        *,
        velocity_world: np.ndarray,
        robot_heading: float,
        linear: float,
        angular: float,
    ) -> None:
        """Capture one optional raw-velocity to unicycle-command projection record.

        The realized world velocity is the instantaneous forward velocity implied by the
        executed unicycle command at the current robot heading.  It intentionally does not
        integrate the angular command over a timestep; this keeps the record a direct
        projection diagnostic rather than a trajectory simulator.
        """
        if not bool(getattr(self.config, "orca_adapter_trace_enabled", False)):
            return

        planned = np.asarray(velocity_world, dtype=float).reshape(-1)[:2]
        if (
            planned.shape != (2,)
            or not np.all(np.isfinite(planned))
            or not np.isfinite(robot_heading)
            or not np.isfinite(linear)
            or not np.isfinite(angular)
        ):
            raise ValueError("ORCA adapter trace requires finite velocity and command values")
        planned_speed = float(np.linalg.norm(planned))
        realized = float(linear) * np.array(
            [cos(float(robot_heading)), sin(float(robot_heading))], dtype=float
        )
        realized_speed = float(np.linalg.norm(realized))
        if planned_speed > self._EPS and realized_speed > self._EPS:
            cosine = float(np.dot(planned, realized) / (planned_speed * realized_speed))
            angle_error = float(acos(float(np.clip(cosine, -1.0, 1.0))))
        else:
            angle_error = None

        self._adapter_trace.append(
            {
                "schema_version": _ORCA_ADAPTER_TRACE_SCHEMA_VERSION,
                "step": int(self._adapter_trace_step),
                "robot_heading_rad": float(robot_heading),
                "planned_velocity_world_mps": [float(planned[0]), float(planned[1])],
                "planned_speed_mps": planned_speed,
                "executed_command_vw": [float(linear), float(angular)],
                "realized_velocity_world_mps": [float(realized[0]), float(realized[1])],
                "executed_speed_mps": realized_speed,
                "angle_error_rad": angle_error,
                "speed_delta_mps": float(realized_speed - planned_speed),
            }
        )
        self._adapter_trace_step += 1

    def adapter_trace(self) -> list[dict[str, Any]]:
        """Return a copy of the optional per-step adapter trace."""
        return [
            {
                **record,
                "planned_velocity_world_mps": list(record["planned_velocity_world_mps"]),
                "executed_command_vw": list(record["executed_command_vw"]),
                "realized_velocity_world_mps": list(record["realized_velocity_world_mps"]),
            }
            for record in self._adapter_trace
        ]

    def adapter_trace_summary(self) -> dict[str, Any]:
        """Summarize optional adapter divergence records for diagnostic reports.

        Returns:
            JSON-safe summary containing sample counts and angle/speed percentiles.
        """
        enabled = bool(getattr(self.config, "orca_adapter_trace_enabled", False))
        records = self._adapter_trace
        summary: dict[str, Any] = {
            "schema_version": _ORCA_ADAPTER_TRACE_SCHEMA_VERSION,
            "enabled": enabled,
            "sample_count": len(records),
            "status": "available" if records else ("enabled_empty" if enabled else "disabled"),
        }
        if not records:
            return summary

        angle_values = np.asarray(
            [
                record["angle_error_rad"]
                for record in records
                if record["angle_error_rad"] is not None
            ],
            dtype=float,
        )
        speed_values = np.asarray([record["speed_delta_mps"] for record in records], dtype=float)
        if angle_values.size:
            summary.update(
                {
                    "angle_error_rad_mean": float(np.mean(angle_values)),
                    "angle_error_rad_p50": float(np.percentile(angle_values, 50)),
                    "angle_error_rad_p95": float(np.percentile(angle_values, 95)),
                    "angle_sample_count": int(angle_values.size),
                }
            )
        else:
            summary.update(
                {
                    "angle_error_rad_mean": None,
                    "angle_error_rad_p50": None,
                    "angle_error_rad_p95": None,
                    "angle_sample_count": 0,
                }
            )
        summary.update(
            {
                "speed_delta_mps_mean": float(np.mean(speed_values)),
                "speed_delta_mps_p50": float(np.percentile(speed_values, 50)),
                "speed_delta_mps_p95": float(np.percentile(speed_values, 95)),
            }
        )
        return summary

    def plan_velocity_world(self, observation: dict) -> np.ndarray:
        """Compute a world-frame translational velocity using ORCA or the heuristic fallback.

        Returns:
            np.ndarray: World-frame ``[vx, vy]`` translational velocity.
        """
        self._solver_people = {}
        if not self._ensure_rvo2():
            return self._heuristic_velocity_world(observation)
        return self._rvo2_velocity_world(observation)

    def plan(self, observation: dict) -> tuple[float, float]:
        """Compute ``(v, w)`` using the ORCA world-velocity plan and unicycle projection.

        Returns:
            tuple[float, float]: Linear and angular velocity command.
        """
        robot_state, _goal_state, _ped_state = self._socnav_fields(observation)
        robot_pos = np.asarray(robot_state["position"], dtype=float)
        robot_heading = float(np.asarray(robot_state["heading"], dtype=float)[0])
        self._no_free_velocity = False
        self._wall_half_planes = ()
        velocity_world = self.plan_velocity_world(observation)
        if self._no_free_velocity and self.config.orca_no_free_velocity_rule == "stop":
            self._no_free_velocity_stops += 1
            velocity_world = np.zeros(2)
        return self._velocity_world_to_command(
            velocity_world=velocity_world,
            robot_pos=robot_pos,
            robot_heading=robot_heading,
            observation=observation,
        )

    def _rvo2_simulator_for(self, scene: _Rvo2Scene) -> tuple[Any, int, list[int]]:
        """Return a simulator reused only for an identical immutable scene signature."""
        signature = (
            scene.time_step,
            scene.neighbor_dist,
            scene.max_neighbors,
            scene.time_horizon,
            scene.time_horizon_obst,
            scene.robot_radius,
            scene.max_speed,
            len(scene.ped_max_speeds),
            scene.ped_radius,
            scene.ped_max_speeds,
            scene.obstacle_vertices,
        )
        if self._rvo2_sim is not None and self._rvo2_signature == signature:
            # RVO2 simulator references are valid when signature matches cached sim
            assert self._rvo2_robot_id is not None
            return self._rvo2_sim, self._rvo2_robot_id, self._rvo2_ped_ids

        sim = _socnav.rvo2.PyRVOSimulator(
            scene.time_step,
            scene.neighbor_dist,
            scene.max_neighbors,
            scene.time_horizon,
            scene.time_horizon_obst,
            scene.robot_radius,
            scene.max_speed,
        )
        robot_id = sim.addAgent(
            tuple(scene.robot_pos),
            scene.neighbor_dist,
            scene.max_neighbors,
            scene.time_horizon,
            scene.time_horizon_obst,
            scene.robot_radius,
            scene.max_speed,
            tuple(scene.robot_velocity_world),
        )
        ped_ids = []
        for idx, ped_max_speed in enumerate(scene.ped_max_speeds):
            ped_ids.append(
                sim.addAgent(
                    tuple(scene.ped_positions[idx]),
                    scene.neighbor_dist,
                    scene.max_neighbors,
                    scene.time_horizon,
                    scene.time_horizon_obst,
                    scene.ped_radius,
                    ped_max_speed,
                    tuple(scene.ped_vel_world[idx]),
                )
            )
        for vertices in scene.obstacle_vertices:
            sim.addObstacle(list(vertices))
        if scene.obstacle_vertices:
            sim.processObstacles()

        self._rvo2_sim = sim
        self._rvo2_signature = signature
        self._rvo2_robot_id = robot_id
        self._rvo2_ped_ids = ped_ids
        return sim, robot_id, ped_ids

    def _rvo2_velocity_world(self, observation: dict) -> np.ndarray:
        """Compute a world-frame velocity using the rvo2 ORCA solver.

        Returns:
            np.ndarray: World-frame ``[vx, vy]`` translational velocity.
        """
        robot_state, goal_state, ped_state = self._socnav_fields(observation)
        robot_pos = np.asarray(robot_state["position"], dtype=float)
        robot_heading = float(np.asarray(robot_state["heading"], dtype=float)[0])
        goal = np.asarray(goal_state["current"], dtype=float)

        preferred_velocity_ego = self._preferred_velocity(
            goal, robot_pos, robot_heading, self.config.max_linear_speed
        )
        if np.linalg.norm(preferred_velocity_ego) < self._EPS:
            return 0.0, 0.0

        preferred_velocity_world = self._ego_to_world(preferred_velocity_ego, robot_heading)

        time_step = self._simulation_timestep(observation)

        robot_radius = float(np.asarray(robot_state.get("radius", [0.3]), dtype=float)[0])
        robot_speed = float(np.asarray(robot_state.get("speed", [0.0]), dtype=float)[0])
        cos_h = float(np.cos(robot_heading))
        sin_h = float(np.sin(robot_heading))
        robot_velocity_world = np.array(
            [robot_speed * cos_h, robot_speed * sin_h],
            dtype=float,
        )

        ped_positions, ped_velocities, ped_count, ped_radius = self._extract_pedestrians(ped_state)
        ped_radius = self.config.orca_pedestrian_radius_m or ped_radius
        preferred_velocity_world = self._apply_commit_bias(
            preferred_velocity_world=preferred_velocity_world,
            robot_pos=robot_pos,
            robot_heading=robot_heading,
            ped_positions=ped_positions,
            observation=observation,
            current_speed=robot_speed,
            goal=goal,
        )
        if ped_count > 0:
            ped_vel_world = np.zeros_like(ped_velocities, dtype=float)
            ped_vel_world[:, 0] = cos_h * ped_velocities[:, 0] - sin_h * ped_velocities[:, 1]
            ped_vel_world[:, 1] = sin_h * ped_velocities[:, 0] + cos_h * ped_velocities[:, 1]
        else:
            ped_vel_world = np.zeros_like(ped_velocities, dtype=float)

        max_neighbors = int(self.config.orca_max_neighbors)
        if max_neighbors <= 0:
            max_neighbors = max(1, ped_count)

        neighbor_dist = float(self.config.orca_neighbor_dist)
        time_horizon = float(self.config.orca_time_horizon)
        time_horizon_obst = float(self.config.orca_time_horizon_obst)
        max_speed = float(self.config.max_linear_speed)
        obstacle_vertices = self._wall_outlines
        if obstacle_vertices is None:
            obstacle_positions, obstacle_radii = self._extract_obstacles_from_grid(
                observation, robot_pos, robot_heading
            )
            obstacle_vertices = tuple(
                (
                    (float(center[0] - radius), float(center[1] - radius)),
                    (float(center[0] + radius), float(center[1] - radius)),
                    (float(center[0] + radius), float(center[1] + radius)),
                    (float(center[0] - radius), float(center[1] + radius)),
                )
                for center, radius in zip(obstacle_positions, obstacle_radii, strict=True)
            )
        stationary = np.all(ped_vel_world.reshape(-1, 2) == 0.0, axis=1)
        walks = ~stationary
        solved = np.ones(len(stationary), dtype=bool)
        if self._frozen_stationary_agents:
            stationary.fill(False)
        stationary_radius = ped_radius + self.config.orca_obstacle_margin
        stationary_share = self.config.orca_stationary_share
        if stationary_share is None and stationary_radius > 0.0 and np.any(stationary):
            # Stationary pedestrians do not share the avoidance correction.
            # Apply the same clearance as for other obstacles when the drive turns.
            offsets = stationary_radius * _STATIONARY_PEDESTRIAN_VERTICES
            obstacle_vertices += tuple(
                tuple((float(x), float(y)) for x, y in center + offsets)
                for center in ped_positions[stationary]
            )
            solved = ~stationary
            ped_positions = ped_positions[solved]
            ped_vel_world = ped_vel_world[solved]
            stationary = stationary[solved]
        ped_max_speeds = tuple(
            max(float(np.linalg.norm(velocity)), max_speed) for velocity in ped_vel_world
        )
        scene = self._Rvo2Scene(
            time_step=time_step,
            neighbor_dist=neighbor_dist,
            max_neighbors=max_neighbors,
            time_horizon=time_horizon,
            time_horizon_obst=time_horizon_obst,
            robot_radius=robot_radius,
            max_speed=max_speed,
            robot_pos=robot_pos,
            robot_velocity_world=robot_velocity_world,
            ped_positions=ped_positions,
            ped_vel_world=ped_vel_world,
            ped_radius=ped_radius,
            ped_max_speeds=ped_max_speeds,
            obstacle_vertices=obstacle_vertices,
        )
        sim, robot_id, ped_ids = self._rvo2_simulator_for(scene)

        # The cached simulator carries state across doStep(), so reset every mutable agent field.
        sim.setAgentPosition(robot_id, tuple(robot_pos))
        sim.setAgentVelocity(robot_id, tuple(robot_velocity_world))
        sim.setAgentPrefVelocity(robot_id, tuple(preferred_velocity_world))
        self._set_people(
            sim,
            ped_ids,
            ped_positions,
            ped_vel_world,
            self._people_radii(stationary, walks[solved], ped_radius),
        )

        sim.doStep()
        self._record_solver_people(sim, ped_ids, walks, solved)
        self._keep_wall_half_planes(sim, robot_id)
        if stationary_share is not None and np.any(stationary):
            stationary_ids = {
                ped_id for ped_id, stood in zip(ped_ids, stationary, strict=True) if stood
            }
            return self._solve_stationary_share(
                sim,
                robot_id,
                stationary_ids,
                robot_velocity_world,
                preferred_velocity_world,
                stationary_share,
            )
        return self._solved_velocity(sim, robot_id)

    def _people_radii(
        self, stands: np.ndarray, walks: np.ndarray, ped_radius: float
    ) -> list[float] | None:
        """Return each person's solver radius, or None if the radius never changes.

        People who stand keep the obstacle margin, and people who walk get the walking margin. A
        person can be neither: a frozen replay treats somebody who stands like anybody else.
        """
        margin = self.config.orca_walking_margin_m
        if self.config.orca_stationary_share is None and not margin:
            return None
        standing = ped_radius + self.config.orca_obstacle_margin
        return [
            standing if stand else ped_radius + margin if walk else ped_radius
            for stand, walk in zip(stands, walks, strict=True)
        ]

    @staticmethod
    def _set_people(
        sim: Any,
        ped_ids: list[int],
        positions: np.ndarray,
        velocities: np.ndarray,
        radii: list[float] | None,
    ) -> None:
        """Give the solver everybody's place and velocity in this decision."""
        for index, (ped_id, position, velocity) in enumerate(
            zip(ped_ids, positions, velocities, strict=True)
        ):
            if radii is not None:
                # Refresh radii on cached simulators when the actor starts or stops.
                sim.setAgentRadius(ped_id, radii[index])
            sim.setAgentPosition(ped_id, tuple(position))
            sim.setAgentVelocity(ped_id, tuple(velocity))
            sim.setAgentPrefVelocity(ped_id, tuple(velocity))

    def _record_solver_people(
        self, sim: Any, ped_ids: list[int], walks: np.ndarray, solved: np.ndarray
    ) -> None:
        """Read back the radius that the solver held for each person in this decision.

        The lists follow the order of the people in the observation. A person whom older settings
        give to the solver as an obstacle has no radius there and gets None. Without the margin
        nothing is recorded.
        """
        if not self.config.orca_walking_margin_m:
            return
        ids = iter(ped_ids)
        # RVO2 returns single precision; six digits undo that and nothing else.
        radii = [round(sim.getAgentRadius(next(ids)), 6) if agent else None for agent in solved]
        self._solver_people = {
            "solver_radius_m": radii,
            "solver_stands": [not bool(walking) for walking in walks],
        }
        for radius, walking in zip(radii, walks, strict=True):
            counts = self._solver_radius_counts.setdefault(
                "walks" if walking else "stands", Counter()
            )
            counts[str(radius)] += 1
        self._walking_margin_steps += bool(walks.any())

    def _keep_wall_half_planes(self, sim: Any, robot_id: int) -> None:
        """Keep the wall constraints of this step for the heading search.

        RVO2 emits obstacle lines first, followed by one line per agent neighbor. Without a bound
        map the obstacles are boxes from the grid, and the search stays free.
        """
        if self._wall_outlines is None:
            return
        wall_count = sim.getAgentNumORCALines(robot_id) - sim.getAgentNumAgentNeighbors(robot_id)
        self._wall_half_planes = tuple(
            sim.getAgentORCALine(robot_id, index) for index in range(wall_count)
        )

    def _solved_velocity(self, sim: Any, robot_id: int) -> np.ndarray:
        """Read the solver's velocity and note whether it breaks one of its half-planes.

        RVO2 does not report that no velocity was free. Its result then lies outside at least
        one half-plane. The check only runs for the counter-experiment that needs it.

        Returns:
            np.ndarray: World-frame velocity.
        """
        velocity = np.asarray(sim.getAgentVelocity(robot_id), dtype=float)
        if self.config.orca_no_free_velocity_rule == "stop":
            self._no_free_velocity = _breaks_half_plane(
                velocity,
                (
                    sim.getAgentORCALine(robot_id, index)
                    for index in range(sim.getAgentNumORCALines(robot_id))
                ),
            )
        return velocity

    def _solve_stationary_share(
        self,
        sim: Any,
        robot_id: int,
        stationary_ids: set[int],
        velocity: np.ndarray,
        preferred: np.ndarray,
        share: float,
    ) -> np.ndarray:
        """Change only the stationary agent's RVO2 half-plane offset.

        RVO2 emits obstacle lines first, followed by one line per agent neighbor.
        Each agent line's point is the current velocity plus half the correction
        vector. Scale that offset for standing people and preserve wall priority.

        Returns:
            The closest feasible velocity to the preferred velocity.
        """
        line_count = sim.getAgentNumORCALines(robot_id)
        neighbor_count = sim.getAgentNumAgentNeighbors(robot_id)
        obstacle_count = line_count - neighbor_count
        standing_lines = {
            obstacle_count + index
            for index in range(neighbor_count)
            if sim.getAgentAgentNeighbor(robot_id, index) in stationary_ids
        }
        if not standing_lines:
            return self._solved_velocity(sim, robot_id)

        lines = []
        for index in range(line_count):
            x, y, dx, dy = sim.getAgentORCALine(robot_id, index)
            point = np.array([x, y])
            if index in standing_lines:
                point = velocity + (2.0 * share) * (point - velocity)
            lines.append(self._OrcaLine(point=point, direction=np.array([dx, dy])))
        return self._solve_orca_velocity(lines, preferred, num_obstacle_lines=obstacle_count)

    def _heuristic_velocity_world(self, observation: dict) -> np.ndarray:
        """Compute a world-frame velocity using the legacy ORCA-inspired heuristic.

        Returns:
            np.ndarray: World-frame ``[vx, vy]`` translational velocity.
        """
        robot_state, goal_state, ped_state = self._socnav_fields(observation)
        robot_pos = np.asarray(robot_state["position"], dtype=float)
        robot_heading = float(np.asarray(robot_state["heading"], dtype=float)[0])
        goal = np.asarray(goal_state["current"], dtype=float)

        preferred_velocity = self._preferred_velocity(
            goal, robot_pos, robot_heading, self.config.max_linear_speed
        )
        if np.linalg.norm(preferred_velocity) < self._EPS:
            return 0.0, 0.0

        ped_positions, ped_velocities, _ped_count, ped_radius = self._extract_pedestrians(ped_state)
        ped_radius = self.config.orca_pedestrian_radius_m or ped_radius
        robot_speed = float(np.asarray(robot_state.get("speed", [0.0]), dtype=float)[0])
        robot_velocity = np.array([robot_speed, 0.0], dtype=float)
        preferred_velocity_world = self._apply_commit_bias(
            preferred_velocity_world=self._ego_to_world(preferred_velocity, robot_heading),
            robot_pos=robot_pos,
            robot_heading=robot_heading,
            ped_positions=ped_positions,
            observation=observation,
            current_speed=robot_speed,
            goal=goal,
        )
        preferred_velocity = self._world_to_ego_vec(preferred_velocity_world, robot_heading)

        time_step = self._simulation_timestep(observation)
        robot_radius = float(np.asarray(robot_state.get("radius", [0.3]), dtype=float)[0])

        lines = self._build_orca_lines(
            robot_pos=robot_pos,
            robot_heading=robot_heading,
            robot_velocity=robot_velocity,
            ped_positions=ped_positions,
            ped_velocities=ped_velocities,
            robot_radius=robot_radius,
            ped_radius=ped_radius,
            time_step=time_step,
            handle_stationary_pedestrians=not self._frozen_stationary_agents,
            walking_margin=self.config.orca_walking_margin_m,
        )
        obstacle_positions, obstacle_radii = self._extract_obstacles_from_grid(
            observation, robot_pos, robot_heading
        )
        if obstacle_positions.size:
            obstacle_velocities = np.zeros_like(obstacle_positions, dtype=float)
            lines.extend(
                self._build_orca_lines(
                    robot_pos=robot_pos,
                    robot_heading=robot_heading,
                    robot_velocity=robot_velocity,
                    ped_positions=obstacle_positions,
                    ped_velocities=obstacle_velocities,
                    robot_radius=robot_radius,
                    ped_radius=obstacle_radii,
                    time_step=time_step,
                    time_horizon=self.config.orca_time_horizon_obst,
                    neighbor_dist=self.config.orca_obstacle_range,
                )
            )
        new_velocity = self._solve_orca_velocity(lines, preferred_velocity)
        return self._ego_to_world(new_velocity, robot_heading)

    def _heuristic_plan(self, observation: dict) -> tuple[float, float]:
        """Compute ``(v, w)`` using the legacy ORCA-inspired heuristic.

        Returns:
            tuple[float, float]: Linear and angular velocity command.
        """
        robot_state, _goal_state, _ped_state = self._socnav_fields(observation)
        robot_pos = np.asarray(robot_state["position"], dtype=float)
        robot_heading = float(np.asarray(robot_state["heading"], dtype=float)[0])
        velocity_world = self._heuristic_velocity_world(observation)
        return self._velocity_world_to_command(
            velocity_world=velocity_world,
            robot_pos=robot_pos,
            robot_heading=robot_heading,
            observation=observation,
        )

    def _walking_margin_record(self) -> dict[str, Any]:
        """Return the margin to people who walk, how often it acted and the solver's radii.

        Returns:
            Nothing with the default margin of zero, so that such a record stays as it was.
        """
        margin = getattr(getattr(self, "config", None), "orca_walking_margin_m", 0.0)
        if not margin:
            return {}
        empty = {"solver_radius_m": None, "solver_stands": None}
        return {
            "walking_margin_m": margin,
            "walking_margin_steps": self._walking_margin_steps,
            "solver_radius_person_steps": {
                group: dict(sorted(counts.items()))
                for group, counts in sorted(self._solver_radius_counts.items())
            },
            "last_decision": {**empty, **self._solver_people},
        }

    def diagnostics(self) -> dict[str, Any]:
        """Return execution and optional adapter-projection diagnostics."""
        payload: dict[str, Any] = {"planner_type": "ORCAPlannerAdapter"}
        if getattr(getattr(self, "config", None), "orca_no_free_velocity_rule", None) == "stop":
            payload["no_free_velocity_stops"] = self._no_free_velocity_stops
        payload.update(self._walking_margin_record())
        enabled = bool(getattr(getattr(self, "config", None), "orca_adapter_trace_enabled", False))
        if not enabled:
            return payload

        payload.update(
            {
                "adapter_trace_schema_version": _ORCA_ADAPTER_TRACE_SCHEMA_VERSION,
                "adapter_trace_enabled": True,
                "adapter_trace_summary": self.adapter_trace_summary(),
                "adapter_trace": self.adapter_trace(),
            }
        )
        return payload


class HRVOPlannerAdapter(ORCAPlannerAdapter):
    """Hybrid Reciprocal Velocity Obstacles local planner.

    This is a local, benchmark-facing HRVO-inspired implementation informed by the
    upstream `snape/HRVO` geometry and the lightweight VO reference linked in
    issue `#726`. It remains an in-repo implementation rather than an upstream
    wrapper and should therefore be treated conservatively in benchmark claims.
    """

    @dataclass
    class _VelocityObstacle:
        """Hybrid reciprocal velocity obstacle with apex and side rays."""

        apex: np.ndarray
        side1: np.ndarray
        side2: np.ndarray

    @dataclass
    class _Candidate:
        """Candidate velocity and the VO boundaries that generated it."""

        position: np.ndarray
        obstacle1: int
        obstacle2: int

    @staticmethod
    def _clip_arcsin_ratio(numerator: float, denominator: float) -> float:
        """Return a numerically safe ratio for ``asin``."""
        if denominator <= 0.0:
            return 1.0
        return float(np.clip(numerator / denominator, -1.0, 1.0))

    @classmethod
    def _tangent_direction(cls, angle: float) -> np.ndarray:
        """Return a unit ray direction for a tangent boundary angle."""
        return cls._normalize(np.array([np.cos(angle), np.sin(angle)], dtype=float))

    @classmethod
    def _project_onto_side(
        cls, apex: np.ndarray, side: np.ndarray, point: np.ndarray
    ) -> np.ndarray:
        """Project a point onto the forward ray starting at ``apex`` along ``side``.

        Returns:
            np.ndarray: Closest point on the forward ray.
        """
        t = max(float(np.dot(point - apex, side)), 0.0)
        return apex + t * side

    @classmethod
    def _circle_side_intersections(
        cls,
        apex: np.ndarray,
        side: np.ndarray,
        radius: float,
    ) -> list[np.ndarray]:
        """Return intersections between a forward ray and the speed circle."""
        d = cls._det(apex, side)
        discriminant = radius * radius - d * d
        if discriminant <= 0.0:
            return []
        offset = float(np.dot(apex, side))
        root = float(np.sqrt(discriminant))
        intersections: list[np.ndarray] = []
        for t in (-offset - root, -offset + root):
            if t >= 0.0:
                intersections.append(apex + t * side)
        return intersections

    @classmethod
    def _ray_intersection(
        cls,
        apex1: np.ndarray,
        side1: np.ndarray,
        apex2: np.ndarray,
        side2: np.ndarray,
    ) -> np.ndarray | None:
        """Return the intersection of two forward rays when it lies on both rays."""
        determinant = cls._det(side1, side2)
        if abs(determinant) <= cls._EPS:
            return None
        delta = apex2 - apex1
        s = cls._det(delta, side2) / determinant
        t = cls._det(delta, side1) / determinant
        if s < 0.0 or t < 0.0:
            return None
        return apex1 + s * side1

    @classmethod
    def _inside_velocity_obstacle(
        cls,
        obstacle: _VelocityObstacle,
        velocity: np.ndarray,
    ) -> bool:
        """Return whether a velocity lies inside the HRVO forbidden cone."""
        rel = velocity - obstacle.apex
        return (
            cls._det(obstacle.side2, rel) <= cls._EPS and cls._det(obstacle.side1, rel) >= -cls._EPS
        )

    def _build_hrvo_obstacles(
        self,
        *,
        robot_velocity_world: np.ndarray,
        preferred_velocity_world: np.ndarray,
        other_positions: np.ndarray,
        other_velocities_world: np.ndarray,
        other_pref_velocities_world: np.ndarray,
        robot_radius: float,
        other_radii: np.ndarray,
        time_step: float,
    ) -> list[_VelocityObstacle]:
        """Construct HRVO cones for nearby dynamic neighbors.

        Returns:
            list[_VelocityObstacle]: HRVO cones in world-velocity space.
        """
        neighbor_dist = max(float(self.config.hrvo_neighbor_dist), 0.0)
        max_neighbors = max(int(self.config.hrvo_max_neighbors), 0)
        effective_time_horizon = max(float(self.config.hrvo_time_horizon), self._EPS)
        uncertainty_offset = max(float(self.config.hrvo_uncertainty_offset), 0.0)
        if other_positions.size == 0:
            return []

        offsets = other_positions
        dist_sq = np.einsum("ij,ij->i", offsets, offsets)
        if neighbor_dist > 0.0:
            keep = dist_sq <= neighbor_dist * neighbor_dist
        else:
            keep = np.ones((other_positions.shape[0],), dtype=bool)
        if not np.any(keep):
            return []

        order = np.argsort(dist_sq[keep])
        if max_neighbors > 0:
            order = order[:max_neighbors]
        kept_positions = other_positions[keep][order]
        kept_velocities = other_velocities_world[keep][order]
        kept_pref_velocities = other_pref_velocities_world[keep][order]
        kept_radii = other_radii[keep][order]

        velocity_obstacles: list[self._VelocityObstacle] = []
        for other_position, other_velocity, other_pref_velocity, other_radius in zip(
            kept_positions,
            kept_velocities,
            kept_pref_velocities,
            kept_radii,
            strict=True,
        ):
            relative_position = np.asarray(other_position, dtype=float)
            relative_velocity = robot_velocity_world - np.asarray(other_velocity, dtype=float)
            combined_radius = robot_radius + float(other_radius)
            distance = float(np.linalg.norm(relative_position))
            if distance < self._EPS:
                continue
            speed_horizon = (
                np.linalg.norm(robot_velocity_world)
                + np.linalg.norm(other_velocity)
                + np.linalg.norm(other_pref_velocity)
                + float(self.config.max_linear_speed)
            ) * effective_time_horizon
            if distance > combined_radius + speed_horizon:
                continue

            if distance > combined_radius:
                angle = float(np.arctan2(relative_position[1], relative_position[0]))
                opening = float(np.arcsin(self._clip_arcsin_ratio(combined_radius, distance)))
                side1 = self._tangent_direction(angle - opening)
                side2 = self._tangent_direction(angle + opening)
                side_det = max(2.0 * np.sin(opening) * np.cos(opening), self._EPS)
                pref_delta = preferred_velocity_world - np.asarray(other_pref_velocity, dtype=float)
                if self._det(relative_position, pref_delta) > 0.0:
                    scale = 0.5 * self._det(relative_velocity, side2) / side_det
                    apex = other_velocity + scale * side1
                else:
                    scale = 0.5 * self._det(relative_velocity, side1) / side_det
                    apex = other_velocity + scale * side2
                apex = apex - (
                    uncertainty_offset * distance / max(combined_radius, self._EPS)
                ) * self._normalize(relative_position)
            else:
                apex = 0.5 * (np.asarray(other_velocity, dtype=float) + robot_velocity_world) - (
                    uncertainty_offset
                    + 0.5 * (combined_radius - distance) / max(time_step, self._EPS)
                ) * self._normalize(relative_position)
                normal = self._normalize(np.array([-relative_position[1], relative_position[0]]))
                side1 = normal
                side2 = -normal

            velocity_obstacles.append(
                self._VelocityObstacle(
                    apex=np.asarray(apex, dtype=float),
                    side1=np.asarray(side1, dtype=float),
                    side2=np.asarray(side2, dtype=float),
                )
            )
        return velocity_obstacles

    def _seed_hrvo_candidate(self, preferred_velocity_world: np.ndarray) -> np.ndarray:
        """Return the bounded preferred velocity used to seed HRVO candidate search.

        Returns:
            np.ndarray: Preferred velocity clipped to the planner speed limit.
        """
        max_speed = float(self.config.max_linear_speed)
        preferred_speed = float(np.linalg.norm(preferred_velocity_world))
        if preferred_speed <= max_speed:
            return preferred_velocity_world.copy()
        return preferred_velocity_world / max(preferred_speed, self._EPS) * max_speed

    def _hrvo_boundary_candidates(
        self,
        velocity_obstacles: list[_VelocityObstacle],
        preferred_velocity_world: np.ndarray,
    ) -> list[_Candidate]:
        """Enumerate candidates from individual obstacle boundaries and the speed circle.

        Returns:
            list[_Candidate]: Candidate velocities sourced from one obstacle at a time.
        """
        max_speed = float(self.config.max_linear_speed)
        candidates: list[self._Candidate] = []
        for index, obstacle in enumerate(velocity_obstacles):
            for side in (obstacle.side1, obstacle.side2):
                projected = self._project_onto_side(obstacle.apex, side, preferred_velocity_world)
                if np.linalg.norm(projected) <= max_speed + self._EPS:
                    candidates.append(
                        self._Candidate(position=projected, obstacle1=index, obstacle2=index)
                    )
                for point in self._circle_side_intersections(obstacle.apex, side, max_speed):
                    candidates.append(
                        self._Candidate(position=point, obstacle1=-1, obstacle2=index)
                    )
        return candidates

    def _hrvo_intersection_candidates(
        self,
        velocity_obstacles: list[_VelocityObstacle],
    ) -> list[_Candidate]:
        """Enumerate candidates from intersections between obstacle boundary rays.

        Returns:
            list[_Candidate]: Candidate velocities defined by paired obstacle boundaries.
        """
        max_speed = float(self.config.max_linear_speed)
        candidates: list[self._Candidate] = []
        for left_index, left_obstacle in enumerate(velocity_obstacles[:-1]):
            for right_index, right_obstacle in enumerate(
                velocity_obstacles[left_index + 1 :],
                start=left_index + 1,
            ):
                for left_side in (left_obstacle.side1, left_obstacle.side2):
                    for right_side in (right_obstacle.side1, right_obstacle.side2):
                        point = self._ray_intersection(
                            left_obstacle.apex,
                            left_side,
                            right_obstacle.apex,
                            right_side,
                        )
                        if point is None:
                            continue
                        if np.linalg.norm(point) <= max_speed + self._EPS:
                            candidates.append(
                                self._Candidate(
                                    position=point,
                                    obstacle1=left_index,
                                    obstacle2=right_index,
                                )
                            )
        return candidates

    def _preferred_lateral_axis(self, preferred_velocity_world: np.ndarray) -> np.ndarray:
        """Return a rotation-invariant lateral axis relative to the preferred velocity.

        Returns:
            np.ndarray: Unit vector perpendicular to the preferred velocity.
        """
        norm = float(np.linalg.norm(preferred_velocity_world))
        if norm < self._EPS:
            return np.array([0.0, 1.0], dtype=float)
        pref_unit = preferred_velocity_world / norm
        return np.array([-pref_unit[1], pref_unit[0]], dtype=float)

    def _solve_hrvo_velocity(
        self,
        velocity_obstacles: list[_VelocityObstacle],
        preferred_velocity_world: np.ndarray,
    ) -> np.ndarray:
        """Select the feasible candidate nearest to the preferred velocity.

        Returns:
            np.ndarray: Chosen HRVO world-frame velocity.
        """
        seed = self._seed_hrvo_candidate(preferred_velocity_world)
        candidates = [self._Candidate(position=seed, obstacle1=-1, obstacle2=-1)]
        candidates.extend(
            self._hrvo_boundary_candidates(velocity_obstacles, preferred_velocity_world)
        )
        candidates.extend(self._hrvo_intersection_candidates(velocity_obstacles))
        lateral_axis = self._preferred_lateral_axis(preferred_velocity_world)

        candidates.sort(
            key=lambda candidate: (
                float(np.linalg.norm(candidate.position - preferred_velocity_world)),
                float(abs(float(np.dot(candidate.position, lateral_axis))) < 1e-6),
                -float(abs(float(np.dot(candidate.position, lateral_axis)))),
            )
        )
        best_invalid: np.ndarray | None = None
        best_invalid_cover = -1
        for candidate in candidates:
            valid = True
            for obstacle_index, obstacle in enumerate(velocity_obstacles):
                if obstacle_index in {candidate.obstacle1, candidate.obstacle2}:
                    continue
                if self._inside_velocity_obstacle(obstacle, candidate.position):
                    valid = False
                    if obstacle_index > best_invalid_cover:
                        best_invalid = candidate.position
                        best_invalid_cover = obstacle_index
                    break
            if valid:
                return candidate.position
        return best_invalid if best_invalid is not None else seed

    def _break_hrvo_symmetry(
        self,
        velocity_obstacles: list[_VelocityObstacle],
        preferred_velocity_world: np.ndarray,
        solved_velocity_world: np.ndarray,
    ) -> np.ndarray:
        """Resolve exact symmetric ties by committing to one obstacle boundary.

        Returns:
            np.ndarray: Symmetry-broken world-frame velocity.
        """
        lateral_axis = self._preferred_lateral_axis(preferred_velocity_world)
        solved_lateral = float(np.dot(solved_velocity_world, lateral_axis))
        if abs(solved_lateral) > 1e-6 or not velocity_obstacles:
            return solved_velocity_world
        if not any(
            self._inside_velocity_obstacle(obstacle, preferred_velocity_world)
            or self._inside_velocity_obstacle(obstacle, solved_velocity_world)
            for obstacle in velocity_obstacles
        ):
            return solved_velocity_world

        choices: list[np.ndarray] = []
        max_speed = float(self.config.max_linear_speed)
        for obstacle in velocity_obstacles:
            for side in (obstacle.side1, obstacle.side2):
                candidate = self._project_onto_side(obstacle.apex, side, preferred_velocity_world)
                candidate_lateral = float(np.dot(candidate, lateral_axis))
                if (
                    np.linalg.norm(candidate) <= max_speed + self._EPS
                    and abs(candidate_lateral) > 1e-6
                ):
                    choices.append(candidate)
        if not choices:
            return solved_velocity_world
        choices.sort(
            key=lambda candidate: (
                float(np.linalg.norm(candidate - preferred_velocity_world)),
                -float(abs(float(np.dot(candidate, lateral_axis)))),
                -float(np.dot(candidate, lateral_axis)),
            )
        )
        return choices[0]

    def plan_velocity_world(self, observation: dict) -> np.ndarray:
        """Compute a world-frame translational velocity with the local HRVO solver.

        Returns:
            np.ndarray: World-frame ``[vx, vy]`` translational velocity.
        """
        robot_state, goal_state, ped_state = self._socnav_fields(observation)
        robot_pos = np.asarray(robot_state["position"], dtype=float)
        robot_heading = float(np.asarray(robot_state["heading"], dtype=float)[0])
        goal = np.asarray(goal_state["current"], dtype=float)

        preferred_velocity_ego = self._preferred_velocity(
            goal,
            robot_pos,
            robot_heading,
            float(self.config.max_linear_speed),
        )
        if np.linalg.norm(preferred_velocity_ego) < self._EPS:
            return np.zeros(2, dtype=float)
        preferred_velocity_world = self._ego_to_world(preferred_velocity_ego, robot_heading)

        robot_speed = float(np.asarray(robot_state.get("speed", [0.0]), dtype=float)[0])
        robot_velocity_world = np.array(
            [
                robot_speed * float(np.cos(robot_heading)),
                robot_speed * float(np.sin(robot_heading)),
            ],
            dtype=float,
        )
        robot_radius = float(np.asarray(robot_state.get("radius", [0.3]), dtype=float)[0])
        time_step = self._simulation_timestep(observation)

        ped_positions, ped_velocities, ped_count, ped_radius = self._extract_pedestrians(ped_state)
        if ped_count > 0:
            cos_h = float(np.cos(robot_heading))
            sin_h = float(np.sin(robot_heading))
            ped_vel_world = np.zeros_like(ped_velocities, dtype=float)
            ped_vel_world[:, 0] = cos_h * ped_velocities[:, 0] - sin_h * ped_velocities[:, 1]
            ped_vel_world[:, 1] = sin_h * ped_velocities[:, 0] + cos_h * ped_velocities[:, 1]
            ped_pref_vel_world = ped_vel_world.copy()
            ped_radii = np.full((ped_positions.shape[0],), float(ped_radius), dtype=float)
        else:
            ped_positions = np.zeros((0, 2), dtype=float)
            ped_vel_world = np.zeros((0, 2), dtype=float)
            ped_pref_vel_world = np.zeros((0, 2), dtype=float)
            ped_radii = np.zeros((0,), dtype=float)

        obstacle_positions, obstacle_radii = self._extract_obstacles_from_grid(
            observation,
            robot_pos,
            robot_heading,
        )
        if obstacle_positions.size:
            obstacle_offsets = obstacle_positions - robot_pos[None, :]
            obstacle_vel_world = np.zeros_like(obstacle_offsets, dtype=float)
            obstacle_pref_vel_world = np.zeros_like(obstacle_offsets, dtype=float)
        else:
            obstacle_offsets = np.zeros((0, 2), dtype=float)
            obstacle_vel_world = np.zeros((0, 2), dtype=float)
            obstacle_pref_vel_world = np.zeros((0, 2), dtype=float)
            obstacle_radii = np.zeros((0,), dtype=float)

        if ped_positions.size or obstacle_offsets.size:
            other_positions = np.concatenate(
                [ped_positions - robot_pos[None, :], obstacle_offsets],
                axis=0,
            )
            other_velocities_world = np.concatenate([ped_vel_world, obstacle_vel_world], axis=0)
            other_pref_velocities_world = np.concatenate(
                [ped_pref_vel_world, obstacle_pref_vel_world],
                axis=0,
            )
            other_radii = np.concatenate([ped_radii, obstacle_radii], axis=0)
        else:
            return preferred_velocity_world

        velocity_obstacles = self._build_hrvo_obstacles(
            robot_velocity_world=robot_velocity_world,
            preferred_velocity_world=preferred_velocity_world,
            other_positions=other_positions,
            other_velocities_world=other_velocities_world,
            other_pref_velocities_world=other_pref_velocities_world,
            robot_radius=robot_radius,
            other_radii=other_radii,
            time_step=time_step,
        )
        if not velocity_obstacles:
            return preferred_velocity_world
        solved = self._solve_hrvo_velocity(velocity_obstacles, preferred_velocity_world)
        return self._break_hrvo_symmetry(
            velocity_obstacles,
            preferred_velocity_world,
            solved,
        )


def make_orca_policy(
    config: SocNavPlannerConfig | None = None, *, allow_fallback: bool = False
) -> SocNavPlannerPolicy:
    """
    Convenience constructor for ORCA-like planner policy.

    Returns:
        SocNavPlannerPolicy: Policy wrapping ORCAPlannerAdapter.
    """

    return SocNavPlannerPolicy(
        adapter=ORCAPlannerAdapter(config=config, allow_fallback=allow_fallback)
    )


def make_hrvo_policy(config: SocNavPlannerConfig | None = None) -> SocNavPlannerPolicy:
    """
    Convenience constructor for the local HRVO planner policy.

    Returns:
        SocNavPlannerPolicy: Policy wrapping HRVOPlannerAdapter.
    """

    return SocNavPlannerPolicy(adapter=HRVOPlannerAdapter(config=config))


__all__ = [
    "HRVOPlannerAdapter",
    "ORCAPlannerAdapter",
    "make_hrvo_policy",
    "make_orca_policy",
]
