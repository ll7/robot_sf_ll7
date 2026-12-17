"""Thin adapter around the bundled `fast-pysf` (pysocialforce) simulator to
provide point-wise force queries and convenient force-field sampling.

This adapter uses the real APIs present in the vendored `fast-pysf` copy
(`pysocialforce.simulator`, `pysocialforce.forces`, `pysocialforce.scene`).

Design goals:
- Reliable: call the canonical functions where available.
- Defensive: fall back to simple heuristics when an API is missing.
- Documented: clear docstrings and type hints.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import pysocialforce as pysf
from loguru import logger
from pysocialforce import forces as pf_forces
from pysocialforce.config import (
    BODY_EDGE_EXPONENTIAL_LAW_VERSIONS,
    BODY_EDGE_EXPONENTIAL_V3_CONTACT_STIFF,
    BODY_EDGE_EXPONENTIAL_V3_MULTI_SEGMENT,
    BODY_EDGE_EXPONENTIAL_V3_PHYSICAL_MARGIN,
    FOUNDATION_WALL_PAIRS,
    OBSTACLE_FORCE_DISTANCE_FLOOR,
    resolve_obstacle_force_law,
)

if TYPE_CHECKING:
    from collections.abc import Sequence


class FastPysfWrapper:
    """Adapter that exposes get_forces_at() and get_force_field().

    The implementation composes individual force contributions using the
    canonical functions defined in `pysocialforce.forces`:
    - `social_force_ped_ped` for pairwise pedestrian-social interactions
    - `obstacle_force_for_law` for versioned obstacle contributions
    - (optional) desired force is computed inline when a goal is provided

    Notes:
    - All returned forces are 2D numpy arrays (x, y).
    - For performance sample many points use `get_force_field` which batches
      calls in Python; for very large grids consider implementing a native
      batched kernel inside `fast-pysf`.
    """

    def __init__(self, simulator: pysf.Simulator):
        """Wrap a PySocialForce simulator for force queries.

        Args:
            simulator: Active PySocialForce simulator instance to query.
        """
        self.sim = simulator
        n_agents = simulator.peds.size()
        if n_agents < 0:
            raise ValueError(f"n_agents must be non-negative (got {n_agents})")

        # Validate before the wrapper can enter any numerical fallback path. An
        # invalid selector must never degrade into a zero obstacle contribution.
        self._resolve_obstacle_force_law()

        # Named caches for precomputed force grids. Each cache is a dict with
        # keys: 'xs' (1D array), 'ys' (1D array), 'field' (H,W,2 array).
        self._force_grid_caches: dict[str, dict] = {}
        self._diagnostics: dict[str, Any] = {
            "planner_type": type(self).__name__,
            "fallback": False,
            "fallback_count": 0,
            "fallback_reason": None,
            "fallback_reasons": {},
        }
        self._warned_fallback_reasons: set[str] = set()
        self._obstacle_force_applied = False

    def _resolve_obstacle_force_law(self) -> str:
        """Resolve the configured law before entering numerical fallback paths.

        Returns:
            Canonical obstacle-force law identifier.
        """
        return resolve_obstacle_force_law(
            getattr(self.sim.config.obstacle_force_config, "law_version", None)
        )

    def _obstacle_force_enabled(self) -> bool:
        """Return whether the effective obstacle law can contribute."""
        if self._resolve_obstacle_force_law() in FOUNDATION_WALL_PAIRS:
            return True
        try:
            return float(self.sim.config.obstacle_force_config.factor) != 0.0
        except (TypeError, ValueError):
            return True

    def obstacle_force_law_metadata(self) -> dict[str, Any]:
        """Return the wrapper's resolved law and runtime application state."""
        config = self.sim.config.obstacle_force_config
        factor = float(getattr(config, "factor", 1.0))
        agent_radius = float(self.sim.peds.agent_radius)
        law_version = self._resolve_obstacle_force_law()
        parameters = {
            "factor": factor,
            "agent_radius": agent_radius,
            "distance_floor": OBSTACLE_FORCE_DISTANCE_FLOOR,
        }
        if law_version in BODY_EDGE_EXPONENTIAL_LAW_VERSIONS:
            parameters.update(
                {
                    "amplitude_unscaled": pf_forces.BODY_EDGE_EXPONENTIAL_AMPLITUDE_UNSCALED,
                    "amplitude_m_s2": factor * pf_forces.BODY_EDGE_EXPONENTIAL_AMPLITUDE_UNSCALED,
                    "decay_m": pf_forces.BODY_EDGE_EXPONENTIAL_DECAY_M,
                    "range_m": pf_forces.BODY_EDGE_EXPONENTIAL_RANGE_M,
                }
            )
            if law_version in (
                BODY_EDGE_EXPONENTIAL_V3_PHYSICAL_MARGIN,
                BODY_EDGE_EXPONENTIAL_V3_CONTACT_STIFF,
            ):
                parameters["contact_radius_margin_m"] = (
                    pf_forces.BODY_EDGE_EXPONENTIAL_PHYSICAL_MARGIN_M
                )
            if law_version == BODY_EDGE_EXPONENTIAL_V3_CONTACT_STIFF:
                parameters.update(
                    {
                        "contact_bias_unscaled": (
                            pf_forces.BODY_EDGE_EXPONENTIAL_CONTACT_BIAS_UNSCALED
                        ),
                        "contact_bias_m_s2": (
                            factor * pf_forces.BODY_EDGE_EXPONENTIAL_CONTACT_BIAS_UNSCALED
                        ),
                        "contact_stiffness_unscaled_per_m": (
                            pf_forces.BODY_EDGE_EXPONENTIAL_CONTACT_STIFFNESS_UNSCALED_PER_M
                        ),
                        "contact_stiffness_m_s2_per_m": (
                            factor
                            * pf_forces.BODY_EDGE_EXPONENTIAL_CONTACT_STIFFNESS_UNSCALED_PER_M
                        ),
                    }
                )
        return pf_forces.obstacle_force_law_metadata(
            law_version,
            site="fast_pysf_wrapper",
            body_radius_m=agent_radius,
            geometry_convention=(
                "all_nearby_distinct_surface_points"
                if law_version == BODY_EDGE_EXPONENTIAL_V3_MULTI_SEGMENT
                else "nearest_finite_segment_surface"
                if law_version in BODY_EDGE_EXPONENTIAL_LAW_VERSIONS
                else "map_line_endpoints_orthogonal_vector"
            ),
            radius_convention=(
                "physical_body_edge_clearance"
                if law_version in BODY_EDGE_EXPONENTIAL_LAW_VERSIONS
                else "agent_radius_direct"
            ),
            enabled=self._obstacle_force_enabled(),
            applied=bool(getattr(self, "_obstacle_force_applied", False)),
            resolution_mode=getattr(config, "obstacle_force_law_resolution_mode", None),
            parameters=parameters,
        )

    def diagnostics(self) -> dict[str, Any]:
        """Return a JSON-safe copy of force-kernel fallback diagnostics.

        Fallbacks preserve the historical force output for compatibility, but
        they are not equivalent benchmark execution. The ledger therefore
        records whether a fallback occurred, its first stable reason, and the
        count for every reason observed during this wrapper's lifetime.

        Returns:
            Mapping with the planner type and fallback counters/reasons.
        """
        payload = dict(self._diagnostics)
        payload["fallback_reasons"] = dict(self._diagnostics["fallback_reasons"])
        payload["obstacle_force_law"] = self.obstacle_force_law_metadata()
        return payload

    def _record_fallback(self, reason: str, exc: BaseException | None = None) -> None:
        """Record and warn about one force-kernel fallback.

        Warnings are emitted once per stable reason to avoid flooding force
        field and benchmark logs, while diagnostics retain every occurrence.
        """
        self._diagnostics["fallback"] = True
        self._diagnostics["fallback_count"] += 1
        reasons = self._diagnostics["fallback_reasons"]
        reasons[reason] = reasons.get(reason, 0) + 1
        if self._diagnostics["fallback_reason"] is None:
            self._diagnostics["fallback_reason"] = reason

        if reason not in self._warned_fallback_reasons:
            exception_type = type(exc).__name__ if exc is not None else "unavailable"
            logger.warning(
                "FastPysfWrapper force fallback reason={} exception_type={}",
                reason,
                exception_type,
            )
            self._warned_fallback_reasons.add(reason)

    def _ped_positions_and_velocities(self) -> tuple[np.ndarray, np.ndarray]:
        """Return arrays (N,2) positions and velocities for all pedestrians.

        Returns:
            tuple[np.ndarray, np.ndarray]: A pair of (N, 2) arrays containing positions
                and velocities for all N pedestrians in the simulation.
        """
        pos = self.sim.peds.pos()
        vel = self.sim.peds.vel()
        return pos, vel

    def _social_params(self):
        """Extract Social Force model parameters from simulator configuration.

        Returns:
            tuple[float, float, float, float, float]: Social Force parameters
                (n, n_prime, lambda_importance, gamma, factor) used for pedestrian
                repulsion calculations.
        """
        cfg = self.sim.config.social_force_config
        return cfg.n, cfg.n_prime, cfg.lambda_importance, cfg.gamma, cfg.factor

    def _get_obstacles_raw(self) -> np.ndarray:
        # Returns array shape (M,6) where cols 0:4 are line endpoints and 4:6 orthovec
        """Extract raw obstacle line segments from the simulation environment.

        Returns:
            np.ndarray: Array of shape (M, 6) where each row contains a line segment
                with columns [start_x, start_y, end_x, end_y, ortho_x, ortho_y].
        """
        return self.sim.get_raw_obstacles()

    # --- small helper functions to reduce complexity ---
    def _compute_desired_force(self, p: np.ndarray, desired_goal: Sequence[float]) -> np.ndarray:
        """Compute the goal-directed desired force at a given point.

        Args:
            p: 2D position array [x, y] where force is evaluated.
            desired_goal: 2D goal position [x, y] that attracts the pedestrian.

        Returns:
            np.ndarray: 2D force vector [fx, fy] pointing toward the goal, scaled by
                desired speed and relaxation time from configuration.
        """
        goal = np.asarray(desired_goal, dtype=float).reshape(2)
        dir_vec = goal - p
        dist = np.linalg.norm(dir_vec)
        dir_unit = dir_vec / dist if dist != 0 else np.zeros(2)

        tau = float(self.sim.config.desired_force_config.relaxation_time)
        max_speed = self._mean_pedestrian_max_speed()
        v_des = dir_unit * max_speed
        f_des = (v_des - np.zeros(2)) / tau
        f_des = f_des * float(self.sim.config.desired_force_config.factor)
        return f_des

    def _compute_desired_forces_at_points(
        self,
        points: np.ndarray,
        desired_goal: Sequence[float],
    ) -> np.ndarray:
        """Compute desired forces for a batch of 2D query points.

        Returns:
            Desired-force vectors with shape ``(N, 2)``.
        """
        goal = np.asarray(desired_goal, dtype=float).reshape(2)
        dir_vecs = goal - points
        distances = np.linalg.norm(dir_vecs, axis=1)
        dir_units = np.zeros_like(points, dtype=float)
        nonzero = distances != 0
        dir_units[nonzero] = dir_vecs[nonzero] / distances[nonzero, np.newaxis]

        tau = float(self.sim.config.desired_force_config.relaxation_time)
        max_speed = self._mean_pedestrian_max_speed()
        desired_forces = (dir_units * max_speed) / tau
        return desired_forces * float(self.sim.config.desired_force_config.factor)

    def _mean_pedestrian_max_speed(self) -> float:
        """Return the finite positive mean desired speed used for the desired force.

        In 0.0.8 the desired speed and the speed cap are one array; with a separate
        cap (#10526) the goal force uses the desired speed, not the cap.
        """
        max_speed = 1.0
        try:
            peds = self.sim.peds
            desired = getattr(peds, "desired_speeds", None)
            speeds = np.asarray(peds.max_speeds if desired is None else desired, dtype=float)
            if speeds.size > 0:
                finite = np.isfinite(speeds) & (speeds > 0)
                if np.any(finite):
                    max_speed = float(speeds[finite].mean())
        except (ValueError, TypeError, FloatingPointError, np.linalg.LinAlgError) as exc:
            self._record_fallback("max_speed_default", exc)
            max_speed = 1.0
        return max_speed

    def _compute_social_force_at_point(self, p: np.ndarray) -> np.ndarray:
        """Compute the repulsive social force from all pedestrians at a point.

        Args:
            p: 2D position array [x, y] where force is evaluated.

        Returns:
            np.ndarray: 2D force vector [fx, fy] representing the total repulsive force
                from all pedestrians using Social Force model parameters.
        """
        total = np.zeros(2, dtype=float)
        ped_pos, ped_vel = self._ped_positions_and_velocities()
        if ped_pos.shape[0] == 0:
            return total

        n, n_prime, lambda_importance, gamma, factor = self._social_params()
        factor = float(factor)
        for i in range(ped_pos.shape[0]):
            other_pos = ped_pos[i]
            other_vel = ped_vel[i]
            pos_diff = (p - other_pos).astype(float)
            # Kernel convention is v_j - v_i (pysocialforce pairs the position
            # difference p_i - p_j with v_j - v_i); the query point is static
            # (v_i = 0), so the difference is the pedestrian velocity itself.
            vel_diff = np.asarray(other_vel, dtype=float)
            try:
                f_x, f_y = pf_forces.social_force_ped_ped(
                    pos_diff,
                    vel_diff,
                    int(n),
                    int(n_prime),
                    float(lambda_importance),
                    float(gamma),
                )
                f_x *= factor
                f_y *= factor
                total[0] += f_x
                total[1] += f_y
            except (ValueError, TypeError, FloatingPointError, np.linalg.LinAlgError) as exc:
                self._record_fallback("social_force_inverse_square", exc)
                d = p - other_pos
                r = np.linalg.norm(d)
                if r > 1e-6:
                    total += (d / (r * r)) * 1.0
        return total

    def _compute_social_forces_at_points(self, points: np.ndarray) -> np.ndarray:
        """Compute pedestrian-social forces for a batch of 2D query points.

        Returns:
            Social-force vectors with shape ``(N, 2)``.
        """
        forces = np.zeros((points.shape[0], 2), dtype=float)
        ped_pos, ped_vel = self._ped_positions_and_velocities()
        if ped_pos.shape[0] == 0:
            return forces

        n, n_prime, lambda_importance, gamma, factor = self._social_params()
        factor = float(factor)
        # Same kernel convention as above: query points are static, so each
        # velocity difference is the pedestrian velocity itself.
        vel_diffs = np.asarray(ped_vel, dtype=float)
        for i, point in enumerate(points):
            try:
                pos_diffs = (point - ped_pos).astype(float)
                force_x, force_y = pf_forces.social_force_single_ped(
                    pos_diffs,
                    vel_diffs,
                    int(n),
                    int(n_prime),
                    float(lambda_importance),
                    float(gamma),
                )
                forces[i, 0] = force_x * factor
                forces[i, 1] = force_y * factor
            except (ValueError, TypeError, FloatingPointError, np.linalg.LinAlgError) as exc:
                self._record_fallback("social_force_batch_pointwise", exc)
                forces[i] = self._compute_social_force_at_point(point)
        return forces

    def _compute_obstacle_force_at_point(self, p: np.ndarray) -> np.ndarray:  # noqa: C901
        """Compute the repulsive obstacle force at a given point.

        Args:
            p: 2D position array [x, y] where force is evaluated.

        Returns:
            np.ndarray: 2D force vector [fx, fy] representing the total repulsive force
                from all static obstacle line segments in the environment.
        """
        total = np.zeros(2, dtype=float)
        law_version = self._resolve_obstacle_force_law()
        raw_obs = self._get_obstacles_raw()
        if raw_obs is None or len(raw_obs) == 0:
            return total

        if law_version in FOUNDATION_WALL_PAIRS:
            return self._compute_obstacle_forces_at_points(p.reshape(1, 2))[0]
        ped_radius = float(self.sim.peds.agent_radius)
        if law_version in BODY_EDGE_EXPONENTIAL_LAW_VERSIONS:
            try:
                raw_obs = np.asarray(raw_obs, dtype=float)
                if law_version == BODY_EDGE_EXPONENTIAL_V3_MULTI_SEGMENT:
                    forces = np.zeros((1, 2))
                    pf_forces.all_obstacle_forces_for_law(
                        forces,
                        np.asarray(p, dtype=float).reshape(1, 2),
                        raw_obs,
                        ped_radius,
                        law_version,
                    )
                    if self._obstacle_force_enabled():
                        self._obstacle_force_applied = True
                    return forces[0] * float(self.sim.config.obstacle_force_config.factor)
                closest = np.asarray(
                    [pf_forces.closest_point_on_segment(tuple(row[:4]), p) for row in raw_obs]
                )
                distances = np.sum((closest - p) ** 2, axis=1)
                finite = np.isfinite(distances)
                if not finite.any():
                    return total
                nearest = int(np.argmin(np.where(finite, distances, np.inf)))
                raw_obs = raw_obs[nearest : nearest + 1]
            except (ValueError, TypeError, FloatingPointError, np.linalg.LinAlgError) as exc:
                self._record_fallback("obstacle_force_dropped", exc)
                return total

        obstacle_config = self.sim.config.obstacle_force_config
        rounding = (
            {"contract_legacy_distance": True} if obstacle_config.contract_legacy_distance else {}
        )
        applied = False
        for row in raw_obs:
            line = tuple(map(float, row[:4]))
            ortho = tuple(map(float, row[4:6]))
            try:
                fx, fy = pf_forces.obstacle_force_for_law(
                    line,
                    ortho,
                    p.astype(float),
                    ped_radius,
                    law_version,
                    **rounding,
                )
                total += np.array([fx, fy], dtype=float) * float(obstacle_config.factor)
                applied = True
            except (ValueError, TypeError, FloatingPointError, np.linalg.LinAlgError) as exc:
                self._record_fallback("obstacle_force_dropped", exc)
        if applied and self._obstacle_force_enabled():
            self._obstacle_force_applied = True
        return total

    def _compute_obstacle_forces_at_points(self, points: np.ndarray) -> np.ndarray:
        """Compute obstacle forces for a batch of 2D query points.

        Returns:
            Obstacle-force vectors with shape ``(N, 2)``.
        """
        forces = np.zeros((points.shape[0], 2), dtype=float)
        law_version = self._resolve_obstacle_force_law()
        raw_obs = self._get_obstacles_raw()
        if raw_obs is None or len(raw_obs) == 0:
            return forces
        if points.size == 0:
            return forces

        if law_version in FOUNDATION_WALL_PAIRS:
            if pf_forces.all_moussaid_wall_forces(
                forces,
                points.astype(float),
                np.asarray(raw_obs, dtype=float),
                FOUNDATION_WALL_PAIRS[law_version][0],
            ):
                self._obstacle_force_applied = True
            return forces
        obstacle_config = self.sim.config.obstacle_force_config
        rounding = (
            {"contract_legacy_distance": True} if obstacle_config.contract_legacy_distance else {}
        )
        try:
            pf_forces.all_obstacle_forces_for_law(
                forces,
                points.astype(float),
                np.asarray(raw_obs, dtype=float),
                float(self.sim.peds.agent_radius),
                law_version,
                **rounding,
            )
            if self._obstacle_force_enabled():
                self._obstacle_force_applied = True
            return forces * float(obstacle_config.factor)
        except (ValueError, TypeError, FloatingPointError, np.linalg.LinAlgError) as exc:
            self._record_fallback("obstacle_force_batch_pointwise", exc)
            return np.asarray(
                [self._compute_obstacle_force_at_point(point) for point in points],
                dtype=float,
            )

    def _compute_robot_force_at_point(self, p: np.ndarray, robot_state: dict) -> np.ndarray:
        # Defensive: try common names for robot interaction functions
        """Compute robot-interaction force at a sample point when supported.

        Args:
            p: 2D point where the robot force should be evaluated.
            robot_state: Backend-specific robot state passed to available force helpers.

        Returns:
            Force vector for the point, or zeros when no compatible helper is available.
        """
        for name in ("robot_force", "robot_interaction_force_on_point", "force_robot"):
            if hasattr(pf_forces, name):
                fn = getattr(pf_forces, name)
                try:
                    return np.asarray(
                        fn(p, robot_state, getattr(self.sim, "scene", None)),
                        dtype=float,
                    )
                except (ValueError, TypeError, FloatingPointError, np.linalg.LinAlgError) as exc:
                    self._record_fallback("robot_force_zero", exc)
                    return np.zeros(2, dtype=float)
        self._record_fallback("robot_force_unavailable")
        return np.zeros(2, dtype=float)

    # --- public API ---
    def get_forces_at(
        self,
        point: Sequence[float],
        include_desired: bool = False,
        desired_goal: Sequence[float] | None = None,
        include_robot: bool = False,
        robot_state: dict | None = None,
    ) -> np.ndarray:
        """Compute the total force vector at an arbitrary 2D `point`.

        This function composes smaller helpers; keep it short to satisfy complexity
        limits from linters.

        Returns:
            np.ndarray: 2D force vector [fx, fy] representing the combined force from
                social interactions, obstacles, and optionally desired goal and robot repulsion.
        """
        self._resolve_obstacle_force_law()
        p = np.asarray(point, dtype=float).reshape(2)
        total = np.zeros(2, dtype=float)

        if include_desired and desired_goal is not None:
            total += self._compute_desired_force(p, desired_goal)

        total += self._compute_social_force_at_point(p)
        total += self._compute_obstacle_force_at_point(p)

        if include_robot and robot_state is not None:
            total += self._compute_robot_force_at_point(p, robot_state)

        return total

    def get_forces_at_points(self, points: Sequence[Sequence[float]], **kwargs) -> np.ndarray:
        """Compute force vectors for a batch of 2D sample points.

        The batched API preserves ``get_forces_at`` semantics while reusing
        fast-pysf kernels for social and obstacle contributions. Empty batches
        return an array with shape ``(0, 2)`` so callers can stack force
        snapshots safely.

        Returns:
            Array of force vectors with shape ``(N, 2)``.
        """
        self._resolve_obstacle_force_law()
        points_arr = np.asarray(points, dtype=float)
        if points_arr.size == 0:
            return np.zeros((0, 2), dtype=float)
        if points_arr.ndim == 1:
            points_arr = points_arr.reshape(1, 2)
        elif points_arr.shape[-1] != 2:
            raise ValueError("points must have shape (N, 2)")
        else:
            points_arr = points_arr.reshape(-1, 2)

        if set(kwargs) - {"include_desired", "desired_goal", "include_robot", "robot_state"}:
            return np.asarray(
                [self.get_forces_at(point, **kwargs) for point in points_arr],
                dtype=float,
            )

        include_desired = bool(kwargs.get("include_desired", False))
        desired_goal = kwargs.get("desired_goal")
        include_robot = bool(kwargs.get("include_robot", False))
        robot_state = kwargs.get("robot_state")

        if include_robot and robot_state is not None:
            return np.asarray(
                [self.get_forces_at(point, **kwargs) for point in points_arr],
                dtype=float,
            )

        forces = np.zeros((points_arr.shape[0], 2), dtype=float)
        if include_desired and desired_goal is not None:
            forces += self._compute_desired_forces_at_points(points_arr, desired_goal)
        forces += self._compute_social_forces_at_points(points_arr)
        forces += self._compute_obstacle_forces_at_points(points_arr)
        return forces

    def get_force_field(self, xs: Sequence[float], ys: Sequence[float], **kwargs) -> np.ndarray:
        """Sample forces on the grid defined by 1D arrays `xs`, `ys`.

        Returns:
            np.ndarray: Force field array shaped (len(ys), len(xs), 2) suitable for
                plotting with `matplotlib.quiver`, where each grid cell contains a 2D force vector.
        """
        xs = np.asarray(xs, dtype=float)
        ys = np.asarray(ys, dtype=float)
        pts = np.stack(np.meshgrid(xs, ys), -1).reshape(-1, 2)
        forces = self.get_forces_at_points(pts, **kwargs)
        return forces.reshape(len(ys), len(xs), 2)

    def build_force_grid_cache(
        self,
        xs: Sequence[float],
        ys: Sequence[float],
        name: str = "default",
        **kwargs,
    ) -> None:
        """Precompute and store a sampled force grid under the given `name`.

        The cached grid can later be interpolated with `interpolate_force`.
        If a cache with the same name exists it will be overwritten.
        """
        xs_arr = np.asarray(xs, dtype=float)
        ys_arr = np.asarray(ys, dtype=float)
        field = self.get_force_field(xs_arr, ys_arr, **kwargs)
        self._force_grid_caches[name] = {"xs": xs_arr, "ys": ys_arr, "field": field}

    def interpolate_force(self, x: float, y: float, name: str = "default") -> np.ndarray:
        """Return bilinearly interpolated force at (x, y) using cached grid `name`.

        Raises ValueError if `name` is not present.

        Returns:
            np.ndarray: 2D force vector [fx, fy] interpolated from the cached grid.
        """
        if name not in self._force_grid_caches:
            raise ValueError(
                f"No cached grid named {name!r}. Call build_force_grid_cache(..., name='{name}') first.",
            )

        cache = self._force_grid_caches[name]
        xs = cache["xs"]
        ys = cache["ys"]
        field = cache["field"]

        # outside grid -> nearest sample
        if not (xs[0] <= x <= xs[-1]) or not (ys[0] <= y <= ys[-1]):
            ix = int(np.clip(np.searchsorted(xs, x) - 1, 0, len(xs) - 1))
            iy = int(np.clip(np.searchsorted(ys, y) - 1, 0, len(ys) - 1))
            return field[iy, ix]

        ix = int(np.clip(np.searchsorted(xs, x) - 1, 0, len(xs) - 2))
        iy = int(np.clip(np.searchsorted(ys, y) - 1, 0, len(ys) - 2))

        x1, x2 = xs[ix], xs[ix + 1]
        y1, y2 = ys[iy], ys[iy + 1]
        Q11 = field[iy, ix]
        Q21 = field[iy, ix + 1]
        Q12 = field[iy + 1, ix]
        Q22 = field[iy + 1, ix + 1]

        if x2 == x1 or y2 == y1:
            return Q11

        tx = (x - x1) / (x2 - x1)
        ty = (y - y1) / (y2 - y1)

        top = Q11 * (1 - tx) + Q21 * tx
        bottom = Q12 * (1 - tx) + Q22 * tx
        return top * (1 - ty) + bottom * ty

    def clear_force_grid_cache(self, name: str | None = None) -> None:
        """Clear a specific cache by `name` or all caches if `name` is None."""
        if name is None:
            self._force_grid_caches.clear()
        else:
            self._force_grid_caches.pop(name, None)


__all__ = ["FastPysfWrapper"]
