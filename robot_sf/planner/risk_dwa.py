"""Risk-aware dynamic-window local planner adapter.

This adapter is non-learning and scores constant unicycle commands over a short
rollout horizon against progress, heading alignment, pedestrian/obstacle
clearance, TTC proxy, and smoothness.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from robot_sf.common.math_utils import clip_scalar
from robot_sf.common.math_utils import wrap_angle_pi as _wrap_angle
from robot_sf.common.robot_defaults import bind_robot_radius, require_robot_radius
from robot_sf.planner.clearance_geometry import (
    CENTER_CLEARANCE_V1,
    least_bad_clearance_rank,
    obstacle_rollout_admissible,
    occupied_cell_clearance,
    pedestrian_clearance,
    surface_search_radius_cells,
    time_to_circle_contact,
    validate_clearance_model,
    validate_surface_clearance_radii,
)
from robot_sf.planner.emergency import LEAST_SHORTFALL, EmergencyBrake, validate_emergency_choice
from robot_sf.planner.goal_target import (
    LEGACY_NEXT_GOAL_V1,
    select_goal_target,
    validate_goal_target_version,
)
from robot_sf.planner.socnav import OccupancyAwarePlannerMixin
from robot_sf.robot.differential_drive import DifferentialDriveSettings, integrate_drive_velocity
from robot_sf.robot.reverse_drive import bound_drive_settings, plant_reverse_speed

_DEFAULT_GOAL_PROGRESS_WEIGHT = 4.0
_DEFAULT_MAX_ANGULAR_SPEED = 1.2
_DEFAULT_MAX_LINEAR_SPEED = 1.2
_DEFAULT_OBSTACLE_CLEARANCE_WEIGHT = 1.2


def _ego_velocity_to_world(velocity: np.ndarray, heading: float) -> np.ndarray:
    """Convert SocNav robot-ego-frame velocities to world-frame vectors.

    Returns:
        np.ndarray: World-frame velocity vectors with the input shape.
    """
    if velocity.size == 0:
        return velocity
    cos_h = float(np.cos(heading))
    sin_h = float(np.sin(heading))
    world = np.empty_like(velocity, dtype=float)
    world[:, 0] = cos_h * velocity[:, 0] - sin_h * velocity[:, 1]
    world[:, 1] = sin_h * velocity[:, 0] + cos_h * velocity[:, 1]
    return world


def _safe_mean(values: np.ndarray) -> float:
    """Return finite mean or ``0.0`` for empty/invalid arrays."""
    if values.size == 0:
        return 0.0
    mean = float(np.mean(values))
    return mean if np.isfinite(mean) else 0.0


@dataclass
class RiskDWAPlannerConfig:
    """Configuration for :class:`RiskDWAPlannerAdapter`."""

    max_linear_speed: float = _DEFAULT_MAX_LINEAR_SPEED
    max_angular_speed: float = _DEFAULT_MAX_ANGULAR_SPEED
    rollout_dt: float = 0.2
    rollout_steps: int = 8
    goal_tolerance: float = 0.25
    goal_target_version: str = LEGACY_NEXT_GOAL_V1

    linear_candidates: tuple[float, ...] = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2)
    angular_candidates: tuple[float, ...] = (-1.2, -0.8, -0.4, 0.0, 0.4, 0.8, 1.2)

    goal_progress_weight: float = _DEFAULT_GOAL_PROGRESS_WEIGHT
    heading_weight: float = 0.8
    ped_clearance_weight: float = 1.6
    obstacle_clearance_weight: float = _DEFAULT_OBSTACLE_CLEARANCE_WEIGHT
    smoothness_weight: float = 0.15
    ttc_weight: float = 0.3

    safe_distance: float = 0.35
    near_distance: float = 0.7
    obstacle_threshold: float = 0.5
    obstacle_search_cells: int = 12

    near_field_distance: float = 2.5
    density_norm_count: float = 8.0
    near_field_speed_cap: float = 0.6

    progress_escape_enabled: bool = True
    progress_escape_distance: float = 1.0
    progress_escape_speed: float = 0.45
    progress_escape_heading_gain: float = 1.4
    clearance_model: str = CENTER_CLEARANCE_V1
    robot_radius_m: float | None = None
    pedestrian_radius_m: float = 0.4
    hard_obstacle_clearance: float = 0.30
    dynamic_window_version: str = "fixed_v1"
    dynamic_window_dt: float = 0.1
    max_linear_accel: float = 1.0
    max_linear_decel: float = 1.0
    max_angular_accel: float = 1.0
    emergency_choice: str = LEAST_SHORTFALL

    def __post_init__(self) -> None:
        """Validate route selection and physical geometry before execution."""
        validate_emergency_choice(self.emergency_choice)
        validate_goal_target_version(self.goal_target_version)
        validate_clearance_model(self.clearance_model)
        validate_surface_clearance_radii(
            self.clearance_model,
            robot_radius=self.robot_radius_m,
            pedestrian_radius=self.pedestrian_radius_m,
        )
        if self.robot_radius_m is not None:
            require_robot_radius(self.robot_radius_m)
        for field_name in ("pedestrian_radius_m", "hard_obstacle_clearance"):
            value = float(getattr(self, field_name))
            if not np.isfinite(value) or value < 0.0:
                raise ValueError(f"{field_name} must be finite and non-negative")
        if self.dynamic_window_version not in {"fixed_v1", "drive_limited_v2"}:
            raise ValueError("dynamic_window_version must be fixed_v1 or drive_limited_v2")
        for field_name in (
            "dynamic_window_dt",
            "max_linear_accel",
            "max_linear_decel",
            "max_angular_accel",
        ):
            value = float(getattr(self, field_name))
            if not np.isfinite(value) or value <= 0.0:
                raise ValueError(f"{field_name} must be finite and positive")


class RiskDWAPlannerAdapter(OccupancyAwarePlannerMixin):
    """Deterministic, non-learning dynamic-window style planner."""

    _emergency: EmergencyBrake | None = None
    # Observational only: the target chosen by the last ``plan`` call (world x, y).
    _last_target_xy: tuple[float, float] | None = None
    # The dynamic window extends below zero when the bound plant accepts reverse.
    reverse_aware = True
    _plant_reverse_speed: float = 0.0
    _drive_settings: DifferentialDriveSettings | None = None

    def __init__(self, config: RiskDWAPlannerConfig | None = None) -> None:
        """Initialize adapter with an optional config override."""
        self.config = config or RiskDWAPlannerConfig()
        self._reset_episode_diagnostics()

    def _reset_episode_diagnostics(self) -> None:
        """Clear counters and the latest recovery decision for a new episode."""
        self._no_admissible_command = False
        self._no_admissible_command_count = 0
        self._emergency = EmergencyBrake() if self.config.emergency_choice == "brake" else None
        self._recovery_command_count = 0
        self._recovery_command = False
        self._recovery_kind: str | None = None
        self._last_target_xy = None

    def reset(self, *, seed: int | None = None) -> None:
        """Reset episode diagnostics for this deterministic planner."""
        del seed
        self._reset_episode_diagnostics()

    def bind_env(self, env: Any) -> None:
        """Bind the episode footprint, static geometry and drive limits."""
        declared = getattr(self, "_declared_robot_radius", self.config.robot_radius_m)
        self._declared_robot_radius = declared
        limits = getattr(
            self,
            "_declared_window_limits",
            (
                self.config.max_linear_accel,
                self.config.max_linear_decel,
                self.config.max_angular_accel,
            ),
        )
        self._declared_window_limits = limits
        max_linear_accel, max_linear_decel, max_angular_accel = limits
        robots = getattr(getattr(env, "simulator", None), "robots", ())
        drive = getattr(robots[0], "config", None) if robots else None
        self._drive_settings = None
        if self.config.dynamic_window_version == "drive_limited_v2" and isinstance(
            drive, DifferentialDriveSettings
        ):
            self._drive_settings = drive
            max_linear_accel = drive.max_linear_accel
            max_linear_decel = drive.max_linear_decel or max_linear_accel
            max_angular_accel = drive.max_angular_accel
        self.config = replace(
            self.config,
            robot_radius_m=bind_robot_radius(env, declared),
            max_linear_accel=max_linear_accel,
            max_linear_decel=max_linear_decel,
            max_angular_accel=max_angular_accel,
        )
        self._bind_static_obstacles(env)
        self._plant_reverse_speed = plant_reverse_speed(bound_drive_settings(env))

    def _reverse_cap(self, speed_cap: float) -> float:
        """Return the reverse speed the window may offer; never above the forward cap.

        Returns:
            float: ``0.0`` for a forward-only plant, otherwise the plant's reverse
            cap limited by the current (density-scaled) forward cap.
        """
        return max(0.0, min(float(self._plant_reverse_speed), float(speed_cap)))

    def _linear_candidates(self, speed_cap: float) -> tuple[float, ...]:
        """Return configured speed samples, mirrored below zero for a reverse plant.

        Returns:
            tuple[float, ...]: Linear speed samples; the window clip keeps them reachable.
        """
        candidates = self.config.linear_candidates
        if self._reverse_cap(speed_cap) <= 0.0:
            return candidates
        return (*candidates, *(-float(v) for v in candidates if float(v) > 0.0))

    def _dynamic_window(
        self, observation: dict[str, Any], current_speed: float, speed_cap: float
    ) -> tuple[float, float, float, float]:
        """Return reachable velocity bounds over one drive control step."""
        reverse_cap = self._reverse_cap(speed_cap)
        linear_floor = -reverse_cap if reverse_cap > 0.0 else 0.0
        if self.config.dynamic_window_version == "fixed_v1":
            return (
                linear_floor,
                speed_cap,
                -self.config.max_angular_speed,
                self.config.max_angular_speed,
            )
        robot_state = self._socnav_fields(observation)[0]
        angular_speed = float(
            self._as_1d_float(robot_state.get("angular_velocity", [0.0]), pad=1)[0]
        )
        dt = float(self.config.dynamic_window_dt)
        accel = self.config.max_linear_accel
        brake = self.config.max_linear_decel
        angular_accel = self.config.max_angular_accel
        # Requests at either extreme saturate both the braking and acceleration phases.
        linear_request = max(accel, brake)
        linear_min, linear_max = (
            integrate_drive_velocity(
                current_speed, request, dt, accel_limit=accel, brake_limit=brake
            )
            for request in (-linear_request, linear_request)
        )
        angular_min, angular_max = (
            integrate_drive_velocity(angular_speed, request, dt, accel_limit=angular_accel)
            for request in (-angular_accel, angular_accel)
        )

        if (drive := self._drive_settings) is not None:
            linear_min = clip_scalar(linear_min, drive.min_linear_speed, drive.max_linear_speed)
            linear_max = clip_scalar(linear_max, drive.min_linear_speed, drive.max_linear_speed)
            angular_min = clip_scalar(
                angular_min, -drive.max_angular_speed, drive.max_angular_speed
            )
            angular_max = clip_scalar(
                angular_max, -drive.max_angular_speed, drive.max_angular_speed
            )

        # Apply the planner's speed caps within the reachable interval. If a
        # cap is out of reach, the window stops at the closest reachable edge.
        return (
            clip_scalar(linear_floor, linear_min, linear_max),
            clip_scalar(min(speed_cap, self.config.max_linear_speed), linear_min, linear_max),
            clip_scalar(-self.config.max_angular_speed, angular_min, angular_max),
            clip_scalar(self.config.max_angular_speed, angular_min, angular_max),
        )

    def _extract_robot_goal_ped(
        self, observation: dict[str, Any]
    ) -> tuple[np.ndarray, float, np.ndarray, np.ndarray, np.ndarray]:
        """Extract robot/goal/pedestrian state from observation.

        Returns:
            tuple[np.ndarray, float, np.ndarray, np.ndarray, np.ndarray]:
                Robot position, heading, goal position, pedestrian positions, pedestrian velocities.
        """
        robot_state, goal_state, ped_state = self._socnav_fields(observation)

        robot_pos = self._as_1d_float(robot_state.get("position", [0.0, 0.0]), pad=2)[:2]
        heading = float(self._as_1d_float(robot_state.get("heading", [0.0]), pad=1)[0])

        goal_next = self._as_1d_float(goal_state.get("next", [0.0, 0.0]), pad=2)[:2]
        goal_current = self._as_1d_float(goal_state.get("current", [0.0, 0.0]), pad=2)[:2]
        goal = select_goal_target(
            robot_pos, goal_current, goal_next, version=self.config.goal_target_version
        )

        ped_positions_raw = ped_state.get("positions")
        ped_velocities_raw = ped_state.get("velocities")
        ped_pos = np.asarray([] if ped_positions_raw is None else ped_positions_raw, dtype=float)
        ped_vel = np.asarray([] if ped_velocities_raw is None else ped_velocities_raw, dtype=float)
        # The shared normalizer fills a missing flat ``pedestrians_count`` with
        # ``[0]`` for compatibility with other consumers.  Risk-DWA must keep
        # the distinction at this boundary: only an explicitly supplied count
        # controls truncation, while absent or empty counts retain the legacy
        # full-buffer behavior.
        if "robot" in observation:
            count_value = ped_state.get("count")
        else:
            count_value = observation.get("pedestrians_count")
        count_raw = (
            self._as_1d_float(count_value, pad=None)
            if count_value is not None
            else np.empty(0, dtype=float)
        )
        ped_count = max(int(count_raw[0]), 0) if count_raw.size else None
        if ped_pos.ndim == 1 and ped_pos.size % 2 == 0:
            ped_pos = ped_pos.reshape(-1, 2)
        if ped_vel.ndim == 1 and ped_vel.size % 2 == 0:
            ped_vel = ped_vel.reshape(-1, 2)
        if ped_pos.ndim != 2 or ped_pos.shape[-1] != 2:
            ped_pos = np.zeros((0, 2), dtype=float)
        elif ped_count is not None:
            ped_pos = ped_pos[: min(ped_count, ped_pos.shape[0])]
        if ped_vel.ndim != 2 or ped_vel.shape[-1] != 2:
            ped_vel = np.zeros_like(ped_pos)
        elif ped_count is not None:
            ped_vel = ped_vel[: min(ped_count, ped_vel.shape[0])]
        if ped_vel.shape[0] != ped_pos.shape[0]:
            ped_vel = np.zeros_like(ped_pos)
        else:
            # SocNav positions are world-frame, while pedestrian velocities are
            # rotated into the robot ego frame by the observation producer.
            # Risk-DWA's forecast and TTC calculations operate in world-frame.
            ped_vel = _ego_velocity_to_world(ped_vel, heading)

        return robot_pos, heading, goal, ped_pos, ped_vel

    def _crowd_density_scale(self, robot_pos: np.ndarray, ped_pos: np.ndarray) -> float:
        """Return speed scaling factor in dense near field."""
        if ped_pos.size == 0:
            return 1.0
        dists = np.linalg.norm(ped_pos - robot_pos[None, :], axis=1)
        near_count = float(np.sum(dists <= float(self.config.near_field_distance)))
        density_ratio = near_count / max(float(self.config.density_norm_count), 1.0)
        cap_ratio = float(self.config.near_field_speed_cap) / max(
            float(self.config.max_linear_speed), 1e-6
        )
        return float(np.clip(1.0 - density_ratio, cap_ratio, 1.0))

    def _min_obstacle_clearance(
        self,
        point: np.ndarray,
        observation: dict[str, Any] | None = None,
        *,
        grid_payload: tuple[np.ndarray, dict[str, Any]] | None = None,
    ) -> float:
        """Approximate obstacle clearance from occupancy grid payload.

        Returns:
            float: Clearance in meters (`inf` when unavailable/no nearby obstacle).
        """
        exact = self._exact_obstacle_clearance(point)
        if exact is not None:
            return exact
        if grid_payload is None:
            if observation is None:
                raise ValueError(
                    "Risk-DWA obstacle clearance requires observation when grid_payload is absent"
                )
            grid_payload = self._extract_grid_payload(observation)
        if grid_payload is None:
            return float("inf")
        grid, meta = grid_payload
        channel = self._preferred_channel(meta)
        if channel < 0 or channel >= grid.shape[0]:
            return float("inf")

        rc = self._world_to_grid(point, meta, grid_shape=(grid.shape[1], grid.shape[2]))
        if rc is None:
            return (
                -require_robot_radius(self.config.robot_radius_m)
                if self.config.clearance_model == "surface_v2"
                else 0.0
            )
        row, col = rc
        channel_grid = np.asarray(grid[channel], dtype=float)
        threshold = float(self.config.obstacle_threshold)
        if channel_grid[row, col] >= threshold and self.config.clearance_model != "surface_v2":
            return 0.0

        resolution = max(float(self._as_1d_float(meta.get("resolution", [0.2]), pad=1)[0]), 1e-6)
        radius = (
            surface_search_radius_cells(
                require_robot_radius(self.config.robot_radius_m),
                max(
                    self.config.hard_obstacle_clearance,
                    self.config.safe_distance,
                    self.config.near_distance,
                ),
                resolution,
            )
            if self.config.clearance_model == "surface_v2"
            else max(int(self.config.obstacle_search_cells), 1)
        )
        r0 = max(0, row - radius)
        r1 = min(channel_grid.shape[0], row + radius + 1)
        c0 = max(0, col - radius)
        c1 = min(channel_grid.shape[1], col + radius + 1)
        window = channel_grid[r0:r1, c0:c1]
        obs_idx = np.argwhere(window >= threshold)
        if obs_idx.size == 0:
            return float("inf")

        dr = obs_idx[:, 0] + r0 - row
        dc = obs_idx[:, 1] + c0 - col
        return occupied_cell_clearance(
            dr,
            dc,
            resolution=resolution,
            model=self.config.clearance_model,
            robot_radius=self.config.robot_radius_m,
            point_offset_xy_m=self._point_offset_in_grid_cell(point, meta, row, col),
        )

    def _ttc_proxy(
        self,
        robot_pos: np.ndarray,
        command: tuple[float, float],
        ped_pos: np.ndarray,
        ped_vel: np.ndarray,
        heading: float,
    ) -> float:
        """Compute minimum positive TTC approximation for a command.

        Returns:
            float: Minimum positive TTC in seconds (`inf` when no collision trajectory).
        """
        if ped_pos.size == 0:
            return float("inf")
        v = float(command[0])
        robot_vel = np.array([v * np.cos(heading), v * np.sin(heading)], dtype=float)
        rel_pos = ped_pos - robot_pos[None, :]
        rel_vel = ped_vel - robot_vel[None, :]
        rel_speed_sq = np.sum(rel_vel * rel_vel, axis=1)
        valid = rel_speed_sq > 1e-6
        if not np.any(valid):
            return float("inf")
        if self.config.clearance_model == "surface_v2":
            contact_times = [
                time_to_circle_contact(
                    rel_pos,
                    rel_vel,
                    combined_radius=(
                        require_robot_radius(self.config.robot_radius_m)
                        + float(self.config.pedestrian_radius_m)
                    ),
                )
                for rel_pos, rel_vel in zip(rel_pos[valid], rel_vel[valid], strict=True)
            ]
            return float(min(contact_times, default=float("inf")))
        ttc = -np.sum(rel_pos[valid] * rel_vel[valid], axis=1) / rel_speed_sq[valid]
        ttc = ttc[ttc > 0.0]
        if ttc.size == 0:
            return float("inf")
        return float(np.min(ttc))

    def _rollout_score(  # noqa: PLR0913
        self,
        *,
        robot_pos: np.ndarray,
        heading: float,
        goal: np.ndarray,
        command: tuple[float, float],
        ped_pos: np.ndarray,
        ped_vel: np.ndarray,
        observation: dict[str, Any] | None = None,
        current_speed: float,
        grid_payload: tuple[np.ndarray, dict[str, Any]] | None = None,
    ) -> float:
        """Evaluate one constant command across rollout horizon.

        Returns:
            float: Scalar score where higher is better.
        """
        steps = max(int(self.config.rollout_steps), 1)
        x = np.array(robot_pos, dtype=float)
        theta = float(heading)
        start_dist = float(np.linalg.norm(goal - x))

        trajectory, theta = self._rollout_trajectory(
            robot_pos=x, heading=theta, command=command, steps=steps
        )
        min_ped_clear, min_obs_clear = self._rollout_min_clearance(
            positions=trajectory,
            steps=steps,
            ped_pos=ped_pos,
            ped_vel=ped_vel,
            observation=observation,
            grid_payload=grid_payload,
        )
        current_clearance = self._min_obstacle_clearance(
            robot_pos, observation=observation, grid_payload=grid_payload
        )
        min_obs_clear = self._swept_obstacle_min_clearance(trajectory, robot_pos, min_obs_clear)
        if self.config.clearance_model == "surface_v2" and (
            min_ped_clear < float(self.config.safe_distance)
            or not obstacle_rollout_admissible(
                current_clearance if self._static_recovery_available() else float("inf"),
                min_obs_clear,
                float(self.config.hard_obstacle_clearance),
            )
        ):
            return float("-inf")
        x = trajectory[-1]

        end_dist = float(np.linalg.norm(goal - x))
        progress = start_dist - end_dist
        goal_heading = float(np.arctan2(goal[1] - x[1], goal[0] - x[0]))
        heading_score = float(np.cos(_wrap_angle(goal_heading - theta)))
        smooth_penalty = abs(float(command[0]) - float(current_speed)) + 0.2 * abs(
            float(command[1])
        )

        ped_risk = max(0.0, float(self.config.near_distance) - min_ped_clear)
        obs_risk = max(0.0, float(self.config.near_distance) - min_obs_clear)
        ttc = self._ttc_proxy(robot_pos, command, ped_pos, ped_vel, heading)
        ttc_term = 0.0 if not np.isfinite(ttc) else 1.0 / max(ttc, 1e-3)

        return (
            float(self.config.goal_progress_weight) * progress
            + float(self.config.heading_weight) * heading_score
            + float(self.config.ped_clearance_weight) * min(min_ped_clear, 2.0)
            + float(self.config.obstacle_clearance_weight) * min(min_obs_clear, 2.0)
            - 2.0 * ped_risk
            - 1.5 * obs_risk
            - float(self.config.ttc_weight) * ttc_term
            - float(self.config.smoothness_weight) * smooth_penalty
        )

    def _rollout_trajectory(
        self, *, robot_pos: np.ndarray, heading: float, command: tuple[float, float], steps: int
    ) -> tuple[np.ndarray, float]:
        """Unicycle trajectory positions for the constant-command rollout.

        The pose sequence is integrated with the *same* sequential left-to-right
        accumulation as the legacy scalar loop (``pos += v*dt*(cos,sin)(o)`` with
        ``o`` wrapped at every step). Only the per-step pedestrian/obstacle
        clearance reduction is vectorized, so the scalar recurrence remains the
        parity reference for issue #5412.

        Returns:
            Tuple of the ``(steps, 2)`` world positions and terminal orientation.
        """
        steps = max(steps, 1)
        dt = float(self.config.rollout_dt)
        v = float(command[0])
        w = float(command[1])
        position = np.array(robot_pos, dtype=float)
        orientation = float(heading)
        positions = np.empty((steps, 2), dtype=float)
        for step_idx in range(steps):
            position = position + np.array(
                [v * np.cos(orientation) * dt, v * np.sin(orientation) * dt]
            )
            orientation = _wrap_angle(orientation + w * dt)
            positions[step_idx] = position
        return positions, orientation

    def _rollout_min_clearance(
        self,
        *,
        positions: np.ndarray,
        steps: int,
        ped_pos: np.ndarray,
        ped_vel: np.ndarray,
        observation: dict[str, Any] | None = None,
        grid_payload: tuple[np.ndarray, dict[str, Any]] | None = None,
    ) -> tuple[float, float]:
        """Vectorized minimum clearance over the constant-command rollout horizon.

        The precomputed scalar trajectory is reused, and per-step pedestrian
        clearance is broadcast as a ``(steps, peds)`` tensor with a single ``min``
        reduction. The scalar rollout remains the numeric-parity reference for
        issue #5412.

        Returns:
            ``(min_ped_clearance, min_obs_clearance)`` in meters over the horizon,
            each ``inf`` when no corresponding clearance is ever computed.
        """
        steps = max(steps, 1)
        dt = float(self.config.rollout_dt)

        min_ped_clear = float("inf")
        if ped_pos.size > 0:
            k = np.arange(1, steps + 1, dtype=float)
            forecast = ped_pos[None, :, :] + ped_vel[None, :, :] * (k[:, None, None] * dt)
            ped_dist = np.linalg.norm(forecast - positions[:, None, :], axis=-1)
            ped_dist = pedestrian_clearance(
                ped_dist,
                model=self.config.clearance_model,
                robot_radius=self.config.robot_radius_m,
                pedestrian_radius=self.config.pedestrian_radius_m,
            )
            assert isinstance(ped_dist, np.ndarray)
            min_ped_clear = float(np.min(ped_dist))

        exact = self._exact_rollout_clearances(positions[:steps])
        if exact is not None:
            return min_ped_clear, min(float("inf"), *exact.tolist())

        min_obs_clear = float("inf")
        for step_idx in range(steps):
            min_obs_clear = min(
                min_obs_clear,
                self._min_obstacle_clearance(
                    positions[step_idx],
                    observation=observation,
                    grid_payload=grid_payload,
                ),
            )
        return min_ped_clear, min_obs_clear

    def _exact_rollout_clearances(
        self, positions: np.ndarray, *, start: np.ndarray | None = None
    ) -> np.ndarray | None:
        """Evaluate the rollout's exact obstacle distances.

        Returns:
            Point clearances, or swept clearances if a start is supplied.
            Returns None when exact surface geometry is unavailable.
        """
        geometry = getattr(self, "_static_clearance", None)
        if geometry is None or self.config.clearance_model != "surface_v2":
            return None
        radius = self.config.robot_radius_m
        if radius is None:
            radius = self.config.socnav.predictive_robot_radius
        previous = None if start is None else np.vstack((start, positions[:-1]))
        return geometry.clearance_batch(positions, previous, float(radius), include_endpoint=False)

    def _swept_obstacle_min_clearance(
        self, positions: np.ndarray, start: np.ndarray, minimum: float
    ) -> float:
        """Fold the swept segment distances into the endpoint minimum.

        Returns:
            The minimum clearance, keeping the endpoint minimum when exact
            surface geometry is unavailable.
        """
        swept = self._exact_rollout_clearances(positions, start=start)
        if swept is None:
            return minimum
        # Python min keeps the earlier value on ties and ignores later NaNs.
        return min(minimum, *swept.tolist())

    def _infeasible_command_rank(
        self, command, *, robot_pos, heading, goal, ped_pos, ped_vel, observation, grid_payload
    ) -> tuple[float, float]:
        """Evaluate rejected commands with the same rollout and swept geometry.

        Returns:
            tuple: Worst clearance margin and goal progress, in metres.
        """
        steps = max(int(self.config.rollout_steps), 1)
        trajectory, _ = self._rollout_trajectory(
            robot_pos=robot_pos, heading=heading, command=command, steps=steps
        )
        ped_clear, obs_clear = self._rollout_min_clearance(
            positions=trajectory,
            steps=steps,
            ped_pos=ped_pos,
            ped_vel=ped_vel,
            observation=observation,
            grid_payload=grid_payload,
        )
        obs_clear = self._swept_obstacle_min_clearance(trajectory, robot_pos, obs_clear)
        return least_bad_clearance_rank(
            ped_clear,
            obs_clear,
            ped_threshold=float(self.config.safe_distance),
            obstacle_threshold=float(self.config.hard_obstacle_clearance),
            progress=float(
                np.linalg.norm(goal - robot_pos) - np.linalg.norm(goal - trajectory[-1])
            ),
        )

    def _emergency_command(self, ordinary: tuple[float, float]) -> tuple[float, float]:
        """Return the ordinary winner or a zero request. The plant limits deceleration."""
        if self._emergency is None:
            return ordinary
        self._recovery_kind = "brake"
        return self._emergency.apply(ordinary)

    def _begin_decision(self) -> None:
        """Count even a goal stop and clear the previous command's recovery flags."""
        if self._emergency is not None:
            self._emergency.step += 1
        self._no_admissible_command = False
        self._recovery_kind = None
        self._recovery_command = False

    def plan(self, observation: dict[str, Any]) -> tuple[float, float]:
        """Return best unicycle command `(v, omega)` for the current observation."""
        self._begin_decision()
        robot_pos, heading, goal, ped_pos, ped_vel = self._extract_robot_goal_ped(observation)
        self._last_target_xy = (float(goal[0]), float(goal[1]))
        grid_payload = self._cache_grid_payload(observation)
        to_goal = float(np.linalg.norm(goal - robot_pos))
        current_speed = float(
            self._as_1d_float(self._socnav_fields(observation)[0].get("speed", [0.0]), pad=1)[0]
        )
        density_scale = self._crowd_density_scale(robot_pos, ped_pos)

        speed_cap = min(
            float(self.config.max_linear_speed),
            float(self.config.max_linear_speed) * density_scale,
        )
        linear_min, linear_max, angular_min, angular_max = self._dynamic_window(
            observation, current_speed, speed_cap
        )
        braking_cmd = (
            float(np.clip(0.0, linear_min, linear_max)),
            float(np.clip(0.0, angular_min, angular_max)),
        )
        if to_goal <= float(self.config.goal_tolerance):
            return braking_cmd
        best_score = float("-inf")
        best_cmd = braking_cmd

        linear_candidates = self._linear_candidates(speed_cap)
        angular_candidates = self.config.angular_candidates
        if self.config.dynamic_window_version == "drive_limited_v2":
            linear_candidates = (*linear_candidates, linear_min, linear_max)
            angular_candidates = (*angular_candidates, angular_min, angular_max)
        recovery_candidates = [(braking_cmd, "brake")]
        for v_raw in linear_candidates:
            v = float(np.clip(v_raw, linear_min, linear_max))
            for w_raw in angular_candidates:
                w = float(np.clip(w_raw, angular_min, angular_max))
                recovery_candidates.append(((v, w), "least_bad_clearance"))
                score = self._rollout_score(
                    robot_pos=robot_pos,
                    heading=heading,
                    goal=goal,
                    command=(v, w),
                    ped_pos=ped_pos,
                    ped_vel=ped_vel,
                    observation=observation,
                    current_speed=current_speed,
                    grid_payload=grid_payload,
                )
                if score > best_score:
                    best_score = score
                    best_cmd = (v, w)

        if bool(self.config.progress_escape_enabled):
            if to_goal > float(self.config.progress_escape_distance) and (
                best_cmd[0] < float(self.config.progress_escape_speed) * 0.6
                or best_score == float("-inf")
            ):
                goal_heading = float(np.arctan2(goal[1] - robot_pos[1], goal[0] - robot_pos[0]))
                heading_err = _wrap_angle(goal_heading - heading)
                escape_v = float(np.clip(self.config.progress_escape_speed, linear_min, linear_max))
                escape_w = float(
                    np.clip(
                        heading_err * float(self.config.progress_escape_heading_gain),
                        angular_min,
                        angular_max,
                    )
                )
                recovery_candidates.append(((escape_v, escape_w), "progress_escape"))
                escape_score = self._rollout_score(
                    robot_pos=robot_pos,
                    heading=heading,
                    goal=goal,
                    command=(escape_v, escape_w),
                    ped_pos=ped_pos,
                    ped_vel=ped_vel,
                    observation=observation,
                    current_speed=current_speed,
                    grid_payload=grid_payload,
                )
                if escape_score > best_score:
                    best_score = escape_score
                    best_cmd = (escape_v, escape_w)
        # Keep finite-score arbitration unchanged. Rank only the infeasible state.
        if best_score == float("-inf"):
            self._no_admissible_command = True
            self._no_admissible_command_count += 1
            best_cmd, self._recovery_kind = max(
                recovery_candidates,
                key=lambda item: self._infeasible_command_rank(
                    item[0],
                    robot_pos=robot_pos,
                    heading=heading,
                    goal=goal,
                    ped_pos=ped_pos,
                    ped_vel=ped_vel,
                    observation=observation,
                    grid_payload=grid_payload,
                ),
            )
            best_cmd = self._emergency_command(best_cmd)
        current_clearance = self._min_obstacle_clearance(
            robot_pos, observation=observation, grid_payload=grid_payload
        )
        self._recovery_command = bool(
            self.config.clearance_model == "surface_v2"
            and 0.0 < current_clearance < float(self.config.hard_obstacle_clearance)
            and np.isfinite(best_score)
        )
        self._recovery_command_count += int(self._recovery_command)
        return best_cmd

    def diagnostics(self) -> dict[str, Any]:
        """Return execution diagnostics."""
        decision = {
            "recovery_kind": getattr(self, "_recovery_kind", None),
            "recovery_command": self._recovery_command,
            "recovery_command_count": self._recovery_command_count,
            "no_admissible_command": getattr(self, "_no_admissible_command", False),
            "no_admissible_command_count": getattr(self, "_no_admissible_command_count", 0),
        }
        runtime = {
            "planner_type": "RiskDWAPlannerAdapter",
            **decision,
            "last_decision": decision,
            "planner_target_xy": list(self._last_target_xy) if self._last_target_xy else None,
        }
        if self.config.dynamic_window_version == "drive_limited_v2":
            runtime["dynamic_window_limits"] = {
                "max_linear_decel": self.config.max_linear_decel,
                "max_angular_accel": self.config.max_angular_accel,
            }
        if self._emergency is not None:
            runtime["emergency"] = self._emergency.snapshot()
        return runtime

    @property
    def last_target_xy(self) -> tuple[float, float] | None:
        """Return the navigation target selected by the last ``plan`` call."""
        return self._last_target_xy


def build_risk_dwa_config(cfg: dict[str, Any] | None) -> RiskDWAPlannerConfig:
    """Build :class:`RiskDWAPlannerConfig` from mapping payload.

    Returns:
        RiskDWAPlannerConfig: Parsed planner config.
    """
    if not isinstance(cfg, dict):
        return RiskDWAPlannerConfig()

    linear = cfg.get("linear_candidates", RiskDWAPlannerConfig.linear_candidates)
    angular = cfg.get("angular_candidates", RiskDWAPlannerConfig.angular_candidates)
    linear_candidates = (
        tuple(float(v) for v in linear)
        if isinstance(linear, (list, tuple))
        else RiskDWAPlannerConfig.linear_candidates
    )
    angular_candidates = (
        tuple(float(v) for v in angular)
        if isinstance(angular, (list, tuple))
        else RiskDWAPlannerConfig.angular_candidates
    )

    return RiskDWAPlannerConfig(
        max_linear_speed=float(cfg.get("max_linear_speed", _DEFAULT_MAX_LINEAR_SPEED)),
        max_angular_speed=float(cfg.get("max_angular_speed", _DEFAULT_MAX_ANGULAR_SPEED)),
        rollout_dt=float(cfg.get("rollout_dt", 0.2)),
        rollout_steps=int(cfg.get("rollout_steps", 8)),
        goal_tolerance=float(cfg.get("goal_tolerance", 0.25)),
        emergency_choice=str(cfg.get("emergency_choice", LEAST_SHORTFALL)),
        goal_target_version=str(cfg.get("goal_target_version", LEGACY_NEXT_GOAL_V1)),
        linear_candidates=linear_candidates,
        angular_candidates=angular_candidates,
        goal_progress_weight=float(cfg.get("goal_progress_weight", _DEFAULT_GOAL_PROGRESS_WEIGHT)),
        heading_weight=float(cfg.get("heading_weight", 0.8)),
        ped_clearance_weight=float(cfg.get("ped_clearance_weight", 1.6)),
        obstacle_clearance_weight=float(
            cfg.get("obstacle_clearance_weight", _DEFAULT_OBSTACLE_CLEARANCE_WEIGHT)
        ),
        smoothness_weight=float(cfg.get("smoothness_weight", 0.15)),
        ttc_weight=float(cfg.get("ttc_weight", 0.3)),
        safe_distance=float(cfg.get("safe_distance", 0.35)),
        near_distance=float(cfg.get("near_distance", 0.7)),
        obstacle_threshold=float(cfg.get("obstacle_threshold", 0.5)),
        obstacle_search_cells=int(cfg.get("obstacle_search_cells", 12)),
        near_field_distance=float(cfg.get("near_field_distance", 2.5)),
        density_norm_count=float(cfg.get("density_norm_count", 8.0)),
        near_field_speed_cap=float(cfg.get("near_field_speed_cap", 0.6)),
        progress_escape_enabled=bool(cfg.get("progress_escape_enabled", True)),
        progress_escape_distance=float(cfg.get("progress_escape_distance", 1.0)),
        progress_escape_speed=float(cfg.get("progress_escape_speed", 0.45)),
        progress_escape_heading_gain=float(cfg.get("progress_escape_heading_gain", 1.4)),
        clearance_model=str(cfg.get("clearance_model", CENTER_CLEARANCE_V1)),
        robot_radius_m=cfg.get("robot_radius_m"),
        pedestrian_radius_m=float(cfg.get("pedestrian_radius_m", 0.4)),
        hard_obstacle_clearance=float(cfg.get("hard_obstacle_clearance", 0.30)),
        dynamic_window_version=str(cfg.get("dynamic_window_version", "fixed_v1")),
        dynamic_window_dt=float(cfg.get("dynamic_window_dt", 0.1)),
        max_linear_accel=float(cfg.get("max_linear_accel", 1.0)),
        max_linear_decel=float(cfg.get("max_linear_decel", 1.0)),
        max_angular_accel=float(cfg.get("max_angular_accel", 1.0)),
    )


__all__ = [
    "RiskDWAPlannerAdapter",
    "RiskDWAPlannerConfig",
    "build_risk_dwa_config",
]
