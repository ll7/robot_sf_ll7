"""Predictive cross-entropy method (CEM) local planner.

Each round fits a Gaussian to the lowest-cost action sequences. The best
sampled first action then competes with the prediction planner's anchor
and a stop command, subject to the existing recovery rules.
"""

from __future__ import annotations

from copy import copy
from dataclasses import dataclass, fields, replace
from typing import Any

import numpy as np

from robot_sf.common.math_utils import wrap_angle_pi_array
from robot_sf.common.robot_defaults import bind_robot_radius, require_robot_radius
from robot_sf.planner.clearance_geometry import (
    CENTER_CLEARANCE_V1,
    least_bad_clearance_rank,
    obstacle_rollout_admissible,
    occupied_cell_clearance,
    pedestrian_clearance,
    smallest_surface_gap,
    surface_search_radius_cells,
    validate_clearance_model,
    validate_surface_clearance_radii,
)
from robot_sf.planner.drive_rollout import batch_native_drive_rollout, native_drive_rollout
from robot_sf.planner.emergency import LEAST_SHORTFALL, EmergencyBrake, validate_emergency_choice
from robot_sf.planner.goal_target import (
    LEGACY_NEXT_GOAL_V1,
    select_goal_target,
    validate_goal_target_version,
)
from robot_sf.planner.risk_dwa import _wrap_angle
from robot_sf.planner.socnav import (
    OccupancyAwarePlannerMixin,
    PredictionPlannerAdapter,
    SocNavPlannerConfig,
)
from robot_sf.planner.socnav_base import _SOCNAV_CONFIG_INIT_KEYS
from robot_sf.robot.differential_drive import DifferentialDriveSettings
from robot_sf.robot.reverse_drive import plant_reverse_speed

_DEFAULT_ITERATIONS = 4
_DEFAULT_GOAL_PROGRESS_WEIGHT = 6.0
_DEFAULT_CLEARANCE_WEIGHT = 3.0
_DEFAULT_PROGRESS_ESCAPE_DISTANCE_M = 1.2


def _wrap_angle_batch(angle: np.ndarray) -> np.ndarray:
    """Batched angle wrapping to ``[-pi, pi)`` (numpy equivalent of ``_wrap_angle``).

    Returns:
        np.ndarray: Wrapped angles in ``[-pi, pi)``.
    """
    return wrap_angle_pi_array(angle)


@dataclass
class PredictiveCEMConfig:
    """Configuration for :class:`PredictiveCEMAdapter`."""

    socnav: SocNavPlannerConfig
    random_seed: int = 42
    horizon_steps: int = 8
    rollout_dt: float = 0.2
    sample_count: int = 128
    iterations: int = _DEFAULT_ITERATIONS
    elite_fraction: float = 0.2
    init_linear_std: float = 0.35
    init_angular_std: float = 0.65
    min_linear_std: float = 0.05
    min_angular_std: float = 0.08
    goal_tolerance: float = 0.25
    goal_target_version: str = LEGACY_NEXT_GOAL_V1
    max_linear_speed: float = 1.4
    max_angular_speed: float = 1.3
    near_distance: float = 0.7
    obstacle_threshold: float = 0.5
    obstacle_search_cells: int = 12
    hard_ped_clearance: float = 0.62
    hard_obstacle_clearance: float = 0.30
    first_step_ped_clearance: float = 0.75
    first_step_obstacle_clearance: float = 0.35
    invalid_sequence_cost: float = 1e6
    goal_progress_weight: float = _DEFAULT_GOAL_PROGRESS_WEIGHT
    heading_weight: float = 0.8
    clearance_weight: float = _DEFAULT_CLEARANCE_WEIGHT
    obstacle_weight: float = 1.6
    smoothness_weight: float = 0.2
    ttc_weight: float = 0.45
    occupancy_weight: float = 0.35
    anchor_bias_weight: float = 0.08
    progress_escape_enabled: bool = True
    progress_escape_distance: float = _DEFAULT_PROGRESS_ESCAPE_DISTANCE_M
    progress_escape_speed: float = 0.55
    progress_escape_heading_gain: float = 1.5
    clearance_model: str = CENTER_CLEARANCE_V1
    # How the best plan is compared with the proposal and with standing. False
    # judges its first command as if held over the whole look-ahead. True judges
    # the plan itself, so the published step follows: run its first command.
    execute_best_plan: bool = False
    late_route_turn: str = "off"
    emergency_choice: str = LEAST_SHORTFALL

    def __post_init__(self) -> None:
        """Validate route selection and physical geometry before execution."""
        if self.late_route_turn not in ("off", "offer", "no_penalty", "both", "priority"):
            raise ValueError("Unknown late_route_turn option")
        validate_emergency_choice(self.emergency_choice)
        validate_goal_target_version(self.goal_target_version)
        validate_clearance_model(self.clearance_model)
        radii = {
            "robot_radius": self.socnav.predictive_robot_radius,
            "pedestrian_radius": self.socnav.predictive_pedestrian_radius,
        }
        validate_surface_clearance_radii(self.clearance_model, **radii)
        validate_surface_clearance_radii(self.socnav.predictive_clearance_model, **radii)


class _CEMPredictor(PredictionPlannerAdapter):
    """Use one occupancy lookup for each CEM candidate path."""

    _path_penalty = OccupancyAwarePlannerMixin._batched_path_penalty


class PredictiveCEMAdapter(OccupancyAwarePlannerMixin):
    """Short-horizon sequence optimizer over learned pedestrian forecasts."""

    _emergency: EmergencyBrake | None = None
    # Observational only: the target chosen by the last ``plan`` call (world x, y).
    _last_target_xy: tuple[float, float] | None = None
    # Observational only: the command chosen by the last ``plan`` call with its forecast, and how
    # many sampled moves its search tried and lost to the limits.
    _chosen_move: tuple[tuple[float, float], np.ndarray, np.ndarray, int, dict] | None = None
    _moves_tried = 0
    _moves_rejected_pedestrian = 0
    _moves_rejected_wall_only = 0
    # Samples extend below zero when the bound plant accepts reverse.
    reverse_aware = True

    def __init__(self, config: PredictiveCEMConfig, *, allow_fallback: bool = False) -> None:
        """Initialize predictive optimizer and deterministic RNG state."""
        self.config = config
        self._drive_settings = DifferentialDriveSettings()
        self._rng = np.random.default_rng(int(config.random_seed))
        self._no_admissible_command = False
        self._no_admissible_command_count = 0
        self._recovery_command = False
        self._recovery_command_count = 0
        self._reset_turn(None)
        self._predictor = _CEMPredictor(
            config=config.socnav,
            allow_fallback=allow_fallback,
        )

    def bind_env(self, env: Any) -> None:
        """Bind the episode's original static grid geometry."""
        declared = getattr(
            self, "_declared_robot_radius", self.config.socnav.predictive_robot_radius
        )
        self._declared_robot_radius = declared
        socnav = copy(self.config.socnav)
        socnav.predictive_robot_radius = bind_robot_radius(env, declared)
        self.config = replace(self.config, socnav=socnav)
        rules = getattr(getattr(env, "simulator", None), "routes_again", None)
        self._reset_turn(rules[0] if rules else None)
        if self.config.late_route_turn != "off" and (
            self._route_rule is None or not self._route_rule.after_standing
        ):
            raise ValueError("late_route_turn requires a route change after standing")
        self._bind_input_version(env)
        self._predictor.config = socnav
        if isinstance(self._predictor, PredictionPlannerAdapter):
            if self._frozen_inputs:
                # A reused adapter must not carry a later map or drive into replay.
                self._predictor.reset_prediction_history()
                self._predictor._prediction_drive_settings = None
                self._predictor.bind_obstacle_lines([])
            else:
                self._predictor.bind_env(env)
        self._bind_static_obstacles(env)
        self._drive_settings = DifferentialDriveSettings()
        robots = getattr(getattr(env, "simulator", None), "robots", None)
        if robots:
            settings = getattr(robots[0], "config", None)
            # Unsupported drives must retain the full margin. Standalone callers
            # without a drive use the production differential-drive defaults.
            self._drive_settings = (
                settings if isinstance(settings, DifferentialDriveSettings) else None
            )

    def _static_recovery_available(self) -> bool:
        """Require both exact static geometry and a supported drive model.

        Returns:
            bool: Whether recovery can be evaluated with native drive motion.
        """
        return super()._static_recovery_available() and self._drive_settings is not None

    def _in_static_recovery(self, current_obs: float) -> bool:
        """Identify the below-margin exception, never enabled for unbound grids.

        Returns:
            bool: Whether the initial clearance is in the recovery interval.
        """
        return self._static_recovery_available() and (
            0.0 < current_obs < float(self.config.hard_obstacle_clearance)
        )

    def _recovery_drive_rollout(
        self,
        sequence: np.ndarray,
        observation: dict[str, object],
        robot_pos: np.ndarray,
        heading: float,
    ) -> tuple[np.ndarray, np.ndarray, float]:
        """Integrate physical candidates from observed velocity through the native drive.

        The velocity command is converted to acceleration just as in the map
        runner. Native motion clips acceleration/deceleration and uses wheel
        odometry. Check a terminal braking coast too: the prediction horizon
        must not turn a still-moving body into an instantaneous stop.

        Returns:
            tuple: Local positions, headings, and swept terminal-coast clearance.
        """
        robot_state, _, _ = self._predictor._socnav_fields(observation)
        _, _, speed, _ = self._extract_state(observation)
        angular = float(self._as_1d_float(robot_state.get("angular_velocity", [0.0]), pad=1)[0])
        dt = float(self.config.rollout_dt)
        positions, headings, _ = native_drive_rollout(
            sequence, self._drive_settings, speed, angular, dt
        )
        horizon = len(sequence)
        cos_h, sin_h = np.cos(heading), np.sin(heading)
        rotation = np.array([[cos_h, -sin_h], [sin_h, cos_h]])
        previous = robot_pos + rotation @ positions[horizon - 1]
        coast_clearance = float("inf")
        for local_point in positions[horizon:]:
            point = robot_pos + rotation @ local_point
            coast_clearance = min(
                coast_clearance, self._exact_obstacle_clearance(point, previous=previous)
            )
            previous = point
        return positions[:horizon], headings[:horizon], coast_clearance

    def _native_rollout_available(self) -> bool:
        """Use native motion for all bound physical-clearance candidates.

        Returns:
            bool: Whether exact geometry and supported drive settings are available.
        """
        return self.config.clearance_model == "surface_v2" and self._static_recovery_available()

    def _extract_state(
        self, observation: dict[str, object]
    ) -> tuple[np.ndarray, float, float, np.ndarray]:
        """Extract robot pose/speed and active goal from structured observation.

        Returns:
            tuple[np.ndarray, float, float, np.ndarray]: Robot position, heading,
            linear speed, and resolved goal position.
        """
        robot_state, goal_state, _ped_state = self._predictor._socnav_fields(observation)
        robot_pos = np.asarray(robot_state.get("position", [0.0, 0.0]), dtype=float)[:2]
        heading = float(self._predictor._as_1d_float(robot_state.get("heading", [0.0]), pad=1)[0])
        speed = float(self._predictor._as_1d_float(robot_state.get("speed", [0.0]), pad=1)[0])
        goal_next = self._predictor._as_1d_float(goal_state.get("next", [0.0, 0.0]), pad=2)[:2]
        goal_current = self._predictor._as_1d_float(goal_state.get("current", [0.0, 0.0]), pad=2)[
            :2
        ]
        goal = select_goal_target(
            robot_pos, goal_current, goal_next, version=self.config.goal_target_version
        )
        return robot_pos, heading, speed, goal

    def _predict_future(self, observation: dict[str, object]) -> tuple[np.ndarray, np.ndarray, int]:
        """Predict pedestrian futures and resolve an effective evaluation horizon.

        Returns:
            tuple[np.ndarray, np.ndarray, int]: Predicted pedestrian futures,
            validity mask, and rollout step count.
        """
        state, mask, _robot_pos, _robot_heading = self._predictor._build_model_input(observation)
        fitted_dt = getattr(self._predictor, "fitted_interaction_dt", None)
        if fitted_dt is not None and fitted_dt != self.config.rollout_dt:
            raise ValueError("CEM rollout_dt must match the fitted interaction forecast")
        future = self._predictor._predict_trajectories(state, mask)
        steps = int(self.config.horizon_steps)
        supported_steps = int(future.shape[1])
        if steps < 1 or steps > supported_steps:
            raise ValueError(
                f"predictive_cem horizon_steps={steps} exceeds or is outside the model's "
                f"supported horizon of {supported_steps} steps; use 1..{supported_steps}. "
                "Longer forecasts require a validated predictor, not silent capping or extrapolation."
            )
        return future, mask, steps

    def _speed_cap(self, future: np.ndarray, mask: np.ndarray) -> float:
        """Apply the predictor's near-field risk cap to CEM candidate speeds.

        Returns:
            float: Maximum allowed linear speed for this decision step.
        """
        ratio = self._predictor._risk_speed_cap_ratio(future_peds=future, mask=mask)
        return float(np.clip(ratio, 0.1, 1.0)) * float(self.config.max_linear_speed)

    def _min_obstacle_clearance(
        self,
        point: np.ndarray,
        observation: dict[str, object] | None = None,
        *,
        grid_payload: tuple[np.ndarray, dict[str, object]] | None = None,
    ) -> float:
        """Estimate obstacle clearance at a world-space point from occupancy grids.

        Returns:
            float: Minimum obstacle distance in meters, ``0.0`` when occupied.
        """
        exact = self._exact_obstacle_clearance(point)
        if exact is not None:
            return exact
        if grid_payload is None:
            if observation is None:
                raise ValueError(
                    "Predictive CEM obstacle clearance requires observation "
                    "when grid_payload is absent"
                )
            grid_payload = self._extract_grid_payload(observation)
        if grid_payload is None:
            return float("inf")
        grid, meta = grid_payload
        channel = self._grid_channel_index(meta, "obstacles")
        if channel < 0:
            channel = self._preferred_channel(meta)
        if channel < 0 or channel >= grid.shape[0]:
            return float("inf")

        rc = self._world_to_grid(point, meta, grid_shape=(grid.shape[1], grid.shape[2]))
        if rc is None:
            return (
                -require_robot_radius(self.config.socnav.predictive_robot_radius)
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
                require_robot_radius(self.config.socnav.predictive_robot_radius),
                max(
                    self.config.hard_obstacle_clearance,
                    self.config.first_step_obstacle_clearance,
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
            robot_radius=self.config.socnav.predictive_robot_radius,
            point_offset_xy_m=self._point_offset_in_grid_cell(point, meta, row, col),
        )

    def _pedestrian_clearance(self, center_distance: float | np.ndarray) -> float | np.ndarray:
        """Convert pedestrian centre distance through the configured geometry model.

        Returns:
            float | np.ndarray: Centre or surface clearance in metres.
        """
        return pedestrian_clearance(
            center_distance,
            model=self.config.clearance_model,
            robot_radius=self.config.socnav.predictive_robot_radius,
            pedestrian_radius=self.config.socnav.predictive_pedestrian_radius,
        )

    def _terminal_heading_score(self, score, distance):
        """Keep the approach bearing penalty only outside the position-only goal.

        Returns:
            Scalar or batched alignment. Register entry A-53 lets the planner
            stop anywhere within 0.20 m of the goal. Charging a plan that ends
            there for facing away from the centre made standing outside win.
        """
        if self._frozen_inputs:
            return score
        return np.where(distance <= self.config.goal_tolerance, 1.0, score)

    def _sequence_rollout(  # noqa: PLR0913, PLR0915
        self,
        sequence: np.ndarray,
        *,
        robot_pos: np.ndarray,
        heading: float,
        goal: np.ndarray,
        future: np.ndarray,
        mask: np.ndarray,
        observation: dict[str, object],
        anchor_action: tuple[float, float],
        grid_payload: tuple[np.ndarray, dict[str, object]] | None = None,
    ) -> float:
        """Evaluate one control sequence; lower is better.

        Returns:
            float: Scalar sequence cost.
        """
        dt = float(self.config.rollout_dt)
        local_pos = np.zeros(2, dtype=float)
        local_heading = 0.0
        start_dist = float(np.linalg.norm(goal - robot_pos))
        min_clear = float("inf")
        min_obs = float("inf")
        first_clear = float("inf")
        first_obs = float("inf")
        ttc_penalty = smooth_penalty = anchor_penalty = 0.0
        prev_action = np.array([0.0, 0.0], dtype=float)
        anchor = np.asarray(anchor_action, dtype=float)
        future_steps = int(future.shape[1])
        valid_idx = np.where(mask > 0.5)[0]

        current_obs = self._min_obstacle_clearance(
            robot_pos, observation=observation, grid_payload=grid_payload
        )
        drive_rollout = None
        if self._native_rollout_available():
            drive_rollout = self._recovery_drive_rollout(sequence, observation, robot_pos, heading)
            min_obs = min(min_obs, drive_rollout[2])

        previous_world = robot_pos
        for step, action in enumerate(sequence):
            v = float(action[0])
            w = float(action[1])
            if drive_rollout is None:
                local_pos = local_pos + np.array(
                    [v * np.cos(local_heading) * dt, v * np.sin(local_heading) * dt],
                    dtype=float,
                )
                local_heading = _wrap_angle(local_heading + w * dt)
            else:
                local_pos = drive_rollout[0][step]
                local_heading = drive_rollout[1][step]

            ped_idx = min(step, future_steps - 1)
            ped_t = future[:, ped_idx, :]
            if ped_t.size > 0 and valid_idx.size > 0:
                dists = np.linalg.norm(ped_t - local_pos[None, :], axis=1)
                valid_dist = dists[valid_idx]
                if valid_dist.size > 0:
                    clearance = self._pedestrian_clearance(valid_dist)
                    assert isinstance(clearance, np.ndarray)
                    min_clear = min(min_clear, float(np.min(clearance)))
                    if step == 0:
                        first_clear = min(first_clear, float(np.min(clearance)))
                    threshold = float(self.config.near_distance)
                    shortfall = np.maximum(0.0, threshold - clearance)
                    time_weight = 1.0 / (float(step + 1) * dt + 1e-6)
                    ttc_penalty += float(np.sum(shortfall * time_weight))

            cos_h = float(np.cos(heading))
            sin_h = float(np.sin(heading))
            world_point = robot_pos + np.array(
                [
                    cos_h * local_pos[0] - sin_h * local_pos[1],
                    sin_h * local_pos[0] + cos_h * local_pos[1],
                ],
                dtype=float,
            )
            obs_clear = self._obstacle_motion_clearance(
                world_point, previous_world, observation, grid_payload
            )
            previous_world = world_point
            min_obs = min(min_obs, obs_clear)
            if step == 0:
                first_obs = min(first_obs, obs_clear)
            smooth_penalty += float(np.linalg.norm(action - prev_action))
            anchor_penalty += float(np.linalg.norm(action - anchor))
            prev_action = np.asarray(action, dtype=float)

        hard_constraint_cost = self._hard_constraint_cost(
            min_clear=min_clear,
            min_obs=min_obs,
            first_clear=first_clear,
            first_obs=first_obs,
            current_obs=current_obs,
        )
        if hard_constraint_cost is not None:
            return hard_constraint_cost

        cos_h = float(np.cos(heading))
        sin_h = float(np.sin(heading))
        final_world = robot_pos + np.array(
            [
                cos_h * local_pos[0] - sin_h * local_pos[1],
                sin_h * local_pos[0] + cos_h * local_pos[1],
            ],
            dtype=float,
        )
        end_dist = float(np.linalg.norm(goal - final_world))
        progress = start_dist - end_dist
        goal_heading = float(np.arctan2(goal[1] - final_world[1], goal[0] - final_world[0]))
        heading_score = float(np.cos(_wrap_angle(goal_heading - (heading + local_heading))))
        heading_score = float(self._terminal_heading_score(heading_score, end_dist))

        mean_occ_penalty = 0.0
        if np.linalg.norm(local_pos) > 1e-6:
            direction = final_world - robot_pos
            obstacle_penalty, ped_penalty = self._predictor._path_penalty(
                robot_pos=robot_pos,
                direction=direction,
                observation=observation,
                base_distance=float(np.linalg.norm(final_world - robot_pos)),
                num_samples=max(2, int(sequence.shape[0])),
            )
            mean_occ_penalty = float(obstacle_penalty + 0.5 * ped_penalty)

        reward = (
            float(self.config.goal_progress_weight) * progress
            + float(self.config.heading_weight) * heading_score
            + float(self.config.clearance_weight) * min(min_clear, 2.0)
            + float(self.config.obstacle_weight) * min(min_obs, 2.0)
            - float(self.config.ttc_weight) * ttc_penalty
            - float(self.config.smoothness_weight) * smooth_penalty
            - float(self.config.occupancy_weight) * mean_occ_penalty
            - self._anchor_weight * anchor_penalty
        )
        return -reward

    def _batch_native_rollouts(
        self,
        batch: np.ndarray,
        observation: dict[str, object],
        robot_pos: np.ndarray,
        heading: float,
    ) -> list[tuple[np.ndarray, np.ndarray, float]]:
        """Collect trajectories for the native drive model.

        Returns:
            The local positions, headings and terminal coast clearance of each sample.
        """
        robot_state, _, _ = self._predictor._socnav_fields(observation)
        _, _, speed, _ = self._extract_state(observation)
        angular = float(self._as_1d_float(robot_state.get("angular_velocity", [0.0]), pad=1)[0])
        dt = float(self.config.rollout_dt)
        settings = self._drive_settings
        if settings is None:
            raise RuntimeError("native batch rollouts require differential-drive settings")
        try:
            rollouts = batch_native_drive_rollout(batch, settings, speed, angular, dt)
        except MemoryError:
            # Scalar integration stores only the coast each candidate actually executes.
            rollouts = None
        if rollouts is None:
            return [
                self._recovery_drive_rollout(sequence, observation, robot_pos, heading)
                for sequence in batch
            ]
        states, lengths = rollouts
        horizon = batch.shape[1]
        coast_clearances = self._batch_coast_clearances(
            states, lengths, horizon, robot_pos, heading
        )
        return [
            (np.ascontiguousarray(state[:horizon, :2]), state[:horizon, 2], float(coast))
            for state, coast in zip(states, coast_clearances, strict=True)
        ]

    def _batch_coast_clearances(
        self,
        states: np.ndarray,
        lengths: np.ndarray,
        horizon: int,
        robot_pos: np.ndarray,
        heading: float,
    ) -> np.ndarray:
        """Reduce clearance over the valid terminal braking segments per candidate.

        Returns:
            The swept minimum after the forecast, or infinity if already stopped.
        """
        coast = np.full(len(states), np.inf)
        terminal_steps = np.arange(horizon, states.shape[1])
        samples, columns = np.nonzero(terminal_steps < lengths[:, None])
        if not len(samples):
            return coast
        steps = terminal_steps[columns]
        endpoints = np.stack((states[samples, steps - 1, :2], states[samples, steps, :2]), axis=1)
        cos_h, sin_h = np.cos(heading), np.sin(heading)
        rotation = np.array([[cos_h, -sin_h], [sin_h, cos_h]])
        # Batched matvec preserves the scalar rotation's floating-point order.
        world = robot_pos + (rotation @ endpoints[..., None])[..., 0]
        geometry = self._static_clearance
        if geometry is None:
            raise RuntimeError("batch coast clearance requires bound static geometry")
        distances = geometry.clearance_batch(
            world[:, 1],
            world[:, 0],
            float(self.config.socnav.predictive_robot_radius),
            include_endpoint=False,
        )
        np.fmin.at(coast, samples, distances)
        return coast

    def _batch_obstacle_clearances(
        self,
        points: np.ndarray,
        previous: np.ndarray,
        observation: dict[str, object],
        grid_payload: tuple[np.ndarray, dict[str, object]] | None,
    ) -> np.ndarray:
        """Evaluate endpoint and swept clearance for the current batch step.

        Returns:
            The lower of the endpoint and swept clearance for each sample.
        """
        geometry = getattr(self, "_static_clearance", None)
        if geometry is not None and self.config.clearance_model == "surface_v2":
            return geometry.clearance_batch(
                points, previous, float(self.config.socnav.predictive_robot_radius)
            )

        clearance = np.empty(len(points), dtype=float)
        for sample, point in enumerate(points):
            obs_clear = self._min_obstacle_clearance(
                point, observation=observation, grid_payload=grid_payload
            )
            swept = self._exact_obstacle_clearance(point, previous=previous[sample])
            clearance[sample] = min(obs_clear, swept) if swept is not None else obs_clear
        return clearance

    def _batch_sequence_rollout(  # noqa: PLR0913, C901, PLR0915
        self,
        batch: np.ndarray,
        *,
        robot_pos: np.ndarray,
        heading: float,
        goal: np.ndarray,
        future: np.ndarray,
        mask: np.ndarray,
        observation: dict[str, object],
        anchor_action: tuple[float, float],
        grid_payload: tuple[np.ndarray, dict[str, object]] | None = None,
    ) -> np.ndarray:
        """Vectorized rollout evaluation for a batch of control sequences.

        Integrates all samples through the unicycle model in local coordinates,
        evaluates pedestrian clearance, TTC, obstacle clearance, and hard constraints.
        Per-step pose integration is bit-stable with the scalar loop.

        Returns:
            np.ndarray: Shape ``(samples,)`` of sequence costs (lower is better).
        """
        dt = float(self.config.rollout_dt)
        horizon = int(batch.shape[1])
        samples = int(batch.shape[0])
        start_dist = float(np.linalg.norm(goal - robot_pos))
        future_steps = int(future.shape[1])
        valid_idx = np.where(mask > 0.5)[0]

        cos_h = float(np.cos(heading))
        sin_h = float(np.sin(heading))
        anchor = np.asarray(anchor_action, dtype=float)

        # Per-sample accumulators (local frame)
        local_pos = np.zeros((samples, 2), dtype=float)
        local_heading = np.zeros(samples, dtype=float)
        min_clear = np.full(samples, float("inf"), dtype=float)
        min_obs = np.full(samples, float("inf"), dtype=float)
        first_clear = np.full(samples, float("inf"), dtype=float)
        first_obs = np.full(samples, float("inf"), dtype=float)
        ttc_pen = np.zeros(samples, dtype=float)
        smooth_pen = np.zeros(samples, dtype=float)
        anchor_pen = np.zeros(samples, dtype=float)
        prev_action = np.zeros((samples, 2), dtype=float)

        current_obs = self._min_obstacle_clearance(
            robot_pos, observation=observation, grid_payload=grid_payload
        )
        drive_rollouts = None
        if self._native_rollout_available():
            drive_rollouts = self._batch_native_rollouts(batch, observation, robot_pos, heading)
            min_obs = np.minimum(min_obs, [rollout[2] for rollout in drive_rollouts])

        previous_world = np.tile(robot_pos, (samples, 1))
        for step in range(horizon):
            v = batch[:, step, 0]  # (samples,)
            w = batch[:, step, 1]  # (samples,)

            if drive_rollouts is None:
                local_pos = local_pos + np.column_stack(
                    [v * np.cos(local_heading) * dt, v * np.sin(local_heading) * dt]
                )
                local_heading = _wrap_angle_batch(local_heading + w * dt)
            else:
                local_pos = np.asarray([rollout[0][step] for rollout in drive_rollouts])
                local_heading = np.asarray([rollout[1][step] for rollout in drive_rollouts])

            ped_idx = min(step, future_steps - 1)
            ped_t = future[:, ped_idx, :]  # (peds, 2)
            if ped_t.size > 0 and valid_idx.size > 0:
                dists = np.linalg.norm(ped_t - local_pos[:, None, :], axis=2)  # (samples, peds)
                valid_dist = dists[:, valid_idx]  # (samples, valid_peds)
                if valid_dist.size > 0:
                    clearance = self._pedestrian_clearance(valid_dist)
                    assert isinstance(clearance, np.ndarray)
                    sample_min = np.min(clearance, axis=1)  # (samples,)
                    min_clear = np.minimum(min_clear, sample_min)
                    if step == 0:
                        first_clear = np.minimum(first_clear, sample_min)
                    threshold = float(self.config.near_distance)
                    shortfall = np.maximum(0.0, threshold - clearance)
                    time_weight = 1.0 / ((step + 1) * dt + 1e-6)
                    ttc_pen += np.sum(shortfall * time_weight, axis=1)

            # World coordinates for obstacle check
            world_pos_x = robot_pos[0] + cos_h * local_pos[:, 0] - sin_h * local_pos[:, 1]
            world_pos_y = robot_pos[1] + sin_h * local_pos[:, 0] + cos_h * local_pos[:, 1]

            points = np.column_stack((world_pos_x, world_pos_y))
            obs_clear = self._batch_obstacle_clearances(
                points, previous_world, observation, grid_payload
            )
            previous_world = points
            # Match min(previous, candidate), including ties and NaNs.
            np.copyto(min_obs, obs_clear, where=obs_clear < min_obs)
            if step == 0:
                np.copyto(first_obs, obs_clear, where=obs_clear < first_obs)

            action_col = batch[:, step, :]  # (samples, 2)
            smooth_pen += np.linalg.norm(action_col - prev_action, axis=1)
            anchor_pen += np.linalg.norm(action_col - anchor, axis=1)
            prev_action = action_col

        # Hard constraint rejection per sample
        costs = np.full(samples, float(self.config.invalid_sequence_cost), dtype=float)
        alive = np.ones(samples, dtype=bool)
        for s in range(samples):
            hc = self._hard_constraint_cost(
                min_clear=float(min_clear[s]),
                min_obs=float(min_obs[s]),
                first_clear=float(first_clear[s]),
                first_obs=float(first_obs[s]),
                current_obs=current_obs,
            )
            if hc is not None:
                alive[s] = False
                costs[s] = hc
        near_person = (min_clear < float(self.config.hard_ped_clearance)) | (
            first_clear < float(self.config.first_step_ped_clearance)
        )
        self._moves_tried += samples
        self._moves_rejected_pedestrian += int(np.count_nonzero(near_person))
        self._moves_rejected_wall_only += int(np.count_nonzero(~alive & ~near_person))

        if not np.any(alive):
            return costs

        # Final scoring for surviving samples
        final_local = local_pos[alive]
        final_world_x = robot_pos[0] + cos_h * final_local[:, 0] - sin_h * final_local[:, 1]
        final_world_y = robot_pos[1] + sin_h * final_local[:, 0] + cos_h * final_local[:, 1]
        final_world = np.column_stack([final_world_x, final_world_y])

        end_dist = np.linalg.norm(goal - final_world, axis=1)
        progress = start_dist - end_dist
        goal_headings = np.arctan2(goal[1] - final_world_y, goal[0] - final_world_x)
        heading_score = np.cos(_wrap_angle_batch(goal_headings - (heading + local_heading[alive])))
        heading_score = self._terminal_heading_score(heading_score, end_dist)

        mean_occ = np.zeros(np.sum(alive), dtype=float)
        alive_local_norms = np.linalg.norm(final_local, axis=1)
        occ_needed = alive_local_norms > 1e-6
        if np.any(occ_needed):
            # Process each sample needing occupancy separately (predictor call)
            for i in range(np.sum(alive)):
                if occ_needed[i]:
                    direction = final_world[i] - robot_pos
                    obstacle_pen, ped_pen = self._predictor._path_penalty(
                        robot_pos=robot_pos,
                        direction=direction,
                        observation=observation,
                        base_distance=float(np.linalg.norm(final_world[i] - robot_pos)),
                        num_samples=max(2, int(horizon)),
                    )
                    mean_occ[i] = float(obstacle_pen + 0.5 * ped_pen)

        reward = (
            float(self.config.goal_progress_weight) * progress
            + float(self.config.heading_weight) * heading_score
            + float(self.config.clearance_weight) * np.minimum(min_clear[alive], 2.0)
            + float(self.config.obstacle_weight) * np.minimum(min_obs[alive], 2.0)
            - float(self.config.ttc_weight) * ttc_pen[alive]
            - float(self.config.smoothness_weight) * smooth_pen[alive]
            - float(self.config.occupancy_weight) * mean_occ
            - self._anchor_weight * anchor_pen[alive]
        )
        costs[alive] = -reward
        return costs

    def _constant_sequence(self, action: tuple[float, float], horizon: int) -> np.ndarray:
        """Build a fixed-action control sequence for arbitration candidates.

        Returns:
            np.ndarray: Array with shape ``(horizon, 2)`` containing repeated actions.
        """
        seq = np.zeros((max(1, int(horizon)), 2), dtype=float)
        seq[:, 0] = float(action[0])
        seq[:, 1] = float(action[1])
        return seq

    def _hard_constraint_cost(
        self,
        *,
        min_clear: float,
        min_obs: float,
        first_clear: float,
        first_obs: float,
        current_obs: float = float("inf"),
    ) -> float | None:
        """Return a large penalty for unsafe sequences, otherwise ``None``.

        Returns:
            float | None: Hard rejection cost for unsafe sequences, otherwise ``None``.
        """
        if min_clear < float(self.config.hard_ped_clearance):
            return (
                float(self.config.invalid_sequence_cost)
                + (float(self.config.hard_ped_clearance) - min_clear) * 1e3
            )
        if (
            not obstacle_rollout_admissible(
                current_obs if self._static_recovery_available() else float("inf"),
                min_obs,
                float(self.config.hard_obstacle_clearance),
            )
            if self.config.clearance_model == "surface_v2"
            else min_obs < float(self.config.hard_obstacle_clearance)
        ):
            return (
                float(self.config.invalid_sequence_cost)
                + (float(self.config.hard_obstacle_clearance) - min_obs) * 1e3
            )
        if first_clear < float(self.config.first_step_ped_clearance):
            return (
                float(self.config.invalid_sequence_cost)
                + (float(self.config.first_step_ped_clearance) - first_clear) * 5e2
            )
        first_step_admissible = (
            obstacle_rollout_admissible(
                current_obs, first_obs, float(self.config.first_step_obstacle_clearance)
            )
            if self._native_rollout_available()
            else first_obs >= float(self.config.first_step_obstacle_clearance)
        )
        if not first_step_admissible:
            return (
                float(self.config.invalid_sequence_cost)
                + (float(self.config.first_step_obstacle_clearance) - first_obs) * 5e2
            )
        return None

    def _recovery_rotation(  # noqa: PLR0913
        self,
        current_obs,
        robot_pos,
        heading,
        goal,
        horizon,
        future,
        mask,
        observation,
        anchor_action,
        grid_payload,
    ):
        """Score a recovery turn including actual drive-limited braking coast.

        Returns:
            tuple | None: Command and cost, or None outside static recovery.
        """
        if not self._in_static_recovery(current_obs):
            return None
        target_heading = float(np.arctan2(goal[1] - robot_pos[1], goal[0] - robot_pos[0]))
        turn = float(
            np.clip(
                _wrap_angle(target_heading - heading),
                -self.config.max_angular_speed,
                self.config.max_angular_speed,
            )
        )
        rotation = (0.0, turn)
        cost = self._sequence_rollout(
            self._constant_sequence(rotation, horizon),
            robot_pos=robot_pos,
            heading=heading,
            goal=goal,
            future=future,
            mask=mask,
            observation=observation,
            anchor_action=anchor_action,
            grid_payload=grid_payload,
        )
        return np.asarray(rotation), cost

    def _infeasible_command_rank(  # noqa: PLR0913
        self, command, *, horizon, robot_pos, heading, goal, future, mask, observation, grid_payload
    ) -> tuple[float, float]:
        """Rank executable constant commands using forecast and native drive clearance.

        Returns:
            tuple: Worst clearance margin and goal progress, in metres.
        """
        sequence = self._constant_sequence(command, horizon)
        local_pos = np.zeros(2)
        local_heading = 0.0
        min_ped = min_obs = float("inf")
        drive = None
        if self._native_rollout_available():
            drive = self._recovery_drive_rollout(sequence, observation, robot_pos, heading)
            min_obs = drive[2]
        rotation = np.array(
            [[np.cos(heading), -np.sin(heading)], [np.sin(heading), np.cos(heading)]]
        )
        previous = robot_pos
        valid = np.where(mask > 0.5)[0]
        for step, action in enumerate(sequence):
            if drive is None:
                local_pos = local_pos + action[0] * float(self.config.rollout_dt) * np.array(
                    [np.cos(local_heading), np.sin(local_heading)]
                )
                local_heading = _wrap_angle(
                    local_heading + action[1] * float(self.config.rollout_dt)
                )
            else:
                local_pos = drive[0][step]
            if valid.size:
                centers = np.linalg.norm(
                    future[valid, min(step, future.shape[1] - 1), :] - local_pos, axis=1
                )
                min_ped = min(min_ped, float(np.min(self._pedestrian_clearance(centers))))
            world = robot_pos + rotation @ local_pos
            min_obs = min(
                min_obs, self._obstacle_motion_clearance(world, previous, observation, grid_payload)
            )
            previous = world
        return least_bad_clearance_rank(
            min_ped,
            min_obs,
            ped_threshold=float(self.config.hard_ped_clearance),
            obstacle_threshold=float(self.config.hard_obstacle_clearance),
            progress=float(np.linalg.norm(goal - robot_pos) - np.linalg.norm(goal - world)),
        )

    def _reset_turn(self, rule: Any) -> None:
        """Keep the live route rule and turn history local to one trip."""
        self._route_rule = rule
        self._emergency = EmergencyBrake() if self.config.emergency_choice == "brake" else None
        self._align_target: np.ndarray | None = None
        self._turn_steps: list[int] = []
        self._first_search: dict[str, Any] | None = None

    @property
    def _late_step(self) -> int | None:
        if self.config.late_route_turn == "off" or self._route_rule is None:
            return None
        return self._route_rule.late_command_step

    @property
    def _anchor_weight(self) -> float:
        if self.config.late_route_turn in ("no_penalty", "both") and self._late_step is not None:
            return 0.0
        return float(self.config.anchor_bias_weight)

    def _begin_search(
        self, robot_pos: np.ndarray, heading: float, goal: np.ndarray, horizon: int
    ) -> tuple[np.ndarray | None, dict[str, Any] | None, float]:
        """Return the extra sequence, first decision record and bearing error."""
        step = self._late_step
        mode = self.config.late_route_turn
        error = 0.0
        first = None
        turn = None
        if step is not None:
            error = _wrap_angle(
                float(np.arctan2(goal[1] - robot_pos[1], goal[0] - robot_pos[0])) - heading
            )
            if mode in ("offer", "both"):
                cap = self.config.max_angular_speed
                rate = float(np.clip(error / (horizon * self.config.rollout_dt), -cap, cap))
                turn = self._constant_sequence((0.0, rate), horizon)
            if mode != "priority":
                self._turn_steps.append(step)
            if self._first_search is None:
                first = {
                    "step": step,
                    "target": goal.tolist(),
                    "bearing_error": error,
                    "anchor_weight": self._anchor_weight,
                    "rounds": [],
                    "finalists": {},
                }
                self._first_search = first

        return turn, first, error

    def _priority_turn(self, action: np.ndarray, goal: np.ndarray, error: float) -> float | None:
        """Return a yaw rate from rest with a rear target, continuing until aligned."""
        if np.all(action == 0) and abs(error) > np.pi / 2 and self._route_rule.standing:
            self._align_target = goal.copy()
        if not np.array_equal(self._align_target, goal) or abs(error) < 0.02:
            self._align_target = None
            return None
        cap = self.config.max_angular_speed
        return float(np.clip(5 * error, -cap, cap))

    def plan(self, observation: dict[str, object]) -> tuple[float, float]:  # noqa: C901, PLR0915
        """Return the first action from the best sampled control sequence."""
        if self._emergency is not None:
            self._emergency.step += 1
        self._no_admissible_command = False
        self._recovery_kind = None
        self._recovery_command = False
        self._chosen_move = None
        self._moves_tried = self._moves_rejected_pedestrian = self._moves_rejected_wall_only = 0
        # Recovery rollouts consume observed speed and yaw rate, including
        # sampled/anchor/stop sequences, rather than assuming the body is at rest.
        robot_pos, heading, _, goal = self._extract_state(observation)
        self._last_target_xy = (float(goal[0]), float(goal[1]))
        if float(np.linalg.norm(goal - robot_pos)) <= float(self.config.goal_tolerance):
            return 0.0, 0.0

        future, mask, steps = self._predict_future(observation)
        speed_cap = self._speed_cap(future, mask)
        # Sample the plant's reverse range (never above the forward cap); 0 when forward-only.
        reverse_cap = min(plant_reverse_speed(self._drive_settings), speed_cap)
        anchor_action = self._predictor.plan(observation)

        horizon = max(1, int(steps))
        samples = max(int(self.config.sample_count), 8)
        iterations = max(int(self.config.iterations), 1)
        elite_n = max(2, round(samples * float(self.config.elite_fraction)))

        grid_payload = self._cache_grid_payload(observation)

        mean = np.zeros((horizon, 2), dtype=float)
        mean[:, 0] = min(float(anchor_action[0]), speed_cap)
        mean[:, 1] = np.clip(
            float(anchor_action[1]),
            -float(self.config.max_angular_speed),
            float(self.config.max_angular_speed),
        )
        std = np.zeros_like(mean)
        std[:, 0] = float(self.config.init_linear_std)
        std[:, 1] = float(self.config.init_angular_std)

        def score(sequence: np.ndarray) -> float:
            return self._sequence_rollout(
                sequence,
                robot_pos=robot_pos,
                heading=heading,
                goal=goal,
                future=future,
                mask=mask,
                observation=observation,
                anchor_action=anchor_action,
                grid_payload=grid_payload,
            )

        best_sequence = mean.copy()
        best_cost = score(mean)
        turn, first, error = self._begin_search(robot_pos, heading, goal, horizon)
        for _ in range(iterations):
            noise = self._rng.normal(0.0, 1.0, size=(samples, horizon, 2))
            batch = mean[None, :, :] + noise * std[None, :, :]
            batch[:, :, 0] = np.clip(batch[:, :, 0], -reverse_cap, speed_cap)
            batch[:, :, 1] = np.clip(
                batch[:, :, 1],
                -float(self.config.max_angular_speed),
                float(self.config.max_angular_speed),
            )
            batch[0] = mean
            if turn is not None:
                batch = np.concatenate((batch, turn[None]))

            costs = self._batch_sequence_rollout(
                batch,
                robot_pos=robot_pos,
                heading=heading,
                goal=goal,
                future=future,
                mask=mask,
                observation=observation,
                anchor_action=anchor_action,
                grid_payload=grid_payload,
            )
            if first is not None:
                first["rounds"].append({"commands": batch[:, 0].tolist(), "costs": costs.tolist()})
            elite_idx = np.argsort(costs)[:elite_n]
            elites = batch[elite_idx]
            mean = np.mean(elites, axis=0)
            std = np.std(elites, axis=0)
            std[:, 0] = np.maximum(std[:, 0], float(self.config.min_linear_std))
            std[:, 1] = np.maximum(std[:, 1], float(self.config.min_angular_std))
            if float(costs[elite_idx[0]]) < best_cost:
                best_cost = float(costs[elite_idx[0]])
                best_sequence = batch[elite_idx[0]].copy()

        best_action = best_sequence[0].copy()
        comparison = (
            best_sequence
            if self.config.execute_best_plan
            else self._constant_sequence((float(best_action[0]), float(best_action[1])), horizon)
        )
        arbitration: list[tuple[np.ndarray, float]] = [
            (best_action, score(comparison)),
            (
                np.asarray(anchor_action, dtype=float),
                score(self._constant_sequence(anchor_action, horizon)),
            ),
            (np.zeros(2, dtype=float), score(self._constant_sequence((0.0, 0.0), horizon))),
        ]
        current_obs = self._min_obstacle_clearance(
            robot_pos, observation=observation, grid_payload=grid_payload
        )
        recovery_rotation = self._recovery_rotation(
            current_obs,
            robot_pos,
            heading,
            goal,
            horizon,
            future,
            mask,
            observation,
            anchor_action,
            grid_payload,
        )
        if recovery_rotation is not None:
            arbitration.append(recovery_rotation)
        if first is not None:
            first["best_plan"] = best_sequence.tolist()
            first["best_cost"] = float(best_cost)
            names = ("search", "anchor", "stop", "recovery")
            for name, (candidate, cost) in zip(names, arbitration, strict=False):
                first["finalists"][name] = {"command": candidate.tolist(), "cost": float(cost)}
        selected_action, selected_cost = min(arbitration, key=lambda item: float(item[1]))
        action = selected_action
        if (
            recovery_rotation is not None
            and action[0] == 0.0
            and action[1] == 0.0
            and recovery_rotation[1] < float(self.config.invalid_sequence_cost)
        ):
            # Prefer a feasible turn over stasis. Its score already includes
            # constrained braking from the actual observed drive velocity.
            action, selected_cost = recovery_rotation
        recovery_candidates = [
            (tuple(item[0]), "brake" if np.all(item[0] == 0.0) else "least_bad_clearance")
            for item in arbitration
        ]
        recovery_candidates[2] = ((0.0, 0.0), "brake")
        if bool(self.config.progress_escape_enabled):
            goal_dist = float(np.linalg.norm(goal - robot_pos))
            if goal_dist > float(self.config.progress_escape_distance) and (
                float(action[0]) < float(self.config.progress_escape_speed) * 0.6
                or selected_cost >= float(self.config.invalid_sequence_cost)
            ):
                goal_heading = float(np.arctan2(goal[1] - robot_pos[1], goal[0] - robot_pos[0]))
                heading_err = _wrap_angle(goal_heading - heading)
                forced_action = np.zeros(2, dtype=float)
                forced_action[0] = float(np.clip(self.config.progress_escape_speed, 0.0, speed_cap))
                forced_action[1] = float(
                    np.clip(
                        heading_err * float(self.config.progress_escape_heading_gain),
                        -float(self.config.max_angular_speed),
                        float(self.config.max_angular_speed),
                    )
                )
                recovery_candidates.append((tuple(forced_action), "progress_escape"))
                forced_cost = score(
                    self._constant_sequence(
                        (float(forced_action[0]), float(forced_action[1])), horizon
                    )
                )
                if first is not None:
                    first["finalists"]["escape"] = {
                        "command": forced_action.tolist(),
                        "cost": float(forced_cost),
                    }
                if forced_cost < float(self.config.invalid_sequence_cost):
                    action = forced_action
                    selected_cost = forced_cost
        self._record_admissibility(current_obs, selected_cost)
        if self._no_admissible_command:
            action, self._recovery_kind = max(
                recovery_candidates,
                key=lambda item: self._infeasible_command_rank(
                    item[0],
                    horizon=horizon,
                    robot_pos=robot_pos,
                    heading=heading,
                    goal=goal,
                    future=future,
                    mask=mask,
                    observation=observation,
                    grid_payload=grid_payload,
                ),
            )
        command = self._finish_search(action, goal, error, horizon, score, first)
        self._chosen_move = (command, future, mask, horizon, observation)
        return command

    def _forecast_gap(self) -> float | None:
        """Return the smallest forecast gap to a pedestrian on the last chosen command.

        The command is held for the whole look-ahead, as in the final comparison of the released
        profile. The gap is measured between the surfaces, in metres. It is worked out only when
        somebody asks, so it takes no part in the decision or its time.

        Returns:
            The gap, or None when the last call chose nothing or saw nobody.
        """
        if self._chosen_move is None:
            return None
        command, future, mask, horizon, observation = self._chosen_move
        sequence = self._constant_sequence(command, horizon)
        robot_pos, heading, _, _ = self._extract_state(observation)
        if self._native_rollout_available():
            path = self._recovery_drive_rollout(sequence, observation, robot_pos, heading)[0]
        else:
            dt = float(self.config.rollout_dt)
            turned = np.arange(horizon) * command[1] * dt
            path = np.cumsum(
                command[0] * dt * np.column_stack((np.cos(turned), np.sin(turned))), axis=0
            )
        return smallest_surface_gap(
            future[mask > 0.5],
            path,
            robot_radius=self.config.socnav.predictive_robot_radius,
            pedestrian_radius=self.config.socnav.predictive_pedestrian_radius,
        )

    def _finish_search(self, action, goal, error, horizon, score, first) -> tuple[float, float]:
        """Return the selected command after checking any priority turn against all margins."""
        if first is not None:
            first["ordinary"] = list(map(float, action))
        step = self._late_step
        blocked = self._no_admissible_command
        if step is not None and self.config.late_route_turn == "priority":
            rate = self._priority_turn(np.asarray(action), goal, error)
            if rate is not None:
                candidate = np.array([0.0, rate])
                cost = score(self._constant_sequence((0.0, rate), horizon))
                if first is not None:
                    first["finalists"]["priority"] = {
                        "command": candidate.tolist(),
                        "cost": float(cost),
                    }
                if cost < self.config.invalid_sequence_cost:
                    self._turn_steps.append(step)
                    action = candidate
                    blocked = False
        if blocked and self._emergency is not None:
            action = self._emergency.apply((float(action[0]), float(action[1])))
            self._recovery_kind = "brake"
        if first is not None:
            first["command"] = list(map(float, action))
        return float(action[0]), float(action[1])

    def _record_admissibility(self, current_obs: float, selected_cost: float) -> None:
        """Record final selected-command feasibility and recovery diagnostics."""
        self._no_admissible_command = selected_cost >= float(self.config.invalid_sequence_cost)
        self._no_admissible_command_count += int(self._no_admissible_command)
        self._recovery_command = bool(
            self._in_static_recovery(current_obs) and not self._no_admissible_command
        )
        self._recovery_command_count += int(self._recovery_command)

    def diagnostics(self) -> dict[str, Any]:
        """Return execution diagnostics."""
        decision = {
            "recovery_kind": getattr(self, "_recovery_kind", None),
            "no_admissible_command": self._no_admissible_command,
            "no_admissible_command_count": self._no_admissible_command_count,
            "recovery_command": self._recovery_command,
            "recovery_command_count": self._recovery_command_count,
            "forecast_gap_m": self._forecast_gap(),
            "moves_tried": self._moves_tried,
            "moves_rejected_pedestrian": self._moves_rejected_pedestrian,
            "moves_rejected_wall_only": self._moves_rejected_wall_only,
        }
        extra = {}
        if self._emergency is not None:
            extra["emergency"] = self._emergency.snapshot()
        config = getattr(self, "config", None)
        if config is not None and config.late_route_turn != "off":
            extra["late_route_turn"] = {
                "mode": config.late_route_turn,
                "acted_steps": self._turn_steps.copy(),
                "first": self._first_search,
            }
        return {
            **extra,
            "planner_type": "PredictiveCEMAdapter",
            **decision,
            "last_decision": decision,
            "planner_target_xy": list(self._last_target_xy) if self._last_target_xy else None,
        }

    def foresight_diagnostics(self) -> dict[str, Any]:
        """Expose the nested predictor's checkpoint-load and fallback provenance.

        Returns:
            Structured predictor runtime provenance for benchmark admission.
        """
        return self._predictor.foresight_diagnostics()

    def foresight_degraded(self) -> bool:
        """Return whether the nested predictor used its constant-velocity fallback."""
        return self._predictor.foresight_degraded()


def build_predictive_cem_config(cfg: dict[str, object] | None) -> PredictiveCEMConfig:
    """Build :class:`PredictiveCEMConfig` from a root mapping payload.

    Returns:
        PredictiveCEMConfig: Parsed planner configuration.
    """
    cfg = cfg if isinstance(cfg, dict) else {}
    socnav_allowed = {
        field.name for field in fields(SocNavPlannerConfig)
    } | _SOCNAV_CONFIG_INIT_KEYS
    socnav_kwargs = {key: value for key, value in cfg.items() if key in socnav_allowed}
    orca_conversion = socnav_kwargs.pop("orca_velocity_conversion", None)
    if orca_conversion is not None and not isinstance(orca_conversion, str):
        raise TypeError("orca_velocity_conversion must be a string")
    orca_share = socnav_kwargs.pop("orca_stationary_share", None)
    if orca_share is not None and not isinstance(orca_share, int | float):
        raise TypeError("orca_stationary_share must be numeric")
    orca_braking = socnav_kwargs.pop("orca_stationary_braking", None)
    if orca_braking is not None and not isinstance(orca_braking, bool):
        raise TypeError("orca_stationary_braking must be a boolean")
    orca_radius = socnav_kwargs.pop("orca_pedestrian_radius_m", None)
    if orca_radius is not None and not isinstance(orca_radius, int | float):
        raise TypeError("orca_pedestrian_radius_m must be numeric")
    socnav = SocNavPlannerConfig(
        orca_velocity_conversion=orca_conversion,
        orca_stationary_share=orca_share,
        orca_stationary_braking=orca_braking,
        orca_pedestrian_radius_m=orca_radius,
        **socnav_kwargs,
    )
    return PredictiveCEMConfig(
        socnav=socnav,
        random_seed=int(cfg.get("random_seed", 42)),
        horizon_steps=int(cfg.get("horizon_steps", 8)),
        rollout_dt=float(cfg.get("rollout_dt", socnav.predictive_rollout_dt)),
        sample_count=int(cfg.get("sample_count", 128)),
        iterations=int(cfg.get("iterations", _DEFAULT_ITERATIONS)),
        elite_fraction=float(cfg.get("elite_fraction", 0.2)),
        init_linear_std=float(cfg.get("init_linear_std", 0.35)),
        init_angular_std=float(cfg.get("init_angular_std", 0.65)),
        min_linear_std=float(cfg.get("min_linear_std", 0.05)),
        min_angular_std=float(cfg.get("min_angular_std", 0.08)),
        goal_tolerance=float(cfg.get("goal_tolerance", 0.25)),
        emergency_choice=str(cfg.get("emergency_choice", LEAST_SHORTFALL)),
        goal_target_version=str(cfg.get("goal_target_version", LEGACY_NEXT_GOAL_V1)),
        max_linear_speed=float(cfg.get("max_linear_speed", 1.4)),
        max_angular_speed=float(cfg.get("max_angular_speed", 1.3)),
        near_distance=float(cfg.get("near_distance", 0.7)),
        obstacle_threshold=float(cfg.get("obstacle_threshold", 0.5)),
        obstacle_search_cells=int(cfg.get("obstacle_search_cells", 12)),
        hard_ped_clearance=float(cfg.get("hard_ped_clearance", 0.62)),
        hard_obstacle_clearance=float(cfg.get("hard_obstacle_clearance", 0.30)),
        first_step_ped_clearance=float(cfg.get("first_step_ped_clearance", 0.75)),
        first_step_obstacle_clearance=float(cfg.get("first_step_obstacle_clearance", 0.35)),
        invalid_sequence_cost=float(cfg.get("invalid_sequence_cost", 1e6)),
        goal_progress_weight=float(cfg.get("goal_progress_weight", _DEFAULT_GOAL_PROGRESS_WEIGHT)),
        heading_weight=float(cfg.get("heading_weight", 0.8)),
        clearance_weight=float(cfg.get("clearance_weight", _DEFAULT_CLEARANCE_WEIGHT)),
        obstacle_weight=float(cfg.get("obstacle_weight", 1.6)),
        smoothness_weight=float(cfg.get("smoothness_weight", 0.2)),
        ttc_weight=float(cfg.get("ttc_weight", 0.45)),
        occupancy_weight=float(cfg.get("occupancy_weight", 0.35)),
        anchor_bias_weight=float(cfg.get("anchor_bias_weight", 0.08)),
        progress_escape_enabled=bool(cfg.get("progress_escape_enabled", True)),
        progress_escape_distance=float(
            cfg.get("progress_escape_distance", _DEFAULT_PROGRESS_ESCAPE_DISTANCE_M)
        ),
        progress_escape_speed=float(cfg.get("progress_escape_speed", 0.55)),
        progress_escape_heading_gain=float(cfg.get("progress_escape_heading_gain", 1.5)),
        clearance_model=str(cfg.get("clearance_model", CENTER_CLEARANCE_V1)),
        execute_best_plan=_switch(cfg, "execute_best_plan"),
        late_route_turn=str(cfg.get("late_route_turn", "off")),
    )


def _switch(cfg: dict[str, object], name: str) -> bool:
    """Return an optional on/off setting, off when absent.

    Raises:
        TypeError: If the value is not a boolean.
    """
    value = cfg.get(name, False)
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be a boolean")
    return value


__all__ = [
    "PredictiveCEMAdapter",
    "PredictiveCEMConfig",
    "build_predictive_cem_config",
]
