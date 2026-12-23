"""Deterministic hybrid-rule local planner family.

This module starts the ``hybrid_rule_local_planner`` family with the v0 minimal
variant: a dynamic-window style local planner with explicit safety filtering and
diagnostic score decomposition.  It intentionally avoids training, learned
weights, and benchmark-result fitting.

Hybrid v4 (``planner_variant: hybrid_rule_v4_clearance_braking``, issue #9726)
is a separately versioned code path. It keeps the v3 candidate lattice and
scorer but makes the pedestrian speed limits consistent with the robot it
drives: speed thresholds are pedestrian *surface* clearances (centre distance
minus robot radius minus pedestrian radius), rollouts follow the drive model's
real acceleration/deceleration limits, and a candidate is rejected when the
robot could not brake to a stop before a predicted pedestrian contact. Every v4
branch is gated on the variant, so v3 and older variants run the unchanged
code path.

For 0.1.0, ``v4_predictive_braking_enabled`` opts into a candidate-specific
continuous stopping tube instead of the radial present-position speed bands.
Observed pedestrian motion earns credit only inside an explicit error tube;
the separation certificate is conditional on that prediction bound.
"""

from __future__ import annotations

import copy
from collections import Counter, deque
from dataclasses import dataclass, fields
from itertools import pairwise
from typing import Any

import numpy as np
from scipy.ndimage import distance_transform_edt

from robot_sf.common.math_utils import wrap_angle_pi as _wrap_angle
from robot_sf.common.robot_defaults import bind_robot_radius, require_robot_radius
from robot_sf.nav.occupancy import circle_collides_any_lines
from robot_sf.nav.proxemic_costmap import (
    ProxemicCostmapConfig,
    build_proxemic_costmap_config,
    proxemic_cost_at_points,
)
from robot_sf.nav.proxemic_costmap import (
    config_hash as proxemic_config_hash,
)
from robot_sf.planner import hybrid_route_corridor
from robot_sf.planner.clearance_geometry import StaticObstacleClearance
from robot_sf.planner.grid_route import GridRoutePlannerAdapter, GridRoutePlannerConfig
from robot_sf.planner.socnav import OccupancyAwarePlannerMixin
from robot_sf.robot.differential_drive import DifferentialDriveSettings
from robot_sf.robot.reverse_drive import plant_reverse_cap

# Issue #9726: the clearance- and braking-consistent successor of v3. The name is
# distinct from the historical, rejected ``hybrid_rule_v4_recovery_aware``
# policy-search candidate, which is an unrelated v3-scorer ablation.
HYBRID_RULE_V4_CLEARANCE_BRAKING_VARIANT = "hybrid_rule_v4_clearance_braking"

_SUPPORTED_VARIANTS = {
    "hybrid_rule_v0_minimal",
    "hybrid_rule_v1_dwa_social",
    "hybrid_rule_v2_orca_guided",
    "hybrid_rule_v3_teb_like_rollout",
    "hybrid_rule_v4_recovery_aware",
    HYBRID_RULE_V4_CLEARANCE_BRAKING_VARIANT,
    "hybrid_rule_v5_ensemble_selector",
    "tentabot_value_scorer_v0",
    "tentabot_value_scorer_v1_static_gated",
    "tentabot_value_scorer_v2_route_arc",
    "tentabot_value_scorer_v3_trace_recovery",
    "actuation_aware_hybrid_rule_v0",
}
_EPS = 1e-9


def _clip01(value: float) -> float:
    """Clamp a scalar to the normalized ``[0, 1]`` range.

    Returns:
        float: Clamped value.
    """
    return float(np.clip(float(value), 0.0, 1.0))


def _finite_or_none(value: Any) -> float | None:
    """Return finite float values for JSON-safe diagnostics."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if np.isfinite(number) else None


def _ego_velocity_to_world(velocity: np.ndarray, heading: float) -> np.ndarray:
    """Convert robot-ego-frame planar velocities to world-frame velocities.

    SocNav structured observations report pedestrian velocities in the robot ego
    frame while positions are world-frame. Dynamic collision prediction requires
    both quantities in the same frame.

    Returns:
        np.ndarray: World-frame velocity array with shape ``(N, 2)``.
    """
    if velocity.size == 0:
        return velocity
    cos_h = float(np.cos(heading))
    sin_h = float(np.sin(heading))
    world = np.empty_like(velocity, dtype=float)
    world[:, 0] = cos_h * velocity[:, 0] - sin_h * velocity[:, 1]
    world[:, 1] = sin_h * velocity[:, 0] + cos_h * velocity[:, 1]
    return world


def stopping_distance(speed: float, decel: float, reaction_time: float) -> float:
    """Return the distance needed to brake from ``speed`` to zero.

    The robot travels one reaction interval at ``speed`` and then brakes at a
    constant ``decel``. The benchmark drive integrates per 0.1 s step, which
    stops slightly shorter than this continuous bound, so the bound is
    conservative for it.

    Returns:
        float: Stopping distance in metres.
    """
    speed = max(float(speed), 0.0)
    decel = max(float(decel), _EPS)
    return speed * max(float(reaction_time), 0.0) + speed * speed / (2.0 * decel)


def braking_speed_limit(distance: float, decel: float, reaction_time: float) -> float:
    """Return the largest speed whose stopping distance fits in ``distance``.

    Inverse of :func:`stopping_distance`: solves
    ``v * t_r + v^2 / (2 a) = distance`` for ``v >= 0``.

    Returns:
        float: Speed limit in metres/second (zero for non-positive distance).
    """
    distance = float(distance)
    if not np.isfinite(distance):
        return float("inf")
    if distance <= 0.0:
        return 0.0
    decel = max(float(decel), _EPS)
    reaction = max(float(reaction_time), 0.0)
    return float(decel * (-reaction + np.sqrt(reaction * reaction + 2.0 * distance / decel)))


def _default_drive_limits() -> dict[str, Any]:
    """Return drive limits from the benchmark ``DifferentialDriveSettings`` defaults.

    Returns:
        dict[str, Any]: Acceleration, braking and speed limits plus their source.
    """
    defaults = DifferentialDriveSettings()
    return {
        "max_linear_accel": float(defaults.max_linear_accel),
        "max_linear_decel": float(
            defaults.max_linear_decel
            if defaults.max_linear_decel is not None
            else defaults.max_linear_accel
        ),
        "max_linear_speed": float(defaults.max_linear_speed),
        "max_angular_accel": float(defaults.max_angular_accel),
        "max_angular_speed": float(defaults.max_angular_speed),
        "source": "differential_drive_settings_defaults",
    }


def _first_positive_attr(obj: Any, names: tuple[str, ...]) -> float | None:
    """Return the first finite positive float attribute among ``names``."""
    for name in names:
        value = _finite_or_none(getattr(obj, name, None))
        if value is not None and value > 0.0:
            return float(value)
    return None


def _bound_robot_config(env: Any) -> Any | None:
    """Return the first simulated robot's drive settings, or the env's robot config."""
    robots = getattr(getattr(env, "simulator", None), "robots", None)
    try:
        if robots:
            robot_config = getattr(robots[0], "config", None)
            if robot_config is not None:
                return robot_config
    except (TypeError, IndexError, KeyError):
        pass
    env_config = getattr(env, "env_config", None) or getattr(env, "config", None)
    return getattr(env_config, "robot_config", None)


def _resolve_drive_limits(env: Any) -> dict[str, Any]:
    """Read linear acceleration, braking and speed limits from a bound environment.

    Supports differential-drive (``max_linear_*``) and bicycle-drive
    (``max_accel``/``max_decel``/``max_velocity``) settings. Missing values fall
    back to the ``DifferentialDriveSettings`` defaults, and ``source`` records
    which path was taken so episode metadata can audit it.

    Returns:
        dict[str, Any]: Drive limits and their source.
    """
    limits = _default_drive_limits()
    robot_config = _bound_robot_config(env)
    if robot_config is None:
        return limits
    accel = _first_positive_attr(robot_config, ("max_linear_accel", "max_accel"))
    decel = _first_positive_attr(robot_config, ("max_linear_decel", "max_decel"))
    speed = _first_positive_attr(robot_config, ("max_linear_speed", "max_velocity", "max_speed"))
    if accel is None and decel is None and speed is None:
        return limits
    if accel is not None:
        limits["max_linear_accel"] = accel
    if decel is not None:
        limits["max_linear_decel"] = decel
    elif accel is not None:
        # Drive settings resolve an unset braking limit to the forward limit.
        limits["max_linear_decel"] = accel
    if speed is not None:
        limits["max_linear_speed"] = speed
    limits["source"] = f"env_robot_config:{type(robot_config).__name__}"
    if accel is None and decel is None:
        limits["source"] += "+default_accel_limits"
    _apply_angular_limits(limits, robot_config)
    reverse_cap = plant_reverse_cap(robot_config)
    if reverse_cap > 0.0:
        limits["min_linear_speed"] = -reverse_cap
        limits["reverse_drive_version"] = (
            "limited_reverse.v1"
            if getattr(robot_config, "limited_reverse", False)
            else "allow_backwards.v1"
        )
    return limits


def _apply_angular_limits(limits: dict[str, Any], robot_config: Any) -> None:
    """Copy the drive's angular acceleration and turn-rate limits into ``limits``."""
    angular_accel = _first_positive_attr(robot_config, ("max_angular_accel",))
    angular_speed = _first_positive_attr(robot_config, ("max_angular_speed",))
    if angular_accel is not None:
        limits["max_angular_accel"] = angular_accel
    if angular_speed is not None:
        limits["max_angular_speed"] = angular_speed
    if angular_accel is None or angular_speed is None:
        limits["source"] += "+default_angular_limits"


def _bound_timestep(env: Any) -> float | None:
    """Return the bound simulator's step time in seconds, if it is exposed."""
    candidates = (
        getattr(getattr(env, "simulator", None), "config", None),
        getattr(
            getattr(env, "env_config", None) or getattr(env, "config", None), "sim_config", None
        ),
    )
    for sim_config in candidates:
        value = _finite_or_none(getattr(sim_config, "time_per_step_in_secs", None))
        if value is not None and value > 0.0:
            return float(value)
    return None


@dataclass(frozen=True)
class HybridRuleCandidate:
    """Candidate unicycle command with an optional planned rollout sequence."""

    linear: float
    angular: float
    source: str
    rollout_sequence: tuple[tuple[float, float, float], ...] = ()


@dataclass(frozen=True)
class _ObstacleClearanceContext:
    """Per-plan static-obstacle clearance lookup."""

    observation_id: int
    grid: np.ndarray
    meta: dict[str, Any]
    channel: int
    resolution: float
    clearance_cells: np.ndarray | None


@dataclass(frozen=True)
class _ContinuousStaticContext:
    """Environment-backed continuous static-obstacle collision surface."""

    width: float
    height: float
    obstacle_segments: np.ndarray
    swept_geometry: Any = None


@dataclass
class HybridRuleLocalPlannerConfig:
    """Manual constants for ``hybrid_rule_v0_minimal``.

    Units:
    - speeds are metres/second and radians/second,
    - accelerations are metres/second^2 and radians/second^2,
    - distances are metres,
    - horizons and rollout step sizes are seconds.
    """

    planner_variant: str = "hybrid_rule_v0_minimal"
    max_linear_speed: float = 2.0
    max_angular_speed: float = 1.2
    max_linear_accel: float = 2.0
    max_linear_decel: float = 2.5
    max_angular_accel: float = 4.0
    control_period: float = 0.6
    rollout_dt: float = 0.2
    rollout_horizon: float = 1.6
    hard_collision_horizon: float = 1.2
    soft_prediction_horizon: float = 3.0
    goal_tolerance: float = 0.25
    waypoint_switch_distance: float = 0.9

    linear_samples: int = 7
    angular_samples: int = 9
    lookahead_distances: tuple[float, ...] = (0.5, 1.0, 1.5, 2.0)

    robot_radius_default: float | None = None
    pedestrian_radius_default: float = 0.3
    hard_safety_margin: float = 0.05
    static_hard_safety_margin: float = -1.0
    debug_candidate_evaluator: bool = False
    # Diagnostic ablation only: keep speed limits, forecast, rollout and soft
    # scores intact while removing collision/clearance/braking rejection.
    # False preserves the release execution path; never enable for release use.
    ablation_disable_hard_guard: bool = False
    physical_static_exclusion_enabled: bool = False
    goal_next_validity_enabled: bool = False
    desired_static_clearance: float = 0.7
    desired_dynamic_clearance: float = 0.9
    obstacle_threshold: float = 0.5
    obstacle_search_cells: int = 12
    proxemic_costmap_enabled: bool = False
    proxemic_costmap_personal_radius: float = 0.45
    proxemic_costmap_social_radius: float = 1.2
    proxemic_costmap_personal_weight: float = 1.0
    proxemic_costmap_social_weight: float = 0.35
    proxemic_costmap_velocity_elongation_factor: float = 0.0
    proxemic_costmap_max_cost: float = 10.0
    proxemic_costmap_decay_function: str = "linear"
    proxemic_costmap_weight: float = 0.0

    stop_distance_human: float = 0.5
    slow_distance_human: float = 1.0
    moderate_distance_human: float = 2.0
    very_slow_speed: float = 0.15
    moderate_speed: float = 0.6
    near_human_angular_limit_distance: float = 0.8
    near_human_max_angular_speed: float = 0.7

    # Hybrid v4 (issue #9726) speed-safety model. Only read when
    # ``planner_variant == "hybrid_rule_v4_clearance_braking"``; v3 and older
    # variants keep the centre-distance thresholds above. All ``v4_*``
    # clearances are pedestrian SURFACE clearances in metres (centre distance
    # minus robot radius minus pedestrian radius). The defaults are derived from
    # the stopping distance d(v) = v * t_r + v^2 / (2 * a_brake) + margin of the
    # benchmark differential drive (a_brake = 1.0 m/s^2, t_r = one 0.1 s step,
    # margin 0.1 m): d(very_slow_speed=0.15) = 0.126 -> stop level 0.15 m;
    # d(moderate_speed=0.6) = 0.34 -> slow level 0.35 m. Above the slow level a
    # continuous braking cap v_brake(clearance) always applies, so speeds up to
    # the drive maximum are only allowed where they can still be braked to zero.
    # The moderate level keeps v3's effective social slow zone (2.0 m centre
    # distance = 0.6 m surface clearance for the 1.0 m robot and 0.4 m
    # pedestrian radii). ``tests/planner/test_hybrid_rule_v4_clearance_braking.py``
    # asserts that each level is braking-consistent for the resolved drive.
    v4_stop_clearance_human: float = 0.15
    v4_slow_clearance_human: float = 0.35
    v4_moderate_clearance_human: float = 0.6
    # Counter-experiment. ``ahead`` lets only people at or ahead of the robot's centre, along
    # its heading, set the moderate level. Stop, slow and braking limits keep everybody.
    v4_moderate_band_people: str = "all"
    v4_braking_margin: float = 0.1
    # Reaction time for the braking cap in seconds; a negative value uses the
    # observed simulation timestep (one control step of command latency).
    v4_reaction_time: float = -1.0
    # Reject candidates after which the robot cannot brake to a stop before a
    # constant-velocity pedestrian prediction reaches contact while it still moves.
    v4_braking_check_enabled: bool = True
    # 0.1.0 experiment: replace radial present-position bands with a per-command
    # stopping tube. Credit observed pedestrian motion, never assumed yielding.
    # The guarantee is conditional on |p(t) - (p0 + v0*t)| <= error*t.
    v4_predictive_braking_enabled: bool = False
    v4_prediction_speed_error: float = 0.2

    goal_progress_weight: float = 4.0
    path_alignment_weight: float = 0.8
    speed_preference_weight: float = 0.6
    static_clearance_weight: float = 1.5
    dynamic_clearance_weight: float = 1.8
    ttc_weight: float = 0.8
    heading_smoothness_weight: float = 0.4
    velocity_smoothness_weight: float = 0.3
    control_effort_weight: float = 0.2
    deadlock_escape_weight: float = 0.0
    route_arc_progress_weight: float = 0.0
    route_guide_commitment_weight: float = 0.0
    corridor_subgoal_route_progress_weight: float = 0.0
    corridor_subgoal_centering_weight: float = 0.0
    corridor_subgoal_tangent_alignment_weight: float = 0.0
    corridor_subgoal_clearance_weight: float = 0.0
    corridor_subgoal_continuity_weight: float = 0.0
    freezing_weight: float = 0.8
    oscillation_weight: float = 0.5

    freezing_speed_threshold: float = 0.05
    goal_far_distance: float = 0.8
    oscillation_window: int = 6
    top_k_diagnostics: int = 5
    deadlock_progress_threshold: float = 0.05
    deadlock_rotation_threshold: float = 0.15
    route_guide_enabled: bool = False
    route_guide_obstacle_inflation_cells: int = 3
    route_guide_waypoint_lookahead_cells: int = 5
    route_guide_clearance_penalty_weight: float = 0.5
    corridor_subgoal_enabled: bool = False
    corridor_subgoal_speed: float = 0.25
    corridor_subgoal_turn_in_place_error: float = 0.25
    corridor_subgoal_heading_gain: float = 1.0
    corridor_subgoal_min_nearest_ped_distance: float = 1.0
    corridor_subgoal_use_continuous_static_check: bool = True
    continuous_static_clearance_enabled: bool = False
    corridor_subgoal_static_clearance_buffer: float = 0.2
    corridor_subgoal_goal_stall_progress_3s: float = 0.05
    corridor_subgoal_route_stall_progress_3s: float = 0.05
    corridor_subgoal_route_regression_1s: float = -0.05
    corridor_subgoal_min_route_remaining_distance: float = 0.5
    corridor_subgoal_max_lateral_offset: float = 0.5
    route_trace_recovery_enabled: bool = False
    route_trace_recovery_goal_stall_progress_3s: float = 0.05
    route_trace_recovery_route_stall_progress_3s: float = 0.05
    route_trace_recovery_route_regression_1s: float = -0.05
    route_trace_recovery_min_nearest_ped_distance: float = 1.0
    route_trace_recovery_min_route_remaining_distance: float = 0.5
    route_trace_recovery_hold_steps: int = 2
    recovery_enabled: bool = False
    recovery_reorient_angular_speed: float = 0.6

    # Ablation-only static-clearance escape knobs kept so the rejected
    # 2026-04-30 policy-search candidates can be reproduced. They default off
    # and are not part of the selected waypoint2 policy.
    static_clearance_escape_enabled: bool = False
    static_clearance_escape_tolerance: float = 0.05
    static_clearance_escape_max_speed: float = 0.6
    # Hybrid v4 reverse is an experimental planner selection (issue #10675).
    # The plant still owns reverse capability and speed limits.
    v4_reverse_candidates_enabled: bool = False
    # Issue #10675: minimum time v4 holds a travel direction before it may command
    # the opposite sign (stop and turn in place stay allowed). None derives it from
    # the bound plant: v/a_decel + v/a_accel at the reverse cap v, i.e. the time a
    # full direction change takes. 0 disables it. Inactive on a forward-only plant.
    reverse_direction_dwell_s: float | None = None
    static_clearance_escape_min_clearance: float = 0.5
    static_recenter_enabled: bool = False
    static_recenter_weight: float = 0.0
    static_recenter_probe_speed: float = 0.3
    static_corridor_transit_enabled: bool = False
    static_corridor_transit_initial_band: float = 0.05
    static_corridor_transit_tolerance: float = 0.05
    static_corridor_transit_min_progress_3s: float = 0.0
    static_corridor_transit_weight: float = 0.0

    # Ablation-only route-commitment bonus. It remains configurable for
    # diagnostics, but benchmark evidence rejected it due static collisions.
    route_guide_commitment_progress_threshold: float = 0.5

    # Experimental clean-room value-scorer metadata for issue #1387. The v0
    # scorer uses the existing Robot SF candidate lattice and hand-auditable
    # linear score terms; it does not import upstream Tentabot code, data, or
    # weights.
    value_scorer_profile: str = "manual_linear"
    value_scorer_training_source: str = "hand_scored_hybrid_rule_teacher"
    static_safety_gate_enabled: bool = False
    static_safety_gate_min_clearance: float = 0.55
    static_safety_gate_progress_threshold: float = 0.05
    static_safety_gate_clearance_tolerance: float = 0.02
    static_safety_gate_penalty: float = 12.0
    static_safety_gate_all_sources: bool = False

    # Issue #4164 opt-in posterior-consumption path. The channel currently
    # carries confidence, not candidate goal coordinates, so this planner
    # combines confidence with current pedestrian position/velocity only.
    goal_posterior_avoidance_enabled: bool = False
    goal_posterior_min_confidence: float = 0.55
    goal_posterior_near_distance: float = 2.5
    goal_posterior_crossing_lateral_margin: float = 0.75
    goal_posterior_yield_speed: float = 0.15
    goal_posterior_turn_rate: float = 0.55
    goal_posterior_score_bonus: float = 2.0

    # Experimental AMV synthetic-actuation scoring for issue #1807. These
    # values intentionally mirror the diagnostic profile shape used by issue
    # #1556; they are not calibrated hardware limits.
    actuation_score_enabled: bool = False
    actuation_profile_name: str = "amv-actuation-stress-v0"
    actuation_claim_scope: str = "synthetic-diagnostic-only"
    actuation_max_linear_accel: float = 2.0
    actuation_max_linear_decel: float = 2.5
    actuation_max_yaw_rate: float = 1.2
    actuation_max_angular_accel: float = 4.0
    actuation_clip_risk_weight: float = 0.0


class HybridRuleLocalPlannerAdapter(OccupancyAwarePlannerMixin):
    """Minimal deterministic hybrid-rule local planner."""

    def __init__(self, config: HybridRuleLocalPlannerConfig | None = None) -> None:
        """Initialize the planner with manual constants."""
        self.config = config or HybridRuleLocalPlannerConfig()
        if self.config.planner_variant not in _SUPPORTED_VARIANTS:
            supported = ", ".join(sorted(_SUPPORTED_VARIANTS))
            raise ValueError(
                f"Unsupported hybrid rule planner variant "
                f"'{self.config.planner_variant}'. Supported variants: {supported}."
            )
        self._v4_clearance_braking = (
            self.config.planner_variant == HYBRID_RULE_V4_CLEARANCE_BRAKING_VARIANT
        )
        if self.config.v4_moderate_band_people not in ("all", "ahead"):
            raise ValueError("v4_moderate_band_people must be all or ahead")
        if self.config.v4_moderate_band_people != "all" and not self._v4_clearance_braking:
            raise ValueError("v4_moderate_band_people requires the v4 planner")
        if self.config.ablation_disable_hard_guard and not self._v4_clearance_braking:
            raise ValueError("Hard-guard ablation is restricted to the v4 diagnostic controller.")
        if self.config.v4_predictive_braking_enabled:
            if not self._v4_clearance_braking or not self.config.v4_braking_check_enabled:
                raise ValueError("Predictive braking requires v4 and its braking check")
            error = float(self.config.v4_prediction_speed_error)
            if not np.isfinite(error) or error < 0:
                raise ValueError("Prediction speed error must be finite and non-negative")
            if not np.isfinite(float(self.config.v4_reaction_time)):
                raise ValueError("Predictive braking reaction time must be finite")
        # v4 only: drive limits start from the DifferentialDriveSettings defaults
        # and are replaced by the bound environment's robot config in bind_env.
        self._drive_limits: dict[str, Any] | None = (
            _default_drive_limits() if self._v4_clearance_braking else None
        )
        self._last_v4_speed_safety: dict[str, Any] | None = None
        self._v4_bound_timestep: float | None = None
        self._v4_state_sources: dict[str, str] = {}
        self._route_guide = (
            GridRoutePlannerAdapter(
                GridRoutePlannerConfig(
                    max_linear_speed=float(self.config.max_linear_speed),
                    max_angular_speed=float(self.config.max_angular_speed),
                    goal_tolerance=float(self.config.goal_tolerance),
                    waypoint_lookahead_cells=int(self.config.route_guide_waypoint_lookahead_cells),
                    obstacle_inflation_cells=int(self.config.route_guide_obstacle_inflation_cells),
                    clearance_penalty_weight=float(
                        self.config.route_guide_clearance_penalty_weight
                    ),
                    # The v4 diagnostic twin removes reflection-dependent grid
                    # quantization from near-line route waypoints. v3 keeps its
                    # frozen historical route-guide behavior.
                    mirror_equivariant_waypoint_snap_enabled=self._v4_clearance_braking,
                    goal_next_validity_enabled=(
                        self._v4_clearance_braking and self.config.goal_next_validity_enabled
                    ),
                )
            )
            if bool(self.config.route_guide_enabled)
            else None
        )
        self._continuous_static_context: _ContinuousStaticContext | None = None
        self.reset()

    @property
    def _proxemic_costmap_config(self) -> ProxemicCostmapConfig:
        """Return typed proxemic-layer config from planner fields."""
        return ProxemicCostmapConfig(
            enabled=bool(self.config.proxemic_costmap_enabled),
            personal_radius=float(self.config.proxemic_costmap_personal_radius),
            social_radius=float(self.config.proxemic_costmap_social_radius),
            personal_weight=float(self.config.proxemic_costmap_personal_weight),
            social_weight=float(self.config.proxemic_costmap_social_weight),
            velocity_elongation_factor=float(
                self.config.proxemic_costmap_velocity_elongation_factor
            ),
            max_cost=float(self.config.proxemic_costmap_max_cost),
            decay_function=str(self.config.proxemic_costmap_decay_function),
        )

    def _proxemic_costmap_metadata(self) -> dict[str, Any]:
        """Return episode metadata for the opt-in proxemic soft-cost layer."""
        config = self._proxemic_costmap_config
        return {
            "enabled": bool(config.enabled),
            "status": "ok" if config.enabled else "disabled",
            "config_hash": proxemic_config_hash(config),
            "weight": float(self.config.proxemic_costmap_weight),
            "soft_cost_only": True,
            "fallback_or_degraded": False,
        }

    def bind_env(self, env: Any) -> None:
        """Bind environment obstacle geometry for continuous static-collision checks.

        Hybrid v4 additionally reads the robot drive's acceleration, braking and
        speed limits here, so rollouts and braking checks use the real drive.
        """
        self._bind_input_version(env)
        # Older standalone configs use robot_radius_default only without an environment.
        self._bound_robot_radius = bind_robot_radius(env)
        if self.config.v4_predictive_braking_enabled and not isinstance(
            _bound_robot_config(env), DifferentialDriveSettings
        ):
            raise ValueError("Predictive braking requires a bound differential-drive robot")
        if self._v4_clearance_braking:
            self._drive_limits = _resolve_drive_limits(env)
            self._v4_bound_timestep = _bound_timestep(env)
        simulator = getattr(env, "simulator", None)
        map_def = getattr(simulator, "map_def", None)
        get_obstacle_lines = getattr(simulator, "get_obstacle_lines", None)
        if map_def is None or not callable(get_obstacle_lines):
            self._continuous_static_context = None
            return
        try:
            width = float(map_def.width)
            height = float(map_def.height)
            obstacle_segments = np.asarray(get_obstacle_lines(), dtype=float).reshape(-1, 4)
        except (AttributeError, TypeError, ValueError):
            self._continuous_static_context = None
            return
        if width <= 0.0 or height <= 0.0 or not np.isfinite(width) or not np.isfinite(height):
            self._continuous_static_context = None
            return
        self._continuous_static_context = _ContinuousStaticContext(
            width=width,
            height=height,
            obstacle_segments=obstacle_segments,
            swept_geometry=(
                StaticObstacleClearance(obstacle_segments.reshape(-1, 2, 2), [])
                if (self._v4_clearance_braking and self.config.physical_static_exclusion_enabled)
                or (not self._frozen_inputs and obstacle_segments.size)
                else None
            ),
        )

    def reset(self, *, seed: int | None = None) -> None:
        """Clear per-episode deterministic state.

        ``seed`` is accepted for map-runner compatibility; the planner does not
        use randomness.
        """
        _ = seed
        self._step_index = 0
        self._last_command = (0.0, 0.0)
        self._recent_commands: deque[tuple[float, float]] = deque(
            maxlen=max(int(self.config.oscillation_window), 2)
        )
        self._progress_history: deque[tuple[float, float]] = deque(maxlen=256)
        self._route_distance_history: deque[tuple[float, float]] = deque(maxlen=256)
        self._progress_target: np.ndarray | None = None
        self._stall_record_short = False
        self._route_trace_recovery_hold_remaining = 0
        self._selected_source_counts: Counter[str] = Counter()
        self._rejection_counts: Counter[str] = Counter()
        self._unavailable_counts: Counter[str] = Counter()
        self._fallback_count = 0
        self._protective_stop_count = 0
        self._moderate_band_released_steps = 0
        self._moderate_band_binding_steps = 0
        self._moderate_band_first_binding: int | None = None
        self._guard_first_step: int | None = None
        self._braking_first_step: int | None = None
        self._escape_steps = 0
        self._escape_first_step: int | None = None
        self._last_decision: dict[str, Any] | None = None
        self._candidate_evaluator_debug: dict[str, Any] | None = None
        self._clearance_context: _ObstacleClearanceContext | None = None
        # v4 only: the drive integrates angular acceleration, so v4 tracks the
        # angular speed it expects the robot to have from its own commands.
        self._v4_angular_estimate = 0.0
        self._v4_last_dt = float(self.config.rollout_dt)
        # v4 reverse hysteresis (issue #10675): committed travel sign and its age.
        self._v4_travel_sign = 0
        self._v4_travel_sign_age_s = 0.0
        self._v4_dwell_filtered_count = 0

    def _robot_radius(self, observation: dict[str, Any], robot_state: dict[str, Any]) -> float:
        """Read the bound radius, or require geometry for standalone planning.

        Returns:
            Robot collision radius in metres.
        """
        bound_radius = getattr(self, "_bound_robot_radius", None)
        raw_radius = (
            robot_state.get("radius") if "robot" in observation else observation.get("robot_radius")
        )
        if bound_radius is not None:
            return bound_radius
        if raw_radius is not None:
            return require_robot_radius(np.asarray(raw_radius).item())
        return require_robot_radius(self.config.robot_radius_default)

    def _extract_state(self, observation: dict[str, Any]) -> dict[str, Any]:
        """Extract the structured planner state from map-runner observations.

        Returns:
            dict[str, Any]: Robot, goal, pedestrian, and timing state.
        """
        robot_state, goal_state, ped_state = self._socnav_fields(observation)
        robot_pos = self._as_1d_float(robot_state.get("position", [0.0, 0.0]), pad=2)[:2]
        heading = float(self._as_1d_float(robot_state.get("heading", [0.0]), pad=1)[0])
        current_speed = float(self._as_1d_float(robot_state.get("speed", [0.0]), pad=1)[0])
        robot_radius = self._robot_radius(observation, robot_state)

        goal_current = self._as_1d_float(goal_state.get("current", [0.0, 0.0]), pad=2)[:2]
        goal_next = self._as_1d_float(goal_state.get("next", goal_current), pad=2)[:2]
        current_dist = float(np.linalg.norm(goal_current - robot_pos))
        next_dist = float(np.linalg.norm(goal_next - robot_pos))
        if (
            self._v4_clearance_braking
            and self.config.goal_next_validity_enabled
            and not bool(self._as_1d_float(goal_state.get("next_valid", [1]), pad=1)[0])
        ):
            # SocNav encodes an absent terminal successor as [0, 0], in world
            # coordinates. Distance from the robot does not establish validity.
            next_dist = 0.0
        if next_dist > 1e-6 and current_dist <= float(self.config.waypoint_switch_distance):
            goal = goal_next
        else:
            goal = goal_current

        ped_pos = np.asarray(
            [] if ped_state.get("positions") is None else ped_state.get("positions"),
            dtype=float,
        )
        ped_vel = np.asarray(
            [] if ped_state.get("velocities") is None else ped_state.get("velocities"),
            dtype=float,
        )
        if ped_pos.ndim == 1 and ped_pos.size % 2 == 0:
            ped_pos = ped_pos.reshape(-1, 2)
        if ped_vel.ndim == 1 and ped_vel.size % 2 == 0:
            ped_vel = ped_vel.reshape(-1, 2)
        if ped_pos.ndim != 2 or ped_pos.shape[-1] != 2:
            ped_pos = np.zeros((0, 2), dtype=float)
        count_arr = self._as_1d_float(ped_state.get("count", [ped_pos.shape[0]]), pad=1)
        ped_count = max(0, min(int(count_arr[0]), ped_pos.shape[0]))
        ped_pos = ped_pos[:ped_count]
        if ped_vel.ndim != 2 or ped_vel.shape[-1] != 2:
            ped_vel = np.zeros_like(ped_pos)
        else:
            if ped_vel.shape[0] < ped_count:
                ped_vel = np.pad(
                    ped_vel,
                    ((0, ped_count - ped_vel.shape[0]), (0, 0)),
                    constant_values=0.0,
                )
            ped_vel = ped_vel[:ped_count]
        if "robot" in observation or (
            self._v4_clearance_braking and "robot_position" in observation
        ):
            # v4 also rotates the flat map-runner observation (issue #9726
            # review); the v3 path keeps its historical behaviour (#9752).
            ped_vel = _ego_velocity_to_world(ped_vel, heading)
        ped_radius = float(
            self._as_1d_float(
                ped_state.get("radius", [self.config.pedestrian_radius_default]),
                pad=1,
                default=self.config.pedestrian_radius_default,
            )[0]
        )

        sim = observation.get("sim") if isinstance(observation.get("sim"), dict) else {}
        dt_raw = sim.get("timestep", observation.get("dt", self.config.rollout_dt))
        dt = float(self._as_1d_float(dt_raw, pad=1, default=self.config.rollout_dt)[0])
        dt = max(dt, 1e-3)
        if self._v4_clearance_braking:
            dt, robot_radius, ped_radius = self._v4_state_overrides(
                observation, sim, dt, robot_radius, ped_radius
            )

        return {
            "robot_pos": robot_pos,
            "heading": heading,
            "current_speed": current_speed,
            "goal": goal,
            "ped_pos": ped_pos,
            "ped_vel": ped_vel,
            "robot_radius": robot_radius,
            "ped_radius": ped_radius,
            "dt": dt,
            "observation": observation,
        }

    def _v4_state_overrides(
        self,
        observation: dict[str, Any],
        sim: dict[str, Any],
        dt: float,
        robot_radius: float,
        ped_radius: float,
    ) -> tuple[float, float, float]:
        """Resolve v4 step time and radii, recording where each value came from.

        The flat map-runner observation carries ``sim_timestep`` rather than a
        nested ``sim`` block; the v3 path falls back to ``rollout_dt`` there.
        The pedestrian radius retains its existing default when the observation omits it.

        Returns:
            tuple[float, float, float]: Step time, robot radius, pedestrian radius.
        """
        sources: dict[str, str] = {}
        timestep = None
        for source, raw in (
            ("observation.sim.timestep", sim.get("timestep")),
            ("observation.sim_timestep", observation.get("sim_timestep")),
            ("observation.dt", observation.get("dt")),
        ):
            if raw is None:
                continue
            value = _finite_or_none(self._as_1d_float(raw, pad=1, default=float("nan"))[0])
            if value is not None and value > 0.0:
                timestep, sources["dt"] = value, source
                break
        if timestep is None and self._v4_bound_timestep is not None:
            timestep, sources["dt"] = self._v4_bound_timestep, "env.sim_config"
        if timestep is None:
            timestep, sources["dt"] = float(dt), "config.rollout_dt_fallback"
        flat = "robot" not in observation
        robot_block = observation.get("robot") or {}
        robot_field = "observation.robot_radius" if flat else "observation.robot.radius"
        observed = observation.get("robot_radius") if flat else robot_block.get("radius")
        if getattr(self, "_bound_robot_radius", None) is not None:
            sources["robot_radius"] = "env.robot_config"
        else:
            sources["robot_radius"] = (
                robot_field if observed is not None else "config.robot_radius_default"
            )
        ped_key = "pedestrians_radius" if flat else None
        if flat:
            if observation.get(ped_key) is None or ped_radius <= 0.0:
                ped_radius = float(self.config.pedestrian_radius_default)
                sources["ped_radius"] = "config.pedestrian_radius_default"
            else:
                sources["ped_radius"] = "observation.pedestrians_radius"
        else:
            ped_block = observation.get("pedestrians") or {}
            sources["ped_radius"] = (
                "observation.pedestrians.radius"
                if isinstance(ped_block, dict) and ped_block.get("radius") is not None
                else "config.pedestrian_radius_default"
            )
        self._v4_state_sources = sources
        return max(float(timestep), 1e-3), float(robot_radius), float(ped_radius)

    def _nearest_ped_distance(self, robot_pos: np.ndarray, ped_pos: np.ndarray) -> float:
        """Return nearest pedestrian distance in metres."""
        if ped_pos.size == 0:
            return float("inf")
        return float(np.min(np.linalg.norm(ped_pos - robot_pos[None, :], axis=1)))

    def _human_speed_cap(self, nearest_ped: float) -> float:
        """Apply documented distance-based speed caps around humans.

        Returns:
            float: Maximum allowed linear speed for the current crowd proximity.
        """
        if nearest_ped < float(self.config.stop_distance_human):
            return min(float(self.config.very_slow_speed), float(self.config.max_linear_speed))
        if nearest_ped < float(self.config.slow_distance_human):
            return min(float(self.config.very_slow_speed), float(self.config.max_linear_speed))
        if nearest_ped < float(self.config.moderate_distance_human):
            return min(float(self.config.moderate_speed), float(self.config.max_linear_speed))
        return float(self.config.max_linear_speed)

    # ------------------------------------------------------------------
    # Hybrid v4 (issue #9726): clearance- and braking-consistent speed model.
    # ------------------------------------------------------------------
    def _v4_drive_limits(self) -> dict[str, Any]:
        """Return the resolved drive limits (v4 only)."""
        if self._drive_limits is None:
            self._drive_limits = _default_drive_limits()
        return self._drive_limits

    def _v4_effective_max_speed(self) -> float:
        """Return the planner speed ceiling clipped to the drive's maximum speed."""
        return min(
            float(self.config.max_linear_speed),
            float(self._v4_drive_limits()["max_linear_speed"]),
        )

    def _max_angular_speed(self) -> float:
        """Return the planner turn-rate ceiling (v4: clipped to the drive's limit)."""
        if self._v4_clearance_braking:
            return min(
                float(self.config.max_angular_speed),
                float(self._v4_drive_limits()["max_angular_speed"]),
            )
        return float(self.config.max_angular_speed)

    def _max_angular_accel(self) -> float:
        """Return the angular acceleration limit (v4: the drive's limit)."""
        if self._v4_clearance_braking:
            return float(self._v4_drive_limits()["max_angular_accel"])
        return float(self.config.max_angular_accel)

    def _v4_step_angular(self, target: float, current: float, dt: float) -> float:
        """Return the angular speed the drive reaches after one step toward ``target``."""
        limit = self._max_angular_speed()
        delta = self._max_angular_accel() * float(dt)
        value = float(np.clip(float(target), float(current) - delta, float(current) + delta))
        return float(np.clip(value, -limit, limit))

    def _v4_reaction_time(self, dt: float) -> float:
        """Return the braking-cap reaction time in seconds."""
        configured = float(self.config.v4_reaction_time)
        return configured if configured >= 0.0 else max(float(dt), 0.0)

    @staticmethod
    def _v4_surface_clearances(state: dict[str, Any]) -> np.ndarray:
        """Return pedestrian surface clearances (centre distance minus both radii).

        Returns:
            np.ndarray: One surface clearance per pedestrian in metres.
        """
        ped_pos = state["ped_pos"]
        if ped_pos.size == 0:
            return np.zeros(0, dtype=float)
        centre = np.linalg.norm(ped_pos - state["robot_pos"][None, :], axis=1)
        return centre - float(state["robot_radius"]) - float(state["ped_radius"])

    def _v4_moderate_band_applies(self, state: dict[str, Any], clearances: np.ndarray) -> bool:
        """Return whether a person who counts for the moderate level is near enough for it."""
        if self.config.v4_moderate_band_people == "all":
            return True
        heading = float(state["heading"])
        offset = state["ped_pos"] - state["robot_pos"][None, :]
        ahead = offset @ np.array([np.cos(heading), np.sin(heading)]) >= 0.0
        limit = float(self.config.v4_moderate_clearance_human)
        return bool(np.any(ahead & (clearances < limit)))

    def _v4_human_speed_cap(self, state: dict[str, Any]) -> float:
        """Return the v4 speed cap from surface clearance and braking distance.

        Levels (surface clearance ``c``): below ``v4_stop_clearance_human`` the
        linear cap is zero (rotation only); below ``v4_slow_clearance_human`` it
        is ``very_slow_speed``; below ``v4_moderate_clearance_human`` it is
        ``moderate_speed``. On every level the cap is also bounded by
        :func:`braking_speed_limit` of ``c - v4_braking_margin`` with the drive's
        braking deceleration, so the robot never exceeds a speed it could not
        stop from before reaching the nearest pedestrian's current position.
        The opt-in predictive model instead admits speeds up to the drive ceiling
        and certifies each direction independently in the stopping check.

        Returns:
            float: Maximum allowed linear speed for the current crowd proximity.
        """
        limits = self._v4_drive_limits()
        max_speed = self._v4_effective_max_speed()
        reaction = self._v4_reaction_time(float(state["dt"]))
        clearances = self._v4_surface_clearances(state)
        if self.config.v4_predictive_braking_enabled and clearances.size:
            # This ceiling only admits commands to evaluation. Every candidate
            # must pass the complete stopping tube below, including commands
            # whose direction is unrelated to the nearest pedestrian.
            self._last_v4_speed_safety = {
                "model": "predictive_stopping_tube_v1",
                "min_surface_clearance": float(np.min(clearances)),
                "level": "candidate_stopping_check",
                "speed_cap": max_speed,
                "prediction_speed_error": float(self.config.v4_prediction_speed_error),
                "reaction_time": reaction,
            }
            return max_speed
        if clearances.size == 0:
            min_clearance = float("inf")
            braking_cap = float("inf")
            level = "free"
            band_cap = max_speed
        else:
            min_clearance = float(np.min(clearances))
            braking_cap = braking_speed_limit(
                min_clearance - float(self.config.v4_braking_margin),
                float(limits["max_linear_decel"]),
                reaction,
            )
            if min_clearance < float(self.config.v4_stop_clearance_human):
                level, band_cap = "stop", 0.0
            elif min_clearance < float(self.config.v4_slow_clearance_human):
                level, band_cap = "slow", float(self.config.very_slow_speed)
            elif min_clearance < float(self.config.v4_moderate_clearance_human):
                if self._v4_moderate_band_applies(state, clearances):
                    level, band_cap = "moderate", float(self.config.moderate_speed)
                else:
                    level, band_cap = "braking", max_speed
                    self._moderate_band_released_steps += 1
            else:
                level, band_cap = "braking", max_speed
        if level == "moderate" and band_cap < min(max_speed, braking_cap):
            # The 0.6 m/s limit is the one that holds: tighter than braking and top speed.
            if self._moderate_band_first_binding is None:
                self._moderate_band_first_binding = self._step_index
            self._moderate_band_binding_steps += 1
        cap = max(min(max_speed, band_cap, braking_cap), 0.0)
        self._last_v4_speed_safety = {
            "model": HYBRID_RULE_V4_CLEARANCE_BRAKING_VARIANT,
            "min_surface_clearance": _finite_or_none(min_clearance),
            "level": level,
            "band_cap": float(band_cap),
            "braking_cap": _finite_or_none(braking_cap),
            "speed_cap": float(cap),
            "reaction_time": float(reaction),
        }
        return float(cap)

    def _v4_realized_rollout_commands(
        self,
        rollout_commands: list[tuple[float, float]],
        *,
        current_speed: float,
        dt: float,
        current_angular: float | None = None,
    ) -> list[tuple[float, float]]:
        """Replace commanded rollout speeds by the speeds the drive can realize.

        Starting from the measured speed, each rollout step moves the linear
        speed toward its command by at most ``max_linear_accel * dt`` (speeding
        up) or ``max_linear_decel * dt`` (braking). The angular rate likewise
        moves from the expected current turn rate by at most
        ``max_angular_accel * dt`` and never exceeds the drive's turn-rate limit.

        Returns:
            list[tuple[float, float]]: Realized linear speed and angular rate.
        """
        limits = self._v4_drive_limits()
        accel_step = float(limits["max_linear_accel"]) * float(dt)
        decel_step = float(limits["max_linear_decel"]) * float(dt)
        max_speed = self._v4_effective_max_speed()
        speed = float(np.clip(float(current_speed), self._min_linear_speed(max_speed), max_speed))
        angular_speed = float(
            self._v4_angular_estimate if current_angular is None else current_angular
        )
        realized: list[tuple[float, float]] = []
        for linear, angular in rollout_commands:
            speed = float(np.clip(float(linear), speed - decel_step, speed + accel_step))
            speed = float(np.clip(speed, self._min_linear_speed(max_speed), max_speed))
            angular_speed = self._v4_step_angular(float(angular), angular_speed, float(dt))
            realized.append((speed, angular_speed))
        return realized

    def _v4_braking_rejection(
        self,
        *,
        candidate: HybridRuleCandidate,
        state: dict[str, Any],
        collision_radius: float,
    ) -> dict[str, Any] | None:
        """Reject a candidate after which the robot cannot brake before contact.

        The robot executes the candidate for one control step (the observed
        simulation timestep, with the drive's linear and angular acceleration
        limits) and then brakes at the drive's deceleration until it stops,
        while its turn rate decays at the drive's angular limit. Pedestrians follow a
        constant-velocity prediction over the whole stopping time. A candidate
        is rejected when a pedestrian comes within ``collision_radius`` and
        closer than it is now while the robot is still moving; contact with an
        already stopped robot is not something braking can prevent.

        Returns:
            dict[str, Any] | None: Rejection diagnostics, or ``None`` when feasible.
        """
        ped_pos = state["ped_pos"]
        if self.config.v4_predictive_braking_enabled:
            return self._v4_predictive_braking_rejection(candidate, state, collision_radius)
        if ped_pos.size == 0:
            return None
        ped_vel = state["ped_vel"]
        limits = self._v4_drive_limits()
        step = max(float(state["dt"]), 1e-3)
        decel = max(float(limits["max_linear_decel"]), _EPS)
        accel = float(limits["max_linear_accel"])
        max_speed = self._v4_effective_max_speed()
        current_speed = float(
            np.clip(float(state["current_speed"]), self._min_linear_speed(max_speed), max_speed)
        )
        speed = float(
            np.clip(
                float(candidate.linear),
                current_speed - decel * step,
                current_speed + accel * step,
            )
        )
        speed = float(np.clip(speed, self._min_linear_speed(max_speed), max_speed))
        moving_threshold = max(float(self.config.freezing_speed_threshold), 0.0)
        robot_pos = np.array(state["robot_pos"], dtype=float)
        heading = float(state["heading"])
        start_distances = np.linalg.norm(ped_pos - robot_pos[None, :], axis=1)
        braking_peak = max_speed
        braking_authority = decel
        if self._min_linear_speed(max_speed) < 0.0:
            braking_peak = max(max_speed, abs(self._min_linear_speed(max_speed)))
            braking_authority = min(accel, decel)
        max_steps = int(np.ceil(braking_peak / (braking_authority * step))) + 2
        elapsed = 0.0
        angular_speed = float(self._v4_angular_estimate)
        for step_idx in range(max_steps):
            if abs(speed) <= moving_threshold:
                return None
            # Commit step: turn toward the candidate's rate; braking tail: the
            # drive is commanded to zero turn rate and decays at its limit.
            target_angular = float(candidate.angular) if step_idx == 0 else 0.0
            angular_speed = self._v4_step_angular(target_angular, angular_speed, step)
            heading = _wrap_angle(heading + angular_speed * step)
            robot_pos = robot_pos + speed * step * np.array(
                [np.cos(heading), np.sin(heading)], dtype=float
            )
            elapsed += step
            distances = np.linalg.norm(ped_pos + ped_vel * elapsed - robot_pos[None, :], axis=1)
            violating = (distances <= collision_radius) & (distances < start_distances - _EPS)
            if np.any(violating):
                return {
                    "accepted": False,
                    "reason": "braking_infeasible",
                    "candidate": candidate,
                    "min_dynamic_clearance": float(np.min(distances[violating])),
                    "collision_radius": float(collision_radius),
                    "time": float(elapsed),
                }
            speed = (
                max(0.0, speed - decel * step) if speed >= 0.0 else min(0.0, speed + accel * step)
            )
        return None

    def _v4_predictive_braking_rejection(
        self, candidate: HybridRuleCandidate, state: dict[str, Any], collision_radius: float
    ) -> dict[str, Any] | None:
        """Certify separation through a drive-realizable reaction and full stop.

        Pedestrian centres follow the observed world-frame velocity with a
        reachable error disk of radius ``v4_prediction_speed_error * t``.
        For every interval, minimize relative chord separation analytically
        and subtract the disk at the interval end. The differential drive's
        midpoint odometry is used, with a conservative turning allowance
        ``distance * abs(turn) / 2`` and acceleration interpolation allowance
        ``abs(delta_speed) * dt / 8``. The triangle inequality then guarantees
        centre separation strictly above ``collision_radius`` through stopping,
        provided the pedestrian stays inside its tube and drive limits hold.

        No simulator-wide acceleration bound is assumed. This is a conditional
        prediction guarantee, not a guarantee that pedestrians will yield or
        cannot subsequently walk into a stopped robot. Current overlap fails
        closed; the legacy decreasing-distance exception is not used.

        Returns:
            Rejection diagnostics, or None when the full stopping tube is clear.
        """
        pedestrians = state["ped_pos"]
        if pedestrians.size == 0:
            return None
        collision_radius = max(
            collision_radius,
            float(state["robot_radius"])
            + float(state["ped_radius"])
            + float(self.config.v4_braking_margin),
        )
        limits = self._v4_drive_limits()
        dt = max(float(state["dt"]), 1e-3)
        reaction_steps = max(1, int(np.ceil(self._v4_reaction_time(dt) / dt)))
        decel = max(float(limits["max_linear_decel"]), _EPS)
        accel = max(float(limits["max_linear_accel"]), _EPS)
        maximum = self._v4_effective_max_speed()
        minimum = self._min_linear_speed(maximum)
        speed = float(state["current_speed"])
        robot_fields, _, _ = self._socnav_fields(state.get("observation", {}))
        angular = float(
            self._as_1d_float(
                robot_fields.get("angular_velocity", [self._v4_angular_estimate]), pad=1
            )[0]
        )
        pos = np.array(state["robot_pos"], dtype=float)
        heading = float(state["heading"])
        braking_peak = max(maximum, abs(minimum), abs(speed))
        count = reaction_steps + int(np.ceil(braking_peak / (min(accel, decel) * dt))) + 1
        error = float(self.config.v4_prediction_speed_error)
        positions = [pos.copy()]
        paddings = []
        for i in range(count):
            target = float(candidate.linear) if i < reaction_steps else 0.0
            next_speed = float(np.clip(target, speed - decel * dt, speed + accel * dt))
            next_speed = float(np.clip(next_speed, minimum, maximum))
            next_angular = self._v4_step_angular(
                float(candidate.angular) if i < reaction_steps else 0.0, angular, dt
            )
            turn = 0.5 * (angular + next_angular) * dt
            distance = 0.5 * (speed + next_speed) * dt
            end = pos + distance * np.array(
                [np.cos(heading + turn / 2), np.sin(heading + turn / 2)]
            )
            padding = abs(distance * turn) / 2 + abs(next_speed - speed) * dt / 8
            positions.append(end.copy())
            paddings.append(padding)
            pos, heading, speed, angular = (
                end,
                _wrap_angle(heading + turn),
                next_speed,
                next_angular,
            )
            if i >= reaction_steps and abs(speed) <= _EPS:
                break
        else:
            raise RuntimeError("Predictive stopping check did not reach zero speed")
        # Batch all time intervals and pedestrians; no sampling of closest approach.
        nodes = np.asarray(positions)
        times = np.arange(len(paddings)) * dt
        relative_start = (
            pedestrians[None, :, :]
            + times[:, None, None] * state["ped_vel"][None, :, :]
            - nodes[:-1, None, :]
        )
        relative_delta = state["ped_vel"][None, :, :] * dt - np.diff(nodes, axis=0)[:, None, :]
        squared = np.sum(relative_delta * relative_delta, axis=2)
        fractions = np.clip(
            -np.sum(relative_start * relative_delta, axis=2) / np.where(squared > 0, squared, 1),
            0,
            1,
        )
        separation = np.linalg.norm(relative_start + fractions[:, :, None] * relative_delta, axis=2)
        lower = np.min(separation, axis=1) - error * (times + dt) - np.asarray(paddings)
        violating = np.flatnonzero(~np.isfinite(lower) | (lower <= collision_radius))
        if violating.size:
            index = int(violating[0])
            return {
                "accepted": False,
                "reason": "braking_infeasible",
                "candidate": candidate,
                "min_dynamic_clearance": float(lower[index]),
                "collision_radius": float(collision_radius),
                "time": float(times[index] + dt),
                "prediction_speed_error": error,
                "model": "predictive_stopping_tube_v1",
            }
        return None

    def _v4_wall_stopping_rejection(
        self, candidate: HybridRuleCandidate, state: dict[str, Any]
    ) -> dict[str, Any] | None:
        """Check the committed interval and complete braking tail against map walls.

        Uses trapezoidal speed, midpoint heading and a conservative arc-to-chord
        bound: sagitta <= arc_length * abs(turn_angle) / 8. No pedestrian
        prediction or finite collision horizon truncates this physical stop check.

        Returns:
            Rejection evidence for a wall in the stopping sweep, otherwise None.
        """
        context = self._continuous_static_context
        if not self.config.physical_static_exclusion_enabled or context is None:
            return None
        geometry = context.swept_geometry
        if geometry is None:
            return None
        limits = self._v4_drive_limits()
        dt = max(float(state["dt"]), 1e-3)
        radius = float(state["robot_radius"])
        pos = np.array(state["robot_pos"], dtype=float)
        heading = float(state["heading"])
        maximum = self._v4_effective_max_speed()
        minimum = self._min_linear_speed(maximum)
        speed = float(np.clip(float(state["current_speed"]), minimum, maximum))
        robot_fields, _, _ = self._socnav_fields(state["observation"])
        angular = float(
            self._as_1d_float(
                robot_fields.get("angular_velocity", [self._v4_angular_estimate]), pad=1
            )[0]
        )
        decel = max(float(limits["max_linear_decel"]), _EPS)
        accel = max(float(limits["max_linear_accel"]), _EPS)
        count = int(np.ceil(max(abs(speed), maximum, abs(minimum)) / (min(accel, decel) * dt))) + 2
        for i in range(count):
            next_speed = (
                max(0.0, speed - decel * dt) if speed >= 0.0 else min(0.0, speed + accel * dt)
            )
            if i == 0:
                next_speed = float(
                    np.clip(candidate.linear, speed - decel * dt, speed + accel * dt)
                )
                next_speed = float(np.clip(next_speed, minimum, maximum))
            next_angular = self._v4_step_angular(candidate.angular if i == 0 else 0, angular, dt)
            turn = 0.5 * (angular + next_angular) * dt
            signed_distance = 0.5 * (speed + next_speed) * dt
            distance = abs(signed_distance)
            travel_heading = heading + turn / 2 + (np.pi if signed_distance < 0.0 else 0.0)
            end = pos + distance * np.array([np.cos(travel_heading), np.sin(travel_heading)])
            padding = abs(distance * turn) / 8.0
            if geometry.clearance(end, radius + padding, pos) <= 0:
                return {
                    "accepted": False,
                    "reason": "wall_braking_infeasible",
                    "candidate": candidate,
                    "hard_static_clearance": radius,
                    "continuous_static_collision": True,
                    "arc_padding_m": padding,
                    "time": (i + 1) * dt,
                }
            pos, heading, speed, angular = (
                end,
                _wrap_angle(heading + turn),
                next_speed,
                next_angular,
            )
            if abs(speed) <= _EPS:
                return None
        return None

    def _v4_reverse_dwell_s(self) -> float:
        """Return the direction dwell time; 0 when reverse is off or not v4.

        Derived from the plant unless configured: a direction change at the
        reverse cap v takes v/a_decel to stop and v/a_accel to restart, so a new
        reversal may not begin before the previous one could reach its cap.

        Returns:
            Dwell time in seconds.
        """
        if not self._v4_clearance_braking:
            return 0.0
        reverse_cap = -self._min_linear_speed(self._v4_effective_max_speed())
        if reverse_cap <= 0.0:
            return 0.0
        if self.config.reverse_direction_dwell_s is not None:
            return max(float(self.config.reverse_direction_dwell_s), 0.0)
        limits = self._v4_drive_limits()
        return reverse_cap / float(limits["max_linear_decel"]) + reverse_cap / float(
            limits["max_linear_accel"]
        )

    def _v4_apply_direction_dwell(self, accepted: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Drop safe candidates that would reverse the travel sign inside the dwell time.

        Stop and turn-in-place candidates always remain, so the hysteresis can
        delay a direction change but never removes the option to brake. If only
        opposite-sign candidates passed the safety filters, they are kept.

        Returns:
            Accepted candidates allowed by the direction dwell.
        """
        dwell = self._v4_reverse_dwell_s()
        if dwell <= 0.0 or self._v4_travel_sign == 0 or self._v4_travel_sign_age_s >= dwell:
            return accepted
        kept = [
            item
            for item in accepted
            if float(item["candidate"].linear) * self._v4_travel_sign >= -_EPS
        ]
        if not kept:
            return accepted
        self._v4_dwell_filtered_count += len(accepted) - len(kept)
        return kept

    def _v4_update_travel_sign(self, linear: float) -> None:
        """Advance the committed travel sign with the selected linear command."""
        sign = 1 if linear > _EPS else -1 if linear < -_EPS else 0
        if sign not in (0, self._v4_travel_sign):
            self._v4_travel_sign = sign
            self._v4_travel_sign_age_s = 0.0
        else:
            self._v4_travel_sign_age_s += float(self._v4_last_dt)

    def _min_linear_speed(self, speed_cap: float) -> float:
        """Return the opt-in reverse bound, restricted by the current safety cap."""
        if not (self._v4_clearance_braking and self.config.v4_reverse_candidates_enabled):
            return 0.0
        return max(
            float(self._v4_drive_limits().get("min_linear_speed", 0.0)), -max(speed_cap, 0.0)
        )

    def _dynamic_window(
        self, current_speed: float, speed_cap: float
    ) -> tuple[float, float, float, float]:
        """Return feasible linear and angular bounds for the current control period."""
        period = max(float(self.config.control_period), 1e-3)
        if self._v4_clearance_braking:
            limits = self._v4_drive_limits()
            linear_decel = float(limits["max_linear_decel"])
            linear_accel = float(limits["max_linear_accel"])
        else:
            linear_decel = float(self.config.max_linear_decel)
            linear_accel = float(self.config.max_linear_accel)
        v_min = max(self._min_linear_speed(speed_cap), float(current_speed) - linear_decel * period)
        v_max = min(
            float(speed_cap),
            float(current_speed) + linear_accel * period,
        )
        v_min = min(v_min, v_max)
        # V4 rollout prediction starts from the last realized drive rate. Keep
        # its reachable command window anchored to that same state; the frozen
        # v3 path remains anchored to the previous command as before.
        last_w = (
            float(self._v4_angular_estimate)
            if self._v4_clearance_braking
            else float(self._last_command[1])
        )
        w_delta = self._max_angular_accel() * period
        w_min = max(-self._max_angular_speed(), last_w - w_delta)
        w_max = min(self._max_angular_speed(), last_w + w_delta)
        return v_min, v_max, w_min, w_max

    def _candidate_key(self, candidate: HybridRuleCandidate) -> tuple[Any, ...]:
        """Quantize a candidate command for duplicate removal.

        Returns:
            tuple[Any, ...]: Rounded command and sequence key.
        """
        rollout_key = tuple(
            (round(float(duration), 3), round(float(linear), 4), round(float(angular), 4))
            for duration, linear, angular in candidate.rollout_sequence
        )
        return round(float(candidate.linear), 4), round(float(candidate.angular), 4), rollout_key

    def _clip_rollout_sequence(
        self,
        sequence: tuple[tuple[float, float, float], ...],
        *,
        speed_cap: float,
    ) -> tuple[tuple[float, float, float], ...]:
        """Return finite, bounded rollout-sequence segments."""
        segments: list[tuple[float, float, float]] = []
        max_linear = max(min(float(speed_cap), float(self.config.max_linear_speed)), 0.0)
        max_angular = max(self._max_angular_speed(), 0.0)
        for segment in sequence:
            try:
                duration, linear, angular = segment
                duration = float(duration)
                linear = float(linear)
                angular = float(angular)
            except (TypeError, ValueError):
                continue
            if (
                not (np.isfinite(duration) and np.isfinite(linear) and np.isfinite(angular))
                or duration <= _EPS
            ):
                continue
            segments.append(
                (
                    duration,
                    float(np.clip(linear, self._min_linear_speed(speed_cap), max_linear)),
                    float(np.clip(angular, -max_angular, max_angular)),
                )
            )
        return tuple(segments)

    def _clip_candidate(
        self,
        candidate: HybridRuleCandidate,
        *,
        speed_cap: float,
    ) -> HybridRuleCandidate:
        """Return a candidate clipped to planner speed and turn-rate limits."""
        max_linear = max(min(float(speed_cap), float(self.config.max_linear_speed)), 0.0)
        max_angular = max(self._max_angular_speed(), 0.0)
        return HybridRuleCandidate(
            float(np.clip(candidate.linear, self._min_linear_speed(speed_cap), max_linear)),
            float(np.clip(candidate.angular, -max_angular, max_angular)),
            candidate.source,
            self._clip_rollout_sequence(candidate.rollout_sequence, speed_cap=speed_cap),
        )

    def _candidate_rollout_commands(
        self,
        candidate: HybridRuleCandidate,
        *,
        dt: float,
        steps: int,
    ) -> list[tuple[float, float]]:
        """Expand a candidate's rollout sequence to per-step commands.

        Returns:
            list[tuple[float, float]]: Linear/angular command for each rollout step.
        """
        if not candidate.rollout_sequence:
            return [(float(candidate.linear), float(candidate.angular)) for _ in range(steps)]

        segments = candidate.rollout_sequence
        commands: list[tuple[float, float]] = []
        segment_index = 0
        segment_end = float(segments[0][0])
        for step_idx in range(steps):
            elapsed = float(step_idx) * float(dt)
            while segment_index + 1 < len(segments) and elapsed >= segment_end - _EPS:
                segment_index += 1
                segment_end += float(segments[segment_index][0])
            _duration, linear, angular = segments[segment_index]
            commands.append((float(linear), float(angular)))
        return commands

    def _candidate_rollout_plan(
        self,
        candidate: HybridRuleCandidate,
    ) -> tuple[float, int, list[tuple[float, float]]]:
        """Return rollout integration settings and commands for a candidate.

        Returns:
            tuple[float, int, list[tuple[float, float]]]: Step size, step count,
            and per-step commands.
        """
        dt = max(float(self.config.rollout_dt), 1e-3)
        steps = max(int(np.ceil(float(self.config.rollout_horizon) / dt)), 1)
        return dt, steps, self._candidate_rollout_commands(candidate, dt=dt, steps=steps)

    @staticmethod
    def _rollout_linear_stats(rollout_commands: list[tuple[float, float]]) -> tuple[float, float]:
        """Return mean and max planned linear speed for scoring.

        Returns:
            tuple[float, float]: Mean and maximum linear speed across rollout steps.
        """
        linear_values = [command[0] for command in rollout_commands]
        return float(np.mean(linear_values)), float(np.max(np.abs(linear_values)))

    def _candidate_source_priority(self, source: str) -> int:
        """Return a source priority for preserving specialized duplicate commands."""
        return {
            "goal_posterior_yield_left": 40,
            "goal_posterior_yield_right": 40,
            "corridor_subgoal": 30,
            "route_guide": 20,
        }.get(source, 10)

    def _goal_posterior_metadata(self) -> dict[str, Any]:
        """Return issue #4164 posterior-consumption configuration metadata."""
        return {
            "enabled": bool(self.config.goal_posterior_avoidance_enabled),
            "status": "ok" if self.config.goal_posterior_avoidance_enabled else "disabled",
            "min_confidence": float(self.config.goal_posterior_min_confidence),
            "near_distance": float(self.config.goal_posterior_near_distance),
            "crossing_lateral_margin": float(self.config.goal_posterior_crossing_lateral_margin),
            "yield_speed": float(self.config.goal_posterior_yield_speed),
            "turn_rate": float(self.config.goal_posterior_turn_rate),
            "score_bonus": float(self.config.goal_posterior_score_bonus),
            "fallback_or_degraded": False,
        }

    def _planner_goal_posterior_channel(self, observation: dict[str, Any]) -> dict[str, Any] | None:
        """Return planner goal-posterior channel from observation or info wrapper."""
        channel = observation.get("planner_goal_posterior_channel")
        if isinstance(channel, dict):
            return channel
        info = observation.get("info")
        if isinstance(info, dict):
            channel = info.get("planner_goal_posterior_channel")
            if isinstance(channel, dict):
                return channel
        return None

    def _goal_posterior_signal(  # noqa: C901
        self,
        observation: dict[str, Any],
        state: dict[str, Any],
    ) -> dict[str, Any]:
        """Build a bounded crossing-risk signal from posterior metadata.

        Returns:
            Diagnostic signal consumed by candidate generation, scoring, and
            decision reports.
        """
        diagnostics: dict[str, Any] = {
            "enabled": bool(self.config.goal_posterior_avoidance_enabled),
            "consumed": False,
            "active": False,
            "blocker": None,
            "source": "planner_goal_posterior_channel",
        }
        if not bool(self.config.goal_posterior_avoidance_enabled):
            diagnostics["blocker"] = "planner_disabled"
            return diagnostics
        channel = self._planner_goal_posterior_channel(observation)
        if channel is None:
            diagnostics["blocker"] = "channel_missing"
            return diagnostics
        diagnostics["consumed"] = True
        if not bool(channel.get("enabled", False)):
            diagnostics["blocker"] = "channel_disabled"
            return diagnostics
        summaries = channel.get("pedestrian_goal_posteriors")
        if not isinstance(summaries, dict) or not summaries:
            diagnostics["blocker"] = "posterior_empty"
            return diagnostics

        ped_pos = np.asarray(state["ped_pos"], dtype=float)
        ped_vel = np.asarray(state["ped_vel"], dtype=float)
        if ped_pos.ndim != 2 or ped_pos.shape[1] != 2 or ped_pos.shape[0] == 0:
            diagnostics["blocker"] = "pedestrian_state_unavailable"
            return diagnostics
        if ped_vel.ndim != 2 or ped_vel.shape[1] != 2:
            ped_vel = np.zeros_like(ped_pos)

        robot_pos = np.asarray(state["robot_pos"], dtype=float)
        heading = float(state["heading"])
        forward = np.array([np.cos(heading), np.sin(heading)], dtype=float)
        left = np.array([-forward[1], forward[0]], dtype=float)

        candidates: list[dict[str, Any]] = []
        for index, (pedestrian_id, summary) in enumerate(summaries.items()):
            if index >= ped_pos.shape[0] or not isinstance(summary, dict):
                continue
            confidence = summary.get("top_goal_confidence")
            if not isinstance(confidence, int | float | np.integer | np.floating):
                continue
            confidence = float(confidence)
            if not np.isfinite(confidence):
                continue
            if confidence < float(self.config.goal_posterior_min_confidence):
                continue
            rel = ped_pos[index] - robot_pos
            forward_distance = float(np.dot(rel, forward))
            lateral_offset = float(np.dot(rel, left))
            ped_speed = float(np.linalg.norm(ped_vel[index])) if index < ped_vel.shape[0] else 0.0
            if forward_distance < 0.0 or forward_distance > float(
                self.config.goal_posterior_near_distance
            ):
                continue
            if abs(lateral_offset) > float(self.config.goal_posterior_crossing_lateral_margin):
                continue
            candidates.append(
                {
                    "pedestrian_index": int(index),
                    "pedestrian_id": str(summary.get("pedestrian_id", pedestrian_id)),
                    "top_goal_id": summary.get("top_goal_id"),
                    "top_goal_confidence": confidence,
                    "forward_distance": forward_distance,
                    "lateral_offset": lateral_offset,
                    "pedestrian_speed": ped_speed,
                }
            )

        if not candidates:
            diagnostics["blocker"] = "no_high_confidence_crossing_risk"
            return diagnostics
        candidates.sort(
            key=lambda item: (
                -float(item["top_goal_confidence"]),
                abs(float(item["lateral_offset"])),
                float(item["forward_distance"]),
            )
        )
        selected = candidates[0]
        turn_sign = -1.0 if float(selected["lateral_offset"]) >= 0.0 else 1.0
        diagnostics.update(
            {
                "active": True,
                "blocker": None,
                "selected": selected,
                "candidate_count": len(candidates),
                "turn_sign": turn_sign,
            }
        )
        return diagnostics

    def _goal_posterior_candidates(
        self,
        goal_posterior: dict[str, Any] | None,
        *,
        speed_cap: float,
        bounds: tuple[float, float, float, float],
    ) -> list[HybridRuleCandidate]:
        """Return posterior-aware yield candidates when crossing signal is active."""
        if not isinstance(goal_posterior, dict) or not bool(goal_posterior.get("active")):
            return []
        v_min, v_max, w_min, w_max = bounds
        turn_sign = float(goal_posterior.get("turn_sign", 1.0))
        angular = float(
            np.clip(
                turn_sign * float(self.config.goal_posterior_turn_rate),
                w_min,
                w_max,
            )
        )
        linear = float(
            np.clip(
                min(float(self.config.goal_posterior_yield_speed), float(speed_cap)),
                v_min,
                v_max,
            )
        )
        source = "goal_posterior_yield_left" if angular >= 0.0 else "goal_posterior_yield_right"
        return [HybridRuleCandidate(linear, angular, source)]

    def _goal_posterior_score_term(
        self,
        *,
        candidate: HybridRuleCandidate,
        goal_posterior: dict[str, Any] | None,
    ) -> float:
        """Return additive score term for posterior-aware candidates."""
        if not isinstance(goal_posterior, dict) or not bool(goal_posterior.get("active")):
            return 0.0
        if not candidate.source.startswith("goal_posterior_yield_"):
            return 0.0
        selected = goal_posterior.get("selected")
        confidence = 1.0
        if isinstance(selected, dict):
            raw_confidence = selected.get("top_goal_confidence", 1.0)
            if isinstance(raw_confidence, int | float | np.integer | np.floating):
                confidence = float(np.clip(float(raw_confidence), 0.0, 1.0))
        return float(self.config.goal_posterior_score_bonus) * confidence

    def _route_point(self, route_corridor: dict[str, Any] | None, key: str) -> np.ndarray | None:
        """Read one finite ``(x, y)`` point from route-corridor diagnostics.

        Returns:
            np.ndarray | None: Point array, or ``None`` when unavailable.
        """
        # Delegates to the extracted route-corridor geometry helper (issue #4987).
        return hybrid_route_corridor.route_point(route_corridor, key)

    def _route_float(self, route_corridor: dict[str, Any] | None, key: str) -> float | None:
        """Read one finite scalar from route-corridor diagnostics.

        Returns:
            float | None: Finite scalar, or ``None`` when unavailable.
        """
        # Delegates to the extracted route-corridor geometry helper (issue #4987).
        return hybrid_route_corridor.route_float(route_corridor, key)

    def _route_progress_pair(
        self, route_corridor: dict[str, Any] | None
    ) -> tuple[float, float] | None:
        """Read finite 1s and 3s route-arc progress diagnostics.

        Returns:
            tuple[float, float] | None: Progress over 1s and 3s, or ``None`` when unavailable.
        """
        # Delegates to the extracted route-corridor geometry helper (issue #4987).
        return hybrid_route_corridor.route_progress_pair(route_corridor)

    def _route_tangent_heading(self, route_corridor: dict[str, Any] | None) -> float | None:
        """Return a finite route tangent heading, deriving it from route points if needed."""
        # Delegates to the extracted route-corridor geometry helper (issue #4987).
        return hybrid_route_corridor.route_tangent_heading(route_corridor)

    @staticmethod
    def _lateral_offset_to_segment(
        point: np.ndarray,
        segment_start: np.ndarray,
        segment_stop: np.ndarray,
    ) -> float | None:
        """Return lateral distance from ``point`` to a world-space segment."""
        # Delegates to the extracted route-corridor geometry helper (issue #4987).
        return hybrid_route_corridor.lateral_offset_to_segment(point, segment_start, segment_stop)

    def _corridor_subgoal_activation(
        self,
        *,
        route_corridor: dict[str, Any] | None,
        progress_windows: dict[str, float],
        nearest_ped: float,
    ) -> dict[str, Any]:
        """Return fail-closed activation diagnostics for route-corridor subgoals."""
        diagnostics: dict[str, Any] = {
            "enabled": bool(self.config.corridor_subgoal_enabled),
            "active": False,
            "reason": "disabled",
            "candidate_count": 0,
            "nearest_pedestrian_distance": _finite_or_none(nearest_ped),
            "min_nearest_pedestrian_distance": float(
                self.config.corridor_subgoal_min_nearest_ped_distance
            ),
        }
        if not bool(self.config.corridor_subgoal_enabled):
            return diagnostics
        if self._route_guide is None:
            diagnostics["reason"] = "route_guide_disabled"
            return diagnostics
        if not isinstance(route_corridor, dict):
            diagnostics["reason"] = "missing_route_geometry"
            return diagnostics
        if nearest_ped < float(self.config.corridor_subgoal_min_nearest_ped_distance):
            diagnostics["reason"] = "near_pedestrian"
            return diagnostics
        route_remaining = self._route_float(route_corridor, "route_remaining_distance")
        diagnostics["route_remaining_distance"] = _finite_or_none(route_remaining)
        if route_remaining is None or route_remaining < float(
            self.config.corridor_subgoal_min_route_remaining_distance
        ):
            diagnostics["reason"] = "route_too_short"
            return diagnostics
        waypoint = self._route_point(route_corridor, "route_waypoint_world")
        tangent_heading = self._route_tangent_heading(route_corridor)
        if waypoint is None or tangent_heading is None:
            diagnostics["reason"] = "incomplete_route_geometry"
            return diagnostics
        lateral_offset = self._route_float(route_corridor, "robot_lateral_offset_to_corridor")
        diagnostics["robot_lateral_offset_to_corridor"] = _finite_or_none(lateral_offset)
        if lateral_offset is not None and lateral_offset > float(
            self.config.corridor_subgoal_max_lateral_offset
        ):
            diagnostics["reason"] = "outside_corridor_band"
            return diagnostics

        goal_progress_1s = float(progress_windows.get("1s", 0.0))
        goal_progress_3s = float(progress_windows.get("3s", 0.0))
        route_progress_pair = self._route_progress_pair(route_corridor)
        if route_progress_pair is None:
            diagnostics["reason"] = "missing_route_progress"
            return diagnostics
        route_progress_1s, route_progress_3s = route_progress_pair
        diagnostics.update(
            {
                "goal_progress_1s": goal_progress_1s,
                "goal_progress_3s": goal_progress_3s,
                "route_arc_progress_1s": route_progress_1s,
                "route_arc_progress_3s": route_progress_3s,
            }
        )
        goal_progress_3s_threshold = float(self.config.corridor_subgoal_goal_stall_progress_3s)
        goal_progress_1s_threshold = goal_progress_3s_threshold / 3.0
        goal_stalled = (
            not self._stall_record_short
            and goal_progress_1s <= goal_progress_1s_threshold
            and goal_progress_3s <= goal_progress_3s_threshold
        )
        route_stalled = route_progress_3s <= float(
            self.config.corridor_subgoal_route_stall_progress_3s
        )
        route_regressing = route_progress_1s <= float(
            self.config.corridor_subgoal_route_regression_1s
        )
        diagnostics.update(
            {
                "goal_stalled": bool(goal_stalled),
                "route_stalled": bool(route_stalled),
                "route_regressing": bool(route_regressing),
            }
        )
        if not (goal_stalled and (route_stalled or route_regressing)):
            diagnostics["reason"] = "progress_not_stalled"
            return diagnostics
        diagnostics["active"] = True
        diagnostics["reason"] = "active"
        return diagnostics

    def _route_trace_recovery_signal(  # noqa: C901
        self,
        *,
        route_corridor: dict[str, Any] | None,
        progress_windows: dict[str, float],
        nearest_ped: float,
    ) -> dict[str, Any]:
        """Return fail-closed trace-level route recovery diagnostics."""
        diagnostics: dict[str, Any] = {
            "enabled": bool(self.config.route_trace_recovery_enabled),
            "active": False,
            "reason": "disabled",
            "selected": False,
            "nearest_pedestrian_distance": _finite_or_none(nearest_ped),
            "min_nearest_pedestrian_distance": float(
                self.config.route_trace_recovery_min_nearest_ped_distance
            ),
        }
        if not bool(self.config.route_trace_recovery_enabled):
            self._route_trace_recovery_hold_remaining = 0
            return diagnostics
        if self._route_guide is None:
            diagnostics["reason"] = "route_guide_disabled"
            self._route_trace_recovery_hold_remaining = 0
            return diagnostics
        if not isinstance(route_corridor, dict):
            diagnostics["reason"] = "missing_route_geometry"
            self._route_trace_recovery_hold_remaining = 0
            return diagnostics
        if nearest_ped < float(self.config.route_trace_recovery_min_nearest_ped_distance):
            diagnostics["reason"] = "near_pedestrian"
            self._route_trace_recovery_hold_remaining = 0
            return diagnostics
        route_remaining = self._route_float(route_corridor, "route_remaining_distance")
        diagnostics["route_remaining_distance"] = _finite_or_none(route_remaining)
        if route_remaining is None or route_remaining < float(
            self.config.route_trace_recovery_min_route_remaining_distance
        ):
            diagnostics["reason"] = "route_too_short"
            self._route_trace_recovery_hold_remaining = 0
            return diagnostics
        tangent_heading = self._route_tangent_heading(route_corridor)
        waypoint = self._route_point(route_corridor, "route_waypoint_world")
        if tangent_heading is None or waypoint is None:
            diagnostics["reason"] = "incomplete_route_geometry"
            self._route_trace_recovery_hold_remaining = 0
            return diagnostics
        lateral_offset = self._route_float(route_corridor, "robot_lateral_offset_to_corridor")
        diagnostics["robot_lateral_offset_to_corridor"] = _finite_or_none(lateral_offset)
        if lateral_offset is not None and lateral_offset > float(
            self.config.corridor_subgoal_max_lateral_offset
        ):
            diagnostics["reason"] = "outside_corridor_band"
            self._route_trace_recovery_hold_remaining = 0
            return diagnostics
        route_progress_pair = self._route_progress_pair(route_corridor)
        if route_progress_pair is None:
            diagnostics["reason"] = "missing_route_progress"
            self._route_trace_recovery_hold_remaining = 0
            return diagnostics

        goal_progress_3s = float(progress_windows.get("3s", 0.0))
        route_progress_1s, route_progress_3s = route_progress_pair
        goal_stalled = goal_progress_3s <= float(
            self.config.route_trace_recovery_goal_stall_progress_3s
        )
        route_stalled = route_progress_3s <= float(
            self.config.route_trace_recovery_route_stall_progress_3s
        )
        route_regressing = route_progress_1s <= float(
            self.config.route_trace_recovery_route_regression_1s
        )
        trigger = bool(route_regressing or (goal_stalled and route_stalled))
        diagnostics.update(
            {
                "goal_progress_3s": goal_progress_3s,
                "route_arc_progress_1s": route_progress_1s,
                "route_arc_progress_3s": route_progress_3s,
                "goal_stalled": bool(goal_stalled),
                "route_stalled": bool(route_stalled),
                "route_regressing": bool(route_regressing),
                "hold_remaining": int(self._route_trace_recovery_hold_remaining),
            }
        )
        if trigger:
            self._route_trace_recovery_hold_remaining = max(
                int(self.config.route_trace_recovery_hold_steps), 0
            )
            diagnostics["active"] = True
            diagnostics["reason"] = "route_regressing" if route_regressing else "route_stalled"
            diagnostics["hold_remaining"] = int(self._route_trace_recovery_hold_remaining)
            return diagnostics
        if self._route_trace_recovery_hold_remaining > 0:
            self._route_trace_recovery_hold_remaining -= 1
            diagnostics["active"] = True
            diagnostics["reason"] = "hold"
            diagnostics["hold_remaining"] = int(self._route_trace_recovery_hold_remaining)
            return diagnostics

        diagnostics["reason"] = "progress_not_stalled"
        return diagnostics

    def _corridor_subgoal_activation_for_trace_recovery(
        self,
        corridor_subgoal: dict[str, Any],
        route_trace_recovery: dict[str, Any],
    ) -> dict[str, Any]:
        """Return subgoal activation widened by a route-trace recovery signal."""
        if bool(corridor_subgoal.get("active")) or not bool(route_trace_recovery.get("active")):
            return corridor_subgoal
        widened = dict(corridor_subgoal)
        widened.update(
            {
                "active": True,
                "reason": "route_trace_recovery",
                "route_trace_recovery_reason": route_trace_recovery.get("reason"),
            }
        )
        return widened

    def _select_route_trace_recovery_evaluation(
        self,
        accepted: list[dict[str, Any]],
        route_trace_recovery: dict[str, Any],
    ) -> dict[str, Any] | None:
        """Select an already accepted route-recovery candidate for trace mode.

        Returns:
            dict[str, Any] | None: Selected accepted evaluation, or ``None`` when
            trace recovery is inactive or no accepted recovery candidate exists.
        """
        if not bool(route_trace_recovery.get("active")):
            return None
        priority = {"corridor_subgoal": 0, "route_guide": 1}
        candidates: list[dict[str, Any]] = []
        for evaluation in accepted:
            candidate = evaluation.get("candidate")
            if not isinstance(candidate, HybridRuleCandidate) or candidate.source not in priority:
                continue
            route_progress = float(evaluation.get("terms", {}).get("route_arc_progress", 0.0))
            if route_progress <= 0.0:
                continue
            candidates.append(evaluation)
        if not candidates:
            route_trace_recovery["selected_reason"] = "no_accepted_recovery_candidate"
            return None
        candidates.sort(
            key=lambda item: (
                priority[item["candidate"].source],
                -float(item.get("terms", {}).get("route_arc_progress", 0.0)),
                -float(item.get("score", 0.0)),
            )
        )
        selected = candidates[0]
        route_trace_recovery.update(
            {
                "selected": True,
                "selected_source": selected["candidate"].source,
                "selected_reason": "accepted_recovery_candidate",
            }
        )
        return selected

    def _corridor_subgoal_candidates(
        self,
        *,
        state: dict[str, Any],
        speed_cap: float,
        route_corridor: dict[str, Any] | None,
        activation: dict[str, Any] | None,
        bounds: tuple[float, float, float, float],
    ) -> list[HybridRuleCandidate]:
        """Generate route-corridor recovery candidates when activation is satisfied.

        Returns:
            list[HybridRuleCandidate]: Candidate commands from the subgoal primitive.
        """
        if not activation or not bool(activation.get("active")):
            return []
        v_min, v_max, w_min, w_max = bounds
        robot_pos = state["robot_pos"]
        heading = float(state["heading"])
        waypoint = self._route_point(route_corridor, "route_waypoint_world")
        tangent_heading = self._route_tangent_heading(route_corridor)
        if waypoint is None or tangent_heading is None:
            return []

        waypoint_vec = waypoint - robot_pos
        waypoint_heading = (
            tangent_heading
            if float(np.linalg.norm(waypoint_vec)) <= _EPS
            else float(np.arctan2(waypoint_vec[1], waypoint_vec[0]))
        )
        tangent_error = _wrap_angle(tangent_heading - heading)
        waypoint_error = _wrap_angle(waypoint_heading - heading)
        if abs(tangent_error) >= float(self.config.corridor_subgoal_turn_in_place_error):
            desired_heading_error = tangent_error
        else:
            desired_heading_error = 0.5 * tangent_error + 0.5 * waypoint_error
        desired_angular = float(
            np.clip(
                float(self.config.corridor_subgoal_heading_gain)
                * desired_heading_error
                / max(float(self.config.control_period), _EPS),
                w_min,
                w_max,
            )
        )
        desired_speed = min(
            float(speed_cap),
            float(self.config.corridor_subgoal_speed),
            float(self.config.max_linear_speed),
        )
        candidates: list[HybridRuleCandidate] = []
        if abs(desired_heading_error) >= float(self.config.corridor_subgoal_turn_in_place_error):
            rollout_horizon = max(float(self.config.rollout_horizon), float(self.config.rollout_dt))
            turn_duration = rollout_horizon
            if abs(desired_angular) > _EPS:
                turn_duration = min(
                    abs(desired_heading_error) / abs(desired_angular), rollout_horizon
                )
            segments: list[tuple[float, float, float]] = [(turn_duration, 0.0, desired_angular)]
            forward_duration = rollout_horizon - turn_duration
            if forward_duration > _EPS and desired_speed > float(
                self.config.freezing_speed_threshold
            ):
                segments.append((forward_duration, desired_speed, 0.0))
            candidates.append(
                HybridRuleCandidate(
                    0.0,
                    desired_angular,
                    "corridor_subgoal",
                    tuple(segments),
                )
            )
            return candidates
        if desired_speed > float(self.config.freezing_speed_threshold):
            alignment = max(0.0, np.cos(desired_heading_error))
            linear = float(np.clip(desired_speed * alignment, v_min, v_max))
            if linear > float(self.config.freezing_speed_threshold):
                candidates.append(
                    HybridRuleCandidate(
                        linear,
                        desired_angular,
                        "corridor_subgoal",
                        ((float(self.config.rollout_horizon), linear, desired_angular),),
                    )
                )
        return candidates

    def _generate_candidates(
        self,
        state: dict[str, Any],
        speed_cap: float,
        *,
        route_corridor: dict[str, Any] | None = None,
        corridor_subgoal: dict[str, Any] | None = None,
        goal_posterior: dict[str, Any] | None = None,
    ) -> list[HybridRuleCandidate]:
        """Generate deterministic DWA, path-following, and safety candidates.

        Returns:
            list[HybridRuleCandidate]: Unique candidate commands.
        """
        v_min, v_max, w_min, w_max = self._dynamic_window(state["current_speed"], speed_cap)
        candidates: list[HybridRuleCandidate] = []

        for linear in np.linspace(v_min, v_max, max(int(self.config.linear_samples), 2)):
            for angular in np.linspace(w_min, w_max, max(int(self.config.angular_samples), 3)):
                candidates.append(
                    HybridRuleCandidate(float(linear), float(angular), "dynamic_window")
                )

        robot_pos = state["robot_pos"]
        goal = state["goal"]
        heading = float(state["heading"])
        goal_vec = goal - robot_pos
        goal_dist = float(np.linalg.norm(goal_vec))
        if goal_dist > _EPS:
            goal_heading = float(np.arctan2(goal_vec[1], goal_vec[0]))
            heading_error = _wrap_angle(goal_heading - heading)
            for lookahead in self.config.lookahead_distances:
                lookahead_ratio = _clip01(goal_dist / max(float(lookahead), _EPS))
                desired_v = min(speed_cap, float(self.config.max_linear_speed) * lookahead_ratio)
                desired_v *= max(0.15, 1.0 - min(abs(heading_error), np.pi / 2.0) / (np.pi / 2.0))
                desired_w = np.clip(
                    1.4 * heading_error,
                    -self._max_angular_speed(),
                    self._max_angular_speed(),
                )
                candidates.append(
                    HybridRuleCandidate(
                        float(np.clip(desired_v, v_min, v_max)),
                        float(np.clip(desired_w, w_min, w_max)),
                        f"path_follow_{lookahead:.1f}m",
                    )
                )

        if self._route_guide is not None:
            route_linear, route_angular = self._route_guide.plan(state["observation"])
            candidates.append(
                HybridRuleCandidate(
                    float(np.clip(route_linear, 0.0, speed_cap)),
                    float(
                        np.clip(
                            route_angular,
                            -self._max_angular_speed(),
                            self._max_angular_speed(),
                        )
                    ),
                    "route_guide",
                )
            )

        subgoal_candidates = self._corridor_subgoal_candidates(
            state=state,
            speed_cap=speed_cap,
            route_corridor=route_corridor,
            activation=corridor_subgoal,
            bounds=(v_min, v_max, w_min, w_max),
        )
        if corridor_subgoal is not None:
            corridor_subgoal["candidate_count"] = len(subgoal_candidates)
        candidates.extend(subgoal_candidates)
        candidates.extend(
            self._goal_posterior_candidates(
                goal_posterior,
                speed_cap=speed_cap,
                bounds=(v_min, v_max, w_min, w_max),
            )
        )

        candidates.extend(
            [
                HybridRuleCandidate(0.0, 0.0, "stop"),
                HybridRuleCandidate(
                    min(float(self.config.very_slow_speed), speed_cap), 0.0, "creep"
                ),
                HybridRuleCandidate(0.0, float(np.clip(0.45, w_min, w_max)), "rotate_left"),
                HybridRuleCandidate(0.0, float(np.clip(-0.45, w_min, w_max)), "rotate_right"),
            ]
        )

        if self.config.static_clearance_escape_enabled and v_min < 0.0:
            reverse_speed = max(v_min, -float(self.config.static_clearance_escape_max_speed))
            candidates.append(HybridRuleCandidate(reverse_speed, 0.0, "reverse_escape"))

        unique: dict[tuple[Any, ...], HybridRuleCandidate] = {}
        for candidate in candidates:
            clipped = self._clip_candidate(candidate, speed_cap=speed_cap)
            key = self._candidate_key(clipped)
            existing = unique.get(key)
            if existing is None or self._candidate_source_priority(
                clipped.source
            ) > self._candidate_source_priority(existing.source):
                unique[key] = clipped
        return list(unique.values())

    def _build_clearance_context(
        self, observation: dict[str, Any]
    ) -> _ObstacleClearanceContext | None:
        """Build a per-plan obstacle clearance lookup from the occupancy grid.

        Returns:
            _ObstacleClearanceContext | None: Lookup context, or ``None`` when
            the observation has no usable static-obstacle grid.
        """
        payload = self._obstacle_grid_payload(observation)
        if payload is None:
            return None
        grid, meta, channel, resolution = payload
        channel_grid = np.asarray(grid[channel], dtype=float)
        blocked = channel_grid >= float(self.config.obstacle_threshold)
        clearance_cells = None if not np.any(blocked) else distance_transform_edt(~blocked)
        return _ObstacleClearanceContext(
            observation_id=id(observation),
            grid=grid,
            meta=meta,
            channel=channel,
            resolution=resolution,
            clearance_cells=clearance_cells,
        )

    def _min_obstacle_clearance(self, point: np.ndarray, observation: dict[str, Any]) -> float:
        """Measure centre-to-wall distance for scoring and clearance checks.

        Returns:
            float: Distance in metres. Frozen replay and grid-only observations
            retain the cell-centre lookup and its search window.
        """
        static = self._continuous_static_context
        if not self._frozen_inputs and static is not None and static.obstacle_segments.size:
            # The score and margin tests subtract the body radius themselves.
            return static.swept_geometry.clearance(point, 0.0)
        context = (
            self._clearance_context
            if self._clearance_context is not None
            and self._clearance_context.observation_id == id(observation)
            else self._build_clearance_context(observation)
        )
        if context is None:
            return float("inf")
        indices = self._world_to_grid(
            point,
            context.meta,
            grid_shape=(context.grid.shape[1], context.grid.shape[2]),
        )
        if indices is None:
            return 0.0
        row, col = indices
        if context.clearance_cells is None:
            return float("inf")
        clearance_cells = float(context.clearance_cells[row, col])
        if clearance_cells <= 0.0:
            return 0.0
        radius = max(int(self.config.obstacle_search_cells), 1)
        if clearance_cells > float(radius):
            return float("inf")
        return float(clearance_cells * max(float(context.resolution), 1e-6))

    def _continuous_static_collision(self, point: np.ndarray, radius: float) -> bool | None:
        """Return continuous obstacle collision status when environment geometry is bound."""
        context = self._continuous_static_context
        if context is None:
            return None
        position = np.asarray(point, dtype=float).reshape(-1)[:2]
        if position.shape[0] != 2 or not np.all(np.isfinite(position)):
            return True
        x, y = float(position[0]), float(position[1])
        if not (0.0 <= x <= context.width and 0.0 <= y <= context.height):
            return True
        collision_radius = max(float(radius), 0.0)
        return bool(
            circle_collides_any_lines(((x, y), collision_radius), context.obstacle_segments)
        )

    def _static_collision_rejection(
        self,
        *,
        candidate: HybridRuleCandidate,
        observation: dict[str, Any],
        robot_pos: np.ndarray,
        hard_static_clearance: float,
        use_continuous_static_check: bool,
        t: float,
    ) -> dict[str, Any] | None:
        """Return an occupied-cell or continuous-obstacle rejection for a rollout pose."""
        obstacle_value = 0.0
        # Reuse the per-plan occupancy-grid context instead of re-extracting the grid
        # payload on every rollout step (identical grid/meta/channel within a plan()).
        if self._clearance_context is None or self._clearance_context.observation_id != id(
            observation
        ):
            self._clearance_context = self._build_clearance_context(observation)
        context = self._clearance_context
        if context is not None:
            obstacle_value = self._grid_value(
                robot_pos, context.grid, context.meta, context.channel
            )
        if obstacle_value >= float(self.config.obstacle_threshold):
            return {
                "accepted": False,
                "reason": "static_collision",
                "candidate": candidate,
                "obstacle_value": float(obstacle_value),
                "time": float(t),
            }
        continuous_static_collision = (
            self._continuous_static_collision(robot_pos, hard_static_clearance)
            if use_continuous_static_check
            else None
        )
        if continuous_static_collision is True:
            return {
                "accepted": False,
                "reason": "static_collision",
                "candidate": candidate,
                "continuous_static_collision": True,
                "hard_static_clearance": float(hard_static_clearance),
                "arc_padding_m": 0.0,
                "time": float(t),
            }
        return None

    def _ttc_proxy(
        self,
        *,
        robot_pos: np.ndarray,
        heading: float,
        command: HybridRuleCandidate,
        ped_pos: np.ndarray,
        ped_vel: np.ndarray,
    ) -> float:
        """Compute a conservative closest-approach TTC proxy.

        Returns:
            float: Predicted TTC in seconds, or infinity when no risky approach is detected.
        """
        if ped_pos.size == 0:
            return float("inf")
        robot_vel = np.array(
            [command.linear * np.cos(heading), command.linear * np.sin(heading)],
            dtype=float,
        )
        rel_pos = ped_pos - robot_pos[None, :]
        rel_vel = ped_vel - robot_vel[None, :]
        speed_sq = np.sum(rel_vel * rel_vel, axis=1)
        valid = speed_sq > 1e-8
        if not np.any(valid):
            return float("inf")
        ttc = -np.sum(rel_pos[valid] * rel_vel[valid], axis=1) / speed_sq[valid]
        ttc = np.clip(ttc, 0.0, float(self.config.soft_prediction_horizon))
        closest = rel_pos[valid] + rel_vel[valid] * ttc[:, None]
        # Threshold on squared distance to avoid a per-pedestrian sqrt; the risky
        # mask is identical because sqrt is monotonic for non-negative distances.
        closest_dist_sq = np.einsum("ij,ij->i", closest, closest)
        desired_dynamic_clearance = float(self.config.desired_dynamic_clearance)
        risky = closest_dist_sq <= desired_dynamic_clearance * desired_dynamic_clearance
        if not np.any(risky):
            return float("inf")
        positive = ttc[risky]
        positive = positive[positive > 1e-6]
        if positive.size == 0:
            return 0.0
        return float(np.min(positive))

    def _oscillation_penalty(self, angular: float) -> float:
        """Penalize recent alternating turn commands.

        Returns:
            float: Normalized oscillation penalty in ``[0, 1]``.
        """
        # v4 commands can arrive just below the 0.15 boundary through two
        # floating-point/drive-window paths (for example, ``0.1499999999999999``
        # and ``0.14999984263899568``). Treat that boundary consistently for v4
        # only; v3 keeps its historical strict threshold semantics.
        turn_threshold = 0.15 - (1e-6 if self._v4_clearance_braking else 0.0)
        recent_turns = [
            np.sign(cmd[1]) for cmd in self._recent_commands if abs(cmd[1]) > turn_threshold
        ]
        if len(recent_turns) < 2 or abs(angular) <= turn_threshold:
            return 0.0
        alternations = sum(1 for prev, cur in pairwise(recent_turns) if prev * cur < 0)
        candidate_flip = 1 if recent_turns[-1] * np.sign(angular) < 0 else 0
        denom = max(len(recent_turns), 1)
        return _clip01((alternations + candidate_flip) / denom)

    def _record_progress(
        self, target: np.ndarray, goal_distance: float, current_time: float
    ) -> None:
        """Remember the distance to the target, starting again when the target changes.

        The next waypoint is farther away than the last one. Compared with the old record, a
        robot at full speed would seem to have lost ground. A record shorter than the 3 s that
        define a stall says nothing about it. Frozen 0.0.8 inputs keep one record for all targets
        and read a short one as no progress.
        """
        previous, self._progress_target = self._progress_target, np.array(target, dtype=float)
        if self._frozen_inputs:
            self._progress_history.append((current_time, goal_distance))
            return
        if previous is not None and np.linalg.norm(self._progress_target - previous) > 1e-6:
            self._progress_history.clear()
            self._route_distance_history.clear()
        self._progress_history.append((current_time, goal_distance))
        self._stall_record_short = current_time - self._progress_history[0][0] < 3.0 - 1e-6

    def _progress_windows(self, current_time: float, goal_distance: float) -> dict[str, float]:
        """Return sliding-window goal-distance progress diagnostics."""
        return self._distance_progress_windows(
            self._progress_history,
            current_time=current_time,
            current_distance=goal_distance,
        )

    @staticmethod
    def _distance_progress_windows(
        history: deque[tuple[float, float]],
        *,
        current_time: float,
        current_distance: float,
    ) -> dict[str, float]:
        """Return sliding-window distance-progress diagnostics for a history."""
        windows: dict[str, float] = {}
        for seconds in (1.0, 3.0, 5.0):
            reference = None
            for time_value, distance_value in history:
                if time_value >= current_time - seconds:
                    reference = distance_value
                    break
            if reference is None and history:
                reference = history[0][1]
            windows[f"{seconds:.0f}s"] = (
                0.0 if reference is None else float(reference - current_distance)
            )
        return windows

    def _route_corridor_diagnostics(
        self,
        observation: dict[str, Any],
        *,
        current_time: float,
    ) -> dict[str, Any] | None:
        """Return additive route-corridor diagnostics when route guide is enabled."""
        if self._route_guide is None:
            return None
        route_geometry = getattr(self._route_guide, "route_geometry", None)
        if not callable(route_geometry):
            return None
        try:
            diagnostics = route_geometry(observation)
        except (AttributeError, IndexError, KeyError, TypeError, ValueError):
            return None
        if not isinstance(diagnostics, dict):
            return None
        route_remaining = diagnostics.get("route_remaining_distance")
        if isinstance(route_remaining, int | float | np.integer | np.floating) and np.isfinite(
            route_remaining
        ):
            remaining = float(route_remaining)
            self._route_distance_history.append((current_time, remaining))
            diagnostics = dict(diagnostics)
            diagnostics["route_arc_progress_windows"] = self._distance_progress_windows(
                self._route_distance_history,
                current_time=current_time,
                current_distance=remaining,
            )
        return diagnostics

    def _static_clearance_escape_allowed(
        self,
        *,
        candidate: HybridRuleCandidate,
        initial_clearance: float,
        current_min_clearance: float,
        hard_static_clearance: float,
    ) -> bool:
        """Allow slow escape from an already conservative static-clearance violation.

        Returns:
            bool: True when the candidate is a bounded, non-worsening escape command.
        """
        if not bool(self.config.static_clearance_escape_enabled):
            return False
        if not np.isfinite(initial_clearance) or initial_clearance <= 0.0:
            return False
        min_escape_clearance = float(self.config.static_clearance_escape_min_clearance)
        if initial_clearance < min_escape_clearance:
            return False
        if current_min_clearance < min_escape_clearance:
            return False
        if abs(candidate.linear) <= float(self.config.freezing_speed_threshold):
            return False
        if abs(candidate.linear) > float(self.config.static_clearance_escape_max_speed):
            return False
        tolerance = max(float(self.config.static_clearance_escape_tolerance), 0.0)
        if initial_clearance > hard_static_clearance:
            return False
        return bool(current_min_clearance + tolerance >= initial_clearance)

    def _escapes_from_inside_margin(
        self,
        *,
        candidate: HybridRuleCandidate,
        observation: dict[str, Any],
        robot_pos: np.ndarray,
        static_rejection: dict[str, Any] | None,
        initial_clearance: float,
        hard_static_clearance: float,
    ) -> bool:
        """Apply the configured static escape where the exact wall check would refuse it.

        A robot that already stands inside the hard margin violates that check with every
        command, so without this step no command is left, not even one that leads away. The
        escape rule keeps its own limits on speed, body contact and loss of clearance. The strict
        lock of the corridor mode does not apply here, because it too would refuse every
        command. Corridor subgoals themselves never use the escape, and frozen 0.0.8 inputs keep
        the old order.

        Returns:
            bool: True when the rejection of this rollout pose is lifted.
        """
        if (
            self._frozen_inputs
            or static_rejection is None
            or not static_rejection.get("continuous_static_collision")
            or candidate.source == "corridor_subgoal"
        ):
            return False
        return self._static_clearance_escape_allowed(
            candidate=candidate,
            initial_clearance=initial_clearance,
            current_min_clearance=self._min_obstacle_clearance(robot_pos, observation),
            hard_static_clearance=hard_static_clearance,
        )

    def _static_corridor_transit_allowed(
        self,
        *,
        candidate: HybridRuleCandidate,
        initial_clearance: float,
        current_min_clearance: float,
        hard_static_clearance: float,
        step_progress: float,
        progress_windows: dict[str, float],
    ) -> bool:
        """Allow slow progress through a narrow conservative static-clearance band.

        Returns:
            bool: True when a candidate preserves occupied-cell collision rejection,
            remains above an explicit minimum clearance, and only enters the hard
            clearance band by a small configured tolerance while making progress.
        """
        if not bool(self.config.static_corridor_transit_enabled):
            return False
        if abs(candidate.linear) <= float(self.config.freezing_speed_threshold):
            return False
        if abs(candidate.linear) > float(self.config.static_clearance_escape_max_speed):
            return False
        if step_progress <= 0.0:
            return False
        min_recent_progress = max(float(self.config.static_corridor_transit_min_progress_3s), 0.0)
        if float(progress_windows.get("3s", 0.0)) < min_recent_progress:
            return False
        if not np.isfinite(initial_clearance) or not np.isfinite(current_min_clearance):
            return False
        if initial_clearance <= hard_static_clearance:
            return False
        initial_band = max(float(self.config.static_corridor_transit_initial_band), 0.0)
        if initial_clearance > hard_static_clearance + initial_band:
            return False
        min_transit_clearance = float(self.config.static_clearance_escape_min_clearance)
        if current_min_clearance < min_transit_clearance:
            return False
        tolerance = max(float(self.config.static_corridor_transit_tolerance), 0.0)
        return bool(current_min_clearance + tolerance >= hard_static_clearance)

    def _static_clearance_violation_policy(
        self,
        *,
        candidate: HybridRuleCandidate,
        initial_clearance: float,
        current_min_clearance: float,
        hard_static_clearance: float,
        step_progress: float,
        progress_windows: dict[str, float],
    ) -> str | None:
        """Classify an allowed conservative static-clearance band exception.

        Returns:
            str | None: ``"escape"`` or ``"corridor_transit"`` when a guarded
            exception applies, otherwise ``None``.
        """
        if candidate.source == "corridor_subgoal":
            return None
        if self._static_clearance_escape_allowed(
            candidate=candidate,
            initial_clearance=initial_clearance,
            current_min_clearance=current_min_clearance,
            hard_static_clearance=hard_static_clearance,
        ):
            return "escape"
        if self._static_corridor_transit_allowed(
            candidate=candidate,
            initial_clearance=initial_clearance,
            current_min_clearance=current_min_clearance,
            hard_static_clearance=hard_static_clearance,
            step_progress=step_progress,
            progress_windows=progress_windows,
        ):
            return "corridor_transit"
        return None

    def _static_recenter_probe_score(
        self,
        *,
        candidate: HybridRuleCandidate,
        observation: dict[str, Any],
        state: dict[str, Any],
        hard_static_clearance: float,
    ) -> float:
        """Score rotate-in-place candidates by the next safe forward heading.

        Returns:
            float: ``1.0`` when the rotation creates a forward rollout that stays
            outside the hard static-clearance band, otherwise ``0.0``.
        """
        if not bool(self.config.static_recenter_enabled):
            return 0.0
        if abs(candidate.linear) > float(self.config.freezing_speed_threshold):
            return 0.0
        if abs(candidate.angular) < float(self.config.deadlock_rotation_threshold):
            return 0.0

        dt = max(float(self.config.rollout_dt), 1e-3)
        steps = max(int(np.ceil(float(self.config.rollout_horizon) / dt)), 1)
        probe_speed = min(
            max(float(self.config.static_recenter_probe_speed), 0.0),
            max(float(self.config.static_clearance_escape_max_speed), 0.0),
            max(float(self.config.max_linear_speed), 0.0),
        )
        if probe_speed <= float(self.config.freezing_speed_threshold):
            return 0.0

        robot_pos = np.array(state["robot_pos"], dtype=float)
        heading = _wrap_angle(float(state["heading"]) + float(candidate.angular) * dt * steps)
        for _step_idx in range(steps):
            robot_pos = (
                robot_pos
                + np.array([probe_speed * np.cos(heading), probe_speed * np.sin(heading)]) * dt
            )
            payload = self._obstacle_grid_payload(observation)
            if payload is not None:
                grid, meta, channel, _resolution = payload
                if self._grid_value(robot_pos, grid, meta, channel) >= float(
                    self.config.obstacle_threshold
                ):
                    return 0.0
            if self._min_obstacle_clearance(robot_pos, observation) <= hard_static_clearance:
                return 0.0
        return 1.0

    def _static_recenter_term(
        self,
        *,
        candidate: HybridRuleCandidate,
        observation: dict[str, Any],
        state: dict[str, Any],
        hard_static_clearance: float,
        stalled_progress: bool,
        start_dist: float,
        nearest_ped: float,
    ) -> float:
        """Return the scored static-recenter term when stalled away from pedestrians."""
        if not (
            stalled_progress
            and start_dist > float(self.config.goal_far_distance)
            and nearest_ped >= float(self.config.slow_distance_human)
        ):
            return 0.0
        return self._static_recenter_probe_score(
            candidate=candidate,
            observation=observation,
            state=state,
            hard_static_clearance=hard_static_clearance,
        )

    def _route_guide_commitment_term(
        self,
        *,
        candidate: HybridRuleCandidate,
        progress_windows: dict[str, float],
        start_dist: float,
    ) -> float:
        """Return the route-guide commitment bonus term for stalled route candidates."""
        if candidate.source != "route_guide":
            return 0.0
        if float(progress_windows.get("3s", 0.0)) > float(
            self.config.route_guide_commitment_progress_threshold
        ) or start_dist <= float(self.config.goal_far_distance):
            return 0.0
        return 1.0

    def _zero_corridor_subgoal_terms(self) -> dict[str, float]:
        """Return neutral route-corridor score terms for non-subgoal candidates."""
        return {
            "corridor_subgoal_route_progress": 0.0,
            "corridor_subgoal_centering": 0.0,
            "corridor_subgoal_tangent_alignment": 0.0,
            "corridor_subgoal_clearance_margin": 0.0,
            "corridor_subgoal_continuity": 0.0,
        }

    def _corridor_subgoal_score_terms(
        self,
        *,
        candidate: HybridRuleCandidate,
        route_corridor: dict[str, Any] | None,
        state: dict[str, Any],
        end_pos: np.ndarray,
        end_heading: float,
        min_static_clearance: float,
        hard_static_clearance: float,
    ) -> dict[str, float]:
        """Score route-corridor progress terms for accepted subgoal candidates.

        Returns:
            dict[str, float]: Normalized score terms for the route-corridor primitive.
        """
        terms = self._zero_corridor_subgoal_terms()
        if candidate.source != "corridor_subgoal" or not isinstance(route_corridor, dict):
            return terms
        tangent_heading = self._route_tangent_heading(route_corridor)
        if tangent_heading is None:
            return terms
        route_dir = np.array([np.cos(tangent_heading), np.sin(tangent_heading)], dtype=float)
        displacement = end_pos - state["robot_pos"]
        route_progress = float(np.dot(displacement, route_dir))
        max_route_progress = max(
            float(self.config.max_linear_speed) * float(self.config.rollout_horizon),
            _EPS,
        )
        terms["corridor_subgoal_route_progress"] = float(
            np.clip(route_progress / max_route_progress, -1.0, 1.0)
        )

        heading_error = abs(_wrap_angle(tangent_heading - end_heading))
        terms["corridor_subgoal_tangent_alignment"] = float(0.5 + 0.5 * np.cos(heading_error))

        start = self._route_point(route_corridor, "route_start_world")
        stop = self._route_point(route_corridor, "route_next_world")
        if stop is None:
            stop = self._route_point(route_corridor, "route_waypoint_world")
        if start is not None and stop is not None:
            end_offset = self._lateral_offset_to_segment(end_pos, start, stop)
            if end_offset is not None:
                start_offset = self._route_float(route_corridor, "robot_lateral_offset_to_corridor")
                corridor_width = self._route_float(route_corridor, "corridor_width_estimate")
                half_width = max(
                    0.5
                    * (
                        corridor_width
                        if corridor_width is not None
                        else 2.0 * float(self.config.desired_static_clearance)
                    ),
                    _EPS,
                )
                if start_offset is None:
                    terms["corridor_subgoal_centering"] = 1.0 - _clip01(end_offset / half_width)
                else:
                    terms["corridor_subgoal_centering"] = _clip01(
                        0.5 + (start_offset - end_offset) / half_width
                    )

        if np.isinf(min_static_clearance):
            terms["corridor_subgoal_clearance_margin"] = 1.0
        else:
            terms["corridor_subgoal_clearance_margin"] = _clip01(
                (float(min_static_clearance) - float(hard_static_clearance))
                / max(float(self.config.desired_static_clearance), _EPS)
            )
        velocity_delta = abs(candidate.linear - float(self._last_command[0]))
        angular_delta = abs(candidate.angular - float(self._last_command[1]))
        terms["corridor_subgoal_continuity"] = 1.0 - 0.5 * (
            _clip01(velocity_delta / max(float(self.config.max_linear_speed), _EPS))
            + _clip01(angular_delta / max(float(self.config.max_angular_speed), _EPS))
        )
        return terms

    def _actuation_scoring_metadata(self) -> dict[str, Any] | None:
        """Return synthetic actuation-scoring metadata for exploratory variants."""
        if not bool(self.config.actuation_score_enabled):
            return None
        return {
            "profile": str(self.config.actuation_profile_name),
            "claim_scope": str(self.config.actuation_claim_scope),
            "interpretation": "synthetic_diagnostic_only",
            "hardware_calibrated": False,
            "paper_facing": False,
            "projection_policy": "score_penalty_only",
            "limits": {
                "max_linear_accel_m_s2": float(self.config.actuation_max_linear_accel),
                "max_linear_decel_m_s2": float(self.config.actuation_max_linear_decel),
                "max_yaw_rate_rad_s": float(self.config.actuation_max_yaw_rate),
                "max_angular_accel_rad_s2": float(self.config.actuation_max_angular_accel),
            },
        }

    def _actuation_terms(
        self,
        *,
        candidate: HybridRuleCandidate,
        state: dict[str, Any],
    ) -> tuple[dict[str, float], dict[str, Any] | None]:
        """Score synthetic actuation-envelope risk without replacing diagnostics.

        Returns:
            Scoring terms plus optional per-candidate diagnostic metadata.
        """
        if not bool(self.config.actuation_score_enabled):
            return {
                "actuation_feasibility": 1.0,
                "actuation_clip_risk": 0.0,
            }, None

        dt = max(float(state.get("dt", self.config.rollout_dt)), 1e-3)
        current_linear = float(state.get("current_speed", self._last_command[0]))
        current_angular = float(self._last_command[1])
        target_linear = float(candidate.linear)
        target_angular = float(candidate.angular)

        allowed_linear_up = max(float(self.config.actuation_max_linear_accel), _EPS) * dt
        allowed_linear_down = max(float(self.config.actuation_max_linear_decel), _EPS) * dt
        linear_delta = target_linear - current_linear
        if linear_delta >= 0.0:
            projected_linear = current_linear + min(linear_delta, allowed_linear_up)
            linear_norm = allowed_linear_up
        else:
            projected_linear = current_linear + max(linear_delta, -allowed_linear_down)
            linear_norm = allowed_linear_down

        yaw_limit = max(float(self.config.actuation_max_yaw_rate), _EPS)
        bounded_target_angular = float(np.clip(target_angular, -yaw_limit, yaw_limit))
        allowed_angular_delta = max(float(self.config.actuation_max_angular_accel), _EPS) * dt
        angular_delta = bounded_target_angular - current_angular
        projected_angular = current_angular + float(
            np.clip(angular_delta, -allowed_angular_delta, allowed_angular_delta)
        )

        linear_projection_delta = abs(projected_linear - target_linear)
        yaw_projection_delta = abs(bounded_target_angular - target_angular)
        angular_projection_delta = abs(projected_angular - bounded_target_angular)
        linear_clip_risk = _clip01(linear_projection_delta / max(linear_norm, _EPS))
        yaw_clip_risk = _clip01(yaw_projection_delta / max(yaw_limit, _EPS))
        angular_clip_risk = _clip01(angular_projection_delta / max(allowed_angular_delta, _EPS))
        clip_risk = max(linear_clip_risk, yaw_clip_risk, angular_clip_risk)
        feasibility = 1.0 - clip_risk
        diagnostics = {
            "profile": str(self.config.actuation_profile_name),
            "claim_scope": str(self.config.actuation_claim_scope),
            "requested_command": [target_linear, target_angular],
            "projected_command": [float(projected_linear), float(projected_angular)],
            "command_clipped": bool(clip_risk > 0.0),
            "yaw_rate_saturated": bool(yaw_projection_delta > _EPS),
            "linear_accel_required_m_s2": float(linear_delta / dt),
            "angular_accel_required_rad_s2": float((target_angular - current_angular) / dt),
            "clip_risk": float(clip_risk),
            "linear_clip_risk": float(linear_clip_risk),
            "yaw_rate_clip_risk": float(yaw_clip_risk),
            "angular_accel_clip_risk": float(angular_clip_risk),
            "interpretation": "synthetic_diagnostic_only",
        }
        return {
            "actuation_feasibility": float(feasibility),
            "actuation_clip_risk": float(clip_risk),
        }, diagnostics

    def _static_safety_gate(
        self,
        *,
        candidate: HybridRuleCandidate,
        progress: float,
        progress_metric: str,
        initial_static_clearance: float,
        min_static_clearance: float,
    ) -> dict[str, Any] | None:
        """Return optional static-safety demotion diagnostics for value-scorer variants."""
        if not bool(self.config.static_safety_gate_enabled):
            return None
        gated_sources = {"route_guide", "corridor_subgoal"}
        source_gated = bool(self.config.static_safety_gate_all_sources) or (
            candidate.source in gated_sources
        )
        if not source_gated:
            return {
                "enabled": True,
                "source_gated": False,
                "tier": "not_applicable",
                "reason": "source_not_gated",
                "penalty": 0.0,
            }

        min_clearance = _finite_or_none(min_static_clearance)
        initial_clearance = _finite_or_none(initial_static_clearance)
        if min_clearance is None:
            return {
                "enabled": True,
                "source_gated": True,
                "tier": "clear",
                "reason": "no_static_obstacle_clearance_limit",
                "penalty": 0.0,
            }

        low_clearance = min_clearance < float(self.config.static_safety_gate_min_clearance)
        if not low_clearance:
            return {
                "enabled": True,
                "source_gated": True,
                "tier": "clear",
                "reason": "above_min_clearance",
                "min_static_clearance": min_clearance,
                "penalty": 0.0,
            }

        positive_progress = progress > float(self.config.static_safety_gate_progress_threshold)
        non_worsening_clearance = (
            initial_clearance is None
            or min_clearance + float(self.config.static_safety_gate_clearance_tolerance)
            >= initial_clearance
        )
        if positive_progress and non_worsening_clearance:
            return {
                "enabled": True,
                "source_gated": True,
                "tier": "guarded_progress",
                "reason": "low_clearance_progress_nonworsening",
                "min_static_clearance": min_clearance,
                "initial_static_clearance": initial_clearance,
                "progress": float(progress),
                "progress_metric": progress_metric,
                "penalty": 0.0,
            }
        return {
            "enabled": True,
            "source_gated": True,
            "tier": "low_clearance_demoted",
            "reason": "low_clearance_without_safe_progress",
            "min_static_clearance": min_clearance,
            "initial_static_clearance": initial_clearance,
            "progress": float(progress),
            "progress_metric": progress_metric,
            "penalty": float(self.config.static_safety_gate_penalty),
        }

    def _static_safety_gate_progress(
        self,
        *,
        route_corridor: dict[str, Any] | None,
        start_pos: np.ndarray,
        end_pos: np.ndarray,
        fallback_goal_progress: float,
    ) -> tuple[float, str]:
        """Return route-local static-gate progress when route geometry is available."""
        tangent_heading = self._route_tangent_heading(route_corridor)
        if tangent_heading is None:
            return float(fallback_goal_progress), "goal_distance"
        route_dir = np.array([np.cos(tangent_heading), np.sin(tangent_heading)], dtype=float)
        return float(np.dot(end_pos - start_pos, route_dir)), "route_local"

    def _route_arc_progress_term(
        self,
        *,
        route_corridor: dict[str, Any] | None,
        start_pos: np.ndarray,
        end_pos: np.ndarray,
        max_progress: float,
    ) -> float:
        """Return normalized route-tangent progress for any accepted candidate."""
        tangent_heading = self._route_tangent_heading(route_corridor)
        if tangent_heading is None:
            return 0.0
        route_dir = np.array([np.cos(tangent_heading), np.sin(tangent_heading)], dtype=float)
        route_progress = float(np.dot(end_pos - start_pos, route_dir))
        return float(np.clip(route_progress / max(max_progress, _EPS), -1.0, 1.0))

    def _reject_excessive_angular_near_human(
        self,
        candidate: HybridRuleCandidate,
        nearest_ped: float,
    ) -> dict[str, Any] | None:
        """Return a rejection dict when angular speed exceeds the near-human limit."""
        if nearest_ped < float(self.config.near_human_angular_limit_distance) and abs(
            candidate.angular
        ) > float(self.config.near_human_max_angular_speed):
            return {
                "accepted": False,
                "reason": "excessive_angular_near_human",
                "candidate": candidate,
            }
        return None

    def _prepare_evaluation_context(
        self,
        *,
        candidate: HybridRuleCandidate,
        state: dict[str, Any],
        strict_static_clearance: bool,
    ) -> dict[str, Any]:
        """Compute initial rollout and clearance context for candidate evaluation.

        Returns:
            dict[str, Any]: Rollout parameters, positions, and clearance thresholds.
        """
        dt, _steps, rollout_commands = self._candidate_rollout_plan(candidate)
        if self._v4_clearance_braking:
            rollout_commands = self._v4_realized_rollout_commands(
                rollout_commands,
                current_speed=float(state["current_speed"]),
                dt=dt,
            )
        start_pos = np.array(state["robot_pos"], dtype=float)
        robot_pos = np.array(start_pos, dtype=float)
        heading = float(state["heading"])
        goal = state["goal"]
        ped_pos = state["ped_pos"]
        ped_vel = state["ped_vel"]
        collision_radius = (
            float(state["robot_radius"])
            + float(state["ped_radius"])
            + float(self.config.hard_safety_margin)
        )
        start_dist = float(np.linalg.norm(goal - robot_pos))
        static_margin = (
            float(self.config.static_hard_safety_margin)
            if float(self.config.static_hard_safety_margin) >= 0.0
            else float(self.config.hard_safety_margin)
        )
        hard_static_clearance = float(state["robot_radius"]) + static_margin
        corridor_clearance_buffer = (
            max(float(self.config.corridor_subgoal_static_clearance_buffer), 0.0)
            if candidate.source == "corridor_subgoal" or strict_static_clearance
            else 0.0
        )
        required_static_clearance = hard_static_clearance + corridor_clearance_buffer
        use_continuous_static_check = (
            bool(self.config.corridor_subgoal_use_continuous_static_check)
            and self._continuous_static_context is not None
            and (
                candidate.source == "corridor_subgoal"
                or strict_static_clearance
                or bool(self.config.continuous_static_clearance_enabled)
            )
        )
        physical_static_exclusion = (
            self._v4_clearance_braking
            and bool(self.config.physical_static_exclusion_enabled)
            and use_continuous_static_check
        )
        if physical_static_exclusion:
            # Exact map geometry excludes the physical body. The discretionary
            # margin stays a soft preference below; it is not wall contact.
            hard_static_clearance = float(state["robot_radius"])
            required_static_clearance = hard_static_clearance + corridor_clearance_buffer
            # Check the first committed plant step, then every plant interval.
            # Trapezoidal velocity and midpoint heading match DifferentialDriveMotion.
            dt = max(float(state["dt"]), 1e-3)
            steps = max(int(np.ceil(float(self.config.rollout_horizon) / dt)), 1)
            robot_fields, _, _ = self._socnav_fields(state["observation"])
            current_angular = float(
                self._as_1d_float(
                    robot_fields.get("angular_velocity", [self._v4_angular_estimate]), pad=1
                )[0]
            )
            rollout_commands = self._v4_realized_rollout_commands(
                self._candidate_rollout_commands(candidate, dt=dt, steps=steps),
                current_speed=float(state["current_speed"]),
                dt=dt,
                current_angular=current_angular,
            )
        proxemic_enabled = bool(self.config.proxemic_costmap_enabled)
        return {
            "dt": dt,
            "rollout_commands": rollout_commands,
            "start_pos": start_pos,
            "robot_pos": robot_pos,
            "heading": heading,
            "goal": goal,
            "ped_pos": ped_pos,
            "ped_vel": ped_vel,
            "collision_radius": collision_radius,
            "start_dist": start_dist,
            "hard_static_clearance": hard_static_clearance,
            "corridor_clearance_buffer": corridor_clearance_buffer,
            "required_static_clearance": required_static_clearance,
            "use_continuous_static_check": use_continuous_static_check,
            "physical_static_exclusion": physical_static_exclusion,
            "previous_linear": float(state["current_speed"]),
            "previous_angular": current_angular if physical_static_exclusion else 0.0,
            "proxemic_enabled": proxemic_enabled,
            "proxemic_costmap_config": self._proxemic_costmap_config if proxemic_enabled else None,
            "rollout_points": [np.array(robot_pos, dtype=float)] if proxemic_enabled else None,
        }

    def _check_dynamic_collision(
        self,
        *,
        candidate: HybridRuleCandidate,
        ped_pos: np.ndarray,
        ped_vel: np.ndarray,
        robot_pos: np.ndarray,
        collision_radius: float,
        min_dynamic_clearance: float,
        t: float,
    ) -> tuple[dict[str, Any] | None, float]:
        """Check predicted dynamic collision at a rollout step.

        Returns:
            tuple[dict[str, Any] | None, float]: Rejection dict on collision (else None)
            and the running minimum dynamic clearance after this step.
        """
        if ped_pos.size == 0:
            return None, min_dynamic_clearance
        ped_future = ped_pos + ped_vel * t
        distances = np.linalg.norm(ped_future - robot_pos[None, :], axis=1)
        updated_clearance = min(min_dynamic_clearance, float(np.min(distances)))
        if t <= float(self.config.hard_collision_horizon) and updated_clearance <= collision_radius:
            return (
                {
                    "accepted": False,
                    "reason": "dynamic_collision",
                    "candidate": candidate,
                    "min_dynamic_clearance": float(updated_clearance),
                    "collision_radius": float(collision_radius),
                    "time": float(t),
                },
                updated_clearance,
            )
        return None, updated_clearance

    def _rollout_step_static_check(  # noqa: PLR0913
        self,
        *,
        candidate: HybridRuleCandidate,
        observation: dict[str, Any],
        ctx: dict[str, Any],
        robot_pos: np.ndarray,
        initial_static_clearance: float,
        min_static_clearance: float,
        static_clearance_exception_terms: set[str],
        strict_static_clearance: bool,
        progress_windows: dict[str, float] | None,
        t: float,
    ) -> tuple[dict[str, Any] | None, float, bool]:
        """Run static collision and clearance checks for one rollout step.

        Returns:
            Tuple of (rejection dict or None, updated min_static_clearance, skip_dynamic).
            ``skip_dynamic`` is True when continuous static checking accepts a clearance
            violation, mirroring the original monolithic loop's ``continue`` that skipped
            the per-step dynamic collision check for that step.
        """
        static_rejection = self._static_collision_rejection(
            candidate=candidate,
            observation=observation,
            robot_pos=robot_pos,
            hard_static_clearance=ctx["hard_static_clearance"],
            use_continuous_static_check=ctx["use_continuous_static_check"],
            t=t,
        )
        if self._escapes_from_inside_margin(
            candidate=candidate,
            observation=observation,
            robot_pos=robot_pos,
            static_rejection=static_rejection,
            initial_clearance=initial_static_clearance,
            hard_static_clearance=ctx["hard_static_clearance"],
        ):
            static_rejection = None
            static_clearance_exception_terms.add("escape")
            ctx["escaped_exact_check"] = True
        if static_rejection is not None and not self.config.ablation_disable_hard_guard:
            return static_rejection, min_static_clearance, False
        min_static_clearance = min(
            min_static_clearance,
            self._min_obstacle_clearance(robot_pos, observation),
        )
        clearance_rejection, skip_dynamic = self._check_static_clearance_violation(
            candidate=candidate,
            min_static_clearance=min_static_clearance,
            required_static_clearance=ctx["required_static_clearance"],
            hard_static_clearance=ctx["hard_static_clearance"],
            use_continuous_static_check=ctx["use_continuous_static_check"],
            strict_static_clearance=strict_static_clearance,
            corridor_clearance_buffer=ctx["corridor_clearance_buffer"],
            initial_static_clearance=initial_static_clearance,
            start_dist=ctx["start_dist"],
            robot_pos=robot_pos,
            goal=ctx["goal"],
            progress_windows=progress_windows,
            static_clearance_exception_terms=static_clearance_exception_terms,
            t=t,
        )
        return clearance_rejection, min_static_clearance, skip_dynamic

    def _execute_rollout_collision_check(
        self,
        *,
        candidate: HybridRuleCandidate,
        observation: dict[str, Any],
        ctx: dict[str, Any],
        progress_windows: dict[str, float] | None,
        strict_static_clearance: bool,
    ) -> dict[str, Any] | None:
        """Run the rollout loop checking static and dynamic collisions.

        Returns:
            None if the candidate survives all collision checks (with ``ctx``
            mutated to reflect final rollout state), or a rejection dict.
        """
        robot_pos = ctx["robot_pos"]
        heading = ctx["heading"]
        initial_static_clearance = self._min_obstacle_clearance(robot_pos, observation)
        min_static_clearance = float("inf")
        min_dynamic_clearance = float("inf")
        static_clearance_exception_terms: set[str] = set()

        for step_idx, (step_linear, step_angular) in enumerate(ctx["rollout_commands"]):
            t = (step_idx + 1) * ctx["dt"]
            if ctx["physical_static_exclusion"]:
                previous = robot_pos.copy()
                delta_heading = 0.5 * (ctx["previous_angular"] + step_angular) * ctx["dt"]
                mid_heading = heading + delta_heading / 2
                distance = 0.5 * (ctx["previous_linear"] + step_linear) * ctx["dt"]
                robot_pos = previous + distance * np.array(
                    [np.cos(mid_heading), np.sin(mid_heading)]
                )
                heading = _wrap_angle(heading + delta_heading)
                ctx["previous_linear"], ctx["previous_angular"] = step_linear, step_angular
                geometry = self._continuous_static_context.swept_geometry
                arc_padding = abs(distance * delta_heading) / 8.0
                if not self.config.ablation_disable_hard_guard and (
                    geometry.clearance(
                        robot_pos, ctx["hard_static_clearance"] + arc_padding, previous
                    )
                    <= 0
                ):
                    return {
                        "accepted": False,
                        "reason": "static_collision",
                        "candidate": candidate,
                        "continuous_static_collision": True,
                        "hard_static_clearance": ctx["hard_static_clearance"],
                        "swept_plant_interval": True,
                        "arc_padding_m": float(arc_padding),
                        "time": float(t),
                    }
            else:
                robot_pos = (
                    robot_pos
                    + np.array(
                        [step_linear * np.cos(heading), step_linear * np.sin(heading)],
                        dtype=float,
                    )
                    * ctx["dt"]
                )
                heading = _wrap_angle(heading + step_angular * ctx["dt"])
            if ctx["proxemic_enabled"] and ctx["rollout_points"] is not None:
                ctx["rollout_points"].append(np.array(robot_pos, dtype=float))

            static_result, min_static_clearance, skip_dynamic = self._rollout_step_static_check(
                candidate=candidate,
                observation=observation,
                ctx=ctx,
                robot_pos=robot_pos,
                initial_static_clearance=initial_static_clearance,
                min_static_clearance=min_static_clearance,
                static_clearance_exception_terms=static_clearance_exception_terms,
                strict_static_clearance=strict_static_clearance,
                progress_windows=progress_windows,
                t=t,
            )
            if static_result is not None and not self.config.ablation_disable_hard_guard:
                return static_result
            if skip_dynamic:
                continue

            dynamic_rejection, min_dynamic_clearance = self._check_dynamic_collision(
                candidate=candidate,
                ped_pos=ctx["ped_pos"],
                ped_vel=ctx["ped_vel"],
                robot_pos=robot_pos,
                collision_radius=ctx["collision_radius"],
                min_dynamic_clearance=min_dynamic_clearance,
                t=t,
            )
            if dynamic_rejection is not None and not self.config.ablation_disable_hard_guard:
                return dynamic_rejection

        if ctx.get("escaped_exact_check") and (
            self._min_obstacle_clearance(robot_pos, observation) < initial_static_clearance - 1e-6
        ):
            # An escape must not end closer to the wall than it began. The tolerance alone is
            # granted again to every command, so the robot could creep to the wall.
            return {
                "accepted": False,
                "reason": "static_clearance",
                "candidate": candidate,
                "min_static_clearance": float(min_static_clearance),
                "hard_static_clearance": float(ctx["hard_static_clearance"]),
                "escape_ends_closer": True,
                "time": float(ctx["dt"] * len(ctx["rollout_commands"])),
            }
        ctx["robot_pos"] = robot_pos
        ctx["heading"] = heading
        ctx["min_static_clearance"] = min_static_clearance
        ctx["min_dynamic_clearance"] = min_dynamic_clearance
        ctx["static_clearance_exception_terms"] = static_clearance_exception_terms
        ctx["initial_static_clearance"] = initial_static_clearance
        return None

    def _check_static_clearance_violation(  # noqa: PLR0913
        self,
        *,
        candidate: HybridRuleCandidate,
        min_static_clearance: float,
        required_static_clearance: float,
        hard_static_clearance: float,
        use_continuous_static_check: bool,
        strict_static_clearance: bool,
        corridor_clearance_buffer: float,
        initial_static_clearance: float,
        start_dist: float,
        robot_pos: np.ndarray,
        goal: np.ndarray,
        progress_windows: dict[str, float] | None,
        static_clearance_exception_terms: set[str],
        t: float,
    ) -> tuple[dict[str, Any] | None, bool]:
        """Check static clearance violation and return rejection dict or skip flag.

        Returns:
            tuple[dict[str, Any] | None, bool]: Rejection dict if clearance is violated
            (else None) and whether the remainder of this rollout step should be skipped.
            The skip flag mirrors the original monolithic loop's ``continue`` used when
            continuous static checking accepts a clearance violation without returning.
        """
        if not min_static_clearance <= required_static_clearance:
            return None, False
        if use_continuous_static_check:
            # V4's continuous geometry check may accept a path that the coarse
            # occupancy clearance conservatively flags. That acceptance only
            # resolves static clearance; it must not suppress independent
            # pedestrian collision checks. Keep the historical v3 skip
            # semantics unchanged.
            return None, not self._v4_clearance_braking
        static_violation_policy = (
            None
            if strict_static_clearance or corridor_clearance_buffer > 0.0
            else self._static_clearance_violation_policy(
                candidate=candidate,
                initial_clearance=initial_static_clearance,
                current_min_clearance=min_static_clearance,
                hard_static_clearance=hard_static_clearance,
                step_progress=start_dist - float(np.linalg.norm(goal - robot_pos)),
                progress_windows=progress_windows,
            )
        )
        if static_violation_policy is None:
            return (
                {
                    "accepted": False,
                    "reason": "static_clearance",
                    "candidate": candidate,
                    "min_static_clearance": float(min_static_clearance),
                    "hard_static_clearance": float(hard_static_clearance),
                    "required_static_clearance": float(required_static_clearance),
                    "time": float(t),
                },
                False,
            )
        static_clearance_exception_terms.add(static_violation_policy)

        if (
            "escape" in static_clearance_exception_terms
            and initial_static_clearance <= hard_static_clearance
            and min_static_clearance + float(self.config.static_clearance_escape_tolerance)
            < initial_static_clearance
        ):
            return (
                {
                    "accepted": False,
                    "reason": "static_clearance",
                    "candidate": candidate,
                    "min_static_clearance": float(min_static_clearance),
                    "hard_static_clearance": float(hard_static_clearance),
                    "time": float(t),
                },
                False,
            )
        return None, False

    def _compute_post_rollout_metrics(
        self,
        *,
        candidate: HybridRuleCandidate,
        state: dict[str, Any],
        ctx: dict[str, Any],
        route_corridor: dict[str, Any] | None,
    ) -> dict[str, Any]:
        """Compute geometric and clearance metrics after rollout completion.

        Returns:
            dict[str, Any]: Progress, heading, TTC, and clearance metrics.
        """
        robot_pos = ctx["robot_pos"]
        heading = ctx["heading"]
        goal = ctx["goal"]
        ped_pos = ctx["ped_pos"]
        ped_vel = ctx["ped_vel"]
        collision_radius = ctx["collision_radius"]
        start_dist = ctx["start_dist"]
        start_pos = ctx["start_pos"]
        min_static_clearance = ctx["min_static_clearance"]
        min_dynamic_clearance = ctx["min_dynamic_clearance"]
        rollout_commands = ctx["rollout_commands"]
        end_dist = float(np.linalg.norm(goal - robot_pos))
        progress = start_dist - end_dist
        static_gate_progress, static_gate_progress_metric = self._static_safety_gate_progress(
            route_corridor=route_corridor,
            start_pos=start_pos,
            end_pos=robot_pos,
            fallback_goal_progress=progress,
        )
        max_progress = max(
            float(self.config.max_linear_speed) * float(self.config.rollout_horizon), _EPS
        )
        goal_vec = goal - robot_pos
        goal_heading = (
            heading
            if np.linalg.norm(goal_vec) <= _EPS
            else float(np.arctan2(goal_vec[1], goal_vec[0]))
        )
        heading_error = abs(_wrap_angle(goal_heading - heading))
        ttc = self._ttc_proxy(
            robot_pos=state["robot_pos"],
            heading=float(state["heading"]),
            command=candidate,
            ped_pos=ped_pos,
            ped_vel=ped_vel,
        )
        dynamic_margin = min_dynamic_clearance - collision_radius
        desired_dynamic_margin = max(
            float(self.config.desired_dynamic_clearance) - collision_radius, _EPS
        )
        static_clearance = (
            1.0
            if np.isinf(min_static_clearance)
            else _clip01(
                min_static_clearance / max(float(self.config.desired_static_clearance), _EPS)
            )
        )
        if ctx["physical_static_exclusion"] and not np.isinf(min_static_clearance):
            static_clearance = _clip01(
                (min_static_clearance - float(state["robot_radius"]))
                / max(float(self.config.desired_static_clearance), _EPS)
            )
        rollout_mean_linear, rollout_max_linear = self._rollout_linear_stats(rollout_commands)
        dynamic_clearance = (
            1.0
            if np.isinf(min_dynamic_clearance)
            else _clip01(dynamic_margin / desired_dynamic_margin)
        )
        return {
            "progress": progress,
            "static_gate_progress": static_gate_progress,
            "static_gate_progress_metric": static_gate_progress_metric,
            "max_progress": max_progress,
            "heading_error": heading_error,
            "ttc": ttc,
            "static_clearance": static_clearance,
            "dynamic_clearance": dynamic_clearance,
            "rollout_mean_linear": rollout_mean_linear,
            "rollout_max_linear": rollout_max_linear,
        }

    def _compute_recovery_and_commitment_terms(
        self,
        *,
        candidate: HybridRuleCandidate,
        observation: dict[str, Any],
        state: dict[str, Any],
        ctx: dict[str, Any],
        nearest_ped: float,
        progress_windows: dict[str, float],
    ) -> dict[str, float]:
        """Compute deadlock-escape, static-recenter, and route-commitment terms.

        Returns:
            dict[str, float]: Recovery and commitment score terms.
        """
        start_dist = ctx["start_dist"]
        hard_static_clearance = ctx["hard_static_clearance"]
        recovery_nearest_ped = float(nearest_ped)
        if self._v4_clearance_braking:
            surface_clearances = self._v4_surface_clearances(state)
            recovery_nearest_ped = (
                float(np.min(surface_clearances)) if surface_clearances.size else float("inf")
            )
        stalled_progress = not self._stall_record_short and float(
            progress_windows.get("3s", 0.0)
        ) <= float(self.config.deadlock_progress_threshold)
        deadlock_escape = (
            1.0
            if bool(self.config.recovery_enabled)
            and stalled_progress
            and start_dist > float(self.config.goal_far_distance)
            and recovery_nearest_ped >= float(self.config.slow_distance_human)
            and abs(candidate.linear) <= float(self.config.freezing_speed_threshold)
            and abs(candidate.angular) >= float(self.config.deadlock_rotation_threshold)
            else 0.0
        )
        static_recenter = self._static_recenter_term(
            candidate=candidate,
            observation=observation,
            state=state,
            hard_static_clearance=hard_static_clearance,
            stalled_progress=stalled_progress,
            start_dist=start_dist,
            nearest_ped=recovery_nearest_ped,
        )
        route_guide_commitment = self._route_guide_commitment_term(
            candidate=candidate,
            progress_windows=progress_windows,
            start_dist=start_dist,
        )
        return {
            "deadlock_escape": deadlock_escape,
            "static_recenter": static_recenter,
            "route_guide_commitment": route_guide_commitment,
        }

    def _compute_gate_and_proxemic(
        self,
        *,
        candidate: HybridRuleCandidate,
        ctx: dict[str, Any],
        metrics: dict[str, Any],
    ) -> tuple[float, float, float, dict[str, Any], float]:
        """Compute proxemic cost and static safety gate diagnostics.

        Returns:
            Tuple of (proxemic_mean, proxemic_max, proxemic_norm, gate_dict, gate_penalty).
        """
        proxemic_cost_mean, proxemic_cost_max, proxemic_cost_norm = self._proxemic_cost_summary(
            proxemic_costmap_config=ctx["proxemic_costmap_config"],
            rollout_points=ctx["rollout_points"],
            ped_pos=ctx["ped_pos"],
            ped_vel=ctx["ped_vel"],
        )
        static_safety_gate = self._static_safety_gate(
            candidate=candidate,
            progress=metrics["static_gate_progress"],
            progress_metric=metrics["static_gate_progress_metric"],
            initial_static_clearance=ctx["initial_static_clearance"],
            min_static_clearance=ctx["min_static_clearance"],
        )
        static_safety_gate_penalty = (
            float(static_safety_gate.get("penalty", 0.0))
            if isinstance(static_safety_gate, dict)
            else 0.0
        )
        return (
            proxemic_cost_mean,
            proxemic_cost_max,
            proxemic_cost_norm,
            static_safety_gate,
            static_safety_gate_penalty,
        )

    def _compute_behavioral_score_terms(  # noqa: PLR0913
        self,
        *,
        candidate: HybridRuleCandidate,
        observation: dict[str, Any],
        state: dict[str, Any],
        ctx: dict[str, Any],
        nearest_ped: float,
        progress_windows: dict[str, float] | None,
        route_corridor: dict[str, Any] | None,
        goal_posterior: dict[str, Any] | None,
        metrics: dict[str, Any],
    ) -> tuple[dict[str, float], dict[str, Any]]:
        """Compute behavioral and policy score terms.

        Returns:
            Tuple of (behavioral terms dict, diagnostics dict).
        """
        robot_pos = ctx["robot_pos"]
        heading = ctx["heading"]
        min_static_clearance = ctx["min_static_clearance"]
        static_clearance_exception_terms = ctx["static_clearance_exception_terms"]
        progress_windows = progress_windows or {}
        velocity_delta = abs(candidate.linear - float(state["current_speed"]))
        angular_delta = abs(candidate.angular - float(self._last_command[1]))
        recovery_terms = self._compute_recovery_and_commitment_terms(
            candidate=candidate,
            observation=observation,
            state=state,
            ctx=ctx,
            nearest_ped=nearest_ped,
            progress_windows=progress_windows,
        )
        corridor_subgoal_terms = self._corridor_subgoal_score_terms(
            candidate=candidate,
            route_corridor=route_corridor,
            state=state,
            end_pos=robot_pos,
            end_heading=heading,
            min_static_clearance=min_static_clearance,
            hard_static_clearance=ctx["hard_static_clearance"],
        )
        actuation_terms, actuation_diagnostics = self._actuation_terms(
            candidate=candidate,
            state=state,
        )
        px_mean, px_max, px_norm, gate, gate_penalty = self._compute_gate_and_proxemic(
            candidate=candidate,
            ctx=ctx,
            metrics=metrics,
        )
        behavioral_terms: dict[str, float] = {
            "velocity_delta": velocity_delta,
            "angular_delta": angular_delta,
            "static_clearance_escape": 1.0 if "escape" in static_clearance_exception_terms else 0.0,
            "static_corridor_transit": 1.0
            if "corridor_transit" in static_clearance_exception_terms
            else 0.0,
            "static_safety_gate_penalty": gate_penalty,
            "goal_posterior_avoidance": self._goal_posterior_score_term(
                candidate=candidate,
                goal_posterior=goal_posterior,
            ),
            "proxemic_cost": px_norm,
            **recovery_terms,
            **corridor_subgoal_terms,
            **actuation_terms,
        }
        diagnostics = {
            "static_safety_gate": gate,
            "static_safety_gate_penalty": gate_penalty,
            "actuation_diagnostics": actuation_diagnostics,
            "proxemic_cost_mean": px_mean,
            "proxemic_cost_max": px_max,
            "proxemic_cost_norm": px_norm,
        }
        return behavioral_terms, diagnostics

    def _assemble_geometric_terms(
        self,
        *,
        candidate: HybridRuleCandidate,
        ctx: dict[str, Any],
        speed_cap: float,
        route_corridor: dict[str, Any] | None,
        metrics: dict[str, Any],
        behavioral_terms: dict[str, float],
    ) -> dict[str, float]:
        """Assemble the final terms dict from geometric and behavioral components.

        Returns:
            dict[str, float]: Complete score terms dictionary.
        """
        start_dist = ctx["start_dist"]
        terms: dict[str, float] = {
            "goal_progress": float(
                np.clip(metrics["progress"] / metrics["max_progress"], -1.0, 1.0)
            ),
            "route_arc_progress": self._route_arc_progress_term(
                route_corridor=route_corridor,
                start_pos=ctx["start_pos"],
                end_pos=ctx["robot_pos"],
                max_progress=metrics["max_progress"],
            ),
            "path_alignment": float(np.cos(metrics["heading_error"])),
            "speed_preference": _clip01(metrics["rollout_mean_linear"] / max(speed_cap, _EPS)),
            "static_clearance": metrics["static_clearance"],
            "dynamic_clearance": metrics["dynamic_clearance"],
            "time_to_collision_margin": 1.0
            if np.isinf(metrics["ttc"])
            else _clip01(metrics["ttc"] / max(float(self.config.soft_prediction_horizon), _EPS)),
            "heading_smoothness": 1.0
            - _clip01(
                behavioral_terms["angular_delta"] / max(float(self.config.max_angular_speed), _EPS)
            ),
            "velocity_smoothness": 1.0
            - _clip01(
                behavioral_terms["velocity_delta"] / max(float(self.config.max_linear_speed), _EPS)
            ),
            "control_effort": 1.0
            - 0.5
            * (
                _clip01(candidate.linear / max(float(self.config.max_linear_speed), _EPS))
                + _clip01(abs(candidate.angular) / max(float(self.config.max_angular_speed), _EPS))
            ),
            "freezing_penalty": 1.0
            if metrics["rollout_max_linear"] <= float(self.config.freezing_speed_threshold)
            and start_dist > float(self.config.goal_far_distance)
            else 0.0,
            "oscillation_penalty": self._oscillation_penalty(candidate.angular),
        }
        for key in (
            "deadlock_escape",
            "static_recenter",
            "static_clearance_escape",
            "static_corridor_transit",
            "route_guide_commitment",
            "static_safety_gate_penalty",
            "goal_posterior_avoidance",
            "proxemic_cost",
        ):
            terms[key] = behavioral_terms[key]
        terms.update(
            {
                k: v
                for k, v in behavioral_terms.items()
                if k.startswith(("corridor_subgoal_", "actuation_"))
            }
        )
        return terms

    def _compute_candidate_score_terms(  # noqa: PLR0913
        self,
        *,
        candidate: HybridRuleCandidate,
        observation: dict[str, Any],
        state: dict[str, Any],
        ctx: dict[str, Any],
        speed_cap: float,
        nearest_ped: float,
        progress_windows: dict[str, float] | None,
        route_corridor: dict[str, Any] | None,
        goal_posterior: dict[str, Any] | None,
    ) -> tuple[dict[str, float], dict[str, Any]]:
        """Compute all scoring terms and diagnostics after a successful rollout.

        Returns:
            Tuple of (terms dict, diagnostics dict with auxiliary data).
        """
        metrics = self._compute_post_rollout_metrics(
            candidate=candidate,
            state=state,
            ctx=ctx,
            route_corridor=route_corridor,
        )
        behavioral_terms, diagnostics = self._compute_behavioral_score_terms(
            candidate=candidate,
            observation=observation,
            state=state,
            ctx=ctx,
            nearest_ped=nearest_ped,
            progress_windows=progress_windows,
            route_corridor=route_corridor,
            goal_posterior=goal_posterior,
            metrics=metrics,
        )
        terms = self._assemble_geometric_terms(
            candidate=candidate,
            ctx=ctx,
            speed_cap=speed_cap,
            route_corridor=route_corridor,
            metrics=metrics,
            behavioral_terms=behavioral_terms,
        )
        diagnostics["ttc"] = metrics["ttc"]
        diagnostics["use_continuous_static_check"] = ctx["use_continuous_static_check"]
        return terms, diagnostics

    def _proxemic_cost_summary(
        self,
        *,
        proxemic_costmap_config: ProxemicCostmapConfig | None,
        rollout_points: list[np.ndarray] | None,
        ped_pos: np.ndarray,
        ped_vel: np.ndarray,
    ) -> tuple[float, float, float]:
        """Compute proxemic cost mean, max, and normalized mean.

        Returns:
            tuple[float, float, float]: Mean, max, and normalized proxemic cost.
        """
        if proxemic_costmap_config is not None and rollout_points is not None:
            proxemic_cost_values = proxemic_cost_at_points(
                np.asarray(rollout_points, dtype=float),
                ped_pos,
                ped_vel,
                proxemic_costmap_config,
            )
            proxemic_cost_mean = float(np.mean(proxemic_cost_values))
            proxemic_cost_max = float(np.max(proxemic_cost_values))
            proxemic_cost_norm = _clip01(
                proxemic_cost_mean / max(float(proxemic_costmap_config.max_cost), _EPS)
            )
        else:
            proxemic_cost_mean = 0.0
            proxemic_cost_max = 0.0
            proxemic_cost_norm = 0.0
        return proxemic_cost_mean, proxemic_cost_max, proxemic_cost_norm

    def _compute_weighted_score(self, terms: dict[str, float]) -> float:
        """Compute the raw weighted value score from individual terms.

        Returns:
            float: Weighted sum of all score terms.
        """
        return (
            float(self.config.goal_progress_weight) * terms["goal_progress"]
            + float(self.config.path_alignment_weight) * terms["path_alignment"]
            + float(self.config.speed_preference_weight) * terms["speed_preference"]
            + float(self.config.static_clearance_weight) * terms["static_clearance"]
            + float(self.config.dynamic_clearance_weight) * terms["dynamic_clearance"]
            + float(self.config.ttc_weight) * terms["time_to_collision_margin"]
            + float(self.config.heading_smoothness_weight) * terms["heading_smoothness"]
            + float(self.config.velocity_smoothness_weight) * terms["velocity_smoothness"]
            + float(self.config.control_effort_weight) * terms["control_effort"]
            + float(self.config.deadlock_escape_weight) * terms["deadlock_escape"]
            + float(self.config.route_arc_progress_weight) * terms["route_arc_progress"]
            + float(self.config.static_recenter_weight) * terms["static_recenter"]
            + float(self.config.static_corridor_transit_weight) * terms["static_corridor_transit"]
            + float(self.config.route_guide_commitment_weight) * terms["route_guide_commitment"]
            + float(self.config.corridor_subgoal_route_progress_weight)
            * terms["corridor_subgoal_route_progress"]
            + float(self.config.corridor_subgoal_centering_weight)
            * terms["corridor_subgoal_centering"]
            + float(self.config.corridor_subgoal_tangent_alignment_weight)
            * terms["corridor_subgoal_tangent_alignment"]
            + float(self.config.corridor_subgoal_clearance_weight)
            * terms["corridor_subgoal_clearance_margin"]
            + float(self.config.corridor_subgoal_continuity_weight)
            * terms["corridor_subgoal_continuity"]
            + terms["goal_posterior_avoidance"]
            - float(self.config.actuation_clip_risk_weight) * terms["actuation_clip_risk"]
            - float(self.config.proxemic_costmap_weight) * terms["proxemic_cost"]
            - float(self.config.freezing_weight) * terms["freezing_penalty"]
            - float(self.config.oscillation_weight) * terms["oscillation_penalty"]
        )

    def _evaluate_candidate(  # noqa: PLR0913
        self,
        *,
        candidate: HybridRuleCandidate,
        observation: dict[str, Any],
        state: dict[str, Any],
        speed_cap: float,
        nearest_ped: float,
        progress_windows: dict[str, float] | None = None,
        route_corridor: dict[str, Any] | None = None,
        strict_static_clearance: bool = False,
        goal_posterior: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Filter and score one candidate command.

        Returns:
            dict[str, Any]: Rejection reason or accepted score/term diagnostics.
        """
        angular_rejection = self._reject_excessive_angular_near_human(candidate, nearest_ped)
        if angular_rejection is not None:
            return angular_rejection

        ctx = self._prepare_evaluation_context(
            candidate=candidate,
            state=state,
            strict_static_clearance=strict_static_clearance,
        )
        collision_rejection = self._execute_rollout_collision_check(
            candidate=candidate,
            observation=observation,
            ctx=ctx,
            progress_windows=progress_windows,
            strict_static_clearance=strict_static_clearance,
        )
        if collision_rejection is not None:
            return collision_rejection
        if (
            self._v4_clearance_braking
            and bool(self.config.v4_braking_check_enabled)
            and not self.config.ablation_disable_hard_guard
        ):
            wall_rejection = self._v4_wall_stopping_rejection(candidate, state)
            if wall_rejection is not None:
                return wall_rejection
            braking_rejection = self._v4_braking_rejection(
                candidate=candidate,
                state=state,
                collision_radius=float(ctx["collision_radius"]),
            )
            if braking_rejection is not None:
                return braking_rejection

        terms, diagnostics = self._compute_candidate_score_terms(
            candidate=candidate,
            observation=observation,
            state=state,
            ctx=ctx,
            speed_cap=speed_cap,
            nearest_ped=nearest_ped,
            progress_windows=progress_windows,
            route_corridor=route_corridor,
            goal_posterior=goal_posterior,
        )
        raw_value_score = self._compute_weighted_score(terms)
        score = raw_value_score - diagnostics["static_safety_gate_penalty"]
        proxemic_costmap_config = ctx["proxemic_costmap_config"]
        return {
            "accepted": True,
            "candidate": candidate,
            "score": float(score),
            "raw_value_score": float(raw_value_score),
            "terms": terms,
            "min_static_clearance": ctx["min_static_clearance"],
            "min_dynamic_clearance": ctx["min_dynamic_clearance"],
            "predicted_ttc": diagnostics["ttc"],
            "continuous_static_checked": bool(diagnostics["use_continuous_static_check"]),
            "proxemic_cost_summary": {
                "enabled": bool(proxemic_costmap_config.enabled)
                if proxemic_costmap_config is not None
                else False,
                "mean": diagnostics["proxemic_cost_mean"],
                "max": diagnostics["proxemic_cost_max"],
                "normalized_mean": diagnostics["proxemic_cost_norm"],
            },
            "actuation_diagnostics": diagnostics["actuation_diagnostics"],
            "static_safety_gate": diagnostics["static_safety_gate"],
        }

    def _candidate_diagnostic(self, evaluation: dict[str, Any]) -> dict[str, Any]:
        """Return a compact JSON-safe candidate diagnostic row."""
        candidate = evaluation["candidate"]
        row = {
            "command": [float(candidate.linear), float(candidate.angular)],
            "source": candidate.source,
            "score": float(evaluation["score"]),
            "raw_value_score": float(evaluation.get("raw_value_score", evaluation["score"])),
            "terms": {key: float(value) for key, value in evaluation["terms"].items()},
            "min_static_clearance": _finite_or_none(evaluation.get("min_static_clearance")),
            "min_dynamic_clearance": _finite_or_none(evaluation.get("min_dynamic_clearance")),
            "predicted_ttc": _finite_or_none(evaluation.get("predicted_ttc")),
        }
        if candidate.rollout_sequence:
            row["rollout_sequence"] = [
                [float(duration), float(linear), float(angular)]
                for duration, linear, angular in candidate.rollout_sequence
            ]
        if "continuous_static_checked" in evaluation:
            row["continuous_static_checked"] = bool(evaluation.get("continuous_static_checked"))
        if "proxemic_cost_summary" in evaluation:
            row["proxemic_cost_summary"] = evaluation.get("proxemic_cost_summary")
        if isinstance(evaluation.get("actuation_diagnostics"), dict):
            row["actuation_diagnostics"] = dict(evaluation["actuation_diagnostics"])
        if isinstance(evaluation.get("static_safety_gate"), dict):
            row["static_safety_gate"] = dict(evaluation["static_safety_gate"])
        return row

    def _rejection_diagnostic(self, evaluation: dict[str, Any]) -> dict[str, Any]:
        """Return a compact JSON-safe rejected-candidate diagnostic row."""
        candidate = evaluation.get("candidate")
        row: dict[str, Any] = {
            "reason": str(evaluation.get("reason", "unknown")),
        }
        if isinstance(candidate, HybridRuleCandidate):
            row["command"] = [float(candidate.linear), float(candidate.angular)]
            row["source"] = candidate.source
            if candidate.rollout_sequence:
                row["rollout_sequence"] = [
                    [float(duration), float(linear), float(angular)]
                    for duration, linear, angular in candidate.rollout_sequence
                ]
        for key in (
            "min_static_clearance",
            "hard_static_clearance",
            "arc_padding_m",
            "required_static_clearance",
            "min_dynamic_clearance",
            "collision_radius",
            "obstacle_value",
            "time",
        ):
            value = evaluation.get(key)
            if isinstance(value, int | float | np.integer | np.floating):
                row[key] = float(value)
        if "continuous_static_collision" in evaluation:
            row["continuous_static_collision"] = bool(evaluation.get("continuous_static_collision"))
        return row

    def _evaluate_candidates_for_plan(  # noqa: PLR0913
        self,
        *,
        candidates: list[HybridRuleCandidate],
        observation: dict[str, Any],
        state: dict[str, Any],
        speed_cap: float,
        nearest_ped: float,
        progress_windows: dict[str, float],
        route_corridor: dict[str, Any] | None = None,
        corridor_subgoal: dict[str, Any] | None = None,
        goal_posterior: dict[str, Any] | None = None,
    ) -> tuple[
        list[dict[str, Any]],
        Counter[str],
        Counter[str],
        dict[str, dict[str, int]],
        list[dict[str, Any]],
    ]:
        """Evaluate a candidate set and collect rejection diagnostics.

        Returns:
            tuple: Accepted evaluations, aggregate rejections, moving-command
            rejections, source-level rejections, and compact examples.
        """
        accepted: list[dict[str, Any]] = []
        rejection_counts: Counter[str] = Counter()
        moving_rejection_counts: Counter[str] = Counter()
        rejection_counts_by_source: dict[str, Counter[str]] = {}
        rejected_examples: list[dict[str, Any]] = []
        debug_constraints: Counter[tuple[str, str | None, float | None, float | None]] = Counter()

        for candidate in candidates:
            evaluation = self._evaluate_candidate(
                candidate=candidate,
                observation=observation,
                state=state,
                speed_cap=speed_cap,
                nearest_ped=nearest_ped,
                progress_windows=progress_windows,
                route_corridor=route_corridor,
                strict_static_clearance=bool(corridor_subgoal and corridor_subgoal.get("active")),
                goal_posterior=goal_posterior,
            )
            if bool(evaluation.get("accepted")):
                accepted.append(evaluation)
                continue

            reason = str(evaluation.get("reason", "unknown"))
            if self.config.debug_candidate_evaluator:
                name, threshold_name, threshold = self._debug_rejection_constraint(evaluation)
                debug_constraints[
                    (name, threshold_name, threshold, evaluation.get("arc_padding_m"))
                ] += 1
            rejection_counts[reason] += 1
            source_counts = rejection_counts_by_source.setdefault(candidate.source, Counter())
            source_counts[reason] += 1
            if abs(candidate.linear) > float(self.config.freezing_speed_threshold):
                moving_rejection_counts[reason] += 1
            if len(rejected_examples) < max(int(self.config.top_k_diagnostics), 1):
                rejected_examples.append(self._rejection_diagnostic(evaluation))

        if self.config.debug_candidate_evaluator:
            moving = [item for item in accepted if abs(item["candidate"].linear) > _EPS]
            best_moving = max(moving, key=lambda item: float(item["score"]), default=None)
            self._candidate_evaluator_debug = {
                "speed_cap_m_s": float(speed_cap),
                "constraint_context": {
                    "hard_collision_horizon_s": float(self.config.hard_collision_horizon),
                    "near_human_activation_distance_m": float(
                        self.config.near_human_angular_limit_distance
                    ),
                    "braking_moving_threshold_m_s": float(self.config.freezing_speed_threshold),
                    "physical_robot_radius_m": float(state["robot_radius"]),
                    "physical_pedestrian_radius_m": float(state["ped_radius"]),
                },
                "constraints": [
                    {
                        "constraint": name,
                        "threshold_name": key,
                        "threshold": value,
                        "rejected": count,
                        **({"arc_padding_m": padding} if padding is not None else {}),
                    }
                    for (name, key, value, padding), count in sorted(
                        debug_constraints.items(),
                        key=lambda item: (
                            item[0][0],
                            "" if item[0][1] is None else item[0][1],
                            float("-inf") if item[0][2] is None else item[0][2],
                            float("-inf") if item[0][3] is None else item[0][3],
                        ),
                    )
                ],
                "candidate_count": len(candidates),
                "feasible_moving_count": len(moving),
                "best_feasible_moving": self._candidate_diagnostic(best_moving)
                if best_moving is not None
                else None,
                "moving_epsilon_m_s": _EPS,
            }

        return (
            accepted,
            rejection_counts,
            moving_rejection_counts,
            {
                source: dict(sorted(counts.items()))
                for source, counts in sorted(rejection_counts_by_source.items())
            },
            rejected_examples,
        )

    def _debug_rejection_constraint(
        self, evaluation: dict[str, Any]
    ) -> tuple[str, str | None, float | None]:
        """Name the first hard predicate and its actual threshold for a rejected candidate.

        Returns:
            Constraint name, threshold name, and threshold value in the named units.
        """
        reason = str(evaluation["reason"])
        if reason == "wall_braking_infeasible":
            return (
                reason,
                "exclusion_radius_m",
                float(evaluation["hard_static_clearance"])
                + float(evaluation.get("arc_padding_m", 0)),
            )
        if reason == "static_collision":
            if evaluation.get("continuous_static_collision"):
                return (
                    "exact_body_wall_overlap",
                    "exclusion_radius_m",
                    float(evaluation["hard_static_clearance"])
                    + float(evaluation.get("arc_padding_m", 0)),
                )
            return (
                "occupied_center_cell",
                "obstacle_threshold",
                float(self.config.obstacle_threshold),
            )
        if reason == "static_clearance":
            return (
                reason,
                "required_clearance_m",
                float(
                    evaluation.get("required_static_clearance", evaluation["hard_static_clearance"])
                ),
            )
        if reason in {"dynamic_collision", "braking_infeasible"}:
            return reason, "collision_radius_m", float(evaluation["collision_radius"])
        if reason == "excessive_angular_near_human":
            return (
                reason,
                "max_angular_speed_rad_s",
                float(self.config.near_human_max_angular_speed),
            )
        return f"unknown:{reason}", None, None

    def plan(self, observation: dict[str, Any]) -> tuple[float, float]:  # noqa: PLR0915
        """Return the selected ``(linear, angular)`` command."""
        if self._v4_clearance_braking:
            self._last_v4_speed_safety = None
        self._candidate_evaluator_debug = None
        state = self._extract_state(observation)
        if self._v4_clearance_braking:
            self._v4_last_dt = float(state["dt"])
        robot_pos = state["robot_pos"]
        goal = state["goal"]
        goal_distance = float(np.linalg.norm(goal - robot_pos))
        current_time = float(self._step_index) * float(state["dt"])
        self._record_progress(goal, goal_distance, current_time)
        progress_windows = self._progress_windows(current_time, goal_distance)
        if goal_distance <= float(self.config.goal_tolerance):
            command = (0.0, 0.0)
            self._record_decision(
                mode="GOAL_STOP",
                command=command,
                source="goal_reached",
                score=0.0,
                terms={},
                rejection_counts={},
                top_k=[],
                nearest_ped=float("inf"),
                nearest_static=float("inf"),
                predicted_ttc=float("inf"),
                progress_windows=progress_windows,
                route_corridor=None,
                corridor_subgoal=None,
                route_trace_recovery=None,
            )
            return command

        route_corridor = self._route_corridor_diagnostics(
            state["observation"],
            current_time=current_time,
        )
        nearest_ped = self._nearest_ped_distance(robot_pos, state["ped_pos"])
        if self._v4_clearance_braking:
            speed_cap = self._v4_human_speed_cap(state)
        else:
            speed_cap = self._human_speed_cap(nearest_ped)
        # V4 compares corridor-subgoal, route-trace-recovery, and recovery-score
        # pedestrian gates with surface clearance; v3 keeps centre distance.
        # The near-human turn limit keeps centre distance (see the v4 base
        # config for the reasoning).
        gate_ped = nearest_ped
        if self._v4_clearance_braking:
            clearances = self._v4_surface_clearances(state)
            gate_ped = float(np.min(clearances)) if clearances.size else float("inf")
        self._clearance_context = self._build_clearance_context(observation)
        goal_posterior = self._goal_posterior_signal(observation, state)
        corridor_subgoal = self._corridor_subgoal_activation(
            route_corridor=route_corridor,
            progress_windows=progress_windows,
            nearest_ped=gate_ped,
        )
        route_trace_recovery = self._route_trace_recovery_signal(
            route_corridor=route_corridor,
            progress_windows=progress_windows,
            nearest_ped=gate_ped,
        )
        corridor_subgoal_for_candidates = self._corridor_subgoal_activation_for_trace_recovery(
            corridor_subgoal,
            route_trace_recovery,
        )
        candidates = self._generate_candidates(
            state,
            speed_cap,
            route_corridor=route_corridor,
            corridor_subgoal=corridor_subgoal_for_candidates,
            goal_posterior=goal_posterior,
        )
        (
            accepted,
            rejection_counts,
            moving_rejection_counts,
            rejection_counts_by_source,
            rejected_examples,
        ) = self._evaluate_candidates_for_plan(
            candidates=candidates,
            observation=observation,
            state=state,
            speed_cap=speed_cap,
            nearest_ped=nearest_ped,
            progress_windows=progress_windows,
            route_corridor=route_corridor,
            corridor_subgoal=corridor_subgoal_for_candidates,
            goal_posterior=goal_posterior,
        )

        self._rejection_counts.update(rejection_counts)
        if accepted:
            accepted = self._v4_apply_direction_dwell(accepted)
            accepted.sort(key=lambda item: float(item["score"]), reverse=True)
            recovery_best = self._select_route_trace_recovery_evaluation(
                accepted,
                route_trace_recovery,
            )
            best = recovery_best if recovery_best is not None else accepted[0]
            candidate = best["candidate"]
            command = (float(candidate.linear), float(candidate.angular))
            mode = "ROUTE_TRACE_RECOVERY" if recovery_best is not None else "NORMAL"
            source = candidate.source
            score = float(best["score"])
            terms = best["terms"]
            nearest_static = best["min_static_clearance"]
            predicted_ttc = best["predicted_ttc"]
            actuation_diagnostics = best.get("actuation_diagnostics")
            static_safety_gate = best.get("static_safety_gate")
            top_k = [
                self._candidate_diagnostic(item)
                for item in accepted[: max(int(self.config.top_k_diagnostics), 1)]
            ]
        else:
            # No alternate planner is invoked here. All candidates were rejected
            # by the native hard-safety filters, so the zero command is an explicit
            # native policy decision rather than an execution fallback.
            self._protective_stop_count += 1
            rejection_kinds = set(rejection_counts)
            mode = "PROTECTIVE_STOP"
            if rejection_kinds and rejection_kinds <= {"dynamic_collision"}:
                source = "dynamic_protective_stop"
            elif rejection_kinds and rejection_kinds <= {
                "static_clearance",
                "static_collision",
            }:
                source = "static_protective_stop"
            else:
                source = "safety_protective_stop"
            command = (0.0, 0.0)
            if self._static_recovery_allowed(rejection_counts, gate_ped):
                goal_vec = goal - robot_pos
                goal_heading = float(np.arctan2(goal_vec[1], goal_vec[0]))
                heading_error = _wrap_angle(goal_heading - float(state["heading"]))
                turn_sign = 1.0 if heading_error >= 0.0 else -1.0
                command = (
                    0.0,
                    float(turn_sign * abs(float(self.config.recovery_reorient_angular_speed))),
                )
                mode = "PROTECTIVE_REORIENT"
                source = "static_protective_reorient"
            score = 0.0
            terms = {"freezing_penalty": 1.0}
            nearest_static = self._min_obstacle_clearance(robot_pos, observation)
            actuation_diagnostics = None
            static_safety_gate = None
            predicted_ttc = self._ttc_proxy(
                robot_pos=robot_pos,
                heading=float(state["heading"]),
                command=HybridRuleCandidate(0.0, 0.0, "emergency_stop"),
                ped_pos=state["ped_pos"],
                ped_vel=state["ped_vel"],
            )
            top_k = []

        self._record_decision(
            mode=mode,
            command=command,
            source=source,
            score=score,
            terms=terms,
            rejection_counts=dict(rejection_counts),
            top_k=top_k,
            nearest_ped=nearest_ped,
            nearest_static=nearest_static,
            predicted_ttc=predicted_ttc,
            progress_windows=progress_windows,
            route_corridor=route_corridor,
            corridor_subgoal=corridor_subgoal_for_candidates,
            route_trace_recovery=route_trace_recovery,
            goal_posterior=goal_posterior,
            actuation_diagnostics=actuation_diagnostics,
            static_safety_gate=static_safety_gate,
            rejected_examples=rejected_examples,
            moving_rejection_counts=dict(moving_rejection_counts),
            rejection_counts_by_source=rejection_counts_by_source,
        )
        return command

    def _static_recovery_allowed(self, rejection_counts: Counter[str], nearest_ped: float) -> bool:
        """Return whether a rotate-in-place static recovery is safe enough to try.

        Returns:
            bool: True when static-clearance rejection dominates and no pedestrian is too close.
        """
        if not bool(self.config.recovery_enabled):
            return False
        if nearest_ped < float(self.config.slow_distance_human):
            return False
        static_rejections = int(rejection_counts.get("static_clearance", 0)) + int(
            rejection_counts.get("static_collision", 0)
        )
        dynamic_rejections = int(rejection_counts.get("dynamic_collision", 0))
        return static_rejections > 0 and static_rejections >= dynamic_rejections

    def _record_decision(  # noqa: PLR0913
        self,
        *,
        mode: str,
        command: tuple[float, float],
        source: str,
        score: float,
        terms: dict[str, Any],
        rejection_counts: dict[str, int],
        top_k: list[dict[str, Any]],
        nearest_ped: float,
        nearest_static: float,
        predicted_ttc: float,
        progress_windows: dict[str, float],
        route_corridor: dict[str, Any] | None = None,
        corridor_subgoal: dict[str, Any] | None = None,
        route_trace_recovery: dict[str, Any] | None = None,
        goal_posterior: dict[str, Any] | None = None,
        actuation_diagnostics: dict[str, Any] | None = None,
        static_safety_gate: dict[str, Any] | None = None,
        rejected_examples: list[dict[str, Any]] | None = None,
        moving_rejection_counts: dict[str, int] | None = None,
        rejection_counts_by_source: dict[str, dict[str, int]] | None = None,
    ) -> None:
        """Persist selected-command diagnostics and update state."""
        self._last_command = (float(command[0]), float(command[1]))
        self._recent_commands.append(self._last_command)
        self._selected_source_counts[str(source)] += 1
        if self._v4_clearance_braking:
            self._record_v4_mechanisms(source, terms, rejection_counts)
        self._step_index += 1
        unavailable_counts, unavailable_examples = self._unavailable_diagnostics(corridor_subgoal)
        self._unavailable_counts.update(unavailable_counts)
        self._last_decision = {
            "planner_variant": self.config.planner_variant,
            "value_scorer": self._value_scorer_metadata(),
            "proxemic_costmap": self._proxemic_costmap_metadata(),
            "planner_mode": mode,
            "selected_command": [float(command[0]), float(command[1])],
            "selected_source": source,
            "selected_score": float(score),
            "selected_terms": {
                key: float(value)
                for key, value in terms.items()
                if isinstance(value, int | float | np.integer | np.floating)
            },
            "top_k": top_k,
            "rejection_counts": dict(sorted(rejection_counts.items())),
            "moving_rejection_counts": dict(sorted((moving_rejection_counts or {}).items())),
            "rejection_counts_by_source": rejection_counts_by_source or {},
            "rejected_examples": rejected_examples or [],
            "unavailable_counts": dict(sorted(unavailable_counts.items())),
            "unavailable_examples": unavailable_examples,
            "nearest_pedestrian_distance": _finite_or_none(nearest_ped),
            "nearest_static_obstacle_distance": _finite_or_none(nearest_static),
            "predicted_ttc": _finite_or_none(predicted_ttc),
            "progress_windows": {key: float(value) for key, value in progress_windows.items()},
            "route_corridor": route_corridor,
            "corridor_subgoal": corridor_subgoal,
            "route_trace_recovery": route_trace_recovery,
            "goal_posterior_avoidance": goal_posterior,
            "selected_actuation_diagnostics": actuation_diagnostics,
            "selected_static_safety_gate": static_safety_gate,
        }
        if self.config.debug_candidate_evaluator:
            debug = copy.deepcopy(self._candidate_evaluator_debug) or {
                "constraints": [],
                "candidate_count": 0,
                "feasible_moving_count": 0,
                "best_feasible_moving": None,
                "moving_epsilon_m_s": _EPS,
            }
            stopped = abs(command[0]) <= _EPS
            debug["chosen_stop"] = stopped
            debug["stop_kind"] = (
                (
                    "GOAL"
                    if mode == "GOAL_STOP"
                    else ("PREFERRED" if debug["feasible_moving_count"] else "FORCED")
                )
                if stopped
                else None
            )
            self._last_decision["candidate_evaluator_debug"] = debug
        if self._v4_clearance_braking:
            # v4-only keys; v3 decision payloads stay byte-identical.
            self._v4_angular_estimate = self._v4_step_angular(
                float(command[1]), self._v4_angular_estimate, self._v4_last_dt
            )
            self._last_decision["speed_safety"] = (
                dict(self._last_v4_speed_safety) if self._last_v4_speed_safety else None
            )
            self._last_decision["state_sources"] = dict(self._v4_state_sources)
            dwell = self._v4_reverse_dwell_s()
            if dwell > 0.0:
                # Only when experimental reverse is selected and the plant can reverse.
                self._v4_update_travel_sign(float(command[0]))
                self._last_decision["reverse_direction_dwell"] = {
                    "dwell_s": dwell,
                    "travel_sign": self._v4_travel_sign,
                    "travel_sign_age_s": self._v4_travel_sign_age_s,
                    "filtered_candidates_total": self._v4_dwell_filtered_count,
                }

    def _record_v4_mechanisms(
        self, source: str, terms: dict[str, Any], rejection_counts: dict[str, int]
    ) -> None:
        """Record the first veto and selected escape use at a zero-based planner step."""
        braking = self._braking_rejection_total(rejection_counts)
        if self._guard_first_step is None and self._guard_rejection_total(
            rejection_counts, braking
        ):
            self._guard_first_step = self._step_index
        if self._braking_first_step is None and braking:
            self._braking_first_step = self._step_index
        if (
            source in {"reverse_escape", "corridor_subgoal"}
            or terms.get("static_clearance_escape", 0.0) > 0.0
            or terms.get("static_corridor_transit", 0.0) > 0.0
            or (
                terms.get("static_recenter", 0.0) > 0.0 and self.config.static_recenter_weight > 0.0
            )
        ):
            if self._escape_first_step is None:
                self._escape_first_step = self._step_index
            self._escape_steps += 1

    @staticmethod
    def _braking_rejection_total(counts: dict[str, int]) -> int:
        """Count pedestrian and wall stopping-distance vetoes.

        Returns:
            Number of braking vetoes.
        """
        return counts.get("braking_infeasible", 0) + counts.get("wall_braking_infeasible", 0)

    @staticmethod
    def _guard_rejection_total(counts: dict[str, int], braking: int) -> int:
        """Count candidate vetoes controlled by the v4 hard-guard switch.

        Returns:
            Number of static, dynamic and braking vetoes.
        """
        return (
            counts.get("static_collision", 0)
            + counts.get("static_clearance", 0)
            + counts.get("dynamic_collision", 0)
            + braking
        )

    def _v4_speed_safety_metadata(self) -> dict[str, Any]:
        """Return episode-level v4 speed-safety metadata (thresholds and drive limits)."""
        limits = dict(self._v4_drive_limits())
        payload = {
            "model": HYBRID_RULE_V4_CLEARANCE_BRAKING_VARIANT,
            "clearance_reference": "surface",
            "stop_clearance_human": float(self.config.v4_stop_clearance_human),
            "slow_clearance_human": float(self.config.v4_slow_clearance_human),
            "moderate_clearance_human": float(self.config.v4_moderate_clearance_human),
            "braking_margin": float(self.config.v4_braking_margin),
            "braking_check_enabled": bool(self.config.v4_braking_check_enabled),
            "effective_max_linear_speed": float(self._v4_effective_max_speed()),
            "effective_max_angular_speed": float(self._max_angular_speed()),
            "drive_limits": limits,
            # Decisions in which the moderate level set the speed limit, and the first of them.
            "moderate_band_binding_steps": self._moderate_band_binding_steps,
            "moderate_band_first_binding": self._moderate_band_first_binding,
            "bound_timestep": _finite_or_none(self._v4_bound_timestep),
            "state_sources": dict(self._v4_state_sources),
            "surface_clearance_gates": [
                "corridor_subgoal_min_nearest_ped_distance",
                "route_trace_recovery_min_nearest_ped_distance",
                "slow_distance_human (deadlock escape and static recenter)",
            ],
            "centre_distance_gates": ["near_human_angular_limit_distance"],
        }
        if self.config.v4_moderate_band_people != "all":
            payload["moderate_band_people"] = self.config.v4_moderate_band_people
            payload["moderate_band_released_steps"] = self._moderate_band_released_steps
        if self.config.v4_predictive_braking_enabled:
            payload.update(
                model="predictive_stopping_tube_v1",
                prediction_speed_error=float(self.config.v4_prediction_speed_error),
                prediction_guarantee="conditional_on_pedestrian_error_tube",
                radial_speed_bands_enabled=False,
            )
        return payload

    def diagnostics(self) -> dict[str, Any]:
        """Return aggregate planner diagnostics for benchmark episode metadata."""
        payload = self._diagnostics_payload()
        if self._v4_clearance_braking:
            payload["speed_safety"] = self._v4_speed_safety_metadata()
            braking = self._braking_rejection_total(self._rejection_counts)
            payload["hybrid_mechanism"] = {
                "guard_candidate_rejections": self._guard_rejection_total(
                    self._rejection_counts, braking
                ),
                "guard_first_step": self._guard_first_step,
                "braking_candidate_rejections": braking,
                "braking_first_step": self._braking_first_step,
                "escape_steps": self._escape_steps,
                "escape_first_step": self._escape_first_step,
            }
        return payload

    def _diagnostics_payload(self) -> dict[str, Any]:
        """Return the shared (v0-v3 compatible) aggregate diagnostics payload."""
        return {
            "planner_variant": self.config.planner_variant,
            "value_scorer": self._value_scorer_metadata(),
            "proxemic_costmap": self._proxemic_costmap_metadata(),
            "actuation_scoring": self._actuation_scoring_metadata(),
            "goal_posterior_avoidance": self._goal_posterior_metadata(),
            "steps": int(self._step_index),
            "selected_source_counts": dict(sorted(self._selected_source_counts.items())),
            "rejection_counts": dict(sorted(self._rejection_counts.items())),
            "unavailable_counts": dict(sorted(self._unavailable_counts.items())),
            "fallback_count": int(self._fallback_count),
            "protective_stop_count": int(self._protective_stop_count),
            "last_decision": dict(self._last_decision) if self._last_decision else None,
        }

    def last_decision(self) -> dict[str, Any] | None:
        """Return the latest selected-command diagnostics for step-level tooling."""
        return dict(self._last_decision) if self._last_decision else None

    def _value_scorer_metadata(self) -> dict[str, Any] | None:
        """Return clean-room value-scorer metadata for experimental variants."""
        if not self.config.planner_variant.startswith("tentabot_value_scorer_"):
            return None
        return {
            "profile": str(self.config.value_scorer_profile),
            "training_source": str(self.config.value_scorer_training_source),
            "candidate_lattice": "hybrid_rule_local_planner",
            "static_safety_gate_enabled": bool(self.config.static_safety_gate_enabled),
            "route_trace_recovery_enabled": bool(self.config.route_trace_recovery_enabled),
            "source_parity_claim": False,
            "upstream_code_used": False,
            "observation_scope": (
                "route_progress, static_clearance, pedestrian_distance_ttc, "
                "route_arc_progress, smoothness, and command_bounds"
            ),
        }

    def _unavailable_diagnostics(
        self, corridor_subgoal: dict[str, Any] | None
    ) -> tuple[dict[str, int], list[dict[str, Any]]]:
        """Return candidate-source unavailable diagnostics for optional sources."""
        counts: dict[str, int] = {}
        examples: list[dict[str, Any]] = []
        if isinstance(corridor_subgoal, dict) and not bool(corridor_subgoal.get("active")):
            reason = str(corridor_subgoal.get("reason", "unavailable"))
            counts["corridor_subgoal"] = 1
            examples.append({"source": "corridor_subgoal", "reason": reason})
        return counts, examples


def _expand_nested_proxemic_costmap_config(raw: dict[str, Any]) -> dict[str, Any]:
    """Flatten optional nested proxemic-layer config into planner fields.

    Returns:
        dict[str, Any]: Planner config mapping with proxemic fields expanded.
    """
    proxemic_layer = raw.pop("proxemic_costmap", None)
    if proxemic_layer is None:
        return raw
    if not isinstance(proxemic_layer, dict):
        raise ValueError("proxemic_costmap must be a mapping when provided")
    proxemic_config = build_proxemic_costmap_config(proxemic_layer)
    raw.update(
        {
            "proxemic_costmap_enabled": proxemic_config.enabled,
            "proxemic_costmap_personal_radius": proxemic_config.personal_radius,
            "proxemic_costmap_social_radius": proxemic_config.social_radius,
            "proxemic_costmap_personal_weight": proxemic_config.personal_weight,
            "proxemic_costmap_social_weight": proxemic_config.social_weight,
            "proxemic_costmap_velocity_elongation_factor": (
                proxemic_config.velocity_elongation_factor
            ),
            "proxemic_costmap_max_cost": proxemic_config.max_cost,
            "proxemic_costmap_decay_function": proxemic_config.decay_function,
        }
    )
    return raw


def build_hybrid_rule_local_planner_config(
    cfg: dict[str, Any] | None,
) -> HybridRuleLocalPlannerConfig:
    """Build a typed config from a YAML mapping.

    Returns:
        HybridRuleLocalPlannerConfig: Parsed planner config.
    """
    if not isinstance(cfg, dict):
        return HybridRuleLocalPlannerConfig()

    raw = _expand_nested_proxemic_costmap_config(copy.deepcopy(cfg))
    defaults = HybridRuleLocalPlannerConfig()
    field_map = {field.name: getattr(defaults, field.name) for field in fields(defaults)}
    kwargs: dict[str, Any] = {}
    for key, value in raw.items():
        if key not in field_map:
            continue
        if key == "lookahead_distances":
            if isinstance(value, list | tuple):
                kwargs[key] = tuple(float(item) for item in value)
            continue
        default = field_map[key]
        if isinstance(default, bool):
            kwargs[key] = _coerce_config_bool(key, value)
        elif isinstance(default, int):
            kwargs[key] = int(value)
        elif isinstance(default, float):
            kwargs[key] = float(value)
        elif isinstance(default, str):
            kwargs[key] = str(value)
        else:
            kwargs[key] = value
    return HybridRuleLocalPlannerConfig(**kwargs)


def _coerce_config_bool(key: str, value: Any) -> bool:
    """Parse booleans from YAML/CLI-style config values without Python truthiness traps.

    Returns:
        bool: Parsed boolean value.
    """
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"true", "1", "yes", "on"}:
            return True
        if normalized in {"false", "0", "no", "off"}:
            return False
    if isinstance(value, int) and value in {0, 1}:
        return bool(value)
    raise ValueError(f"Expected boolean-compatible value for hybrid rule config '{key}'.")


__all__ = [
    "HYBRID_RULE_V4_CLEARANCE_BRAKING_VARIANT",
    "HybridRuleCandidate",
    "HybridRuleLocalPlannerAdapter",
    "HybridRuleLocalPlannerConfig",
    "braking_speed_limit",
    "build_hybrid_rule_local_planner_config",
    "stopping_distance",
]
