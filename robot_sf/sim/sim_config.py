"""Configuration dataclasses for simulator timing and pedestrian behavior."""

from dataclasses import InitVar, asdict, dataclass, field, fields, replace
from enum import StrEnum
from math import ceil, isfinite, pi
from typing import Any

from pysocialforce.config import (
    FOUNDATION_DESIRED_SPEED_M_S,
    FOUNDATION_PED_RADIUS_M,
    FOUNDATION_WALL_PAIRS,
    resolve_obstacle_force_law_with_mode,
    resolve_social_force_kernel_version_with_mode,
)
from pysocialforce.scene import normalize_integration_scheme

from robot_sf.nav.map_config import (
    normalize_goal_completion_policy,
    normalize_robot_goal_sampling_policy,
)
from robot_sf.ped_npc.adversial_ped_force import AdversarialPedForceConfig
from robot_sf.ped_npc.ped_robot_force import (
    POSITION_ONLY_ROBOT_FORCE,
    TTC_ROBOT_FORCE,
    PedRobotForceConfig,
)
from robot_sf.ped_npc.residual_adversary import (
    ResidualAdversaryConfig,
    _normalize_residual_adversary_config,
)
from robot_sf.sim.pedestrian_model_variants import (
    HSFM_ALIGNMENT_TORQUE_V1,
    HSFM_ANISOTROPIC_FOV_V1,
    HSFM_TTC_PREDICTIVE_V1,
    HSFM_ZANLUNGO_COLLISION_PREDICTION_V1,
    normalize_pedestrian_model,
)
from robot_sf.sim.pedestrian_speed_model import (
    FOUNDATION_SPEED_MODEL,
    LEGACY_SPEED_MODEL,
    PEDESTRIAN_SPEED_ARMS,
    PEDESTRIAN_SPEED_MODELS,
    UNIFORM_SPEED_ARM,
)
from robot_sf.sim.pedestrian_speed_tiers import (
    desired_speed_params_for_tier,
    normalize_ped_speed_tier,
)


class _InferredPedestrianSpeedModel(StrEnum):
    """Keep the origin when dataclasses.replace passes a resolved InitVar back in."""

    LEGACY_DEFAULT = LEGACY_SPEED_MODEL
    FOUNDATION_WALL = FOUNDATION_SPEED_MODEL


def _restore_nested_config(value: Any, config_type: type[Any]) -> Any:
    """Rebuild a nested dataclass config from a serialized mapping.

    Returns:
        The reconstructed config for mappings, or the original value otherwise.
    """
    if isinstance(value, dict):
        return config_type(**value)
    return value


@dataclass(frozen=True)
class TtcPredictiveForceConfig:
    """Opt-in TTC predictive pedestrian force parameters."""

    enabled: bool = False
    tau0_s: float = 1.0
    horizon_s: float = 3.0
    force_scale: float = 1.0
    max_force: float = 5.0
    include_ped_ped: bool = True
    include_robot_proxy: bool = False

    def __post_init__(self) -> None:
        """Validate finite positive predictive-force parameters."""
        if not isfinite(self.tau0_s) or self.tau0_s <= 0:
            raise ValueError("ttc_predictive_force.tau0_s must be > 0")
        if not isfinite(self.horizon_s) or self.horizon_s <= 0:
            raise ValueError("ttc_predictive_force.horizon_s must be > 0")
        if not isfinite(self.force_scale) or self.force_scale < 0:
            raise ValueError("ttc_predictive_force.force_scale must be >= 0")
        if not isfinite(self.max_force) or self.max_force <= 0:
            raise ValueError("ttc_predictive_force.max_force must be > 0")


def _normalize_ttc_predictive_force_config(
    value: TtcPredictiveForceConfig | dict,
) -> TtcPredictiveForceConfig:
    """Return a validated TTC predictive force config."""
    if isinstance(value, TtcPredictiveForceConfig):
        return value
    if isinstance(value, dict):
        return TtcPredictiveForceConfig(**value)
    raise ValueError("ttc_predictive_force must be a TtcPredictiveForceConfig")


@dataclass(frozen=True)
class ZanlungoCollisionPredictionConfig:
    """Opt-in Zanlungo et al. (2011) collision-prediction force parameters."""

    enabled: bool = False
    interaction_strength: float = 1.13
    interaction_range_m: float = 0.71
    anisotropy_lambda: float = 0.29
    angle_threshold_rad: float = pi / 4
    max_force: float = 5.0
    include_ped_ped: bool = True

    def __post_init__(self) -> None:
        """Validate finite collision-prediction parameters."""
        if not isfinite(self.interaction_strength) or self.interaction_strength < 0:
            raise ValueError("zanlungo_collision_prediction.interaction_strength must be >= 0")
        if not isfinite(self.interaction_range_m) or self.interaction_range_m <= 0:
            raise ValueError("zanlungo_collision_prediction.interaction_range_m must be > 0")
        if not isfinite(self.anisotropy_lambda) or not 0 <= self.anisotropy_lambda <= 1:
            raise ValueError(
                "zanlungo_collision_prediction.anisotropy_lambda must be within [0, 1]"
            )
        if (
            not isfinite(self.angle_threshold_rad)
            or self.angle_threshold_rad <= 0
            or self.angle_threshold_rad > pi
        ):
            raise ValueError(
                "zanlungo_collision_prediction.angle_threshold_rad must be within (0, pi]"
            )
        if not isfinite(self.max_force) or self.max_force <= 0:
            raise ValueError("zanlungo_collision_prediction.max_force must be > 0")


def _normalize_zanlungo_collision_prediction_config(
    value: ZanlungoCollisionPredictionConfig | dict,
) -> ZanlungoCollisionPredictionConfig:
    """Return a validated Zanlungo collision-prediction config."""
    if isinstance(value, ZanlungoCollisionPredictionConfig):
        return value
    if isinstance(value, dict):
        return ZanlungoCollisionPredictionConfig(**value)
    raise ValueError(
        "zanlungo_collision_prediction must be a ZanlungoCollisionPredictionConfig or dict"
    )


def _pedestrian_model_ttc_config(
    pedestrian_model: str,
    ttc_config: TtcPredictiveForceConfig,
) -> TtcPredictiveForceConfig:
    """Enable TTC provenance when the predictive pedestrian-model selector is active.

    Returns:
        The original or selector-adjusted TTC predictive force config.
    """
    if pedestrian_model == HSFM_TTC_PREDICTIVE_V1 and not ttc_config.enabled:
        return replace(ttc_config, enabled=True)
    return ttc_config


def _pedestrian_model_zanlungo_config(
    pedestrian_model: str,
    config: ZanlungoCollisionPredictionConfig,
) -> ZanlungoCollisionPredictionConfig:
    """Enable Zanlungo provenance when its pedestrian-model selector is active.

    Returns:
        Original or selector-enabled collision-prediction config.
    """
    if pedestrian_model == HSFM_ZANLUNGO_COLLISION_PREDICTION_V1 and not config.enabled:
        return replace(config, enabled=True)
    return config


@dataclass(frozen=True)
class AnisotropicFovConfig:
    """Opt-in anisotropic field-of-view attenuation parameters."""

    enabled: bool = False
    cone_half_angle_rad: float = 1.5707963267948966
    rear_weight: float = 0.1

    def __post_init__(self) -> None:
        """Validate finite bounded FoV parameters."""
        if (
            not isfinite(self.cone_half_angle_rad)
            or not 0 <= self.cone_half_angle_rad <= 3.141592653589793
        ):
            raise ValueError("anisotropic_fov.cone_half_angle_rad must be within [0, pi]")
        if not isfinite(self.rear_weight) or not 0 <= self.rear_weight <= 1:
            raise ValueError("anisotropic_fov.rear_weight must be within [0, 1]")


def _normalize_anisotropic_fov_config(
    value: AnisotropicFovConfig | dict,
) -> AnisotropicFovConfig:
    """Return validated anisotropic FoV config."""
    if isinstance(value, AnisotropicFovConfig):
        return value
    if isinstance(value, dict):
        return AnisotropicFovConfig(**value)
    raise ValueError("anisotropic_fov must be an AnisotropicFovConfig or dict")


def _pedestrian_model_anisotropic_fov_config(
    pedestrian_model: str,
    fov_config: AnisotropicFovConfig,
) -> AnisotropicFovConfig:
    """Enable anisotropic FoV provenance when selected via pedestrian model.

    Returns:
        Updated FoV config with ``enabled=True`` when the selector activates it.
    """
    if pedestrian_model == HSFM_ANISOTROPIC_FOV_V1 and not fov_config.enabled:
        return replace(fov_config, enabled=True)
    return fov_config


@dataclass(frozen=True)
class AlignmentTorqueConfig:
    """Opt-in HSFM body-orientation alignment-torque parameters.

    The alignment torque decouples pedestrian body orientation ``phi`` from the instantaneous
    force/velocity direction: instead of snapping to the desired direction each step, ``phi``
    is driven toward it by a damped second-order torque (``k_theta`` stiffness, ``k_omega``
    damping) with a bounded angular speed. Critical damping is ``k_omega = 2 * sqrt(k_theta)``.
    """

    enabled: bool = False
    k_theta: float = 4.0
    k_omega: float = 4.0
    max_angular_speed_rad_s: float = 3.141592653589793

    def __post_init__(self) -> None:
        """Validate finite positive alignment-torque parameters."""
        if not isfinite(self.k_theta) or self.k_theta <= 0:
            raise ValueError("alignment_torque.k_theta must be > 0")
        if not isfinite(self.k_omega) or self.k_omega < 0:
            raise ValueError("alignment_torque.k_omega must be >= 0")
        if not isfinite(self.max_angular_speed_rad_s) or self.max_angular_speed_rad_s <= 0:
            raise ValueError("alignment_torque.max_angular_speed_rad_s must be > 0")


def _normalize_alignment_torque_config(
    value: AlignmentTorqueConfig | dict,
) -> AlignmentTorqueConfig:
    """Return a validated alignment-torque config."""
    if isinstance(value, AlignmentTorqueConfig):
        return value
    if isinstance(value, dict):
        return AlignmentTorqueConfig(**value)
    raise ValueError("alignment_torque must be an AlignmentTorqueConfig or dict")


def _pedestrian_model_alignment_torque_config(
    pedestrian_model: str,
    alignment_config: AlignmentTorqueConfig,
) -> AlignmentTorqueConfig:
    """Enable alignment-torque provenance when the selector is active.

    Returns:
        Updated config with ``enabled=True`` when the selector activates it.
    """
    if pedestrian_model == HSFM_ALIGNMENT_TORQUE_V1 and not alignment_config.enabled:
        return replace(alignment_config, enabled=True)
    return alignment_config


FOUNDATION_STOPPED_ROBOT_SURFACE_GAP_M = 0.36

#: Pedestrian responses to the robot, in the declaration order of their init variables.
_ROBOT_RESPONSE_SETTINGS = (
    "pedestrian_robot_reaction_delay_s",
    "pedestrian_robot_line_of_sight",
    "stopped_robot_surface_gap_m",
    "pedestrian_robot_steering",
    "pedestrian_robot_braking",
)
#: Response settings that are switches rather than numbers.
_ROBOT_RESPONSE_SWITCHES = (
    "pedestrian_robot_line_of_sight",
    "pedestrian_robot_steering",
    "pedestrian_robot_braking",
    "pedestrian_following_speed",
    "robot_route_again_after_standing",
)
#: Settings checked on assignment, in the declaration order of their init variables.
_CHECKED_SETTINGS = (
    *_ROBOT_RESPONSE_SETTINGS,
    "pedestrian_following_speed",
    "robot_route_again_margin_m",
    "robot_route_again_after_standing",
)


def _checked_setting(name: str, value: Any) -> float | bool | None:
    """Validate one setting of the people's response, their following or the robot's new route.

    Returns:
        The delay, gap or margin as a float, the switch, or None for a margin that is off.

    Raises:
        TypeError: For a nonnumeric delay or gap, or a non-bool switch.
        ValueError: For a negative or non-finite delay or gap.
    """
    if name in _ROBOT_RESPONSE_SWITCHES:
        if type(value) is not bool:
            raise TypeError(f"{name} must be bool")
        return value
    if name == "robot_route_again_margin_m" and value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise TypeError(f"{name} must be a number")
    if not isfinite(float(value)) or value < 0:
        raise ValueError(f"{name} must be finite and >= 0")
    return float(value)


@dataclass(eq=False)
class SimulationSettings:
    """
    Configuration settings for the simulation.
    """

    sim_time_in_secs: float = 200.0
    """Simulation time in seconds"""

    time_per_step_in_secs: float = 0.1
    """Time per step in seconds"""

    action_latency_steps: int = 0
    """Discrete control-to-actuation delay; zero preserves immediate action execution."""

    action_latency_ms: float | None = None
    """Optional requested control-to-actuation delay in milliseconds.

    The simulator executes only whole steps. When this field is set, it takes
    precedence over ``action_latency_steps`` and is rounded up to the first
    whole step that does not understate the requested delay.
    """

    pedestrian_integration_scheme: str = "semi_implicit_euler"
    """Pedestrian position-update scheme; defaults to the historical semi-implicit update."""

    oracle_force_trace_enabled: bool = False
    """Capture privileged per-force and speed-cap diagnostics when explicitly enabled.

    This implementation-integrity surface is disabled by default and never enters
    actor observations or planner inputs.
    """

    sampler_capture_enabled: bool = False
    """Record pedestrian spawn-sampler decisions and route assignments when enabled.

    The per-episode capture is retained on the simulator for trace provenance and
    never enters actor observations or planner inputs. Disabled by default.
    """

    peds_speed_mult: float = 1.3
    """Pedestrian speed multiplier"""

    pedestrian_model: str = "social_force_default"
    """Pedestrian dynamics model selector."""

    ttc_predictive_force: TtcPredictiveForceConfig = field(default_factory=TtcPredictiveForceConfig)
    """TTC predictive force settings used by ``hsfm_ttc_predictive_v1``."""

    zanlungo_collision_prediction: ZanlungoCollisionPredictionConfig = field(
        default_factory=ZanlungoCollisionPredictionConfig
    )
    """Collision-prediction settings used by ``hsfm_zanlungo_collision_prediction_v1``."""

    anisotropic_fov: AnisotropicFovConfig = field(default_factory=AnisotropicFovConfig)
    """Anisotropic field-of-view settings used by ``hsfm_anisotropic_fov_v1``."""

    alignment_torque: AlignmentTorqueConfig = field(default_factory=AlignmentTorqueConfig)
    """Body-orientation alignment-torque settings used by ``hsfm_alignment_torque_v1``."""

    difficulty: int = 0
    """Difficulty level"""

    pedestrian_seed: int | None = None
    """Episode seed for private pedestrian random streams; set by env reset/factory."""

    groups: float | None = None
    """Large-crowd expected fraction of pedestrians in multi-person groups.

    Last-group truncation lowers the realised fraction in small crowds; this
    does not allocate an exact fraction per reset. None retains the default law.
    """

    max_peds_per_group: int = 3
    """Maximum number of pedestrians per group"""

    ped_radius: float = 0.4
    """Pedestrian radius"""

    pedestrian_uncertainty_envelope_enabled: bool = False
    """Whether planner configs should opt into horizon-dependent pedestrian inflation."""

    pedestrian_uncertainty_alpha_mps: float = 0.0
    """Linear pedestrian-envelope inflation rate in metres per second."""

    goal_radius: float = 1.0
    """Goal radius"""

    goal_completion_policy: str | None = None
    """Optional versioned route-success policy override.

    ``None`` preserves map/default resolution to the historical
    ``waypoint_radius_v1`` policy.  ``goal_zone_entry_v1`` must be selected
    explicitly for completion by rectangle entry or arrival within
    ``GOAL_ZONE_TARGET_TOLERANCE_M`` of the sampled target point.
    """

    robot_goal_sampling_policy: str | None = None
    """Optional versioned robot target sampling policy.

    ``None`` preserves historical centre-only goal sampling. The explicit
    ``footprint_clearance_v1`` opt-in rejects targets within the robot radius
    plus spawn-clearance margin of a wall or map bound. ``footprint_clearance_v2``
    also draws again every target nearer to a wall than ``ROBOT_GOAL_WALL_DISTANCE_M``
    beyond the robot radius; all other targets and random draws stay the same.
    """

    stack_steps: int = 3
    """Deprecated alias for observation history depth.

    Prefer ``observation_stack.stack_steps`` on environment configuration objects.
    """

    use_next_goal: bool = True
    """Whether to use the next goal in the path as the current goal"""

    prf_config: PedRobotForceConfig = field(default_factory=PedRobotForceConfig)
    """Pedestrian-robot force configuration"""

    apf_config: AdversarialPedForceConfig = field(default_factory=AdversarialPedForceConfig)
    """Adversarial pedestrian force configuration"""

    residual_adversary: ResidualAdversaryConfig = field(default_factory=ResidualAdversaryConfig)
    """Bounded residual-control reactive adversary configuration (issue #4360).

    Opt-in and off by default. When ``is_active`` the simulator adds a bounded
    residual acceleration to the nominal pedestrian forces every step, perturbing
    (not replacing) the Social Force base law at a 0.5 s macro-action cadence.
    Capability-only: no benchmark, metric, or paper-facing claim.
    """

    ped_density_by_difficulty: list[float] = field(default_factory=lambda: [0.01, 0.02, 0.04, 0.08])
    """Pedestrian density by difficulty level"""
    max_total_pedestrians: int | None = None
    """Optional upper bound for pedestrians used to size SocNav structured observations."""
    route_spawn_distribution: str = "cluster"
    """Route pedestrian spawn distribution: "cluster" (default) or "spread"."""
    route_spawn_jitter_frac: float = 0.0
    """Fraction of spacing used as jitter when route_spawn_distribution='spread'."""
    route_spawn_seed: int | None = None
    """Optional RNG seed for route spawn placement/jitter."""

    archetype_composition: dict[str, float] | None = None
    """Optional pedestrian behavior-archetype composition for route/crowd spawning."""
    archetype_speed_factors: dict[str, float] | None = None
    """Optional archetype desired-speed factors used with ``archetype_composition``."""
    archetype_seed: int | None = None
    """Optional RNG seed for deterministic archetype assignment."""
    response_law_composition: dict[str, float] | None = None
    """Optional pedestrian response-law composition for route/crowd spawning."""
    response_law_seed: int | None = None
    """Optional RNG seed for deterministic response-law assignment."""
    population_size: int | None = None
    """Optional override to force exact population size spawned (issue #3574)."""
    pedestrian_control_trace_labels: list[dict[str, Any]] | None = None
    """Optional per-pedestrian response-law labels (issue #3574).

    Each entry maps a ``simulator_index`` to a ``response_law`` (e.g. ``non_yielding``)
    consumed by the simulator to build ``PedRobotForce`` response multipliers. Declared
    as a first-class field (issue #4618 R3) instead of being attached dynamically so the
    attribute is type-checked and discoverable on ``SimulationSettings``.
    """

    non_reactive_response_multiplier: float = 0.0
    """Response multiplier for non-reactive/non-yielding pedestrians (issue #4850).

    This knob controls the strength of pedestrian-robot repulsion for pedestrians
    configured with response_law='non_reactive' or 'non_yielding'. The default value
    of 0.0 preserves the existing semantics where such pedestrians do not respond
    to the robot at all.
    """

    hesitating_response_multiplier: float = 1.0
    """Repulsion multiplier for hesitating pedestrians (issue #4974).

    Controls the strength of pedestrian-robot repulsion for pedestrians configured
    with response_law='hesitating'. This is the model-side "optional hesitation
    state": a value greater than 1.0 models the larger robot-clearance margins
    documented in field observations of sidewalk delivery robots (Weinberg et al.
    2023; Gehrke et al. 2023). The default of 1.0 preserves the existing force for
    any pedestrian not explicitly marked hesitating. This is a clearance-margin
    modeling proxy, not a calibrated dataset fit; plausible ranges are documented
    in ``configs/scenarios/archetypes/issue_4974_field_observed_ped_robot.yaml``.
    """

    peds_reset_follow_route_at_start: bool = False
    """Whether pedestrians following routes should reset to the start of their routes"""
    ped_speed_tier: str | None = None
    """Pedestrian desired-speed tier axis (issue #4972): ``slow`` (~0.65 m/s,
    matches the legacy default), ``typical`` (~1.3 m/s preferred walking speed,
    Moussaïd et al. 2010), or ``brisk`` (~1.6 m/s). ``None`` (default)
    preserves the legacy spawn-coupled ``peds_speed_mult * initial_speed``
    derivation. Explicit ``desired_speed_mean``/``desired_speed_std`` override
    the tier mapping."""
    desired_speed_mean: float | None = None
    """Optional decoupled per-pedestrian desired (preferred) walking speed mean
    (m/s). When set, the goal-driving speed is drawn from a truncated normal
    distribution instead of ``peds_speed_mult * initial_speed`` (issue #4972)."""
    desired_speed_std: float | None = None
    """Optional standard deviation (m/s) of the decoupled desired-speed
    distribution. Ignored unless ``desired_speed_mean`` (or ``ped_speed_tier``)
    is set."""
    desired_speed_seed: int | None = None
    """Optional RNG seed for deterministic desired-speed sampling (issue #4972)."""
    debug_without_robot_movement: bool = False
    """Whether to disable robot movement in the simulator for debugging purposes"""

    obstacle_force_law: Any = None
    """Versioned pedestrian obstacle-force law; 0.1.0 retains the legacy default."""

    social_force_kernel_version: InitVar[Any] = None
    """Versioned pedestrian pair-kernel selector; missing preserves 0.0.7."""

    episode_step_limit: InitVar[int | None] = field(default=None, kw_only=True)
    """Explicit whole-step episode budget; None retains duration-based ceiling semantics.

    Campaign runners set this after timestep resolution, avoiding a lossy conversion
    from integer steps to seconds and back. This budget takes precedence over duration.
    """

    group_allocation_mode: InitVar[str] = field(default="legacy", kw_only=True)
    """Group law: legacy (default) or opt-in exact_small_crowd_v1."""

    frozen_wall_distance: InitVar[bool] = field(default=False, kw_only=True)
    """Runtime rounding selected from verified 0.0.8 replay inputs."""

    pedestrian_speed_model: InitVar[str | None] = field(default=None, kw_only=True)
    """Pedestrian speed model (#10526). ``legacy_spawn_coupled_v1`` (default) keeps the
    0.0.8 coupling: desired speed = cap = ``peds_speed_mult`` x spawn speed.
    ``foundation_v0_cap_v1`` gives every pedestrian a desired speed, a cap of 1.3 x that
    speed and an initial speed as separate values; authored ``speed_m_s`` is the desired
    speed. The foundation wall profile selects the foundation model."""

    pedestrian_speed_arm: InitVar[str | None] = field(default=None, kw_only=True)
    """Background-walker desired speeds under the foundation model.

    ``uniform_v1`` uses ``desired_speed_mean``. ``spread_normal_v1`` clips
    N(1.30, 0.20) draws to [0.8, 1.8] m/s. ``spread_truncnormal_v1`` redraws
    N(1.30, 0.26) proposals outside [0.65, 1.95] m/s.
    """

    reset_heading_toward_target: InitVar[bool] = field(default=False, kw_only=True)
    """Opt in to facing the active waypoint at reset. False keeps the 0.0.8 heading."""

    def __setattr__(self, name: str, value: Any) -> None:  # noqa: C901, PLR0912
        """Resolve law assignments immediately and retain selector provenance."""
        if name == "pedestrian_robot_force_law":
            if value is not None and (
                not isinstance(value, str)
                or value not in (POSITION_ONLY_ROBOT_FORCE, TTC_ROBOT_FORCE)
            ):
                raise ValueError(f"unknown pedestrian_robot_force_law: {value!r}")
            object.__setattr__(self, "_pedestrian_robot_force_law", value)
            return
        if name in _CHECKED_SETTINGS:
            object.__setattr__(self, name, _checked_setting(name, value))
            return
        if name == "obstacle_force_law":
            resolved, mode = resolve_obstacle_force_law_with_mode(value)
            object.__setattr__(self, name, resolved)
            object.__setattr__(self, "_obstacle_force_law_resolution_mode", mode)
            if resolved in FOUNDATION_WALL_PAIRS:
                object.__setattr__(self, "ped_radius", FOUNDATION_PED_RADIUS_M)
                object.__setattr__(self, "desired_speed_mean", FOUNDATION_DESIRED_SPEED_M_S)
                object.__setattr__(self, "desired_speed_std", FOUNDATION_WALL_PAIRS[resolved][1])
            return
        if name == "pedestrian_speed_model":
            if value is None or isinstance(value, _InferredPedestrianSpeedModel):
                return
            if value not in PEDESTRIAN_SPEED_MODELS:
                supported = ", ".join(sorted(PEDESTRIAN_SPEED_MODELS))
                raise ValueError(f"pedestrian_speed_model must be one of: {supported}")
            object.__setattr__(self, "_pedestrian_speed_model", value)
            return
        if name == "pedestrian_speed_arm":
            if value is None:
                return
            if value not in PEDESTRIAN_SPEED_ARMS:
                supported = ", ".join(sorted(PEDESTRIAN_SPEED_ARMS))
                raise ValueError(f"pedestrian_speed_arm must be one of: {supported}")
            object.__setattr__(self, "_pedestrian_speed_arm", value)
            return
        if name == "social_force_kernel_version":
            resolved, mode = resolve_social_force_kernel_version_with_mode(value)
            object.__setattr__(self, "_social_force_kernel_version", resolved)
            object.__setattr__(self, "_social_force_kernel_resolution_mode", mode)
            return
        if name == "group_allocation_mode":
            if not isinstance(value, str) or value not in {"legacy", "exact_small_crowd_v1"}:
                raise ValueError("group_allocation_mode must be legacy or exact_small_crowd_v1")
            object.__setattr__(self, "_group_allocation_mode", value)
            return
        if name == "episode_step_limit":
            if value is not None and (type(value) is not int or value <= 0):
                raise ValueError("episode_step_limit must be a positive integer")
            object.__setattr__(self, "_episode_step_limit", value)
            return
        object.__setattr__(self, name, value)

    def __getattribute__(self, name: str) -> Any:  # noqa: C901
        """Expose the runtime selector without adding a default key to legacy config hashes.

        Returns:
            The resolved selector for ``social_force_kernel_version`` or the requested attribute.
        """
        if name == "social_force_kernel_version":
            try:
                return object.__getattribute__(self, "_social_force_kernel_version")
            except AttributeError:
                return resolve_social_force_kernel_version_with_mode(None)[0]
        if name == "group_allocation_mode":
            try:
                return object.__getattribute__(self, "_group_allocation_mode")
            except AttributeError:
                return "legacy"
        if name == "episode_step_limit":
            try:
                return object.__getattribute__(self, "_episode_step_limit")
            except AttributeError:
                return None
        if name == "pedestrian_speed_model":
            explicit_model = getattr(self, "_pedestrian_speed_model", None)
            if explicit_model is not None:
                return explicit_model
            if getattr(self, "obstacle_force_law", None) in FOUNDATION_WALL_PAIRS:
                return _InferredPedestrianSpeedModel.FOUNDATION_WALL
            return _InferredPedestrianSpeedModel.LEGACY_DEFAULT
        if name == "pedestrian_speed_arm":
            try:
                return object.__getattribute__(self, "_pedestrian_speed_arm")
            except AttributeError:
                return UNIFORM_SPEED_ARM
        if name == "pedestrian_robot_force_law":
            return getattr(self, "_pedestrian_robot_force_law", None)
        return object.__getattribute__(self, name)

    pedestrian_robot_force_law: InitVar[str | None] = field(default=None, kw_only=True)
    """Robot response override. The foundation wall profile selects TTC by default."""

    pedestrian_robot_reaction_delay_s: InitVar[float] = field(default=0.0, kw_only=True)
    """Age (s) of the robot state that pedestrians react to; a whole number of steps.

    0.0 (default) uses the current robot state. A positive delay makes the robot force
    read the robot position and velocity that many seconds earlier, starting from the
    first state of the episode. Body contact still uses the current robot.
    """

    pedestrian_robot_line_of_sight: InitVar[bool] = field(default=False, kw_only=True)
    """Whether a wall between a pedestrian and the robot centre removes the robot force.

    False (default) keeps the earlier model, in which pedestrians react to the robot
    through walls. Body contact still uses the current robot.
    """

    stopped_robot_surface_gap_m: InitVar[float] = field(
        default=FOUNDATION_STOPPED_ROBOT_SURFACE_GAP_M, kw_only=True
    )
    """Surface gap targeted by foundation braking for a robot at rest, in metres.

    Zero selects the original body-only stopping distance for development comparisons.
    The gap does not change either body's collision radius.
    """

    pedestrian_robot_steering: InitVar[bool] = field(default=True, kw_only=True)
    """Whether pedestrians step aside for the robot. For counter-experiments only.

    False removes the part of the robot force across the walking direction, the way around a
    resting robot and the slide along its body. Speed changes stay as they are.
    """

    pedestrian_robot_braking: InitVar[bool] = field(default=True, kw_only=True)
    """Whether pedestrians change speed for the robot. For counter-experiments only.

    False removes the part of the robot force along the walking direction and the stop in
    front of a resting robot. Stepping aside stays as it is. With both switches off
    pedestrians move as if the robot response were inactive.
    """

    pedestrian_following_speed: InitVar[bool] = field(default=False, kw_only=True)
    """Whether people walk more slowly behind somebody, as measured in single file.

    False (default) keeps the desired speed at every density. True limits the goal force
    by the law of ``pysocialforce.config.FollowingSpeedConfig``. It matches the measured
    single-file speeds but lowers the flow through narrow openings further below the
    measured one, so no release profile selects it.
    """

    robot_route_again_margin_m: InitVar[float | None] = field(default=None, kw_only=True)
    """Plan the robot's route again when a wall blocks the line to its next route point.

    ``None`` (default) keeps the route fixed for the whole run. A number switches it on and is the
    room in metres, beside the robot radius, that a new route keeps at walls.
    """

    robot_route_again_after_standing: InitVar[bool] = field(default=False, kw_only=True)
    """Whether the new route waits until the robot has stood for 4.9 s (``robot_sf.nav.standing``).

    False (default) starts the rule at the reset. True needs ``robot_route_again_margin_m``. Until
    the robot has stood, the trip equals the trip with a fixed route.
    """

    @property
    def resolved_pedestrian_robot_force_law(self) -> str:
        """Return the chosen law, with historical defaults for non-foundation runs."""
        if self.pedestrian_robot_force_law is not None:
            return self.pedestrian_robot_force_law
        if self.obstacle_force_law in FOUNDATION_WALL_PAIRS:
            return TTC_ROBOT_FORCE
        return POSITION_ONLY_ROBOT_FORCE

    def _config_hash_overrides(self) -> dict[str, Any]:
        """Include explicit selectors and step budgets while omitting legacy defaults.

        Returns:
            Explicit runtime overrides, or an empty mapping for legacy defaults.
        """
        overrides: dict[str, Any] = {}
        if self.pedestrian_robot_force_law is not None:
            overrides["pedestrian_robot_force_law"] = self.pedestrian_robot_force_law
        if self.social_force_kernel_resolution_mode != "defaulted_missing":
            overrides["social_force_kernel_version"] = str(self.social_force_kernel_version)
        if self.group_allocation_mode != "legacy":
            overrides["group_allocation_mode"] = self.group_allocation_mode
        if self.episode_step_limit is not None:
            overrides["episode_step_limit"] = self.episode_step_limit
        if self.pedestrian_speed_model != LEGACY_SPEED_MODEL:
            overrides["pedestrian_speed_model"] = str(self.pedestrian_speed_model)
        if self.pedestrian_speed_arm != UNIFORM_SPEED_ARM:
            overrides["pedestrian_speed_arm"] = self.pedestrian_speed_arm
        if self.reset_heading_toward_target:
            overrides["reset_heading_toward_target"] = True
        if self.pedestrian_following_speed:
            overrides["pedestrian_following_speed"] = True
        overrides.update(self._robot_response_overrides())
        overrides.update(self._route_again_overrides())
        return overrides

    def _route_again_overrides(self) -> dict[str, Any]:
        """Return the settings of the robot's new route, or nothing while it is off."""
        overrides: dict[str, Any] = {}
        if self.robot_route_again_margin_m is not None:
            overrides["robot_route_again_margin_m"] = self.robot_route_again_margin_m
        if self.robot_route_again_after_standing:
            overrides["robot_route_again_after_standing"] = True
        return overrides

    def _robot_response_overrides(self) -> dict[str, Any]:
        """Return response settings while preserving default legacy hashes."""
        overrides: dict[str, Any] = {}
        if (
            self.obstacle_force_law in FOUNDATION_WALL_PAIRS
            or self.stopped_robot_surface_gap_m != FOUNDATION_STOPPED_ROBOT_SURFACE_GAP_M
        ):
            overrides["stopped_robot_surface_gap_m"] = self.stopped_robot_surface_gap_m
        if self.pedestrian_robot_reaction_delay_s != 0.0:
            overrides["pedestrian_robot_reaction_delay_s"] = self.pedestrian_robot_reaction_delay_s
        if self.pedestrian_robot_line_of_sight:
            overrides["pedestrian_robot_line_of_sight"] = True
        for name in ("pedestrian_robot_steering", "pedestrian_robot_braking"):
            if not getattr(self, name):
                overrides[name] = False
        return overrides

    def to_dict(self) -> dict[str, Any]:
        """Serialize settings with explicit version selectors while preserving legacy defaults.

        Returns:
            The standard dataclass mapping plus the selector only when it was supplied.
        """
        payload = asdict(self)
        payload.update(self._config_hash_overrides())
        # The wall law alone serializes an inferred choice. The hash still uses
        # the effective model so the identity of existing configurations is stable.
        explicit_model = getattr(self, "_pedestrian_speed_model", None)
        if explicit_model is None:
            payload.pop("pedestrian_speed_model", None)
        else:
            payload["pedestrian_speed_model"] = explicit_model
        return payload

    __hash__ = None

    def __eq__(self, other: object) -> bool:
        """Compare runtime settings and selector provenance.

        Returns:
            Whether all settings and explicit selector identity match.
        """
        if not isinstance(other, SimulationSettings) or type(other) is not type(self):
            return False
        return (
            self.frozen_wall_distance == other.frozen_wall_distance
            and all(getattr(self, item.name) == getattr(other, item.name) for item in fields(self))
            and self._config_hash_overrides() == other._config_hash_overrides()
        )

    @property
    def social_force_kernel_resolution_mode(self) -> str:
        """Return how the pedestrian pair-kernel selector was resolved."""
        return getattr(self, "_social_force_kernel_resolution_mode", "historical_unversioned")

    @property
    def resolved_action_latency_steps(self) -> int:
        """Return the whole-step delay enforced by the environment action queue."""
        if self.action_latency_ms is None:
            return int(self.action_latency_steps)
        step_ms = float(self.time_per_step_in_secs) * 1000.0
        return ceil(float(self.action_latency_ms) / step_ms)

    def action_latency_metadata(self) -> dict[str, int | float | None]:
        """Return JSON-safe requested and effective action-latency settings."""
        effective_steps = self.resolved_action_latency_steps
        return {
            "configured_steps": int(self.action_latency_steps),
            "configured_ms": (
                None if self.action_latency_ms is None else float(self.action_latency_ms)
            ),
            "effective_steps": effective_steps,
            "effective_ms": round(
                float(effective_steps * self.time_per_step_in_secs * 1000.0),
                12,
            ),
        }

    @property
    def obstacle_force_law_version(self) -> str:
        """Return the configured obstacle law through the versioned alias."""
        return self.obstacle_force_law

    @property
    def obstacle_force_law_resolution_mode(self) -> str:
        """Return how the law selector was resolved for this configuration."""
        return getattr(self, "_obstacle_force_law_resolution_mode", "historical_unversioned")

    @obstacle_force_law_version.setter
    def obstacle_force_law_version(self, value: Any) -> None:
        """Set the obstacle law through the versioned alias."""
        self.obstacle_force_law = value

    def _validate_action_latency_config(self) -> None:
        """Reject ambiguous or non-realizable action-latency configuration values."""
        if isinstance(self.action_latency_steps, bool) or not isinstance(
            self.action_latency_steps,
            int,
        ):
            raise TypeError("action_latency_steps must be an integer")
        if self.action_latency_steps < 0:
            raise ValueError("action_latency_steps must be >= 0")
        if self.action_latency_ms is None:
            return
        if isinstance(self.action_latency_ms, bool) or not isinstance(
            self.action_latency_ms,
            int | float,
        ):
            raise TypeError("action_latency_ms must be a number when set")
        if not isfinite(float(self.action_latency_ms)) or self.action_latency_ms < 0:
            raise ValueError("action_latency_ms must be finite and >= 0 when set")
        if self.action_latency_steps != 0:
            raise ValueError("action_latency_steps and action_latency_ms cannot both be configured")

    def _normalize_robot_goal_sampling_policy(self) -> None:
        """Validate an explicit goal-sampling policy without changing the legacy default."""
        if self.robot_goal_sampling_policy is not None:
            self.robot_goal_sampling_policy = normalize_robot_goal_sampling_policy(
                self.robot_goal_sampling_policy
            )

    def _apply_initial_selectors(self, init_vars: tuple[Any, ...]) -> None:
        """Apply the reset and pedestrian selectors in dataclass declaration order."""
        if init_vars:
            self.social_force_kernel_version = init_vars[0]
        if len(init_vars) > 1:
            self.episode_step_limit = init_vars[1]
        if len(init_vars) > 2:
            self.group_allocation_mode = init_vars[2]
        if len(init_vars) > 3:
            self.frozen_wall_distance = init_vars[3]
        if len(init_vars) > 4:
            self.pedestrian_speed_model = init_vars[4]
        if len(init_vars) > 5:
            self.pedestrian_speed_arm = init_vars[5]
        if len(init_vars) > 6:
            self.reset_heading_toward_target = init_vars[6]
        # Index 7, the robot force law, is applied after the nested force configs.
        for name, value in zip(_CHECKED_SETTINGS, init_vars[8:], strict=False):
            setattr(self, name, value)
        if type(self.reset_heading_toward_target) is not bool:
            raise TypeError("reset_heading_toward_target must be bool")

    def __post_init__(self, *init_vars: Any) -> None:  # noqa: C901
        """
        Validate the simulation settings.

        This method is called after the object is initialized. It checks that all the
        settings are valid and raises a ValueError if any of them are not.
        """
        self._apply_initial_selectors(init_vars)
        # Check that the simulation time is positive
        if self.sim_time_in_secs <= 0:
            raise ValueError("Simulation length for episodes mustn't be negative or zero!")
        # Check that the time per step is positive
        if self.time_per_step_in_secs <= 0:
            raise ValueError("Step time mustn't be negative or zero!")
        self._validate_action_latency_config()
        if type(self.oracle_force_trace_enabled) is not bool:
            raise TypeError("oracle_force_trace_enabled must be bool")
        if type(self.sampler_capture_enabled) is not bool:
            raise TypeError("sampler_capture_enabled must be bool")
        self.pedestrian_integration_scheme = normalize_integration_scheme(
            self.pedestrian_integration_scheme
        )
        self._normalize_robot_goal_sampling_policy()
        # Check that the pedestrian speed multiplier is positive
        if self.peds_speed_mult <= 0:
            raise ValueError("Pedestrian speed mustn't be negative or zero!")
        self.pedestrian_model = normalize_pedestrian_model(self.pedestrian_model)
        self.ttc_predictive_force = _pedestrian_model_ttc_config(
            self.pedestrian_model,
            _normalize_ttc_predictive_force_config(self.ttc_predictive_force),
        )
        self.zanlungo_collision_prediction = _normalize_zanlungo_collision_prediction_config(
            self.zanlungo_collision_prediction
        )
        self.zanlungo_collision_prediction = _pedestrian_model_zanlungo_config(
            self.pedestrian_model,
            self.zanlungo_collision_prediction,
        )
        self.anisotropic_fov = _normalize_anisotropic_fov_config(self.anisotropic_fov)
        self.anisotropic_fov = _pedestrian_model_anisotropic_fov_config(
            self.pedestrian_model,
            self.anisotropic_fov,
        )
        self.alignment_torque = _normalize_alignment_torque_config(self.alignment_torque)
        self.alignment_torque = _pedestrian_model_alignment_torque_config(
            self.pedestrian_model,
            self.alignment_torque,
        )
        # Check that the maximum number of pedestrians per group is positive
        if self.max_peds_per_group <= 0:
            raise ValueError("Maximum pedestrians per group mustn't be negative or zero!")
        # Check that the pedestrian radius is positive
        if self.ped_radius <= 0:
            raise ValueError("Pedestrian radius mustn't be negative or zero!")
        self._validate_pedestrian_uncertainty_envelope_config()
        # Check that the non-reactive response multiplier is finite and >= 0
        if (
            not isfinite(self.non_reactive_response_multiplier)
            or self.non_reactive_response_multiplier < 0
        ):
            raise ValueError("non_reactive_response_multiplier must be a finite value >= 0!")
        # Check that the hesitating response multiplier is finite and >= 0 (issue #4974)
        if (
            not isfinite(self.hesitating_response_multiplier)
            or self.hesitating_response_multiplier < 0
        ):
            raise ValueError("hesitating_response_multiplier must be a finite value >= 0!")
        # Check that the goal radius is positive
        if self.goal_radius <= 0:
            raise ValueError("Goal radius mustn't be negative or zero!")
        if self.goal_completion_policy is not None:
            self.goal_completion_policy = normalize_goal_completion_policy(
                self.goal_completion_policy
            )
        # Check that the difficulty level is within the valid range
        if not 0 <= self.difficulty < len(self.ped_density_by_difficulty):
            raise ValueError("No pedestrian density registered for selected difficulty level!")
        # Restore nested force configuration objects serialized by ``to_dict``.
        if len(init_vars) > 7:
            self.pedestrian_robot_force_law = init_vars[7]
        self.prf_config = _restore_nested_config(self.prf_config, PedRobotForceConfig)
        self.apf_config = _restore_nested_config(self.apf_config, AdversarialPedForceConfig)
        # Check that the pedestrian-robot force configuration is specified
        if not self.prf_config:
            raise ValueError("Pedestrian-Robot-Force settings need to be specified!")
        if self.apf_config is None or not isinstance(self.apf_config, AdversarialPedForceConfig):
            raise ValueError("Adversarial-ped-force settings need to be specified!")
        self.residual_adversary = _normalize_residual_adversary_config(self.residual_adversary)
        self._validate_route_spawn_config()
        self._validate_desired_speed_config()

    def _validate_pedestrian_uncertainty_envelope_config(self) -> None:
        """Validate planner-facing uncertainty-envelope simulation settings."""
        if self.pedestrian_uncertainty_alpha_mps < 0:
            raise ValueError("pedestrian_uncertainty_alpha_mps must be >= 0")

    def _validate_route_spawn_config(self) -> None:
        """Validate route spawn configuration flags."""
        if self.route_spawn_distribution not in {"cluster", "spread"}:
            raise ValueError(
                "route_spawn_distribution must be 'cluster' or 'spread' (got "
                f"{self.route_spawn_distribution!r})"
            )
        if self.route_spawn_jitter_frac < 0:
            raise ValueError("route_spawn_jitter_frac must be >= 0")

    def _validate_desired_speed_config(self) -> None:
        """Validate and normalize the decoupled desired-speed / tier config (issue #4972).

        Normalizes ``ped_speed_tier`` to a canonical key, validates explicit
        desired-speed mean/std, and derives ``desired_speed_mean``/``desired_speed_std``
        from the tier when the tier is set and the explicit values are not. Explicit
        ``desired_speed_mean``/``desired_speed_std`` always take precedence over the
        tier mapping.
        """
        tier = normalize_ped_speed_tier(self.ped_speed_tier)
        # ``object.__setattr__`` is unnecessary for a non-frozen dataclass, but we
        # assign via the field name to stay robust against future freezing.
        self.ped_speed_tier = tier
        if self.desired_speed_mean is not None:
            if not isfinite(self.desired_speed_mean) or self.desired_speed_mean < 0:
                raise ValueError("desired_speed_mean must be a finite value >= 0!")
        if self.desired_speed_std is not None:
            if not isfinite(self.desired_speed_std) or self.desired_speed_std < 0:
                raise ValueError("desired_speed_std must be a finite value >= 0!")
        if tier is not None and self.desired_speed_mean is None:
            tier_mean, tier_std = desired_speed_params_for_tier(tier)
            self.desired_speed_mean = tier_mean
            self.desired_speed_std = (
                self.desired_speed_std if self.desired_speed_std is not None else tier_std
            )

    @property
    def max_sim_steps(self) -> int:
        """Return the maximum number of fixed-time simulation steps.


        Returns:
            Explicit integer budget, or ceiling of duration divided by step duration.
        """
        if self.episode_step_limit is not None:
            return self.episode_step_limit
        return ceil(self.sim_time_in_secs / self.time_per_step_in_secs)

    @property
    def peds_per_area_m2(self) -> float:
        """Return the pedestrian density for the configured difficulty.


        Returns:
            Pedestrians per square meter selected from ``ped_density_by_difficulty``.
        """
        return self.ped_density_by_difficulty[self.difficulty]


__all__ = [
    "AlignmentTorqueConfig",
    "AnisotropicFovConfig",
    "SimulationSettings",
    "TtcPredictiveForceConfig",
    "ZanlungoCollisionPredictionConfig",
]
