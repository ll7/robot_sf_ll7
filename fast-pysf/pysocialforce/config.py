"""Configuration dataclasses and version metadata for the fast-pysf simulator."""

import hashlib
import json
from collections.abc import Mapping
from dataclasses import InitVar, dataclass, field, fields
from math import isfinite
from typing import Any

from pysocialforce.ped_population import PedSpawnConfig

SOCIAL_FORCE_KERNEL_LEGACY_UNWRAPPED_V1 = "legacy_unwrapped_v1"
SOCIAL_FORCE_KERNEL_WRAPPED_V2 = "wrapped_v2"
DEFAULT_SOCIAL_FORCE_KERNEL_VERSION = SOCIAL_FORCE_KERNEL_LEGACY_UNWRAPPED_V1
SOCIAL_FORCE_KERNEL_VERSIONS = frozenset(
    {SOCIAL_FORCE_KERNEL_LEGACY_UNWRAPPED_V1, SOCIAL_FORCE_KERNEL_WRAPPED_V2}
)
SOCIAL_FORCE_KERNEL_SELECTOR_KEYS = (
    "kernel_version",
    "social_force_kernel_version",
    "version",
)


class _ResolvedSocialForceKernelVersion(str):
    """String-compatible kernel version retaining selector provenance."""

    resolution_mode: str

    def __new__(cls, value: str, resolution_mode: str) -> "_ResolvedSocialForceKernelVersion":
        instance = super().__new__(cls, value)
        instance.resolution_mode = resolution_mode
        return instance

    def __reduce_ex__(
        self, protocol: int
    ) -> tuple[type["_ResolvedSocialForceKernelVersion"], tuple[str, str]]:
        """Keep resolution provenance when this value is copied or pickled.

        Returns:
            Constructor and arguments needed to recreate this resolved value.
        """
        del protocol
        return type(self), (str(self), self.resolution_mode)


def _resolve_social_force_kernel_version_value(value: Any) -> tuple[str, str]:
    """Resolve one scalar kernel selector and retain how it was supplied.

    Returns:
        Tuple of canonical version and selector-resolution mode.
    """
    if isinstance(value, _ResolvedSocialForceKernelVersion):
        return str(value), value.resolution_mode
    if value is None:
        return DEFAULT_SOCIAL_FORCE_KERNEL_VERSION, "defaulted_missing"
    if not isinstance(value, str):
        raise TypeError("social-force kernel version must be a string or None")
    resolved = value.strip()
    if not resolved:
        return DEFAULT_SOCIAL_FORCE_KERNEL_VERSION, "historical_unversioned"
    if resolved not in SOCIAL_FORCE_KERNEL_VERSIONS:
        supported = ", ".join(sorted(SOCIAL_FORCE_KERNEL_VERSIONS))
        raise ValueError(
            f"unsupported social-force kernel version {resolved!r}; expected one of {supported}"
        )
    return resolved, "explicit"


def resolve_social_force_kernel_version_with_mode(value: Any = None) -> tuple[str, str]:
    """Resolve a social-force kernel selector and preserve its provenance.

    Mapping inputs may contain compatibility aliases.  Conflicting aliases are
    rejected so a run cannot silently use a kernel different from its recorded
    configuration.

    Returns:
        Tuple of canonical version and selector-resolution mode.
    """
    if not isinstance(value, Mapping):
        resolved, mode = _resolve_social_force_kernel_version_value(value)
        return _ResolvedSocialForceKernelVersion(resolved, mode), mode

    selectors = [(key, value[key]) for key in SOCIAL_FORCE_KERNEL_SELECTOR_KEYS if key in value]
    if not selectors:
        return (
            _ResolvedSocialForceKernelVersion(
                DEFAULT_SOCIAL_FORCE_KERNEL_VERSION, "defaulted_missing"
            ),
            "defaulted_missing",
        )

    resolved_selectors: list[tuple[str, Any, str, str]] = []
    for key, candidate in selectors:
        resolved, mode = _resolve_social_force_kernel_version_value(candidate)
        resolved_selectors.append((key, candidate, resolved, mode))
    resolved_versions = {resolved for _key, _candidate, resolved, _mode in resolved_selectors}
    if len(resolved_versions) > 1:
        details = ", ".join(f"{key}={candidate!r}" for key, candidate, *_ in resolved_selectors)
        raise ValueError(
            "conflicting social-force kernel version selectors; provide one consistent "
            f"selector: {details}"
        )

    resolved = resolved_selectors[0][2]
    mode = "historical_unversioned"
    if any(selector[3] == "explicit" for selector in resolved_selectors):
        mode = "explicit"
    return _ResolvedSocialForceKernelVersion(resolved, mode), mode


def resolve_social_force_kernel_version(value: Any = None) -> str:
    """Return the canonical social-force kernel version, failing closed on unknown values."""
    return resolve_social_force_kernel_version_with_mode(value)[0]


def social_force_kernel_metadata(value: Any = None, *, site: str) -> dict[str, Any]:
    """Build JSON-safe runtime metadata for the selected angle kernel.

    Returns:
        Metadata containing the selected version, resolution mode, and wrap flag.
    """
    resolved, mode = resolve_social_force_kernel_version_with_mode(value)
    return {
        "schema_version": "social_force_kernel_metadata.v1",
        "site": site,
        "kernel_version": str(resolved),
        "resolution_mode": mode,
        "angle_wrap": str(resolved) == SOCIAL_FORCE_KERNEL_WRAPPED_V2,
    }


LEGACY_SHIFTED_GRADIENT_V1 = "legacy_shifted_gradient_v1"
MERGED_COLLINEAR_SEGMENTS_V1 = "merged_collinear_segments_v1"
NEAREST_WALL_POINT_V1 = "nearest_wall_point_v1"
CAPPED_SEGMENT_SUM_V1 = "capped_segment_sum_v1"
HELBING_MOLNAR_1995_BORDER_V1 = "helbing_molnar_1995_border_v1"
SURFACE_DISTANCE_UNIT_NORMAL_V2 = "surface_distance_unit_normal_v2"
GROUPED_WALL_V1 = "grouped_wall_v1"
BODY_EDGE_EXPONENTIAL_V3 = "body_edge_exponential_v3"
BODY_EDGE_EXPONENTIAL_V3_RANGE_ONLY = "body_edge_exponential_v3_range_only"
BODY_EDGE_EXPONENTIAL_V3_PHYSICAL_MARGIN = "body_edge_exponential_v3_physical_margin"
BODY_EDGE_EXPONENTIAL_V3_CONTACT_STIFF = "body_edge_exponential_v3_contact_stiff"
BODY_EDGE_EXPONENTIAL_V3_MULTI_SEGMENT = "body_edge_exponential_v3_multi_segment"
DEFAULT_OBSTACLE_FORCE_LAW = LEGACY_SHIFTED_GRADIENT_V1
BODY_EDGE_EXPONENTIAL_LAW_VERSIONS = frozenset(
    {
        BODY_EDGE_EXPONENTIAL_V3,
        BODY_EDGE_EXPONENTIAL_V3_RANGE_ONLY,
        BODY_EDGE_EXPONENTIAL_V3_PHYSICAL_MARGIN,
        BODY_EDGE_EXPONENTIAL_V3_CONTACT_STIFF,
        BODY_EDGE_EXPONENTIAL_V3_MULTI_SEGMENT,
    }
)
MAP_WALL_LAW_VERSIONS = frozenset(
    {
        MERGED_COLLINEAR_SEGMENTS_V1,
        NEAREST_WALL_POINT_V1,
        CAPPED_SEGMENT_SUM_V1,
        HELBING_MOLNAR_1995_BORDER_V1,
        GROUPED_WALL_V1,
    }
)
OBSTACLE_FORCE_LAW_VERSIONS = frozenset(
    {
        LEGACY_SHIFTED_GRADIENT_V1,
        SURFACE_DISTANCE_UNIT_NORMAL_V2,
        *MAP_WALL_LAW_VERSIONS,
        *BODY_EDGE_EXPONENTIAL_LAW_VERSIONS,
    }
)
OBSTACLE_FORCE_DISTANCE_FLOOR = 1e-5
OBSTACLE_FORCE_LAW_METADATA_SCHEMA = "obstacle_force_law_metadata.v2"
OBSTACLE_FORCE_LAW_RESOLUTION_MODES = frozenset(
    {"defaulted_missing", "historical_unversioned", "explicit"}
)
OBSTACLE_FORCE_LAW_SELECTOR_KEYS = (
    "law_version",
    "obstacle_force_law_version",
    "law_id",
    "obstacle_force_law",
    "social_force_obstacle_law",
    "law",
)


class _ResolvedObstacleForceLaw(str):
    """String-compatible law value that retains selector-resolution provenance."""

    resolution_mode: str

    def __new__(cls, value: str, resolution_mode: str) -> "_ResolvedObstacleForceLaw":
        instance = super().__new__(cls, value)
        instance.resolution_mode = resolution_mode
        return instance

    def __reduce_ex__(
        self, protocol: int
    ) -> tuple[type["_ResolvedObstacleForceLaw"], tuple[str, str]]:
        """Keep the resolution mode when dataclasses or callers deep-copy the value.

        Returns:
            The constructor and arguments needed to recreate this resolved value.
        """
        del protocol
        return type(self), (str(self), self.resolution_mode)


def _resolve_obstacle_force_law_value(value: Any) -> tuple[str, str]:
    """Resolve one scalar selector and retain how it was supplied.

    Returns:
        Tuple of ``(canonical_law, resolution_mode)``.
    """
    if isinstance(value, _ResolvedObstacleForceLaw):
        return str(value), value.resolution_mode
    if value is None:
        return DEFAULT_OBSTACLE_FORCE_LAW, "defaulted_missing"
    if not isinstance(value, str):
        raise TypeError("obstacle-force law version must be a string or None")

    resolved = value.strip()
    if not resolved:
        return LEGACY_SHIFTED_GRADIENT_V1, "historical_unversioned"
    if resolved not in OBSTACLE_FORCE_LAW_VERSIONS:
        supported = ", ".join(sorted(OBSTACLE_FORCE_LAW_VERSIONS))
        raise ValueError(
            f"unsupported obstacle-force law {resolved!r}; expected one of {supported}"
        )
    return resolved, "explicit"


def resolve_obstacle_force_law_with_mode(value: Any = None) -> tuple[str, str]:
    """Resolve an obstacle-force selector and preserve its resolution provenance.

    Mapping inputs may contain compatibility aliases, but every recognized alias is
    inspected.  Aliases that resolve to different laws are rejected instead of being
    selected by dictionary order.  The returned mode distinguishes a missing selector
    from an explicitly unversioned historical input.

    Returns:
        Tuple of ``(canonical_law, resolution_mode)``.

    Raises:
        TypeError: If a recognized selector is not a string or ``None``.
        ValueError: If a selector is unsupported or recognized aliases conflict.
    """
    if not isinstance(value, Mapping):
        resolved, mode = _resolve_obstacle_force_law_value(value)
        return _ResolvedObstacleForceLaw(resolved, mode), mode

    selectors = [(key, value[key]) for key in OBSTACLE_FORCE_LAW_SELECTOR_KEYS if key in value]
    if not selectors:
        return _ResolvedObstacleForceLaw(LEGACY_SHIFTED_GRADIENT_V1, "historical_unversioned"), (
            "historical_unversioned"
        )

    resolved_selectors: list[tuple[str, Any, str, str]] = []
    for key, candidate in selectors:
        resolved, mode = _resolve_obstacle_force_law_value(candidate)
        resolved_selectors.append((key, candidate, resolved, mode))
    resolved_laws = {resolved for _key, _candidate, resolved, _mode in resolved_selectors}
    if len(resolved_laws) > 1:
        details = ", ".join(f"{key}={candidate!r}" for key, candidate, *_ in resolved_selectors)
        raise ValueError(
            "conflicting obstacle-force law selectors; provide one consistent selector: " + details
        )

    resolved = resolved_selectors[0][2]
    mode = "historical_unversioned"
    if any(selector[3] == "explicit" for selector in resolved_selectors):
        mode = "explicit"
    return _ResolvedObstacleForceLaw(resolved, mode), mode


def resolve_obstacle_force_law(value: Any = None) -> str:
    """Resolve an obstacle-force law identifier with legacy compatibility.

    Missing, empty, and unversioned metadata intentionally resolve to the historical
    law.  Unknown explicit identifiers fail closed so a caller cannot silently run a
    different force law than the one recorded in its configuration.

    Args:
        value: Law identifier or a metadata mapping containing ``law_version`` (or
            one of the compatibility keys in ``OBSTACLE_FORCE_LAW_SELECTOR_KEYS``).

    Returns:
        Canonical obstacle-force law identifier.

    Raises:
        TypeError: If an explicit value is not a string.
        ValueError: If an explicit string is not a supported law identifier.
    """
    return resolve_obstacle_force_law_with_mode(value)[0]


def _parameters_sha256(parameters: Mapping[str, Any]) -> str:
    """Hash a JSON-safe numerical parameter mapping deterministically.

    Returns:
        Lowercase hexadecimal SHA-256 digest.
    """
    try:
        payload = json.dumps(
            dict(parameters),
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise TypeError("obstacle-force metadata parameters must be JSON-safe") from exc
    return hashlib.sha256(payload).hexdigest()


def obstacle_force_law_metadata(  # noqa: PLR0913
    law_version: Any = None,
    *,
    site: str,
    geometry_convention: str,
    radius_convention: str,
    enabled: bool = True,
    applied: bool | None = None,
    resolution_mode: str | None = None,
    parameters: Mapping[str, Any] | None = None,
    source_commit: str | None = None,
    config_hash: str | None = None,
) -> dict[str, Any]:
    """Build explicit, JSON-safe metadata for one obstacle-force runtime site.

    The metadata describes implementation dispatch and compatibility only.  It is
    not a benchmark, physical, safety, or social-behavior evidence declaration.

    Args:
        law_version: Explicit law identifier or legacy-compatible metadata input.
        site: Stable runtime site identifier.
        geometry_convention: Site-specific obstacle geometry convention.
        radius_convention: Site-specific radius/offset convention.
        enabled: Whether this runtime site is configured to contribute obstacle force.
        applied: Whether the site evaluated obstacle force for the current runtime.
            When omitted, this follows ``enabled`` for configuration-only callers.
        resolution_mode: Optional explicit/default provenance. When omitted, it is
            inferred from ``law_version``.
        parameters: JSON-safe numerical parameters that affect this site's force.
            The payload receives a deterministic SHA-256 hash alongside the values.
        source_commit: Optional source commit associated with the runtime record.
        config_hash: Optional complete configuration hash associated with the record.

    Returns:
        Versioned metadata mapping suitable for configuration or episode diagnostics.
    """
    resolved, inferred_mode = resolve_obstacle_force_law_with_mode(law_version)
    selected_mode = inferred_mode if resolution_mode is None else resolution_mode
    if not isinstance(selected_mode, str):
        raise TypeError("obstacle-force resolution mode must be a string")
    if selected_mode not in OBSTACLE_FORCE_LAW_RESOLUTION_MODES:
        supported = ", ".join(sorted(OBSTACLE_FORCE_LAW_RESOLUTION_MODES))
        raise ValueError(
            f"unsupported obstacle-force resolution mode {selected_mode!r}; expected one of "
            f"{supported}"
        )

    if resolved == LEGACY_SHIFTED_GRADIENT_V1:
        compatibility_mode = "legacy_compatible"
    else:
        compatibility_mode = "corrected_opt_in"

    metadata: dict[str, Any] = {
        "schema_version": OBSTACLE_FORCE_LAW_METADATA_SCHEMA,
        "law_version": resolved,
        "site": site,
        "geometry_convention": geometry_convention,
        "radius_convention": radius_convention,
        "compatibility_mode": compatibility_mode,
        "enabled": bool(enabled),
        "applied": bool(enabled if applied is None else applied),
        "resolution_mode": selected_mode,
    }
    if parameters is not None:
        if not isinstance(parameters, Mapping):
            raise TypeError("obstacle-force metadata parameters must be a mapping")
        metadata["parameters"] = dict(parameters)
        metadata["parameters_sha256"] = _parameters_sha256(parameters)
    for key, value in (("source_commit", source_commit), ("config_hash", config_hash)):
        if value is None:
            continue
        if not isinstance(value, str) or not value.strip():
            raise TypeError(f"obstacle-force metadata {key} must be a non-empty string")
        metadata[key] = value.strip()
    return metadata


@dataclass
class SceneConfig:
    """Global simulation parameters shared across all force terms.

    Attributes:
        enable_group: Enable group-related forces (coherence, repulsion, gaze).
        agent_radius: Pedestrian radius used for collision/interaction geometry (meters).
        dt_secs: Integration step size in seconds.
        max_speed_multiplier: Upper bound multiplier for desired speeds. Used to
            derive desired speeds from the spawn speed when ``desired_speed_mean``
            is not set (legacy behavior, ~0.65 m/s for default spawning).
        tau: Relaxation time constant used by force models (seconds).
        resolution: Spatial resolution used for obstacle preprocessing.
        integration_scheme: Pedestrian position-update scheme. ``semi_implicit_euler``
            advances position with the newly integrated velocity; ``explicit_euler``
            advances with the pre-step velocity.
        desired_speed_mean: Optional per-pedestrian desired (preferred) walking
            speed mean in m/s, decoupled from the spawn speed (issue #4972). When
            set, each pedestrian's goal-driving speed is drawn from a truncated
            normal distribution ``N(desired_speed_mean, desired_speed_std)`` clipped
            to ``[0, desired_speed_high]`` instead of ``max_speed_multiplier *
            initial_speed``. ``None`` preserves the legacy spawn-coupled default.
        desired_speed_std: Optional standard deviation (m/s) of the desired-speed
            distribution. Ignored unless ``desired_speed_mean`` is set; defaults to
            a small spread when ``desired_speed_mean`` is set without an explicit
            ``desired_speed_std``.
        desired_speed_high: Inclusive upper bound (m/s) for the truncated desired-
            speed distribution. Defaults to a high ceiling so only the non-negative
            side is truncated in practice.
        desired_speed_seed: Optional RNG seed for deterministic desired-speed
            sampling. When ``None`` the global NumPy RNG is used.
    """

    enable_group: bool = True
    agent_radius: float = 0.35
    dt_secs: float = 0.1
    max_speed_multiplier: float = 1.3
    tau: float = 0.5
    resolution: float = 10
    integration_scheme: str = "semi_implicit_euler"
    desired_speed_mean: float | None = None
    desired_speed_std: float | None = None
    desired_speed_high: float = 3.0
    desired_speed_seed: int | None = None


@dataclass
class GroupCoherenceForceConfig:
    """Parameters for attraction that keeps pedestrians within a group together.

    Attributes:
        factor: Scaling factor for group coherence force magnitude.
    """

    factor: float = 3.0


@dataclass
class GroupReplusiveForceConfig:
    """Parameters for short-range repulsion between members of the same group.

    Attributes:
        factor: Scaling factor for intra-group repulsive force.
        threshold: Distance threshold where repulsion becomes active (meters).
    """

    factor: float = 1.0
    threshold: float = 0.55


@dataclass
class GroupGazeForceConfig:
    """Parameters for gaze-alignment force encouraging shared heading.

    Attributes:
        factor: Scaling factor for group gaze force magnitude.
        fov_phi: Field-of-view angle used by gaze interaction logic (degrees).
    """

    factor: float = 4.0
    fov_phi: float = 90.0


@dataclass
class DesiredForceConfig:
    """Parameters for goal-directed acceleration toward target waypoints.

    Attributes:
        factor: Scaling factor for desired force magnitude.
        relaxation_time: Time to relax toward desired velocity (seconds).
        goal_threshold: Distance considered "arrived at goal" (meters).
    """

    factor: float = 1.0
    relaxation_time: float = 0.5
    goal_threshold: float = 0.2


@dataclass(eq=False)
class SocialForceConfig:
    """Parameters for pedestrian-pedestrian interaction (social repulsion).

    Attributes:
        factor: Global scaling factor for social interaction force.
        lambda_importance: Relative weight between velocity and distance terms.
        gamma: Interaction range/smoothing parameter from the SFM formulation.
        n: Exponent shaping angular dependency.
        n_prime: Exponent shaping directional weighting.
        activation_threshold: Max interaction distance for social force (meters).
        kernel_version: Versioned pair-kernel angle handling. Missing configuration
            resolves to the historical unwrapped behavior; ``wrapped_v2`` is the
            explicit corrected behavior for next-release runs.
    """

    factor: float = 5.1
    lambda_importance: float = 2.0
    gamma: float = 0.35
    n: int = 2
    n_prime: int = 3
    activation_threshold: float = 20.0
    kernel_version: InitVar[Any] = None

    def __post_init__(self, *init_vars: Any) -> None:
        """Resolve the selector without adding a default key to legacy dataclass payloads."""
        if init_vars:
            self.kernel_version = init_vars[0]

    def __getattribute__(self, name: str) -> Any:
        """Expose the runtime selector stored outside serialized dataclass fields.

        Returns:
            The resolved selector for ``kernel_version`` or the requested attribute.
        """
        if name == "kernel_version":
            try:
                return object.__getattribute__(self, "_social_force_kernel_version")
            except AttributeError:
                return resolve_social_force_kernel_version_with_mode(None)[0]
        return object.__getattribute__(self, name)

    def __setattr__(self, name: str, value: Any) -> None:
        """Resolve the selector while keeping its legacy serialization shape unchanged."""
        if name == "kernel_version":
            resolved, mode = resolve_social_force_kernel_version_with_mode(value)
            object.__setattr__(self, "_social_force_kernel_version", resolved)
            object.__setattr__(self, "_social_force_kernel_resolution_mode", mode)
            return
        object.__setattr__(self, name, value)

    @property
    def social_force_kernel_version(self) -> str:
        """Return the canonical kernel version through the descriptive alias."""
        return self.kernel_version

    @social_force_kernel_version.setter
    def social_force_kernel_version(self, value: Any) -> None:
        """Set the kernel through the descriptive compatibility alias."""
        self.kernel_version = value

    @property
    def social_force_kernel_resolution_mode(self) -> str:
        """Return how the kernel selector was resolved."""
        return getattr(self, "_social_force_kernel_resolution_mode", "historical_unversioned")

    def _config_hash_overrides(self) -> dict[str, str]:
        """Include explicit selectors in config hashes while omitting the legacy default.

        Returns:
            Only the non-default selector field, or an empty mapping for the legacy default.
        """
        if self.social_force_kernel_resolution_mode == "defaulted_missing":
            return {}
        return {"kernel_version": str(self.kernel_version)}

    def to_dict(self) -> dict[str, Any]:
        """Serialize force settings with explicit version selectors and legacy shape.

        Returns:
            The standard dataclass mapping plus the selector only when it was supplied.
        """
        payload = {item.name: getattr(self, item.name) for item in fields(self)}
        payload.update(self._config_hash_overrides())
        return payload

    __hash__ = None

    def __eq__(self, other: object) -> bool:
        """Compare force parameters and selector provenance.

        Returns:
            Whether all parameters and explicit selector identity match.
        """
        if not isinstance(other, SocialForceConfig) or type(other) is not type(self):
            return False
        return all(
            getattr(self, item.name) == getattr(other, item.name) for item in fields(self)
        ) and (self._config_hash_overrides() == other._config_hash_overrides())


@dataclass(frozen=True)
class GroupedWallConfig:
    """Parameters for the opt-in nearest-point-per-wall law.

    The exponential amplitude and stiffness are accelerations in m/s² and
    m/s² per metre, independent of the legacy inverse-power factor.
    """

    kernel: str = "exponential"
    aggregation: str = "sum"
    amplitude: float = 3.5
    decay_m: float = 0.025
    cutoff_m: float = 0.20
    stiffness: float = 0.0
    side_weight: float = 1.0
    project_contact: bool = True

    def __post_init__(self) -> None:
        """Reject undefined or nonfinite wall profiles."""
        if self.kernel not in {"exponential", "inverse_power"}:
            raise ValueError("Unknown grouped wall kernel")
        if self.aggregation not in {"sum", "cap"}:
            raise ValueError("Unknown grouped wall aggregation")
        if any(
            not isfinite(value)
            for value in (
                self.amplitude,
                self.decay_m,
                self.cutoff_m,
                self.stiffness,
                self.side_weight,
            )
        ):
            raise ValueError("Grouped wall parameters must be finite")
        if min(self.amplitude, self.stiffness) < 0 or not 0 < self.decay_m <= self.cutoff_m:
            raise ValueError("Invalid grouped wall strength, stiffness or range")
        if not 0 <= self.side_weight <= 1 or not isinstance(self.project_contact, bool):
            raise ValueError("Invalid grouped wall side weight or projection flag")


DEFAULT_GROUPED_WALL = GroupedWallConfig()


@dataclass
class ObstacleForceConfig:
    """Parameters for repulsion from static obstacles and map boundaries.

    Attributes:
        factor: Scaling factor for obstacle force magnitude. For the 1995 border
            law this is the potential scale in square metres per square second.
        sigma: Additional radius inflation term for obstacle interaction.
        threshold: Additive distance offset (m), subtracted like a radius from
            the pedestrian-obstacle distance. Negative values inflate the
            effective distance and soften near-wall repulsion.
        law_version: Versioned obstacle-force law. Missing configuration retains
            ``legacy_shifted_gradient_v1`` for 0.1.0; corrected laws require an
            explicit selector.
    """

    factor: float = 10.0
    sigma: float = 0.0
    threshold: float = -0.57
    law_version: Any = None
    grouped_wall: GroupedWallConfig | None = None

    def __setattr__(self, name: str, value: Any) -> None:
        """Resolve law assignments immediately and retain selector provenance."""
        if name == "law_version":
            resolved, mode = resolve_obstacle_force_law_with_mode(value)
            object.__setattr__(self, name, _ResolvedObstacleForceLaw(resolved, mode))
            object.__setattr__(self, "_obstacle_force_law_resolution_mode", mode)
            return
        object.__setattr__(self, name, value)

    @property
    def obstacle_force_law_version(self) -> str:
        """Return the canonical law identifier using the descriptive alias."""
        return self.law_version

    @property
    def obstacle_force_law_resolution_mode(self) -> str:
        """Return how the law selector was resolved for this configuration."""
        return getattr(self, "_obstacle_force_law_resolution_mode", "historical_unversioned")

    @obstacle_force_law_version.setter
    def obstacle_force_law_version(self, value: Any) -> None:
        """Set the law through the descriptive compatibility alias."""
        self.law_version = value


@dataclass
class SimulatorConfig:
    """Top-level container aggregating all simulator and force configurations.

    This dataclass is passed to the simulator factory and forwarded to
    scene setup, force construction, and pedestrian spawn initialization.
    """

    scene_config: SceneConfig = field(default_factory=SceneConfig)
    group_coherence_force_config: GroupCoherenceForceConfig = field(
        default_factory=GroupCoherenceForceConfig
    )
    group_repulsive_force_config: GroupReplusiveForceConfig = field(
        default_factory=GroupReplusiveForceConfig
    )
    group_gaze_force_config: GroupGazeForceConfig = field(default_factory=GroupGazeForceConfig)
    desired_force_config: DesiredForceConfig = field(default_factory=DesiredForceConfig)
    social_force_config: SocialForceConfig = field(default_factory=SocialForceConfig)
    obstacle_force_config: ObstacleForceConfig = field(default_factory=ObstacleForceConfig)
    ped_spawn_config: PedSpawnConfig = field(default_factory=PedSpawnConfig)
