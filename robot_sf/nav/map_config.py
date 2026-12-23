"""
define the map configuration
"""

import hashlib
import os
import pickle
import random
import threading
from collections import OrderedDict
from dataclasses import dataclass, field
from math import isfinite, sqrt
from typing import Any

from loguru import logger
from shapely.geometry import Point, Polygon

from robot_sf.common.types import Line2D, Rect, Vec2D
from robot_sf.nav.global_route import GlobalRoute
from robot_sf.nav.nav_types import (
    GEOMETRY_CONTRACT_LEGACY,
    SUPPORTED_GEOMETRY_CONTRACTS,
    SemanticBoundary,
)
from robot_sf.nav.obstacle import Obstacle
from robot_sf.render import colors as scene

DEFAULT_MAPS_FOLDER = os.path.join(os.path.dirname(os.path.dirname(__file__)), "maps")

# Parsed default-pool maps, keyed by real path and SHA-256 of the file content. Each value is a
# pickled snapshot: the bytes are immutable and every load unpickles a private copy, so no map
# object is shared between pools, environments or episodes. The bound covers the default folder
# many times over; the oldest entry is dropped first.
_MAP_POOL_PARSE_CACHE: OrderedDict[tuple[str, str], bytes] = OrderedDict()
_MAP_POOL_PARSE_CACHE_LIMIT = 64
# Threaded vector environments may build configs concurrently; parsing stays outside the lock.
_MAP_POOL_PARSE_CACHE_LOCK = threading.Lock()


def clear_map_pool_parse_cache() -> None:
    """Drop every parsed default-pool map held by this process."""
    with _MAP_POOL_PARSE_CACHE_LOCK:
        _MAP_POOL_PARSE_CACHE.clear()


# Success-definition identifiers are intentionally versioned.  The legacy policy is
# the default so maps/configurations that predate the goal-zone policy retain their
# historical waypoint-radius semantics.
GOAL_COMPLETION_POLICY_WAYPOINT_RADIUS_V1 = "waypoint_radius_v1"
GOAL_COMPLETION_POLICY_GOAL_ZONE_ENTRY_V1 = "goal_zone_entry_v1"
SUPPORTED_GOAL_COMPLETION_POLICIES = frozenset(
    {
        GOAL_COMPLETION_POLICY_WAYPOINT_RADIUS_V1,
        GOAL_COMPLETION_POLICY_GOAL_ZONE_ENTRY_V1,
    }
)

# Goal-target sampling is versioned separately from the success predicate. The
# centre-only default preserves historical maps/configs; the corrected policy
# rejects target centres whose robot footprint is too close to a wall or bound.
ROBOT_GOAL_SAMPLING_LEGACY_V1 = "centre_only_v1"
# The second version draws the same target and replaces it only when it lies closer
# to a wall than a planner of the release may drive by its own settings.
ROBOT_GOAL_SAMPLING_FOOTPRINT_CLEARANCE_V1 = "footprint_clearance_v1"
ROBOT_GOAL_SAMPLING_FOOTPRINT_CLEARANCE_V2 = "footprint_clearance_v2"
SUPPORTED_ROBOT_GOAL_SAMPLING_POLICIES = frozenset(
    {
        ROBOT_GOAL_SAMPLING_LEGACY_V1,
        ROBOT_GOAL_SAMPLING_FOOTPRINT_CLEARANCE_V1,
        ROBOT_GOAL_SAMPLING_FOOTPRINT_CLEARANCE_V2,
    }
)


def normalize_robot_goal_sampling_policy(value: object | None) -> str:
    """Return a known versioned robot-goal policy, failing closed on unknown values."""
    if value is None:
        return ROBOT_GOAL_SAMPLING_LEGACY_V1
    if not isinstance(value, str):
        raise ValueError(
            f"robot_goal_sampling_policy must be a versioned string identifier; got {value!r}"
        )
    normalized = value.strip().lower()
    if normalized not in SUPPORTED_ROBOT_GOAL_SAMPLING_POLICIES:
        raise ValueError(
            "Unknown robot_goal_sampling_policy "
            f"{value!r}; supported policies are {sorted(SUPPORTED_ROBOT_GOAL_SAMPLING_POLICIES)}"
        )
    return normalized


def normalize_goal_completion_policy(value: object | None) -> str:
    """Validate and normalize a versioned goal-completion policy identifier.

    ``None`` is deliberately interpreted as the historical waypoint-radius policy;
    callers that opt into a different definition must name its version explicitly.
    Unknown, empty, or non-string values fail closed instead of silently reverting
    to legacy semantics.

    Returns:
        str: Canonical versioned policy identifier.

    Raises:
        ValueError: If ``value`` is not a supported versioned identifier.
    """
    if value is None:
        return GOAL_COMPLETION_POLICY_WAYPOINT_RADIUS_V1
    if not isinstance(value, str):
        raise ValueError(
            f"goal_completion_policy must be a versioned string identifier; got {value!r}"
        )
    normalized = value.strip().lower()
    if normalized not in SUPPORTED_GOAL_COMPLETION_POLICIES:
        raise ValueError(
            "Unknown goal_completion_policy "
            f"{value!r}; supported policies are {sorted(SUPPORTED_GOAL_COMPLETION_POLICIES)}"
        )
    return normalized


@dataclass
class PedestrianWaitRule:
    """
    Represents a wait action at a specific trajectory waypoint.

    Attributes:
        waypoint_index (int): Index into the pedestrian's trajectory list.
        wait_s (float): Duration in seconds to wait at the waypoint.
        note (str | None): Optional human-readable note for documentation.
    """

    waypoint_index: int
    wait_s: float
    note: str | None = None

    def __post_init__(self):
        """Validate waypoint index and wait duration."""
        if self.waypoint_index < 0:
            raise ValueError("wait_at waypoint_index must be >= 0")
        if self.wait_s < 0:
            raise ValueError("wait_at wait_s must be >= 0")


@dataclass
class SinglePedestrianDefinition:
    """
    Represents an individually controlled pedestrian with a unique ID, start position,
    and either a goal position or a trajectory (mutually exclusive).

    Attributes:
        id (str): Unique identifier for the pedestrian
        start (Vec2D): Starting position as (x, y) coordinates
        goal (Vec2D | None): Goal position for goal-based navigation (mutually exclusive with trajectory)
        trajectory (list[Vec2D] | None): List of waypoints for trajectory-based movement (mutually exclusive with goal)
        speed_m_s (float | None): Optional per-pedestrian speed override (m/s).
        wait_at (list[PedestrianWaitRule] | None): Optional waits at trajectory waypoints.
        start_delay_s (float): Optional bounded dwell at the pedestrian start before release.
        note (str | None): Optional human-readable note for scenario documentation.
        role (str | None): Optional runtime behavior role (wait, follow, lead, accompany, join, leave).
        role_target_id (str | None): Optional target identifier for role behaviors (e.g., "robot:0").
        role_offset (Vec2D | None): Optional (forward, lateral) offset for follow/lead/accompany roles.
        initial_group_id (str | None): Shared initial physics-group label among single pedestrians.
            Omit to start alone. Unlike social_groups metadata, this controls membership.
        join_radius_m (float | None): Optional distance to the target group's centroid for joining.
            Omit to retain the waypoint-arrival threshold.
        hold_until_robot_within_m (float | None): Optional proximity-released hold. When set, the
            pedestrian holds at the trajectory waypoint immediately before ``hold_ref_point`` until
            a robot is within this distance (world units) of ``hold_ref_point`` (or ``hold_timeout_s``
            elapses). Requires ``robot_pose_provider`` wiring in the behavior controller.
        hold_ref_point (Vec2D | None): Reference point used to measure robot proximity for the hold.
            Should be a point on the trajectory (typically the event-contract ``conflict_point``); the
            hold engages at the waypoint immediately preceding it.
        hold_timeout_s (float | None): Fail-open release time (seconds) so the pedestrian never
            deadlocks if the robot stalls or never approaches. Defaults to ~6.0s in the behavior
            controller when a proximity hold is configured but no timeout is given.
        metadata (dict[str, Any]): Optional JSON/YAML-safe attribution metadata.
    """

    id: str
    start: Vec2D
    goal: Vec2D | None = None
    trajectory: list[Vec2D] | None = None
    speed_m_s: float | None = None
    wait_at: list[PedestrianWaitRule] | None = None
    start_delay_s: float = 0.0
    note: str | None = None
    role: str | None = None
    role_target_id: str | None = None
    role_offset: Vec2D | None = None
    hold_until_robot_within_m: float | None = None
    hold_ref_point: Vec2D | None = None
    hold_timeout_s: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    initial_group_id: str | None = None
    join_radius_m: float | None = None

    def __post_init__(self):
        """
        Validates the pedestrian definition.
        Ensures goal and trajectory are mutually exclusive and that required fields are present.

        Raises:
            ValueError: If validation fails for critical errors (mutually exclusive goal/trajectory,
                       invalid ID, goal equals start, duplicate trajectory waypoints)
        """
        self._validate_id()
        self._validate_start_position()
        self._validate_goal_trajectory_exclusivity()
        self._validate_goal()
        self._validate_trajectory()
        self._validate_speed()
        self._validate_waits()
        self._validate_start_delay()
        self._validate_role()
        self._validate_role_target()
        self._validate_role_offset()
        self._validate_group_behavior()
        self._validate_proximity_hold()
        self._validate_metadata()
        self._warn_if_static()

    def _validate_id(self):
        """Validate pedestrian ID is a non-empty string."""
        if not self.id or not isinstance(self.id, str):
            raise ValueError(f"Pedestrian ID must be a non-empty string, got: {self.id!r}")

    def _validate_group_behavior(self) -> None:
        """Reject ambiguous membership labels and unreachable/invalid join radii."""
        if self.initial_group_id is not None:
            if not isinstance(self.initial_group_id, str) or not self.initial_group_id.strip():
                raise ValueError("initial_group_id must be a non-empty string")
            self.initial_group_id = self.initial_group_id.strip()
        if self.join_radius_m is not None:
            if self.role != "join":
                raise ValueError("join_radius_m requires role='join'")
            if isinstance(self.join_radius_m, bool):
                raise ValueError("join_radius_m must be positive and finite")
            self.join_radius_m = float(self.join_radius_m)
            if not isfinite(self.join_radius_m) or self.join_radius_m <= 0:
                raise ValueError("join_radius_m must be positive and finite")

    def _validate_start_position(self):
        """Validate start position is a 2-tuple."""
        if not isinstance(self.start, tuple) or len(self.start) != 2:
            raise ValueError(
                f"Pedestrian '{self.id}': start position must be a 2-tuple (x, y), got: {self.start!r}"
            )

    def _validate_goal_trajectory_exclusivity(self):
        """Ensure goal and trajectory are mutually exclusive."""
        if self.goal is not None and self.trajectory is not None:
            raise ValueError(
                f"Pedestrian '{self.id}': goal and trajectory are mutually exclusive. "
                "Provide either goal or trajectory, not both."
            )

    def _validate_goal(self):
        """Validate goal if present."""
        if self.goal is None:
            return

        if not isinstance(self.goal, tuple) or len(self.goal) != 2:
            raise ValueError(
                f"Pedestrian '{self.id}': goal must be a 2-tuple (x, y), got: {self.goal!r}"
            )

        if self.goal == self.start:
            logger.warning(
                f"Pedestrian '{self.id}': goal equals start position. "
                "Pedestrian will remain at the same location."
            )

    def _validate_trajectory(self):
        """Validate trajectory if present."""
        if self.trajectory is None:
            return

        if not isinstance(self.trajectory, list):
            raise ValueError(
                f"Pedestrian '{self.id}': trajectory must be a list of waypoints, "
                f"got: {type(self.trajectory)}"
            )

        if len(self.trajectory) == 0:
            logger.info(
                f"Pedestrian '{self.id}': trajectory is empty. "
                "Pedestrian will remain static or move directly to goal."
            )
            return

        # Validate each waypoint
        for idx, wp in enumerate(self.trajectory):
            if not isinstance(wp, tuple) or len(wp) != 2:
                raise ValueError(
                    f"Pedestrian '{self.id}': trajectory waypoint {idx} must be "
                    f"a 2-tuple (x, y), got: {wp!r}"
                )

        # Check for duplicate consecutive waypoints
        self._warn_duplicate_waypoints()

    def _validate_speed(self):
        """Validate optional speed override."""
        if self.speed_m_s is None:
            return
        try:
            if float(self.speed_m_s) <= 0:
                raise ValueError
        except (TypeError, ValueError):
            raise ValueError(
                f"Pedestrian '{self.id}': speed_m_s must be a positive number, got: {self.speed_m_s!r}"
            ) from None

    def _validate_waits(self):
        """Validate optional wait rules."""
        if self.wait_at is None:
            return
        if not isinstance(self.wait_at, list):
            raise ValueError(
                f"Pedestrian '{self.id}': wait_at must be a list, got: {type(self.wait_at)}"
            )
        for rule in self.wait_at:
            if not isinstance(rule, PedestrianWaitRule):
                raise ValueError(
                    f"Pedestrian '{self.id}': wait_at entries must be PedestrianWaitRule instances"
                )

    def _validate_start_delay(self) -> None:
        """Validate optional start-delay dwell duration."""
        try:
            self.start_delay_s = float(self.start_delay_s)
        except (TypeError, ValueError):
            raise ValueError(
                f"Pedestrian '{self.id}': start_delay_s must be a non-negative number, "
                f"got: {self.start_delay_s!r}"
            ) from None
        if self.start_delay_s < 0:
            raise ValueError(
                f"Pedestrian '{self.id}': start_delay_s must be >= 0, got: {self.start_delay_s!r}"
            )

    def _warn_duplicate_waypoints(self):
        """Warn about duplicate consecutive trajectory waypoints."""
        if not self.trajectory or len(self.trajectory) < 2:
            return

        for idx in range(len(self.trajectory) - 1):
            if self.trajectory[idx] == self.trajectory[idx + 1]:
                logger.warning(
                    f"Pedestrian '{self.id}': duplicate consecutive waypoints at index {idx} "
                    f"({self.trajectory[idx]}). This may cause navigation issues."
                )

    def _warn_if_static(self):
        """Warn if pedestrian has neither goal nor trajectory (static)."""
        if self.goal is None and self.trajectory is None and self.role is None:
            logger.warning(
                f"Pedestrian '{self.id}': neither goal nor trajectory specified. "
                "Pedestrian will remain static."
            )

    def _validate_role(self) -> None:
        """Validate and normalize the optional role field."""
        if self.role is None:
            return
        if not isinstance(self.role, str):
            raise ValueError(f"Pedestrian '{self.id}': role must be a string, got {self.role!r}")
        normalized = self.role.strip().lower()
        if not normalized or normalized == "none":
            self.role = None
            return
        allowed = {"wait", "follow", "lead", "accompany", "join", "leave"}
        if normalized not in allowed:
            raise ValueError(
                f"Pedestrian '{self.id}': role must be one of {sorted(allowed)}, got {self.role!r}"
            )
        self.role = normalized

    def _validate_role_target(self) -> None:
        """Validate optional role target identifiers."""
        if self.role_target_id is None:
            return
        if not isinstance(self.role_target_id, str) or not self.role_target_id.strip():
            raise ValueError(
                f"Pedestrian '{self.id}': role_target_id must be a non-empty string, "
                f"got {self.role_target_id!r}"
            )
        self.role_target_id = self.role_target_id.strip()

    def _validate_role_offset(self) -> None:
        """Validate optional role offsets for follow/lead/accompany behavior."""
        if self.role_offset is None:
            return
        if not isinstance(self.role_offset, (tuple, list)) or len(self.role_offset) != 2:
            raise ValueError(
                f"Pedestrian '{self.id}': role_offset must be a 2-item tuple/list, "
                f"got {self.role_offset!r}"
            )
        self.role_offset = (float(self.role_offset[0]), float(self.role_offset[1]))

    def _validate_proximity_hold(self) -> None:
        """Validate the optional proximity-released hold configuration.

        A proximity hold lets the pedestrian wait at the curb until a robot approaches
        ``hold_ref_point``. ``hold_ref_point`` and ``hold_timeout_s`` are only meaningful
        alongside ``hold_until_robot_within_m`` and are rejected when it is absent so
        misconfigured scenarios fail loudly rather than silently ignoring the fields.
        """
        self._normalize_hold_ref_point()
        self._normalize_hold_timeout()

        if self.hold_until_robot_within_m is None:
            if self.hold_ref_point is not None or self.hold_timeout_s is not None:
                raise ValueError(
                    f"Pedestrian '{self.id}': hold_ref_point/hold_timeout_s require "
                    "hold_until_robot_within_m to be set"
                )
            return

        self.hold_until_robot_within_m = self._coerce_positive_hold_value(
            self.hold_until_robot_within_m,
            "hold_until_robot_within_m",
        )
        if self.hold_ref_point is None:
            raise ValueError(
                f"Pedestrian '{self.id}': hold_until_robot_within_m requires hold_ref_point"
            )
        if self.trajectory is None:
            raise ValueError(
                f"Pedestrian '{self.id}': hold_until_robot_within_m requires a trajectory so the "
                "hold can engage at a curb waypoint before the crossing"
            )

    def _normalize_hold_ref_point(self) -> None:
        """Validate and normalize the optional proximity-hold reference point."""
        if self.hold_ref_point is None:
            return
        if not isinstance(self.hold_ref_point, (tuple, list)) or len(self.hold_ref_point) != 2:
            raise ValueError(
                f"Pedestrian '{self.id}': hold_ref_point must be a 2-item tuple/list, "
                f"got {self.hold_ref_point!r}"
            )
        point = (float(self.hold_ref_point[0]), float(self.hold_ref_point[1]))
        if not isfinite(point[0]) or not isfinite(point[1]):
            raise ValueError(
                f"Pedestrian '{self.id}': hold_ref_point coordinates must be finite, "
                f"got {self.hold_ref_point!r}"
            )
        self.hold_ref_point = point

    def _normalize_hold_timeout(self) -> None:
        """Validate and normalize the optional proximity-hold fail-open timeout."""
        if self.hold_timeout_s is None:
            return
        self.hold_timeout_s = self._coerce_positive_hold_value(
            self.hold_timeout_s, "hold_timeout_s"
        )

    def _coerce_positive_hold_value(self, value: object, field_name: str) -> float:
        """Coerce a proximity-hold field to a strictly positive float.

        Returns:
            float: The validated positive value.
        """
        try:
            coerced = float(value)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            raise ValueError(
                f"Pedestrian '{self.id}': {field_name} must be a positive number, got: {value!r}"
            ) from None
        if not isfinite(coerced):
            raise ValueError(f"Pedestrian '{self.id}': {field_name} must be finite, got: {value!r}")
        if coerced <= 0:
            raise ValueError(f"Pedestrian '{self.id}': {field_name} must be > 0, got: {value!r}")
        return coerced

    def _validate_metadata(self) -> None:
        """Validate and copy optional per-pedestrian metadata."""
        if not isinstance(self.metadata, dict):
            raise ValueError(
                f"Pedestrian '{self.id}': metadata must be a mapping, got {self.metadata!r}"
            )
        self.metadata = dict(self.metadata)


@dataclass
class InfrastructureZone:
    """Semantic public-space zone used by certification and route-validation tools.

    The zone is metadata only for runtime simulation. Certification consumes it to
    reject AMV/robot routes through pedestrian-only or otherwise restricted areas.
    """

    id: str
    zone_type: str
    vertices: list[Vec2D]
    allowed_actor_types: tuple[str, ...] = ("pedestrian",)
    note: str | None = None

    def __post_init__(self) -> None:
        """Normalize and validate the infrastructure-zone payload."""
        if not isinstance(self.id, str) or not self.id.strip():
            raise ValueError("InfrastructureZone id must be a non-empty string")
        self.id = self.id.strip()
        if not isinstance(self.zone_type, str) or not self.zone_type.strip():
            raise ValueError(f"InfrastructureZone '{self.id}' zone_type must be non-empty")
        self.zone_type = self.zone_type.strip().lower()
        if len(self.vertices) < 3:
            raise ValueError(f"InfrastructureZone '{self.id}' requires at least three vertices")
        self.vertices = [(float(x), float(y)) for x, y in self.vertices]
        polygon = self.polygon()
        if polygon.is_empty or not polygon.is_valid or polygon.area <= 0:
            raise ValueError(f"InfrastructureZone '{self.id}' must form a valid non-empty polygon")
        allowed = tuple(str(actor).strip().lower() for actor in self.allowed_actor_types)
        allowed = tuple(actor for actor in allowed if actor)
        if not allowed:
            raise ValueError(
                f"InfrastructureZone '{self.id}' allowed_actor_types must not be empty"
            )
        self.allowed_actor_types = allowed
        if self.note is not None:
            self.note = str(self.note)

    def polygon(self) -> Polygon:
        """Return the zone as a Shapely polygon."""
        return Polygon(self.vertices)


@dataclass
class SocialGroupDefinition:
    """A scenario-declared social pedestrian group with a shared interaction space.

    This is diagnostic/social-space metadata for social-navigation benchmarking
    (issue #3972). It declares that a set of pedestrians form a socially related
    group (for example a standing conversation) whose shared "o-space" the robot
    should ideally not cut through. It does not by itself change pedestrian
    physics; it is consumed by group-space intrusion metrics and, in a later
    slice, by a group-avoidance planner wrapper.

    Attributes:
        group_id (str): Unique, non-empty identifier for the group.
        type (str): Group category, e.g. ``conversation``, ``queue``,
            ``walking_group``, ``static_group``. Kept descriptive, not normative.
        members (tuple[str, ...]): Non-empty tuple of member pedestrian ids. When
            single pedestrians are declared on the map, these must resolve.
        formation (str): Descriptive formation label, e.g. ``circular_conversation``.
        centroid (Vec2D): Finite ``(x, y)`` center of the group's shared space.
        radius (float): Positive radius of the circular o-space proxy in meters.
        o_space_polygon (list[Vec2D] | None): Optional explicit o-space polygon
            (>= 3 finite points forming a valid non-empty polygon). When omitted,
            metrics use a circular proxy from ``centroid`` and ``radius``.
        metadata (dict[str, Any]): Optional JSON/YAML-safe attribution metadata.
    """

    group_id: str
    type: str
    members: tuple[str, ...]
    formation: str
    centroid: Vec2D
    radius: float
    o_space_polygon: list[Vec2D] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Normalize and validate the social-group payload."""
        self._validate_identity()
        self._validate_geometry()
        if self.o_space_polygon is not None:
            self._validate_polygon()
        if not isinstance(self.metadata, dict):
            raise ValueError(f"SocialGroupDefinition '{self.group_id}' metadata must be a mapping")

    def _validate_identity(self) -> None:
        """Normalize and validate id, type, members, and formation labels."""
        if not isinstance(self.group_id, str) or not self.group_id.strip():
            raise ValueError("SocialGroupDefinition group_id must be a non-empty string")
        self.group_id = self.group_id.strip()
        if not isinstance(self.type, str) or not self.type.strip():
            raise ValueError(f"SocialGroupDefinition '{self.group_id}' type must be non-empty")
        self.type = self.type.strip().lower()

        try:
            members = tuple(str(member).strip() for member in self.members)
        except TypeError as exc:
            raise ValueError(
                f"SocialGroupDefinition '{self.group_id}' members must be an iterable of strings"
            ) from exc
        members = tuple(member for member in members if member)
        if not members:
            raise ValueError(
                f"SocialGroupDefinition '{self.group_id}' requires at least one member id"
            )
        self.members = members

        if not isinstance(self.formation, str) or not self.formation.strip():
            raise ValueError(f"SocialGroupDefinition '{self.group_id}' formation must be non-empty")
        self.formation = self.formation.strip().lower()

    def _validate_geometry(self) -> None:
        """Normalize and validate the centroid and radius."""
        try:
            cx, cy = (float(self.centroid[0]), float(self.centroid[1]))
        except (TypeError, ValueError, IndexError) as exc:
            raise ValueError(
                f"SocialGroupDefinition '{self.group_id}' centroid must be an (x, y) pair"
            ) from exc
        if not (isfinite(cx) and isfinite(cy)):
            raise ValueError(f"SocialGroupDefinition '{self.group_id}' centroid must be finite")
        self.centroid = (cx, cy)

        self.radius = float(self.radius)
        if not isfinite(self.radius) or self.radius <= 0.0:
            raise ValueError(f"SocialGroupDefinition '{self.group_id}' radius must be positive")

    def _validate_polygon(self) -> None:
        """Normalize and validate the optional explicit o-space polygon."""
        try:
            points = [(float(x), float(y)) for x, y in self.o_space_polygon]
        except (TypeError, ValueError, IndexError, KeyError) as exc:
            raise ValueError(
                f"SocialGroupDefinition '{self.group_id}' o_space_polygon points must be (x, y) pairs"
            ) from exc
        if len(points) < 3:
            raise ValueError(
                f"SocialGroupDefinition '{self.group_id}' o_space_polygon requires "
                "at least three points"
            )
        if not all(isfinite(x) and isfinite(y) for x, y in points):
            raise ValueError(
                f"SocialGroupDefinition '{self.group_id}' o_space_polygon points must be finite"
            )
        polygon = Polygon(points)
        if polygon.is_empty or not polygon.is_valid or polygon.area <= 0:
            raise ValueError(
                f"SocialGroupDefinition '{self.group_id}' o_space_polygon must form a "
                "valid non-empty polygon"
            )
        self.o_space_polygon = points

    def o_space(self) -> Polygon:
        """Return the group's o-space as a Shapely polygon.

        Uses the explicit ``o_space_polygon`` when present, otherwise a circular
        proxy centered on ``centroid`` with ``radius``.

        Returns:
            Polygon: The group's shared-space polygon.
        """
        if self.o_space_polygon is not None:
            return Polygon(self.o_space_polygon)
        return Point(self.centroid).buffer(self.radius)

    def as_spec(self) -> dict[str, Any]:
        """Return a JSON-safe specification of this group for metrics/planners.

        Returns:
            dict[str, Any]: Serializable group geometry and attribution.
        """
        return {
            "group_id": self.group_id,
            "type": self.type,
            "members": list(self.members),
            "formation": self.formation,
            "centroid": [self.centroid[0], self.centroid[1]],
            "radius": self.radius,
            "o_space_polygon": (
                [[x, y] for x, y in self.o_space_polygon]
                if self.o_space_polygon is not None
                else None
            ),
            "metadata": dict(self.metadata),
        }


def parse_social_group_definitions(entries: Any) -> list[SocialGroupDefinition]:
    """Parse scenario ``social_groups`` entries into validated definitions.

    Args:
        entries: A list of mapping entries (or ``None``) as declared under the
            scenario-level ``social_groups`` key.

    Returns:
        list[SocialGroupDefinition]: Parsed and validated group definitions.

    Raises:
        ValueError: If the payload shape or any entry is invalid.
    """
    if entries is None:
        return []
    if not isinstance(entries, (list, tuple)):
        raise ValueError("social_groups must be a list of group definitions")
    groups: list[SocialGroupDefinition] = []
    for idx, entry in enumerate(entries):
        if not isinstance(entry, dict):
            raise ValueError(f"social_groups[{idx}] must be a mapping")
        try:
            members = entry["members"]
            group = SocialGroupDefinition(
                group_id=entry["group_id"],
                type=entry["type"],
                members=tuple(members) if isinstance(members, (list, tuple)) else members,
                formation=entry["formation"],
                centroid=entry["centroid"],
                radius=entry["radius"],
                o_space_polygon=entry.get("o_space_polygon"),
                metadata=dict(entry.get("metadata", {})),
            )
        except KeyError as exc:
            raise ValueError(f"social_groups[{idx}] missing required key {exc}") from exc
        groups.append(group)
    return groups


@dataclass
class MapDefinition:
    """
    A class to represent a map definition.

    Methods
    -------
    __post_init__():
        Validates the map definition and initializes the obstacles_pysf and
            robot_routes_by_spawn_id attributes.
    num_start_pos():
        Returns the number of start positions.
    max_target_dist():
        Returns the maximum target distance.
    find_route(spawn_id: int, goal_id: int):
        Returns the route for the given spawn id and goal id.
    """

    width: float
    """The width of the map."""

    height: float

    obstacles: list[Obstacle]
    """The obstacles in the map."""

    robot_spawn_zones: list[Rect]
    """The robot spawn zones. Mustn't be empty."""

    ped_spawn_zones: list[Rect]
    robot_goal_zones: list[Rect]
    """The robot goal zones. Mustn't be empty."""

    bounds: list[Line2D]
    """Map boundary segments in either flat (x_start, x_end, y_start, y_end) or pair-of-points form.

    Runtime normalization converts pair-of-points bounds into the flat tuple format
    expected by the fast-pysf backend and legacy map utilities.
    """
    robot_routes: list[GlobalRoute]
    ped_goal_zones: list[Rect]
    ped_crowded_zones: list[Rect]
    ped_routes: list[GlobalRoute]
    single_pedestrians: list[SinglePedestrianDefinition] = field(default_factory=list)
    """List of individually controlled pedestrians with explicit start/goal/trajectory definitions."""

    poi_positions: list[Vec2D] = field(default_factory=list)
    """Point-of-interest waypoints parsed from SVG maps."""

    poi_labels: dict[str, str] = field(default_factory=dict)
    """Mapping from POI identifiers to human-readable labels."""

    allowed_areas: list[Polygon] | None = None
    """Explicit driveable areas from OSM. Optional, used for path planning bounds."""

    semantic_boundaries: list[SemanticBoundary] = field(default_factory=list)
    """2D semantic boundary metadata parsed from SVG path labels.

    This is diagnostic-only metadata: it does not affect collision physics,
    obstacle logic, or planner behaviour.  It is consumed by topology,
    prediction, and observation-noise diagnostics.
    """

    infrastructure_zones: list[InfrastructureZone] = field(default_factory=list)
    """Semantic public-space zones for certification-only route validation."""

    social_groups: list[SocialGroupDefinition] = field(default_factory=list)
    """Scenario-declared social pedestrian groups with shared-space geometry.

    Diagnostic social-space metadata (issue #3972): it does not alter pedestrian
    physics but is exposed to group-space intrusion metrics and group-aware
    planner wrappers.
    """

    svg_geometry_contract: str = GEOMETRY_CONTRACT_LEGACY
    """SVG geometry contract that produced this map (issue #8314).

    ``"legacy"`` reproduces the historical transform-ignoring coordinates;
    ``"corrected"`` applies nested ancestor ``translate(...)`` transforms.
    Rows from different contracts must never be pooled as comparable evidence.
    """

    goal_completion_policy: str = GOAL_COMPLETION_POLICY_WAYPOINT_RADIUS_V1
    """Versioned success definition used for robot route completion.

    ``waypoint_radius_v1`` preserves the historical final-waypoint distance
    predicate.  ``goal_zone_entry_v1`` is an explicit opt-in that completes a
    route when the robot centre enters the bound route goal rectangle, or comes
    within ``GOAL_ZONE_TARGET_TOLERANCE_M`` of the sampled target point (issue #10776).
    """

    _poi_positions_by_label: dict[str, Vec2D] = field(init=False, default_factory=dict, repr=False)
    """Internal lookup table from POI label to position for faster access."""
    obstacles_pysf: list[Line2D] = field(init=False)
    """Transformed obstacles in pysf format. Are generated in __post_init__."""
    robot_routes_by_spawn_id: dict[int, list[GlobalRoute]] = field(init=False)

    def __post_init__(self):
        """
        Validates the map definition and initializes the obstacles_pysf and
        robot_routes_by_spawn_id attributes.
        Raises a ValueError if the width or height is less than 0,
        if the robot spawn zones or goal zones are empty,
        or if the bounds are not exactly 4.
        """
        self.bounds = _normalize_bounds(self.bounds)
        obstacle_lines = [line for obstacle in self.obstacles for line in obstacle.lines]
        self.obstacles_pysf = obstacle_lines + self.bounds

        self.robot_routes_by_spawn_id = {}
        for route in self.robot_routes:
            if route.spawn_id in self.robot_routes_by_spawn_id:
                self.robot_routes_by_spawn_id[route.spawn_id].append(route)
            else:
                self.robot_routes_by_spawn_id[route.spawn_id] = [route]
        if not self.robot_routes:
            logger.warning("MapDefinition has no robot routes; planners may synthesize defaults.")

        if self.width <= 0 or self.height <= 0:
            logger.critical(
                "Map width and height mustn't be zero or negative! "
                + f"Width: {self.width}, Height: {self.height}",
            )

        if self.svg_geometry_contract not in SUPPORTED_GEOMETRY_CONTRACTS:
            raise ValueError(
                f"Unknown svg_geometry_contract {self.svg_geometry_contract!r}. "
                f"Supported contracts: {sorted(SUPPORTED_GEOMETRY_CONTRACTS)}."
            )
        self.goal_completion_policy = normalize_goal_completion_policy(self.goal_completion_policy)

        if not self.robot_spawn_zones:
            logger.error("Robot spawn zones mustn't be empty!")

        if not self.robot_goal_zones:
            logger.error("Robot goal zones mustn't be empty!")

        if len(self.bounds) != 4:
            logger.critical(
                "Invalid bounds! Expected exactly 4 bounds! " + f"Found {len(self.bounds)} bounds!",
            )

        # Validate single pedestrians
        self._validate_single_pedestrians()
        self._validate_social_groups()
        self._validate_pois()
        self._build_poi_lookup()

    def _validate_single_pedestrians(self):
        """
        Validates single pedestrian definitions for:
        - Unique IDs
        - Valid coordinates within map bounds
        - Mutually exclusive goal/trajectory (already validated in SinglePedestrianDefinition)
        - Warns about overlapping start positions
        """
        if not self.single_pedestrians:
            return

        self._check_duplicate_ids()
        self._validate_pedestrian_coordinates()
        self._warn_overlapping_positions()

    def _check_duplicate_ids(self):
        """Check for duplicate pedestrian IDs."""
        seen_ids = set()
        duplicates = []
        for ped in self.single_pedestrians:
            if ped.id in seen_ids:
                duplicates.append(ped.id)
            seen_ids.add(ped.id)

        if duplicates:
            raise ValueError(
                f"Duplicate single pedestrian IDs found: {', '.join(set(duplicates))}. "
                "Ensure all pedestrian IDs are unique."
            )

    def _validate_pedestrian_coordinates(self):
        """Validate that pedestrian coordinates are within map bounds."""
        for ped in self.single_pedestrians:
            self._check_start_position(ped)
            self._check_goal_position(ped)
            self._check_trajectory_waypoints(ped)

    def _check_start_position(self, ped: SinglePedestrianDefinition):
        """Check if start position is within bounds."""
        x, y = ped.start
        if not (0 <= x <= self.width and 0 <= y <= self.height):
            logger.warning(
                f"Pedestrian '{ped.id}' start position ({x}, {y}) is outside map bounds "
                f"(0, 0) to ({self.width}, {self.height})."
            )

    def _check_goal_position(self, ped: SinglePedestrianDefinition):
        """Check if goal position is within bounds."""
        if ped.goal is None:
            return
        gx, gy = ped.goal
        if not (0 <= gx <= self.width and 0 <= gy <= self.height):
            logger.warning(
                f"Pedestrian '{ped.id}' goal position ({gx}, {gy}) is outside map bounds "
                f"(0, 0) to ({self.width}, {self.height})."
            )

    def _check_trajectory_waypoints(self, ped: SinglePedestrianDefinition):
        """Check if trajectory waypoints are within bounds."""
        if ped.trajectory is None:
            return
        for idx, waypoint in enumerate(ped.trajectory):
            wx, wy = waypoint
            if not (0 <= wx <= self.width and 0 <= wy <= self.height):
                logger.warning(
                    f"Pedestrian '{ped.id}' trajectory waypoint {idx} ({wx}, {wy}) "
                    f"is outside map bounds (0, 0) to ({self.width}, {self.height})."
                )

    def _warn_overlapping_positions(self):
        """Warn about pedestrians with overlapping start positions."""
        for i, ped1 in enumerate(self.single_pedestrians):
            for ped2 in self.single_pedestrians[i + 1 :]:
                dist = sqrt(
                    (ped1.start[0] - ped2.start[0]) ** 2 + (ped1.start[1] - ped2.start[1]) ** 2
                )
                if dist < 0.5:  # threshold for overlap warning
                    logger.warning(
                        f"Pedestrians '{ped1.id}' and '{ped2.id}' have overlapping start positions "
                        f"(distance: {dist:.2f}m < 0.5m threshold)."
                    )

    def _validate_social_groups(self) -> None:
        """Validate social groups for unique ids and resolvable members.

        Group ids must be unique. When single pedestrians are declared, group
        members must resolve to declared pedestrian ids (fail fast), so scenarios
        cannot silently reference non-existent members.
        """
        if not self.social_groups:
            return

        seen_ids: set[str] = set()
        for group in self.social_groups:
            if group.group_id in seen_ids:
                raise ValueError(f"Duplicate social group id '{group.group_id}'.")
            seen_ids.add(group.group_id)

        if self.single_pedestrians:
            known = {ped.id for ped in self.single_pedestrians}
            for group in self.social_groups:
                unresolved = sorted(m for m in group.members if m not in known)
                if unresolved:
                    raise ValueError(
                        f"Social group '{group.group_id}' references unknown "
                        f"single-pedestrian member ids: {unresolved}."
                    )

    def _validate_pois(self) -> None:
        """Validate POI identifiers, counts, and bounds."""
        if not self.poi_positions and not self.poi_labels:
            return

        if len(self.poi_positions) != len(self.poi_labels):
            raise ValueError(
                "poi_positions and poi_labels must have the same length: "
                f"{len(self.poi_positions)} positions vs {len(self.poi_labels)} labels."
            )

        if len(set(self.poi_labels.keys())) != len(self.poi_labels):
            raise ValueError("POI identifiers must be unique.")

        for poi in self.poi_positions:
            if not (0 <= poi[0] <= self.width and 0 <= poi[1] <= self.height):
                raise ValueError(
                    f"POI position {poi} is outside map bounds (0, 0) to ({self.width}, {self.height})."
                )

    def _build_poi_lookup(self) -> None:
        """Construct a label-to-position mapping for efficient POI lookup."""
        self._poi_positions_by_label.clear()
        for idx, poi_label in enumerate(self.poi_labels.values()):
            # Preserve first occurrence if duplicate labels exist
            self._poi_positions_by_label.setdefault(poi_label, self.poi_positions[idx])

    @property
    def num_start_pos(self) -> int:
        """
        Returns the number of start positions as an integer.
        """
        return len({r.spawn_id for r in self.robot_routes})

    @property
    def max_target_dist(self) -> float:
        """
        Returns the maximum target distance as a float.
        """
        return sqrt(2) * (max(self.width, self.height) * 2)

    def find_route(self, spawn_id: int, goal_id: int) -> GlobalRoute | None:
        """
        Returns the route for the given spawn id and goal id. If no route is found, returns None.

        Returns:
            GlobalRoute | None: The matching route object, or None if no route matches the
                given spawn and goal IDs.
        """
        return next(
            filter(
                lambda r: r.goal_id == goal_id and r.spawn_id == spawn_id,
                self.robot_routes,
            ),
            None,
        )

    def get_poi_by_label(self, label: str) -> Vec2D:
        """Retrieve POI position by human-readable label.

        Args:
            label: POI label to search for.

        Returns:
            POI position as a Vec2D tuple.

        Raises:
            KeyError: If the requested label does not exist.
        """
        try:
            return self._poi_positions_by_label[label]
        except KeyError as exc:  # pragma: no cover - thin wrapper
            raise KeyError(f"No POI with label '{label}' found in map.") from exc

    def get_map_bounds(self) -> tuple[float, float, float, float]:
        """Returns the min and max of x and y bounds.

        Returns:
            tuple: Contains minimum and maximum coordinates as (x_min, x_max, y_min, y_max).
                    - x_min (float): Minimum x coordinate
                    - x_max (float): Maximum x coordinate
                    - y_min (float): Minimum y coordinate
                    - y_max (float): Maximum y coordinate
        """

        # Flatten list of tuples into separate x and y coordinates
        x_coords = []
        y_coords = []

        for x_start, x_end, y_start, y_end in self.bounds:
            x_coords.extend([x_start, x_end])
            y_coords.extend([y_start, y_end])

        # Get min/max values
        x_min, x_max = min(x_coords), max(x_coords)
        y_min, y_max = min(y_coords), max(y_coords)

        return x_min, x_max, y_min, y_max

    def plot_map_obstacles(self, ax) -> None:
        """Plot map obstacles on the given matplotlib axis.

        Args:
            ax: matplotlib.axes.Axes
                The axis on which to plot the obstacles.

        Raises:
            TypeError: If ax is not a matplotlib.axes.Axes object.
        """

        # Keep plotting optional for canonical simulation/runner imports.  In
        # particular, native diagnostics must not pay Matplotlib's first-use
        # font-cache cost before their bounded execution deadline starts.
        import matplotlib.axes  # noqa: PLC0415
        import matplotlib.patches as mpl_patches  # noqa: PLC0415
        from matplotlib.path import Path as MplPath  # noqa: PLC0415

        if not isinstance(ax, matplotlib.axes.Axes):
            raise TypeError("ax must be a matplotlib.axes.Axes object")
        for obstacle in self.obstacles:
            for polygon in obstacle.iter_polygons():
                # Build a compound path so holes are subtracted rather than
                # overpainted — prevents erasing obstacles drawn inside a hole.
                verts: list = []
                codes: list = []
                ext_coords = list(polygon.exterior.coords)
                verts.extend(ext_coords)
                codes.extend(
                    [MplPath.MOVETO]
                    + [MplPath.LINETO] * (len(ext_coords) - 2)
                    + [MplPath.CLOSEPOLY]
                )
                for interior in polygon.interiors:
                    int_coords = list(interior.coords)
                    verts.extend(int_coords)
                    codes.extend(
                        [MplPath.MOVETO]
                        + [MplPath.LINETO] * (len(int_coords) - 2)
                        + [MplPath.CLOSEPOLY]
                    )
                path = MplPath(verts, codes)
                ax.add_patch(
                    mpl_patches.PathPatch(path, facecolor=scene.WALL_HEX, edgecolor="none")
                )

    def is_point_in_driveable_area(self, point: Vec2D) -> bool:
        """Check if a point is in a driveable area.

        If allowed_areas is set (from OSM), checks containment in those explicit areas.
        Otherwise, checks that the point is NOT in any obstacle.

        Args:
            point: (x, y) coordinate tuple

        Returns:
            True if point is in driveable area, False otherwise
        """
        p = Point(point)

        if self.allowed_areas is not None:
            # Use explicit driveable areas if present (from OSM)
            return any(poly.contains(p) for poly in self.allowed_areas)

        # Fallback: point is driveable if NOT in any obstacle
        return not any(obs.contains_point(point) for obs in self.obstacles)

    def __getstate__(self):
        """Customize pickling to drop non-serializable prepared geometries.

        Returns:
            dict: Serializable state without prepared geometries.
        """
        state = self.__dict__.copy()
        # Drop shapely prepared geometries to keep pickling safe
        state.pop("_prepared_obstacles", None)
        # Spawn-clearance caches (issue #9725) hold prepared geometries too; they are
        # rebuilt lazily after unpickling.
        for cache_name in (
            "_robot_start_exclusion_cache",
            "_ped_relocation_block_cache",
            "_ped_relocation_wall_cache",
        ):
            state.pop(cache_name, None)
        return state

    def __setstate__(self, state):
        """Restore state from unpickling, reinitializing prepared geometries as None."""
        self.__dict__.update(state)
        # Prepared obstacles will be lazily recreated when needed
        if not hasattr(self, "_prepared_obstacles"):
            self._prepared_obstacles = None
        # Legacy pickle compatibility: initialize missing POI-related fields
        if not hasattr(self, "_poi_positions_by_label"):
            self._poi_positions_by_label = {}
        if not hasattr(self, "poi_labels"):
            self.poi_labels = {}
        if not hasattr(self, "poi_positions"):
            self.poi_positions = []
        if not hasattr(self, "single_pedestrians"):
            self.single_pedestrians = []
        if not hasattr(self, "semantic_boundaries"):
            self.semantic_boundaries = []
        if not hasattr(self, "infrastructure_zones"):
            self.infrastructure_zones = []
        if not hasattr(self, "social_groups"):
            self.social_groups = []
        if "svg_geometry_contract" not in self.__dict__:
            self.svg_geometry_contract = GEOMETRY_CONTRACT_LEGACY
        self._build_poi_lookup()


@dataclass
class MapDefinitionPool:
    """
    A class to represent a pool of map definitions.

    Attributes
    ----------
    maps_folder : str
        The directory where the map files are located.
    map_defs : Dict[str, MapDefinition]
        The dictionary of map definitions, with the map name as the key.

    Methods
    -------
    __post_init__():
        Validates and initializes the map_defs attribute.
    choose_random_map():
        Returns a random map definition from the pool.
    """

    maps_folder: str = DEFAULT_MAPS_FOLDER
    """The directory where the **default** map files are located."""
    map_defs: dict[str, MapDefinition] = field(default_factory=dict)

    def __post_init__(self):
        """
        Validates and initializes the map_defs attribute.
        If map_defs is empty, it loads the map definitions from the files in the
        maps_folder directory.
        Raises a ValueError if the maps_folder directory does not exist or if
        map_defs is still empty after loading.
        """

        # If map_defs is empty, load the map definitions from the files
        if not self.map_defs:
            self.map_defs = self._load_map_definitions_from_folder(self.maps_folder)

        # If map_defs is still empty, raise an error
        if not self.map_defs:
            raise ValueError("Map pool is empty! Please specify some maps!")

    def _load_map_definitions_from_folder(
        self,
        maps_folder: str,
        *,
        capture_source_input_records: bool = False,
    ) -> dict[str, MapDefinition]:
        """Load SVG map definitions from a folder.

        Each SVG map is loaded via ``convert_map`` and then normalised so that
        every robot route has a corresponding reversed counterpart, matching the
        invariant that ``serialize_map`` enforces for legacy JSON maps.  SVG maps
        that were authored with explicit reversed routes (e.g. those generated by
        ``scripts/dev/json_to_svg_map.py``) are not affected because the
        normalisation checks for duplicates before inserting.

        Returns:
            dict[str, MapDefinition]: Dictionary mapping filenames (without extension) to
                parsed MapDefinition objects for all SVG map files found in the folder.
        """
        # Import here to avoid a circular import at module load time.
        from robot_sf.nav.svg_map_parser import convert_map  # noqa: PLC0415

        if not os.path.exists(maps_folder) or not os.path.isdir(maps_folder):
            raise ValueError(f"Map directory '{maps_folder}' does not exist!")

        entries = [
            f for f in os.listdir(maps_folder) if os.path.isfile(os.path.join(maps_folder, f))
        ]
        svg_names = {os.path.splitext(f)[0] for f in entries if f.lower().endswith(".svg")}
        map_names = sorted(svg_names)

        if not map_names:
            logger.debug(
                "No SVG map definition files found in '{}'; returning empty map_defs",
                maps_folder,
            )
            return {}

        map_defs: dict[str, MapDefinition] = {}

        for name in map_names:
            svg_path = os.path.join(maps_folder, f"{name}.svg")
            try:
                if capture_source_input_records:
                    with open(svg_path, "rb") as source_file:
                        source_bytes = source_file.read()
                    self.source_input_records.append(
                        {
                            "role": "default_map_pool",
                            "sha256": hashlib.sha256(source_bytes).hexdigest(),
                            "path": os.path.realpath(svg_path),
                            "map_id": name,
                            "parser": "svg",
                        }
                    )
                    map_def = convert_map(svg_path, source_bytes=source_bytes)
                else:
                    map_def = _load_pool_map_snapshot(svg_path)
            except OSError as exc:
                if not capture_source_input_records:
                    raise
                logger.warning("SVG map '{}' could not be read ({}); skipping", svg_path, exc)
                continue
            except ValueError as exc:
                logger.warning("SVG map '{}' failed validation ({}); skipping", svg_path, exc)
                continue

            if map_def is None:
                # convert_map already logs the failure reason internally.
                continue

            map_def = _ensure_symmetric_robot_routes(map_def)
            map_defs[name] = map_def
            logger.debug("Loaded SVG map '{}' from '{}'", name, svg_path)

        return map_defs

    def load_map_definitions_with_source_records(self) -> None:
        """Reload the default pool from byte snapshots and retain their input identities.

        This opt-in path is used only by callers that request runtime input records. The
        ordinary ``MapDefinitionPool`` construction path keeps its established parser call.
        """
        self.source_input_records = []
        self.map_defs = self._load_map_definitions_from_folder(
            self.maps_folder,
            capture_source_input_records=True,
        )
        if not self.map_defs:
            raise ValueError("Map pool is empty! Please specify some maps!")

    def choose_random_map(self) -> MapDefinition:
        """
        Returns a random map definition from the pool.

        Returns
        -------
        MapDefinition
            A random map definition.
        """

        return random.choice(list(self.map_defs.values()))

    def get_map(self, map_id: str) -> MapDefinition:
        """Return a map definition by id.

        Args:
            map_id: Key in the map_defs dictionary.

        Returns:
            MapDefinition: The requested map definition.

        Raises:
            KeyError: If map_id is not present in the pool.
        """
        key = map_id.strip()
        if not key:
            raise KeyError("map_id must be a non-empty string")
        try:
            return self.map_defs[key]
        except KeyError as exc:
            known = ", ".join(sorted(self.map_defs.keys())) or "<none>"
            raise KeyError(f"Unknown map_id '{key}'. Known: {known}") from exc


def _normalize_position(pos: Vec2D, *, min_x: float, min_y: float) -> Vec2D:
    """Normalize a position against map margins.

    Args:
        pos: Original position as (x, y).
        min_x: Minimum x margin.
        min_y: Minimum y margin.

    Returns:
        Vec2D: Normalized position.
    """
    return (pos[0] - min_x, pos[1] - min_y)


def _normalize_zone(rect: Rect, *, min_x: float, min_y: float) -> Rect:
    """Normalize a rectangular zone using map margins.

    Args:
        rect: Zone represented by three points.
        min_x: Minimum x margin.
        min_y: Minimum y margin.

    Returns:
        Rect: Normalized zone.
    """
    return (
        _normalize_position(rect[0], min_x=min_x, min_y=min_y),
        _normalize_position(rect[1], min_x=min_x, min_y=min_y),
        _normalize_position(rect[2], min_x=min_x, min_y=min_y),
    )


def _normalize_zones(zones: list[Rect], *, min_x: float, min_y: float) -> list[Rect]:
    """Normalize a list of zones using map margins.

    Args:
        zones: List of zone rectangles.
        min_x: Minimum x margin.
        min_y: Minimum y margin.

    Returns:
        list[Rect]: Normalized zones.
    """
    return [_normalize_zone(zone, min_x=min_x, min_y=min_y) for zone in zones]


def _normalize_obstacles(
    obstacle_vertices: list[list[Vec2D]],
    *,
    min_x: float,
    min_y: float,
) -> list[Obstacle]:
    """Normalize obstacle vertices using map margins.

    Args:
        obstacle_vertices: Raw obstacle vertex lists.
        min_x: Minimum x margin.
        min_y: Minimum y margin.

    Returns:
        list[Obstacle]: Normalized obstacles.
    """
    return [
        Obstacle([_normalize_position(p, min_x=min_x, min_y=min_y) for p in vertices])
        for vertices in obstacle_vertices
    ]


def _normalize_routes(
    route_defs: list[dict],
    *,
    spawn_zones: list[Rect],
    goal_zones: list[Rect],
    min_x: float,
    min_y: float,
) -> list[GlobalRoute]:
    """Normalize route definitions into GlobalRoute objects.

    Args:
        route_defs: Raw route dictionaries.
        spawn_zones: Normalized spawn zones for lookups.
        goal_zones: Normalized goal zones for lookups.
        min_x: Minimum x margin.
        min_y: Minimum y margin.

    Returns:
        list[GlobalRoute]: Normalized routes.
    """
    return [
        GlobalRoute(
            entry["spawn_id"],
            entry["goal_id"],
            [_normalize_position(point, min_x=min_x, min_y=min_y) for point in entry["waypoints"]],
            spawn_zones[entry["spawn_id"]],
            goal_zones[entry["goal_id"]],
        )
        for entry in route_defs
    ]


def _load_pool_map_snapshot(svg_path: str) -> MapDefinition | None:
    """Return a private copy of one default-pool SVG map, parsing it once per process.

    The cache key is the real path plus the SHA-256 of the bytes read now, so an edited file is
    parsed again. The parser reads the same byte snapshot that the key was computed from. Maps
    that fail to parse are not cached; the caller sees the same error or ``None`` every time.

    Returns:
        MapDefinition | None: A fresh, unshared map definition, or ``None`` when parsing failed.
    """
    from robot_sf.nav.svg_map_parser import convert_map  # noqa: PLC0415

    with open(svg_path, "rb") as source_file:
        source_bytes = source_file.read()
    key = (os.path.realpath(svg_path), hashlib.sha256(source_bytes).hexdigest())
    with _MAP_POOL_PARSE_CACHE_LOCK:
        snapshot = _MAP_POOL_PARSE_CACHE.get(key)
        if snapshot is not None:
            _MAP_POOL_PARSE_CACHE.move_to_end(key)
    if snapshot is None:
        map_def = convert_map(svg_path, source_bytes=source_bytes)
        if map_def is None:
            return None
        snapshot = pickle.dumps(map_def, protocol=pickle.HIGHEST_PROTOCOL)
        with _MAP_POOL_PARSE_CACHE_LOCK:
            _MAP_POOL_PARSE_CACHE[key] = snapshot
            while len(_MAP_POOL_PARSE_CACHE) > _MAP_POOL_PARSE_CACHE_LIMIT:
                _MAP_POOL_PARSE_CACHE.popitem(last=False)
    return pickle.loads(snapshot)


def _ensure_symmetric_robot_routes(map_def: MapDefinition) -> MapDefinition:
    """Return *map_def* with a reversed counterpart added for every robot route that lacks one.

    ``serialize_map`` always doubles robot routes (forward + reversed).  SVG
    maps authored without reversed routes would otherwise produce half as many
    routes, causing robots to be unable to travel back along the same path.
    This function brings SVG-loaded maps in line with that invariant without
    duplicating routes that were already included in the SVG.

    Args:
        map_def: Map definition as returned by ``convert_map``.

    Returns:
        MapDefinition: A copy of *map_def* with symmetric robot routes.
    """
    existing_pairs = {(r.spawn_id, r.goal_id) for r in map_def.robot_routes}
    missing = [
        _reverse_route(r)
        for r in map_def.robot_routes
        if (r.goal_id, r.spawn_id) not in existing_pairs
    ]
    if not missing:
        return map_def
    from dataclasses import replace  # noqa: PLC0415

    return replace(map_def, robot_routes=map_def.robot_routes + missing)


def _reverse_route(route: GlobalRoute) -> GlobalRoute:
    """Create a reversed route for a GlobalRoute.

    Args:
        route: Route to reverse.

    Returns:
        GlobalRoute: Reversed route.
    """
    return GlobalRoute(
        route.goal_id,
        route.spawn_id,
        list(reversed(route.waypoints)),
        route.goal_zone,
        route.spawn_zone,
    )


def _parse_wait_rules(wait_rules: list[dict] | None) -> list[PedestrianWaitRule] | None:
    """Parse wait rules from map data.

    Returns:
        list[PedestrianWaitRule] | None: Parsed wait rules or ``None`` when unset.
    """
    if wait_rules is None:
        return None
    if not isinstance(wait_rules, list):
        raise ValueError("single_pedestrians.wait_at must be a list of wait rules")
    parsed: list[PedestrianWaitRule] = []
    for idx, rule in enumerate(wait_rules):
        if not isinstance(rule, dict):
            raise ValueError(
                f"single_pedestrians.wait_at[{idx}] must be a mapping, got {type(rule)}"
            )
        if "waypoint_index" not in rule:
            raise ValueError(f"single_pedestrians.wait_at[{idx}] missing required waypoint_index")
        if "wait_s" not in rule:
            raise ValueError(f"single_pedestrians.wait_at[{idx}] missing required wait_s")
        note = rule.get("note")
        parsed.append(
            PedestrianWaitRule(
                waypoint_index=int(rule["waypoint_index"]),
                wait_s=float(rule["wait_s"]),
                note=str(note) if note is not None else None,
            )
        )
    return parsed


def _parse_single_pedestrians(
    map_structure: dict,
    *,
    min_x: float,
    min_y: float,
) -> list[SinglePedestrianDefinition]:
    """Parse single pedestrian definitions from map data.

    Args:
        map_structure: Raw map structure dictionary.
        min_x: Minimum x margin.
        min_y: Minimum y margin.

    Returns:
        list[SinglePedestrianDefinition]: Parsed single pedestrians.
    """
    if "single_pedestrians" not in map_structure:
        return []
    single_pedestrians: list[SinglePedestrianDefinition] = []
    for ped_def in map_structure["single_pedestrians"]:
        ped_id = ped_def["id"]
        start = _normalize_position(tuple(ped_def["start"]), min_x=min_x, min_y=min_y)
        goal = (
            _normalize_position(tuple(ped_def["goal"]), min_x=min_x, min_y=min_y)
            if ped_def.get("goal")
            else None
        )
        trajectory = (
            [
                _normalize_position(tuple(wp), min_x=min_x, min_y=min_y)
                for wp in ped_def["trajectory"]
            ]
            if ped_def.get("trajectory")
            else None
        )
        speed = ped_def.get("speed_m_s")
        wait_at = _parse_wait_rules(ped_def.get("wait_at"))
        start_delay_s = float(ped_def.get("start_delay_s", 0.0))
        note = ped_def.get("note")
        role = ped_def.get("role")
        role_target_id = ped_def.get("role_target_id")
        role_offset = ped_def.get("role_offset")
        metadata = ped_def.get("metadata", {})
        if metadata is None:
            metadata = {}
        if not isinstance(metadata, dict):
            raise ValueError(
                f"single_pedestrians metadata for '{ped_id}' must be a mapping, got: {metadata!r}"
            )
        role_target_value = str(role_target_id) if role_target_id is not None else None
        role_offset_tuple = None
        if role_offset is not None:
            if not isinstance(role_offset, (list, tuple)) or len(role_offset) != 2:
                raise ValueError(
                    "single_pedestrians.role_offset must be a 2-item list or tuple, "
                    f"got: {role_offset!r}"
                )
            role_offset_tuple = (float(role_offset[0]), float(role_offset[1]))
        hold_within = ped_def.get("hold_until_robot_within_m")
        hold_within = float(hold_within) if hold_within is not None else None
        hold_ref_raw = ped_def.get("hold_ref_point")
        hold_ref_point = (
            _normalize_position(tuple(hold_ref_raw), min_x=min_x, min_y=min_y)
            if hold_ref_raw is not None
            else None
        )
        hold_timeout_s = ped_def.get("hold_timeout_s")
        hold_timeout_s = float(hold_timeout_s) if hold_timeout_s is not None else None
        single_pedestrians.append(
            SinglePedestrianDefinition(
                id=ped_id,
                start=start,
                goal=goal,
                trajectory=trajectory,
                speed_m_s=float(speed) if speed is not None else None,
                wait_at=wait_at,
                start_delay_s=start_delay_s,
                note=str(note) if note is not None else None,
                role=str(role) if role is not None else None,
                role_target_id=role_target_value,
                role_offset=role_offset_tuple,
                hold_until_robot_within_m=hold_within,
                hold_ref_point=hold_ref_point,
                hold_timeout_s=hold_timeout_s,
                metadata=dict(metadata),
                initial_group_id=ped_def.get("initial_group_id"),
                join_radius_m=ped_def.get("join_radius_m"),
            )
        )
    return single_pedestrians


def _parse_infrastructure_zones(
    map_structure: dict,
    *,
    min_x: float,
    min_y: float,
) -> list[InfrastructureZone]:
    """Parse optional infrastructure zones from map data.

    Returns:
        list[InfrastructureZone]: Parsed certification-only infrastructure zones.
    """
    zones = map_structure.get("infrastructure_zones", [])
    if zones is None:
        return []
    if not isinstance(zones, list):
        raise ValueError("infrastructure_zones must be a list")
    parsed: list[InfrastructureZone] = []
    for idx, zone in enumerate(zones):
        if not isinstance(zone, dict):
            raise ValueError(f"infrastructure_zones[{idx}] must be a mapping")
        raw_vertices = zone.get("vertices")
        if not isinstance(raw_vertices, list):
            raise ValueError(f"infrastructure_zones[{idx}] missing vertices list")
        vertices = [
            _normalize_position(tuple(vertex), min_x=min_x, min_y=min_y) for vertex in raw_vertices
        ]
        allowed = zone.get("allowed_actor_types", ("pedestrian",))
        if isinstance(allowed, str):
            allowed_actor_types = (allowed,)
        else:
            allowed_actor_types = tuple(allowed)
        parsed.append(
            InfrastructureZone(
                id=str(zone.get("id") or f"infrastructure_zone_{idx}"),
                zone_type=str(zone.get("zone_type") or "restricted"),
                vertices=vertices,
                allowed_actor_types=allowed_actor_types,
                note=zone.get("note"),
            )
        )
    return parsed


def _build_map_bounds(width: float, height: float) -> list[Line2D]:
    """Build boundary lines for a rectangular map.

    Args:
        width: Map width.
        height: Map height.

    Returns:
        list[Line2D]: Boundary lines.
    """
    return [
        (0, width, 0, 0),  # bottom
        (0, width, height, height),  # top
        (0, 0, 0, height),  # left
        (width, width, 0, height),  # right
    ]


def _normalize_bounds(bounds: list[Line2D]) -> list[Line2D]:
    """Normalize bounds into the flat (x_start, x_end, y_start, y_end) format.

    Accepts either flat 4-tuples or pair-of-point Line2D entries and returns
    the flat representation used by the fast-pysf backend and map utilities.

    Returns:
        list[Line2D]: Bounds normalized into flat tuple format.
    """
    normalized: list[Line2D] = []
    for bound in bounds:
        if isinstance(bound, (tuple, list)) and len(bound) == 2:
            try:
                (x1, y1), (x2, y2) = bound  # type: ignore[misc]
                normalized.append((float(x1), float(x2), float(y1), float(y2)))
                continue
            except (TypeError, ValueError):
                # Fall back to raw bound when unpacking fails.
                pass
        normalized.append(bound)
    return normalized


def serialize_map(map_structure: dict) -> MapDefinition:
    """Convert a map structure dictionary into a MapDefinition object.

    Args:
        map_structure: The map structure dictionary.

    Returns:
        MapDefinition: The parsed map definition.
    """
    (min_x, max_x), (min_y, max_y) = map_structure["x_margin"], map_structure["y_margin"]
    width, height = max_x - min_x, max_y - min_y

    obstacles = _normalize_obstacles(map_structure["obstacles"], min_x=min_x, min_y=min_y)
    robot_goal_zones = _normalize_zones(map_structure["robot_goal_zones"], min_x=min_x, min_y=min_y)
    robot_spawn_zones = _normalize_zones(
        map_structure["robot_spawn_zones"], min_x=min_x, min_y=min_y
    )
    ped_goal_zones = _normalize_zones(map_structure["ped_goal_zones"], min_x=min_x, min_y=min_y)
    ped_spawn_zones = _normalize_zones(map_structure["ped_spawn_zones"], min_x=min_x, min_y=min_y)
    ped_crowded_zones = _normalize_zones(
        map_structure["ped_crowded_zones"], min_x=min_x, min_y=min_y
    )

    robot_routes = _normalize_routes(
        map_structure["robot_routes"],
        spawn_zones=robot_spawn_zones,
        goal_zones=robot_goal_zones,
        min_x=min_x,
        min_y=min_y,
    )
    ped_routes = _normalize_routes(
        map_structure["ped_routes"],
        spawn_zones=ped_spawn_zones,
        goal_zones=ped_goal_zones,
        min_x=min_x,
        min_y=min_y,
    )
    robot_routes = robot_routes + [_reverse_route(route) for route in robot_routes]

    single_pedestrians = _parse_single_pedestrians(map_structure, min_x=min_x, min_y=min_y)
    infrastructure_zones = _parse_infrastructure_zones(
        map_structure,
        min_x=min_x,
        min_y=min_y,
    )
    map_bounds = _build_map_bounds(width, height)

    return MapDefinition(
        width,
        height,
        obstacles,
        robot_spawn_zones,
        ped_spawn_zones,
        robot_goal_zones,
        map_bounds,
        robot_routes,
        ped_goal_zones,
        ped_crowded_zones,
        ped_routes,
        single_pedestrians,
        infrastructure_zones=infrastructure_zones,
        goal_completion_policy=map_structure.get(
            "goal_completion_policy",
            GOAL_COMPLETION_POLICY_WAYPOINT_RADIUS_V1,
        ),
    )


__all__ = [
    "GOAL_COMPLETION_POLICY_GOAL_ZONE_ENTRY_V1",
    "GOAL_COMPLETION_POLICY_WAYPOINT_RADIUS_V1",
    "ROBOT_GOAL_SAMPLING_FOOTPRINT_CLEARANCE_V1",
    "ROBOT_GOAL_SAMPLING_FOOTPRINT_CLEARANCE_V2",
    "ROBOT_GOAL_SAMPLING_LEGACY_V1",
    "SUPPORTED_GOAL_COMPLETION_POLICIES",
    "SUPPORTED_ROBOT_GOAL_SAMPLING_POLICIES",
    "GlobalRoute",
    "InfrastructureZone",
    "MapDefinition",
    "MapDefinitionPool",
    "Obstacle",
    "PedestrianWaitRule",
    "SinglePedestrianDefinition",
    "SocialGroupDefinition",
    "normalize_goal_completion_policy",
    "normalize_robot_goal_sampling_policy",
    "parse_social_group_definitions",
    "serialize_map",
]
