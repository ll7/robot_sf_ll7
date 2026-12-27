"""Pedestrian behavior controllers for crowd zones, routes, and scripted actors."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from itertools import pairwise
from math import cos, dist, pi, sin, sqrt
from typing import TYPE_CHECKING, Protocol

import numpy as np
from loguru import logger
from shapely.geometry import Point as ShapelyPoint
from shapely.prepared import prep

from robot_sf.common.types import RobotPose, Vec2D, Zone
from robot_sf.nav.map_config import GlobalRoute, SinglePedestrianDefinition
from robot_sf.nav.navigation import RouteNavigator
from robot_sf.nav.spawn_clearance import robot_obstacle_clearance
from robot_sf.ped_npc.ped_grouping import PedestrianGroupings, PedestrianStates
from robot_sf.ped_npc.ped_zone import sample_zone

if TYPE_CHECKING:
    from pysocialforce.scene import PedState
    from shapely.prepared import PreparedGeometry

    from robot_sf.nav.map_config import MapDefinition

#: Fail-open release time (seconds) for a proximity hold when no ``hold_timeout_s`` is configured.
#: The pedestrian releases after this dwell even if no robot ever approaches, so a stalled or
#: absent robot can never deadlock the scenario.
DEFAULT_HOLD_TIMEOUT_S = 6.0

#: Fraction of one step below which a start-delay or wait countdown counts as finished.
#: Repeated subtraction of dt=0.1 leaves rounding residue (1.0 - 10*0.1 > 0), which would add
#: one step to whole-step durations; this tolerance absorbs it. Scaled by the step, it gives a
#: duration d the step count ceil(d/dt - 1e-9): whole multiples of dt up to float error last
#: exactly d/dt steps, and every other duration (e.g. 0.1000000005 s at dt=0.1) keeps ceil(d/dt).
TIMER_STEP_TOLERANCE = 1e-9

#: Motion step (seconds) for which the speed that counts as standing is meant, see
#: ``_brake_to_rest_within``.
STANDING_TEST_STEP_S = 0.1


def count_down_timer_s(remaining_s: float, step_s: float) -> float:
    """Subtract one step from a countdown, snapping rounding residue to exactly zero.

    Returns:
        float: The remaining time, or ``0.0`` once it is within
        ``TIMER_STEP_TOLERANCE * step_s`` of zero.
    """
    remaining_s -= step_s
    return 0.0 if remaining_s <= TIMER_STEP_TOLERANCE * step_s else remaining_s


class PedestrianBehavior(Protocol):
    """Protocol implemented by pedestrian behavior controllers."""

    def step(self) -> None:
        """Advance behavior state for one simulation timestep."""
        raise NotImplementedError()

    def reset(self) -> None:
        """Reset behavior state at an episode boundary."""
        raise NotImplementedError()


@dataclass
class CrowdedZoneBehavior:
    """
    A class that defines the behavior of pedestrians in crowded zones.

    Attributes
    ----------
    groups : PedestrianGroupings
        The groups of pedestrians.
    zone_assignments : Dict[int, int]
        The assignments of pedestrians to zones.
    crowded_zones : List[Zone]
        The crowded zones.
    goal_proximity_threshold : float
        The distance threshold for proximity to a goal. Default is 1.
        Uses the same world-coordinate units as pedestrian positions and zones.

    Methods
    -------
    step():
        Update the goals of groups that are close to their current goal.
    reset():
        Reset the goals of all groups.
    """

    groups: PedestrianGroupings
    zone_assignments: dict[int, int]
    crowded_zones: list[Zone]
    goal_proximity_threshold: float = 1
    obstacle_polygons: list["PreparedGeometry"] | None = None
    rng: "np.random.Generator" = field(default_factory=np.random.default_rng, repr=False)
    goal_sample_max_attempts_per_point: int = 20

    def _sample_goal(self, zone: Zone) -> Vec2D:
        """Sample a zone goal from the private population generator.

        Returns:
            A sampled goal inside ``zone``.
        """
        return sample_zone(
            zone,
            1,
            obstacle_polygons=self.obstacle_polygons,
            max_attempts_per_point=self.goal_sample_max_attempts_per_point,
            rng=self.rng,
        )[0]

    def step(self) -> None:
        """
        Update the goals of groups that are close to their current goal.

        For each group, if the distance from the group's centroid to its goal is less
        than the goal proximity threshold, a new goal is sampled from the group's assigned
        crowded zone and the group is redirected to this new goal.
        """
        for gid in self.groups.group_ids:
            centroid = self.groups.group_centroid(gid)
            goal = self.groups.goal_of_group(gid)
            dist_to_goal = dist(centroid, goal)
            if dist_to_goal < self.goal_proximity_threshold:
                any_pid = next(iter(self.groups.groups[gid]))
                zone = self.crowded_zones[self.zone_assignments[any_pid]]
                new_goal = self._sample_goal(zone)
                self.groups.redirect_group(gid, new_goal)

    def reset(self) -> None:
        """
        Reset the goals of all groups.

        For each group, a new goal is sampled from the group's assigned crowded zone and
        the group is redirected to this new goal.
        """
        for gid in self.groups.group_ids:
            any_pid = next(iter(self.groups.groups[gid]))
            zone = self.crowded_zones[self.zone_assignments[any_pid]]
            new_goal = self._sample_goal(zone)
            self.groups.redirect_group(gid, new_goal)


@dataclass
class FollowRouteBehavior:
    """
    A class that defines the behavior of pedestrian groups following a route.

    Attributes
    ----------
    groups : PedestrianGroupings
        The groups of pedestrians.
    route_assignments : Dict[int, GlobalRoute]
        The assignments of groups to routes.
    initial_sections : List[int]
        The initial sections of the routes.
    obstacle_polygons : List[PreparedGeometry] | None
        Obstacles to avoid when respawning at the route start.
    goal_proximity_threshold : float
        The distance threshold for proximity to a goal. Default is 1.
    navigators : Dict[int, RouteNavigator]
        The navigators for each group. Initialized in the post-init method.
    reset_at_start : bool
        If True, groups will reset to the start of their routes on reset.

    Methods
    -------
    step():
        Update the positions of groups and respawn any groups that have reached their
        destination.
    reset():
        No action is performed in this method.
    respawn_group_at_start(gid: int):
        Respawn a group at the start of its route.
    """

    groups: PedestrianGroupings
    route_assignments: dict[int, GlobalRoute]
    initial_sections: list[int]
    goal_proximity_threshold: float = 1
    obstacle_polygons: list["PreparedGeometry"] | None = None
    navigators: dict[int, RouteNavigator] = field(init=False)
    reset_at_start: bool = False
    global_ped_offset: int = 0
    """Offset from this route-only state view to the simulator pedestrian rows."""
    robot_pose_provider: Callable[[], list[RobotPose]] | None = None
    """Current robot poses; respawns keep clear of these footprints (issue #9725)."""
    rng: np.random.Generator = field(default_factory=np.random.default_rng, repr=False)
    guard_rng: np.random.Generator = field(default_factory=np.random.default_rng, repr=False)
    robot_exclusion_radius: float = 0.0
    """Centre distance (robot radius + ped radius + margin) respawns keep from each robot."""
    respawn_overlap_events: list[dict] = field(default_factory=list)
    """Respawns that could not avoid a robot footprint during the current episode."""
    step_count: int = 0
    """Behavior steps taken in the current episode; respawn events record it."""
    respawn_epochs: dict[int, int] = field(default_factory=dict)
    """Per local pedestrian id: route respawns this episode (identity-change signal, #10262)."""

    contact_respawn_deferrals: int = field(init=False, default=0)
    _contact_spawn_state: PedestrianStates | None = field(init=False, default=None, repr=False)
    _contact_spawn_radius: float = field(init=False, default=0.0, repr=False)
    _contact_spawn_map: "MapDefinition | None" = field(init=False, default=None, repr=False)

    def bind_contact_spawn_clearance(self, states: PedestrianStates, radius: float) -> None:
        """Bind the full population so route respawns clear bodies in every channel."""
        self._contact_spawn_state = states
        self._contact_spawn_radius = radius

    def bind_contact_spawn_walls(self, map_def: "MapDefinition") -> None:
        """Use the physical map to check disc clearance before a route respawn."""
        self._contact_spawn_map = map_def

    def _sample_contact_respawn(
        self,
        gid: int,
        zone: Zone,
        robot_exclusions: list["PreparedGeometry"],
        states: PedestrianStates,
    ) -> list[Vec2D] | None:
        """Sample a route group while keeping already placed bodies clear.

        Returns:
            A complete group placement, or None to defer the group by one step.
        """
        rows = {self.global_ped_offset + pid for pid in self.groups.groups[gid]}
        # Circumscribe the polygon so it excludes the entire physical disc.
        separation = (2 * self._contact_spawn_radius + 1e-8) / cos(pi / 64.0)
        exclusions = [*robot_exclusions]
        exclusions.extend(
            prep(ShapelyPoint(point).buffer(separation, quad_segs=16))
            for row, point in enumerate(states.ped_positions)
            if row not in rows
        )
        candidates = []
        try:
            for _ in rows:
                point = sample_zone(
                    zone,
                    1,
                    obstacle_polygons=self.obstacle_polygons,
                    exclusions=exclusions,
                    rng=self.rng,
                )[0]
                candidates.append(point)
                exclusions.append(prep(ShapelyPoint(point).buffer(separation, quad_segs=16)))
        except RuntimeError:
            self.contact_respawn_deferrals += 1
            return None
        # A polygonal spawn buffer can miss a small disc overlap at a convex corner.
        map_def = self._contact_spawn_map
        if map_def is not None and any(
            robot_obstacle_clearance(map_def, point, self._contact_spawn_radius) < 0.0
            for point in candidates
        ):
            self.contact_respawn_deferrals += 1
            return None
        return candidates

    def __post_init__(self):
        """
        Initialize the navigators for each group.

        For each group, a RouteNavigator is created with the group's assigned route,
        initial section, goal proximity threshold, and current position.
        """
        self.navigators = {}
        for (gid, route), sec_id in zip(
            self.route_assignments.items(),
            self.initial_sections,
            strict=False,
        ):
            group_pos = self.groups.group_centroid(gid)
            self.navigators[gid] = RouteNavigator(
                route.waypoints,
                sec_id + 1,
                self.goal_proximity_threshold,
                group_pos,
                require_final_waypoint=True,
            )

    def set_robot_exclusion(
        self,
        provider: Callable[[], list[RobotPose]] | None,
        exclusion_radius: float,
    ) -> None:
        """Bind the robot pose provider and footprint radius used to guard respawns."""
        self.robot_pose_provider = provider
        self.robot_exclusion_radius = float(exclusion_radius)

    def _robot_exclusions(self) -> list["PreparedGeometry"]:
        """Return prepared disks around the current robot centres (empty when unbound).

        Returns:
            One prepared disk of radius ``robot_exclusion_radius`` per robot.
        """
        if self.robot_pose_provider is None or self.robot_exclusion_radius <= 0.0:
            return []
        # Circumscribe the circle so the polygonal buffer never undercuts the radius.
        radius = self.robot_exclusion_radius / cos(pi / 64.0)
        exclusions = []
        for (x, y), _theta in self.robot_pose_provider():
            exclusions.append(prep(ShapelyPoint(float(x), float(y)).buffer(radius, quad_segs=16)))
        return exclusions

    def step(self) -> None:
        """
        Update the positions of groups and respawn any groups that have reached their
        destination.

        For each group, the group's position is updated in its navigator. If the group
        has reached its destination, it is respawned at the start of its route. If the
        group has reached a waypoint, it is redirected to the current waypoint.
        """
        self.step_count += 1
        for gid, nav in self.navigators.items():
            group_pos = self.groups.group_centroid(gid)
            nav.update_position(group_pos)
            if nav.reached_destination:
                self.respawn_group_at_start(gid)
            elif nav.reached_waypoint:
                self.groups.redirect_group(gid, nav.current_waypoint)

    def reset(self) -> None:
        """
        Reset the behavior state.

        For FollowRouteBehavior, groups maintain their current navigation state
        across episodes. When groups reach their destination, they are respawned
        via respawn_group_at_start() during step() execution.

        This method intentionally performs no action to preserve group continuity
        within ongoing route navigation sessions. The method is retained to satisfy
        the PedestrianBehavior protocol interface.

        However, if reset_at_start is True, all groups will be immediately respawned at
        the start. These reset respawns run before the new robot start is sampled, so
        they are not guarded against the (stale) robot pose; the simulator moves any
        pedestrian that overlaps the new robot start right after it is sampled.
        """
        self.respawn_overlap_events = []
        self.respawn_epochs = {}
        self.contact_respawn_deferrals = 0
        self.step_count = 0
        if self.reset_at_start:
            for gid in self.navigators.keys():
                self.respawn_group_at_start(gid, guard_robot=False)

    def respawn_group_at_start(self, gid: int, *, guard_robot: bool = True) -> None:
        """
        Respawn a group at the start of its route.

        The group is repositioned to the spawn zone of its route (avoiding obstacles
        when provided), and it is redirected to the first waypoint of its route.
        The waypoint ID of its navigator is reset to 0.

        When a robot pose provider is bound and ``guard_robot`` is true, the legacy
        spawn sample is drawn first; if it clears every robot footprint it is used
        unchanged, so the random stream is identical to the unguarded behavior. Only a
        sample that lands inside a footprint is replaced by a guarded resample. If the
        robot covers the whole spawn zone, the first (legacy) sample is kept and the
        event is recorded in ``respawn_overlap_events`` (issue #9725).

        Parameters
        ----------
        gid : int
            The ID of the group to respawn.
        guard_robot : bool
            Whether to keep the respawn clear of the current robot footprints.
        """
        nav = self.navigators[gid]
        num_peds = self.groups.group_size(gid)
        spawn_zone = self.route_assignments[gid].spawn_zone
        if self._contact_spawn_state is not None:
            robot_exclusions = self._robot_exclusions() if guard_robot else []
            spawn_positions = self._sample_contact_respawn(
                gid, spawn_zone, robot_exclusions, self._contact_spawn_state
            )
            if spawn_positions is None:
                return
        else:
            spawn_positions = sample_zone(
                spawn_zone,
                num_peds,
                obstacle_polygons=self.obstacle_polygons,
                rng=self.rng,
            )
            robot_exclusions = self._robot_exclusions() if guard_robot else []
            if robot_exclusions and _any_inside(spawn_positions, robot_exclusions):
                try:
                    spawn_positions = sample_zone(
                        spawn_zone,
                        num_peds,
                        obstacle_polygons=self.obstacle_polygons,
                        exclusions=robot_exclusions,
                        rng=self.guard_rng,
                    )
                except RuntimeError:
                    logger.warning(
                        "Route group {gid} respawn could not avoid the robot footprint; "
                        "keeping the unguarded spawn sample (issue #9725).",
                        gid=gid,
                    )
                    self.respawn_overlap_events.append(
                        {
                            "group_id": int(gid),
                            "ped_rows": sorted(
                                int(pid) + int(self.global_ped_offset)
                                for pid in self.groups.groups[gid]
                            ),
                            "step": int(self.step_count),
                            "positions": [list(map(float, p)) for p in spawn_positions],
                        }
                    )
        self.groups.reposition_group(gid, spawn_positions)
        self.groups.redirect_group(gid, nav.waypoints[0])
        nav.waypoint_id = 0
        # A respawn teleports the group to its route start: it is a new actor for
        # trajectory supervision even though it reuses the same simulator row.
        for pid in self.groups.groups[gid]:
            self.respawn_epochs[int(pid)] = self.respawn_epochs.get(int(pid), 0) + 1


def _any_inside(points: list[Vec2D], zones: list["PreparedGeometry"]) -> bool:
    """Return whether any point intersects any prepared zone."""
    return any(zone.intersects(ShapelyPoint(pt)) for pt in points for zone in zones)


@dataclass
class SinglePedestrianRuntime:
    """Runtime state for a single pedestrian with optional trajectory/wait behavior."""

    ped_id: int
    definition: SinglePedestrianDefinition
    trajectory: list[Vec2D]
    waypoint_index: int = 0
    pending_waits: dict[int, float] = field(default_factory=dict)
    start_delay_remaining_s: float = 0.0
    wait_remaining_s: float = 0.0
    waiting_for_advance: bool = False
    joined_group_id: int | None = None
    left_group: bool = False
    hold_waypoint_index: int | None = None
    proximity_hold_engaged: bool = False
    proximity_hold_released: bool = False
    proximity_hold_elapsed_s: float = 0.0
    hold_released_by: str | None = None
    encounter_step: int = 0
    encounter_onset: int | None = None
    encounter_linger_s: float = 0.0
    encounter_exit_index: int = 0


@dataclass
class SinglePedestrianBehavior:
    """Behavior controller for trajectory-driven single pedestrians."""

    states: PedestrianStates
    groups: PedestrianGroupings
    single_pedestrians: list[SinglePedestrianDefinition]
    single_offset: int
    time_step_s: float = 0.1
    goal_proximity_threshold: float | None = None
    robot_pose_provider: Callable[[], list[RobotPose]] | None = None
    stop_deceleration_m_s2: float | None = None
    """Braking rate of scripted stops. None keeps the 0.0.8 stop within one step."""
    robot_routes: Sequence[Sequence[Vec2D]] = ()
    """Waypoints of the robot's routes, for people whose place beside the robot follows the route."""
    _runtimes: list[SinglePedestrianRuntime] = field(init=False, default_factory=list)
    _id_to_global: dict[str, int] = field(init=False, default_factory=dict)
    _warned_missing_targets: set[int] = field(init=False, default_factory=set)
    _initial_group_ids: dict[int, int] = field(init=False, default_factory=dict)
    _initial_waypoint_indices: dict[int, int] = field(init=False, default_factory=dict)
    _leave_group_ids: dict[int, int] = field(init=False, default_factory=dict)
    _pysf_peds: "PedState | None" = field(init=False, default=None, repr=False)
    _start_delay_max_speeds: dict[int, float] = field(
        init=False,
        default_factory=dict,
        repr=False,
    )

    #: Counter-experiments only: called for each walking person; True keeps the usual script back.
    script_override: (
        Callable[["SinglePedestrianBehavior", "SinglePedestrianRuntime"], bool] | None
    ) = field(init=False, default=None, repr=False)

    def __post_init__(self):
        """Initialize runtime state for each single pedestrian."""
        if self.goal_proximity_threshold is None:
            self.goal_proximity_threshold = 0.2
        for idx, ped in enumerate(self.single_pedestrians):
            global_id = self.single_offset + idx
            self._id_to_global[ped.id] = global_id
            if global_id in self.groups.group_by_ped_id:
                self._initial_group_ids[global_id] = self.groups.group_by_ped_id[global_id]
            waits = {rule.waypoint_index: rule.wait_s for rule in ped.wait_at or []}
            self._runtimes.append(
                SinglePedestrianRuntime(
                    ped_id=global_id,
                    definition=ped,
                    trajectory=ped.trajectory or [],
                    pending_waits=waits,
                    start_delay_remaining_s=float(ped.start_delay_s),
                    hold_waypoint_index=self._resolve_hold_waypoint_index(ped),
                )
            )

    def set_robot_pose_provider(
        self,
        provider: Callable[[], list[RobotPose]] | None,
        robot_routes: Sequence[Sequence[Vec2D]] = (),
    ) -> None:
        """Set or update the robot pose provider callback and the routes the robots drive."""
        self.robot_pose_provider = provider
        self.robot_routes = robot_routes

    def initialize_trajectory_targets(self) -> None:
        """For foundation-speed walkers, skip start waypoints without a wait or hold."""
        for runtime in self._runtimes:
            if runtime.start_delay_remaining_s > 0.0 or runtime.definition.role == "wait":
                continue
            for target in runtime.trajectory[runtime.waypoint_index : -1]:
                index = runtime.waypoint_index
                if (
                    dist(runtime.definition.start, target) > 1e-12
                    or index in runtime.pending_waits
                    or index == runtime.hold_waypoint_index
                ):
                    break
                self._advance_waypoint(runtime)
            self._initial_waypoint_indices[runtime.ped_id] = runtime.waypoint_index

    def bind_pysf_peds(self, peds: "PedState") -> None:
        """Bind PySocialForce state for per-pedestrian start-delay speed caps.

        Delayed pedestrians retain a nonzero initial velocity so PySocialForce can derive their
        configured speed capability.  Their capability is suspended during the delay to keep
        other force terms from moving them, then restored by :meth:`_release_start_delay`.
        """
        max_speeds = getattr(peds, "max_speeds", None)
        if max_speeds is None:
            raise ValueError("PySocialForce pedestrian state must expose max_speeds")
        self._pysf_peds = peds
        for runtime in self._runtimes:
            if runtime.start_delay_remaining_s <= 0:
                continue
            if runtime.ped_id not in self._start_delay_max_speeds:
                self._start_delay_max_speeds[runtime.ped_id] = float(max_speeds[runtime.ped_id])
            max_speeds[runtime.ped_id] = 0.0
            peds.contact_held_indices.add(runtime.ped_id)

    def step(self) -> None:
        """Advance single-pedestrian behaviors for one timestep."""
        for runtime in self._runtimes:
            if self._pysf_peds is not None:
                self._pysf_peds.contact_held_indices.discard(runtime.ped_id)
            if self._tick_start_delay(runtime):
                continue
            role = runtime.definition.role
            if role == "wait":
                self._hold_position(runtime)
                continue
            if role in {"follow", "lead", "accompany"}:
                if self._apply_robot_relative_role(runtime, role):
                    continue
            if role == "join":
                if self._apply_join_role(runtime):
                    continue
            if role == "leave":
                self._apply_leave_role(runtime)
            self._advance_trajectory(runtime)

    def reset(self) -> None:
        """Reset per-pedestrian runtime state for a new episode."""
        for ped_id, group_id in self._initial_group_ids.items():
            self.groups.add_to_group(ped_id, group_id)
        if self._pysf_peds is not None:
            self._pysf_peds.groups = self.groups.groups_as_lists
        for runtime in self._runtimes:
            if self._pysf_peds is not None:
                self._pysf_peds.contact_held_indices.discard(runtime.ped_id)
            runtime.waypoint_index = self._initial_waypoint_indices.get(runtime.ped_id, 0)
            runtime.pending_waits = {
                rule.waypoint_index: rule.wait_s for rule in runtime.definition.wait_at or []
            }
            runtime.start_delay_remaining_s = float(runtime.definition.start_delay_s)
            runtime.wait_remaining_s = 0.0
            runtime.waiting_for_advance = False
            runtime.joined_group_id = None
            runtime.left_group = False
            runtime.proximity_hold_engaged = False
            runtime.proximity_hold_released = False
            runtime.proximity_hold_elapsed_s = 0.0
            runtime.hold_released_by = None
            if runtime.start_delay_remaining_s > 0:
                self._hold_position(runtime)
            self._set_start_delay_speed_cap(runtime, 0.0)

    def _advance_trajectory(self, runtime: SinglePedestrianRuntime) -> None:
        """Advance trajectory waypoints and honor wait rules."""
        if not runtime.trajectory:
            return

        if self._tick_wait(runtime):
            return

        if self.script_override is not None and self.script_override(self, runtime):
            return

        encounter = runtime.definition.metadata.get("approach_event")
        if encounter is not None:
            if self._tick_approach_event(runtime, encounter):
                return
        elif self._tick_proximity_hold(runtime):
            return

        if not self._has_arrived(runtime, runtime.trajectory, runtime.waypoint_index):
            return

        if runtime.waypoint_index in runtime.pending_waits:
            wait_s = runtime.pending_waits.pop(runtime.waypoint_index)
            if wait_s > 0 or self.stop_deceleration_m_s2 is None:
                runtime.wait_remaining_s = wait_s
                runtime.waiting_for_advance = True
                self._hold_position(runtime)
                return

        self._advance_waypoint(runtime)

    def _has_arrived(
        self, runtime: SinglePedestrianRuntime, points: Sequence[Vec2D], index: int
    ) -> bool:
        """Return whether the pedestrian is done with one point of its walk.

        A waypoint under a resting robot cannot be reached. It counts as passed once the
        pedestrian has come as close as the model lets it. The last target is never skipped.
        Waits, pauses after a crossing and the way out after turning back follow the same rule.

        Returns:
            bool: True within the arrival radius, or beside a robot that occupies the waypoint.
        """
        return self._distance_to_point(runtime, points, index) <= self.goal_proximity_threshold

    def _distance_to_point(
        self, runtime: SinglePedestrianRuntime, points: Sequence[Vec2D], index: int
    ) -> float:
        """Return the distance to one point of the walk or to the stop that replaces it.

        Returns:
            float: Metres to the point. Beside a robot that occupies it, metres to the gap that
            the pedestrian keeps, if that is less.
        """
        waypoint = points[index]
        remaining = dist(self.states.pos_of(runtime.ped_id), waypoint)
        passing = getattr(self._pysf_peds, "resting_robot_passing", None)
        following = points[index + 1 :]
        if passing is None or not following or remaining <= self.goal_proximity_threshold:
            return remaining
        beside_robot = passing.distance_to_occupied_waypoint(
            runtime.ped_id, waypoint, following[0], self.goal_proximity_threshold
        )
        return min(remaining, beside_robot)

    def _tick_approach_event(self, runtime: SinglePedestrianRuntime, event: dict) -> bool:
        """Run one opt-in approach-triggered release, stop, or reversal.

        Returns:
            True while the event supplies the actor's current target.
        """
        # Reset clears the engagement and release latches for both gate types.
        if not runtime.proximity_hold_engaged:
            runtime.encounter_step = 0
            runtime.encounter_onset = None
            runtime.encounter_linger_s = 0.0
            runtime.encounter_exit_index = 0
        step = runtime.encounter_step
        runtime.encounter_step += 1
        if event["action"] == "release":
            return self._tick_approach_release(runtime, event, step) or self._linger(runtime, event)

        runtime.proximity_hold_engaged = True
        if not runtime.proximity_hold_released:
            robot_pose = self._resolve_robot_pose(runtime)
            if robot_pose is None or not self._within_moving_event_gate(runtime, robot_pose, event):
                return False
            runtime.encounter_onset = step
            runtime.proximity_hold_released = True
            runtime.hold_released_by = "robot_proximity"
            if event["action"] == "turn_back":
                self.states.redirect(runtime.ped_id, runtime.definition.start)
                return True
        if event["action"] == "turn_back":
            self._walk_out_after_return(runtime, event)
            return True

        return self._tick_approach_stop(runtime, event["stop_deceleration_m_s2"], step)

    def _linger(self, runtime: SinglePedestrianRuntime, event: dict) -> bool:
        """Stay at the end of a crossing for the authored time before walking on.

        The pedestrian keeps aiming at the waypoint and settles there as at a final target, so
        the crossing itself does not depend on the rest of the script. A scene whose crossing
        needs a running pace names a walking speed for the way onward.

        Returns:
            True while the pedestrian stays.
        """
        linger = event.get("linger")
        if linger is None or runtime.waypoint_index < linger["waypoint_index"]:
            return False
        if runtime.waypoint_index > linger["waypoint_index"]:
            onward_speed = linger.get("onward_speed_m_s")
            if onward_speed is not None and self._pysf_peds is not None:
                limits = self._pysf_peds.max_speeds
                limits[runtime.ped_id] = min(limits[runtime.ped_id], onward_speed)
            return False
        if runtime.encounter_linger_s == 0.0 and not self._has_arrived(
            runtime, runtime.trajectory, runtime.waypoint_index
        ):
            return False
        runtime.encounter_linger_s += self.time_step_s
        if runtime.encounter_linger_s < linger["seconds"] + 0.5 * self.time_step_s:
            return True
        self._advance_waypoint(runtime)
        return False

    def _walk_out_after_return(self, runtime: SinglePedestrianRuntime, event: dict) -> None:
        """Send a pedestrian who has walked back to the start onward along the authored exit."""
        points = [runtime.definition.start, *(event.get("exit") or [])]
        index = runtime.encounter_exit_index
        if index + 1 >= len(points):
            return
        if self._has_arrived(runtime, points, index):
            runtime.encounter_exit_index = index + 1
            self.states.redirect(runtime.ped_id, tuple(points[index + 1]))

    def _tick_approach_stop(
        self, runtime: SinglePedestrianRuntime, stop_deceleration: float, step: int
    ) -> bool:
        """Apply finite braking until the end of the scripted dwell.

        Returns:
            True while the stop takes precedence over trajectory tracking.
        """
        onset = runtime.encounter_onset
        walking_speed = runtime.definition.speed_m_s
        if onset is None or walking_speed is None:
            raise RuntimeError("The pedestrian stop requires an onset and a walking speed")
        elapsed = (step - onset) * self.time_step_s
        if elapsed >= 2.0 + walking_speed / stop_deceleration:
            self.states.redirect(runtime.ped_id, runtime.trajectory[runtime.waypoint_index])
            return False
        velocity = self.states.ped_velocities[runtime.ped_id]
        speed = float(np.linalg.norm(velocity))
        next_speed = max(0.0, speed - stop_deceleration * self.time_step_s)
        if next_speed == 0.0:
            self._hold_position(runtime)
        else:
            # Keep the direction through deceleration. The backend's desired force
            # continues to act, but the per-step cap limits its integrated speed.
            pedestrians = self._pysf_peds
            if pedestrians is None or pedestrians.max_speeds is None:
                raise RuntimeError("The pedestrian stop requires a bound speed cap")
            pedestrians.max_speeds[runtime.ped_id] = next_speed
        return True

    def _tick_approach_release(
        self, runtime: SinglePedestrianRuntime, event: dict, step: int
    ) -> bool:
        """Hold for the existing proximity trigger, after the first walker clears.

        Returns:
            True while the actor is still held.
        """
        if runtime.proximity_hold_released:
            return False
        preceding_actor = event.get("preceding_actor")
        if preceding_actor is not None:
            _, preceding_y = self.states.pos_of(self._id_to_global[preceding_actor])
            threshold = event["clear_y"]
            waiting = (
                preceding_y < threshold if event.get("clear_above") else preceding_y > threshold
            )
            if waiting:
                runtime.proximity_hold_engaged = True
                self._hold_position(runtime)
                return True
        holding = self._tick_proximity_hold(runtime)
        if runtime.proximity_hold_released:
            runtime.encounter_onset = step
        return holding

    def _within_moving_event_gate(
        self, runtime: SinglePedestrianRuntime, pose: RobotPose, event: dict
    ) -> bool:
        """Check the planned-speed headway to a leader's projected position.

        Returns:
            True when the projected encounter is inside the headway.
        """
        (robot_x, robot_y), _ = pose
        ped_x, ped_y = self.states.pos_of(runtime.ped_id)
        walker_speed = max(0.0, float(self.states.ped_velocities[runtime.ped_id][0]))
        headway = event["headway_s"]
        if event["action"] == "stop":
            # Distance the leader covers during finite braking, including short headways.
            stop_time = min(headway, walker_speed / event["stop_deceleration_m_s2"])
            travel = walker_speed * stop_time - event["stop_deceleration_m_s2"] * stop_time**2 / 2
        else:
            # A desired-velocity reversal with the walking model's nominal relaxation.
            tau = 0.5
            travel = walker_speed * (2 * tau * (1 - np.exp(-headway / tau)) - headway)
        gate = event["contact_distance_m"] + event["planned_speed_m_s"] * headway - travel
        return 0.0 < ped_x - robot_x <= gate and abs(ped_y - robot_y) <= event["contact_distance_m"]

    def approach_event_observation(self) -> dict | None:
        """Read the recorded trigger for the configured actor.

        Returns:
            Actor slot and event receipt, or None without a configured actor.
        """
        for runtime in self._runtimes:
            if "approach_event" in runtime.definition.metadata:
                return {
                    "slot": runtime.ped_id,
                    "step": runtime.encounter_onset,
                    "reason": runtime.hold_released_by,
                }
        return None

    def _tick_start_delay(self, runtime: SinglePedestrianRuntime) -> bool:
        """Hold a pedestrian at its start until the configured release time.

        Returns:
            bool: True while the pedestrian should keep waiting at the start.
        """
        if runtime.start_delay_remaining_s <= 0:
            return False
        runtime.start_delay_remaining_s = count_down_timer_s(
            runtime.start_delay_remaining_s, self.time_step_s
        )
        # PySocialForce refreshes max_speeds from the initial state after each update.  Reapply
        # the hold cap before force computation so obstacle forces cannot move a delayed ped.
        self._set_start_delay_speed_cap(runtime, 0.0)
        self._hold_position(runtime)
        if runtime.start_delay_remaining_s <= 0:
            self._release_start_delay(runtime)
            return False
        return True

    def _release_start_delay(self, runtime: SinglePedestrianRuntime) -> None:
        """Restore the pedestrian's configured goal after a start-delay dwell."""
        if self._pysf_peds is not None:
            self._pysf_peds.contact_held_indices.discard(runtime.ped_id)
        self._set_start_delay_speed_cap(
            runtime,
            self._start_delay_max_speeds.get(runtime.ped_id, 0.0),
        )
        if runtime.trajectory:
            self.states.redirect(runtime.ped_id, runtime.trajectory[runtime.waypoint_index])
        elif runtime.definition.goal is not None:
            self.states.redirect(runtime.ped_id, runtime.definition.goal)

    def _set_start_delay_speed_cap(self, runtime: SinglePedestrianRuntime, speed: float) -> None:
        """Set a delayed pedestrian's backend speed cap when PySocialForce is bound."""
        if self._pysf_peds is None or runtime.definition.start_delay_s <= 0:
            return
        max_speeds = getattr(self._pysf_peds, "max_speeds", None)
        if max_speeds is not None:
            max_speeds[runtime.ped_id] = speed

    def _advance_waypoint(self, runtime: SinglePedestrianRuntime) -> None:
        """Advance to the next waypoint if available."""
        next_idx = runtime.waypoint_index + 1
        if next_idx >= len(runtime.trajectory):
            return
        runtime.waypoint_index = next_idx
        self.states.redirect(runtime.ped_id, runtime.trajectory[next_idx])

    def _tick_wait(self, runtime: SinglePedestrianRuntime) -> bool:
        """Update wait timers and hold position while waiting.

        Returns:
            bool: ``True`` if the pedestrian should continue waiting.
        """
        if runtime.wait_remaining_s <= 0:
            return self._brake_for_wait(runtime)
        runtime.wait_remaining_s = count_down_timer_s(runtime.wait_remaining_s, self.time_step_s)
        self._hold_position(runtime)
        if runtime.wait_remaining_s <= 0 and runtime.waiting_for_advance:
            runtime.waiting_for_advance = False
            self._advance_waypoint(runtime)
            if self._pysf_peds is not None:
                self._pysf_peds.contact_held_indices.discard(runtime.ped_id)
        return runtime.wait_remaining_s > 0

    def _brake_for_wait(self, runtime: SinglePedestrianRuntime) -> bool:
        """Brake toward a waypoint with a wait and start the wait once the pedestrian stands.

        Returns:
            bool: ``True`` within the arrival radius, where this braking replaces the stop
            within one step.
        """
        if (
            self.stop_deceleration_m_s2 is None
            or runtime.waypoint_index not in runtime.pending_waits
        ):
            return False
        waypoint = runtime.trajectory[runtime.waypoint_index]
        # A pedestrian who waits at the start has not walked yet and stands from the first step.
        if dist(runtime.definition.start, waypoint) <= self.goal_proximity_threshold:
            return False
        remaining = dist(self.states.pos_of(runtime.ped_id), waypoint)
        if runtime.pending_waits[runtime.waypoint_index] > 0:
            # Beside a robot on the waypoint the wait takes place too. A wait of 0 s only slows a turn.
            remaining = self._distance_to_point(runtime, runtime.trajectory, runtime.waypoint_index)
        if not self._brake_to_rest_within(runtime, remaining):
            return remaining <= self.goal_proximity_threshold
        runtime.wait_remaining_s = runtime.pending_waits.pop(runtime.waypoint_index)
        runtime.waiting_for_advance = True
        self._hold_position(runtime)
        return True

    def _brake_to_rest_within(self, runtime: SinglePedestrianRuntime, distance: float) -> bool:
        """Cap the next speed so that a constant deceleration ends the walk after ``distance``.

        The cap is the largest speed from which steps of ``a * dt`` still end within the
        distance. It never asks for more than one such step, so a pedestrian who is pushed
        forward overshoots instead of stopping dead.

        Returns:
            bool: ``True`` once the pedestrian has arrived and one more step ends the motion.
        """
        step = self.stop_deceleration_m_s2 * self.time_step_s
        # Positive root of v * dt / 2 + v**2 / (2 * a) = distance.
        reachable = step * (sqrt(0.25 + 2 * distance / (step * self.time_step_s)) - 0.5)
        speed = float(np.linalg.norm(self.states.ped_velocities[runtime.ped_id]))
        # The speed that counts as standing stays what it is at the reference step of 0.1 s, also
        # when the motion step is finer. A test that shrinks with the step starts the pause later.
        standing = self.stop_deceleration_m_s2 * max(self.time_step_s, STANDING_TEST_STEP_S)
        if distance <= self.goal_proximity_threshold and speed <= standing * (
            1 + TIMER_STEP_TOLERANCE
        ):
            return True
        pedestrians = self._pysf_peds
        if pedestrians is None:
            raise RuntimeError("Scripted braking requires a bound speed cap")
        limits = pedestrians.max_speeds
        limits[runtime.ped_id] = min(limits[runtime.ped_id], max(reachable, speed - step))
        return False

    @staticmethod
    def _resolve_hold_waypoint_index(ped: SinglePedestrianDefinition) -> int | None:
        """Resolve the trajectory index where a proximity hold should engage.

        The pedestrian holds at the waypoint immediately preceding ``hold_ref_point`` (the curb
        before the conflict point), so a release triggers a genuine short crossing into the
        reference point.

        Returns:
            int | None: Trajectory index to hold at, or ``None`` when no proximity hold applies
            or the reference point is not on the trajectory (hold disabled, fail-open).
        """
        if (
            ped.hold_until_robot_within_m is None
            or not ped.trajectory
            or ped.hold_ref_point is None
        ):
            return None
        for k, waypoint in enumerate(ped.trajectory):
            if dist(waypoint, ped.hold_ref_point) <= 1e-6:
                return max(0, k - 1)
        logger.warning(
            "Single pedestrian '{}' hold_ref_point {} is not on its trajectory; "
            "proximity hold disabled (fail-open).",
            ped.id,
            ped.hold_ref_point,
        )
        return None

    def _tick_proximity_hold(self, runtime: SinglePedestrianRuntime) -> bool:
        """Hold the pedestrian at the curb until a robot approaches or the timeout elapses.

        The hold latches once the pedestrian first arrives at its designated hold waypoint and
        then keeps holding every step (independent of small physics drift away from the exact
        waypoint) until it releases. It releases when any robot is within
        ``hold_until_robot_within_m`` of ``hold_ref_point`` or, fail-open, once ``hold_timeout_s``
        (default :data:`DEFAULT_HOLD_TIMEOUT_S`) has elapsed.

        Returns:
            bool: ``True`` while the pedestrian should keep holding at the curb.
        """
        if runtime.hold_waypoint_index is None or runtime.proximity_hold_released:
            return False
        if runtime.waypoint_index != runtime.hold_waypoint_index:
            return False

        if not runtime.proximity_hold_engaged:
            if not self._has_arrived(runtime, runtime.trajectory, runtime.waypoint_index):
                return False  # still walking to the curb; let normal trajectory logic run.
            runtime.proximity_hold_engaged = True

        timeout = runtime.definition.hold_timeout_s
        if timeout is None:
            timeout = DEFAULT_HOLD_TIMEOUT_S
        if runtime.proximity_hold_elapsed_s >= timeout:
            self._release_proximity_hold(runtime, "timeout")
            return False
        if self._robot_within_hold_radius(runtime):
            self._release_proximity_hold(runtime, "robot_proximity")
            return False

        runtime.proximity_hold_elapsed_s += self.time_step_s
        self._hold_position(runtime)
        return True

    def _release_proximity_hold(self, runtime: SinglePedestrianRuntime, reason: str) -> None:
        """Release the proximity hold and step the pedestrian off the curb into the crossing.

        Advancing the waypoint here (rather than waiting for the normal arrival check) makes the
        release the explicit "cross now" signal, so the pedestrian steps off even after physics
        drift has nudged it a little away from the exact curb waypoint during a long hold.
        """
        runtime.proximity_hold_released = True
        runtime.hold_released_by = reason
        self._advance_waypoint(runtime)
        logger.info(
            "Single pedestrian '{}' proximity hold released by {}.",
            runtime.definition.id,
            reason,
        )

    def _robot_within_hold_radius(self, runtime: SinglePedestrianRuntime) -> bool:
        """Return whether any robot is within the hold radius of the reference point.

        Returns:
            bool: ``True`` when a robot pose is within ``hold_until_robot_within_m`` of
            ``hold_ref_point``. Missing pose provider or empty poses read as "not yet"
            (the timeout still guarantees release).
        """
        ref_point = runtime.definition.hold_ref_point
        radius = runtime.definition.hold_until_robot_within_m
        if ref_point is None or radius is None:
            return False
        if self.robot_pose_provider is None:
            return False
        poses = self.robot_pose_provider()
        if not poses:
            return False
        return any(
            dist((position[0], position[1]), ref_point) <= radius for (position, _heading) in poses
        )

    def hold_release_reasons(self) -> dict[str, str | None]:
        """Report how each proximity-holding pedestrian was released, for episode metadata.

        Returns:
            dict[str, str | None]: Maps pedestrian id to ``robot_proximity``/``timeout`` once
            released, or ``None`` while still holding. Only includes pedestrians with a
            configured proximity hold.
        """
        return {
            runtime.definition.id: runtime.hold_released_by
            for runtime in self._runtimes
            if runtime.hold_waypoint_index is not None
        }

    def _hold_position(self, runtime: SinglePedestrianRuntime) -> None:
        """Hold the pedestrian in place by zeroing velocity and goal."""
        if self._pysf_peds is not None:
            self._pysf_peds.contact_held_indices.add(runtime.ped_id)
        pos = self.states.pos_of(runtime.ped_id)
        self.states.redirect(runtime.ped_id, pos)
        self.states.set_velocity(runtime.ped_id, (0.0, 0.0))

    def _apply_robot_relative_role(
        self,
        runtime: SinglePedestrianRuntime,
        role: str,
    ) -> bool:
        """Apply follow/lead/accompany roles that track a robot pose.

        Returns:
            bool: ``True`` when the role handled goal updates.
        """
        if role == "lead" and (runtime.definition.goal or runtime.definition.trajectory):
            return False
        robot_pose = self._resolve_robot_pose(runtime)
        if robot_pose is None:
            return False
        offset = runtime.definition.role_offset or self._default_role_offset(role)
        if runtime.definition.metadata.get("offset_along_route"):
            robot_pose = (robot_pose[0], self._route_direction(robot_pose))
        target = self._pose_with_offset(robot_pose, offset)
        self.states.redirect(runtime.ped_id, target)
        return True

    def _apply_join_role(self, runtime: SinglePedestrianRuntime) -> bool:
        """Direct a pedestrian to join a target group.

        Returns:
            bool: ``True`` when the join role controls the pedestrian goal.
        """
        target_group = runtime.joined_group_id
        if target_group is None:
            target_group = self._resolve_target_group_id(runtime)
        if target_group is None or not self.groups.groups.get(target_group):
            return False
        if self.stop_deceleration_m_s2 is not None:
            return self._join_standing_group(runtime, target_group)
        target_pos = self.groups.group_centroid(target_group)
        self.states.redirect(runtime.ped_id, target_pos)
        pos = self.states.pos_of(runtime.ped_id)
        join_radius = runtime.definition.join_radius_m
        if join_radius is None:
            join_radius = self.goal_proximity_threshold
        if dist(pos, target_pos) <= join_radius:
            self.groups.add_to_group(runtime.ped_id, target_group)
            runtime.joined_group_id = target_group
        return True

    def _join_standing_group(self, runtime: SinglePedestrianRuntime, group_id: int) -> bool:
        """Walk up to a group, brake at the joining radius and stand there like the others.

        The centre of a standing group stays empty, so nobody walks into it. A joined
        pedestrian walks again only when the others have moved away.

        Returns:
            bool: ``True`` while the join role controls the pedestrian.
        """
        others = [pid for pid in self.groups.groups[group_id] if pid != runtime.ped_id]
        if not others:
            return False
        centre = tuple(np.mean([self.states.pos_of(pid) for pid in others], axis=0).tolist())
        radius = runtime.definition.join_radius_m or self.goal_proximity_threshold
        remaining = max(0.0, dist(self.states.pos_of(runtime.ped_id), centre) - radius)
        self.states.redirect(runtime.ped_id, centre)
        if self._brake_to_rest_within(runtime, remaining):
            if runtime.joined_group_id is None:
                self.groups.add_to_group(runtime.ped_id, group_id)
                runtime.joined_group_id = group_id
            self._hold_position(runtime)
        return True

    def _apply_leave_role(self, runtime: SinglePedestrianRuntime) -> None:
        """Remove a pedestrian from its current group once per episode."""
        if runtime.left_group:
            return
        if runtime.ped_id in self.groups.group_by_ped_id:
            # Reuse the split group across resets instead of accumulating empty groups.
            group_id = self._leave_group_ids.get(runtime.ped_id)
            if group_id is None:
                group_id = self.groups.new_group({runtime.ped_id})
                self._leave_group_ids[runtime.ped_id] = group_id
            else:
                self.groups.add_to_group(runtime.ped_id, group_id)
        runtime.left_group = True

    def _resolve_target_group_id(self, runtime: SinglePedestrianRuntime) -> int | None:
        """Resolve the target group for join roles.

        Returns:
            int | None: Target group id when available.
        """
        target_id = runtime.definition.role_target_id
        if target_id:
            if target_id.startswith("group:"):
                try:
                    group_id = int(target_id.split(":", 1)[1])
                except ValueError:
                    self._warn_missing_target(runtime, target_id)
                    return None
                if group_id not in self.groups.groups:
                    self._warn_missing_target(runtime, target_id)
                    return None
                return group_id
            target_global = self._id_to_global.get(target_id)
            if target_global is None:
                self._warn_missing_target(runtime, target_id)
                return None
            return self.groups.ensure_group_for_ped(target_global)

        group_ids = list(self.groups.group_ids)
        if not group_ids:
            return None
        own_group = self.groups.group_by_ped_id.get(runtime.ped_id)
        candidates = [gid for gid in group_ids if gid != own_group]
        if not candidates:
            return None
        pos = self.states.pos_of(runtime.ped_id)
        return min(candidates, key=lambda gid: dist(pos, self.groups.group_centroid(gid)))

    def _resolve_robot_pose(self, runtime: SinglePedestrianRuntime) -> RobotPose | None:
        """Resolve the robot pose for robot-relative roles.

        Returns:
            RobotPose | None: Robot pose for role targeting, if available.
        """
        if self.robot_pose_provider is None:
            self._warn_missing_target(runtime, "robot")
            return None
        poses = self.robot_pose_provider()
        if not poses:
            self._warn_missing_target(runtime, "robot")
            return None
        target_id = runtime.definition.role_target_id
        if target_id and not (target_id == "robot" or target_id.startswith("robot:")):
            self._warn_missing_target(runtime, target_id)
            return None
        if target_id and target_id.startswith("robot:"):
            try:
                idx = int(target_id.split(":", 1)[1])
            except ValueError:
                self._warn_missing_target(runtime, target_id)
                return None
            if idx < 0 or idx >= len(poses):
                self._warn_missing_target(runtime, target_id)
                return None
            return poses[idx]
        return poses[0]

    def _route_direction(self, pose: RobotPose) -> float:
        """Return where the robot is going: the direction of the nearest leg of its routes.

        Returns:
            float: Angle of the leg in radians, or the robot's heading without a route.
        """
        nearest, direction = float("inf"), pose[1]
        for start, end in (leg for route in self.robot_routes for leg in pairwise(route)):
            leg = np.subtract(end, start)
            length2 = float(leg @ leg)
            if length2 == 0.0:
                continue
            along = min(1.0, max(0.0, float(np.subtract(pose[0], start) @ leg) / length2))
            distance = dist(pose[0], np.add(start, along * leg))
            if distance < nearest:
                nearest, direction = distance, float(np.arctan2(leg[1], leg[0]))
        return direction

    def _pose_with_offset(self, pose: RobotPose, offset: Vec2D) -> Vec2D:
        """Convert a robot-relative offset into a world-space target point.

        Returns:
            Vec2D: Target point in world coordinates.
        """
        (x, y), heading = pose
        forward, lateral = offset
        dx = forward * cos(heading) - lateral * sin(heading)
        dy = forward * sin(heading) + lateral * cos(heading)
        return (x + dx, y + dy)

    @staticmethod
    def _default_role_offset(role: str) -> Vec2D:
        """Default offsets for robot-relative roles.

        Returns:
            Vec2D: Default (forward, lateral) offset for the role.
        """
        defaults = {
            "follow": (-1.0, 0.0),
            "lead": (1.5, 0.0),
            "accompany": (0.0, 1.0),
        }
        return defaults.get(role, (0.0, 0.0))

    def _warn_missing_target(self, runtime: SinglePedestrianRuntime, target: str) -> None:
        """Warn once per pedestrian when a role target cannot be resolved."""
        if runtime.ped_id in self._warned_missing_targets:
            return
        self._warned_missing_targets.add(runtime.ped_id)
        logger.warning(
            "Single pedestrian '{}' role target '{}' could not be resolved; using fallback behavior.",
            runtime.definition.id,
            target,
        )
