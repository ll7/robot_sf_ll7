"""Pedestrian population generation and simulation setup.

This module provides utilities for spawning and managing pedestrian agents in simulation
environments. It supports multiple spawning strategies including:
  - Route-following pedestrians (along predefined paths)
  - Crowded zone pedestrians (in open areas)
  - Single pedestrians (individually controlled with explicit start/goal/trajectory)

Key Components:
    - PedSpawnConfig: Configuration for pedestrian density, group sizes, and movement.
    - sample_route(): Sample positions along a route respecting sidewalk constraints.
    - populate_ped_routes(): Create pedestrian groups following predefined routes.
    - populate_crowded_zones(): Create pedestrian groups in open areas.
    - populate_single_pedestrians(): Create individually controlled pedestrians.
    - populate_simulation(): Orchestrate all spawning strategies and return initialized state.

Obstacle Handling:
    All spawning functions support optional obstacle avoidance using Shapely geometry.
    Prepared geometries are cached for efficiency in containment checks.

Example:
    >>> config = PedSpawnConfig(peds_per_area_m2=0.05, max_group_members=3)
    >>> pysf_state, groups, behaviors = populate_simulation(
    ...     tau=0.5,
    ...     spawn_config=config,
    ...     ped_routes=routes,
    ...     ped_crowded_zones=zones,
    ...     obstacle_polygons=obstacles,
    ...     single_pedestrians=special_peds,
    ... )
"""

from dataclasses import dataclass, field, replace
from math import atan2, ceil, cos, dist, isfinite, sin

import numpy as np
from shapely.geometry import LineString
from shapely.geometry import Point as _ShapelyPoint
from shapely.geometry import Polygon as _ShapelyPolygon
from shapely.prepared import PreparedGeometry, prep

from robot_sf.common.types import (
    PedGrouping,
    PedState,
    TriangleZone,
    Vec2D,
    Zone,
    ZoneAssignments,
)
from robot_sf.nav.map_config import GlobalRoute
from robot_sf.ped_npc.ped_archetypes import assign_archetype_speed_factors, validate_composition
from robot_sf.ped_npc.ped_behavior import (
    CrowdedZoneBehavior,
    FollowRouteBehavior,
    PedestrianBehavior,
    SinglePedestrianBehavior,
)
from robot_sf.ped_npc.ped_grouping import PedestrianGroupings, PedestrianStates
from robot_sf.ped_npc.ped_zone import prepare_obstacle_polygons, sample_zone
from robot_sf.ped_npc.spawn_capture import AssignedRoute, SpawnSamplerCapture


def _route_point_at_offset(route: GlobalRoute, offset: float) -> tuple[Vec2D, int]:
    """Return a point and section index along a route for a given offset."""
    if not route.sections:
        raise ValueError("Route must contain at least two waypoints to sample along its length.")
    remaining = float(np.clip(offset, 0.0, route.total_length))
    for idx, (start, end) in enumerate(route.sections):
        segment_length = dist(start, end)
        if remaining <= segment_length or idx == len(route.sections) - 1:
            if segment_length > 0:
                ratio = remaining / segment_length
                point = (
                    start[0] + ratio * (end[0] - start[0]),
                    start[1] + ratio * (end[1] - start[1]),
                )
            else:
                point = start
            return point, idx
        remaining -= segment_length
    return route.sections[-1][1], len(route.sections) - 1


def _sample_points_near_anchor(
    anchor: Vec2D,
    num_samples: int,
    sidewalk_width: float,
    rng_local,
    prepared_obstacles: list[PreparedGeometry],
    *,
    clear_goal: Vec2D | None = None,
    capture: SpawnSamplerCapture | None = None,
) -> list[Vec2D]:
    """Sample clear points near the anchor, with a clear leg to the goal when given.

    Returns:
        list[Vec2D]: Sampled points near the anchor.
    """
    samples: list[Vec2D] = []
    attempts = 0
    max_attempts = num_samples * 50

    def clip_spread(v) -> np.ndarray | np.floating:
        """Clamp lateral sample spread to the sidewalk half-width.

        Returns:
            Clamped scalar or NumPy array with the same shape as the input.
        """
        return np.clip(v, -sidewalk_width / 2, sidewalk_width / 2)

    while len(samples) < num_samples and attempts < max_attempts:
        progress = attempts / max_attempts if max_attempts else 0.0
        scale = max(0.2, 1.0 - progress)
        std_dev = (sidewalk_width / 4) * scale
        x_offset = float(clip_spread(rng_local.normal(0.0, std_dev, (1,))[0]))
        y_offset = float(clip_spread(rng_local.normal(0.0, std_dev, (1,))[0]))
        pt = (anchor[0] + x_offset, anchor[1] + y_offset)
        attempts += 1
        if prepared_obstacles and (
            _point_in_any_obstacle(pt, prepared_obstacles)
            or (clear_goal is not None and _leg_hits_obstacle(pt, clear_goal, prepared_obstacles))
        ):
            if capture is not None:
                capture.obstacle_rejections += 1
            continue
        samples.append(pt)
        if capture is not None:
            capture.accepted_samples += 1

    return samples


def _leg_hits_obstacle(start: Vec2D, goal: Vec2D, obstacles: list[PreparedGeometry]) -> bool:
    """Return whether the direct leg touches any blocked region."""
    leg = _ShapelyPoint(start) if start == goal else LineString((start, goal))
    return any(obstacle.intersects(leg) for obstacle in obstacles)


@dataclass
class PedSpawnConfig:
    """Configuration for pedestrian spawning in a simulation environment.

    Attributes:
        peds_per_area_m2: Pedestrian spawn density, in pedestrians per square
            meter of SPAWNABLE route/zone (sidewalk) area; NOT whole-map area.
            The runtime spawn count is
            ``ceil(total_sidewalks_area * peds_per_area_m2)``. The value ``0.0``
            is a marker-controlled placeholder (with marker spawning, pedestrians
            come from fixed markers), not an empty scene.
        max_group_members: Maximum number of members allowed in a pedestrian group.
        group_member_probs: A list representing the probability distribution for the
                            number of members in a group. Each index corresponds to
                            group size - 1, with its value being the respective probability.
        initial_speed: The initial walking speed for pedestrians.
        group_size_decay: The rate at which the probability of larger group sizes decays.
        sidewalk_width: The width of the sidewalk where pedestrians can spawn.
        route_spawn_distribution: How route pedestrians are placed along a route.
            "cluster" keeps groups near a shared offset (default behavior).
            "spread" spaces groups along the route length.
        route_spawn_jitter_frac: Fraction of spacing used as random jitter when spreading.
        route_spawn_seed: Optional RNG seed for deterministic spawn placement/jitter.
        force_population_size: Optional exact total pedestrian count across route,
            crowded-zone, and explicitly defined single-pedestrian spawns.
    """

    peds_per_area_m2: float
    max_group_members: int
    group_member_probs: list[float] = field(default_factory=list)
    initial_speed: float = 0.5
    group_size_decay: float = 0.3
    sidewalk_width: float = 3.0
    route_spawn_distribution: str = "cluster"
    route_spawn_jitter_frac: float = 0.0
    route_spawn_seed: int | None = None
    reset_follow_route_at_start: bool = False
    # Optional heterogeneous behavior archetypes (issue #3230). When
    # ``archetype_composition`` is None (the default), spawning is homogeneous and
    # byte-identical to the prior behavior. When set, each pedestrian's initial
    # speed is multiplied by its sampled archetype ``desired_speed_factor``.
    archetype_composition: dict[str, float] | None = None
    archetype_speed_factors: dict[str, float] | None = None
    archetype_seed: int | None = None
    response_law_composition: dict[str, float] | None = None
    response_law_seed: int | None = None
    force_population_size: int | None = None
    rng: np.random.Generator | None = field(default=None, repr=False)
    group_allocation_mode: str = "legacy"
    group_fraction: float | None = None

    def __post_init__(self):
        """
        Ensures that `group_member_probs` has exactly `max_group_members`
        elements by creating a power-law distributed list if needed.
        """
        self._validate_group_allocation()
        if self.rng is None:
            self.rng = np.random.default_rng(self.route_spawn_seed)
        if len(self.group_member_probs) != self.max_group_members:
            # initialize group size probabilities decaying by power law
            power_dist = [self.group_size_decay**i for i in range(self.max_group_members)]
            # Normalize the distribution so that the sum equals 1
            self.group_member_probs = [p / sum(power_dist) for p in power_dist]
        if self.route_spawn_distribution not in {"cluster", "spread"}:
            raise ValueError(
                "route_spawn_distribution must be 'cluster' or 'spread' "
                f"(got {self.route_spawn_distribution!r})"
            )
        if self.route_spawn_jitter_frac < 0:
            raise ValueError("route_spawn_jitter_frac must be >= 0")
        if self.archetype_composition is not None:
            if self.archetype_speed_factors is None:
                raise ValueError(
                    "archetype_speed_factors must be provided when archetype_composition is set"
                )
            validate_composition(self.archetype_composition, self.archetype_speed_factors)

    def _validate_group_allocation(self) -> None:
        """Reject unknown allocation laws and invalid exact-allocation targets."""
        if self.group_allocation_mode not in {"legacy", "exact_small_crowd_v1"}:
            raise ValueError("unknown group_allocation_mode")
        if self.group_allocation_mode == "exact_small_crowd_v1":
            if (
                self.group_fraction is None
                or not isfinite(self.group_fraction)
                or not 0 <= self.group_fraction <= 1
            ):
                raise ValueError("exact_small_crowd_v1 requires groups in [0, 1]")
            if self.max_group_members < 1 or (
                self.max_group_members == 1 and self.group_fraction > 0
            ):
                raise ValueError("groups > 0 requires max_group_members >= 2")


def _allocated_group_sizes(config: PedSpawnConfig, population: int):
    """Yield sizes with legacy draws interleaved, or an exact nearest-feasible count.

    Exact allocation applies independently to each background spawning channel.
    Ties select the larger feasible count. Explicit authored actors are excluded.
    """
    if config.group_allocation_mode == "legacy":
        remaining = population
        while remaining > 0:
            size = min(
                int(
                    config.rng.choice(len(config.group_member_probs), p=config.group_member_probs)
                    + 1
                ),
                remaining,
            )
            yield size
            remaining -= size
        return
    maximum = config.max_group_members
    feasible = [0, *range(2, population + 1)] if maximum >= 3 else list(range(0, population + 1, 2))
    if maximum == 1:
        feasible = [0]
    target = population * config.group_fraction
    grouped = min(feasible, key=lambda count: (abs(count - target), -count))
    sizes = [1] * (population - grouped)
    remaining = grouped
    while remaining:
        size = min(maximum, remaining)
        if remaining - size == 1:
            size -= 1
        sizes.append(size)
        remaining -= size
    config.rng.shuffle(sizes)
    yield from sizes


def sample_route(
    route: GlobalRoute,
    num_samples: int,
    sidewalk_width: float,
    obstacle_polygons: list[list[Vec2D]] | list[PreparedGeometry] | None = None,
    *,
    offset: float | None = None,
    rng: np.random.Generator | None = None,
    capture: SpawnSamplerCapture | None = None,
) -> tuple[list[Vec2D], int]:
    """
    Samples points along a given route within the bounds of a sidewalk.
    Offsets anchor the sample along the route length before lateral spread is applied.
    A pedestrian route label ending in ``_clear_spawn_leg`` requires a clear
    straight line from each spawn to the next waypoint.

    Args:
        route: A `GlobalRoute` object representing the route to sample from.
        num_samples: The number of points to sample along the route.
        sidewalk_width: The width of the sidewalk for constraining sample spread.
        obstacle_polygons: Optional prepared or raw blocked regions.
        offset: Optional fixed offset along the route length to anchor sampling.
        rng: Optional RNG for deterministic sampling; defaults to a fresh private generator.
        capture: Optional sampler-decision record; anchor retries are counted when provided.

    Returns:
        A tuple containing:
            - A list of `Vec2D` objects representing the sampled points.
            - The section index of the route containing the sampled offset (sec_id).

    Raises:
        ValueError: If `num_samples` is not positive.
    """

    # Error handling
    if num_samples <= 0:
        raise ValueError("Number of samples must be positive.")

    # Randomly choose a starting offset along the total length of the route
    rng_local = rng if rng is not None else np.random.default_rng()
    if offset is None:
        sampled_offset = float(rng_local.uniform(0, route.total_length))
    else:
        sampled_offset = float(np.clip(offset, 0.0, route.total_length))

    prepared_obstacles = prepare_obstacle_polygons(obstacle_polygons or [])
    require_clear_leg = (route.source_label or "").endswith("_clear_spawn_leg")
    anchor_attempts = 0
    max_anchor_attempts = 5
    base_point, sec_id = _route_point_at_offset(route, sampled_offset)

    while anchor_attempts < max_anchor_attempts:
        if prepared_obstacles and _point_in_any_obstacle(base_point, prepared_obstacles):
            sampled_offset = float(rng_local.uniform(0, route.total_length))
            base_point, sec_id = _route_point_at_offset(route, sampled_offset)
            anchor_attempts += 1
            continue

        samples = _sample_points_near_anchor(
            base_point,
            num_samples,
            sidewalk_width,
            rng_local,
            prepared_obstacles,
            clear_goal=route.sections[sec_id][1] if require_clear_leg else None,
            capture=capture,
        )
        if len(samples) == num_samples:
            if capture is not None:
                capture.route_anchor_attempts += anchor_attempts
            return samples, sec_id

        sampled_offset = float(rng_local.uniform(0, route.total_length))
        base_point, sec_id = _route_point_at_offset(route, sampled_offset)
        anchor_attempts += 1

    if capture is not None:
        capture.route_anchor_attempts += anchor_attempts
        capture.route_anchor_failures += 1
    raise RuntimeError(
        f"Failed to sample {num_samples} route points after {max_anchor_attempts} anchor tries "
        f"(sampled_offset={sampled_offset:.3f}, sec_id={sec_id}) without violating obstacle "
        "constraints. Consider adjusting the route, sidewalk width, or obstacle geometry. "
        "If unexpected, check _route_point_at_offset, _sample_points_near_anchor, and "
        "_point_in_any_obstacle for route geometry and obstacle filtering."
    )


def _point_in_any_obstacle(point: Vec2D, obstacles: list[PreparedGeometry]) -> bool:
    """Return True when point lies inside any prepared obstacle polygon."""
    pt = _ShapelyPoint(point)
    return any(poly.contains(pt) for poly in obstacles)


def _zone_area(zone: Zone) -> float:
    """Return the sampled area of a rectangle zone or a ``TriangleZone``.

    Returns:
        Zone area in square map units.
    """
    p1, p2, p3 = zone
    if isinstance(zone, TriangleZone):
        cross = (p1[0] - p2[0]) * (p3[1] - p2[1]) - (p1[1] - p2[1]) * (p3[0] - p2[0])
        return 0.5 * abs(cross)
    return dist(p1, p2) * dist(p2, p3)


@dataclass
class ZonePointsGenerator:
    """
    A generator for creating points within specified zones.

    Attributes:
        zones: A list of `Zone` objects that represent different areas.

    Calculated attributes through __post_init__:
        zone_areas: Computed area of each zone based on vertices.
        _zone_probs: Normalized probabilities of choosing each zone.
    """

    zones: list[Zone]
    obstacle_polygons: list[list[Vec2D]] | None = None
    rng: np.random.Generator = field(default_factory=np.random.default_rng, repr=False)
    zone_areas: list[float] = field(init=False)
    _zone_probs: list[float] = field(init=False)

    def __post_init__(self):
        """Calculate zone areas and normalized selection probabilities.

        Computes the area of each zone (assuming rectangular geometry) by
        measuring distances between consecutive vertices. Normalizes areas to
        create probability weights for area-proportional zone selection.
        """
        self.zone_areas = [_zone_area(zone) for zone in self.zones]

        # Sum the areas to use for normalizing probabilities
        total_area = sum(self.zone_areas)

        # Calculate the probability for each zone based on its area
        self._zone_probs = [area / total_area for area in self.zone_areas]
        # Proportional distribution by zone area is considered

    def generate(self, num_samples: int) -> tuple[list[Vec2D], int]:
        """
        Generates sample points within a randomly selected zone.

        Args:
            num_samples: The number of sample points to generate.

        Returns:
            A tuple containing:
                - A list of `Vec2D` objects representing the generated points.
                - The index of the zone where the points were generated (zone_id).
        """

        # Randomly select a zone based on the calculated probabilities
        zone_id = self.rng.choice(len(self.zones), size=1, p=self._zone_probs)[0]

        # Generate sample points using a function `sample_zone`
        return (
            sample_zone(
                self.zones[zone_id],
                num_samples,
                obstacle_polygons=self.obstacle_polygons,
                rng=self.rng,
            ),
            zone_id,
        )


@dataclass
class RoutePointsGenerator:
    """
    A generator for creating points within specified routes with given sidewalk widths.

    Attributes:
        routes: A list of `GlobalRoute` objects representing different paths.
        sidewalk_width: The width of the sidewalks along the routes.

    Calculated attributes through __post_init__:
        _route_probs: Normalized probabilities of choosing each route based on length.
    """

    routes: list[GlobalRoute]
    sidewalk_width: float
    obstacle_polygons: list[list[Vec2D]] | list[PreparedGeometry] | None = None
    _route_probs: list[float] = field(init=False)

    def __post_init__(self):
        """
        Initialize calculated fields and compute route probabilities.
        """
        if not self.routes:
            raise ValueError("RoutePointsGenerator requires at least one route.")
        # Calculate the probability for each route based on its length.
        # It assumes that the area per route is approximated by multiplying
        # the total length of the route with the sidewalk width.
        # info: distribute proportionally by zone area; area ~ route length * sidewalk width
        lengths = [r.total_length for r in self.routes]
        total_len = sum(lengths)
        if total_len > 0:
            self._route_probs = [length / total_len for length in lengths]
        else:
            # Fallback to uniform sampling when all routes have zero length to avoid ZeroDivisionError.
            uniform = 1.0 / len(lengths)
            self._route_probs = [uniform for _ in lengths]

    @property
    def total_length(self) -> float:
        """
        Calculate the total length of all routes.

        Returns:
            The sum of lengths of all routes.
        """
        return sum(r.total_length for r in self.routes)

    @property
    def total_sidewalks_area(self) -> float:
        """
        Calculate the total sidewalk area for all routes.

        Returns:
            The total area covered by the sidewalks alongside the routes.
        """
        return self.total_length * self.sidewalk_width

    def generate(
        self,
        num_samples: int,
        *,
        rng: np.random.Generator | None = None,
        offset: float | None = None,
        capture: SpawnSamplerCapture | None = None,
    ) -> tuple[list[Vec2D], int, int]:
        """
        Generates sample points within a randomly selected route.

        Args:
            num_samples: The number of sample points to generate.
            rng: Optional RNG for deterministic sampling; defaults to a fresh private generator.
            offset: Optional fixed offset along the route length to anchor sampling.
            capture: Optional sampler-decision record; anchor retries are counted when provided.

        Returns:
            A tuple containing:
                - A list of `Vec2D` objects representing the generated points.
                - The index of the route where the points were generated (route_id).
                - The section id of the route where the points were generated (sec_id).
        """
        # Randomly select a route based on the calculated probabilities
        rng_local = rng if rng is not None else np.random.default_rng()
        route_id = rng_local.choice(len(self.routes), size=1, p=self._route_probs)[0]

        # Generate sample points using a function `sample_route`
        spawn_pos, sec_id = sample_route(
            self.routes[route_id],
            num_samples,
            self.sidewalk_width,
            obstacle_polygons=self.obstacle_polygons,
            offset=offset,
            rng=rng_local if isinstance(rng_local, np.random.Generator) else None,
            capture=capture,
        )
        return spawn_pos, route_id, sec_id


def _initial_strip(route: GlobalRoute) -> tuple[GlobalRoute, int]:
    """Exclude an opt-in entry or exit apron from initial density and placement.

    Returns:
        The sampled strip and its first section index on the full walking route.
    """
    label = route.source_label or ""
    if label.endswith("_entry_apron"):
        return replace(route, waypoints=route.waypoints[1:]), 1
    if label.endswith("_exit_apron"):
        return replace(route, waypoints=route.waypoints[:-1]), 0
    return route, 0


def populate_ped_routes(
    config: PedSpawnConfig,
    routes: list[GlobalRoute],
    obstacle_polygons: list[list[Vec2D]] | list[PreparedGeometry] | None = None,
    *,
    capture: SpawnSamplerCapture | None = None,
) -> tuple[np.ndarray, list[PedGrouping], dict[int, GlobalRoute], list[int]]:
    """
    Populate routes with pedestrian groups according to the configuration.

    Args:
        config: A `PedSpawnConfig` object containing pedestrian spawn specifications.
        routes: A list of `GlobalRoute` objects representing various pathways.
        obstacle_polygons: Optional obstacle polygons used to avoid spawning inside obstacles.
        capture: Optional sampler-decision record; anchor retries are counted when provided.

    Returns:
        A tuple consisting of:
            - A numpy array representing the state information for all pedestrians.
            - A list of sets where each set contains the indices of pedestrians in a group.
            - A dictionary mapping group indices to their corresponding `GlobalRoute` objects.
            - A list of initial section indices for each pedestrian group.

    Notes:
        When ``config.route_spawn_distribution`` is "spread", groups are assigned to
        routes proportionally by length and spaced along each route with optional jitter.
    """
    if not routes:
        return np.zeros((0, 6)), [], {}, []
    strips, first_sections = zip(*(_initial_strip(route) for route in routes), strict=True)
    proportional_spawn_gen = RoutePointsGenerator(
        list(strips),
        config.sidewalk_width,
        obstacle_polygons=obstacle_polygons,
    )
    if config.force_population_size is not None:
        total_num_peds = config.force_population_size
    else:
        total_num_peds = ceil(proportional_spawn_gen.total_sidewalks_area * config.peds_per_area_m2)
    ped_states, groups = np.zeros((total_num_peds, 6)), []
    num_unassigned_peds = total_num_peds
    # Dictionary to hold assignments of groups to routes
    route_assignments = {}
    # List to track the initial sections for each group
    initial_sections = []

    rng = config.rng
    if config.route_spawn_distribution == "spread" and total_num_peds > 0:
        group_sizes = list(_allocated_group_sizes(config, total_num_peds))

        group_count = len(group_sizes)
        route_ids = rng.choice(
            len(routes),
            size=group_count,
            p=proportional_spawn_gen._route_probs,
        )
        route_to_groups: dict[int, list[int]] = {}
        for group_idx, route_id in enumerate(route_ids):
            route_to_groups.setdefault(int(route_id), []).append(group_idx)

        ped_offset = 0
        for route_id in sorted(route_to_groups):
            group_indices = route_to_groups[route_id]
            route = strips[route_id]
            ordered_indices = sorted(group_indices)
            spacing = route.total_length / max(len(ordered_indices), 1)
            jitter_range = spacing * float(config.route_spawn_jitter_frac)
            for order, group_idx in enumerate(ordered_indices):
                base_offset = (order + 0.5) * spacing
                if jitter_range > 0:
                    base_offset += float(rng.uniform(-jitter_range, jitter_range))
                base_offset = float(np.clip(base_offset, 0.0, route.total_length))
                num_peds_in_group = group_sizes[group_idx]
                ped_ids = list(range(ped_offset, ped_offset + num_peds_in_group))
                ped_offset += num_peds_in_group
                groups.append(set(ped_ids))

                spawn_points, sec_id = sample_route(
                    route,
                    num_peds_in_group,
                    config.sidewalk_width,
                    obstacle_polygons=obstacle_polygons,
                    offset=base_offset,
                    rng=rng,
                    capture=capture,
                )
                group_goal = route.sections[sec_id][1]
                initial_sections.append(sec_id + first_sections[route_id])
                route_assignments[len(groups) - 1] = routes[route_id]

                centroid = np.mean(spawn_points, axis=0)
                rot = atan2(group_goal[1] - centroid[1], group_goal[0] - centroid[0])
                ped_states[ped_ids, 0:2] = spawn_points
                ped_states[ped_ids, 2:4] = np.array([cos(rot), sin(rot)]) * config.initial_speed
                ped_states[ped_ids, 4:6] = group_goal
    else:
        for num_peds_in_group in _allocated_group_sizes(config, total_num_peds):
            # Calculate range of IDs for newly assigned pedestrians
            num_assigned_peds = total_num_peds - num_unassigned_peds
            ped_ids = list(range(num_assigned_peds, total_num_peds))[:num_peds_in_group]
            # Add set of new pedestrian IDs to groups list
            groups.append(set(ped_ids))

            # spawn all group members along a uniformly sampled route with respect to the route's length
            # Generate spawn points for current group, route ID, and section ID
            spawn_points, route_id, sec_id = proportional_spawn_gen.generate(
                num_peds_in_group, rng=config.rng, capture=capture
            )
            # Determine group's goal point from the selected route and section
            sec_id += first_sections[route_id]
            group_goal = routes[route_id].sections[sec_id][1]
            # Record initial section ID for this group
            initial_sections.append(sec_id)
            # Assign current route to the latest group
            route_assignments[len(groups) - 1] = routes[route_id]

            centroid = np.mean(spawn_points, axis=0)
            rot = atan2(group_goal[1] - centroid[1], group_goal[0] - centroid[0])
            ped_states[ped_ids, 0:2] = spawn_points
            ped_states[ped_ids, 2:4] = np.array([cos(rot), sin(rot)]) * config.initial_speed
            ped_states[ped_ids, 4:6] = group_goal

            num_unassigned_peds -= num_peds_in_group

    # Optional behavior heterogeneity (issue #3230): scale each pedestrian's
    # initial velocity magnitude by its sampled archetype desired-speed factor.
    # The spawn direction is preserved (only the magnitude changes). This is a
    # no-op when no composition is configured, so the homogeneous default output
    # is byte-identical to the prior behavior.
    if config.archetype_composition and total_num_peds > 0:
        speed_factors = assign_archetype_speed_factors(
            total_num_peds,
            config.archetype_composition,
            config.archetype_speed_factors,
            seed=config.archetype_seed,
        )
        ped_states[:, 2:4] *= speed_factors[:, np.newaxis]

    return ped_states, groups, route_assignments, initial_sections


def populate_crowded_zones(
    config: PedSpawnConfig,
    crowded_zones: list[Zone],
    obstacle_polygons: list[list[Vec2D]] | list[PreparedGeometry] | None = None,
    *,
    goal_obstacle_polygons: list[list[Vec2D]] | list[PreparedGeometry] | None = None,
) -> tuple[PedState, list[PedGrouping], ZoneAssignments]:
    """Spawn pedestrian groups within crowded zones (open areas).

    Creates pedestrian groups distributed across specified zones according to
    area-weighted probabilities. Each group spawns at a random location within
    a selected zone and receives a goal position also within that zone to keep
    groups localized. Respects obstacle boundaries during spawning.

    Args:
        config: Pedestrian spawn configuration (density, group sizes, speed).
        crowded_zones: List of Zone geometries where pedestrians spawn.
        obstacle_polygons: Optional obstacle geometries to avoid during spawning.
            Can be raw coordinate lists or Shapely PreparedGeometry objects.
        goal_obstacle_polygons: Optional obstacle geometries for the group goal. Defaults
            to ``obstacle_polygons``; callers that inflate spawn obstacles by the
            pedestrian radius pass the uninflated obstacles here.

    Returns:
        Tuple of (pedestrian_states, groups, zone_assignments):
            - pedestrian_states: NumPy array (N, 6) with positions, velocities, goals.
            - groups: List of sets containing pedestrian IDs in each group.
            - zone_assignments: Dict mapping pedestrian ID to zone index.
    """
    if not crowded_zones:
        return np.zeros((0, 6)), [], {}
    proportional_spawn_gen = ZonePointsGenerator(
        crowded_zones, obstacle_polygons=obstacle_polygons, rng=config.rng
    )
    if config.force_population_size is not None:
        total_num_peds = config.force_population_size
    else:
        total_num_peds = ceil(sum(proportional_spawn_gen.zone_areas) * config.peds_per_area_m2)
    ped_states, groups = np.zeros((total_num_peds, 6)), []
    num_unassigned_peds = total_num_peds
    zone_assignments = {}

    for num_peds_in_group in _allocated_group_sizes(config, total_num_peds):
        num_assigned_peds = total_num_peds - num_unassigned_peds
        ped_ids = list(range(num_assigned_peds, total_num_peds))[:num_peds_in_group]
        groups.append(set(ped_ids))

        # spawn all group members in the same randomly sampled zone and also
        # keep them within that zone by picking the group's goal accordingly
        spawn_points, zone_id = proportional_spawn_gen.generate(num_peds_in_group)
        group_goal = sample_zone(
            crowded_zones[zone_id],
            1,
            obstacle_polygons=(
                obstacle_polygons if goal_obstacle_polygons is None else goal_obstacle_polygons
            ),
            rng=config.rng,
        )[0]

        centroid = np.mean(spawn_points, axis=0)
        rot = atan2(group_goal[1] - centroid[1], group_goal[0] - centroid[0])
        velocity = np.array([cos(rot), sin(rot)]) * config.initial_speed
        ped_states[ped_ids, 0:2] = spawn_points
        ped_states[ped_ids, 2:4] = velocity
        ped_states[ped_ids, 4:6] = group_goal
        for pid in ped_ids:
            zone_assignments[pid] = zone_id

        num_unassigned_peds -= num_peds_in_group

    return ped_states, groups, zone_assignments


def populate_single_pedestrians(
    single_pedestrians: list,  # list[SinglePedestrianDefinition] - avoid import cycle
    initial_speed: float = 0.5,
) -> tuple[np.ndarray, list[dict]]:
    """
    Populate single pedestrians from SinglePedestrianDefinition objects.

    Args:
        single_pedestrians: List of SinglePedestrianDefinition objects
        initial_speed: Initial walking speed (default: 0.5 m/s)

    Returns:
        tuple[np.ndarray, list[dict]]:
            - NumPy array of pedestrian states (Nx7): [x, y, vx, vy, gx, gy, tau]
            - List of metadata dicts (one per pedestrian) containing id, goal, trajectory info,
              and optional per-ped speed, wait rules, role tags, and note fields
    """
    if not single_pedestrians:
        return np.empty((0, 7)), []

    num_peds = len(single_pedestrians)
    ped_states = np.zeros((num_peds, 7))
    metadata = []

    for i, ped in enumerate(single_pedestrians):
        ped_speed = ped.speed_m_s if ped.speed_m_s is not None else initial_speed
        role = ped.role
        # Position (x, y)
        ped_states[i, 0:2] = ped.start

        # Initial velocity pointing toward goal or first trajectory waypoint
        if ped.start_delay_s > 0.0:
            # Keep the configured walking speed in the initial state so PySocialForce can
            # derive the pedestrian's max_speeds capability.  The behavior controller zeros
            # the live velocity while the delay is active; dropping it here would make the
            # physics speed cap zero permanently after the delay is released.
            delayed_target = ped.goal
            if delayed_target is None and ped.trajectory:
                delayed_target = ped.trajectory[0]
            if delayed_target is not None:
                direction = atan2(
                    delayed_target[1] - ped.start[1], delayed_target[0] - ped.start[0]
                )
                ped_states[i, 2:4] = [
                    ped_speed * cos(direction),
                    ped_speed * sin(direction),
                ]
            elif role in {"follow", "lead", "accompany", "join", "leave"}:
                ped_states[i, 2:4] = [ped_speed, 0]
            ped_states[i, 4:6] = ped.start
        elif ped.goal is not None:
            direction = atan2(ped.goal[1] - ped.start[1], ped.goal[0] - ped.start[0])
            ped_states[i, 2:4] = [ped_speed * cos(direction), ped_speed * sin(direction)]
            ped_states[i, 4:6] = ped.goal
        elif ped.trajectory:
            first_wp = ped.trajectory[0]
            direction = atan2(first_wp[1] - ped.start[1], first_wp[0] - ped.start[0])
            ped_states[i, 2:4] = [ped_speed * cos(direction), ped_speed * sin(direction)]
            # For trajectory-based, goal is first waypoint initially
            ped_states[i, 4:6] = first_wp
        else:
            # Static pedestrian (no goal, no trajectory)
            if role in {"follow", "lead", "accompany", "join", "leave"}:
                ped_states[i, 2:4] = [ped_speed, 0]
            else:
                ped_states[i, 2:4] = [0, 0]
            ped_states[i, 4:6] = ped.start  # Goal equals start for static peds

        # Tau (relaxation time) - use default 0.5 seconds
        ped_states[i, 6] = 0.5

        # Store metadata
        metadata.append(
            {
                "id": ped.id,
                "has_goal": ped.goal is not None,
                "has_trajectory": ped.trajectory is not None and len(ped.trajectory) > 0,
                "trajectory": ped.trajectory if ped.trajectory else [],
                "current_waypoint_index": 0,
                "speed_m_s": ped_speed,
                "note": ped.note,
                "wait_at": ped.wait_at or [],
                "start_delay_s": float(ped.start_delay_s),
                "role": ped.role,
                "role_target_id": ped.role_target_id,
                "role_offset": ped.role_offset,
                "metadata": dict(getattr(ped, "metadata", {}) or {}),
            }
        )

    return ped_states, metadata


def _spawn_configs_for_forced_population(
    spawn_config: PedSpawnConfig,
    ped_routes: list[GlobalRoute],
    ped_crowded_zones: list[Zone],
    single_pedestrians: list | None,
) -> tuple[PedSpawnConfig, PedSpawnConfig, bool]:
    """Budget a forced total across explicit, crowded-zone, and route pedestrians.

    Returns:
        Crowd and route spawn configs plus whether archetype factors must be applied
        after the population is merged.
    """
    forced_population_size = spawn_config.force_population_size
    if forced_population_size is None:
        return spawn_config, spawn_config, False

    single_pedestrian_count = len(single_pedestrians or [])
    if single_pedestrian_count > forced_population_size:
        raise ValueError(
            "force_population_size cannot be smaller than the number of explicitly defined "
            f"single pedestrians ({forced_population_size} < {single_pedestrian_count})"
        )
    background_population_size = forced_population_size - single_pedestrian_count
    apply_archetypes_to_forced_population = spawn_config.archetype_composition is not None
    # Direct callers of ``populate_ped_routes`` retain their existing archetype behavior.
    # Here the final merged population owns the composition, so defer factor assignment
    # until explicit pedestrians have been appended and every simulator index is known.
    background_spawn_config = (
        replace(spawn_config, archetype_composition=None)
        if apply_archetypes_to_forced_population
        else spawn_config
    )
    if background_population_size > 0 and not (ped_crowded_zones or ped_routes):
        # ``populate_simulation`` realizes this share in an in-memory crowded zone spanning
        # free map space. Treat it as the crowd share so build-time dry runs see the same budget.
        zone_share = background_population_size
        route_share = 0
    elif ped_crowded_zones and ped_routes:
        zone_share = background_population_size // 2
        route_share = background_population_size - zone_share
    elif ped_crowded_zones:
        zone_share = background_population_size
        route_share = 0
    else:
        zone_share = 0
        route_share = background_population_size

    return (
        replace(background_spawn_config, force_population_size=zone_share),
        replace(background_spawn_config, force_population_size=route_share),
        apply_archetypes_to_forced_population,
    )


def _zone_polygon(zone: Zone) -> _ShapelyPolygon:
    """Convert a map rectangle encoding or an explicit polygon into a polygon.

    Returns:
        The zone polygon; three corners encode the map's B-corner rectangle,
        while four or more corners are already an authored polygon boundary.
    """
    if len(zone) != 3:
        return _ShapelyPolygon(zone)
    a, b, c = zone
    d = (a[0] + c[0] - b[0], a[1] + c[1] - b[1])
    return _ShapelyPolygon((a, b, c, d))


def _scatter_exclusions(
    obstacle_polygons: list[PreparedGeometry],
    reserved_zones: list[Zone],
    single_pedestrians: list,
    ped_radius: float,
    reserved_zone_radius: float,
) -> list[PreparedGeometry]:
    """Build radius-inflated exclusions for obstacles, robot zones, and scripted actors.

    Returns:
        Prepared exclusion geometries with pedestrian-radius clearance applied.
    """
    exclusions = [prep(obstacle.context.buffer(ped_radius)) for obstacle in obstacle_polygons]
    zone_clearance = ped_radius + reserved_zone_radius
    exclusions.extend(prep(_zone_polygon(zone).buffer(zone_clearance)) for zone in reserved_zones)
    exclusions.extend(
        prep(_ShapelyPoint(ped.start).buffer(2 * ped_radius)) for ped in single_pedestrians
    )
    return exclusions


def _synthetic_crowd_zones(
    map_bounds: tuple[float, float, float, float],
    ped_radius: float,
) -> list[Zone]:
    """Split radius-inset rectangular map bounds into two crowd-behavior triangles.

    Returns:
        Two triangles covering the collision-radius-inset map rectangle.
    """
    x_min, x_max, y_min, y_max = map_bounds
    x_min += ped_radius
    x_max -= ped_radius
    y_min += ped_radius
    y_max -= ped_radius
    if x_min >= x_max or y_min >= y_max:
        raise ValueError(
            "force_population_size cannot synthesize background pedestrians: map bounds "
            f"{map_bounds!r} have no interior after applying ped_radius={ped_radius}"
        )
    return [
        TriangleZone(((x_min, y_min), (x_max, y_min), (x_max, y_max))),
        TriangleZone(((x_min, y_min), (x_max, y_max), (x_min, y_max))),
    ]


@dataclass(frozen=True, slots=True)
class SpawnFootprintReport:
    """Overlap verdict for one robot footprint against spawned pedestrians."""

    collision: bool
    min_clearance_m: float | None
    overlapping_rows: tuple[int, ...]


def validate_spawn_footprints(
    robot_xy: Vec2D,
    robot_radius: float,
    ped_xy: list[Vec2D],
    ped_radius: float,
) -> SpawnFootprintReport:
    """Check spawned pedestrian positions against the robot spawn footprint.

    Route placement enforces obstacle avoidance (and ped-ped separation on the
    scatter path) but never consults the robot spawn pose, so a route passing
    near the robot start can place a pedestrian inside its footprint (issue
    #9403). This pure helper names that condition without changing any spawn
    behavior: callers decide whether an overlap blocks, warns, or is expected.

    Returns:
        Report with the collision verdict, minimum surface clearance, and the
        overlapping pedestrian rows (empty when clear or when no finite rows).

    Raises:
        ValueError: For non-finite radii or a malformed robot position.
    """
    try:
        origin = (float(robot_xy[0]), float(robot_xy[1]))
        robot_r = float(robot_radius)
        ped_r = float(ped_radius)
    except (TypeError, ValueError, IndexError) as exc:
        raise ValueError(f"malformed spawn footprint input: {exc}") from exc
    if not all(map(isfinite, (*origin, robot_r, ped_r))):
        raise ValueError("spawn footprint inputs must be finite")
    if robot_r < 0.0 or ped_r < 0.0:
        raise ValueError("spawn footprint radii must be non-negative")
    clearances: list[float] = []
    overlapping: list[int] = []
    for row, position in enumerate(ped_xy):
        try:
            point = (float(position[0]), float(position[1]))
        except (TypeError, ValueError, IndexError):
            continue
        if not all(map(isfinite, point)):
            continue
        clearance = dist(origin, point) - robot_r - ped_r
        clearances.append(clearance)
        if clearance < 0.0:
            overlapping.append(row)
    if not clearances:
        return SpawnFootprintReport(collision=False, min_clearance_m=None, overlapping_rows=())
    return SpawnFootprintReport(
        collision=bool(overlapping),
        min_clearance_m=min(clearances),
        overlapping_rows=tuple(overlapping),
    )


def _sample_scatter_point(
    zone: Zone,
    rng: np.random.Generator,
    exclusions: list[PreparedGeometry],
    accepted_positions: list[Vec2D],
    ped_radius: float,
    *,
    max_attempts: int = 1000,
    capture: SpawnSamplerCapture | None = None,
) -> Vec2D:
    """Sample one seeded free-space point clear of all occupied geometry.

    Returns:
        A collision-free point inside ``zone``.
    """
    a, b, c = (np.asarray(vertex, dtype=float) for vertex in zone)
    for _attempt in range(max_attempts):
        rel_width, rel_height = rng.uniform(0.0, 1.0, 2)
        if rel_width + rel_height > 1.0:
            rel_width = 1.0 - rel_width
            rel_height = 1.0 - rel_height
        candidate_array = b + rel_width * (a - b) + rel_height * (c - b)
        candidate = (float(candidate_array[0]), float(candidate_array[1]))
        point = _ShapelyPoint(candidate)
        if any(exclusion.intersects(point) for exclusion in exclusions):
            if capture is not None:
                capture.obstacle_rejections += 1
            continue
        if any(dist(candidate, occupied) < 2 * ped_radius for occupied in accepted_positions):
            if capture is not None:
                capture.separation_rejections += 1
            continue
        if capture is not None:
            capture.accepted_samples += 1
        return candidate
    raise RuntimeError(
        "Failed to scatter-spawn a forced background pedestrian after "
        f"{max_attempts} attempts with ped_radius={ped_radius}. The map may not have "
        "enough collision-free walkable space for the requested population."
    )


def _populate_scattered_background(
    config: PedSpawnConfig,
    num_pedestrians: int,
    map_bounds: tuple[float, float, float, float],
    exclusions: list[PreparedGeometry],
    ped_radius: float,
    *,
    capture: SpawnSamplerCapture | None = None,
) -> tuple[PedState, list[PedGrouping], ZoneAssignments, list[Zone], np.random.Generator]:
    """Create seeded collision-free background groups using standard crowded-zone behavior.

    Returns:
        Pedestrian states, group memberships, zone assignments, synthetic zones, and RNG.
    """
    zones = _synthetic_crowd_zones(map_bounds, ped_radius)
    rng = config.rng
    ped_states = np.zeros((num_pedestrians, 6))
    groups: list[PedGrouping] = []
    zone_assignments: ZoneAssignments = {}
    accepted_positions: list[Vec2D] = []
    num_unassigned = num_pedestrians

    for group_size in _allocated_group_sizes(config, num_pedestrians):
        first_id = num_pedestrians - num_unassigned
        ped_ids = list(range(first_id, first_id + group_size))
        zone_id: int | None = None
        spawn_points: list[Vec2D] | None = None
        group_goal: Vec2D | None = None
        last_capacity_error: RuntimeError | None = None
        for candidate_zone_id in rng.permutation(len(zones)):
            candidate_zone = zones[int(candidate_zone_id)]
            candidate_points: list[Vec2D] = []
            try:
                for _ped_id in ped_ids:
                    candidate_points.append(
                        _sample_scatter_point(
                            candidate_zone,
                            rng,
                            exclusions,
                            [*accepted_positions, *candidate_points],
                            ped_radius,
                            capture=capture,
                        )
                    )
                candidate_goal = _sample_scatter_point(
                    candidate_zone,
                    rng,
                    exclusions,
                    [],
                    ped_radius,
                    capture=capture,
                )
            except RuntimeError as error:
                last_capacity_error = error
                continue
            zone_id = int(candidate_zone_id)
            spawn_points = candidate_points
            group_goal = candidate_goal
            break
        if zone_id is None or spawn_points is None or group_goal is None:
            raise RuntimeError(
                f"No synthetic crowd zone can fit forced background group of size {group_size}."
            ) from last_capacity_error

        groups.append(set(ped_ids))
        accepted_positions.extend(spawn_points)
        centroid = np.mean(spawn_points, axis=0)
        heading = atan2(group_goal[1] - centroid[1], group_goal[0] - centroid[0])
        velocity = np.asarray([cos(heading), sin(heading)]) * config.initial_speed
        ped_states[ped_ids, 0:2] = spawn_points
        ped_states[ped_ids, 2:4] = velocity
        ped_states[ped_ids, 4:6] = group_goal
        for ped_id in ped_ids:
            zone_assignments[ped_id] = zone_id
        num_unassigned -= group_size

    return ped_states, groups, zone_assignments, zones, rng


def _apply_forced_population_contract(
    ped_states: np.ndarray,
    spawn_config: PedSpawnConfig,
    apply_archetypes: bool,
) -> None:
    """Verify the forced count and apply one composition across the merged population."""
    forced_population_size = spawn_config.force_population_size
    if forced_population_size is not None and ped_states.shape[0] != forced_population_size:
        raise RuntimeError(
            "forced pedestrian population accounting failed: "
            f"instantiated {ped_states.shape[0]}, expected {forced_population_size}"
        )
    if not apply_archetypes or ped_states.shape[0] == 0:
        return
    speed_factors = assign_archetype_speed_factors(
        ped_states.shape[0],
        spawn_config.archetype_composition,
        spawn_config.archetype_speed_factors,
        seed=spawn_config.archetype_seed,
    )
    ped_states[:, 2:4] *= speed_factors[:, np.newaxis]


@dataclass
class _BackgroundPopulation:
    """Spawned crowd and route channels plus behavior state before merging."""

    crowd_states: PedState
    crowd_groups: list[PedGrouping]
    zone_assignments: ZoneAssignments
    route_states: PedState
    route_groups: list[PedGrouping]
    route_assignments: dict[int, GlobalRoute]
    initial_sections: list[int]
    behavior_zones: list[Zone]
    scatter_exclusions: list[PreparedGeometry] | None
    """Obstacles the crowd behavior avoids when it re-samples goals during the episode."""
    scatter_rng: np.random.Generator | None
    synthesized: bool


def _synthesize_background_population(  # noqa: PLR0913
    crowd_spawn_config: PedSpawnConfig,
    prepared_obstacles: list[PreparedGeometry],
    single_pedestrians: list,
    map_bounds: tuple[float, float, float, float] | None,
    reserved_zones: list[Zone] | None,
    ped_radius: float,
    reserved_zone_radius: float,
    background_size: int,
    *,
    capture: SpawnSamplerCapture | None = None,
) -> _BackgroundPopulation:
    """Synthesize a seeded free-space background when maps lack spawn geometry.

    Returns:
        Background population with synthetic crowd zones and scatter state for behavior.
    """
    if map_bounds is None:
        raise ValueError(
            "force_population_size requires map_bounds to synthesize the remaining "
            f"{background_size} background pedestrians"
        )
    if ped_radius <= 0 or reserved_zone_radius < 0:
        raise ValueError(
            "geometry-less forced population synthesis requires ped_radius > 0 and "
            "reserved_zone_radius >= 0"
        )
    scatter_exclusions = _scatter_exclusions(
        prepared_obstacles,
        reserved_zones or [],
        single_pedestrians,
        ped_radius,
        reserved_zone_radius,
    )
    (
        crowd_ped_states_np,
        crowd_groups,
        zone_assignments,
        behavior_zones,
        scatter_rng,
    ) = _populate_scattered_background(
        crowd_spawn_config,
        background_size,
        map_bounds,
        scatter_exclusions,
        ped_radius,
        capture=capture,
    )
    return _BackgroundPopulation(
        crowd_states=crowd_ped_states_np,
        crowd_groups=crowd_groups,
        zone_assignments=zone_assignments,
        route_states=np.zeros((0, 6)),
        route_groups=[],
        route_assignments={},
        initial_sections=[],
        behavior_zones=behavior_zones,
        scatter_exclusions=scatter_exclusions,
        scatter_rng=scatter_rng,
        synthesized=True,
    )


def _footprint_obstacles(
    prepared_obstacles: list[PreparedGeometry],
    ped_radius: float,
) -> list[PreparedGeometry]:
    """Inflate obstacles by the pedestrian radius so spawn checks cover the footprint.

    A spawn centre outside these polygons keeps the whole pedestrian disk off the wall,
    matching the radius-aware synthesized-background path (``_scatter_exclusions``).

    Returns:
        Prepared obstacle geometries buffered by ``ped_radius`` (unchanged when it is 0).
    """
    if ped_radius <= 0.0:
        return list(prepared_obstacles)
    return [prep(obstacle.context.buffer(ped_radius)) for obstacle in prepared_obstacles]


def _spawn_zoned_background_population(
    crowd_spawn_config: PedSpawnConfig,
    route_spawn_config: PedSpawnConfig,
    ped_crowded_zones: list[Zone],
    ped_routes: list[GlobalRoute],
    prepared_obstacles: list[PreparedGeometry],
    *,
    spawn_obstacles: list[PreparedGeometry] | None = None,
    crowd_robot_exclusions: list[PreparedGeometry] | None = None,
    capture: SpawnSamplerCapture | None = None,
) -> _BackgroundPopulation:
    """Spawn background pedestrians from map-defined crowded zones and routes.

    Spawn positions avoid ``spawn_obstacles`` (the obstacles inflated by the pedestrian
    radius, so the footprint stays clear); goals avoid the uninflated
    ``prepared_obstacles``. The crowd behavior keeps ``prepared_obstacles`` so goals
    re-sampled during the episode stay out of walls as well.

    Returns:
        Background population drawn from the map's crowded zones and routes.
    """
    if spawn_obstacles is None:
        spawn_obstacles = prepared_obstacles
    crowd_spawn_obstacles = [*spawn_obstacles, *(crowd_robot_exclusions or [])]
    crowd_goal_obstacles = [*prepared_obstacles, *(crowd_robot_exclusions or [])]
    crowd_ped_states_np, crowd_groups, zone_assignments = populate_crowded_zones(
        crowd_spawn_config,
        ped_crowded_zones,
        obstacle_polygons=crowd_spawn_obstacles,
        goal_obstacle_polygons=crowd_goal_obstacles,
    )
    route_ped_states_np, route_groups, route_assignments, initial_sections = populate_ped_routes(
        route_spawn_config,
        ped_routes,
        obstacle_polygons=spawn_obstacles,
        capture=capture,
    )
    return _BackgroundPopulation(
        crowd_states=crowd_ped_states_np,
        crowd_groups=crowd_groups,
        zone_assignments=zone_assignments,
        route_states=route_ped_states_np,
        route_groups=route_groups,
        route_assignments=route_assignments,
        initial_sections=initial_sections,
        behavior_zones=ped_crowded_zones,
        scatter_exclusions=crowd_goal_obstacles,
        scatter_rng=crowd_spawn_config.rng,
        synthesized=False,
    )


def _merge_pedestrian_states(
    background: _BackgroundPopulation,
    single_pedestrians: list,
    spawn_config: PedSpawnConfig,
    tau: float,
    apply_archetypes_to_forced_population: bool,
) -> tuple[PedState, int, int]:
    """Merge crowd, route, and single-pedestrian states into one tau-augmented array.

    Returns:
        Combined pedestrian states plus the route and single-pedestrian ID offsets.
    """
    if single_pedestrians:
        single_ped_states_np, _single_ped_metadata = populate_single_pedestrians(
            single_pedestrians,
            spawn_config.initial_speed,
        )
    else:
        single_ped_states_np = np.empty((0, 7))

    combined_ped_states_np = np.concatenate(
        (background.crowd_states, background.route_states, single_ped_states_np[:, :6]),
    )
    _apply_forced_population_contract(
        combined_ped_states_np,
        spawn_config,
        apply_archetypes_to_forced_population,
    )
    taus = np.full((combined_ped_states_np.shape[0]), tau)
    ped_states = np.concatenate((combined_ped_states_np, np.expand_dims(taus, -1)), axis=-1)

    route_offset = background.crowd_states.shape[0]
    single_offset = route_offset + background.route_states.shape[0]
    return ped_states, route_offset, single_offset


def _create_state_views(
    ped_states: np.ndarray,
    tau: float,
    route_offset: int,
    single_offset: int,
    add_ego_state: bool,
) -> tuple[PedestrianStates, PedestrianStates, PedestrianStates]:
    """Create combined, crowd-only, and route-only pedestrian state views.

    Returns:
        The combined, crowd, and route state views consumed by behavior controllers.
    """
    if add_ego_state:
        # Create dummy ego state and inject it
        ego_state = np.array([0, 0, 0, 0, 0, 0, tau]).reshape(1, -1)
        new_ped_states = np.concatenate((ped_states, ego_state), axis=0)
        pysf_state = PedestrianStates(lambda: new_ped_states)
        crowd_pysf_state = PedestrianStates(lambda: new_ped_states[:route_offset])
        route_pysf_state = PedestrianStates(
            lambda: new_ped_states[route_offset:single_offset]
        )  # Exclude single and ego states
    else:
        pysf_state = PedestrianStates(lambda: ped_states)
        crowd_pysf_state = PedestrianStates(lambda: ped_states[:route_offset])
        route_pysf_state = PedestrianStates(lambda: ped_states[route_offset:single_offset])
    return pysf_state, crowd_pysf_state, route_pysf_state


def _create_groups_and_behaviors(
    pysf_state: PedestrianStates,
    crowd_pysf_state: PedestrianStates,
    route_pysf_state: PedestrianStates,
    background: _BackgroundPopulation,
    route_offset: int,
    prepared_obstacles: list[PreparedGeometry],
    spawn_config: PedSpawnConfig,
) -> tuple[PedestrianGroupings, list[PedestrianBehavior]]:
    """Build pedestrian groupings and the crowded-zone/route behavior controllers.

    ``prepared_obstacles`` are the spawn obstacles for route-start respawns (already
    inflated by the pedestrian radius in ``populate_simulation``).

    Returns:
        Combined group memberships plus crowd and route behavior controllers.
    """
    combined_groups = background.crowd_groups + [
        {ped_id + route_offset for ped_id in peds} for peds in background.route_groups
    ]
    groups = PedestrianGroupings(pysf_state)
    for ped_ids in combined_groups:
        groups.new_group(ped_ids)
    crowd_groupings = PedestrianGroupings(crowd_pysf_state)
    for ped_ids in background.crowd_groups:
        crowd_groupings.new_group(ped_ids)
    route_groupings = PedestrianGroupings(route_pysf_state)
    for ped_ids in background.route_groups:
        route_groupings.new_group(ped_ids)
    crowd_behavior = CrowdedZoneBehavior(
        crowd_groupings,
        background.zone_assignments,
        background.behavior_zones,
        obstacle_polygons=background.scatter_exclusions,
        rng=background.scatter_rng,
        goal_sample_max_attempts_per_point=1000 if background.synthesized else 20,
    )
    route_behavior = FollowRouteBehavior(
        route_groupings,
        background.route_assignments,
        background.initial_sections,
        obstacle_polygons=prepared_obstacles,
        reset_at_start=spawn_config.reset_follow_route_at_start,
        global_ped_offset=route_offset,
        rng=spawn_config.rng,
        guard_rng=spawn_config.rng.spawn(1)[0],
    )
    return groups, [crowd_behavior, route_behavior]


def _attach_single_pedestrian_behavior(
    ped_behaviors: list[PedestrianBehavior],
    pysf_state: PedestrianStates,
    groups: PedestrianGroupings,
    single_pedestrians: list,
    single_offset: int,
    time_step_s: float,
    single_ped_goal_threshold: float | None,
) -> None:
    """Register authored initial groups; unlabelled single pedestrians start alone."""
    authored_groups: dict[str, int] = {}
    for index, ped in enumerate(single_pedestrians):
        ped_id = single_offset + index
        label = ped.initial_group_id
        if label is not None and label in authored_groups:
            groups.add_to_group(ped_id, authored_groups[label])
        else:
            group_id = groups.new_group({ped_id})
            if label is not None:
                authored_groups[label] = group_id
    ped_behaviors.append(
        SinglePedestrianBehavior(
            pysf_state,
            groups,
            single_pedestrians,
            single_offset,
            time_step_s=time_step_s,
            goal_proximity_threshold=single_ped_goal_threshold,
        )
    )


def populate_simulation(  # noqa: PLR0913
    tau: float,
    spawn_config: PedSpawnConfig,
    ped_routes: list[GlobalRoute],
    ped_crowded_zones: list[Zone],
    obstacle_polygons: list[list[Vec2D]] | list[PreparedGeometry] | None = None,
    single_pedestrians: list | None = None,  # list[SinglePedestrianDefinition] - optional
    time_step_s: float = 0.1,
    single_ped_goal_threshold: float | None = None,
    add_ego_state: bool = False,
    map_bounds: tuple[float, float, float, float] | None = None,
    reserved_zones: list[Zone] | None = None,
    ped_radius: float = 0.4,
    reserved_zone_radius: float = 0.0,
    sampler_capture: SpawnSamplerCapture | None = None,
    robot_reaction_buffer: float = 0.0,
    crowd_spawn_reserved_zones: list[Zone] | None = None,
) -> tuple[PedestrianStates, PedestrianGroupings, list[PedestrianBehavior]]:
    """Orchestrate complete pedestrian population initialization for simulation.

    Merges route followers, crowded-zone groups, and single pedestrians into one
    population with consistent tau values, group memberships, and behavior controllers.

    Args:
        tau: Relaxation time (seconds) for all pedestrians in the simulation.
        spawn_config: Configuration for density, group sizes, and initial speed.
        ped_routes: GlobalRoute objects defining paths for route-following pedestrians.
        ped_crowded_zones: Zone geometries for crowded zone pedestrians.
        obstacle_polygons: Optional obstacle geometries to avoid during spawning.
        single_pedestrians: Optional SinglePedestrianDefinition objects for explicit goals.
        time_step_s: Simulation step time in seconds (used for wait behavior).
        single_ped_goal_threshold: Optional distance threshold for waypoint arrival.
        add_ego_state: If True, adds an ego-agent pedestrian state at the array end.
        map_bounds: Optional free-space bounds for geometry-less forced backgrounds.
        reserved_zones: Robot zones excluded from synthesized background placement.
        ped_radius: Pedestrian collision radius used by synthesized placement.
        reserved_zone_radius: Additional agent radius applied around reserved zones.
        sampler_capture: Optional per-episode sampler-decision record; sampler
            hooks and route-assignment recording run only when provided.
        crowd_spawn_reserved_zones: Robot spawn zones reserved for zoned crowds;
            defaults to reserved_zones for callers without separate zone roles.
        robot_reaction_buffer: Extra surface buffer around reserved robot zones for
            zoned crowd spawns and goals. Routes use actual-pose reset/respawn guards.

    Returns:
        Tuple (pysf_state, groups, ped_behaviors) with the merged state view,
        group memberships, and behavior controllers for crowd dynamics.
    """
    # fmt: off
    prepared_obstacles = prepare_obstacle_polygons(obstacle_polygons or [])
    spawn_obstacles = _footprint_obstacles(prepared_obstacles, ped_radius)
    single_pedestrians = single_pedestrians or []
    crowd_spawn_config, route_spawn_config, apply_archetypes_to_forced_population = (
        _spawn_configs_for_forced_population(
            spawn_config, ped_routes, ped_crowded_zones, single_pedestrians))
    forced_size = spawn_config.force_population_size
    background_size = None if forced_size is None else forced_size - len(single_pedestrians)
    synthesize_background = bool(
        background_size is not None and background_size > 0
        and not ped_crowded_zones and not ped_routes)
    if synthesize_background:
        background = _synthesize_background_population(
            crowd_spawn_config, prepared_obstacles, single_pedestrians, map_bounds,
            reserved_zones, ped_radius, reserved_zone_radius, int(background_size),
            capture=sampler_capture,
        )
    else:
        crowd_robot_exclusions = _scatter_exclusions(
            [], (reserved_zones if crowd_spawn_reserved_zones is None
                 else crowd_spawn_reserved_zones) or [], [], ped_radius,
            reserved_zone_radius + robot_reaction_buffer,
        )
        background = _spawn_zoned_background_population(
            crowd_spawn_config, route_spawn_config, ped_crowded_zones, ped_routes,
            prepared_obstacles, spawn_obstacles=spawn_obstacles, capture=sampler_capture,
            crowd_robot_exclusions=crowd_robot_exclusions,
        )
    ped_states, route_offset, single_offset = _merge_pedestrian_states(
        background, single_pedestrians, spawn_config, tau,
        apply_archetypes_to_forced_population,
    )
    pysf_state, crowd_pysf_state, route_pysf_state = _create_state_views(
        ped_states, tau, route_offset, single_offset, add_ego_state,
    )
    groups, ped_behaviors = _create_groups_and_behaviors(
        pysf_state, crowd_pysf_state, route_pysf_state, background, route_offset,
        spawn_obstacles, spawn_config,
    )
    if single_pedestrians:
        _attach_single_pedestrian_behavior(
            ped_behaviors, pysf_state, groups, single_pedestrians, single_offset,
            time_step_s, single_ped_goal_threshold,
        )
    if add_ego_state:
        groups.new_group({pysf_state.num_peds - 1})  # Add ego_ped to groups
    if sampler_capture is not None:
        _record_assigned_routes(sampler_capture, ped_behaviors)
    return pysf_state, groups, ped_behaviors
    # fmt: on


def _record_assigned_routes(
    capture: SpawnSamplerCapture, ped_behaviors: list[PedestrianBehavior]
) -> None:
    """Record per-group route assignments into the sampler capture object."""
    route_behaviors = [
        behavior for behavior in ped_behaviors if isinstance(behavior, FollowRouteBehavior)
    ]
    for behavior in route_behaviors:
        offset = int(getattr(behavior, "global_ped_offset", 0) or 0)
        for (group_index, route), section in zip(
            behavior.route_assignments.items(),
            behavior.initial_sections,
            strict=False,
        ):
            capture.assigned_routes.append(
                AssignedRoute(
                    group_index=int(group_index),
                    spawn_id=int(route.spawn_id),
                    goal_id=int(route.goal_id),
                    source_path_id=str(route.source_path_id or ""),
                    source_label=str(route.source_label or ""),
                    initial_section=int(section),
                    ped_offset=offset,
                    waypoints=tuple((float(x), float(y)) for x, y in route.waypoints),
                )
            )
