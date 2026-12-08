"""Pedestrian desired speed, speed cap and initial speed for 0.2.0 (#10526, #10640, #10644).

Release 0.0.8 used one array for two jobs: ``max_speed_multiplier`` (1.3) times the
spawn speed was both the desired speed of the goal force and the hard speed cap.
The foundation model keeps three separate values per pedestrian:

- desired speed ``v0``: the authored ``speed_m_s`` of a scripted actor, otherwise the
  population value (uniform 1.3 m/s, or a spread draw for a background walker);
- speed cap ``v_max = SPEED_CAP_FACTOR * v0``;
- initial speed: ``v0`` toward the first target for walkers, ``0`` for waiting roles.

The values and their sources are listed in ``docs/release/0.2.0/pedestrian_speed_model.md``.
"""

from __future__ import annotations

import zlib
from dataclasses import dataclass
from math import hypot
from typing import TYPE_CHECKING, Any

import numpy as np

from robot_sf.sim.pedestrian_speed_tiers import PED_SPEED_TIER_HIGH

if TYPE_CHECKING:
    from collections.abc import Sequence

    from robot_sf.nav.map_config import MapDefinition, SinglePedestrianDefinition

#: Frozen 0.0.8 path: desired speed = cap = ``peds_speed_mult`` x spawn speed.
LEGACY_SPEED_MODEL = "legacy_spawn_coupled_v1"
#: 0.2.0 path: separate desired speed, cap and initial speed.
FOUNDATION_SPEED_MODEL = "foundation_v0_cap_v1"
PEDESTRIAN_SPEED_MODELS = frozenset({LEGACY_SPEED_MODEL, FOUNDATION_SPEED_MODEL})

#: Main arm: every ordinary walker gets the population desired speed.
UNIFORM_SPEED_ARM = "uniform_v1"
#: Existing option: background walkers use clipped normal draws.
SPREAD_SPEED_ARM = "spread_normal_v1"
#: 0.2.0 spread treatment: redraw normal proposals outside the declared bounds.
TRUNCATED_SPREAD_SPEED_ARM = "spread_truncnormal_v1"
SPREAD_SPEED_ARMS = frozenset({SPREAD_SPEED_ARM, TRUNCATED_SPREAD_SPEED_ARM})
PEDESTRIAN_SPEED_ARMS = SPREAD_SPEED_ARMS | {UNIFORM_SPEED_ARM}

#: Desired speed of ordinary walkers (m/s); author decision 2026-12-07 on #10526.
FOUNDATION_WALKER_DESIRED_SPEED_M_S = 1.3
#: Cap factor: "Speeds were limited to v_max = 1.3 v0" (Helbing and Molnar 1995,
#: Sec. IV; arXiv cond-mat/9805244v1, p. 7).
SPEED_CAP_FACTOR = 1.3
#: The clipped option keeps its original parameters.
SPREAD_MEAN_M_S = 1.30
SPREAD_SD_M_S = 0.20
SPREAD_LOW_M_S = 0.8
SPREAD_HIGH_M_S = 1.8
#: Weidmann (1993), §3.3, supplies the SD. The campaign truncates at ±2.5 SD.
TRUNCATED_SPREAD_SD_M_S = 0.26
TRUNCATED_SPREAD_LOW_M_S = 0.65
TRUNCATED_SPREAD_HIGH_M_S = 1.95
#: Name of the random stream for the spread draws. It is derived from the
#: pedestrian desired-speed seed and this name, and consumes no other stream.
SPREAD_STREAM_NAME = "pedestrian_desired_speed_spread_v1"
_SPREAD_STREAM_KEY = zlib.crc32(SPREAD_STREAM_NAME.encode("ascii"))
#: Surface margin of the start guard (m); equals ``spawn_clearance.SPAWN_CLEARANCE_MARGIN_M``.
SPAWN_CLEARANCE_MARGIN_M = 0.1
#: Seconds of pedestrian travel reserved between a start and the robot (as in 0.0.8).
SPAWN_REACTION_TIME_S = 1.0


def nominal_speed_cap(population_desired_speed: float) -> float:
    """Return the cap of an ordinary walker at the population desired speed.

    Generated spawns use this value for their clearance reserve in both arms, so
    the spread draws cannot change where a generated pedestrian starts.

    Returns:
        The nominal speed cap in m/s.
    """
    return SPEED_CAP_FACTOR * float(population_desired_speed)


def spread_stream(desired_speed_seed: int) -> np.random.Generator:
    """Return the named, seeded generator for the spread arm.

    Returns:
        A generator independent of every other pedestrian stream.
    """
    sequence = np.random.SeedSequence(int(desired_speed_seed), spawn_key=(_SPREAD_STREAM_KEY,))
    return np.random.default_rng(sequence)


def draw_spread_speeds(count: int, desired_speed_seed: int) -> np.ndarray:
    """Draw ``count`` desired speeds for the clipped spread arm.

    Returns:
        Desired speeds in m/s, clipped to the register bounds.
    """
    if count <= 0:
        return np.zeros((0,), dtype=float)
    draws = spread_stream(desired_speed_seed).normal(SPREAD_MEAN_M_S, SPREAD_SD_M_S, size=count)
    return np.clip(draws, SPREAD_LOW_M_S, SPREAD_HIGH_M_S)


def _draw_truncated_spread_speeds(count: int, desired_speed_seed: int) -> np.ndarray:
    """Fill row slots in order with in-range proposals from the named stream.

    Returns:
        One accepted desired speed in m/s per row.
    """
    rng = spread_stream(desired_speed_seed)
    draws = np.empty(count, dtype=float)
    filled = 0
    while filled < count:
        proposals = rng.normal(SPREAD_MEAN_M_S, TRUNCATED_SPREAD_SD_M_S, size=count - filled)
        accepted = proposals[
            (TRUNCATED_SPREAD_LOW_M_S <= proposals) & (proposals <= TRUNCATED_SPREAD_HIGH_M_S)
        ]
        end = filled + len(accepted)
        draws[filled:end] = accepted
        filled = end
    return draws


def is_waiting_actor(ped: SinglePedestrianDefinition) -> bool:
    """Return whether a scripted actor starts at rest.

    Waiting roles, static actors without a goal or trajectory and actors with a
    start delay stand still at reset. Robot-relative roles without a goal or
    trajectory have no first target at construction and also start at rest.

    Returns:
        True when the actor's initial speed is zero.
    """
    if ped.role == "wait" or float(ped.start_delay_s) > 0.0:
        return True
    return ped.goal is None and not ped.trajectory


def _uses_speed_spread(ped: SinglePedestrianDefinition) -> bool:
    """Return whether an individual pedestrian can use the background speed draw."""
    return (
        ped.speed_m_s is None
        and ped.role is None
        and ped.metadata.get("preserve_authored_speed") is not True
    )


@dataclass(frozen=True)
class PedestrianSpeedAssignment:
    """Per-pedestrian desired speed, cap and initial speed for one population."""

    desired_speeds: np.ndarray
    speed_caps: np.ndarray
    initial_speeds: np.ndarray
    sources: tuple[str, ...]
    arm: str
    population_desired_speed: float
    spread_draws: np.ndarray | None

    def record(self) -> dict[str, Any]:
        """Return the JSON-safe per-pedestrian record stored with each episode.

        Returns:
            Arm, stream, register values and one entry per pedestrian row.
        """
        return {
            "model": FOUNDATION_SPEED_MODEL,
            "arm": self.arm,
            "population_desired_speed_m_s": float(self.population_desired_speed),
            "speed_cap_factor": SPEED_CAP_FACTOR,
            "spread_stream": SPREAD_STREAM_NAME if self.arm in SPREAD_SPEED_ARMS else None,
            "per_agent_desired_speeds_m_s": self.desired_speeds.tolist(),
            "per_agent_speed_caps_m_s": self.speed_caps.tolist(),
            "per_agent_initial_speeds_m_s": self.initial_speeds.tolist(),
            "per_agent_speed_sources": list(self.sources),
            "per_agent_spread_draws_m_s": None
            if self.spread_draws is None
            else self.spread_draws.tolist(),
        }


def assign_foundation_speeds(  # noqa: C901
    *,
    num_peds: int,
    single_offset: int,
    single_pedestrians: Sequence[SinglePedestrianDefinition],
    population_desired_speed: float,
    population_desired_speeds: np.ndarray | None,
    arm: str,
    desired_speed_seed: int,
) -> PedestrianSpeedAssignment:
    """Resolve desired speed, cap and initial speed for every pedestrian row.

    Args:
        num_peds: Number of pedestrian rows.
        single_offset: Row of the first scripted actor.
        single_pedestrians: Scripted actor definitions in row order.
        population_desired_speed: Desired speed of an ordinary walker (m/s).
        population_desired_speeds: Optional per-row population speeds from a
            configured distribution (``desired_speed_std > 0``); ``None`` gives
            every ordinary walker ``population_desired_speed``.
        arm: ``uniform_v1``, ``spread_normal_v1`` or ``spread_truncnormal_v1``.
        desired_speed_seed: Seed of the pedestrian desired-speed stream.

    Returns:
        The per-row assignment. Authored ``speed_m_s`` values are kept as ``v0``.

    Raises:
        ValueError: For an unknown arm or inconsistent inputs.
    """
    if arm not in PEDESTRIAN_SPEED_ARMS:
        raise ValueError(f"unknown pedestrian speed arm {arm!r}")
    if not np.isfinite(population_desired_speed) or population_desired_speed <= 0:
        raise ValueError("population desired speed must be finite and positive")
    if single_offset + len(single_pedestrians) != num_peds:
        raise ValueError("scripted actors must occupy the last pedestrian rows")
    if population_desired_speeds is not None:
        desired = np.array(population_desired_speeds, dtype=float, copy=True)
        if desired.shape != (num_peds,):
            raise ValueError("population desired speeds must have one value per row")
        sources = ["population_distribution"] * num_peds
    else:
        desired = np.full(num_peds, float(population_desired_speed), dtype=float)
        sources = ["population_uniform"] * num_peds
    spread_draws = None
    if arm in SPREAD_SPEED_ARMS:
        if population_desired_speeds is not None:
            raise ValueError("the spread arm requires desired_speed_std 0 for ordinary walkers")
        # Keep one draw slot per row, including unused slots for scripted actors.
        draw_speeds = (
            _draw_truncated_spread_speeds
            if arm == TRUNCATED_SPREAD_SPEED_ARM
            else draw_spread_speeds
        )
        spread_draws = draw_speeds(num_peds, desired_speed_seed)
        desired[:single_offset] = spread_draws[:single_offset]
        sources[:single_offset] = ["spread_draw"] * single_offset
    for index, ped in enumerate(single_pedestrians):
        row = single_offset + index
        if ped.speed_m_s is not None:
            speed = float(ped.speed_m_s)
            if not np.isfinite(speed) or speed <= 0:
                raise ValueError(f"scripted actor {ped.id!r} has a non-positive speed_m_s")
            desired[row] = speed
            sources[row] = "authored_speed_m_s"
        elif spread_draws is not None and _uses_speed_spread(ped):
            desired[row] = spread_draws[row]
            sources[row] = "spread_draw"
    caps = SPEED_CAP_FACTOR * desired
    initial = desired.copy()
    for index, ped in enumerate(single_pedestrians):
        if is_waiting_actor(ped):
            initial[single_offset + index] = 0.0
    return PedestrianSpeedAssignment(
        desired_speeds=desired,
        speed_caps=caps,
        initial_speeds=initial,
        sources=tuple(sources),
        arm=arm,
        population_desired_speed=float(population_desired_speed),
        spread_draws=spread_draws,
    )


def apply_initial_velocities(
    states: np.ndarray,
    assignment: PedestrianSpeedAssignment,
    *,
    single_offset: int,
) -> np.ndarray:
    """Set each row's initial velocity in place and measure the resulting speeds.

    Generated walkers keep their spawn heading (toward their first route or
    crowd goal) at their desired speed. Scripted walkers head to their first
    active target resolved by the behavior controller. Waiting actors start at rest.

    Returns:
        The speed of each initialized velocity vector.
    """
    velocities = states[:, 2:4]
    speeds = np.linalg.norm(velocities, axis=1)
    for row in range(single_offset):
        if speeds[row] > 0.0:
            velocities[row] = velocities[row] / speeds[row] * assignment.initial_speeds[row]
        else:
            velocities[row] = 0.0
    for row in range(single_offset, len(states)):
        speed = float(assignment.initial_speeds[row])
        dx, dy = states[row, 4:6] - states[row, :2]
        length = hypot(dx, dy)
        velocities[row] = (
            (0.0, 0.0) if length <= 1e-12 else (dx / length * speed, dy / length * speed)
        )
    return np.linalg.norm(velocities, axis=1)


def authored_speed_cap(
    ped: SinglePedestrianDefinition,
    population_desired_speed: float,
    *,
    arm: str = UNIFORM_SPEED_ARM,
    population_desired_speed_std: float | None = None,
) -> tuple[float, str]:
    """Return the cap used for a scripted actor's start clearance and its source.

    An authored speed gives the actor's own cap. Actors with a sampled speed
    use the sampler's upper bound so clearance is independent of the seed.

    Returns:
        The cap in m/s and a short source label.
    """
    if ped.speed_m_s is not None:
        return SPEED_CAP_FACTOR * float(ped.speed_m_s), "authored_speed_m_s"
    if arm in SPREAD_SPEED_ARMS and _uses_speed_spread(ped):
        upper_bound = (
            TRUNCATED_SPREAD_HIGH_M_S if arm == TRUNCATED_SPREAD_SPEED_ARM else SPREAD_HIGH_M_S
        )
        return SPEED_CAP_FACTOR * upper_bound, "spread_upper_bound"
    if population_desired_speed_std:
        return SPEED_CAP_FACTOR * PED_SPEED_TIER_HIGH, "population_upper_bound"
    return nominal_speed_cap(population_desired_speed), "population_nominal"


class AuthoredSpawnClearanceError(ValueError):
    """An authored pedestrian start lies inside the robot start clearance (#10644)."""


@dataclass(frozen=True)
class AuthoredClearanceViolation:
    """One scripted actor whose authored start is too close to a possible robot start."""

    actor_id: str
    start: tuple[float, float]
    distance_m: float
    required_m: float
    cap_m_s: float

    def describe(self) -> str:
        """Return a one-line description for error messages.

        Returns:
            Actor, start, distance and required distance.
        """
        return (
            f"actor {self.actor_id!r} at ({self.start[0]:.2f}, {self.start[1]:.2f}): "
            f"{self.distance_m:.2f} m from the nearest possible robot start centre, "
            f"needs {self.required_m:.2f} m (robot radius + pedestrian radius + "
            f"{SPAWN_CLEARANCE_MARGIN_M} m + {SPAWN_REACTION_TIME_S} s x cap {self.cap_m_s:.2f} m/s)"
        )


def _robot_start_region(map_def: MapDefinition, robot_radius: float):
    """Return the set of centres where the robot can start, as one geometry.

    Returns:
        The route spawn zones minus obstacles and the footprint's wall clearance.
    """
    from shapely.geometry import Polygon  # noqa: PLC0415
    from shapely.ops import unary_union  # noqa: PLC0415

    from robot_sf.common.types import TriangleZone  # noqa: PLC0415
    from robot_sf.nav.navigation import get_prepared_obstacles  # noqa: PLC0415
    from robot_sf.nav.spawn_clearance import robot_start_exclusions  # noqa: PLC0415

    if getattr(map_def, "_sample_positions_globally", False):
        # Global sampling draws the robot start anywhere in the map's free space.
        x_min, x_max, y_min, y_max = map_def.get_map_bounds()
        zones = [((x_min, y_max), (x_min, y_min), (x_max, y_min))]
    else:
        zones = [route.spawn_zone for route in map_def.robot_routes] or list(
            map_def.robot_spawn_zones
        )
    polygons = []
    for zone in zones:
        a, b, c = (np.asarray(point, dtype=float) for point in zone)
        corners = [a, b, c] if isinstance(zone, TriangleZone) else [a, b, c, a + (c - b)]
        polygons.append(Polygon([tuple(point) for point in corners]))
    region = unary_union(polygons)
    blocked = [prepared.context for prepared in get_prepared_obstacles(map_def)]
    blocked.extend(
        prepared.context for prepared in robot_start_exclusions(map_def, float(robot_radius))
    )
    if blocked:
        region = region.difference(unary_union(blocked))
    return region


def authored_spawn_clearance_violations(
    map_def: MapDefinition,
    *,
    robot_radius: float,
    ped_radius: float,
    population_desired_speed: float,
    arm: str = UNIFORM_SPEED_ARM,
    population_desired_speed_std: float | None = None,
) -> list[AuthoredClearanceViolation]:
    """Check every authored start against every possible robot start.

    The robot starts anywhere in its route spawn zones, minus walls and the wall
    clearance of its footprint. An authored start passes when its distance to that
    whole region is at least robot radius + pedestrian radius + 0.1 m + 1 s at
    the upper bound on the actor's cap.

    Returns:
        One entry per violating actor; empty when all authored starts pass.
    """
    actors = list(map_def.single_pedestrians or ())
    if not actors:
        return []
    from shapely.geometry import Point  # noqa: PLC0415

    region = _robot_start_region(map_def, robot_radius)
    if region.is_empty:
        return []
    violations = []
    for ped in actors:
        cap, _source = authored_speed_cap(
            ped,
            population_desired_speed,
            arm=arm,
            population_desired_speed_std=population_desired_speed_std,
        )
        required = (
            float(robot_radius)
            + float(ped_radius)
            + SPAWN_CLEARANCE_MARGIN_M
            + SPAWN_REACTION_TIME_S * cap
        )
        start = (float(ped.start[0]), float(ped.start[1]))
        distance = float(region.distance(Point(start)))
        if distance < required:
            violations.append(
                AuthoredClearanceViolation(
                    actor_id=str(ped.id),
                    start=start,
                    distance_m=distance,
                    required_m=required,
                    cap_m_s=cap,
                )
            )
    return violations


def certify_authored_spawn_clearance(
    map_def: MapDefinition,
    *,
    scenario_id: str,
    robot_radius: float,
    ped_radius: float,
    population_desired_speed: float,
    arm: str = UNIFORM_SPEED_ARM,
    population_desired_speed_std: float | None = None,
) -> None:
    """Fail closed when an authored start violates the robot start clearance.

    Raises:
        AuthoredSpawnClearanceError: Naming the scenario and every violating actor.
    """
    violations = authored_spawn_clearance_violations(
        map_def,
        robot_radius=robot_radius,
        ped_radius=ped_radius,
        population_desired_speed=population_desired_speed,
        arm=arm,
        population_desired_speed_std=population_desired_speed_std,
    )
    if violations:
        details = "; ".join(violation.describe() for violation in violations)
        raise AuthoredSpawnClearanceError(
            f"scenario {scenario_id!r}: authored pedestrian start violates the robot start "
            f"clearance and is not moved (#10644): {details}. Move the authored start or the "
            "robot spawn zone in the scenario."
        )
