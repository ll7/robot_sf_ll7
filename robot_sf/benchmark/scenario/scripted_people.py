"""Checks on scripted people: where they come to rest and how they move without a reacting robot.

A script says where a person goes. It also decides where the person stands afterwards, and that
place lasts for the rest of the episode. :func:`robot_way_findings` lists every person who ends less
than :data:`FREE_GAP_M` beside the robot's way. A scene whose purpose is a person in the way names
that person under ``metadata.robot_way`` with the reason. The suite in
``tests/benchmark/test_scripted_people.py`` holds every release scenario to this rule.

:func:`walk_script` plays a scene with a robot that drives its route and that nobody reacts to. The
result is the script as authored, triggers included.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import shapely
from shapely.geometry import LineString, Point
from shapely.ops import unary_union

from robot_sf.benchmark.scenario.footway_encounter import prepare_encounter

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    from shapely.geometry.base import BaseGeometry

#: Free space between a resting person and a robot on its route below which the person is in the way.
FREE_GAP_M = 0.5
#: Gap to a wall or a person below which a speed change can come from contact.
TOUCH_GAP_M = 0.01
#: How long everybody has to stand still before a script counts as over.
SETTLED_S = 3.0
#: Where people stand who must not disturb a walk, 20 m apart. Out of reach within an episode.
FAR_AWAY_M = 2000.0
#: Roles whose place follows the robot, so the script names no resting place.
_ROBOT_RELATIVE_ROLES = frozenset({"follow", "accompany"})


def robot_way(world: Any) -> BaseGeometry:
    """Return the route lines of the robot.

    The start area is not part of the way: people who walk toward the robot may end behind it.
    """
    return unary_union([LineString(route.waypoints) for route in world.robot_routes])


def resting_places(world: Any, metadata: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Return where each scripted person stands once the script is over.

    People who wait from the start until the end keep their start. A person who joins a group stands
    with it, so the group's centre stands in for the place. A person whom an event turns back ends at the
    exit of that event, or at the start when the scene names no exit.

    Returns:
        Mapping from ``stand_<id>``, ``end_<id>`` or ``return_<id>`` to a point.
    """
    event = (metadata or {}).get("encounter") or {}
    people = {person.id: person for person in world.single_pedestrians}
    places: dict[str, Any] = {}
    for person in people.values():
        if person.role in _ROBOT_RELATIVE_ROLES:
            continue
        target = person.trajectory[-1] if person.trajectory else person.goal
        if person.role == "join":
            host = people.get(person.role_target_id)
            members = [
                other.start
                for other in people.values()
                if host is not None
                and other.id != person.id
                and other.initial_group_id == host.initial_group_id
            ]
            if members:
                places[f"end_{person.id}"] = tuple(np.mean(members, axis=0).tolist())
        elif person.role == "wait" or target is None:
            if person.role != "lead":
                places[f"stand_{person.id}"] = person.start
        else:
            places[f"end_{person.id}"] = target
        if event.get("enabled") and event.get("actor") == person.id:
            if event.get("action") == "turn_back":
                places[f"return_{person.id}"] = (event.get("exit") or [person.start])[-1]
    return places


def robot_way_findings(
    world: Any, *, robot_radius: float, ped_radius: float, metadata: Mapping[str, Any] | None = None
) -> list[dict[str, Any]]:
    """List the people who end less than :data:`FREE_GAP_M` beside a robot on its way.

    Returns:
        One entry per person with the subject, the point and the free gap in metres.
    """
    way = robot_way(world)
    findings = []
    for subject, place in resting_places(world, metadata).items():
        gap = way.distance(Point(place)) - robot_radius - ped_radius
        if gap < FREE_GAP_M - 1e-9:
            findings.append({"subject": subject, "place": tuple(place), "gap_m": gap})
    return findings


@dataclass(frozen=True)
class ScriptedWalk:
    """The authored motion of a scene: people, and a robot that nobody reacts to."""

    names: tuple[str, ...]
    positions: np.ndarray
    velocities: np.ndarray
    robot: np.ndarray
    touching: np.ndarray
    """Whether a person touches a wall or another person, per frame and person."""
    dt: float


def _touching(world: Any, positions: np.ndarray, radius: float) -> np.ndarray:
    """Return whether each person touches a wall or another person, per frame."""
    from robot_sf.training.authored_pose_check import _obstacle_geometry  # noqa: PLC0415

    gaps = shapely.distance(_obstacle_geometry(world), shapely.points(positions)) - radius
    if positions.shape[1] > 1:
        pairs = np.linalg.norm(positions[:, :, None] - positions[:, None], axis=-1)
        pairs[:, *np.diag_indices(positions.shape[1])] = np.inf
        gaps = np.minimum(gaps, pairs.min(axis=2) - 2 * radius)
    return gaps < TOUCH_GAP_M


def wall_impacts(
    walk: ScriptedWalk, world: Any, *, ped_radius: float, braking_m_s2: float
) -> list[dict[str, Any]]:
    """List the people whom the script leads into a wall.

    A person who leans against a wall or slides along it is fine. A wall that takes more speed
    in one step than the person could brake away in that step has been run into.

    Returns:
        The hardest impact per person: name, time, place and the speed the wall took in m/s.
    """
    from robot_sf.training.authored_pose_check import _obstacle_geometry  # noqa: PLC0415

    walls = _obstacle_geometry(world)
    points = shapely.points(walk.positions)
    nearest = shapely.get_coordinates(
        shapely.get_point(shapely.shortest_line(walls, points), 0)
    ).reshape(walk.positions.shape)
    away = walk.positions - nearest
    distance = np.linalg.norm(away, axis=-1)
    towards = -np.sum(walk.velocities * away / distance[..., None], axis=-1)
    taken = towards[:-1] - np.maximum(towards[1:], 0.0)
    taken[distance[1:] - ped_radius >= TOUCH_GAP_M] = 0.0
    impacts = []
    for index, name in enumerate(walk.names):
        step = int(taken[:, index].argmax())
        if taken[step, index] > braking_m_s2 * walk.dt:
            impacts.append(
                {
                    "person": name,
                    "time_s": (step + 1) * walk.dt,
                    "place": tuple(walk.positions[step + 1, index].tolist()),
                    "speed_m_s": float(taken[step, index]),
                }
            )
    return impacts


def walk_script(
    scenario: dict[str, Any],
    *,
    scenario_path: Path,
    seed: int = 1001,
    steps: int | None = None,
    crowd: bool = False,
    only: str | None = None,
) -> ScriptedWalk:
    """Play the script of a scene with a robot that drives its route and disturbs nobody.

    The robot starts at the first route point, accelerates to its top speed and leaves the map at
    the end of the route. People do not react to it, but approach triggers see it. The play ends
    once the robot has left and everybody has stood still for :data:`SETTLED_S`. With ``crowd`` the
    route crowd of the scene walks among them. It is left out otherwise. ``only`` names one person
    who walks the same script alone: everybody else stands far outside the map.

    Returns:
        Frames from the reset on, scripted people only.
    """
    from robot_sf.sim.simulator import init_simulators  # noqa: PLC0415
    from robot_sf.training.scenario_loader import (  # noqa: PLC0415
        build_robot_config_from_scenario,
    )

    runtime, _ = prepare_encounter(scenario, seed)
    settings = runtime.get("simulation_config") or {}
    # The campaign runner derives the crowd from the start of the episode in the same way.
    people = {"route_spawn_seed": seed, **settings} if crowd else {**settings, "ped_density": 0.0}
    runtime = {**runtime, "simulation_config": people}
    config = build_robot_config_from_scenario(runtime, scenario_path=scenario_path)
    config.sim_config.prf_config.is_active = False
    config.sim_config.pedestrian_seed = seed
    (world,) = config.map_pool.map_defs.values()
    simulator = init_simulators(config, world, random_start_pos=False)[0]
    dt = float(config.sim_config.time_per_step_in_secs)
    top, gain = config.robot_config.max_linear_speed, config.robot_config.max_linear_accel
    route = LineString(world.robot_routes[0].waypoints)
    peds, names = simulator.pysf_sim.peds, [person.id for person in world.single_pedestrians]
    rows = slice(peds.size() - len(names), None)
    if only is not None:
        # Moved after the start, so that the person keeps the drawn speed.
        others = np.delete(np.arange(peds.size()), rows.start + names.index(only))
        peds.state[others, 0] = FAR_AWAY_M + np.arange(len(others)) * 20.0
    positions, velocities, robot = [], [], []
    speed = travelled = still = 0.0
    for _ in range(steps or int(config.sim_config.max_sim_steps)):
        gone = travelled >= route.length
        here = Point(-1e3, -1e3) if gone else route.interpolate(travelled)
        ahead = route.interpolate(travelled + 1e-3)
        heading = float(np.arctan2(ahead.y - here.y, ahead.x - here.x))
        simulator.robots[0].state.pose = ((here.x, here.y), heading)
        # The contact solver treats a robot at rest as a fixed body, so this one never rests.
        simulator.robots[0].state.velocity = (max(speed, 0.1), 0.0)
        positions.append(np.array(peds.pos()[rows], dtype=float))
        velocities.append(np.array(peds.vel()[rows], dtype=float))
        robot.append((here.x, here.y))
        still = still + dt if gone and np.abs(velocities[-1]).max(initial=0.0) < 0.02 else 0.0
        if steps is None and still >= SETTLED_S:
            break
        simulator.step_once([(0.0, 0.0)])
        speed = min(top, speed + gain * dt)
        travelled += speed * dt
    places = np.asarray(positions)
    touching = _touching(world, places, float(config.sim_config.ped_radius))
    return ScriptedWalk(
        tuple(names), places, np.asarray(velocities), np.asarray(robot), touching, dt
    )
