"""Seeded encounter setup and measurements for opt-in footway scenarios."""

from __future__ import annotations

from copy import deepcopy
from itertools import pairwise
from math import hypot
from random import Random
from typing import TYPE_CHECKING, Any

import numpy as np

from robot_sf.robot.actuation_envelope import stopping_distance

if TYPE_CHECKING:
    from collections.abc import Mapping

    from robot_sf.gym_env.unified_config import RobotSimulationConfig


def prepare_encounter(
    scenario: dict[str, Any],
    seed: int,
) -> tuple[dict[str, Any], dict[str, float] | None]:
    """Resolve the paired nuisance draws without changing the authored scenario identity.

    Returns:
        Runtime scenario and its nuisance draws, or the original scenario and None.
    """
    contract = scenario.get("metadata", {}).get("encounter")
    if contract is None:
        return scenario, None

    rng = Random(seed)
    variation = {
        "start_offset_m": rng.uniform(-0.06, 0.06),
        "speed_offset_m_s": rng.uniform(-0.08, 0.08),
        "trigger_jitter_s": rng.uniform(-0.06, 0.06),
    }
    resolved = deepcopy(scenario)
    actor = next(ped for ped in resolved["single_pedestrians"] if ped["id"] == contract["actor"])
    if contract["action"] == "release":
        axis = 1
        actor["trajectory"][0][axis] += variation["start_offset_m"]
    else:
        axis = 0
    actor["start"][axis] += variation["start_offset_m"]
    actor["speed_m_s"] += variation["speed_offset_m_s"]
    if contract["enabled"]:
        planned_speed = float(scenario["robot_config"]["max_linear_speed"])
        headway = float(contract["headway_s"]) + variation["trigger_jitter_s"]
        action = {
            "action": contract["action"],
            "headway_s": headway,
            "planned_speed_m_s": planned_speed,
            "contact_distance_m": scenario["robot_config"]["radius"]
            + scenario["simulation_config"]["ped_radius"],
        }
        actor["metadata"]["approach_event"] = action
        if contract["action"] == "release":
            _, y = actor["hold_ref_point"]
            distance = planned_speed * (headway + contract["cue_lead_s"])
            actor["hold_until_robot_within_m"] = hypot(distance, y - contract["route_y"])
            action["preceding_actor"] = contract.get("preceding_actor")
            action["clear_y"] = contract.get("clear_y")
            action["linger"] = contract.get("linger")
        elif contract["action"] == "stop":
            action["stop_deceleration_m_s2"] = contract["stop_deceleration_m_s2"]
        elif contract["action"] == "turn_back":
            action["exit"] = contract.get("exit")
    return resolved, variation


def validate_encounter_layout(config: RobotSimulationConfig, contract: Mapping[str, Any]) -> None:
    """Check that the resolved layout supports the authored encounter axes and clock.

    Raises:
        ValueError: If the opt-in geometry or actor timing cannot use this trigger.
    """
    if not contract["enabled"]:
        return
    maps = config.map_pool.map_defs
    if len(maps) != 1:
        raise ValueError("A footway encounter requires one resolved map")
    map_def = next(iter(maps.values()))
    if not map_def.robot_routes or any(
        len(route.waypoints) < 2
        or any(end[0] <= start[0] or end[1] != start[1] for start, end in route.sections)
        for route in map_def.robot_routes
    ):
        raise ValueError("A footway encounter requires a straight robot route in increasing x")

    actors = {ped.id: ped for ped in map_def.single_pedestrians}
    actor = actors[contract["actor"]]
    path = actor.trajectory
    # A released actor crosses the robot's way at waypoint 1. A stop after that leaves the event alone.
    free_from = 2 if contract["action"] == "release" else float("inf")
    waits = any(rule.waypoint_index < free_from for rule in actor.wait_at or [])
    if not path or actor.start_delay_s or waits or actor.role:
        raise ValueError("An encounter actor must follow its trajectory from reset")
    if contract["action"] != "release":
        if any(end[0] <= start[0] for start, end in pairwise([actor.start, *path])):
            raise ValueError("A moving encounter actor must walk in increasing x before the event")
        return

    _validate_release(actors, actor, contract)


def _validate_release(actors: Mapping[str, Any], actor: Any, contract: Mapping[str, Any]) -> None:
    """Check the hold, the pause after the crossing and the order of two released walkers.

    Raises:
        ValueError: If the actor cannot hold at reset, or a pause or a first walker is misplaced.
    """
    path = actor.trajectory
    if len(path) < 2 or actor.start != path[0] or actor.hold_ref_point != path[1]:
        raise ValueError("A released encounter actor must hold at reset")
    linger = contract.get("linger")
    if linger is not None and not 2 <= linger["waypoint_index"] < len(path) - 1:
        raise ValueError("A released actor lingers after the crossing and before its last waypoint")
    if linger is not None and any(
        rule.wait_s > 0 and rule.waypoint_index == linger["waypoint_index"]
        for rule in actor.wait_at or []
    ):
        raise ValueError(
            "Only the encounter times the pause after the crossing. A wait ends it early"
        )
    preceding_id = contract.get("preceding_actor")
    if preceding_id is not None:
        preceding = actors[preceding_id]
        preceding_path = preceding.trajectory
        clear_y = contract["clear_y"]
        if not preceding_path or not preceding.start[1] > clear_y > preceding_path[-1][1]:
            raise ValueError("The first pedestrian must clear toward decreasing y")


def measure_encounter(
    contract: Mapping[str, Any],
    observation: Mapping[str, Any],
    *,
    variation: dict[str, float],
    loop: Any,
    metrics: Mapping[str, Any],
    dt: float,
    contact_distance: float,
) -> dict[str, Any]:
    """Summarize measured motion and the ideal constant-deceleration stopping demand.

    Returns:
        JSON-safe receipt with explicit null values when an event or contact is absent.
    """
    reason = observation.get("reason")
    contact = loop.first_pedestrian_contact or {}
    receipt = {
        "family": contract["family"],
        "enabled": contract["enabled"],
        "nominal_headway_s": contract["headway_s"],
        "variation": variation,
        "trigger_fired": False,
        "trigger_reason": reason,
        "trigger_step": None,
        "trigger_time_s": None,
        "first_visible_time_s": None,
        "impact_speed_m_s": contact.get("robot_speed_at_contact_m_s"),
        "minimum_distance_m": metrics["min_distance"],
        "required_deceleration_m_s2": None,
        "response": "none",
    }
    if reason != "robot_proximity":
        return receipt

    start = int(observation["step"])
    slot = int(observation["slot"])
    receipt.update(trigger_fired=True, trigger_step=start, trigger_time_s=start * dt)

    # Behavior executes before the physics update. Index zero is the reset frame.
    positions = np.asarray([loop.initial_robot_pos, *loop.robot_positions])
    speeds = np.abs(np.asarray([0.0, *loop.robot_forward_speeds]))
    headings = [loop.initial_robot_heading, *loop.robot_headings]
    cue = start
    if contract["action"] == "release":
        visible = next(
            (
                index + 1
                for index, mask in enumerate(loop.visibility_trace)
                if mask is not None and slot < len(mask) and bool(mask[slot])
            ),
            None,
        )
        receipt["first_visible_time_s"] = visible * dt if visible is not None else None
        if visible is None:
            return receipt
        cue = max(start, visible)

    if contract["action"] == "release":
        conflict_x = float(contract["conflict_x"])
    else:
        pedestrians = [loop.initial_ped_positions, *loop.ped_positions]
        conflict_x = float(pedestrians[cue][slot][0])
    available = conflict_x - float(positions[cue, 0]) - contact_distance
    if available > 0.0:
        receipt["required_deceleration_m_s2"] = (
            stopping_distance(float(speeds[cue]), 1.0) / available
        )

    end = min(cue + round((float(contract["headway_s"]) + 0.5) / dt), len(speeds) - 1)
    for event in loop.collision_events:
        step = round(float(event["collision_time"]) / dt)
        if cue <= step <= end:
            end = step
    receipt["response"] = classify_response(
        positions[cue : end + 1], speeds[cue : end + 1], headings[cue]
    )
    return receipt


def classify_response(positions: np.ndarray, speeds: np.ndarray, heading: float) -> str:
    """Classify measured braking and lateral evasion relative to the cue frame.

    Returns:
        One of brake, evade, both, or none.
    """
    normal = np.array([-np.sin(heading), np.cos(heading)])
    lateral = (positions - positions[0]) @ normal
    brake = float(speeds[0] - speeds.min()) >= 0.25
    evade = float(np.abs(lateral).max()) >= 0.20
    if brake and evade:
        return "both"
    if brake:
        return "brake"
    return "evade" if evade else "none"
