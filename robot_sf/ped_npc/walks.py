"""Where each person of a running simulation is going."""

from __future__ import annotations

from typing import Any


def people_of(simulator: Any) -> list[dict[str, Any]]:
    """Return for each person what decides where they walk."""
    people = [{"walks": "random targets"} for _ in simulator.ped_pos]
    for behavior in simulator.peds_behaviors:
        for group, navigator in getattr(behavior, "navigators", {}).items():
            for row in behavior.groups.groups[group]:
                path = navigator.waypoints[navigator.waypoint_id :]
                people[behavior.global_ped_offset + row] = {"walks": "route", "path": path}
        for runtime in getattr(behavior, "_runtimes", []):
            entry = runtime.definition
            path = entry.trajectory or ([entry.goal] if entry.goal is not None else [])
            if entry.hold_until_robot_within_m is not None or "approach_event" in entry.metadata:
                walks = "waits for the robot"
            elif entry.role in ("follow", "accompany") or (entry.role == "lead" and not path):
                walks = "with the robot"
            elif entry.role in ("wait", "join", "leave") or not path:
                walks = "script without a destination"
            else:
                walks = "own path"
            people[runtime.ped_id] = {
                "walks": walks,
                "path": path,
                "role": entry.role,
                "start_delay_s": float(entry.start_delay_s),
                "waits_on_the_way": bool(entry.wait_at),
            }
    return people
