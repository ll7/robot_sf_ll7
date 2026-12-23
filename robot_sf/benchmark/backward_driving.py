"""One place for the question which planners may drive backward.

A campaign names a file (or writes the table itself) under ``backward_driving``. For a planner
whose state the robot sets, the campaign switches the backward limit of the robot this planner
drives. For a planner whose own profile decides, the campaign refuses a profile that disagrees.
Every row records the state under ``scenario_params.backward_driving``.
"""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from typing import TYPE_CHECKING, Any

import yaml

from robot_sf.common.artifact_paths import get_repository_root

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

#: Settings of planners whose profile decides, with the value that allows backward driving. The
#: default is what the planner does without the setting.
PROFILE_SETTINGS: dict[str, tuple[Any, Any]] = {
    "orca_velocity_conversion": ("reverse_capable", "forward_only"),
    "v4_reverse_candidates_enabled": (True, False),
}
SET_BY = ("robot", "nothing", *PROFILE_SETTINGS)


def parse_backward_driving(
    raw: Any, *, read: Callable[[str], str]
) -> dict[str, dict[str, Any]] | None:
    """Return the checked table by planner key.

    Args:
        raw: The campaign's entry: nothing, a file name, or the table.
        read: Reads the named file and returns its text.
    """
    if raw is None:
        return None
    if isinstance(raw, str):
        raw = yaml.safe_load(read(raw))
    if not isinstance(raw, Mapping) or raw.get("schema_version") != 1:
        raise ValueError("backward_driving needs schema_version 1")
    table = raw.get("planners")
    if not isinstance(table, Mapping) or not table:
        raise ValueError("backward_driving names no planners")
    for key, entry in table.items():
        if not isinstance(entry, Mapping) or set(entry) != {"allowed", "set_by"}:
            raise ValueError(f"backward_driving: {key} needs allowed and set_by")
        if type(entry["allowed"]) is not bool or entry["set_by"] not in SET_BY:
            raise ValueError(f"backward_driving: {key} has an unknown value")
        if entry["set_by"] == "nothing" and entry["allowed"]:
            raise ValueError(f"backward_driving: {key} has no backward command to allow")
    return {str(key): dict(entry) for key, entry in table.items()}


def _profile_allows(setting: str, profile: Path | None) -> bool:
    allowing, default = PROFILE_SETTINGS[setting]
    settings: dict[str, Any] = {}
    if profile is not None:
        content = yaml.safe_load(profile.read_text(encoding="utf-8")) or {}
        if base := content.get("base_config_path"):
            path = get_repository_root() / base
            settings.update(yaml.safe_load(path.read_text(encoding="utf-8")) or {})
        settings.update(content)
        settings.update(content.get("params") or {})
    return settings.get(setting, default) == allowing


def state_for(
    table: Mapping[str, Mapping[str, Any]], key: str, profile: Path | None
) -> dict[str, Any]:
    """Return the state of one planner.

    Raises:
        ValueError: When the table does not name the planner or its profile disagrees.
    """
    if key not in table:
        raise ValueError(f"backward_driving does not name planner {key}")
    state = dict(table[key])
    if state["set_by"] in PROFILE_SETTINGS and (
        _profile_allows(state["set_by"], profile) != state["allowed"]
    ):
        raise ValueError(f"{key}: the profile and the campaign disagree on backward driving")
    return state


def apply_state(scenario: Mapping[str, Any], state: Mapping[str, Any]) -> dict[str, Any]:
    """Return the scenario with the state recorded and, where the robot sets it, applied.

    The robot of the other planners stays as the scenario has it.
    """
    changed = deepcopy(dict(scenario))
    changed["backward_driving"] = dict(state)
    if state["set_by"] == "robot":
        robot = dict(changed.get("robot_config") or {})
        if state["allowed"] and not robot.get("max_reverse_speed"):
            raise ValueError("backward driving is allowed, but the robot has no limit for it")
        changed["robot_config"] = {**robot, "limited_reverse": state["allowed"]}
    return changed
