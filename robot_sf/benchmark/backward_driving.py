"""One place for the question which planners may drive backward.

A campaign names a file (or writes the table itself) under ``backward_driving``. The robot is the same
for all; the campaign gives its backward gear only to planners made for it. ORCA and the hybrids have a
setting of their own in their profile; the campaign refuses a profile that disagrees. Every row
records the state under ``scenario_params.backward_driving``. Turning on the spot is always allowed.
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

_HYBRID = "hybrid_rule_v4_fast_progress_static_escape"
#: Planners whose profile has a setting: its name and the value that allows backward driving.
PROFILE_SETTINGS: dict[str, tuple[str, Any]] = {
    "orca": ("orca_velocity_conversion", "reverse_capable"),
    _HYBRID: ("v4_reverse_candidates_enabled", True),
    f"{_HYBRID}_continuous": ("v4_reverse_candidates_enabled", True),
}
#: Planners that follow the robot's gear, with a setting that adds backward moves on its own.
EXTRA_MOVES = dict.fromkeys(
    ("prediction_planner", "predictive_cem"), ("predictive_allow_reverse_candidates", True)
)
#: Files that supply what a profile leaves out.
PRESETS = {"orca": "configs/algos/orca_release_v0_2_0.yaml"}
#: Planners without a backward command.
FORWARD_ONLY = frozenset({"goal", "sacadrl"})


def parse_backward_driving(raw: Any, *, read: Callable[[str], str]) -> dict[str, bool] | None:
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
    for key, allowed in table.items():
        if type(allowed) is not bool:
            raise ValueError(f"backward_driving: {key} needs true or false")
        if allowed and key in FORWARD_ONLY:
            raise ValueError(f"backward_driving: {key} has no backward command to allow")
    return {str(key): allowed for key, allowed in table.items()}


def _profile_allows(key: str, profile: Path | None) -> bool:
    name, allowing = {**PROFILE_SETTINGS, **EXTRA_MOVES}[key]
    settings: dict[str, Any] = {}
    if key in PRESETS:
        path = get_repository_root() / PRESETS[key]
        settings.update(yaml.safe_load(path.read_text(encoding="utf-8")))
    if profile is not None:
        content = yaml.safe_load(profile.read_text(encoding="utf-8")) or {}
        if base := content.get("base_config_path"):
            path = get_repository_root() / base
            settings.update(yaml.safe_load(path.read_text(encoding="utf-8")) or {})
        settings.update(content)
        settings.update(content.get("params") or {})
    return settings.get(name) == allowing


def state_for(table: Mapping[str, bool], key: str, profile: Path | None) -> bool:
    """Return whether one planner may drive backward.

    Raises:
        ValueError: When the table does not name the planner or its profile disagrees.
    """
    if key not in table:
        raise ValueError(f"backward_driving does not name planner {key}")
    if key in PROFILE_SETTINGS and _profile_allows(key, profile) != table[key]:
        raise ValueError(f"{key}: the profile and the campaign disagree on backward driving")
    if key in EXTRA_MOVES and not table[key] and _profile_allows(key, profile):
        raise ValueError(f"{key}: the profile adds backward moves that the campaign forbids")
    return table[key]


def refuse_second_place(sections: Mapping[str, Mapping[str, Any]]) -> None:
    """Refuse a campaign that sets the robot's backward gear beside the table.

    Args:
        sections: The campaign's ``scenario_defaults`` and ``scenario_overrides`` by name.
    """
    for name, section in sections.items():
        for key in ("limited_reverse", "allow_backwards"):
            if key in (section.get("robot_config") or {}):
                raise ValueError(f"{name}.robot_config.{key}: only backward_driving decides this")


def apply_state(scenario: Mapping[str, Any], allowed: bool) -> dict[str, Any]:
    """Return the scenario with the robot's backward gear given or taken, and the state recorded."""
    changed = deepcopy(dict(scenario))
    robot = dict(changed.get("robot_config") or {})
    if allowed and not robot.get("max_reverse_speed"):
        raise ValueError("backward driving is allowed, but the robot has no limit for it")
    changed["robot_config"] = {**robot, "limited_reverse": allowed}
    changed["backward_driving"] = allowed
    return changed
