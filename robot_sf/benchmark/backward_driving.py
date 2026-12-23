"""One place for the question which planners may drive backward.

A campaign names a file (or writes the table itself) under ``backward_driving``. The robot is the same
for all; the campaign gives its backward gear only to planners made for it. Some planners have a
setting of their own. It is compared with the table after all settings are merged, for every scene
when the campaign is loaded and once more before a trip builds its planner. Every row records the
state under ``scenario_params.backward_driving``. Turning on the spot is always allowed.
"""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from typing import TYPE_CHECKING, Any

import yaml

from robot_sf.benchmark.algorithm_readiness import predictive_planner_key
from robot_sf.planner.socnav_base import check_speed_fractions

if TYPE_CHECKING:
    from collections.abc import Callable

#: The method's setting by algorithm: its name and the value that allows backward driving.
SETTINGS: dict[str, tuple[str, Any]] = {
    "orca": ("orca_velocity_conversion", "reverse_capable"),
    "hybrid_rule_local_planner": ("v4_reverse_candidates_enabled", True),
}
#: Algorithms that follow the robot's gear, with a setting that adds backward moves on its own.
EXTRA_MOVES = dict.fromkeys(
    ("prediction_planner", "predictive_cem"), "predictive_allow_reverse_candidates"
)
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


def state_for(table: Mapping[str, bool], key: str) -> bool:
    """Return whether one planner may drive backward.

    Raises:
        ValueError: When the table does not name the planner.
    """
    if key not in table:
        raise ValueError(f"backward_driving does not name planner {key}")
    return table[key]


def require_agreement(algo: str, settings: Mapping[str, Any], allowed: bool) -> None:
    """Refuse complete planner settings for one scene that disagree with the table.

    Args:
        algo: The algorithm that drives this scene.
        settings: Its settings with every file and every change for the scene merged.
        allowed: The table's entry for the planner.
    """
    algo = predictive_planner_key(algo.strip().lower())
    if algo == "socnav_sampling" and "sampling_speed_fractions" in settings:
        check_speed_fractions(settings["sampling_speed_fractions"])
    name, allowing = SETTINGS.get(algo) or (EXTRA_MOVES.get(algo), True)
    if name is None:
        return
    value = settings.get(name, False)
    if allowing is True and type(value) is not bool:
        raise ValueError(f"backward driving: {name} needs true or false, not {value!r}")
    if algo in SETTINGS and (value == allowing) != allowed:
        raise ValueError(f"backward driving: the campaign says {allowed}, {name} is {value!r}")
    if algo in EXTRA_MOVES and value and not allowed:
        raise ValueError(f"backward driving: {name} adds moves that the campaign forbids")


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
