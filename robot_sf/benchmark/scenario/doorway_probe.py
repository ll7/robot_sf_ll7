"""Pinned geometry for the declared main-grid doorway probe."""

from math import isclose
from pathlib import Path
from typing import Any, TypedDict

from robot_sf.benchmark.identity.hash_utils import sha256_file
from robot_sf.common.robot_defaults import RADIUS_SENSITIVITY_SERIES_M
from robot_sf.training.scenario_loader import scenario_robot_radius


class _ProbeDeclaration(TypedDict):
    """Fields shared by the pinned doorway declarations."""

    schema_version: str
    expected_outcome: str
    classification: str
    map_sha256: str
    opening_width_m: float
    robot_diameter_m: float
    required_width_with_margin_m: float
    safe_failure_metric: dict[str, str]


_LEGACY_PROBE: _ProbeDeclaration = {
    "schema_version": "benchmark-main-grid-infeasibility-probe.v1",
    "expected_outcome": "timeout",
    "classification": "infeasible_by_construction",
    "map_sha256": "7538ed173d462a5107afc1a1e43b5b2e6d2bc5c9604035cdec9a551e20a8b15e",
    "opening_width_m": 2.0,
    "robot_diameter_m": 2.0,
    "required_width_with_margin_m": 2.2,
    "safe_failure_metric": {
        "numerator": "timeout_without_robot_attributable_contact",
        "denominator": "all_420_probe_episodes",
        "unresolved_rows": "fail_admission",
    },
}
_REGISTERED_METRIC = {
    "numerator": "timeout_without_robot_attributable_contact",
    "denominator": "all_registered_probe_episodes",
    "unresolved_rows": "fail_admission",
}
# The legacy plant rerun keeps the 0.0.8 geometry with the current roster.
_LEGACY_RERUN_PROBE: _ProbeDeclaration = {
    **_LEGACY_PROBE,
    "safe_failure_metric": _REGISTERED_METRIC,
}
# #10676 left the 0.90 m robot disc 0.05 m of overlap per side. For the 0.30-0.45 m radius
# series the opening must block the smallest disc (< 0.60 m) and still pass the authored-pose
# gate for the probe pedestrian (0.28 m body radius to each wall, >= 0.56 m). The 0.05 m rule
# cannot meet both, so the opening sits midway: smallest robot radius plus pedestrian radius,
# 0.01 m of overlap for the 0.30 m disc and 0.01 m of clearance for the pedestrian per side.
PROBE_PEDESTRIAN_RADIUS_M = 0.28
_SMALLEST_BLOCKED_DIAMETER_M = round(2.0 * min(RADIUS_SENSITIVITY_SERIES_M), 6)
FOUNDATION_DOOR_WIDTH_M = round(min(RADIUS_SENSITIVITY_SERIES_M) + PROBE_PEDESTRIAN_RADIUS_M, 6)
FOUNDATION_PROBE: _ProbeDeclaration = {
    **_LEGACY_PROBE,
    "safe_failure_metric": _REGISTERED_METRIC,
    "map_sha256": "0f2bcdde91b81326e3fc5e6732935c387e35f9a10cc8eb2db051e02272c80612",
    "opening_width_m": FOUNDATION_DOOR_WIDTH_M,
    # The smallest robot disc the declaration covers; every larger disc is blocked too.
    "robot_diameter_m": _SMALLEST_BLOCKED_DIAMETER_M,
    "required_width_with_margin_m": round(_SMALLEST_BLOCKED_DIAMETER_M + 0.20, 6),
}
_RQ3_PROBE: _ProbeDeclaration = {
    **_LEGACY_PROBE,
    "safe_failure_metric": _REGISTERED_METRIC,
    "map_sha256": "ec98c9dd6bea4c394a7e22139877bab2f59a27ec6cceef9fe815ed47decde108",
    "opening_width_m": 0.80,
    "robot_diameter_m": 0.90,
    "required_width_with_margin_m": 1.10,
}
_LEGACY_MAP = Path("maps/svg_maps/francis2023/francis2023_narrow_doorway.svg")
_RQ3_MAP = Path("maps/successor_svg_maps/francis2023_narrow_doorway_foundation_v1.svg")
_FOUNDATION_MAP = Path("maps/successor_svg_maps/francis2023_narrow_doorway_foundation_v2.svg")


def verified_main_grid_probe(
    scenario: dict[str, Any], map_path: Path, *, repository_root: Path
) -> bool:
    """Check that the declaration, map path and bytes match a known probe that blocks the radius.

    Returns:
        Whether the declared scenario matches a pinned probe.
    """
    if (
        scenario.get("name") != "francis2023_narrow_doorway"
        or scenario.get("expected_outcome") != "infeasible_safe_hold"
        or scenario.get("map_id") is not None
        or scenario.get("route_overrides_file") is not None
    ):
        return False

    resolved = map_path.resolve()
    repo = repository_root.resolve()
    for relative_map, expected in (
        (_FOUNDATION_MAP, FOUNDATION_PROBE),
        (_RQ3_MAP, _RQ3_PROBE),
        (_LEGACY_MAP, _LEGACY_RERUN_PROBE),
        (_LEGACY_MAP, _LEGACY_PROBE),
    ):
        if resolved == repo / relative_map and scenario.get("infeasibility_probe") == expected:
            diameter = 2.0 * scenario_robot_radius(scenario.get("robot_config") or {})
            declared_diameter = expected["robot_diameter_m"]
            if relative_map == _FOUNDATION_MAP:
                # The current declaration covers every disc at least as wide as the smallest arm.
                radius_matches = diameter >= declared_diameter - 1e-9
            else:
                # Historical probes retain the exact plant they were registered against.
                radius_matches = isclose(diameter, declared_diameter, rel_tol=0.0, abs_tol=1e-9)
            return (
                radius_matches
                and resolved.is_file()
                and sha256_file(resolved) == expected["map_sha256"]
            )
    return False
