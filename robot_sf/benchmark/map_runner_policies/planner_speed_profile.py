"""Plant-derived forward speed limits for foundation release policies."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from robot_sf.benchmark.algorithm_readiness import predictive_planner_key

if TYPE_CHECKING:
    from typing import Any

PLANT_BOUND = "plant_bound"
LEGACY_PLANNER_CAPS = "legacy_planner_caps"

# These planners have a target or action limit in addition to the common limit.
_SPEED_FIELDS = {
    "goal": "max_speed",
    "ppo": "v_max",
    "guarded_ppo": "v_max",
    "social_force": "social_force_desired_speed",
    "sacadrl": "sacadrl_pref_speed",
}
_RELEASE_ALGORITHMS = frozenset(
    {
        *_SPEED_FIELDS,
        "hybrid_rule_local_planner",
        "orca",
        "prediction_planner",
        "predictive_cem",
        "risk_dwa",
        "socnav_sampling",
    }
)


def resolve_planner_speed_profile(
    algo: str, config: dict[str, Any], *, env: Any, profile: object
) -> tuple[dict[str, Any], float]:
    """Bind the effective planner configuration to the robot created at reset.

    Returns:
        The effective configuration and its live plant forward speed cap in m/s.
    """
    if profile not in (PLANT_BOUND, LEGACY_PLANNER_CAPS):
        raise ValueError(f"Unknown planner speed profile: {profile!r}")
    if predictive_planner_key(algo) not in _RELEASE_ALGORITHMS:
        raise ValueError(f"Planner speed profiles do not support {algo!r}")
    robots = getattr(getattr(env, "simulator", None), "robots", ())
    drive = getattr(robots[0], "config", None) if robots else None
    for field in ("max_linear_speed", "max_velocity", "max_speed"):
        if hasattr(drive, field):
            speed = getattr(drive, field)
            break
    else:
        speed = None
    if isinstance(speed, bool) or not isinstance(speed, int | float):
        raise ValueError("Missing or invalid plant forward speed cap after reset")
    if not math.isfinite(speed) or speed <= 0.0:
        raise ValueError("Missing or invalid plant forward speed cap after reset")

    cap = float(speed)
    if profile == LEGACY_PLANNER_CAPS:
        return config, cap
    effective = {**config, "max_linear_speed": cap}
    speed_field = _SPEED_FIELDS.get(algo)
    if speed_field is not None:
        effective[speed_field] = cap
    if algo == "guarded_ppo":
        effective["fallback_risk_dwa"] = {
            **config.get("fallback_risk_dwa", {}),
            "max_linear_speed": cap,
        }
    return effective, cap
