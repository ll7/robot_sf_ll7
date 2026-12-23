"""Refuse a comparison of two forecasts that look ahead differently.

A learned forecast and constant velocity can only be compared when the planner uses both in the
same way. The check reads the settings a row ran with, never a file name.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from robot_sf.planner.predictive_cem import build_predictive_cem_config

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

PLANNERS = ("prediction_planner", "predictive_cem")
#: Settings that say which forecast is used. Nothing else may differ.
FORECAST_SETTINGS = frozenset({"predictive_pedestrian_predictor", "predictive_model_id"})


def look_ahead(algo: str, settings: Mapping[str, Any]) -> dict[str, tuple[int, float]]:
    """Return steps and step length of the forecast, and of the CEM's own rollout.

    Args:
        algo: ``prediction_planner`` or ``predictive_cem``.
        settings: Planner settings as recorded in ``algorithm_metadata.config``.

    Returns:
        Number of steps and seconds per step for each part of the planner that looks ahead.
    """
    if algo not in PLANNERS:
        raise ValueError(f"{algo} has no exchangeable forecast")
    config = build_predictive_cem_config(dict(settings))
    parts = {
        "forecast": (
            int(config.socnav.predictive_horizon_steps),
            float(config.socnav.predictive_rollout_dt),
        )
    }
    if algo == "predictive_cem":
        parts["rollout"] = (int(config.horizon_steps), float(config.rollout_dt))
    return parts


def require_comparable_forecasts(
    learned: Iterable[Mapping[str, Any]], reference: Iterable[Mapping[str, Any]]
) -> None:
    """Check the rows of one planner with its learned forecast and with constant velocity.

    Raises:
        ValueError: When a side is empty or mixed, when the sides name the wrong forecasts, or
            when any setting beside the forecast differs, the look-ahead included.
    """
    sides = []
    for label, rows in (("learned", learned), ("reference", reference)):
        found = []
        for row in rows:
            entry = (str(row["algo"]), dict(row["algorithm_metadata"]["config"]))
            # The speed limit follows the scenario; pairs share the scenario.
            entry[1].pop("max_linear_speed", None)
            if entry not in found:
                found.append(entry)
        if len(found) != 1:
            raise ValueError(f"{label} side has {len(found)} planner settings, expected one")
        sides.append(found[0])
    (algo, first), (other, second) = sides
    if algo != other:
        raise ValueError(f"different planners: {algo} and {other}")
    ahead, behind = look_ahead(algo, first), look_ahead(other, second)
    if ahead != behind:
        raise ValueError(f"{algo}: the forecasts look ahead differently, {ahead} and {behind}")
    kinds = [
        s.get("predictive_pedestrian_predictor", "learned_checkpoint") for s in (first, second)
    ]
    if kinds != ["learned_checkpoint", "constant_velocity"]:
        raise ValueError(f"{algo}: expected a learned and a constant forecast, got {kinds}")
    changed = {
        key for key in {*first, *second} - FORECAST_SETTINGS if first.get(key) != second.get(key)
    }
    if changed:
        raise ValueError(f"{algo}: other settings differ too: {', '.join(sorted(changed))}")
