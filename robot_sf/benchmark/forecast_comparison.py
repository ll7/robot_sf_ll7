"""Refuse a comparison of two forecasts that do not differ in the forecast alone.

A learned forecast and constant velocity can only be compared when the planner uses both in the
same way: 2.0 s ahead in every part, at the same speed limit, with the forecast that was asked
for. The checks read what a row ran with, never a file name.
"""

from __future__ import annotations

from math import isclose
from typing import TYPE_CHECKING, Any

from robot_sf.planner.predictive_cem import build_predictive_cem_config

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

PLANNERS = ("prediction_planner", "predictive_cem")
LOOK_AHEAD_S = 2.0
LEARNED, CONSTANT = "learned_checkpoint", "constant_velocity"
#: What the planner records as the mode it predicted with.
MODES = {LEARNED: "predictive_foresight", CONSTANT: "constant_velocity"}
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


def require_usable_forecast(row: Mapping[str, Any]) -> str:
    """Check one trip of a planner with an exchangeable forecast.

    Returns:
        ``learned_checkpoint`` or ``constant_velocity``.

    Raises:
        ValueError: When a part looks ahead another time than 2.0 s, when the speed limit is not
            the robot's, or when the forecast that ran is not the one that was asked for.
    """
    algo, metadata = str(row["algo"]), row["algorithm_metadata"]
    settings = metadata["config"]
    for part, (steps, seconds) in look_ahead(algo, settings).items():
        if not isclose(steps * seconds, LOOK_AHEAD_S, abs_tol=1e-9):
            raise ValueError(f"{algo}: {part} looks {steps} x {seconds} s ahead, not 2.0 s")
    limit = row["scenario_params"]["robot_config"]["max_linear_speed"]
    if settings.get("max_linear_speed") != limit:
        raise ValueError(f"{algo}: speed limit differs from the robot's")
    kind = settings.get("predictive_pedestrian_predictor", LEARNED)
    runtime = metadata.get("planner_runtime") or {}
    used = runtime.get("foresight_prediction" if kind == LEARNED else "pedestrian_predictor") or {}
    if used.get("fallback_used") is not False or used.get("fallback_reason"):
        raise ValueError(f"{algo}: a fallback forecast ran, or the row does not say")
    if used.get("effective_prediction_mode") != MODES[kind]:
        raise ValueError(f"{algo}: predicted with {used.get('effective_prediction_mode')}")
    if kind == LEARNED:
        if used.get("requested_model_id") != settings.get("predictive_model_id"):
            raise ValueError(f"{algo}: another learned model than the profile names")
        found, wanted = (
            used.get("observed_checkpoint_sha256"),
            used.get("requested_checkpoint_sha256"),
        )
        if used.get("load_status") != "loaded" or not found or found != wanted:
            raise ValueError(f"{algo}: the learned forecast was not loaded as asked")
    return kind


def require_comparable_forecasts(
    learned: Iterable[Mapping[str, Any]], reference: Iterable[Mapping[str, Any]]
) -> int:
    """Check the trips of one planner with its learned forecast and with constant velocity.

    Returns:
        Number of pairs, matched by scenario and start.

    Raises:
        ValueError: When a trip is unusable, missing or there twice, when a side has the wrong
            forecast, or when any setting beside the forecast differs within a pair.
    """
    sides = []
    for label, expected, rows in (
        ("learned", LEARNED, learned),
        ("reference", CONSTANT, reference),
    ):
        found: dict[tuple[str, int], Mapping[str, Any]] = {}
        for row in rows:
            key = (row["scenario_id"], row["seed"])
            if key in found:
                raise ValueError(f"{label} side has a trip twice in {key[0]}")
            if require_usable_forecast(row) != expected:
                raise ValueError(f"{label} side: expected {expected}")
            found[key] = row
        sides.append(found)
    first, second = sides
    if not first or first.keys() != second.keys():
        raise ValueError(f"trips without a partner: {len(first.keys() ^ second.keys())}")
    for key, row in first.items():
        other = second[key]
        if row["algo"] != other["algo"]:
            raise ValueError(f"different planners: {row['algo']} and {other['algo']}")
        a, b = (r["algorithm_metadata"]["config"] for r in (row, other))
        changed = {k for k in {*a, *b} - FORECAST_SETTINGS if a.get(k) != b.get(k)}
        if changed:
            raise ValueError(f"{row['algo']}: other settings differ: {', '.join(sorted(changed))}")
    return len(first)
