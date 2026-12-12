"""Encode unavailable benchmark measurements in standard JSON."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from robot_sf.common.json_pointer import json_pointer


def json_artifact(
    document: dict[str, Any],
    *,
    reasons: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Copy a benchmark document, replacing non-finite numbers with annotated nulls.

    Returns:
        The projected document with a `nonfinite_values` map when any values were replaced.
    """
    missing: dict[str, str] = {}
    known_reasons = reasons or {}

    def visit(value: Any, path: tuple[str | int, ...]) -> Any:
        if isinstance(value, np.floating | np.integer):
            value = value.item()
        if isinstance(value, float) and not math.isfinite(value):
            pointer = json_pointer(path)
            reason = (
                "undefined"
                if math.isnan(value)
                else ("positive_infinity" if value > 0 else "negative_infinity")
            )
            missing[pointer] = known_reasons.get(pointer, reason)
            return None
        if isinstance(value, dict):
            return {key: visit(item, (*path, key)) for key, item in value.items()}
        if isinstance(value, list):
            return [visit(item, (*path, index)) for index, item in enumerate(value)]
        if isinstance(value, tuple):
            return tuple(visit(item, (*path, index)) for index, item in enumerate(value))
        return value

    result = visit(document, ())
    if missing:
        result["nonfinite_values"] = {**result.get("nonfinite_values", {}), **missing}
    return result


def episode_json_record(record: dict[str, Any]) -> dict[str, Any]:
    """Apply the wire encoding to an episode after its metrics and hashes are computed.

    Returns:
        An episode with finite measurements and reasons for converted missing measurements.
    """
    metadata = record.get("algorithm_metadata") or {}
    tracking = metadata.get("tracking_precision") or {}
    spec = tracking.get("spec") or {}
    reason = (
        "tracking_disabled_no_samples"
        if spec.get("enabled") is False
        else "no_finite_separation_sample"
    )
    return json_artifact(
        record,
        reasons={
            "/metrics/min_separation_corrupted_m": reason,
            "/algorithm_metadata/tracking_precision/min_separation_corrupted_m": reason,
            "/metric_values/min_predicted_separation_m": "no_finite_separation_sample",
            "/metrics/metric_values/min_predicted_separation_m": "no_finite_separation_sample",
        },
    )
