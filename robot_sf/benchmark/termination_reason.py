"""Canonical termination reason helpers for evaluation and reporting."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

TERMINATION_REASONS: tuple[str, ...] = (
    "success",
    "collision",
    "terminated",
    "truncated",
    "max_steps",
    "error",
)


def canonical_outcome_flags(outcome: Mapping[str, Any] | None) -> tuple[bool, bool]:
    """Return route-complete and collision flags with canonical-key precedence.

    The release runner uses ``route_complete`` and ``collision_event`` while
    older JSONL artifacts use ``success`` and ``collision``.  Canonical keys
    win when both vocabularies are present; this prevents a stale legacy alias
    from turning a known false canonical flag into true.

    Returns:
        ``(route_complete, collision_event)`` as strict boolean values.
    """

    if not isinstance(outcome, Mapping):
        return False, False
    route_key = "route_complete" if "route_complete" in outcome else "success"
    collision_key = "collision_event" if "collision_event" in outcome else "collision"
    return _strict_bool(outcome.get(route_key)), _strict_bool(outcome.get(collision_key))


def _strict_bool(value: Any) -> bool:
    """Parse only actual booleans and numeric 0/1 values.

    Returns:
        A strict boolean result; all other values become ``False``.
    """

    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and value in (0, 1):
        return bool(value)
    return False


def route_complete_success(info: Mapping[str, Any] | None) -> bool:
    """Return success based strictly on route completion."""
    if not isinstance(info, Mapping):
        return False
    meta = info.get("meta")
    if not isinstance(meta, Mapping):
        return False
    return bool(meta.get("is_route_complete"))


def collision_event(info: Mapping[str, Any] | None) -> bool:
    """Return whether a collision event is present in the step payload."""
    if not isinstance(info, Mapping):
        return False
    if bool(info.get("collision")):
        return True
    meta = info.get("meta")
    if not isinstance(meta, Mapping):
        return False
    return bool(
        meta.get("is_pedestrian_collision")
        or meta.get("is_robot_collision")
        or meta.get("is_obstacle_collision")
    )


def build_outcome_payload(
    *,
    route_complete: bool,
    collision: bool,
    timeout: bool,
) -> dict[str, bool]:
    """Build canonical outcome payload for episode artifacts.

    Returns:
        dict[str, bool]: Canonical route/collision/timeout flags.
    """
    return {
        "route_complete": bool(route_complete),
        "collision_event": bool(collision),
        "timeout_event": bool(timeout),
    }


def metric_scalar(
    metrics: Mapping[str, Any] | None,
    *keys: str,
    default: float = 0.0,
) -> float:
    """Return a numeric metric from the first available key.

    Returns:
        float: Parsed metric value or ``default`` when missing/invalid.
    """
    if metrics is None:
        return float(default)
    for key in keys:
        if key not in metrics:
            continue
        try:
            return float(metrics.get(key) or default)
        except (TypeError, ValueError):
            return float(default)
    return float(default)


def _metric_scalar(metrics: Mapping[str, Any], *keys: str) -> float:
    """Backward-compatible internal alias for metric parsing.

    Returns:
        float: Parsed metric value or ``0.0`` when missing/invalid.
    """
    return metric_scalar(metrics, *keys, default=0.0)


def _metric_outcome_contradictions(
    *,
    route_complete: bool,
    collision: bool,
    metrics: Mapping[str, Any],
) -> list[str]:
    """Return contradiction messages involving metric aliases and outcome flags."""
    contradictions: list[str] = []
    success_metric = max(
        _metric_scalar(metrics, "success"),
        _metric_scalar(metrics, "success_rate"),
    )
    collision_metric = max(
        _metric_scalar(metrics, "collisions"),
        _metric_scalar(metrics, "collision_rate"),
    )
    if collision and collision_metric <= 0.0:
        contradictions.append("outcome.collision_event=true but collision metrics <= 0")
    if (not collision) and collision_metric > 0.0:
        contradictions.append("outcome.collision_event=false but collision metrics > 0")
    if collision and success_metric > 0.0:
        contradictions.append("collision outcome but success metrics > 0")
    if route_complete and collision_metric > 0.0:
        contradictions.append("route_complete outcome but collision metrics > 0")
    if route_complete and success_metric <= 0.0:
        contradictions.append("outcome.route_complete=true but success metrics <= 0")
    if (not route_complete) and success_metric > 0.0:
        contradictions.append("outcome.route_complete=false but success metrics > 0")
    return contradictions


def _outcome_flag_contradictions(
    *,
    route_complete: bool,
    collision: bool,
    timeout: bool,
) -> list[str]:
    """Return contradictions between outcome boolean flags."""
    contradictions: list[str] = []
    if collision and route_complete:
        contradictions.append("outcome has both collision_event=true and route_complete=true")
    if route_complete and timeout:
        contradictions.append("outcome has both route_complete=true and timeout_event=true")
    if collision and timeout:
        contradictions.append("outcome has both collision_event=true and timeout_event=true")
    return contradictions


def _termination_reason_contradictions(
    *,
    termination_reason: str,
    route_complete: bool,
    collision: bool,
    timeout: bool,
) -> list[str]:
    """Return contradictions between termination_reason and outcome flags."""
    contradictions: list[str] = []
    term = str(termination_reason).strip()
    if term == "collision" and route_complete:
        contradictions.append("termination_reason=collision but outcome.route_complete=true")
    if term == "collision" and timeout:
        contradictions.append("termination_reason=collision but outcome.timeout_event=true")
    if term == "success" and collision:
        contradictions.append("termination_reason=success but outcome.collision_event=true")
    if term == "success" and timeout:
        contradictions.append("termination_reason=success but outcome.timeout_event=true")
    if term in {"max_steps", "truncated"} and route_complete:
        contradictions.append(f"termination_reason={term} but outcome.route_complete=true")
    if term in {"max_steps", "truncated"} and collision:
        contradictions.append(f"termination_reason={term} but outcome.collision_event=true")
    return contradictions


def outcome_contradictions(
    *,
    termination_reason: str,
    outcome: Mapping[str, Any],
    metrics: Mapping[str, Any] | None = None,
) -> list[str]:
    """Return semantic contradictions for one episode payload."""
    route_complete = bool(outcome.get("route_complete"))
    collision = bool(outcome.get("collision_event"))
    timeout = bool(outcome.get("timeout_event"))

    contradictions = _outcome_flag_contradictions(
        route_complete=route_complete,
        collision=collision,
        timeout=timeout,
    )
    contradictions.extend(
        _termination_reason_contradictions(
            termination_reason=termination_reason,
            route_complete=route_complete,
            collision=collision,
            timeout=timeout,
        )
    )
    if metrics is not None:
        contradictions.extend(
            _metric_outcome_contradictions(
                route_complete=route_complete,
                collision=collision,
                metrics=metrics,
            )
        )
    return contradictions


def _truncation_reason(*, timeout: bool, budget_timeout: bool) -> str:
    """Name a truncated episode end.

    An environment time limit is a Gymnasium truncation; it keeps the reason that
    historical rows carried when the environment reported it as termination.

    Returns:
        ``max_steps``, ``terminated`` or ``truncated``.
    """
    if not timeout:
        return "truncated"
    return "max_steps" if budget_timeout else "terminated"


def resolve_termination_reason(
    *,
    terminated: bool,
    truncated: bool,
    success: bool,
    collision: bool,
    reached_max_steps: bool = False,
    timeout: bool = False,
    had_error: bool = False,
) -> str:
    """Resolve a normalized termination reason from step outcomes.

    Precedence is: ``error`` > terminal/truncation signals > info flags.
    When both ``success`` and ``collision`` are true, ``collision`` wins to
    match collision-aware success semantics in benchmark metrics.
    A simulator timeout at the runner budget is ``max_steps`` after collision
    and success checks, whether the environment reports it as terminated or as
    a time-limit truncation; an earlier environment time limit keeps
    ``terminated``, the label historical rows carry. Other terminal events retain ``terminated``.
    If no signal is present at all, the resolver defaults to ``"max_steps"``.

    Returns:
        str: One of ``TERMINATION_REASONS``.
    """
    if had_error:
        return "error"
    budget_timeout = timeout and reached_max_steps
    if terminated:
        if collision:
            return "collision"
        if success:
            return "success"
        if budget_timeout:
            return "max_steps"
        return "terminated"
    if truncated:
        return _truncation_reason(timeout=timeout, budget_timeout=budget_timeout)
    if reached_max_steps:
        return "max_steps"
    if collision:
        return "collision"
    if success:
        return "success"
    return "max_steps"


def status_from_termination_reason(reason: str) -> str:
    """Map termination reason to the high-level status field used in reports.

    Returns:
        str: ``"success"``, ``"collision"``, or ``"failure"``.
    """
    if reason == "success":
        return "success"
    if reason == "collision":
        return "collision"
    return "failure"
