"""Opt-in limited reverse contract; defaults retain historical identity bytes.

The plant is the one source of truth for reverse driving (issue #10675). Its
signed speed floor (``min_linear_speed`` for differential drive, ``min_velocity``
for bicycle drive) decides whether a negative command may reach it and how fast.
Command projections read that floor through :func:`plant_reverse_cap` instead of
consulting ``allow_backwards`` or ``limited_reverse`` themselves, so the two
historical selectors can never disagree with the projection.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from math import isclose, isfinite
from numbers import Real
from typing import Any

from loguru import logger

_BOUND_PLANT_REVERSE_CAP: ContextVar[float | None] = ContextVar(
    "robot_sf_bound_plant_reverse_cap", default=None
)


def _forward_cap(drive: Any) -> float | None:
    """Return the plant's forward speed cap, or None when it declares none."""
    for name in ("max_linear_speed", "max_velocity"):
        value = getattr(drive, name, None)
        if isinstance(value, Real) and not isinstance(value, bool):
            return float(value)
    return None


def check_reverse_selectors(
    *, allow_backwards: bool, limited_reverse: bool, max_reverse_speed: float, forward_cap: float
) -> None:
    """Fail closed when the two historical reverse selectors contradict each other.

    ``allow_backwards`` means reverse at the forward cap. Together with
    ``limited_reverse`` it is consistent only when the limited cap equals the
    forward cap; any other pair leaves the reverse speed ambiguous.

    Raises:
        ValueError: If both selectors are on with different caps.
    """
    if (
        allow_backwards
        and limited_reverse
        and not isclose(float(max_reverse_speed), float(forward_cap), rel_tol=0.0, abs_tol=1e-9)
    ):
        raise ValueError(
            "contradictory reverse settings: allow_backwards=True means reverse at the forward "
            f"cap {float(forward_cap)} m/s, but limited_reverse sets max_reverse_speed="
            f"{float(max_reverse_speed)} m/s; set only limited_reverse and max_reverse_speed"
        )


def plant_reverse_cap(drive: Any) -> float:
    """Return the plant's reverse speed cap in m/s; 0.0 means forward-only.

    This is the single reverse switch read by every benchmark command
    projection. Contradictory selector pairs fail closed.

    Returns:
        Nonnegative reverse speed cap of the bound plant.
    """
    if drive is None:
        return 0.0
    allow = getattr(drive, "allow_backwards", False) is True
    limited = getattr(drive, "limited_reverse", False) is True
    if allow and limited:
        forward = _forward_cap(drive)
        check_reverse_selectors(
            allow_backwards=True,
            limited_reverse=True,
            max_reverse_speed=float(getattr(drive, "max_reverse_speed", float("nan"))),
            forward_cap=float("nan") if forward is None else forward,
        )
    for name in ("min_linear_speed", "min_velocity"):
        floor = getattr(drive, name, None)
        if isinstance(floor, Real) and not isinstance(floor, bool):
            return max(0.0, -float(floor))
    return 0.0


def reverse_command_limits(drive: Any) -> dict[str, Any]:
    """Return projection command limits that admit exactly the plant's reverse range.

    Returns:
        ``limited_reverse``/``max_reverse_speed`` for a reversing plant, else
        both selectors off.
    """
    cap = plant_reverse_cap(drive)
    if cap > 0.0:
        return {"allow_backwards": False, "limited_reverse": True, "max_reverse_speed": cap}
    return {"allow_backwards": False, "limited_reverse": False}


@contextmanager
def plant_reverse_binding(drive: Any) -> Iterator[float]:
    """Bind the plant's reverse cap for every command projection inside the block.

    Yields:
        The bound reverse cap in m/s.
    """
    cap = plant_reverse_cap(drive)
    token = _BOUND_PLANT_REVERSE_CAP.set(cap)
    try:
        yield cap
    finally:
        _BOUND_PLANT_REVERSE_CAP.reset(token)


def bound_plant_reverse_cap() -> float | None:
    """Return the reverse cap bound by :func:`plant_reverse_binding`, or None outside it.

    Returns:
        Bound cap in m/s, or None when no plant is bound.
    """
    return _BOUND_PLANT_REVERSE_CAP.get()


def warn_unsupported_reverse(adapter: Any, drive: Any) -> None:
    """Warn once per adapter when the live plant enables unsupported reverse.

    ORCA subclasses and hybrid v4 implement guarded reverse commands; adapters
    that declare ``reverse_aware`` offer the plant's reverse range themselves
    (#10675). Other adapters retain their existing samples; the signed plant can
    still accept negative commands from external or learned policies.
    """
    if plant_reverse_cap(drive) <= 0.0:
        return
    families = {cls.__name__ for cls in type(adapter).__mro__}
    aware = (
        "ORCAPlannerAdapter" in families
        or (
            "HybridRuleLocalPlannerAdapter" in families
            and getattr(adapter, "_v4_clearance_braking", False)
        )
        or bool(getattr(adapter, "reverse_aware", False))
    )
    if aware or getattr(adapter, "_limited_reverse_warning_emitted", False):
        return
    logger.warning(
        "reverse enabled for {}; this adapter is not reverse-aware. "
        "Its existing sampling is unchanged, while the plant accepts negative commands.",
        type(adapter).__name__,
    )
    adapter._limited_reverse_warning_emitted = True


def plant_reverse_speed(drive: Any) -> float:
    """Return the reverse speed magnitude the bound plant accepts.

    Reads the plant's own lower speed bound (``min_linear_speed``), so the
    legacy ``allow_backwards`` and the versioned ``limited_reverse`` plants are
    both honoured. A missing, forward-only or non-finite plant yields ``0.0``,
    which keeps every adapter's historical forward-only command set.

    Returns:
        float: Non-negative reverse speed cap in m/s.
    """
    try:
        lower = float(getattr(drive, "min_linear_speed", 0.0))
    except (TypeError, ValueError):
        return 0.0
    if not isfinite(lower):
        return 0.0
    return max(0.0, -lower)


def validate_reverse_settings(limited_reverse: bool, max_reverse_speed: float) -> None:
    """Reject invalid reverse settings before constructing a plant or adapter."""
    if not isinstance(limited_reverse, bool):
        raise ValueError("limited_reverse must be a boolean")
    if (
        isinstance(max_reverse_speed, bool)
        or not isinstance(max_reverse_speed, Real)
        or not isfinite(max_reverse_speed)
        or max_reverse_speed <= 0.0
    ):
        raise ValueError("max_reverse_speed must be finite and positive")


def reverse_identity(settings: Any) -> dict[str, Any]:
    """Return versioned opt-in identity; omit the entire block for legacy settings."""
    if not getattr(settings, "limited_reverse", False):
        return {}
    return {
        "reverse_drive": {
            "schema_version": "limited_reverse.v1",
            "max_reverse_speed_m_s": float(settings.max_reverse_speed),
        }
    }


def bound_drive_settings(env: Any, *, adapter: Any = None) -> Any:
    """Read the live plant settings without consulting future simulator state.

    Returns:
        The live drive settings, or None when no robot is bound.
    """
    config = getattr(env, "env_config", None) or getattr(env, "config", None)
    drive = getattr(config, "robot_config", None)
    if drive is None:
        robots = getattr(getattr(env, "simulator", None), "robots", None)
        drive = getattr(robots[0], "config", None) if robots else None
    if adapter is not None:
        warn_unsupported_reverse(adapter, drive)
    return drive
