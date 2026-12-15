"""Opt-in limited reverse contract; defaults retain historical identity bytes."""

from math import isfinite
from numbers import Real
from typing import Any

from loguru import logger


def warn_unsupported_reverse(adapter: Any, drive: Any) -> None:
    """Warn once per adapter when the live plant enables unsupported reverse.

    ORCA subclasses and hybrid v4 implement guarded reverse commands; adapters
    that declare ``reverse_aware`` offer the plant's reverse range themselves
    (#10675). Other adapters retain their existing samples; the signed plant can
    still accept negative commands from external or learned policies.
    """
    if not getattr(drive, "limited_reverse", False):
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
        "limited_reverse enabled for {}; this adapter is not reverse-aware. "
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
