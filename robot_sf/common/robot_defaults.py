"""Default collision geometry and differential-drive limits."""

from math import isclose, isfinite
from typing import Any

DEFAULT_ROBOT_RADIUS: float = 0.45
LEGACY_0_0_8_ROBOT_RADIUS: float = 1.0
DEFAULT_MAX_ANGULAR_SPEED: float = 1.0
DEFAULT_MAX_ANGULAR_ACCEL: float = 3.2
DEFAULT_MAX_LINEAR_ACCEL: float = 1.0
DEFAULT_MAX_LINEAR_DECEL: float = 2.5


def get_default_robot_radius() -> float:
    """Return the default robot collision radius in metres."""
    return DEFAULT_ROBOT_RADIUS


def require_robot_radius(value: object) -> float:
    """Return a configured finite, positive robot radius or raise ValueError."""
    message = "Robot radius is missing or invalid. Configure a finite positive radius."
    if isinstance(value, bool):
        raise ValueError(message)
    try:
        radius = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(message) from exc
    if not isfinite(radius) or radius <= 0.0:
        raise ValueError(message)
    return radius


def bind_robot_radius(env: Any, declared_radius: float | None = None) -> float:
    """Read the environment footprint and reject a conflicting planner setting.

    Returns:
        The bound robot radius in metres.
    """
    config = getattr(env, "env_config", None) or getattr(env, "config", None)
    robot_config = getattr(config, "robot_config", None)
    if robot_config is None:
        robots = getattr(getattr(env, "simulator", None), "robots", ())
        robot_config = getattr(robots[0], "config", None) if robots else None
    radius = require_robot_radius(getattr(robot_config, "radius", None))
    if declared_radius is not None and not isclose(
        require_robot_radius(declared_radius), radius, rel_tol=1e-7
    ):
        raise ValueError(
            f"Planner robot radius {declared_radius} differs from environment {radius}"
        )
    return radius
