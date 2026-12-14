"""Frame versions of the SocNav pedestrian list (issue #9752).

Observation v1 publishes pedestrian positions in world coordinates and pedestrian
velocities in the robot frame. Observation v2 publishes both in the robot frame:
the origin is the published robot position, the x axis points along the published
robot heading, and the y axis points to the robot's left. Velocities are identical
in both versions.

The forward transform uses the published float32 robot position and heading and
the float32 rotation coefficients that the PPO comparison wrapper has used since
``comparison_ego_v2``. A v2 position row is therefore bit-identical to the row
that wrapper computes from a v1 observation. The inverse transform runs in float64
with the exact inverse of that float32 rotation, so a round trip v1 -> v2 -> v1
changes a world coordinate by at most one float32 rounding step.
"""

from __future__ import annotations

from typing import Any

import numpy as np

SOCNAV_OBSERVATION_V1 = "v1"
SOCNAV_OBSERVATION_V2 = "v2"
SOCNAV_OBSERVATION_VERSIONS = (SOCNAV_OBSERVATION_V1, SOCNAV_OBSERVATION_V2)

PEDESTRIAN_LIST_VERSION_FIELD = "observation_version"
"""Leaf under ``pedestrians`` that v2 adds; v1 keeps its historical layout without it."""

FLAT_PEDESTRIAN_LIST_VERSION_KEY = f"pedestrians_{PEDESTRIAN_LIST_VERSION_FIELD}"
PEDESTRIAN_LIST_V2_MARKER = 2.0


def validate_socnav_observation_version(value: Any) -> str:
    """Return a supported observation version or raise.

    Returns:
        str: ``"v1"`` or ``"v2"``.

    Raises:
        ValueError: If the value names no supported version.
    """
    if value not in SOCNAV_OBSERVATION_VERSIONS:
        raise ValueError(
            f"socnav_observation_version must be one of {list(SOCNAV_OBSERVATION_VERSIONS)}; "
            f"got {value!r}"
        )
    return str(value)


def _world_to_robot_matrix(heading: float) -> np.ndarray:
    """Return the float32 row-vector rotation used by the PPO comparison wrapper.

    Returns:
        np.ndarray: ``M`` such that ``row @ M`` rotates a world row by ``-heading``.
    """
    c, s = np.cos(heading), np.sin(heading)
    return np.asarray([[c, -s], [s, c]], dtype=np.float32)


def world_to_robot_rows(
    world_rows: np.ndarray, robot_position: np.ndarray, heading: float
) -> np.ndarray:
    """Express world-frame position rows in the robot frame.

    Returns:
        np.ndarray: float32 rows of shape ``(N, 2)``.
    """
    rows = np.asarray(world_rows, dtype=np.float64).reshape(-1, 2)
    origin = np.asarray(robot_position, dtype=np.float32).astype(np.float64).reshape(2)
    return ((rows - origin) @ _world_to_robot_matrix(heading)).astype(np.float32)


def robot_to_world_rows(
    robot_rows: np.ndarray, robot_position: np.ndarray, heading: float
) -> np.ndarray:
    """Invert :func:`world_to_robot_rows` in float64.

    Returns:
        np.ndarray: float32 world rows of shape ``(N, 2)``.
    """
    rows = np.asarray(robot_rows, dtype=np.float64).reshape(-1, 2)
    origin = np.asarray(robot_position, dtype=np.float32).astype(np.float64).reshape(2)
    inverse = np.linalg.inv(_world_to_robot_matrix(heading).astype(np.float64))
    return (rows @ inverse + origin).astype(np.float32)
