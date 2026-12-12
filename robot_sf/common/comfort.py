"""Shared robot-to-pedestrian force threshold and exceedance count for evaluation and reward."""

from __future__ import annotations

import numpy as np

# Inherited benchmark threshold in m/s². See docs/ped_metrics/metrics_spec.md.
COMFORT_FORCE_THRESHOLD: float = 2.0


def count_comfort_force_exceedances(
    robot_ped_forces: np.ndarray, threshold: float = COMFORT_FORCE_THRESHOLD
) -> float:
    """Count finite robot-to-pedestrian force vectors with magnitude strictly above the threshold.

    Returns:
        The number of samples that exceed the threshold.
    """
    magnitudes = np.linalg.norm(robot_ped_forces, axis=-1)
    return float(np.count_nonzero(np.isfinite(magnitudes) & (magnitudes > threshold)))
