"""Geometry preprocessing for the opt-in collinear wall union."""

import numpy as np

COLLINEAR_TOLERANCE_M = 1e-9


def merge_collinear_segments(obstacles: np.ndarray) -> np.ndarray:
    """Union touching or overlapping finite segments on the same straight line.

    The input and result use the endpoint and unit normal columns of EnvState.
    Preserve real gaps, corners and separate parallel walls.

    Returns:
        The merged segment array in EnvState format.
    """
    merged = []
    for wall in obstacles:
        start, end = wall[:2], wall[2:4]
        length = np.linalg.norm(end - start)
        if length == 0.0 or not np.isfinite(length):
            merged.append(wall)
            continue

        tangent = (end - start) / length
        normal = np.array([-tangent[1], tangent[0]])
        low, high = 0.0, length
        index = 0
        while index < len(merged):
            other = merged[index]
            offsets = other[:4].reshape(2, 2) - start
            if np.array_equal(other[:2], other[2:4]) or not np.all(
                np.abs(offsets @ normal) <= COLLINEAR_TOLERANCE_M
            ):
                index += 1
                continue
            left, right = sorted(offsets @ tangent)
            if left > high + COLLINEAR_TOLERANCE_M or right < low - COLLINEAR_TOLERANCE_M:
                index += 1
                continue

            low, high = min(low, left), max(high, right)
            merged.pop(index)
            # A longer interval can now reach a piece skipped earlier.
            index = 0

        if low == 0.0 and high == length:
            merged.append(wall)
        else:
            merged.append(np.concatenate((start + low * tangent, start + high * tangent, normal)))
    return np.asarray(merged, dtype=obstacles.dtype).reshape(-1, 6)
