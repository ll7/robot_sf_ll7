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


def _overlap(first: np.ndarray, second: np.ndarray) -> bool:
    """Check for a shared interval, excluding segments that only touch at a point.

    Returns:
        Whether the segments have a positive-length shared interval.
    """
    start = first[:2]
    length = np.linalg.norm(first[2:4] - start)
    if length <= COLLINEAR_TOLERANCE_M:
        return False
    tangent = (first[2:4] - start) / length
    offsets = second[:4].reshape(2, 2) - start
    normal = np.array([-tangent[1], tangent[0]])
    if np.any(np.abs(offsets @ normal) > COLLINEAR_TOLERANCE_M):
        return False
    low, high = sorted(offsets @ tangent)
    return bool(min(length, high) - max(0.0, low) > COLLINEAR_TOLERANCE_M)


def _ordered_segments(segments: np.ndarray) -> np.ndarray:
    """Canonicalize endpoints and edge order for reproducible closest-point ties.

    Returns:
        The canonical segment array.
    """
    ordered = segments.copy()
    for edge in ordered:
        if tuple(edge[:2]) > tuple(edge[2:4]):
            edge[:4] = edge[[2, 3, 0, 1]]
            edge[4:] *= -1
    return ordered[np.lexsort(ordered[:, :4].T[::-1])]


def group_physical_walls(
    obstacles: np.ndarray, group_ends: np.ndarray | None
) -> tuple[np.ndarray, np.ndarray]:
    """Merge each supplied border, unifying groups that share a collinear interval.

    Polygon components have explicit groups. Without grouping, contiguous
    collinear segments form one border, with one group per surviving segment.
    Shared intervals unify overlapping representations such as an SVG edge and
    an automatic map boundary. Parallel walls and corner-only meetings stay distinct.

    Returns:
        Canonically ordered segments and cumulative group ends.
    """
    if not len(obstacles):
        return obstacles.reshape(0, 6), np.empty(0, dtype=np.intp)
    if not np.all(np.isfinite(obstacles)):
        raise ValueError("Grouped wall geometry must be finite")
    if group_ends is None:
        merged = _ordered_segments(merge_collinear_segments(_ordered_segments(obstacles)))
        return merged, np.arange(1, len(merged) + 1, dtype=np.intp)

    groups = []
    for group in np.split(obstacles, group_ends[:-1]):
        group = merge_collinear_segments(_ordered_segments(group))
        index = 0
        while index < len(groups):
            previous = groups[index]
            if any(_overlap(a, b) for a in group for b in previous):
                group = merge_collinear_segments(np.concatenate((group, groups.pop(index))))
                index = 0
            else:
                index += 1
        groups.append(_ordered_segments(group))
    groups.sort(key=lambda walls: tuple(walls[0, :4]))
    return np.concatenate(groups), np.cumsum([len(group) for group in groups], dtype=np.intp)
