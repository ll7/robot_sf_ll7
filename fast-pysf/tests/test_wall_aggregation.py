"""Regression tests for the pedestrian simulator's wall-force geometry."""

import numpy as np
import pytest
from pysocialforce.config import (
    CAPPED_SEGMENT_SUM_V1,
    HELBING_MOLNAR_1995_BORDER_V1,
    LEGACY_SHIFTED_GRADIENT_V1,
    MERGED_COLLINEAR_SEGMENTS_V1,
    NEAREST_WALL_POINT_V1,
    SimulatorConfig,
)
from pysocialforce.simulator import Simulator

STRAIGHT = [(-3.0, 3.0, 0.0, 0.0)]
SPLIT = [(-3.0, 0.0, 0.0, 0.0), (0.0, 1.0, 0.0, 0.0), (1.0, 3.0, 0.0, 0.0)]
POSITIONS = [(0.0, 0.5), (0.3, 0.5), (-1.0, 0.5)]


def _simulator(lines, law=None, positions=POSITIONS, **kwargs):
    config = SimulatorConfig()
    config.obstacle_force_config.law_version = law
    state = np.array([[x, y, 0.0, 0.5, x, y + 5.0, 0.5] for x, y in positions])
    return Simulator(state, obstacles=lines, config=config, **kwargs)


@pytest.mark.parametrize(
    "law",
    [MERGED_COLLINEAR_SEGMENTS_V1, NEAREST_WALL_POINT_V1, HELBING_MOLNAR_1995_BORDER_V1],
)
def test_straight_wall_split_and_overlap_invariance(law):
    """Touching and overlapping pieces represent the same continuous wall."""
    expected = _simulator(STRAIGHT, law).forces[2]()
    for pieces in (SPLIT, SPLIT + [(2.5, -2.0, 0.0, 0.0)]):
        actual = _simulator(pieces, law, obstacle_group_sizes=(len(pieces),)).forces[2]()
        np.testing.assert_allclose(actual, expected, rtol=0.0, atol=1e-12)


def test_legacy_and_cap_at_shared_projection_and_off_junction():
    """Keep the legacy overlap multiplier and preserve the capped sum direction."""
    split = [(-3.0, 0.0, 0.0, 0.0), (0.0, 3.0, 0.0, 0.0)]
    base = _simulator(STRAIGHT).forces[2]()
    legacy = _simulator(split).forces[2]()
    capped = _simulator(split, CAPPED_SEGMENT_SUM_V1).forces[2]()
    np.testing.assert_array_equal(legacy, _simulator(split, LEGACY_SHIFTED_GRADIENT_V1).forces[2]())
    np.testing.assert_allclose(base[0], [0.0, 10.0 * 0.5 / (0.5 + 0.57) ** 4])
    np.testing.assert_allclose(legacy[0], 2.0 * base[0], atol=1e-12)
    np.testing.assert_allclose(capped[0], base[0], atol=1e-12)
    np.testing.assert_allclose(
        capped[1] / np.linalg.norm(capped[1]), legacy[1] / np.linalg.norm(legacy[1])
    )
    assert abs(capped[1, 0]) > 0.1
    np.testing.assert_allclose(np.linalg.norm(capped[1]), np.linalg.norm(base[1]))


def test_collinear_union_preserves_gap_and_parallel_wall_on_replacement():
    """Apply the union to updated geometry and leave independent walls active."""
    lines = [(-3.0, -0.5, 0.0, 0.0), (0.5, 3.0, 0.0, 0.0), (-3.0, 3.0, -0.3, -0.3)]
    sim = _simulator(SPLIT, MERGED_COLLINEAR_SEGMENTS_V1)
    sim.env.obstacles = lines + [lines[-1]]
    np.testing.assert_allclose(sim.forces[2](), _simulator(lines).forces[2](), atol=1e-12)


def test_published_border_law_sums_distinct_groups_with_analytic_magnitude():
    """Count one nearest edge per polygon and add forces from distinct borders."""
    parallel = [(-3.0, 3.0, -0.4, -0.4)]
    p = [(0.3, 0.5)]
    grouped = _simulator(
        SPLIT + parallel, HELBING_MOLNAR_1995_BORDER_V1, p, obstacle_group_sizes=(3, 1)
    )
    expected_y = 50.0 * (np.exp(-0.5 / 0.2) + np.exp(-0.9 / 0.2))
    np.testing.assert_allclose(grouped.forces[2](), [[0.0, expected_y]], atol=1e-12)
    assert grouped.obstacle_force_law_metadata()["geometry_convention"] == (
        "nearest_finite_segment_point_per_border"
    )
