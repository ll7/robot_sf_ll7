"""Unit witnesses for the opt-in ``wall_point_exponential_v4`` pedestrian wall law.

The law is the wall term of Moussaid et al. (2009, Proc. R. Soc. B 276:2755-2762,
doi:10.1098/rspb.2009.0405): ``a * exp(-d_w / b)`` with ``a = 3 m/s^2`` and
``b = 0.1 m``. Here ``d_w`` is the distance between the body edge and the wall,
and each straight or convex piece of wall acts once, from its nearest point.
No test steps a seeded simulator.
"""

from math import exp, hypot

import numpy as np
import pytest
from pysocialforce import Simulator, forces
from pysocialforce.config import (
    DEFAULT_OBSTACLE_FORCE_LAW,
    LEGACY_SHIFTED_GRADIENT_V1,
    OBSTACLE_FORCE_LAW_VERSIONS,
    WALL_POINT_EXPONENTIAL_V4,
    ObstacleForceConfig,
)

from robot_sf.sim.fast_pysf_wrapper import FastPysfWrapper

RADIUS = 0.28
AMPLITUDE = 3.0  # m/s^2, Moussaid et al. 2009
DECAY = 0.1  # m, Moussaid et al. 2009


def _rows(lines):
    """Return raw obstacle rows ``(x1, y1, x2, y2, ortho_x, ortho_y)`` for pysf lines."""
    return Simulator(state=np.empty((0, 7)), obstacles=list(lines)).get_raw_obstacles()


def _rect(x0, y0, x1, y1):
    """Return a rectangle as four pysf lines ``(x_start, x_end, y_start, y_end)``."""
    return [(x0, x1, y0, y0), (x1, x1, y0, y1), (x1, x0, y1, y1), (x0, x0, y1, y0)]


def _force(lines, point, radius=RADIUS):
    """Return the scaled law output (default factor 10) at one point."""
    out = np.zeros((1, 2))
    forces.all_obstacle_forces_for_law(
        out,
        np.asarray([point], dtype=float),
        _rows(lines),
        radius,
        WALL_POINT_EXPONENTIAL_V4,
    )
    return out[0] * ObstacleForceConfig().factor


def _expected(clearance):
    """Return the published magnitude at one body-edge clearance."""
    return AMPLITUDE * exp(-clearance / DECAY)


def test_law_is_registered_and_not_the_default():
    """The law is selectable by name and missing selectors keep the legacy law."""
    assert WALL_POINT_EXPONENTIAL_V4 == "wall_point_exponential_v4"
    assert WALL_POINT_EXPONENTIAL_V4 in OBSTACLE_FORCE_LAW_VERSIONS
    assert DEFAULT_OBSTACLE_FORCE_LAW == LEGACY_SHIFTED_GRADIENT_V1
    assert ObstacleForceConfig().law_version == LEGACY_SHIFTED_GRADIENT_V1


@pytest.mark.parametrize("clearance", [0.0, 0.05, 0.12, 0.3, 0.6])
def test_straight_wall_matches_published_exponential(clearance):
    """A straight wall pushes along its normal with ``3 exp(-clearance / 0.1)`` m/s^2."""
    force = _force([(0.0, 10.0, 0.0, 0.0)], (5.0, RADIUS + clearance))
    assert force[0] == pytest.approx(0.0, abs=1e-12)
    assert force[1] == pytest.approx(_expected(clearance), rel=1e-9)


def test_wall_split_into_pieces_counts_once():
    """Cutting a straight wall into three segments does not change the force."""
    whole = _force([(0.0, 10.0, 0.0, 0.0)], (5.2, 0.5))
    pieces = _force(
        [(0.0, 5.0, 0.0, 0.0), (5.0, 5.4, 0.0, 0.0), (5.4, 10.0, 0.0, 0.0)],
        (5.2, 0.5),
    )
    np.testing.assert_allclose(pieces, whole, rtol=1e-9, atol=1e-12)


def test_wall_block_acts_from_its_facing_side_only():
    """Side faces, far corners and the hidden back face of a thin block add nothing."""
    block = _rect(0.0, -0.2, 10.0, 0.0)
    force = _force(block, (9.95, 0.4))
    np.testing.assert_allclose(force, [0.0, _expected(0.4 - RADIUS)], rtol=1e-9, atol=1e-12)


def test_convex_corner_acts_as_one_point():
    """In the corner region both faces share the corner; it counts once."""
    block = _rect(0.0, 0.0, 2.0, 2.0)
    point = (2.3, 2.4)
    distance = hypot(0.3, 0.4)
    expected = _expected(distance - RADIUS) * np.array([0.3, 0.4]) / distance
    np.testing.assert_allclose(_force(block, point), expected, rtol=1e-9)


def test_inside_corner_of_two_walls_sums_both_walls():
    """Two walls that meet in a room corner are two walls: their pushes add."""
    walls = [(0.0, 10.0, 0.0, 0.0), (0.0, 0.0, 0.0, 10.0)]
    force = _force(walls, (0.45, 0.6))
    np.testing.assert_allclose(
        force, [_expected(0.45 - RADIUS), _expected(0.6 - RADIUS)], rtol=1e-9
    )


def test_door_centreline_has_no_sideways_force_and_weak_braking():
    """On the centreline of a 0.8 m door the jambs cancel sideways and brake weakly.

    The braking stays far below the walking drive of 2.6 m/s^2 (1.3 m/s over a
    relaxation time of 0.5 s), so a walker cannot be held in front of the door.
    """
    door = _rect(10.0, 0.4, 10.2, 6.0) + _rect(10.0, -6.0, 10.2, -0.4)
    strongest = 0.0
    for x in np.linspace(8.0, 10.0, 81):
        force = _force(door, (x, 0.0))
        assert force[1] == pytest.approx(0.0, abs=1e-9)
        assert force[0] <= 1e-12
        strongest = max(strongest, -force[0])
    assert 0.2 < strongest < 1.0


def test_force_is_continuous_along_a_path_around_a_corner():
    """Walking past a corner changes the force smoothly (no jump between cases)."""
    block = _rect(0.0, 0.0, 2.0, 2.0)
    angles = np.linspace(-0.4, np.pi / 2 + 0.4, 4001)
    path = np.column_stack([2.0 + 0.45 * np.cos(angles), 2.0 + 0.45 * np.sin(angles)])
    values = np.array([_force(block, point) for point in path])
    jumps = np.linalg.norm(np.diff(values, axis=0), axis=1)
    assert jumps.max() < 5e-3


def test_cutoff_and_overlap_are_finite():
    """Beyond the cutoff the force is zero; with the body in the wall it stays finite."""
    wall = [(0.0, 10.0, 0.0, 0.0)]
    cutoff = forces.WALL_POINT_EXPONENTIAL_RANGE_M
    assert np.all(_force(wall, (5.0, RADIUS + cutoff + 1e-6)) == 0.0)
    overlapping = _force(wall, (5.0, 0.1))
    assert overlapping[1] == pytest.approx(_expected(0.1 - RADIUS), rel=1e-9)
    assert np.all(np.isfinite(_force(wall, (5.0, 0.0))))


def test_single_segment_dispatch_uses_the_same_law():
    """The one-segment entry point returns the unscaled published magnitude."""
    fx, fy = forces.obstacle_force_for_law(
        (0.0, 0.0, 10.0, 0.0), (0.0, 1.0), (5.0, 0.5), RADIUS, WALL_POINT_EXPONENTIAL_V4
    )
    assert fx == pytest.approx(0.0, abs=1e-12)
    assert fy * ObstacleForceConfig().factor == pytest.approx(_expected(0.5 - RADIUS), rel=1e-9)


def test_simulator_force_and_query_wrapper_agree_and_report_parameters():
    """The stepping force, the query adapter and the metadata describe one law."""
    door = _rect(10.0, 0.4, 10.2, 6.0) + _rect(10.0, -6.0, 10.2, -0.4)
    state = np.array([[9.7, 0.1, 1.0, 0.0, 14.0, 0.0]])
    simulation = Simulator(state=state, obstacles=door)
    simulation.config.obstacle_force_config.law_version = WALL_POINT_EXPONENTIAL_V4
    simulation.peds.agent_radius = RADIUS
    obstacle_force = next(f for f in simulation.forces if isinstance(f, forces.ObstacleForce))
    stepped = obstacle_force()[0]
    np.testing.assert_allclose(stepped, _force(door, (9.7, 0.1)), rtol=1e-9)

    wrapper = FastPysfWrapper(simulation)
    queried = wrapper._compute_obstacle_force_at_point(np.array([9.7, 0.1]))
    np.testing.assert_allclose(queried, stepped, rtol=1e-9)

    for metadata in (obstacle_force.law_metadata(), wrapper.obstacle_force_law_metadata()):
        assert metadata["law_version"] == WALL_POINT_EXPONENTIAL_V4
        assert metadata["geometry_convention"] == "nearest_point_per_visible_wall_piece"
        assert metadata["radius_convention"] == "physical_body_edge_clearance"
        assert metadata["parameters"]["amplitude_m_s2"] == pytest.approx(AMPLITUDE)
        assert metadata["parameters"]["decay_m"] == pytest.approx(DECAY)
        assert metadata["parameters"]["range_m"] == forces.WALL_POINT_EXPONENTIAL_RANGE_M
