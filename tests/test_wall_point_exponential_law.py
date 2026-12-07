"""Unit witnesses for the opt-in wall-point exponential pedestrian wall laws.

Both laws use the wall term ``a * exp(-d_w / b)`` of Moussaid et al. with
``b = 0.1 m`` and apply it once per visible straight or convex wall piece, from
that piece's nearest point:

- ``wall_point_exponential_v4`` is the 2010 statement as printed (PLoS ONE
  5(4):e10047, doi:10.1371/journal.pone.0010047): ``a = 10 m/s^2`` and ``d_w``
  measured from the pedestrian centre.
- ``wall_point_exponential_v4_body_edge`` uses ``a = 3 m/s^2`` (Proc. R. Soc. B
  276:2755-2762, doi:10.1098/rspb.2009.0405) and measures ``d_w`` from the body
  edge, the convention of Helbing, Farkas and Vicsek (2000).

Expected values are written out from these published numbers. No test steps a
seeded simulator.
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
    WALL_POINT_EXPONENTIAL_V4_BODY_EDGE,
    ObstacleForceConfig,
)

from robot_sf.sim.fast_pysf_wrapper import FastPysfWrapper

RADIUS = 0.28
DECAY = 0.1  # m, both papers
LAWS = [WALL_POINT_EXPONENTIAL_V4, WALL_POINT_EXPONENTIAL_V4_BODY_EDGE]


def _rows(lines):
    """Return raw obstacle rows ``(x1, y1, x2, y2, ortho_x, ortho_y)`` for pysf lines."""
    return Simulator(state=np.empty((0, 7)), obstacles=list(lines)).get_raw_obstacles()


def _rect(x0, y0, x1, y1):
    """Return a rectangle as four pysf lines ``(x_start, x_end, y_start, y_end)``."""
    return [(x0, x1, y0, y0), (x1, x1, y0, y1), (x1, x0, y1, y1), (x0, x0, y1, y0)]


DOOR_08 = _rect(10.0, 0.4, 10.2, 6.0) + _rect(10.0, -6.0, 10.2, -0.4)


def _force(law, lines, point, radius=RADIUS):
    """Return the scaled law output (default factor 10) at one point."""
    out = np.zeros((1, 2))
    forces.all_obstacle_forces_for_law(
        out, np.asarray([point], dtype=float), _rows(lines), radius, law
    )
    return out[0] * ObstacleForceConfig().factor


def _expected(law, centre_distance):
    """Return the published magnitude at one distance between centre and wall point."""
    if law == WALL_POINT_EXPONENTIAL_V4:
        return 10.0 * exp(-centre_distance / DECAY)
    return 3.0 * exp(-(centre_distance - RADIUS) / DECAY)


def test_laws_are_registered_and_not_the_default():
    """Both laws are selectable by name and missing selectors keep the legacy law."""
    assert WALL_POINT_EXPONENTIAL_V4 == "wall_point_exponential_v4"
    assert WALL_POINT_EXPONENTIAL_V4_BODY_EDGE == "wall_point_exponential_v4_body_edge"
    assert set(LAWS) <= OBSTACLE_FORCE_LAW_VERSIONS
    assert DEFAULT_OBSTACLE_FORCE_LAW == LEGACY_SHIFTED_GRADIENT_V1
    assert ObstacleForceConfig().law_version == LEGACY_SHIFTED_GRADIENT_V1


@pytest.mark.parametrize("law", LAWS)
@pytest.mark.parametrize("centre_distance", [0.28, 0.33, 0.40, 0.58, 0.73])
def test_straight_wall_matches_published_exponential(law, centre_distance):
    """A straight wall pushes along its normal with the published exponential."""
    force = _force(law, [(0.0, 10.0, 0.0, 0.0)], (5.0, centre_distance))
    assert force[0] == pytest.approx(0.0, abs=1e-12)
    assert force[1] == pytest.approx(_expected(law, centre_distance), rel=1e-9)


def test_published_magnitudes_at_body_contact_and_at_thirty_centimetres():
    """Hand values: 10 exp(-2.8) and 10 exp(-3) from the centre; 3 and 3 exp(-0.2) from the edge."""
    wall = [(0.0, 10.0, 0.0, 0.0)]
    assert _force(WALL_POINT_EXPONENTIAL_V4, wall, (5.0, 0.28))[1] == pytest.approx(0.608, abs=1e-3)
    assert _force(WALL_POINT_EXPONENTIAL_V4, wall, (5.0, 0.30))[1] == pytest.approx(0.498, abs=1e-3)
    edge = WALL_POINT_EXPONENTIAL_V4_BODY_EDGE
    assert _force(edge, wall, (5.0, 0.28))[1] == pytest.approx(3.0, abs=1e-9)
    assert _force(edge, wall, (5.0, 0.30))[1] == pytest.approx(2.456, abs=1e-3)


@pytest.mark.parametrize("law", LAWS)
def test_wall_split_into_pieces_counts_once(law):
    """Cutting a straight wall into three segments does not change the force."""
    whole = _force(law, [(0.0, 10.0, 0.0, 0.0)], (5.2, 0.5))
    pieces = _force(
        law,
        [(0.0, 5.0, 0.0, 0.0), (5.0, 5.4, 0.0, 0.0), (5.4, 10.0, 0.0, 0.0)],
        (5.2, 0.5),
    )
    assert whole[1] > 0.0
    np.testing.assert_allclose(pieces, whole, rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("law", LAWS)
def test_wall_block_acts_from_its_facing_side_only(law):
    """Side faces, far corners and the hidden back face of a thin block add nothing."""
    block = _rect(0.0, -0.2, 10.0, 0.0)
    force = _force(law, block, (9.95, 0.4))
    np.testing.assert_allclose(force, [0.0, _expected(law, 0.4)], rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("law", LAWS)
def test_convex_corner_acts_as_one_point(law):
    """In the corner region both faces share the corner; it counts once."""
    block = _rect(0.0, 0.0, 2.0, 2.0)
    distance = hypot(0.3, 0.4)
    expected = _expected(law, distance) * np.array([0.3, 0.4]) / distance
    np.testing.assert_allclose(_force(law, block, (2.3, 2.4)), expected, rtol=1e-9)


@pytest.mark.parametrize("law", LAWS)
def test_inside_corner_of_two_walls_sums_both_walls(law):
    """Two walls that meet in a room corner are two walls: their pushes add."""
    walls = [(0.0, 10.0, 0.0, 0.0), (0.0, 0.0, 0.0, 10.0)]
    force = _force(law, walls, (0.45, 0.6))
    np.testing.assert_allclose(force, [_expected(law, 0.45), _expected(law, 0.6)], rtol=1e-9)


@pytest.mark.parametrize(
    ("law", "weakest_peak", "strongest_peak"),
    [(WALL_POINT_EXPONENTIAL_V4, 0.05, 0.3), (WALL_POINT_EXPONENTIAL_V4_BODY_EDGE, 0.3, 1.0)],
)
def test_door_centreline_has_no_sideways_force_and_weak_braking(law, weakest_peak, strongest_peak):
    """On the centreline of a 0.8 m door the jambs cancel sideways and brake weakly.

    The braking stays far below the walking drive of 2.6 m/s^2 (1.3 m/s over a
    relaxation time of 0.5 s), so a walker cannot be held in front of the door.
    """
    strongest = 0.0
    for x in np.linspace(8.0, 10.0, 81):
        force = _force(law, DOOR_08, (x, 0.0))
        assert force[1] == pytest.approx(0.0, abs=1e-9)
        assert force[0] <= 1e-12
        strongest = max(strongest, -force[0])
    assert weakest_peak < strongest < strongest_peak


@pytest.mark.parametrize("law", LAWS)
def test_force_is_continuous_along_a_path_around_a_corner(law):
    """Walking past a corner changes the force smoothly (no jump between cases)."""
    block = _rect(0.0, 0.0, 2.0, 2.0)
    angles = np.linspace(-0.4, np.pi / 2 + 0.4, 4001)
    path = np.column_stack([2.0 + 0.45 * np.cos(angles), 2.0 + 0.45 * np.sin(angles)])
    values = np.array([_force(law, block, point) for point in path])
    assert np.linalg.norm(values, axis=1).min() > 0.05
    jumps = np.linalg.norm(np.diff(values, axis=0), axis=1)
    assert jumps.max() < 5e-3


def test_cutoffs_and_wall_overlap_are_finite():
    """Beyond the cutoff the force is zero; with the body in the wall it stays finite."""
    wall = [(0.0, 10.0, 0.0, 0.0)]
    centre, edge = LAWS
    assert forces.WALL_POINT_EXPONENTIAL_CENTRE_RANGE_M == 0.8
    assert forces.WALL_POINT_EXPONENTIAL_BODY_EDGE_RANGE_M == 0.5
    assert _force(centre, wall, (5.0, 0.79))[1] > 0.0
    assert np.all(_force(centre, wall, (5.0, 0.81)) == 0.0)
    assert _force(edge, wall, (5.0, RADIUS + 0.49))[1] > 0.0
    assert np.all(_force(edge, wall, (5.0, RADIUS + 0.51)) == 0.0)
    for law in LAWS:
        assert _force(law, wall, (5.0, 0.1))[1] == pytest.approx(_expected(law, 0.1), rel=1e-9)
        assert np.all(np.isfinite(_force(law, wall, (5.0, 0.0))))


@pytest.mark.parametrize("law", LAWS)
def test_single_segment_dispatch_uses_the_same_law(law):
    """The one-segment entry point returns the unscaled published magnitude."""
    fx, fy = forces.obstacle_force_for_law(
        (0.0, 0.0, 10.0, 0.0), (0.0, 1.0), (5.0, 0.5), RADIUS, law
    )
    assert fx == pytest.approx(0.0, abs=1e-12)
    assert fy * ObstacleForceConfig().factor == pytest.approx(_expected(law, 0.5), rel=1e-9)


@pytest.mark.parametrize(
    ("law", "amplitude", "cutoff", "radius_convention"),
    [
        (WALL_POINT_EXPONENTIAL_V4, 10.0, 0.8, "pedestrian_centre_distance"),
        (WALL_POINT_EXPONENTIAL_V4_BODY_EDGE, 3.0, 0.5, "physical_body_edge_clearance"),
    ],
)
def test_simulator_force_and_query_wrapper_agree_and_report_parameters(
    law, amplitude, cutoff, radius_convention
):
    """The stepping force, the query adapter and the metadata describe one law."""
    state = np.array([[9.7, 0.1, 1.0, 0.0, 14.0, 0.0]])
    simulation = Simulator(state=state, obstacles=DOOR_08)
    simulation.config.obstacle_force_config.law_version = law
    simulation.peds.agent_radius = RADIUS
    obstacle_force = next(f for f in simulation.forces if isinstance(f, forces.ObstacleForce))
    stepped = obstacle_force()[0]
    assert np.linalg.norm(stepped) > 0.05
    np.testing.assert_allclose(stepped, _force(law, DOOR_08, (9.7, 0.1)), rtol=1e-9)

    wrapper = FastPysfWrapper(simulation)
    queried = wrapper._compute_obstacle_force_at_point(np.array([9.7, 0.1]))
    np.testing.assert_allclose(queried, stepped, rtol=1e-9)

    for metadata in (obstacle_force.law_metadata(), wrapper.obstacle_force_law_metadata()):
        assert metadata["law_version"] == law
        assert metadata["geometry_convention"] == "nearest_point_per_visible_wall_piece"
        assert metadata["radius_convention"] == radius_convention
        assert metadata["parameters"]["amplitude_m_s2"] == pytest.approx(amplitude)
        assert metadata["parameters"]["decay_m"] == pytest.approx(DECAY)
        assert metadata["parameters"]["range_m"] == cutoff
