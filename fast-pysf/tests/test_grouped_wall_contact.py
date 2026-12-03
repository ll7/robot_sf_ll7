"""Regression witnesses for physical-wall aggregation and swept disc contact."""

import numpy as np
import pysocialforce.config as wall_config
import pytest
from pysocialforce.forces import ObstacleForce
from pysocialforce.simulator import Simulator


def _simulation(borders, state, *, capped=False):
    config = wall_config.SimulatorConfig()
    config.obstacle_force_config.law_version = wall_config.GROUPED_WALL_V1
    config.obstacle_force_config.grouped_wall = wall_config.GroupedWallConfig(
        kernel="inverse_power" if capped else "exponential",
        aggregation="cap" if capped else "sum",
        project_contact=True,
    )
    return Simulator(
        np.array(state, dtype=float),
        obstacles=[edge for group in borders for edge in group],
        config=config,
        obstacle_group_sizes=tuple(map(len, borders)),
    )


def test_cap_is_invariant_to_wall_split_overlap_and_aligned_stack():
    """Cap a physical wall only once, while preserving opposing cancellation."""
    state = [[0.15, 0.5, 0, 0.65, 0.15, 5, 0.5]]
    straight = [[(-2, 2, 0, 0)]]
    subdivided = [[(2, 0, 0, 0), (0, -2, 0, 0), (-1, 1, 0, 0)]]

    def force(borders):
        sim = _simulation(borders, state, capped=True)
        return next(force for force in sim.forces if isinstance(force, ObstacleForce))()[0]

    np.testing.assert_allclose(force(straight), [0, 10 * 0.5 / 1.07**4], atol=1e-12)
    np.testing.assert_allclose(force(subdivided), force(straight), atol=1e-12)
    np.testing.assert_allclose(
        force(subdivided + [[(-2, 2, -0.3, -0.3)]]), force(straight), atol=1e-12
    )
    np.testing.assert_allclose(force(straight + [[(-2, 2, 1, 1)]]), [0, 0], atol=1e-12)


@pytest.mark.parametrize("initial_x, speed", [(-0.36, 1.3), (-0.4, 12.0)])
def test_swept_disc_preserves_side_and_removes_inward_velocity(initial_x, speed):
    """Preserve the tangent speed while preventing a thin-wall crossing."""
    sim = _simulation([[(0, 0, -2, 2)]], [[initial_x, 0, speed, 0.4, 5, 2, 0.5]])
    sim.step()
    x, y, vx, vy = sim.peds.state[0, :4]
    assert x <= -sim.peds.agent_radius + 1e-9
    assert y > 0
    assert vx <= 1e-9
    assert vy > 0


def test_swept_disc_cannot_cut_across_a_jamb_tip():
    """Catch the intermediate capsule entry of an endpoint-clear step."""
    # Both endpoints of the unconstrained move are outside the contact capsule.
    sim = _simulation([[(0, 0, 0, 2)]], [[-1.0, -0.2, 20, 0, 10, -0.2, 0.5]])
    sim.step()
    assert sim.peds.state[0, 1] < -0.35


def test_exported_step_cannot_cut_across_a_second_wall_after_sliding():
    """Keep the recorded chord clear when a resolved slide bends around another wall."""
    start = np.array([0.0057, 0.9760])
    velocity = np.array([1.1721, -0.9106]) / 0.1
    walls = [[(-1.0, 1.0, 0.0, 0.0)], [(0.8, 1.7, 0.9, 0.7)]]
    sim = _simulation(walls, [[*start, *velocity, 5, 2, 0.5]])
    sim.advance_pedestrians(np.zeros((1, 2)))
    delta = sim.peds.pos()[0] - start
    tip = np.array([0.8, 0.9])
    closest_time = np.clip(np.dot(tip - start, delta) / np.dot(delta, delta), 0.0, 1.0)
    assert np.linalg.norm(start + closest_time * delta - tip) >= sim.peds.agent_radius - 1e-9
