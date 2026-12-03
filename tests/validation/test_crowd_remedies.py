"""Regression witnesses for the experimental native crowd profiles."""

import numpy as np
from pysocialforce.simulator import Simulator

from robot_sf.research.emergent_phenomena import released_default_config
from scripts.validation.crowd_remedies import Opening, remedy_factory


def _sim(state, **options):
    sim = Simulator(
        np.array(state, dtype=float),
        config=released_default_config(),
        make_forces=remedy_factory(**options),
    )
    sim.peds.assign_desired_speeds(np.full(len(state), 1.3))
    return sim


def test_fluctuation_replays_by_seed_without_consuming_force_queries():
    """A repeat reconstructs the stream, and force queries cannot advance it."""
    state = [[-3, 0, 0.65, 0, 4, 0, 0.5]]

    def run(seed, *, query=False):
        sim = _sim(state, seed=seed, fluctuation=0.15)
        trajectory = []
        for _ in range(24):
            if query:
                sim.compute_forces()
                sim.compute_force_components()
            sim.step()
            trajectory.append(sim.peds.state.copy())
        return np.array(trajectory).tobytes()

    assert run(4461) == run(4461, query=True)
    assert run(4461) != run(4462), "different seeds must change the trajectory"


def test_yielding_waits_for_committed_walker_then_hands_off():
    """Timeout reserves the next turn while the occupied opening drains."""
    sim = _sim(
        [
            [-0.1, 0, 0.65, 0, 4, 0, 0.5],
            [1.1, 0, -0.65, 0, -4, 0, 0.5],
            [-1.1, 0, 0.65, 0, 4, 0, 0.5],
        ],
        seed=4461,
        opening=Opening(1.2, 0, wait_s=0.15),
    )

    def drive():
        return sim.compute_force_components().components[0].values[:, 0]

    assert drive()[0] > 0, "committed walker must retain forward drive"
    assert drive()[1] > 0, "approaching opponent must brake while occupied"
    assert drive()[2] > 0, "same-direction follower may enter before handoff"
    sim.t += 2
    assert drive()[1] > 0, "waiting deadline cannot admit against an occupant"
    assert drive()[2] < 0, "the current stream must stop admitting before handoff"
    sim.peds.state[0, 0] = 0.6
    sim.t += 1
    assert drive()[1] < 0, "the waiting stream must get the next turn after clearance"
    assert drive()[2] < 0, "the old stream must yield after handoff"
    sim.peds.state[0, 0] = 0.1
    sim.t += 1
    assert drive()[1] > 0, "reservation cannot overrule an opposing occupant"


def test_ttc_only_repels_a_projected_collision():
    """A closing pair gets the TTC gradient and a co-moving pair gets zero."""
    sim = _sim(
        [[-1, 0, 0.5, 0, 4, 0, 0.5], [1, 0, -0.5, 0, -4, 0, 0.5]],
        seed=4461,
        anticipation=True,
    )
    # A 1.30 m disc gap closes at 1 m/s. The TTC derivative is 1 s/m.
    expected = 1.5 * np.exp(-1.3 / 3) / 1.3**2 * (2 / 1.3 + 1 / 3)
    pair_force = sim.forces[1]
    np.testing.assert_allclose(pair_force(), [[-expected, 0], [expected, 0]], atol=1e-12)
    sim.peds.state[1, 2] = 0.5
    np.testing.assert_array_equal(pair_force(), np.zeros((2, 2)))


def test_contact_compresses_normally_and_damps_relative_slide():
    """Contact is equal and opposite, with zero acceleration beyond contact."""
    sim = _sim(
        [[0, 0, 0, 0, 4, 0, 0.5], [0.6, 0, 0, 1, 4, 0, 0.5]],
        seed=4461,
        contact=True,
    )
    # A 0.10 m overlap and 1 m/s slide imply 5 m/s² normal and 0.8 m/s² tangent.
    pair_force = sim.forces[-1]
    np.testing.assert_allclose(pair_force(), [[-5, 0.8], [5, -0.8]], atol=1e-12)
    sim.peds.state[1, 0] = 0.8
    np.testing.assert_array_equal(pair_force(), np.zeros((2, 2)))
