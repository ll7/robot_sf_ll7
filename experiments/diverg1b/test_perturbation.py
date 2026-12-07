"""Small geometry checks for the experiment's pre-action intervention."""

from types import SimpleNamespace

import numpy as np
import pytest

from experiments.diverg1b.acquire import execution_marker
from experiments.diverg1b.perturbation import InvalidStart, shifted_position


class OpenMap:
    """Square map with no interior obstacles."""

    width = 10.0
    height = 10.0
    obstacles = []
    obstacle_polygons = []

    def get_map_bounds(self):
        """Return the bounds in simulator coordinate order."""
        return 0.0, self.width, 0.0, self.height


def simulator(second_x):
    """Build the smallest state accepted by the reset-clearance functions."""
    return SimpleNamespace(
        ped_pos=np.array([[2.0, 2.0], [second_x, 2.0]]),
        config=SimpleNamespace(ped_radius=0.4),
        robots=[SimpleNamespace(pose=((5.0, 5.0), 0.0), config=SimpleNamespace(radius=0.4))],
        map_def=OpenMap(),
    )


def test_candidate_moves_only_positive_x_and_preserves_input():
    """The candidate changes one coordinate while leaving the source intact."""
    sim = simulator(4.0)
    np.testing.assert_array_equal(shifted_position(sim, 0.01), [2.01, 2.0])
    np.testing.assert_array_equal(sim.ped_pos, [[2.0, 2.0], [4.0, 2.0]])


def test_candidate_rejects_new_pedestrian_overlap():
    """A shift into a previously clear pedestrian footprint fails closed."""
    sim = simulator(2.85)
    with pytest.raises(InvalidStart, match="creates a new pedestrian overlap"):
        shifted_position(sim, 0.1)
    np.testing.assert_array_equal(sim.ped_pos, [[2.0, 2.0], [2.85, 2.0]])


def test_optional_reset_provenance_does_not_hide_checkpoint_fallback():
    """Uncollected reset logs are independent of whether PPO ran its checkpoint."""
    record = {
        "algorithm_metadata": {
            "simulation_step_trace": {
                "reset": {
                    "spawn": {
                        "status": "unavailable",
                        "reason": "spawn_sampler_decision_not_retained",
                    },
                },
            },
            "paired_effect_metric_producer": {"fields": {"rate": {"status": "unavailable"}}},
            "planner_runtime": {"checkpoint_provenance": {"fallback_triggered": False}},
        },
    }
    assert execution_marker(record, "ppo") is None
    record["algorithm_metadata"]["planner_runtime"]["checkpoint_provenance"][
        "fallback_triggered"
    ] = True
    marker = execution_marker(record, "ppo")
    assert marker and marker[0].endswith(".fallback_triggered")
