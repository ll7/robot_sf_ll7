"""Regression controls for the uncertain-crossing planner observation boundary."""

from pathlib import Path

import numpy as np
import pytest

from robot_sf.training.scenario_loader import load_scenarios
from tests.validation.run_issue_10521_uncertain_crossing import (
    observe_policy,
    validate_observations,
)


def test_crossing_map_resolves_beside_scenario() -> None:
    """Keep the development-only map with its opt-in scenario."""
    repo_root = Path(__file__).resolve().parents[2]
    scenario_path = (
        repo_root / "configs/scenarios/single/issue_10521_uncertain_crossing_dev_v1.yaml"
    )
    (scenario,) = load_scenarios(scenario_path)
    map_path = (scenario_path.parent / scenario["map_file"]).resolve()
    assert map_path == scenario_path.with_suffix(".svg")
    assert map_path.is_file()


def _observe(loss_steps: range) -> tuple[list[dict], list[dict]]:
    """Record the exact arguments received by a downstream policy."""
    received: list[dict] = []
    samples: list[dict] = []
    policy = observe_policy(received.append, loss_steps, samples)
    for step in range(5):
        policy(
            {
                "robot_position": np.array([3.0 + step, 10.0], dtype=np.float32),
                "pedestrians_positions": np.array(
                    [[10.0, 4.0 + step], [0.0, 0.0]], dtype=np.float32
                ),
                "pedestrians_velocities": np.array([[0.0, 1.0], [0.0, 0.0]], dtype=np.float32),
                "pedestrians_count": np.array([1.0], dtype=np.float32),
                "pedestrians_radius": np.array([0.35], dtype=np.float32),
                "occupancy_grid": np.array([[[1, 0]], [[0, 1]], [[1, 1]]], dtype=np.float32),
                "occupancy_grid_meta_channel_indices": np.array([0, 1, -1, 2], dtype=np.int32),
            }
        )
    return received, samples


def test_loss_is_seen_by_planner_only_inside_window() -> None:
    """Check both half-open boundaries and restoration of the current track."""
    received, samples = _observe(range(1, 3))
    assert [int(frame["pedestrians_count"][0]) for frame in received] == [1, 0, 0, 1, 1]
    assert [frame["pedestrians_positions"][0].tolist() for frame in received] == [
        [10.0, 4.0],
        [0.0, 0.0],
        [0.0, 0.0],
        [10.0, 7.0],
        [10.0, 8.0],
    ]
    assert [frame["pedestrians_velocities"][0, 1] for frame in received] == [1, 0, 0, 1, 1]
    assert all(frame["pedestrians_positions"].dtype == np.float32 for frame in received)
    assert all(frame["pedestrians_positions"].shape == (2, 2) for frame in received)
    assert [frame["robot_position"][0] for frame in received] == [3, 4, 5, 6, 7]
    assert [frame["occupancy_grid"][1, 0, 1] for frame in received] == [1, 0, 0, 1, 1]
    assert [frame["occupancy_grid"][2, 0, 1] for frame in received] == [1, 0, 0, 1, 1]
    assert all(frame["occupancy_grid"][0, 0, 0] == 1 for frame in received)
    assert all(sample["source"]["count"] == 1 for sample in samples)
    validate_observations(samples, range(1, 3), expected_count=1)


@pytest.mark.parametrize(
    ("applied_steps", "failure"),
    [(range(0), "loss missing at step 1"), (range(0, 2), "changed outside the window at step 0")],
)
def test_witness_rejects_ignored_or_early_loss(applied_steps: range, failure: str) -> None:
    """Reject missing loss and loss before the declared first planner input."""
    _, samples = _observe(applied_steps)
    with pytest.raises(ValueError, match=failure):
        validate_observations(samples, range(1, 3), expected_count=1)
