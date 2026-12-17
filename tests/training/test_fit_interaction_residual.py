"""Check the development split, training target and fitted response."""

import numpy as np
import pytest

from scripts.training.collect_predictive_hardcase_data import Frame
from scripts.training.fit_interaction_residual import (
    HELD_OUT,
    fit_coefficients,
    samples,
    training_world,
)

pytestmark = pytest.mark.new_feature_no_base(
    reason="The parent has no interaction residual training recipe."
)


def test_training_excludes_whole_families_and_uses_campaign_world():
    _, scenarios = training_world()
    families = {s["metadata"]["archetype"] for s in scenarios}
    assert families.isdisjoint(HELD_OUT)
    assert (len(scenarios), len(families)) == (41, 29)
    for scenario in scenarios:
        assert scenario["simulation_config"]["ped_radius"] == 0.28
        assert scenario["robot_config"]["radius"] == 0.35
        assert scenario["robot_config"]["max_linear_speed"] == 1.67


def test_fit_uses_only_valid_targets_and_separate_leads():
    design = np.array([[[1.0], [0.0]], [[2.0], [0.0]]])
    residual = np.array([[[0.1, 0], [30, 0]], [[40, 0], [0.6, 0]]])
    valid = np.array([[True, False], [False, True]])
    np.testing.assert_allclose(fit_coefficients(design, residual, valid), [[0.1], [0.3]])
    valid[:, 1] = False
    with pytest.raises(ValueError, match="step 2"):
        fit_coefficients(design, residual, valid)


def test_training_history_is_causal_and_respawns_are_masked():
    def frame(x, speed, actor):
        return Frame(
            robot_pos=np.zeros(2),
            robot_heading=0.0,
            robot_speed=np.zeros(2),
            goal_current=np.ones(2),
            ped_positions_world=np.array([[x, 0]]),
            ped_velocities_ego=np.array([[speed, 0]]),
            ped_count=1,
            ped_ids=(actor,),
        )

    frames = [frame(0, 0.5, "a"), frame(0.1, 1, "a"), frame(8, 1, "b")]
    x, y, mask = samples(frames, 1, history=True)
    np.testing.assert_allclose(x[:, 0, 4:].sum(axis=-1), [0, 5], atol=1e-6)
    np.testing.assert_allclose(y[0, 0], [0.05, 0], atol=1e-6)
    assert mask.tolist() == [[True], [False]]


def test_long_fit_keeps_short_windows_and_masks_missing_leads():
    frames = [
        Frame(
            robot_pos=np.zeros(2),
            robot_heading=0.0,
            robot_speed=np.zeros(2),
            goal_current=np.ones(2),
            ped_positions_world=np.array([[k / 10, 0]]),
            ped_velocities_ego=np.array([[1.0, 0]]),
            ped_count=1,
            ped_ids=("a",),
        )
        for k in range(22)
    ]
    x, y, valid = samples(frames, 20, history=False)
    assert x.shape == (14, 2, 4)
    np.testing.assert_array_equal(valid.sum(0), [14] * 8 + [2] * 12)
    np.testing.assert_allclose(y[valid], 0, atol=3e-7)
