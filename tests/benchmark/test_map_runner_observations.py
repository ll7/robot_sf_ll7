"""Tests for the map-runner observation bridge frame transparency (issue #9752)."""

from __future__ import annotations

import numpy as np
import pytest

from robot_sf.benchmark.map_runner.map_runner_observations import normalize_map_observation


def test_normalize_map_observation_preserves_velocity_values_unchanged() -> None:
    """The bridge must mirror flat fields without frame conversion (issue #9752).

    Pedestrian velocities stay ego-frame through normalization; every consumer
    converts to its own working frame. Any future conversion here must be an
    explicit, reviewed contract change.
    """
    flat = {
        "robot_position": [0.0, 0.0],
        "robot_heading": [1.57079632679],
        "robot_speed": [0.0],
        "robot_radius": [0.25],
        "goal_current": [-4.0, 0.0],
        "goal_next": [-4.0, 0.0],
        "pedestrians_positions": [[-2.0, 0.0]],
        "pedestrians_velocities": [[-0.65, -0.04]],
        "pedestrians_count": [1],
        "pedestrians_radius": [0.25],
        "sim_timestep": 0.1,
    }
    nested = normalize_map_observation(flat)
    assert nested["pedestrians"]["velocities"] == [[-0.65, -0.04]]
    assert nested["pedestrians"]["positions"] == [[-2.0, 0.0]]
    np.testing.assert_allclose(
        np.asarray(nested["pedestrians"]["velocities"]),
        np.asarray(flat["pedestrians_velocities"]),
    )


@pytest.mark.parametrize("nested_checkpoint", [False, True])
def test_map_runner_ppo_requires_validity_and_preserves_legacy_inputs(
    monkeypatch, nested_checkpoint: bool
) -> None:
    """The actual PPO runner preserves either source layout and fails before prediction."""
    from types import SimpleNamespace

    from gymnasium import spaces

    from robot_sf.baselines.ppo import PPOPlanner
    from robot_sf.benchmark.map_runner.map_runner import _build_policy

    next_xy = spaces.Box(0, 10, shape=(2,), dtype=np.float32)
    bit_space = spaces.Box(0, 1, shape=(1,), dtype=np.float32)
    received = []

    def predict(obs, *, deterministic):
        assert deterministic
        received.append(obs)
        return np.zeros(2, dtype=np.float32), None

    checkpoint_space = (
        spaces.Dict({"goal": spaces.Dict({"next": next_xy, "next_valid": bit_space})})
        if nested_checkpoint
        else spaces.Dict({"goal_next": next_xy, "goal_next_valid": bit_space})
    )
    model = SimpleNamespace(
        observation_space=checkpoint_space,
        policy_kwargs={
            "features_extractor_kwargs": {"observation_schema": "socnav_goal_next_valid.v1"}
        },
        predict=predict,
    )

    def load_model(planner):
        planner._model = model

    monkeypatch.setattr(PPOPlanner, "_load_model", load_model)
    config = {"obs_mode": "dict", "action_space": "unicycle"}
    policy, _ = _build_policy("ppo", config, robot_kinematics="differential_drive")
    policy._planner_bind_env(SimpleNamespace(observation_space=checkpoint_space))

    robot = {"robot_position": np.array([2.0, 1.0]), "robot_heading": np.array([0.0])}
    for coord, bit in (([0.0, 0.0], 0.0), ([0.0, 0.0], 1.0), ([4.0, 3.0], 1.0)):
        raw_next = np.array(coord, dtype=np.float32)
        validity = np.array([bit], dtype=np.float32)
        flat = {**robot, "goal_next": raw_next, "goal_next_valid": validity}
        nested = {"goal": {"next": raw_next, "next_valid": validity}}
        for obs in (flat, nested):
            policy(obs)
            assert model.observation_space.contains(received[-1])
            aligned = received[-1]
            actual_next = aligned["goal"]["next"] if nested_checkpoint else aligned["goal_next"]
            actual_bit = (
                aligned["goal"]["next_valid"] if nested_checkpoint else aligned["goal_next_valid"]
            )
            np.testing.assert_array_equal(actual_next, raw_next, strict=True)
            np.testing.assert_array_equal(actual_bit, validity, strict=True)

    for bad_bit in (
        None,
        np.float32(0),
        np.array([0], np.int64),
        np.array([0.5], np.float32),
        np.array([np.nan], np.float32),
    ):
        for obs in (
            {**robot, "goal_next": raw_next, "goal_next_valid": bad_bit},
            {"goal": {"next": raw_next, "next_valid": bad_bit}},
        ):
            with pytest.raises(ValueError, match="goal_next_valid"):
                policy(obs)
    with pytest.raises(ValueError, match="goal_next_valid"):
        policy({**robot, "goal_next": raw_next})
    assert len(received) == 6

    model.observation_space = spaces.Dict({"goal_next": next_xy})
    with pytest.raises(ValueError, match="goal_next_valid"):
        policy._planner_bind_env(SimpleNamespace(observation_space=model.observation_space))
    model.policy_kwargs = {}
    with pytest.raises(ValueError, match="PPO checkpoint does not declare observation schema"):
        _build_policy(
            "ppo",
            {**config, "observation_schema": "socnav_goal_next_valid.v1"},
            robot_kinematics="differential_drive",
        )
    legacy_policy, _ = _build_policy("ppo", config, robot_kinematics="differential_drive")
    old_goal = np.zeros(2, dtype=np.float32)
    legacy_policy({**robot, "goal_next": old_goal})
    legacy_policy(
        {**robot, "goal_next": old_goal, "goal_next_valid": np.zeros(1, dtype=np.float32)}
    )
    for payload in received[-2:]:
        assert model.observation_space.contains(payload)
        np.testing.assert_array_equal(payload["goal_next"], old_goal, strict=True)
