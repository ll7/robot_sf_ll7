"""Regression tests for PPO dict observation key normalization."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from gymnasium import spaces as gym_spaces

from robot_sf.baselines.interface import Observation
from robot_sf.baselines.ppo import PPOPlanner, PPOPlannerConfig


class _FakePPOModel:
    """Small Stable-Baselines3-like model double for observation adapter tests."""

    def __init__(self, observation_space: gym_spaces.Dict) -> None:
        self.observation_space = observation_space
        self.last_obs: dict[str, Any] | None = None

    def predict(
        self,
        obs: dict[str, Any],
        *,
        deterministic: bool,
    ) -> tuple[np.ndarray, None]:
        """Capture model-ready observation and return a deterministic velocity action."""
        self.last_obs = obs
        return np.array([0.4, -0.2], dtype=np.float32), None


def _box(shape: tuple[int, ...]) -> gym_spaces.Box:
    """Return a float32 Box leaf for PPO Dict observation spaces."""
    return gym_spaces.Box(low=-np.inf, high=np.inf, shape=shape, dtype=np.float32)


def _bounded_box(shape: tuple[int, ...], low: float, high: float) -> gym_spaces.Box:
    """Return a float32 Box leaf with explicit finite bounds for backfill tests."""
    return gym_spaces.Box(low=low, high=high, shape=shape, dtype=np.float32)


def _planner_with_model(model: _FakePPOModel) -> PPOPlanner:
    """Build a PPOPlanner with a fake loaded model and no checkpoint IO."""
    planner = PPOPlanner(
        PPOPlannerConfig(
            obs_mode="dict",
            action_space="velocity",
            fallback_to_goal=False,
        ),
        defer_model_loading=True,
    )
    planner._model = model
    return planner


@pytest.mark.parametrize("nested", [False, True], ids=["flat", "nested"])
def test_ppo_dict_obs_keeps_nearest_pedestrians(nested: bool) -> None:
    """The policy receives one aligned row per retained pedestrian."""
    slots = 64
    active = 75
    ped_space: dict[str, gym_spaces.Space] = {
        "positions": _box((slots, 2)),
        "velocities": _box((slots, 2)),
        "track_id": gym_spaces.Box(-1, 100, shape=(slots,), dtype=np.int64),
        "count": _bounded_box((1,), low=0, high=slots),
    }
    x = np.arange(active, dtype=np.float32)
    positions = np.column_stack((x, np.full_like(x, 2.0)))
    velocities = np.column_stack((x / 100, -x / 100))
    track_ids = np.arange(active, dtype=np.int64)
    robot_position = np.array([80.0, 2.0], dtype=np.float32)
    pedestrians = {
        "positions": positions,
        "velocities": velocities,
        "track_id": track_ids,
        "count": np.array([active], dtype=np.float32),
    }
    if nested:
        space = gym_spaces.Dict(
            {
                "robot": gym_spaces.Dict({"position": _box((2,))}),
                "pedestrians": gym_spaces.Dict(ped_space),
            }
        )
        observation = {"robot": {"position": robot_position}, "pedestrians": pedestrians}
    else:
        space = gym_spaces.Dict(
            {
                "robot_position": _box((2,)),
                **{f"pedestrians_{key}": leaf for key, leaf in ped_space.items()},
            }
        )
        observation = {
            "robot_position": robot_position,
            **{f"pedestrians_{key}": value for key, value in pedestrians.items()},
        }
    model = _FakePPOModel(space)

    _planner_with_model(model).step(observation)

    assert model.last_obs is not None
    assert space.contains(model.last_obs)
    received = (
        model.last_obs["pedestrians"]
        if nested
        else {key: model.last_obs[f"pedestrians_{key}"] for key in ped_space}
    )
    nearest = np.arange(74, 10, -1)
    np.testing.assert_array_equal(received["positions"], positions[nearest])
    np.testing.assert_array_equal(received["velocities"], velocities[nearest])
    np.testing.assert_array_equal(received["track_id"], track_ids[nearest])
    np.testing.assert_array_equal(received["count"], [slots])
    np.testing.assert_array_equal(pedestrians["count"], [active])
    np.testing.assert_array_equal(positions[:, 0], x)


@pytest.mark.parametrize(("rows", "active"), [(0, 0), (2, 2), (5, 2)])
def test_ppo_dict_obs_pads_only_active_pedestrians(rows: int, active: int) -> None:
    """Padding from a wider sensor cannot occupy a slot as a pedestrian."""
    space = gym_spaces.Dict(
        {
            "robot_position": _box((2,)),
            "pedestrians_positions": _box((3, 2)),
            "pedestrians_velocities": _box((3, 2)),
            "pedestrians_track_id": gym_spaces.Box(-1, 100, shape=(3,), dtype=np.int64),
            "pedestrians_count": _bounded_box((1,), low=0, high=3),
        }
    )
    model = _FakePPOModel(space)
    positions = np.zeros((rows, 2), dtype=np.float32)
    velocities = np.zeros_like(positions)
    track_ids = np.full(rows, -1, dtype=np.int64)
    positions[:active] = np.array([[4.0, 2.0], [3.0, 2.0]])[:active]
    velocities[:active] = np.array([[0.0, -0.5], [0.25, 0.0]])[:active]
    track_ids[:active] = [8, 4][:active]

    _planner_with_model(model).step(
        {
            "robot_position": np.zeros(2, dtype=np.float32),
            "pedestrians_positions": positions,
            "pedestrians_velocities": velocities,
            "pedestrians_track_id": track_ids,
            "pedestrians_count": np.array([active], dtype=np.float32),
        }
    )

    assert model.last_obs is not None
    assert space.contains(model.last_obs)
    np.testing.assert_array_equal(
        model.last_obs["pedestrians_positions"],
        np.pad(positions[:active], ((0, 3 - active), (0, 0))),
    )
    np.testing.assert_array_equal(
        model.last_obs["pedestrians_velocities"],
        np.pad(velocities[:active], ((0, 3 - active), (0, 0))),
    )
    np.testing.assert_array_equal(
        model.last_obs["pedestrians_track_id"],
        np.pad(track_ids[:active], (0, 3 - active), constant_values=-1),
    )
    np.testing.assert_array_equal(model.last_obs["pedestrians_count"], [active])


def test_ppo_dict_obs_maps_flat_runner_keys_to_nested_model_space() -> None:
    """Flat map-runner observations should satisfy nested robot_env-style PPO spaces."""
    model = _FakePPOModel(
        gym_spaces.Dict(
            {
                "robot": gym_spaces.Dict(
                    {
                        "position": _box((2,)),
                        "velocity": _box((2,)),
                    }
                ),
                "goal": gym_spaces.Dict({"current": _box((2,))}),
                "pedestrians": gym_spaces.Dict(
                    {
                        "positions": _box((2, 2)),
                        "velocities": _box((2, 2)),
                        "count": _box((1,)),
                        "radius": _box((1,)),
                    }
                ),
            }
        )
    )
    planner = _planner_with_model(model)
    flat_obs = {
        "robot_position": np.array([1.0, 2.0], dtype=np.float32),
        "robot_velocity": np.array([0.1, 0.2], dtype=np.float32),
        "goal_current": np.array([4.0, 5.0], dtype=np.float32),
        "pedestrians_positions": np.array([[2.0, 2.0], [3.0, 3.0]], dtype=np.float32),
        "pedestrians_velocities": np.zeros((2, 2), dtype=np.float32),
        "pedestrians_count": np.array([2.0], dtype=np.float32),
        "pedestrians_radius": np.array([0.35], dtype=np.float32),
    }

    action = planner.step(flat_obs)

    assert action == {"vx": pytest.approx(0.4), "vy": pytest.approx(-0.2)}
    assert model.last_obs is not None
    np.testing.assert_allclose(model.last_obs["robot"]["position"], [1.0, 2.0])
    np.testing.assert_allclose(model.last_obs["robot"]["velocity"], [0.1, 0.2])
    np.testing.assert_allclose(model.last_obs["goal"]["current"], [4.0, 5.0])
    np.testing.assert_allclose(
        model.last_obs["pedestrians"]["positions"],
        [[2.0, 2.0], [3.0, 3.0]],
    )


def test_ppo_dict_obs_keeps_nested_env_obs_compatible_with_flat_model_space() -> None:
    """Nested env observations should continue to satisfy flattened SB3-compatible spaces."""
    model = _FakePPOModel(
        gym_spaces.Dict(
            {
                "robot_position": _box((2,)),
                "goal_current": _box((2,)),
                "pedestrians_positions": _box((2, 2)),
            }
        )
    )
    planner = _planner_with_model(model)
    nested_obs = {
        "robot": {"position": np.array([1.0, 2.0], dtype=np.float32)},
        "goal": {"current": np.array([4.0, 5.0], dtype=np.float32)},
        "pedestrians": {"positions": np.array([[2.0, 2.0], [3.0, 3.0]], dtype=np.float32)},
    }

    action = planner.step(nested_obs)

    assert action == {"vx": pytest.approx(0.4), "vy": pytest.approx(-0.2)}
    assert model.last_obs is not None
    assert set(model.last_obs) == {
        "robot_position",
        "goal_current",
        "pedestrians_positions",
    }


def test_ppo_dict_obs_converts_legacy_runner_observation() -> None:
    """Dict PPO must convert the exact-repeat runner's structured Observation input."""
    model = _FakePPOModel(
        gym_spaces.Dict(
            {
                "robot_position": _box((2,)),
                "robot_speed": _box((2,)),
                "goal_current": _box((2,)),
                "goal_next": _box((2,)),
                "pedestrians_positions": _box((2, 2)),
                "pedestrians_velocities": _box((2, 2)),
                "pedestrians_count": _box((1,)),
                "pedestrians_radius": _box((1,)),
                "sim_timestep": _box((1,)),
            }
        )
    )
    planner = _planner_with_model(model)
    observation = Observation(
        dt=0.1,
        robot={"position": [1.0, 2.0], "velocity": [0.1, 0.2], "goal": [4.0, 5.0]},
        agents=[{"position": [2.0, 3.0], "velocity": [0.0, 0.1]}],
    )

    action = planner.step(observation)

    assert action == {"vx": pytest.approx(0.4), "vy": pytest.approx(-0.2)}
    assert model.last_obs is not None
    np.testing.assert_allclose(model.last_obs["robot_position"], [1.0, 2.0])
    np.testing.assert_allclose(model.last_obs["robot_speed"], [0.1, 0.2])
    np.testing.assert_allclose(model.last_obs["goal_current"], [4.0, 5.0])
    np.testing.assert_allclose(model.last_obs["pedestrians_positions"], [[2.0, 3.0], [0.0, 0.0]])


def test_ppo_dict_obs_backfills_missing_leaf_key_with_space_default() -> None:
    """A missing leaf inside a nested block is backfilled instead of crashing (#3704)."""
    model = _FakePPOModel(
        gym_spaces.Dict(
            {
                "robot": gym_spaces.Dict(
                    {
                        "position": _box((2,)),
                        "velocity": _box((2,)),
                    }
                ),
                "goal": gym_spaces.Dict({"current": _box((2,))}),
            }
        )
    )
    planner = _planner_with_model(model)
    # Runner only emits robot_position and goal_current; robot_velocity is absent.
    partial_obs = {
        "robot_position": np.array([1.0, 2.0], dtype=np.float32),
        "goal_current": np.array([4.0, 5.0], dtype=np.float32),
    }

    action = planner.step(partial_obs)

    assert action == {"vx": pytest.approx(0.4), "vy": pytest.approx(-0.2)}
    assert model.last_obs is not None
    np.testing.assert_allclose(model.last_obs["robot"]["position"], [1.0, 2.0])
    # Missing leaf backfilled with an in-bounds (zero) default for the (2,) Box.
    np.testing.assert_allclose(model.last_obs["robot"]["velocity"], [0.0, 0.0])
    assert model.last_obs["robot"]["velocity"].shape == (2,)


def test_ppo_dict_obs_backfills_entire_missing_nested_block() -> None:
    """A nested Dict block absent from the runner obs is recursively backfilled (#3704)."""
    model = _FakePPOModel(
        gym_spaces.Dict(
            {
                "robot": gym_spaces.Dict({"position": _box((2,))}),
                "pedestrians": gym_spaces.Dict(
                    {
                        "positions": _box((2, 2)),
                        "count": _box((1,)),
                    }
                ),
            }
        )
    )
    planner = _planner_with_model(model)
    # The entire pedestrians block is missing from the runner observation.
    partial_obs = {"robot_position": np.array([1.0, 2.0], dtype=np.float32)}

    action = planner.step(partial_obs)

    assert action == {"vx": pytest.approx(0.4), "vy": pytest.approx(-0.2)}
    assert model.last_obs is not None
    np.testing.assert_allclose(model.last_obs["robot"]["position"], [1.0, 2.0])
    np.testing.assert_allclose(model.last_obs["pedestrians"]["positions"], np.zeros((2, 2)))
    np.testing.assert_allclose(model.last_obs["pedestrians"]["count"], [0.0])
    assert model.last_obs["pedestrians"]["positions"].shape == (2, 2)


def test_ppo_dict_obs_backfill_respects_nonzero_lower_bound() -> None:
    """Backfill clips the zero default into the declared box bounds (#3704)."""
    model = _FakePPOModel(
        gym_spaces.Dict(
            {
                "robot_position": _box((2,)),
                # Lower bound above zero: a raw zero fill would be out of bounds.
                "pedestrians_radius": _bounded_box((1,), low=0.5, high=2.0),
            }
        )
    )
    planner = _planner_with_model(model)
    partial_obs = {"robot_position": np.array([1.0, 2.0], dtype=np.float32)}

    action = planner.step(partial_obs)

    assert action == {"vx": pytest.approx(0.4), "vy": pytest.approx(-0.2)}
    assert model.last_obs is not None
    # Clipped to the declared lower bound rather than left at an out-of-bounds 0.0.
    np.testing.assert_allclose(model.last_obs["pedestrians_radius"], [0.5])


def test_align_model_obs_dict_default_for_space_is_in_bounds() -> None:
    """`_default_for_space` returns in-bounds defaults for nested and bounded spaces (#3704)."""
    planner = _planner_with_model(_FakePPOModel(gym_spaces.Dict({"x": _box((1,))})))

    nested_default = planner._default_for_space(
        gym_spaces.Dict({"a": _box((2,)), "b": _bounded_box((1,), low=1.0, high=3.0)})
    )
    assert set(nested_default) == {"a", "b"}
    np.testing.assert_allclose(nested_default["a"], [0.0, 0.0])
    np.testing.assert_allclose(nested_default["b"], [1.0])

    box_default = planner._default_for_space(_bounded_box((3,), low=-2.0, high=-0.5))
    # Zero is above the upper bound here, so the default clips down to -0.5.
    np.testing.assert_allclose(box_default, [-0.5, -0.5, -0.5])
