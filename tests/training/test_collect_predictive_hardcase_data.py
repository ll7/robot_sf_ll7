"""Tests for predictive hardcase data collection schemas."""

from __future__ import annotations

import numpy as np

from robot_sf.planner.obstacle_features import (
    PREDICTIVE_EGO_FEATURE_SCHEMA,
    PREDICTIVE_EGO_MOTION_PRODUCER_RUNTIME,
    PREDICTIVE_LEGACY_FEATURE_SCHEMA,
    PREDICTIVE_OBSTACLE_FEATURE_SCHEMA,
)
from scripts.training import collect_predictive_hardcase_data as collect


def _frame(
    *,
    ped_positions: list[tuple[float, float]] | None = None,
    ped_velocities: list[tuple[float, float]] | None = None,
    ped_ids: tuple[str, ...] | None = None,
) -> collect.Frame:
    """Build one hardcase frame fixture."""
    positions_source = [(1.0, 1.0)] if ped_positions is None else ped_positions
    velocities_source = (
        [(0.1, 0.0)] * len(positions_source) if ped_velocities is None else ped_velocities
    )
    positions = np.asarray(positions_source, dtype=np.float32).reshape(-1, 2)
    velocities = np.asarray(velocities_source, dtype=np.float32).reshape(-1, 2)
    return collect.Frame(
        robot_pos=np.asarray((0.0, 0.0), dtype=np.float32),
        robot_heading=0.0,
        robot_speed=np.asarray((0.0, 0.0), dtype=np.float32),
        goal_current=np.asarray((3.0, 4.0), dtype=np.float32),
        ped_positions_world=positions,
        ped_velocities_ego=velocities,
        ped_count=int(positions.shape[0]),
        ped_ids=(
            ped_ids
            if ped_ids is not None
            else tuple(f"episode-0:slot-{i}" for i in range(positions.shape[0]))
        ),
    )


def test_hardcase_frames_to_samples_appends_real_map_obstacle_rows() -> None:
    """Hardcase collection should emit real obstacle rows for obstacle-feature models."""
    frames = [
        _frame(ped_positions=[(1.0, 1.0)]),
        _frame(ped_positions=[(1.2, 1.0)]),
    ]

    state, _target, mask, _target_mask = collect._frames_to_samples(
        frames,
        max_agents=2,
        horizon_steps=1,
        ego_conditioning=False,
        model_family=PREDICTIVE_OBSTACLE_FEATURE_SCHEMA,
        obstacle_lines=[((0.0, 0.0), (2.0, 0.0))],
    )

    assert state.shape == (1, 2, 10)
    np.testing.assert_allclose(state[0, 0, 4:10], [1.0, 0.0, 1.0, 1.0, 0.0, 1.0])
    assert state[0, 1, 9] == 0.0
    assert mask[0, 0] == 1.0


def test_hardcase_effective_schema_tracks_ego_obstacle_width() -> None:
    """Obstacle-family hardcase metadata should account for ego-conditioned base rows."""
    schema = collect._effective_predictive_feature_schema(
        model_family=PREDICTIVE_OBSTACLE_FEATURE_SCHEMA,
        ego_conditioning=True,
    )

    assert schema["name"] == PREDICTIVE_OBSTACLE_FEATURE_SCHEMA
    assert schema["base_feature_dim"] == 9
    assert schema["input_dim"] == 15
    assert schema["ego_motion_channel_producer"]["producer_key"] == (
        PREDICTIVE_EGO_MOTION_PRODUCER_RUNTIME
    )


def test_hardcase_ego_schema_records_runtime_motion_producer() -> None:
    """Hardcase ego metadata should label the runtime-aligned speed producer."""
    schema = collect._effective_predictive_feature_schema(
        model_family=PREDICTIVE_EGO_FEATURE_SCHEMA,
        ego_conditioning=True,
    )

    assert schema["name"] == PREDICTIVE_EGO_FEATURE_SCHEMA
    assert schema["input_dim"] == 9
    assert schema["ego_motion_channel_producer"]["producer_key"] == (
        PREDICTIVE_EGO_MOTION_PRODUCER_RUNTIME
    )


def test_hardcase_effective_schema_treats_none_model_family_as_legacy() -> None:
    """Missing model-family values should fall back to legacy predictive rows."""
    schema = collect._effective_predictive_feature_schema(
        model_family=None,
        ego_conditioning=False,
    )

    assert schema["name"] == PREDICTIVE_LEGACY_FEATURE_SCHEMA


def test_episode_world_uses_the_map_runner_seed_defaults() -> None:
    """The episode seed fixes route-crowd start states, as in the map runner."""
    from pathlib import Path

    from robot_sf.training.scenario_loader import load_scenarios

    matrix = (
        Path(__file__).resolve().parents[2]
        / "configs/scenarios/classic_interactions_francis2023_release_v0_2_0.yaml"
    )
    scenario = load_scenarios(matrix)[0]
    assert (scenario.get("simulation_config") or {}).get("route_spawn_seed") is None
    config = collect._episode_env_config(scenario, seed=100123, scenario_path=matrix)
    assert config.sim_config.route_spawn_seed == 100123
    explicit = {**scenario, "simulation_config": {**scenario["simulation_config"]}}
    explicit["simulation_config"]["route_spawn_seed"] = 7
    config = collect._episode_env_config(explicit, seed=100123, scenario_path=matrix)
    assert config.sim_config.route_spawn_seed == 7


def test_scenario_matrix_robot_follows_the_goal_command(tmp_path) -> None:
    """The goal policy's velocity command is converted into the env's native action.

    The 0.2.0 differential drive takes acceleration actions. Passed raw, the command
    (1.2 m/s, heading error) is read as accelerations: the robot runs at the 1.67 m/s plant
    cap and weaves, unlike any benchmark planner, and the training data no longer match the
    runtime. The ego features record the robot's speed, so the collected data show it.
    """
    from pathlib import Path

    import yaml

    world = Path(__file__).resolve().parents[2] / "configs/scenarios/predictor_world_v0_2_0.yaml"
    manifest = tmp_path / "seeds.yaml"
    manifest.write_text(yaml.safe_dump({"francis2023_crowd_navigation": [1151]}), encoding="utf-8")
    out = tmp_path / "data.npz"
    assert (
        collect.main(
            [
                "--scenario-matrix",
                str(world),
                "--seed-manifest",
                str(manifest),
                "--max-steps",
                "60",
                "--max-speed",
                "1.2",
                "--ego-conditioning",
                "--output",
                str(out),
            ]
        )
        == 0
    )
    with np.load(out) as data:
        state, mask = data["state"], data["mask"]
    robot_speed = state[..., 4][mask > 0.5]
    robot_turn_rate = state[..., 5][mask > 0.5]
    assert robot_speed.size > 0
    assert float(robot_speed.max()) <= 1.2 + 1e-3
    assert float(np.abs(robot_turn_rate).max()) <= 1.0 + 1e-3
