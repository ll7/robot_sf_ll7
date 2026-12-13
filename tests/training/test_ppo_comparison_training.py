"""Check the complete comparison inventory and its actual simulator wiring."""

from pathlib import Path
from typing import TYPE_CHECKING, cast

import numpy as np
import pytest

from robot_sf.nav.occupancy_grid import GridConfig
from robot_sf.training import ppo_campaign_world
from robot_sf.training.layout_seed_journal import WorkerLayoutJournal, prepare_layout_journal
from robot_sf.training.ppo_comparison import (
    _make_episode,
    comparison_inventory,
    initial_worker_scenes,
    load_comparison_campaign,
    load_comparison_recipe,
)
from robot_sf.training.ppo_comparison_env import build_comparison_world, comparison_reward

if TYPE_CHECKING:
    from robot_sf.gym_env.robot_env import RobotEnv

_CONFIG = Path("configs/training/ppo/comparison")


def test_training_recipes_pair_replications_and_include_all_families():
    """The positive weights cover both source matrices and exclude norm transfer scenes."""
    recipes = [load_comparison_recipe(_CONFIG / f"run_{index}.yaml") for index in range(8)]
    assert len({(recipe.walls, recipe.reachable, recipe.master) for recipe in recipes}) == 8
    assert len({recipe.master for recipe in recipes}) == 2
    for recipe in recipes:
        assert 100000 <= recipe.master <= 199999
    inventory = comparison_inventory()
    assert len(inventory.scenes) == len(inventory.weights) == 125
    assert all(weight > 0.0 for weight in inventory.weights.values())
    assert sum(inventory.weights.values()) == pytest.approx(1.0)
    assert sum(inventory.weights[name] for name in inventory.main) == pytest.approx(0.5)
    first_pass = [
        scene["name"]
        for worker in range(16)
        for scene in initial_worker_scenes(
            inventory, master=recipes[0].master, worker=worker, stride=16
        )
    ]
    assert len(first_pass) == 125
    assert set(first_pass) == set(inventory.weights)
    assert len(inventory.main) == 57
    assert len(inventory.wave_2) == 68
    _, norm = load_comparison_campaign("norm_set")
    assert len(norm) == 21
    assert set(inventory.weights).isdisjoint(scene["name"] for scene in norm)


requires_grid_v2 = pytest.mark.skipif(
    not hasattr(GridConfig, "pedestrian_observation_version"),
    reason="requires the benchmark pedestrian grid v2",
)


@requires_grid_v2
def test_training_world_requests_grid_body_radius_and_wave_event():
    """A release actor gets its seed-dependent trigger before environment creation."""
    _, scenes = ppo_campaign_world.load_campaign_world(
        Path(
            "configs/benchmarks/paper_experiment_matrix_v2_h600_s30_benchmark_data_v0_2_0_wave_2.yaml"
        )
    )
    scene = scenes[0]
    contract = scene["metadata"]["encounter"]
    config = build_comparison_world(scene, 1001)
    assert config.sim_config.ped_radius == pytest.approx(0.28)
    actor = next(iter(config.map_pool.map_defs.values())).single_pedestrians[0]
    assert actor.id == contract["actor"]
    assert "approach_event" in actor.metadata
    assert getattr(config.grid_config, "pedestrian_observation_version", None) == "v2"


def test_comparison_policy_reward_cannot_see_hidden_near_miss_data():
    """Use exactly the published pedestrian rows for the non-terminal proximity penalty."""
    meta = {"is_route_complete": False, "near_misses": 1.0, "comfort_exposure": 1.0}
    hidden = comparison_reward(meta, np.zeros((0, 2)), radius_sum=0.63)
    assert hidden == pytest.approx(-0.0100012)
    assert comparison_reward(meta, np.array([[0.7, 0.0]]), radius_sum=0.63) < hidden
    assert (
        comparison_reward(
            {**meta, "is_pedestrian_collision": True}, np.zeros((0, 2)), radius_sum=0.63
        )
        < -10.0
    )


@requires_grid_v2
@pytest.mark.parametrize("enabled", [True, False])
def test_training_episode_executes_wave_trigger_with_body_radius(tmp_path, enabled):
    """The event actor releases on approach, and its matched control has no trigger."""
    _, scenes = load_comparison_campaign("wave_2")
    scene = scenes[0 if enabled else 1]
    assert scene["metadata"]["encounter"]["enabled"] is enabled
    recipe = load_comparison_recipe(_CONFIG / "run_6.yaml")
    path = tmp_path / "layouts.sqlite3"
    attempt = prepare_layout_journal(path, master=recipe.master, run_id="wave", resume=False)
    env = _make_episode(
        recipe=recipe,
        journal=WorkerLayoutJournal(path, recipe.master, 0, attempt),
        delta_bounds=(1.67, 1.0),
        config=scene,
        scenario_name=scene["name"],
    )
    try:
        obs, _ = env.reset()
        assert env.observation_space.contains(obs)
        base = cast("RobotEnv", env.unwrapped)
        trigger = None
        for _ in range(130):
            obs, _, terminated, truncated, _ = env.step(np.array([1.0, 0.0], dtype=np.float32))
            for behavior in base.simulator.peds_behaviors:
                read_event = getattr(behavior, "approach_event_observation", None)
                if read_event is not None and (event := read_event()) and event["step"] is not None:
                    trigger = event
            if trigger is not None or terminated or truncated:
                break
        assert (trigger is not None) is enabled
        if enabled:
            assert trigger is not None
            assert trigger["reason"] == "robot_proximity"
        assert base._last_grid_ped_radii.tolist() == pytest.approx([0.28])
    finally:
        env.close()


def test_candidate_rows_identify_the_candidate_instead_of_the_v4_baseline(tmp_path, monkeypatch):
    """Keep the guard settings while recording the identity of the checkpoint that ran."""
    from robot_sf.training import ppo_comparison_evaluation as evaluation
    from robot_sf.training.ppo_comparison import ComparisonPPO

    model = ComparisonPPO.__new__(ComparisonPPO)
    model.comparison_recipe = {"walls": True, "reachable": True, "master": 192996}
    model.comparison_observation_schema = "comparison_ego_v2"
    model.campaign_action_schema = "comparison_reachable_v1"
    monkeypatch.setattr(evaluation, "_DEV_SEEDS", (1011,))
    monkeypatch.setattr(
        evaluation,
        "load_comparison_campaign",
        lambda _: (
            type("Campaign", (), {"horizon": 1, "dt": 0.1, "record_forces": False})(),
            [{"name": "fixture", "observation_visibility": {}}],
        ),
    )

    def run_episode(_scene, _seed, **kwargs):
        assert "model_id" not in kwargs["algo_config"]
        _, meta = kwargs["policy_builder"](kwargs["algo"], kwargs["algo_config"])
        assert meta["comparison_checkpoint_sha256"] == "a" * 64
        assert meta["comparison_action_schema"] == "comparison_reachable_v1"
        return meta

    monkeypatch.setattr(evaluation, "_run_map_episode", run_episode)
    evaluation.evaluate_development(
        model, tmp_path / "episode.jsonl", arm="main", guarded=True, checkpoint_sha256="a" * 64
    )
