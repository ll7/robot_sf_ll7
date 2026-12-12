"""Exercise the B1002 training recipes against their evaluation worlds."""

from contextlib import closing
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pytest

from robot_sf.benchmark.camera_ready._config import _load_campaign_scenarios, load_campaign_config
from robot_sf.benchmark.effective_physics import capture_effective_physics
from robot_sf.benchmark.map_runner.map_runner_env import build_env_config
from robot_sf.gym_env.environment_factory import make_robot_env
from robot_sf.robot.reverse_drive import plant_reverse_cap
from robot_sf.training.ppo_campaign_world import campaign_delta_bounds, campaign_scenario_path
from robot_sf.training.scenario_loader import load_scenarios, select_scenario
from scripts.training import train_ppo

ROOT = Path(__file__).resolve().parents[2]
CAMPAIGN_STEM = "paper_experiment_matrix_v2_h600_s30_benchmark_data_v0_2_0"
RECIPE = ROOT / "configs/training/ppo/expert_ppo_release_contract_b_v0_2_0.yaml"
CAMPAIGN_SCENE_PATH = ROOT / "scoped_scenarios.json"
SCENE = "francis2023_frontal_approach"
SEED = 100001


def _campaign_world(arm):
    campaign = ROOT / "configs/benchmarks" / f"{CAMPAIGN_STEM}_{arm}.yaml"
    cfg = load_campaign_config(campaign, repository_root=ROOT)
    cfg = replace(cfg, seed_policy=replace(cfg.seed_policy, mode="fixed-list", seeds=(1001,)))
    return _load_campaign_scenarios(cfg, repository_root=ROOT)


def _training_env(recipe, scenario, path, bounds):
    return train_ppo._make_training_env(
        SEED,
        scenario=scenario,
        scenario_definitions=None,
        scenario_path=path,
        exclude_scenarios=(),
        suite_name="ppo_campaign_world_parity",
        algorithm_name="ppo",
        env_overrides=recipe.env_overrides,
        env_factory_kwargs=recipe.env_factory_kwargs,
        scenario_sampling={},
        delta_bounds=bounds,
    )()


@pytest.mark.parametrize(
    ("recipe_suffix", "arm"),
    [
        ("", "radius_045"),
        ("_impulse", "radius_045"),
        ("_radius_035", "main"),
        ("_impulse_radius_035", "main"),
    ],
)
def test_training_physics_matches_campaign(recipe_suffix, arm):
    """The training and benchmark factories construct the same physical world."""
    campaign_scenes = _campaign_world(arm)
    recipe = train_ppo.load_expert_training_config(
        RECIPE.with_name(f"{RECIPE.stem}{recipe_suffix}.yaml")
    )
    scenes = train_ppo._load_training_scenarios(recipe)
    scene = select_scenario(scenes, SCENE)
    assert "seeds" not in scene
    campaign_scene = select_scenario(campaign_scenes, SCENE)
    with (
        closing(
            _training_env(recipe, scene, campaign_scenario_path(), campaign_delta_bounds(scenes))
        ) as train,
        closing(
            make_robot_env(
                build_env_config(campaign_scene, scenario_path=CAMPAIGN_SCENE_PATH), seed=SEED
            )
        ) as evaluation,
    ):
        train.reset(seed=SEED)
        evaluation.reset(seed=SEED)
        actual = capture_effective_physics(train.unwrapped)
        expected = capture_effective_physics(evaluation.unwrapped)
        assert actual == expected
        assert asdict(train.unwrapped.config.robot_config) == asdict(
            evaluation.unwrapped.config.robot_config
        )
        assert train.unwrapped.state.max_sim_steps == evaluation.unwrapped.state.max_sim_steps
        assert plant_reverse_cap(train.unwrapped.config.robot_config) == pytest.approx(0.50)


def test_training_delta_moves_backwards_to_plant_cap():
    """Negative PPO deltas produce actual reverse travel under the frozen plant."""
    recipe = train_ppo.load_expert_training_config(RECIPE)
    scenes = train_ppo._load_training_scenarios(recipe)
    bounds = campaign_delta_bounds(scenes)
    scene = select_scenario(scenes, SCENE)
    with closing(_training_env(recipe, scene, campaign_scenario_path(), bounds)) as env:
        env.reset(seed=SEED)
        np.testing.assert_allclose(env.action_space.low, -env.action_space.high)
        for _ in range(10):
            env.step(env.action_space.low * [1.0, 0.0])
        assert env.unwrapped.simulator.robots[0].current_speed[0] == pytest.approx(-0.50)


def test_every_b1002_scene_loads():
    """Report all B1002 scenes that fail construction or reset under the release world."""
    recipe = train_ppo.load_expert_training_config(RECIPE)
    scenes = train_ppo._load_training_scenarios(recipe)
    bounds = campaign_delta_bounds(scenes)
    failures = {}
    originals = load_scenarios(recipe.scenario_config)
    assert {scene["name"] for scene in scenes} == {scene["name"] for scene in originals}
    for original in originals:
        name = original["name"]
        try:
            with closing(
                _training_env(
                    recipe, select_scenario(scenes, name), campaign_scenario_path(), bounds
                )
            ) as env:
                env.reset(seed=SEED)
                assert plant_reverse_cap(env.unwrapped.config.robot_config) == pytest.approx(0.50)
        except Exception as exc:
            failures[name] = str(exc)
    assert failures == {}


def test_training_journal_refuses_evaluation_seed_overlap(tmp_path):
    """Reject overlap against the whole training band before any environment starts."""
    recipe = train_ppo.load_expert_training_config(RECIPE)
    recipe = replace(
        recipe,
        training_master_seed=100101,
        training_seed_journal=tmp_path / "layouts.sqlite3",
        evaluation=replace(recipe.evaluation, evaluation_seeds=(1001, 199999)),
    )
    with pytest.raises(
        ValueError, match="evaluation seeds must be disjoint from the training layout range"
    ):
        train_ppo.run_expert_training(recipe, dry_run=True)
    assert not recipe.training_seed_journal.exists()


def test_campaign_training_denies_sealed_manifest_before_read(tmp_path, monkeypatch):
    """Neither a recipe override nor an alias may open the private evaluation list."""
    sealed = tmp_path / "seed_sets_v0_2_0.yaml"
    sealed.touch()
    alias = tmp_path / "ppo_release_contract_dev_eval_seeds.yaml"
    alias.symlink_to(sealed)
    original_open = Path.open

    def deny_private_read(path, *args, **kwargs):
        if path.resolve() == sealed or path.name == sealed.name:
            pytest.fail("training opened the evaluation list")
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", deny_private_read)
    recipe = train_ppo.load_expert_training_config(RECIPE)
    assert recipe.campaign_world is not None
    world, scenes = train_ppo.load_campaign_world(recipe.campaign_world)
    assert scenes and all("seeds" not in scene for scene in scenes)
    for supplied in (sealed, alias):
        override = tmp_path / "training.yaml"
        override.write_text(
            f"base_config: {RECIPE}\nevaluation:\n  evaluation_seed_manifest: {supplied}\n"
        )
        with pytest.raises(ValueError, match="development seeds"):
            train_ppo.load_expert_training_config(override)
    assert world.seed_policy.seed_set is None
    assert not world.seed_policy.seeds


def test_sealed_list_cannot_be_passed_as_a_standalone_training_panel(tmp_path, monkeypatch):
    """Dropping campaign_world from a recipe must not reopen the sealed manifest."""
    sealed = tmp_path / "seed_sets_v0_2_0.yaml"
    sealed.touch()
    alias = tmp_path / "panel.yaml"
    alias.symlink_to(sealed)

    def deny_read(*args, **kwargs):
        pytest.fail("training opened the evaluation list")

    monkeypatch.setattr(Path, "read_text", deny_read)
    for supplied in (sealed, alias):
        with pytest.raises(ValueError, match="sealed"):
            train_ppo._load_evaluation_seed_manifest(supplied, training_seeds=())
