"""Recipe, split, merge, commands and gate of the 0.2.0 predictor retrain."""

from __future__ import annotations

import inspect
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from robot_sf.planner.predictive_model import (
    PredictiveModelConfig,
    PredictiveTrajectoryModel,
    save_predictive_checkpoint,
)
from robot_sf.training.layout_seed_journal import TRAINING_LAYOUT_RANGE
from robot_sf.training.predictive_supervision import supervision_metadata
from scripts.training import predictor_v0_2_0_retrain as retrain

pytestmark = pytest.mark.new_feature_no_base(reason="The parent has no 0.2.0 predictor retrain.")

ROOT = Path(__file__).resolve().parents[2]
RECIPE = Path("configs/training/predictive/predictor_v0_2_0_world_residual.yaml")
ALL57 = Path("configs/training/predictive/predictor_v0_2_0_world_all57.yaml")
MAIN = (
    ROOT / "configs/benchmarks/paper_experiment_matrix_v2_h600_s30_benchmark_data_v0_2_0_main.yaml"
)
MASTER = 123457


@pytest.fixture(autouse=True)
def _repo_root(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(ROOT)


def _recipe() -> dict:
    return retrain.load_recipe(RECIPE)


# ---------------------------------------------------------------- recipe and world


def test_recipe_uses_the_training_band_and_the_residual_head() -> None:
    recipe = _recipe()
    assert tuple(recipe["seeds"]["band"]) == TRAINING_LAYOUT_RANGE == (100000, 199999)
    assert recipe["training"]["velocity_residual"] is True
    assert recipe["training"]["early_stop_patience"] > 0
    assert recipe["acceptance"] == {"baseline": "constant_velocity", "horizon_steps": 8, "dt": 0.1}


def test_world_carries_the_main_campaign_world() -> None:
    """The predictor world equals the 0.2.0 main campaign's simulation and robot settings."""
    main = yaml.safe_load(MAIN.read_text(encoding="utf-8"))
    world = yaml.safe_load((ROOT / _recipe()["world"]).read_text(encoding="utf-8"))
    overrides = main["scenario_overrides"]
    assert world["scenario_overrides"]["simulation_config"] == overrides["simulation_config"]
    expected_robot = {**main["scenario_defaults"]["robot_config"], **overrides["robot_config"]}
    assert world["scenario_overrides"]["robot_config"] == expected_robot
    assert world["includes"] == [Path(main["scenario_matrix"]).name]


def test_family_split_is_disjoint_and_covers_the_world() -> None:
    split = retrain.family_split(_recipe())
    assert not set(split["fit"]) & set(split["test"])
    assert len(split["fit"]) + len(split["test"]) == 57
    assert len(split["test"]) == 16


def test_recipe_rejects_another_seed_band(tmp_path: Path) -> None:
    recipe = yaml.safe_load(RECIPE.read_text(encoding="utf-8"))
    recipe["seeds"]["band"] = [1001, 1200]
    path = tmp_path / "recipe.yaml"
    path.write_text(yaml.safe_dump(recipe), encoding="utf-8")
    with pytest.raises(ValueError, match="training band"):
        retrain.load_recipe(path)


def test_family_holdout_is_the_default_split_mode() -> None:
    recipe = _recipe()
    assert "test_split" not in recipe
    assert retrain.split_mode(recipe) == retrain.FAMILY_HOLDOUT


# ---------------------------------------------------------------- seed-holdout recipe


def test_all57_recipe_differs_from_the_family_recipe_only_in_id_and_split() -> None:
    family = yaml.safe_load(RECIPE.read_text(encoding="utf-8"))
    seed = yaml.safe_load(ALL57.read_text(encoding="utf-8"))
    assert seed["model_id"] == "predictive_v0_2_0_world_all57_v1" != family["model_id"]
    assert seed["test_split"] == retrain.SEED_HOLDOUT
    assert "heldout_families" not in seed
    strip = ("model_id", "test_split", "heldout_families")
    assert {k: v for k, v in seed.items() if k not in strip} == {
        k: v for k, v in family.items() if k not in strip
    }
    assert retrain.split_mode(retrain.load_recipe(ALL57)) == retrain.SEED_HOLDOUT


def test_seed_holdout_tests_every_scenario_of_the_world() -> None:
    split = retrain.family_split(retrain.load_recipe(ALL57))
    assert len(split["fit"]) == 57
    assert split["test"] == split["fit"]
    assert split["fit"] == sorted(
        retrain.family_split(_recipe())["fit"] + retrain.family_split(_recipe())["test"]
    )


def test_seed_holdout_split_keeps_role_seeds_disjoint(tmp_path: Path) -> None:
    out = tmp_path / "split"
    summary = retrain.write_split(ALL57, MASTER, out)
    assert summary["test_split"] == retrain.SEED_HOLDOUT
    assert summary["heldout_families"] == []
    assert summary["episodes"] == {"train": 57 * 130, "val": 57 * 20, "test": 57 * 50}
    assert summary["test_scenarios"] == summary["fit_scenarios"]
    roles = {role: set(summary["seeds"][role]) for role in retrain.ROLES}
    assert not roles["test"] & (roles["train"] | roles["val"])
    assert not roles["train"] & roles["val"]
    for role in retrain.ROLES:
        covered: set[str] = set()
        for name in summary["manifests"][role]:
            mapping = yaml.safe_load((out / name).read_text(encoding="utf-8"))
            covered |= set(mapping)
            assert all(seeds == summary["seeds"][role] for seeds in mapping.values())
        assert covered == set(summary["fit_scenarios"])


def test_family_split_summary_records_its_mode(tmp_path: Path) -> None:
    summary = retrain.write_split(RECIPE, MASTER, tmp_path / "split")
    assert summary["test_split"] == retrain.FAMILY_HOLDOUT
    assert len(summary["heldout_families"]) == 8


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"test_split": "scenario_holdout"}, "test_split must be one of"),
        ({"test_split": "seed_holdout"}, "holds out no families"),
        ({"heldout_families": []}, "must name its heldout_families"),
    ],
)
def test_recipe_refuses_an_inconsistent_split_mode(
    tmp_path: Path, change: dict, message: str
) -> None:
    recipe = {**yaml.safe_load(RECIPE.read_text(encoding="utf-8")), **change}
    path = tmp_path / "recipe.yaml"
    path.write_text(yaml.safe_dump(recipe), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        retrain.load_recipe(path)


# ---------------------------------------------------------------- seeds


def test_role_seeds_are_disjoint_in_band_and_reproducible() -> None:
    first = retrain.draw_role_seeds(_recipe(), MASTER)
    assert first == retrain.draw_role_seeds(_recipe(), MASTER)
    assert first != retrain.draw_role_seeds(_recipe(), MASTER + 1)
    assert [len(first[role]) for role in retrain.ROLES] == [130, 20, 50]
    retrain.check_seeds(first)
    every = [seed for role in retrain.ROLES for seed in first[role]]
    assert all(100000 <= seed <= 199999 for seed in every)


def test_master_seed_outside_the_band_is_refused() -> None:
    with pytest.raises(ValueError, match="100000"):
        retrain.draw_role_seeds(_recipe(), 1001)


def test_check_seeds_refuses_overlap_and_seeds_outside_the_training_band() -> None:
    """Synthetic values only: the split never reads an evaluation or sealed seed list."""
    seeds = retrain.draw_role_seeds(_recipe(), MASTER)
    with pytest.raises(ValueError, match="overlap"):
        retrain.check_seeds({**seeds, "val": seeds["train"][:1]})
    for outside in (1001, 99_999, 200_000):
        with pytest.raises(ValueError):
            retrain.check_seeds({**seeds, "test": [outside]})


def test_split_takes_no_seed_list_files() -> None:
    """No training-side switch can hand the split a sealed seed list to read."""
    assert "forbidden" not in inspect.signature(retrain.check_seeds).parameters
    assert list(inspect.signature(retrain.write_split).parameters) == [
        "recipe_path",
        "master_seed",
        "out",
    ]
    with pytest.raises(SystemExit):
        retrain.build_parser().parse_args(
            ["split", "--recipe", "r", "--master-seed", "1", "--out", "o"]
            + ["--forbidden-seed-set", "sealed.yaml"]
        )
    sbatch = (ROOT / "SLURM/predictor_v0_2_0_retrain.sbatch").read_text(encoding="utf-8")
    assert "FORBIDDEN_SEED_SETS" not in sbatch
    assert "--forbidden-seed-set" not in sbatch


def test_split_writes_manifests_and_logs_the_master_seed(tmp_path: Path) -> None:
    out = tmp_path / "split"
    summary = retrain.write_split(RECIPE, MASTER, out)
    assert summary["master_seed"] == MASTER
    assert summary["episodes"] == {"train": 41 * 130, "val": 41 * 20, "test": 16 * 50}
    test_manifest_names = set()
    for name in summary["manifests"]["test"]:
        mapping = yaml.safe_load((out / name).read_text(encoding="utf-8"))
        test_manifest_names |= set(mapping)
        assert all(seeds == summary["seeds"]["test"] for seeds in mapping.values())
    assert test_manifest_names == set(summary["test_scenarios"])
    assert json.loads((out / "split_summary.json").read_text())["master_seed"] == MASTER
    with pytest.raises(FileExistsError):
        retrain.write_split(RECIPE, MASTER, out)


def test_split_refuses_a_bad_draw_before_writing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A drawn seed outside the training band (synthetic) stops the split before any write."""
    seeds = retrain.draw_role_seeds(_recipe(), MASTER)
    monkeypatch.setattr(
        retrain, "draw_role_seeds", lambda *_: {**seeds, "val": [1001, *seeds["val"][1:]]}
    )
    with pytest.raises(ValueError, match="100000"):
        retrain.write_split(RECIPE, MASTER, tmp_path / "split")
    assert not (tmp_path / "split").exists()


# ---------------------------------------------------------------- commands


def test_collector_and_trainer_commands_follow_the_recipe(tmp_path: Path) -> None:
    recipe = _recipe()
    collect = retrain.collector_argv(recipe, tmp_path / "m.yaml", tmp_path / "o.npz")
    assert collect[:2] == [sys.executable, "scripts/training/collect_predictive_hardcase_data.py"]
    assert collect[collect.index("--scenario-matrix") + 1] == recipe["world"]
    assert collect[collect.index("--max-steps") + 1] == "240"
    train = retrain.trainer_argv(
        recipe, train=tmp_path / "t.npz", val=tmp_path / "v.npz", output_dir=tmp_path, seed=MASTER
    )
    assert train[train.index("--val-dataset") + 1] == str(tmp_path / "v.npz")
    assert train[train.index("--early-stop-patience") + 1] == "20"
    assert train[train.index("--seed") + 1] == str(MASTER)
    assert "--velocity-residual" in train
    assert "--val-split" not in train


def test_trainer_command_is_accepted_by_the_trainer(tmp_path: Path) -> None:
    from scripts.training import train_predictive_planner as trainer

    argv = retrain.trainer_argv(
        _recipe(), train=tmp_path / "t.npz", val=tmp_path / "v.npz", output_dir=tmp_path, seed=1
    )
    args = trainer.parse_args(argv[2:])
    assert args.velocity_residual is True
    assert args.early_stop_patience == 20
    assert args.val_dataset == tmp_path / "v.npz"


# ---------------------------------------------------------------- merge and evaluate


def _shard(path: Path, rows: int, *, seed: int, collector: str = "hardcase") -> Path:
    rng = np.random.default_rng(seed)
    state = rng.normal(size=(rows, 3, 4)).astype(np.float32)
    taus = 0.1 * np.arange(1, 9, dtype=np.float32)
    target = state[:, :, None, :2] + taus[None, None, :, None] * state[:, :, None, 2:4]
    target = target + rng.normal(scale=0.01, size=target.shape)
    np.savez_compressed(
        path,
        state=state,
        target=target.astype(np.float32),
        mask=np.ones((rows, 3), dtype=np.float32),
        target_mask=np.ones((rows, 3, 8), dtype=np.float32),
        supervision_metadata_json=json.dumps(supervision_metadata(collector), sort_keys=True),
        feature_schema_json=json.dumps({"name": "predictive_legacy_v1"}),
    )
    return path


def test_merge_concatenates_and_refuses_mixed_metadata(tmp_path: Path) -> None:
    a, b = _shard(tmp_path / "a.npz", 4, seed=1), _shard(tmp_path / "b.npz", 6, seed=2)
    summary = retrain.merge_shards([a, b], tmp_path / "merged.npz")
    assert summary["samples"] == 10
    with pytest.raises(FileExistsError):
        retrain.merge_shards([a], tmp_path / "merged.npz")
    c = _shard(tmp_path / "c.npz", 2, seed=3, collector="base")
    with pytest.raises(ValueError, match="metadata"):
        retrain.merge_shards([a, c], tmp_path / "mixed.npz")


def _checkpoint(path: Path, *, residual: bool) -> Path:
    model = PredictiveTrajectoryModel(
        PredictiveModelConfig(
            max_agents=3, horizon_steps=8, input_dim=4, hidden_dim=8, velocity_residual=residual
        )
    )
    torch.nn.init.zeros_(model.decoder[-1].weight)
    torch.nn.init.zeros_(model.decoder[-1].bias)
    save_predictive_checkpoint(path, model=model, optimizer=None, epoch=1)
    return path


def test_evaluate_scores_constant_velocity_and_applies_the_gate(tmp_path: Path) -> None:
    data = _shard(tmp_path / "test.npz", 20, seed=4)
    report = retrain.evaluate(
        _recipe(),
        data,
        {
            "residual": _checkpoint(tmp_path / "r.pt", residual=True),
            "absolute": _checkpoint(tmp_path / "a.pt", residual=False),
        },
        candidate="residual",
    )
    results = report["results"]
    assert results["residual"]["ade_m"] == pytest.approx(results["constant_velocity"]["ade_m"])
    assert results["absolute"]["ade_m"] > results["constant_velocity"]["ade_m"]
    # A zero residual ties constant velocity exactly; a tie must not qualify.
    assert report["gate"]["passed"] is False
    assert "strictly below" in report["gate"]["rule"]
    failing = retrain.evaluate(
        _recipe(), data, {"absolute": tmp_path / "a.pt"}, candidate="absolute"
    )
    assert failing["gate"]["passed"] is False


def test_gate_passes_only_when_both_errors_are_strictly_lower() -> None:
    cv = {"ade_m": 0.30, "fde_m": 0.50, "points": 8, "final_points": 1}
    assert retrain.gate_passes({**cv, "ade_m": 0.29, "fde_m": 0.49}, cv) is True
    assert retrain.gate_passes(dict(cv), cv) is False
    assert retrain.gate_passes({**cv, "ade_m": 0.29}, cv) is False
    assert retrain.gate_passes({**cv, "fde_m": 0.49}, cv) is False
    assert retrain.gate_passes({**cv, "ade_m": 0.29, "fde_m": 0.51}, cv) is False


def test_gate_refuses_empty_data() -> None:
    empty = {"ade_m": 0.0, "fde_m": 0.0, "points": 0, "final_points": 0}
    cv = {"ade_m": 0.30, "fde_m": 0.50, "points": 8, "final_points": 1}
    for candidate, baseline in ((empty, cv), (cv, empty), ({**cv, "final_points": 0}, cv)):
        with pytest.raises(ValueError, match="no valid"):
            retrain.gate_passes(candidate, baseline)


def test_evaluate_refuses_a_dataset_without_valid_targets(tmp_path: Path) -> None:
    data = _shard(tmp_path / "test.npz", 4, seed=5)
    with np.load(data) as raw:
        arrays = {key: raw[key] for key in raw.files}
    arrays["target_mask"] = np.zeros_like(arrays["target_mask"])
    empty = tmp_path / "empty.npz"
    np.savez_compressed(empty, **arrays)
    with pytest.raises(ValueError, match="no valid"):
        retrain.evaluate(
            _recipe(),
            empty,
            {"absolute": _checkpoint(tmp_path / "a.pt", residual=False)},
            candidate="absolute",
        )


def test_draw_master_prints_a_band_seed(capsys: pytest.CaptureFixture[str]) -> None:
    assert retrain.main(["draw-master"]) == 0
    assert 100000 <= int(capsys.readouterr().out) <= 199999
