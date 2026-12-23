"""Predictor data v2 recipe: PPO-comparison scenes, mixed drivers, grouped gate."""

from __future__ import annotations

import json
import sys
from collections import Counter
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
from robot_sf.training.ppo_comparison import comparison_inventory
from robot_sf.training.predictive_supervision import supervision_metadata
from scripts.training import predictor_v0_2_0_retrain as retrain

pytestmark = pytest.mark.new_feature_no_base(reason="The parent has no predictor data v2 recipe.")

ROOT = Path(__file__).resolve().parents[2]
V2 = Path("configs/training/predictive/predictor_v0_2_0_world_v2.yaml")
ALL57 = Path("configs/training/predictive/predictor_v0_2_0_world_all57.yaml")
MASTER = 123457
GATE_GROUPS = ["overall", "source=main", "source=wave_2", "driver=goal", "driver=orca"]


@pytest.fixture(autouse=True)
def _repo_root(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(ROOT)


def _v2() -> dict:
    return retrain.load_recipe(V2)


def _write(tmp_path: Path, recipe: dict) -> Path:
    path = tmp_path / "recipe.yaml"
    path.write_text(yaml.safe_dump(recipe), encoding="utf-8")
    return path


# ---------------------------------------------------------------- recipe


def test_final_world_recipe_differs_from_the_twenty_step_recipe_in_its_name_only() -> None:
    """Only the simulated world may differ between the two models."""
    folder = V2.parent
    old, new = (
        retrain.load_recipe(folder / f"predictor_v0_2_0_world_{version}_h20.yaml")
        for version in ("v2", "v3")
    )
    assert new.pop("model_id") == "predictive_v0_2_0_world_v3_h20"
    assert old.pop("model_id") == "predictive_v0_2_0_world_v2_h20"
    assert new == old


def test_v2_recipe_names_scenes_drivers_and_gate_before_the_run() -> None:
    recipe = _v2()
    assert recipe["model_id"] == "predictive_v0_2_0_world_v2"
    assert recipe["world"] == retrain.INVENTORY_WORLD == "ppo_comparison_inventory"
    assert retrain.split_mode(recipe) == retrain.SEED_HOLDOUT
    assert recipe["collection"]["drivers"] == {"goal": 0.5, "orca": 0.5}
    assert "max_steps" not in recipe["collection"]
    assert recipe["acceptance"]["development_seeds"] == [1151, 1200]
    assert recipe["acceptance"]["gate_groups"] == GATE_GROUPS
    assert recipe["acceptance"]["compare_with"] == "predictive_v0_2_0_world_all57_v1"


def test_v2_recipe_keeps_the_all57_training_settings() -> None:
    """Only the data changes: scenes, drivers, perception and seed counts; the model does not."""
    v2 = yaml.safe_load(V2.read_text(encoding="utf-8"))
    all57 = yaml.safe_load(ALL57.read_text(encoding="utf-8"))
    assert v2["training"] == all57["training"]
    assert v2["seeds"]["band"] == all57["seeds"]["band"]
    for key in ("max_agents", "horizon_steps", "max_speed", "shards"):
        assert v2["collection"][key] == all57["collection"][key], key
    base = {k: v for k, v in v2["acceptance"].items() if k in all57["acceptance"]}
    assert base == all57["acceptance"]


def test_v2_scenes_are_the_ppo_comparison_inventory() -> None:
    inventory = comparison_inventory()
    split = retrain.family_split(_v2())
    assert split["fit"] == split["test"] == sorted(inventory.main + inventory.wave_2)
    assert len(split["fit"]) == 125


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"test_split": "family_holdout", "heldout_families": ["x"]}, "seed_holdout"),
        ({"collection": {"drivers": {"goal": 0.5, "ppo": 0.5}}}, "drivers"),
        ({"collection": {"drivers": {"goal": 0.6, "orca": 0.6}}}, "sum to one"),
        ({"collection": {"drivers": {"goal": 0.3, "orca": 0.7}}}, "whole number"),
        ({"acceptance": {"development_seeds": [1151, 1250]}}, "development"),
        ({"acceptance": {"gate_groups": ["overall", "driver=ppo"]}}, "gate group"),
    ],
)
def test_v2_recipe_refuses_inconsistent_values(tmp_path: Path, change: dict, message: str) -> None:
    recipe = yaml.safe_load(V2.read_text(encoding="utf-8"))
    for key, value in change.items():
        recipe[key] = {**recipe[key], **value} if isinstance(recipe.get(key), dict) else value
    with pytest.raises(ValueError, match=message):
        retrain.load_recipe(_write(tmp_path, recipe))


# ---------------------------------------------------------------- split with drivers


def test_v2_split_balances_drivers_per_scene_and_role(tmp_path: Path) -> None:
    out = tmp_path / "split"
    summary = retrain.write_split(V2, MASTER, out)
    counts = _v2()["seeds"]["per_scenario"]
    assert summary["episodes"] == {role: 125 * counts[role] for role in retrain.ROLES}
    assert summary["drivers"] == {"goal": 0.5, "orca": 0.5}
    assert summary["world_sha256"] == retrain.world_sha256(_v2())
    assert Counter(summary["scenario_sources"].values()) == {"main": 57, "wave_2": 68}
    for role in retrain.ROLES:
        assert summary["episodes_by_driver"][role] == {
            "goal": 125 * counts[role] // 2,
            "orca": 125 * counts[role] // 2,
        }
        covered = set()
        for name in summary["manifests"][role]:
            mapping = yaml.safe_load((out / name).read_text(encoding="utf-8"))
            for scene, entries in mapping.items():
                covered.add(scene)
                assert sorted(e["seed"] for e in entries) == summary["seeds"][role]
                assert Counter(e["driver"] for e in entries) == {
                    "goal": counts[role] // 2,
                    "orca": counts[role] // 2,
                }
        assert covered == set(summary["fit_scenarios"])
    again = retrain.write_split(V2, MASTER, tmp_path / "again")
    assert again["manifests"] == summary["manifests"]
    for role in retrain.ROLES:
        for name in summary["manifests"][role]:
            assert (out / name).read_text() == (tmp_path / "again" / name).read_text()


def test_development_split_uses_only_the_recipe_development_seeds(tmp_path: Path) -> None:
    out = tmp_path / "dev"
    summary = retrain.write_development_split(V2, MASTER, out)
    assert summary["seeds"] == list(range(1151, 1201))
    assert all(1001 <= seed <= 1200 for seed in summary["seeds"])
    assert summary["episodes"] == 125 * 50
    assert summary["episodes_by_driver"] == {"goal": 125 * 25, "orca": 125 * 25}
    seen = set()
    for name in summary["manifests"]:
        assert name.startswith("dev_shard")
        for entries in yaml.safe_load((out / name).read_text(encoding="utf-8")).values():
            seen |= {e["seed"] for e in entries}
    assert seen == set(range(1151, 1201))
    with pytest.raises(FileExistsError):
        retrain.write_development_split(V2, MASTER, out)


def test_development_split_needs_development_seeds_in_the_recipe(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="development_seeds"):
        retrain.write_development_split(ALL57, MASTER, tmp_path / "dev")


def test_v2_collector_command_names_the_inventory(tmp_path: Path) -> None:
    argv = retrain.collector_argv(_v2(), tmp_path / "m.yaml", tmp_path / "o.npz")
    assert argv[:2] == [sys.executable, "scripts/training/collect_predictive_hardcase_data.py"]
    assert argv[argv.index("--scenes") + 1] == "ppo_comparison_inventory"
    assert "--scenario-matrix" not in argv
    assert "--max-steps" not in argv
    assert argv[argv.index("--max-speed") + 1] == "1.2"


# ---------------------------------------------------------------- merge and grouped gate

_EPISODES = [
    {"scenario": "m", "source": "main", "seed": 1, "driver": "goal"},
    {"scenario": "m", "source": "main", "seed": 2, "driver": "orca"},
    {"scenario": "w", "source": "wave_2", "seed": 1, "driver": "goal"},
    {"scenario": "w", "source": "wave_2", "seed": 2, "driver": "orca"},
]


def _shard(path: Path, *, seed: int, offset: dict[str, float] | None = None) -> Path:
    """Four episodes of five windows; ``offset`` shifts one driver's targets off CV."""
    rows = 5 * len(_EPISODES)
    rng = np.random.default_rng(seed)
    state = rng.normal(size=(rows, 3, 4)).astype(np.float32)
    taus = 0.1 * np.arange(1, 9, dtype=np.float32)
    target = state[:, :, None, :2] + taus[None, None, :, None] * state[:, :, None, 2:4]
    episode = np.repeat(np.arange(len(_EPISODES), dtype=np.int32), 5)
    for index, entry in enumerate(_EPISODES):
        target[episode == index] += (offset or {}).get(entry["driver"], 0.0)
    episodes = [{**entry, "samples": 5} for entry in _EPISODES]
    metadata = {
        **supervision_metadata("hardcase"),
        "target_source": "simulator_truth_same_identity",
    }
    np.savez_compressed(
        path,
        state=state,
        target=target.astype(np.float32),
        mask=np.ones((rows, 3), dtype=np.float32),
        target_mask=np.ones((rows, 3, 8), dtype=np.float32),
        supervision_metadata_json=json.dumps(metadata, sort_keys=True),
        feature_schema_json=json.dumps({"name": "predictive_legacy_v1"}),
        episode=episode,
        episodes_json=json.dumps(episodes, sort_keys=True),
    )
    return path


def test_merge_keeps_each_sample_on_its_episode(tmp_path: Path) -> None:
    a, b = _shard(tmp_path / "a.npz", seed=1), _shard(tmp_path / "b.npz", seed=2)
    summary = retrain.merge_shards([a, b], tmp_path / "merged.npz")
    assert summary["samples"] == 40
    assert summary["episodes"] == 8
    with np.load(tmp_path / "merged.npz") as merged:
        episodes = json.loads(str(merged["episodes_json"]))
        episode = merged["episode"]
        with np.load(b) as second:
            np.testing.assert_array_equal(merged["state"][20:], second["state"])
    assert len(episodes) == 8
    assert episode.tolist() == np.repeat(np.arange(8), 5).tolist()


def test_merge_refuses_shards_with_and_without_episode_tables(tmp_path: Path) -> None:
    a = _shard(tmp_path / "a.npz", seed=1)
    with np.load(a) as raw:
        arrays = {k: raw[k] for k in raw.files if k not in ("episode", "episodes_json")}
    plain = tmp_path / "plain.npz"
    np.savez_compressed(plain, **arrays)
    with pytest.raises(ValueError, match="episode table"):
        retrain.merge_shards([a, plain], tmp_path / "merged.npz")


def _checkpoint(path: Path) -> Path:
    model = PredictiveTrajectoryModel(
        PredictiveModelConfig(
            max_agents=3, horizon_steps=8, input_dim=4, hidden_dim=8, velocity_residual=True
        )
    )
    torch.nn.init.zeros_(model.decoder[-1].weight)
    torch.nn.init.zeros_(model.decoder[-1].bias)
    save_predictive_checkpoint(path, model=model, optimizer=None, epoch=1)
    return path


def test_grouped_evaluation_reports_every_group_and_gates_the_declared_ones(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A candidate that wins overall and on ORCA but loses on goal episodes fails the gate."""
    data = _shard(tmp_path / "test.npz", seed=4, offset={"orca": 0.05})
    with np.load(data) as raw:
        state, target, episode = raw["state"], raw["target"], raw["episode"]
    # Constant velocity is exact on goal episodes and 0.07 m off on ORCA episodes. The
    # synthetic candidate is exact on ORCA episodes and 0.01 m off on goal episodes.
    cv = state[:, :, None, 0:2] + state[:, :, None, 2:4] * retrain._taus(8, 0.1)
    goal = np.isin(episode, [0, 2])[:, None, None, None]
    fake = np.where(goal, cv + np.array([0.01, 0.0], dtype=np.float32), target)
    real = retrain._checkpoint_predictor

    def predictor(path: Path):
        if Path(path).name != "candidate.pt":
            return real(path)
        return lambda batch, _mask: fake[: batch.shape[0]]

    monkeypatch.setattr(retrain, "_checkpoint_predictor", predictor)
    zero = _checkpoint(tmp_path / "zero.pt")
    candidate = tmp_path / "candidate.pt"
    candidate.write_bytes(zero.read_bytes())
    report = retrain.evaluate(_v2(), data, {"new": candidate, "zero": zero}, candidate="new")
    groups = report["groups"]
    assert set(GATE_GROUPS) <= set(groups)
    assert {"source=main,driver=goal", "source=wave_2,driver=orca"} <= set(groups)
    assert groups["overall"] == report["results"]
    assert groups["overall"]["new"]["ade_m"] < groups["overall"]["constant_velocity"]["ade_m"]
    gate = report["gate"]
    assert set(gate["groups"]) == set(GATE_GROUPS)
    assert gate["groups"]["overall"] is True
    assert gate["groups"]["driver=orca"] is True
    assert gate["groups"]["driver=goal"] is False
    assert gate["passed"] is False
    # The zero-residual checkpoint ties constant velocity in every group.
    for group in groups.values():
        assert group["zero"]["ade_m"] == pytest.approx(
            group["constant_velocity"]["ade_m"], abs=1e-6
        )


def test_grouped_gate_refuses_a_missing_group(tmp_path: Path) -> None:
    data = _shard(tmp_path / "test.npz", seed=5)
    with np.load(data) as raw:
        arrays = {k: raw[k] for k in raw.files}
    keep = np.isin(arrays["episode"], [0, 1])  # main only
    for key in ("state", "target", "mask", "target_mask", "episode"):
        arrays[key] = arrays[key][keep]
    main_only = tmp_path / "main_only.npz"
    np.savez_compressed(main_only, **arrays)
    with pytest.raises(ValueError, match="source=wave_2"):
        retrain.evaluate(
            _v2(), main_only, {"zero": _checkpoint(tmp_path / "z.pt")}, candidate="zero"
        )


def test_entry_point_runs_the_development_seeds_for_a_recipe_that_names_them() -> None:
    sbatch = (ROOT / "SLURM/predictor_v0_2_0_retrain.sbatch").read_text(encoding="utf-8")
    for needle in (
        "development_seeds",
        "dev-split --recipe",
        'collect_shards "$RUN_DIR/dev_split" "$RUN_DIR/dev_data"',
        'evaluate_on "$RUN_DIR/dev_data/dev.npz" "$RUN_DIR/dev_evaluation.json"',
        '"${DEV_FILES[@]}" > SHA256SUMS',
    ):
        assert needle in sbatch, needle


@pytest.mark.parametrize(
    "delta, passed", [(0.0, True), (0.0009, True), (0.0011, False), (np.nan, False)]
)
def test_release_limits_preserve_strict_verdict(tmp_path, monkeypatch, delta, passed):
    """A small miss is still a strict failure. Nonfinite scores must never qualify."""
    recipe = _v2()
    recipe["acceptance"]["release_tolerance_m"] = 0.001
    data = _shard(tmp_path / "test.npz", seed=1001)
    with np.load(data) as raw:
        predictions = raw["target"]
    predictions[:5, :, -1, 0] += delta * 2
    monkeypatch.setattr(retrain, "_checkpoint_predictor", lambda _: lambda *_: predictions)
    report = retrain.evaluate(recipe, data, {"new": data}, candidate="new")
    assert report["gate"]["passed"] is False
    assert report["release_check"]["passed"] is passed
    assert report["groups"]["overall"]["new"]["valid_windows"] == 20


def test_release_requires_all_five_groups(tmp_path):
    recipe = _v2()
    recipe["acceptance"]["release_tolerance_m"] = 0.001
    recipe["acceptance"]["gate_groups"].pop()
    with pytest.raises(ValueError, match="five"):
        retrain.load_recipe(_write(tmp_path, recipe))
