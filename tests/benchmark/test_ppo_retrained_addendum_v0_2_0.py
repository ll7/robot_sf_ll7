"""The retrained-PPO addendum runs the frozen _main matrix with only its planner arms changed."""

from __future__ import annotations

import hashlib
from dataclasses import replace
from pathlib import Path

import pytest
import yaml

from robot_sf.baselines.ppo import CAMPAIGN_DELTA_SCHEMA
from robot_sf.benchmark.camera_ready._config import _load_campaign_scenarios, load_campaign_config
from robot_sf.benchmark.camera_ready.episode_inventory import build_inventory
from robot_sf.benchmark.campaign.campaign_checkpoint_preflight import (
    CampaignCheckpointPreflightError,
    check_campaign_arm_checkpoints_preflight,
)
from robot_sf.models import registry
from robot_sf.training.ppo_checkpoint_selection import stage_selected_checkpoint

pytestmark = pytest.mark.new_feature_no_base(
    reason="The parent has no retrained-PPO addendum campaign."
)

ROOT = Path(__file__).resolve().parents[2]
BENCHMARKS = ROOT / "configs/benchmarks"
STEM = "paper_experiment_matrix_v2_h600_s30_benchmark_data_v0_2_0"
MAIN = BENCHMARKS / f"{STEM}_main.yaml"
ADDENDUM = BENCHMARKS / f"{STEM}_ppo_retrained.yaml"
ARMS = {
    "ppo_retrained_v3_a": (
        "ppo_release_contract_b_v0_2_0_selected_a",
        "configs/training/ppo/expert_ppo_release_contract_b_v0_2_0_radius_035.yaml",
    ),
    "ppo_retrained_v3_b": (
        "ppo_release_contract_b_v0_2_0_selected_b",
        "configs/training/ppo/expert_ppo_release_contract_b_v0_2_0_radius_035.yaml",
    ),
    "ppo_retrained_v4_a": (
        "ppo_release_contract_b_v0_2_0_impulse_selected_a",
        "configs/training/ppo/expert_ppo_release_contract_b_v0_2_0_impulse_radius_035.yaml",
    ),
    "ppo_retrained_v4_b": (
        "ppo_release_contract_b_v0_2_0_impulse_selected_b",
        "configs/training/ppo/expert_ppo_release_contract_b_v0_2_0_impulse_radius_035.yaml",
    ),
}
SELECTED_CHECKPOINTS = {
    "ppo_retrained_v3_a": (
        "1521e95c810d685ff3e27cd03f4e11e4299d06a967676de2c07668e3a9846489",
        169486680,
    ),
    "ppo_retrained_v3_b": (
        "d8d33b53512bb8fdb63b5b18771b5320e784403a062119b0b80897978abcd64a",
        169486595,
    ),
    "ppo_retrained_v4_a": (
        "35fcda37ae4e920c1b05bf860727cc4b05782a091a0a63140fd2dc6925109e69",
        169486751,
    ),
    "ppo_retrained_v4_b": (
        "f72b19a18aa887e2467f9e480e283fac925f46757e2439eb133fe5ade02444ab",
        169486663,
    ),
}


# The old-weight entries _main carried until the 2026-12-14 roster decision, which left models
# trained for another world out of the 0.2.0 waves. The PPO path keeps their settings and swaps
# only the weights, so the entries stay pinned here.
OLD_WEIGHT_ARMS = {
    "ppo": {
        "key": "ppo",
        "algo": "ppo",
        "planner_group": "experimental",
        "algo_config": "configs/baselines/ppo_release_robot_0_0_8_cpu.yaml",
        "benchmark_profile": "experimental",
        "adapter_impact_eval": True,
    },
    "guarded_ppo": {
        "key": "guarded_ppo",
        "algo": "guarded_ppo",
        "planner_group": "experimental",
        "algo_config": "configs/algos/guarded_ppo_release_v0_2_0.yaml",
        "benchmark_profile": "experimental",
    },
}


def _raw(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def test_addendum_copies_every_main_setting_except_its_arms():
    main, addendum = _raw(MAIN), _raw(ADDENDUM)
    for raw in (main, addendum):
        raw.pop("name")
        raw.pop("planners")
        raw["episode_inventory"].pop("expected_count")
    # The table of backward driving names the ten planners of the study, no PPO arm.
    main.pop("backward_driving")
    assert addendum == main


def test_addendum_arms_mirror_the_transfer_ppo_arm():
    main_ppo = OLD_WEIGHT_ARMS["ppo"]
    main_algo = _raw(ROOT / main_ppo["algo_config"])
    arms = _raw(ADDENDUM)["planners"]
    assert [arm["key"] for arm in arms] == list(ARMS)
    for arm in arms:
        model_id, recipe = ARMS[arm["key"]]
        same = {k: v for k, v in arm.items() if k not in {"key", "algo_config"}}
        assert same == {k: v for k, v in main_ppo.items() if k not in {"key", "algo_config"}}
        algo = _raw(ROOT / arm["algo_config"])
        assert algo == {**main_algo, "model_id": model_id}
        entry = registry.load_registry(ROOT / "model/registry.yaml")[model_id]
        assert entry["config_path"] == recipe
        assert (entry["sha256"], entry["size_bytes"]) == SELECTED_CHECKPOINTS[arm["key"]]
        assert entry["local_only"] is True
        assert entry["action_semantics"] == "velocity_delta"
        assert entry["action_schema"] == CAMPAIGN_DELTA_SCHEMA
        assert registry.validate_registry_entry_benchmark_promotion(entry) == []
        # The selection script stages the chosen weights exactly at the registry path.
        staged = Path("output/model_cache") / model_id / f"{model_id}-model.zip"
        assert Path(entry["local_path"]) == staged


def _development(path: Path):
    cfg = load_campaign_config(path)
    return replace(
        cfg, seed_policy=replace(cfg.seed_policy, mode="fixed-list", seeds=tuple(range(1001, 1031)))
    )


def test_addendum_inventory_matches_main_cells_for_four_policies(tmp_path):
    cfg = _development(ADDENDUM)
    scenarios = _load_campaign_scenarios(cfg)
    main_scenarios = _load_campaign_scenarios(_development(MAIN))
    assert [s["name"] for s in scenarios] == [s["name"] for s in main_scenarios]
    register = tmp_path / "register.yaml"
    register.write_text("status: fixture\n")
    cfg = replace(cfg, episode_inventory=replace(cfg.episode_inventory, register_path=register))
    inventory = build_inventory(cfg, scenarios)
    assert len(inventory["episode_keys"]) == 6840
    assert {tuple(key) for key in inventory["episode_keys"]} == {
        (arm, "differential_drive", scene["name"], seed)
        for arm in ARMS
        for scene in main_scenarios
        for seed in range(1001, 1031)
    }


@pytest.mark.parametrize("stage", [False, True])
def test_addendum_preflight_checks_staged_checkpoint_hash(tmp_path, monkeypatch, stage):
    cfg = load_campaign_config(ADDENDUM)
    monkeypatch.chdir(tmp_path)
    registry_path = tmp_path / "registry.yaml"
    payload = _raw(ROOT / "model/registry.yaml")
    selected_ids = {model_id for model_id, _ in ARMS.values()}
    for entry in payload["models"]:
        if entry["model_id"] in selected_ids:
            expected = entry["model_id"].encode()
            entry["sha256"] = hashlib.sha256(expected).hexdigest()
            entry["size_bytes"] = len(expected)
    registry_path.write_text(yaml.safe_dump(payload), encoding="utf-8")
    with pytest.raises(CampaignCheckpointPreflightError, match="local.only"):
        check_campaign_arm_checkpoints_preflight(
            cfg, registry_path=registry_path, fail_closed_implicit=True, stage=stage
        )
    for model_id, _recipe in ARMS.values():
        source = tmp_path / f"{model_id}.zip"
        source.write_bytes(model_id.encode())
        stage_selected_checkpoint(source, model_id=model_id, cache_root=Path("output/model_cache"))
    report = check_campaign_arm_checkpoints_preflight(
        cfg, registry_path=registry_path, fail_closed_implicit=True, stage=stage
    )
    assert report["submit_safe"]
    assert {arm["planner_key"] for arm in report["arms"]} == set(ARMS)
    for arm in report["arms"]:
        assert arm["status"] == ("staged" if stage else "present_local")
        assert arm["hash_source"] == "computed_file"
    model_id = ARMS["ppo_retrained_v3_a"][0]
    target = Path("output/model_cache") / model_id / f"{model_id}-model.zip"
    target.write_bytes(b"x" * len(model_id))
    with pytest.raises(CampaignCheckpointPreflightError, match="SHA-256 mismatch") as exc:
        check_campaign_arm_checkpoints_preflight(
            cfg, registry_path=registry_path, fail_closed_implicit=True, stage=stage
        )
    assert exc.value.arms == ("ppo_retrained_v3_a",)
