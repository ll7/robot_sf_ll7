"""The 0.2.0 replacement run: PPO and guarded PPO with the replacement retrained weights.

campaign_v0_2_0_analysis.md (inputs section) reruns only PPO and guarded PPO, under
``ppo_v0_2_0`` and ``guarded_ppo_v0_2_0``, with the weights that the selection rule picks among
the four selected retrained policies. Everything else stays the frozen ``_main`` campaign.
"""

from __future__ import annotations

import hashlib
import json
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
from scripts.training import select_ppo_retrain_checkpoint as cli

pytestmark = pytest.mark.new_feature_no_base(
    reason="The parent has no 0.2.0 PPO replacement campaign."
)

ROOT = Path(__file__).resolve().parents[2]
BENCHMARKS = ROOT / "configs/benchmarks"
STEM = "paper_experiment_matrix_v2_h600_s30_benchmark_data_v0_2_0"
MAIN = BENCHMARKS / f"{STEM}_main.yaml"
RUN = BENCHMARKS / f"{STEM}_ppo_replacement.yaml"
MODEL_ID = cli.REPLACEMENT_MODEL_ID
# Replacement key -> the _main arm whose settings it keeps.
ARMS = {"ppo_v0_2_0": "ppo", "guarded_ppo_v0_2_0": "guarded_ppo"}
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


def _main_arm(key: str) -> dict:
    return OLD_WEIGHT_ARMS[key]


def test_replacement_run_copies_every_main_setting_except_its_arms():
    main, run = _raw(MAIN), _raw(RUN)
    for raw in (main, run):
        raw.pop("name")
        raw.pop("planners")
        raw["episode_inventory"].pop("expected_count")
    # The table of backward driving names the ten planners of the study, no PPO arm.
    main.pop("backward_driving")
    assert run == main


def test_replacement_arms_keep_their_main_arm_and_swap_only_the_weights():
    arms = _raw(RUN)["planners"]
    assert [arm["key"] for arm in arms] == list(ARMS) == list(cli.REPLACEMENT_ARMS)
    for arm in arms:
        main_arm = _main_arm(ARMS[arm["key"]])
        drop = {"key", "algo_config"}
        assert {k: v for k, v in arm.items() if k not in drop} == {
            k: v for k, v in main_arm.items() if k not in drop
        }
        assert _raw(ROOT / arm["algo_config"]) == {
            **_raw(ROOT / main_arm["algo_config"]),
            "model_id": MODEL_ID,
        }


def test_replacement_registry_entry_matches_the_selected_policies():
    entries = registry.load_registry(ROOT / "model/registry.yaml")
    entry, selected = entries[MODEL_ID], entries["ppo_release_contract_b_v0_2_0_selected_a"]
    assert entry["action_semantics"] == "velocity_delta"
    assert entry["action_schema"] == CAMPAIGN_DELTA_SCHEMA
    assert entry["benchmark_promotion"] == selected["benchmark_promotion"]
    assert registry.validate_registry_entry_benchmark_promotion(entry) == []
    assert (
        Path(entry["local_path"]) == Path("output/model_cache") / MODEL_ID / f"{MODEL_ID}-model.zip"
    )
    winner = entries["ppo_release_contract_b_v0_2_0_impulse_selected_a"]
    for key in ("sha256", "size_bytes", "config_path", "commit"):
        assert entry[key] == winner[key]
    assert entry["local_only"] is True


def _development(path: Path):
    cfg = load_campaign_config(path)
    return replace(
        cfg, seed_policy=replace(cfg.seed_policy, mode="fixed-list", seeds=tuple(range(1001, 1031)))
    )


def test_replacement_inventory_matches_main_cells_for_two_arms(tmp_path):
    cfg = _development(RUN)
    scenarios = _load_campaign_scenarios(cfg)
    main_scenarios = _load_campaign_scenarios(_development(MAIN))
    assert [s["name"] for s in scenarios] == [s["name"] for s in main_scenarios]
    assert len(scenarios) == 57
    register = tmp_path / "register.yaml"
    register.write_text("status: fixture\n")
    cfg = replace(cfg, episode_inventory=replace(cfg.episode_inventory, register_path=register))
    inventory = build_inventory(cfg, scenarios)
    assert len(inventory["episode_keys"]) == _raw(RUN)["episode_inventory"]["expected_count"]
    assert {tuple(key) for key in inventory["episode_keys"]} == {
        (arm, "differential_drive", scene["name"], seed)
        for arm in ARMS
        for scene in main_scenarios
        for seed in range(1001, 1031)
    }


@pytest.mark.parametrize("stage", [False, True])
def test_replacement_preflight_checks_staged_checkpoint_hash_and_size(tmp_path, monkeypatch, stage):
    cfg = load_campaign_config(RUN)
    monkeypatch.chdir(tmp_path)
    registry_path = _registry_for_weights(tmp_path, b"v4_b")
    with pytest.raises(CampaignCheckpointPreflightError, match="local.only"):
        check_campaign_arm_checkpoints_preflight(
            cfg, registry_path=registry_path, fail_closed_implicit=True, stage=stage
        )
    _stage(tmp_path)
    report = check_campaign_arm_checkpoints_preflight(
        cfg, registry_path=registry_path, fail_closed_implicit=True, stage=stage
    )
    assert report["submit_safe"]
    assert {arm["planner_key"] for arm in report["arms"]} == set(ARMS)
    for arm in report["arms"]:
        assert arm["model_id"] == MODEL_ID
        assert arm["status"] == ("staged" if stage else "present_local")
        assert arm["hash_source"] == "computed_file"
    for content, diagnostic in [(b"v4_a", "SHA-256 mismatch"), (b"wrong size", "size mismatch")]:
        _stage(tmp_path, content)
        with pytest.raises(CampaignCheckpointPreflightError, match=diagnostic) as exc:
            check_campaign_arm_checkpoints_preflight(
                cfg, registry_path=registry_path, fail_closed_implicit=True, stage=stage
            )
        assert set(exc.value.arms) == set(ARMS)


@pytest.fixture
def selection(tmp_path):
    """Four selection records whose checkpoints exist; the rule picks v4_b."""
    paths = []
    for arm, master, successes, collisions in (
        ("v3_a", 198788, 9, 4),
        ("v3_b", 112686, 8, 2),
        ("v4_a", 161496, 7, 3),
        ("v4_b", 123267, 6, 1),
    ):
        checkpoint = tmp_path / "runs" / f"{arm}.zip"
        checkpoint.parent.mkdir(exist_ok=True)
        checkpoint.write_bytes(arm.encode())
        path = tmp_path / f"selection_record_{arm}.json"
        path.write_text(
            json.dumps(
                {
                    "arm": arm,
                    "recipe": {"path": f"/recipes/{arm[:2]}.yaml", "sha256": arm[:2] * 32},
                    "runs": [{"master_seed": master}],
                    "selected": {
                        "run_label": arm,
                        "master_seed": master,
                        "eval_step": 100,
                        "checkpoint_path": str(checkpoint),
                        "episodes": 100,
                        "successes": successes,
                        "collisions": collisions,
                        "score_source": "periodic",
                        "sha256": hashlib.sha256(arm.encode()).hexdigest(),
                    },
                }
            )
        )
        paths.append(path)
    return paths


def _stage(tmp_path: Path, content: bytes = b"v4_b") -> None:
    target = tmp_path / "output/model_cache" / MODEL_ID / f"{MODEL_ID}-model.zip"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(content)


def _registry_for_weights(tmp_path: Path, weights: bytes) -> Path:
    payload = _raw(ROOT / "model/registry.yaml")
    entry = next(entry for entry in payload["models"] if entry["model_id"] == MODEL_ID)
    entry.update(sha256=hashlib.sha256(weights).hexdigest(), size_bytes=len(weights))
    registry_path = tmp_path / "registry.yaml"
    registry_path.write_text(yaml.safe_dump(payload), encoding="utf-8")
    return registry_path


def _decide(selection, out: Path, *extra: str) -> int:
    args = ["replacement", "--output", str(out), *extra]
    for path in selection:
        args.extend(["--record", str(path)])
    return cli.main(args)


def test_replacement_stages_the_winner_for_the_replacement_run(tmp_path, selection):
    out = tmp_path / "selection" / "replacement.json"
    cache = tmp_path / "output/model_cache"
    assert (
        _decide(selection, out, "--stage-model-id", MODEL_ID, "--model-cache-root", str(cache)) == 0
    )
    decision = json.loads(out.read_text())
    staged = cache / MODEL_ID / f"{MODEL_ID}-model.zip"
    assert decision["replacement_arm"] == "v4_b"
    assert decision["recipe"]["path"] == "/recipes/v4.yaml"
    assert decision["staged"] == {
        "model_id": MODEL_ID,
        "path": str(staged),
        "sha256": hashlib.sha256(b"v4_b").hexdigest(),
    }
    assert staged.read_bytes() == b"v4_b"


def test_replacement_refuses_to_stage_bytes_other_than_the_selection(tmp_path, selection):
    (tmp_path / "runs" / "v4_b.zip").write_bytes(b"retrained again")
    out = tmp_path / "replacement.json"
    cache = tmp_path / "output/model_cache"
    assert (
        _decide(selection, out, "--stage-model-id", MODEL_ID, "--model-cache-root", str(cache)) == 2
    )
    assert not out.exists()


def _preflight_report(tmp_path: Path) -> Path:
    from scripts.benchmark import preflight_campaign_checkpoints as preflight

    report = tmp_path / "replacement_preflight.json"
    args = ["--config", str(RUN), "--registry-path", str(_registry_for_weights(tmp_path, b"v4_b"))]
    assert preflight.main([*args, "--report-path", str(report)]) == 0
    return report


def _verify(tmp_path: Path, decision: Path, report: Path) -> int:
    digests = decision.parent / cli.DIGESTS_NAME
    return cli.main(
        [
            "verify-replacement",
            "--digests",
            str(digests),
            "--replacement",
            str(decision),
            "--preflight-report",
            str(report),
        ]
    )


def test_verify_replacement_accepts_the_staged_winner(tmp_path, monkeypatch, selection, capsys):
    monkeypatch.chdir(tmp_path)
    out = tmp_path / "selection" / "replacement.json"
    assert (
        _decide(
            selection, out, "--stage-model-id", MODEL_ID, "--model-cache-root", "output/model_cache"
        )
        == 0
    )
    report = _preflight_report(tmp_path)
    assert _verify(tmp_path, out, report) == 0
    assert capsys.readouterr().out.count("match=true") == 2


@pytest.mark.parametrize(
    ("tamper", "error"),
    [
        ("checkpoint", "differs from the replacement checkpoint"),
        ("digests", "other selection records than published"),
        ("missing_arm", "preflight needs one arm"),
    ],
)
def test_verify_replacement_fails_closed(tmp_path, monkeypatch, selection, capsys, tamper, error):
    monkeypatch.chdir(tmp_path)
    out = tmp_path / "selection" / "replacement.json"
    assert _decide(selection, out) == 0
    _stage(tmp_path)
    report = _preflight_report(tmp_path)
    if tamper == "digests":
        digests = out.parent / cli.DIGESTS_NAME
        payload = json.loads(digests.read_text())
        payload["record_sha256"]["v3_a"] = "0" * 64
        digests.write_text(json.dumps(payload))
    else:
        payload = json.loads(report.read_text())
        if tamper == "checkpoint":
            payload["arms"][0]["checkpoint_sha256"] = hashlib.sha256(b"other").hexdigest()
        else:
            payload["arms"] = [
                a for a in payload["arms"] if a["planner_key"] != "guarded_ppo_v0_2_0"
            ]
        report.write_text(json.dumps(payload))
    assert _verify(tmp_path, out, report) == 2
    assert error in capsys.readouterr().err
