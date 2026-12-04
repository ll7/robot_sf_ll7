"""Ordered development seed binding at the public evaluator entry point."""

import hashlib
import json
import shutil
from dataclasses import replace
from pathlib import Path

import pytest
import yaml

from robot_sf.benchmark.camera_ready._config import load_campaign_config
from robot_sf.benchmark.camera_ready.campaign import run_campaign
from robot_sf.benchmark.map_runner import map_runner_identity

ROOT = Path(__file__).resolve().parents[3]
PANEL = [*range(1101, 1116), *range(4001, 4016)]


def _digest(seeds):
    """Calculate the specification's ordered compact JSON SHA-256."""
    return hashlib.sha256(json.dumps(seeds, separators=(",", ":")).encode()).hexdigest()


def _config(tmp_path, **policy_changes):
    """Author a bounded campaign config with an explicit development binding."""
    shutil.copyfile(ROOT / "maps/svg_maps/classic_crossing.svg", tmp_path / "crossing.svg")
    matrix = tmp_path / "scenarios.yaml"
    matrix.write_text(
        yaml.safe_dump(
            [
                {
                    "name": "crossing",
                    "map_file": "crossing.svg",
                    "simulation_config": {"max_episode_steps": 1, "ped_density": 0.0},
                    "seeds": [1001],
                }
            ]
        )
    )
    policy = {
        "mode": "fixed-list",
        "development_panel": "rlexec-primary-v1",
        "panel_sha256": _digest(PANEL),
        "seeds": PANEL,
    }
    policy.update(policy_changes)
    config = tmp_path / "campaign.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "scenario_matrix": matrix.name,
                "planners": [{"key": "goal", "algo": "goal"}],
                "seed_policy": policy,
                "export_publication_bundle": False,
                "horizon": 1,
                "bootstrap_samples": 10,
            }
        )
    )
    return config


def test_mixed_seed_roles_fail_before_evaluator_construction(tmp_path):
    """Training identities are refused even with a matching ordered-list digest."""
    seeds = [*PANEL[:-1], 100000]

    def evaluator_started(*_args, **_kwargs):
        pytest.fail("seed-role validation let a training identity reach evaluator setup")

    with pytest.raises(ValueError, match="development seed panel.*allowed seed bands"):
        config = load_campaign_config(_config(tmp_path, seeds=seeds, panel_sha256=_digest(seeds)))
        run_campaign(
            config, output_root=tmp_path / "out", prepare_campaign_preflight=evaluator_started
        )


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"mode": "scenario-default"}, "explicit fixed-list"),
        ({"mode": "seed-set", "seed_set": "unopened"}, "explicit fixed-list"),
        ({"seeds": []}, "explicit fixed-list"),
        ({"seeds": [*PANEL[:-1], PANEL[0]]}, "duplicate IDs"),
        ({"seeds": PANEL[::-1], "panel_sha256": _digest(PANEL[::-1])}, "ordered roster"),
        # These retired endpoints are refusal inputs and never reach evaluator setup.
        # seed-holdout: setup-only begin
        ({"seeds": [111]}, "allowed seed bands"),
        ({"seeds": [140]}, "allowed seed bands"),
        # seed-holdout: setup-only end
        ({"seeds": [987654321]}, "allowed seed bands"),
        ({"seeds": [str(seed) for seed in PANEL]}, "allowed seed bands"),
        ({"development_panel": "unknown"}, "unknown development seed panel"),
        ({"panel_sha256": "0" * 64}, "digest mismatch"),
        ({"panel_sha256": None}, "requires a known name and digest"),
    ],
)
def test_development_panel_refuses_implicit_unbound_or_invalid_lists(tmp_path, changes, message):
    """Strict YAML parsing preserves order and types before computing a digest."""
    with pytest.raises(ValueError, match=message):
        load_campaign_config(_config(tmp_path, **changes))


def test_runtime_revalidates_programmatic_panel_before_preflight(tmp_path):
    """An object modified after parsing cannot bypass roster or publication checks."""
    config = load_campaign_config(_config(tmp_path))

    def evaluator_started(*_args, **_kwargs):
        pytest.fail("unvalidated panel reached evaluator setup")

    modified = replace(config.seed_policy, seeds=tuple(PANEL[::-1]))
    with pytest.raises(ValueError, match="ordered roster"):
        run_campaign(
            replace(config, seed_policy=modified),
            prepare_campaign_preflight=evaluator_started,
        )
    with pytest.raises(ValueError, match="publication export disabled"):
        run_campaign(
            replace(config, export_publication_bundle=True),
            prepare_campaign_preflight=evaluator_started,
        )


def test_ordered_development_panel_round_trips_through_native_evaluator(tmp_path, monkeypatch):
    """A one-tick native fixture retains every bound seed and never opens a fallback list."""

    def unexpected_fallback(*_args, **_kwargs):
        pytest.fail("fixed development seed panel accessed the suite seed inventory")

    monkeypatch.setattr(map_runner_identity, "_resolve_seed_list", unexpected_fallback)
    config = load_campaign_config(_config(tmp_path, development_panel="rlexec-transfer-v1"))
    result = run_campaign(config, output_root=tmp_path / "out")
    assert result["total_runs"] == 1
    assert result["unexpected_failed_runs"] == 0, result["warnings"]
    campaign_root = Path(result["campaign_root"])
    manifest = json.loads((campaign_root / "campaign_manifest.json").read_text())
    assert manifest["seed_policy"]["development_panel"] == "rlexec-transfer-v1"
    assert manifest["seed_policy"]["seeds"] == PANEL
    assert manifest["seed_policy"]["panel_sha256"] == _digest(PANEL)
    (episodes,) = campaign_root.glob("runs/**/episodes.jsonl")
    rows = [json.loads(line) for line in episodes.read_text().splitlines()]
    assert [row["seed"] for row in rows] == PANEL
