"""Acceptance and refusal controls for the issue 10540 diagnostic."""

import json
import os
import subprocess
import sys
from copy import deepcopy
from functools import partial
from pathlib import Path
from runpy import run_path

import pytest
import yaml

from robot_sf.benchmark import runner
from robot_sf.benchmark.camera_ready._config import load_campaign_config
from robot_sf.benchmark.map_runner.map_runner import _run_map_episode
from robot_sf.benchmark.map_runner_policies.map_runner_policy_resolution import (
    resolve_episode_policy_runtime,
)
from robot_sf.benchmark.utils import _config_hash
from tests.validation import issue_10540_speed_cap_campaign as campaign

RUNNER = Path("tests/validation/issue_10540_speed_cap_campaign.py")
CONFIG = Path("configs/benchmarks/issue_10540_equal_caps_v1.yaml")


def test_frozen_plan_preserves_bindings_and_identifies_inner_cap(tmp_path):
    """The real preparation path keeps inner semantics and excludes an ineligible binding."""
    functions = run_path(str(RUNNER))
    plan = functions["build_plan"](CONFIG, tmp_path)
    assert plan["full_rows"] == 8400
    assert plan["matched_rows"] == 7800
    assert len(plan["cells"]) == 10
    assert sum(cell["matched"] for cell in plan["ledger"]) == 130
    assert {cell["seed_count"] for cell in plan["ledger"]} == {30}
    assert {cell["original_outer_m_s"] for cell in plan["ledger"]} == {2.0}
    assert {cell["common_outer_m_s"] for cell in plan["ledger"]} == {1.0}
    assert plan["duration"]["estimated_wall_hours"] == pytest.approx(12.13333333)
    assert plan["duration"]["estimated_core_hours"] == pytest.approx(121.33333333)
    assert plan["duration"]["allocated_core_hours"] == 240
    guarded = [entry for entry in plan["ledger"] if entry["binding"] == "guarded_ppo"]
    assert len(guarded) == 10
    assert all(entry["common_effective_m_s"]["risk_dwa"] == 0.9 for entry in guarded)
    assert all(not entry["matched"] for entry in guarded)
    switch = next(
        entry
        for entry in plan["ledger"]
        if entry["binding"] == "scenario_adaptive_hybrid_orca_v2_bottleneck_yield_v4"
        and entry["cell"] == "francis2023_leave_group"
    )
    assert switch["algorithm"] == "orca"
    assert switch["inner_m_s"] == {"primary": 1.15}


def test_only_explicit_selector_changes_the_drive(tmp_path):
    """The original branch bypasses materialization and the common branch keeps planner bytes."""
    functions = run_path(str(RUNNER))
    original = functions["prepare"](CONFIG, tmp_path)
    before = original.read_bytes()
    assert not (tmp_path / "helper").exists()
    common = functions["prepare"](CONFIG, tmp_path, selector="common")
    assert original.read_bytes() == before
    control_cfg, common_cfg = map(load_campaign_config, (original, common))
    assert control_cfg.planners == common_cfg.planners
    assert control_cfg.scenario_matrix_path != common_cfg.scenario_matrix_path
    guarded = next(bind for bind in common_cfg.planners if bind.key == "guarded_ppo")
    _, resolved = resolve_episode_policy_runtime(
        default_algo=guarded.algo,
        algo_config_path=str(guarded.algo_config_path),
        scenario={"name": "classic_bottleneck_medium"},
        seed=1001,
    )
    assert resolved["fallback_risk_dwa"]["max_linear_speed"] == 0.9


def test_census_refuses_missing_duplicate_or_degraded_rows():
    """Only each planned identity exactly once can enter the matched data."""
    validate = partial(campaign.validate_census, arm="original", binding="goal")
    params = {
        "algo": "goal",
        "algo_config_hash": _config_hash({}),
        "metadata": {"speed_cap_acquisition": {"arm": "original", "binding": "goal"}},
    }

    def row(seed, status="ok"):
        return {
            "scenario_id": "classic_bottleneck_medium",
            "seed": seed,
            "scenario_params": params,
            "config_hash": _config_hash(params),
            "algorithm_metadata": {"status": status, "algorithm": "goal"},
        }

    expected = {
        ("classic_bottleneck_medium", seed): ("goal", _config_hash({})) for seed in (1001, 1002)
    }
    assert validate([row(1001), row(1002)], expected) is None
    metric_unavailable = row(1002)
    metric_unavailable["algorithm_metadata"]["paired_effect_metric_producer"] = {
        "fields": {"false_positive_stop_rate": {"status": "not_available"}}
    }
    assert validate([row(1001), metric_unavailable], expected) is None
    metric_unavailable["algorithm_metadata"]["checkpoint_provenance"] = {"fallback_used": True}
    with pytest.raises(ValueError, match="non-native episode"):
        validate([row(1001), metric_unavailable], expected)
    with pytest.raises(ValueError, match="missing planned episode"):
        validate([row(1001)], expected)
    with pytest.raises(ValueError, match="duplicate episode"):
        validate([row(1001), row(1001)], expected)
    with pytest.raises(ValueError, match="non-native episode"):
        validate([row(1001), row(1002, "degraded")], expected)
    with pytest.raises(ValueError, match="unplanned episode"):
        validate([row(1001), row(1003)], expected)
    wrong_algorithm = row(1002)
    wrong_algorithm["algorithm_metadata"]["algorithm"] = "orca"
    with pytest.raises(ValueError, match="planner status or identity mismatch"):
        validate([row(1001), wrong_algorithm], expected)


def test_refuses_unfrozen_development_identities(tmp_path):
    """An edited or coerced seed list cannot silently enter the frozen matrix."""
    prepare = run_path(str(RUNNER))["prepare"]
    bad = yaml.safe_load(CONFIG.read_bytes())
    bad["seeds"][0] = "1001"
    config = tmp_path / "edited.yaml"
    config.write_text(yaml.safe_dump(bad))
    with pytest.raises(ValueError, match="frozen development identities"):
        prepare(config, tmp_path / "work")


@pytest.mark.parametrize(
    ("bindings", "cell", "same_effective_config"),
    [
        (
            (
                "hybrid_rule_v4_fast_progress_static_escape",
                "hybrid_rule_v4_fast_progress_static_escape_continuous",
            ),
            "classic_bottleneck_medium",
            False,
        ),
        (
            (
                "scenario_adaptive_hybrid_orca_v2_bottleneck_yield_v4",
                "scenario_adaptive_hybrid_orca_v2_collision_guard_v4",
            ),
            "francis2023_leave_group",
            True,
        ),
    ],
    ids=("static-escape", "shared-orca-override"),
)
def test_acquisition_refuses_native_row_from_other_binding(
    tmp_path, monkeypatch, bindings, cell, same_effective_config
):
    """Native rows cannot move between release bindings that share an algorithm."""
    if same_effective_config:
        pytest.importorskip("rvo2", exc_type=ImportError)
    scratch = tmp_path / "scratch"
    plan = campaign.build_plan(CONFIG, scratch)
    plan["ledger"] = [
        entry for entry in plan["ledger"] if entry["binding"] in bindings and entry["cell"] == cell
    ]
    plan.update(seeds=[1001], matched_rows=4)
    rows = {}
    substitute = False
    alternative_config = None

    def bounded_batch(scenarios, *, out_path, algo, algo_config_path):
        first_run = f"{bindings[0]}__{campaign.KINEMATICS}"
        if substitute and not same_effective_config and out_path.parent.name == first_run:
            algo_config_path = alternative_config
        sample = deepcopy(scenarios[0])
        sample["metadata"].pop("scenario_horizon")
        sample["simulation_config"]["max_episode_steps"] = 2
        row = _run_map_episode(
            sample,
            1001,
            horizon=2,
            dt=0.1,
            record_forces=False,
            snqi_weights=None,
            snqi_baseline=None,
            algo=algo,
            algo_config_path=algo_config_path,
            scenario_path=campaign.ROOT / "scoped_scenarios.json",
        )
        rows[out_path] = row
        out_path.write_text(json.dumps(row) + "\n")

    def bounded_campaign(
        cfg, *, output_root, campaign_id, skip_publication_bundle, run_batch, arm_isolation
    ):
        assert skip_publication_bundle and arm_isolation == "in_process"
        nonlocal alternative_config
        alternative = next(planner for planner in cfg.planners if planner.key == bindings[1])
        alternative_config = str(alternative.algo_config_path)
        root = output_root / campaign_id
        _, cells = campaign._config_and_cells(scratch / "original.yaml")
        sources = []
        for planner in cfg.planners:
            source = root / "runs" / f"{planner.key}__{campaign.KINEMATICS}" / "episodes.jsonl"
            source.parent.mkdir(parents=True, exist_ok=True)
            sources.append(source)
            run_batch(
                [cells[cell]],
                out_path=source,
                algo=planner.algo,
                algo_config_path=str(planner.algo_config_path),
            )
        first, second = sources
        first_params, second_params = (rows[source]["scenario_params"] for source in sources)
        assert first_params["algo"] == second_params["algo"]
        assert (first_params["algo_config_hash"] == second_params["algo_config_hash"]) is (
            same_effective_config or substitute
        )
        if substitute and same_effective_config:
            first.write_bytes(second.read_bytes())
        return {"campaign_root": str(root), "exit_code": 0, "total_episodes": 2}

    monkeypatch.setattr(campaign, "run_campaign", bounded_campaign)
    monkeypatch.setattr(runner, "run_batch", bounded_batch)
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    campaign._run_arm(scratch, "original", plan, bundle)
    substitute = True
    with pytest.raises(ValueError, match="release binding or effective configuration mismatch"):
        campaign._run_arm(scratch, "original", plan, bundle)


def test_partial_acquisition_keeps_pair_census(tmp_path, monkeypatch):
    """A refused campaign leaves enough information to account for each incomplete pair."""
    scratch = tmp_path / "scratch"
    output = tmp_path / "evidence"
    cell = "classic_bottleneck_medium"
    plan = campaign.build_plan(CONFIG, scratch)
    plan["ledger"] = [
        entry for entry in plan["ledger"] if entry["binding"] == "goal" and entry["cell"] == cell
    ]
    plan.update(seeds=[1001, 1002], matched_rows=4)

    def bounded_batch(scenarios, *, out_path, algo, algo_config_path):
        sample = deepcopy(scenarios[0])
        sample["metadata"].pop("scenario_horizon")
        sample["simulation_config"]["max_episode_steps"] = 2
        row = _run_map_episode(
            sample,
            1001,
            horizon=2,
            dt=0.1,
            record_forces=False,
            snqi_weights=None,
            snqi_baseline=None,
            algo=algo,
            algo_config_path=algo_config_path,
            scenario_path=campaign.ROOT / "scoped_scenarios.json",
        )
        out_path.write_text(json.dumps(row) + "\n")

    def partial_campaign(
        cfg, *, output_root, campaign_id, skip_publication_bundle, run_batch, arm_isolation
    ):
        assert skip_publication_bundle and arm_isolation == "in_process"
        assert campaign_id == "issue-10540-original"
        root = output_root / campaign_id
        _, cells = campaign._config_and_cells(scratch / "original.yaml")
        source = root / "runs" / f"goal__{campaign.KINEMATICS}" / "episodes.jsonl"
        source.parent.mkdir(parents=True)
        run_batch([cells[cell]], out_path=source, algo=cfg.planners[0].algo, algo_config_path=None)
        source.with_name("summary.json").write_text(
            json.dumps(
                {"failures": [{"scenario_id": cell, "seed": 1002, "error": "worker refused"}]}
            )
        )
        return {"campaign_root": str(root), "exit_code": 1, "total_episodes": 1}

    monkeypatch.setattr(campaign, "run_campaign", partial_campaign)
    monkeypatch.setattr(runner, "run_batch", bounded_batch)
    monkeypatch.setattr(campaign, "build_plan", lambda *_: plan)
    monkeypatch.setattr(campaign, "_checkpoints", lambda *_: [])
    monkeypatch.setattr(campaign, "_runtime_witness", lambda *_: [])
    monkeypatch.setattr(campaign, "_check_source", lambda *_: None)
    monkeypatch.setenv("SLURM_JOB_ID", "42")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "campaign",
            "run",
            "--config",
            str(CONFIG),
            "--scratch",
            str(scratch),
            "--output",
            str(output),
            "--source-head",
            "0" * 40,
            "--checkpoint-receipt",
            "test-receipt.json",
        ],
    )

    with pytest.raises(ValueError, match="campaign did not complete the matched census"):
        campaign.main()
    assert not (output / "COMPLETE").exists()
    census = json.loads((output / "failure_census.json").read_text())
    assert census["job_id"] == "42"
    assert census["complete_arms"] == []
    pairs = {
        (item["arm"], item["binding"], item["cell"], item["seed"]): item
        for item in census["refusals"]
        if "cell" in item
    }
    failed = ("original", "goal", cell, 1002)
    unstarted = [("common", "goal", cell, seed) for seed in (1001, 1002)]
    assert set(pairs) == {failed, *unstarted}
    assert pairs[failed]["reason"] == "missing planned episode"
    assert pairs[failed]["worker_error"] == "worker refused"
    assert all(pairs[key]["reason"] == "arm not started after earlier refusal" for key in unstarted)


@pytest.mark.parametrize("suffix", ["", "/"], ids=["plain-path", "trailing-slash"])
def test_slurm_wrapper_keeps_failure_streams_private(tmp_path, monkeypatch, suffix):
    """The launcher preserves both failure streams in the job's private durable log."""
    checkout = tmp_path / "checkout"
    launcher = checkout / ".venv/bin/python"
    launcher.parent.mkdir(parents=True)
    launcher.write_text("#!/bin/sh\necho 'runner stdout'\necho 'runner stderr' >&2\nexit 1\n")
    launcher.chmod(0o700)
    git_shim = tmp_path / "git"
    git_shim.write_text("#!/bin/sh\nprintf '%040d\\n' 0\n")
    git_shim.chmod(0o700)
    receipt = tmp_path / "receipt.json"
    receipt.touch()
    output = tmp_path / "evidence"
    monkeypatch.setenv("PATH", f"{tmp_path}:{os.environ['PATH']}")
    monkeypatch.setenv("SLURM_JOB_ID", "42")
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "10")
    monkeypatch.setenv("SLURM_JOB_NUM_NODES", "1")
    monkeypatch.setenv("SLURM_TMPDIR", str(tmp_path))

    result = subprocess.run(
        [
            "bash",
            "SLURM/issue_10540_speed_caps.sbatch",
            str(checkout),
            "0" * 40,
            str(receipt),
            f"{output}{suffix}",
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=15,
    )
    assert result.returncode == 1
    assert "runner stdout" not in result.stdout
    assert "runner stderr" not in result.stderr
    assert not (output / "COMPLETE").exists()
    log = output.with_suffix(".log")
    assert log.read_text().splitlines() == ["runner stdout", "runner stderr"]
    assert log.stat().st_mode & 0o077 == 0
