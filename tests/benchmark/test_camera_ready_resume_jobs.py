"""Real multi-seed campaign resume coverage for issue #10025."""

from __future__ import annotations

import json
import shutil
from typing import TYPE_CHECKING

import pytest
import yaml

from robot_sf.benchmark.camera_ready._config import _load_campaign_scenarios
from robot_sf.benchmark.camera_ready._resume_plan import (
    ResumeMismatchError,
    _expected_jobs,
    build_resume_plan,
)
from robot_sf.benchmark.camera_ready_campaign import load_campaign_config, run_campaign
from robot_sf.common.artifact_paths import get_repository_root

if TYPE_CHECKING:
    from pathlib import Path

ARM = "social_force__differential_drive"
ARM_REPORT_FIELDS = (
    "availability_status",
    "benchmark_success",
    "execution_mode",
    "preflight_status",
    "readiness_status",
    "readiness_tier",
)


@pytest.fixture(scope="module")
def real_campaign(tmp_path_factory):
    """Produce six real rows once, without injecting campaign or runner collaborators."""
    return _run_fixture_campaign(tmp_path_factory.mktemp("resume-jobs"), [1001, 1002, 1003])


@pytest.fixture(scope="module")
def four_row_campaign(tmp_path_factory):
    """Produce the two-cell, two-seed arm used by the crash regressions."""
    return _run_fixture_campaign(tmp_path_factory.mktemp("resume-four"), [1001, 1002])


def _run_fixture_campaign(root: Path, seeds: list[int]):
    """Run a development-seed campaign with the real map runner."""
    repo = get_repository_root()
    matrix = root / "scenarios.yaml"
    matrix.write_text(
        yaml.safe_dump(
            {
                "includes": [
                    str(
                        repo
                        / "configs/scenarios/classic_interactions_francis2023_release_0_0_8_v1.yaml"
                    )
                ],
                "select_scenarios": ["francis2023_leave_group", "francis2023_blind_corner"],
            }
        ),
        encoding="utf-8",
    )
    config = {
        "name": "resume-jobs",
        "paper_facing": False,
        "scenario_matrix": str(matrix),
        "seed_policy": {"mode": "fixed-list", "seeds": seeds},
        "snqi_weights": "configs/benchmarks/snqi_weights_camera_ready_v3.json",
        "snqi_baseline": "tests/data/snqi/resume_metric_v2_baseline.json",
        "snqi_contract": {"enabled": False},
        "workers": 1,
        "horizon": 1,
        "dt": 0.1,
        "resume": True,
        "bootstrap_samples": 20,
        "bootstrap_seed": 1001,
        "kinematics_matrix": ["differential_drive"],
        "export_publication_bundle": False,
        "planners": [
            {
                "key": "social_force",
                "algo": "social_force",
                "benchmark_profile": "baseline-safe",
                "algo_config": "configs/algos/social_force_resolution_independent_v2_kernel_wrapped_v2.yaml",
            }
        ],
    }
    config_path = root / "campaign.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    cfg = load_campaign_config(config_path)
    result = run_campaign(
        cfg, output_root=root, campaign_id="fixture", skip_publication_bundle=True
    )
    campaign = root / "fixture"
    assert (
        json.loads((campaign / "reports" / "campaign_integrity.json").read_text())["status"]
        == "valid"
    )
    assert result is not None
    return cfg, campaign, _load_campaign_scenarios(cfg)


def _plan(cfg, campaign: Path, scenarios):
    """Inspect the same effective scenarios and planner identity used by the campaign."""
    planner = cfg.planners[0]
    return build_resume_plan(
        campaign / "runs",
        planners=[
            {
                "key": planner.key,
                "algo": planner.algo,
                "algo_config_path": str(planner.algo_config_path),
            }
        ],
        kinematics_matrix=["differential_drive"],
        scenarios=scenarios,
    )[0]


def test_partial_arm_runs_only_missing_rows_and_becomes_valid(real_campaign, tmp_path):
    """Four of six real rows must lead to two dispatches, preserving the banked bytes."""
    cfg, original, scenarios = real_campaign
    campaign = tmp_path / "fixture"
    shutil.copytree(original, campaign)
    episodes = campaign / "runs" / ARM / "episodes.jsonl"
    full = episodes.read_bytes().splitlines(keepends=True)
    # Keep a non-prefix subset to prove filtering uses identities, not a row offset.
    banked_indices = (0, 2, 3, 5)
    banked = [full[index] for index in banked_indices]
    episodes.write_bytes(b"".join(banked))
    verdict = _plan(cfg, campaign, scenarios)
    assert verdict.expected_total == 6
    assert verdict.verdict == "continue-from-4"
    assert verdict.episodes_remaining == 2

    run_campaign(cfg, output_root=tmp_path, campaign_id="fixture", skip_publication_bundle=True)
    after = episodes.read_bytes().splitlines(keepends=True)
    assert len(after) == 6
    assert [after[index] for index in banked_indices] == banked
    rows = [json.loads(line) for line in after]
    # The streaming journal restores the original job order on completion.
    assert [row["episode_id"] for row in rows] == [json.loads(line)["episode_id"] for line in full]
    assert {(row["scenario_id"], row["seed"]) for row in rows} == {
        (scenario, seed)
        for scenario in ("francis2023_leave_group", "francis2023_blind_corner")
        for seed in (1001, 1002, 1003)
    }
    summary = json.loads((campaign / "runs" / ARM / "summary.json").read_text())
    assert summary["written"] == 2
    assert (
        json.loads((campaign / "reports" / "campaign_integrity.json").read_text())["status"]
        == "valid"
    )


def test_in_process_completed_resume_retains_planner_report(four_row_campaign, tmp_path):
    """A second resume must reuse the report of an arm completed in a prior invocation."""
    cfg, original, _ = four_row_campaign
    campaign = tmp_path / "fixture"
    shutil.copytree(original, campaign)
    arm = campaign / "runs" / ARM
    episodes = arm / "episodes.jsonl"
    summary_path = arm / "summary.json"
    episodes.write_bytes(b"".join(episodes.read_bytes().splitlines(keepends=True)[:2]))
    summary_path.unlink()

    run_campaign(cfg, output_root=tmp_path, campaign_id="fixture", skip_publication_bundle=True)
    completed_summary = json.loads(summary_path.read_text())
    completed_rows = episodes.read_bytes()
    run_campaign(cfg, output_root=tmp_path, campaign_id="fixture", skip_publication_bundle=True)

    report_path = "reports/campaign_summary.json"
    expected = json.loads((original / report_path).read_text())["planner_rows"][0]
    actual = json.loads((campaign / report_path).read_text())["planner_rows"][0]
    assert {key: actual[key] for key in ARM_REPORT_FIELDS} == {
        key: expected[key] for key in ARM_REPORT_FIELDS
    }
    assert (completed_summary["episodes_total"], completed_summary["written"]) == (4, 2)
    assert (
        json.loads(summary_path.read_text())["algorithm_metadata_contract"]
        == (completed_summary["algorithm_metadata_contract"])
    )
    assert episodes.read_bytes() == completed_rows


def test_subprocess_resume_declares_all_four_rows(four_row_campaign, tmp_path):
    """A two-row prefix plus two new writes must pass campaign integrity."""
    cfg, original, _ = four_row_campaign
    campaign = tmp_path / "fixture"
    shutil.copytree(original, campaign)
    arm = campaign / "runs" / ARM
    episodes = arm / "episodes.jsonl"
    banked = episodes.read_bytes().splitlines(keepends=True)[:2]
    episodes.write_bytes(b"".join(banked))
    (arm / "summary.json").unlink()

    run_campaign(
        cfg,
        output_root=tmp_path,
        campaign_id="fixture",
        skip_publication_bundle=True,
        arm_isolation="subprocess",
    )

    integrity = json.loads((campaign / "reports" / "campaign_integrity.json").read_text())
    assert integrity["status"] == "valid", integrity["blockers"]
    summary = json.loads((arm / "summary.json").read_text())
    assert (summary["episodes_total"], summary["written"]) == (4, 2)
    rows = episodes.read_bytes().splitlines(keepends=True)
    assert len(rows) == 4
    assert rows[:2] == banked


@pytest.mark.parametrize(
    "summary_state",
    ["missing", "torn", "stale-count", "stale-order"],
)
def test_complete_journal_finalizes_in_job_order(four_row_campaign, tmp_path, summary_state):
    """Finalizing a complete journal preserves its bytes and recoverable planner results."""
    cfg, original, _ = four_row_campaign
    campaign = tmp_path / "fixture"
    shutil.copytree(original, campaign)
    arm = campaign / "runs" / ARM
    episodes = arm / "episodes.jsonl"
    ordered = episodes.read_bytes().splitlines(keepends=True)
    assert len(ordered) == 4
    if summary_state != "stale-count":
        episodes.write_bytes(b"".join(reversed(ordered)))
    summary_path = arm / "summary.json"
    uninterrupted_summary = json.loads(summary_path.read_text())
    if summary_state == "missing":
        summary_path.unlink()
    elif summary_state == "torn":
        summary_path.write_text("{", encoding="utf-8")
    else:
        stale = {**uninterrupted_summary, "metrics": {}}
        if summary_state == "stale-count":
            stale.pop("episodes_total", None)
            stale.update(total_jobs=2, written=2, successful_jobs=2)
        summary_path.write_text(json.dumps(stale), encoding="utf-8")

    result = run_campaign(
        cfg,
        output_root=tmp_path,
        campaign_id="fixture",
        skip_publication_bundle=True,
        arm_isolation="subprocess",
    )

    assert result["benchmark_success"]
    assert episodes.read_bytes() == b"".join(ordered)
    summary = json.loads(summary_path.read_text())
    assert (summary["total_jobs"], summary["episodes_total"], summary["written"]) == (4, 4, 0)
    report_path = "reports/campaign_summary.json"
    expected = json.loads((original / report_path).read_text())["planner_rows"][0]
    if summary_state in {"missing", "torn"}:
        expected["preflight_status"] = "unrecovered"
    result_report = json.loads((campaign / report_path).read_text())
    actual = result_report["planner_rows"][0]
    fields = (
        *ARM_REPORT_FIELDS,
        "planner_command_space",
        "projection_policy",
        "commands_evaluated",
    )
    assert {key: actual[key] for key in fields} == {key: expected[key] for key in fields}
    assert actual["most_likely_failure_reason"] == ""
    assert summary["metrics"] == uninterrupted_summary["metrics"]
    assert result_report["arm_rollup"][0]["episodes_total"] == 4
    assert result_report["arm_rollup"][0]["episodes_written"] == 0


def test_complete_arm_skips_all_six_identities(real_campaign, tmp_path):
    """A complete multi-seed arm has the right denominator and reuses its exact row bytes."""
    cfg, original, scenarios = real_campaign
    assert cfg.snqi_baseline_path is not None, (
        "resume fixture must load a pinned metric-v2 baseline"
    )
    baseline = json.loads(cfg.snqi_baseline_path.read_text())
    assert baseline["_metadata"]["metric_schema_version"] == "robot-sf-metrics.v2"
    assert baseline["_metadata"]["source_commit"]
    from hashlib import sha256

    source = get_repository_root() / baseline["_metadata"]["source_rows_path"]
    assert sha256(source.read_bytes()).hexdigest() == baseline["_metadata"]["source_rows_sha256"]
    campaign = tmp_path / "fixture"
    shutil.copytree(original, campaign)
    episodes = campaign / "runs" / ARM / "episodes.jsonl"
    before = episodes.read_bytes()
    verdict = _plan(cfg, campaign, scenarios)
    assert verdict.expected_total == 6
    assert verdict.verdict == "skip-complete"
    assert verdict.episodes_remaining == 0
    run_campaign(cfg, output_root=tmp_path, campaign_id="fixture", skip_publication_bundle=True)
    assert episodes.read_bytes() == before
    assert json.loads((campaign / "resume_plan.json").read_text())["arms_skip_complete"] == 1
    assert (
        json.loads((campaign / "reports" / "campaign_integrity.json").read_text())["status"]
        == "valid"
    )


@pytest.mark.parametrize("replacement", ["duplicate", "unexpected"])
def test_duplicate_or_unexpected_rows_cannot_replace_missing_identity(
    real_campaign, tmp_path, replacement
):
    """A full row count cannot hide a duplicate or a foreign job identity."""
    cfg, original, scenarios = real_campaign
    campaign = tmp_path / "fixture"
    shutil.copytree(original, campaign)
    episodes = campaign / "runs" / ARM / "episodes.jsonl"
    rows = episodes.read_bytes().splitlines(keepends=True)
    substitute = rows[0]
    if replacement == "unexpected":
        row = json.loads(rows[-1])
        row["seed"] = 1004
        substitute = (json.dumps(row) + "\n").encode()
    episodes.write_bytes(b"".join(rows[:-1] + [substitute]))
    with pytest.raises(ResumeMismatchError, match=rf"{replacement} resume job identity \("):
        _plan(cfg, campaign, scenarios)


def test_per_scenario_seed_lists_use_map_job_expansion():
    """Map jobs honor distinct seed lists and do not invent repeat jobs ignored by execution."""
    scenarios = [
        {"name": "a", "map_file": "a.svg", "seeds": [1001, 1002], "repeats": 4},
        {"name": "b", "map_file": "b.svg", "seeds": [1003]},
    ]
    assert _expected_jobs(scenarios) == 3


def test_precomputed_count_cannot_hide_missing_jobs(tmp_path):
    """An obsolete supplied denominator cannot authorize skipping real planned jobs."""
    with pytest.raises(ValueError, match="expected_jobs disagrees"):
        build_resume_plan(
            tmp_path,
            planners=[{"key": "goal"}],
            kinematics_matrix=["differential_drive"],
            scenarios=[{"name": "a", "map_file": "a.svg", "seeds": [1001, 1002, 1003]}],
            expected_jobs=1,
        )
