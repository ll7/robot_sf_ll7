"""Acceptance and refusal controls for the issue 10540 diagnostic."""

from pathlib import Path
from runpy import run_path

import pytest
import yaml

from robot_sf.benchmark.camera_ready._config import load_campaign_config
from robot_sf.benchmark.map_runner_policies.map_runner_policy_resolution import (
    resolve_episode_policy_runtime,
)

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
    validate = run_path(str(RUNNER))["validate_census"]

    def row(seed, status="ok"):
        return {
            "scenario_id": "classic_bottleneck_medium",
            "seed": seed,
            "algorithm_metadata": {"status": status, "algorithm": "goal"},
        }

    expected = {("classic_bottleneck_medium", seed): "goal" for seed in (1001, 1002)}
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
