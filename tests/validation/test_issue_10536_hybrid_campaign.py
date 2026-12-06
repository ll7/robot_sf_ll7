"""Acceptance and fail-closed controls for the launchable aid-ablation packet."""

from __future__ import annotations

import json
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def test_plan_inventory_and_refusal(tmp_path):
    """The CLI freezes the actual matched slots and rejects a duplicate cell."""
    from scripts.benchmark import run_issue_10536_hybrid_aids as campaign

    command = [sys.executable, "-m", "scripts.benchmark.run_issue_10536_hybrid_aids", "plan"]
    result = subprocess.run(command, cwd=ROOT, capture_output=True, check=True, text=True)
    inventory = json.loads(result.stdout)
    assert inventory["rows"] == 2160
    assert inventory["rows_per_arm"] == 540
    assert len(set(inventory["cells"])) == 18
    assert set(inventory["cells"]) >= {
        "classic_head_on_corridor_low",
        "classic_head_on_corridor_medium",
        "narrow_passage",
    }
    assert set(inventory["cells"]).isdisjoint(
        {
            "classic_station_platform_medium",
            "francis2023_crowd_navigation",
            "francis2023_robot_crowding",
        }
    )
    assert inventory["seeds"] == list(range(1001, 1031))
    inputs = tmp_path / "inputs"
    study, matrix = campaign.prepare(inputs, campaign.load_plan(), pilot=False)
    assert len(matrix) == 18
    assert {(row["name"], s) for row in matrix for s in row["seeds"]} == {
        (cell, seed) for cell in inventory["cells"] for seed in inventory["seeds"]
    }
    actual_prep = campaign.resolved_configs(inputs, matrix)
    assert len(actual_prep) == 18
    assert study["horizon"]["selected_budgets"]["narrow_passage"] == 320

    changed = deepcopy(campaign.load_plan())
    changed["added_cells"][1] = changed["added_cells"][0]
    with pytest.raises(ValueError, match="duplicate confinement cell"):
        campaign.prepare(tmp_path / "duplicate", changed, pilot=False)
    changed = deepcopy(campaign.load_plan())
    changed["development_seeds"][0] = 1000
    with pytest.raises(ValueError, match="development identities"):
        campaign.prepare(tmp_path / "wrong-seeds", changed, pilot=False)


def test_historical_eligibility_and_censoring():
    """Only observed, eligible exposure can enter the historical stall fraction."""
    from scripts.benchmark.run_issue_10536_hybrid_aids import recovery_exposure

    rows = [
        {"steps": 29, "effective_budget_steps": 100, "termination_reason": "collision"},
        {"steps": 30, "effective_budget_steps": 100, "termination_reason": "collision"},
        {"steps": 40, "effective_budget_steps": 100, "termination_reason": "collision"},
        {"steps": 80, "effective_budget_steps": 100, "termination_reason": "success"},
        {"steps": 100, "effective_budget_steps": 100, "termination_reason": "max_steps"},
    ]
    early = recovery_exposure(rows, {"steps": 30, "dt_s": 0.1}, [2.9, 3.0, 0.0, 3.1, 3.0])
    collision = next(row for row in early if row["termination_reason"] == "collision")
    assert collision["episodes"] == 3
    assert collision["eligible_episodes"] == 2
    assert collision["ended_before_window"] == 1
    assert collision["lost_budget_steps"] == 201
    assert collision["stalled_eligible_episodes"] == 1
    assert collision["eligible_stall_fraction"] == 0.5
    compact = recovery_exposure(rows, {"steps": 30, "dt_s": 0.1}, None)
    assert all(row["stalled_eligible_episodes"] is None for row in compact)
    with pytest.raises(ValueError, match="exceeds observed exposure"):
        recovery_exposure(rows, {"steps": 30, "dt_s": 0.1}, [3.0, 3.0, 0.0, 0.0, 0.0])


def test_durable_inventory_rejects_altered_and_extra_outputs(tmp_path):
    """Checksum readback refuses corrupt bytes and unexpected files."""
    from scripts.benchmark.run_issue_10536_hybrid_aids import seal, verify

    required = tmp_path / "result.json"
    required.write_text('{"scope":"smoke"}\n')
    seal(tmp_path)
    assert verify(tmp_path) == 1
    required.write_text('{"scope":"other"}\n')
    with pytest.raises(ValueError, match="checksum or file census"):
        verify(tmp_path)
    required.write_text('{"scope":"smoke"}\n')
    (tmp_path / "extra.json").write_text("{}\n")
    with pytest.raises(ValueError, match="checksum or file census"):
        verify(tmp_path)


@pytest.fixture
def collector_pilot(tmp_path):
    """Write four otherwise valid rows for the authored narrow-passage pilot."""
    from scripts.benchmark import run_issue_10536_hybrid_aids as campaign

    inputs = tmp_path / "inputs"
    study, matrix = campaign.prepare(inputs, campaign.load_plan(), pilot=True)
    cell = matrix[0]["name"]
    seed = study["seeds"][0]
    sha = "a" * 40
    run = tmp_path / "canonical"
    run.mkdir()
    (run / "campaign_manifest.json").write_text(
        json.dumps({"git": {"commit": sha}, "finished_at_utc": "complete"})
    )
    configs = campaign.resolved_configs(inputs, matrix)[cell]
    map_hash = json.loads((inputs / "map_hashes.json").read_text())[cell]
    rows = {}
    paths = {}
    for arm, config in configs.items():
        path = run / "runs" / f"{arm}__differential_drive" / "episodes.jsonl"
        path.parent.mkdir(parents=True)
        row = {
            "scenario_id": cell,
            "seed": seed,
            "git_hash": sha,
            "effective_budget_steps": 320,
            "steps": 30,
            "termination_reason": "success",
            "scenario_params": {
                **{key: value for key, value in matrix[0].items() if key != "seeds"},
                "simulation_config": matrix[0]["simulation_config"] | {"route_spawn_seed": seed},
                "robot_config": {"type": "differential_drive", "radius": 0.30},
            },
            "effective_physics": {
                "integration": {"dt_s": 0.1},
                "robot_kinematics": "DifferentialDriveRobot",
                "clearance_definition": {"robot_radius_m": 0.30},
                "pedestrian_contact_law": {"social_kernel": {"kernel_version": "wrapped_v2"}},
            },
            "development_pedestrian_model": {},
            "evaluation_pedestrian_model": {},
            "observation_mode": "fixture",
            "observation_noise": {},
            "tracking_precision": {},
            "selected_map_identity": {"status": "available", "sha256": map_hash},
            "outcome": {"route_complete": True, "collision_event": False, "timeout_event": False},
            "metrics": {"stalled_time": 0.0},
            "algorithm_metadata": {
                "algorithm": "hybrid_rule_local_planner",
                "status": "ok",
                "config": config,
                "planner_kinematics": {
                    "execution_mode": "adapter",
                    "adapter_name": "HybridRuleLocalPlannerAdapter",
                },
                "planner_runtime": {"fallback_count": 0},
            },
        }
        paths[arm] = path
        rows[arm] = row
        path.write_text(json.dumps(row) + "\n")
    return (run, inputs, study, matrix, sha), rows, paths


def test_collector_rejects_applied_drift_and_unexpected_stream(collector_pilot):
    """Applied state and all produced episode streams must match the launch plan."""
    from scripts.benchmark import run_issue_10536_hybrid_aids as campaign

    args, rows, paths = collector_pilot
    run = args[0]
    assert all(len(slots) == 1 for slots in campaign.collect(*args).values())
    path = paths["route_guide_off"]
    row = deepcopy(rows["route_guide_off"])
    row["algorithm_metadata"]["config"]["route_guide_enabled"] = True
    path.write_text(json.dumps(row) + "\n")
    with pytest.raises(ValueError, match="Applied baseline or intervention mismatch"):
        campaign.collect(*args)
    row = deepcopy(rows["route_guide_off"])
    row["algorithm_metadata"]["planner_runtime"]["fallback_count"] = 1
    path.write_text(json.dumps(row) + "\n")
    with pytest.raises(ValueError, match="fallback count"):
        campaign.collect(*args)
    path.write_text(json.dumps(rows["route_guide_off"]) + "\n")
    extra = run / "runs" / "unexpected__differential_drive" / "episodes.jsonl"
    extra.parent.mkdir()
    extra.write_bytes(path.read_bytes())
    with pytest.raises(ValueError, match="Unexpected episode stream census"):
        campaign.collect(*args)


@pytest.mark.parametrize("drift", ["both_radius_carriers", "runtime_radius", "pedestrian_density"])
def test_collector_rejects_drift_shared_by_all_arms(collector_pilot, drift):
    """Agreement across arms cannot substitute for agreement with the authored cell."""
    from scripts.benchmark import run_issue_10536_hybrid_aids as campaign

    args, rows, paths = collector_pilot
    assert all(len(slots) == 1 for slots in campaign.collect(*args).values())
    for arm, original in rows.items():
        row = deepcopy(original)
        if drift == "both_radius_carriers":
            row["scenario_params"]["robot_config"]["radius"] = 0.29
        if drift in {"both_radius_carriers", "runtime_radius"}:
            row["effective_physics"]["clearance_definition"]["robot_radius_m"] = 0.29
        if drift == "pedestrian_density":
            row["scenario_params"]["simulation_config"]["ped_density"] = 0.05
        paths[arm].write_text(json.dumps(row) + "\n")

    with pytest.raises(ValueError, match="Applied (scenario|physics).*mismatch"):
        campaign.collect(*args)
