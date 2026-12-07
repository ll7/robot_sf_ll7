"""Validate opt-in configuration isolation and the ablation's estimators."""

from __future__ import annotations

import gzip
import hashlib
import importlib.util
import json
from collections import defaultdict
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
import yaml

from robot_sf.benchmark.map_runner_policies.map_runner_policy_resolution import (
    _resolve_policy_search_candidate_runtime,
)
from robot_sf.planner.hybrid_rule_local_planner import (
    HybridRuleLocalPlannerAdapter,
    build_hybrid_rule_local_planner_config,
)

MODULE_PATH = Path(__file__).with_name("issue_10536_hybrid_aids.py")
SPEC = importlib.util.spec_from_file_location("issue_10536_hybrid_aids", MODULE_PATH)
assert SPEC and SPEC.loader
study = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(study)


def _resolve(path, scenario):
    return _resolve_policy_search_candidate_runtime(
        default_algo="hybrid_rule_local_planner",
        algo_config_path=str(path),
        scenario=scenario,
        config_root=study.ROOT,
    )[1]


def _observation():
    return {
        "robot": {
            "position": np.array([0.0, 0.0]),
            "heading": np.array([0.0]),
            "speed": np.array([0.0]),
            "radius": np.array([0.25]),
        },
        "goal": {"current": np.array([4.0, 0.0]), "next": np.array([4.0, 0.0])},
        "pedestrians": {
            "positions": np.empty((0, 2)),
            "velocities": np.empty((0, 2)),
            "count": np.array([0]),
            "radius": 0.25,
        },
        "sim": {"timestep": 0.1},
    }


def test_prepared_arms_change_only_the_declared_factor(tmp_path):
    """Every cell resolves to the same config except its named intervention."""
    inputs = tmp_path / "inputs"
    study.prepare(inputs, workers=4)
    campaign = yaml.safe_load((inputs / "campaign.yaml").read_text())
    scenarios = yaml.safe_load((inputs / "scenarios.yaml").read_text())["scenarios"]
    paths = {arm["key"]: Path(arm["algo_config"]) for arm in campaign["planners"]}
    expected_arms = {
        "full": {},
        "route_guide_off": {"route_guide_enabled": False},
        "anti_standstill_off": {"freezing_weight": 0.0},
        "anti_oscillation_off": {"oscillation_weight": 0.0},
    }
    assert paths.keys() == expected_arms.keys()
    for scenario in scenarios:
        full = _resolve(study.CANDIDATE, scenario)
        assert (
            json.dumps(full, sort_keys=True).encode()
            == json.dumps(_resolve(paths["full"], scenario), sort_keys=True).encode()
        )
        for name, changes in expected_arms.items():
            effective = _resolve(paths[name], scenario)
            delta = {
                key: effective.get(key)
                for key in full.keys() | effective.keys()
                if full.get(key) != effective.get(key)
            }
            assert delta == changes
        assert Path(scenario["map_file"]).is_file()


def test_unchanged_default_commands_are_byte_identical(tmp_path):
    """The prepared full arm reproduces the existing planner's command bytes."""
    study.prepare(tmp_path / "inputs", workers=1)
    campaign = yaml.safe_load((tmp_path / "inputs/campaign.yaml").read_text())
    scenario = yaml.safe_load((tmp_path / "inputs/scenarios.yaml").read_text())["scenarios"][0]
    full_path = Path(campaign["planners"][0]["algo_config"])
    configs = [_resolve(path, scenario) for path in (study.CANDIDATE, full_path)]
    planners = [
        HybridRuleLocalPlannerAdapter(build_hybrid_rule_local_planner_config(cfg))
        for cfg in configs
    ]
    commands = []
    for planner in planners:
        sequence = [planner.plan(_observation()) for _ in range(3)]
        commands.append(np.asarray(sequence, dtype="<f8").tobytes())
    # This literal was captured from the unchanged main-branch planner for
    # this fixed observation, before preparing the opt-in campaign.
    expected = bytes.fromhex(
        "00000000000000400000000000000000"
        "00000000000000400000000000000000"
        "00000000000000400000000000000000"
    )
    assert commands == [expected, expected]


def test_score_weights_switch_only_their_own_penalty():
    """Known nonzero penalties affect the actual scorer independently."""
    scenarios = yaml.safe_load((study.PACKET / "inputs/full_scenarios.yaml").read_text())[
        "scenarios"
    ]
    full = _resolve(study.CANDIDATE, scenarios[0])
    terms = defaultdict(float, freezing_penalty=1.0, oscillation_penalty=0.5)
    scores = {}
    for name in ("full", "anti_standstill_off", "anti_oscillation_off"):
        cfg = full | study.ARMS[name]
        planner = HybridRuleLocalPlannerAdapter(build_hybrid_rule_local_planner_config(cfg))
        scores[name] = planner._compute_weighted_score(terms)
    assert scores["full"] == pytest.approx(-1.05)
    assert scores["anti_standstill_off"] == pytest.approx(-0.25)
    assert scores["anti_oscillation_off"] == pytest.approx(-0.8)


def test_wilson_interval_and_rejections():
    assert study.wilson(5, 10) == pytest.approx((0.2365930905, 0.7634069095))
    assert study.wilson(0, 10) == pytest.approx((0.0, 0.2775327999))
    with pytest.raises(ValueError, match="Invalid Wilson"):
        study.wilson(11, 10)


def test_paired_transitions_require_the_same_identities():
    full = {"a": True, "b": False, "c": True, "d": False}
    variant = {"a": False, "b": True, "c": True, "d": False}
    assert study.paired(full, variant) == (1, 1)
    with pytest.raises(ValueError, match="Pairing mismatch"):
        study.paired(full, {"a": False})


def test_historical_exposure_does_not_claim_a_stall_count():
    contract, _, _ = study.load_study()
    groups = study._scopes(contract)
    assert len(groups["confinement"]) == 15
    assert len(groups["crowding_control"]) == 3
    assert groups["confinement"].isdisjoint(groups["crowding_control"])
    assert groups["confinement"] | groups["crowding_control"] == groups["all"]
    rows = study.historical_exposure(contract)
    assert len(rows) == 4
    assert all(r["episodes"] == 540 for r in rows)
    assert all(0 < r["observed_steps"] <= r["budget_steps"] for r in rows)
    assert all(r["stall_measurement"] == "unavailable_in_compact_packet" for r in rows)


def test_historical_stalls_require_exact_producer_bytes(tmp_path, monkeypatch):
    contract, _, _ = study.load_study()
    packet = tmp_path / "packet"
    (packet / "evidence").mkdir(parents=True)
    (packet / "provenance").mkdir()
    raw_root = tmp_path / "raw"
    projected, files = [], []
    for arm in ("G0E0", "G0E1", "G1E0", "G1E1"):
        relative = f"runs/{arm.lower()}__differential_drive/episodes.jsonl"
        raw_path = raw_root / relative
        raw_path.parent.mkdir(parents=True)
        row = {
            "scenario_id": "case",
            "seed": contract["seeds"][0],
            "steps": 4,
            "effective_budget_steps": 5,
            "termination_reason": "collision",
            "outcome": {"collision_event": True},
            "metrics": {"stalled_time": 3.5},
        }
        line = (json.dumps(row) + "\n").encode()
        raw_path.write_bytes(line)
        projected.append(
            row
            | {
                "planner_key": arm,
                "mode": "adapter",
                "status": "ok",
                "fallback_count": 0,
                "fallback_or_degraded_marker": None,
                "source_path": relative,
                "source_line": 1,
                "source_line_sha256": hashlib.sha256(line).hexdigest(),
            }
        )
        files.append({"path": relative, "sha256": hashlib.sha256(line).hexdigest(), "rows": 1})
    with gzip.open(packet / "evidence/episodes.jsonl.gz", "wt") as stream:
        for row in projected:
            stream.write(json.dumps(row) + "\n")
    (packet / "provenance/producer_files.json").write_text(json.dumps({"files": files}))
    monkeypatch.setattr(study, "PACKET", packet)
    result = study.historical_stalls(raw_root)
    assert result == study.historical_stalls(raw_root, packet)
    assert all(r["stalled_at_least_3s_cumulative"] == 1 for r in result)
    assert all(r["early_collision_stalled_any"] == 1 for r in result)
    (raw_root / files[0]["path"]).write_text("{}\n")
    with pytest.raises(ValueError, match="digest mismatch"):
        study.historical_stalls(raw_root)


def test_worker_limit_fails_closed(tmp_path):
    with pytest.raises(ValueError, match="workers"):
        study.prepare(tmp_path / "inputs", workers=9)


def test_non_development_split_is_rejected(tmp_path, monkeypatch):
    contract, campaign, matrix = study.load_study()
    changed = list(contract["seeds"])
    changed[0] = min(changed) - 1
    contract["seeds"] = changed
    campaign["seed_policy"]["seeds"] = changed
    for scenario in matrix["scenarios"]:
        scenario["seeds"] = changed
    packet = tmp_path / "packet"
    (packet / "inputs").mkdir(parents=True)
    for name, payload in (
        ("study.yaml", contract),
        ("full.yaml", campaign),
        ("full_scenarios.yaml", matrix),
    ):
        (packet / "inputs" / name).write_text(yaml.safe_dump(payload))
    monkeypatch.setattr(study, "PACKET", packet)
    with pytest.raises(ValueError, match="outside the development range"):
        study.load_study()


def test_identity_rejects_a_changed_trace():
    contract, _, _ = study.load_study()
    record = {
        "scenario_id": "case",
        "seed": contract["seeds"][0],
        "git_hash": "source",
        "effective_budget_steps": 2,
        "steps": 1,
        "outcome": {"route_complete": True},
        "termination_reason": "success",
        "selected_map_identity": {"sha256": "map-digest"},
        "algorithm_metadata": {
            "config": {},
            "simulation_step_trace": {"steps": [{"action": [1.0, 0.0]}]},
            "planner_decision_trace": {"steps": [{"action": [1.0, 0.0]}]},
        },
    }
    other = deepcopy(record)
    assert study.compare_identity(record, other)["status"] == "byte-identical"
    other["algorithm_metadata"]["simulation_step_trace"]["steps"][0]["action"][0] = 0.0
    with pytest.raises(ValueError, match="Different simulation_step_trace bytes"):
        study.compare_identity(record, other)


def _synthetic_campaign(tmp_path, monkeypatch):
    original, _, _ = study.load_study()
    cell = next(iter(original["groups"].values()))[0]
    selected = original["seeds"][:2]
    contract = {
        "groups": {"sample": [cell]},
        "seeds": selected,
        "dt": 0.1,
        "horizon": {"selected_budgets": {cell: 5}},
    }
    map_path = tmp_path / "map.svg"
    map_path.write_text("map fixture")
    map_hash = hashlib.sha256(map_path.read_bytes()).hexdigest()
    matrix = {
        "scenarios": [
            {
                "name": cell,
                "map_file": str(map_path),
                "simulation_config": {"social_force_kernel_version": "fixture"},
            }
        ]
    }
    monkeypatch.setattr(study, "load_study", lambda: (contract, None, matrix))
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    (inputs / "map_hashes.json").write_text(json.dumps({cell: map_hash}))
    run = tmp_path / "run"
    run.mkdir()
    source_sha = "a" * 40
    (run / "campaign_manifest.json").write_text(
        json.dumps({"git": {"commit": source_sha}, "finished_at_utc": "complete"})
    )
    config = _resolve(study.CANDIDATE, matrix["scenarios"][0])
    paths = {}
    for arm, changes in study.ARMS.items():
        path = run / "runs" / f"{arm}__differential_drive" / "episodes.jsonl"
        path.parent.mkdir(parents=True)
        records = []
        for value in selected:
            records.append(
                {
                    "scenario_id": cell,
                    "seed": value,
                    "git_hash": source_sha,
                    "effective_budget_steps": 5,
                    "steps": 4,
                    "termination_reason": "success",
                    "scenario_params": {
                        "id": cell,
                        "algo_config_hash": arm,
                        "simulation_config": {"social_force_kernel_version": "fixture"},
                    },
                    "effective_physics": {"model": "fixture", "integration": {"dt_s": 0.1}},
                    "development_pedestrian_model": "fixture",
                    "evaluation_pedestrian_model": "fixture",
                    "observation_mode": "fixture",
                    "observation_noise": {},
                    "tracking_precision": {},
                    "outcome": {
                        "route_complete": True,
                        "collision_event": False,
                        "timeout_event": False,
                    },
                    "selected_map_identity": {"status": "available", "sha256": map_hash},
                    "metrics": {"stalled_time": 0.0},
                    "algorithm_metadata": {
                        "status": "ok",
                        "algorithm": "hybrid_rule_local_planner",
                        "planner_kinematics": {
                            "execution_mode": "adapter",
                            "adapter_name": "HybridRuleLocalPlannerAdapter",
                        },
                        "planner_runtime": {"fallback_count": 0},
                        "config": config | changes,
                    },
                }
            )
        path.write_text("".join(json.dumps(row) + "\n" for row in records))
        paths[arm] = path
    return contract, cell, source_sha, inputs, run, paths


def test_collection_rejects_configuration_drift_shared_by_all_arms(tmp_path, monkeypatch):
    """Paired arms cannot all drift away from the frozen candidate."""
    _, _, _, inputs, run, paths = _synthetic_campaign(tmp_path, monkeypatch)
    study.collect(run, inputs)

    for path in paths.values():
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        for row in rows:
            config = row["algorithm_metadata"]["config"]
            assert config["max_linear_speed"] == 2.0
            config["max_linear_speed"] = 0.1
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))

    with pytest.raises(ValueError, match="Frozen candidate configuration mismatch"):
        study.collect(run, inputs)


def test_collection_rejects_duplicate_and_nonfactor_config_changes(tmp_path, monkeypatch):
    contract, cell, source_sha, inputs, run, paths = _synthetic_campaign(tmp_path, monkeypatch)
    result, _ = study.collect(run, inputs)
    assert all(len(rows) == 2 for rows in result.values())
    manifest_path = run / "campaign_manifest.json"
    manifest_path.write_text(
        json.dumps({"git": {"commit": "b" * 40}, "finished_at_utc": "complete"})
    )
    with pytest.raises(ValueError, match="mismatched execution source"):
        study.collect(run, inputs)
    manifest_path.write_text(json.dumps({"git": {"commit": source_sha}}))
    with pytest.raises(ValueError, match="has not finished"):
        study.collect(run, inputs)
    manifest_path.write_text(
        json.dumps({"git": {"commit": source_sha}, "finished_at_utc": "complete"})
    )
    one_pair = next(iter(result["route_guide_off"]))
    result["route_guide_off"][one_pair]["outcome"] = {
        "route_complete": False,
        "collision_event": False,
        "timeout_event": True,
    }
    rates, transitions = study.summarize(result, contract)
    assert {row["group"] for row in rates} == {"all", "sample", f"cell:{cell}"}
    success = next(
        row
        for row in transitions
        if row["group"] == "all"
        and row["arm"] == "route_guide_off"
        and row["endpoint"] == "success"
    )
    assert (success["lost"], success["gained"]) == (1, 0)
    rendered = study.render_summary(rates, transitions)
    row_text = next(line for line in rendered.splitlines() if "| all | route_guide_off |" in line)
    assert "| 1/0 |" in row_text
    assert "| 2 (0) |" in row_text
    with pytest.raises(ValueError, match="Missing or unexpected paired"):
        study.render_summary(rates, [row for row in transitions if row is not success])
    observed = next(
        row
        for row in study.exposure(result, contract)
        if row["group"] == "all" and row["arm"] == "route_guide_off"
    )
    assert (observed["ended_early"], observed["observed_steps"], observed["budget_steps"]) == (
        2,
        8,
        10,
    )
    path = paths["route_guide_off"]
    original_lines = path.read_text().splitlines()
    path.write_text("\n".join([*original_lines, original_lines[0]]) + "\n")
    with pytest.raises(ValueError, match="duplicate slot"):
        study.collect(run, inputs)
    row = json.loads(original_lines[0])
    row["algorithm_metadata"]["config"]["freezing_weight"] = 0.0
    path.write_text(json.dumps(row) + "\n" + original_lines[1] + "\n")
    with pytest.raises(ValueError, match="Nonfactor configuration"):
        study.collect(run, inputs)
    row = json.loads(original_lines[0])
    row["algorithm_metadata"]["planner_runtime"]["fallback_count"] = 1
    path.write_text(json.dumps(row) + "\n" + original_lines[1] + "\n")
    with pytest.raises(ValueError, match="Fallback count"):
        study.collect(run, inputs)
    row = json.loads(original_lines[0])
    row["selected_map_identity"]["sha256"] = "wrong-map"
    path.write_text(json.dumps(row) + "\n" + original_lines[1] + "\n")
    with pytest.raises(ValueError, match="Map identity mismatch"):
        study.collect(run, inputs)
    row = json.loads(original_lines[0])
    row["evaluation_pedestrian_model"] = "different"
    path.write_text(json.dumps(row) + "\n" + original_lines[1] + "\n")
    with pytest.raises(ValueError, match="Paired field differs"):
        study.collect(run, inputs)
    row = json.loads(original_lines[0])
    row["effective_physics"]["integration"]["dt_s"] = 0.2
    path.write_text(json.dumps(row) + "\n" + original_lines[1] + "\n")
    with pytest.raises(ValueError, match="Timestep mismatch"):
        study.collect(run, inputs)
