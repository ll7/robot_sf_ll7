"""SNQI-v2 contract properties, strict assets and campaign/offline parity."""

# evidence-writer-exempt: writes target temporary test fixtures, including deliberately
# malformed JSON and exact-byte anchor copies; committed evidence is read-only here.

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import pytest
import yaml
from hypothesis import given
from hypothesis import strategies as st

from robot_sf.benchmark.robot_force_contract import declared_force_source_contract
from robot_sf.benchmark.snqi.compute import (
    compute_snqi,
    compute_snqi_v0,
    compute_snqi_v1,
    compute_snqi_v2,
    normalize_snqi_v2_terms,
)
from robot_sf.benchmark.snqi.v2_reports import (
    build_family_report,
    compact_report_episode,
    enrich_campaign_v2,
    family_vectors,
    score_episode,
)
from robot_sf.benchmark.snqi.v2_spec import (
    PP_EQUIV_FORCE,
    QUALITY_TERMS,
    SIMULATED_FORCE,
    SOURCES,
    TERMS,
    WEIGHTS,
    SnqiV2Spec,
    load_snqi_v2_spec,
    validate_sources,
)

ROOT = Path(__file__).resolve().parents[3]
ASSETS = ROOT / "configs/benchmarks/snqi_v2"
# From the 0.0.7 publication bundle's resolved manifest (source 07f7e8d43084).
# Keep these pins independent of the current checkout so calibration fails on input drift.
# Exact historical template bytes; the live release template can select newer planners.
FROZEN_007_CAMPAIGN = ROOT / "tests/fixtures/snqi_v2/frozen_007_campaign.yaml"
FROZEN_007_CAMPAIGN_SHA256 = "095331329b06673dc165109c8523579549f769c98542b207a712f6e2bf9ed6ad"
FROZEN_007_SCENARIO_SHA256 = "03fc83302f707dd1b27c0fa81c4e45e36e8354a4413171d09365926f62bb5c2c"
FROZEN_007_SEED_SETS_SHA256 = "3aaab9171517b8d33bafc679d4a2c740864db0f96650e24d75c4c7e927d239e6"
FROZEN_007_PLANNER_CONFIG_SHA256 = {
    "prediction_planner": "a5f3775110b7c1351e183016afe8a17348a66d35088eeb6ff55a182dc924a481",
    "social_force": "bcd785fff7753dd31bcb899b1bab0cfec8d0c706b053ff28cd2988ca58761afb",
    "ppo": "51ccfbf4400a306b355e2c3f0f46eda3489d5ce3bc85beaa023a6a1da9c9fb41",
    "scenario_adaptive_hybrid_orca_v2_bottleneck_yield": (
        "895cd46ff26c0b03fd51d5e5fb6e77f16ad2c6f6cd1fcead7089c8dda8c7966d"
    ),
    "scenario_adaptive_hybrid_orca_v2_collision_guard": (
        "90bc08cffe40e7f5b38c371db7c2a22790970c6817792dc7865686686c0a7dc3"
    ),
    "hybrid_rule_v3_fast_progress_static_escape": (
        "905ec25e24b3d5cedee1508ac6ad20a09f913d368c99d4329c839bc359640935"
    ),
    "hybrid_rule_v3_fast_progress_static_escape_continuous": (
        "8ed0a4048cba78f70abf37effaf8b93fe7cbb9de25897d4f65008adcb6e91ecd"
    ),
    "guarded_ppo": "69f273f311590009a344f3a88592cb19f54524d252f469ab5fc66f7cf2c9e772",
    "predictive_mppi": "5213a9e44c74cb79f78466d414645f6ca233d761e8fa5b77e5cfc3161ed94adb",
    "risk_dwa": "1351439539ed02334891f6a1ef6ac652745791b1b830a5f8616850fbd5ccb37c",
}


def test_scheduled_calibration_keeps_literal_publication_placeholders():
    """Acquired anchors bind these bytes; identity resolution must write elsewhere."""
    lines = (ASSETS / "calibration.dev1001_1002_scheduled_acquisition.yaml").read_bytes()
    assert lines.splitlines(keepends=True)[66:68] == [
        b"release_tag: '{{release_tag}}'\n",
        b"doi: '{{version_doi}}'\n",
    ], "Calibration lines 67-68 must stay literal; resolving them invalidates acquired anchors"


def test_development_calibration_matches_candidate_and_preserves_frozen_007():
    """Calibrate the candidate inputs while keeping 0.0.7 comparison bytes pinned."""
    frozen_bytes = FROZEN_007_CAMPAIGN.read_bytes()
    assert hashlib.sha256(frozen_bytes).hexdigest() == FROZEN_007_CAMPAIGN_SHA256
    frozen = yaml.safe_load(frozen_bytes)
    calibration = yaml.safe_load(
        (ASSETS / "calibration.dev1001_1002_scheduled_acquisition.yaml").read_bytes()
    )
    template = yaml.safe_load(
        (
            ROOT
            / "configs/benchmarks/paper_experiment_matrix_v2_h600_s30_benchmark_data_v0_0_8_candidate_authored.yaml"
        ).read_bytes()
    )

    assert len(calibration["planners"]) == 14
    assert calibration["seed_policy"] == {
        "mode": "fixed-list",
        "seeds": [1001, 1002],
        "seed_sets_path": "configs/benchmarks/seed_sets_v1.yaml",
    }
    assert calibration["name"] == "snqi_v2_calibration_dev1001_1002"
    assert calibration["paper_facing"] is False
    assert calibration["workers"] == 16
    assert calibration["export_publication_bundle"] is False
    assert calibration["arm_isolation"] == "subprocess"
    assert calibration["planners"] == template["planners"]
    assert template["protocol_version"] == "0.0.8"
    assert calibration["protocol_version"] == "0.0.8"

    # D-057 keeps release and calibration rows untraced; rehearsal 2 carries diagnostics.
    assert template.get("record_simulation_step_trace", False) is False
    assert calibration.get("record_simulation_step_trace", False) is False
    allowed_deviations = {
        "protocol_version",  # calibration has no fixed horizon; its schedule binds the budget
        "name",
        "paper_facing",
        "seed_policy",
        "workers",
        "export_publication_bundle",
        "arm_isolation",
    }
    assert "snqi_v2_spec" not in calibration, "calibration must not declare a spec"
    assert {key: value for key, value in calibration.items() if key not in allowed_deviations} == {
        key: value
        for key, value in template.items()
        if key not in allowed_deviations and key != "snqi_v2_spec"
    }
    assert hashlib.sha256((ROOT / frozen["scenario_matrix"]).read_bytes()).hexdigest() == (
        FROZEN_007_SCENARIO_SHA256
    )
    assert hashlib.sha256(
        (ROOT / frozen["seed_policy"]["seed_sets_path"]).read_bytes()
    ).hexdigest() == (FROZEN_007_SEED_SETS_SHA256)
    assert {
        arm["key"]: hashlib.sha256((ROOT / arm["algo_config"]).read_bytes()).hexdigest()
        for arm in frozen["planners"]
        if "algo_config" in arm
    } == FROZEN_007_PLANNER_CONFIG_SHA256


def fixture_spec() -> SnqiV2Spec:
    """Return synthetic anchors for algorithm tests, never benchmark evidence."""
    return SnqiV2Spec(
        WEIGHTS,
        {"T": 3, "N": 0.25, "F": 10, "J": 2, "K": 4},
        SIMULATED_FORCE,
        "synthetic-test-only",
        (101, 102),
        0.8,
        {},
        {},
        metric_schema_version="robot-sf-metrics.v2",
    )


def metrics(**overrides):
    """Return complete synthetic metrics with an independently retained legacy score."""
    force_metadata = overrides.pop("robot_force_metadata", {})
    document = {
        "metric_schema_version": "robot-sf-metrics.v2",
        "metric_definitions_sha256": DEFINITIONS_SHA256,
        "success": 1,
        "total_collision_count": 0,
        "time_to_goal_ideal_ratio": 1,
        "near_misses": 0,
        "executed_steps": 100,
        SIMULATED_FORCE: 0,
        "jerk_mean": 0,
        "curvature_mean": 0,
        "snqi": -0.12345678901234567,
        "robot_force_invalid_present_samples": 0,
        "robot_force_pp_equiv_invalid_present_samples": 0,
        "robot_force_metadata": _force_metadata(**force_metadata),
        **overrides,
    }
    return document


def _force_metadata(**overrides):
    """Return a synthetic recorded-force declaration accepted by SNQI-v2."""
    from robot_sf.benchmark.metrics import robot_force_reference

    social_force_config = {
        "lambda_importance": 1.0,
        "gamma": 1.0,
        "n_prime": 1.0,
        "n": 1.0,
        "factor": 1.0,
        "activation_threshold": 10.0,
    }
    return {
        "source": "recorded_robot_pedestrian_social_force",
        "sample_timing": "pre_integration",
        "reference_rule": "social_force_head_on_contact_relative_speed_1m_s_v1",
        "reference_m_s2": robot_force_reference(social_force_config, 0.35),
        "quantity": "model acceleration, not measured human discomfort",
        "prf_active": True,
        "prf_robot_radius_m": 0.5,
        "prf_ped_radius_m": 0.35,
        "prf_multiplier": 4.0,
        "prf_activation_m": 1.0,
        "social_force_config": social_force_config,
        **overrides,
    }


def _add_synthetic_freeze_custody(document):
    """Make a loader fixture with an internally consistent fake freeze receipt."""
    from robot_sf.benchmark.snqi.evaluation_seeds import SEALED_EVALUATION_SEEDS_SHA256

    document.setdefault("metric_schema_version", "robot-sf-metrics.v1")
    document["evaluation_seeds_sha256"] = SEALED_EVALUATION_SEEDS_SHA256
    calibration = document["calibration"]
    calibration.setdefault("scenario_horizons", dict.fromkeys(calibration["scenarios"], 600))
    arms = calibration["arms"]
    scenarios = calibration["scenarios"]
    seeds = calibration["seeds"]
    episode_files = {f"runs/{arm}__differential_drive/episodes.jsonl": "a" * 64 for arm in arms}
    sidecars = {
        f"runs/{arm}__differential_drive/episodes.jsonl.provenance.json": "b" * 64 for arm in arms
    }
    grid = sorted((arm, scenario, seed) for arm in arms for scenario in scenarios for seed in seeds)
    grid_hash = hashlib.sha256(json.dumps(grid, separators=(",", ":")).encode()).hexdigest()
    calibration.update(
        grid_sha256=grid_hash,
        split_id=f"snqi-v2-dev101-102-{grid_hash[:12]}",
        episode_files_sha256=episode_files,
        producer_sidecars_sha256=sidecars,
        episodes_sha256=hashlib.sha256(
            json.dumps(episode_files, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest(),
        episodes_hash_rule="sha256(sorted compact JSON relative-path-to-file-sha256 map)",
        campaign_config_hash="c" * 64,
        campaign_config_identity="c" * 16,
        campaign_manifest_sha256="d" * 64,
    )
    document["status"] = "frozen"
    return document


def anchor_document():
    """Return clearly synthetic, full-schema calibration metadata for loader tests."""
    spec = fixture_spec()
    document = {
        "version": "SNQI-v2.0",
        "status": "frozen",
        "metric_schema_version": "robot-sf-metrics.v2",
        "metric_definitions_sha256": DEFINITIONS_SHA256,
        "anchors": {
            key: {
                "lower": 0,
                "upper": value,
                "type": "normative" if key in ("T", "N") else "calibration_p95",
            }
            for key, value in spec.upper_anchors.items()
        },
        "force_decision": {
            "source": SIMULATED_FORCE,
            "selected_source_contract": declared_force_source_contract(SIMULATED_FORCE),
            "spearman_rho_F_N": 0.8,
            "spearman_rho_F_exposure_fraction": 0.8,
            "threshold_absolute_rho": 0.90,
            "N": "clip(near_misses/steps/0.25)",
            "selected_source_coverage": 1344,
        },
        "calibration": {
            "episode_count": 1344,
            "quantile_method": "linear",
            "arms": [f"synthetic-{i}" for i in range(14)],
            "scenarios": [f"synthetic-{i}" for i in range(48)],
            "benchmark_execution": "nonfallback",
            "command_mode_counts": {f"synthetic-{i}": {"native": 96} for i in range(14)},
            "source_commit": "a" * 40,
            "episodes_sha256": "b" * 64,
            "run_id": "synthetic-test-only",
            "split_id": "synthetic-test-only",
            "seeds": [101, 102],
        },
    }
    return _add_synthetic_freeze_custody(document)


@pytest.fixture
def spec_files(tmp_path, monkeypatch):
    """Write versioned test assets with synthetic anchors."""
    paths = [tmp_path / name for name in ("weights.json", "anchors.json", "family.yaml")]
    paths[0].write_bytes((ASSETS / "weights.v2.0.json").read_bytes())
    document = anchor_document()
    paths[1].write_text(json.dumps(document))
    # The synthetic evaluation schedule is independent of the mutated anchor file.
    from robot_sf.benchmark.snqi import v2_calibration

    horizons = dict(document["calibration"]["scenario_horizons"])
    monkeypatch.setattr(v2_calibration, "_candidate_calibration_horizons", lambda: horizons)
    paths[2].write_bytes((ASSETS / "family.v2.0.yaml").read_bytes())
    return paths


@pytest.mark.parametrize("prefix", ["version: forged\n", "seed: 0\n", "<<: {version: forged}\n"])
def test_family_loader_rejects_duplicate_yaml_keys(spec_files, prefix):
    family = spec_files[2]
    family.write_text(prefix + family.read_text())
    with pytest.raises(ValueError, match="duplicate YAML key"):
        load_snqi_v2_spec(
            *spec_files, evaluation_scenario_horizons={f"synthetic-{i}": 600 for i in range(48)}
        )


@pytest.mark.parametrize("value", [False, True])
@pytest.mark.parametrize("term", TERMS)
def test_weight_loader_rejects_boolean_numbers(spec_files, term, value):
    """JSON booleans cannot exploit Python equality with declared numeric weights."""
    document = json.loads(spec_files[0].read_text())
    document["weights"][f"w_{term}"]["value"] = value
    spec_files[0].write_text(json.dumps(document))
    with pytest.raises(ValueError):
        load_snqi_v2_spec(
            *spec_files, evaluation_scenario_horizons={f"synthetic-{i}": 600 for i in range(48)}
        )


@pytest.mark.parametrize("value", [False, True])
@pytest.mark.parametrize("term", QUALITY_TERMS)
@pytest.mark.parametrize("bound", ["lower", "upper"])
def test_anchor_loader_rejects_boolean_numbers(spec_files, term, bound, value):
    """Neither physical zero nor calibrated anchors may be encoded as booleans."""
    document = anchor_document()
    document["anchors"][term][bound] = value
    spec_files[1].write_text(json.dumps(document))
    with pytest.raises(ValueError):
        load_snqi_v2_spec(
            *spec_files, evaluation_scenario_horizons={f"synthetic-{i}": 600 for i in range(48)}
        )


@pytest.mark.parametrize("value", [False, True])
def test_anchor_loader_rejects_boolean_correlation(spec_files, value):
    """A boolean cannot select the force variant through a numeric rho comparison."""
    from robot_sf.benchmark.snqi.v2_spec import PP_EQUIV_FORCE

    document = anchor_document()
    document["force_decision"].update(
        spearman_rho_F_N=value, source=PP_EQUIV_FORCE if value else SIMULATED_FORCE
    )
    if value:
        document["force_decision"]["selected_source_contract"] = declared_force_source_contract(
            PP_EQUIV_FORCE
        )
    spec_files[1].write_text(json.dumps(document))
    with pytest.raises(ValueError, match="rho"):
        load_snqi_v2_spec(
            *spec_files, evaluation_scenario_horizons={f"synthetic-{i}": 600 for i in range(48)}
        )


@pytest.mark.parametrize("value", [False, True])
@pytest.mark.parametrize(
    "field",
    [
        "total_collision_count",
        "time_to_goal_ideal_ratio",
        "near_misses",
        "executed_steps",
        SIMULATED_FORCE,
        "jerk_mean",
        "curvature_mean",
    ],
)
def test_scoring_rejects_boolean_numbers(field, value):
    """Every active numeric scoring input rejects JSON booleans before normalization."""
    with pytest.raises(ValueError, match="finite and nonnegative"):
        compute_snqi_v2(metrics(**{field: value}), fixture_spec())


@pytest.mark.parametrize("success", [False, True])
def test_scoring_preserves_declared_boolean_success(success):
    """The canonical producer's binary outcome has explicit 0/1 score semantics."""
    boolean_metrics = metrics(success=success)
    assert compute_snqi_v2(boolean_metrics, fixture_spec()) == compute_snqi_v2(
        metrics(success=int(success)), fixture_spec()
    )
    assert boolean_metrics["success"] is success


def test_spec_load_and_immutable(spec_files):
    spec = load_snqi_v2_spec(
        *spec_files, evaluation_scenario_horizons={f"synthetic-{i}": 600 for i in range(48)}
    )
    assert spec.weights == WEIGHTS
    assert all(len(value) == 64 for value in spec.hashes.values())
    with pytest.raises(TypeError):
        spec.weights["K"] = 0
    with pytest.raises(ValueError, match="overlap"):
        spec.validate_evaluation_seeds([101, 120])


@pytest.mark.parametrize("mutation", ["missing", "extra", "nan", "strata", "negative"])
def test_weight_loader_fail_closed(spec_files, mutation):
    doc = json.loads(spec_files[0].read_text())
    if mutation == "missing":
        del doc["weights"]["w_K"]
    elif mutation == "extra":
        doc["weights"]["w_extra"] = {"value": 0, "rationale": "undeclared"}
    else:
        doc["weights"]["w_C"]["value"] = {"nan": float("nan"), "strata": 1, "negative": -1}[
            mutation
        ]
    spec_files[0].write_text(json.dumps(doc))
    with pytest.raises(ValueError):
        load_snqi_v2_spec(
            *spec_files, evaluation_scenario_horizons={f"synthetic-{i}": 600 for i in range(48)}
        )


@pytest.mark.parametrize("term", TERMS)
def test_versioned_loader_rejects_alternate_stratum_safe_weights(spec_files, term):
    """The fixed version cannot silently admit another safety-stratified score."""
    doc = json.loads(spec_files[0].read_text())
    doc["weights"][f"w_{term}"]["value"] *= 1.01
    mutated = {key: doc["weights"][f"w_{key}"]["value"] for key in TERMS}
    quality = sum(mutated[key] for key in QUALITY_TERMS)
    assert mutated["S"] > quality
    assert mutated["C"] > mutated["S"] + quality
    spec_files[0].write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="exact declared weight"):
        load_snqi_v2_spec(
            *spec_files, evaluation_scenario_horizons={f"synthetic-{i}": 600 for i in range(48)}
        )


@pytest.mark.parametrize("mutation", ["pending", "zero", "nan", "lower", "decision", "seeds"])
def test_anchor_loader_fail_closed(spec_files, mutation):
    doc = anchor_document()
    if mutation == "pending":
        doc["status"] = "pending_calibration"
    elif mutation == "decision":
        doc["force_decision"]["spearman_rho_F_N"] = 0.90
    elif mutation == "seeds":
        doc["calibration"]["seeds"] = [111, 112]
    elif mutation == "lower":
        doc["anchors"]["F"]["lower"] = 1
    else:
        doc["anchors"]["F"]["upper"] = 0 if mutation == "zero" else float("nan")
    spec_files[1].write_text(json.dumps(doc))
    with pytest.raises(ValueError):
        load_snqi_v2_spec(
            *spec_files, evaluation_scenario_horizons={f"synthetic-{i}": 600 for i in range(48)}
        )


@pytest.mark.parametrize("mutation", ["missing", "status", "velocity"])
def test_anchor_loader_binds_pp_equivalent_counterfactual_contract(spec_files, mutation):
    """A frozen PP-equivalent source must retain its experimental producer contract."""
    from robot_sf.benchmark.snqi.v2_spec import PP_EQUIV_FORCE

    document = anchor_document()
    decision = document["force_decision"]
    decision.update(
        source=PP_EQUIV_FORCE,
        spearman_rho_F_N=0.9,
        selected_source_contract=declared_force_source_contract(PP_EQUIV_FORCE),
    )
    if mutation == "missing":
        decision.pop("selected_source_contract")
    elif mutation == "status":
        decision["selected_source_contract"]["pp_equiv_status"] = "measured"
    else:
        decision["selected_source_contract"]["pp_equiv_velocity_rule"] = "forward_difference"
    spec_files[1].write_text(json.dumps(document))
    with pytest.raises(ValueError, match="recorded producer and reference contract"):
        load_snqi_v2_spec(
            *spec_files, evaluation_scenario_horizons={f"synthetic-{i}": 600 for i in range(48)}
        )


@pytest.mark.parametrize("mutation", ["missing", "source", "timing", "reference_rule"])
def test_anchor_loader_binds_recorded_simulated_force_contract(spec_files, mutation):
    document = anchor_document()
    contract = document["force_decision"]["selected_source_contract"]
    if mutation == "missing":
        document["force_decision"].pop("selected_source_contract")
    elif mutation == "source":
        contract["source"] = "posthoc_recomputed"
    elif mutation == "timing":
        contract["sample_timing"] = "post_integration"
    else:
        contract["reference_rule"] = "unspecified"
    spec_files[1].write_text(json.dumps(document))
    with pytest.raises(ValueError, match="recorded producer and reference contract"):
        load_snqi_v2_spec(
            *spec_files, evaluation_scenario_horizons={f"synthetic-{i}": 600 for i in range(48)}
        )


@pytest.mark.parametrize(
    "mutation",
    [
        "grid",
        "episodes",
        "episode_hash",
        "sidecars",
        "config",
        "manifest",
        "force_coverage",
        "threshold",
    ],
)
def test_anchor_loader_requires_complete_freeze_custody(spec_files, mutation):
    """An anchor file must bind the full grid, source files, producer sidecars and config."""
    document = anchor_document()
    calibration = document["calibration"]
    if mutation == "grid":
        calibration["grid_sha256"] = "0" * 64
    elif mutation == "episodes":
        calibration["episode_files_sha256"].pop(next(iter(calibration["episode_files_sha256"])))
    elif mutation == "episode_hash":
        path = next(iter(calibration["episode_files_sha256"]))
        calibration["episode_files_sha256"][path] = "e" * 64
    elif mutation == "sidecars":
        calibration["producer_sidecars_sha256"] = {}
    elif mutation == "config":
        calibration.pop("campaign_config_hash")
    elif mutation == "manifest":
        calibration["campaign_manifest_sha256"] = "bad"
    elif mutation == "force_coverage":
        document["force_decision"]["selected_source_coverage"] = 1343
    else:
        document["force_decision"]["threshold_absolute_rho"] = 0.95
    spec_files[1].write_text(json.dumps(document))
    with pytest.raises(ValueError, match="calibration|force decision"):
        load_snqi_v2_spec(
            *spec_files, evaluation_scenario_horizons={f"synthetic-{i}": 600 for i in range(48)}
        )


@pytest.mark.parametrize("quantile_method", [None, "nearest"])
def test_anchor_loader_requires_linear_quantile_method(spec_files, quantile_method):
    document = anchor_document()
    if quantile_method is None:
        document["calibration"].pop("quantile_method")
    else:
        document["calibration"]["quantile_method"] = quantile_method
    spec_files[1].write_text(json.dumps(document))
    with pytest.raises(ValueError, match="quantile_method must be linear"):
        load_snqi_v2_spec(
            *spec_files, evaluation_scenario_horizons={f"synthetic-{i}": 600 for i in range(48)}
        )


@pytest.mark.parametrize("mutation", ["missing", "arm", "fallback", "short", "bool", "claim"])
def test_anchor_loader_rejects_unproven_command_mode_census(spec_files, mutation):
    doc = anchor_document()
    calibration = doc["calibration"]
    if mutation == "missing":
        del calibration["command_mode_counts"]
    elif mutation == "arm":
        del calibration["command_mode_counts"]["synthetic-0"]
    elif mutation == "claim":
        calibration["benchmark_execution"] = "native"
    else:
        calibration["command_mode_counts"]["synthetic-0"] = {
            "fallback": {"fallback": 96},
            "short": {"native": 95},
            "bool": {"native": True, "adapter": 95},
        }[mutation]
    spec_files[1].write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="calibration"):
        load_snqi_v2_spec(
            *spec_files, evaluation_scenario_horizons={f"synthetic-{i}": 600 for i in range(48)}
        )


def test_duplicate_and_derived_source_rejected():
    with pytest.raises(ValueError, match="duplicate"):
        validate_sources({**SOURCES, "K": SOURCES["J"]})
    with pytest.raises(ValueError, match="derived"):
        validate_sources({**SOURCES, "F": "comfort_exposure", "K": "force_exceed_events"})
    with pytest.raises(ValueError, match="derived"):
        validate_sources({**SOURCES, "K": "min_distance"})


vector = st.tuples(
    st.floats(0, 20, allow_nan=False),
    st.integers(0, 100),
    st.floats(0, 100, allow_nan=False),
    st.floats(0, 100, allow_nan=False),
    st.floats(0, 100, allow_nan=False),
)


def from_vector(values, *, success=1, collision=0):
    return metrics(
        time_to_goal_ideal_ratio=values[0],
        near_misses=values[1],
        robot_force_impulse_total=values[2],
        jerk_mean=values[3],
        curvature_mean=values[4],
        success=success,
        total_collision_count=collision,
    )


@given(vector, vector, st.integers(0, 1), st.integers(0, 1))
def test_collision_strata(a, b, success_a, success_b):
    spec = fixture_spec()
    assert compute_snqi_v2(from_vector(a, success=success_a, collision=1), spec) < compute_snqi_v2(
        from_vector(b, success=success_b), spec
    )


@given(vector, vector)
def test_success_strata(a, b):
    spec = fixture_spec()
    assert compute_snqi_v2(from_vector(a), spec) > compute_snqi_v2(from_vector(b, success=0), spec)


@given(vector, st.integers(0, 1), st.integers(0, 1))
def test_ranges_and_monotonicity(values, success, collision):
    spec = fixture_spec()
    original = from_vector(values, success=success, collision=collision)
    score = compute_snqi_v2(original, spec)
    lower, upper = (-2.70, -1) if collision else ((0.05, 1) if success else (-0.70, 0))
    assert lower - 1e-12 <= score <= upper + 1e-12
    for source in (
        "time_to_goal_ideal_ratio",
        "near_misses",
        SIMULATED_FORCE,
        "jerk_mean",
        "curvature_mean",
    ):
        raised = min(original[source] + 1, 100) if source == "near_misses" else original[source] + 1
        assert compute_snqi_v2({**original, source: raised}, spec) <= score + 1e-12


def test_normalization_endpoints_failure_time_and_dispatch():
    spec = fixture_spec()
    base = metrics()
    assert normalize_snqi_v2_terms(base, spec) == {
        "S": 1,
        "C": 0,
        "T": 0,
        "N": 0,
        "F": 0,
        "J": 0,
        "K": 0,
    }
    full = metrics(
        time_to_goal_ideal_ratio=3,
        near_misses=25,
        robot_force_impulse_total=10,
        jerk_mean=2,
        curvature_mean=4,
    )
    assert all(normalize_snqi_v2_terms(full, spec)[key] == 1 for key in QUALITY_TERMS)
    full["success"] = 0
    full["time_to_goal_ideal_ratio"] = float("nan")
    assert normalize_snqi_v2_terms(full, spec)["T"] == 0
    assert compute_snqi(full, {}, {}, score_version="SNQI-v2", spec=spec) == compute_snqi_v2(
        full, spec
    )


@pytest.mark.parametrize(
    "source", [SIMULATED_FORCE, "jerk_mean", "curvature_mean", "near_misses", "executed_steps"]
)
def test_no_missing_or_nan_imputation(source):
    for value in (None, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            compute_snqi_v2(metrics(**{source: value}), fixture_spec())


@pytest.mark.parametrize(
    "mutation",
    ["missing_metadata", "posthoc", "wrong_timing", "wrong_reference", "reference_drift"],
)
def test_snqi_v2_rejects_force_values_without_recorded_provenance(mutation):
    row = records()[0]
    metadata = row["metrics"]["robot_force_metadata"]
    if mutation == "missing_metadata":
        row["metrics"].pop("robot_force_metadata")
    elif mutation == "posthoc":
        metadata["source"] = "posthoc_recomputed"
    elif mutation == "wrong_timing":
        metadata["sample_timing"] = "caller_supplied_positions_may_be_post_integration"
    elif mutation == "wrong_reference":
        metadata["reference_rule"] = "unspecified"
    else:
        metadata["reference_m_s2"] *= 2

    with pytest.raises(ValueError, match="force provenance"):
        compute_snqi_v2(row["metrics"], fixture_spec())
    with pytest.raises(ValueError, match="force provenance"):
        score_episode(row, fixture_spec())


@pytest.mark.parametrize("mutation", ["missing_status", "wrong_status", "missing_velocity"])
def test_snqi_v2_pp_equivalent_force_requires_counterfactual_provenance(mutation):
    row = records()[0]
    row["metrics"][PP_EQUIV_FORCE] = 3.0
    metadata = row["metrics"]["robot_force_metadata"]
    metadata.update(
        pp_equiv_status="experimental_counterfactual",
        pp_equiv_velocity_rule="backward_difference_first_forward",
    )
    if mutation == "missing_status":
        metadata.pop("pp_equiv_status")
    elif mutation == "wrong_status":
        metadata["pp_equiv_status"] = "measured"
    else:
        metadata.pop("pp_equiv_velocity_rule")
    pp_spec = replace(fixture_spec(), force_source=PP_EQUIV_FORCE, calibration_rho=0.90)

    with pytest.raises(ValueError, match="force provenance"):
        compute_snqi_v2(row["metrics"], pp_spec)


def test_compact_family_report_preserves_force_producer_contract():
    spec = fixture_spec()
    compact = compact_report_episode(records()[0], spec)
    assert compact["metrics"]["snqi_v2_force_provenance"]["selected_source"] == SIMULATED_FORCE
    report = build_family_report(records(), spec, bootstrap_samples=2)
    provenance = report["force_producer_provenance"]["a"][0]
    assert provenance["source"] == "recorded_robot_pedestrian_social_force"
    assert provenance["sample_timing"] == "pre_integration"
    assert provenance["reference_rule"] == "social_force_head_on_contact_relative_speed_1m_s_v1"


@pytest.mark.parametrize("includes_legacy_parameters", [True, False])
def test_compact_report_preserves_ttc_force_law(includes_legacy_parameters):
    """Keep the TTC identity across compaction for both TTC record shapes."""
    row = records()[0]
    metadata = row["metrics"]["robot_force_metadata"]
    metadata["prf_law"] = "karamouzas_2014_ttc_v1"
    if not includes_legacy_parameters:
        del metadata["prf_multiplier"]
        del metadata["prf_activation_m"]

    spec = fixture_spec()
    compact = compact_report_episode(row, spec)
    retained = compact["metrics"]["robot_force_metadata"]
    assert retained["prf_law"] == "karamouzas_2014_ttc_v1"
    assert "prf_multiplier" not in retained
    assert "prf_activation_m" not in retained
    assert (
        score_episode(compact, spec)["metrics"]["snqi_v2"]
        == score_episode(row, spec)["metrics"]["snqi_v2"]
    )


@pytest.mark.parametrize("law", [None, "unknown_law"])
def test_snqi_v2_rejects_invalid_recorded_force_law(law):
    """Reject explicit invalid law identifiers while retaining old law-less rows."""
    row = records()[0]
    row["metrics"]["robot_force_metadata"]["prf_law"] = law
    with pytest.raises(ValueError, match="prf_law"):
        compact_report_episode(row, fixture_spec())


def records():
    return [
        {
            "algo": key,
            "seed": seed,
            "scenario_id": "fixture",
            "steps": 100,
            "metrics": metrics(success=success),
        }
        for key, success in (("a", 1), ("b", 0))
        for seed in (201, 202)
    ]


def test_f4_family_rejects_reviewers_uneven_77_cell_seed_grid():
    """Complete arm pairing alone cannot align episode means with seed-mean CIs."""
    rows = [
        {
            "algo": f"planner_{arm:02d}",
            "scenario_id": f"s{scenario}",
            "seed": seed,
            "steps": 100,
            "metrics": metrics(success=int(seed == 1001)),
        }
        for arm in range(14)
        for scenario, seed in (
            [(i, 1001) for i in range(48)] + [(0, seed) for seed in range(1002, 1031)]
        )
    ]
    # All inputs traverse real validation and scoring. No scored-input mock.
    assert sum(row["metrics"]["success"] for row in rows) / len(rows) == pytest.approx(48 / 77)
    with pytest.raises(ValueError, match="equal.*coverage.*seed"):
        build_family_report(rows, fixture_spec(), bootstrap_samples=2000)


def test_legacy_values_preserved_and_legacy_functions_unmodified():
    ep = records()[0]
    before = json.dumps(ep["metrics"], sort_keys=True)
    enriched = score_episode(ep, fixture_spec())
    filtered = {k: v for k, v in enriched["metrics"].items() if not k.startswith("snqi_v2")}
    assert json.dumps(filtered, sort_keys=True) == before
    baseline = {
        key: {"med": 0, "p95": 2}
        for key in (
            "time_to_goal_norm",
            "collisions",
            "near_misses",
            "comfort_exposure",
            "force_exceed_events",
            "jerk_mean",
        )
    }
    baseline["metric_schema_version"] = "robot-sf-metrics.v2"
    for version, func in (("SNQI-v0", compute_snqi_v0), ("SNQI-v1", compute_snqi_v1)):
        assert compute_snqi(ep["metrics"], {}, baseline, score_version=version) == func(
            ep["metrics"], {}, baseline
        )


def test_family_determinism_grid_and_scaling():
    vectors = family_vectors()
    assert vectors == family_vectors()
    assert len(vectors) == 2013
    assert {"equal", "heavy_K", "leave_one_out_F", "relaxed_S0.5_C0.5"} <= {
        v["name"] for v in vectors
    }
    assert all(min(v["weights"][t] for t in QUALITY_TERMS) >= 0.02 for v in vectors)
    report = build_family_report(records(), fixture_spec(), bootstrap_samples=10)
    assert report["bootstrap"]["confidence_intervals_paired"] is True
    assert report["bootstrap"]["stability"]["paired"] is False
    assert report == build_family_report(records(), fixture_spec(), bootstrap_samples=10)
    scaled = replace(fixture_spec(), weights={key: 7 * value for key, value in WEIGHTS.items()})
    other = build_family_report(records(), scaled, bootstrap_samples=10)
    assert [r["planner"] for r in report["declared_ranking"]] == [
        r["planner"] for r in other["declared_ranking"]
    ]
    assert report["top1_frequency"] == other["top1_frequency"]


def write_campaign_arm(path, rows, *, algo_config_path=None):
    """Create real producer custody for synthetic episode rows."""
    from robot_sf.benchmark.result_provenance import (
        build_result_provenance_manifest,
        manifest_path_for_result_jsonl,
        write_result_provenance_manifest,
    )

    rows = [
        {
            **row,
            "episode_id": f"{row['scenario_id']}-{row['seed']}",
            "config_hash": "fixture",
            "git_hash": "a" * 40,
        }
        for row in rows
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    payload = build_result_provenance_manifest(
        out_path=path,
        episode_records=rows,
        schema_path=ROOT / "robot_sf/benchmark/schemas/episode.schema.v1.json",
        scenario_path=ROOT / "configs/scenarios/classic_interactions_francis2023.yaml",
        scenarios=[{"name": "fixture"}],
        algo=rows[0]["algo"],
        algo_config_path=algo_config_path,
        benchmark_profile="baseline-safe",
        suite_key="fixture",
        total_jobs=len(rows),
        written=len(rows),
        horizon=600,
        dt=0.1,
        record_forces=True,
        active_observation_mode="native",
        active_observation_level="full",
    )
    write_result_provenance_manifest(manifest_path_for_result_jsonl(path), payload)
    return rows


def test_campaign_writes_both_reports_and_fields(tmp_path):
    entries = []
    for planner in ("a", "b"):
        path = tmp_path / f"{planner}.jsonl"
        write_campaign_arm(path, [r for r in records() if r["algo"] == planner])
        entries.append({"status": "ok", "planner": {"key": planner}, "episodes_path": str(path)})
    artifacts = enrich_campaign_v2(
        entries, fixture_spec(), tmp_path / "reports", repo_root=tmp_path, bootstrap_samples=10
    )
    assert len(artifacts) == 4
    assert all(Path(path).exists() for path in artifacts.values())
    raw = json.loads((tmp_path / "a.jsonl").read_text().splitlines()[0])
    assert raw["metrics"]["snqi_v2"] == 1
    assert raw["metrics"]["snqi"] == records()[0]["metrics"]["snqi"]
    assert len(raw["metrics"]["snqi_v2_terms"]) == 7
    before = {
        str(path): path.read_bytes()
        for entry in entries
        for path in (
            Path(entry["episodes_path"]),
            Path(entry["episodes_path"] + ".provenance.json"),
        )
    }
    enrich_campaign_v2(
        entries, fixture_spec(), tmp_path / "reports", repo_root=tmp_path, bootstrap_samples=10
    )
    assert all(Path(path).read_bytes() == content for path, content in before.items())


def test_enrichment_rejects_duplicate_planner_kinematics_identity(tmp_path):
    """Disjoint files cannot be merged into one arm's means or paired bootstrap."""
    entries = []
    for name in ("first", "second"):
        path = tmp_path / f"{name}.jsonl"
        write_campaign_arm(path, [row for row in records() if row["algo"] == "a"])
        entries.append({"status": "ok", "planner": {"key": "same-arm"}, "episodes_path": str(path)})
    with pytest.raises(ValueError, match="duplicate planner/kinematics identity"):
        enrich_campaign_v2(
            entries,
            fixture_spec(),
            tmp_path / "reports",
            repo_root=tmp_path,
            bootstrap_samples=10,
        )


@pytest.mark.parametrize("identity_field", ["algo", "kinematics"])
def test_enrichment_rejects_conflicting_identity_rows(tmp_path, identity_field):
    """One campaign arm file cannot combine algorithms or kinematics identities."""
    rows = [row for row in records() if row["algo"] == "a"]
    rows[1][identity_field] = "different"
    path = tmp_path / "mixed.jsonl"
    write_campaign_arm(path, rows)
    with pytest.raises(ValueError, match="one planner/kinematics identity and one algorithm"):
        enrich_campaign_v2(
            [{"status": "ok", "planner": {"key": "a"}, "episodes_path": str(path)}],
            fixture_spec(),
            tmp_path / "reports",
            repo_root=tmp_path,
            bootstrap_samples=10,
        )


@pytest.mark.parametrize("identity_source", ["planner", "producer_sidecar"])
def test_enrichment_rejects_mismatched_algorithm_identity(tmp_path, identity_source):
    """Declared, raw episode, and producer algorithm identities must agree."""
    from robot_sf.benchmark.result_provenance import manifest_path_for_result_jsonl

    path = tmp_path / "identity-mismatch.jsonl"
    write_campaign_arm(path, [row for row in records() if row["algo"] == "a"])
    sidecar = manifest_path_for_result_jsonl(path)
    expected_algorithm = "a"
    if identity_source == "planner":
        expected_algorithm = "b"
    else:
        payload = json.loads(sidecar.read_text())
        payload["campaign_identity"]["algorithm"] = "b"
        sidecar.write_text(json.dumps(payload))
    original_episode = path.read_bytes()
    original_sidecar = sidecar.read_bytes()
    with pytest.raises(ValueError, match="algorithm"):
        enrich_campaign_v2(
            [
                {
                    "status": "ok",
                    "planner": {"key": "declared-arm", "algo": expected_algorithm},
                    "episodes_path": str(path),
                }
            ],
            fixture_spec(),
            tmp_path / "reports",
            repo_root=tmp_path,
            bootstrap_samples=2,
        )
    assert path.read_bytes() == original_episode
    assert sidecar.read_bytes() == original_sidecar


def calibration_records():
    """Generate a full synthetic development grid with independent F and N."""
    import numpy as np

    from robot_sf.benchmark.snqi.v2_calibration import CalibrationGrid
    from robot_sf.benchmark.spawn_validity import build_spawn_validity

    rng = np.random.default_rng(8)
    arms = [f"arm{i}" for i in range(14)]
    scenarios = [f"scenario{i}" for i in range(48)]
    rows = [
        {
            "planner_key": arm,
            "scenario_id": scenario,
            "seed": seed,
            "status": "success",
            "outcome": {"route_complete": True, "collision_event": False, "timeout_event": False},
            "spawn_validity": build_spawn_validity(
                {
                    "robot_pedestrian_min_surface_clearance_m": 0.5,
                    "robot_obstacle_min_surface_clearance_m": 1.0,
                    "overlapping_pedestrian_rows": [],
                    "pedestrian_overlap": False,
                    "obstacle_overlap": False,
                    "overlap": False,
                },
                [],
                route_complete=True,
            ),
            "horizon": 600,
            "scenario_params": {"run_horizon": 600, "run_dt": 0.1, "record_forces": True},
            "algorithm_metadata": {"execution_mode": "native"},
            "steps": 100,
            "metrics": metrics(
                near_misses=int(rng.integers(0, 25)),
                robot_force_impulse_total=float(rng.uniform(1, 30)),
                jerk_mean=2,
                curvature_mean=4,
                robot_force_metadata={"sample_timing": "pre_integration"},
            ),
        }
        for arm in arms
        for scenario in scenarios
        for seed in (101, 102)
    ]
    return rows, {
        "arms": arms,
        "scenarios": scenarios,
        "run_id": "synthetic",
        "source_commit": "a" * 40,
        "episodes_sha256": "b" * 64,
        "grid": CalibrationGrid(dict.fromkeys(scenarios, 600), (101, 102)),
    }


@pytest.mark.parametrize("entrypoint", ["score", "calibration"])
@pytest.mark.parametrize(
    "spawn_validity",
    [
        pytest.param({"invalid_run": True}, id="invalid"),
        pytest.param(None, id="null"),
        pytest.param([], id="list"),
        pytest.param({}, id="missing-flag"),
        pytest.param({"invalid_run": "false"}, id="string-flag"),
        pytest.param({"invalid_run": 0}, id="integer-flag"),
        pytest.param({"invalid_run": None}, id="null-flag"),
        pytest.param({"invalid_run": False, "invalid_reason": "spawn_overlap"}, id="conflict"),
        pytest.param({"invalid_run": False, "schema_version": "forged"}, id="schema"),
    ],
)
def test_spawn_validity_rejected_before_score_or_calibration(entrypoint, spawn_validity):
    """A single invalid or malformed row cannot enter the complete development grid."""
    from robot_sf.benchmark.snqi.v2_calibration import derive_calibration_anchors

    rows, kwargs = calibration_records()
    rows[0]["spawn_validity"] = spawn_validity
    before = json.dumps(rows[0], sort_keys=True)
    with pytest.raises(ValueError, match="spawn_validity"):
        if entrypoint == "score":
            score_episode(rows[0], fixture_spec())
        else:
            derive_calibration_anchors(rows, **kwargs)
    assert json.dumps(rows[0], sort_keys=True) == before
    assert "snqi_v2" not in rows[0]["metrics"]


def spawn_clearance_fixture(overlap=False):
    """Return the full reset clearance schema with consistent pedestrian geometry."""
    return {
        "robot_pedestrian_min_surface_clearance_m": -0.1 if overlap else 0.5,
        "robot_obstacle_min_surface_clearance_m": 1.0,
        "overlapping_pedestrian_rows": [0] if overlap else [],
        "pedestrian_overlap": overlap,
        "obstacle_overlap": False,
        "overlap": overlap,
    }


@pytest.mark.parametrize("entrypoint", ["score", "calibration"])
@pytest.mark.parametrize("defect", ["missing_outcome", "empty_respawn_event"])
def test_spawn_validity_requires_producer_outcome_and_event_schema(entrypoint, defect):
    """New producer rows cannot omit outcome or carry an empty respawn event."""
    from robot_sf.benchmark.snqi.v2_calibration import derive_calibration_anchors
    from robot_sf.benchmark.spawn_validity import build_spawn_validity

    rows, kwargs = calibration_records()
    row = rows[0]
    row["outcome"] = {"route_complete": True, "collision_event": False, "timeout_event": False}
    row["spawn_validity"] = build_spawn_validity(
        spawn_clearance_fixture(overlap=True), [], route_complete=True
    )
    if defect == "missing_outcome":
        del row["outcome"]
    else:
        row["spawn_validity"]["respawn_overlap_events"] = [{}]
    with pytest.raises(ValueError, match="spawn_validity"):
        if entrypoint == "score":
            score_episode(row, fixture_spec())
        else:
            derive_calibration_anchors(rows, **kwargs)


@pytest.mark.parametrize("entrypoint", ["score", "calibration"])
@pytest.mark.parametrize(
    ("key", "value"),
    [
        (None, None),
        ("group_id", None),
        ("ped_rows", None),
        ("step", None),
        ("positions", None),
        ("group_id", True),
        ("step", -1),
        ("ped_rows", [False]),
        ("ped_rows", [0, 0]),
        ("positions", []),
        ("positions", [0]),
        ("positions", [[0.0]]),
        ("positions", [[0.0, True]]),
        ("positions", [[0.0, float("inf")]]),
    ],
)
def test_spawn_validity_checks_respawn_events_without_collisions(entrypoint, key, value):
    """Event schema admission is independent of whether a collision was attributed."""
    from robot_sf.benchmark.snqi.v2_calibration import derive_calibration_anchors
    from robot_sf.benchmark.spawn_validity import build_spawn_validity

    rows, kwargs = calibration_records()
    event = {"group_id": 0, "ped_rows": [0], "step": 10, "positions": [[0.0, 0.0]]}
    if key is not None:
        if value is None:
            del event[key]
        else:
            event[key] = value
    rows[0]["spawn_validity"] = build_spawn_validity(spawn_clearance_fixture(), [event])
    assert rows[0]["spawn_validity"]["respawn_overlap_collisions"] == []
    if key is None:
        if entrypoint == "score":
            assert "snqi_v2" in score_episode(rows[0], fixture_spec())["metrics"]
        else:
            assert derive_calibration_anchors(rows, **kwargs)
        return
    with pytest.raises(ValueError, match="spawn_validity"):
        if entrypoint == "score":
            score_episode(rows[0], fixture_spec())
        else:
            derive_calibration_anchors(rows, **kwargs)


@pytest.mark.parametrize("entrypoint", ["score", "calibration"])
def test_spawn_validity_rejects_contradictory_nested_clearance(entrypoint):
    """A false aggregate flag cannot hide measured pedestrian overlap."""
    from robot_sf.benchmark.snqi.v2_calibration import derive_calibration_anchors
    from robot_sf.benchmark.spawn_validity import build_spawn_validity

    rows, kwargs = calibration_records()
    row = rows[0]
    row["status"] = "collision"
    row["metrics"].update(success=0, total_collision_count=1)
    clearance = spawn_clearance_fixture(overlap=True)
    clearance["overlap"] = False
    row["spawn_validity"] = build_spawn_validity(clearance, [])
    with pytest.raises(ValueError, match="spawn_validity"):
        if entrypoint == "score":
            score_episode(row, fixture_spec())
        else:
            derive_calibration_anchors(rows, **kwargs)


@pytest.mark.parametrize("entrypoint", ["score", "calibration"])
@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("pedestrian_overlap", True),
        ("obstacle_overlap", True),
        ("overlap", True),
        ("pedestrian_overlap", 0),
        ("overlapping_pedestrian_rows", [0]),
        ("overlapping_pedestrian_rows", [True]),
        ("overlapping_pedestrian_rows", [-1]),
        ("overlapping_pedestrian_rows", [0, 0]),
        ("robot_pedestrian_min_surface_clearance_m", -0.1),
        ("robot_obstacle_min_surface_clearance_m", -0.1),
        ("robot_pedestrian_min_surface_clearance_m", True),
        ("robot_obstacle_min_surface_clearance_m", "0.5"),
        ("robot_pedestrian_min_surface_clearance_m", float("nan")),
        ("robot_obstacle_min_surface_clearance_m", float("-inf")),
        ("missing_nested_field", None),
    ],
)
def test_spawn_validity_rejects_nested_clearance_drift(entrypoint, key, value):
    """Malformed or contradictory nested geometry cannot assert a clear reset."""
    from robot_sf.benchmark.snqi.v2_calibration import derive_calibration_anchors
    from robot_sf.benchmark.spawn_validity import build_spawn_validity

    rows, kwargs = calibration_records()
    clearance = spawn_clearance_fixture()
    if key == "missing_nested_field":
        del clearance["pedestrian_overlap"]
    else:
        clearance[key] = value
    rows[0]["spawn_validity"] = build_spawn_validity(clearance, [], route_complete=True)
    with pytest.raises(ValueError, match="spawn_validity"):
        if entrypoint == "score":
            score_episode(rows[0], fixture_spec())
        else:
            derive_calibration_anchors(rows, **kwargs)


@pytest.mark.parametrize(
    "ped_x,obstacle_clearance", [(2.0, 1.0), (0.0, 1.0), (2.0, -0.1), (None, float("inf"))]
)
def test_spawn_validity_checks_actual_reset_clearance_producer(
    monkeypatch, ped_x, obstacle_clearance
):
    """Actual reset overlap blocks score and anchors even for completed routes."""
    from types import SimpleNamespace

    from robot_sf.benchmark.snqi.v2_calibration import derive_calibration_anchors
    from robot_sf.benchmark.spawn_validity import build_spawn_validity
    from robot_sf.sim import spawn_validation

    simulator = SimpleNamespace(
        config=SimpleNamespace(ped_radius=0.3),
        robots=[SimpleNamespace(pose=((0.0, 0.0), 0.0), config=SimpleNamespace(radius=0.3))],
        ped_pos=[] if ped_x is None else [(ped_x, 0.0)],
        map_def=None,
    )
    monkeypatch.setattr(spawn_validation, "robot_obstacle_clearance", lambda *_: obstacle_clearance)
    clearance = spawn_validation.reset_spawn_clearance(simulator)
    rows, kwargs = calibration_records()
    expected_score = score_episode(rows[0], fixture_spec())
    expected_anchors = derive_calibration_anchors(rows, **kwargs)
    for row in rows:
        row["spawn_validity"] = build_spawn_validity(clearance, [], route_complete=True)
    if clearance["overlap"]:
        with pytest.raises(ValueError, match="spawn_validity"):
            score_episode(rows[0], fixture_spec())
        with pytest.raises(ValueError, match="spawn_validity"):
            derive_calibration_anchors(rows, **kwargs)
    else:
        assert score_episode(rows[0], fixture_spec())["metrics"] == expected_score["metrics"]
        assert derive_calibration_anchors(rows, **kwargs) == expected_anchors


@pytest.mark.parametrize("entrypoint", ["score", "calibration"])
@pytest.mark.parametrize(
    "mutation",
    [
        "none",
        "missing_event",
        "wrong_group",
        "wrong_ped",
        "wrong_time",
        "outside_window",
        "bad_time",
        "missing_dt",
    ],
)
def test_spawn_validity_binds_respawn_attribution(entrypoint, mutation):
    """Attributed collisions retain their source event and producer timing window."""
    from robot_sf.benchmark.snqi.v2_calibration import derive_calibration_anchors
    from robot_sf.benchmark.spawn_validity import build_spawn_validity

    rows, kwargs = calibration_records()
    event = {"group_id": 0, "ped_rows": [0], "step": 10, "positions": [[0.0, 0.0]]}
    block = build_spawn_validity(
        spawn_clearance_fixture(),
        [event],
        route_complete=True,
        dt_seconds=0.1,
        collision_events=[
            {
                "collision_partner_type": "pedestrian",
                "collision_partner_id": 0,
                "collision_time": 1.2,
            }
        ],
    )
    assert len(block["respawn_overlap_collisions"]) == 1
    if mutation == "missing_event":
        block["respawn_overlap_events"] = []
    elif mutation == "missing_dt":
        del rows[0]["scenario_params"]["run_dt"]
    elif mutation != "none":
        field, value = {
            "wrong_group": ("group_id", 1),
            "wrong_ped": ("ped_row", 1),
            "wrong_time": ("respawn_time_s", 0.9),
            "outside_window": ("collision_time_s", 2.1),
            "bad_time": ("collision_time_s", True),
        }[mutation]
        block["respawn_overlap_collisions"][0][field] = value
    rows[0]["spawn_validity"] = block
    if mutation == "none":
        if entrypoint == "score":
            assert "snqi_v2" in score_episode(rows[0], fixture_spec())["metrics"]
        else:
            assert derive_calibration_anchors(rows, **kwargs)
        return
    with pytest.raises(ValueError, match="spawn_validity"):
        if entrypoint == "score":
            score_episode(rows[0], fixture_spec())
        else:
            derive_calibration_anchors(rows, **kwargs)


@pytest.mark.parametrize("entrypoint", ["score", "calibration"])
@pytest.mark.parametrize(
    "missing_key",
    [
        "all_telemetry",
        "schema_version",
        "reset_clearance",
        "reset_clearance_status",
        "reset_clearance_error",
        "reset_overlap",
        "respawn_overlap_events",
        "respawn_overlap_collisions",
        "invalid_reason",
        "invalid_run",
    ],
)
def test_spawn_validity_present_block_requires_complete_schema(entrypoint, missing_key):
    """Legacy omission is distinct from a truncated present producer block."""
    from robot_sf.benchmark.snqi.v2_calibration import derive_calibration_anchors
    from robot_sf.benchmark.spawn_validity import build_spawn_validity

    rows, kwargs = calibration_records()
    row = rows[0]
    row["status"] = "collision"
    row["metrics"].update(success=0, total_collision_count=1)
    row["outcome"] = {"route_complete": False, "collision_event": True, "timeout_event": False}
    block = build_spawn_validity(spawn_clearance_fixture(), [])
    if missing_key == "all_telemetry":
        block = {"invalid_run": False}
    else:
        del block[missing_key]
    row["spawn_validity"] = block
    with pytest.raises(ValueError, match="spawn_validity"):
        if entrypoint == "score":
            score_episode(row, fixture_spec())
        else:
            derive_calibration_anchors(rows, **kwargs)


@pytest.mark.parametrize("entrypoint", ["score", "calibration"])
@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("reset_clearance", []),
        ("reset_clearance", {}),
        ("reset_clearance", {"overlap": 0}),
        ("reset_clearance_status", "unavailable"),
        ("reset_clearance_error", "unexpected with available clearance"),
        ("reset_overlap", 0),
        ("respawn_overlap_events", None),
        ("respawn_overlap_events", [False]),
        ("respawn_overlap_collisions", [False]),
    ],
)
def test_spawn_validity_present_block_rejects_malformed_telemetry(entrypoint, key, value):
    """Complete keys cannot conceal malformed or internally inconsistent telemetry."""
    from robot_sf.benchmark.snqi.v2_calibration import derive_calibration_anchors
    from robot_sf.benchmark.spawn_validity import build_spawn_validity

    rows, kwargs = calibration_records()
    block = build_spawn_validity(spawn_clearance_fixture(), [])
    block[key] = value
    rows[0]["spawn_validity"] = block
    with pytest.raises(ValueError, match="spawn_validity"):
        if entrypoint == "score":
            score_episode(rows[0], fixture_spec())
        else:
            derive_calibration_anchors(rows, **kwargs)


@pytest.mark.parametrize("entrypoint", ["score", "calibration"])
@pytest.mark.parametrize(
    "signal", ["reset_overlap", "respawn_overlap_collisions", "reset_clearance_mismatch"]
)
def test_spawn_validity_rejects_producer_inconsistent_valid_flag(entrypoint, signal):
    """An invalid reset/respawn cannot be relabelled valid after a collision."""
    from robot_sf.benchmark.snqi.v2_calibration import derive_calibration_anchors
    from robot_sf.benchmark.spawn_validity import build_spawn_validity

    rows, kwargs = calibration_records()
    row = rows[0]
    row["status"] = "collision"
    row["metrics"].update(success=0, total_collision_count=1)
    block = build_spawn_validity(spawn_clearance_fixture(overlap=signal == "reset_overlap"), [])
    if signal == "respawn_overlap_collisions":
        block[signal] = [{"ped_row": 0, "respawn_time_s": 0.0, "collision_time_s": 0.1}]
    elif signal == "reset_clearance_mismatch":
        block["reset_clearance"]["overlap"] = True
    block.update(invalid_run=False, invalid_reason=None)
    row["spawn_validity"] = block
    with pytest.raises(ValueError, match="spawn_validity"):
        if entrypoint == "score":
            score_episode(row, fixture_spec())
        else:
            derive_calibration_anchors(rows, **kwargs)


@pytest.mark.parametrize("entrypoint", ["score", "calibration"])
@pytest.mark.parametrize("status", ["collision", "failure", "ok", None])
def test_spawn_validity_completed_exception_requires_success_status(entrypoint, status):
    """Success metrics alone cannot contradict the producer's termination status."""
    from robot_sf.benchmark.snqi.v2_calibration import derive_calibration_anchors
    from robot_sf.benchmark.spawn_validity import build_spawn_validity

    rows, kwargs = calibration_records()
    row = rows[0]
    row["status"] = status
    row["metrics"].update(success=1, total_collision_count=0)
    row["spawn_validity"] = build_spawn_validity(
        spawn_clearance_fixture(overlap=True), [], route_complete=True
    )
    with pytest.raises(ValueError, match="spawn_validity"):
        if entrypoint == "score":
            score_episode(row, fixture_spec())
        else:
            derive_calibration_anchors(rows, **kwargs)


@pytest.mark.parametrize("entrypoint", ["score", "calibration"])
@pytest.mark.parametrize(
    "outcome",
    [
        {"route_complete": False, "collision_event": False, "timeout_event": False},
        {"route_complete": True, "collision_event": False, "timeout_event": True},
        {"route_complete": 1, "collision_event": False, "timeout_event": False},
        {},
        None,
    ],
)
def test_spawn_validity_completed_exception_requires_consistent_outcome(entrypoint, outcome):
    """Explicit producer outcome facts override apparently successful score metrics."""
    from robot_sf.benchmark.snqi.v2_calibration import derive_calibration_anchors
    from robot_sf.benchmark.spawn_validity import build_spawn_validity

    rows, kwargs = calibration_records()
    rows[0]["outcome"] = outcome
    rows[0]["spawn_validity"] = build_spawn_validity(
        spawn_clearance_fixture(overlap=True), [], route_complete=True
    )
    with pytest.raises(ValueError, match="spawn_validity"):
        if entrypoint == "score":
            score_episode(rows[0], fixture_spec())
        else:
            derive_calibration_anchors(rows, **kwargs)


@pytest.mark.parametrize("prior_collision", [False, True])
def test_spawn_validity_completed_route_cannot_override_invalid_reset(prior_collision):
    """The producer rejects reset overlap regardless of the observed route outcome."""
    from robot_sf.benchmark.snqi.v2_calibration import derive_calibration_anchors
    from robot_sf.benchmark.spawn_validity import build_spawn_validity

    rows, kwargs = calibration_records()
    if prior_collision:
        for row in rows:
            row["metrics"]["total_collision_count"] = 1
    for row in rows:
        row["spawn_validity"] = build_spawn_validity(
            spawn_clearance_fixture(overlap=True), [], route_complete=True
        )
        row["outcome"] = {
            "route_complete": True,
            "collision_event": prior_collision,
            "timeout_event": False,
        }
    with pytest.raises(ValueError, match="spawn_validity"):
        score_episode(rows[0], fixture_spec())
    with pytest.raises(ValueError, match="spawn_validity"):
        derive_calibration_anchors(rows, **kwargs)


@pytest.mark.parametrize("entrypoint", ["score", "calibration"])
@pytest.mark.parametrize("reset_kind", ["unmeasured", "overlap"])
def test_spawn_validity_forged_valid_reset_is_rejected(entrypoint, reset_kind):
    """A false invalid flag cannot admit an unknown or overlapping reset."""
    from robot_sf.benchmark.snqi.v2_calibration import derive_calibration_anchors
    from robot_sf.benchmark.spawn_validity import build_spawn_validity

    rows, kwargs = calibration_records()
    block = (
        build_spawn_validity(None, [], reset_clearance_error="probe failed")
        if reset_kind == "unmeasured"
        else build_spawn_validity(spawn_clearance_fixture(overlap=True), [], route_complete=True)
    )
    block.update(invalid_run=False, invalid_reason=None)
    rows[0]["spawn_validity"] = block
    with pytest.raises(
        ValueError,
        match="unavailable reset clearance|reset overlap marked valid",
    ):
        if entrypoint == "score":
            score_episode(rows[0], fixture_spec())
        else:
            derive_calibration_anchors(rows, **kwargs)


@pytest.mark.parametrize("clearance", [spawn_clearance_fixture(), None])
def test_spawn_validity_accepts_absent_legacy_and_valid_producer_block(clearance):
    """Legacy rows remain scoreable while anchor calibration requires producer custody."""
    from robot_sf.benchmark.snqi.v2_calibration import derive_calibration_anchors
    from robot_sf.benchmark.spawn_validity import build_spawn_validity

    rows, kwargs = calibration_records()
    for row in rows:
        del row["outcome"]
        del row["spawn_validity"]
    legacy_score = score_episode(rows[0], fixture_spec())
    with pytest.raises(ValueError, match="requires spawn_validity"):
        derive_calibration_anchors(rows, **kwargs)
    for row in rows:
        row["spawn_validity"] = build_spawn_validity(clearance, [])
        row["outcome"] = {"route_complete": True, "collision_event": False, "timeout_event": False}
    if clearance is None:
        with pytest.raises(ValueError, match="spawn_validity"):
            score_episode(rows[0], fixture_spec())
        with pytest.raises(ValueError, match="spawn_validity"):
            derive_calibration_anchors(rows, **kwargs)
    else:
        scored = score_episode(rows[0], fixture_spec())
        assert scored["metrics"] == legacy_score["metrics"]
        assert derive_calibration_anchors(rows, **kwargs)["calibration"]["episode_count"] == 1344


@pytest.mark.parametrize("block", [{"invalid_run": True}, {"invalid_run": "false"}, None])
def test_calibration_freeze_rejects_spawn_validity_before_projection(
    tmp_path, calibration_archive, block
):
    """Coherently hashed raw rows still refuse before compact projection drops metadata."""
    from robot_sf.benchmark.result_provenance import (
        manifest_path_for_result_jsonl,
        validate_result_provenance_manifest,
    )
    from robot_sf.benchmark.snqi.v2_calibration import freeze_campaign_anchors

    cfg, _, kwargs = calibration_archive
    path = tmp_path / "runs" / f"{kwargs['arms'][0]}__differential_drive" / "episodes.jsonl"
    sidecar = manifest_path_for_result_jsonl(path)
    payload = json.loads(sidecar.read_text())
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if block is None:
        rows[0].pop("spawn_validity")
    else:
        rows[0]["spawn_validity"] = block
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    payload["raw_artifacts"][0]["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    validate_result_provenance_manifest(payload)
    sidecar.write_text(json.dumps(payload))
    output = tmp_path / "anchors.json"
    output.write_bytes(b"prior anchor\n")
    with pytest.raises(ValueError, match="spawn_validity"):
        freeze_campaign_anchors(tmp_path, output, campaign_config=cfg)
    assert output.read_bytes() == b"prior anchor\n"


def test_calibration_exact_grid_and_no_imputation():
    from robot_sf.benchmark.snqi.v2_calibration import derive_calibration_anchors

    rows, kwargs = calibration_records()
    result = derive_calibration_anchors(rows, **kwargs)
    assert result["force_decision"]["source"] == SIMULATED_FORCE
    assert result["anchors"]["J"]["upper"] == 2
    with pytest.raises(ValueError, match="1344"):
        derive_calibration_anchors(rows[:-1], **kwargs)
    with pytest.raises(ValueError, match="duplicate"):
        derive_calibration_anchors(rows[:-1] + rows[:1], **kwargs)
    rows[0]["seed"] = 1001
    with pytest.raises(ValueError, match="out-of-split"):
        derive_calibration_anchors(rows, **kwargs)


@pytest.mark.parametrize("field", ["algorithm_metadata", "horizon", "scenario_params"])
def test_calibration_rejects_missing_execution_contract(field):
    from robot_sf.benchmark.snqi.v2_calibration import derive_calibration_anchors

    rows, kwargs = calibration_records()
    rows[0].pop(field)
    with pytest.raises(ValueError, match="calibration requires"):
        derive_calibration_anchors(rows, **kwargs)


@pytest.mark.parametrize("field", ["success", "total_collision_count", "time_to_goal_ideal_ratio"])
def test_calibration_rejects_missing_required_score_inputs(field):
    """Anchor derivation cannot admit rows that the v2 scorer will reject later."""
    from robot_sf.benchmark.snqi.v2_calibration import derive_calibration_anchors

    rows, kwargs = calibration_records()
    rows[0]["metrics"].pop(field)
    with pytest.raises(ValueError, match=field):
        derive_calibration_anchors(rows, **kwargs)


@pytest.mark.parametrize("conflicting_source", ["planner_kinematics", "adapter_impact"])
def test_calibration_rejects_conflicting_execution_mode_declarations(conflicting_source):
    """Census admission fails when independent producer mode fields disagree."""
    from robot_sf.benchmark.snqi.v2_calibration import derive_calibration_anchors

    rows, kwargs = calibration_records()
    rows[0]["algorithm_metadata"][conflicting_source] = {"execution_mode": "adapter"}
    with pytest.raises(ValueError, match="conflicting execution_mode"):
        derive_calibration_anchors(rows, **kwargs)


def test_calibration_accepts_missing_time_for_failure_rows():
    """Failure rows retain the score contract that does not use time-to-goal."""
    from robot_sf.benchmark.snqi.v2_calibration import derive_calibration_anchors

    rows, kwargs = calibration_records()
    rows[0]["metrics"]["success"] = 0
    rows[0]["metrics"].pop("time_to_goal_ideal_ratio")
    assert derive_calibration_anchors(rows, **kwargs)["calibration"]["episode_count"] == 1344


@pytest.mark.parametrize("value", [False, True])
@pytest.mark.parametrize(
    "field", ["steps", "near_misses", SIMULATED_FORCE, "jerk_mean", "curvature_mean", "pp_force"]
)
def test_calibration_rejects_boolean_numbers(field, value):
    """No malformed numeric sample can affect the F switch or a p95 anchor."""
    from robot_sf.benchmark.snqi.v2_calibration import derive_calibration_anchors
    from robot_sf.benchmark.snqi.v2_spec import PP_EQUIV_FORCE

    rows, kwargs = calibration_records()
    if field == "pp_force":
        for row in rows:
            row["metrics"][SIMULATED_FORCE] = row["metrics"]["near_misses"]
            row["metrics"][PP_EQUIV_FORCE] = 3
            row["metrics"]["robot_force_metadata"].update(
                pp_equiv_status="experimental_counterfactual",
                pp_equiv_velocity_rule="backward_difference_first_forward",
            )
        field = PP_EQUIV_FORCE
    container = rows[0] if field == "steps" else rows[0]["metrics"]
    container[field] = value
    with pytest.raises(ValueError, match="finite and nonnegative"):
        derive_calibration_anchors(rows, **kwargs)


def test_calibration_switch_requires_full_pp_coverage():
    from robot_sf.benchmark.snqi.v2_calibration import derive_calibration_anchors
    from robot_sf.benchmark.snqi.v2_spec import PP_EQUIV_FORCE

    rows, kwargs = calibration_records()
    for row in rows:
        row["metrics"][SIMULATED_FORCE] = row["metrics"]["near_misses"]
        row["metrics"][PP_EQUIV_FORCE] = 3
        row["metrics"]["robot_force_metadata"].update(
            pp_equiv_status="experimental_counterfactual",
            pp_equiv_velocity_rule="backward_difference_first_forward",
        )
    result = derive_calibration_anchors(rows, **kwargs)
    assert result["force_decision"]["source"] == PP_EQUIV_FORCE
    assert result["force_decision"]["selected_source_contract"] == declared_force_source_contract(
        PP_EQUIV_FORCE
    )
    assert result["anchors"]["F"]["upper"] == 3
    rows[0]["metrics"][PP_EQUIV_FORCE] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        derive_calibration_anchors(rows, **kwargs)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("source", "posthoc_recomputed"),
        ("sample_timing", "caller_supplied_positions_may_be_post_integration"),
        ("reference_rule", "unspecified"),
    ],
)
def test_calibration_rejects_unbound_recorded_force(field, value):
    from robot_sf.benchmark.snqi.v2_calibration import derive_calibration_anchors

    rows, kwargs = calibration_records()
    rows[0]["metrics"]["robot_force_metadata"][field] = value
    with pytest.raises(ValueError, match="force provenance"):
        derive_calibration_anchors(rows, **kwargs)


@pytest.mark.parametrize(
    "mutation", ["missing_status", "wrong_status", "missing_velocity", "wrong_velocity"]
)
def test_calibration_pp_switch_requires_declared_counterfactual_contract(mutation):
    """PP-equivalent values cannot select F without their producer's declared assumptions."""
    from robot_sf.benchmark.snqi.v2_calibration import derive_calibration_anchors
    from robot_sf.benchmark.snqi.v2_spec import PP_EQUIV_FORCE

    rows, kwargs = calibration_records()
    for row in rows:
        row["metrics"][SIMULATED_FORCE] = row["metrics"]["near_misses"]
        row["metrics"][PP_EQUIV_FORCE] = 3
        row["metrics"]["robot_force_metadata"].update(
            pp_equiv_status="experimental_counterfactual",
            pp_equiv_velocity_rule="backward_difference_first_forward",
        )
    metadata = rows[0]["metrics"]["robot_force_metadata"]
    if mutation == "missing_status":
        metadata.pop("pp_equiv_status")
    elif mutation == "wrong_status":
        metadata["pp_equiv_status"] = "measured"
    elif mutation == "missing_velocity":
        metadata.pop("pp_equiv_velocity_rule")
    else:
        metadata["pp_equiv_velocity_rule"] = "forward_difference"
    with pytest.raises(ValueError, match="counterfactual status and velocity rule"):
        derive_calibration_anchors(rows, **kwargs)


@pytest.mark.parametrize("adapter_count", [1, 1344])
@pytest.mark.parametrize("command_mode", ["adapter", "mixed"])
def test_calibration_records_actual_command_modes_without_relabeling(
    adapter_count, command_mode, spec_files
):
    from robot_sf.benchmark.snqi.v2_calibration import derive_calibration_anchors

    rows, kwargs = calibration_records()
    for row in rows[:adapter_count]:
        row["algorithm_metadata"]["planner_kinematics"] = {"execution_mode": command_mode}
        row["algorithm_metadata"]["execution_mode"] = command_mode
    anchors = derive_calibration_anchors(rows, **kwargs)
    document = anchors["calibration"]
    assert "execution_mode" not in document
    assert document["benchmark_execution"] == "nonfallback"
    census = document["command_mode_counts"]
    assert sum(counts.get(command_mode, 0) for counts in census.values()) == adapter_count
    assert sum(counts.get("native", 0) for counts in census.values()) == 1344 - adapter_count
    assert all(sum(counts.values()) == 96 for counts in census.values())
    spec_files[1].write_text(json.dumps(_add_synthetic_freeze_custody(anchors)))
    load_snqi_v2_spec(*spec_files, evaluation_scenario_horizons=kwargs["grid"].scenario_horizons)


@pytest.mark.parametrize("marker", ["fallback_used", "fallback_triggered", "degraded"])
def test_calibration_rejects_fallback_or_degraded_adapter(marker):
    from robot_sf.benchmark.snqi.v2_calibration import derive_calibration_anchors

    rows, kwargs = calibration_records()
    rows[0]["algorithm_metadata"] = {
        "planner_kinematics": {"execution_mode": "adapter"},
        "planner_runtime": {marker: True},
    }
    with pytest.raises(ValueError, match="fallback/degraded"):
        derive_calibration_anchors(rows, **kwargs)


@pytest.fixture
def calibration_archive(tmp_path, guarded_episode, request):
    """Build a complete synthetic archive using real producer custody constructors."""
    from robot_sf.benchmark.camera_ready._config import _load_campaign_scenarios
    from robot_sf.benchmark.camera_ready._preflight import _scenario_matrix_hash
    from robot_sf.benchmark.camera_ready._util import _config_hash_payload
    from robot_sf.benchmark.camera_ready_campaign import CampaignConfig, PlannerSpec, SeedPolicy
    from robot_sf.benchmark.map_runner.map_runner_identity import (
        compute_map_episode_id,
        scenario_identity_payload,
        scenario_with_episode_seed_defaults,
    )
    from robot_sf.benchmark.release_acceptance import _result_provenance_scenarios
    from robot_sf.benchmark.result_provenance import (
        build_result_provenance_manifest,
        build_simulator_settings_provenance,
        manifest_path_for_result_jsonl,
        write_result_provenance_manifest,
    )
    from robot_sf.benchmark.utils import _config_hash

    rows, kwargs = calibration_records()
    options = dict(getattr(request, "param", {}))
    scheduled = options.pop("scheduled", False)
    budgets = dict(
        zip(kwargs["scenarios"], [400] * 25 + [500] * 13 + [600] * 8 + [650, 700], strict=True)
    )
    if scheduled:
        for row in rows:
            row["seed"] += 900
            row["horizon"] = budgets[row["scenario_id"]]
            row["metric_schema_version"] = "robot-sf-metrics.v2"
            row["metrics"]["metric_schema_version"] = "robot-sf-metrics.v2"
            row["metrics"]["metric_definitions_sha256"] = DEFINITIONS_SHA256
        schedule = tmp_path / "budgets.yaml"
        schedule.write_text(
            yaml.safe_dump(
                {
                    "schema_version": 1,
                    "scenarios": {
                        name: {"recommended_horizon_steps": budget, "status": "authored"}
                        for name, budget in budgets.items()
                    },
                }
            )
        )
        options.update(
            scenario_horizons_path=schedule,
            scenario_horizons_sha256=hashlib.sha256(schedule.read_bytes()).hexdigest(),
        )
    kwargs["expected_algorithms"] = {
        arm: "guarded_ppo" if i == 0 else "goal" for i, arm in enumerate(kwargs["arms"])
    }
    scenario_path = tmp_path / "matrix.yaml"
    scenario_path.write_text(
        yaml.safe_dump(
            [
                {
                    "name": name,
                    "map_file": str(ROOT / "maps/svg_maps/classic_crossing.svg"),
                    **(
                        {"simulation_config": {"max_episode_steps": budgets[name]}}
                        if scheduled
                        else {}
                    ),
                }
                for name in kwargs["scenarios"]
            ]
        )
    )
    cfg = CampaignConfig(
        name="custody-test",
        scenario_matrix_path=scenario_path,
        planners=tuple(
            PlannerSpec(key=arm, algo=kwargs["expected_algorithms"][arm]) for arm in kwargs["arms"]
        ),
        seed_policy=SeedPolicy(mode="fixed-list", seeds=(1001, 1002) if scheduled else (101, 102)),
        horizon=None if scheduled else 600,
        protocol_version="0.0.8" if scheduled else None,
        dt=0.1,
        **options,
    )
    resolved = _load_campaign_scenarios(cfg)
    effective = _result_provenance_scenarios(cfg, resolved, kinematics="differential_drive")
    by_name = {row["name"]: row for row in effective}
    (tmp_path / "reports").mkdir()
    (tmp_path / "preflight").mkdir()
    manifest = {
        "campaign_id": "synthetic-archive",
        "git": {"commit": kwargs["source_commit"]},
        "config_hash": _config_hash(_config_hash_payload(cfg)),
        "scenario_matrix_hash": _scenario_matrix_hash(resolved),
        "kinematics_matrix": ["differential_drive"],
        "seed_policy": {"resolved_seeds": list(cfg.seed_policy.seeds)},
        "planners": [
            {"key": arm, "algo": kwargs["expected_algorithms"][arm], "enabled": True}
            for arm in kwargs["arms"]
        ],
    }
    (tmp_path / "campaign_manifest.json").write_text(json.dumps(manifest))
    (tmp_path / "preflight/preview_scenarios.json").write_text(
        json.dumps({"scenarios": [{"name": name} for name in kwargs["scenarios"]]})
    )
    runs = []
    for arm in kwargs["arms"]:
        path = tmp_path / "runs" / f"{arm}__differential_drive" / "episodes.jsonl"
        path.parent.mkdir(parents=True)
        arm_rows = [row for row in rows if row["planner_key"] == arm]
        algo = kwargs["expected_algorithms"][arm]
        mode, level = (
            ("sensor_fusion_state", "lidar_2d")
            if algo == "guarded_ppo"
            else ("goal_state", "oracle_full_state")
        )
        for row in arm_rows:
            row["algo"] = algo
            row["git_hash"] = kwargs["source_commit"]
            row["scenario_params"] = scenario_identity_payload(
                scenario_with_episode_seed_defaults(by_name[row["scenario_id"]], seed=row["seed"]),
                algo=algo,
                algo_config={},
                horizon=row["horizon"],
                dt=0.1,
                record_forces=True,
                observation_mode=mode,
                observation_level=level,
                safety_wrapper=cfg.safety_wrapper,
                record_planner_decision_trace=cfg.record_planner_decision_trace,
                record_simulation_step_trace=cfg.record_simulation_step_trace,
            )
            row["episode_id"] = compute_map_episode_id(row["scenario_params"], row["seed"])
            row["config_hash"] = _config_hash(row["scenario_params"])
            row["algorithm_metadata"] = (
                json.loads(json.dumps(guarded_episode["algorithm_metadata"]))
                if algo == "guarded_ppo"
                else {
                    "execution_mode": "native",
                    "algorithm": algo,
                    "canonical_algorithm": algo,
                    "planner_contract": {"planner_id": algo},
                }
            )
            row["result_provenance"] = {
                "schema_version": "benchmark_row_provenance.v1",
                "scenario_id": row["scenario_id"],
                "seed": row["seed"],
                "config_hash": row["config_hash"],
                "repo_commit": row["git_hash"],
                "simulator_settings": build_simulator_settings_provenance(
                    horizon=row["horizon"],
                    dt=0.1,
                    record_forces=True,
                    active_observation_mode=mode,
                    active_observation_level=level,
                ),
            }
        path.write_text("".join(json.dumps(row) + "\n" for row in arm_rows))
        payload = build_result_provenance_manifest(
            out_path=path,
            episode_records=arm_rows,
            schema_path=ROOT / "robot_sf/benchmark/schemas/episode.schema.v1.json",
            scenario_path=scenario_path,
            scenarios=effective,
            algo=algo,
            algo_config_path=None,
            benchmark_profile="baseline-safe",
            suite_key="fixture",
            total_jobs=96,
            written=96,
            horizon=cfg.horizon,
            dt=0.1,
            record_forces=True,
            active_observation_mode=mode,
            active_observation_level=level,
        )
        payload["run"]["repo_commit"] = kwargs["source_commit"]
        write_result_provenance_manifest(manifest_path_for_result_jsonl(path), payload)
        runs.append(
            {
                "status": "ok",
                "planner": {"key": arm, "algo": algo, "kinematics": "differential_drive"},
                "episodes_path": str(path),
                "summary": {
                    "status": "ok",
                    "total_jobs": 96,
                    "written": 96,
                    "algorithm_metadata_contract": {"execution_mode": "native"},
                },
            }
        )
    (tmp_path / "reports/campaign_summary.json").write_text(json.dumps({"runs": runs}))
    return cfg, rows, kwargs


@pytest.mark.parametrize(
    ("overrides", "enabled", "legacy_fov"),
    [
        ({}, True, 270.0),
        ({"fov_degrees": 90.0}, True, 90.0),
        ({"enabled": False}, False, 360.0),
    ],
)
def test_parent_visibility_receipt_reconstructs_historical_settings(overrides, enabled, legacy_fov):
    """Rebuild the archived visibility identity from authored settings."""
    from robot_sf.benchmark.snqi.v2_calibration import _apply_parent_visibility_defaults
    from robot_sf.training.scenario_loader import resolve_observation_visibility

    scenario = {"observation_visibility": overrides}
    expected = resolve_observation_visibility(overrides).effective_metadata()
    legacy = {
        "enabled": enabled,
        "fov_degrees": legacy_fov,
        "max_range_m": 10.0 if enabled else None,
        "static_occlusion": enabled,
        "dynamic_occlusion": enabled,
        "tracking_noise_std_m": 0.0,
        "memory_for_lost_pedestrians": False,
        "lost_pedestrian_memory_horizon_s": 0.0,
        "ordering_tie_break": "legacy",
        "include_track_ids": False,
        "tracking_config": None,
    }

    # A recorded angle cannot override the angle determined by the scenario.
    _apply_parent_visibility_defaults(expected, {**legacy, "fov_degrees": 120.0}, scenario)

    assert expected == legacy


def test_current_visibility_receipt_preserves_velocity_noise_and_coasting():
    """Keep the live contract when the receipt includes the new velocity field."""
    from robot_sf.benchmark.snqi.v2_calibration import _apply_parent_visibility_defaults
    from robot_sf.gym_env.unified_config import ObservationVisibilitySettings

    current = ObservationVisibilitySettings(
        tracking_noise_std_m=0.1, tracking_noise_std_mps=0.1
    ).effective_metadata()
    expected = current.copy()

    _apply_parent_visibility_defaults(expected, current, {})

    assert expected == current


@pytest.mark.parametrize(
    "mutation",
    [
        "missing_sidecar",
        "stale_raw",
        "misrouted_summary",
        "sidecar_row",
        "sidecar_source",
        "forged_planner",
        "forged_algorithm",
        "coherent_scenario_config",
        "forged_sidecar_algorithm",
        "manifest_config",
        "sidecar_input",
        "nested_fallback",
    ],
)
def test_calibration_freeze_rejects_unbound_custody(  # noqa: C901, PLR0915
    tmp_path, calibration_archive, mutation
):
    from robot_sf.benchmark.result_provenance import (
        _canonical_input_bundle_sha256,
        manifest_path_for_result_jsonl,
        validate_result_provenance_manifest,
    )
    from robot_sf.benchmark.snqi.v2_calibration import freeze_campaign_anchors
    from robot_sf.benchmark.utils import _config_hash

    cfg, _, kwargs = calibration_archive
    path = tmp_path / "runs" / f"{kwargs['arms'][0]}__differential_drive" / "episodes.jsonl"
    sidecar = manifest_path_for_result_jsonl(path)
    payload = json.loads(sidecar.read_text())
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if mutation == "missing_sidecar":
        sidecar.unlink()
    elif mutation == "misrouted_summary":
        target = tmp_path / "reports/campaign_summary.json"
        summary = json.loads(target.read_text())
        summary["runs"][0]["episodes_path"] = summary["runs"][1]["episodes_path"]
        target.write_text(json.dumps(summary))
    elif mutation == "manifest_config":
        target = tmp_path / "campaign_manifest.json"
        manifest = json.loads(target.read_text())
        manifest["config_hash"] = "f" * 64
        target.write_text(json.dumps(manifest))
    elif mutation == "sidecar_row":
        payload["rows"][0]["config_hash"] = "f" * 64
    elif mutation == "sidecar_source":
        payload["run"]["repo_commit"] = "f" * 40
    elif mutation == "forged_sidecar_algorithm":
        identity = payload["campaign_identity"]
        identity["algorithm"] = "goal"
        identity["config_hash"] = _config_hash(
            {
                "schema_path": payload["inputs"]["schema_path"]["path"],
                "algo": "goal",
                "algo_config_path": None,
            }
        )
        identity["input_bundle_sha256"] = _canonical_input_bundle_sha256(
            inputs=payload["inputs"],
            algo="goal",
            protocol_version=payload["run"]["protocol_version"],
            suite_key=identity["suite_key"],
        )
        validate_result_provenance_manifest(payload)
    elif mutation == "sidecar_input":
        forged_input = tmp_path / "forged-matrix.yaml"
        forged_input.write_text("- name: forged-scenario\n")
        payload["inputs"]["scenario_matrix"].update(
            path=str(forged_input), sha256=hashlib.sha256(forged_input.read_bytes()).hexdigest()
        )
        identity = payload["campaign_identity"]
        identity["input_bundle_sha256"] = _canonical_input_bundle_sha256(
            inputs=payload["inputs"],
            algo=identity["algorithm"],
            protocol_version=payload["run"]["protocol_version"],
            suite_key=identity["suite_key"],
        )
        validate_result_provenance_manifest(payload)
    else:
        if mutation == "stale_raw":
            rows[0]["metrics"][SIMULATED_FORCE] += 1
        elif mutation == "forged_planner":
            rows[0]["planner_key"] = "forged-other-arm"
        elif mutation == "forged_algorithm":
            rows[0]["algo"] = "goal"
        elif mutation == "nested_fallback":
            rows[0]["algorithm_metadata"]["planner_runtime"]["fallback_triggered"] = True
        else:
            rows[0]["scenario_params"]["map_file"] = "forged.svg"
            digest = _config_hash(rows[0]["scenario_params"])
            rows[0]["config_hash"] = digest
            rows[0]["result_provenance"]["config_hash"] = digest
            payload["rows"][0]["config_hash"] = digest
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        if mutation != "stale_raw":
            payload["raw_artifacts"][0]["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
            validate_result_provenance_manifest(payload)
    if mutation != "missing_sidecar":
        sidecar.write_text(json.dumps(payload))
    output = tmp_path / "anchors.json"
    output.write_bytes(b"existing frozen anchor must survive rejection\n")
    before = output.read_bytes()
    with pytest.raises((ValueError, OSError)):
        freeze_campaign_anchors(tmp_path, output, campaign_config=cfg)
    assert output.read_bytes() == before


@pytest.mark.parametrize(
    "mutation",
    [
        "safety_wrapper",
        "cbf_safety_filter",
        "observation_mode",
        "algo_config_hash",
        "extra",
        "duplicate_id",
    ],
)
def test_calibration_freeze_rejects_coherent_identity_forgery(
    tmp_path, calibration_archive, mutation
):
    from robot_sf.benchmark.result_provenance import (
        manifest_path_for_result_jsonl,
        validate_result_provenance_manifest,
    )
    from robot_sf.benchmark.snqi.v2_calibration import freeze_campaign_anchors
    from robot_sf.benchmark.utils import _config_hash

    cfg, _, kwargs = calibration_archive
    path = tmp_path / "runs" / f"{kwargs['arms'][0]}__differential_drive" / "episodes.jsonl"
    sidecar = manifest_path_for_result_jsonl(path)
    payload = json.loads(sidecar.read_text())
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    row = rows[1]
    if mutation == "duplicate_id":
        row["episode_id"] = rows[0]["episode_id"]
    else:
        row["scenario_params"][mutation] = {
            "safety_wrapper": {"enabled": True, "mode": "other-policy"},
            "cbf_safety_filter": {"enabled": True},
            "observation_mode": "forged-observation",
            "algo_config_hash": "forged-policy",
            "extra": {"behavior": "changed"},
        }[mutation]
        digest = _config_hash(row["scenario_params"])
        row["config_hash"] = digest
        row["result_provenance"]["config_hash"] = digest
        payload["rows"][1]["config_hash"] = digest
        from robot_sf.benchmark.map_runner.map_runner_identity import compute_map_episode_id

        row["episode_id"] = compute_map_episode_id(row["scenario_params"], row["seed"])
    payload["rows"][1]["episode_id"] = row["episode_id"]
    path.write_text("".join(json.dumps(item) + "\n" for item in rows))
    payload["raw_artifacts"][0]["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    validate_result_provenance_manifest(payload)
    sidecar.write_text(json.dumps(payload))
    output = tmp_path / "anchors.json"
    output.write_bytes(b"prior anchor\n")
    with pytest.raises(ValueError, match="canonical|episode identity"):
        freeze_campaign_anchors(tmp_path, output, campaign_config=cfg)
    assert output.read_bytes() == b"prior anchor\n"


@pytest.mark.parametrize("prefix", ["horizon: 1\n", "seed_policy: {mode: forged}\n", None])
def test_calibration_freeze_rejects_duplicate_acquisition_yaml(
    tmp_path, calibration_archive, prefix
):
    from robot_sf.benchmark.camera_ready._util import _config_hash_payload
    from robot_sf.benchmark.snqi.v2_calibration import freeze_campaign_anchors
    from robot_sf.benchmark.utils import _config_hash

    cfg, _, _ = calibration_archive
    path = tmp_path / "acquisition.yaml"
    path.write_text(
        prefix + "horizon: 600\nseed_policy: {mode: fixed-list, seeds: [101, 102]}\n"
        if prefix is not None
        else "horizon: 600\nseed_policy: {mode: forged, mode: fixed-list, seeds: [101, 102]}\n"
    )
    cfg = replace(
        cfg,
        source_config_path=path,
        source_config_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    )
    manifest_path = tmp_path / "campaign_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["config_hash"] = _config_hash(_config_hash_payload(cfg))
    manifest_path.write_text(json.dumps(manifest))
    output = tmp_path / "anchors.json"
    output.write_bytes(b"prior anchor\n")
    with pytest.raises(ValueError, match="duplicate YAML key"):
        freeze_campaign_anchors(tmp_path, output, campaign_config=cfg)
    assert output.read_bytes() == b"prior anchor\n"


@pytest.mark.parametrize("phase", ["before_input_snapshot", "before_publish"])
def test_calibration_freeze_rejects_acquisition_source_race(
    tmp_path, calibration_archive, monkeypatch, phase
):
    from robot_sf.benchmark.camera_ready._util import _config_hash_payload
    from robot_sf.benchmark.snqi import v2_calibration
    from robot_sf.benchmark.utils import _config_hash

    cfg, _, _ = calibration_archive
    source = tmp_path / "acquisition.yaml"
    source.write_text("horizon: 600\n")
    cfg = replace(
        cfg,
        source_config_path=source,
        source_config_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
    )
    manifest_path = tmp_path / "campaign_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["config_hash"] = _config_hash(_config_hash_payload(cfg))
    manifest_path.write_text(json.dumps(manifest))
    method = (
        "_snapshot_calibration_files"
        if phase == "before_input_snapshot"
        else "derive_calibration_anchors"
    )
    original = getattr(v2_calibration, method)
    changed = []

    def mutate_after_validation(*args, **kwargs):
        result = original(*args, **kwargs)
        source.write_text("horizon: 1\n")
        changed.append(True)
        return result

    monkeypatch.setattr(v2_calibration, method, mutate_after_validation)
    output = tmp_path / "anchors.json"
    output.write_bytes(b"prior anchor\n")
    with pytest.raises(ValueError, match="config source changed|custody changed"):
        v2_calibration.freeze_campaign_anchors(tmp_path, output, campaign_config=cfg)
    assert changed == [True]
    assert output.read_bytes() == b"prior anchor\n"


def test_calibration_acquisition_yaml_is_strict_and_hash_bound(tmp_path):
    from robot_sf.benchmark.snqi.v2_calibration import _validated_calibration_config

    config = _validated_calibration_config(None)
    source = ASSETS / "calibration.dev1001_1002_scheduled_acquisition.yaml"
    assert config.source_config_path == source
    assert config.source_config_sha256 == hashlib.sha256(source.read_bytes()).hexdigest()
    assert config.horizon is None
    assert config.scenario_horizons_path == (
        ROOT / "configs/benchmarks/horizon_schedules/release_0_0_8_authored_v1.yaml"
    )
    assert config.scenario_horizons_sha256 == (
        "032bbf8ad354ea9394492659aa50188e2bc40078930975ef30cd3ba77208675e"
    )
    assert config.seed_policy.seeds == (1001, 1002)
    path = tmp_path / "changed.yaml"
    path.write_bytes(source.read_bytes() + b"\n# bytes changed after canonical load\n")
    with pytest.raises(ValueError, match="config source changed"):
        _validated_calibration_config(replace(config, source_config_path=path))


@pytest.mark.parametrize("location", ["metadata", "nested_metadata", "seed", "manifest", "sidecar"])
def test_calibration_freeze_rejects_duplicate_json_keys(tmp_path, calibration_archive, location):
    from robot_sf.benchmark.result_provenance import (
        manifest_path_for_result_jsonl,
        validate_result_provenance_manifest,
    )
    from robot_sf.benchmark.snqi.v2_calibration import freeze_campaign_anchors

    cfg, _, kwargs = calibration_archive
    path = tmp_path / "runs" / f"{kwargs['arms'][0]}__differential_drive" / "episodes.jsonl"
    sidecar = manifest_path_for_result_jsonl(path)
    payload = json.loads(sidecar.read_text())
    if location in {"manifest", "sidecar"}:
        target = tmp_path / "campaign_manifest.json" if location == "manifest" else sidecar
        prefix = '"config_hash":"forged",' if location == "manifest" else '"run":{},'
        target.write_text("{" + prefix + target.read_text()[1:])
    else:
        lines = path.read_text().splitlines(keepends=True)
        if location == "nested_metadata":
            lines[0] = lines[0].replace(
                '"algorithm_metadata": {',
                '"algorithm_metadata": {"fallback_triggered":true,"fallback_triggered":false,',
                1,
            )
        else:
            prefix = (
                '"algorithm_metadata":{"fallback_triggered":true},'
                if location == "metadata"
                else '"seed":999,'
            )
            lines[0] = "{" + prefix + lines[0][1:]
        path.write_text("".join(lines))
        payload["raw_artifacts"][0]["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        validate_result_provenance_manifest(payload)
        sidecar.write_text(json.dumps(payload))
    output = tmp_path / "anchors.json"
    output.write_bytes(b"prior anchor\n")
    with pytest.raises(ValueError, match="duplicate JSON key"):
        freeze_campaign_anchors(tmp_path, output, campaign_config=cfg)
    assert output.read_bytes() == b"prior anchor\n"


@pytest.mark.parametrize(
    "calibration_archive",
    [
        {},
        {
            "safety_wrapper": {"enabled": True, "arm_key": "wrapper_on"},
            "record_planner_decision_trace": True,
        },
    ],
    indirect=True,
)
def test_freeze_calibration_archive_binds_files_and_source(
    tmp_path, monkeypatch, calibration_archive
):
    import hashlib
    import weakref

    from robot_sf.benchmark.snqi import v2_calibration
    from robot_sf.benchmark.snqi.v2_calibration import freeze_campaign_anchors

    class Payload(list):
        """Weak-referenceable decoded force payload for retention proof."""

    refs = []
    original_reader = v2_calibration.read_episode_files
    original_derive = v2_calibration.derive_calibration_anchors

    def read_with_payload(paths):
        for record in original_reader(paths):
            payload = Payload([1.0] * 1000)
            refs.append(weakref.ref(payload))
            record["metrics"]["robot_force_samples"] = payload
            yield record

    def derive_without_retained_payloads(records, **kwargs):
        assert refs and not any(ref() is not None for ref in refs)
        assert all("robot_force_samples" not in row["metrics"] for row in records)
        return original_derive(records, **kwargs)

    monkeypatch.setattr(v2_calibration, "read_episode_files", read_with_payload)
    monkeypatch.setattr(
        v2_calibration, "derive_calibration_anchors", derive_without_retained_payloads
    )
    cfg, rows, kwargs = calibration_archive
    output = tmp_path / "anchors.json"
    original_read_bytes = Path.read_bytes

    def reject_whole_episode_file_read(path):
        assert path.suffix != ".jsonl", "episode file hashes must stream"
        return original_read_bytes(path)

    with monkeypatch.context() as scope:
        scope.setattr(Path, "read_bytes", reject_whole_episode_file_read)
        document = freeze_campaign_anchors(tmp_path, output, campaign_config=cfg)
    expected = original_derive(rows, **kwargs)
    assert len({row["episode_id"] for row in rows}) < len(rows)
    assert document["anchors"] == expected["anchors"]
    assert document["force_decision"] == expected["force_decision"]
    assert (
        document["calibration"]["command_mode_counts"]
        == expected["calibration"]["command_mode_counts"]
    )
    assert json.loads(output.read_text()) == document
    hashes = document["calibration"]["episode_files_sha256"]
    assert len(hashes) == 14
    assert all(
        hashlib.sha256((tmp_path / path).read_bytes()).hexdigest() == value
        for path, value in hashes.items()
    )
    path = tmp_path / "runs" / f"{kwargs['arms'][0]}__differential_drive" / "episodes.jsonl"
    path.write_text(path.read_text().replace(kwargs["source_commit"], "c" * 40))
    before = output.read_bytes()
    with pytest.raises(ValueError, match="stale/misrouted"):
        freeze_campaign_anchors(tmp_path, output, campaign_config=cfg)
    assert output.read_bytes() == before
    corrupted = [json.loads(line) for line in path.read_text().splitlines()]
    for row in corrupted:
        row["git_hash"] = kwargs["source_commit"]
    corrupted[0]["algorithm_metadata"]["planner_runtime"] = {"fallback_triggered": True}
    path.write_text("".join(json.dumps(row) + "\n" for row in corrupted))
    with pytest.raises(ValueError, match="stale/misrouted"):
        freeze_campaign_anchors(tmp_path, output, campaign_config=cfg)
    assert output.read_bytes() == before


def test_config_hash_preserves_disabled_v2_and_serializes_enabled(tmp_path):
    from robot_sf.benchmark.camera_ready._config_types import CampaignConfig
    from robot_sf.benchmark.camera_ready._util import _config_hash_payload

    cfg = CampaignConfig("fixture", tmp_path / "scenarios.yaml", ())
    assert "snqi_v2_spec" not in _config_hash_payload(cfg)
    with_spec = replace(cfg, snqi_v2_spec=fixture_spec())
    assert _config_hash_payload(with_spec)["snqi_v2_spec"]["snqi_v2_version"] == "SNQI-v2"


def test_load_snqi_v2_config_resolves_explicit_asset_paths(spec_files, tmp_path, monkeypatch):
    """Load versioned assets from config-local and repository-root paths."""
    from robot_sf.benchmark.camera_ready import _config as config_module
    from robot_sf.benchmark.snqi import v2_calibration

    monkeypatch.setattr(
        v2_calibration,
        "_candidate_calibration_horizons",
        lambda: {f"synthetic-{i}": 600 for i in range(48)},
    )
    document = json.loads(spec_files[1].read_text())
    document["metric_schema_version"] = "robot-sf-metrics.v2"
    spec_files[1].write_text(json.dumps(document))
    local_paths = {
        "weights_path": spec_files[0].name,
        "anchors_path": spec_files[1].name,
        "family_path": spec_files[2].name,
    }
    local_spec = config_module._load_snqi_v2_config(
        local_paths,
        spec_files[0].parent / "campaign.yaml",
        evaluation_scenario_horizons={f"synthetic-{i}": 600 for i in range(48)},
    )
    assert local_spec == load_snqi_v2_spec(
        *spec_files, evaluation_scenario_horizons={f"synthetic-{i}": 600 for i in range(48)}
    )
    assert config_module._load_snqi_v2_config(None, tmp_path / "campaign.yaml") is None
    with pytest.raises(ValueError, match="requires exactly"):
        config_module._load_snqi_v2_config(
            {**local_paths, "unexpected": "value"}, spec_files[0].parent / "campaign.yaml"
        )

    repository_root = tmp_path / "repository"
    repository_paths = [repository_root / "assets" / path.name for path in spec_files]
    for source, destination in zip(spec_files, repository_paths, strict=True):
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(source.read_bytes())
    monkeypatch.setattr(config_module, "get_repository_root", lambda: repository_root)
    repository_paths_spec = config_module._load_snqi_v2_config(
        {key: f"assets/{path.name}" for key, path in zip(local_paths, spec_files, strict=True)},
        tmp_path / "config" / "campaign.yaml",
        evaluation_scenario_horizons={f"synthetic-{i}": 600 for i in range(48)},
    )
    assert repository_paths_spec == load_snqi_v2_spec(
        *repository_paths, evaluation_scenario_horizons={f"synthetic-{i}": 600 for i in range(48)}
    )


def test_offline_cli_emits_mandatory_pair(spec_files, tmp_path):
    from scripts.tools.analyze_snqi_contract import main as analyze_main

    horizons_path = tmp_path / "evaluation-horizons.json"
    horizons_path.write_text(json.dumps({f"synthetic-{i}": 600 for i in range(48)}))

    def main(args):
        return analyze_main([*args, "--horizons", str(horizons_path)])

    path = tmp_path / "episodes.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in records()))
    report_dir = tmp_path / "reports"
    assert (
        main(
            [
                "--score-version",
                "SNQI-v2",
                "--episodes",
                str(path),
                "--weights",
                str(spec_files[0]),
                "--anchors",
                str(spec_files[1]),
                "--family",
                str(spec_files[2]),
                "--reports-dir",
                str(report_dir),
            ]
        )
        == 0
    )
    assert (report_dir / "snqi_v2_family.json").exists()
    assert (report_dir / "snqi_v2_diagnostics.json").exists()


@pytest.fixture
def guarded_episode():
    """Use real shield serialization with the composite's native safe counters."""
    from robot_sf.planner.safety_shield import ShieldDecision

    decision = ShieldDecision(
        proposed_action=(1.0, 0.0),
        filtered_action=(0.1, 0.0),
        decision_label="fallback_safe",
        intervention_reason="safe_risk_dwa",
        intervened=True,
        fallback_controller_state={
            "policy": "RiskDWAPlannerAdapter",
            "selected_safe": True,
            "action_adaptation": {"mode": "guard_selected_command"},
        },
    ).to_metadata()
    return {
        **records()[0],
        "planner_key": "declared-arm",
        "algo": "guarded_ppo",
        "algorithm_metadata": {
            "status": "ok",
            "algorithm": "ppo",
            "canonical_algorithm": "guarded_ppo",
            "planner_contract": {"planner_id": "guarded_ppo"},
            "planner_kinematics": {"execution_mode": "mixed"},
            "guard_stats": {"fallback_safe": 1},
            "planner_runtime": {"last_decision": decision},
            "shield_stats": {"last_decision": decision, "decision_counts": {"fallback_safe": 1}},
        },
    }


@pytest.mark.parametrize("expected", [None, "goal", "guarded_ppo"])
@pytest.mark.parametrize("nested_failure", [False, True])
def test_guarded_execution_matches_release_classifier(guarded_episode, expected, nested_failure):
    from robot_sf.benchmark.release_acceptance import _status_markers
    from robot_sf.benchmark.snqi.v2_reports import validate_episode_execution

    if nested_failure:
        guarded_episode["algorithm_metadata"]["shield_stats"]["last_decision"][
            "fallback_controller_state"
        ]["fallback_triggered"] = True
    rejected = expected != "guarded_ppo" or nested_failure
    assert bool(_status_markers(guarded_episode, "row", expected_algorithm=expected)) is rejected
    if rejected:
        with pytest.raises(ValueError, match="fallback/degraded"):
            validate_episode_execution(guarded_episode, expected_algorithm=expected)
        with pytest.raises(ValueError, match="fallback/degraded"):
            build_family_report(
                [guarded_episode],
                fixture_spec(),
                bootstrap_samples=2,
                expected_algorithms={"declared-arm": expected},
            )
    else:
        validate_episode_execution(guarded_episode, expected_algorithm=expected)
        report = build_family_report(
            [guarded_episode],
            fixture_spec(),
            bootstrap_samples=2,
            expected_algorithms={"declared-arm": expected},
        )
        assert report["episode_count"] == 1


@pytest.mark.parametrize("expected", [None, "goal", "guarded_ppo"])
def test_guarded_campaign_entry_binding(tmp_path, guarded_episode, expected):
    path = tmp_path / "episodes.jsonl"
    write_campaign_arm(path, [guarded_episode])
    original = path.read_bytes()
    entry = {
        "status": "ok",
        "episodes_path": str(path),
        "planner": {"key": "declared-arm", "algo": expected},
    }
    if expected != "guarded_ppo":
        with pytest.raises(ValueError, match="fallback/degraded"):
            enrich_campaign_v2(
                [entry],
                fixture_spec(),
                tmp_path / "reports",
                repo_root=tmp_path,
                bootstrap_samples=2,
            )
        assert path.read_bytes() == original
    else:
        result = enrich_campaign_v2(
            [entry], fixture_spec(), tmp_path / "reports", repo_root=tmp_path, bootstrap_samples=2
        )
        assert Path(result["snqi_v2_family_json"]).exists()


@pytest.mark.parametrize("expected", [None, "goal", "guarded_ppo"])
def test_guarded_offline_requires_matching_file_map(
    tmp_path, spec_files, guarded_episode, expected
):
    from scripts.tools.analyze_snqi_contract import main as analyze_main

    horizons_path = tmp_path / "evaluation-horizons.json"
    horizons_path.write_text(json.dumps({f"synthetic-{i}": 600 for i in range(48)}))

    def main(args):
        return analyze_main([*args, "--horizons", str(horizons_path)])

    path = tmp_path / "episodes.jsonl"
    path.write_text(json.dumps(guarded_episode) + "\n")
    args = [
        "--score-version",
        "SNQI-v2",
        "--episodes",
        str(path),
        "--weights",
        str(spec_files[0]),
        "--anchors",
        str(spec_files[1]),
        "--family",
        str(spec_files[2]),
        "--reports-dir",
        str(tmp_path / "reports"),
    ]
    if expected is not None:
        declaration = tmp_path / "execution.json"
        declaration.write_text(json.dumps({path.name: {"key": "declared-arm", "algo": expected}}))
        args += ["--execution-map", str(declaration)]
    if expected != "guarded_ppo":
        with pytest.raises(ValueError, match="fallback/degraded|identity mismatch"):
            main(args)
    else:
        assert main(args) == 0
        family = json.loads((tmp_path / "reports/snqi_v2_family.json").read_text())
        assert family["declared_ranking"][0]["planner"] == "declared-arm"


@pytest.mark.parametrize(
    ("identity", "declared", "message"),
    [
        ("algo", "ppo", "algorithm identity mismatch"),
        ("planner_key", "ppo-arm", "planner_key identity mismatch"),
        ("kinematics", "holonomic", "kinematics identity mismatch"),
    ],
)
def test_offline_execution_map_rejects_raw_identity_mismatch(
    tmp_path, spec_files, identity, declared, message
):
    """The map cannot relabel explicit producer identities before compaction."""
    from scripts.tools.analyze_snqi_contract import main as analyze_main

    horizons_path = tmp_path / "evaluation-horizons.json"
    horizons_path.write_text(json.dumps({f"synthetic-{i}": 600 for i in range(48)}))

    def main(args):
        return analyze_main([*args, "--horizons", str(horizons_path)])

    path = tmp_path / "episodes.jsonl"
    rows = [
        {
            **row,
            "algo": "orca",
            "planner_key": "orca-arm",
            "kinematics": "differential_drive",
        }
        for row in records()
        if row["algo"] == "a"
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    declaration = {"key": "orca-arm", "algo": "orca", "kinematics": "differential_drive"}
    declaration["key" if identity == "planner_key" else identity] = declared
    execution_map = tmp_path / "execution.json"
    execution_map.write_text(json.dumps({path.name: declaration}))
    with pytest.raises(ValueError, match=message):
        main(
            [
                "--score-version",
                "SNQI-v2",
                "--episodes",
                str(path),
                "--execution-map",
                str(execution_map),
                "--weights",
                str(spec_files[0]),
                "--anchors",
                str(spec_files[1]),
                "--family",
                str(spec_files[2]),
                "--reports-dir",
                str(tmp_path / "reports"),
            ]
        )


@pytest.mark.parametrize("execution_mode", ["native", "adapter"])
def test_offline_execution_map_accepts_matching_native_and_adapter_identities(
    tmp_path, spec_files, execution_mode
):
    """Matching map and producer identities remain valid for native and adapter rows."""
    from scripts.tools.analyze_snqi_contract import main as analyze_main

    horizons_path = tmp_path / "evaluation-horizons.json"
    horizons_path.write_text(json.dumps({f"synthetic-{i}": 600 for i in range(48)}))

    def main(args):
        return analyze_main([*args, "--horizons", str(horizons_path)])

    path = tmp_path / "episodes.jsonl"
    rows = [
        {
            **row,
            "planner_key": f"{execution_mode}-arm",
            "kinematics": "differential_drive",
            "algorithm_metadata": {
                "status": "ok",
                "execution_mode": execution_mode,
                "planner_kinematics": {"execution_mode": execution_mode},
            },
        }
        for row in records()
        if row["algo"] == "a"
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    execution_map = tmp_path / "execution.json"
    execution_map.write_text(
        json.dumps(
            {
                path.name: {
                    "key": f"{execution_mode}-arm",
                    "algo": "a",
                    "kinematics": "differential_drive",
                }
            }
        )
    )
    reports_dir = tmp_path / "reports"
    assert (
        main(
            [
                "--score-version",
                "SNQI-v2",
                "--episodes",
                str(path),
                "--execution-map",
                str(execution_map),
                "--weights",
                str(spec_files[0]),
                "--anchors",
                str(spec_files[1]),
                "--family",
                str(spec_files[2]),
                "--reports-dir",
                str(reports_dir),
            ]
        )
        == 0
    )
    family = json.loads((reports_dir / "snqi_v2_family.json").read_text())
    assert family["declared_ranking"][0]["planner"] == (f"{execution_mode}-arm::differential_drive")


@pytest.mark.parametrize("expected", [None, "goal", "guarded_ppo"])
def test_guarded_calibration_uses_declared_algorithm(guarded_episode, expected):
    from robot_sf.benchmark.snqi.v2_calibration import derive_calibration_anchors

    rows, kwargs = calibration_records()
    rows[0]["algorithm_metadata"] = guarded_episode["algorithm_metadata"]
    kwargs["expected_algorithms"] = {rows[0]["planner_key"]: expected}
    if expected != "guarded_ppo":
        with pytest.raises(ValueError, match="fallback/degraded"):
            derive_calibration_anchors(rows, **kwargs)
    else:
        assert derive_calibration_anchors(rows, **kwargs)["calibration"]["episode_count"] == 1344


def test_unavailable_optional_metric_does_not_mark_planner_degraded():
    row = {
        **records()[0],
        "algorithm_metadata": {
            "status": "ok",
            "paired_effect_metric_producer": {
                "fields": {"false_positive_stop_rate": {"status": "unavailable"}}
            },
        },
    }
    assert score_episode(row, fixture_spec())["metrics"]["snqi_v2"] == 1
    row["algorithm_metadata"]["planner_runtime"] = {"fallback_used": True}
    with pytest.raises(ValueError, match="fallback"):
        score_episode(row, fixture_spec())


def test_real_small_campaign_v2_outputs(tmp_path, monkeypatch):
    from robot_sf.benchmark.camera_ready._config_types import (
        CampaignConfig,
        PlannerSpec,
        SeedPolicy,
        SnqiContractConfig,
    )
    from robot_sf.benchmark.camera_ready_campaign import run_campaign

    scenario_path = tmp_path / "scenarios.yaml"
    scenario_path.write_text(
        "- name: v2_smoke\n  map_file: "
        + str(ROOT / "maps/svg_maps/classic_crossing.svg")
        + "\n  seeds: [1001]\n  simulation_config:\n    ped_density: 0.0\n"
    )
    # Synthetic matching-schema anchors, not a relabelled publication asset.
    baseline_path = tmp_path / "baseline.v2.json"
    baseline_path.write_text(
        json.dumps(
            {
                "_metadata": {"metric_schema_version": "robot-sf-metrics.v2"},
                **{
                    name: {"med": 0.0, "p95": 1.0}
                    for name in (
                        "collisions",
                        "near_misses",
                        "comfort_exposure",
                        "force_exceed_events",
                        "jerk_mean",
                        "time_to_goal_norm",
                        "curvature_mean",
                    )
                },
            }
        )
    )
    cfg = CampaignConfig(
        name="v2_smoke",
        scenario_matrix_path=scenario_path,
        planners=(PlannerSpec(key="goal", algo="goal"),),
        seed_policy=SeedPolicy(mode="fixed-list", seeds=(1001,)),
        horizon=4,
        dt=0.1,
        workers=1,
        export_publication_bundle=False,
        snqi_weights_path=ROOT / "configs/benchmarks/snqi_weights_camera_ready_v3.json",
        snqi_baseline_path=baseline_path,
        bootstrap_samples=10,
        snqi_contract=SnqiContractConfig(calibration_trials=10),
        snqi_v2_spec=replace(
            fixture_spec(), metric_schema_version="robot-sf-metrics.v2", diagnostic=True
        ),
    )
    from robot_sf.benchmark.camera_ready import campaign
    from robot_sf.benchmark.identity.hash_utils import sha256_file
    from robot_sf.benchmark.result_provenance import validate_result_provenance_manifest

    originals = {}
    original_enrich = campaign.enrich_campaign_v2

    def capture_enrichment(entries, *args, **kwargs):
        for entry in entries:
            path = Path(entry["episodes_path"])
            originals[str(path)] = {
                "hash": sha256_file(path),
                "rows": [json.loads(line) for line in path.read_text().splitlines()],
            }
        return original_enrich(entries, *args, **kwargs)

    monkeypatch.setattr(campaign, "enrich_campaign_v2", capture_enrichment)
    result = run_campaign(
        cfg, output_root=tmp_path / "out", campaign_id="v2-smoke", skip_publication_bundle=True
    )
    root = Path(result["campaign_root"])
    assert (root / "reports/snqi_v2_family.json").exists()
    assert (root / "reports/snqi_v2_diagnostics.json").exists()
    manifest = json.loads((root / "campaign_manifest.json").read_text())
    assert manifest["metrics"]["snqi_v2_version"] == "SNQI-v2"
    summary = json.loads((root / "reports/campaign_summary.json").read_text())
    assert summary["campaign"]["snqi_v2_calibration_split_id"] == "synthetic-test-only"
    paths = list((root / "runs").glob("*/episodes.jsonl"))
    assert len(paths) == 1
    rows = [json.loads(line) for line in paths[0].read_text().splitlines()]
    assert len(rows) == 1
    assert all("snqi_v2" in row["metrics"] and "snqi" in row["metrics"] for row in rows)
    assert not summary["campaign_integrity"]["blockers"]
    sidecar = json.loads(paths[0].with_suffix(".jsonl.provenance.json").read_text())
    validate_result_provenance_manifest(sidecar)
    artifact = next(item for item in sidecar["raw_artifacts"] if item["kind"] == "episodes_jsonl")
    assert artifact["sha256"] == sha256_file(paths[0])
    assert sidecar["snqi_v2_enrichment"]["input_sha256"] == originals[str(paths[0])]["hash"]
    assert sidecar["snqi_v2_enrichment"]["output_sha256"] == artifact["sha256"]
    for before, after in zip(originals[str(paths[0])]["rows"], rows, strict=True):
        for key, value in before.items():
            if key == "metrics":
                assert {k: after[key][k] for k in value} == value
            else:
                assert after[key] == value


def test_family_rejects_unpaired_or_duplicate_cells():
    rows = records()
    with pytest.raises(ValueError, match="paired scenario/seed"):
        build_family_report(rows[:-1], fixture_spec(), bootstrap_samples=2)
    with pytest.raises(ValueError, match="paired scenario/seed"):
        build_family_report(rows + rows[:1], fixture_spec(), bootstrap_samples=2)


def test_streaming_retains_only_compact_records_and_distinguishes_same_algo_arms(
    tmp_path, monkeypatch
):
    import weakref

    from robot_sf.benchmark.snqi import v2_reports

    class Payload(list):
        """Weak-referenceable decoded trace payload for a retention assertion."""

    entries, expected, refs = [], [], []
    for arm in ("variant-a", "variant-b"):
        rows = [
            {
                **row,
                "algo": "shared",
                "metrics": {
                    **row["metrics"],
                    "robot_force_samples": [[1.0, 2.0]] * 3000,
                },
                "algorithm_metadata": {"simulation_step_trace": {"steps": ["large"] * 3000}},
            }
            for row in records()
            if row["algo"] == "a"
        ]
        path = tmp_path / f"{arm}.jsonl"
        written = write_campaign_arm(path, rows)
        entries.append({"status": "ok", "planner": {"key": arm}, "episodes_path": str(path)})
        expected.extend({**row, "planner_key": arm, "kinematics": None} for row in written)
    expected_family = build_family_report(expected, fixture_spec(), bootstrap_samples=2)
    original_reader = v2_reports.read_episode_files
    original_writer = v2_reports.write_v2_reports

    def watched_reader(paths):
        for row in original_reader(paths):
            payload = Payload(row["metrics"]["robot_force_samples"])
            refs.append(weakref.ref(payload))
            row["metrics"]["robot_force_samples"] = payload
            assert sum(ref() is not None for ref in refs) <= 2
            yield row

    def checked_reports(rows, *args, **kwargs):
        assert all(row["metrics"]["robot_force_invalid_present_samples"] == 0 for row in rows)
        assert all(ref() is None for ref in refs)
        assert all("algorithm_metadata" not in row for row in rows)
        assert all(
            set(row["metrics"])
            == set(SOURCES.values())
            | {
                "robot_force_metadata",
                "snqi_v2_force_provenance",
                "metric_schema_version",
                "metric_definitions_sha256",
                "robot_force_invalid_present_samples",
            }
            for row in rows
        )
        assert all(
            "robot_force_samples" not in row["metrics"]["robot_force_metadata"] for row in rows
        )
        return original_writer(rows, *args, **kwargs)

    monkeypatch.setattr(v2_reports, "read_episode_files", watched_reader)
    monkeypatch.setattr(v2_reports, "write_v2_reports", checked_reports)
    artifacts = enrich_campaign_v2(
        entries, fixture_spec(), tmp_path / "reports", repo_root=tmp_path, bootstrap_samples=2
    )
    actual = json.loads(Path(artifacts["snqi_v2_family_json"]).read_text())
    assert actual == expected_family
    assert {row["planner"] for row in actual["declared_ranking"]} == {"variant-a", "variant-b"}
    for entry in entries:
        row = json.loads(Path(entry["episodes_path"]).read_text().splitlines()[0])
        assert len(row["metrics"]["robot_force_samples"]) == 3000
        assert len(row["algorithm_metadata"]["simulation_step_trace"]["steps"]) == 3000


@pytest.mark.parametrize(
    "defect",
    ["unpaired", "stale_sidecar", "missing_sidecar", "duplicate_row_key", "duplicate_sidecar_key"],
)
def test_streaming_failure_keeps_originals_and_removes_staged_files(tmp_path, defect):
    entries = []
    for arm in ("a", "b"):
        path = tmp_path / f"{arm}.jsonl"
        rows = [row for row in records() if row["algo"] == arm]
        if defect == "unpaired" and arm == "b":
            rows = rows[:1]
        write_campaign_arm(path, rows)
        entries.append({"status": "ok", "planner": {"key": arm}, "episodes_path": str(path)})
    path = Path(entries[-1]["episodes_path"] + ".provenance.json")
    if defect == "stale_sidecar":
        payload = json.loads(path.read_text())
        payload["raw_artifacts"][0]["sha256"] = "0" * 64
        path.write_text(json.dumps(payload))
    elif defect == "missing_sidecar":
        path.unlink()
    elif defect == "duplicate_sidecar_key":
        path.write_text('{"run":{},' + path.read_text()[1:])
    elif defect == "duplicate_row_key":
        raw_path = Path(entries[-1]["episodes_path"])
        raw_path.write_text('{"seed":999,' + raw_path.read_text()[1:])
        payload = json.loads(path.read_text())
        payload["raw_artifacts"][0]["sha256"] = hashlib.sha256(raw_path.read_bytes()).hexdigest()
        path.write_text(json.dumps(payload))
    before = {path: path.read_bytes() for path in tmp_path.iterdir()}
    with pytest.raises(ValueError, match="paired scenario/seed|sidecar|duplicate JSON key"):
        enrich_campaign_v2(
            entries, fixture_spec(), tmp_path / "reports", repo_root=tmp_path, bootstrap_samples=2
        )
    assert all(path.read_bytes() == content for path, content in before.items())
    assert not list(tmp_path.glob(".*.snqi-v2.tmp"))


def test_offline_execution_map_rejects_duplicate_planner_key(tmp_path):
    import argparse

    from scripts.tools.analyze_snqi_contract import _v2_execution_declarations

    path = tmp_path / "execution.json"
    path.write_text('{"episodes.jsonl":{"key":"arm","algo":"goal","algo":"guarded_ppo"}}')
    with pytest.raises(ValueError, match="duplicate JSON key: algo"):
        _v2_execution_declarations(argparse.Namespace(execution_map=path))


def test_historical_v2_anchors_reject_corrected_physical_metrics():
    """A frozen legacy spec must fail on v2 definitions before normalizing J/T."""
    values = metrics(metric_schema_version="robot-sf-metrics.v2")
    with pytest.raises(ValueError, match="incompatible metric definitions"):
        normalize_snqi_v2_terms(
            values, replace(fixture_spec(), metric_schema_version="robot-sf-metrics.v1")
        )


def test_snqifix_candidate_drops_legacy_snqi():
    """Real candidate and calibration bytes must not send v1 anchors to v2 rows."""
    for path in (
        ROOT
        / "configs/benchmarks/paper_experiment_matrix_v2_h600_s30_benchmark_data_v0_0_8_candidate_authored.yaml",
        ASSETS / "calibration.dev1001_1002_scheduled_acquisition.yaml",
    ):
        config = yaml.safe_load(path.read_bytes())
        assert config.get("snqi_weights") is None
        assert config.get("snqi_baseline") is None
        assert config["snqi_contract"]["enabled"] is False


@pytest.mark.parametrize(
    "budget,scenario",
    [
        (600, "francis2023_pedestrian_overtaking"),
        (650, "classic_station_platform_medium"),
        (700, "classic_realworld_double_bottleneck_high"),
    ],
)
def test_snqifix_scheduled_rows_and_schema_survive_compaction(budget, scenario):
    """Mixed authored budgets remain valid and retain their physical metric meaning."""
    from robot_sf.benchmark.snqi.v2_calibration import _compact_calibration_record

    rows, _ = calibration_records()
    row = rows[0]
    row.update(
        seed=1001, scenario_id=scenario, horizon=budget, metric_schema_version="robot-sf-metrics.v2"
    )
    row["scenario_params"]["run_horizon"] = budget
    row["metrics"]["metric_schema_version"] = "robot-sf-metrics.v2"
    row["metrics"]["metric_definitions_sha256"] = DEFINITIONS_SHA256
    compact = _compact_calibration_record(row, "arm0")
    assert compact["metrics"]["robot_force_invalid_present_samples"] == 0
    assert compact["metrics"]["robot_force_pp_equiv_invalid_present_samples"] == 0
    assert compact["horizon"] == budget
    assert compact["metrics"]["metric_schema_version"] == "robot-sf-metrics.v2"
    assert compact["metrics"]["metric_definitions_sha256"] == DEFINITIONS_SHA256


def test_snqifix_compaction_preserves_v2_at_h600():
    from robot_sf.benchmark.snqi.v2_calibration import _compact_calibration_record

    rows, _ = calibration_records()
    row = rows[0]
    row.update(seed=1001, metric_schema_version="robot-sf-metrics.v2")
    row["metrics"]["metric_schema_version"] = "robot-sf-metrics.v2"
    row["metrics"]["metric_definitions_sha256"] = DEFINITIONS_SHA256
    assert (
        _compact_calibration_record(row, "arm0", expected_horizon=600)["metrics"][
            "metric_schema_version"
        ]
        == "robot-sf-metrics.v2"
    )


def test_snqifix_campaign_loader_refuses_historical_anchors(spec_files, tmp_path):
    """Valid frozen v1 anchors cannot be loaded into the current v2 campaign."""
    from robot_sf.benchmark.camera_ready._config import _load_snqi_v2_config

    weights, anchors, family = spec_files
    document = json.loads(anchors.read_text())
    document["metric_schema_version"] = "robot-sf-metrics.v1"
    document.pop("metric_definitions_sha256")
    anchors.write_text(json.dumps(document))
    with pytest.raises(ValueError, match="incompatible metric definitions"):
        _load_snqi_v2_config(
            {
                "weights_path": str(weights),
                "anchors_path": str(anchors),
                "family_path": str(family),
            },
            tmp_path / "campaign.yaml",
        )


def test_snqifix_complete_mixed_budget_dev_grid():
    """End-to-end derivation binds 1,344 dev rows to an independent schedule."""
    from robot_sf.benchmark.snqi.v2_calibration import (
        CalibrationGrid,
        _candidate_calibration_horizons,
        derive_calibration_anchors,
    )

    rows, kwargs = calibration_records()
    budgets = _candidate_calibration_horizons()
    names = sorted(budgets)
    for row in rows:
        row["scenario_id"] = names[int(row["scenario_id"].removeprefix("scenario"))]
        row["seed"] += 900
        row["horizon"] = budgets[row["scenario_id"]]
        row["scenario_params"]["run_horizon"] = row["horizon"]
        row["metric_schema_version"] = "robot-sf-metrics.v2"
        row["metrics"]["metric_schema_version"] = "robot-sf-metrics.v2"
        row["metrics"]["metric_definitions_sha256"] = DEFINITIONS_SHA256
    kwargs["scenarios"] = names
    kwargs.pop("grid", None)
    result = derive_calibration_anchors(rows, **kwargs, grid=CalibrationGrid(budgets, (1001, 1002)))
    assert result["calibration"]["seeds"] == [1001, 1002]
    assert result["calibration"]["episode_count"] == 1344
    assert result["status"] == "derived_pending_custody"
    assert result["metric_schema_version"] == "robot-sf-metrics.v2"
    assert result["anchors"]["J"]["upper"] == 2
    assert result["anchors"]["K"]["upper"] == 4
    # A matching pair of row claims cannot override the independent budget.
    rows[0]["horizon"] = rows[0]["scenario_params"]["run_horizon"] = 600
    with pytest.raises(ValueError, match="scheduled budget"):
        derive_calibration_anchors(rows, **kwargs, grid=CalibrationGrid(budgets, (1001, 1002)))


def test_snqifix_scalar_mismatch_remains_refused():
    """The existing scorer's schema fence remains closed after campaign changes."""
    values = metrics(metric_schema_version="robot-sf-metrics.v2")
    with pytest.raises(ValueError, match="incompatible metric definitions"):
        compute_snqi(
            values,
            {},
            json.loads(
                (ROOT / "configs/benchmarks/snqi_baseline_camera_ready_v3.json").read_bytes()
            ),
        )


@pytest.mark.parametrize("calibration_archive", [{"scheduled": True}], indirect=True)
def test_snqifix_freeze_mixed_budgets_and_dev_split(
    tmp_path, monkeypatch, calibration_archive, spec_files
):
    """Exercise the actual row/sidecar budget binding and frozen schema loader."""
    from robot_sf.benchmark.result_provenance import manifest_path_for_result_jsonl
    from robot_sf.benchmark.snqi import v2_calibration

    config, _, kwargs = calibration_archive
    # Programmatic archive fixture; YAML/source-byte admission has separate coverage.
    monkeypatch.setattr(v2_calibration, "_validated_calibration_config", lambda cfg: cfg)
    output = tmp_path / "mixed-anchors.json"
    result = v2_calibration.freeze_campaign_anchors(tmp_path, output, campaign_config=config)
    assert result["calibration"]["seeds"] == [1001, 1002]
    assert result["calibration"]["episode_count"] == 1344
    assert set(result["calibration"]["scenario_horizons"].values()) == {400, 500, 600, 650, 700}
    assert result["metric_schema_version"] == "robot-sf-metrics.v2"
    spec = load_snqi_v2_spec(
        spec_files[0],
        output,
        spec_files[2],
        expected_metric_schema_version="robot-sf-metrics.v2",
        evaluation_scenario_horizons=result["calibration"]["scenario_horizons"],
    )
    assert spec.calibration_seeds == (1001, 1002)
    assert spec.upper_anchors["J"] == 2
    path = tmp_path / "runs" / f"{kwargs['arms'][0]}__differential_drive" / "episodes.jsonl"
    sidecar = manifest_path_for_result_jsonl(path)
    document = json.loads(sidecar.read_bytes())
    document["rows"][0]["simulator_settings"]["horizon"] = 600
    sidecar.write_text(json.dumps(document))
    with pytest.raises(ValueError, match="sidecar row binding mismatch"):
        v2_calibration.freeze_campaign_anchors(tmp_path, output, campaign_config=config)


@pytest.mark.parametrize("seed", [101, 102, 1001, 1003, 1030])
def test_snqifix2_rejects_development_evaluation_seeds(seed):
    """The whole development band stays excluded even beyond fitted seeds."""
    with pytest.raises(ValueError, match="calibration|development"):
        replace(fixture_spec(), calibration_seeds=(1001, 1002)).validate_evaluation_seeds([seed])


def test_snqifix2_loader_requires_explicit_metric_schema(spec_files):
    """Omitting schema identity cannot silently admit legacy anchor definitions."""
    document = anchor_document()
    document.pop("metric_schema_version", None)
    from robot_sf.evidence.writers import write_json

    write_json(spec_files[1], document)
    with pytest.raises(ValueError, match="metric_schema_version"):
        load_snqi_v2_spec(
            *spec_files, evaluation_scenario_horizons={f"synthetic-{i}": 600 for i in range(48)}
        )


def test_snqifix2_calibration_rejects_missing_schedule(monkeypatch):
    """An unscheduled 600-step row must never obtain an implicit budget."""
    from robot_sf.benchmark.snqi import v2_calibration

    rows, kwargs = calibration_records()
    kwargs.pop("grid", None)
    monkeypatch.setattr(v2_calibration, "_candidate_calibration_horizons", lambda: {})
    with pytest.raises(ValueError, match="missing.*schedule|schedule.*missing"):
        v2_calibration._validate_calibration_episode(rows[0])
    with pytest.raises(ValueError, match="missing.*schedule|schedule.*missing"):
        historical_rows = [
            {
                **row,
                "metrics": {
                    k: v for k, v in row["metrics"].items() if k != "metric_definitions_sha256"
                },
            }
            for row in rows
        ]
        for row in historical_rows:
            row["metrics"]["metric_schema_version"] = "robot-sf-metrics.v1"
        v2_calibration.derive_calibration_anchors(historical_rows, **kwargs)


def test_snqifix2_loader_rejects_budget_mismatch(spec_files):
    """Current evaluation budgets must equal the independently recorded fit budgets."""
    document = anchor_document()
    document["calibration"]["scenario_horizons"] = dict.fromkeys(
        document["calibration"]["scenarios"], 600
    )
    from robot_sf.evidence.writers import write_json

    write_json(spec_files[1], document)
    schedule = dict(document["calibration"]["scenario_horizons"])
    schedule["synthetic-0"] = 400
    with pytest.raises(ValueError, match="budget|schedule"):
        load_snqi_v2_spec(*spec_files, evaluation_scenario_horizons=schedule)


def test_snqifix2_diagnostics_report_per_arm_saturation(tmp_path):
    """Pooled saturation must not hide an arm whose quality terms all cap."""
    from robot_sf.benchmark.snqi.v2_reports import write_v2_reports

    result = write_v2_reports(records(), fixture_spec(), tmp_path, bootstrap_samples=2)
    diagnostics = json.loads(Path(result["snqi_v2_diagnostics_json"]).read_text())
    assert "per_arm_clipped_at_one_fraction" in diagnostics
    assert set(diagnostics["per_arm_clipped_at_one_fraction"]) == {r["algo"] for r in records()}
    family = json.loads(Path(result["snqi_v2_family_json"]).read_text())
    assert (
        family["per_arm_clipped_at_one_fraction"] == diagnostics["per_arm_clipped_at_one_fraction"]
    )


def test_snqifix2_anchor_sensitivity_flags_single_arm_tail():
    """A synthetic 14x48x2 grid exposes an arm setting the pooled K anchor."""
    from scripts.analysis.diagnose_snqi_v2_calibration import anchor_sensitivity

    rows, _ = calibration_records()
    for row in rows:
        row["seed"] += 900
        row["metrics"]["curvature_mean"] = 100 if row["planner_key"] == "arm0" else 1
    result = anchor_sensitivity(
        rows,
        replace(
            fixture_spec(),
            upper_anchors={"T": 3, "N": 0.25, "F": 30, "J": 2, "K": 100},
            diagnostic=True,
        ),
    )
    assert len(rows) == 1344
    assert result["full_p95"]["K"] == 100
    tail = result["leave_one_arm_out"]["arm0"]
    assert tail["p95"]["K"] == 1
    assert tail["relative_change"]["K"] == -0.99
    assert tail["sets_anchor"]["K"] is True
    assert result["leave_one_arm_out"]["arm1"]["sets_anchor"]["K"] is False
    assert len(tail["ranking"]) == 14
    assert len(result["leave_one_scenario_out"]) == 48
    assert set(result["per_seed"]) == {"1001", "1002"}
    assert set(result["per_seed_pair"]) == {"1001-1002"}
    rows[0]["seed"] = 1003
    with pytest.raises(ValueError, match="1001/1002 only"):
        anchor_sensitivity(rows, fixture_spec())


def test_snqifix2_force_clipping_does_not_hide_raw_redundancy():
    """Raw fractions correlate perfectly while clipping hides the upper tail."""
    from scripts.analysis.diagnose_snqi_v2_calibration import force_saturation_diagnostics

    rows = [
        {
            **records()[0],
            "planner_key": "witness",
            "steps": 100,
            "metrics": metrics(near_misses=index, robot_force_impulse_total=index),
        }
        for index in range(1, 101)
    ]
    result = force_saturation_diagnostics(
        rows, replace(fixture_spec(), upper_anchors={"T": 3, "N": 0.25, "F": 100, "J": 2, "K": 4})
    )
    assert result["rho_raw_F_raw_N_fraction"] == pytest.approx(1)
    assert result["rho_normalised_F_clipped_N"] == pytest.approx(0.749036785218564)
    assert result["per_arm_clipped_at_one_fraction"]["witness"]["N"] == 0.76


@pytest.mark.heldout_seed_ok(reason="Static seed-list commitment equality; no episode execution")
def test_snqifix2_sealed_seed_commitment_validation():
    """The static companion digest and programmatic commitment must fail closed."""
    from robot_sf.benchmark.snqi.evaluation_seeds import (
        SEALED_EVALUATION_SEEDS,
        SEALED_EVALUATION_SEEDS_SHA256,
    )

    assert (
        SEALED_EVALUATION_SEEDS_SHA256
        == "eec33b8cc07b82685aa6ab7c22e97fb396472f3f9443c309c4d27480b2cdd1d6"
    )
    spec = replace(fixture_spec(), calibration_seeds=(1001, 1002))
    spec.validate_evaluation_commitment(SEALED_EVALUATION_SEEDS)
    with pytest.raises(ValueError, match="sealed commitment"):
        spec.validate_evaluation_commitment(SEALED_EVALUATION_SEEDS[:-1])


@pytest.mark.parametrize("definitions_bound", [True, False])
@pytest.mark.parametrize("calibration_archive", [{"scheduled": True}], indirect=True)
def test_snqifix2_protocol_diagnostic_holds_seed_1003_apart(
    tmp_path, monkeypatch, calibration_archive, definitions_bound
):
    """A seed-1003 K tail cannot leak into the fitted calibration anchor."""
    from copy import deepcopy

    from scripts.analysis import diagnose_snqi_v2_calibration as diagnostic

    cfg, rows, _ = calibration_archive
    budgets = {row["scenario_id"]: row["horizon"] for row in rows}
    monkeypatch.setattr(diagnostic, "_candidate_calibration_horizons", lambda: budgets)
    for path in (tmp_path / "runs").glob("*/episodes.jsonl"):
        raw = [json.loads(line) for line in path.read_text().splitlines()]
        for row in raw:
            row["metrics"].update(collisions=0, comfort_exposure=0)
            if not definitions_bound:
                row["metrics"].pop("metric_definitions_sha256")
        held = [deepcopy(row) for row in raw if row["seed"] == 1001]
        for row in held:
            row["seed"] = 1003
            row["metrics"]["curvature_mean"] = 1000
        from robot_sf.evidence.writers import write_review_sidecar

        path.write_text("".join(json.dumps(row) + "\n" for row in raw + held))
        write_review_sidecar(path)
    report = diagnostic.diagnose(tmp_path)
    assert cfg.seed_policy.seeds == (1001, 1002)
    assert report["anchors"]["calibration"]["seeds"] == [1001, 1002]
    assert report["anchors"]["calibration"]["episode_count"] == 1344
    assert report["anchors"]["anchors"]["K"]["upper"] == 4
    assert report["held_apart_development"]["episode_count"] == 672
    assert "fitted and scored on the same data" in report["ranking_label"]
    assert "anchor_sensitivity" in report and "force_saturation" in report


def test_snqifix2_loader_rejects_changed_sealed_commitment(spec_files):
    """Frozen anchor bytes cannot substitute a different evaluation seed commitment."""
    document = anchor_document()
    document["evaluation_seeds_sha256"] = "f" * 64
    from robot_sf.evidence.writers import write_json

    write_json(spec_files[1], document)
    with pytest.raises(ValueError, match="sealed commitment"):
        load_snqi_v2_spec(
            *spec_files, evaluation_scenario_horizons={f"synthetic-{i}": 600 for i in range(48)}
        )


def test_snqifix2_release_receipt_binds_sealed_seed_list(tmp_path):
    """Static release preparation records the exact seal and refuses a dev substitution."""
    from robot_sf.benchmark.camera_ready._config_types import CampaignConfig, SeedPolicy
    from robot_sf.benchmark.snqi.evaluation_seeds import SEALED_EVALUATION_SEEDS
    from scripts.tools.run_benchmark_release import _snqi_v2_evaluation_seed_receipt

    matrix = tmp_path / "scenarios.yaml"
    matrix.write_text(
        "- name: static-only\n  map_file: "
        + str(ROOT / "maps/svg_maps/classic_crossing.svg")
        + "\n"
    )
    from robot_sf.evidence.writers import write_review_sidecar

    write_review_sidecar(matrix)
    cfg = CampaignConfig(
        "static-seed-receipt",
        matrix,
        (),
        seed_policy=SeedPolicy(mode="fixed-list", seeds=SEALED_EVALUATION_SEEDS),
        snqi_v2_spec=replace(fixture_spec(), calibration_seeds=(1001, 1002)),
    )
    assert _snqi_v2_evaluation_seed_receipt(cfg) == {
        "snqi_v2_evaluation_seeds_sha256": "eec33b8cc07b82685aa6ab7c22e97fb396472f3f9443c309c4d27480b2cdd1d6"
    }
    assert (
        cfg.snqi_v2_spec.provenance()["snqi_v2_evaluation_seeds_sha256"]
        == "eec33b8cc07b82685aa6ab7c22e97fb396472f3f9443c309c4d27480b2cdd1d6"
    )
    with pytest.raises(ValueError, match="calibration/development"):
        _snqi_v2_evaluation_seed_receipt(
            replace(cfg, seed_policy=SeedPolicy(mode="fixed-list", seeds=(1003,)))
        )


def test_snqifix2_default_loader_refuses_changed_recorded_budget(spec_files):
    """A self-declared changed fit budget cannot override the evaluation schedule."""
    from robot_sf.evidence.writers import write_json

    document = anchor_document()
    document["calibration"]["scenario_horizons"]["synthetic-0"] = 400
    write_json(spec_files[1], document)
    with pytest.raises(ValueError, match="budget|schedule"):
        load_snqi_v2_spec(
            *spec_files, evaluation_scenario_horizons={f"synthetic-{i}": 600 for i in range(48)}
        )


def test_snqifix2_release_seed_commitment_cannot_be_overridden():
    """Even programmatic release specs cannot replace the author-approved seal."""
    from robot_sf.benchmark.snqi.evaluation_seeds import evaluation_seeds_sha256

    substituted = (201, 202)
    spec = replace(fixture_spec(), evaluation_seeds_sha256=evaluation_seeds_sha256(substituted))
    with pytest.raises(ValueError, match="sealed commitment"):
        spec.validate_evaluation_commitment(substituted)


@pytest.mark.parametrize("definitions_bound", [True])
def test_snqirefresh_campaign_loader_validates_v2_anchor_schedule(
    spec_files, tmp_path, definitions_bound
):
    """Real acquisition YAML must bind current-schema anchors to its authored budgets."""
    from robot_sf.benchmark.camera_ready._config import load_campaign_config
    from robot_sf.evidence.writers import write_json

    document = anchor_document()
    document["metric_schema_version"] = "robot-sf-metrics.v2"
    if definitions_bound:
        document["metric_definitions_sha256"] = DEFINITIONS_SHA256
    write_json(spec_files[1], document)
    rows = [
        {"name": name, "simulation_config": {"max_episode_steps": 600}}
        for name in document["calibration"]["scenarios"]
    ]
    matrix = tmp_path / "matrix.yaml"
    matrix.write_text(yaml.safe_dump(rows))
    acquisition = tmp_path / "acquisition.yaml"
    acquisition.write_text(
        yaml.safe_dump(
            {
                "name": "static-schema-and-budget-binding",
                "scenario_matrix": str(matrix),
                "horizon": 600,
                "seed_policy": {"mode": "fixed-list", "seeds": [1001]},
                "planners": [{"key": "goal", "algo": "goal", "planner_group": "core"}],
                "snqi_v2_spec": dict(
                    zip(
                        ("weights_path", "anchors_path", "family_path"),
                        map(str, spec_files),
                        strict=True,
                    )
                ),
            }
        )
    )
    config = load_campaign_config(acquisition)
    assert config.snqi_v2_spec.metric_schema_version == "robot-sf-metrics.v2"
    if definitions_bound:
        assert config.snqi_v2_spec.provenance()["metric_definitions_sha256"] == DEFINITIONS_SHA256
    assert len(config.snqi_v2_spec.scenario_horizons) == 48
    rows[0]["simulation_config"]["max_episode_steps"] = 700
    matrix.write_text(yaml.safe_dump(rows))
    with pytest.raises(ValueError, match="budget|schedule"):
        load_campaign_config(acquisition)


def test_snqirefresh_manifest_refuses_uncommitted_evaluation_split(tmp_path):
    """Manifest construction must enforce the seal after checking development overlap."""
    from robot_sf.benchmark.camera_ready._preflight import _build_campaign_manifest_payload
    from robot_sf.benchmark.camera_ready_campaign import CampaignConfig, SeedPolicy

    spec = replace(fixture_spec(), hashes={"anchors": "a" * 64})
    config = CampaignConfig(
        "static-manifest-refusal",
        tmp_path / "matrix.yaml",
        (),
        seed_policy=SeedPolicy(mode="fixed-list", seeds=(201, 202)),
        snqi_v2_spec=spec,
    )
    with pytest.raises(ValueError, match="sealed commitment"):
        _build_campaign_manifest_payload(
            config,
            campaign_id="static-refusal",
            created_at_utc="2026-10-02T00:00:00Z",
            metadata={
                "resolved_seeds": [201, 202],
                "scenario_hash": "b" * 64,
                "git_meta": {"commit": "c" * 40},
                "config_hash": "d" * 64,
                "scenario_horizons_summary": {},
                "noise_spec": {},
                "noise_hash": None,
            },
            invoked_command=None,
            route_clearance_warnings=[],
            route_clearance_warning_summary={},
            amv_summary={},
            comparability_summary=None,
            comparability_mapping_path=None,
            planner_entries=[],
            artifact_block={},
            tuning_ledger={
                "schema_version": "test",
                "record_schema_version": "test",
                "ledger_sha256": "e" * 64,
                "records": [],
                "summary": {},
                "policy": {},
            },
            tuning_ledger_path=tmp_path / "ledger.json",
        )


@pytest.mark.parametrize("diagnostic", [False, True])
def test_snqirefresh_enrichment_refuses_wrong_split_before_replacing_bytes(tmp_path, diagnostic):
    """A wrong release seal or non-dev diagnostic row cannot replace custody inputs."""
    entries, before = [], {}
    for planner in ("a", "b"):
        path = tmp_path / f"{planner}.jsonl"
        write_campaign_arm(path, [row for row in records() if row["algo"] == planner])
        entries.append({"status": "ok", "planner": {"key": planner}, "episodes_path": str(path)})
        before[path] = path.read_bytes()
    spec = replace(fixture_spec(), hashes={"anchors": "a" * 64}, diagnostic=diagnostic)
    message = "diagnostics require development" if diagnostic else "sealed commitment"
    with pytest.raises(ValueError, match=message):
        enrich_campaign_v2(
            entries, spec, tmp_path / "reports", repo_root=tmp_path, bootstrap_samples=2
        )
    assert all(path.read_bytes() == original for path, original in before.items())
    assert not list(tmp_path.glob("*.snqi-v2.*"))


@pytest.mark.parametrize(
    "arm",
    [
        "scenario_adaptive_hybrid_orca_v2_bottleneck_yield_v4",
        "scenario_adaptive_hybrid_orca_v2_collision_guard_v4",
    ],
)
@pytest.mark.parametrize("defect", [None, "wrong_cell", "missing_declaration"])
def test_d083_snqi_enrichment_retains_declared_scenario_algorithm_routes(tmp_path, arm, defect):
    """Score the reviewed ORCA branch without accepting undeclared algorithm swaps."""
    from robot_sf.evidence.writers import write_review_sidecar

    authored = yaml.safe_load(
        (
            ROOT
            / "configs/benchmarks/paper_experiment_matrix_v2_h600_s30_benchmark_data_v0_0_8_candidate_authored.yaml"
        ).read_bytes()
    )
    configured = next(p for p in authored["planners"] if p["key"] == arm)
    source = yaml.safe_load((ROOT / configured["algo_config"]).read_bytes())
    assert source["scenario_algo_overrides"]["francis2023_leave_group"]["algo"] == "orca"
    rows = [
        {
            "algo": "orca" if scenario == "francis2023_leave_group" else configured["algo"],
            "scenario_id": scenario,
            "seed": seed,
            "steps": 100,
            "metrics": metrics(),
        }
        for scenario in ("classic_bottleneck_low", "francis2023_leave_group")
        for seed in (1001, 1002)
    ]
    if defect == "wrong_cell":
        rows[1]["algo"] = "orca"
    path = tmp_path / "episodes.jsonl"
    written = write_campaign_arm(
        path,
        rows,
        algo_config_path=(
            ROOT / configured["algo_config"] if defect != "missing_declaration" else None
        ),
    )
    write_review_sidecar(path, repo_root=tmp_path)
    entry = {
        "status": "ok",
        "planner": {
            "key": arm,
            "algo": configured["algo"],
            "kinematics": "differential_drive",
            **(
                {"algo_config_path": configured["algo_config"]}
                if defect != "missing_declaration"
                else {}
            ),
        },
        "episodes_path": str(path),
    }
    original = path.read_bytes()
    if defect:
        with pytest.raises(ValueError, match="algorithm"):
            enrich_campaign_v2(
                [entry],
                replace(fixture_spec(), diagnostic=True),
                tmp_path / "reports",
                repo_root=ROOT,
                bootstrap_samples=2,
            )
        assert path.read_bytes() == original
        assert not list(tmp_path.glob(".*.snqi-v2.tmp"))
        return
    artifacts = enrich_campaign_v2(
        [entry],
        replace(fixture_spec(), diagnostic=True),
        tmp_path / "reports",
        repo_root=ROOT,
        bootstrap_samples=2,
    )
    enriched = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(enriched) == 4
    assert [row["algo"] for row in enriched] == [row["algo"] for row in written]
    assert all(row["planner_key"] == arm for row in enriched)
    assert all(
        row["metrics"]["snqi_v2"] == score_episode(row, fixture_spec())["metrics"]["snqi_v2"]
        for row in enriched
    )
    family = json.loads(Path(artifacts["snqi_v2_family_json"]).read_bytes())
    assert [row["planner"] for row in family["declared_ranking"]] == [f"{arm}::differential_drive"]


@pytest.mark.parametrize(
    "path_kind", ["absolute", "traversal", "symlink", "non_string", "sidecar_mismatch"]
)
def test_scenario_routes_refuse_untrusted_config_paths(tmp_path, path_kind):
    """A forged route file cannot authorize the wrong-cell algorithm via path escape."""
    from robot_sf.evidence.writers import write_text

    repo = tmp_path / "repo"
    repo.mkdir()
    # Use the tracked D-083 recipe, rather than assuming its file basename.
    authored = yaml.safe_load(
        (
            ROOT
            / "configs/benchmarks/paper_experiment_matrix_v2_h600_s30_benchmark_data_v0_0_8_candidate_authored.yaml"
        ).read_bytes()
    )
    planner = next(
        p
        for p in authored["planners"]
        if p["key"] == "scenario_adaptive_hybrid_orca_v2_bottleneck_yield_v4"
    )
    actual = ROOT / planner["algo_config"]
    declared_config = repo / "trusted.yaml"
    write_text(declared_config, "# AI-GENERATED NEEDS-REVIEW\n" + actual.read_text())
    forged_payload = yaml.safe_load(actual.read_bytes())
    forged_payload["scenario_algo_overrides"]["classic_bottleneck_low"] = {"algo": "orca"}
    forged = tmp_path / "forged.yaml"
    write_text(forged, "# AI-GENERATED NEEDS-REVIEW\n" + yaml.safe_dump(forged_payload))
    if path_kind == "absolute":
        raw_path = str(forged)
    elif path_kind == "traversal":
        raw_path = "../forged.yaml"
    elif path_kind == "symlink":
        (repo / "linked.yaml").symlink_to(forged)
        raw_path = "linked.yaml"
    elif path_kind == "non_string":
        raw_path = 1001
    else:
        write_text(repo / "forged.yaml", forged.read_text())
        raw_path = "forged.yaml"
    rows = [
        {"algo": algo, "scenario_id": scenario, "seed": seed, "steps": 100, "metrics": metrics()}
        for scenario, seed, algo in (
            ("classic_bottleneck_medium", 1001, planner["algo"]),
            ("classic_bottleneck_low", 1001, "orca"),
            ("classic_bottleneck_medium", 1002, planner["algo"]),
            ("classic_bottleneck_low", 1002, "orca"),
        )
    ]
    path = repo / "episodes.jsonl"
    write_campaign_arm(path, rows, algo_config_path=declared_config)
    entry = {
        "status": "ok",
        "episodes_path": str(path),
        "planner": {"key": planner["key"], "algo": planner["algo"], "algo_config_path": raw_path},
    }
    original = path.read_bytes()
    from robot_sf.benchmark.result_provenance import manifest_path_for_result_jsonl

    sidecar = manifest_path_for_result_jsonl(path)
    original_sidecar = sidecar.read_bytes()
    with pytest.raises(ValueError, match="algo_config_path|producer.*config"):
        enrich_campaign_v2(
            [entry],
            replace(fixture_spec(), diagnostic=True),
            repo / "reports",
            repo_root=repo,
            bootstrap_samples=2,
        )
    assert path.read_bytes() == original
    assert sidecar.read_bytes() == original_sidecar
    assert not list(repo.glob(".*.snqi-v2.tmp"))


# Canonical definitions plus force contracts; pinned independently of the digest helper.
DEFINITIONS_SHA256 = "48a948687c2de3ae7eaa9ccd5939ca0bd796d3bcad388ee887f62bea470273a4"


def _digest_bound_files(spec_files):
    """Declare current synthetic anchors without changing any checked-in asset."""
    document = json.loads(spec_files[1].read_text())
    document["metric_schema_version"] = "robot-sf-metrics.v2"
    document["metric_definitions_sha256"] = DEFINITIONS_SHA256
    spec_files[1].write_text(json.dumps(document))
    return document["calibration"]["scenario_horizons"]


@pytest.mark.parametrize("digest", ["0" * 64, None, "", 123])
def test_load_snqi_v2_spec_rejects_stale_definitions_digest(spec_files, digest):
    """A present digest cannot silently opt out or retain the same schema label."""
    document = json.loads(spec_files[1].read_text())
    document["metric_definitions_sha256"] = digest
    spec_files[1].write_text(json.dumps(document))
    with pytest.raises(ValueError, match="definitions digest"):
        load_snqi_v2_spec(
            *spec_files, evaluation_scenario_horizons={f"synthetic-{i}": 600 for i in range(48)}
        )


@pytest.mark.parametrize("digest", ["0" * 64, None])
def test_digest_bound_scoring_refuses_changed_or_absent_row_definitions(spec_files, digest):
    """The real scoring path must check meanings independently of the schema label."""
    horizons = _digest_bound_files(spec_files)
    spec = load_snqi_v2_spec(*spec_files, evaluation_scenario_horizons=horizons)
    values = metrics(metric_schema_version="robot-sf-metrics.v2")
    values["metric_definitions_sha256"] = DEFINITIONS_SHA256
    assert compute_snqi_v2(values, spec) == pytest.approx(1.0)
    values["metric_definitions_sha256"] = digest
    with pytest.raises(ValueError, match="definitions digest"):
        compute_snqi_v2(values, spec)


def test_unrecognized_anchor_cannot_omit_definitions_digest(spec_files):
    """New assets cannot borrow the frozen historical compatibility path."""
    document = json.loads(spec_files[1].read_text())
    document["metric_schema_version"] = "robot-sf-metrics.v2"
    document.pop("metric_definitions_sha256")
    spec_files[1].write_text(json.dumps(document))
    with pytest.raises(ValueError, match="missing definitions digest"):
        load_snqi_v2_spec(
            *spec_files, evaluation_scenario_horizons={f"synthetic-{i}": 600 for i in range(48)}
        )


def test_digest_bound_loader_requires_independent_schedule(spec_files):
    """New campaigns cannot silently borrow the 0.0.8 authored schedule."""
    _digest_bound_files(spec_files)
    with pytest.raises(ValueError, match="explicit evaluation budget schedule"):
        load_snqi_v2_spec(*spec_files)


@pytest.mark.parametrize("identity", [None, "e" * 16])
def test_anchor_loader_refuses_config_identity_hash_mismatch(spec_files, identity):
    """The short campaign identity must actually name the hash-bound input bytes."""
    document = json.loads(spec_files[1].read_text())
    document["calibration"]["campaign_config_identity"] = identity
    spec_files[1].write_text(json.dumps(document))
    with pytest.raises(ValueError, match="campaign_config_identity"):
        load_snqi_v2_spec(
            *spec_files, evaluation_scenario_horizons={f"synthetic-{i}": 600 for i in range(48)}
        )


def test_calibration_digest_binds_verified_row_definitions_and_refuses_mixed_inputs():
    """Derivation must bind producer meanings without upgrading unmarked historical rows."""
    from robot_sf.benchmark.snqi.v2_calibration import derive_calibration_anchors

    rows, kwargs = calibration_records()
    for row in rows:
        row["metrics"]["metric_schema_version"] = "robot-sf-metrics.v2"
        row["metrics"]["metric_definitions_sha256"] = DEFINITIONS_SHA256
    document = derive_calibration_anchors(rows, **kwargs)
    assert document["metric_definitions_sha256"] == DEFINITIONS_SHA256
    rows[-1]["metrics"].pop("metric_definitions_sha256")
    with pytest.raises(ValueError, match="definitions digest"):
        derive_calibration_anchors(rows, **kwargs)


def test_new_calibration_defaults_use_development_split():
    """Omitting the split selects current development seeds rather than 101/102."""
    from robot_sf.benchmark.snqi.v2_calibration import CalibrationGrid

    assert CalibrationGrid({"synthetic": 4}).seeds == (1001, 1002)


def test_planner_summary_preserves_escaped_pipe_when_legacy_score_excluded():
    """Removing a score column must preserve the later cells and escaped planner name."""
    from robot_sf.benchmark.camera_ready._reporting import _write_planner_summary_table

    lines = []
    _write_planner_summary_table(
        lines, [{"planner_key": "left|right", "projection_rate": 0.125, "infeasible_rate": 0.25}]
    )
    assert "left\\|right" in lines[-1]
    assert lines[-1].endswith(" | 0.125 | 0.25 |")
    assert "snqi" not in lines[0]


def test_definitions_digest_fixed_trace_canary(spec_files):
    """Pin producer meanings to a hand-calculated trace with no simulator or random seed."""
    import numpy as np

    from robot_sf.benchmark.metrics import EpisodeData, compute_all_metrics

    pos = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [2.0, 1.0]])
    metadata = _force_metadata()
    data = EpisodeData(
        pos,
        np.zeros_like(pos),
        np.array([[0.0, 0.0], [1.0, 0.0], [3.0, 0.0], [100.0, 0.0]]),
        pos[:, None, :] + np.array([0.6, 0.0]),
        np.zeros((4, 1, 2)),
        pos[-1],
        0.5,
        reached_goal_step=3,
        robot_radius=0.2,
        ped_radius=0.2,
        robot_ped_forces=np.tile([[[3.0, 4.0]]], (4, 1, 1)),
        robot_force_config={
            key: value for key, value in metadata.items() if key.startswith("prf_")
        },
        social_force_config=metadata["social_force_config"],
    )
    values = compute_all_metrics(data, horizon=5, shortest_path_len=2.0, robot_max_speed=2.0)
    assert values["jerk_mean"] == 3.0  # First two differences: 2 and 4 m/s^3.
    assert values["curvature_mean"] == pytest.approx(np.pi / 3)
    assert values["near_misses"] == 4
    assert values["robot_force_impulse_total"] == 10.0  # 4 samples * 5 m/s^2 * 0.5 s.
    assert values["time_to_goal_ideal_ratio"] == 2.0
    assert values["metric_definitions_sha256"] == DEFINITIONS_SHA256
    horizons = _digest_bound_files(spec_files)
    spec = load_snqi_v2_spec(*spec_files, evaluation_scenario_horizons=horizons)
    values["executed_steps"] = 4
    terms = normalize_snqi_v2_terms(values, spec)
    assert terms == pytest.approx(
        {"S": 1.0, "C": 0.0, "T": 0.5, "N": 1.0, "F": 1.0, "J": 1.0, "K": np.pi / 12}
    )
    assert compute_snqi_v2(values, spec) == pytest.approx(0.275 - np.pi / 120)


@pytest.mark.parametrize(
    "directory", ["2026-10-04_freeze008_calibration", "2026-10-04_freeze008_f2_calibration"]
)
def test_frozen_008_assets_use_definitions_digest_absent_path(directory):
    """Load actual frozen anchors byte-for-byte; their procedural binding stays explicit."""
    anchor = ROOT / "docs/context/evidence" / directory / "anchors.v2.0.acquired.json"
    raw = anchor.read_bytes()
    document = json.loads(raw)
    assert "metric_definitions_sha256" not in document
    spec = load_snqi_v2_spec(
        ASSETS / "weights.v2.0.json",
        anchor,
        ASSETS / "family.v2.0.yaml",
        evaluation_scenario_horizons=document["calibration"]["scenario_horizons"],
    )
    assert spec.provenance()["snqi_v2_definitions_binding"] == "definitions-digest absent"
    assert spec.hashes["anchors"] == hashlib.sha256(raw).hexdigest()
    assert anchor.read_bytes() == raw


@pytest.mark.parametrize(
    "clearance,expected", [(-0.05, 0), (0.0, 1), (0.45, 1), (0.5, 0), (0.55, 0)]
)
def test_source_threshold_canary_near_miss(clearance, expected):
    """Independent footprint clearances pin both boundaries of the half-meter interval."""
    import numpy as np

    from robot_sf.benchmark.metrics import EpisodeData, near_misses

    data = EpisodeData(
        np.zeros((1, 2)),
        np.zeros((1, 2)),
        np.zeros((1, 2)),
        np.array([[[clearance + 0.5, 0.0]]]),
        np.zeros((1, 1, 2)),
        np.zeros(2),
        0.1,
        robot_radius=0.25,
        ped_radius=0.25,
    )
    assert near_misses(data) == expected


@pytest.mark.parametrize(
    "distance,expected", [(0.0005, 0.0), (0.001, 1.5707963267948966), (0.0015, 1.5707963267948966)]
)
def test_source_threshold_canary_curvature_displacement(distance, expected):
    """A right-angle turn only counts when both displacements reach one millimeter."""
    import numpy as np

    from robot_sf.benchmark.metrics import EpisodeData, curvature_mean

    pos = np.array([[0.0, 0.0], [distance, 0.0], [distance, distance]])
    data = EpisodeData(
        pos,
        np.zeros_like(pos),
        np.zeros_like(pos),
        np.zeros((3, 0, 2)),
        np.zeros((3, 0, 2)),
        pos[-1],
        0.1,
    )
    assert curvature_mean(data) == pytest.approx(expected)


@pytest.mark.parametrize(
    "length,expected",
    [(0.8, 1.5707963267948966), (1.0, 1.5707963267948966), (1.2, 1.3089969389957472)],
)
def test_source_threshold_canary_curvature_length_floor(length, expected):
    """Hand-calculated pi/2 over max(path length, one meter) straddles the floor."""
    import numpy as np

    from robot_sf.benchmark.metrics import EpisodeData, curvature_mean

    pos = np.array([[0.0, 0.0], [length / 2, 0.0], [length / 2, length / 2]])
    data = EpisodeData(
        pos,
        np.zeros_like(pos),
        np.zeros_like(pos),
        np.zeros((3, 0, 2)),
        np.zeros((3, 0, 2)),
        pos[-1],
        0.1,
    )
    assert curvature_mean(data) == pytest.approx(expected)


def test_current_schema_unbound_derivation_requires_historical_opt_in():
    """The real complete-grid derivation refuses silent loss of producer identity."""
    from robot_sf.benchmark.snqi.v2_calibration import derive_calibration_anchors

    rows, kwargs = calibration_records()
    for row in rows:
        row["metrics"].pop("metric_definitions_sha256")
        row["metrics"]["metric_schema_version"] = "robot-sf-metrics.v2"
    with pytest.raises(ValueError, match="requires definitions digest"):
        derive_calibration_anchors(rows, **kwargs)
    document = derive_calibration_anchors(rows, **kwargs, allow_historical_unbound=True)
    assert "metric_definitions_sha256" not in document
    assert document["status"] == "derived_pending_custody"


def test_bound_derivation_requires_explicit_grid(monkeypatch):
    """Bound producer rows must never borrow the authored historical schedule."""
    from robot_sf.benchmark.metric_definitions import metric_definitions_sha256
    from robot_sf.benchmark.snqi.v2_calibration import derive_calibration_anchors

    rows, kwargs = calibration_records()
    from robot_sf.benchmark.snqi import v2_calibration

    horizons = dict(kwargs.pop("grid").scenario_horizons)
    monkeypatch.setattr(v2_calibration, "_candidate_calibration_horizons", lambda: horizons)
    for row in rows:
        row["seed"] += 900
        row["metrics"]["metric_schema_version"] = "robot-sf-metrics.v2"
        row["metrics"]["metric_definitions_sha256"] = metric_definitions_sha256()
    with pytest.raises(ValueError, match="explicit calibration grid"):
        derive_calibration_anchors(rows, **kwargs)


@pytest.mark.parametrize(
    "directory", ["2026-10-04_freeze008_calibration", "2026-10-04_freeze008_f2_calibration"]
)
def test_historical_anchor_exemption_is_byte_pinned(directory, tmp_path):
    """A copied original loads; even harmless whitespace makes a new unbound asset."""
    anchor = ROOT / "docs/context/evidence" / directory / "anchors.v2.0.acquired.json"
    copied = tmp_path / "anchors.json"
    copied.write_bytes(anchor.read_bytes())
    paths = (ASSETS / "weights.v2.0.json", copied, ASSETS / "family.v2.0.yaml")
    spec = load_snqi_v2_spec(*paths)
    assert spec.provenance().get("metric_definitions_sha256") is None
    copied.write_bytes(copied.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="missing definitions digest"):
        load_snqi_v2_spec(*paths)


@pytest.mark.parametrize("distance,expected", [(0.20, 1), (0.25, 0), (0.30, 0)])
def test_source_threshold_canary_wall_agent_collision(distance, expected):
    """Both collision sources use strict quarter-meter center distance."""
    import numpy as np

    from robot_sf.benchmark.metrics import EpisodeData, agent_collisions, wall_collisions

    data = EpisodeData(
        np.zeros((1, 2)),
        np.zeros((1, 2)),
        np.zeros((1, 2)),
        np.zeros((1, 0, 2)),
        np.zeros((1, 0, 2)),
        np.zeros(2),
        0.1,
        obstacles=np.array([[distance, 0.0]]),
        other_agents_pos=np.array([[[distance, 0.0]]]),
    )
    assert wall_collisions(data) == expected
    assert agent_collisions(data) == expected


@pytest.mark.parametrize(
    "name,value",
    [
        ("NEAR_MISS_DIST", 0.30),
        ("COLLISION_DIST", 0.15),
        ("CURVATURE_MIN_DISPLACEMENT_M", 0.05),
        ("CURVATURE_LENGTH_FLOOR_M", 2.0),
    ],
)
def test_code_constant_change_invalidates_definitions_digest(monkeypatch, name, value):
    """A real threshold constant must affect identity without editing the prose registry."""
    from robot_sf.benchmark import constants
    from robot_sf.benchmark import metrics as metric_module
    from robot_sf.benchmark.metric_definitions import metric_definitions_sha256

    original = metric_definitions_sha256()
    owner = constants if hasattr(constants, name) else metric_module
    monkeypatch.setattr(owner, name, value)
    assert metric_definitions_sha256() != original


@pytest.mark.parametrize("schedule", ["matching", "changed", "invalid", "absent"])
def test_analyzer_bound_schedule_production_entrypoint(spec_files, tmp_path, schedule):
    """Offline reports pass independent budgets to the real asset loader and reject drift."""
    from robot_sf.benchmark.metric_definitions import metric_definitions_sha256
    from scripts.tools.analyze_snqi_contract import _analyze_v2, _parse_args

    # Setup identity from the executing producer; this test's oracle is schedule admission.
    digest = metric_definitions_sha256()
    document = json.loads(spec_files[1].read_text())
    document["metric_definitions_sha256"] = digest
    spec_files[1].write_text(json.dumps(document))
    rows = records()
    for row in rows:
        row["metrics"]["metric_definitions_sha256"] = digest
    path = tmp_path / "episodes.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    args = _parse_args(
        [
            "--score-version",
            "SNQI-v2",
            "--episodes",
            str(path),
            "--weights",
            str(spec_files[0]),
            "--anchors",
            str(spec_files[1]),
            "--family",
            str(spec_files[2]),
            "--reports-dir",
            str(tmp_path / "reports"),
        ]
    )
    args.horizons = None
    if schedule != "absent":
        horizons = {f"synthetic-{i}": 600 for i in range(48)}
        if schedule != "matching":
            horizons["synthetic-0"] = 400 if schedule == "changed" else True
        args.horizons = tmp_path / "horizons.json"
        args.horizons.write_text(json.dumps(horizons))
    if schedule == "matching":
        assert _analyze_v2(args) == 0
        report = json.loads((args.reports_dir / "snqi_v2_family.json").read_text())
        assert report["provenance"]["metric_definitions_sha256"] == digest
    else:
        reason = {
            "changed": "differs from calibration",
            "invalid": "positive-integer",
            "absent": "explicit evaluation budget schedule",
        }[schedule]
        with pytest.raises(ValueError, match=reason):
            _analyze_v2(args)
        assert not args.reports_dir.exists()
