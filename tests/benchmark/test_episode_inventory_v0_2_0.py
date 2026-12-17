"""Campaign-file loading and inventory enforcement without starting a simulation."""

from __future__ import annotations

import json
from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
from io import BytesIO
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from robot_sf.benchmark import spawn_preflight
from robot_sf.benchmark.camera_ready._config import (
    _load_campaign_scenarios,
    _resolve_seed_override,
    load_campaign_config,
)
from robot_sf.benchmark.camera_ready._preflight import prepare_campaign_preflight
from robot_sf.benchmark.camera_ready._resume_plan import build_resume_plan
from robot_sf.benchmark.camera_ready._runtime_identity import expected_runtime_identity
from robot_sf.benchmark.camera_ready.campaign import (
    _collect_subprocess_episodes,
    _resolve_campaign_runtime_dependencies,
    _run_campaign_planner_matrix,
)
from robot_sf.benchmark.camera_ready.episode_inventory import (
    build_inventory,
    staged_weight_hashes,
    write_inventory,
)
from robot_sf.benchmark.campaign.campaign_checkpoint_preflight import (
    check_campaign_arm_checkpoints_preflight,
    iter_campaign_arm_checkpoint_references,
)
from robot_sf.benchmark.scenario.scenario_schema import validate_scenario_list
from robot_sf.benchmark.utils import _config_hash
from robot_sf.models import registry
from scripts.benchmark.run_issue_9748_v4_tuning import _effective_config_hash

pytestmark = pytest.mark.new_feature_no_base(
    reason="The parent has no 0.2.0 campaign declarations or episode inventory."
)

ROOT = Path(__file__).resolve().parents[2]
BENCHMARKS = ROOT / "configs/benchmarks"
STEM = "paper_experiment_matrix_v2_h600_s30_benchmark_data_v0_2_0"
RELEASE_CAMPAIGN_SIZES = {
    "main": 57,
    "speed_spread": 57,
    "density_high": 57,
    "legacy_plant": 48,
    "legacy_planner_caps": 57,
    "ped_radius_025": 57,
    "ped_radius_030": 57,
    "radius_030": 57,
    "radius_040": 57,
    "radius_045": 57,
    "obs_noise_010": 57,
    "latency_200ms": 57,
    "ped_inattentive": 57,
    "ped_late_reaction": 57,
    "norm_width": 14,
}
LEGACY_STEM = "paper_experiment_matrix_v2_h600_s30_benchmark_data_v0_0_8_candidate_authored"
RETIRED_ADAPTIVE_HYBRIDS = {
    "scenario_adaptive_hybrid_orca_v2_bottleneck_yield_v4",
    "scenario_adaptive_hybrid_orca_v2_collision_guard_v4",
}
UNIFORM_HYBRIDS = {
    "hybrid_rule_v4_fast_progress_static_escape",
    "hybrid_rule_v4_fast_progress_static_escape_continuous",
}
# PPO and guarded PPO with weights trained for another world are left out of every 0.2.0 wave
# (maintainer decision 2026-12-14); retrained weights run as separate campaigns.
MAIN_ROSTER = {
    arm["key"]
    for arm in yaml.safe_load((BENCHMARKS / f"{LEGACY_STEM}.yaml").read_text())["planners"]
} - RETIRED_ADAPTIVE_HYBRIDS - {"ppo", "guarded_ppo", "predictive_mppi"} | {"predictive_cem"}
HYBRID_OVERRIDE_FIELDS = {
    "scenario_overrides",
    "scenario_algo_overrides",
    "family_overrides",
}
SYNTHETIC_EVAL_SEEDS = list(range(90030, 90000, -1))


def _test_campaign(tmp_path: Path, suffix: str, *, include_ordinary: bool = False):
    """Load the tracked config using small local stand-ins for pending inputs."""
    source = BENCHMARKS / f"{STEM}{suffix}.yaml"
    raw = yaml.safe_load(source.read_text())
    assert raw.get("scenario_matrix"), "an inventory arm must declare its scenario matrix"
    path = tmp_path / source.name
    raw.pop("scenario_horizons", None)
    raw.pop("scenario_horizons_sha256", None)
    # This fixture exercises inventory and treatments independently of #10683's recorder.
    raw.pop("telemetry", None)
    path.write_text(yaml.safe_dump(raw))
    fixture_path = tmp_path / raw["scenario_matrix"]
    fixture_path.parent.mkdir(parents=True, exist_ok=True)
    scenario = {
        "map_file": str(ROOT / "maps/svg_maps/francis2023/francis2023_narrow_doorway.svg"),
        "simulation_config": {"max_episode_steps": 600},
        "seeds": [1001],
    }
    scenarios = [{**scenario, "name": "case", "robot_config": {"max_linear_speed": 0.7}}]
    if include_ordinary:
        scenarios.append({**scenario, "name": "ordinary"})
    fixture_path.write_text(yaml.safe_dump({"scenarios": scenarios}))
    seed_path = tmp_path / raw["seed_policy"]["seed_sets_path"]
    seed_path.parent.mkdir(parents=True, exist_ok=True)
    seed_path.write_text(yaml.safe_dump({"release_eval_0_2_0": SYNTHETIC_EVAL_SEEDS}))
    register_path = tmp_path / raw["episode_inventory"]["register_path"]
    register_path.write_text("status: fixture\n")
    return load_campaign_config(path)


@pytest.mark.parametrize(
    ("suffix", "roster", "scenarios", "seed_count", "expected"),
    [
        ("_main", MAIN_ROSTER, 57, 30, 17100),
        ("_speed_spread", MAIN_ROSTER, 57, 30, 17100),
        ("_density_high", MAIN_ROSTER, 57, 30, 17100),
        ("_legacy_plant", MAIN_ROSTER, 48, 30, 14400),
        ("_legacy_planner_caps", MAIN_ROSTER, 57, 30, 17100),
        ("_norm_set", MAIN_ROSTER, 21, 30, 6300),
        ("_ped_radius_025", MAIN_ROSTER, 57, 30, 17100),
        ("_ped_radius_030", MAIN_ROSTER, 57, 30, 17100),
        ("_radius_030", MAIN_ROSTER, 57, 30, 17100),
        ("_radius_040", MAIN_ROSTER, 57, 30, 17100),
        ("_radius_045", MAIN_ROSTER, 57, 30, 17100),
        ("_obs_noise_010", MAIN_ROSTER, 57, 30, 17100),
        ("_latency_200ms", MAIN_ROSTER, 57, 30, 17100),
        ("_ped_inattentive", MAIN_ROSTER, 57, 30, 17100),
        ("_ped_late_reaction", MAIN_ROSTER, 57, 30, 17100),
        ("_norm_width", MAIN_ROSTER, 14, 30, 4200),
    ],
)
def test_config_generates_full_deterministic_inventory(
    tmp_path, suffix, roster, scenarios, seed_count, expected
):
    """Check all coordinates, manifest byte stability and declared totals."""
    cfg = _test_campaign(tmp_path, suffix)
    assert cfg.workers == 40
    assert {planner.key for planner in cfg.planners} == roster
    hybrid_paths = {
        planner.key: Path(planner.algo_config_path).name
        for planner in cfg.planners
        if planner.algo == "hybrid_rule_local_planner"
    }
    # The 0.2.0 plant runs thresholds derived for it; the 0.0.8 plant keeps the frozen
    # values, which the same formulas give for that plant (test_derived_planner_thresholds_v0_2_0).
    variant = "uniform" if suffix == "_legacy_plant" else "derived"
    assert hybrid_paths == {
        key: f"{key}_s30_h600_release_0_2_0_{variant}.yaml" for key in UNIFORM_HYBRIDS & roster
    }
    for key in hybrid_paths:
        _assert_uniform_hybrid_freeze(key)
    assert cfg.seed_policy.seed_set == "release_eval_0_2_0"
    assert not cfg.seed_policy.seeds
    seeds = _resolve_seed_override(cfg.seed_policy)
    assert seeds == SYNTHETIC_EVAL_SEEDS[:seed_count]
    assert cfg.episode_inventory.expected_count == expected
    names = [f"case_{index}" for index in range(scenarios)]
    matrix = [{"name": name, "seeds": seeds} for name in names]
    inventory = build_inventory(cfg, matrix)
    assert len(inventory["episode_keys"]) == expected
    assert {tuple(key) for key in inventory["episode_keys"]} == set(
        product(roster, ["differential_drive"], names, SYNTHETIC_EVAL_SEEDS[:seed_count])
    )
    first, second = tmp_path / "first.json", tmp_path / "second.json"
    write_inventory(first, inventory)
    write_inventory(second, build_inventory(cfg, list(reversed(matrix))))
    assert first.read_bytes() == second.read_bytes()
    with pytest.raises(ValueError, match="existing registration"):
        write_inventory(first, {**inventory, "register_sha256": "changed"})


def _assert_uniform_hybrid_freeze(key: str) -> None:
    """Keep the original defaults with the release arrival radius in each scenario."""
    candidates = ROOT / "configs/policy_search/candidates"
    frozen_path = candidates / f"{key}_s30_h600_release_0_0_8_frozen.yaml"
    uniform_path = candidates / f"{key}_s30_h600_release_0_2_0_uniform.yaml"
    frozen = yaml.safe_load(frozen_path.read_text())
    uniform = yaml.safe_load(uniform_path.read_text())
    assert uniform["base_config_path"] == frozen["base_config_path"]
    assert uniform["params"] == {**frozen["params"], "goal_tolerance": 0.20}
    assert not (HYBRID_OVERRIDE_FIELDS & uniform.keys())
    freeze = uniform["release_parameter_freeze"]
    assert freeze["status"] == "frozen"
    assert freeze["source_candidate_path"] == frozen_path.relative_to(ROOT).as_posix()
    assert frozen["release_parameter_freeze"]["effective_config_sha256"] == _effective_config_hash(
        manifest=frozen, candidate_path=frozen_path, scenario={"name": "__default__"}
    )
    for name in frozen["scenario_overrides"]:
        assert freeze["effective_config_sha256"] == _effective_config_hash(
            manifest=uniform, candidate_path=uniform_path, scenario={"name": name}
        )


@pytest.mark.parametrize("suffix", ["_main", "_speed_spread", "_legacy_planner_caps"])
def test_native_loader_preserves_default_and_authored_robot_speed(tmp_path, suffix):
    """Keep the campaign default and the authored overtaking cap under robot overrides."""
    scenarios = _load_campaign_scenarios(_test_campaign(tmp_path, suffix, include_ordinary=True))
    speeds = {
        scenario["name"]: scenario["robot_config"].get("max_linear_speed") for scenario in scenarios
    }
    assert speeds == {"ordinary": 1.67, "case": 0.7}
    assert all(
        "allow_backwards" not in scenario["robot_config"]
        and "limited_reverse" not in scenario["robot_config"]
        and "max_reverse_speed" not in scenario["robot_config"]
        for scenario in scenarios
    )


def test_native_loader_applies_main_plant_and_shared_spread_seeds(tmp_path):
    """The spread arm changes only the desired-speed distribution and keeps the main seeds."""
    main = _test_campaign(tmp_path, "_main")
    spread = _test_campaign(tmp_path, "_speed_spread")
    main_case = _load_campaign_scenarios(main)[0]
    spread_case = _load_campaign_scenarios(spread)[0]
    assert main_case["seeds"] == spread_case["seeds"] == SYNTHETIC_EVAL_SEEDS
    assert main_case["simulation_config"]["desired_speed_mean"] == 1.3
    assert main_case["simulation_config"]["desired_speed_std"] == 0.0
    assert spread_case == {
        **main_case,
        "simulation_config": {
            **main_case["simulation_config"],
            "pedestrian_speed_arm": "spread_truncnormal_v1",
        },
    }
    assert main_case["observation_visibility"]["memory_for_lost_pedestrians"] is True
    assert main_case["observation_visibility"]["lost_pedestrian_memory_horizon_s"] == 0.5
    assert main_case["robot_config"]["max_linear_speed"] == 0.7
    assert main_case["robot_config"]["radius"] == 0.35
    assert main_case["observation_visibility"]["fov_degrees"] == 360.0
    assert main_case["simulation_config"]["obstacle_force_law"] == "moussaid_2009_nearest_v1"
    assert spread.execution_blocker is None


def test_density_high_changes_only_background_density():
    """Keep the main campaign and every expanded scenario fixed apart from spawn density."""
    main = yaml.safe_load((BENCHMARKS / f"{STEM}_main.yaml").read_text())
    dense = yaml.safe_load((BENCHMARKS / f"{STEM}_density_high.yaml").read_text())
    assert dense == {
        **main,
        "name": f"{STEM}_density_high",
        "scenario_matrix": main["scenario_matrix"].removesuffix(".yaml") + "_density_high.yaml",
    }
    matrix = yaml.safe_load((ROOT / dense["scenario_matrix"]).read_text())
    assert matrix["includes"] == [Path(main["scenario_matrix"]).name]
    assert matrix["authored_pose_check"] == "fail_closed_v1"

    reference = _load_campaign_scenarios(_development_campaign("main"))
    treatment = _load_campaign_scenarios(_development_campaign("density_high"))
    assert sum(row["simulation_config"]["ped_density"] > 0 for row in reference) == 25
    classic = {"low": 0.30, "medium": 0.40, "high": 0.50}
    francis = {0.04: 0.30, 0.06: 0.40, 0.08: 0.50, 0.10: 0.50, 0.21: 0.50}
    for original, changed in zip(reference, treatment, strict=True):
        simulation = original["simulation_config"]
        density = simulation["ped_density"]
        if density == 0:
            assert changed == original
            continue
        if original["name"].startswith("classic_"):
            target = classic[original["metadata"]["density"]]
        else:
            target = francis[density]
        assert changed == {
            **original,
            "simulation_config": {**simulation, "ped_density": target},
        }, original["name"]


def test_moving_impulse_arms_record_trajectories():
    """The moving impulse split needs the same per-step data in each comparison."""
    main = yaml.safe_load((BENCHMARKS / f"{STEM}_main.yaml").read_text())
    assert main["telemetry"]["analysis_trace"] == "gzip"
    for arm in ("speed_spread", "legacy_plant", "legacy_planner_caps"):
        comparison = yaml.safe_load((BENCHMARKS / f"{STEM}_{arm}.yaml").read_text())
        assert comparison.get("telemetry") == main["telemetry"], arm


def test_legacy_caps_use_main_inputs_and_legacy_profile(tmp_path):
    """The cap comparison holds the main plant, observations, matrix, schedule and seeds fixed."""
    main = _test_campaign(tmp_path, "_main")
    caps = _test_campaign(tmp_path, "_legacy_planner_caps")
    main_case = _load_campaign_scenarios(main)[0]
    assert main_case["planner_speed_profile"] == "plant_bound"
    assert _load_campaign_scenarios(caps)[0] == {
        **main_case,
        "planner_speed_profile": "legacy_planner_caps",
    }
    main_config = yaml.safe_load((BENCHMARKS / f"{STEM}_main.yaml").read_text())
    caps_config = yaml.safe_load((BENCHMARKS / f"{STEM}_legacy_planner_caps.yaml").read_text())
    for field in (
        "scenario_matrix",
        "scenario_horizons",
        "scenario_horizons_sha256",
        "seed_policy",
    ):
        assert caps_config[field] == main_config[field]
    assert caps.execution_blocker is None
    blocked = replace(caps, execution_blocker="test campaign is locked")
    with pytest.raises(ValueError, match="Campaign is not runnable: test campaign is locked"):
        prepare_campaign_preflight(blocked)


def test_orca_conversion_is_absent_from_campaign(tmp_path):
    """The forward-only ORCA decision leaves one ORCA arm in the main roster."""
    assert not (BENCHMARKS / f"{STEM}_orca_conversion.yaml").exists()
    analysis = (BENCHMARKS / "campaign_v0_2_0_analysis.md").read_text()
    assert "ORCA conversion" not in analysis
    main = _test_campaign(tmp_path, "_main")
    assert sum(planner.algo == "orca" for planner in main.planners) == 1


def test_seed_inventory_refuses_duplicate_even_outside_selected_prefix(tmp_path):
    """Validate all 30 source entries before selecting the spread subset."""
    cfg = _test_campaign(tmp_path, "_speed_spread")
    cfg.seed_policy.seed_sets_path.write_text(
        yaml.safe_dump(
            {"release_eval_0_2_0": [*SYNTHETIC_EVAL_SEEDS[:-1], SYNTHETIC_EVAL_SEEDS[-2]]}
        )
    )
    with pytest.raises(ValueError, match="duplicate seeds"):
        _resolve_seed_override(cfg.seed_policy)


@pytest.mark.parametrize("reserved_seed", [1001, 1200, 4001, 4600, 100_000, 199_999])
def test_strict_seed_set_refuses_reserved_band_outside_selected_prefix(tmp_path, reserved_seed):
    """Reject both endpoints of each band even if the overlap is beyond the arm's prefix."""
    cfg = _test_campaign(tmp_path, "_speed_spread")
    cfg.seed_policy.seed_sets_path.write_text(
        yaml.safe_dump({"release_eval_0_2_0": [*SYNTHETIC_EVAL_SEEDS[:-1], reserved_seed]})
    )

    with pytest.raises(ValueError, match="overlaps development or training seed bands") as exc:
        _load_campaign_scenarios(cfg)

    assert str(reserved_seed) not in str(exc.value)


def test_strict_seed_set_start_artifacts_record_only_the_ordered_list_digest(tmp_path):
    """Keep the active seed prefix in memory and out of campaign startup artifacts."""
    cfg = _test_campaign(tmp_path, "_main", include_ordinary=True)
    goal = next(planner for planner in cfg.planners if planner.key == "goal")
    cfg = replace(
        cfg,
        planners=(goal,),
        seed_policy=replace(cfg.seed_policy, take=10),
        episode_inventory=None,
    )
    prepared = prepare_campaign_preflight(cfg, output_root=tmp_path / "artifacts")

    active = SYNTHETIC_EVAL_SEEDS[:10]
    expected_digest = sha256(json.dumps(active, separators=(",", ":")).encode()).hexdigest()
    manifest_path = prepared["campaign_root"] / "campaign_manifest.json"
    for path in (manifest_path, prepared["validate_config_path"]):
        policy = json.loads(path.read_text())["seed_policy"]
        assert policy["resolved_seeds_sha256"] == expected_digest
        assert {"seeds", "resolved_seeds"}.isdisjoint(policy)
    assert prepared["resolved_seeds"] == active
    for path in (prepared["preview_scenarios_path"], prepared["matrix_summary_json_path"]):
        payload = path.read_text()
        assert all(str(seed) not in payload for seed in active)


def test_release_spawn_preflight_checks_campaign_robot_geometry(tmp_path, monkeypatch):
    """Check spawn clearance at the campaign footprint using a synthetic release manifest."""
    cfg = _test_campaign(tmp_path, "_main")
    config_path = tmp_path / f"{STEM}_main.yaml"
    raw = yaml.safe_load(config_path.read_text())
    # The reset test needs only the treatment that sets the footprint.
    raw["scenario_overrides"] = {"robot_config": raw["scenario_overrides"]["robot_config"]}
    config_path.write_text(yaml.safe_dump(raw))
    path = tmp_path / "release.yaml"
    path.write_text("release: fixture\n")
    matrix = cfg.scenario_matrix_path
    manifest = SimpleNamespace(
        path=path,
        canonical_campaign_config_path=config_path,
        scenario_matrix_path=matrix,
        scenario_matrix_sha256=sha256(matrix.read_bytes()).hexdigest(),
        seed_policy={"mode": "fixed-list", "seeds": [1001]},
    )
    monkeypatch.setattr(spawn_preflight, "guard_manifest_execution", lambda *_a, **_kw: None)

    report = spawn_preflight.run_manifest_preflight(manifest, respawn_window_steps=1)

    assert report["cell_count"] == 1
    row = report["rows"][0]
    assert row.get("robot_radius_m") == pytest.approx(0.35), row.get("cell_error")


@pytest.mark.parametrize(
    "failure",
    [None, "missing", "duplicate", "unexpected", "changed_by_aggregation", "lost_in_summary"],
)
def test_subprocess_aggregation_checks_inventory_on_both_sides(tmp_path, failure):
    """Exercise campaign aggregation with mutated results and an identity readback."""
    sha = "a" * 64
    calls = []

    def aggregate(records, **_kwargs):
        calls.append(True)
        assert all(row["campaign_episode_identity"]["weight_sha256"] == sha for row in records)
        if failure == "changed_by_aggregation":
            records.append(records[0])
        reported_count = len(records) - (failure == "lost_in_summary")
        return {"_meta": {"evidence_eligibility": {"input_record_count": reported_count}}}

    keys = [["ppo", "differential_drive", "case", seed] for seed in SYNTHETIC_EVAL_SEEDS[:2]]
    rows = [
        {
            "scenario_id": "case",
            "seed": seed,
            "algorithm_metadata": {"observation_digest": {"sha256": sha}},
        }
        for seed in SYNTHETIC_EVAL_SEEDS[:2]
    ]
    if failure == "missing":
        rows.pop()
    elif failure == "duplicate":
        rows[-1] = rows[0]
    elif failure == "unexpected":
        rows[-1]["seed"] = SYNTHETIC_EVAL_SEEDS[2]
    episodes_path = tmp_path / "episodes.jsonl"
    episodes_path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    context = SimpleNamespace(
        cfg=SimpleNamespace(bootstrap_samples=1, bootstrap_confidence=0.95, bootstrap_seed=1001),
        inventory={"episode_keys": keys, "register_sha256": sha, "scenario_matrix_sha256": sha},
        weight_hashes={"ppo": sha},
        dependencies=SimpleNamespace(compute_aggregates_with_ci=aggregate),
    )
    run = SimpleNamespace(kinematics="differential_drive", episodes_path=episodes_path)
    planner = SimpleNamespace(
        key="ppo", planner_group="experimental", benchmark_profile="experimental"
    )
    args = {
        "planner": planner,
        "kinematics": run.kinematics,
        "status": "ok",
        "context": context,
        "warnings": [],
    }
    if failure is not None:
        with pytest.raises(ValueError, match="Episode inventory mismatch|Aggregate input count"):
            _collect_subprocess_episodes(run, **args)
        assert bool(calls) == (failure in {"changed_by_aggregation", "lost_in_summary"})
    else:
        _collect_subprocess_episodes(run, **args)
        assert calls == [True]
        identity = json.loads(episodes_path.read_text().splitlines()[0])[
            "campaign_episode_identity"
        ]
        assert identity == {
            "episode_key": keys[0],
            "weight_sha256": sha,
            "observation_digest": sha,
            "register_sha256": sha,
            "scenario_matrix_sha256": sha,
        }


def test_checkpoint_identity_requires_hash_measured_from_staged_bytes():
    """Reject registry-only and absent hash sources for learned weights."""
    sha = "a" * 64
    ref = {"checkpoint_sha256": sha, "hash_source": "computed_file"}
    planner = {
        "key": "ppo",
        "algo": "ppo",
        "enabled": True,
        "checkpoint_provenance": {"references": [ref]},
    }
    assert staged_weight_hashes([planner]) == {"ppo": sha}
    ref["hash_source"] = "registry_declared"
    with pytest.raises(ValueError, match="locally measured"):
        staged_weight_hashes([planner])


@pytest.mark.parametrize("planner", ["prediction_planner", "predictive_cem"])
def test_constant_velocity_profile_needs_no_weight_hash(planner):
    """A predictive arm on its constant-velocity profile loads no checkpoint (amendment 2026-12-15)."""
    arm = {
        "key": planner,
        "algo": planner,
        "enabled": True,
        "algo_config_path": f"configs/algos/{planner}_release_v0_2_0_pred_cv.yaml",
        "checkpoint_provenance": {"references": []},
    }
    assert staged_weight_hashes([arm]) == {planner: None}
    absolute = {**arm, "algo_config_path": str(ROOT / arm["algo_config_path"])}
    assert staged_weight_hashes([absolute]) == {planner: None}


@pytest.mark.parametrize(
    "algo_config_path",
    [
        "configs/algos/{planner}_release_v0_2_0.yaml",
        "configs/algos/{planner}_does_not_exist.yaml",
        None,
    ],
    ids=["learned_profile", "missing_profile", "no_profile"],
)
@pytest.mark.parametrize("planner", ["prediction_planner", "predictive_cem"])
def test_predictive_arm_without_weights_is_refused_unless_constant_velocity(
    planner, algo_config_path
):
    """Without the constant-velocity selector a predictive arm still needs a measured hash."""
    arm = {
        "key": planner,
        "algo": planner,
        "enabled": True,
        "algo_config_path": algo_config_path and algo_config_path.format(planner=planner),
        "checkpoint_provenance": {"references": []},
    }
    with pytest.raises(ValueError, match="locally measured"):
        staged_weight_hashes([arm])


def test_constant_velocity_selector_does_not_exempt_other_learned_algorithms():
    """Only the two predictive planners read the selector; PPO without weights stays refused."""
    arm = {
        "key": "ppo",
        "algo": "ppo",
        "enabled": True,
        "algo_config_path": "configs/algos/prediction_planner_release_v0_2_0_pred_cv.yaml",
        "checkpoint_provenance": {"references": []},
    }
    with pytest.raises(ValueError, match="locally measured"):
        staged_weight_hashes([arm])


@pytest.mark.parametrize("failure", ["exception", "incorrect_count", None])
def test_completed_arm_resume_checks_preregistered_aggregation(tmp_path, failure):
    """A complete arm still has to aggregate every registered input row."""
    cfg = _test_campaign(tmp_path, "_main")
    goal = next(planner for planner in cfg.planners if planner.key == "goal")
    assert cfg.episode_inventory is not None
    cfg = replace(
        cfg, planners=(goal,), episode_inventory=replace(cfg.episode_inventory, expected_count=1)
    )
    scenario = {**_load_campaign_scenarios(cfg)[0], "seeds": [1001]}
    planner = {"key": "goal", "algo": "goal"}
    algo, algo_hash = expected_runtime_identity(planner, scenario, 1001)
    params = {"algo": algo, "algo_config_hash": algo_hash}
    runs_dir = tmp_path / "runs"
    arm = runs_dir / "goal__differential_drive"
    arm.mkdir(parents=True)
    row = {
        "scenario_id": "case",
        "seed": 1001,
        "scenario_params": params,
        "config_hash": _config_hash(params),
    }
    (arm / "episodes.jsonl").write_text(json.dumps(row) + "\n")
    (arm / "summary.json").write_text(json.dumps({"status": "ok", "written": 1}))
    verdicts = build_resume_plan(
        runs_dir, planners=[planner], kinematics_matrix=["differential_drive"], scenarios=[scenario]
    )
    assert verdicts[0].verdict == "skip-complete"

    def aggregate(records, **_kwargs):
        assert records[0]["campaign_episode_identity"]["episode_key"] == [
            "goal",
            "differential_drive",
            "case",
            1001,
        ]
        if failure == "exception":
            raise RuntimeError("controlled aggregation failure")
        return {"_meta": {"evidence_eligibility": {"input_record_count": int(failure is None)}}}

    def run_batch(*_args, **_kwargs):
        pytest.fail("a completed arm must reuse its rows")

    dependencies = _resolve_campaign_runtime_dependencies(
        compute_aggregates_with_ci=aggregate, run_batch=run_batch
    )

    def resume():
        return _run_campaign_planner_matrix(
            cfg=cfg,
            scenarios=[scenario],
            snqi_weights=None,
            snqi_baseline=None,
            runs_dir=runs_dir,
            dependencies=dependencies,
            resume_verdicts=verdicts,
            inventory=build_inventory(cfg, [scenario]),
            weight_hashes={"goal": None},
        )

    if failure == "exception":
        with pytest.raises(RuntimeError, match="controlled aggregation failure"):
            resume()
    elif failure == "incorrect_count":
        with pytest.raises(ValueError, match="Aggregate input count differs"):
            resume()
    else:
        result = resume()
        assert result.run_entries[0]["aggregates"]["_meta"]["evidence_eligibility"] == {
            "input_record_count": 1
        }


def test_main_campaign_builds_every_robot_with_half_metre_per_second_reverse_cap():
    """Resolve the actual main grid with one development seed in place of sealed seeds."""
    from robot_sf.benchmark.map_runner.map_runner_env import build_env_config

    cfg = load_campaign_config(BENCHMARKS / f"{STEM}_main.yaml")
    seed_policy = replace(cfg.seed_policy, mode="fixed-list", seeds=(1001,))
    scenarios = _load_campaign_scenarios(replace(cfg, seed_policy=seed_policy))
    assert len(scenarios) == 57
    for scenario in scenarios:
        world = build_env_config(scenario, scenario_path=ROOT / "scoped_scenarios.json")
        assert world.robot_config.limited_reverse, scenario["name"]
        assert world.robot_config.max_reverse_speed == 0.5, scenario["name"]


def _development_campaign(name):
    """Use the tracked campaign with one development seed."""
    cfg = load_campaign_config(BENCHMARKS / f"{STEM}_{name}.yaml")
    return replace(cfg, seed_policy=replace(cfg.seed_policy, mode="fixed-list", seeds=(1001,)))


@pytest.mark.parametrize("name", RELEASE_CAMPAIGN_SIZES)
def test_release_campaign_scenarios_validate(name):
    """Validate the expanded scenarios, including those for the blocked caps comparison."""
    scenarios = _load_campaign_scenarios(_development_campaign(name))
    assert len(scenarios) == RELEASE_CAMPAIGN_SIZES[name]
    assert validate_scenario_list(scenarios) == []


@pytest.mark.parametrize("name", RELEASE_CAMPAIGN_SIZES)
def test_release_campaign_checkpoints_resolve_after_staging(name, tmp_path, monkeypatch):
    """Use the real staging cache layout and follow it with network-free local resolution."""
    cfg = _development_campaign(name)
    entries = registry.load_registry(ROOT / "model/registry.yaml")
    (tmp_path / "model").mkdir()
    (tmp_path / "model/ga3c_cadrl").symlink_to(ROOT / "model/ga3c_cadrl", target_is_directory=True)

    # Replace the remote payloads and their checksums, leaving registry and cache paths intact.
    assets = {}
    for ref in iter_campaign_arm_checkpoint_references(cfg):
        if ref.kind != "model_id" or ref.value == "ga3c_cadrl_iros18":
            continue
        entry = entries[ref.value]
        blob = ref.value.encode()
        if entry.get("local_only"):
            path = tmp_path / entry["local_path"]
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(blob)
            entry.update(sha256=sha256(blob).hexdigest(), size_bytes=len(blob))
            continue
        release = entry["github_release"]
        release["sha256"] = sha256(blob).hexdigest()
        assets[release["url"]] = blob
    registry_path = tmp_path / "registry.yaml"
    registry_path.write_text(yaml.safe_dump({"models": list(entries.values())}))

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("ROBOT_SF_DISABLE_MODEL_DOWNLOADS", raising=False)
    monkeypatch.setattr(registry, "urlopen", lambda url, *, timeout: BytesIO(assets[url]))
    staged = check_campaign_arm_checkpoints_preflight(
        cfg, stage=True, registry_path=registry_path, fail_closed_implicit=True
    )
    assert staged["submit_safe"]
    local = check_campaign_arm_checkpoints_preflight(
        cfg, registry_path=registry_path, fail_closed_implicit=True
    )
    # The wave rosters carry no old-weight PPO. SA-CADRL's literature network is staged, and in
    # every arm except the historical plant the predictive planners stage the retrained predictor.
    predictive = set() if name == "legacy_plant" else {"prediction_planner", "predictive_cem"}
    assert {arm["planner_key"] for arm in local["arms"]} == ({"sacadrl"} | predictive) & {
        planner.key for planner in cfg.planners
    }
    assert {arm["model_id"] for arm in local["arms"] if arm["planner_key"] in predictive} <= {
        "predictive_v0_2_0_world_v2_h20"
    }
    for downloaded, resolved in zip(staged["arms"], local["arms"], strict=True):
        assert resolved["status"] == "present_local", resolved
        assert resolved["hash_source"] == "computed_file"
        local_path = Path(resolved["resolved_path"])
        assert local_path.is_file()
        assert local_path == Path(downloaded["resolved_path"]).resolve()
        assert resolved["checkpoint_sha256"] == downloaded["checkpoint_sha256"]
        if resolved["kind"] == "model_id":
            runtime_path = registry.resolve_model_path(
                resolved["model_id"], registry_path=registry_path, allow_download=False
            )
            assert runtime_path.resolve() == local_path
    assert local["submit_safe"]


@pytest.fixture(scope="module")
def development_spread_campaign():
    """Load the registered matrix using the first ten development seeds."""
    cfg = load_campaign_config(BENCHMARKS / f"{STEM}_speed_spread.yaml")
    seed_policy = replace(cfg.seed_policy, mode="fixed-list", seeds=tuple(range(1001, 1011)))
    cfg = replace(cfg, seed_policy=seed_policy)
    return cfg, _load_campaign_scenarios(cfg)


def _development_world(scenario, seed):
    """Construct the world with the map runner's episode seed settings."""
    from robot_sf.benchmark.map_runner.map_runner_env import build_env_config
    from robot_sf.benchmark.map_runner.map_runner_identity import (
        _scenario_with_episode_seed_defaults,
    )
    from robot_sf.gym_env.environment_factory import make_robot_env

    row = _scenario_with_episode_seed_defaults(scenario, seed=seed)
    config = build_env_config(row, scenario_path=ROOT / "scoped_scenarios.json")
    return make_robot_env(config, seed=seed)


@pytest.mark.parametrize("name", ["main", "speed_spread"])
def test_double_bottleneck_walkers_use_campaign_desired_speeds(name):
    """The eight map walkers cleared by Decision 16 use the campaign's background speed."""
    scenario = next(
        row
        for row in _load_campaign_scenarios(_development_campaign(name))
        if row["name"] == "classic_realworld_double_bottleneck_high"
    )
    env = _development_world(scenario, seed=1001)
    try:
        env.reset(seed=1001)
        actors = env.simulator.map_def.single_pedestrians
        peds = env.simulator.pysf_sim.peds
        record = peds.speed_model_record
        assert {actor.id for actor in actors} == {
            f"{side}{i}" for side in "lr" for i in range(1, 5)
        }
        for index, actor in enumerate(actors, start=len(peds.desired_speeds) - len(actors)):
            assert actor.speed_m_s is None, actor.id
            source = record["per_agent_speed_sources"][index]
            if name == "main":
                assert source == "population_uniform", actor.id
                assert peds.desired_speeds[index] == pytest.approx(1.30), actor.id
            else:
                assert source == "spread_draw", actor.id
                draw = record["per_agent_spread_draws_m_s"][index]
                assert 0.65 <= draw <= 1.95, actor.id
                assert peds.desired_speeds[index] == pytest.approx(draw), actor.id
    finally:
        env.close()


def test_speed_spread_campaign_builds_world(development_spread_campaign):
    """Build all registered worlds with the recorded treatment and validate its provenance."""
    from robot_sf.benchmark.effective_physics import capture_effective_physics

    cfg, scenarios = development_spread_campaign
    assert len(scenarios) == 57
    assert len(scenarios) * 30 * len(cfg.planners) == cfg.episode_inventory.expected_count
    for scenario in scenarios:
        assert scenario["seeds"] == list(range(1001, 1011))
        env = _development_world(scenario, seed=1001)
        try:
            env.reset(seed=1001)
            speed_model = capture_effective_physics(env)["pedestrian_speed_model"]
            record = speed_model["foundation_speed_record"]
            assert record["arm"] == "spread_truncnormal_v1", scenario["name"]
            assert record["spread_stream"] == "pedestrian_desired_speed_spread_v1"
            assert speed_model["mean_m_s"] == 1.30
            assert speed_model["sd_m_s"] == 0.26
            assert all(0.65 <= draw <= 1.95 for draw in record["per_agent_spread_draws_m_s"])
        finally:
            env.close()


@pytest.mark.parametrize(
    ("name", "actor_speeds"),
    [
        ("francis2023_down_path", {"h1": 1.3}),
        ("francis2023_following_human", {"h1": 1.3}),
        ("francis2023_leading_human", {"h1": 1.3}),
        ("francis2023_accompanying_peer", {"h1": 1.3}),
        ("francis2023_join_group", {"h1": 1.3, "h2": 1.3, "h3": 1.3}),
        ("francis2023_leave_group", {"h1": 1.3, "h2": 1.3, "h3": 1.3}),
        ("francis2023_pedestrian_overtaking", {"h1": 0.8}),
        ("classic_station_platform_medium", {"p1": 1.3, "p3": 1.3}),
    ],
)
def test_spread_campaign_preserves_role_actor_speed(
    development_spread_campaign, name, actor_speeds
):
    """Role actors keep their authored value or the uniform default when it is implicit."""
    _, scenarios = development_spread_campaign
    scenario = next(row for row in scenarios if row["name"] == name)
    env = _development_world(scenario, seed=1001)
    try:
        env.reset(seed=1001)
        sim = env.simulator
        actors = sim.map_def.single_pedestrians
        record = sim.pysf_sim.peds.speed_model_record
        desired = record["per_agent_desired_speeds_m_s"]
        caps = record["per_agent_speed_caps_m_s"]
        sources = record["per_agent_speed_sources"]
        offset = len(desired) - len(actors)
        assert actor_speeds.keys() <= {actor.id for actor in actors}
        for index, actor in enumerate(actors, start=offset):
            if actor.id not in actor_speeds:
                assert sources[index] == "spread_draw", actor.id
                assert desired[index] == record["per_agent_spread_draws_m_s"][index]
                continue
            assert sources[index] == (
                "population_uniform" if actor.speed_m_s is None else "authored_speed_m_s"
            ), actor.id
            assert desired[index] == actor_speeds[actor.id]
            assert caps[index] == pytest.approx(1.3 * actor_speeds[actor.id])
    finally:
        env.close()


def _episode_state_digest(scenario, seed):
    """Hash the reset and every frame through termination under a fixed forward command."""
    env = _development_world(scenario, seed)
    digest = sha256()
    try:
        env.reset(seed=seed)
        action = np.array([0.5, 0.0], dtype=env.action_space.dtype)
        terminated, truncated = False, False
        for _ in range(scenario["simulation_config"]["max_episode_steps"] + 1):
            peds = env.simulator.pysf_sim.peds
            xy, heading = env.simulator.robots[0].pose
            for values in (peds.state, peds.desired_speeds, peds.max_speeds, [*xy, heading]):
                digest.update(np.asarray(values, dtype="<f8").tobytes())
            if terminated or truncated:
                digest.update(bytes((terminated, truncated)))
                return digest.hexdigest()
            _, _, terminated, truncated, _ = env.step(action)
    finally:
        env.close()
    raise AssertionError("episode did not end within the authored horizon")


def test_main_episode_is_byte_identical_with_and_without_speed_spread_marker():
    """The role marker has no effect on a complete uniform-arm episode at seed 1001."""
    cfg = load_campaign_config(BENCHMARKS / f"{STEM}_main.yaml")
    cfg = replace(cfg, seed_policy=replace(cfg.seed_policy, mode="fixed-list", seeds=(1001,)))
    down_path = next(
        row for row in _load_campaign_scenarios(cfg) if row["name"] == "francis2023_down_path"
    )
    before_marker = deepcopy(down_path)
    assert before_marker["single_pedestrians"][0].pop("metadata") == {
        "preserve_authored_speed": True
    }
    assert _episode_state_digest(down_path, 1001) == _episode_state_digest(before_marker, 1001)


def test_speed_spread_treated_scenarios_match_analysis_plan():
    """The pre-declared treated-scenario list equals the derivation over the built worlds."""
    import importlib.util

    script = ROOT / "scripts/validation/list_speed_spread_treated_scenarios.py"
    spec = importlib.util.spec_from_file_location("list_speed_spread_treated_scenarios", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    payload = module.derive((1001,))
    analysis = (BENCHMARKS / "campaign_v0_2_0_analysis.md").read_text()
    block = analysis.split("<!-- speed-spread-treated-scenarios:start -->")[1].split(
        "<!-- speed-spread-treated-scenarios:end -->"
    )[0]
    declared = [line.strip()[3:-1] for line in block.strip().splitlines()]
    assert declared == payload["treated"]
    assert payload["scenario_count"] == 57
    assert f"other\n{len(payload['untreated'])} scenarios" in analysis


@pytest.mark.parametrize(
    ("suffix", "radius"),
    [("_main", 0.35), ("_radius_030", 0.30), ("_radius_040", 0.40), ("_radius_045", 0.45)],
)
def test_native_loader_applies_each_radius_arm(tmp_path, suffix, radius):
    """Each radius sensitivity arm reaches the loaded scenes with its own robot radius."""
    (case,) = _load_campaign_scenarios(_test_campaign(tmp_path, suffix))
    assert case["robot_config"]["radius"] == pytest.approx(radius)


@pytest.mark.parametrize(("arm", "radius"), [("ped_radius_025", 0.25), ("ped_radius_030", 0.30)])
def test_pedestrian_radius_arm_reaches_world(arm, radius, monkeypatch):
    """The loaded arm changes just the body radius and uses it throughout the world."""
    from robot_sf.benchmark.effective_physics import capture_effective_physics
    from robot_sf.benchmark.map_runner.map_runner_env import build_env_config
    from robot_sf.sim import simulator

    main_config = load_campaign_config(BENCHMARKS / f"{STEM}_main.yaml")
    arm_config = load_campaign_config(BENCHMARKS / f"{STEM}_{arm}.yaml")
    assert arm_config.episode_inventory.expected_count == 57 * 10 * 30
    assert len(arm_config.planners) == 10
    assert arm_config.seed_policy == main_config.seed_policy
    assert arm_config.seed_policy.expected_seed_set_size == 30

    main = yaml.safe_load((BENCHMARKS / f"{STEM}_main.yaml").read_text())
    main["name"] = f"{STEM}_{arm}"
    main["scenario_overrides"]["simulation_config"]["ped_radius"] = radius
    path = BENCHMARKS / f"{STEM}_{arm}.yaml"
    assert yaml.safe_load(path.read_text()) == main
    twin = path.with_stem(f"{path.stem}_w28")
    assert twin.read_bytes() == path.read_bytes().replace(b"\nworkers: 40\n", b"\nworkers: 28\n")
    assert load_campaign_config(twin).workers == 28

    scenarios = _load_campaign_scenarios(_development_campaign(arm))
    nominal_scenarios = _load_campaign_scenarios(_development_campaign("main"))
    assert len(scenarios) == len(nominal_scenarios) == 57
    for scenario, nominal in zip(scenarios, nominal_scenarios, strict=True):
        nominal["simulation_config"]["ped_radius"] = radius
        assert scenario == nominal
        config = build_env_config(scenario, scenario_path=ROOT / "scoped_scenarios.json")
        assert config.sim_config.ped_radius == pytest.approx(radius), scenario["name"]

    placement_radii = []
    populate = simulator.populate_simulation

    def capture_placement(*args, **kwargs):
        placement_radii.append(kwargs["ped_radius"])
        return populate(*args, **kwargs)

    monkeypatch.setattr(simulator, "populate_simulation", capture_placement)
    scenario = next(
        row for row in scenarios if row["name"] == "classic_realworld_double_bottleneck_high"
    )
    env = _development_world(scenario, seed=1001)
    try:
        observation, _ = env.reset(seed=1001)
        physics = capture_effective_physics(env)
        roles = physics["radius_roles"]
        for role in ("physical_contact_m", "force_kernel_m", "metric_m", "placement_m"):
            assert roles[role] == pytest.approx(radius), role
        assert placement_radii
        assert placement_radii == pytest.approx([radius] * len(placement_radii))
        assert observation["pedestrians_radius"][0] == pytest.approx(radius)
        wall = physics["release_design_parameters"]["wall_force_law"]
        assert wall["parameters"]["body_radius_m"] == pytest.approx(radius)
    finally:
        env.close()


def test_plan_accounts_for_every_campaign_inventory(tmp_path, monkeypatch):
    """Build the complete grid with public seeds and check both published denominators."""
    from robot_sf.benchmark.camera_ready import _config
    from robot_sf.benchmark.camera_ready._config_types import SeedPolicy
    from robot_sf.benchmark.identity.foundation_register import frozen_register_json, load_register

    def deny_seed_set(*args, **kwargs):
        pytest.fail("definition review requested a private seed set")

    monkeypatch.setattr(_config, "_load_seed_sets", deny_seed_set)
    register = tmp_path / "register.yaml"
    register.write_text(
        frozen_register_json(load_register(BENCHMARKS / "releases/foundation_register_v0_2_0.yaml"))
    )
    arms = yaml.safe_load((BENCHMARKS / "assumptions_register_v0_2_0.yaml").read_text())["arms"]
    plan = (BENCHMARKS / "campaign_v0_2_0_analysis.md").read_text()
    table = plan.partition("<!-- campaign-inventory:start -->")[2].partition(
        "<!-- campaign-inventory:end -->"
    )[0]
    entries = [line.strip("|").split("|") for line in table.splitlines() if line.startswith("| `_")]
    names = [entry[0].strip().strip("`")[1:] for entry in entries]
    sources = {
        path.stem.removeprefix(f"{STEM}_"): path
        for path in BENCHMARKS.glob(f"{STEM}_*.yaml")
        if not path.stem.endswith("_w28")
    }
    assert sorted(names) == sorted(sources)
    seeds = tuple(range(1001, 1031))
    for name, entry in zip(names, entries, strict=True):
        arm = arms[name]
        if arm["status"] == "configured":
            assert ROOT / arm["config"] == sources[name]
        else:
            assert arm["status"] == "pending"
        cfg = load_campaign_config(sources[name])
        assert cfg.seed_policy.expected_seed_set_size == len(seeds)
        assert cfg.seed_policy.seed_set == "release_eval_0_2_0"
        assert not cfg.seed_policy.seeds
        assert cfg.episode_inventory is not None
        cfg = replace(
            cfg,
            seed_policy=SeedPolicy(mode="fixed-list", seeds=seeds),
            episode_inventory=replace(cfg.episode_inventory, register_path=register),
        )
        scenarios = _load_campaign_scenarios(cfg)
        assert validate_scenario_list(scenarios) == [], name
        inventory = build_inventory(cfg, scenarios)
        keys = inventory["episode_keys"]
        assert keys == build_inventory(cfg, list(reversed(scenarios)))["episode_keys"]
        assert len(keys) == int(entry[-2].replace(",", "")), name
        assert sum(k[2] == "francis2023_narrow_doorway" for k in keys) == int(entry[-1]), name


@pytest.mark.parametrize("arm", ["main", "rq3_P1", "legacy_plant"])
def test_probe_declaration_uses_registered_keys(arm):
    """All three geometries use the campaign inventory, including the legacy rerun."""
    scenes = _load_campaign_scenarios(_development_campaign(arm))
    probe = next(s for s in scenes if s["name"] == "francis2023_narrow_doorway")
    metric = probe["infeasibility_probe"]["safe_failure_metric"]
    assert metric["denominator"] == "all_registered_probe_episodes"
