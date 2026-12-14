"""Tests for the pre-declared 0.2.0 campaign analysis (configs/benchmarks/campaign_v0_2_0_analysis.md).

Every fixture is a small synthetic campaign directory in the runner's layout. Seeds are
development seeds only.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

from robot_sf.benchmark import campaign_v0_2_0_analysis as ana
from robot_sf.benchmark.camera_ready._resume_plan import ResumeMismatchError
from robot_sf.benchmark.camera_ready_campaign import (
    load_campaign_config,
    prepare_campaign_preflight,
)
from robot_sf.common.artifact_paths import get_repository_root
from scripts.validation import check_step_zero_seed_pairing as pairing

SHA = "a" * 40
OTHER_SHA = "b" * 40
SEEDS = [1001, 1002, 1003]
STRICT_SEED_POLICY = {
    "mode": "seed-set",
    "seed_set": "development",
    "resolved_seeds_sha256": hashlib.sha256(
        json.dumps(SEEDS, separators=(",", ":")).encode()
    ).hexdigest(),
}
PROBE = "francis2023_narrow_doorway"
PASSAGE = "classic_doorway_medium_scaled_v1"
MAP_SHA = "9" * 64
ASSET_RECORDS = [{"role": "map_file", "parser": "svg", "sha256": MAP_SHA}]
ASSET_SHA = hashlib.sha256(f'[["map_file","svg","","{MAP_SHA}"]]'.encode()).hexdigest()


def _arm_config_sha256(arm: str) -> str:
    """Return the digest a run of ``arm`` records: its registered campaign file, if any."""
    path = ana.comparison_config_path(arm)
    if path.is_file():
        return hashlib.sha256(path.read_bytes()).hexdigest()
    return hashlib.sha256(arm.encode()).hexdigest()


def _plant_inputs(arm: str, planners: tuple[str, ...]) -> dict[str, Any]:
    """Represent the distinct input identity of each synthetic plant comparison arm."""
    return {
        "campaign_config_sha256": _arm_config_sha256(arm),
        "scenario_sources_sha256": "7" * 64,
        "planner_config_sha256": dict.fromkeys(planners),
    }


def _bind_plant_manifests(main: Path, legacy: Path, planners: tuple[str, ...]) -> None:
    """Record the pairing inputs in both synthetic campaign manifests."""
    for arm, root in (("main", main), ("legacy_plant", legacy)):
        path = root / "campaign_manifest.json"
        manifest = json.loads(path.read_text())
        manifest["step_zero_inputs"] = _plant_inputs(arm, planners)
        path.write_text(json.dumps(manifest))


def row(  # noqa: PLR0913 - one keyword per synthetic field
    scenario: str,
    seed: int,
    outcome: str = "success",
    *,
    wall: bool = False,
    impulse: float | None = 1.0,
    peak: float | None = 0.5,
    events: float = 0.0,
    contact: str | None = None,
    steps: int = 100,
    git: str = SHA,
    degraded: bool = False,
    trace: list[tuple[float, list[float]]] | None = None,
    force_law: str | None = None,
) -> dict[str, Any]:
    """Return one episode row with the fields the runner writes.

    ``force_law`` records the pedestrian-robot force law in the row's effective physics as the
    runner does; the TTC law also records its acceleration cap.

    ``trace`` lists ``(robot speed, [force magnitude per pedestrian])`` per step; the fixture
    writes it as the runner's gzip trajectory sidecar, and impulse and comfort events then
    follow from it as the runner computes them.
    """
    collision = outcome == "collision"
    if trace is not None:
        magnitudes = [m for _, ms in trace for m in ms]
        impulse = sum(magnitudes) * 0.1
        events = float(sum(m > 2.0 for m in magnitudes))
    termination = {"success": "success", "collision": "collision", "timeout": "max_steps"}[outcome]
    metrics: dict[str, Any] = {
        "ped_collision_count": 1 if collision and not wall else 0,
        "wall_collisions": 1.0 if collision and wall else 0.0,
        "obstacle_collision_count": 1 if collision and wall else 0,
        "collisions": 1 if collision else 0,
        "success": outcome == "success",
        "robot_force_impulse_total": impulse,
        "robot_force_peak": peak,
        "force_exceed_events": events,
        "comfort_exposure": events / 1000.0,
    }
    return {
        "scenario_id": scenario,
        "seed": seed,
        "git_hash": git,
        "runtime_input_records": ASSET_RECORDS,
        "steps": steps,
        "termination_reason": termination,
        "outcome": {
            "route_complete": outcome == "success",
            "collision_event": collision,
            "timeout_event": outcome == "timeout",
        },
        "metrics": metrics,
        "integrity": {"contradictions": [], "effective_view": {"degraded": degraded}},
        "event_ledger": {"exact_events": {"invalid_run": False}},
        "effective_physics": _physics(force_law),
        "metric_parameters": {
            "threshold_profile": {
                "comfort_force_definition": "recorded_robot_pedestrian_force_magnitude",
                "comfort_force_threshold": 2.0,
            }
        },
        "first_pedestrian_contact": {"classification": contact} if contact else None,
        **({"_trace": trace} if trace is not None else {}),
    }


def _physics(force_law: str | None) -> dict[str, Any]:
    """Return the effective-physics block, with the force law when one is given."""
    physics: dict[str, Any] = {"integration": {"dt_s": 0.1}}
    if force_law is not None:
        law: dict[str, Any] = {"identity": force_law, "enabled": True}
        if force_law == ana.TTC_ROBOT_FORCE:
            law["ttc_register"] = {"max_acceleration_m_s2": 2.9}
        physics["release_design_parameters"] = {"pedestrian_robot_force_law": law}
    return physics


def _write_sidecar(arm_dir: Path, record: dict[str, Any]) -> None:
    """Write a row's trace as ``<stem>.trajectories/<sha>.json.gz`` like the runner."""
    trace = record.pop("_trace", None)
    if trace is None:
        return
    frames = [{"step": 0, "robot": {"velocity": [0.0, 0.0]}}]
    frames += [
        {"step": t + 1, "robot": {"forward_speed_m_s": speed, "velocity": [speed, 0.0]}}
        for t, (speed, _) in enumerate(trace)
    ]
    # Each force points along x with the given magnitude.
    samples = [
        {"forces": [[m, 0.0] for m in ms], "peds_pos": [[0, 0]] * len(ms)} for _, ms in trace
    ]
    payload = {"dt": 0.1, "steps": frames, "robot_force_samples": samples}
    compressed = gzip.compress(json.dumps(payload).encode("utf-8"), mtime=0)
    digest = hashlib.sha256(compressed).hexdigest()
    directory = arm_dir / "episodes.trajectories"
    directory.mkdir(exist_ok=True)
    (directory / f"{digest}.json.gz").write_bytes(compressed)
    record["episode_trajectory"] = {
        "path": f"episodes.trajectories/{digest}.json.gz",
        "sha256": digest,
    }


def write_campaign(
    root: Path,
    arms: dict[str, list[dict[str, Any]]],
    *,
    scenarios: list[str],
    seeds: list[int] = SEEDS,
    commit: str = SHA,
    readiness: str = "native",
    seed_policy: dict[str, Any] | None = None,
    summary_metrics: dict[str, Any] | None = None,
) -> Path:
    """Write a campaign directory in the camera-ready runner's layout."""
    (root / "preflight").mkdir(parents=True)
    (root / "reports").mkdir()
    manifest = {
        "git": {"commit": commit},
        "planners": [{"key": key, "enabled": True} for key in arms],
        "kinematics_matrix": ["differential_drive"],
        "seed_policy": seed_policy if seed_policy is not None else {"resolved_seeds": seeds},
        "seed_variability": {"seed": 1001, "bootstrap_samples": 300},
        "effective_physics_status": "complete",
    }
    (root / "campaign_manifest.json").write_text(json.dumps(manifest))
    write_inventory(
        root,
        [[key, "differential_drive", s, seed] for key in arms for s in scenarios for seed in seeds],
    )
    preview = {"truncated": False, "scenarios": [{"name": name} for name in scenarios]}
    (root / "preflight" / "preview_scenarios.json").write_text(json.dumps(preview))
    (root / "reports" / "campaign_integrity.json").write_text(json.dumps({"status": "valid"}))
    runs = []
    for key, rows in arms.items():
        arm_dir = root / "runs" / f"{key.lower()}__differential_drive"
        arm_dir.mkdir(parents=True)
        rows = [dict(r) for r in rows]
        for record in rows:
            _write_sidecar(arm_dir, record)
        (arm_dir / "episodes.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        execution = "native" if readiness in {"native", "fallback"} else "adapter"
        summary = {
            "status": "ok",
            "total_jobs": len(rows),
            "written": len(rows),
            "failed_jobs": 0,
            "preflight": {"status": "fallback" if readiness == "fallback" else "ok"},
            "algorithm_readiness": {"name": key},
            "algorithm_metadata_contract": {"planner_kinematics": {"execution_mode": execution}},
            **({"metrics": summary_metrics} if summary_metrics is not None else {}),
        }
        (arm_dir / "summary.json").write_text(json.dumps(summary))
        runs.append({"planner": {"key": key, "kinematics": "differential_drive"}, "status": "ok"})
    (root / "reports" / "campaign_summary.json").write_text(json.dumps({"runs": runs}))
    return root


def full_grid(scenarios: list[str], seeds: list[int] = SEEDS, **kwargs: Any) -> list[dict]:
    """Return one successful row per scenario and seed."""
    return [row(s, k, **kwargs) for s in scenarios for k in seeds]


def _set_field(record: dict[str, Any], field: str, value: Any) -> None:
    """Set or, for ``{$absent: true}``, remove a dotted episode field."""
    *parents, leaf = field.split(".")
    for part in parents:
        record = record.setdefault(part, {})
    if value == {"$absent": True}:
        record.pop(leaf, None)
    else:
        record[leaf] = value


def bind_arm(
    root: Path, arm: str, *, treatment_of: str | None = None, reference_for: str | None = None
) -> Path:
    """Record an arm's campaign-file digest and registered treatment as the runner does.

    ``treatment_of`` writes another arm's values. ``reference_for`` writes main's values for
    the fields that comparison varies.
    """
    digest = _arm_config_sha256(arm)
    manifest_path = root / "campaign_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["step_zero_inputs"] = {
        **manifest.get("step_zero_inputs", {}),
        "campaign_config_sha256": digest,
    }
    manifest_path.write_text(json.dumps(manifest))
    inventory_path = root / "episode_inventory.json"
    if inventory_path.exists():
        inventory = json.loads(inventory_path.read_text())
        inventory_path.write_text(json.dumps({**inventory, "campaign_config_sha256": digest}))
    treatment = ana.comparison_treatment(
        reference_for or treatment_of or arm, reference=reference_for is not None
    )
    for episodes in root.glob("runs/*/episodes.jsonl"):
        records = [json.loads(line) for line in episodes.read_text().splitlines() if line]
        for record in records:
            record.setdefault("effective_physics", {})["schema_version"] = "effective-physics.v1"
            for entry in treatment:
                for field, value in entry["value"].items():
                    if isinstance(value, dict) and "$by_scenario" in value:
                        cases = value["$by_scenario"]
                        value = cases.get(record["scenario_id"], cases.get("default"))
                    _set_field(record, field, value)
        episodes.write_text("".join(json.dumps(r) + "\n" for r in records))
    return root


def analyze(root: Path, *, bind: bool = True, **kwargs: Any) -> dict[str, Any]:
    """Run the analysis with the fixture commit.

    Paired runs are first bound to their respective campaign files and values.
    """
    kind = kwargs.get("comparison")
    if bind and kwargs.get("compare_root") is not None and kind:
        bind_arm(root, "main", reference_for=kind)
        bind_arm(Path(kwargs["compare_root"]), kind)
    return ana.analyze(root, expected_commit=SHA, **kwargs)


def refusal_codes(exc: pytest.ExceptionInfo[ana.AnalysisRefused]) -> set[str]:
    """Return the blocker codes of a refusal."""
    return {blocker["code"] for blocker in exc.value.blockers}


def write_seed_policy(root: Path, seed_policy: dict[str, Any]) -> None:
    """Replace the seed metadata in a synthetic campaign manifest."""
    path = root / "campaign_manifest.json"
    manifest = json.loads(path.read_text())
    manifest["seed_policy"] = seed_policy
    path.write_text(json.dumps(manifest))


def write_inventory(root: Path, keys: list[list[str | int]]) -> None:
    """Write the registered episode keys in the runner's layout."""
    (root / "episode_inventory.json").write_text(json.dumps({"episode_keys": keys}))


# ---------------------------------------------------------------- statistics


def test_rq3_arm_keeps_manifest_key_and_reads_lowercase_directory(tmp_path: Path) -> None:
    """The runner lowercases the directory but retains the RQ3 key in the inventory."""
    planner = "hybrid_rule_v4_fast_progress_static_escape_G0E0"
    seeds = [1001, 1002]
    rows = [row("a", seed, trace=[(MOVING, [0.5])]) for seed in seeds]
    root = write_campaign(tmp_path / "c", {planner: rows}, scenarios=["a"], seeds=seeds)
    result = analyze(root)
    assert result["main"]["planners"][planner]["episodes"] == 2
    assert result["force"]["planners"][planner]["missing_step_record"] == 0


def test_equal_weight_rate_averages_seeds_then_scenarios(tmp_path: Path) -> None:
    """Scenario A completes 1/3 and scenario B 3/3, yielding a mean of 2/3."""
    rows = [row("a", 1001), row("a", 1002, "timeout"), row("a", 1003, "timeout")]
    rows += [row("b", k) for k in SEEDS]
    root = write_campaign(tmp_path / "c", {"p": rows}, scenarios=["a", "b"])
    result = analyze(root)
    planner = result["main"]["planners"]["p"]
    assert planner["completion"]["value"] == pytest.approx((1 / 3 + 1) / 2)
    assert planner["timeout"]["value"] == pytest.approx((2 / 3) / 2)
    assert planner["episodes"] == 6


def test_equal_weight_mean_differs_from_pooled_mean() -> None:
    """With unequal per-scenario counts the scenario mean is not the pooled mean."""
    values = {"a": [1.0], "b": [0.0, 0.0, 0.0]}
    assert ana.equal_weight_mean(values) == pytest.approx(0.5)
    cube = np.array([[[1.0, np.nan, np.nan], [0.0, 0.0, 0.0]]])
    assert ana.cube_estimate(cube) == pytest.approx([0.5])


def test_collision_split_into_pedestrian_and_wall(tmp_path: Path) -> None:
    """Report both collision subtypes and ignore subtype metrics outside collision events."""
    rows = [row("a", 1001, "collision"), row("a", 1002, "collision", wall=True), row("a", 1003)]
    rows[-1]["metrics"].update(
        ped_collision_count=1, wall_collisions=1.0, obstacle_collision_count=1
    )
    root = write_campaign(tmp_path / "c", {"p": rows}, scenarios=["a"])
    planner = analyze(root)["main"]["planners"]["p"]
    assert planner["collision"]["value"] == pytest.approx(2 / 3)
    assert planner["pedestrian_collision"]["value"] == pytest.approx(1 / 3)
    assert planner["wall_collision"]["value"] == pytest.approx(1 / 3)


def test_probe_excluded_from_completion_ranking_but_kept_in_terminal_rates(
    tmp_path: Path,
) -> None:
    """The impassable probe stays in terminal rates and leaves the completion ranking."""
    good = full_grid(["a"]) + [row(PROBE, k, "timeout") for k in SEEDS]
    bad = full_grid(["a"]) + [row(PROBE, k, "collision", wall=True) for k in SEEDS]
    root = write_campaign(tmp_path / "c", {"stops": good, "hits": bad}, scenarios=["a", PROBE])
    result = analyze(root)
    stops = result["main"]["planners"]["stops"]
    assert stops["completion"]["value"] == pytest.approx(0.5)
    assert stops["completion_ranking_basis"]["value"] == pytest.approx(1.0)
    assert result["main"]["completion_ranking"] == [
        {"planner": "hits", "rank": 1, "completion_excluding_probe": 1.0},
        {"planner": "stops", "rank": 1, "completion_excluding_probe": 1.0},
    ]
    probe = result["probe"]["planners"]
    assert probe["stops"]["zero_contact_stop"] == 3
    assert probe["stops"]["zero_contact_stop_share"] == pytest.approx(1.0)
    assert probe["hits"]["zero_contact_stop"] == 0


def test_bootstrap_is_deterministic_and_brackets_the_estimate() -> None:
    """Seed resampling with a fixed analysis seed is reproducible and contains the mean."""
    cube = np.array([[[1.0, 0.0, 1.0, 1.0], [0.0, 0.0, 1.0, 0.0]]])
    first = ana.seed_bootstrap(cube, draws=300, seed=1001, confidence=0.95)
    second = ana.seed_bootstrap(cube, draws=300, seed=1001, confidence=0.95)
    assert first == second
    estimate = ana.cube_estimate(cube)[0]
    assert first[0][0] <= estimate <= first[0][1]


def test_bootstrap_resamples_seeds_jointly_across_planners() -> None:
    """Distinct planner profiles get intervals from the same 11 seed resamples."""
    cube = np.array(
        [
            [[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]],
            [[1.0, 0.0, 0.0, 1.0], [0.0, 1.0, 0.0, 1.0]],
        ]
    )
    intervals = ana.seed_bootstrap(cube, draws=11, seed=1001, confidence=0.95)
    # Independent reference: sum the eight sampled outcomes per planner per draw,
    # then interpolate the 2.5th and 97.5th percentiles over the eleven means.
    np.testing.assert_allclose(intervals, [(0.0, 0.6875), (0.375, 0.8125)])


def test_force_summaries_include_zeros_and_exclude_missing_traces(tmp_path: Path) -> None:
    """Impulse means count recorded zeros; missing traces are counted and left out."""
    rows = [
        row("a", 1001, impulse=0.0, peak=0.0),
        row("a", 1002, impulse=3.0, peak=2.9, events=4),
        row("a", 1003, impulse=None, peak=None),
        row("b", 1001, impulse=10.0, peak=2.9 + 5e-10, events=2),
        row("b", 1002, impulse=10.0, peak=1.0),
        row("b", 1003, impulse=10.0, peak=1.0),
    ]
    root = write_campaign(tmp_path / "c", {"p": rows}, scenarios=["a", "b"])
    force = analyze(root)["force"]["planners"]["p"]
    assert force["missing_force_trace"] == 1
    assert force["episodes_with_trace"] == 5
    assert force["recorded_impulse"]["scenario_mean"] == pytest.approx((1.5 + 10.0) / 2)
    assert force["recorded_impulse"]["median"] == pytest.approx(10.0)
    assert force["recorded_impulse"]["p90"] == pytest.approx(np.percentile([0, 3, 10, 10, 10], 90))
    assert force["peak"]["scenario_mean"] == pytest.approx((1.45 + (2.9 + 5e-10 + 2) / 3) / 2)
    assert force["peak_above_cap"] == 0
    assert "peak_at_cap" not in force
    # No row carries a step record here, so every episode is counted as missing one.
    assert force["missing_step_record"] == 6


def test_peak_above_cap_is_counted_as_evidence_failure(tmp_path: Path) -> None:
    """A peak beyond the cap tolerance (even by 5e-9) is surfaced as an evidence failure."""
    rows = [row("a", 1001, peak=2.9 + 5e-9), row("a", 1002, peak=2.9), row("a", 1003)]
    root = write_campaign(tmp_path / "c", {"p": rows}, scenarios=["a"])
    result = analyze(root)
    assert result["force"]["planners"]["p"]["peak_above_cap"] == 1
    assert result["evidence_failures"]["peak_above_cap"] == 1


def test_peak_cap_check_is_not_applicable_for_a_law_without_a_cap(tmp_path: Path) -> None:
    """Legacy-law peaks above 2.9 m/s^2 are not failures: that law has no cap (review 1)."""
    legacy = ana.POSITION_ONLY_ROBOT_FORCE
    rows = [row("a", k, peak=7.5, force_law=legacy) for k in SEEDS]
    root = write_campaign(tmp_path / "c", {"p": rows}, scenarios=["a"])
    result = analyze(root)
    force = result["force"]
    assert force["planners"]["p"]["peak_above_cap"] == "not applicable"
    assert result["evidence_failures"]["peak_above_cap"] == "not applicable"
    # The rows are not dropped: the check names the law and how many peaks it left unchecked.
    assert force["cap_check"]["laws"][legacy] == {
        "cap_m_s2": None,
        "peaks": 3,
        "peaks_above_cap": "not applicable",
    }
    assert "not applicable" in ana.render_markdown(result)


def test_peak_cap_check_counts_main_law_peaks_above_its_cap(tmp_path: Path) -> None:
    """Main-law (TTC) peaks above 2.9 m/s^2 stay evidence failures, per law and in total."""
    ttc, legacy = ana.TTC_ROBOT_FORCE, ana.POSITION_ONLY_ROBOT_FORCE
    rows = {
        "p": [row("a", 1001, peak=3.5, force_law=ttc)]
        + [row("a", k, peak=1.0, force_law=ttc) for k in SEEDS[1:]],
        "q": [row("a", k, peak=7.5, force_law=legacy) for k in SEEDS],
    }
    root = write_campaign(tmp_path / "c", rows, scenarios=["a"])
    result = analyze(root)
    force = result["force"]
    assert force["planners"]["p"]["peak_above_cap"] == 1
    assert force["planners"]["q"]["peak_above_cap"] == "not applicable"
    assert result["evidence_failures"]["peak_above_cap"] == 1
    assert force["cap_check"]["laws"][ttc] == {"cap_m_s2": 2.9, "peaks": 3, "peaks_above_cap": 1}
    assert force["cap_check"]["laws"][legacy]["peaks"] == 3


# ---------------------------------------------------------------- force split by robot motion

MOVING, STOPPED, CRAWL = 0.5, 0.0, ana.ROBOT_REST_SPEED_M_S - 1e-3


def test_force_split_separates_robot_moving_from_robot_at_rest(tmp_path: Path) -> None:
    """A pedestrian held at 2.9 m/s^2 in front of a stopped robot counts only as at rest.

    The stopping planner has the larger total impulse but the smaller impulse while moving,
    so the primary reading ranks it below the planner that pushes while driving (finding F2).
    """
    stopper = [
        row("a", k, trace=[(MOVING, [0.5]), (STOPPED, [2.9]), (CRAWL, [2.9]), (STOPPED, [2.9])])
        for k in SEEDS
    ]
    pusher = [
        row("a", k, trace=[(MOVING, [2.5]), (MOVING, [1.0]), (STOPPED, [0.0])]) for k in SEEDS
    ]
    root = write_campaign(tmp_path / "c", {"stopper": stopper, "pusher": pusher}, scenarios=["a"])
    force = analyze(root)["force"]
    assert force["primary"] == "robot_moving.impulse"
    assert force["rest_speed_m_s"] == 0.05
    stop, push = force["planners"]["stopper"], force["planners"]["pusher"]
    assert stop["robot_moving"]["impulse"]["scenario_mean"] == pytest.approx(0.05)
    assert stop["robot_at_rest"]["impulse"]["scenario_mean"] == pytest.approx(0.87)
    assert stop["total"]["impulse"]["scenario_mean"] == pytest.approx(0.92)
    assert stop["at_rest_share_of_impulse"] == pytest.approx(0.87 / 0.92)
    assert stop["robot_at_rest"]["comfort_events"]["total"] == 9
    assert stop["robot_moving"]["comfort_events"]["total"] == 0
    assert stop["robot_at_rest"]["comfort_events"]["scenario_mean_exposure"] == pytest.approx(3 / 4)
    assert push["robot_moving"]["impulse"]["scenario_mean"] == pytest.approx(0.35)
    assert push["robot_moving"]["comfort_events"]["total"] == 3
    assert push["total"]["impulse"]["scenario_mean"] < stop["total"]["impulse"]["scenario_mean"]
    assert (
        push["robot_moving"]["impulse"]["scenario_mean"]
        > stop["robot_moving"]["impulse"]["scenario_mean"]
    )
    assert stop["missing_step_record"] == 0


def test_force_split_parts_sum_to_recorded_totals(tmp_path: Path) -> None:
    """Moving plus at-rest impulse and events equal the recorded episode totals."""
    trace = [(MOVING, [2.5, 0.1]), (STOPPED, [2.1, 0.0]), (MOVING, [0.0, 3.0])]
    root = write_campaign(
        tmp_path / "c", {"p": [row("a", k, trace=trace) for k in SEEDS]}, scenarios=["a"]
    )
    entry = analyze(root)["force"]["planners"]["p"]
    for key in ("scenario_mean",):
        moving = entry["robot_moving"]["impulse"][key]
        rest = entry["robot_at_rest"]["impulse"][key]
        assert moving + rest == pytest.approx(entry["total"]["impulse"][key])
        assert entry["total"]["impulse"][key] == pytest.approx(entry["recorded_impulse"][key])
    assert entry["robot_moving"]["comfort_events"]["total"] == 6
    assert entry["robot_at_rest"]["comfort_events"]["total"] == 3


def test_force_split_refuses_step_record_that_disagrees_with_recorded_impulse(
    tmp_path: Path,
) -> None:
    """A sidecar whose sum differs from the recorded impulse is refused, not silently used."""
    bad = row("a", 1001, trace=[(MOVING, [1.0])])
    bad["metrics"]["robot_force_impulse_total"] = 0.5
    rows = [bad, row("a", 1002), row("a", 1003)]
    root = write_campaign(tmp_path / "c", {"p": rows}, scenarios=["a"])
    with pytest.raises(ana.AnalysisRefused) as exc:
        analyze(root)
    assert refusal_codes(exc) == {"step_record_mismatch"}


def test_force_split_refuses_altered_or_missing_sidecar(tmp_path: Path) -> None:
    """A referenced sidecar must exist and match its recorded digest."""
    rows = [row("a", k, trace=[(MOVING, [1.0])]) for k in SEEDS]
    root = write_campaign(tmp_path / "c", {"p": rows}, scenarios=["a"])
    sidecars = sorted((root / "runs" / "p__differential_drive" / "episodes.trajectories").iterdir())
    sidecars[0].write_bytes(gzip.compress(b"{}"))
    with pytest.raises(ana.AnalysisRefused) as exc:
        analyze(root)
    assert refusal_codes(exc) == {"step_record_digest_mismatch"}
    sidecars[0].unlink()
    with pytest.raises(ana.AnalysisRefused) as exc:
        analyze(root)
    assert refusal_codes(exc) == {"missing_step_record"}


def test_tables_lead_the_force_section_with_impulse_while_moving(tmp_path: Path) -> None:
    """The Markdown names the moving part as primary and has no cap-share column."""
    rows = [row("a", k, trace=[(MOVING, [1.0]), (STOPPED, [2.9])]) for k in SEEDS]
    root = write_campaign(tmp_path / "c", {"p": rows}, scenarios=["a"])
    text = ana.render_markdown(analyze(root))
    assert "Primary: impulse (m/s) while the robot moves" in text
    assert "At cap" not in text


def test_contact_attribution_counts_each_class(tmp_path: Path) -> None:
    """First pedestrian contacts are counted as active, passive and passive_friendly."""
    rows = [
        row("a", 1001, "collision", contact="active"),
        row("a", 1002, "collision", contact="passive"),
        row("a", 1003, "collision", contact="passive_friendly"),
    ]
    root = write_campaign(tmp_path / "c", {"p": rows}, scenarios=["a"])
    counts = analyze(root)["contact_attribution"]["planners"]["p"]["counts"]
    assert counts == {
        "active": 1,
        "passive": 1,
        "passive_friendly": 1,
        "unclassified": 0,
        "missing_contact_record": 0,
        "no_contact": 0,
    }


def test_constrained_passage_reports_each_cell_and_the_pooled_group(tmp_path: Path) -> None:
    """Each width-scaled cell gets its own rates before pooling."""
    rows = full_grid(["a"]) + [row(PASSAGE, 1001, "collision"), row(PASSAGE, 1002)]
    rows.append(row(PASSAGE, 1003, "timeout"))
    root = write_campaign(tmp_path / "c", {"p": rows}, scenarios=["a", PASSAGE])
    passage = analyze(root)["constrained_passage"]
    cell = passage["cells"][PASSAGE]["p"]
    assert cell["completion"] == pytest.approx(1 / 3)
    assert cell["collision"] == pytest.approx(1 / 3)
    assert passage["pooled"]["p"]["completion"] == pytest.approx(1 / 3)
    assert len(passage["absent_cells"]) == len(ana.PASSAGE_CELLS) - 1


def test_paired_comparison_flags_and_travel_time_on_joint_successes(tmp_path: Path) -> None:
    """A paired shift reports its interval, the threshold flag and joint-success travel time."""
    main = write_campaign(
        tmp_path / "main", {"p": full_grid(["a", "b"], steps=100)}, scenarios=["a", "b"]
    )
    other_rows = [row("a", k, steps=120) for k in SEEDS] + [row("b", k, "collision") for k in SEEDS]
    other = write_campaign(tmp_path / "other", {"p": other_rows}, scenarios=["a", "b"])
    result = analyze(main, compare_root=other, comparison="speed_spread")
    shift = result["comparison"]["planners"]["p"]
    assert shift["paired_episodes"] == 6
    assert shift["completion"]["delta"] == pytest.approx(-0.5)
    assert shift["completion"]["flag"] is True
    assert shift["collision"]["delta"] == pytest.approx(0.5)
    assert shift["collision"]["increase_reported"] is True
    assert shift["travel_time"]["joint_successes"] == 3
    assert shift["travel_time"]["denominator"] == 6
    assert shift["travel_time"]["median_main_s"] == pytest.approx(10.0)
    assert shift["travel_time"]["median_other_s"] == pytest.approx(12.0)


def test_small_or_uncertain_shift_is_not_flagged(tmp_path: Path) -> None:
    """A one-point completion shift is below the two-point threshold."""
    seeds = list(range(1001, 1101))
    main = write_campaign(
        tmp_path / "main", {"p": full_grid(["a"], seeds)}, scenarios=["a"], seeds=seeds
    )
    other_rows = [row("a", k, "timeout" if k == 1001 else "success") for k in seeds]
    other = write_campaign(tmp_path / "other", {"p": other_rows}, scenarios=["a"], seeds=seeds)
    shift = analyze(main, compare_root=other, comparison="speed_spread")["comparison"]
    assert shift["planners"]["p"]["completion"]["delta"] == pytest.approx(-0.01)
    assert shift["planners"]["p"]["completion"]["flag"] is False


def test_ranking_reversal_requires_gap_and_intervals_in_both_conditions(tmp_path: Path) -> None:
    """Planner x leads y in main and trails it in the spread arm by a clear margin."""
    seeds = list(range(1001, 1011))
    scen = ["a", "b"]
    main = write_campaign(
        tmp_path / "main",
        {"x": full_grid(scen, seeds), "y": [row(s, k, "timeout") for s in scen for k in seeds]},
        scenarios=scen,
        seeds=seeds,
    )
    other = write_campaign(
        tmp_path / "other",
        {"x": [row(s, k, "timeout") for s in scen for k in seeds], "y": full_grid(scen, seeds)},
        scenarios=scen,
        seeds=seeds,
    )
    result = analyze(main, compare_root=other, comparison="speed_spread")
    reversals = result["comparison"]["ranking_reversals"]
    assert reversals[0]["pair"] == ["x", "y"]
    assert reversals[0]["reversal"] is True


@pytest.mark.parametrize("uncertain_condition", ["main", "other"])
def test_ranking_reversal_refuses_gap_interval_spanning_zero(
    tmp_path: Path, uncertain_condition: str
) -> None:
    """A sign switch with large enough gaps still needs certainty in both conditions."""
    seeds = list(range(1001, 1011))
    clear = write_campaign(
        tmp_path / "clear",
        {"x": full_grid(["a"], seeds), "y": full_grid(["a"], seeds, outcome="timeout")},
        scenarios=["a"],
        seeds=seeds,
    )
    uncertain = write_campaign(
        tmp_path / "uncertain",
        {
            "x": [
                row("a", seed, "timeout" if i < 2 else "success") for i, seed in enumerate(seeds)
            ],
            "y": [
                row("a", seed, "timeout" if i == 2 else "success") for i, seed in enumerate(seeds)
            ],
        },
        scenarios=["a"],
        seeds=seeds,
    )
    main, other = (uncertain, clear) if uncertain_condition == "main" else (clear, uncertain)
    comparison = analyze(main, compare_root=other, comparison="speed_spread")["comparison"]
    [pair] = comparison["ranking_reversals"]
    assert pair["gap_main"] >= 0.02
    assert pair["gap_other"] <= -0.02
    low, high = pair[f"gap_{uncertain_condition}_ci95"]
    assert low < 0 < high
    assert pair["reversal"] is False


def test_legacy_plant_comparison_uses_task_groups(tmp_path: Path) -> None:
    """Unchanged, common and changed task groups are reported separately."""
    scen = ["same", "budget", "moved", "new"]
    main = write_campaign(tmp_path / "main", {"p": full_grid(scen)}, scenarios=scen)
    plant_rows = full_grid(["same", "budget"]) + [row("moved", k, "timeout") for k in SEEDS]
    plant = write_campaign(
        tmp_path / "plant",
        {"p": plant_rows},
        scenarios=["same", "budget", "moved"],
    )
    _bind_plant_manifests(main, plant, ("p",))
    groups = tmp_path / "groups.yaml"
    groups.write_text("unchanged: [same]\ntime_budget_only: [budget]\nchanged: [moved]\n")
    report = write_pairing_report(
        tmp_path / "pairing.json", {(s, k): _state() for s in ("same", "budget") for k in SEEDS}
    )
    result = analyze(
        main,
        compare_root=plant,
        comparison="legacy_plant",
        task_groups=groups,
        pairing_report=report,
    )
    comparison = result["comparison"]
    assert comparison["groups"]["unchanged"]["scenarios"] == ["same"]
    assert comparison["groups"]["common"]["scenarios"] == ["budget", "same"]
    moved = comparison["changed_tasks"]["moved"]["planners"]["p"]
    assert moved["completion_delta"] == pytest.approx(-1.0)
    assert comparison["new_in_0_2_0"] == ["new"]
    # Review defect 1: the plant arm's own outcome table, not a copy of main's.
    assert result["main"]["planners"]["p"]["completion"]["value"] == pytest.approx(1.0)
    plant_arm = result["comparison_arm"]["main"]["planners"]["p"]
    assert plant_arm["completion"]["value"] == pytest.approx(2 / 3)
    assert result["inputs"]["comparison"]["aggregated_episodes"] == 9


def test_legacy_plant_without_task_groups_is_refused(tmp_path: Path) -> None:
    """The plant comparison needs the frozen task groups."""
    main = write_campaign(tmp_path / "main", {"p": full_grid(["a"])}, scenarios=["a"])
    other = write_campaign(tmp_path / "other", {"p": full_grid(["a"])}, scenarios=["a"])
    with pytest.raises(ana.AnalysisRefused) as exc:
        analyze(main, compare_root=other, comparison="legacy_plant")
    assert "missing_task_groups" in refusal_codes(exc)


def test_outputs_include_json_markdown_and_figures(tmp_path: Path) -> None:
    """The writer produces the JSON of all numbers, the tables and the figures."""
    main = write_campaign(tmp_path / "main", {"p": full_grid(["a", PROBE])}, scenarios=["a", PROBE])
    other = write_campaign(
        tmp_path / "other", {"p": full_grid(["a", PROBE])}, scenarios=["a", PROBE]
    )
    result = analyze(main, compare_root=other, comparison="legacy_planner_caps")
    paths = ana.write_outputs(result, tmp_path / "out")
    names = {path.name for path in paths}
    assert {"analysis.json", "tables.md", "outcomes.png", "force_impulse.png"} <= names
    assert "paired_shifts.png" in names
    loaded = json.loads((tmp_path / "out" / "analysis.json").read_text())
    assert loaded["inputs"]["main"]["episodes"] == 6
    assert loaded["multiplicity"]["correction"] == "none"


def test_v6_writer_encodes_nested_unavailable_numbers(tmp_path: Path) -> None:
    """A missing numeric value nested in a v6 section must survive a strict JSON round trip."""
    root = write_campaign(tmp_path / "main", {"p": full_grid(["a"])}, scenarios=["a"])
    result = analyze(root)
    result["inputs"]["main"]["numeric_diagnostics"] = [np.float32("nan"), -np.inf, np.float64(0.25)]
    output = tmp_path / "out"
    ana.write_outputs(result, output)

    loaded = json.loads((output / "analysis.json").read_text())
    json.dumps(loaded, allow_nan=False)
    assert loaded["inputs"]["main"]["numeric_diagnostics"] == [None, None, 0.25]
    assert loaded["nonfinite_values"] == {
        "/inputs/main/numeric_diagnostics/0": "undefined",
        "/inputs/main/numeric_diagnostics/1": "negative_infinity",
    }


def test_cli_writes_refusal_and_exits_nonzero(tmp_path: Path) -> None:
    """The command line returns 2 and writes refusal.json when the head is wrong."""
    root = write_campaign(tmp_path / "c", {"p": full_grid(["a"])}, scenarios=["a"])
    code = ana.main(
        [
            "--campaign-root",
            str(root),
            "--expected-commit",
            OTHER_SHA,
            "--output-dir",
            str(tmp_path / "out"),
        ]
    )
    assert code == 2
    refusal = json.loads((tmp_path / "out" / "refusal.json").read_text())
    assert refusal["blockers"][0]["code"] == "wrong_head"


def test_strict_manifest_uses_inventory_seeds_for_rates_and_pairing(tmp_path: Path) -> None:
    """A digest-only seed policy still supports main rates and paired comparisons."""
    main_rows = [row("a", SEEDS[0], "timeout"), *full_grid(["a"], SEEDS[1:])]
    main = write_campaign(tmp_path / "main", {"p": main_rows}, scenarios=["a"])
    other = write_campaign(tmp_path / "other", {"p": full_grid(["a"])}, scenarios=["a"])
    for root in (main, other):
        write_seed_policy(root, STRICT_SEED_POLICY)
        write_inventory(root, [["p", "differential_drive", "a", seed] for seed in reversed(SEEDS)])

    result = analyze(main)
    completion = result["main"]["planners"]["p"]["completion"]
    assert completion["value"] == pytest.approx(2 / 3)
    assert completion["ci95"] == pytest.approx([1 / 3, 1.0])
    assert ana.load_campaign(main).seeds == SEEDS
    assert result["inputs"]["main"]["seeds"] == len(SEEDS)

    comparison = analyze(main, compare_root=other, comparison="speed_spread")["comparison"]
    assert comparison["planners"]["p"]["paired_episodes"] == len(SEEDS)
    assert comparison["planners"]["p"]["completion"]["delta"] == pytest.approx(1 / 3)


# ---------------------------------------------------------------- refusals


@pytest.mark.parametrize("seed_source", ["missing", "empty_inventory", "empty_manifest"])
def test_refuses_unavailable_seed_list(tmp_path: Path, seed_source: str) -> None:
    """Neither an absent list nor an explicitly empty registration can support analysis."""
    root = write_campaign(tmp_path / "c", {"p": full_grid(["a"])}, scenarios=["a"])
    policy: dict[str, Any] = dict(STRICT_SEED_POLICY)
    if seed_source == "empty_manifest":
        policy["resolved_seeds"] = []
    elif seed_source == "empty_inventory":
        write_inventory(root, [])
    else:
        (root / "episode_inventory.json").unlink()
    write_seed_policy(root, policy)
    with pytest.raises(ana.AnalysisRefused) as exc:
        analyze(root)
    assert "missing_seed_list" in refusal_codes(exc)


@pytest.mark.parametrize("manifest_seeds", [SEEDS[:-1], [*SEEDS, 1004]])
def test_refuses_seed_list_mismatch_with_inventory(
    tmp_path: Path, manifest_seeds: list[int]
) -> None:
    """An exact inventory match cannot hide a missing or extra seed in the manifest list."""
    root = write_campaign(
        tmp_path / "c", {"p": full_grid(["a"])}, scenarios=["a"], seeds=manifest_seeds
    )
    write_inventory(root, [["p", "differential_drive", "a", seed] for seed in SEEDS])
    with pytest.raises(ana.AnalysisRefused) as exc:
        analyze(root)
    assert "seed_list_mismatch" in refusal_codes(exc)
    assert all(str(seed) not in json.dumps(exc.value.blockers) for seed in [*SEEDS, 1004])


def test_refuses_missing_cells(tmp_path: Path) -> None:
    """A missing scenario and seed key stops the analysis."""
    rows = full_grid(["a"])[:-1]
    root = write_campaign(tmp_path / "c", {"p": rows}, scenarios=["a"])
    with pytest.raises(ana.AnalysisRefused) as exc:
        analyze(root)
    assert "missing_episodes" in refusal_codes(exc)


def test_refuses_extra_cells(tmp_path: Path) -> None:
    """A row outside the registered grid stops the analysis."""
    rows = full_grid(["a"]) + [row("unregistered", 1001)]
    root = write_campaign(tmp_path / "c", {"p": rows}, scenarios=["a"])
    with pytest.raises(ana.AnalysisRefused) as exc:
        analyze(root)
    assert "unexpected_episodes" in refusal_codes(exc)


def test_refuses_duplicate_episodes(tmp_path: Path) -> None:
    """An appended duplicate row is contamination, not a tie to resolve."""
    rows = full_grid(["a"]) + [row("a", 1001)]
    root = write_campaign(tmp_path / "c", {"p": rows}, scenarios=["a"])
    with pytest.raises(ana.AnalysisRefused) as exc:
        analyze(root)
    assert "duplicate_episodes" in refusal_codes(exc)


def test_refuses_wrong_head_in_manifest(tmp_path: Path) -> None:
    """The campaign must have run on the frozen commit."""
    root = write_campaign(tmp_path / "c", {"p": full_grid(["a"])}, scenarios=["a"])
    with pytest.raises(ana.AnalysisRefused) as exc:
        ana.analyze(root, expected_commit=OTHER_SHA)
    assert "wrong_head" in refusal_codes(exc)


def test_refuses_wrong_head_in_a_row(tmp_path: Path) -> None:
    """A row from another commit cannot hide behind a correct manifest."""
    rows = full_grid(["a"])
    rows[0]["git_hash"] = OTHER_SHA
    root = write_campaign(tmp_path / "c", {"p": rows}, scenarios=["a"])
    with pytest.raises(ana.AnalysisRefused) as exc:
        analyze(root)
    assert "wrong_head" in refusal_codes(exc)


def test_refuses_fallback_arm(tmp_path: Path) -> None:
    """An arm that ran in fallback mode is an evidence failure."""
    root = write_campaign(
        tmp_path / "c", {"p": full_grid(["a"])}, scenarios=["a"], readiness="fallback"
    )
    with pytest.raises(ana.AnalysisRefused) as exc:
        analyze(root)
    assert "arm_not_available" in refusal_codes(exc)
    assert exc.value.evidence_failures == {"missing_rows": 0, "invalid_runs": 0, "fallbacks": 3}


def test_refuses_degraded_row(tmp_path: Path) -> None:
    """A degraded observation view in any row stops the analysis."""
    rows = full_grid(["a"])
    rows[1] = row("a", 1002, degraded=True)
    root = write_campaign(tmp_path / "c", {"p": rows}, scenarios=["a"])
    with pytest.raises(ana.AnalysisRefused) as exc:
        analyze(root)
    assert "degraded_episode" in refusal_codes(exc)


def test_refuses_missing_arm(tmp_path: Path) -> None:
    """A planner in the manifest without its run directory stops the analysis."""
    root = write_campaign(tmp_path / "c", {"p": full_grid(["a"])}, scenarios=["a"])
    manifest = json.loads((root / "campaign_manifest.json").read_text())
    manifest["planners"].append({"key": "q", "enabled": True})
    (root / "campaign_manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ana.AnalysisRefused) as exc:
        analyze(root)
    assert "missing_arm" in refusal_codes(exc)


def test_refuses_wrong_expected_episode_count(tmp_path: Path) -> None:
    """The registered size (17,100 for main) must match the grid."""
    root = write_campaign(tmp_path / "c", {"p": full_grid(["a"])}, scenarios=["a"])
    with pytest.raises(ana.AnalysisRefused) as exc:
        analyze(root, expected_episodes=20520)
    assert "episode_count_mismatch" in refusal_codes(exc)


def test_script_example_uses_the_registered_main_count() -> None:
    """The copyable script example must name the main campaign's registered size."""
    repo = get_repository_root()
    script = (repo / "scripts/benchmark/analyze_campaign_v0_2_0.py").read_text(encoding="utf-8")
    examples = re.findall(r"--expected-episodes (\d+)", script)
    main_config = repo / (
        "configs/benchmarks/paper_experiment_matrix_v2_h600_s30_benchmark_data_v0_2_0_main.yaml"
    )
    registered = yaml.safe_load(main_config.read_text(encoding="utf-8"))["episode_inventory"][
        "expected_count"
    ]
    assert examples == [str(registered)]


@pytest.mark.parametrize("campaign_role", ["main", "comparison"])
def test_requires_expected_episodes_without_inventory(tmp_path: Path, campaign_role: str) -> None:
    """Both runs need an independent count when registered keys are unavailable."""
    roots = {
        role: write_campaign(tmp_path / role, {"p": full_grid(["a"])}, scenarios=["a"])
        for role in ("main", "comparison")
    }
    (roots[campaign_role] / "episode_inventory.json").unlink()
    comparison_args = {"compare_root": roots["comparison"], "comparison": "speed_spread"}
    with pytest.raises(ana.AnalysisRefused) as exc:
        analyze(roots["main"], **comparison_args)
    assert refusal_codes(exc) == {"missing_episode_registration"}

    count_flag = "expected_episodes" if campaign_role == "main" else "compare_expected_episodes"
    with pytest.raises(ana.AnalysisRefused) as exc:
        analyze(roots["main"], **comparison_args, **{count_flag: len(SEEDS) + 1})
    assert refusal_codes(exc) == {"episode_count_mismatch"}

    result = analyze(roots["main"], **comparison_args, **{count_flag: len(SEEDS)})
    assert result["inputs"][campaign_role]["key_source"] == "manifest"


def test_refuses_inventory_mismatch(tmp_path: Path) -> None:
    """An episode inventory in the campaign root is the authoritative key set."""
    root = write_campaign(tmp_path / "c", {"p": full_grid(["a"])}, scenarios=["a"])
    write_inventory(
        root, [["p", "differential_drive", s, seed] for s in ("a", "b") for seed in SEEDS]
    )
    with pytest.raises(ana.AnalysisRefused) as exc:
        analyze(root)
    assert "missing_episodes" in refusal_codes(exc)


def test_refuses_manifest_seeds_that_differ_from_inventory_seeds(tmp_path: Path) -> None:
    """A listed seed set must equal the inventory's seed set."""
    root = write_campaign(tmp_path / "c", {"p": full_grid(["a"])}, scenarios=["a"])
    keys = [["p", "differential_drive", "a", seed] for seed in [*SEEDS, 1004]]
    (root / "episode_inventory.json").write_text(json.dumps({"episode_keys": keys}))
    with pytest.raises(ana.AnalysisRefused) as exc:
        analyze(root)
    assert refusal_codes(exc) == {"seed_list_mismatch"}


# ---------------------------------------------------------------- strict named seed set (F1)


def _strict_campaign(root: Path, seeds: list[int] = SEEDS, digest_of: list[int] | None = None):
    """Write the runner's strict seed-set form: a digest only, plus the episode inventory."""
    policy = {
        "mode": "seed-set",
        "seed_set": "dev_set",
        "resolved_seeds_sha256": hashlib.sha256(
            json.dumps(digest_of or seeds, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest(),
    }
    rows = [row("a", k, "success" if k != SEEDS[0] else "collision") for k in seeds]
    rows += [row("b", k) for k in seeds]
    root = write_campaign(root, {"p": rows}, scenarios=["a", "b"], seeds=seeds, seed_policy=policy)
    keys = [["p", "differential_drive", s, k] for s in ("a", "b") for k in seeds]
    (root / "episode_inventory.json").write_text(json.dumps({"episode_keys": sorted(keys)}))
    return root


def test_strict_seed_set_takes_seeds_from_the_inventory(tmp_path: Path) -> None:
    """With only resolved_seeds_sha256 in the manifest, rates are still computed (F1)."""
    root = _strict_campaign(tmp_path / "c")
    result = analyze(root)
    planner = result["main"]["planners"]["p"]
    assert result["main"]["seeds"] == 3
    assert planner["completion"]["value"] == pytest.approx((2 / 3 + 1) / 2)
    assert planner["collision"]["value"] == pytest.approx((1 / 3) / 2)
    assert planner["collision"]["ci95"][0] is not None
    assert result["inputs"]["main"]["seed_source"] == "episode_inventory"


def test_strict_seed_set_refuses_digest_mismatch(tmp_path: Path) -> None:
    """Inventory seeds that do not hash to the recorded digest are refused."""
    root = _strict_campaign(tmp_path / "c", digest_of=[1001, 1002, 1004])
    with pytest.raises(ana.AnalysisRefused) as exc:
        analyze(root)
    assert refusal_codes(exc) == {"seed_list_mismatch"}


def test_strict_seed_set_refuses_without_any_seed_source(tmp_path: Path) -> None:
    """No resolved_seeds and no inventory: refuse instead of computing empty rates."""
    root = _strict_campaign(tmp_path / "c")
    (root / "episode_inventory.json").unlink()
    with pytest.raises(ana.AnalysisRefused) as exc:
        analyze(root)
    assert refusal_codes(exc) == {"missing_seed_list"}
    assert (
        ana.main(
            [
                "--campaign-root",
                str(root),
                "--expected-commit",
                SHA,
                "--output-dir",
                str(tmp_path / "o"),
            ]
        )
        == 2
    )


def test_strict_seed_set_in_file_order_uses_seed_set_file(tmp_path: Path) -> None:
    """A seed set not in ascending order is checked against the digest via --seed-set-file."""
    order = [1003, 1001, 1002]
    root = _strict_campaign(tmp_path / "c", digest_of=order)
    with pytest.raises(ana.AnalysisRefused) as exc:
        analyze(root)
    assert refusal_codes(exc) == {"seed_list_mismatch"}
    seed_file = tmp_path / "seed_sets.yaml"
    seed_file.write_text("dev_set: [1003, 1001, 1002]\n")
    result = analyze(root, seed_set_file=seed_file)
    assert result["inputs"]["main"]["seed_source"] == "seed_set_file"
    assert result["main"]["planners"]["p"]["completion"]["value"] is not None


# ---------------------------------------------------------------- post-run integrity (point 4)


def test_refuses_rows_with_two_commits(tmp_path: Path) -> None:
    """All rows must carry one git_hash, whatever the expected commit says."""
    rows = full_grid(["a"])
    rows[1]["git_hash"] = OTHER_SHA
    root = write_campaign(tmp_path / "c", {"p": rows}, scenarios=["a"])
    with pytest.raises(ana.AnalysisRefused) as exc:
        analyze(root)
    assert "mixed_git_hash" in refusal_codes(exc)


def test_one_commit_passes_and_is_reported(tmp_path: Path) -> None:
    """A clean run reports one row commit and zero excluded episodes."""
    root = write_campaign(tmp_path / "c", {"p": full_grid(["a"])}, scenarios=["a"])
    inputs = analyze(root)["inputs"]["main"]
    assert inputs["row_commits"] == 1
    assert inputs["episodes_excluded"] == 0


def test_refuses_invalid_spawn_rows_that_aggregation_would_drop(tmp_path: Path) -> None:
    """An invalid spawn would leave the table denominators silently; refuse instead."""
    rows = full_grid(["a"])
    rows[0]["spawn_validity"] = {"schema_version": "spawn_validity.v2", "invalid_run": True}
    root = write_campaign(tmp_path / "c", {"p": rows}, scenarios=["a"])
    with pytest.raises(ana.AnalysisRefused) as exc:
        analyze(root)
    assert "episodes_excluded" in refusal_codes(exc)


def test_refuses_exclusions_reported_by_the_campaign_summary(tmp_path: Path) -> None:
    """The runner's planner rows must report zero excluded episodes."""
    root = write_campaign(tmp_path / "c", {"p": full_grid(["a"])}, scenarios=["a"])
    summary = root / "reports" / "campaign_summary.json"
    payload = json.loads(summary.read_text())
    payload["planner_rows"] = [{"planner_key": "p", "episodes_excluded": 2}]
    summary.write_text(json.dumps(payload))
    with pytest.raises(ana.AnalysisRefused) as exc:
        analyze(root)
    assert refusal_codes(exc) == {"episodes_excluded"}


def test_rates_come_from_episodes_jsonl_not_the_arm_summary(tmp_path: Path) -> None:
    """After a resume summary.json covers only the last session; rates ignore it."""
    rows = [row("a", 1001, "collision"), row("a", 1002), row("a", 1003)]
    resumed = {"success_rate": 1.0, "collision_rate": 0.0, "episodes": 1}
    root = write_campaign(tmp_path / "c", {"p": rows}, scenarios=["a"], summary_metrics=resumed)
    summary = root / "runs" / "p__differential_drive" / "summary.json"
    payload = json.loads(summary.read_text())
    payload.update({"total_jobs": 1, "written": 1, "successful_jobs": 1})
    summary.write_text(json.dumps(payload))
    result = analyze(root)
    planner = result["main"]["planners"]["p"]
    assert planner["collision"]["value"] == pytest.approx(1 / 3)
    assert planner["completion"]["value"] == pytest.approx(2 / 3)
    assert planner["episodes"] == 3
    assert result["inputs"]["main"]["rate_source"].startswith("runs/<arm>/episodes.jsonl")


def test_refuses_other_comfort_definition(tmp_path: Path) -> None:
    """Comfort events must come from the robot-to-pedestrian force only (ruling R45)."""
    rows = full_grid(["a"])
    rows[0]["metric_parameters"]["threshold_profile"]["comfort_force_definition"] = "total"
    root = write_campaign(tmp_path / "c", {"p": rows}, scenarios=["a"])
    with pytest.raises(ana.AnalysisRefused) as exc:
        analyze(root)
    assert "comfort_definition_mismatch" in refusal_codes(exc)


def test_refuses_comparison_seeds_outside_main(tmp_path: Path) -> None:
    """Paired comparisons need the comparison seeds inside the main seed set."""
    main = write_campaign(tmp_path / "main", {"p": full_grid(["a"])}, scenarios=["a"])
    other = write_campaign(
        tmp_path / "other", {"p": full_grid(["a"], [1004])}, scenarios=["a"], seeds=[1004]
    )
    with pytest.raises(ana.AnalysisRefused) as exc:
        analyze(main, compare_root=other, comparison="speed_spread")
    assert "unpaired_comparison" in refusal_codes(exc)


def test_refusal_never_prints_seed_values(tmp_path: Path) -> None:
    """Blockers carry counts and scenario names, never the seed values themselves."""
    rows = full_grid(["a"])[:-1]
    root = write_campaign(tmp_path / "c", {"p": rows}, scenarios=["a"])
    with pytest.raises(ana.AnalysisRefused) as exc:
        analyze(root)
    assert "1003" not in json.dumps(exc.value.blockers)


def test_refuses_incomplete_effective_physics(tmp_path: Path) -> None:
    """The runner must have witnessed the effective plant and observation settings per row."""
    root = write_campaign(tmp_path / "c", {"p": full_grid(["a"])}, scenarios=["a"])
    manifest = json.loads((root / "campaign_manifest.json").read_text())
    manifest["effective_physics_status"] = "incomplete"
    (root / "campaign_manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ana.AnalysisRefused) as exc:
        analyze(root)
    assert "effective_physics_incomplete" in refusal_codes(exc)


# ---------------------------------------------------------------- ANAFIX2 gaps (A, B, C, E)


def _state(x: float = 0.0, ped_x: float = 1.0, speed: float = 1.3) -> dict[str, Any]:
    """Return one step-zero state in the shape check_step_zero_seed_pairing.py saves."""
    return {
        "robot_pose": [x, 0.0, 0.0],
        "goal": {"current_xy_m": [5.0, 0.0], "final_xy_m": [5.0, 0.0]},
        "pedestrian_positions_xy_m": [[ped_x, 1.0]],
        "pedestrian_desired_speeds_m_s": [speed],
        "pedestrian_initial_speeds_m_s": [0.0],
        "groups": {"simulated": [], "authored": {}},
    }


def write_pairing_report(
    path: Path,
    cases: dict[tuple[str, int], dict[str, Any] | None],
    *,
    planners: tuple[str, ...] = ("p",),
    seeds: list[int] = SEEDS,
) -> Path:
    """Write a step-zero report; ``cases`` maps (cell, seed) to the plant state (None = error).

    The main state is always ``_state()``; the plant state differs where the test says so.
    """
    cells = sorted({cell for cell, _ in cases})
    arms: dict[str, Any] = {
        arm: {"rows": [], "step_zero_inputs": _plant_inputs(arm, planners)}
        for arm in ("main", "legacy_plant")
    }
    for (cell, seed), plant_state in cases.items():
        for planner in planners:
            arms["main"]["rows"].append(
                {
                    "cell": cell,
                    "seed": seed,
                    "planner": planner,
                    "state": _state(),
                    "reset_assets_sha256": ASSET_SHA,
                }
            )
            plant_row: dict[str, Any] = {"cell": cell, "seed": seed, "planner": planner}
            if plant_state is None:
                plant_row["error"] = "RuntimeError: reset failed"
            else:
                plant_row["state"] = plant_state
                plant_row["reset_assets_sha256"] = ASSET_SHA
            arms["legacy_plant"]["rows"].append(plant_row)
    path.write_text(json.dumps({"step": 0, "cells": cells, "seeds": seeds, "arms": arms}))
    return path


def _plant_setup(tmp_path: Path) -> tuple[Path, Path, Path]:
    """Main and plant runs on two unchanged scenarios; the plant fails on seed 1003 of 'same'."""
    scen = ["same", "budget", "moved"]
    main = write_campaign(
        tmp_path / "main",
        {"x": full_grid(scen), "y": full_grid(scen, outcome="timeout")},
        scenarios=scen,
    )
    plant_x = [
        row(s, k, "timeout" if (s, k) == ("same", 1003) else "success") for s in scen for k in SEEDS
    ]
    plant = write_campaign(
        tmp_path / "plant",
        {"x": plant_x, "y": full_grid(scen, outcome="timeout")},
        scenarios=scen,
    )
    _bind_plant_manifests(main, plant, ("x", "y"))
    groups = tmp_path / "groups.yaml"
    groups.write_text("unchanged: [same]\ntime_budget_only: [budget]\nchanged: [moved]\n")
    return main, plant, groups


def test_legacy_plant_regroups_unmatched_starts_into_changed_tasks(tmp_path: Path) -> None:
    """(A) A start that differs at step zero leaves the unchanged group for the changed group."""
    main, plant, groups = _plant_setup(tmp_path)
    cases: dict[tuple[str, int], dict[str, Any] | None] = {
        (s, k): _state(speed=0.9) for s in ("same", "budget", "moved") for k in SEEDS
    }
    cases["same", 1003] = _state(ped_x=1.5)  # pedestrian start moved: not state-matched
    cases["budget", 1002] = _state(x=0.2)  # robot start moved
    cases["budget", 1001] = None  # reset unavailable: unverified
    report = write_pairing_report(tmp_path / "pairing.json", cases, planners=("x", "y"))
    comparison = analyze(
        main,
        compare_root=plant,
        comparison="legacy_plant",
        task_groups=groups,
        pairing_report=report,
    )["comparison"]
    unchanged = comparison["groups"]["unchanged"]
    # The only completion loss (same, 1003) is regrouped, so the unchanged group shows none.
    assert unchanged["planners"]["x"]["completion"]["delta"] == pytest.approx(0.0)
    assert unchanged["planners"]["x"]["paired_episodes"] == 2
    assert unchanged["state_matched_pairs"] == 2
    assert comparison["groups"]["common"]["state_matched_pairs"] == 3
    regrouping = comparison["regrouping"]
    assert regrouping["not_state_matched"] == 2
    assert regrouping["unverified"] == 1
    assert regrouping["by_reason"] == {
        "pedestrian_starts_or_groups": 1,
        "robot_start_or_goal": 1,
        "reset_unavailable": 1,
    }
    changed = comparison["changed_tasks"]
    assert changed["moved"]["source"] == "changed_scenario"
    assert changed["moved"]["pairs"] == 3
    assert changed["same"]["source"] == "regrouped_starts"
    assert changed["same"]["pairs"] == 1
    assert changed["same"]["planners"]["x"]["completion_delta"] == pytest.approx(-1.0)
    assert changed["budget"]["reasons"] == {"reset_unavailable": 1, "robot_start_or_goal": 1}
    # Pedestrian speeds may differ by design and never regroup a start.
    assert "speed" not in json.dumps(regrouping["by_reason"])


def test_legacy_plant_reports_both_rankings_on_the_same_matched_pairs(tmp_path: Path) -> None:
    """(A) Each group carries a completion ranking per arm, computed on the same pairs."""
    main, plant, groups = _plant_setup(tmp_path)
    cases = {(s, k): _state() for s in ("same", "budget", "moved") for k in SEEDS}
    cases["same", 1003] = _state(ped_x=1.5)
    report = write_pairing_report(tmp_path / "pairing.json", cases, planners=("x", "y"))
    comparison = analyze(
        main,
        compare_root=plant,
        comparison="legacy_plant",
        task_groups=groups,
        pairing_report=report,
    )["comparison"]
    rankings = comparison["groups"]["unchanged"]["rankings"]
    assert [e["planner"] for e in rankings["main"]] == ["x", "y"]
    assert [e["planner"] for e in rankings["legacy_plant"]] == ["x", "y"]
    assert rankings["legacy_plant"][0]["completion_excluding_probe"] == pytest.approx(1.0)
    entry = comparison["groups"]["unchanged"]["planners"]["x"]["completion"]
    assert entry["main"] == pytest.approx(1.0)
    assert entry["other"] == pytest.approx(1.0)


@pytest.mark.parametrize("problem", ["missing", "seeds", "cells"])
def test_legacy_plant_refuses_without_a_matching_pairing_report(
    tmp_path: Path, problem: str
) -> None:
    """(A) The regrouping needs the step-zero report on the campaign's seeds and cells."""
    main, plant, groups = _plant_setup(tmp_path)
    cases = {(s, k): _state() for s in ("same", "budget", "moved") for k in SEEDS}
    if problem == "cells":
        cases = {key: value for key, value in cases.items() if key[0] != "budget"}
    seeds = SEEDS[:2] if problem == "seeds" else SEEDS
    report = write_pairing_report(
        tmp_path / "pairing.json", cases, planners=("x", "y"), seeds=seeds
    )
    kwargs = {} if problem == "missing" else {"pairing_report": report}
    with pytest.raises(ana.AnalysisRefused) as exc:
        analyze(main, compare_root=plant, comparison="legacy_plant", task_groups=groups, **kwargs)
    expected = "missing_pairing_report" if problem == "missing" else "pairing_report_mismatch"
    assert expected in refusal_codes(exc)
    assert "1003" not in json.dumps(exc.value.blockers)


def _write_reset_fixture_files(tmp_path: Path) -> tuple[Path, Path, Path, str]:
    """Write a small matrix and standalone copies of its reset assets."""
    map_path = tmp_path / "crossing.svg"
    map_path.write_bytes(
        (get_repository_root() / "maps/svg_maps/classic_crossing.svg").read_bytes()
    )
    original_map_sha = hashlib.sha256(map_path.read_bytes()).hexdigest()
    include = tmp_path / "cell.yaml"
    include.write_text(
        yaml.safe_dump([{"name": "same", "map_file": str(map_path), "seeds": [1001]}])
    )
    matrix = tmp_path / "matrix.yaml"
    matrix.write_text("includes: [cell.yaml]\n")
    planner = tmp_path / "goal.yaml"
    planner.write_text("{}\n")
    return matrix, planner, map_path, original_map_sha


def _write_reset_config(path: Path, matrix: Path, planner: Path, *, dt: float) -> None:
    """Write the actual YAML read by the campaign preflight and pairing CLI."""
    path.write_text(
        yaml.safe_dump(
            {
                "name": path.stem,
                "scenario_matrix": str(matrix),
                "dt": dt,
                "planners": [{"key": "goal", "algo": "goal", "algo_config": str(planner)}],
            }
        )
    )


@pytest.mark.parametrize("substitution", [None, "campaign", "scenario_include", "planner", "map"])
def test_legacy_plant_pairing_checks_the_inputs_used_by_each_arm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, substitution: str | None
) -> None:
    """Fixed labels, cells and seeds cannot substitute different reset inputs."""
    matrix, planner, map_path, original_map_sha = _write_reset_fixture_files(tmp_path)

    configs, outputs = {}, {}
    for arm in ("main", "legacy_plant"):
        config = tmp_path / f"{arm}.yaml"
        _write_reset_config(config, matrix, planner, dt=0.1 if arm == "main" else 0.2)
        prepared = prepare_campaign_preflight(
            load_campaign_config(config), output_root=tmp_path / "preflight", campaign_id=arm
        )
        episode = row("same", 1001)
        episode["runtime_input_records"] = [
            {"role": "map_file", "parser": "svg", "sha256": original_map_sha}
        ]
        output = write_campaign(
            tmp_path / arm, {"goal": [episode]}, scenarios=["same"], seeds=[1001]
        )
        manifest_path = output / "campaign_manifest.json"
        manifest_path.write_text(
            json.dumps({**prepared["manifest_payload"], **json.loads(manifest_path.read_text())})
        )
        inventory_path = output / "episode_inventory.json"
        inventory = json.loads(inventory_path.read_text())
        inventory["campaign_config_sha256"] = hashlib.sha256(config.read_bytes()).hexdigest()
        inventory_path.write_text(json.dumps(inventory))
        configs[arm], outputs[arm] = config, output

    if substitution == "campaign":
        configs["legacy_plant"] = configs["main"]
    if substitution == "scenario_include":
        include = matrix.with_name("cell.yaml")
        include.write_text(include.read_text() + "# changed after the campaign\n")
    if substitution == "planner":
        planner.write_text("# changed after the campaign\n{}\n")
    if substitution == "map":
        map_path.write_bytes(map_path.read_bytes() + b"\n<!-- changed after the campaign -->\n")
    report = tmp_path / "pairing.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "pairing",
            "--config",
            str(configs["main"]),
            "--arm",
            f"legacy_plant={configs['legacy_plant']}",
            "--seeds",
            "1001",
            "--out",
            str(report),
        ],
    )
    assert pairing.main() == 0
    groups = tmp_path / "groups.yaml"
    groups.write_text("unchanged: [same]\ntime_budget_only: []\nchanged: []\n")
    args = {
        "compare_root": outputs["legacy_plant"],
        "comparison": "legacy_plant",
        "task_groups": groups,
        "pairing_report": report,
    }
    # These temporary campaign files stand in for the registered arm file; the arm binding then
    # checks the digest the real preflight recorded. They declare no register treatment.
    monkeypatch.setattr(ana, "comparison_config_path", lambda kind: tmp_path / f"{kind}.yaml")
    monkeypatch.setattr(ana, "comparison_treatment", lambda kind, *, reference=False: [])
    if substitution is None:
        result = analyze(outputs["main"], bind=False, **args)
        assert result["comparison"]["regrouping"]["state_matched"] == 1
        binding = result["inputs"]["comparison"]["arm_binding"]
        assert (
            binding["config_sha256"]
            == hashlib.sha256((tmp_path / "legacy_plant.yaml").read_bytes()).hexdigest()
        )
    else:
        with pytest.raises(ana.AnalysisRefused) as exc:
            analyze(outputs["main"], bind=False, **args)
        assert refusal_codes(exc) == {"pairing_report_mismatch"}
        assert "1001" not in json.dumps(exc.value.blockers)


@pytest.mark.parametrize("previous_binding", ["changed", "missing"])
def test_preflight_resume_preserves_original_pairing_provenance(
    tmp_path: Path, previous_binding: str
) -> None:
    """A preflight refresh cannot attest retained episodes with new input digests."""
    matrix, planner, _, _ = _write_reset_fixture_files(tmp_path)
    config = tmp_path / "campaign.yaml"
    _write_reset_config(config, matrix, planner, dt=0.1)
    cfg = load_campaign_config(config)
    opts = {"output_root": tmp_path / "preflight", "campaign_id": "resumed"}
    prepared = prepare_campaign_preflight(cfg, **opts)
    root = Path(prepared["campaign_root"])
    (root / "runs" / "goal__differential_drive").mkdir(parents=True)
    manifest_path = root / "campaign_manifest.json"
    if previous_binding == "changed":
        original = manifest_path.read_bytes()
        planner.write_text("# changed after the campaign started\n{}\n")
        with pytest.raises(ResumeMismatchError, match="step-zero input provenance"):
            prepare_campaign_preflight(cfg, **opts)
        assert manifest_path.read_bytes() == original
    else:
        manifest = json.loads(manifest_path.read_text())
        del manifest["step_zero_inputs"]
        manifest_path.write_text(json.dumps(manifest))
        prepare_campaign_preflight(cfg, **opts)
        assert "step_zero_inputs" not in json.loads(manifest_path.read_text())


def test_masked_bootstrap_replaces_draws_without_a_valid_pair_and_counts_them() -> None:
    """(A) A draw that leaves a scenario without any matched pair is redrawn and counted."""
    cube = np.zeros((1, 2, 3))
    cube[0, 1, 0] = 1.0
    mask = np.array([[True, True, True], [True, False, False]])
    cis, replaced = ana.masked_seed_bootstrap(
        np.where(mask, cube, np.nan), mask, draws=50, seed=1001, confidence=0.95
    )
    assert replaced > 0
    # Scenario 1 always contributes its single matched pair, so every draw estimates 0.5.
    assert cis[0] == pytest.approx((0.5, 0.5))


def test_speed_spread_secondary_reading_uses_the_plan_treated_list(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """(B) The treated-scenario reading repeats the comparison on the listed scenarios only."""
    monkeypatch.setattr(ana, "treated_scenarios", lambda: ["t", "absent"])
    scen = ["t", "u"]
    main = write_campaign(tmp_path / "main", {"p": full_grid(scen)}, scenarios=scen)
    other_rows = [row("t", k, "timeout") for k in SEEDS] + full_grid(["u"])
    other = write_campaign(tmp_path / "other", {"p": other_rows}, scenarios=scen)
    comparison = analyze(main, compare_root=other, comparison="speed_spread")["comparison"]
    assert comparison["planners"]["p"]["completion"]["delta"] == pytest.approx(-0.5)
    treated = comparison["treated_scenarios"]
    assert treated["scenarios"] == ["t"]
    assert treated["listed_absent_from_run"] == ["absent"]
    assert treated["planners"]["p"]["completion"]["delta"] == pytest.approx(-1.0)
    assert "ranking_reversals" in treated


def test_plan_treated_list_is_read_from_the_plan_markers() -> None:
    """(B) The analysis reads the 32 scenarios the derivation script froze into the plan."""
    listed = ana.treated_scenarios()
    assert len(listed) == 32
    assert "plaza_28m__crossing_stream_4__angle_135" in listed
    assert listed == sorted(listed)


def _ppo_setup(tmp_path: Path, **v4_kwargs: Any) -> tuple[Path, Path]:
    scen = ["a", "b"]
    seeds = list(range(1001, 1011))
    main = write_campaign(
        tmp_path / "main",
        {"ppo": full_grid(scen, seeds, outcome="timeout"), "orca": full_grid(scen, seeds)},
        scenarios=scen,
        seeds=seeds,
    )
    arms = {
        "ppo_retrained_v3_a": full_grid(scen, seeds, outcome="timeout"),
        "ppo_retrained_v3_b": [
            row(s, k, "success" if k == 1001 else "timeout") for s in scen for k in seeds
        ],
        "ppo_retrained_v4_a": full_grid(scen, seeds, **v4_kwargs),
        "ppo_retrained_v4_b": full_grid(scen, seeds, **v4_kwargs),
    }
    other = write_campaign(tmp_path / "ppo", arms, scenarios=scen, seeds=seeds)
    return main, other


def test_ppo_retrained_compares_each_policy_with_transfer_and_v4_with_v3(tmp_path: Path) -> None:
    """(C) Four policies against old-weight PPO; v4 - v3 arm means next to the master-seed spread."""
    main, other = _ppo_setup(tmp_path)
    comparison = analyze(main, compare_root=other, comparison="ppo_retrained")["comparison"]
    transfer = comparison["retrained_vs_transfer"]
    assert transfer["reference_planner"] == "ppo"
    assert transfer["planners"]["ppo_retrained_v4_a"]["completion"]["delta"] == pytest.approx(1.0)
    assert transfer["planners"]["ppo_retrained_v3_a"]["completion"]["delta"] == pytest.approx(0.0)
    v4v3 = comparison["v4_vs_v3"]
    completion = v4v3["completion"]
    assert completion["arm_value"]["v3"] == pytest.approx(0.05)
    assert completion["arm_value"]["v4"] == pytest.approx(1.0)
    assert completion["delta"] == pytest.approx(0.95)
    assert completion["master_seed_spread"] == {"v3": pytest.approx(0.1), "v4": pytest.approx(0.0)}
    assert completion["exceeds_larger_spread"] is True
    assert completion["flag"] is True
    assert completion["reading"] == "reward_effect"
    assert set(v4v3) == {"completion", "collision", "impulse_moving"}
    assert v4v3["collision"]["reading"] == "no_evidence"


def test_ppo_retrained_difference_within_spread_is_no_evidence(tmp_path: Path) -> None:
    """(C) A difference no larger than the master-seed spread is not read as a reward effect."""
    scen = ["a"]
    seeds = list(range(1001, 1011))
    main = write_campaign(
        tmp_path / "main", {"ppo": full_grid(scen, seeds)}, scenarios=scen, seeds=seeds
    )
    half = [row("a", k, "success" if k <= 1005 else "timeout") for k in seeds]
    arms = {
        "ppo_retrained_v3_a": full_grid(scen, seeds),
        "ppo_retrained_v3_b": half,
        "ppo_retrained_v4_a": [row("a", k, "success" if k <= 1008 else "timeout") for k in seeds],
        "ppo_retrained_v4_b": half,
    }
    other = write_campaign(tmp_path / "ppo", arms, scenarios=scen, seeds=seeds)
    v4v3 = analyze(main, compare_root=other, comparison="ppo_retrained")["comparison"]["v4_vs_v3"]
    assert v4v3["completion"]["delta"] == pytest.approx(-0.1)
    assert v4v3["completion"]["exceeds_larger_spread"] is False
    assert v4v3["completion"]["reading"] == "no_evidence"


def test_ppo_retrained_refuses_other_planner_keys(tmp_path: Path) -> None:
    """(C) The addendum must hold exactly the four declared policies."""
    main = write_campaign(tmp_path / "main", {"ppo": full_grid(["a"])}, scenarios=["a"])
    arms = {key: full_grid(["a"]) for keys in ana.PPO_RETRAINED_ARMS.values() for key in keys}
    arms["ppo_retrained_v5_a"] = full_grid(["a"], SEEDS)
    other = write_campaign(tmp_path / "ppo", arms, scenarios=["a"])
    with pytest.raises(ana.AnalysisRefused) as exc:
        analyze(main, compare_root=other, comparison="ppo_retrained")
    assert "unpaired_comparison" in refusal_codes(exc)


def test_ppo_retrained_without_old_weight_ppo_reports_v4_vs_v3_only(tmp_path: Path) -> None:
    """Since 2026-12-14 the 0.2.0 waves run no old-weight PPO; the transfer row is not available."""
    scen, seeds = ["a", "b"], list(range(1001, 1011))
    main = write_campaign(
        tmp_path / "main", {"orca": full_grid(scen, seeds)}, scenarios=scen, seeds=seeds
    )
    arms = {
        key: full_grid(scen, seeds, outcome="timeout" if arm == "v3" else "success")
        for arm, keys in ana.PPO_RETRAINED_ARMS.items()
        for key in keys
    }
    other = write_campaign(tmp_path / "ppo", arms, scenarios=scen, seeds=seeds)
    result = analyze(main, compare_root=other, comparison="ppo_retrained")
    comparison = result["comparison"]
    transfer = comparison["retrained_vs_transfer"]
    assert transfer["status"] == "not_available"
    assert "no old-weight PPO" in transfer["reason"]
    assert "planners" not in transfer
    assert comparison["v4_vs_v3"]["completion"]["delta"] == pytest.approx(1.0)
    tables = ana.render_markdown(result)
    assert "Retrained vs transfer: not available" in tables
    assert "v4 vs v3" in tables


def test_ppo_retrained_cli_without_old_weight_ppo_exports_v4_vs_v3(tmp_path: Path) -> None:
    """The CLI skips the unavailable transfer figure and still writes the v4 - v3 outputs."""
    scen, seeds = ["a", "b"], list(range(1001, 1011))
    main = write_campaign(
        tmp_path / "main", {"orca": full_grid(scen, seeds)}, scenarios=scen, seeds=seeds
    )
    arms = {
        key: full_grid(scen, seeds, outcome="timeout" if arm == "v3" else "success")
        for arm, keys in ana.PPO_RETRAINED_ARMS.items()
        for key in keys
    }
    other = write_campaign(tmp_path / "ppo", arms, scenarios=scen, seeds=seeds)
    bind_arm(main, "main", reference_for="ppo_retrained")
    bind_arm(other, "ppo_retrained")
    out = tmp_path / "out"
    assert _cli(main, other, "ppo_retrained", out) == 0
    result = json.loads((out / "analysis.json").read_text())
    comparison = result["comparison"]
    assert comparison["retrained_vs_transfer"]["status"] == "not_available"
    assert comparison["v4_vs_v3"]["completion"]["delta"] == pytest.approx(1.0)
    assert "paired_shifts.png" not in result["figures"]
    assert not (out / "paired_shifts.png").exists()
    assert all((out / name).exists() for name in result["figures"])
    tables = (out / "tables.md").read_text()
    assert "Retrained vs transfer: not available" in tables
    assert "v4 vs v3" in tables


def test_contact_classes_use_two_denominators_and_keep_missing_field_apart(
    tmp_path: Path,
) -> None:
    """(E) Shares over all episodes and over pedestrian-collision episodes; missing != none."""
    rows = [
        row("a", 1001, "collision", contact="active"),
        row("a", 1002, "collision"),  # pedestrian collision without a first-contact record
        row("a", 1003),  # no contact
        row("b", 1001, "collision", contact="passive"),
        row("b", 1002, "collision", wall=True),  # wall only: no pedestrian contact
        row("b", 1003, "collision", contact="passive_friendly"),
    ]
    root = write_campaign(tmp_path / "c", {"p": rows}, scenarios=["a", "b"])
    entry = analyze(root)["contact_attribution"]["planners"]["p"]
    assert entry["counts"] == {
        "active": 1,
        "passive": 1,
        "passive_friendly": 1,
        "unclassified": 0,
        "missing_contact_record": 1,
        "no_contact": 2,
    }
    assert entry["denominators"] == {"all_episodes": 6, "pedestrian_collision_episodes": 4}
    assert entry["share_of_all_episodes"]["active"] == pytest.approx(1 / 6)
    assert entry["share_of_pedestrian_collision_episodes"]["active"] == pytest.approx(0.25)
    assert entry["share_of_pedestrian_collision_episodes"]["missing_contact_record"] == (
        pytest.approx(0.25)
    )
    assert "no_contact" not in entry["share_of_pedestrian_collision_episodes"]


@pytest.mark.parametrize(
    ("speed", "expected"),
    [
        (0.0, "<0.5"),
        (0.49, "<0.5"),
        (0.5, "[0.5, 1.0)"),
        (0.99, "[0.5, 1.0)"),
        (1.0, "[1.0, 1.5]"),
        (1.5, "[1.0, 1.5]"),
        (1.51, ">1.5"),
        (None, "unknown_speed"),
        (-0.1, "unknown_speed"),
        (float("inf"), "unknown_speed"),
        (True, "unknown_speed"),
    ],
)
def test_contact_speed_uses_first_pedestrian_onset(speed: Any, expected: str) -> None:
    """Use the first pedestrian's onset even if a later record has a usable speed."""
    record = row("a", 1001, "collision")
    first_pedestrian = {
        "collision_partner_type": "pedestrian",
        "collision_time": 0.2,
        "relative_speed_at_contact": 9.0,
    }
    if speed is not None:
        first_pedestrian["relative_speed_at_first_contact_m_s"] = speed
    record["event_ledger"]["collision_events"] = [
        {
            "collision_partner_type": "wall",
            "collision_time": 0.1,
            "relative_speed_at_first_contact_m_s": 4.0,
        },
        first_pedestrian,
        {
            "collision_partner_type": "pedestrian",
            "collision_time": 0.3,
            "relative_speed_at_first_contact_m_s": 9.0,
        },
    ]
    assert ana._first_pedestrian_contact_speed_bin(record) == expected


def test_outputs_render_plant_groups_ppo_addendum_and_treated_reading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """(A, B, C, E) The tables carry both rankings, the v4 - v3 block, the treated block."""
    main, plant, groups = _plant_setup(tmp_path / "plant_case")
    cases = {(s, k): _state() for s in ("same", "budget") for k in SEEDS}
    cases["same", 1003] = _state(ped_x=1.5)
    report = write_pairing_report(tmp_path / "pairing.json", cases, planners=("x", "y"))
    plant_result = analyze(
        main,
        compare_root=plant,
        comparison="legacy_plant",
        task_groups=groups,
        pairing_report=report,
    )
    ana.write_outputs(plant_result, tmp_path / "out_plant")
    tables = (tmp_path / "out_plant" / "tables.md").read_text()
    assert "completion ranking legacy_plant" in tables
    assert "regrouped_starts" in tables
    assert "pedestrian-collision episodes" in tables
    ppo_main, ppo_other = _ppo_setup(tmp_path / "ppo_case")
    ppo_result = analyze(ppo_main, compare_root=ppo_other, comparison="ppo_retrained")
    names = {p.name for p in ana.write_outputs(ppo_result, tmp_path / "out_ppo")}
    assert "paired_shifts.png" in names
    assert "v4 vs v3" in (tmp_path / "out_ppo" / "tables.md").read_text()
    monkeypatch.setattr(ana, "treated_scenarios", lambda: ["a"])
    spread_main = write_campaign(tmp_path / "sm", {"p": full_grid(["a"])}, scenarios=["a"])
    spread = write_campaign(tmp_path / "so", {"p": full_grid(["a"])}, scenarios=["a"])
    spread_result = analyze(spread_main, compare_root=spread, comparison="speed_spread")
    ana.write_outputs(spread_result, tmp_path / "out_spread")
    assert "Treated scenarios (secondary" in (tmp_path / "out_spread" / "tables.md").read_text()


def test_legacy_plant_markdown_reports_absolute_rates_on_matched_pairs(tmp_path: Path) -> None:
    """The unchanged and common tables show both arms' rates on the matched pairs."""
    main_rows = [row("same", 1001), row("same", 1002, "collision"), row("same", 1003, "timeout")]
    legacy_rows = [
        row("same", 1001, "collision", wall=True),
        row("same", 1002, "timeout"),
        row("same", 1003),
    ]
    main = write_campaign(tmp_path / "main", {"p": main_rows}, scenarios=["same"])
    legacy = write_campaign(tmp_path / "legacy", {"p": legacy_rows}, scenarios=["same"])
    _bind_plant_manifests(main, legacy, ("p",))
    report = write_pairing_report(
        tmp_path / "pairing.json",
        {("same", 1001): _state(), ("same", 1002): _state(), ("same", 1003): _state(x=1.0)},
    )
    groups = tmp_path / "groups.yaml"
    groups.write_text("unchanged: [same]\ntime_budget_only: []\nchanged: []\n")
    result = analyze(
        main,
        compare_root=legacy,
        comparison="legacy_plant",
        task_groups=groups,
        pairing_report=report,
    )
    tables = ana.render_markdown(result).splitlines()
    for group in ("unchanged", "common"):
        index = tables.index(f"### {group} (2 of 3 pairs state-matched)")
        columns = [column.strip() for column in tables[index + 2].strip("|").split("|")]
        values = [value.strip() for value in tables[index + 4].strip("|").split("|")]
        rendered = dict(zip(columns, values, strict=True))
        assert {k: v for k, v in rendered.items() if k.endswith("main / other")} == {
            "Completion main / other": "0.500 / 0.000",
            "Collision main / other": "0.500 / 0.500",
            "Pedestrian collision main / other": "0.500 / 0.000",
            "Wall collision main / other": "0.000 / 0.500",
            "Timeout main / other": "0.000 / 0.500",
        }


# ---------------------------------------------------------------- review fixes (arm output)


def _arm_pair(tmp_path: Path) -> tuple[Path, Path]:
    """Return a main arm where every episode succeeds and a spread arm where every one times out."""
    scen = ["a", PROBE]
    main = write_campaign(tmp_path / "main", {"p": full_grid(scen)}, scenarios=scen)
    other_rows = [
        row(s, k, "timeout", impulse=4.0, peak=2.0, contact="active" if s == "a" else None)
        for s in scen
        for k in SEEDS
    ]
    other = write_campaign(tmp_path / "other", {"p": other_rows}, scenarios=scen)
    return main, other


def _section(markdown: str, heading: str) -> str:
    """Return one level-2 section of the rendered tables, without its heading line."""
    start = markdown.index(f"\n## {heading}\n")
    end = markdown.find("\n## ", start + 1)
    return markdown[start + len(heading) + 5 : end if end != -1 else None]


@pytest.mark.parametrize("comparison", ["speed_spread", "legacy_planner_caps"])
def test_comparison_arm_reports_its_own_outcome_to_contact_sections(
    tmp_path: Path, comparison: str
) -> None:
    """Review defect 1: the arm's run must show its own values, not repeat the main tables."""
    main, other = _arm_pair(tmp_path)
    result = analyze(main, compare_root=other, comparison=comparison)
    arm = result["comparison_arm"]
    assert arm["kind"] == comparison
    assert result["main"]["planners"]["p"]["completion"]["value"] == pytest.approx(1.0)
    assert arm["main"]["planners"]["p"]["completion"]["value"] == pytest.approx(0.0)
    assert arm["main"]["planners"]["p"]["timeout"]["value"] == pytest.approx(1.0)
    assert arm["force"]["planners"]["p"]["peak"]["median"] == pytest.approx(2.0)
    assert arm["contact_attribution"]["planners"]["p"]["counts"]["active"] == 3
    assert arm["probe"]["planners"]["p"]["episodes"] == 3
    markdown = ana.render_markdown(result)
    for heading in (
        "Outcomes",
        "Safety probe (excluded from the completion ranking)",
        "Force from the robot to pedestrians",
        "First pedestrian contact (diagnostic, no ranking claim)",
    ):
        main_part = _section(markdown, f"Main arm: {heading}")
        arm_part = _section(markdown, f"{comparison} arm: {heading}")
        assert main_part != arm_part, heading
    assert "| 1. p | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000]" in _section(
        markdown, f"{comparison} arm: Outcomes"
    )
    paths = ana.write_outputs(result, tmp_path / "out")
    assert f"outcomes_{comparison}.png" in {path.name for path in paths}


def test_contact_severity_is_written_per_planner_and_arm(tmp_path: Path) -> None:
    """Report contact counts and shares, including unavailable speeds and zero contacts."""
    measured = row("a", 1001, "collision")
    measured["event_ledger"]["collision_events"] = [
        {
            "collision_partner_type": "pedestrian",
            "collision_time": 0.2,
            "relative_speed_at_first_contact_m_s": 0.5,
        },
    ]
    legacy = row("a", 1002, "collision")
    del legacy["event_ledger"]
    wall = row("a", 1003, "collision", wall=True)
    wall["event_ledger"]["collision_events"] = [
        {
            "collision_partner_type": "wall",
            "collision_time": 0.2,
            "relative_speed_at_first_contact_m_s": 3.0,
        },
    ]
    no_pedestrian_contact = [row("a", 1001), row("a", 1002, "timeout"), wall]
    main = write_campaign(
        tmp_path / "main",
        {"p": [measured, legacy, wall], "q": no_pedestrian_contact},
        scenarios=["a"],
    )
    other = write_campaign(
        tmp_path / "other",
        {"p": no_pedestrian_contact, "q": [measured, legacy, wall]},
        scenarios=["a"],
    )
    result = analyze(main, compare_root=other, comparison="legacy_planner_caps")
    ana.write_outputs(result, tmp_path / "out")
    payload = json.loads((tmp_path / "out" / "analysis.json").read_text())
    main_planners = payload["contact_severity"]["planners"]
    other_planners = payload["comparison_arm"]["contact_severity"]["planners"]
    assert main_planners["p"] == other_planners["q"]
    assert main_planners["q"] == other_planners["p"]
    assert main_planners["p"]["first_pedestrian_contacts"] == 2
    assert main_planners["p"]["counts"] == {
        "<0.5": 0,
        "[0.5, 1.0)": 1,
        "[1.0, 1.5]": 0,
        ">1.5": 0,
        "unknown_speed": 1,
    }
    assert main_planners["p"]["share_of_first_pedestrian_contacts"] == {
        "<0.5": 0.0,
        "[0.5, 1.0)": 0.5,
        "[1.0, 1.5]": 0.0,
        ">1.5": 0.0,
        "unknown_speed": 0.5,
    }
    assert main_planners["q"]["first_pedestrian_contacts"] == 0
    assert set(main_planners["q"]["counts"].values()) == {0}
    assert set(main_planners["q"]["share_of_first_pedestrian_contacts"].values()) == {None}
    markdown = (tmp_path / "out" / "tables.md").read_text()
    assert "| p | 0 | 1 | 0 | 0 | 1 | 2 |" in _section(
        markdown, "Main arm: First-contact impact speed"
    )
    assert "| q | 0 | 1 | 0 | 0 | 1 | 2 |" in _section(
        markdown, "legacy_planner_caps arm: First-contact impact speed"
    )


def test_evidence_failures_report_each_kind_with_explicit_zeros(tmp_path: Path) -> None:
    """Review defect 2: missing rows, invalid runs and fallbacks have their own counts."""
    main, other = _arm_pair(tmp_path)
    result = analyze(main, compare_root=other, comparison="speed_spread")
    expected = {"missing_rows": 0, "invalid_runs": 0, "fallbacks": 0, "peak_above_cap": 0}
    assert result["evidence_failures"] == expected
    assert result["comparison_arm"]["evidence_failures"] == expected
    markdown = ana.render_markdown(result)
    assert "missing rows 0, invalid runs 0, fallbacks 0, peaks above cap 0" in markdown


def test_refusal_counts_missing_rows_invalid_runs_and_fallbacks(tmp_path: Path) -> None:
    """Review defect 2: a refusal states the three evidence-failure counts separately."""
    rows = full_grid(["a"])[:-1]
    rows[0]["event_ledger"]["exact_events"]["invalid_run"] = True
    rows[1]["algorithm_metadata"] = {"foresight_prediction": {"evidence_eligible": False}}
    root = write_campaign(tmp_path / "c", {"p": rows}, scenarios=["a"])
    out = tmp_path / "out"
    assert (
        ana.main(["--campaign-root", str(root), "--expected-commit", SHA, "--output-dir", str(out)])
        == 2
    )
    refusal = json.loads((out / "refusal.json").read_text())
    assert refusal["evidence_failures"] == {"missing_rows": 1, "invalid_runs": 1, "fallbacks": 1}


def test_ranking_reversal_tables_print_both_paired_gap_intervals(tmp_path: Path) -> None:
    """Review defect 3: each adjacent pair shows its gap intervals in both conditions."""
    seeds = list(range(1001, 1011))
    scen = ["a", "b"]
    main = write_campaign(
        tmp_path / "main",
        {"x": full_grid(scen, seeds), "y": [row(s, k, "timeout") for s in scen for k in seeds]},
        scenarios=scen,
        seeds=seeds,
    )
    other = write_campaign(
        tmp_path / "other",
        {"x": [row(s, k, "timeout") for s in scen for k in seeds], "y": full_grid(scen, seeds)},
        scenarios=scen,
        seeds=seeds,
    )
    result = analyze(main, compare_root=other, comparison="speed_spread")
    [pair] = result["comparison"]["ranking_reversals"]
    assert pair["gap_main_ci95"] == [pytest.approx(1.0), pytest.approx(1.0)]
    assert pair["gap_other_ci95"] == [pytest.approx(-1.0), pytest.approx(-1.0)]
    assert pair["gap_bootstrap"] == {
        "draws": ana.BOOTSTRAP_DRAWS,
        "confidence": ana.BOOTSTRAP_CONFIDENCE,
        "method": "percentile",
        "unit": "seed pairs drawn jointly for both conditions, planners and scenarios",
    }
    markdown = ana.render_markdown(result)
    assert (
        "- x vs y: gap main 1.000 [1.000, 1.000], other -1.000 [-1.000, -1.000], reversal: True"
        in markdown
    )


def test_ranking_reversal_gap_intervals_come_from_one_joint_draw_set() -> None:
    """Review defect 3: both conditions' gap intervals reuse the same seed-pair draws."""
    rng = np.random.default_rng(0)
    seeds = list(range(1001, 1021))
    grids = []
    for _ in range(2):
        grid = {
            p: {"a": {k: {"completion": float(rng.random() < 0.5)} for k in seeds}}
            for p in ("x", "y")
        }
        grids.append(grid)
    [pair] = ana.ranking_reversals(grids[0], grids[1], ["x", "y"], ["a"], seeds, seed=1001)
    diff = np.stack(
        [
            ana._cube(g, ["x"], ["a"], seeds, "completion")[0]
            - ana._cube(g, ["y"], ["a"], seeds, "completion")[0]
            for g in grids
        ]
    )
    expected = ana.seed_bootstrap(diff, draws=300, seed=1001, confidence=0.95)
    assert pair["gap_main_ci95"] == pytest.approx(list(expected[0]))
    assert pair["gap_other_ci95"] == pytest.approx(list(expected[1]))


def test_hybrid_variants_sharing_algo_are_keyed_by_planner_key(tmp_path: Path) -> None:
    """Review defect 4: two hybrid runs with the same row 'algo' stay separate planners."""
    fast = [{**r, "algo": "hybrid_v4"} for r in full_grid(["a"])]
    continuous = [{**r, "algo": "hybrid_v4"} for r in full_grid(["a"], outcome="timeout")]
    root = write_campaign(
        tmp_path / "c",
        {"hybrid_v4_fast": fast, "hybrid_v4_continuous": continuous},
        scenarios=["a"],
    )
    result = analyze(root)
    planners = result["main"]["planners"]
    assert set(planners) == {"hybrid_v4_fast", "hybrid_v4_continuous"}
    assert planners["hybrid_v4_fast"]["completion"]["value"] == pytest.approx(1.0)
    assert planners["hybrid_v4_continuous"]["completion"]["value"] == pytest.approx(0.0)
    assert "hybrid_v4" not in result["force"]["planners"]


def test_row_retained_under_another_planner_key_is_refused(tmp_path: Path) -> None:
    """Review defect 4: the retained episode key must name the arm's own planner key."""
    fast = [{**r, "algo": "hybrid_v4"} for r in full_grid(["a"])]
    continuous = [{**r, "algo": "hybrid_v4"} for r in full_grid(["a"])]
    for record in fast:
        record["campaign_episode_identity"] = {
            "episode_key": ["hybrid_v4_continuous", "differential_drive", "a", record["seed"]]
        }
    root = write_campaign(
        tmp_path / "c",
        {"hybrid_v4_fast": fast, "hybrid_v4_continuous": continuous},
        scenarios=["a"],
    )
    with pytest.raises(ana.AnalysisRefused) as exc:
        analyze(root)
    assert "retained_identity_mismatch" in refusal_codes(exc)


def test_headline_states_the_ranking_basis_next_to_the_all_scenario_mean(tmp_path: Path) -> None:
    """Review defect 5: the summary names the ranking basis (probe excluded) beside the mean."""
    scen = ["a", PROBE]
    root = write_campaign(tmp_path / "c", {"p": full_grid(scen)}, scenarios=scen)
    markdown = ana.render_markdown(analyze(root))
    headline = markdown.split("\n## ", 1)[0]
    assert (
        f"Completion ranking basis: equal-weighted mean over 1 of 2 scenarios without the "
        f"safety probe ({PROBE}); the all-scenario completion column includes the probe."
    ) in headline


# ---------------------------------------------------------------- PPO replacement run

REPLACEMENT_SHA = "c" * 64


def _replacement_rows(
    key: str,
    scenarios: list[str],
    seeds: list[int] = SEEDS,
    *,
    weight: str | None = REPLACEMENT_SHA,
    **kwargs: Any,
) -> list[dict[str, Any]]:
    """Rows of one replacement arm; every arm shares the row field ``algo`` with old PPO."""
    rows = full_grid(scenarios, seeds, **kwargs)
    for record in rows:
        record["algo"] = "ppo"
        record["campaign_episode_identity"] = {
            "episode_key": [key, "differential_drive", record["scenario_id"], record["seed"]],
            "weight_sha256": weight,
        }
    return rows


def _registry(path: Path, sha: str = REPLACEMENT_SHA) -> Path:
    """Write a model registry with the replacement entry pinned to ``sha``."""
    entry = {"model_id": ana.REPLACEMENT_MODEL_ID, "local_path": "model.zip", "sha256": sha}
    path.write_text(yaml.safe_dump({"version": 1, "models": [entry]}))
    return path


def _replacement_setup(
    tmp_path: Path,
    *,
    arms: dict[str, list[dict[str, Any]]] | None = None,
    scenarios: list[str] | None = None,
    seeds: list[int] = SEEDS,
    readiness: str = "native",
    old_weight_keys: tuple[str, ...] = ("ppo", "guarded_ppo"),
) -> tuple[Path, Path]:
    """Main with old-weight PPO arms that time out; the replacement arms complete or collide."""
    scen = ["a", PROBE]
    main_arms = {key: full_grid(scen, outcome="timeout") for key in old_weight_keys}
    main_arms["orca"] = full_grid(scen)
    for rows in main_arms.values():
        for record in rows:
            record["algo"] = "ppo"  # shared field must never decide the arm
    main = write_campaign(tmp_path / "main", main_arms, scenarios=scen)
    repl_scen = scenarios if scenarios is not None else scen
    if arms is None:
        arms = {
            "ppo_v0_2_0": _replacement_rows("ppo_v0_2_0", repl_scen, seeds),
            "guarded_ppo_v0_2_0": _replacement_rows(
                "guarded_ppo_v0_2_0", repl_scen, seeds, outcome="collision"
            ),
        }
    repl = write_campaign(
        tmp_path / "repl", arms, scenarios=repl_scen, seeds=seeds, readiness=readiness
    )
    return main, repl


def test_replacement_constants_match_the_replacement_and_main_configs() -> None:
    """The reported keys map to the replacement arms; since 2026-12-14 _main has neither key."""
    root = get_repository_root() / "configs" / "benchmarks"
    stem = "paper_experiment_matrix_v2_h600_s30_benchmark_data_v0_2_0"
    main = yaml.safe_load((root / f"{stem}_main.yaml").read_text())
    repl = yaml.safe_load((root / f"{stem}_ppo_replacement.yaml").read_text())
    assert not set(ana.REPLACEMENT_KEYS) & {p["key"] for p in main["planners"]}
    assert [p["key"] for p in repl["planners"]] == list(ana.REPLACEMENT_KEYS.values())
    for planner in repl["planners"]:
        algo = yaml.safe_load((get_repository_root() / planner["algo_config"]).read_text())
        assert algo["model_id"] == ana.REPLACEMENT_MODEL_ID


def test_replacement_rows_replace_old_weights_under_the_reported_keys(tmp_path: Path) -> None:
    """Reported tables and ranking use the replacement rows; old weights get their own table."""
    main, repl = _replacement_setup(tmp_path)
    result = analyze(main, replacement_root=repl, model_registry=_registry(tmp_path / "r.yaml"))
    planners = result["main"]["planners"]
    assert set(planners) == {"ppo", "guarded_ppo", "orca"}
    assert planners["ppo"]["completion_ranking_basis"]["value"] == pytest.approx(1.0)
    assert planners["guarded_ppo"]["collision"]["value"] == pytest.approx(1.0)
    ranking = {
        e["planner"]: e["completion_excluding_probe"] for e in result["main"]["completion_ranking"]
    }
    assert ranking == {"ppo": 1.0, "orca": 1.0, "guarded_ppo": 0.0}
    old = result["old_weight"]["main"]["planners"]
    assert set(old) == {"ppo", "guarded_ppo"}
    assert old["ppo"]["timeout"]["value"] == pytest.approx(1.0)
    substitution = result["substitution"]
    assert substitution["arms"]["ppo"]["rows_from"] == "ppo_v0_2_0"
    assert substitution["arms"]["guarded_ppo"]["rows_from"] == "guarded_ppo_v0_2_0"
    assert substitution["arms"]["ppo"]["checkpoint_sha256"] == REPLACEMENT_SHA
    assert substitution["arms"]["ppo"]["registry_sha256"] == REPLACEMENT_SHA
    assert substitution["arms"]["ppo"]["registry_model_id"] == ana.REPLACEMENT_MODEL_ID
    assert substitution["arms"]["ppo"]["episodes"] == 6
    assert result["inputs"]["replacement"]["planners"] == ["ppo_v0_2_0", "guarded_ppo_v0_2_0"]
    tables = ana.render_markdown(result)
    assert "Substitution:" in tables
    assert REPLACEMENT_SHA in tables
    assert "## Old-weight PPO arms (transfer, not in the reported results): Outcomes" in tables


def test_replacement_rows_are_added_when_main_has_no_old_weight_rows(tmp_path: Path) -> None:
    """Since 2026-12-14 _main runs no old-weight PPO: the replacement rows join the report."""
    main, repl = _replacement_setup(tmp_path, old_weight_keys=())
    result = analyze(main, replacement_root=repl, model_registry=_registry(tmp_path / "r.yaml"))
    planners = result["main"]["planners"]
    assert set(planners) == {"ppo", "guarded_ppo", "orca"}
    assert planners["ppo"]["completion_ranking_basis"]["value"] == pytest.approx(1.0)
    assert planners["guarded_ppo"]["collision"]["value"] == pytest.approx(1.0)
    assert result["old_weight"] is None
    assert result["substitution"]["arms"]["ppo"]["rows_from"] == "ppo_v0_2_0"
    assert "old-weight" not in result["substitution"]["statement"]
    tables = ana.render_markdown(result)
    assert "Old-weight PPO arms" not in tables


def test_replacement_refuses_main_with_one_old_weight_arm(tmp_path: Path) -> None:
    """Main must hold both old-weight arms or neither."""
    main, repl = _replacement_setup(tmp_path, old_weight_keys=("ppo",))
    with pytest.raises(ana.AnalysisRefused) as exc:
        analyze(main, replacement_root=repl, model_registry=_registry(tmp_path / "r.yaml"))
    assert "replacement_planners_differ" in refusal_codes(exc)


def test_constant_velocity_arm_is_no_longer_a_comparison() -> None:
    """The 2026-12-14 amendment withdrew _pred_cv: every roster uses constant velocity."""
    assert "pred_cv" not in ana.COMPARISONS
    assert not hasattr(ana, "PRED_CV_PLANNERS")


def test_replacement_force_split_reads_the_replacement_step_records(tmp_path: Path) -> None:
    """Per-step force records of a substituted arm come from the replacement run directory."""
    scen = ["a", PROBE]
    trace = [(0.5, [3.0]), (0.0, [1.0])]
    arms = {
        "ppo_v0_2_0": _replacement_rows("ppo_v0_2_0", scen, trace=trace),
        "guarded_ppo_v0_2_0": _replacement_rows("guarded_ppo_v0_2_0", scen),
    }
    main, repl = _replacement_setup(tmp_path, arms=arms)
    result = analyze(main, replacement_root=repl, model_registry=_registry(tmp_path / "r.yaml"))
    moving = result["force"]["planners"]["ppo"]["robot_moving"]["impulse"]
    assert moving["scenario_mean"] == pytest.approx(0.3)
    assert result["force"]["planners"]["ppo"]["missing_step_record"] == 0


@pytest.mark.parametrize(
    ("problem", "code"),
    [
        ("missing_scenario", "replacement_cells_differ"),
        ("missing_seed", "replacement_cells_differ"),
        ("degraded", "degraded_episode"),
        ("fallback", "arm_not_available"),
        ("hash_differs", "replacement_checkpoint_mismatch"),
        ("hash_missing", "replacement_checkpoint_mismatch"),
        ("registry_unpinned", "replacement_registry_unpinned"),
        ("extra_arm", "replacement_planners_differ"),
    ],
)
def test_replacement_fails_closed(tmp_path: Path, problem: str, code: str) -> None:
    """Missing cells, degraded or fallback rows and a hash other than the registry's refuse."""
    scen, seeds, readiness, arms = None, SEEDS, "native", None
    registry_sha = REPLACEMENT_SHA
    full = ["a", PROBE]
    if problem == "missing_scenario":
        scen = ["a"]
    elif problem == "missing_seed":
        seeds = SEEDS[:2]
    elif problem == "fallback":
        readiness = "fallback"
    elif problem == "registry_unpinned":
        registry_sha = ""
    elif problem in {"degraded", "hash_differs", "hash_missing", "extra_arm"}:
        weight = {"hash_differs": "d" * 64, "hash_missing": None}.get(problem, REPLACEMENT_SHA)
        arms = {
            "ppo_v0_2_0": _replacement_rows("ppo_v0_2_0", full, degraded=problem == "degraded"),
            "guarded_ppo_v0_2_0": _replacement_rows("guarded_ppo_v0_2_0", full, weight=weight),
        }
        if problem == "extra_arm":
            arms["orca_v0_2_0"] = _replacement_rows("orca_v0_2_0", full)
    main, repl = _replacement_setup(
        tmp_path, arms=arms, scenarios=scen, seeds=seeds, readiness=readiness
    )
    with pytest.raises(ana.AnalysisRefused) as exc:
        analyze(
            main,
            replacement_root=repl,
            model_registry=_registry(tmp_path / "r.yaml", registry_sha),
        )
    assert code in refusal_codes(exc)
    assert all(str(seed) not in json.dumps(exc.value.blockers) for seed in SEEDS)


def test_replacement_checks_its_own_frozen_commit(tmp_path: Path) -> None:
    """The replacement run is its own experiment and may carry its own frozen commit."""
    scen = ["a", PROBE]
    arms = {
        key: _replacement_rows(key, scen, git=OTHER_SHA) for key in ana.REPLACEMENT_KEYS.values()
    }
    main, _ = _replacement_setup(tmp_path, arms=arms)
    repl = tmp_path / "repl"
    manifest = json.loads((repl / "campaign_manifest.json").read_text())
    manifest["git"]["commit"] = OTHER_SHA
    (repl / "campaign_manifest.json").write_text(json.dumps(manifest))
    registry = _registry(tmp_path / "r.yaml")
    with pytest.raises(ana.AnalysisRefused) as exc:
        analyze(main, replacement_root=repl, model_registry=registry)
    assert "wrong_head" in refusal_codes(exc)
    result = analyze(
        main,
        replacement_root=repl,
        model_registry=registry,
        replacement_expected_commit=OTHER_SHA,
    )
    assert result["inputs"]["replacement"]["commit"] == OTHER_SHA


def test_addendum_keeps_old_weight_ppo_as_transfer_reference_under_replacement(
    tmp_path: Path,
) -> None:
    """With the replacement active, the addendum still compares against old-weight ppo."""
    main, repl = _replacement_setup(tmp_path)
    arms = {
        key: full_grid(["a", PROBE]) for keys in ana.PPO_RETRAINED_ARMS.values() for key in keys
    }
    other = write_campaign(tmp_path / "ppo", arms, scenarios=["a", PROBE])
    result = analyze(
        main,
        replacement_root=repl,
        model_registry=_registry(tmp_path / "r.yaml"),
        compare_root=other,
        comparison="ppo_retrained",
    )
    transfer = result["comparison"]["retrained_vs_transfer"]["planners"]
    # Old-weight ppo times out everywhere; the replacement ppo completes everywhere.
    assert transfer["ppo_retrained_v3_a"]["completion"]["main"] == pytest.approx(0.0)
    assert transfer["ppo_retrained_v3_a"]["completion"]["delta"] == pytest.approx(1.0)


def test_addendum_completion_gain_with_flagged_collision_increase_is_not_an_improvement(
    tmp_path: Path,
) -> None:
    """Plan, retrained vs transfer: read collision alongside completion."""
    scen = ["a", "b"]
    seeds = list(range(1001, 1011))
    main = write_campaign(
        tmp_path / "main",
        {"ppo": full_grid(scen, seeds, outcome="timeout")},
        scenarios=scen,
        seeds=seeds,
    )
    mixed = [row("a", k) for k in seeds] + [row("b", k, "collision") for k in seeds]
    arms = {
        "ppo_retrained_v3_a": full_grid(scen, seeds),
        "ppo_retrained_v3_b": mixed,
        "ppo_retrained_v4_a": full_grid(scen, seeds, outcome="timeout"),
        "ppo_retrained_v4_b": full_grid(scen, seeds, outcome="collision"),
    }
    other = write_campaign(tmp_path / "ppo", arms, scenarios=scen, seeds=seeds)
    result = analyze(main, compare_root=other, comparison="ppo_retrained")
    transfer = result["comparison"]["retrained_vs_transfer"]["planners"]
    assert transfer["ppo_retrained_v3_a"]["reading"] == "completion_gain"
    assert transfer["ppo_retrained_v3_b"]["reading"] == "not_an_improvement"
    assert transfer["ppo_retrained_v4_a"]["reading"] == "inconclusive"
    assert transfer["ppo_retrained_v4_b"]["reading"] == "collision_increase"
    assert "not_an_improvement" in ana.render_markdown(result)


def test_cli_replacement_root_writes_substitution_or_refuses(tmp_path: Path) -> None:
    """The command-line option takes the replacement root; a mismatch exits 2 with refusal.json."""
    main, repl = _replacement_setup(tmp_path)
    out = tmp_path / "out"
    args = ["--campaign-root", str(main), "--expected-commit", SHA, "--output-dir", str(out)]
    args += ["--replacement-root", str(repl)]
    assert ana.main([*args, "--model-registry", str(_registry(tmp_path / "r.yaml"))]) == 0
    assert "Substitution:" in (out / "tables.md").read_text()
    bad = _registry(tmp_path / "bad.yaml", "e" * 64)
    refused = tmp_path / "refused"
    args[args.index(str(out))] = str(refused)
    assert ana.main([*args, "--model-registry", str(bad)]) == 2
    codes = {b["code"] for b in json.loads((refused / "refusal.json").read_text())["blockers"]}
    assert codes == {"replacement_checkpoint_mismatch"}


@pytest.mark.parametrize(
    "kind",
    [
        "radius_030",
        "radius_040",
        "radius_045",
        "ped_radius_025",
        "ped_radius_030",
        "obs_noise_010",
        "latency_200ms",
    ],
)
def test_sensitivity_pairs_and_radius_rankings(tmp_path: Path, kind: str) -> None:
    """A complete switch of outcomes gives a point interval and reverses the order."""
    success = full_grid(["a"])
    timeout = full_grid(["a"], outcome="timeout")
    main = write_campaign(tmp_path / "main", {"x": success, "y": timeout}, scenarios=["a"])
    other = write_campaign(tmp_path / "arm", {"x": timeout, "y": success}, scenarios=["a"])
    result = analyze(main, compare_root=other, comparison=kind)["comparison"]
    shift = result["planners"]["x"]
    assert shift["completion"]["ci95"] == [-1.0, -1.0]
    assert shift["timeout"]["delta"] == 1.0
    assert shift["timeout"]["flag"]
    if kind.startswith(("radius_", "ped_radius_")):
        [pair] = result["ranking_reversals"]
        assert pair["pair"] == ["x", "y"]
        assert pair["reversal"]
    else:
        assert "ranking_reversals" not in result


@pytest.mark.parametrize("kind", ["perfect_perception", "obs_noise_010", "latency_200ms"])
def test_goal_pair_differences_cannot_cancel(tmp_path: Path, kind: str) -> None:
    """Swapping two Goal outcomes preserves the mean but violates perception invariance."""
    first, second, third = SEEDS
    left = [row("a", first), row("a", second, "timeout"), row("a", third)]
    right = [row("a", first, "timeout"), row("a", second), row("a", third)]
    main = write_campaign(tmp_path / "main", {"goal": left}, scenarios=["a"])
    other = write_campaign(tmp_path / "arm", {"goal": right}, scenarios=["a"])
    if kind == "latency_200ms":
        result = analyze(main, compare_root=other, comparison=kind)["comparison"]
        assert result["planners"]["goal"]["completion"]["delta"] == 0
        return
    with pytest.raises(ana.AnalysisRefused) as exc:
        analyze(main, compare_root=other, comparison=kind)
    assert refusal_codes(exc) == {"goal_pair_mismatch"}
    assert exc.value.blockers[0]["episodes"] == 2
    assert str(first) not in str(exc.value.blockers)


def test_perception_cannot_drop_goal_pairs(tmp_path: Path) -> None:
    main = write_campaign(tmp_path / "main", {"goal": full_grid(["a", "b"])}, scenarios=["a", "b"])
    other = write_campaign(tmp_path / "arm", {"goal": full_grid(["a"])}, scenarios=["a"])
    with pytest.raises(ana.AnalysisRefused) as exc:
        analyze(main, compare_root=other, comparison="perfect_perception")
    assert refusal_codes(exc) == {"unpaired_comparison"}


@pytest.mark.parametrize("fault", ["duplicate", "missing"])
def test_probe_registration_cannot_shrink_or_repeat(tmp_path: Path, fault: str) -> None:
    """A repeated inventory key or a matching omission in rows and inventory must fail."""
    rows = full_grid(["a"]) + full_grid([PROBE], outcome="timeout")
    if fault == "missing":
        rows.pop()
    root = write_campaign(tmp_path / "main", {"p": rows}, scenarios=["a", PROBE])
    keys = [["p", "differential_drive", r["scenario_id"], r["seed"]] for r in rows]
    if fault == "duplicate":
        keys.append(keys[-1])
    write_inventory(root, keys)
    with pytest.raises(ana.AnalysisRefused) as exc:
        analyze(root)
    assert "invalid_probe_inventory" in refusal_codes(exc)


def test_main_probe_uses_its_360_inventory_keys(tmp_path: Path) -> None:
    seeds = list(range(1001, 1031))
    rows = full_grid(["a"], seeds) + full_grid([PROBE], seeds, outcome="timeout")
    root = write_campaign(
        tmp_path / "main", {f"p{i}": rows for i in range(12)}, scenarios=["a", PROBE], seeds=seeds
    )
    probe = analyze(root)["probe"]
    assert probe["registered_episodes"] == 360
    assert all(p["zero_contact_stop"] == p["episodes"] == 30 for p in probe["planners"].values())


# ---------------------------------------------------------------- comparison arm binding


def _radius_runs(tmp_path: Path, arm: str) -> tuple[Path, Path]:
    """Return main and a run of ``arm`` whose rows switch the two planners' outcomes."""
    success, timeout = full_grid(["a"]), full_grid(["a"], outcome="timeout")
    main = write_campaign(tmp_path / "main", {"x": success, "y": timeout}, scenarios=["a"])
    other = write_campaign(tmp_path / "arm", {"x": timeout, "y": success}, scenarios=["a"])
    return bind_arm(main, "main", reference_for=arm), bind_arm(other, arm)


def _cli(main: Path, other: Path, comparison: str, out: Path) -> int:
    return ana.main(
        [
            "--campaign-root",
            str(main),
            "--expected-commit",
            SHA,
            "--compare-root",
            str(other),
            "--comparison",
            comparison,
            "--output-dir",
            str(out),
        ]
    )


@pytest.mark.parametrize("arm", ["ped_radius_025", "ped_radius_030"])
def test_pedestrian_radius_analysis_binds_worker_variant(tmp_path: Path, arm: str) -> None:
    """A worker variant keeps its own digest and the parent arm's treatment."""
    main, other = _radius_runs(tmp_path, arm)
    bind_arm(other, f"{arm}_w28", treatment_of=arm)
    out = tmp_path / "tables"
    assert _cli(main, other, arm, out) == 0
    result = json.loads((out / "analysis.json").read_text())
    binding = result["inputs"]["comparison"]["arm_binding"]
    assert binding["config_sha256"] == _arm_config_sha256(f"{arm}_w28")
    assert binding["treatment_fields"] == [
        f"effective_physics.radius_roles.{role}"
        for role in ("force_kernel_m", "metric_m", "physical_contact_m", "placement_m")
    ]

    inventory_path = other / "episode_inventory.json"
    inventory = json.loads(inventory_path.read_text())
    inventory["campaign_config_sha256"] = _arm_config_sha256(arm)
    inventory_path.write_text(json.dumps(inventory))
    assert _cli(main, other, arm, tmp_path / "mismatched") == 2


def test_cli_refuses_a_run_under_another_arm_label(tmp_path: Path) -> None:
    """A 0.45 m run passed as radius_030 writes a refusal instead of a 0.30 m report."""
    main, other = _radius_runs(tmp_path, "radius_045")
    out = tmp_path / "wrong"
    assert _cli(main, other, "radius_030", out) == 2
    assert not (out / "analysis.json").exists()
    assert not (out / "tables.md").exists()
    blockers = json.loads((out / "refusal.json").read_text())["blockers"]
    assert {b["code"] for b in blockers} == {"comparison_arm_mismatch"}
    assert {b["source"] for b in blockers} == {"manifest", "episode_inventory", "episode_rows"}
    assert not any(str(seed) in json.dumps(blockers) for seed in SEEDS)
    right = tmp_path / "right"
    assert _cli(main, other, "radius_045", right) == 0
    result = json.loads((right / "analysis.json").read_text())
    binding = result["inputs"]["comparison"]["arm_binding"]
    assert binding["config_sha256"] == _arm_config_sha256("radius_045")
    assert "scenario_params.effective_robot_plant.radius" in binding["treatment_fields"]


@pytest.mark.parametrize("reference_arm", ["radius_040", "main"])
def test_cli_refuses_a_swapped_comparison_reference(tmp_path: Path, reference_arm: str) -> None:
    """The reference must identify main and record its 0.35 m radius in both fields."""
    success, timeout = full_grid(["a"]), full_grid(["a"], outcome="timeout")
    other = bind_arm(
        write_campaign(tmp_path / "other", {"x": timeout, "y": success}, scenarios=["a"]),
        "radius_045",
    )
    for record in [*success, *timeout]:
        _set_field(record, "scenario_params.effective_robot_plant.radius", 0.35)
        _set_field(record, "effective_physics.clearance_definition.robot_radius_m", 0.35)
    # Give the genuine reference the opposite outcomes from both radius runs.
    main = bind_arm(
        write_campaign(tmp_path / "reference", {"x": success, "y": timeout}, scenarios=["a"]),
        "main",
    )
    swapped = bind_arm(
        write_campaign(tmp_path / "swapped", {"x": timeout, "y": success}, scenarios=["a"]),
        reference_arm,
        treatment_of="radius_040",
    )
    out = tmp_path / "wrong"
    assert _cli(swapped, other, "radius_045", out) == 2
    assert {path.name for path in out.iterdir()} == {"refusal.json"}
    blockers = json.loads((out / "refusal.json").read_text())["blockers"]
    assert {blocker["code"] for blocker in blockers} == {"comparison_reference_mismatch"}
    sources = {"episode_rows"}
    if reference_arm == "radius_040":
        sources.update(("manifest", "episode_inventory"))
    assert {blocker["source"] for blocker in blockers} == sources

    right = tmp_path / "right"
    assert _cli(main, other, "radius_045", right) == 0
    result = json.loads((right / "analysis.json").read_text())
    assert result["inputs"]["main"]["arm_binding"]["config_sha256"] == _arm_config_sha256("main")
    assert result["comparison"]["planners"]["x"]["completion"]["delta"] == -1.0
    [pair] = result["comparison"]["ranking_reversals"]
    assert pair["reversal"]


@pytest.mark.parametrize("defect", ["missing_digest", "inventory_digest", "row_treatment"])
def test_comparison_arm_needs_its_digest_and_recorded_treatment(
    tmp_path: Path, defect: str
) -> None:
    """Each recorded identity of the analyzed run must name the selected arm."""
    main, other = _radius_runs(tmp_path, "radius_045")
    if defect == "missing_digest":
        manifest_path = other / "campaign_manifest.json"
        manifest = json.loads(manifest_path.read_text())
        del manifest["step_zero_inputs"]
        manifest_path.write_text(json.dumps(manifest))
    elif defect == "inventory_digest":
        inventory_path = other / "episode_inventory.json"
        inventory = json.loads(inventory_path.read_text())
        inventory["campaign_config_sha256"] = _arm_config_sha256("radius_030")
        inventory_path.write_text(json.dumps(inventory))
    else:
        bind_arm(other, "radius_045", treatment_of="radius_030")
    with pytest.raises(ana.AnalysisRefused) as exc:
        analyze(main, compare_root=other, comparison="radius_045", bind=False)
    assert refusal_codes(exc) == {"comparison_arm_mismatch"}
    sources = {b["source"] for b in exc.value.blockers}
    expected = {
        "missing_digest": {"manifest"},
        "inventory_digest": {"episode_inventory"},
        "row_treatment": {"episode_rows"},
    }[defect]
    assert sources == expected
    if defect == "row_treatment":
        assert exc.value.blockers[0]["episodes"] == 2 * len(SEEDS)


def test_arm_without_register_treatment_is_bound_by_its_digest(tmp_path: Path) -> None:
    """The retrained-PPO addendum has no register treatment; its campaign digest binds it."""
    assert ana.comparison_treatment("ppo_retrained") == []
    main, other = _radius_runs(tmp_path, "radius_045")
    with pytest.raises(ana.AnalysisRefused) as exc:
        analyze(main, compare_root=other, comparison="ppo_retrained", bind=False)
    assert {b["source"] for b in exc.value.blockers} == {"manifest", "episode_inventory"}
