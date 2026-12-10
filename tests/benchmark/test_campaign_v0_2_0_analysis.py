"""Tests for the pre-declared 0.2.0 campaign analysis (configs/benchmarks/campaign_v0_2_0_analysis.md).

Every fixture is a small synthetic campaign directory in the runner's layout. Seeds are
development seeds only.
"""

from __future__ import annotations

import gzip
import hashlib
import json
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from robot_sf.benchmark import campaign_v0_2_0_analysis as ana

if TYPE_CHECKING:
    from pathlib import Path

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
) -> dict[str, Any]:
    """Return one episode row with the fields the runner writes.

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
        "effective_physics": {"integration": {"dt_s": 0.1}},
        "metric_parameters": {
            "threshold_profile": {
                "comfort_force_definition": "recorded_robot_pedestrian_force_magnitude",
                "comfort_force_threshold": 2.0,
            }
        },
        "first_pedestrian_contact": {"classification": contact} if contact else None,
        **({"_trace": trace} if trace is not None else {}),
    }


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
        arm_dir = root / "runs" / f"{key}__differential_drive"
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


def analyze(root: Path, **kwargs: Any) -> dict[str, Any]:
    """Run the analysis with the fixture commit."""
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
    counts = analyze(root)["contact_attribution"]["planners"]["p"]
    assert counts == {
        "active": 1,
        "passive": 1,
        "passive_friendly": 1,
        "unclassified": 0,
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
        tmp_path / "plant", {"p": plant_rows}, scenarios=["same", "budget", "moved"]
    )
    groups = tmp_path / "groups.yaml"
    groups.write_text("unchanged: [same]\ntime_budget_only: [budget]\nchanged: [moved]\n")
    result = analyze(main, compare_root=plant, comparison="legacy_plant", task_groups=groups)
    comparison = result["comparison"]
    assert comparison["groups"]["unchanged"]["scenarios"] == ["same"]
    assert comparison["groups"]["common"]["scenarios"] == ["budget", "same"]
    assert comparison["changed_tasks"]["moved"]["p"]["completion_delta"] == pytest.approx(-1.0)
    assert comparison["new_in_0_2_0"] == ["new"]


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
    """The registered size (20,520 for main) must match the grid."""
    root = write_campaign(tmp_path / "c", {"p": full_grid(["a"])}, scenarios=["a"])
    with pytest.raises(ana.AnalysisRefused) as exc:
        analyze(root, expected_episodes=20520)
    assert "episode_count_mismatch" in refusal_codes(exc)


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
