"""Tests for the 0.2.0 RQ3 guard x escape x plant analyzer (issue #10761).

The spec is the three dated amendments (docs/benchmark/release_0_2_0_rq3_controls_amendment.md,
docs/benchmark/release_0_2_0_rq3_amendment_2.md, docs/benchmark/release_0_2_0_rq3_amendment_3.md)
and the bindings file. All fixtures are synthetic and use development seeds only. By default the
fixtures have the amendment-3 shape: P0 has no rows for the seven route-infeasible cells.
"""

from __future__ import annotations

import functools
import gzip
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

from robot_sf.benchmark import rq3_v0_2_0_analysis as rq3

ROOT = Path(__file__).resolve().parents[2]
C_STD = "hybrid_rule_v4_fast_progress_static_escape"
C_CONT = "hybrid_rule_v4_fast_progress_static_escape_continuous"
SEEDS = tuple(range(1001, 1011))
EXTRA = "classic_crossing_low"
PROBE = "francis2023_narrow_doorway"
HALLWAY = "francis2023_narrow_hallway_scaled_v1"
ARMS = ("G0E0", "G0E1", "G1E0", "G1E1")
# Amendment 3: the seven cells P0 does not run.
P0_EXCLUDED = (
    "classic_bottleneck_low_scaled_v1",
    "classic_bottleneck_medium_scaled_v1",
    "classic_bottleneck_high_scaled_v1",
    "classic_doorway_low_scaled_v1",
    "classic_doorway_medium_scaled_v1",
    "classic_doorway_high_scaled_v1",
    PROBE,
)


@functools.cache
def _groups() -> dict[str, list[str]]:
    return rq3.load_design(ROOT).groups


def _omit(*extra: tuple[str, str], p0_excluded: tuple[str, ...] = P0_EXCLUDED):
    return frozenset({("P0", cell) for cell in p0_excluded} | set(extra))


def _all_scenarios() -> list[str]:
    cells = [cell for cells in _groups().values() for cell in cells]
    return sorted({*cells, EXTRA, PROBE})


def _group_of(scenario: str) -> str | None:
    for group, cells in _groups().items():
        if scenario in cells:
            return group
    return None


def _neutral(**_: Any) -> dict[str, bool]:
    return {"success": True, "wall": False, "ped": False, "timeout": False}


def _row(
    controller: str,
    plant: str,
    arm: str,
    scenario: str,
    seed: int,
    values: dict[str, bool],
    *,
    mechanism: dict[str, Any] | str | None = "default",
) -> dict[str, Any]:
    collision = values["wall"] or values["ped"]
    success = values["success"] and not collision
    timeout = values["timeout"] and not success and not collision
    termination = "success" if success else "collision" if collision else "max_steps"
    if mechanism == "default":
        guard = arm.startswith("G1")
        escape = arm.endswith("E1")
        mechanism = {
            "guard_candidate_rejections": (seed % 3) + 1 if guard else 0,
            "guard_first_step": seed % 5 if guard else None,
            "braking_candidate_rejections": 1 if guard and seed % 2 else 0,
            "braking_first_step": 7 if guard and seed % 2 else None,
            "escape_steps": 2 if escape else 0,
            "escape_first_step": 11 if escape else None,
        }
    return {
        "episode_id": f"{controller}-{plant}-{arm}-{scenario}-{seed}",
        "scenario_id": scenario,
        "seed": seed,
        "git_hash": "a" * 40,
        "steps": 50 if success else 120,
        "termination_reason": termination,
        "outcome": {
            "route_complete": success,
            "collision_event": collision,
            "timeout_event": timeout,
        },
        "metrics": {
            "wall_collisions": 1.0 if values["wall"] else 0.0,
            "ped_collision_count": 1 if values["ped"] else 0,
        },
        "algorithm_metadata": {"hybrid_mechanism": mechanism},
    }


def write_inputs(  # noqa: PLR0913 - one switch per fixture variant
    root: Path,
    outcome_fn=_neutral,
    *,
    controllers: tuple[str, ...] = (C_STD,),
    seeds: tuple[int, ...] = SEEDS,
    null_block: tuple[str, str, str] | None = None,
    drop: tuple[str, str, str] | None = None,
    duplicate: tuple[str, str, str] | None = None,
    omit: frozenset[tuple[str, str]] | None = None,
    plants: tuple[str, ...] = ("P0", "P1"),
) -> Path:
    """Write one JSONL per arm and the arms manifest; return the manifest path.

    ``omit`` holds (plant, scenario) pairs that get no rows in any arm of that plant; the
    default is the amendment-3 shape (no P0 rows for the seven excluded cells).
    """
    omit = _omit() if omit is None else omit
    arms = []
    for controller in controllers:
        for plant in plants:
            for arm in ARMS:
                rows = []
                for scenario in _all_scenarios():
                    if (plant, scenario) in omit:
                        continue
                    for seed in seeds:
                        values = outcome_fn(
                            controller=controller,
                            plant=plant,
                            guard=int(arm[1]),
                            escape=int(arm[3]),
                            group=_group_of(scenario),
                            scenario=scenario,
                            seed=seed,
                        )
                        rows.append(_row(controller, plant, arm, scenario, seed, values))
                key = (controller, plant, arm)
                if null_block == key:
                    rows[3]["algorithm_metadata"]["hybrid_mechanism"] = None
                if drop == key:
                    rows.pop(5)
                if duplicate == key:
                    rows.append(rows[0])
                path = root / f"{controller}__{plant}__{arm}.jsonl"
                path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
                arms.append(
                    {"controller": controller, "plant": plant, "arm": arm, "episodes": path.name}
                )
    manifest = root / "arms.json"
    manifest.write_text(json.dumps({"arms": arms}), encoding="utf-8")
    return manifest


def _run(manifest: Path, **kwargs: Any) -> dict[str, Any]:
    return rq3.analyze(manifest, repo_root=ROOT, bootstrap_seed=1001, **kwargs)


# ---------------------------------------------------------------- design


def test_design_reads_bindings_groups_and_controllers() -> None:
    """Primary groups come from the development group file, the fourth from amendment 2."""
    design = rq3.load_design(ROOT)
    assert list(design.groups) == [
        "static_constriction",
        "portal",
        "crowding_control",
        "width_scaled_confinement",
    ]
    assert len(design.groups["width_scaled_confinement"]) == 7
    assert all(c.endswith("_scaled_v1") for c in design.groups["width_scaled_confinement"])
    assert design.controllers == [C_STD, C_CONT]
    assert design.primary_metric == "collision_free_completion"
    assert design.moderation_outcome == "wall_contact_share"


# ---------------------------------------------------------------- reading rules


def _g(est: float, lo: float, hi: float) -> dict[str, float]:
    return {"estimate_pp": est, "ci95_pp": [lo, hi]}


@pytest.mark.parametrize(
    ("static", "portal", "control", "reading", "limit"),
    [
        (_g(20, 10, 30), _g(1, -2, 4), 3.0, "holds", None),
        (_g(20, 10, 30), _g(8, 2, 14), 3.0, "holds", None),
        (_g(-20, -30, -10), _g(1, -2, 4), 3.0, "reverses", None),
        (_g(1, -2, 4), _g(0, -4.9, 4.9), 30.0, "negligible", None),
        (_g(2, -6, 10), _g(1, -2, 4), 0.0, "inconclusive", None),
        (_g(20, 10, 30), _g(-20, -30, -10), 0.0, "partial", "conflicting_group_effects"),
        (_g(20, 10, 30), _g(1, -2, 4), 25.0, "partial", "crowding_comparison"),
        (_g(4, 1, 7), _g(1, -2, 4), 0.0, "partial", "one_sided_or_sub_threshold"),
        (_g(6, -1, 13), _g(1, -2, 4), 0.0, "partial", "one_sided_or_sub_threshold"),
    ],
)
def test_directional_reading_covers_every_reading(static, portal, control, reading, limit) -> None:
    """Amendment 1: holds, reverses, negligible, inconclusive, partial with its named limit."""
    result = rq3.directional_reading(
        {"static_constriction": static, "portal": portal}, control_estimate_pp=control
    )
    assert result["reading"] == reading
    assert result["partial_limit"] == limit


def test_holds_needs_control_smaller_than_every_qualifying_effect() -> None:
    """|crowding| must be below the smallest qualifying confinement effect, not the largest."""
    groups = {"static_constriction": _g(30, 20, 40), "portal": _g(8, 2, 14)}
    assert rq3.directional_reading(groups, control_estimate_pp=7.9)["reading"] == "holds"
    assert rq3.directional_reading(groups, control_estimate_pp=8.0)["reading"] == "partial"


def test_threshold_and_margin_edges() -> None:
    """Exactly 5 points qualifies; an interval touching -5 or +5 is not strictly inside."""
    qualify = rq3.directional_reading(
        {"a": _g(5.0, 0.1, 9.0), "b": _g(0, -1, 1)}, control_estimate_pp=0.0
    )
    assert qualify["reading"] == "holds"
    touching = rq3.directional_reading(
        {"a": _g(0, -5.0, 4.0), "b": _g(0, -1, 1)}, control_estimate_pp=0.0
    )
    assert touching["reading"] == "partial"
    reaching = rq3.directional_reading(
        {"a": _g(0, -5.0, 5.0), "b": _g(0, -1, 1)}, control_estimate_pp=0.0
    )
    assert reaching["reading"] == "inconclusive"


@pytest.mark.parametrize(
    ("group", "control", "reading"),
    [
        (_g(20, 10, 30), 3.0, "holds"),
        (_g(-20, -30, -10), 3.0, "reverses"),
        (_g(1, -2, 4), 30.0, "negligible"),
        (_g(0, -9, 9), 0.0, "inconclusive"),
        (_g(20, 10, 30), 25.0, "partial"),
        (_g(3, 1, 6), 0.0, "partial"),
    ],
)
def test_width_scaled_reading_covers_every_reading(group, control, reading) -> None:
    """Amendment 2: the width-scaled group gets its own five-way reading."""
    result = rq3.directional_reading(
        {"width_scaled_confinement": group}, control_estimate_pp=control
    )
    assert result["reading"] == reading


# ---------------------------------------------------------------- end to end


def _guard_helps(*, guard: int, group: str | None, **_: Any) -> dict[str, bool]:
    confined = group in ("static_constriction", "portal", "width_scaled_confinement")
    return {"success": bool(guard) or not confined, "wall": False, "ped": False, "timeout": False}


def _guard_hurts(*, guard: int, group: str | None, **_: Any) -> dict[str, bool]:
    confined = group in ("static_constriction", "portal", "width_scaled_confinement")
    return {"success": not (guard and confined), "wall": False, "ped": False, "timeout": False}


def _seed_noise(*, guard: int, group: str | None, seed: int, **_: Any) -> dict[str, bool]:
    # Guard on helps on odd seeds and hurts on even seeds inside confinement: point 0, wide CI.
    confined = group in ("static_constriction", "portal", "width_scaled_confinement")
    if not confined:
        return _neutral()
    helps = seed % 2 == 1
    success = bool(guard) == helps
    return {"success": success, "wall": False, "ped": False, "timeout": False}


@pytest.mark.parametrize(
    ("outcome_fn", "reading", "estimate"),
    [
        (_guard_helps, "holds", 100.0),
        (_guard_hurts, "reverses", -100.0),
        (_neutral, "negligible", 0.0),
        (_seed_noise, "inconclusive", 0.0),
    ],
)
def test_guard_reading_end_to_end(tmp_path: Path, outcome_fn, reading, estimate) -> None:
    """Primary (P1) guard reading and width-scaled reading from synthetic episode files."""
    result = _run(write_inputs(tmp_path, outcome_fn))
    ctrl = result["controllers"][C_STD]
    primary = ctrl["readings"]["guard_primary_P1"]
    assert primary["reading"] == reading
    assert primary["groups"]["static_constriction"]["estimate_pp"] == pytest.approx(estimate)
    assert ctrl["readings"]["guard_width_scaled_P1"]["reading"] == reading


def test_partial_crowding_end_to_end(tmp_path: Path) -> None:
    """A guard effect as large in crowding as in confinement gives partial (crowding)."""

    def everywhere(*, guard: int, **_: Any) -> dict[str, bool]:
        return {"success": bool(guard), "wall": False, "ped": False, "timeout": False}

    result = _run(write_inputs(tmp_path, everywhere))
    primary = result["controllers"][C_STD]["readings"]["guard_primary_P1"]
    assert primary["reading"] == "partial"
    assert primary["partial_limit"] == "crowding_comparison"


def _legacy_walls(*, plant: str, guard: int, group: str | None, **_: Any) -> dict[str, bool]:
    """P0 guard-off arms hit walls in static constriction and portal; P1 never does."""
    wall = plant == "P0" and not guard and group in ("static_constriction", "portal")
    return {"success": not wall, "wall": wall, "ped": False, "timeout": False}


def test_plant_moderation_on_wall_contact_share(tmp_path: Path) -> None:
    """M = Gamma1 - Gamma0 on wall-contact share; expectation M > 0 in confinement."""
    result = _run(write_inputs(tmp_path, _legacy_walls))
    ctrl = result["controllers"][C_STD]
    sc = ctrl["groups"]["static_constriction"]
    assert sc["contrasts"]["P0"]["guard_main"]["wall_contact_share"]["estimate_pp"] == -100.0
    assert sc["contrasts"]["P1"]["guard_main"]["wall_contact_share"]["estimate_pp"] == 0.0
    moderation = sc["plant_contrasts"]["guard_main_plant_moderation"]["wall_contact_share"]
    assert moderation["estimate_pp"] == 100.0
    assert moderation["ci95_pp"] == [100.0, 100.0]
    reading = ctrl["readings"]["plant_moderation_wall_contact_share"]
    assert reading["reading"] == "holds"
    assert set(reading["groups"]) == {"static_constriction", "portal"}
    # Collision-free completion moderation and the plant terms stay descriptive.
    pc = sc["plant_contrasts"]
    assert pc["guard_main_plant_moderation"]["collision_free_completion"]["estimate_pp"] == -100.0
    assert set(pc) == {
        "guard_main_plant_moderation",
        "plant_main",
        "plant_by_escape_interaction",
        "plant_by_guard_by_escape_interaction",
    }
    assert ctrl["status"]["plant_main"] == "descriptive"


def test_contrast_arithmetic_matches_amendment(tmp_path: Path) -> None:
    """Guard, escape, interaction and the four conditional differences use amendment 1."""

    def cell_rates(*, guard: int, escape: int, seed: int, **_: Any) -> dict[str, bool]:
        # Y00=0.0, Y01=0.2, Y10=0.5, Y11=1.0 via seed fractions over ten seeds.
        cut = {(0, 0): 0, (0, 1): 2, (1, 0): 5, (1, 1): 10}[(guard, escape)]
        return {"success": (seed - 1001) < cut, "wall": False, "ped": False, "timeout": False}

    result = _run(write_inputs(tmp_path, cell_rates))
    c = result["controllers"][C_STD]["groups"]["portal"]["contrasts"]["P1"]
    est = {name: c[name]["collision_free_completion"]["estimate_pp"] for name in c}
    assert est["guard_main"] == pytest.approx(((50 - 0) + (100 - 20)) / 2)
    assert est["escape_main"] == pytest.approx(((20 - 0) + (100 - 50)) / 2)
    assert est["guard_by_escape_interaction"] == pytest.approx((100 - 20) - (50 - 0))
    assert est["guard_given_escape_off"] == pytest.approx(50)
    assert est["guard_given_escape_on"] == pytest.approx(80)
    assert est["escape_given_guard_off"] == pytest.approx(20)
    assert est["escape_given_guard_on"] == pytest.approx(50)


def test_mechanism_counts_by_plant_arm_group(tmp_path: Path) -> None:
    """Event shares and count/first-step distributions come from hybrid_mechanism."""
    result = _run(write_inputs(tmp_path))
    mech = result["controllers"][C_STD]["mechanism"]["P1"]["G1E0"]["static_constriction"]
    assert mech["runs"] == 8 * len(SEEDS)
    assert mech["guard_veto"]["share_of_runs"] == 1.0
    assert mech["braking_veto"]["share_of_runs"] == 0.5
    assert mech["escape"]["share_of_runs"] == 0.0
    assert mech["escape"]["count_distribution"] is None
    assert mech["guard_veto"]["count_distribution"]["min"] == 1.0
    assert mech["guard_veto"]["count_distribution"]["max"] == 3.0
    off = result["controllers"][C_STD]["mechanism"]["P0"]["G0E1"]["portal"]
    assert off["guard_veto"]["share_of_runs"] == 0.0
    assert off["escape"]["share_of_runs"] == 1.0
    assert off["escape"]["first_step_distribution"]["median"] == 11.0


def test_trajectory_sets_pick_largest_spread_with_ties(tmp_path: Path) -> None:
    """Largest binary-success spread; ties broken by scenario ID and then seed."""
    result = _run(write_inputs(tmp_path, _guard_helps))
    traj = result["controllers"][C_STD]["trajectories"]["static_constriction"]
    first_cell = sorted(_groups()["static_constriction"])[0]
    assert traj["four_arm_P1"]["scenario_id"] == first_cell
    assert traj["four_arm_P1"]["seed_index"] == 0  # position of SEEDS[0]
    assert traj["four_arm_P1"]["spread"] == 1.0
    assert set(traj["four_arm_P1"]["arms"]) == {f"P1_{a}" for a in ARMS}
    assert len(traj["eight_arm"]["arms"]) == 8
    marker = traj["four_arm_P1"]["arms"]["P1_G1E1"]
    assert {"guard_first_step", "escape_first_step", "termination_reason", "steps"} <= set(marker)


def test_width_scaled_under_legacy_plant_is_descriptive(tmp_path: Path) -> None:
    """Amendment 2: under P0 the width-scaled group has no reading."""
    result = _run(write_inputs(tmp_path, _guard_helps))
    readings = result["controllers"][C_STD]["readings"]
    assert "guard_width_scaled_P0" not in readings
    assert result["controllers"][C_STD]["status"]["width_scaled_confinement_under_P0"] == (
        "descriptive"
    )


def test_cells_and_additional_scenarios_reported(tmp_path: Path) -> None:
    """Each cell's completion and collision rates; ungrouped scenarios reported separately."""
    result = _run(write_inputs(tmp_path, _legacy_walls))
    ctrl = result["controllers"][C_STD]
    assert result["design"]["additional_scenarios"] == sorted([EXTRA, PROBE])
    cell = ctrl["cells"]["classic_bottleneck_low"]["P0"]["G0E0"]
    assert cell == {
        "collision_free_completion_pct": 0.0,
        "any_collision_pct": 100.0,
        "wall_contact_pct": 100.0,
        "pedestrian_contact_pct": 0.0,
        "timeout_pct": 0.0,
    }


def test_two_controllers_share_draws(tmp_path: Path) -> None:
    """Both bound controllers are analysed separately with the same bootstrap draws."""
    result = _run(write_inputs(tmp_path, _seed_noise, controllers=(C_STD, C_CONT)))
    a = result["controllers"][C_STD]["groups"]["portal"]["contrasts"]["P1"]["guard_main"]
    b = result["controllers"][C_CONT]["groups"]["portal"]["contrasts"]["P1"]["guard_main"]
    assert a == b
    assert result["statistics"]["bootstrap_draws"] == 10_000


# ---------------------------------------------------------------- refusals


def test_null_mechanism_block_stops(tmp_path: Path) -> None:
    """Amendment 2: a hybrid row with a null block stops the analysis."""
    manifest = write_inputs(tmp_path, null_block=(C_STD, "P0", "G1E1"))
    with pytest.raises(rq3.RQ3AnalysisRefused) as info:
        _run(manifest)
    codes = {b["code"] for b in info.value.blockers}
    assert codes == {"null_hybrid_mechanism"}
    assert "would read as zero" in str(info.value.blockers[0]["detail"])
    assert "1001" not in json.dumps(info.value.blockers)


def test_incomplete_pairing_refused(tmp_path: Path) -> None:
    """A missing seed block slot prevents any reading."""
    with pytest.raises(rq3.RQ3AnalysisRefused) as info:
        _run(write_inputs(tmp_path, drop=(C_STD, "P1", "G0E1")))
    assert {b["code"] for b in info.value.blockers} == {"incomplete_pairing"}


def test_duplicate_rows_refused(tmp_path: Path) -> None:
    """A duplicated (scenario, seed) row in one arm is refused."""
    with pytest.raises(rq3.RQ3AnalysisRefused) as info:
        _run(write_inputs(tmp_path, duplicate=(C_STD, "P1", "G1E1")))
    assert "duplicate_episode" in {b["code"] for b in info.value.blockers}


def test_missing_arm_refused(tmp_path: Path) -> None:
    """All eight arms per controller are required."""
    manifest = write_inputs(tmp_path)
    payload = json.loads(manifest.read_text())
    payload["arms"] = [a for a in payload["arms"] if (a["plant"], a["arm"]) != ("P0", "G0E0")]
    manifest.write_text(json.dumps(payload))
    with pytest.raises(rq3.RQ3AnalysisRefused) as info:
        _run(manifest)
    assert {b["code"] for b in info.value.blockers} == {"missing_arm"}


def test_unbound_controller_and_wrong_commit_refused(tmp_path: Path) -> None:
    """Only the two bound controllers are accepted; --expected-commit checks every row."""
    manifest = write_inputs(tmp_path)
    payload = json.loads(manifest.read_text())
    payload["arms"][0]["controller"] = "orca"
    manifest.write_text(json.dumps(payload))
    with pytest.raises(rq3.RQ3AnalysisRefused) as info:
        _run(manifest)
    assert "unbound_controller" in {b["code"] for b in info.value.blockers}
    fresh = tmp_path / "fresh"
    fresh.mkdir()
    with pytest.raises(rq3.RQ3AnalysisRefused) as info:
        _run(write_inputs(fresh), expected_commit="b" * 40)
    assert {b["code"] for b in info.value.blockers} == {"wrong_commit"}


# ---------------------------------------------------------------- outputs and CLI


def test_outputs_are_deterministic_and_name_silent_points(tmp_path: Path) -> None:
    """Two runs give byte-identical JSON and Markdown; silent amendment points are listed."""
    manifest = write_inputs(tmp_path, _seed_noise)
    out_a, out_b = tmp_path / "a", tmp_path / "b"
    for out in (out_a, out_b):
        rq3.write_outputs(_run(manifest), out)
    for name in ("rq3_analysis.json", "rq3_summary.md"):
        assert (out_a / name).read_bytes() == (out_b / name).read_bytes()
    payload = json.loads((out_a / "rq3_analysis.json").read_text())
    silent = {note["topic"] for note in payload["amendment_silent"]}
    assert {"bootstrap_seed", "plant_term_formulas", "trajectory_spread_measure"} <= silent
    # The 0.0.8 comparison is computed now (#10762); the figures are a separate step.
    assert {note["topic"] for note in payload["not_computed"]} == {"trajectory_rendering"}
    assert payload["comparison_with_0_0_8"]["status"] == "descriptive"
    summary = (out_a / "rq3_summary.md").read_text()
    assert "Amendments silent" in summary
    assert "guard_primary_P1" in summary


def test_cli_exit_codes(tmp_path: Path) -> None:
    """Exit 0 writes both outputs; exit 2 writes refusal.json."""
    script = ROOT / "scripts/benchmark/analyze_rq3_v0_2_0.py"
    good_dir = tmp_path / "good"
    good_dir.mkdir()
    good = write_inputs(good_dir)
    ok = subprocess.run(
        [
            sys.executable,
            str(script),
            "--arms-manifest",
            str(good),
            "--output-dir",
            str(tmp_path / "out"),
            "--bootstrap-seed",
            "1001",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert ok.returncode == 0, ok.stderr
    assert (tmp_path / "out" / "rq3_analysis.json").is_file()
    assert (tmp_path / "out" / "rq3_summary.md").is_file()
    bad_dir = tmp_path / "bad"
    bad_dir.mkdir()
    bad = write_inputs(bad_dir, null_block=(C_STD, "P1", "G0E0"))
    refused = subprocess.run(
        [
            sys.executable,
            str(script),
            "--arms-manifest",
            str(bad),
            "--output-dir",
            str(tmp_path / "out_bad"),
            "--bootstrap-seed",
            "1001",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert refused.returncode == 2
    refusal = json.loads((tmp_path / "out_bad" / "refusal.json").read_text())
    assert refusal["blockers"][0]["code"] == "null_hybrid_mechanism"


def test_row_without_integer_seed_refused(tmp_path: Path) -> None:
    """A row whose seed is missing cannot be paired and is refused, not crashed on."""
    manifest = write_inputs(tmp_path)
    target = tmp_path / f"{C_STD}__P1__G1E1.jsonl"
    rows = [json.loads(line) for line in target.read_text().splitlines()]
    rows[0]["seed"] = None
    target.write_text("".join(json.dumps(r) + "\n" for r in rows))
    with pytest.raises(rq3.RQ3AnalysisRefused) as info:
        _run(manifest)
    assert "missing_slot_identity" in {b["code"] for b in info.value.blockers}


def test_estimator_reproduces_reviewed_0_0_8_guard_headline() -> None:
    """Cross-check on the dev-seed 0.0.8 packet: same draws give the reviewed guard effects.

    The packet has one plant and no mechanism block, so its rows enter the estimator directly
    (both plant slots hold the same rows; wall contact uses its obstacle count).
    """
    packet = ROOT / "docs/context/guard_escape_ablation"
    with gzip.open(packet / "evidence/episodes.jsonl.gz", "rt", encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    slots = {(r["planner_key"], r["scenario_id"], r["seed"]): r for r in rows}
    seeds = sorted({r["seed"] for r in rows})
    draws = np.random.default_rng(1001).integers(0, len(seeds), size=(10_000, len(seeds)))
    groups = yaml.safe_load((packet / "inputs/groups.yaml").read_text(encoding="utf-8"))
    expected = {
        "static_constriction": ["46.0", "42.5", "50.0"],
        "portal": ["34.0", "30.7", "37.1"],
        "crowding_control": ["-1.1", "-6.7", "5.0"],
    }
    for group, cells in groups.items():
        cube = np.zeros((len(seeds), len(cells), 2, 2, 2, len(rq3.OUTCOMES)))
        for i, seed in enumerate(seeds):
            for j, cell in enumerate(cells):
                for g in (0, 1):
                    for e in (0, 1):
                        row = dict(slots[(f"G{g}E{e}", cell, seed)])
                        metrics = row["metrics"]
                        row["metrics"] = {
                            **metrics,
                            "wall_collisions": metrics["obstacle_collision_count"],
                        }
                        values, code = rq3._row_values(row)
                        assert code is None
                        cube[i, j, :, g, e] = [values[o] for o in rq3.OUTCOMES]
        guard = rq3._group_section(cube, draws)["contrasts"]["P1"]["guard_main"]
        cfc = guard["collision_free_completion"]
        shown = [f"{v:.1f}" for v in (cfc["estimate_pp"], *cfc["ci95_pp"])]
        assert shown == expected[group], group


# ---------------------------------------------------------------- amendment 3: P0 exclusion


def test_design_reads_amendment_3_exclusion() -> None:
    """The bindings name the seven P0-excluded cells and the three moderation groups."""
    design = rq3.load_design(ROOT)
    assert sorted(design.p0_excluded) == sorted(P0_EXCLUDED)
    assert design.moderation_groups == ["static_constriction", "portal", "crowding_control"]
    assert "docs/benchmark/release_0_2_0_rq3_amendment_3.md" in design.sources
    excluded_in_width = set(design.groups["width_scaled_confinement"]) & set(P0_EXCLUDED)
    assert len(excluded_in_width) == 6
    assert set(design.groups["width_scaled_confinement"]) - set(P0_EXCLUDED) == {HALLWAY}


def test_amendment_3_shape_is_analysed(tmp_path: Path) -> None:
    """P0 without the seven cells is analysed; plant terms use only cells in both plants."""
    result = _run(write_inputs(tmp_path, _legacy_walls))
    ctrl = result["controllers"][C_STD]
    assert result["design"]["p0_excluded_scenarios"] == sorted(P0_EXCLUDED)
    assert result["design"]["moderation_groups"] == [
        "static_constriction",
        "portal",
        "crowding_control",
    ]
    # M and the plant terms on the three original groups, as before.
    for group in ("static_constriction", "portal", "crowding_control"):
        section = ctrl["groups"][group]
        assert section["plants"] == ["P0", "P1"]
        assert "guard_main_plant_moderation" in section["plant_contrasts"]
    reading = ctrl["readings"]["plant_moderation_wall_contact_share"]
    assert reading["reading"] == "holds"
    # Width-scaled group: P1 only; P0 contrast structurally infeasible, cells named.
    width = ctrl["groups"]["width_scaled_confinement"]
    assert width["plants"] == ["P1"]
    assert width["scenarios"] == 7
    assert set(width["arm_rates_pct"]) == {"P1"}
    assert set(width["contrasts"]) == {"P1"}
    infeasible = width["plant_contrasts"]
    assert infeasible["status"] == "structurally_infeasible"
    assert infeasible["excluded_from_P0"] == sorted(set(P0_EXCLUDED) - {PROBE})
    assert infeasible["cells_in_both_plants"] == [HALLWAY]
    assert "amendment 3" in infeasible["basis"]
    # The remaining scaled cell keeps descriptive P0 rows with contacts and time-outs.
    hallway_p0 = ctrl["cells"][HALLWAY]["P0"]["G0E0"]
    assert {"wall_contact_pct", "timeout_pct", "any_collision_pct"} <= set(hallway_p0)
    # Excluded cells, including the probe, have no P0 cell rates.
    for cell in P0_EXCLUDED:
        assert ctrl["cells"][cell]["P0"]["status"] == "structurally_infeasible"
        assert set(ctrl["cells"][cell]["P1"]) == set(ARMS)
    # The matched eight-arm set of the width-scaled group comes from the one shared cell.
    traj = ctrl["trajectories"]["width_scaled_confinement"]
    assert traj["eight_arm"]["scenario_id"] == HALLWAY
    assert traj["four_arm_P1"]["scenario_id"] in _groups()["width_scaled_confinement"]
    # P0 mechanism counts cover only the cells that ran under P0.
    mech_p0 = ctrl["mechanism"]["P0"]["G1E0"]["width_scaled_confinement"]
    assert mech_p0["runs"] == len(SEEDS)
    assert mech_p0["excluded_cells"] == sorted(set(P0_EXCLUDED) - {PROBE})
    assert ctrl["mechanism"]["P1"]["G1E0"]["width_scaled_confinement"]["runs"] == 7 * len(SEEDS)
    assert ctrl["mechanism"]["P0"]["G1E0"]["additional_scenarios"]["excluded_cells"] == [PROBE]
    silent = {note["topic"] for note in result["amendment_silent"]}
    assert {"width_scaled_P0_contrasts", "excluded_cell_inputs"} <= silent


def test_width_scaled_p1_reading_with_amendment_3_shape(tmp_path: Path) -> None:
    """The width-scaled guard reading stays a P1 reading over all seven cells."""
    result = _run(write_inputs(tmp_path, _guard_helps))
    reading = result["controllers"][C_STD]["readings"]["guard_width_scaled_P1"]
    assert reading["reading"] == "holds"
    assert reading["plant"] == "P1"
    entry = reading["groups"]["width_scaled_confinement"]
    assert entry["estimate_pp"] == 100.0


def test_summary_names_structurally_infeasible_cells(tmp_path: Path) -> None:
    """The Markdown summary names the P0 exclusion instead of a P0 or M value."""
    manifest = write_inputs(tmp_path)
    rq3.write_outputs(_run(manifest), tmp_path / "out")
    summary = (tmp_path / "out" / "rq3_summary.md").read_text()
    assert "structurally infeasible" in summary
    for cell in P0_EXCLUDED:
        assert cell in summary


@pytest.mark.parametrize("cell", [HALLWAY, "classic_bottleneck_low", EXTRA])
def test_other_missing_p0_cell_still_refused(tmp_path: Path, cell: str) -> None:
    """A P0 cell that amendment 3 does not exclude must be present in every P0 arm."""
    with pytest.raises(rq3.RQ3AnalysisRefused) as info:
        _run(write_inputs(tmp_path, omit=_omit(("P0", cell))))
    blockers = info.value.blockers
    assert {b["code"] for b in blockers} == {"incomplete_pairing"}
    assert {(b["plant"], b["arm"]) for b in blockers} == {("P0", a) for a in ARMS}


def test_excluded_cell_missing_from_p1_refused(tmp_path: Path) -> None:
    """P1 keeps all cells: an excluded cell absent from every arm is refused, not skipped."""
    with pytest.raises(rq3.RQ3AnalysisRefused) as info:
        _run(write_inputs(tmp_path, omit=_omit(("P1", PROBE))))
    blockers = info.value.blockers
    assert {b["code"] for b in blockers} == {"missing_p1_only_cell"}
    assert blockers[0]["scenarios"] == [PROBE]


def test_p0_rows_for_excluded_cells_refused(tmp_path: Path) -> None:
    """P0 rows for a cell that amendment 3 excludes contradict the binding and are refused."""
    with pytest.raises(rq3.RQ3AnalysisRefused) as info:
        _run(write_inputs(tmp_path, omit=_omit(p0_excluded=())))
    blockers = info.value.blockers
    assert {b["code"] for b in blockers} == {"excluded_cell_in_P0"}
    assert {b["arm"] for b in blockers} == set(ARMS)
    assert blockers[0]["scenarios"] == sorted(P0_EXCLUDED)


# ---------------------------------------------------------------- public and private outputs


def _seed_pattern(seeds: tuple[int, ...] = SEEDS) -> re.Pattern[str]:
    return re.compile(r"\b(" + "|".join(str(s) for s in seeds) + r")\b")


def test_public_outputs_carry_no_seed_value_or_episode_id(tmp_path: Path) -> None:
    """Review 2: public files name scenario and seed index; real ids go to a private file."""
    manifest = write_inputs(tmp_path, _guard_helps)
    out = tmp_path / "out"
    code = rq3.main(
        ["--arms-manifest", str(manifest), "--output-dir", str(out), "--bootstrap-seed", "7"]
    )
    assert code == 0
    public = [out / "rq3_analysis.json", out / "rq3_summary.md"]
    assert sorted(p.name for p in out.iterdir()) == sorted(p.name for p in public)
    for path in public:
        text = path.read_text(encoding="utf-8")
        assert not _seed_pattern().search(text), path.name
        assert "episode_id" not in text, path.name
    pick = json.loads(public[0].read_text())["controllers"][C_STD]["trajectories"][
        "static_constriction"
    ]["four_arm_P1"]
    assert pick["seed_index"] == 0
    assert "seed" not in pick
    assert all("episode_id" not in marker for marker in pick["arms"].values())
    private = tmp_path / "out_private" / rq3.PRIVATE_SELECTION_FILE
    assert "private" in rq3.PRIVATE_SELECTION_FILE
    picks = json.loads(private.read_text())["controllers"][C_STD]["static_constriction"]
    assert picks["four_arm_P1"]["seed"] == SEEDS[0]
    assert picks["four_arm_P1"]["episode_ids"]["P1_G1E1"].endswith(f"-{SEEDS[0]}")


def test_seed_index_follows_the_declared_seed_list(tmp_path: Path) -> None:
    """The index is the position in the manifest's declared seed list; a different set refuses."""
    manifest = write_inputs(tmp_path, _guard_helps)
    payload = json.loads(manifest.read_text())
    payload["seeds"] = list(reversed(SEEDS))
    manifest.write_text(json.dumps(payload))
    result = _run(manifest)
    pick = result["controllers"][C_STD]["trajectories"]["static_constriction"]["four_arm_P1"]
    assert pick["seed_index"] == len(SEEDS) - 1
    assert result["design"]["seed_index_basis"] == "declared seed list of the arms manifest"
    payload["seeds"] = list(SEEDS[:-1])
    manifest.write_text(json.dumps(payload))
    with pytest.raises(rq3.RQ3AnalysisRefused) as info:
        _run(manifest)
    assert {b["code"] for b in info.value.blockers} == {"seed_list_mismatch"}
    assert not _seed_pattern().search(json.dumps(info.value.blockers))


# ---------------------------------------------------------------- summary counts and ceiling


def _p1_cells(group: str) -> int:
    return len(_groups()[group])


def test_summary_shows_outcome_counts_and_mechanism_per_arm_and_group(tmp_path: Path) -> None:
    """Review 3: success, timeout, wall and pedestrian contact counts and mechanism statistics."""
    result = _run(write_inputs(tmp_path, _legacy_walls))
    counts = result["controllers"][C_STD]["groups"]["static_constriction"]["arm_counts"]
    n = _p1_cells("static_constriction") * len(SEEDS)
    assert counts["P1"]["G0E0"] == {
        "episodes": n,
        "success": n,
        "timeout": 0,
        "wall_contact": 0,
        "pedestrian_contact": 0,
    }
    assert counts["P0"]["G0E0"]["wall_contact"] == counts["P0"]["G0E0"]["episodes"]
    summary = rq3.render_markdown(result)
    assert "### Outcome counts and mechanism" in summary
    assert (
        "| Group | Plant | Arm | Episodes | Success | Timeout | Wall contact | "
        "Pedestrian contact | Guard veto runs | Escape runs |"
    ) in summary
    row_p1 = f"| static_constriction | P1 | G1E1 | {n} | {n} | 0 | 0 | 0 | {n} | {n} |"
    assert row_p1 in summary
    assert "| additional_scenarios | P1 | G0E0 |" in summary


def test_ceiling_note_for_negligible_contrast_at_full_success(tmp_path: Path) -> None:
    """Review 3: a negligible contrast with both arms at >= 99 % success names the ceiling."""
    neutral = rq3.render_markdown(_run(write_inputs(tmp_path, _neutral)))
    assert "Ceiling:" in neutral
    assert "`guard_primary_P1`" in neutral.split("Ceiling:")[1].splitlines()[0]
    fresh = tmp_path / "fresh"
    fresh.mkdir()
    helps = rq3.render_markdown(_run(write_inputs(fresh, _guard_helps)))
    assert "Ceiling:" not in helps


# ---------------------------------------------------------------- amendment 4: radius-only plant P0r

# Amendment 4: P0r drops amendment 3's seven cells and five start-clearance cells; the fixture
# scenario list holds none of the five, so its P0r rows lack exactly the seven.
WITH_P0R = ("P0", "P1", "P0r")
CONFINED = ("static_constriction", "portal")


def _omit_r(*extra: tuple[str, str], p0r_excluded: tuple[str, ...] = P0_EXCLUDED):
    return _omit(*extra) | {("P0r", cell) for cell in p0r_excluded}


def _write_r(root: Path, outcome_fn=_neutral, **kwargs: Any) -> Path:
    kwargs.setdefault("omit", _omit_r())
    return write_inputs(root, outcome_fn, plants=WITH_P0R, **kwargs)


def _walls(walls_without_guard: dict[str, bool]):
    """Guard-off arms hit walls in confinement in the plants marked True; P1 never does."""

    def outcome(*, plant: str, guard: int, group: str | None, **_: Any) -> dict[str, bool]:
        wall = walls_without_guard.get(plant, False) and not guard and group in CONFINED
        return {"success": not wall, "wall": wall, "ped": False, "timeout": False}

    return outcome


def _half_walls(*, plant: str, guard: int, group: str | None, seed: int, **_: Any):
    """P0 guard-off hits walls on every seed, P0r on odd seeds only (half the moderation)."""
    confined = group in CONFINED and not guard
    wall = confined and (plant == "P0" or (plant == "P0r" and seed % 2 == 1))
    return {"success": not wall, "wall": wall, "ped": False, "timeout": False}


def test_design_reads_amendment_4_radius_plant() -> None:
    """The bindings name the P0r exclusions (seven route plus five start cells) and its outcome."""
    design = rq3.load_design(ROOT)
    assert len(design.p0r_excluded) == 12
    assert set(P0_EXCLUDED) <= set(design.p0r_excluded)
    assert design.radius_outcome == "wall_contact_share"
    assert design.status["guard_main_radius_moderation"] == "positive_in_confinement"
    assert design.status["radius_share"] == "registered_rule"
    assert "docs/benchmark/release_0_2_0_rq3_amendment_4.md" in design.sources


def test_without_p0r_arms_the_analysis_is_unchanged(tmp_path: Path) -> None:
    """P0r is optional: a P0/P1 manifest gives the amendment-3 result and no radius readings."""
    ctrl = _run(write_inputs(tmp_path, _legacy_walls))["controllers"][C_STD]
    assert set(ctrl["readings"]) == {
        "guard_primary_P1",
        "guard_width_scaled_P1",
        "plant_moderation_wall_contact_share",
    }
    assert "radius" not in ctrl


def test_radius_reproduces_the_whole_moderation(tmp_path: Path) -> None:
    """Walls under P0 and P0r alike: radius_moderation holds and the radius carries it."""
    result = _run(_write_r(tmp_path, _walls({"P0": True, "P0r": True})))
    assert result["design"]["radius_plant"]["present"] is True
    ctrl = result["controllers"][C_STD]
    assert ctrl["readings"]["plant_moderation_wall_contact_share"]["reading"] == "holds"
    radius = ctrl["readings"]["radius_moderation_wall_contact_share"]
    assert radius["reading"] == "holds"
    assert radius["plant"] == "P1 - P0r"
    assert radius["contrast"] == "guard_main_radius_moderation"
    assert set(radius["groups"]) == set(CONFINED)
    assert radius["groups"]["static_constriction"]["estimate_pp"] == 100.0
    share = ctrl["readings"]["radius_share_wall_contact_share"]
    assert share["reading"] == "radius_carries_it"
    for group in CONFINED:
        check = share["group_checks"][group]
        assert check["status"] == "radius_carries_it"
        assert check["share_point"] == 1.0
        assert share["groups"][group]["estimate_pp"] == 0.0  # D = Gamma_P0r - Gamma_P0
    section = ctrl["radius"]["groups"]["static_constriction"]
    assert section["plants"] == ["P0r", "P1"]
    assert section["contrasts"]["P0r"]["guard_main"]["wall_contact_share"]["estimate_pp"] == -100.0
    assert set(section["plant_contrasts"]) == {
        "guard_main_radius_moderation",
        "radius_main",
        "radius_by_escape_interaction",
        "radius_by_guard_by_escape_interaction",
    }


def test_other_plant_parts_carry_the_moderation(tmp_path: Path) -> None:
    """Walls under P0 only: radius_moderation is negligible and other plant parts matter."""
    ctrl = _run(_write_r(tmp_path, _walls({"P0": True})))["controllers"][C_STD]
    assert ctrl["readings"]["radius_moderation_wall_contact_share"]["reading"] == "negligible"
    share = ctrl["readings"]["radius_share_wall_contact_share"]
    assert share["reading"] == "other_plant_parts_matter"
    assert share["groups"]["portal"]["estimate_pp"] == 100.0
    assert share["group_checks"]["portal"]["share_point"] == 0.0


def test_half_of_the_moderation_is_partial(tmp_path: Path) -> None:
    """P0r reproduces half of the P0 moderation: both M_r and D qualify, so the share is partial."""
    ctrl = _run(_write_r(tmp_path, _half_walls))["controllers"][C_STD]
    assert ctrl["readings"]["radius_moderation_wall_contact_share"]["reading"] == "holds"
    share = ctrl["readings"]["radius_share_wall_contact_share"]
    assert share["reading"] == "partial"
    check = share["group_checks"]["static_constriction"]
    assert check["status"] == "partial"
    assert check["share_point"] == 0.5


def test_no_plant_moderation_leaves_nothing_to_share(tmp_path: Path) -> None:
    """Without a qualifying P0 moderation, the radius share is not applicable."""
    ctrl = _run(_write_r(tmp_path, _walls({"P0r": True})))["controllers"][C_STD]
    assert ctrl["readings"]["plant_moderation_wall_contact_share"]["reading"] == "negligible"
    share = ctrl["readings"]["radius_share_wall_contact_share"]
    assert share["reading"] == "not_applicable"
    assert all(c["status"] == "no_plant_moderation" for c in share["group_checks"].values())
    assert all(c["share_point"] is None for c in share["group_checks"].values())


@pytest.mark.parametrize(
    ("m", "mr", "d", "status"),
    [
        (_g(40, 30, 50), _g(40, 30, 50), _g(0, -3, 3), "radius_carries_it"),
        (_g(40, 30, 50), _g(40, 30, 50), _g(0, -6, 3), "partial"),
        (_g(40, 30, 50), _g(2, -2, 4), _g(38, 30, 46), "other_plant_parts_matter"),
        (_g(40, 30, 50), _g(2, -2, 4), _g(4, 1, 8), "partial"),
        (_g(40, 30, 50), _g(20, 10, 30), _g(20, 10, 30), "partial"),
        (_g(4, 1, 8), _g(40, 30, 50), _g(0, -3, 3), "no_plant_moderation"),
        (_g(-40, -50, -30), _g(0, -3, 3), _g(-40, -50, -30), "no_plant_moderation"),
    ],
)
def test_radius_share_group_rule(m, mr, d, status) -> None:
    """Registered rule per confinement group (amendment 4), on the 5-point scale."""
    assert rq3.radius_share_status(m, mr, d) == status


@pytest.mark.parametrize(
    ("statuses", "reading"),
    [
        (("radius_carries_it", "radius_carries_it"), "radius_carries_it"),
        (("radius_carries_it", "no_plant_moderation"), "radius_carries_it"),
        (("other_plant_parts_matter", "other_plant_parts_matter"), "other_plant_parts_matter"),
        (("radius_carries_it", "other_plant_parts_matter"), "partial"),
        (("radius_carries_it", "partial"), "partial"),
        (("no_plant_moderation", "no_plant_moderation"), "not_applicable"),
    ],
)
def test_radius_share_combines_groups(statuses, reading) -> None:
    """One reading per controller: unanimous groups decide, mixed groups are partial."""
    assert rq3.combine_radius_share(dict(zip(CONFINED, statuses, strict=True))) == reading


def test_p0r_rows_for_excluded_cells_refused(tmp_path: Path) -> None:
    """P0r rows for a cell amendment 4 excludes are refused like amendment 3's P0 rows."""
    with pytest.raises(rq3.RQ3AnalysisRefused) as info:
        _run(_write_r(tmp_path, omit=_omit_r(p0r_excluded=())))
    blockers = info.value.blockers
    assert {b["code"] for b in blockers} == {"excluded_cell_in_P0r"}
    assert {(b["plant"], b["arm"]) for b in blockers} == {("P0r", a) for a in ARMS}


def test_incomplete_p0r_arm_refused(tmp_path: Path) -> None:
    """A P0r arm without a cell that amendment 4 keeps is an incomplete pairing."""
    with pytest.raises(rq3.RQ3AnalysisRefused) as info:
        _run(_write_r(tmp_path, omit=_omit_r(("P0r", "classic_doorway_low"))))
    assert {(b["code"], b["plant"]) for b in info.value.blockers} == {("incomplete_pairing", "P0r")}


def test_partial_p0r_arm_set_refused(tmp_path: Path) -> None:
    """Once one P0r arm is present, every controller needs all four P0r arms."""
    manifest = _write_r(tmp_path)
    payload = json.loads(manifest.read_text())
    payload["arms"] = [a for a in payload["arms"] if (a["plant"], a["arm"]) != ("P0r", "G1E1")]
    manifest.write_text(json.dumps(payload))
    with pytest.raises(rq3.RQ3AnalysisRefused) as info:
        _run(manifest)
    assert info.value.blockers == [
        {"code": "missing_arm", "controller": C_STD, "plant": "P0r", "arm": "G1E1"}
    ]


def test_p0r_reuses_the_p0_p1_draws(tmp_path: Path) -> None:
    """Adding P0r leaves every P0/P1 number unchanged: the same seed-block draws serve all."""
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    base = _run(write_inputs(tmp_path / "a", _seed_noise))["controllers"][C_STD]
    with_r = _run(_write_r(tmp_path / "b", _seed_noise))["controllers"][C_STD]
    assert with_r["groups"] == base["groups"]
    for name, reading in base["readings"].items():
        assert with_r["readings"][name] == reading


def test_p0r_descriptive_outputs_and_summary(tmp_path: Path) -> None:
    """P0r cells, mechanism counts and the summary lines; the width group is P1-only."""
    manifest = _write_r(tmp_path, _walls({"P0": True, "P0r": True}))
    result = _run(manifest)
    ctrl = result["controllers"][C_STD]
    radius = ctrl["radius"]
    assert radius["groups"]["width_scaled_confinement"]["status"] == "structurally_infeasible"
    assert radius["cells"][PROBE]["status"] == "structurally_infeasible"
    assert set(radius["cells"]["classic_doorway_low"]) == set(ARMS)
    mech = radius["mechanism"]["G1E0"]["static_constriction"]
    assert mech["runs"] == len(_groups()["static_constriction"]) * len(SEEDS)
    assert radius["arm_counts"]["static_constriction"]["P0r"]["G0E0"]["wall_contact"] == len(
        _groups()["static_constriction"]
    ) * len(SEEDS)
    rq3.write_outputs(result, tmp_path / "out")
    summary = (tmp_path / "out" / "rq3_summary.md").read_text()
    assert "radius_moderation_wall_contact_share" in summary
    assert "radius_share_wall_contact_share" in summary
    assert "radius_carries_it" in summary
    assert "### Radius-only plant P0r" in summary
    share_row = next(line for line in summary.splitlines() if "`radius_share_" in line)
    assert "static_constriction: D: +0.0" in share_row
    assert share_row.endswith("| D: +0.0 |")
    seed_note = next(n for n in result["amendment_silent"] if n["topic"] == "bootstrap_seed")
    assert "amendment 4" in seed_note["note"]


def test_ceiling_note_reads_p0r_rates_for_the_radius_reading(tmp_path: Path) -> None:
    """A negligible radius_moderation at full success names its groups under P1 and P0r."""
    manifest = _write_r(tmp_path)
    result = _run(manifest)
    ctrl = result["controllers"][C_STD]
    assert ctrl["readings"]["radius_moderation_wall_contact_share"]["reading"] == "negligible"
    rq3.write_outputs(result, tmp_path / "out")
    summary = (tmp_path / "out" / "rq3_summary.md").read_text()
    assert re.search(r"Ceiling: `radius_moderation_wall_contact_share`.*under P1 and P0r", summary)
