"""Tests for the wave 2 paired analysis (plan amendment of 2026-12-12).

Every fixture is a small synthetic campaign in the runner's layout, built on the tracked wave 2
scenario definitions. Seeds are development seeds only.
"""

from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from robot_sf.benchmark import campaign_v0_2_0_analysis as ana
from robot_sf.benchmark import wave_2_analysis as w2
from robot_sf.benchmark.identity.foundation_register import load_register
from robot_sf.training.scenario_loader import load_scenarios
from tests.benchmark.test_campaign_v0_2_0_analysis import (
    ASSET_SHA,
    SHA,
    _set_field,
    refusal_codes,
    row,
    write_campaign,
)

ROOT = Path(__file__).resolve().parents[2]
SEEDS = [1001, 1002, 1003]
PLANNERS = ("goal", "orca")
CONFIG_SHA = hashlib.sha256((ROOT / w2.WAVE_2_CONFIG).read_bytes()).hexdigest()
REGISTER = [
    entry for entry in load_register(ROOT / w2.REGISTER_PATH) if entry["id"] in w2.REGISTER_ENTRIES
]
INPUTS = {"campaign_config_sha256": CONFIG_SHA, "scenario_sources_sha256": "7" * 64}


def _scenarios() -> list[dict[str, Any]]:
    """Return the tracked wave 2 scenarios with portable values, as the preview records them."""
    loaded = load_scenarios(ROOT / "configs/scenarios/footway_wave_2_v0_2_0.yaml")
    return json.loads(json.dumps(loaded, default=str))


SCENARIOS = _scenarios()


def _reset(ped_x: float = 14.0) -> dict[str, Any]:
    return {
        "robot_pose": [4.5, 1.9, 0.0],
        "goal": {"current_xy_m": [30.0, 1.9], "final_xy_m": [30.0, 1.9]},
        "pedestrian_positions_xy_m": [[ped_x, 3.8]],
        "pedestrian_desired_speeds_m_s": [1.42],
        "pedestrian_initial_speeds_m_s": [0.0],
        "groups": {"simulated": [], "authored": {}},
    }


def wave_2_row(scenario: dict[str, Any], seed: int, *, contact: bool = False, fired=None):
    """Return one wave 2 episode with the encounter receipt and effective settings."""
    record = row(scenario["name"], seed, "collision" if contact else "success")
    record["metrics"]["near_misses"] = 1 if contact else 0
    record["effective_physics"] = {
        "schema_version": "effective-physics.v1",
        "integration": {"dt_s": 0.1},
    }
    for entry in REGISTER:
        for field, value in entry["value"].items():
            if isinstance(value, dict) and "$by_scenario" in value:
                cases = value["$by_scenario"]
                value = cases.get(scenario["name"], cases.get("default"))
            _set_field(record, field, value)
    contract = scenario["metadata"].get("encounter")
    if contract is not None:
        enabled = contract["enabled"]
        fired = enabled if fired is None else fired
        record["algorithm_metadata"] = {
            "encounter": {
                "family": contract["family"],
                "enabled": enabled,
                "nominal_headway_s": contract["headway_s"],
                "variation": {"start_offset_m": seed / 1e5, "trigger_jitter_s": 0.01},
                "trigger_fired": fired,
                "trigger_reason": "robot_proximity" if fired else None,
                "response": "brake" if fired else "none",
            }
        }
    return record


def build(tmp_path: Path, *, contact=None, fired=None, edit=None) -> dict[str, Any]:
    """Write a complete wave 2 campaign with its preview and pairing report.

    ``contact(planner, name, seed)`` and ``fired(planner, name, seed)`` set outcomes;
    ``edit(arms, scenarios, report)`` may change any part before writing.
    """
    contact = contact or (lambda planner, name, seed: False)
    fired = fired or (lambda planner, name, seed: None)
    scenarios = deepcopy(SCENARIOS)
    arms = {
        planner: [
            wave_2_row(
                scenario,
                seed,
                contact=contact(planner, scenario["name"], seed),
                fired=fired(planner, scenario["name"], seed),
            )
            for scenario in scenarios
            for seed in SEEDS
        ]
        for planner in PLANNERS
    }
    report_rows = [
        {
            "cell": scenario["name"],
            "seed": seed,
            "planner": planner,
            "state": _reset(),
            "reset_assets_sha256": ASSET_SHA,
        }
        for scenario in scenarios
        for seed in SEEDS
        for planner in PLANNERS
    ]
    report = {
        "step": 0,
        "cells": [s["name"] for s in scenarios],
        "seeds": SEEDS,
        "arms": {"main": {"rows": report_rows, "step_zero_inputs": INPUTS}},
    }
    if edit is not None:
        edit(arms, scenarios, report)
    root = write_campaign(
        tmp_path / "wave_2", arms, scenarios=[s["name"] for s in scenarios], seeds=SEEDS
    )
    manifest = json.loads((root / "campaign_manifest.json").read_text())
    manifest["step_zero_inputs"] = INPUTS
    (root / "campaign_manifest.json").write_text(json.dumps(manifest))
    preview = {
        "truncated": False,
        "config_path": str(w2.WAVE_2_CONFIG),
        "config_sha256": CONFIG_SHA,
        "scenarios": scenarios,
    }
    (root / "preflight" / "preview_scenarios.json").write_text(json.dumps(preview))
    (tmp_path / "pairing.json").write_text(json.dumps(report))
    return {"root": root, "pairing_report": tmp_path / "pairing.json"}


def run(paths: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
    return w2.analyze_wave_2(
        paths["root"], expected_commit=SHA, pairing_report=paths["pairing_report"], **kwargs
    )


def refused(paths: dict[str, Any], **kwargs: Any) -> set[str]:
    with pytest.raises(ana.AnalysisRefused) as exc:
        run(paths, **kwargs)
    text = json.dumps(exc.value.blockers)
    assert not any(str(seed) in text for seed in SEEDS)
    return refusal_codes(exc)


# ---------------------------------------------------------------- design


def test_tracked_matrix_gives_thirty_pairs_and_eight_unpaired_scenarios() -> None:
    """The registered grid: five families x two widths x three headways, plus eight rows."""
    design = w2.wave_2_design(SCENARIOS)
    assert len(design.pairs) == 30
    assert len(design.unpaired) == 8
    assert {pair.control for pair in design.pairs} == {
        s["name"] for s in SCENARIOS if s["name"].endswith("__control")
    }
    assert {name for _, _, name in design.unpaired} == {
        f"wave_2_{family}_{width}" for family in w2.UNPAIRED_FAMILIES for width in ("1p80", "2p50")
    }


@pytest.mark.parametrize(
    ("change", "problem"),
    [
        ("drop_control", "missing_control"),
        ("enable_control", "encounter_flags"),
        ("budget", "different_time_budget"),
        ("avoidance", "different_peds_have_robot_repulsion"),
        ("headway", "encounter_contract"),
    ],
)
def test_design_refuses_a_broken_twin(change: str, problem: str) -> None:
    """A twin must differ from its event only in the name and the encounter switch."""
    scenarios = deepcopy(SCENARIOS)
    by_name = {s["name"]: s for s in scenarios}
    control = by_name["wave_2_side_entry_1p80_h10__control"]
    if change == "drop_control":
        scenarios.remove(control)
    elif change == "enable_control":
        control["metadata"]["encounter"]["enabled"] = True
    elif change == "budget":
        control["simulation_config"]["max_episode_steps"] = 600
    elif change == "avoidance":
        control["peds_have_robot_repulsion"] = False
    else:
        control["metadata"]["encounter"]["headway_s"] = 1.6
    with pytest.raises(ana.AnalysisRefused) as exc:
        w2.wave_2_design(scenarios)
    assert {b.get("problem") for b in exc.value.blockers} >= {problem}


# ---------------------------------------------------------------- pairing and refusals


def test_complete_campaign_pairs_every_run_and_keeps_unfired_events(tmp_path: Path) -> None:
    """Unfired events stay in the denominator; contact on each event gives +1 per pair."""

    def contact(planner: str, name: str, seed: int) -> bool:
        return planner == "goal" and name.startswith("wave_2_side_entry") and "__" not in name

    def fired(planner: str, name: str, seed: int) -> bool | None:
        return False if name.startswith("wave_2_blind_corner") and "__" not in name else None

    result = run(build(tmp_path, contact=contact, fired=fired))
    assert result["inputs"]["pairing"]["verified_pairs"] == len(PLANNERS) * 30 * len(SEEDS)
    side = result["paired"]["goal"]["side_entry"]
    assert side["assigned_pairs"] == 18
    assert side["pedestrian_contact"]["event_only"] == 18
    assert side["pedestrian_contact"]["difference"] == pytest.approx(1.0)
    assert side["pedestrian_contact"]["degenerate"] is True
    assert side["pedestrian_contact"]["flag"] is False  # no variation across seeds
    assert side["success"]["difference"] == pytest.approx(-1.0)
    corner = result["paired"]["goal"]["blind_corner"]
    assert corner["trigger"] == {
        "assigned_events": 18,
        "fired": 0,
        "not_fired": 18,
        "responses_after_trigger": {"brake": 0, "evade": 0, "both": 0, "none": 0},
    }
    assert corner["pedestrian_contact"]["difference"] == 0.0
    assert result["paired"]["orca"]["side_entry"]["pedestrian_contact"]["difference"] == 0.0
    assert result["unpaired"]["goal"]["queue_release"]["assigned_episodes"] == 6
    assert result["bootstrap"]["draws"] == 120_000
    assert "Pedestrian contact" in w2.render_markdown(result)


def test_flag_needs_the_adjusted_interval_and_seed_variation(tmp_path: Path) -> None:
    """Contact on two of three seeds varies by seed; its adjusted interval reaches zero."""

    def contact(planner: str, name: str, seed: int) -> bool:
        return name.startswith("wave_2_turn_back") and "__" not in name and seed != 1003

    entry = run(build(tmp_path, contact=contact))["paired"]["goal"]["turn_back"]
    contact_entry = entry["pedestrian_contact"]
    assert contact_entry["difference"] == pytest.approx(2 / 3)
    assert contact_entry["seed_means_vary"] is True
    assert contact_entry["ci95_adjusted_60"][0] == pytest.approx(0.0)
    assert contact_entry["flag"] is False


def _drop(arms, scenarios, report, *, name="wave_2_side_entry_1p80_h10__control", both=True):
    arms["goal"] = [r for r in arms["goal"] if not (r["scenario_id"] == name and r["seed"] == 1002)]


def _duplicate(arms, scenarios, report):
    arms["goal"].append(deepcopy(arms["goal"][0]))


def _control_fires(arms, scenarios, report):
    for record in arms["orca"]:
        if record["scenario_id"] == "wave_2_lead_stop_2p50_h06__control":
            record["algorithm_metadata"]["encounter"]["trigger_fired"] = True


def _variation(arms, scenarios, report):
    record = next(r for r in arms["goal"] if r["scenario_id"] == "wave_2_turn_back_1p80_h06")
    record["algorithm_metadata"]["encounter"]["variation"]["trigger_jitter_s"] = 0.02


def _avoidance_off(arms, scenarios, report):
    record = next(r for r in arms["goal"] if r["scenario_id"] == "wave_2_side_entry_1p80_h06")
    record["effective_physics"]["release_design_parameters"]["pedestrian_robot_force_law"][
        "enabled"
    ] = False


def _oncoming_yields(arms, scenarios, report):
    record = next(r for r in arms["goal"] if r["scenario_id"] == "wave_2_non_yielding_2p50")
    record["effective_physics"]["release_design_parameters"]["pedestrian_robot_force_law"][
        "enabled"
    ] = True


def _forward_only(arms, scenarios, report):
    record = next(r for r in arms["orca"] if r["scenario_id"] == "wave_2_clutter_1p80")
    record["effective_physics"]["release_design_parameters"]["robot_reverse_speed_cap_m_s"] = 0.0


def _twin_state(arms, scenarios, report):
    entry = next(
        r
        for r in report["arms"]["main"]["rows"]
        if r["cell"] == "wave_2_delayed_second_2p50_h16__control" and r["planner"] == "goal"
    )
    entry["state"] = _reset(ped_x=14.1)


def _reset_error(arms, scenarios, report):
    entry = next(
        r for r in report["arms"]["main"]["rows"] if r["cell"] == "wave_2_blind_corner_2p50_h06"
    )
    del entry["state"]
    entry["error"] = "RuntimeError: reset failed"


def _other_map(arms, scenarios, report):
    """A control whose map differs; the reset report records that map's own digest."""
    from robot_sf.benchmark.step_zero_provenance import reset_assets_sha256

    name = "wave_2_side_entry_2p50_h16__control"
    records = [{"role": "map_file", "parser": "svg", "sha256": "8" * 64}]
    for record in arms["orca"]:
        if record["scenario_id"] == name:
            record["runtime_input_records"] = records
    for entry in report["arms"]["main"]["rows"]:
        if entry["cell"] == name and entry["planner"] == "orca":
            entry["reset_assets_sha256"] = reset_assets_sha256(records)


def _missing_count(arms, scenarios, report):
    del arms["goal"][5]["metrics"]["ped_collision_count"]


def _missing_receipt(arms, scenarios, report):
    record = next(r for r in arms["goal"] if r["scenario_id"] == "wave_2_lead_stop_1p80_h10")
    del record["algorithm_metadata"]


@pytest.mark.parametrize(
    ("edit", "code"),
    [
        (_drop, "missing_episodes"),
        (_duplicate, "duplicate_episodes"),
        (_control_fires, "control_triggered"),
        (_variation, "variation_mismatch"),
        (_avoidance_off, "effective_setting_mismatch"),
        (_oncoming_yields, "effective_setting_mismatch"),
        (_forward_only, "effective_setting_mismatch"),
        (_twin_state, "twin_state_mismatch"),
        (_reset_error, "twin_reset_unavailable"),
        (_other_map, "twin_asset_mismatch"),
        (_missing_count, "missing_pedestrian_contact"),
        (_missing_receipt, "missing_encounter_record"),
    ],
)
def test_unverifiable_pair_refuses_the_reading(tmp_path: Path, edit, code: str) -> None:
    """Each registered refusal condition stops the analysis and names no seed value."""
    assert code in refused(build(tmp_path, edit=edit))


def test_missing_or_foreign_inputs_refuse(tmp_path: Path) -> None:
    """The reset report and the frozen wave 2 file are both required."""
    paths = build(tmp_path)
    assert refused({**paths, "pairing_report": None}) == {"missing_pairing_report"}
    assert refused(paths, config_sha256="0" * 64) == {"wave_2_config_mismatch"}
    report = json.loads(paths["pairing_report"].read_text())
    report["seeds"] = SEEDS[:2]
    paths["pairing_report"].write_text(json.dumps(report))
    assert refused(paths) == {"pairing_report_mismatch"}


def test_main_analysis_refuses_a_wave_2_campaign(tmp_path: Path) -> None:
    """A wave 2 run cannot fall through to the unpaired main tables."""
    paths = build(tmp_path)
    with pytest.raises(ana.AnalysisRefused) as exc:
        ana.analyze(paths["root"], expected_commit=SHA)
    assert refusal_codes(exc) == {"wave_2_needs_paired_analysis"}


def test_cli_writes_tables_or_refusal(tmp_path: Path) -> None:
    """Exit 0 writes analysis.json and tables.md; a refusal writes refusal.json with exit 2."""
    paths = build(tmp_path)
    out = tmp_path / "out"
    argv = [
        "--campaign-root",
        str(paths["root"]),
        "--expected-commit",
        SHA,
        "--pairing-report",
        str(paths["pairing_report"]),
        "--output-dir",
        str(out),
    ]
    assert w2.main(argv) == 0
    payload = json.loads((out / "analysis.json").read_text())
    assert payload["schema_version"] == w2.SCHEMA_VERSION
    assert (out / "tables.md").is_file()
    refusal_out = tmp_path / "refused"
    assert (
        w2.main(
            [
                *argv[:4],
                "--pairing-report",
                str(tmp_path / "none.json"),
                "--output-dir",
                str(refusal_out),
            ]
        )
        == 2
    )
    assert json.loads((refusal_out / "refusal.json").read_text())["status"] == "refused"


def test_bootstrap_weights_resample_seeds_jointly() -> None:
    """Each draw picks as many seed positions as there are seeds, with replacement."""
    weights = w2._draw_weights(3, seed=1001)
    assert weights.shape == (120_000, 3)
    assert np.all(weights.sum(axis=1) == 3)


def test_pair_check_refuses_a_missing_twin_on_its_own(tmp_path: Path) -> None:
    """Without the earlier integrity check, a missing control still refuses, not a KeyError."""

    def drop_row_and_reset(arms, scenarios, report):
        _drop(arms, scenarios, report)
        name = "wave_2_side_entry_1p80_h10__control"
        report["arms"]["main"]["rows"] = [
            r
            for r in report["arms"]["main"]["rows"]
            if not (r["cell"] == name and r["seed"] == 1002 and r["planner"] == "goal")
        ]

    paths = build(tmp_path, edit=drop_row_and_reset)
    campaign = ana.load_campaign(paths["root"])
    design = w2.wave_2_design(SCENARIOS)
    with pytest.raises(ana.AnalysisRefused) as exc:
        w2.check_pairs(
            campaign,
            design,
            pairing_report=paths["pairing_report"],
            register=ROOT / w2.REGISTER_PATH,
        )
    assert "missing_episodes" in refusal_codes(exc)
