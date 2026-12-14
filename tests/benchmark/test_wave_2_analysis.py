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
import yaml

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
    inventory = json.loads((root / "episode_inventory.json").read_text())
    inventory["campaign_config_sha256"] = CONFIG_SHA
    (root / "episode_inventory.json").write_text(json.dumps(inventory))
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
    """Analyse a small fixture; it is a diagnostic subset unless ``mode`` says otherwise."""
    kwargs.setdefault("mode", "diagnostic")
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
    assert contact_entry["ci95_adjusted"][0] == pytest.approx(0.0)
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


@pytest.mark.parametrize("suffix", ["", "_w28"], ids=["registered", "w28"])
def test_main_analysis_refuses_a_wave_2_campaign(tmp_path: Path, suffix: str) -> None:
    """A wave 2 run cannot fall through to the unpaired main tables."""
    paths = build(tmp_path)
    config = w2.WAVE_2_CONFIG.with_stem(f"{w2.WAVE_2_CONFIG.stem}{suffix}")
    assert (ROOT / config).is_file()
    preview_path = paths["root"] / "preflight" / "preview_scenarios.json"
    preview = json.loads(preview_path.read_text())
    preview["config_path"] = str(config)
    preview_path.write_text(json.dumps(preview))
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
        "--mode",
        "diagnostic",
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


# ---------------------------------------------------------------- input binding (review of #10813)


def _cli_argv(paths: dict[str, Any], out: Path, *extra: str) -> list[str]:
    return [
        "--campaign-root",
        str(paths["root"]),
        "--expected-commit",
        SHA,
        "--pairing-report",
        str(paths["pairing_report"]),
        "--output-dir",
        str(out),
        *extra,
    ]


def _rebind(paths: dict[str, Any], source: str, digest: str) -> None:
    """Record another campaign-file digest in one producer file, as a misbound package would."""
    root = paths["root"]
    if source == "campaign_manifest":
        manifest = json.loads((root / "campaign_manifest.json").read_text())
        manifest["step_zero_inputs"] = {**INPUTS, "campaign_config_sha256": digest}
        (root / "campaign_manifest.json").write_text(json.dumps(manifest))
    elif source == "episode_inventory":
        inventory = json.loads((root / "episode_inventory.json").read_text())
        inventory["campaign_config_sha256"] = digest
        (root / "episode_inventory.json").write_text(json.dumps(inventory))
    else:
        report = json.loads(paths["pairing_report"].read_text())
        report["arms"]["main"]["step_zero_inputs"] = {**INPUTS, "campaign_config_sha256": digest}
        paths["pairing_report"].write_text(json.dumps(report))


@pytest.mark.parametrize("mode", ["release", "diagnostic"])
@pytest.mark.parametrize("source", ["campaign_manifest", "episode_inventory", "reset_report"])
def test_every_producer_file_must_record_the_preview_config_digest(
    tmp_path: Path, mode: str, source: str
) -> None:
    """The preview, manifest, inventory and reset report must name the same wave 2 file."""
    paths = build(tmp_path)
    _rebind(paths, source, "0" * 64)
    with pytest.raises(ana.AnalysisRefused) as exc:
        run(paths, mode=mode, approved_seed_sha256="0" * 64)
    assert refusal_codes(exc) == {"wave_2_config_mismatch"}
    assert {b.get("source") for b in exc.value.blockers} == {source}


@pytest.mark.parametrize("source", ["campaign_manifest", "episode_inventory", "reset_report"])
def test_a_producer_file_without_a_config_digest_refuses(tmp_path: Path, source: str) -> None:
    """A missing campaign-file digest cannot stand in for the approved one."""
    paths = build(tmp_path)
    _rebind(paths, source, None)
    assert refused(paths) == {"wave_2_config_mismatch"}


def test_cli_refuses_a_package_bound_to_another_config(tmp_path: Path) -> None:
    """Review probe 2: manifest, inventory and reset report agree with each other, not the preview."""
    paths = build(tmp_path)
    for source in ("campaign_manifest", "episode_inventory", "reset_report"):
        _rebind(paths, source, "e" * 64)
    for mode in ("release", "diagnostic"):
        out = tmp_path / f"out_{mode}"
        assert w2.main(_cli_argv(paths, out, "--mode", mode)) == 2
        assert not (out / "analysis.json").exists()
        assert not (out / "tables.md").exists()
        refusal = json.loads((out / "refusal.json").read_text())
        assert {b["code"] for b in refusal["blockers"]} == {"wave_2_config_mismatch"}


def test_cli_release_mode_refuses_a_development_subset(tmp_path: Path) -> None:
    """Review probe 1: two planners and three seeds are no release package, by default."""
    paths = build(tmp_path)
    out = tmp_path / "out"
    approved = ana._sha256_payload(SEEDS)
    assert w2.main(_cli_argv(paths, out, "--approved-seed-sha256", approved)) == 2
    assert not (out / "analysis.json").exists()
    assert not (out / "tables.md").exists()
    text = (out / "refusal.json").read_text()
    codes = {b["code"] for b in json.loads(text)["blockers"]}
    assert {
        "unregistered_planners",
        "seed_policy_mismatch",
        "seed_count_mismatch",
        "episode_registration_mismatch",
    } <= codes
    assert not any(str(seed) in text for seed in SEEDS)


def test_release_mode_needs_an_approved_seed_digest(tmp_path: Path) -> None:
    """The approved ordered seed digest comes from the caller, never from the package."""
    assert "missing_approved_seed_digest" in refused(build(tmp_path), mode="release")


def test_release_mode_binds_the_tracked_config_file(tmp_path: Path) -> None:
    """A caller digest other than the tracked wave 2 file is a diagnostic input only."""
    paths = build(tmp_path)
    codes = refused(paths, mode="release", config_sha256="0" * 64, approved_seed_sha256="0" * 64)
    assert codes == {"wave_2_config_mismatch"}


def test_diagnostic_output_is_labelled(tmp_path: Path) -> None:
    """A diagnostic subset says so in analysis.json and in the tables."""
    paths = build(tmp_path)
    out = tmp_path / "out"
    assert w2.main(_cli_argv(paths, out, "--mode", "diagnostic")) == 0
    payload = json.loads((out / "analysis.json").read_text())
    assert payload["analysis_mode"] == "diagnostic"
    assert "not release evidence" in payload["claim_boundary"]
    assert payload["inputs"]["config_binding"] == {
        "preview": CONFIG_SHA,
        "campaign_manifest": CONFIG_SHA,
        "episode_inventory": CONFIG_SHA,
        "reset_report": CONFIG_SHA,
    }
    tables = (out / "tables.md").read_text()
    assert tables.splitlines()[0] == "# Wave 2 footway analysis (DIAGNOSTIC, not release evidence)"


@pytest.fixture
def worker_variant_package(tmp_path: Path) -> tuple[dict[str, Any], str, str]:
    """Bind the synthetic producer records to the tracked 28-worker config bytes."""
    paths = build(tmp_path)
    config = w2.WAVE_2_CONFIG.with_stem(f"{w2.WAVE_2_CONFIG.stem}_w28")
    digest = hashlib.sha256((ROOT / config).read_bytes()).hexdigest()
    preview_path = paths["root"] / "preflight" / "preview_scenarios.json"
    preview = json.loads(preview_path.read_text())
    preview.update(config_path=str(config), config_sha256=digest)
    preview_path.write_text(json.dumps(preview))
    for source in ("campaign_manifest", "episode_inventory", "reset_report"):
        _rebind(paths, source, digest)
    return paths, str(config), digest


def test_28_worker_package_has_a_paired_diagnostic_reading(
    worker_variant_package: tuple[dict[str, Any], str, str],
) -> None:
    """The paired reading records the variant's config identity and diagnostic status."""
    paths, config, digest = worker_variant_package
    result = run(paths, mode="diagnostic")
    assert result["analysis_mode"] == "diagnostic"
    assert result["inputs"]["config_path"] == config
    assert result["inputs"]["config_sha256"] == digest
    assert result["inputs"]["config_binding"] == dict.fromkeys(
        ("preview", "campaign_manifest", "episode_inventory", "reset_report"), digest
    )
    assert result["inputs"]["pairing"]["verified_pairs"] == 180

    _rebind(paths, "reset_report", CONFIG_SHA)
    with pytest.raises(ana.AnalysisRefused) as exc:
        run(paths, mode="diagnostic")
    assert refusal_codes(exc) == {"wave_2_config_mismatch"}
    assert {blocker["source"] for blocker in exc.value.blockers} == {"reset_report"}


def _release_binding(paths: dict[str, Any]) -> tuple[w2.Design, dict]:
    campaign = ana.load_campaign(paths["root"])
    return w2.load_design(
        campaign, config_sha256=None, pairing_report=paths["pairing_report"], mode="release"
    )


def test_28_worker_package_binds_in_release_mode(
    worker_variant_package: tuple[dict[str, Any], str, str],
) -> None:
    """A package that names the 28-worker file in all four sources binds to it in release mode."""
    paths, config, digest = worker_variant_package
    assert config == str(w2.WAVE_2_W28_CONFIG)
    design, binding = _release_binding(paths)
    assert binding == {
        "config_path": config,
        "config_sha256": digest,
        "config_binding": dict.fromkeys(
            ("preview", "campaign_manifest", "episode_inventory", "reset_report"), digest
        ),
    }
    assert len(design.pairs) == 30
    # The full release reading refuses this development subset for its registration only.
    codes = refused(paths, mode="release", approved_seed_sha256=ana._sha256_payload(SEEDS))
    assert "wave_2_config_mismatch" not in codes
    assert "unregistered_planners" in codes


@pytest.mark.parametrize("source", ["campaign_manifest", "episode_inventory", "reset_report"])
def test_release_mode_refuses_a_mixed_40_and_28_worker_binding(
    worker_variant_package: tuple[dict[str, Any], str, str], source: str
) -> None:
    """One producer file bound to the 40-worker file breaks a 28-worker release binding."""
    paths, _, _ = worker_variant_package
    _rebind(paths, source, CONFIG_SHA)
    with pytest.raises(ana.AnalysisRefused) as exc:
        _release_binding(paths)
    assert refusal_codes(exc) == {"wave_2_config_mismatch"}
    assert {blocker["source"] for blocker in exc.value.blockers} == {source}


def test_release_mode_refuses_a_preview_that_names_one_file_with_the_others_digest(
    worker_variant_package: tuple[dict[str, Any], str, str],
) -> None:
    """The preview path picks the file; every digest, the preview's own included, must match it."""
    paths, _, digest = worker_variant_package
    assert digest != CONFIG_SHA
    preview_path = paths["root"] / "preflight" / "preview_scenarios.json"
    preview = json.loads(preview_path.read_text())
    preview["config_path"] = str(w2.WAVE_2_CONFIG)
    preview_path.write_text(json.dumps(preview))
    with pytest.raises(ana.AnalysisRefused) as exc:
        _release_binding(paths)
    assert refusal_codes(exc) == {"wave_2_config_mismatch"}
    assert {blocker["source"] for blocker in exc.value.blockers} == {
        "preview",
        "campaign_manifest",
        "episode_inventory",
        "reset_report",
    }
    preview.update(config_path=str(w2.WAVE_2_W28_CONFIG), config_sha256=CONFIG_SHA)
    preview_path.write_text(json.dumps(preview))
    with pytest.raises(ana.AnalysisRefused) as exc:
        _release_binding(paths)
    assert {blocker["source"] for blocker in exc.value.blockers} == {"preview"}


def test_release_mode_refuses_a_caller_digest_other_than_the_previewed_file(
    worker_variant_package: tuple[dict[str, Any], str, str],
) -> None:
    """A 28-worker package does not open release mode to the 40-worker or any other digest."""
    paths, _, _ = worker_variant_package
    campaign = ana.load_campaign(paths["root"])
    for other in (CONFIG_SHA, "0" * 64):
        with pytest.raises(ana.AnalysisRefused) as exc:
            w2.load_design(
                campaign,
                config_sha256=other,
                pairing_report=paths["pairing_report"],
                mode="release",
            )
        assert {blocker["source"] for blocker in exc.value.blockers} == {"caller"}


def test_28_worker_file_differs_from_the_registered_file_only_in_workers() -> None:
    """The 28-worker file changes execution capacity only, so release mode may bind it."""
    registered = yaml.safe_load((ROOT / w2.WAVE_2_CONFIG).read_text(encoding="utf-8"))
    variant = yaml.safe_load((ROOT / w2.WAVE_2_W28_CONFIG).read_text(encoding="utf-8"))
    assert (registered["workers"], variant["workers"]) == (40, 28)
    assert {k: v for k, v in registered.items() if k != "workers"} == {
        k: v for k, v in variant.items() if k != "workers"
    }
    registered_lines = (ROOT / w2.WAVE_2_CONFIG).read_text(encoding="utf-8").splitlines()
    variant_lines = (ROOT / w2.WAVE_2_W28_CONFIG).read_text(encoding="utf-8").splitlines()
    assert len(registered_lines) == len(variant_lines)
    changed = [(a, b) for a, b in zip(registered_lines, variant_lines, strict=True) if a != b]
    assert changed == [("workers: 40", "workers: 28")]


# ---------------------------------------------------------------- release registration

RELEASE_SEEDS = list(range(1001, 1031))  # development seeds standing in for the sealed set
DESIGN = w2.wave_2_design(SCENARIOS)
DESIGN_SCENARIOS = [s["name"] for s in SCENARIOS]


def _release_campaign(**changes: Any) -> ana.Campaign:
    """Return a registration-only campaign with the registered keys and no episode rows."""
    registered = w2.registered_release_inputs()
    seeds = changes.pop("seeds", RELEASE_SEEDS)
    planners = changes.pop("planners", list(registered["planner_keys"]))
    policy = {
        "mode": registered["seed_policy"]["mode"],
        "seed_set": registered["seed_policy"]["seed_set"],
        "resolved_seeds_sha256": ana._sha256_payload(seeds),
    }
    policy.update(changes.pop("seed_policy", {}))
    keys = [
        (planner, "differential_drive", scenario, seed)
        for planner in planners
        for scenario in DESIGN_SCENARIOS
        for seed in seeds
    ]
    campaign = ana.Campaign(
        root=Path("unused"),
        manifest={"seed_policy": policy, "kinematics_matrix": ["differential_drive"]},
        planners=planners,
        kinematics="differential_drive",
        scenarios=list(DESIGN_SCENARIOS),
        seeds=list(seeds),
        inventory_keys=changes.pop("inventory_keys", keys),
    )
    assert not changes
    return campaign


def test_registered_release_inputs_come_from_the_tracked_wave_2_file() -> None:
    """Ten planner keys, the sealed named seed set of 30 and 20,400 episode keys."""
    registered = w2.registered_release_inputs()
    assert len(registered["planner_keys"]) == 10
    assert registered["seed_policy"] == {
        "mode": "seed-set",
        "seed_set": "release_eval_0_2_0",
        "expected_seed_set_size": 30,
    }
    assert registered["expected_episodes"] == 20_400


def test_release_registration_accepts_the_registered_design() -> None:
    """Ten planners x 68 scenarios x 30 seeds in the approved order pass."""
    approved = ana._sha256_payload(RELEASE_SEEDS)
    summary = w2.check_release_registration(
        _release_campaign(), DESIGN, approved_seed_sha256=approved
    )
    assert summary == {
        "planners": 10,
        "scenarios": 68,
        "seed_set": "release_eval_0_2_0",
        "seeds": 30,
        "approved_seed_sha256": approved,
        "episode_keys": 20_400,
    }


def _refused_registration(campaign: ana.Campaign, approved: str) -> set[str]:
    with pytest.raises(ana.AnalysisRefused) as exc:
        w2.check_release_registration(campaign, DESIGN, approved_seed_sha256=approved)
    text = json.dumps(exc.value.blockers)
    assert not any(str(seed) in text for seed in RELEASE_SEEDS)
    return refusal_codes(exc)


def test_release_registration_refuses_another_seed_order() -> None:
    """The same 30 seeds in another order do not match the approved ordered digest."""
    approved = ana._sha256_payload(RELEASE_SEEDS)
    reordered = _release_campaign(seeds=RELEASE_SEEDS[::-1])
    assert _refused_registration(reordered, approved) == {"seed_digest_mismatch"}


def test_release_registration_refuses_another_seed_set_name() -> None:
    approved = ana._sha256_payload(RELEASE_SEEDS)
    campaign = _release_campaign(seed_policy={"seed_set": "development"})
    assert _refused_registration(campaign, approved) == {"seed_policy_mismatch"}


def test_release_registration_refuses_a_missing_or_extra_planner() -> None:
    approved = ana._sha256_payload(RELEASE_SEEDS)
    registered = list(w2.registered_release_inputs()["planner_keys"])
    fewer = _release_campaign(planners=registered[:-1])
    assert "unregistered_planners" in _refused_registration(fewer, approved)
    extra = _release_campaign(planners=[*registered, "ppo_v0_2_0"])
    assert "unregistered_planners" in _refused_registration(extra, approved)


def test_release_registration_refuses_an_incomplete_inventory() -> None:
    """The inventory must hold every registered key once, not merely the right count."""
    approved = ana._sha256_payload(RELEASE_SEEDS)
    campaign = _release_campaign()
    keys = list(campaign.inventory_keys or [])
    campaign.inventory_keys = [*keys[:-1], keys[0]]
    assert _refused_registration(campaign, approved) == {"episode_registration_mismatch"}
    campaign.inventory_keys = None
    assert _refused_registration(campaign, approved) == {"episode_registration_mismatch"}
