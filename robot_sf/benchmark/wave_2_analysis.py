"""Paired analysis of the 0.2.0 wave 2 footway campaign (plan amendment of 2026-12-12).

The wave 2 campaign runs 30 event scenarios, each with a ``__control`` twin in the same run,
and eight scenarios without a twin. This module reuses the campaign reader and integrity
checks of :mod:`robot_sf.benchmark.campaign_v0_2_0_analysis`, pairs every event episode with
its control on planner key, kinematics and seed, and refuses the reading when a pair cannot be
verified. Every assigned pair stays in the comparison, including events that never fired.

Inputs: the campaign directory, its frozen commit and the step-zero report that
``scripts/validation/check_step_zero_seed_pairing.py`` writes for the wave 2 campaign file
alone (its ``main`` arm holds both twins). Outputs: ``analysis.json`` and ``tables.md``, or
``refusal.json`` with exit code 2. Refusals name counts, codes, planners and scenarios, never
seed values.

Every input must name the same wave 2 campaign file: the preview, the producer manifest, the
episode inventory and the reset report each record its SHA-256. ``release`` mode (the default)
also requires the registered planner keys, the registered seed policy, the approved ordered
seed digest from the caller and all 20,400 registered episode keys. ``diagnostic`` mode reads a
subset and labels every output as not release evidence.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import warnings
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from loguru import logger

from robot_sf.benchmark.algorithm_readiness import predictive_planner_key
from robot_sf.benchmark.campaign_v0_2_0_analysis import (
    WAVE_2_W28_CONFIG_NAME,
    AnalysisRefused,
    Campaign,
    _blocker,
    _bootstrap_seed,
    _clean,
    _finite,
    _index_pairing_arm,
    _read_json,
    _sha256_payload,
    _state_key,
    check_integrity,
    load_campaign,
)
from robot_sf.benchmark.identity.foundation_register import compare_episode, load_register
from robot_sf.benchmark.step_zero_provenance import reset_assets_sha256

SCHEMA_VERSION = "wave-2-analysis.v2"
_REPO_ROOT = Path(__file__).resolve().parents[2]
PLAN_PATH = Path("configs/benchmarks/campaign_v0_2_0_analysis.md")
WAVE_2_CONFIG = Path(
    "configs/benchmarks/paper_experiment_matrix_v2_h600_s30_benchmark_data_v0_2_0_wave_2.yaml"
)
WAVE_2_W28_CONFIG = WAVE_2_CONFIG.with_name(WAVE_2_W28_CONFIG_NAME)
REGISTER_PATH = Path("configs/benchmarks/releases/foundation_register_v0_2_0.yaml")
# Plan amendment 2026-12-12: the decided drive (F-12) and pedestrian response (F-14).
REGISTER_ENTRIES = ("F-12", "F-14")

CONTROL_SUFFIX = "__control"
PAIRED_FAMILIES = ("side_entry", "blind_corner", "delayed_second", "lead_stop", "turn_back")
UNPAIRED_FAMILIES = ("non_yielding", "queue_release", "clutter", "approach")
WIDTHS_M = (1.8, 2.5)
HEADWAYS_S = (0.6, 1.0, 1.6)
TIMEOUT_TERMINATIONS = frozenset({"max_steps", "truncated"})
# The primary outcome first; the others are secondary and descriptive.
BINARY_OUTCOMES = ("pedestrian_contact", "success", "static_contact", "timeout", "near_miss")
RESPONSES = ("brake", "evade", "both", "none")

BOOTSTRAP_DRAWS = 120_000
POINTWISE_DRAWS = 10_000
BOOTSTRAP_BATCH = 20_000
CONFIDENCE = 0.95
FLAG_THRESHOLD = 0.01
PRIMARY_CONTRASTS = 50  # 10 planners x 5 paired families, fixed by the plan (amended 2026-12-14)

# Review of #10813: a release reading binds every input to the registered design; a subset
# needs the explicit diagnostic mode and carries its label into every output.
RELEASE_MODE = "release"
DIAGNOSTIC_MODE = "diagnostic"
MODES = (RELEASE_MODE, DIAGNOSTIC_MODE)
CLAIM_BOUNDARY = {
    RELEASE_MODE: "release reading: registered planner keys, seed policy, approved ordered seed "
    "digest and every registered episode key checked",
    DIAGNOSTIC_MODE: "diagnostic subset, not release evidence: planner keys, seed policy, seed "
    "order and the registered episode keys were not checked against the wave 2 registration",
}
TABLE_TITLE = {
    RELEASE_MODE: "# Wave 2 footway analysis",
    DIAGNOSTIC_MODE: "# Wave 2 footway analysis (DIAGNOSTIC, not release evidence)",
}


@dataclass(frozen=True)
class Pair:
    """One event scenario and its control twin."""

    family: str
    width_m: float
    headway_s: float
    event: str
    control: str


@dataclass(frozen=True)
class Design:
    """The registered wave 2 grid: 30 pairs and eight scenarios without a twin."""

    pairs: tuple[Pair, ...]
    unpaired: tuple[tuple[str, float, str], ...]  # (family, width, scenario)


# ---------------------------------------------------------------- design


def _encounter(scenario: dict[str, Any]) -> dict[str, Any] | None:
    contract = (scenario.get("metadata") or {}).get("encounter")
    return contract if isinstance(contract, dict) else None


def _budget(scenario: dict[str, Any]) -> Any:
    return (scenario.get("simulation_config") or {}).get("max_episode_steps")


def _twin_problems(event: dict[str, Any], control: dict[str, Any]) -> list[str]:
    """Name the authored differences a twin may not have besides the encounter switch.

    Returns:
        Problem codes (empty for a valid twin).
    """
    first, second = _encounter(event), _encounter(control)
    problems = []
    if first is None or second is None or first.get("enabled") is not True:
        return ["encounter_flags"]
    if second.get("enabled") is not False:
        problems.append("encounter_flags")
    if {k: v for k, v in first.items() if k != "enabled"} != {
        k: v for k, v in second.items() if k != "enabled"
    }:
        problems.append("encounter_contract")
    for field_name in (
        "map_file",
        "robot_config",
        "simulation_config",
        "peds_have_robot_repulsion",
    ):
        if _state_key(event.get(field_name)) != _state_key(control.get(field_name)):
            problems.append(f"different_{field_name}")
    width = (event.get("metadata") or {}).get("footway_width_m")
    if width != (control.get("metadata") or {}).get("footway_width_m"):
        problems.append("different_width")
    if _budget(event) is None or _budget(event) != _budget(control):
        problems.append("different_time_budget")
    return problems


def _index_scenarios(
    scenarios: list[dict[str, Any]], blockers: list[dict[str, Any]]
) -> dict[str, dict[str, Any]]:
    by_name: dict[str, dict[str, Any]] = {}
    for scenario in scenarios:
        name = str(scenario.get("name"))
        if name in by_name:
            blockers.append(_blocker("invalid_wave_2_design", scenario=name, problem="duplicate"))
        by_name[name] = scenario
    for name in by_name:
        if name.endswith(CONTROL_SUFFIX) and name.removesuffix(CONTROL_SUFFIX) not in by_name:
            blockers.append(
                _blocker("invalid_wave_2_design", scenario=name, problem="control_without_event")
            )
    return by_name


def _cell(scenario: dict[str, Any]) -> tuple[str | None, Any, Any]:
    """Return the family, width and nominal headway (None without an encounter)."""
    metadata = scenario.get("metadata") or {}
    contract = _encounter(scenario)
    if contract is None:
        return metadata.get("family"), metadata.get("footway_width_m"), None
    return contract.get("family"), metadata.get("footway_width_m"), contract.get("headway_s")


def wave_2_design(scenarios: list[dict[str, Any]]) -> Design:
    """Derive the pairs from the resolved scenarios and require the complete registered grid.

    Returns:
        The 30 pairs and eight unpaired scenarios in plan order.

    Raises:
        AnalysisRefused: ``invalid_wave_2_design`` naming each authoring problem.
    """
    blockers: list[dict[str, Any]] = []
    by_name = _index_scenarios(scenarios, blockers)
    pairs: dict[tuple[Any, ...], Pair] = {}
    unpaired: dict[tuple[Any, ...], str] = {}
    for name, scenario in by_name.items():
        if name.endswith(CONTROL_SUFFIX):
            continue
        family, width, headway = _cell(scenario)
        paired = _encounter(scenario) is not None
        known = (
            (family in PAIRED_FAMILIES and headway in HEADWAYS_S)
            if paired
            else family in UNPAIRED_FAMILIES
        )
        key = (family, width, headway) if paired else (family, width)
        if not known or width not in WIDTHS_M or key in pairs or key in unpaired:
            blockers.append(
                _blocker("invalid_wave_2_design", scenario=name, problem="unregistered_cell")
            )
        elif not paired:
            unpaired[key] = name
        elif (control := by_name.get(name + CONTROL_SUFFIX)) is None:
            blockers.append(
                _blocker("invalid_wave_2_design", scenario=name, problem="missing_control")
            )
        else:
            blockers.extend(
                _blocker("invalid_wave_2_design", scenario=name, problem=problem)
                for problem in _twin_problems(scenario, control)
            )
            pairs[key] = Pair(family, width, headway, name, name + CONTROL_SUFFIX)
    expected_pairs = len(PAIRED_FAMILIES) * len(WIDTHS_M) * len(HEADWAYS_S)
    expected_unpaired = len(UNPAIRED_FAMILIES) * len(WIDTHS_M)
    if len(pairs) != expected_pairs or len(unpaired) != expected_unpaired:
        blockers.append(
            _blocker(
                "invalid_wave_2_design",
                problem="incomplete_grid",
                pairs=len(pairs),
                unpaired=len(unpaired),
            )
        )
    if blockers:
        raise AnalysisRefused(blockers)
    return Design(
        pairs=tuple(pairs[f, w, h] for f in PAIRED_FAMILIES for w in WIDTHS_M for h in HEADWAYS_S),
        unpaired=tuple((f, w, unpaired[f, w]) for f in UNPAIRED_FAMILIES for w in WIDTHS_M),
    )


def _reset_report_config_sha256(pairing_report: Path | None) -> str | None:
    """Return the campaign-file digest the reset report's ``main`` arm records.

    Raises:
        AnalysisRefused: ``missing_pairing_report`` or ``unreadable_input``.
    """
    if pairing_report is None:
        raise AnalysisRefused([_blocker("missing_pairing_report")])
    blockers: list[dict[str, Any]] = []
    payload = _read_json(Path(pairing_report), blockers)
    if blockers:
        raise AnalysisRefused(blockers)
    arms = payload.get("arms") if isinstance(payload, dict) else None
    main_arm = arms.get("main") if isinstance(arms, dict) else None
    inputs = main_arm.get("step_zero_inputs") if isinstance(main_arm, dict) else None
    return inputs.get("campaign_config_sha256") if isinstance(inputs, dict) else None


def bind_config_digest(
    campaign: Campaign,
    preview: dict[str, Any],
    *,
    pairing_report: Path | None,
    expected_sha: str | None,
    config_path: Path = WAVE_2_CONFIG,
) -> dict[str, str]:
    """Require the preview, manifest, inventory and reset report to name one wave 2 file.

    Returns:
        The digest each source records (all equal to ``expected_sha``).

    Raises:
        AnalysisRefused: ``wave_2_config_mismatch`` naming each disagreeing source, or
            ``missing_pairing_report``.
    """
    recorded = {
        "preview": preview.get("config_sha256"),
        "campaign_manifest": (campaign.manifest.get("step_zero_inputs") or {}).get(
            "campaign_config_sha256"
        ),
        "episode_inventory": (
            campaign.inventory_config_sha256 if campaign.inventory_keys is not None else None
        ),
        "reset_report": _reset_report_config_sha256(pairing_report),
    }
    blockers = [
        _blocker(
            "wave_2_config_mismatch",
            source=source,
            detail="no campaign_config_sha256 recorded"
            if digest is None
            else "campaign_config_sha256 differs from the approved wave 2 file",
        )
        for source, digest in recorded.items()
        if expected_sha is None or digest != expected_sha
    ]
    if preview.get("config_path") != str(config_path):
        blockers.append(
            _blocker("wave_2_config_mismatch", source="preview", detail="other config_path")
        )
    if blockers:
        raise AnalysisRefused(blockers)
    return recorded


def load_design(
    campaign: Campaign,
    *,
    config_sha256: str | None,
    pairing_report: Path | None = None,
    mode: str = RELEASE_MODE,
) -> tuple[Design, dict]:
    """Read the resolved scenarios the runner previewed and bind every input to the wave 2 file.

    Both modes bind the registered 40-worker file, or the tracked 28-worker file when the preview
    names it. The two files differ only in ``workers``, so the 28-worker file changes execution
    capacity, not the design. Release mode refuses any caller digest (``config_sha256``) other
    than the bound file's; diagnostic mode lets a caller digest override it.

    Returns:
        The design and the input binding for the output.

    Raises:
        AnalysisRefused: ``wave_2_config_mismatch`` or ``invalid_wave_2_design``.
    """
    blockers: list[dict[str, Any]] = []
    preview = _read_json(campaign.root / "preflight" / "preview_scenarios.json", blockers) or {}
    if blockers:
        raise AnalysisRefused(blockers)
    config_path = WAVE_2_CONFIG
    if preview.get("config_path") == str(WAVE_2_W28_CONFIG):
        config_path = WAVE_2_W28_CONFIG
    tracked_sha = _sha256(_REPO_ROOT / config_path)
    if mode == RELEASE_MODE and config_sha256 is not None and config_sha256 != tracked_sha:
        raise AnalysisRefused(
            [
                _blocker(
                    "wave_2_config_mismatch",
                    source="caller",
                    detail="release mode binds the tracked wave 2 file; another digest needs "
                    "--mode diagnostic",
                )
            ]
        )
    expected_sha = config_sha256 or tracked_sha
    recorded = bind_config_digest(
        campaign,
        preview,
        pairing_report=pairing_report,
        expected_sha=expected_sha,
        config_path=config_path,
    )
    return wave_2_design(list(preview.get("scenarios") or [])), {
        "config_path": str(config_path),
        "config_sha256": expected_sha,
        "config_binding": recorded,
    }


def registered_release_inputs() -> dict[str, Any]:
    """Return the planner keys, seed policy and episode count the tracked wave 2 file registers.

    Returns:
        ``planner_keys``, ``kinematics``, ``seed_policy`` (mode, seed set name and size) and
        ``expected_episodes``.
    """
    payload = yaml.safe_load((_REPO_ROOT / WAVE_2_CONFIG).read_text(encoding="utf-8")) or {}
    policy = payload.get("seed_policy") or {}
    return {
        "planner_keys": tuple(
            str(planner["key"])
            for planner in payload.get("planners") or []
            if planner.get("enabled", True) is not False
        ),
        "kinematics": tuple(str(k) for k in payload.get("kinematics_matrix") or ()),
        "seed_policy": {
            "mode": policy.get("mode"),
            "seed_set": policy.get("seed_set"),
            "expected_seed_set_size": policy.get("expected_seed_set_size"),
        },
        "expected_episodes": (payload.get("episode_inventory") or {}).get("expected_count"),
    }


def _design_scenarios(design: Design) -> list[str]:
    return [
        *(name for pair in design.pairs for name in (pair.event, pair.control)),
        *(name for _, _, name in design.unpaired),
    ]


def _release_seed_blockers(
    campaign: Campaign, registered: dict[str, Any], approved_seed_sha256: str | None
) -> list[dict[str, Any]]:
    """Check the recorded seed policy, the seed count and the approved ordered seed digest.

    Returns:
        Blockers naming fields, counts and sources, never seed values.
    """
    blockers: list[dict[str, Any]] = []
    policy = campaign.manifest.get("seed_policy") or {}
    wrong = [f for f in ("mode", "seed_set") if policy.get(f) != registered[f]]
    if "resolved_seeds" in policy:  # a strict named set records only the ordered digest
        wrong.append("resolved_seeds")
    if wrong:
        blockers.append(_blocker("seed_policy_mismatch", fields=wrong))
    size = registered["expected_seed_set_size"]
    if len(campaign.seeds) != size or len(set(campaign.seeds)) != len(campaign.seeds):
        blockers.append(_blocker("seed_count_mismatch", registered=size, found=len(campaign.seeds)))
    if not approved_seed_sha256:
        blockers.append(_blocker("missing_approved_seed_digest"))
        return blockers
    recorded = {
        "campaign_manifest": policy.get("resolved_seeds_sha256"),
        "resolved_seeds": _sha256_payload(list(campaign.seeds)),
    }
    blockers.extend(
        _blocker("seed_digest_mismatch", source=source)
        for source, digest in recorded.items()
        if digest != approved_seed_sha256
    )
    return blockers


def check_release_registration(
    campaign: Campaign, design: Design, *, approved_seed_sha256: str | None
) -> dict[str, Any]:
    """Require the registered wave 2 planners, seeds and episode keys, independent of the package.

    The planner keys, seed policy and episode count come from the tracked wave 2 file, the
    ordered seed digest from the caller. The episode inventory must hold each registered key
    (planner x kinematics x scenario x seed) exactly once.

    Returns:
        Counts and the approved seed digest for the output.

    Raises:
        AnalysisRefused: ``unregistered_planners``, ``unregistered_kinematics``,
            ``scenario_set_mismatch``, ``seed_policy_mismatch``, ``seed_count_mismatch``,
            ``missing_approved_seed_digest``, ``seed_digest_mismatch`` or
            ``episode_registration_mismatch`` (no seed values).
    """
    registered = registered_release_inputs()
    planners = list(registered["planner_keys"])
    blockers: list[dict[str, Any]] = []
    if Counter(map(predictive_planner_key, campaign.planners)) != Counter(planners):
        blockers.append(
            _blocker(
                "unregistered_planners",
                registered=len(planners),
                found=len(campaign.planners),
                missing=sorted(set(planners) - set(campaign.planners)),
                unexpected=sorted(set(campaign.planners) - set(planners)),
            )
        )
    if (campaign.kinematics,) != registered["kinematics"]:
        blockers.append(_blocker("unregistered_kinematics", found=campaign.kinematics))
    scenarios = _design_scenarios(design)
    if Counter(campaign.scenarios) != Counter(scenarios):
        blockers.append(
            _blocker(
                "scenario_set_mismatch", registered=len(scenarios), found=len(campaign.scenarios)
            )
        )
    blockers += _release_seed_blockers(campaign, registered["seed_policy"], approved_seed_sha256)
    expected_keys = Counter(
        (planner, kinematics, scenario, seed)
        for planner in campaign.planners
        for kinematics in registered["kinematics"]
        for scenario in scenarios
        for seed in campaign.seeds
    )
    total = registered["expected_episodes"]
    inventory = campaign.inventory_keys
    if (
        inventory is None
        or len(inventory) != total
        or sum(expected_keys.values()) != total
        or Counter(inventory) != expected_keys
    ):
        blockers.append(
            _blocker(
                "episode_registration_mismatch",
                source="episode_inventory",
                registered=total,
                found=None if inventory is None else len(inventory),
            )
        )
    if blockers:
        raise AnalysisRefused(blockers)
    return {
        "planners": len(planners),
        "scenarios": len(scenarios),
        "seed_set": registered["seed_policy"]["seed_set"],
        "seeds": len(campaign.seeds),
        "approved_seed_sha256": approved_seed_sha256,
        "episode_keys": total,
    }


# ---------------------------------------------------------------- row checks and values


def _count(metrics: dict[str, Any], key: str) -> float | None:
    value = _finite(metrics.get(key))
    return value if value is not None and value >= 0 else None


def row_values(row: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """Return one episode's outcome indicators; a missing required value is a problem.

    Returns:
        Outcome values and problem codes.
    """
    metrics = row.get("metrics") or {}
    outcome = row.get("outcome") or {}
    problems = []
    pedestrian = _count(metrics, "ped_collision_count")
    obstacle = _count(metrics, "obstacle_collision_count")
    walls = _count(metrics, "wall_collisions")
    near = _count(metrics, "near_misses")
    success = metrics.get("success")
    if isinstance(success, (int, float)) and not isinstance(success, bool):
        success = success == 1
    if pedestrian is None:
        problems.append("missing_pedestrian_contact")
    if obstacle is None and walls is None:
        problems.append("missing_static_contact")
    if near is None:
        problems.append("missing_near_miss")
    if not isinstance(success, bool):
        problems.append("missing_success")
    steps = _finite(row.get("steps"))
    dt = (((row.get("effective_physics") or {}).get("integration")) or {}).get("dt_s")
    values = {
        "pedestrian_contact": float((pedestrian or 0) > 0),
        "success": float(success is True),
        "static_contact": float((obstacle or 0) > 0 or (walls or 0) > 0),
        "timeout": float(str(row.get("termination_reason")) in TIMEOUT_TERMINATIONS),
        "near_miss": float((near or 0) > 0),
        "time_to_goal_s": (
            steps * float(dt)
            if success is True and outcome.get("route_complete") is True and steps and dt
            else None
        ),
    }
    return values, problems


def _receipt_problems(row: dict[str, Any], pair: Pair, *, event: bool) -> list[str]:
    receipt = (row.get("algorithm_metadata") or {}).get("encounter")
    if not isinstance(receipt, dict):
        return ["missing_encounter_record"]
    problems = []
    if (
        receipt.get("enabled") is not event
        or receipt.get("family") != pair.family
        or receipt.get("nominal_headway_s") != pair.headway_s
    ):
        problems.append("encounter_record_mismatch")
    if not isinstance(receipt.get("variation"), dict) or not receipt["variation"]:
        problems.append("missing_variation")
    if not event and receipt.get("trigger_fired") is not False:
        problems.append("control_triggered")
    return problems


def _setting_problems(row: dict[str, Any], entries: list[dict[str, Any]]) -> list[str]:
    try:
        compare_episode(entries, row)
    except ValueError:
        return ["effective_setting_mismatch"]
    return []


def _fired(row: dict[str, Any]) -> bool:
    receipt = (row.get("algorithm_metadata") or {}).get("encounter") or {}
    return receipt.get("trigger_fired") is True and receipt.get("trigger_reason") == (
        "robot_proximity"
    )


def _rows_by_key(campaign: Campaign) -> dict[tuple[str, str, int], dict[str, Any]]:
    return {
        (planner, str(row["scenario_id"]), int(row["seed"])): row
        for planner, rows in campaign.rows.items()
        for row in rows
    }


def _pair_problems(
    event: dict[str, Any], control: dict[str, Any], pair: Pair, entries: list[dict[str, Any]]
) -> list[str]:
    """Name every problem of one event-control pair.

    Returns:
        Problem codes (empty for a verified pair).
    """
    problems = _receipt_problems(event, pair, event=True)
    problems += _receipt_problems(control, pair, event=False)
    if (
        not problems
        and event["algorithm_metadata"]["encounter"]["variation"]
        != control["algorithm_metadata"]["encounter"]["variation"]
    ):
        problems.append("variation_mismatch")
    assets = reset_assets_sha256(event.get("runtime_input_records"))
    if assets is None or assets != reset_assets_sha256(control.get("runtime_input_records")):
        problems.append("twin_asset_mismatch")
    for record in (event, control):
        problems += _setting_problems(record, entries)
        problems += row_values(record)[1]
    return problems


def check_pairs(
    campaign: Campaign,
    design: Design,
    *,
    pairing_report: Path | None,
    register: Path,
) -> dict[str, Any]:
    """Verify every event-control pair and every unpaired episode before aggregation.

    Returns:
        Counts of the verified pairs and episodes.

    Raises:
        AnalysisRefused: naming each failed check by code, planner and scenario.
    """
    entries = [entry for entry in load_register(register) if entry["id"] in REGISTER_ENTRIES]
    rows = _rows_by_key(campaign)
    failures: Counter[tuple[str, str, str]] = Counter()
    for planner in campaign.planners:
        for pair in design.pairs:
            for seed in campaign.seeds:
                event = rows.get((planner, pair.event, seed))
                control = rows.get((planner, pair.control, seed))
                if event is None or control is None:
                    failures["missing_episodes", planner, pair.event] += 1
                    continue
                problems = _pair_problems(event, control, pair, entries)
                failures.update((code, planner, pair.event) for code in problems)
        for _, _, scenario in design.unpaired:
            for seed in campaign.seeds:
                record = rows.get((planner, scenario, seed))
                if record is None:
                    failures["missing_episodes", planner, scenario] += 1
                    continue
                problems = _setting_problems(record, entries) + row_values(record)[1]
                failures.update((code, planner, scenario) for code in problems)
    failures.update(_check_twin_resets(campaign, design, pairing_report))
    if failures:
        raise AnalysisRefused(
            [
                _blocker(code, arm=planner, scenario=scenario, episodes=n)
                for (code, planner, scenario), n in sorted(failures.items())
            ]
        )
    return {
        "pairs_per_planner": len(design.pairs) * len(campaign.seeds),
        "verified_pairs": len(campaign.planners) * len(design.pairs) * len(campaign.seeds),
        "unpaired_episodes": len(campaign.planners) * len(design.unpaired) * len(campaign.seeds),
        "register_entries": list(REGISTER_ENTRIES),
        "register_sha256": _sha256(register),
        "pairing_report_sha256": _sha256(Path(pairing_report)) if pairing_report else None,
    }


def _single_campaign_report(path: Path | None, campaign: Campaign, cells: list[str]) -> dict:
    """Read the step-zero report of the wave 2 file alone and check its seeds and cells.

    Returns:
        The report's only arm.

    Raises:
        AnalysisRefused: ``missing_pairing_report`` or ``pairing_report_mismatch``.
    """
    if path is None:
        raise AnalysisRefused([_blocker("missing_pairing_report")])
    blockers: list[dict[str, Any]] = []
    payload = _read_json(Path(path), blockers)
    if blockers:
        raise AnalysisRefused(blockers)
    arms = payload.get("arms") if isinstance(payload, dict) else None
    if not isinstance(arms, dict) or set(arms) != {"main"}:
        raise AnalysisRefused([_blocker("pairing_report_mismatch", detail="expected one arm")])
    if {int(k) for k in payload.get("seeds") or []} != set(campaign.seeds):
        raise AnalysisRefused(
            [_blocker("pairing_report_mismatch", detail="seed set differs from the campaign")]
        )
    missing = sorted(set(cells) - {str(c) for c in payload.get("cells") or []})
    if missing:
        raise AnalysisRefused([_blocker("pairing_report_mismatch", cells_missing=missing)])
    return arms["main"]


def _without_script(state: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in state.items() if key != "walks"}


def _check_twin_resets(
    campaign: Campaign, design: Design, path: Path | None
) -> Counter[tuple[str, str, str]]:
    """Compare the step-zero state of each twin in the single-campaign reset report.

    The one part left out is what each person will do: that is the event itself.

    Returns:
        Failure counts by code, planner and event scenario.
    """
    paired = [name for pair in design.pairs for name in (pair.event, pair.control)]
    arm = _single_campaign_report(path, campaign, paired)
    cases = {(name, seed) for name in paired for seed in campaign.seeds}
    index = _index_pairing_arm(arm, campaign, cases, arm="main")
    failures: Counter[tuple[str, str, str]] = Counter()
    for pair in design.pairs:
        for seed in campaign.seeds:
            events = index.get((pair.event, seed)) or {}
            controls = index.get((pair.control, seed)) or {}
            for planner in campaign.planners:
                first, second = events.get(planner), controls.get(planner)
                if not first or not second:
                    failures["twin_reset_unavailable", planner, pair.event] += 1
                elif _state_key(_without_script(first)) != _state_key(_without_script(second)):
                    failures["twin_state_mismatch", planner, pair.event] += 1
    return failures


# ---------------------------------------------------------------- estimates


def _draw_weights(n_seeds: int, *, seed: int) -> np.ndarray:
    """Return how often each seed position occurs in each joint draw (draws x seeds)."""
    rng = np.random.default_rng(seed)
    weights = np.zeros((BOOTSTRAP_DRAWS, n_seeds), dtype=np.float32)
    for start in range(0, BOOTSTRAP_DRAWS, BOOTSTRAP_BATCH):
        index = rng.integers(
            0, n_seeds, size=(min(BOOTSTRAP_BATCH, BOOTSTRAP_DRAWS - start), n_seeds)
        )
        rows = np.repeat(np.arange(index.shape[0]), n_seeds)
        np.add.at(weights[start : start + index.shape[0]], (rows, index.ravel()), 1.0)
    return weights


def _intervals(seed_means: np.ndarray, weights: np.ndarray) -> dict[str, Any]:
    """Pointwise and PRIMARY_CONTRASTS-way adjusted percentile intervals of the mean of seed means.

    Returns:
        Both intervals and whether they are degenerate.
    """
    stats = weights @ seed_means / seed_means.shape[0]
    pointwise = np.quantile(stats[:POINTWISE_DRAWS], [(1 - CONFIDENCE) / 2, (1 + CONFIDENCE) / 2])
    alpha = (1 - CONFIDENCE) / (2 * PRIMARY_CONTRASTS)
    adjusted = np.quantile(stats, [alpha, 1 - alpha])
    return {
        "ci95": [_clean(float(pointwise[0])), _clean(float(pointwise[1]))],
        "ci95_adjusted": [_clean(float(adjusted[0])), _clean(float(adjusted[1]))],
        "degenerate": bool(np.isclose(pointwise[0], pointwise[1])),
    }


def _paired_family(
    rows: dict, planner: str, pairs: list[Pair], seeds: list[int], weights: np.ndarray
) -> dict[str, Any]:
    out: dict[str, Any] = {"assigned_pairs": len(pairs) * len(seeds)}
    events = {
        (pair.event, seed): row_values(rows[planner, pair.event, seed])[0]
        for pair in pairs
        for seed in seeds
    }
    controls = {
        (pair.event, seed): row_values(rows[planner, pair.control, seed])[0]
        for pair in pairs
        for seed in seeds
    }
    for outcome in BINARY_OUTCOMES:
        first = np.array([[events[p.event, s][outcome] for s in seeds] for p in pairs])
        second = np.array([[controls[p.event, s][outcome] for s in seeds] for p in pairs])
        seed_means = (first - second).mean(axis=0)
        entry = {
            "event_count": int(first.sum()),
            "control_count": int(second.sum()),
            "event_rate": _clean(float(first.mean())),
            "control_rate": _clean(float(second.mean())),
            "difference": _clean(float(seed_means.mean())),
            "event_only": int(((first == 1) & (second == 0)).sum()),
            "control_only": int(((first == 0) & (second == 1)).sum()),
            **_intervals(seed_means, weights),
        }
        if outcome == "pedestrian_contact":
            entry["seed_means_vary"] = bool(np.ptp(seed_means) > 0)
            low, high = entry["ci95_adjusted"]
            entry["flag"] = (
                abs(entry["difference"]) >= FLAG_THRESHOLD - 1e-12
                and entry["seed_means_vary"]
                and (low > 0 or high < 0)
            )
        out[outcome] = entry
    joint = [
        events[key]["time_to_goal_s"] - controls[key]["time_to_goal_s"]
        for key in events
        if events[key]["time_to_goal_s"] is not None and controls[key]["time_to_goal_s"] is not None
    ]
    out["time_to_goal"] = {
        "joint_successes": len(joint),
        "median_paired_difference_s": float(np.median(joint)) if joint else None,
    }
    fired = [_fired(rows[planner, p.event, s]) for p in pairs for s in seeds]
    responses = Counter(
        (rows[planner, p.event, s]["algorithm_metadata"]["encounter"].get("response"))
        for p in pairs
        for s in seeds
        if _fired(rows[planner, p.event, s])
    )
    out["trigger"] = {
        "assigned_events": len(fired),
        "fired": int(sum(fired)),
        "not_fired": len(fired) - int(sum(fired)),
        "responses_after_trigger": {r: responses.get(r, 0) for r in RESPONSES},
    }
    out["settings"] = [
        {
            "width_m": p.width_m,
            "headway_s": p.headway_s,
            "event": p.event,
            "pedestrian_contact_event": int(
                sum(events[p.event, s]["pedestrian_contact"] for s in seeds)
            ),
            "pedestrian_contact_control": int(
                sum(controls[p.event, s]["pedestrian_contact"] for s in seeds)
            ),
            "fired": int(sum(_fired(rows[planner, p.event, s]) for s in seeds)),
            "assigned": len(seeds),
        }
        for p in pairs
    ]
    return out


def _unpaired_family(
    rows: dict, planner: str, scenarios: list[str], seeds: list[int], weights: np.ndarray
) -> dict[str, Any]:
    out: dict[str, Any] = {"assigned_episodes": len(scenarios) * len(seeds)}
    values = {(s, k): row_values(rows[planner, s, k])[0] for s in scenarios for k in seeds}
    for outcome in BINARY_OUTCOMES:
        cube = np.array([[values[s, k][outcome] for k in seeds] for s in scenarios])
        seed_means = cube.mean(axis=0)
        out[outcome] = {
            "count": int(cube.sum()),
            "rate": _clean(float(seed_means.mean())),
            "by_width": {s: int(cube[i].sum()) for i, s in enumerate(scenarios)},
            **{k: v for k, v in _intervals(seed_means, weights).items() if k != "ci95_adjusted"},
        }
    times = [values[key]["time_to_goal_s"] for key in values if values[key]["time_to_goal_s"]]
    out["time_to_goal"] = {
        "successes": len(times),
        "median_s": float(np.median(times)) if times else None,
    }
    return out


def estimates(campaign: Campaign, design: Design, *, seed: int) -> dict[str, Any]:
    """Compute the paired and unpaired family readings for every planner.

    Returns:
        Results keyed by planner and family.
    """
    rows = _rows_by_key(campaign)
    weights = _draw_weights(len(campaign.seeds), seed=seed)
    paired = {
        planner: {
            family: _paired_family(
                rows,
                planner,
                [pair for pair in design.pairs if pair.family == family],
                campaign.seeds,
                weights,
            )
            for family in PAIRED_FAMILIES
        }
        for planner in campaign.planners
    }
    unpaired = {
        planner: {
            family: _unpaired_family(
                rows,
                planner,
                [name for fam, _, name in design.unpaired if fam == family],
                campaign.seeds,
                weights,
            )
            for family in UNPAIRED_FAMILIES
        }
        for planner in campaign.planners
    }
    return {"paired": paired, "unpaired": unpaired}


# ---------------------------------------------------------------- entry point


def _sha256(path: Path) -> str | None:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


def analyze_wave_2(  # noqa: PLR0913 - one keyword per CLI input
    campaign_root: Path,
    *,
    expected_commit: str,
    pairing_report: Path | None,
    seed_set_file: Path | None = None,
    register: Path | None = None,
    config_sha256: str | None = None,
    bootstrap_seed: int | None = None,
    mode: str = RELEASE_MODE,
    approved_seed_sha256: str | None = None,
) -> dict[str, Any]:
    """Run every check, then compute the wave 2 readings.

    ``mode`` is ``release`` (the registered design only) or ``diagnostic`` (a labelled subset).
    ``approved_seed_sha256`` is the approved ordered evaluation seed digest, in the form the
    runner records as ``resolved_seeds_sha256``; release mode requires it.

    Returns:
        The analysis payload written as ``analysis.json``.

    Raises:
        AnalysisRefused: ``unknown_analysis_mode`` or any failed input check.
    """
    if mode not in MODES:
        raise AnalysisRefused([_blocker("unknown_analysis_mode", mode=str(mode))])
    campaign = load_campaign(Path(campaign_root), seed_set_file=seed_set_file)
    design, binding = load_design(
        campaign, config_sha256=config_sha256, pairing_report=pairing_report, mode=mode
    )
    registration = None
    if mode == RELEASE_MODE:
        registration = check_release_registration(
            campaign, design, approved_seed_sha256=approved_seed_sha256
        )
        expected_episodes = registration["episode_keys"]
    else:
        per_seed = len(campaign.planners) * (2 * len(design.pairs) + len(design.unpaired))
        expected_episodes = per_seed * len(campaign.seeds)
    integrity = check_integrity(
        campaign, expected_commit=expected_commit, expected_episodes=expected_episodes
    )
    register_path = Path(register) if register else _REPO_ROOT / REGISTER_PATH
    pairing = check_pairs(campaign, design, pairing_report=pairing_report, register=register_path)
    seed = _bootstrap_seed(campaign, bootstrap_seed)
    result = {
        "schema_version": SCHEMA_VERSION,
        "analysis_mode": mode,
        "claim_boundary": CLAIM_BOUNDARY[mode],
        "plan": {"path": str(PLAN_PATH), "sha256": _sha256(_REPO_ROOT / PLAN_PATH)},
        "inputs": {
            **integrity,
            **binding,
            "registration": registration,
            "pairing": pairing,
            "planners": campaign.planners,
            "scenarios": len(campaign.scenarios),
            "seeds": len(campaign.seeds),
        },
        "bootstrap": {
            "unit": "seed, drawn jointly across planners, families and both twins",
            "draws": BOOTSTRAP_DRAWS,
            "pointwise_draws": POINTWISE_DRAWS,
            "confidence": CONFIDENCE,
            "adjusted_for": PRIMARY_CONTRASTS,
            "method": "percentile",
            "analysis_seed": seed,
        },
        **estimates(campaign, design, seed=seed),
    }
    entered = sum(len(rows) for rows in campaign.rows.values())
    if entered != integrity["registered_episodes"]:
        raise AnalysisRefused([_blocker("aggregation_count_mismatch", entered=entered)])
    return result


def _fmt(value: Any) -> str:
    if value is None:
        return "–"
    return f"{value:+.3f}" if isinstance(value, float) else str(value)


def render_markdown(result: dict[str, Any]) -> str:
    """Render the primary contrasts, triggers and unpaired readings as tables.

    Returns:
        Markdown text.
    """
    mode = result.get("analysis_mode", RELEASE_MODE)
    lines = [
        TABLE_TITLE[mode],
        "",
        f"Mode: {mode}; {result.get('claim_boundary', CLAIM_BOUNDARY[mode])}.",
        "",
        f"Plan `{result['plan']['path']}` sha256 `{result['plan']['sha256']}`.",
        f"Verified pairs: {result['inputs']['pairing']['verified_pairs']}.",
        "",
        "## Pedestrian contact, event minus control (primary)",
        "",
        f"| Planner | Family | Event | Control | Difference | 95% interval | Adjusted ({PRIMARY_CONTRASTS}) |"
        " Flag | Fired / assigned |",
        "|---|---|---:|---:|---:|---|---|---|---:|",
    ]
    for planner, families in result["paired"].items():
        for family, entry in families.items():
            contact = entry["pedestrian_contact"]
            lines.append(
                f"| {planner} | {family} | {contact['event_count']}/{entry['assigned_pairs']} | "
                f"{contact['control_count']}/{entry['assigned_pairs']} | "
                f"{_fmt(contact['difference'])} | {contact['ci95']} | "
                f"{contact['ci95_adjusted']} | {'yes' if contact['flag'] else 'no'} | "
                f"{entry['trigger']['fired']}/{entry['trigger']['assigned_events']} |"
            )
    lines += [
        "",
        "## Scenarios without a control",
        "",
        "| Planner | Family | Pedestrian contact | Success | 95% interval (contact) |",
        "|---|---|---:|---:|---|",
    ]
    for planner, families in result["unpaired"].items():
        for family, entry in families.items():
            lines.append(
                f"| {planner} | {family} | {entry['pedestrian_contact']['count']}/"
                f"{entry['assigned_episodes']} | {entry['success']['count']}/"
                f"{entry['assigned_episodes']} | {entry['pedestrian_contact']['ci95']} |"
            )
    return "\n".join(lines) + "\n"


def build_parser() -> argparse.ArgumentParser:
    """Return the command-line parser."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--campaign-root", type=Path, required=True)
    parser.add_argument("--expected-commit", required=True, help="Frozen campaign commit SHA.")
    parser.add_argument(
        "--pairing-report",
        type=Path,
        required=True,
        help="Step-zero JSON from scripts/validation/check_step_zero_seed_pairing.py run on "
        "the wave 2 campaign file alone, on the campaign seeds.",
    )
    parser.add_argument("--seed-set-file", type=Path, default=None)
    parser.add_argument("--register", type=Path, default=None, help="Foundation register YAML.")
    parser.add_argument(
        "--config-sha256",
        default=None,
        help="Digest of the frozen wave 2 campaign file (default: the tracked file for the "
        "previewed path). Release mode requires the tracked file's digest: the registered "
        "40-worker file or its 28-worker twin.",
    )
    parser.add_argument(
        "--mode",
        choices=MODES,
        default=RELEASE_MODE,
        help="release (default): require the registered planners, seed policy, approved seed "
        "order and all registered episode keys. diagnostic: read a subset; every output is "
        "labelled as not release evidence.",
    )
    parser.add_argument(
        "--approved-seed-sha256",
        default=None,
        help="Approved SHA-256 of the ordered evaluation seed list, in the form the runner "
        "records as resolved_seeds_sha256. Required in release mode.",
    )
    parser.add_argument("--bootstrap-seed", type=int, default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the analysis; exit 2 and write ``refusal.json`` when a check fails.

    Returns:
        Process exit code.
    """
    args = build_parser().parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    try:
        result = analyze_wave_2(
            args.campaign_root,
            expected_commit=args.expected_commit,
            pairing_report=args.pairing_report,
            seed_set_file=args.seed_set_file,
            register=args.register,
            config_sha256=args.config_sha256,
            bootstrap_seed=args.bootstrap_seed,
            mode=args.mode,
            approved_seed_sha256=args.approved_seed_sha256,
        )
    except AnalysisRefused as exc:
        payload: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "status": "refused",
            "blockers": exc.blockers,
        }
        if exc.evidence_failures is not None:
            payload["evidence_failures"] = exc.evidence_failures
        (args.output_dir / "refusal.json").write_text(json.dumps(payload, indent=2) + "\n")
        logger.error("{}", exc)
        return 2
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        (args.output_dir / "analysis.json").write_text(
            json.dumps(result, indent=2, sort_keys=True, default=_clean) + "\n"
        )
    (args.output_dir / "tables.md").write_text(render_markdown(result), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
