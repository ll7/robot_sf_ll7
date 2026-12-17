"""Compute the pre-declared 0.2.0 RQ3 guard x escape x plant analysis (issue #10761).

Spec, fixed before any 0.2.0 RQ3 evaluation episode:

- ``docs/benchmark/release_0_2_0_rq3_controls_amendment.md`` (amendment 1): the four guard and
  escape arms per controller, the contrasts, the equal-weight group means, the 10,000-draw paired
  seed-block bootstrap, the five-point rule, the (-5, +5) equivalence range and the five readings
  (holds, reverses, negligible, inconclusive, partial) of the directional guard contrast.
- ``docs/benchmark/release_0_2_0_rq3_amendment_2.md`` (amendment 2): the width-scaled confinement
  group with its own guard reading, the plant factor P1 (0.2.0) vs P0 (legacy), the moderation
  ``M = Gamma1 - Gamma0`` of the guard main effect on the wall-contact share, the mechanism
  counts from ``algorithm_metadata.hybrid_mechanism`` and the eight-arm trajectory set.
- ``docs/benchmark/release_0_2_0_rq3_amendment_3.md`` (amendment 3): P0 does not run the seven
  route-infeasible cells (six width-scaled cells and the probe ``francis2023_narrow_doorway``).
  Plant contrasts and ``M`` use only groups complete in both plants; the width-scaled group is
  read under P1 only and its plant contrast is reported as structurally infeasible.
- ``docs/benchmark/release_0_2_0_rq3_amendment_4.md`` (amendment 4): the optional radius-only
  plant P0r (P1 with the 1.0 m legacy radius) with the readings ``radius_moderation`` (guard
  effect P1 - P0r, read like ``M``) and ``radius_share`` (how much of ``M`` the radius alone
  reproduces). Without P0r arms in the manifest the output is the amendment-3 result.
- ``configs/benchmarks/releases/benchmark_data_release_0_2_0_rq3_ablation_bindings.yaml``:
  controllers, groups, the status (directional or descriptive) of each contrast, the cells P0
  excludes (``plant.P0.excluded_scenarios``) and the groups ``M`` covers
  (``plant_analysis.moderation_groups``).

Input: an arms manifest (JSON or YAML) listing one episode JSONL per controller, plant and arm,
as the campaign runner writes them, and optionally ``seeds``, the declared seed list. Output:
``rq3_analysis.json`` (every number) and ``rq3_summary.md``; both are public and name a seed only
by its index in the declared seed list (sorted when the manifest declares none). The output also
places the 0.2.0 contrasts next to the published 0.0.8 results (``comparison_with_0_0_8``, see
``rq3_v0_2_0_comparison``); the analysis therefore needs the registered 0.0.8 reference file and
its three packets in the repository. The real seed and episode ids of the trajectory picks go to
``rq3_trajectory_ids.private.json`` in a separate private directory (default
``<output-dir>_private``), which must not be published. Where the amendments are silent, the
choice made here is listed under ``amendment_silent`` in the output. The bootstrap seed is the
first entry of the named evaluation seed list in ``--seed-set-file`` (amendment 4, #10773); the
public output names it by a label and the list's SHA-256, the private file keeps the value.
``--bootstrap-seed`` passes a development seed instead. The analysis refuses (exit 2,
``refusal.json``) on an incomplete or duplicated pairing (any missing cell other than the P0
exclusions of amendment 3), P0 rows for an excluded cell, a missing arm, an unreadable outcome, a
hybrid row whose mechanism block is ``null``, a declared seed list that differs from the row
seeds, both or neither bootstrap seed source, a seed-set list that is missing or differs from the
row seeds, or an altered or missing 0.0.8 packet. Refusals never print seed values.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
import yaml

SCHEMA_VERSION = "rq3-v0.2.0-analysis.v3"
PRIVATE_SELECTION_FILE = "rq3_trajectory_ids.private.json"
# Amendment 4 (#10773): the bootstrap generator seed is the first declared evaluation seed. The
# analyzer reads it from this named list of the seed-set file; the public output names it only by
# this label and the list's SHA-256.
EVALUATION_SEED_SET = "release_eval_0_2_0"
BOOTSTRAP_SEED_LABEL = "first_declared_evaluation_seed"
# Review finding 3: a negligible contrast with both guard arms at or above this collision-free
# completion share (percent) sits at the ceiling and cannot show a guard effect.
CEILING_PCT = 99.0
BINDINGS_PATH = Path(
    "configs/benchmarks/releases/benchmark_data_release_0_2_0_rq3_ablation_bindings.yaml"
)
AMENDMENT_PATHS = (
    Path("docs/benchmark/release_0_2_0_rq3_controls_amendment.md"),
    Path("docs/benchmark/release_0_2_0_rq3_amendment_2.md"),
    Path("docs/benchmark/release_0_2_0_rq3_amendment_3.md"),
    Path("docs/benchmark/release_0_2_0_rq3_amendment_4.md"),
)
_REPO_ROOT = Path(__file__).resolve().parents[2]

# Amendment 1: 10,000 paired seed-block draws, pointwise 95 % percentile intervals.
BOOTSTRAP_DRAWS = 10_000
CONFIDENCE = 0.95
# Amendment 1: five-point rule and (-5, +5) equivalence range; amendment 2 keeps both for M.
THRESHOLD_PP = 5.0
# Estimates are rounded before the readings so float noise cannot cross a margin.
ROUND_DIGITS = 9

PLANTS = ("P0", "P1")
# Amendment 4: the optional radius-only plant, P1 with the legacy robot radius.
RADIUS_PLANT = "P0r"
ALL_PLANTS = (*PLANTS, RADIUS_PLANT)
ARMS = ("G0E0", "G0E1", "G1E0", "G1E1")
OUTCOMES = (
    "collision_free_completion",
    "wall_contact_share",
    "pedestrian_contact_share",
    "any_collision",
    "timeout",
)
CONFINEMENT_GROUPS = ("static_constriction", "portal")
CONTROL_GROUP = "crowding_control"
WIDTH_GROUP = "width_scaled_confinement"
# Same timeout convention as robot_sf/benchmark/campaign_v0_2_0_analysis.py.
TIMEOUT_TERMINATIONS = frozenset({"max_steps", "truncated"})
MECHANISM_EVENTS = {
    "guard_veto": ("guard_candidate_rejections", "guard_first_step"),
    "braking_veto": ("braking_candidate_rejections", "braking_first_step"),
    "escape": ("escape_steps", "escape_first_step"),
}
WITHIN_PLANT_CONTRASTS = (
    "guard_main",
    "escape_main",
    "guard_by_escape_interaction",
    "guard_given_escape_off",
    "guard_given_escape_on",
    "escape_given_guard_off",
    "escape_given_guard_on",
)
PLANT_CONTRASTS = (
    "guard_main_plant_moderation",
    "plant_main",
    "plant_by_escape_interaction",
    "plant_by_guard_by_escape_interaction",
)
READING_RULE_ORDER = ("holds", "reverses", "negligible", "inconclusive", "partial")
# Amendment 4: the P0r terms are the amendment-2 plant terms with P0r in place of P0.
RADIUS_CONTRASTS = {
    "guard_main_plant_moderation": "guard_main_radius_moderation",
    "plant_main": "radius_main",
    "plant_by_escape_interaction": "radius_by_escape_interaction",
    "plant_by_guard_by_escape_interaction": "radius_by_guard_by_escape_interaction",
}
RADIUS_SHARE_GROUP_STATUSES = (
    "no_plant_moderation",
    "radius_carries_it",
    "other_plant_parts_matter",
    "partial",
)

AMENDMENT_SILENT = (
    {
        "topic": "bootstrap_seed",
        "note": "Amendments 1-3 fix 10,000 draws and 95 % percentile intervals but no generator "
        "seed; amendment 4 (#10773) names the first declared evaluation seed. The analyzer reads "
        "it from --seed-set-file and records a label and the seed list's SHA-256 under "
        "statistics; --bootstrap-seed passes a development seed, whose value is recorded.",
    },
    {
        "topic": "percentile_method",
        "note": "Percentiles use numpy.quantile's default linear interpolation, as the 0.0.8 "
        "guard/escape analyzer did.",
    },
    {
        "topic": "plant_term_formulas",
        "note": "Amendment 2 names the plant main effect, the plant-by-escape and the three-way "
        "interaction without formulas. This analyzer uses the factorial analogue of amendment 1, "
        "always P1 minus P0: plant_main = mean over the four guard/escape arms of (P1 - P0); "
        "plant_by_escape_interaction = escape main effect in P1 minus in P0; "
        "plant_by_guard_by_escape_interaction = guard-by-escape interaction in P1 minus in P0. "
        "All three are descriptive.",
    },
    {
        "topic": "trajectory_spread_measure",
        "note": "'Largest spread in binary success' is read as the range (max - min) of "
        "collision-free completion across the arms. The four-arm set uses the P1 arms.",
    },
    {
        "topic": "outcome_definitions",
        "note": "Collision-free completion is route_complete and not collision_event, as in the "
        "0.0.8 guard/escape analyzer. Wall contact is metrics.wall_collisions above zero "
        "(amendment 2). Pedestrian contact is metrics.ped_collision_count above zero. Timeout is "
        "termination_reason max_steps or truncated, as in the 0.2.0 campaign analyzer.",
    },
    {
        "topic": "primary_reading_under_P0",
        "note": "Neither amendment gives a guard reading within P0. P0 guard effects are "
        "descriptive and enter only the moderation M.",
    },
    {
        "topic": "width_scaled_P0_contrasts",
        "note": "Amendment 3 reports the width-scaled group's plant contrast as structurally "
        "infeasible and keeps the P0 rows of francis2023_narrow_hallway_scaled_v1 descriptive. "
        "It does not say whether that one cell gets P0 guard contrasts of its own. This analyzer "
        "computes no P0 group contrast, plant term or M for the group and no one-cell substitute; "
        "the cell's P0 arm rates (completion, contacts, time-outs) are reported under cells.",
    },
    {
        "topic": "mechanism_under_P0_exclusion",
        "note": "Amendment 2 asks for mechanism counts by plant, arm and group; amendment 3 does "
        "not say how excluded cells enter them. Under P0 each group summary counts only the "
        "cells that run under P0 and lists the excluded cells under excluded_cells.",
    },
    {
        "topic": "excluded_cell_inputs",
        "note": "Amendment 3 states its scenario rule (P0 IDs = P1 IDs without the seven) as a "
        "launch check. The analyzer applies the same rule to its input: P0 rows for an excluded "
        "cell are refused (excluded_cell_in_P0), an excluded cell absent from P1 is refused "
        "(missing_p1_only_cell), and any other cell missing from a P0 arm stays an incomplete "
        "pairing.",
    },
    {
        "topic": "rounding",
        "note": "Estimates and interval ends are rounded to 1e-9 percentage points before the "
        "readings are applied.",
    },
)

# Outputs the amendments ask for that this analyzer does not produce.
NOT_COMPUTED = (
    {
        "topic": "trajectory_rendering",
        "note": "The analyzer selects the matched trajectory sets and records first guard, "
        "braking and escape steps and termination per arm. The figures are drawn from the "
        "trajectory sidecars by scripts/benchmark/render_rq3_v0_2_0_trajectories.py.",
    },
)


class RQ3AnalysisRefused(RuntimeError):
    """Raised when the inputs cannot support the pre-declared analysis."""

    def __init__(self, blockers: list[dict[str, Any]]) -> None:
        """Keep the machine-readable blockers next to a short message."""
        self.blockers = blockers
        codes = sorted({blocker["code"] for blocker in blockers})
        super().__init__(f"RQ3 analysis refused: {', '.join(codes)}")


def _blocker(code: str, **detail: Any) -> dict[str, Any]:
    return {"code": code, **detail}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ---------------------------------------------------------------- design


@dataclass
class Design:
    """The bound controllers, groups and contrast statuses."""

    groups: dict[str, list[str]]
    controllers: list[str]
    primary_metric: str
    moderation_outcome: str
    status: dict[str, str]
    sources: dict[str, str]
    # Amendment 3: cells P0 does not run, and the groups M and the plant terms cover.
    p0_excluded: list[str]
    moderation_groups: list[str]
    # Amendment 4: cells P0r does not run and the outcome of its two readings.
    p0r_excluded: list[str]
    radius_outcome: str

    def plants_of(self, group: str) -> tuple[str, ...]:
        """Return the plants whose rows cover every cell of ``group``."""
        if set(self.groups[group]) & set(self.p0_excluded):
            return ("P1",)
        return PLANTS


def load_design(repo_root: Path = _REPO_ROOT) -> Design:
    """Read the bindings file and the primary group file it points to.

    Returns:
        The design with the primary groups first and the width-scaled group last.
    """
    bindings_path = repo_root / BINDINGS_PATH
    bindings = yaml.safe_load(bindings_path.read_text(encoding="utf-8"))
    primary_path = repo_root / bindings["groups"]["primary_source"]
    primary = yaml.safe_load(primary_path.read_text(encoding="utf-8"))
    groups = {str(name): [str(c) for c in cells] for name, cells in primary.items()}
    groups[WIDTH_GROUP] = [str(c) for c in bindings["groups"][WIDTH_GROUP]]
    plant_analysis = bindings["plant_analysis"]
    status = {**bindings["analysis"]["contrasts"], **plant_analysis["contrasts"]}
    status["width_scaled_confinement_under_P0"] = plant_analysis[
        "width_scaled_confinement_under_P0"
    ]
    radius_analysis = bindings["radius_analysis"]
    status.update(radius_analysis["contrasts"])
    status["width_scaled_confinement_under_P0r"] = radius_analysis[
        "width_scaled_confinement_under_P0r"
    ]
    sources = {
        str(BINDINGS_PATH): _sha256(bindings_path),
        str(bindings["groups"]["primary_source"]): _sha256(primary_path),
    }
    for amendment in AMENDMENT_PATHS:
        sources[str(amendment)] = _sha256(repo_root / amendment)
    p0_excluded = sorted(str(c) for c in bindings["plant"]["P0"].get("excluded_scenarios") or [])
    moderation_groups = [str(g) for g in plant_analysis["moderation_groups"]]
    p0r_excluded = sorted(str(c) for c in bindings["plant"][RADIUS_PLANT]["excluded_scenarios"])
    for group in moderation_groups:
        if group not in groups or set(groups[group]) & set(p0_excluded):
            raise ValueError(f"moderation group {group!r} is not complete in both plants")
        if set(groups[group]) & set(p0r_excluded):
            raise ValueError(f"moderation group {group!r} is not complete under P0r")
    if [str(g) for g in radius_analysis["groups"]] != moderation_groups:
        raise ValueError("amendment 4 reads the radius on the moderation groups")
    if not {*CONFINEMENT_GROUPS, CONTROL_GROUP} <= set(moderation_groups):
        raise ValueError("moderation_groups must hold the confinement and control groups")
    return Design(
        groups=groups,
        controllers=[str(c["main_planner_key"]) for c in bindings["controllers"]],
        primary_metric=str(bindings["analysis"]["primary_metric"]),
        moderation_outcome=str(plant_analysis["moderation_outcome"]),
        status={str(k): str(v) for k, v in status.items()},
        sources=sources,
        p0_excluded=p0_excluded,
        moderation_groups=moderation_groups,
        p0r_excluded=p0r_excluded,
        radius_outcome=str(radius_analysis["outcome"]),
    )


# ---------------------------------------------------------------- reading rules


def _qualifies(estimate: float, low: float, high: float) -> str | None:
    """Amendment 1: at least five points from zero and an interval that excludes zero.

    Returns:
        ``"positive"``, ``"negative"`` or None.
    """
    if abs(estimate) >= THRESHOLD_PP and (low > 0 or high < 0):
        return "positive" if estimate > 0 else "negative"
    return None


def directional_reading(
    groups: dict[str, dict[str, Any]],
    *,
    control_estimate_pp: float,
    expected: str = "positive",
) -> dict[str, Any]:
    """Apply the five readings of amendment 1 in their declared order.

    ``groups`` maps each confinement group to ``estimate_pp`` and ``ci95_pp``. With one group
    (the width-scaled group of amendment 2) the same rules give that amendment's reading.

    Returns:
        The reading, the partial limit (or None) and the per-group checks.
    """
    opposite = "negative" if expected == "positive" else "positive"
    checks: dict[str, dict[str, Any]] = {}
    for name, entry in groups.items():
        est = float(entry["estimate_pp"])
        low, high = (float(v) for v in entry["ci95_pp"])
        checks[name] = {
            "estimate_pp": est,
            "ci95_pp": [low, high],
            "qualifies": _qualifies(est, low, high),
            "strictly_inside_equivalence": low > -THRESHOLD_PP and high < THRESHOLD_PP,
            "reaches_both_margins": low <= -THRESHOLD_PP and high >= THRESHOLD_PP,
        }

    def directional(direction: str, against: str) -> bool:
        hits = [abs(c["estimate_pp"]) for c in checks.values() if c["qualifies"] == direction]
        if not hits or any(c["qualifies"] == against for c in checks.values()):
            return False
        return abs(control_estimate_pp) < min(hits)

    limit = None
    if directional(expected, opposite):
        reading = "holds"
    elif directional(opposite, expected):
        reading = "reverses"
    elif all(c["strictly_inside_equivalence"] for c in checks.values()):
        reading = "negligible"
    elif any(c["reaches_both_margins"] for c in checks.values()):
        reading = "inconclusive"
    else:
        reading = "partial"
        qualified = {c["qualifies"] for c in checks.values()} - {None}
        if len(qualified) == 2:
            limit = "conflicting_group_effects"
        elif qualified:
            limit = "crowding_comparison"
        else:
            limit = "one_sided_or_sub_threshold"
    return {
        "reading": reading,
        "partial_limit": limit,
        "expected_direction": expected,
        "threshold_pp": THRESHOLD_PP,
        "equivalence_range_pp": [-THRESHOLD_PP, THRESHOLD_PP],
        "rule_order": list(READING_RULE_ORDER),
        "control_estimate_pp": float(control_estimate_pp),
        "groups": checks,
    }


def radius_share_status(m: dict[str, Any], m_r: dict[str, Any], d: dict[str, Any]) -> str:
    """Amendment 4: how much of one group's plant moderation the radius alone reproduces.

    ``m`` is ``M = Gamma_P1 - Gamma_P0``, ``m_r`` is ``M_r = Gamma_P1 - Gamma_P0r`` and ``d`` is
    the remainder ``D = M - M_r = Gamma_P0r - Gamma_P0``, each with ``estimate_pp`` and
    ``ci95_pp``, on the moderation outcome. Rules in order: no qualifying positive ``M`` leaves
    nothing to share; ``M_r`` qualifies positive and ``D`` lies strictly inside (-5, +5): the
    radius carries it; ``M_r`` does not qualify positive and ``D`` qualifies positive: other
    plant parts matter; anything else is partial.

    Returns:
        One of ``RADIUS_SHARE_GROUP_STATUSES``.
    """

    def qualifies(entry: dict[str, Any]) -> str | None:
        low, high = (float(v) for v in entry["ci95_pp"])
        return _qualifies(float(entry["estimate_pp"]), low, high)

    if qualifies(m) != "positive":
        return "no_plant_moderation"
    d_low, d_high = (float(v) for v in d["ci95_pp"])
    d_equivalent = d_low > -THRESHOLD_PP and d_high < THRESHOLD_PP
    if qualifies(m_r) == "positive" and d_equivalent:
        return "radius_carries_it"
    if qualifies(m_r) != "positive" and qualifies(d) == "positive":
        return "other_plant_parts_matter"
    return "partial"


def combine_radius_share(statuses: dict[str, str]) -> str:
    """Amendment 4: one radius_share reading over the confinement groups.

    Groups without a qualifying plant moderation do not vote. With no voting group the reading
    is ``not_applicable``; when every voting group agrees on ``radius_carries_it`` or
    ``other_plant_parts_matter`` that is the reading; otherwise it is ``partial``.

    Returns:
        ``radius_carries_it``, ``other_plant_parts_matter``, ``partial`` or ``not_applicable``.
    """
    votes = {s for s in statuses.values() if s != "no_plant_moderation"}
    if not votes:
        return "not_applicable"
    if len(votes) == 1 and votes < {"radius_carries_it", "other_plant_parts_matter"}:
        return votes.pop()
    return "partial"


# ---------------------------------------------------------------- loading


def _row_values(row: dict[str, Any]) -> tuple[dict[str, float] | None, str | None]:
    """Return the five outcome indicators of one row, or a blocker code."""
    termination = str(row.get("termination_reason", ""))
    ledger = (row.get("event_ledger") or {}).get("exact_events") or {}
    if termination == "error" or ledger.get("invalid_run") is True:
        return None, "invalid_episode"
    outcome = row.get("outcome")
    if not isinstance(outcome, dict) or not all(
        isinstance(outcome.get(k), bool) for k in ("route_complete", "collision_event")
    ):
        return None, "malformed_outcome"
    metrics = row.get("metrics") or {}
    numbers = {}
    for key in ("wall_collisions", "ped_collision_count"):
        value = metrics.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None, "missing_metric"
        if not math.isfinite(float(value)):
            return None, "missing_metric"
        numbers[key] = float(value)
    collision = outcome["collision_event"]
    return {
        "collision_free_completion": float(outcome["route_complete"] and not collision),
        "wall_contact_share": float(numbers["wall_collisions"] > 0),
        "pedestrian_contact_share": float(numbers["ped_collision_count"] > 0),
        "any_collision": float(collision),
        "timeout": float(termination in TIMEOUT_TERMINATIONS),
    }, None


def _mechanism(row: dict[str, Any]) -> tuple[dict[str, Any] | None, str | None]:
    """Return the hybrid mechanism block or a blocker code (null stops the analysis)."""
    block = (row.get("algorithm_metadata") or {}).get("hybrid_mechanism")
    if block is None:
        return None, "null_hybrid_mechanism"
    if not isinstance(block, dict):
        return None, "malformed_hybrid_mechanism"
    for count_key, first_key in MECHANISM_EVENTS.values():
        count, first = block.get(count_key), block.get(first_key, "missing")
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            return None, "malformed_hybrid_mechanism"
        if first is not None and (isinstance(first, bool) or not isinstance(first, int)):
            return None, "malformed_hybrid_mechanism"
    return block, None


BLOCKER_TEXT = {
    "null_hybrid_mechanism": "algorithm_metadata.hybrid_mechanism is null or absent in a hybrid "
    "row; the mechanism counts would read as zero, so the analysis stops (amendment 2).",
    "malformed_hybrid_mechanism": "algorithm_metadata.hybrid_mechanism lacks a required count "
    "or first step.",
    "invalid_episode": "termination error or invalid run.",
    "malformed_outcome": "outcome.route_complete or outcome.collision_event is not a boolean.",
    "missing_metric": "metrics.wall_collisions or metrics.ped_collision_count is missing or "
    "not finite.",
    "wrong_commit": "git_hash differs from --expected-commit.",
    "missing_slot_identity": "seed is missing or not an integer.",
}
GROUP_COUNTS = (
    ("success", "collision_free_completion"),
    ("timeout", "timeout"),
    ("wall_contact", "wall_contact_share"),
    ("pedestrian_contact", "pedestrian_contact_share"),
)


@dataclass
class ArmData:
    """One arm's rows keyed by (scenario, seed)."""

    controller: str
    plant: str
    arm: str
    source: str
    sha256: str
    values: dict[tuple[str, int], dict[str, float]]
    mechanism: dict[tuple[str, int], dict[str, Any]]
    rows: dict[tuple[str, int], dict[str, Any]]


def _read_arm(  # noqa: C901 - one branch per refusal reason
    entry: dict[str, Any], base: Path, expected_commit: str | None, blockers: list[dict[str, Any]]
) -> ArmData | None:
    path = base / str(entry["episodes"])
    label = {k: str(entry[k]) for k in ("controller", "plant", "arm")}
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
        rows = [json.loads(line) for line in lines if line.strip()]
    except (OSError, json.JSONDecodeError) as exc:
        blockers.append(_blocker("unreadable_input", **label, error=type(exc).__name__))
        return None
    data = ArmData(
        **label, source=path.name, sha256=_sha256(path), values={}, mechanism={}, rows={}
    )
    problems: dict[str, list[str]] = {}
    duplicates = 0
    for row in rows:
        seed = row.get("seed")
        if isinstance(seed, bool) or not isinstance(seed, int):
            problems.setdefault("missing_slot_identity", []).append(str(row.get("scenario_id")))
            continue
        key = (str(row.get("scenario_id")), seed)
        if key in data.rows:
            duplicates += 1
            continue
        if expected_commit is not None and str(row.get("git_hash", "")) != expected_commit:
            problems.setdefault("wrong_commit", []).append(key[0])
        values, code = _row_values(row)
        if code is not None:
            problems.setdefault(code, []).append(key[0])
        block, code = _mechanism(row)
        if code is not None:
            problems.setdefault(code, []).append(key[0])
        data.rows[key] = row
        if values is not None:
            data.values[key] = values
        if block is not None:
            data.mechanism[key] = block
    if duplicates:
        blockers.append(_blocker("duplicate_episode", **label, rows=duplicates))
    for code, scenarios in sorted(problems.items()):
        blockers.append(
            _blocker(
                code,
                **label,
                rows=len(scenarios),
                first_scenario=sorted(scenarios)[0],
                detail=BLOCKER_TEXT[code],
            )
        )
    return data


def _pairing_blockers(
    arms: dict[tuple[str, str, str], ArmData], design: Design
) -> list[dict[str, Any]]:
    """Check that every arm holds its plant's slots and that every group cell ran.

    P1 arms hold every slot of any arm. P0 arms hold the same slots without the cells that
    amendment 3 excludes, and no row of an excluded cell.

    Returns:
        One blocker per incomplete arm, excluded P0 cell or missing cell (no seed values).
    """
    blockers: list[dict[str, Any]] = []
    excluded = set(design.p0_excluded)
    excluded_by_plant = {"P0": excluded, RADIUS_PLANT: set(design.p0r_excluded)}
    union = set().union(*(set(a.rows) for a in arms.values()))
    expected = {"P1": union}
    expected.update(
        {
            plant: {k for k in union if k[0] not in cells}
            for plant, cells in excluded_by_plant.items()
        }
    )
    for key, data in arms.items():
        if key[1] in excluded_by_plant:
            present = sorted({s for s, _ in data.rows} & excluded_by_plant[key[1]])
            if present:
                amendment = "Amendment 3" if key[1] == "P0" else "Amendment 4"
                blockers.append(
                    _blocker(
                        f"excluded_cell_in_{key[1]}",
                        controller=key[0],
                        plant=key[1],
                        arm=key[2],
                        scenarios=present,
                        detail=f"{amendment} excludes these infeasible cells from {key[1]}; "
                        f"rows for them contradict plant.{key[1]}.excluded_scenarios.",
                    )
                )
        missing = len(expected[key[1]] - set(data.rows))
        if missing:
            blockers.append(
                _blocker(
                    "incomplete_pairing",
                    controller=key[0],
                    plant=key[1],
                    arm=key[2],
                    missing_slots=missing,
                    detail="Every arm of every controller must hold the same scenario and seed "
                    "slots (P0 without the cells amendment 3 excludes); an incomplete pairing "
                    "prevents a confirmatory reading (amendment 1).",
                )
            )
    scenarios = {s for s, _ in union}
    absent_excluded = sorted(excluded - scenarios)
    if absent_excluded:
        blockers.append(
            _blocker(
                "missing_p1_only_cell",
                scenarios=absent_excluded,
                detail="Amendment 3 keeps these cells in P1; no arm holds their rows.",
            )
        )
    for group, cells in design.groups.items():
        absent = sorted(set(cells) - scenarios)
        if absent:
            blockers.append(_blocker("missing_group_cell", group=group, scenarios=absent))
    return blockers


def load_arms(
    manifest_path: Path, design: Design, *, expected_commit: str | None = None
) -> tuple[dict[tuple[str, str, str], ArmData], str]:
    """Read every arm listed in the manifest and check the complete paired design.

    Returns:
        The arms keyed by (controller, plant, arm) and the manifest sha256.

    Raises:
        RQ3AnalysisRefused: on any missing, duplicated, unbound or unpaired input.
    """
    payload = yaml.safe_load(manifest_path.read_text(encoding="utf-8")) or {}
    blockers: list[dict[str, Any]] = []
    arms: dict[tuple[str, str, str], ArmData] = {}
    for entry in payload.get("arms") or []:
        key = (str(entry["controller"]), str(entry["plant"]), str(entry["arm"]))
        if key[0] not in design.controllers:
            blockers.append(_blocker("unbound_controller", controller=key[0]))
            continue
        if key[1] not in ALL_PLANTS or key[2] not in ARMS:
            blockers.append(_blocker("unknown_arm", plant=key[1], arm=key[2]))
            continue
        if key in arms:
            blockers.append(_blocker("duplicate_arm", controller=key[0], plant=key[1], arm=key[2]))
            continue
        data = _read_arm(entry, manifest_path.parent, expected_commit, blockers)
        if data is not None:
            arms[key] = data
    if not arms and not blockers:
        blockers.append(_blocker("no_arms"))
    # Amendment 4: P0r is optional, but once one P0r arm is present every arm is required.
    plants = ALL_PLANTS if any(key[1] == RADIUS_PLANT for key in arms) else PLANTS
    blockers += [
        _blocker("missing_arm", controller=controller, plant=plant, arm=arm)
        for controller in sorted({key[0] for key in arms}, key=design.controllers.index)
        for plant in plants
        for arm in ARMS
        if (controller, plant, arm) not in arms
    ]
    if blockers:
        raise RQ3AnalysisRefused(blockers)
    blockers = _pairing_blockers(arms, design)
    if blockers:
        raise RQ3AnalysisRefused(blockers)
    return arms, _sha256(manifest_path)


def resolve_bootstrap_seed(
    bootstrap_seed: int | None,
    seed_set_file: Path | None,
    seed_set: str,
    row_seeds: set[int],
) -> tuple[int, dict[str, Any]]:
    """Return the bootstrap generator seed and its public provenance.

    With ``seed_set_file`` the seed is the first entry of the named list (amendment 4); the
    provenance holds a label, the set name and the list's SHA-256 in the digest form the campaign
    runner records as ``resolved_seeds_sha256``, never the value. With ``bootstrap_seed`` (a
    development seed) the provenance holds the value itself.

    Raises:
        RQ3AnalysisRefused: ``ambiguous_bootstrap_seed`` when both sources are given,
            ``missing_bootstrap_seed`` when neither is, ``unreadable_input`` or
            ``missing_seed_list`` for an unusable seed-set file, and ``seed_set_mismatch`` when
            the named list is not the row seeds (counts only, no seed values).
    """
    if bootstrap_seed is not None and seed_set_file is not None:
        raise RQ3AnalysisRefused(
            [
                _blocker(
                    "ambiguous_bootstrap_seed",
                    detail="Pass --seed-set-file for evaluation seeds or --bootstrap-seed for a "
                    "development seed, not both.",
                )
            ]
        )
    if bootstrap_seed is not None:
        return int(bootstrap_seed), {
            "bootstrap_seed": int(bootstrap_seed),
            "bootstrap_seed_source": "caller (--bootstrap-seed); development seeds only",
        }
    if seed_set_file is None:
        raise RQ3AnalysisRefused([_blocker("missing_bootstrap_seed")])
    # Deferred import keeps this module's import light; the loader is shared with the campaign
    # analysis so both read seed-set files the same way.
    from robot_sf.benchmark.camera_ready._util import _sha256_payload  # noqa: PLC0415
    from robot_sf.benchmark.campaign_v0_2_0_analysis import load_named_seed_set  # noqa: PLC0415

    blockers: list[dict[str, Any]] = []
    seeds = load_named_seed_set(seed_set_file, seed_set, blockers)
    if not blockers and not seeds:
        blockers.append(_blocker("missing_seed_list", source="seed_set_file"))
    if not blockers and (len(set(seeds)) != len(seeds) or set(seeds) != row_seeds):
        blockers.append(
            _blocker(
                "seed_set_mismatch",
                listed=len(seeds),
                in_rows=len(row_seeds),
                detail="The named seed list must hold each row seed exactly once.",
            )
        )
    if blockers:
        raise RQ3AnalysisRefused(blockers)
    return seeds[0], {
        "bootstrap_seed": BOOTSTRAP_SEED_LABEL,
        "bootstrap_seed_source": "amendment 4: first entry of the named seed list in the "
        "seed-set file (--seed-set-file); the value stays in the private file",
        "seed_set": seed_set,
        "seed_set_sha256": _sha256_payload(list(seeds)),
    }


def declared_seeds(manifest_path: Path, arms: dict[tuple[str, str, str], ArmData]) -> list[int]:
    """Return the seed list whose positions name seeds in the public outputs.

    The manifest's ``seeds`` list when it declares one, else the sorted seeds of the rows.

    Raises:
        RQ3AnalysisRefused: ``seed_list_mismatch`` when the declared list is not the row seeds
            (counts only, no seed values).
    """
    row_seeds = {seed for a in arms.values() for _, seed in a.rows}
    payload = yaml.safe_load(manifest_path.read_text(encoding="utf-8")) or {}
    declared = payload.get("seeds")
    if declared is None:
        return sorted(row_seeds)
    if (
        not isinstance(declared, list)
        or len(set(map(str, declared))) != len(declared)
        or {s for s in declared if isinstance(s, int) and not isinstance(s, bool)} != row_seeds
    ):
        raise RQ3AnalysisRefused(
            [
                _blocker(
                    "seed_list_mismatch",
                    declared=len(declared) if isinstance(declared, list) else None,
                    in_rows=len(row_seeds),
                    detail="The manifest's seeds list must hold each row seed exactly once.",
                )
            ]
        )
    return cast("list[int]", list(declared))


# ---------------------------------------------------------------- estimation


def _r(value: float) -> float:
    return round(float(value), ROUND_DIGITS) + 0.0  # + 0.0 turns -0.0 into 0.0


def _y(cube: np.ndarray, plant: int, guard: int, escape: int) -> np.ndarray:
    return cube[..., plant, guard, escape, :]


def _within(cube: np.ndarray, p: int) -> dict[str, np.ndarray]:
    """Amendment 1 contrasts within one plant.

    Returns:
        The seven contrasts; ``cube`` ends in (plant, guard, escape, outcome).
    """
    y00, y01, y10, y11 = (_y(cube, p, g, e) for g, e in ((0, 0), (0, 1), (1, 0), (1, 1)))
    return {
        "guard_main": ((y10 - y00) + (y11 - y01)) / 2,
        "escape_main": ((y01 - y00) + (y11 - y10)) / 2,
        "guard_by_escape_interaction": (y11 - y01) - (y10 - y00),
        "guard_given_escape_off": y10 - y00,
        "guard_given_escape_on": y11 - y01,
        "escape_given_guard_off": y01 - y00,
        "escape_given_guard_on": y11 - y10,
    }


def _plant_terms(cube: np.ndarray) -> dict[str, np.ndarray]:
    """Amendment 2 moderation and the descriptive plant terms, always P1 minus P0.

    Returns:
        ``M = Gamma1 - Gamma0`` and the three descriptive plant terms.
    """
    p0, p1 = _within(cube, 0), _within(cube, 1)
    return {
        "guard_main_plant_moderation": p1["guard_main"] - p0["guard_main"],
        "plant_main": (cube[..., 1, :, :, :] - cube[..., 0, :, :, :]).mean(axis=(-3, -2)),
        "plant_by_escape_interaction": p1["escape_main"] - p0["escape_main"],
        "plant_by_guard_by_escape_interaction": (
            p1["guard_by_escape_interaction"] - p0["guard_by_escape_interaction"]
        ),
    }


def _intervals(point: np.ndarray, boot: np.ndarray) -> dict[str, dict[str, Any]]:
    alpha = (1.0 - CONFIDENCE) / 2.0
    low, high = np.quantile(boot, [alpha, 1.0 - alpha], axis=0)
    return {
        outcome: {
            "estimate_pp": _r(point[k] * 100),
            "ci95_pp": [_r(low[k] * 100), _r(high[k] * 100)],
        }
        for k, outcome in enumerate(OUTCOMES)
    }


def _group_section(
    cube: np.ndarray, draws: np.ndarray, plants: tuple[str, ...] = PLANTS
) -> dict[str, Any]:
    """Equal-weight group means, contrasts and paired intervals for one group.

    ``cube`` has shape (seed, scenario, plant, guard, escape, outcome) and is complete in every
    plant of ``plants``, so the mean over scenarios per seed block followed by the mean over seed
    blocks gives every scenario equal weight. One bootstrap draw resamples whole seed blocks,
    keeping all scenarios and all eight arms of a sampled seed together. With ``plants`` = P1
    only (amendment 3), the P0 slice is never read and no plant term is computed.

    Returns:
        Arm rates and within-plant contrasts per plant, and the plant contrasts with intervals
        when both plants are present.
    """
    indices = [PLANTS.index(plant) for plant in plants]
    per_seed = cube[:, :, indices].mean(axis=1)
    point = per_seed.mean(axis=0)
    boot = per_seed[draws].mean(axis=1)
    arm_rates = {
        plant: {
            f"G{g}E{e}": _intervals(point[p, g, e], boot[:, p, g, e])
            for g in (0, 1)
            for e in (0, 1)
        }
        for p, plant in enumerate(plants)
    }
    contrasts = {}
    for p, plant in enumerate(plants):
        point_c, boot_c = _within(point, p), _within(boot, p)
        contrasts[plant] = {
            name: _intervals(point_c[name], boot_c[name]) for name in WITHIN_PLANT_CONTRASTS
        }
    section: dict[str, Any] = {
        "plants": list(plants),
        "scenarios": cube.shape[1],
        "seed_blocks": cube.shape[0],
        "arm_counts": _arm_counts(cube, plants),
        "arm_rates_pct": arm_rates,
        "contrasts": contrasts,
    }
    if tuple(plants) == PLANTS:
        point_m, boot_m = _plant_terms(point), _plant_terms(boot)
        section["plant_contrasts"] = {
            name: _intervals(point_m[name], boot_m[name]) for name in PLANT_CONTRASTS
        }
    return section


def _arm_counts(cube: np.ndarray, plants: tuple[str, ...]) -> dict[str, Any]:
    """Episode and outcome counts per plant and arm over a group's cells and seeds.

    Returns:
        Per plant and arm: episodes, collision-free completions (success), time-outs and
        episodes with wall or pedestrian contact.
    """
    out: dict[str, Any] = {}
    for plant in plants:
        p = PLANTS.index(plant)
        out[plant] = {}
        for g in (0, 1):
            for e in (0, 1):
                block = cube[:, :, p, g, e]
                entry = {"episodes": int(block.shape[0] * block.shape[1])}
                for name, outcome in GROUP_COUNTS:
                    entry[name] = int(np.sum(block[..., OUTCOMES.index(outcome)]))
                out[plant][f"G{g}E{e}"] = entry
    return out


def _cube(arms, controller, scenarios, seeds, p0_excluded, pair=PLANTS) -> np.ndarray:
    """Return the outcome cube; slots of the cells excluded from ``pair[0]`` stay NaN.

    ``pair`` names the plants on the plant axis (low, high): (P0, P1) for amendments 2-3,
    (P0r, P1) and (P0, P0r) for amendment 4. The plant terms are always ``pair[1] - pair[0]``.
    """
    cube = np.full((len(seeds), len(scenarios), 2, 2, 2, len(OUTCOMES)), np.nan)
    for p, plant in enumerate(pair):
        for g in (0, 1):
            for e in (0, 1):
                values = arms[(controller, plant, f"G{g}E{e}")].values
                for j, scenario in enumerate(scenarios):
                    if plant == pair[0] and scenario in p0_excluded:
                        continue
                    for i, seed in enumerate(seeds):
                        row = values[(scenario, seed)]
                        cube[i, j, p, g, e] = [row[o] for o in OUTCOMES]
    return cube


def _distribution(values: list[float]) -> dict[str, float] | None:
    if not values:
        return None
    q = np.quantile(np.asarray(values, dtype=float), [0.0, 0.25, 0.5, 0.75, 1.0])
    return {
        "n": len(values),
        "min": _r(q[0]),
        "q25": _r(q[1]),
        "median": _r(q[2]),
        "q75": _r(q[3]),
        "max": _r(q[4]),
        "mean": _r(float(np.mean(values))),
    }


def _mechanism_summary(
    blocks: list[dict[str, Any]], excluded_cells: list[str] | None = None
) -> dict[str, Any]:
    out: dict[str, Any] = {"runs": len(blocks)}
    if excluded_cells:
        out["excluded_cells"] = excluded_cells
    for event, (count_key, first_key) in MECHANISM_EVENTS.items():
        hit = [b for b in blocks if b[count_key] > 0]
        out[event] = {
            "runs_with_event": len(hit),
            "share_of_runs": _r(len(hit) / len(blocks)) if blocks else None,
            "count_distribution": _distribution([b[count_key] for b in hit]),
            "first_step_distribution": _distribution(
                [b[first_key] for b in hit if b[first_key] is not None]
            ),
        }
    return out


def _trajectory_pick(arms, controller, cells, seeds, arm_keys, declared) -> tuple[dict, dict]:
    """Pick the matched trajectory set of one group.

    Returns:
        The public pick (scenario, seed index, spread, each arm's markers) and the private ids
        (seed value and episode id per arm). The pick is the scenario and seed with the largest
        range of collision-free completion across the arms (ties: lowest scenario ID, then lowest
        seed); its seed index is the position in ``declared``.
    """
    best: tuple[float, str, int] | None = None
    for scenario in sorted(cells):
        for seed in seeds:
            values = [
                arms[(controller, p, a)].values[(scenario, seed)]["collision_free_completion"]
                for p, a in arm_keys
            ]
            spread = max(values) - min(values)
            if best is None or spread > best[0]:
                best = (spread, scenario, seed)
    spread, scenario, seed = cast("tuple[float, str, int]", best)
    markers, episode_ids = {}, {}
    for plant, arm in arm_keys:
        data = arms[(controller, plant, arm)]
        row, block = data.rows[(scenario, seed)], data.mechanism[(scenario, seed)]
        episode_ids[f"{plant}_{arm}"] = row.get("episode_id")
        markers[f"{plant}_{arm}"] = {
            "collision_free_completion": bool(
                data.values[(scenario, seed)]["collision_free_completion"]
            ),
            "termination_reason": row.get("termination_reason"),
            "steps": row.get("steps"),
            "guard_first_step": block["guard_first_step"],
            "braking_first_step": block["braking_first_step"],
            "escape_first_step": block["escape_first_step"],
        }
    public = {
        "scenario_id": scenario,
        "seed_index": declared.index(seed),
        "spread": _r(spread),
        "arms": markers,
    }
    private = {"scenario_id": scenario, "seed": seed, "episode_ids": episode_ids}
    return public, private


def _infeasible_plant_contrasts(design: Design, cells: list[str]) -> dict[str, Any]:
    """Amendment 3: the plant contrast of a group with P0-excluded cells is not estimable.

    Returns:
        The status, the excluded cells, the cells that run in both plants and the basis.
    """
    excluded = sorted(set(cells) & set(design.p0_excluded))
    return {
        "status": "structurally_infeasible",
        "excluded_from_P0": excluded,
        "cells_in_both_plants": sorted(set(cells) - set(excluded)),
        "basis": "amendment 3: these cells fail the route-clearance preflight with the 1.0 m "
        "legacy radius and have no P0 episodes; the group is read under P1 only, and the P0 "
        "rows of its remaining cells are descriptive (see cells).",
    }


def _cell_rates(cube: np.ndarray, j: int, p: int, arm: str) -> dict[str, float]:
    guard, escape = int(arm[1]), int(arm[3])
    rates = cube[:, j, p, guard, escape].mean(axis=0) * 100
    names = (
        ("collision_free_completion_pct", "collision_free_completion"),
        ("any_collision_pct", "any_collision"),
        ("wall_contact_pct", "wall_contact_share"),
        ("pedestrian_contact_pct", "pedestrian_contact_share"),
        ("timeout_pct", "timeout"),
    )
    return {key: _r(rates[OUTCOMES.index(outcome)]) for key, outcome in names}


def _controller_section(
    arms, controller, design, scenarios, seeds, draws, declared
) -> dict[str, Any]:
    excluded = set(design.p0_excluded)
    cube = _cube(arms, controller, scenarios, seeds, excluded)
    index = {s: j for j, s in enumerate(scenarios)}
    groups = {}
    for name, cells in design.groups.items():
        plants = design.plants_of(name)
        groups[name] = _group_section(cube[:, [index[c] for c in cells]], draws, plants)
        if plants != PLANTS:
            groups[name]["plant_contrasts"] = _infeasible_plant_contrasts(design, cells)
    primary = design.primary_metric
    moderation = design.moderation_outcome

    def entry(group: str, plant: str, metric: str) -> dict[str, Any]:
        return groups[group]["contrasts"][plant]["guard_main"][metric]

    def m_entry(group: str, metric: str) -> dict[str, Any]:
        return groups[group]["plant_contrasts"]["guard_main_plant_moderation"][metric]

    readings = {
        "guard_primary_P1": directional_reading(
            {g: entry(g, "P1", primary) for g in CONFINEMENT_GROUPS},
            control_estimate_pp=entry(CONTROL_GROUP, "P1", primary)["estimate_pp"],
        ),
        "guard_width_scaled_P1": directional_reading(
            {WIDTH_GROUP: entry(WIDTH_GROUP, "P1", primary)},
            control_estimate_pp=entry(CONTROL_GROUP, "P1", primary)["estimate_pp"],
        ),
        f"plant_moderation_{moderation}": directional_reading(
            {g: m_entry(g, moderation) for g in CONFINEMENT_GROUPS},
            control_estimate_pp=m_entry(CONTROL_GROUP, moderation)["estimate_pp"],
        ),
    }
    readings["guard_primary_P1"].update(contrast="guard_main", outcome=primary, plant="P1")
    readings["guard_width_scaled_P1"].update(contrast="guard_main", outcome=primary, plant="P1")
    readings[f"plant_moderation_{moderation}"].update(
        contrast="guard_main_plant_moderation", outcome=moderation, plant="P1 - P0"
    )
    grouped = {c for cells in design.groups.values() for c in cells}
    mech_groups = {**design.groups, "additional_scenarios": sorted(set(scenarios) - grouped)}
    mechanism = {
        plant: {
            arm: {
                group: _mechanism_summary(
                    [
                        arms[(controller, plant, arm)].mechanism[(s, seed)]
                        for s in cells
                        if plant == "P1" or s not in excluded
                        for seed in seeds
                    ],
                    sorted(set(cells) & excluded) if plant == "P0" else None,
                )
                for group, cells in mech_groups.items()
            }
            for arm in ARMS
        }
        for plant in PLANTS
    }
    infeasible_cell = {
        "status": "structurally_infeasible",
        "basis": "amendment 3: excluded from P0 (route-clearance preflight); no P0 episodes.",
    }
    cells = {
        scenario: {
            plant: (
                dict(infeasible_cell)
                if plant == "P0" and scenario in excluded
                else {arm: _cell_rates(cube, j, p, arm) for arm in ARMS}
            )
            for p, plant in enumerate(PLANTS)
        }
        for j, scenario in enumerate(scenarios)
    }
    four = [("P1", arm) for arm in ARMS]
    eight = [(plant, arm) for plant in PLANTS for arm in ARMS]
    # Amendment 3: the eight-arm set comes from the group's cells that run in both plants.
    trajectories: dict[str, Any] = {}
    private: dict[str, Any] = {}
    for group, cells_ in design.groups.items():
        both = [c for c in cells_ if c not in excluded]
        picks = {
            "four_arm_P1": _trajectory_pick(arms, controller, cells_, seeds, four, declared),
            "eight_arm": _trajectory_pick(arms, controller, both, seeds, eight, declared),
        }
        trajectories[group] = {name: pick[0] for name, pick in picks.items()}
        private[group] = {name: pick[1] for name, pick in picks.items()}
    additional = mech_groups["additional_scenarios"]
    additional_counts = (
        _arm_counts(cube[:, [index[c] for c in additional]], ("P1",)) if additional else None
    )
    if additional_counts is not None:
        p0_cells = [c for c in additional if c not in excluded]
        if p0_cells:
            additional_counts.update(_arm_counts(cube[:, [index[c] for c in p0_cells]], ("P0",)))
    if any(key[:2] == (controller, RADIUS_PLANT) for key in arms):
        radius, radius_readings = _radius_section(
            arms, controller, design, scenarios, seeds, draws, groups
        )
        readings.update(radius_readings)
    else:
        radius = None
    return {
        "status": dict(design.status),
        "readings": readings,
        **({"radius": radius} if radius is not None else {}),
        "groups": groups,
        "cells": cells,
        "mechanism": mechanism,
        "additional_scenarios_counts": additional_counts,
        "trajectories": trajectories,
        "_private_trajectory_ids": private,
    }


def _relabel(section: dict[str, Any]) -> dict[str, Any]:
    """Name the low plant of a (P0r, P1) group section P0r and its terms after the radius.

    Returns:
        The section with ``P0`` keys renamed to ``P0r`` and the plant terms renamed.
    """
    out = dict(section)
    out["plants"] = [RADIUS_PLANT if p == "P0" else p for p in section["plants"]]
    for key in ("arm_counts", "arm_rates_pct", "contrasts"):
        out[key] = {RADIUS_PLANT if p == "P0" else p: v for p, v in section[key].items()}
    out["plant_contrasts"] = {
        RADIUS_CONTRASTS[name]: value for name, value in section["plant_contrasts"].items()
    }
    return out


def _radius_section(arms, controller, design, scenarios, seeds, draws, groups):
    """Amendment 4: P0r against P1 and against P0 on the same seed-block draws.

    Returns:
        The descriptive P0r section (group terms, cells, mechanism, counts) and the two
        registered readings, ``radius_moderation`` and ``radius_share``.
    """
    excluded = set(design.p0r_excluded)
    index = {s: j for j, s in enumerate(scenarios)}
    vs_p1 = _cube(arms, controller, scenarios, seeds, excluded, pair=(RADIUS_PLANT, "P1"))
    outcome = design.radius_outcome
    sections: dict[str, Any] = {}
    remainder: dict[str, Any] = {}
    for name, cells in design.groups.items():
        if set(cells) & excluded:
            sections[name] = {
                "status": "structurally_infeasible",
                "excluded_from_P0r": sorted(set(cells) & excluded),
                "basis": "amendment 4: these cells fail the route-clearance or start-clearance "
                "check with the 1.0 m radius; the group is read under P1 only.",
            }
            continue
        columns = [index[c] for c in cells]
        sections[name] = _relabel(_group_section(vs_p1[:, columns], draws))
        if name in design.moderation_groups:
            # D = Gamma_P0r - Gamma_P0, the moderation the radius alone leaves to the rest.
            vs_p0 = _cube(arms, controller, cells, seeds, set(), pair=("P0", RADIUS_PLANT))
            remainder[name] = _group_section(vs_p0, draws)["plant_contrasts"][
                "guard_main_plant_moderation"
            ][outcome]

    def m_r(group: str) -> dict[str, Any]:
        return sections[group]["plant_contrasts"]["guard_main_radius_moderation"][outcome]

    def m(group: str) -> dict[str, Any]:
        return groups[group]["plant_contrasts"]["guard_main_plant_moderation"][outcome]

    moderation = directional_reading(
        {g: m_r(g) for g in CONFINEMENT_GROUPS},
        control_estimate_pp=m_r(CONTROL_GROUP)["estimate_pp"],
    )
    moderation.update(contrast="guard_main_radius_moderation", outcome=outcome, plant="P1 - P0r")
    checks = {}
    for g in CONFINEMENT_GROUPS:
        status = radius_share_status(m(g), m_r(g), remainder[g])
        checks[g] = {
            "status": status,
            "plant_moderation": m(g),
            "radius_moderation": m_r(g),
            # Descriptive: M_r / M, only where M qualifies positive (|M| >= 5).
            "share_point": None
            if status == "no_plant_moderation"
            else _r(m_r(g)["estimate_pp"] / m(g)["estimate_pp"]),
        }
    share = {
        "reading": combine_radius_share({g: c["status"] for g, c in checks.items()}),
        "partial_limit": None,
        "contrast": "radius_share_remainder",
        "remainder": "D = M - M_r = guard main effect under P0r minus under P0",
        "outcome": outcome,
        "plant": "P0r - P0",
        "threshold_pp": THRESHOLD_PP,
        "equivalence_range_pp": [-THRESHOLD_PP, THRESHOLD_PP],
        "rule_order": ["no_plant_moderation", *RADIUS_SHARE_GROUP_STATUSES[1:]],
        "control_estimate_pp": remainder[CONTROL_GROUP]["estimate_pp"],
        "groups": {g: remainder[g] for g in CONFINEMENT_GROUPS},
        "group_checks": checks,
    }
    readings = {f"radius_moderation_{outcome}": moderation, f"radius_share_{outcome}": share}
    infeasible_cell = {
        "status": "structurally_infeasible",
        "basis": "amendment 4: excluded from P0r; no P0r episodes.",
    }
    cells = {
        scenario: dict(infeasible_cell)
        if scenario in excluded
        else {arm: _cell_rates(vs_p1, j, 0, arm) for arm in ARMS}
        for j, scenario in enumerate(scenarios)
    }
    grouped = {c for cells_ in design.groups.values() for c in cells_}
    mech_groups = {**design.groups, "additional_scenarios": sorted(set(scenarios) - grouped)}
    mechanism = {
        arm: {
            group: _mechanism_summary(
                [
                    arms[(controller, RADIUS_PLANT, arm)].mechanism[(s, seed)]
                    for s in cells_
                    if s not in excluded
                    for seed in seeds
                ],
                sorted(set(cells_) & excluded),
            )
            for group, cells_ in mech_groups.items()
        }
        for arm in ARMS
    }
    counted = {
        group: {RADIUS_PLANT: s["arm_counts"][RADIUS_PLANT]}
        for group, s in sections.items()
        if "arm_counts" in s
    }
    run = [c for c in mech_groups["additional_scenarios"] if c not in excluded]
    if run:
        extra = _arm_counts(vs_p1[:, [index[c] for c in run]], ("P0",))
        counted["additional_scenarios"] = {RADIUS_PLANT: extra["P0"]}
    radius = {
        "plant": RADIUS_PLANT,
        "excluded_scenarios": sorted(excluded),
        "groups": sections,
        "arm_counts": counted,
        "cells": cells,
        "mechanism": mechanism,
    }
    return radius, readings


def analyze(
    manifest_path: Path,
    *,
    bootstrap_seed: int | None = None,
    seed_set_file: Path | None = None,
    seed_set: str = EVALUATION_SEED_SET,
    repo_root: Path = _REPO_ROOT,
    expected_commit: str | None = None,
) -> dict[str, Any]:
    """Run the full pre-declared RQ3 analysis.

    Returns:
        The public JSON-ready result (no seed values, no episode ids).
    """
    return analyze_with_private(
        manifest_path,
        bootstrap_seed=bootstrap_seed,
        seed_set_file=seed_set_file,
        seed_set=seed_set,
        repo_root=repo_root,
        expected_commit=expected_commit,
    )[0]


def analyze_with_private(
    manifest_path: Path,
    *,
    bootstrap_seed: int | None = None,
    seed_set_file: Path | None = None,
    seed_set: str = EVALUATION_SEED_SET,
    repo_root: Path = _REPO_ROOT,
    expected_commit: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run the analysis and split off the trajectory ids that must stay private.

    Give exactly one seed source: ``seed_set_file`` (evaluation seeds, amendment 4) or
    ``bootstrap_seed`` (a development seed); see :func:`resolve_bootstrap_seed`.

    Returns:
        The public result and the private trajectory selection (seed values, episode ids).
    """
    design = load_design(repo_root)
    arms, manifest_sha = load_arms(manifest_path, design, expected_commit=expected_commit)
    # P1 arms hold every slot; P0 arms lack the cells amendment 3 excludes.
    keys = set().union(*(set(a.rows) for a in arms.values()))
    scenarios = sorted({s for s, _ in keys})
    seeds = sorted({seed for _, seed in keys})
    # Public outputs name a seed by its position in this list, never by its value.
    declared = declared_seeds(manifest_path, arms)
    seed_value, seed_provenance = resolve_bootstrap_seed(
        bootstrap_seed, seed_set_file, seed_set, set(seeds)
    )
    rng = np.random.default_rng(seed_value)
    draws = rng.integers(0, len(seeds), size=(BOOTSTRAP_DRAWS, len(seeds)))
    controllers = [c for c in design.controllers if any(k[0] == c for k in arms)]
    grouped = {c for cells in design.groups.values() for c in cells}
    # Deferred import: the comparison module reads this module's reading rules (#6455 cycle guard).
    from robot_sf.benchmark import rq3_v0_2_0_comparison as _comparison  # noqa: PLC0415

    # An altered or incomplete 0.0.8 packet refuses before any estimate is computed.
    reference = _comparison.load_reference(repo_root)
    sections = {
        c: _controller_section(arms, c, design, scenarios, seeds, draws, declared)
        for c in controllers
    }
    private = {
        "schema_version": SCHEMA_VERSION,
        "warning": "PRIVATE: seed values and episode ids of the trajectory picks; do not publish.",
        "arms_manifest_sha256": manifest_sha,
        "bootstrap_seed": seed_value,
        "controllers": {c: s.pop("_private_trajectory_ids") for c, s in sections.items()},
    }
    public = {
        "schema_version": SCHEMA_VERSION,
        "spec_sources_sha256": design.sources,
        "inputs": {
            "arms_manifest_sha256": manifest_sha,
            "expected_commit": expected_commit,
            "arms": [
                {
                    "controller": a.controller,
                    "plant": a.plant,
                    "arm": a.arm,
                    "file": a.source,
                    "sha256": a.sha256,
                    "rows": len(a.rows),
                }
                for a in arms.values()
            ],
        },
        "design": {
            "controllers": controllers,
            "plants": list(PLANTS),
            "arms": list(ARMS),
            "scenarios": len(scenarios),
            "seed_blocks": len(seeds),
            "seed_index_basis": "declared seed list of the arms manifest"
            if (yaml.safe_load(manifest_path.read_text(encoding="utf-8")) or {}).get("seeds")
            is not None
            else "sorted seeds of the input rows",
            "groups": design.groups,
            "additional_scenarios": sorted(set(scenarios) - grouped),
            "p0_excluded_scenarios": list(design.p0_excluded),
            "radius_plant": {
                "plant": RADIUS_PLANT,
                "present": any(a.plant == RADIUS_PLANT for a in arms.values()),
                "excluded_scenarios": list(design.p0r_excluded),
            },
            "moderation_groups": list(design.moderation_groups),
            "group_plants": {group: list(design.plants_of(group)) for group in design.groups},
            "outcomes": list(OUTCOMES),
            "unit": "percentage points",
        },
        "statistics": {
            "estimator": "equal weight per scenario within a group",
            "resample": "whole seed blocks; all scenarios and all eight arms of a sampled seed "
            "stay together; the same draws serve every contrast and controller",
            "bootstrap_draws": BOOTSTRAP_DRAWS,
            "confidence": CONFIDENCE,
            "interval": "pointwise percentile",
            **seed_provenance,
            "threshold_pp": THRESHOLD_PP,
            "equivalence_range_pp": [-THRESHOLD_PP, THRESHOLD_PP],
        },
        "amendment_silent": [dict(note) for note in AMENDMENT_SILENT],
        "not_computed": [dict(note) for note in NOT_COMPUTED],
        "private_outputs": {
            "trajectory_ids": PRIVATE_SELECTION_FILE,
            "note": "Seed values and episode ids of the trajectory picks are written only to "
            "this file in the private directory; public outputs give the seed index.",
        },
        "controllers": sections,
    }
    public["comparison_with_0_0_8"] = _comparison.compare(public, reference)
    return public, private


# ---------------------------------------------------------------- outputs


def _fmt(entry: dict[str, Any]) -> str:
    low, high = entry["ci95_pp"]
    return f"{entry['estimate_pp']:+.1f} [{low:+.1f}, {high:+.1f}]"


def render_markdown(result: dict[str, Any]) -> str:
    """Return the deterministic Markdown summary of one analysis result."""
    stats = result["statistics"]
    lines = [
        "# 0.2.0 RQ3 guard x escape x plant analysis",
        "",
        f"Schema `{result['schema_version']}`. Seed blocks: {result['design']['seed_blocks']}; "
        f"scenarios: {result['design']['scenarios']}; bootstrap: {stats['bootstrap_draws']} "
        f"paired seed-block draws, {int(stats['confidence'] * 100)} % percentile intervals. "
        "Values in percentage points, estimate [95 % interval].",
        "",
    ]
    for controller, section in result["controllers"].items():
        lines += [f"## `{controller}`", "", "### Readings", ""]
        lines += [
            "| Reading | Result | Partial limit | Groups | Control |",
            "|---|---|---|---|---|",
        ]
        for name, reading in section["readings"].items():
            # radius_share lists the remainder D = M - M_r per group (amendment 4).
            mark = "D: " if reading.get("contrast") == "radius_share_remainder" else ""
            groups = "; ".join(f"{g}: {mark}{_fmt(c)}" for g, c in reading["groups"].items())
            lines.append(
                f"| `{name}` | **{reading['reading']}** | {reading['partial_limit'] or '-'} | "
                f"{groups} | {mark}{reading['control_estimate_pp']:+.1f} |"
            )
        lines += [
            "",
            "### Guard main effect and plant moderation",
            "",
            "| Group | Outcome | Guard P1 | Guard P0 | M = P1 - P0 |",
            "|---|---|---|---|---|",
        ]
        infeasible = {}
        for group, data in section["groups"].items():
            if data["plant_contrasts"].get("status") == "structurally_infeasible":
                infeasible[group] = data["plant_contrasts"]
            for outcome in ("collision_free_completion", "wall_contact_share"):
                p1 = _fmt(data["contrasts"]["P1"]["guard_main"][outcome])
                if group in infeasible:
                    p0 = m = "structurally infeasible"
                else:
                    p0 = _fmt(data["contrasts"]["P0"]["guard_main"][outcome])
                    m = _fmt(data["plant_contrasts"]["guard_main_plant_moderation"][outcome])
                lines.append(f"| {group} | {outcome} | {p1} | {p0} | {m} |")
        for group, note in infeasible.items():
            lines += [
                "",
                f"`{group}` under P0 is structurally infeasible (amendment 3): "
                + ", ".join(f"`{c}`" for c in note["excluded_from_P0"])
                + " have no P0 episodes. Its guard reading is under P1; the P0 rows of "
                + ", ".join(f"`{c}`" for c in note["cells_in_both_plants"])
                + " are descriptive (cell rates in `rq3_analysis.json`).",
            ]
        other = sorted(
            set(result["design"]["p0_excluded_scenarios"])
            - {c for note in infeasible.values() for c in note["excluded_from_P0"]}
        )
        if other:
            lines += [
                "",
                "Also excluded from P0 by amendment 3 and reported under P1 only: "
                + ", ".join(f"`{c}`" for c in other)
                + ".",
            ]
        lines += _ceiling_lines(section)
        lines += _count_lines(section)
        lines += _radius_lines(section)
        lines += [
            "",
            "Every other contrast, arm rate, cell rate, mechanism statistic and trajectory pick "
            "is descriptive and listed in `rq3_analysis.json`.",
            "",
        ]
    if "comparison_with_0_0_8" in result:
        from robot_sf.benchmark import rq3_v0_2_0_comparison as _comparison  # noqa: PLC0415

        lines += _comparison.render_markdown(result["comparison_with_0_0_8"])
    lines += ["## Amendments silent", ""]
    lines += [f"- **{note['topic']}**: {note['note']}" for note in result["amendment_silent"]]
    lines += ["", "## Not computed here", ""]
    lines += [f"- **{note['topic']}**: {note['note']}" for note in result["not_computed"]]
    return "\n".join(lines) + "\n"


def _guard_arm_success(group: dict[str, Any], plant: str) -> tuple[float, float]:
    """Return the collision-free completion (percent) of the guard-off and guard-on arms."""
    rates = group["arm_rates_pct"][plant]

    def pct(arm: str) -> float:
        return rates[arm]["collision_free_completion"]["estimate_pp"]

    return (pct("G0E0") + pct("G0E1")) / 2, (pct("G1E0") + pct("G1E1")) / 2


def _radius_lines(section: dict[str, Any]) -> list[str]:
    """Amendment 4: the P0r guard terms, the radius share per group and the P0r counts.

    Returns:
        No lines without P0r arms; otherwise a table per confinement group and a count table.
    """
    radius = section.get("radius")
    if radius is None:
        return []
    share = next(r for n, r in section["readings"].items() if n.startswith("radius_share_"))
    lines = [
        "",
        "### Radius-only plant P0r",
        "",
        f"P0r is P1 with the 1.0 m legacy robot radius (amendment 4). Radius share: "
        f"**{share['reading']}**. M = guard effect P1 - P0, M_r = P1 - P0r, "
        "D = M - M_r = P0r - P0, on " + share["outcome"] + ".",
        "",
        "| Group | M | M_r | D | M_r / M | Status |",
        "|---|---|---|---|---|---|",
    ]
    for group, check in share["group_checks"].items():
        ratio = "-" if check["share_point"] is None else f"{check['share_point']:.2f}"
        lines.append(
            f"| {group} | {_fmt(check['plant_moderation'])} | "
            f"{_fmt(check['radius_moderation'])} | {_fmt(share['groups'][group])} | {ratio} | "
            f"{check['status']} |"
        )
    lines += [
        "",
        "| Group | Arm | Episodes | Success | Timeout | Wall contact | Pedestrian contact |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for group, by_plant in radius["arm_counts"].items():
        for arm, c in by_plant[RADIUS_PLANT].items():
            lines.append(
                f"| {group} | {arm} | {c['episodes']} | {c['success']} | {c['timeout']} | "
                f"{c['wall_contact']} | {c['pedestrian_contact']} |"
            )
    lines += [
        "",
        "Excluded from P0r (amendment 4): "
        + ", ".join(f"`{c}`" for c in radius["excluded_scenarios"])
        + ".",
    ]
    return lines


def _ceiling_lines(section: dict[str, Any]) -> list[str]:
    """Name each negligible reading whose groups sit at the success ceiling (review 3).

    Returns:
        One line per negligible reading with at least one group where both guard arms (escape
        pooled) reach ``CEILING_PCT`` collision-free completion in every plant the reading uses.
    """
    lines = []
    for name, reading in section["readings"].items():
        if reading["reading"] != "negligible":
            continue
        plants = ("P1",) if reading["plant"] == "P1" else PLANTS
        if reading["plant"] == f"P1 - {RADIUS_PLANT}":
            plants = ("P1", RADIUS_PLANT)

        def source(group: str, plant: str) -> dict[str, Any]:
            if plant == RADIUS_PLANT:
                return section["radius"]["groups"][group]
            return section["groups"][group]

        at_ceiling = [
            group
            for group in reading["groups"]
            if all(
                min(_guard_arm_success(source(group, plant), plant)) >= CEILING_PCT
                for plant in plants
            )
        ]
        if at_ceiling:
            lines += [
                "",
                f"Ceiling: `{name}` is negligible, and in {', '.join(at_ceiling)} both guard arms "
                f"reach at least {CEILING_PCT:g} % collision-free completion under "
                f"{' and '.join(plants)}. So close to full success, the contrast has little room to "
                "show an effect there.",
            ]
    return lines


def _count_lines(section: dict[str, Any]) -> list[str]:
    """Outcome counts and mechanism statistics per group, plant and arm (review 3).

    Returns:
        A Markdown table: episodes, collision-free completions (success), time-outs, episodes
        with wall and with pedestrian contact, and runs with a guard veto or an escape.
    """
    lines = [
        "",
        "### Outcome counts and mechanism",
        "",
        "Episode counts per group, plant and arm. Success is collision-free completion; wall and "
        "pedestrian contact count episodes with at least one such contact. Guard veto and escape "
        "runs count episodes in which the mechanism acted at least once. Additional scenarios "
        "belong to no registered group and are reported separately, without a contrast.",
        "",
        "| Group | Plant | Arm | Episodes | Success | Timeout | Wall contact | "
        "Pedestrian contact | Guard veto runs | Escape runs |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    counted = {name: group["arm_counts"] for name, group in section["groups"].items()}
    if section.get("additional_scenarios_counts"):
        counted["additional_scenarios"] = section["additional_scenarios_counts"]
    for group, by_plant in counted.items():
        for plant in PLANTS:
            for arm, c in (by_plant.get(plant) or {}).items():
                mech = section["mechanism"][plant][arm][group]
                lines.append(
                    f"| {group} | {plant} | {arm} | {c['episodes']} | {c['success']} | "
                    f"{c['timeout']} | {c['wall_contact']} | {c['pedestrian_contact']} | "
                    f"{mech['guard_veto']['runs_with_event']} | "
                    f"{mech['escape']['runs_with_event']} |"
                )
    return lines


def default_private_dir(output_dir: Path) -> Path:
    """Return the private directory beside, never inside, the public output directory."""
    return output_dir.parent / f"{output_dir.name}_private"


def write_outputs(
    result: dict[str, Any],
    output_dir: Path,
    private: dict[str, Any] | None = None,
    private_dir: Path | None = None,
) -> None:
    """Write the public ``rq3_analysis.json`` and ``rq3_summary.md``.

    With ``private``, also write ``PRIVATE_SELECTION_FILE`` to ``private_dir`` (default: the
    sibling ``<output-dir>_private``).
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "rq3_analysis.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    (output_dir / "rq3_summary.md").write_text(render_markdown(result), encoding="utf-8")
    if private is not None:
        target = private_dir or default_private_dir(output_dir)
        target.mkdir(parents=True, exist_ok=True)
        (target / PRIVATE_SELECTION_FILE).write_text(
            json.dumps(private, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )


def main(argv: list[str] | None = None) -> int:
    """CLI entry point.

    Returns:
        0 when the analysis is written, 2 when it is refused.
    """
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        epilog="Needs the registered 0.0.8 reference file and its three packets under "
        "--repo-root; a missing or altered packet refuses the run (exit 2).",
    )
    parser.add_argument("--arms-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--seed-set-file",
        type=Path,
        default=None,
        help="Seed-set YAML holding the evaluation seeds; the bootstrap seed is the first entry "
        "of --seed-set (amendment 4). The public output records a label and the list's SHA-256.",
    )
    parser.add_argument(
        "--seed-set",
        default=EVALUATION_SEED_SET,
        help=f"Name of the seed list in --seed-set-file (default: {EVALUATION_SEED_SET}).",
    )
    parser.add_argument(
        "--bootstrap-seed",
        type=int,
        default=None,
        help="Development seed only; its value is published. Refused together with "
        "--seed-set-file.",
    )
    parser.add_argument(
        "--private-dir",
        type=Path,
        default=None,
        help="Directory for the private trajectory ids (default: <output-dir>_private).",
    )
    parser.add_argument("--expected-commit", default=None)
    parser.add_argument("--repo-root", type=Path, default=_REPO_ROOT)
    args = parser.parse_args(argv)
    try:
        result, private = analyze_with_private(
            args.arms_manifest,
            bootstrap_seed=args.bootstrap_seed,
            seed_set_file=args.seed_set_file,
            seed_set=args.seed_set,
            repo_root=args.repo_root,
            expected_commit=args.expected_commit,
        )
    except RQ3AnalysisRefused as refused:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        payload = {"schema_version": SCHEMA_VERSION, "blockers": refused.blockers}
        (args.output_dir / "refusal.json").write_text(
            json.dumps(payload, indent=2) + "\n", encoding="utf-8"
        )
        sys.stderr.write(f"{refused}\n")
        return 2
    write_outputs(result, args.output_dir, private, args.private_dir)
    return 0
