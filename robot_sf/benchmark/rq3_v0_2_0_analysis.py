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
- ``configs/benchmarks/releases/benchmark_data_release_0_2_0_rq3_ablation_bindings.yaml``:
  controllers, groups and the status (directional or descriptive) of each contrast.

Input: an arms manifest (JSON or YAML) listing one episode JSONL per controller, plant and arm,
as the campaign runner writes them. Output: ``rq3_analysis.json`` (every number) and
``rq3_summary.md``. Where the amendments are silent, the choice made here is listed under
``amendment_silent`` in the output. The analysis refuses (exit 2, ``refusal.json``) on an
incomplete or duplicated pairing, a missing arm, an unreadable outcome or a hybrid row whose
mechanism block is ``null``. Refusals never print seed values.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

SCHEMA_VERSION = "rq3-v0.2.0-analysis.v1"
BINDINGS_PATH = Path(
    "configs/benchmarks/releases/benchmark_data_release_0_2_0_rq3_ablation_bindings.yaml"
)
AMENDMENT_PATHS = (
    Path("docs/benchmark/release_0_2_0_rq3_controls_amendment.md"),
    Path("docs/benchmark/release_0_2_0_rq3_amendment_2.md"),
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

AMENDMENT_SILENT = (
    {
        "topic": "bootstrap_seed",
        "note": "The amendments fix 10,000 draws and 95 % percentile intervals but no generator "
        "seed. The caller passes --bootstrap-seed; it is recorded under statistics.",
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
        "topic": "rounding",
        "note": "Estimates and interval ends are rounded to 1e-9 percentage points before the "
        "readings are applied.",
    },
)

# Outputs the amendments ask for that this analyzer does not produce.
NOT_COMPUTED = (
    {
        "topic": "comparison_with_0_0_8",
        "note": "Amendment 1 asks to compare 0.2.0 results with the 0.0.8 evaluation. That needs "
        "the 0.0.8 packet and is not computed here.",
    },
    {
        "topic": "trajectory_rendering",
        "note": "The analyzer selects the matched trajectory sets and records first guard, "
        "braking and escape steps and termination per arm; drawing the trajectories is a "
        "separate step.",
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
    sources = {
        str(BINDINGS_PATH): _sha256(bindings_path),
        str(bindings["groups"]["primary_source"]): _sha256(primary_path),
    }
    for amendment in AMENDMENT_PATHS:
        sources[str(amendment)] = _sha256(repo_root / amendment)
    return Design(
        groups=groups,
        controllers=[str(c["main_planner_key"]) for c in bindings["controllers"]],
        primary_metric=str(bindings["analysis"]["primary_metric"]),
        moderation_outcome=str(plant_analysis["moderation_outcome"]),
        status={str(k): str(v) for k, v in status.items()},
        sources=sources,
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
    """Check that every arm holds the same slots and that every group cell ran.

    Returns:
        One blocker per incomplete arm or missing group cell (no seed values).
    """
    blockers: list[dict[str, Any]] = []
    union = set().union(*(set(a.rows) for a in arms.values()))
    for key, data in arms.items():
        missing = len(union - set(data.rows))
        if missing:
            blockers.append(
                _blocker(
                    "incomplete_pairing",
                    controller=key[0],
                    plant=key[1],
                    arm=key[2],
                    missing_slots=missing,
                    detail="Every arm of every controller must hold the same scenario and seed "
                    "slots; an incomplete pairing prevents a confirmatory reading (amendment 1).",
                )
            )
    scenarios = {s for s, _ in union}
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
        if key[1] not in PLANTS or key[2] not in ARMS:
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
    blockers += [
        _blocker("missing_arm", controller=controller, plant=plant, arm=arm)
        for controller in sorted({key[0] for key in arms}, key=design.controllers.index)
        for plant in PLANTS
        for arm in ARMS
        if (controller, plant, arm) not in arms
    ]
    if blockers:
        raise RQ3AnalysisRefused(blockers)
    blockers = _pairing_blockers(arms, design)
    if blockers:
        raise RQ3AnalysisRefused(blockers)
    return arms, _sha256(manifest_path)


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


def _group_section(cube: np.ndarray, draws: np.ndarray) -> dict[str, Any]:
    """Equal-weight group means, contrasts and paired intervals for one group.

    ``cube`` has shape (seed, scenario, plant, guard, escape, outcome) and is complete, so the
    mean over scenarios per seed block followed by the mean over seed blocks gives every scenario
    equal weight. One bootstrap draw resamples whole seed blocks, keeping all scenarios and all
    eight arms of a sampled seed together.

    Returns:
        Arm rates, within-plant contrasts and plant contrasts with intervals.
    """
    per_seed = cube.mean(axis=1)
    point = per_seed.mean(axis=0)
    boot = per_seed[draws].mean(axis=1)
    arm_rates = {
        plant: {
            f"G{g}E{e}": _intervals(point[p, g, e], boot[:, p, g, e])
            for g in (0, 1)
            for e in (0, 1)
        }
        for p, plant in enumerate(PLANTS)
    }
    contrasts = {}
    for p, plant in enumerate(PLANTS):
        point_c, boot_c = _within(point, p), _within(boot, p)
        contrasts[plant] = {
            name: _intervals(point_c[name], boot_c[name]) for name in WITHIN_PLANT_CONTRASTS
        }
    point_m, boot_m = _plant_terms(point), _plant_terms(boot)
    plant_contrasts = {name: _intervals(point_m[name], boot_m[name]) for name in PLANT_CONTRASTS}
    return {
        "scenarios": cube.shape[1],
        "seed_blocks": cube.shape[0],
        "arm_rates_pct": arm_rates,
        "contrasts": contrasts,
        "plant_contrasts": plant_contrasts,
    }


def _cube(arms, controller, scenarios, seeds) -> np.ndarray:
    cube = np.zeros((len(seeds), len(scenarios), 2, 2, 2, len(OUTCOMES)))
    for p, plant in enumerate(PLANTS):
        for g in (0, 1):
            for e in (0, 1):
                values = arms[(controller, plant, f"G{g}E{e}")].values
                for j, scenario in enumerate(scenarios):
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
        "mean": _r(np.mean(values)),
    }


def _mechanism_summary(blocks: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {"runs": len(blocks)}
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


def _trajectory_pick(arms, controller, cells, seeds, arm_keys) -> dict[str, Any]:
    """Pick the matched trajectory set of one group.

    Returns:
        The scenario and seed with the largest range of collision-free completion across the
        arms (ties: lowest scenario ID, then lowest seed) and each arm's markers.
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
    spread, scenario, seed = best
    markers = {}
    for plant, arm in arm_keys:
        data = arms[(controller, plant, arm)]
        row, block = data.rows[(scenario, seed)], data.mechanism[(scenario, seed)]
        markers[f"{plant}_{arm}"] = {
            "episode_id": row.get("episode_id"),
            "collision_free_completion": bool(
                data.values[(scenario, seed)]["collision_free_completion"]
            ),
            "termination_reason": row.get("termination_reason"),
            "steps": row.get("steps"),
            "guard_first_step": block["guard_first_step"],
            "braking_first_step": block["braking_first_step"],
            "escape_first_step": block["escape_first_step"],
        }
    return {"scenario_id": scenario, "seed": seed, "spread": _r(spread), "arms": markers}


def _controller_section(arms, controller, design, scenarios, seeds, draws) -> dict[str, Any]:
    cube = _cube(arms, controller, scenarios, seeds)
    index = {s: j for j, s in enumerate(scenarios)}
    groups = {
        name: _group_section(cube[:, [index[c] for c in cells]], draws)
        for name, cells in design.groups.items()
    }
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
                        for seed in seeds
                    ]
                )
                for group, cells in mech_groups.items()
            }
            for arm in ARMS
        }
        for plant in PLANTS
    }
    cells = {
        scenario: {
            plant: {
                arm: {
                    "collision_free_completion_pct": _r(
                        cube[:, j, p, int(arm[1]), int(arm[3]), 0].mean() * 100
                    ),
                    "any_collision_pct": _r(
                        cube[
                            :, j, p, int(arm[1]), int(arm[3]), OUTCOMES.index("any_collision")
                        ].mean()
                        * 100
                    ),
                }
                for arm in ARMS
            }
            for p, plant in enumerate(PLANTS)
        }
        for j, scenario in enumerate(scenarios)
    }
    four = [("P1", arm) for arm in ARMS]
    eight = [(plant, arm) for plant in PLANTS for arm in ARMS]
    trajectories = {
        group: {
            "four_arm_P1": _trajectory_pick(arms, controller, cells_, seeds, four),
            "eight_arm": _trajectory_pick(arms, controller, cells_, seeds, eight),
        }
        for group, cells_ in design.groups.items()
    }
    return {
        "status": dict(design.status),
        "readings": readings,
        "groups": groups,
        "cells": cells,
        "mechanism": mechanism,
        "trajectories": trajectories,
    }


def analyze(
    manifest_path: Path,
    *,
    bootstrap_seed: int,
    repo_root: Path = _REPO_ROOT,
    expected_commit: str | None = None,
) -> dict[str, Any]:
    """Run the full pre-declared RQ3 analysis.

    Returns:
        The JSON-ready result.
    """
    design = load_design(repo_root)
    arms, manifest_sha = load_arms(manifest_path, design, expected_commit=expected_commit)
    keys = next(iter(arms.values())).rows
    scenarios = sorted({s for s, _ in keys})
    seeds = sorted({seed for _, seed in keys})
    rng = np.random.default_rng(bootstrap_seed)
    draws = rng.integers(0, len(seeds), size=(BOOTSTRAP_DRAWS, len(seeds)))
    controllers = [c for c in design.controllers if any(k[0] == c for k in arms)]
    grouped = {c for cells in design.groups.values() for c in cells}
    return {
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
            "groups": design.groups,
            "additional_scenarios": sorted(set(scenarios) - grouped),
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
            "bootstrap_seed": int(bootstrap_seed),
            "bootstrap_seed_source": "caller (--bootstrap-seed); amendments silent",
            "threshold_pp": THRESHOLD_PP,
            "equivalence_range_pp": [-THRESHOLD_PP, THRESHOLD_PP],
        },
        "amendment_silent": [dict(note) for note in AMENDMENT_SILENT],
        "not_computed": [dict(note) for note in NOT_COMPUTED],
        "controllers": {
            c: _controller_section(arms, c, design, scenarios, seeds, draws) for c in controllers
        },
    }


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
            groups = "; ".join(f"{g}: {_fmt(c)}" for g, c in reading["groups"].items())
            lines.append(
                f"| `{name}` | **{reading['reading']}** | {reading['partial_limit'] or '-'} | "
                f"{groups} | {reading['control_estimate_pp']:+.1f} |"
            )
        lines += [
            "",
            "### Guard main effect and plant moderation",
            "",
            "| Group | Outcome | Guard P1 | Guard P0 | M = P1 - P0 |",
            "|---|---|---|---|---|",
        ]
        for group, data in section["groups"].items():
            for outcome in ("collision_free_completion", "wall_contact_share"):
                lines.append(
                    f"| {group} | {outcome} | "
                    f"{_fmt(data['contrasts']['P1']['guard_main'][outcome])} | "
                    f"{_fmt(data['contrasts']['P0']['guard_main'][outcome])} | "
                    f"{_fmt(data['plant_contrasts']['guard_main_plant_moderation'][outcome])} |"
                )
        lines += [
            "",
            "Every other contrast, arm rate, cell rate, mechanism count and trajectory pick is "
            "descriptive and listed in `rq3_analysis.json`.",
            "",
        ]
    lines += ["## Amendments silent", ""]
    lines += [f"- **{note['topic']}**: {note['note']}" for note in result["amendment_silent"]]
    lines += ["", "## Not computed here", ""]
    lines += [f"- **{note['topic']}**: {note['note']}" for note in result["not_computed"]]
    return "\n".join(lines) + "\n"


def write_outputs(result: dict[str, Any], output_dir: Path) -> None:
    """Write ``rq3_analysis.json`` and ``rq3_summary.md``."""
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "rq3_analysis.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    (output_dir / "rq3_summary.md").write_text(render_markdown(result), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    """CLI entry point.

    Returns:
        0 when the analysis is written, 2 when it is refused.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--arms-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--bootstrap-seed", type=int, required=True)
    parser.add_argument("--expected-commit", default=None)
    parser.add_argument("--repo-root", type=Path, default=_REPO_ROOT)
    args = parser.parse_args(argv)
    try:
        result = analyze(
            args.arms_manifest,
            bootstrap_seed=args.bootstrap_seed,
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
    write_outputs(result, args.output_dir)
    return 0
