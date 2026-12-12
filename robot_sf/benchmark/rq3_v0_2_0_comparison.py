"""Compare the 0.2.0 RQ3 guard x escape result with the published 0.0.8 results (issue #10762).

Amendment 1 (``docs/benchmark/release_0_2_0_rq3_controls_amendment.md``) asks to compare the
0.2.0 results with the corresponding controller from the 0.0.8 evaluation and warns that a
change cannot be attributed to the model alone, because the parameter-setting policy changed
too. Amendment 2 keeps the original static constriction, portal and crowding-control groups
under the 0.2.0 plant (``P1``) as the primary comparison.

The registered input is
``configs/benchmarks/releases/benchmark_data_release_0_2_0_rq3_0_0_8_reference.yaml``. It binds
each controller to the published, checksummed 0.0.8 packets and states the endpoint, effect and
group mapping and what is and is not comparable. The comparison is descriptive: each estimate
gets its amendment-1 class (five-point rule, (-5, +5) equivalence range), the 0.2.0 guard reading
stands next to the same reading applied to each 0.0.8 packet, and the point change between the
releases is shown without an interval, because the two estimates come from independent seed sets
and differ in plant, parameters and world.
"""

from __future__ import annotations

import csv
import hashlib
from pathlib import Path
from typing import Any

import yaml

from robot_sf.benchmark import rq3_v0_2_0_analysis as rq3

REFERENCE_PATH = Path(
    "configs/benchmarks/releases/benchmark_data_release_0_2_0_rq3_0_0_8_reference.yaml"
)
CLASSES = (
    "qualifies_positive",
    "qualifies_negative",
    "negligible",
    "includes_benefit_and_harm",
    "below_threshold",
)
INFERENCE_NOTE = (
    "Descriptive only; no reading changes. The 0.0.8 and 0.2.0 estimates come from independent "
    "seed sets and differ in plant, planner parameters and scenario world, so no paired "
    "difference or interval for the change between releases is computed; delta_pp is the "
    "difference of the two point estimates."
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def classify(entry: dict[str, Any]) -> str:
    """Return the amendment-1 class of one estimate with its 95 % interval.

    Returns:
        ``qualifies_positive`` or ``qualifies_negative`` (at least five points from zero and an
        interval excluding zero), ``negligible`` (interval strictly inside (-5, +5)),
        ``includes_benefit_and_harm`` (interval reaches both -5 and +5) or ``below_threshold``.
    """
    est = float(entry["estimate_pp"])
    low, high = (float(v) for v in entry["ci95_pp"])
    qualified = rq3._qualifies(est, low, high)
    if qualified is not None:
        return f"qualifies_{qualified}"
    if low > -rq3.THRESHOLD_PP and high < rq3.THRESHOLD_PP:
        return "negligible"
    if low <= -rq3.THRESHOLD_PP and high >= rq3.THRESHOLD_PP:
        return "includes_benefit_and_harm"
    return "below_threshold"


def _read_packet(
    repo_root: Path,
    controller: str,
    source: dict[str, Any],
    mapping: dict[str, Any],
    blockers: list[dict[str, Any]],
) -> dict[str, Any] | None:
    path = repo_root / str(source["paired_effects"])
    label = {"controller": controller, "source": str(source["id"])}
    try:
        digest = _sha256(path)
    except OSError:
        blockers.append(rq3._blocker("reference_unreadable", **label))
        return None
    if digest != str(source["sha256"]):
        blockers.append(
            rq3._blocker(
                "reference_digest_mismatch",
                **label,
                detail="The packet differs from the SHA-256 registered in the reference file.",
            )
        )
        return None
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    by_key = {(r["group"], r["endpoint"], r["effect"]): r for r in rows}
    effects: dict[str, dict[str, dict[str, Any]]] = {}
    missing = []
    for group in mapping["groups"]:
        for endpoint, spec in mapping["endpoints"].items():
            for effect, contrast in mapping["effects"].items():
                row = by_key.get((group, endpoint, effect))
                if row is None:
                    missing.append(f"{group}/{endpoint}/{effect}")
                    continue
                effects.setdefault(mapping["groups"][group], {}).setdefault(spec["outcome"], {})[
                    contrast
                ] = {
                    "estimate_pp": rq3._r(float(row["difference"]) * 100),
                    "ci95_pp": [
                        rq3._r(float(row["ci_low"]) * 100),
                        rq3._r(float(row["ci_high"]) * 100),
                    ],
                }
    if missing:
        blockers.append(rq3._blocker("reference_missing_row", **label, rows=sorted(missing)))
        return None
    return {
        "id": str(source["id"]),
        "file": str(source["paired_effects"]),
        "sha256": digest,
        "seed_set": str(source["seed_set"]),
        "seed_blocks": int(source["seed_blocks"]),
        "parameters": str(source["parameters"]),
        "effects": effects,
    }


def load_reference(repo_root: Path = rq3._REPO_ROOT) -> dict[str, Any]:
    """Read the registered 0.0.8 reference and every packet it binds.

    Returns:
        The reference with the packet values in percentage points per controller and source.

    Raises:
        RQ3AnalysisRefused: when a packet is unreadable, altered or lacks a mapped row.
    """
    reference_path = repo_root / REFERENCE_PATH
    spec = yaml.safe_load(reference_path.read_text(encoding="utf-8"))
    group_file = repo_root / str(spec["group_mapping"]["group_file"])
    group_cells = yaml.safe_load(group_file.read_text(encoding="utf-8"))
    mapping = {
        "groups": dict(spec["group_mapping"]["groups"]),
        "endpoints": dict(spec["endpoints"]),
        "effects": dict(spec["effects"]),
    }
    blockers: list[dict[str, Any]] = []
    controllers: dict[str, list[dict[str, Any]]] = {}
    for controller, entry in spec["controllers"].items():
        packets = [
            _read_packet(repo_root, str(controller), source, mapping, blockers)
            for source in entry["sources"]
        ]
        controllers[str(controller)] = [p for p in packets if p is not None]
    if blockers:
        raise rq3.RQ3AnalysisRefused(blockers)
    return {
        "reference_file": str(REFERENCE_PATH),
        "reference_sha256": _sha256(reference_path),
        "evaluation_seed_run": dict(spec["evaluation_seed_run"]),
        "endpoints": mapping["endpoints"],
        "effects": mapping["effects"],
        "group_mapping": dict(spec["group_mapping"]),
        "group_cells": {str(g): [str(c) for c in cells] for g, cells in group_cells.items()},
        "comparability": dict(spec["comparability"]),
        "controllers": controllers,
    }


def reference_guard_reading(source: dict[str, Any]) -> dict[str, Any]:
    """Apply the amendment-1 guard reading to one 0.0.8 packet (success = completion).

    Returns:
        The reading as ``rq3.directional_reading`` gives it.
    """
    effects = source["effects"]

    def guard(group: str) -> dict[str, Any]:
        return effects[group]["collision_free_completion"]["guard_main"]

    return rq3.directional_reading(
        {g: guard(g) for g in rq3.CONFINEMENT_GROUPS},
        control_estimate_pp=guard(rq3.CONTROL_GROUP)["estimate_pp"],
    )


def _side(entry: dict[str, Any]) -> dict[str, Any]:
    return {**entry, "class": classify(entry)}


def compare(result: dict[str, Any], reference: dict[str, Any]) -> dict[str, Any]:
    """Place the 0.2.0 contrasts next to the 0.0.8 packet values for each bound controller.

    Returns:
        The ``comparison_with_0_0_8`` section of ``rq3_analysis.json``.
    """
    definition = {spec["outcome"]: spec for spec in reference["endpoints"].values()}
    controllers: dict[str, Any] = {}
    for controller, section in result["controllers"].items():
        sources = reference["controllers"].get(controller, [])
        rows = []
        for group_0_2_0 in reference["group_mapping"]["groups"].values():
            contrasts = section["groups"][group_0_2_0]["contrasts"]
            for outcome, spec in definition.items():
                for contrast in reference["effects"].values():
                    p1 = _side(contrasts["P1"][contrast][outcome])
                    row: dict[str, Any] = {
                        "group": group_0_2_0,
                        "outcome": outcome,
                        "contrast": contrast,
                        "definition_match": spec["definition_match"],
                        "release_0_2_0_P1": p1,
                        "release_0_2_0_P0_descriptive": _side(contrasts["P0"][contrast][outcome])
                        if "P0" in contrasts
                        else None,
                        "release_0_0_8": [],
                    }
                    for source in sources:
                        old = _side(source["effects"][group_0_2_0][outcome][contrast])
                        row["release_0_0_8"].append(
                            {
                                "source": source["id"],
                                **old,
                                "delta_pp": rq3._r(p1["estimate_pp"] - old["estimate_pp"]),
                                "statement": "same_class"
                                if old["class"] == p1["class"]
                                else "class_changed",
                            }
                        )
                    rows.append(row)
        controllers[controller] = {
            "sources": [
                {k: s[k] for k in ("id", "file", "sha256", "seed_set", "seed_blocks", "parameters")}
                for s in sources
            ],
            "guard_reading": {
                "outcome": "collision_free_completion",
                "release_0_2_0_P1": section["readings"]["guard_primary_P1"]["reading"],
                "release_0_0_8": {s["id"]: reference_guard_reading(s)["reading"] for s in sources},
            },
            "rows": rows,
        }
    return {
        "status": "descriptive",
        "spec": "amendment 1 (comparison with the 0.0.8 evaluation), amendment 2 (primary "
        "groups under P1 stay the primary comparison)",
        "reference_file": reference["reference_file"],
        "reference_sha256": reference["reference_sha256"],
        "evaluation_seed_run": reference["evaluation_seed_run"],
        "group_mapping": reference["group_mapping"]["groups"],
        "groups_without_0_0_8_counterpart": list(
            reference["group_mapping"]["without_0_0_8_counterpart"]
        ),
        "endpoints": reference["endpoints"],
        "classes": list(CLASSES),
        "statements": {
            "same_class": "both releases fall in the same amendment-1 class",
            "class_changed": "the amendment-1 class differs between the releases",
        },
        "inference": INFERENCE_NOTE,
        "comparability": reference["comparability"],
        "controllers": controllers,
    }


def render_markdown(comparison: dict[str, Any]) -> list[str]:
    """Return the Markdown lines of the comparison section."""
    lines = [
        "## Comparison with the published 0.0.8 results",
        "",
        comparison["inference"],
        "",
        f"0.0.8 evaluation-seed run: **{comparison['evaluation_seed_run']['status']}**. "
        + str(comparison["evaluation_seed_run"]["note"]).strip(),
        "",
    ]
    for controller, section in comparison["controllers"].items():
        reading = section["guard_reading"]
        old = ", ".join(f"{k}: **{v}**" for k, v in reading["release_0_0_8"].items()) or "-"
        lines += [
            f"### `{controller}`",
            "",
            f"Guard reading on collision-free completion: 0.2.0 P1 **{reading['release_0_2_0_P1']}**;"
            f" 0.0.8 {old}.",
            "",
            "| Group | Contrast | 0.2.0 P1 | 0.0.8 source | 0.0.8 | Change | Statement |",
            "|---|---|---|---|---|---|---|",
        ]
        for row in section["rows"]:
            if row["outcome"] != "collision_free_completion":
                continue
            p1 = row["release_0_2_0_P1"]
            for old_entry in row["release_0_0_8"]:
                lines.append(
                    f"| {row['group']} | {row['contrast']} | {rq3._fmt(p1)} ({p1['class']}) | "
                    f"{old_entry['source']} | {rq3._fmt(old_entry)} ({old_entry['class']}) | "
                    f"{old_entry['delta_pp']:+.1f} | {old_entry['statement']} |"
                )
        lines.append("")
    lines += [
        "Wall contact, pedestrian contact and time-out rows, and the descriptive P0 column, are in "
        "`rq3_analysis.json`. Groups without a 0.0.8 counterpart: "
        + ", ".join(f"`{g}`" for g in comparison["groups_without_0_0_8_counterpart"])
        + ".",
        "",
        "Not comparable:",
        "",
    ]
    for item in comparison["comparability"]["not_comparable"]:
        lines.append(
            f"- **{item['item']}**: 0.0.8 {item['release_0_0_8']}; 0.2.0 P1 "
            f"{item['release_0_2_0_P1']}."
        )
    lines.append("")
    return lines
