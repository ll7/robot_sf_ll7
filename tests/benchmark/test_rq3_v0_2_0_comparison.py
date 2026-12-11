"""Tests for the 0.2.0 RQ3 comparison with the published 0.0.8 guard x escape results (#10762).

Spec: amendment 1 (docs/benchmark/release_0_2_0_rq3_controls_amendment.md, "Compare the 0.2.0
results with the corresponding controller from the 0.0.8 evaluation") and amendment 2 (the
original groups under the 0.2.0 plant stay the primary comparison with 0.0.8). The registered
input is configs/benchmarks/releases/benchmark_data_release_0_2_0_rq3_0_0_8_reference.yaml.
The 0.0.8 values come from the published packets in docs/context; the 0.2.0 side uses the
synthetic development-seed fixtures of test_rq3_v0_2_0_analysis.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
import yaml

from robot_sf.benchmark import rq3_v0_2_0_analysis as rq3
from robot_sf.benchmark import rq3_v0_2_0_comparison as cmp
from tests.benchmark.test_rq3_v0_2_0_analysis import (
    C_CONT,
    C_STD,
    _guard_helps,
    _run,
    write_inputs,
)

ROOT = Path(__file__).resolve().parents[2]


def _entry(est: float, lo: float, hi: float) -> dict[str, object]:
    return {"estimate_pp": est, "ci95_pp": [lo, hi]}


# ---------------------------------------------------------------- registered input


def test_reference_reads_the_published_packets() -> None:
    """Each bound controller maps to its published 0.0.8 packets; values match the packets."""
    reference = cmp.load_reference(ROOT)
    assert set(reference["controllers"]) == {C_STD, C_CONT}
    assert [s["id"] for s in reference["controllers"][C_STD]] == ["top_hybrid_development"]
    assert [s["id"] for s in reference["controllers"][C_CONT]] == [
        "ablation_development",
        "replication_development",
    ]
    ablation = reference["controllers"][C_CONT][0]
    guard = ablation["effects"]["static_constriction"]["collision_free_completion"]["guard_main"]
    # The packet README shows +46.0 [+42.5, +50.0].
    assert [f"{v:.1f}" for v in (guard["estimate_pp"], *guard["ci95_pp"])] == [
        "46.0",
        "42.5",
        "50.0",
    ]
    assert ablation["seed_set"] == "development"
    assert reference["evaluation_seed_run"]["status"] == "not_public"


def test_reference_groups_are_the_bound_primary_groups() -> None:
    """The 0.0.8 group file is the one the 0.2.0 bindings read, so the mapping is the identity."""
    reference = cmp.load_reference(ROOT)
    design = rq3.load_design(ROOT)
    mapping = reference["group_mapping"]["groups"]
    assert mapping == {g: g for g in ("static_constriction", "portal", "crowding_control")}
    for group in mapping:
        assert reference["group_cells"][group] == design.groups[group]
    assert reference["group_mapping"]["without_0_0_8_counterpart"] == ["width_scaled_confinement"]


def _copy_reference(tmp_path: Path) -> Path:
    reference = yaml.safe_load((ROOT / cmp.REFERENCE_PATH).read_text(encoding="utf-8"))
    paths = {cmp.REFERENCE_PATH, Path(reference["group_mapping"]["group_file"])}
    for entry in reference["controllers"].values():
        paths |= {Path(s["paired_effects"]) for s in entry["sources"]}
    for path in paths:
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / path, tmp_path / path)
    return tmp_path


def test_altered_packet_is_refused(tmp_path: Path) -> None:
    """A packet whose bytes differ from the registered SHA-256 stops the comparison."""
    repo = _copy_reference(tmp_path)
    target = repo / "docs/context/guard_escape_top_hybrid/evidence/paired_effects.csv"
    target.write_text(target.read_text(encoding="utf-8").replace("0.4416", "0.5416", 1))
    with pytest.raises(rq3.RQ3AnalysisRefused) as refused:
        cmp.load_reference(repo)
    assert [b["code"] for b in refused.value.blockers] == ["reference_digest_mismatch"]


def test_packet_without_a_mapped_row_is_refused(tmp_path: Path) -> None:
    """Every mapped group, endpoint and effect must have one row in each packet."""
    repo = _copy_reference(tmp_path)
    target = repo / "docs/context/guard_escape_top_hybrid/evidence/paired_effects.csv"
    lines = target.read_text(encoding="utf-8").splitlines(keepends=True)
    target.write_text("".join(line for line in lines if not line.startswith("portal,timeout")))
    reference_path = repo / cmp.REFERENCE_PATH
    reference = yaml.safe_load(reference_path.read_text(encoding="utf-8"))
    reference["controllers"][C_STD]["sources"][0]["sha256"] = cmp._sha256(target)
    reference_path.write_text(yaml.safe_dump(reference), encoding="utf-8")
    with pytest.raises(rq3.RQ3AnalysisRefused) as refused:
        cmp.load_reference(repo)
    assert {b["code"] for b in refused.value.blockers} == {"reference_missing_row"}


# ---------------------------------------------------------------- statement types


@pytest.mark.parametrize(
    ("entry", "label"),
    [
        (_entry(20, 10, 30), "qualifies_positive"),
        (_entry(-20, -30, -10), "qualifies_negative"),
        (_entry(1, -2, 4), "negligible"),
        (_entry(0, -6, 6), "includes_benefit_and_harm"),
        (_entry(4, 1, 7), "below_threshold"),
        (_entry(6, -1, 13), "below_threshold"),
    ],
)
def test_each_estimate_gets_one_amendment_1_class(entry, label) -> None:
    """The five-point rule and the (-5, +5) range of amendment 1 sort every estimate."""
    assert cmp.classify(entry) == label


def test_published_0_0_8_guard_readings_hold() -> None:
    """The amendment-1 reading on each 0.0.8 packet: guard effect on success holds."""
    reference = cmp.load_reference(ROOT)
    for controller, sources in reference["controllers"].items():
        for source in sources:
            reading = cmp.reference_guard_reading(source)
            assert reading["reading"] == "holds", (controller, source["id"])


# ---------------------------------------------------------------- comparison output


def _result(tmp_path: Path) -> dict[str, object]:
    manifest = write_inputs(tmp_path, _guard_helps, controllers=(C_STD, C_CONT))
    return _run(manifest)


def test_comparison_places_releases_side_by_side(tmp_path: Path) -> None:
    """Rows per controller, group, outcome and contrast carry both releases and the statements."""
    result = _result(tmp_path)
    comparison = result["comparison_with_0_0_8"]
    assert comparison["status"] == "descriptive"
    std = comparison["controllers"][C_STD]
    rows = std["rows"]
    assert len(rows) == 3 * 4 * 3  # groups x endpoints x effects
    row = next(
        r
        for r in rows
        if r["group"] == "static_constriction"
        and r["outcome"] == "collision_free_completion"
        and r["contrast"] == "guard_main"
    )
    p1 = result["controllers"][C_STD]["groups"]["static_constriction"]["contrasts"]["P1"]
    assert row["release_0_2_0_P1"] == {
        **p1["guard_main"]["collision_free_completion"],
        "class": cmp.classify(p1["guard_main"]["collision_free_completion"]),
    }
    (ref,) = row["release_0_0_8"]
    assert ref["source"] == "top_hybrid_development"
    assert ref["class"] == "qualifies_positive"
    assert ref["delta_pp"] == pytest.approx(
        row["release_0_2_0_P1"]["estimate_pp"] - ref["estimate_pp"]
    )
    assert ref["statement"] in {"same_class", "class_changed"}
    assert row["definition_match"] == "differs"
    timeout = next(r for r in rows if r["outcome"] == "timeout")
    assert timeout["definition_match"] == "differs"
    # Two continuous packets give two 0.0.8 entries per row.
    assert all(len(r["release_0_0_8"]) == 2 for r in comparison["controllers"][C_CONT]["rows"])


def test_comparison_reading_side_by_side(tmp_path: Path) -> None:
    """The 0.2.0 guard reading stands next to the same reading on each 0.0.8 packet."""
    result = _result(tmp_path)
    readings = result["comparison_with_0_0_8"]["controllers"][C_STD]["guard_reading"]
    assert (
        readings["release_0_2_0_P1"]
        == result["controllers"][C_STD]["readings"]["guard_primary_P1"]["reading"]
    )
    assert readings["release_0_0_8"] == {"top_hybrid_development": "holds"}


def test_comparison_states_what_is_not_comparable(tmp_path: Path) -> None:
    """The comparison discloses plant, completion rule, and other release differences."""
    comparison = _result(tmp_path)["comparison_with_0_0_8"]
    items = {entry["item"]: entry for entry in comparison["comparability"]["not_comparable"]}
    assert items["robot radius"]["release_0_0_8"] == "1.0 m"
    assert items["robot radius"]["release_0_2_0_P1"] == "0.45 m"
    completion = items["completion rule"]
    assert completion["release_0_0_8"] == "rectangle entry only"
    assert (
        completion["release_0_2_0_P1"] == "rectangle entry or within 0.25 m of the sampled target"
    )
    assert {"planner parameter policy", "seed set", "scenario world and time limits"} <= set(items)
    assert comparison["groups_without_0_0_8_counterpart"] == ["width_scaled_confinement"]
    assert comparison["evaluation_seed_run"]["status"] == "not_public"
    assert "no paired difference" in comparison["inference"]


def test_comparison_leaves_not_computed_and_reaches_summary(tmp_path: Path) -> None:
    """The summary shows the comparison with the radius and completion rule caveats."""
    result = _result(tmp_path)
    assert "comparison_with_0_0_8" not in {n["topic"] for n in result["not_computed"]}
    summary = rq3.render_markdown(result)
    assert "## Comparison with the published 0.0.8 results" in summary
    assert "1.0 m" in summary and "0.45 m" in summary
    assert "**completion rule**: 0.0.8 rectangle entry only" in summary
    assert "top_hybrid_development" in summary
    json.dumps(result, allow_nan=False)
