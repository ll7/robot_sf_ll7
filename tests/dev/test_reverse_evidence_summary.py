"""Regression coverage for the published Hybrid v4 reverse evidence summary."""

import ast
import subprocess
import sys
from pathlib import Path

EVIDENCE_DIR = (
    Path(__file__).resolve().parents[2]
    / "docs/context/evidence/issue_10675_reverse_hybrid_v4_2026-12-07"
)


def test_published_reverse_rows_report_non_collision_failures() -> None:
    """The summary CLI reports only the outcomes supported by the recorded rows."""
    result = subprocess.run(
        [sys.executable, str(EVIDENCE_DIR / "summarize.py"), str(EVIDENCE_DIR / "rows.jsonl")],
        capture_output=True,
        check=True,
        text=True,
    )
    header, *_, totals_line, row_count = result.stdout.splitlines()
    assert "off S/C/F" in header
    assert "S->F on vs off | F->S on vs off" in header

    totals = ast.literal_eval(totals_line)
    assert [
        (totals[arm, "S"], totals[arm, "C"], totals[arm, "F"])
        for arm in ("off", "on", "on_nodwell")
    ] == [(109, 0, 51), (101, 0, 59), (86, 0, 74)]
    assert (totals["S->F"], totals["F->S"]) == (13, 5)
    assert (totals["nd S->F"], totals["nd F->S"]) == (24, 1)
    assert (totals["on_nodwell", "dc"], totals["on", "dc"]) == (792, 460)
    assert row_count == "rows 480"
