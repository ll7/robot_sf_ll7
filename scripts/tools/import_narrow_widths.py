"""Freeze the first three-arrival widths from a pilot cell ledger."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
from datetime import date
from pathlib import Path

import yaml


def predictions(source: bytes, recorded: date) -> dict:
    """Keep only complete passes of the unmodified planner, including nonmonotone results."""
    widths = {}
    seen = set()
    for row in csv.DictReader(io.StringIO(source.decode("utf-8"))):
        if row["arm"] != "base":
            continue
        key, kind, cm = row["planner"], row["pattern"], int(row["cm"])
        cell = key, kind, cm
        if cell in seen or cm <= 70 or kind not in {"straight", "left", "right"}:
            raise ValueError("Invalid or duplicate pilot cell")
        seen.add(cell)
        courses = widths.setdefault(key, {})
        if row["starts"] == "AAA":
            courses[kind] = min(cm, courses.get(kind, cm))
    if len(widths) != 10 or any(len(courses) != 3 for courses in widths.values()):
        raise ValueError("Expected three complete courses per planner")
    return {
        "source": "Empty passage pilot, cells.csv, base arm, first three arrivals within 20 s",
        "date": recorded.isoformat(),
        "sha256": hashlib.sha256(source).hexdigest(),
        "widths_cm": widths,
    }


def main() -> None:
    """Write a dated prediction file without copying individual trials."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cells", type=Path)
    parser.add_argument("--date", type=date.fromisoformat, required=True)
    parser.add_argument("--out", type=Path, default=Path("configs/benchmarks/narrow_widths.yaml"))
    args = parser.parse_args()
    table = predictions(args.cells.read_bytes(), args.date)
    args.out.write_text(yaml.safe_dump(table, sort_keys=False, default_flow_style=None))


if __name__ == "__main__":
    main()
