"""Pick for each planner the first departure with a contact and the first clean one.

A departure is the end of a stop beside a passing person. The evaluation lists them; this tool only
decides which ones come first, in an order that does not depend on files::

    uv run python scripts/tools/first_departures.py --cases CASES.jsonl --out PICKS.json

Each line of CASES is ``{"planner", "campaign", "scenario", "start", "step", "kind"}`` with the kind
``contact``, ``clean`` or ``unknown``. The order is campaign and scene as in
``configs/benchmarks/case_order_v0_2_0.yaml``, then ascending start number, then the step. An unknown
case is never picked. PICKS holds for every planner with a contact its first case and its first clean
case, or null for a planner without a clean one. Starts are never printed.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from robot_sf.training.scenario_loader import load_scenarios  # noqa: E402

if TYPE_CHECKING:
    from collections.abc import Iterable

ORDER = REPO / "configs/benchmarks/case_order_v0_2_0.yaml"
CAMPAIGN = "configs/benchmarks/paper_experiment_matrix_v2_h600_s30_benchmark_data_v0_2_0_{}.yaml"
KINDS = {"contact", "clean", "unknown"}


def case_order() -> tuple[dict[str, int], dict[str, int]]:
    """Return the rank of every campaign and of every scene."""
    order = yaml.safe_load(ORDER.read_text(encoding="utf-8"))
    scenes = list(order["scenes"])
    for campaign in ("norm_set", "wave_2"):
        source = yaml.safe_load((REPO / CAMPAIGN.format(campaign)).read_text(encoding="utf-8"))
        rows = load_scenarios((REPO / source["scenario_matrix"]).resolve())
        scenes += [str(row.get("name") or row["id"]) for row in rows]
    ranks = tuple({n: i for i, n in enumerate(names)} for names in (order["campaigns"], scenes))
    if [len(r) for r in ranks] != [len(order["campaigns"]), len(scenes)]:
        raise ValueError("a campaign or scene stands in the order twice")
    return ranks[0], ranks[1]


def first_cases(cases: Iterable[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Return the first contact and the first clean departure of every planner with a contact."""
    campaigns, scenes = case_order()

    def place(case: dict[str, Any]) -> tuple[int, int, int, int]:
        rank = campaigns[case["campaign"]], scenes[case["scenario"]]
        return *rank, int(case["start"]), int(case["step"])

    listed = sorted(cases, key=lambda case: (case["planner"], place(case)))
    if any(case["kind"] not in KINDS for case in listed):
        raise ValueError("unknown kind of departure")
    if len({(case["planner"], place(case)) for case in listed}) != len(listed):
        raise ValueError("a departure is listed twice")
    picks: dict[str, dict[str, Any]] = {}
    for kind in ("contact", "clean"):
        for case in listed:
            if case["kind"] != kind or (kind == "clean" and case["planner"] not in picks):
                continue
            entry = picks.setdefault(case["planner"], {"contact": None, "clean": None})
            entry[kind] = entry[kind] or case
    return picks


def main(argv: list[str] | None = None) -> int:
    """Write the picks and print how many planners have one."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    lines = args.cases.read_text(encoding="utf-8").splitlines()
    picks = first_cases([json.loads(line) for line in lines])
    args.out.write_text(json.dumps(picks, indent=1), encoding="utf-8")
    clean = sum(entry["clean"] is not None for entry in picks.values())
    print(f"{len(picks)} planners with a contact after a departure, {clean} with a clean case")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
