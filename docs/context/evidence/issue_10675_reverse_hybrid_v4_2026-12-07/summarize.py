"""Paired summary. Usage: python summarize.py rows.jsonl (or a directory of run_arm stdout files)."""

import collections
import glob
import json
import os
import sys

rows = []
src = sys.argv[1]
for f in [src] if os.path.isfile(src) else glob.glob(src + "/*.stdout"):
    for raw in open(f):
        line = raw.strip()
        if line.startswith("{"):
            rows.append(json.loads(line))


def oc(r):
    """Return the episode outcome letter: E error, S success, C collision, F non-collision failure."""
    if r["error"]:
        return "E"
    if r["success"]:
        return "S"
    if (r["collisions"] or 0) > 0:
        return "C"
    # The published rows have no usable timeout flag for further classification.
    return "F"


def rocking(t):
    """Format mean / max / episodes with four or more direction changes."""
    return f"{t[0]:.1f} / {t[1]:.0f} / {t[2]}"


idx = {(r["variant"], r["arm"], r["scenario"], r["seed"]): r for r in rows}
V = [
    "fast_progress_static_escape",
    "fast_progress_static_escape_continuous",
    "bottleneck_yield_v4",
    "collision_guard_v4",
]
S = [
    "francis2023_narrow_hallway",
    "francis2023_narrow_doorway",
    "francis2023_frontal_approach",
    "francis2023_pedestrian_obstruction",
]
print(
    "| Variant | Scenario | off S/C/F | on S/C/F | on, no dwell S/C/F | S->F on vs off | F->S on vs off | rocking on: mean / max / eps>=4 | rocking no dwell: mean / max / eps>=4 | reverse eps on |"
)
print("|" + "---|" * 10)
tot = collections.Counter()
for v in V:
    for s in S:
        cells = []
        flips = [0, 0]
        rk = {}
        for a in ["off", "on", "on_nodwell"]:
            c = collections.Counter(
                oc(idx[(v, a, s, sd)]) for sd in range(1001, 1011) if (v, a, s, sd) in idx
            )
            n = sum(c.values())
            cells.append(
                f"{c['S']}/{c['C']}/{c['F']}"
                + (f" E{c['E']}" if c["E"] else "")
                + ("" if n == 10 else f" (n={n})")
            )
            tot[(a, "S")] += c["S"]
            tot[(a, "C")] += c["C"]
            tot[(a, "F")] += c["F"]
            tot[(a, "E")] += c["E"]
            dc = [
                idx[(v, a, s, sd)]["direction_changes"]
                for sd in range(1001, 1011)
                if (v, a, s, sd) in idx and idx[(v, a, s, sd)]["direction_changes"] is not None
            ]
            rk[a] = (
                sum(dc) / len(dc) if dc else float("nan"),
                max(dc) if dc else float("nan"),
                sum(1 for d in dc if d >= 4),
            )
            if a != "off":
                tot[(a, "rock4")] += rk[a][2]
                tot[(a, "dc")] += sum(dc)
        for sd in range(1001, 1011):
            if (v, "off", s, sd) in idx and (v, "on", s, sd) in idx:
                o, n = oc(idx[(v, "off", s, sd)]), oc(idx[(v, "on", s, sd)])
                if o == "S" and n == "F":
                    flips[0] += 1
                if o == "F" and n == "S":
                    flips[1] += 1
                tot["S->F"] += o == "S" and n == "F"
                tot["F->S"] += o == "F" and n == "S"
                tot["newC"] += o != "C" and n == "C"
            if (v, "off", s, sd) in idx and (v, "on_nodwell", s, sd) in idx:
                o, n = oc(idx[(v, "off", s, sd)]), oc(idx[(v, "on_nodwell", s, sd)])
                tot["nd S->F"] += o == "S" and n == "F"
                tot["nd F->S"] += o == "F" and n == "S"
        rev = sum(
            1
            for sd in range(1001, 1011)
            if (v, "on", s, sd) in idx and (idx[(v, "on", s, sd)]["reverse_time_s"] or 0) > 0
        )
        print(
            f"| {v} | {s.replace('francis2023_', '')} | {cells[0]} | {cells[1]} | {cells[2]} | {flips[0]} | {flips[1]} | {rocking(rk['on'])} | {rocking(rk['on_nodwell'])} | {rev} |"
        )
print()
print(dict(tot))
print("rows", len(rows))
