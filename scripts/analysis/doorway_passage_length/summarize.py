"""Summarize a complete doorway campaign with matched-seed uncertainty intervals."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
from itertools import product
from pathlib import Path
from typing import TYPE_CHECKING

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from scripts.analysis.doorway_passage_length.measures import measure_passage

if TYPE_CHECKING:
    from collections.abc import Iterable

BASELINE_M = 2.0
DRAWS = 10_000
BOOTSTRAP_SEED = 1001
CLEARERS = ("robot", "pedestrian", "tie", "neither")
METRICS = (
    "success",
    "pedestrian_collision",
    "wall_collision",
    "close_clearance",
    "time_to_goal_s",
    "robot_wait_s",
    "pedestrian_wait_s",
    "robot_backout",
    *(f"first_clearer_{side}" for side in CLEARERS),
)


def _identity(row: dict) -> tuple:
    return row["length_m"], row["density"], row["planner"], row["seed"]


def _execution_status(row: dict) -> str:
    if row["fallback"]:
        return "fallback"
    if row["planner_status"] != "ok":
        return row["planner_status"] or "unavailable"
    if row["spawn_validity"]["invalid_run"]:
        return "invalid_spawn"
    return row["execution_mode"] or "unavailable"


def _measure_row(row: dict) -> tuple[dict, list[tuple[float, int]]]:
    trace = row["trace"]
    report = measure_passage(trace, length_m=row["length_m"])
    metrics = row["metrics"]
    success = int(metrics["success"])
    robot_wait = report.waiting_s.get("robot")
    ped_waits = [wait for actor, wait in report.waiting_s.items() if actor != "robot"]
    overlaps = Counter(visit.first_clearer for visit in report.overlaps)
    measures = [
        (success, 1),
        (int(metrics["ped_collision_count"] > 0), 1),
        (int(metrics["obstacle_collision_count"] > 0), 1),
        (metrics["near_misses"] / row["steps"], 1),
        (row["steps"] * trace["dt"] if success else 0, success),
        (robot_wait or 0, int(robot_wait is not None)),
        (sum(ped_waits), len(ped_waits)),
        (int(report.robot_backed_out), int(report.robot_entered)),
        *((overlaps[side], len(report.overlaps)) for side in CLEARERS),
    ]
    return asdict(report), measures


def _read_campaign(
    raw: Path, manifest: dict, detail_path: Path
) -> tuple[dict, list[dict], Counter]:
    lengths = {item["length_m"]: item["sha256"] for item in manifest["maps"]}
    density_tiers = {value: tier for tier, value in manifest["densities"].items()}
    planners = [item["key"] for item in manifest["planners"]]
    expected = set(product(lengths, density_tiers, planners, manifest["seeds"]))
    data = {}
    flags = []
    resets = {}
    with gzip.open(detail_path, "wt", compresslevel=1) as details:
        for path in sorted(raw.glob("*.json.gz")):
            raw_bytes = path.read_bytes()
            row = json.loads(gzip.decompress(raw_bytes))
            key = _identity(row)
            if key not in expected or key in data:
                raise ValueError(f"Unexpected or duplicate episode identity: {key}")
            if (
                row["source_commit"] != manifest["source_commit"]
                or row["map_sha256"] != lengths[key[0]]
            ):
                raise ValueError(f"Episode source or map differs from the manifest: {key}")
            status = _execution_status(row)
            trace = row["trace"]
            if trace and (
                len(trace["reset"]["pedestrians"]) != row["expected_pedestrians"]
                or len(trace["steps"]) != row["steps"]
                or trace["dt"] != manifest["dt_s"]
            ):
                raise ValueError(f"Pedestrian count or trace shape mismatch: {key}")
            if status in {"native", "adapter"}:
                if not trace or not row["steps"]:
                    raise ValueError(f"Missing trace for valid execution: {key}")
                reset = trace["reset"]
                resets.setdefault(key[1:], set()).add(
                    (
                        tuple(reset["robot"]["position"]),
                        tuple((ped["id"], tuple(ped["position"])) for ped in reset["pedestrians"]),
                    )
                )
                report, data[key] = _measure_row(row)
                details.write(json.dumps({"episode": key, **report}) + "\n")
            else:
                data[key] = None
            flags.append(
                {
                    "length_m": key[0],
                    "density": key[1],
                    "planner": key[2],
                    "seed": key[3],
                    "execution_status": status,
                    "termination": row["termination_reason"],
                    "raw_sha256": sha256(raw_bytes).hexdigest(),
                }
            )
    if expected != data.keys():
        raise ValueError(f"Incomplete grid: {len(data)} of {len(expected)} episodes")
    changed_resets = Counter(
        density for (density, _, _), positions in resets.items() if len(positions) > 1
    )
    return data, flags, changed_resets


def _ratios(pairs: np.ndarray) -> np.ndarray:
    numerator = pairs[..., 0]
    denominator = pairs[..., 1]
    return np.divide(
        numerator,
        denominator,
        out=np.full(numerator.shape, np.nan),
        where=denominator > 0,
    )


def _interval(values: np.ndarray) -> tuple[float | None, float | None]:
    finite = values[np.isfinite(values)]
    return tuple(np.quantile(finite, [0.025, 0.975])) if len(finite) else (None, None)


def _summaries(data: dict, manifest: dict) -> Iterable[dict]:
    lengths = [m["length_m"] for m in manifest["maps"]]
    densities = manifest["densities"].values()
    planners = [item["key"] for item in manifest["planners"]]
    seeds = manifest["seeds"]
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    draws = rng.integers(len(seeds), size=(DRAWS, len(seeds)))
    for density, group in product(densities, ["all", *planners]):
        roster = planners if group == "all" else [group]
        # An invalid episode removes its entire matched planner/seed block at every length.
        valid = np.array(
            [
                [
                    all(data[length, density, planner, seed] is not None for length in lengths)
                    for planner in roster
                ]
                for seed in seeds
            ]
        )
        totals, bootstraps = {}, {}
        for length in lengths:
            blocks = np.zeros((len(seeds), len(METRICS), 2))
            for s_index, seed in enumerate(seeds):
                for p_index, planner in enumerate(roster):
                    if valid[s_index, p_index]:
                        blocks[s_index] += data[length, density, planner, seed]
            totals[length] = blocks.sum(axis=0)
            bootstraps[length] = _ratios(blocks[draws].sum(axis=1))

        for length in lengths:
            values = _ratios(totals[length])
            baseline = _ratios(totals[BASELINE_M])
            for i, metric in enumerate(METRICS):
                lower, upper = _interval(bootstraps[length][:, i])
                delta = values[i] - baseline[i]
                delta_lower, delta_upper = _interval(
                    bootstraps[length][:, i] - bootstraps[BASELINE_M][:, i]
                )
                yield {
                    "length_m": length,
                    "density": density,
                    "planner": group,
                    "metric": metric,
                    "estimate": values[i] if np.isfinite(values[i]) else None,
                    "ci95_low": lower,
                    "ci95_high": upper,
                    "denominator": int(totals[length][i, 1]),
                    "episodes": int(valid.sum()),
                    "seed_blocks": int(valid.any(axis=1).sum()),
                    "delta_from_2m": delta if np.isfinite(delta) else None,
                    "delta_ci95_low": delta_lower,
                    "delta_ci95_high": delta_upper,
                }


def _write_rows(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _plot(rows: list[dict], output: Path, metrics: dict[str, str], ylabel: str) -> None:
    pooled = [row for row in rows if row["planner"] == "all"]
    densities = sorted({row["density"] for row in pooled})
    fig, axes = plt.subplots(
        1, len(densities), figsize=(3.15 * len(densities), 3.2), squeeze=False, sharey=True
    )
    for i, (axis, density) in enumerate(zip(axes[0], densities, strict=True)):
        for metric, label in metrics.items():
            series = sorted(
                (r for r in pooled if r["density"] == density and r["metric"] == metric),
                key=lambda row: row["length_m"],
            )
            lengths = [row["length_m"] for row in series]
            x = np.array(lengths)
            scale = 1 if ylabel == "Waiting time (s)" else 100
            y, low, high = (
                np.array([row[col] for row in series], dtype=float) * scale
                for col in ("estimate", "ci95_low", "ci95_high")
            )
            (line,) = axis.plot(x, y, marker="o", markersize=4, label=label)
            axis.fill_between(x, low, high, color=line.get_color(), alpha=0.16, linewidth=0)
        axis.set_xticks(lengths, [f"{length:g}" for length in lengths])
        axis.set_title(f"{density:.2f} pedestrians/m²")
        axis.set_xlabel("Passage length (m)")
        axis.set_ylim(bottom=0)
        if i == 0:
            axis.set_ylabel(ylabel)
        axis.grid(axis="y", alpha=0.25)
        axis.spines[["top", "right"]].set_visible(False)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    if len(labels) > 1:
        fig.legend(handles, labels, loc="upper center", ncols=len(labels), frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.88) if len(labels) > 1 else None)
    fig.savefig(output, dpi=180, metadata={"Software": "Matplotlib"})
    plt.close(fig)


def summarize(raw: Path, output: Path, details: Path) -> None:
    """Verify the complete roster and write results, intervals, figures and run flags."""
    manifest = json.loads((raw / "inputs.json").read_text())
    output.mkdir(parents=True, exist_ok=True)
    data, flags, changed_resets = _read_campaign(raw, manifest, details)
    rows = list(_summaries(data, manifest))
    _write_rows(output / "summary.csv", rows)
    _write_rows(output / "execution.csv", flags)
    _plot(
        rows,
        output / "waiting.png",
        {"robot_wait_s": "Robot", "pedestrian_wait_s": "Pedestrians"},
        "Waiting time (s)",
    )
    _plot(rows, output / "backout.png", {"robot_backout": "Robot"}, "Robot backs out (%)")
    _plot(
        rows,
        output / "clear_order.png",
        {f"first_clearer_{side}": side.capitalize() for side in CLEARERS},
        "First to clear (%)",
    )
    manifest["matched_blocks_with_changed_reset_positions_by_density"] = dict(changed_resets)
    manifest["execution_status_counts"] = dict(Counter(row["execution_status"] for row in flags))
    manifest["bootstrap"] = {
        "unit": "matched seed block",
        "draws": DRAWS,
        "rng_seed": BOOTSTRAP_SEED,
    }
    manifest["artifacts_sha256"] = {
        file.name: sha256(file.read_bytes()).hexdigest()
        for file in sorted(output.iterdir())
        if file.suffix in {".csv", ".png"}
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")


def main() -> None:
    """Produce the result tables and plots from a preserved raw run directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("details", type=Path, help="Local per-episode measure output (.jsonl.gz)")
    args = parser.parse_args()
    summarize(args.raw, args.output, args.details)


if __name__ == "__main__":
    main()
