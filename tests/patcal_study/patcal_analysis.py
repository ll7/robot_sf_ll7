"""Render seed-free, per-cell checkpoints from PATCAL summary files."""

import argparse
import hashlib
import json
from itertools import product
from pathlib import Path

FIELDS = {
    "fundamental": (
        "density_m2",
        "forward_speed_m_s",
        "delta_lower_m_s",
        "delta_upper_m_s",
        "delta_weidmann_m_s",
    ),
    "head_on": (
        "closest_center_distance_m",
        "mean_lateral_deflection_m",
        "fixed_overlap",
        "safe_avoidance",
        "adapted_overlap",
        "adapted_safe_avoidance",
    ),
    "arching": ("curved_frame_fraction", "arch_hit", "unique_exit_passes"),
    "lanes": ("overlap_lane_index", "eligible_overlap_s"),
    "vortex": ("persistent_coherence", "vortex_hit", "eligible_crossing_s"),
}
REVIEW_FIELDS = {
    "fundamental": (
        "density_m2",
        "forward_speed_m_s",
        "forward_speed_over_v0",
        "late_minus_early_density_m2",
        "late_minus_early_speed_m_s",
        "delta_lower_m_s",
        "delta_upper_m_s",
        "delta_weidmann_m_s",
    ),
    "head_on": (
        "passed_on_opposite_side",
        "signed_passing_lateral_m",
        "longitudinal_gap_at_crossover_m",
        "closest_center_distance_m",
        "overlap_collision_disc",
        "overlap_force_disc",
        "other_encounter_criteria_met",
    ),
    "arching": (
        "exit_density_ratio",
        "curved_frame_fraction",
        "arch_hit",
        "unique_exit_passes",
        "late_forward_crossings",
    ),
    "lanes": ("overlap_lane_index", "overlap_band_purity", "eligible_overlap_s"),
}
REVIEW_BATCHES = (
    "fundamental",
    "reservoir",
    "head_on",
    "lanes-default",
    "lanes-double",
    "exit-default",
    "exit-faster",
)


def factorial_design():
    """Return the frozen full factorial selected after the one-factor screen."""
    levels = product(
        (0.90, 1.34),
        (5.1, 10.2),
        ("legacy_shifted_gradient_v1", "body_edge_exponential_v3"),
    )
    return [
        {"mean": mean, "std": 0.26, "social_factor": force, "wall_law": wall}
        for mean, force, wall in levels
    ]


def estimate(metric):
    """Format an interval with the contributing sample size."""
    if metric["n"] == 0:
        return "— (0)"
    interval = metric["ci95"]
    bounds = "—" if interval is None else f"[{interval[0]:.3f}, {interval[1]:.3f}]"
    if "hits" in metric:
        return f"{metric['hits']}/{metric['n']} {bounds}"
    return f"{metric['mean']:.3f} {bounds} ({metric['n']})"


def label(setting):
    """Render a concise public label for the intervention."""
    return ", ".join(f"{key}={value}" for key, value in setting.items()) or "development default"


def render(path, *, review=False):
    """Generate an evidence section with source digest and complete cell coverage."""
    data = path.read_bytes()
    sweep = json.loads(data)
    lines = [
        "<details>",
        f"<summary>{sweep['sweep']} · {sweep['episode_count']} episodes</summary>",
        "",
        f"Aggregate JSON SHA-256 `{hashlib.sha256(data).hexdigest()}`.",
        "",
    ]
    for pattern, fields in (REVIEW_FIELDS if review else FIELDS).items():
        cells = [cell for cell in sweep["cells"] if cell["pattern"] == pattern]
        if not cells:
            continue
        lines.append(f"**{pattern.replace('_', ' ').capitalize()}**")
        lines.append("")
        headers = [
            "Setting",
            "Geometry",
            "Episodes",
            *[field.replace("_", " ") for field in fields],
        ]
        headers.append("Diagnostic criterion" if review else "Verdict")
        lines.extend(
            ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
        )
        for cell in cells:
            row = [label(cell["setting"]), cell["case"]["name"], str(cell["n"])]
            row.extend(estimate(cell["metrics"][field]) for field in fields)
            verdict = cell["verdict"]
            if review and verdict == "reproduced":
                verdict = "met"
            if pattern == "head_on" and cell["setting"].get("radius"):
                verdict += f" / {cell['adapted_verdict']} (adapted radius)"
            row.append(verdict)
            lines.append("| " + " | ".join(row) + " |")
        lines.append("")
    lines.append("</details>")
    return "\n".join(lines)


def render_review(root):
    """Render current, seed-free review aggregates with their source digests."""
    sections = [
        "# PATCAL corrected diagnostic checkpoints",
        "[Study and interpretation](README.md#patcal-development-calibration-study-10554)",
        "Intervals are pointwise 95% Student intervals for means and Wilson intervals for event fractions. "
        "Mean rows show the contributing episode count in parentheses. A dash denotes an unavailable estimate. "
        "Signed passing gaps are relative to the starting sides. Centered starts provide no side reference. "
        "The fundamental-diagram ratio uses occupancy-weighted desired speed. "
        "Drift compares the 6.5–10 s window with the 3–6.5 s window.",
        *(render(root / batch / "summary.json", review=True) for batch in REVIEW_BATCHES),
    ]
    lane_lifts = [
        "| Social factor | Corridor (m) | Paired index difference | Paired purity difference |",
        "| --- | --- | --- | --- |",
    ]
    for batch, factor in (("lanes-default", 5.1), ("lanes-double", 10.2)):
        lane = json.loads((root / batch / "summary.json").read_bytes())
        for geometry, metrics in lane["paired_force_on_minus_off"].items():
            index = estimate(metrics["overlap_lane_index"])
            purity = estimate(metrics["overlap_band_purity"])
            lane_lifts.append(f"| {factor} | {geometry} | {index} | {purity} |")
    sections.extend(
        ("## Paired lane differences (force on minus force off)", "\n".join(lane_lifts))
    )

    data = (root / "vortex" / "controls.json").read_bytes()
    vortex_lines = [
        "| Rotation (rad/s) | Eligible time (s) | Persistent coherence | Detected |",
        "| ---: | ---: | ---: | --- |",
    ]
    for row in json.loads(data)["cases"]:
        detected = "yes" if row["vortex_hit"] else "no"
        vortex_lines.append(
            f"| {row['angular_speed_rad_s']:.2f} | {row['eligible_crossing_s']:.2f} "
            f"| {row['persistent_coherence']:.3f} | {detected} |"
        )
    sections.extend(
        (
            "## Constructed crossing controls",
            f"Controls JSON SHA-256 `{hashlib.sha256(data).hexdigest()}`.",
            "\n".join(vortex_lines),
        )
    )
    return "\n\n".join(sections)


def main():
    """Render one aggregate summary as a Markdown checkpoint."""
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("summary", nargs="?", type=Path)
    mode.add_argument("--factorial-design", action="store_true")
    mode.add_argument("--review", type=Path)
    args = cli.parse_args()
    if args.factorial_design:
        print(json.dumps(factorial_design(), indent=2))
    elif args.review:
        print(render_review(args.review))
    else:
        print(render(args.summary))


if __name__ == "__main__":
    main()
