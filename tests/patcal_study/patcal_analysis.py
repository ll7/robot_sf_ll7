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


def render(path):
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
    for pattern, fields in FIELDS.items():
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
        headers.append("Verdict")
        lines.extend(
            ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
        )
        for cell in cells:
            row = [label(cell["setting"]), cell["case"]["name"], str(cell["n"])]
            row.extend(estimate(cell["metrics"][field]) for field in fields)
            verdict = cell["verdict"]
            if pattern == "head_on" and cell["setting"].get("radius"):
                verdict += f" / {cell['adapted_verdict']} (adapted radius)"
            row.append(verdict)
            lines.append("| " + " | ".join(row) + " |")
        lines.append("")
    lines.append("</details>")
    return "\n".join(lines)


def main():
    """Render one aggregate summary as a Markdown checkpoint."""
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("summary", nargs="?", type=Path)
    cli.add_argument("--factorial-design", action="store_true")
    args = cli.parse_args()
    if args.factorial_design == (args.summary is not None):
        cli.error("provide a summary or --factorial-design")
    if args.factorial_design:
        print(json.dumps(factorial_design(), indent=2))
    else:
        print(render(args.summary))


if __name__ == "__main__":
    main()
