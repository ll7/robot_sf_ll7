"""Draw the matched 0.2.0 RQ3 trajectory sets the analyzer selects (issue #10762).

Amendment 1 (``docs/benchmark/release_0_2_0_rq3_controls_amendment.md``) asks for a matched
four-arm trajectory set per group and controller with the first guard and escape activation and the
termination marked in each trajectory; amendment 2 adds one matched eight-arm set across the two
plants. ``rq3_v0_2_0_analysis`` selects each set in ``rq3_analysis.json`` by scenario and seed
index (the position in the manifest's declared seed list, or in the sorted row seeds when it
declares none), with the per-arm first steps and the termination; the seed value of each pick is
only in the analyzer's private selection file (``rq3_trajectory_ids.private.json``). This step
reads that file (``--private-ids``), checks that it belongs to the same arms manifest and agrees
with each public pick, reads the episode rows of the selected slot from the arms manifest, loads
each row's gzip trajectory sidecar (``episode_trajectory``, digest checked), and draws one figure
per controller, group and set: one panel per arm with the robot path, the pedestrian paths, the
static map when it resolves, and markers for the first guard veto, the first braking veto, the
first escape use and the termination.

The planner records first steps as zero-based planner steps; planner step ``k`` acts on trace
frame ``k`` (frame 0 is the initial state that ``analysis_trace.build_analysis_trace`` prepends;
frame ``k + 1`` is the state after step ``k``), so a marker sits at the robot position on which
that decision was taken.

Public outputs (figures, their file names and titles, ``trajectory_figures.json``) name the seed by
its index only; they never carry seed values or episode IDs. A row without a sidecar is drawn as an
empty panel and listed as ``no_trajectory``; an altered sidecar refuses the step (exit 2,
``refusal.json``).
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import yaml

from robot_sf.benchmark import rq3_v0_2_0_analysis as rq3
from robot_sf.render import colors as scene

INDEX_NAME = "trajectory_figures.json"
SCHEMA_VERSION = "rq3-v0.2.0-trajectory-figures.v1"
SETS = ("four_arm_P1", "eight_arm")
MARKERS = {
    "guard_first_step": ("first guard veto", "s", scene.GRAY_HEX),
    "braking_first_step": ("first braking veto", "v", scene.GRAY_HEX),
    "escape_first_step": ("first escape use", "^", scene.GRAY_HEX),
}


def _rows_by_slot(manifest_path: Path) -> dict[tuple[str, str, str], tuple[Path, dict]]:
    """Index every arm's JSONL rows by (scenario, seed).

    Returns:
        Per (controller, plant, arm): the JSONL directory and its rows keyed by slot.
    """
    payload = yaml.safe_load(manifest_path.read_text(encoding="utf-8")) or {}
    arms: dict[tuple[str, str, str], tuple[Path, dict]] = {}
    for entry in payload.get("arms") or []:
        path = manifest_path.parent / str(entry["episodes"])
        rows = {}
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                rows[(str(row.get("scenario_id")), row.get("seed"))] = row
        key = (str(entry["controller"]), str(entry["plant"]), str(entry["arm"]))
        arms[key] = (path.parent, rows)
    return arms


def _load_trace(
    arm_dir: Path, row: dict[str, Any], label: dict[str, str], blockers: list[dict[str, Any]]
) -> dict[str, Any] | None:
    reference = row.get("episode_trajectory")
    if not isinstance(reference, dict) or not reference.get("path"):
        return None
    try:
        compressed = (arm_dir / str(reference["path"])).read_bytes()
    except OSError:
        blockers.append(rq3._blocker("trajectory_unreadable", **label))
        return None
    if hashlib.sha256(compressed).hexdigest() != reference.get("sha256"):
        blockers.append(rq3._blocker("trajectory_digest_mismatch", **label))
        return None
    try:
        trace = json.loads(gzip.decompress(compressed))
    except (OSError, ValueError):
        blockers.append(rq3._blocker("trajectory_unreadable", **label))
        return None
    if not isinstance(trace, dict) or not isinstance(trace.get("steps"), list):
        blockers.append(rq3._blocker("trajectory_unreadable", **label))
        return None
    return trace


def _robot_xy(step: dict[str, Any]) -> list[float] | None:
    position = (step.get("robot") or {}).get("position")
    if isinstance(position, list) and len(position) >= 2 and None not in position[:2]:
        return [float(position[0]), float(position[1])]
    return None


def _panel_data(trace: dict[str, Any] | None, marker: dict[str, Any]) -> dict[str, Any]:
    """Return the markers and termination point of one arm (positions from the trace)."""
    steps = trace["steps"] if trace is not None else []
    markers: dict[str, Any] = {}
    for name in MARKERS:
        first = marker.get(name)
        if first is None or trace is None or not 0 <= int(first) < len(steps):
            markers[name] = None
            continue
        markers[name] = {"step": int(first), "position": _robot_xy(steps[int(first)])}
    end = _robot_xy(steps[-1]) if steps else None
    return {
        "status": "drawn" if trace is not None else "no_trajectory",
        "collision_free_completion": bool(marker["collision_free_completion"]),
        "termination": {"reason": marker.get("termination_reason"), "position": end},
        "markers": markers,
    }


def _draw_panel(axis: Any, trace: dict[str, Any] | None, data: dict[str, Any], title: str) -> None:
    from robot_sf.benchmark import case_publication_figure as cpf  # noqa: PLC0415

    axis.set_title(title, fontsize=8)
    axis.set_aspect("equal", adjustable="datalim")
    axis.tick_params(labelsize=6)
    if trace is None:
        axis.text(0.5, 0.5, "no trajectory", ha="center", va="center", transform=axis.transAxes)
        return
    steps = trace["steps"]
    geometry = cpf._resolve_map_geometry([{"trace": trace}])
    limits = cpf._world_limits([trace], geometry) if geometry is not None else None
    cpf._draw_map_geometry(axis, geometry, limits)
    cpf._draw_actor_series(axis, steps)
    robot = [xy for xy in (_robot_xy(s) for s in steps) if xy is not None]
    if robot:
        axis.plot(
            [p[0] for p in robot], [p[1] for p in robot], color=scene.ROBOT_HEX, linewidth=1.6
        )
        axis.scatter(
            *robot[0],
            edgecolors=scene.ROBOT_HEX,
            facecolors=scene.ROBOT_FILL_HEX,
            marker="s",
            s=18,
            zorder=4,
        )
    for name, (_label, symbol, color) in MARKERS.items():
        entry = data["markers"][name]
        if entry and entry["position"]:
            axis.scatter(*entry["position"], marker=symbol, color=color, s=40, zorder=5)
    end = data["termination"]["position"]
    if end:
        axis.scatter(
            *end,
            marker="X",
            color=scene.contact(str(data["termination"]["reason"])),
            s=45,
            zorder=6,
        )
        axis.annotate(
            str(data["termination"]["reason"]),
            end,
            fontsize=6,
            xytext=(3, 3),
            textcoords="offset points",
        )


def _render_set(
    out: Path, name: str, title: str, panels: list[tuple[str, dict | None, dict[str, Any]]]
) -> None:
    import matplotlib  # noqa: PLC0415

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415
    from matplotlib.lines import Line2D  # noqa: PLC0415

    columns = 4
    rows = (len(panels) + columns - 1) // columns
    fig, axes = plt.subplots(
        rows, columns, figsize=(3.2 * columns, 3.0 * rows + 0.6), squeeze=False
    )
    for axis, (label, trace, data) in zip(axes.flat, panels, strict=False):
        outcome = "completed" if data["collision_free_completion"] else "not completed"
        _draw_panel(axis, trace, data, f"{label}: {outcome}")
    for axis in list(axes.flat)[len(panels) :]:
        axis.axis("off")
    handles = [
        Line2D([], [], color=scene.ROBOT_HEX, linewidth=1.6, label="robot"),
        Line2D([], [], color=scene.PEDESTRIAN_HEX, linewidth=1.1, label="pedestrians"),
        *(
            Line2D([], [], color=color, marker=symbol, linestyle="", label=label)
            for label, symbol, color in MARKERS.values()
        ),
        Line2D([], [], color="black", marker="X", linestyle="", label="termination"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), fontsize=7, frameon=False)
    fig.suptitle(title, fontsize=9)
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    # Fixed metadata keeps the PNG free of timestamps and stable across runs.
    fig.savefig(out / name, dpi=150, metadata={"Software": None})
    plt.close(fig)


def _seed_list(manifest_path: Path, row_seeds: set[Any]) -> list[Any]:
    """Return the seed list whose positions are the public seed indices.

    The analyzer's rule: the manifest's declared ``seeds`` list, else the sorted row seeds.
    """
    payload = yaml.safe_load(manifest_path.read_text(encoding="utf-8")) or {}
    declared = payload.get("seeds")
    return list(declared) if isinstance(declared, list) else sorted(row_seeds)


def _resolve_seed(
    pick: dict[str, Any],
    private: dict[str, Any],
    where: dict[str, str],
    seed_list: list[Any],
    blockers: list[dict[str, Any]],
) -> Any | None:
    """Return the pick's seed from the private selection, checked against the public pick.

    The private entry must name the pick's scenario and a seed whose position in ``seed_list``
    is the pick's ``seed_index``.

    Returns:
        The seed, or None after adding a ``trajectory_seed_unresolved`` blocker (no seed value).
    """
    entry = private.get(where["controller"], {}).get(where["group"], {}).get(where["set"], {})
    seed = entry.get("seed")
    if (
        seed is None
        or seed not in seed_list
        or pick.get("seed_index") != seed_list.index(seed)
        or entry.get("scenario_id") != pick.get("scenario_id")
    ):
        blockers.append(
            rq3._blocker(
                "trajectory_seed_unresolved",
                **where,
                detail="The private selection file names no seed for this pick that matches its "
                "scenario and seed index; pass the file the same analysis run wrote "
                "with --private-ids.",
            )
        )
        return None
    return seed


def _load_private_selection(private_ids: Path, result: dict[str, Any]) -> dict[str, Any]:
    """Read the analyzer's private selection and check it belongs to the same arms manifest.

    Returns:
        The per-controller private picks.

    Raises:
        RQ3AnalysisRefused: ``private_selection_mismatch`` when the manifest digests differ.
    """
    selection = json.loads(private_ids.read_text(encoding="utf-8"))
    public_sha = (result.get("inputs") or {}).get("arms_manifest_sha256")
    if selection.get("arms_manifest_sha256") != public_sha:
        raise rq3.RQ3AnalysisRefused(
            [
                rq3._blocker(
                    "private_selection_mismatch",
                    detail="The private selection file was written for another arms manifest "
                    "than the analysis.",
                )
            ]
        )
    return selection.get("controllers", {})


def render_trajectories(
    analysis_path: Path,
    manifest_path: Path,
    output_dir: Path,
    *,
    private_ids: Path,
    controllers: list[str] | None = None,
) -> dict[str, Any]:
    """Draw every selected trajectory set and write the figure index.

    Each public pick names its slot by ``scenario_id`` and ``seed_index``; the seed value comes
    from the analyzer's private selection file ``private_ids``, which must carry the same arms
    manifest digest as the analysis and agree with every pick.

    Returns:
        The index written to ``trajectory_figures.json``.

    Raises:
        RQ3AnalysisRefused: when the private selection does not match the analysis, a selected
            row is missing or a sidecar is altered or unreadable.
    """
    result = json.loads(analysis_path.read_text(encoding="utf-8"))
    arms = _rows_by_slot(manifest_path)
    private = _load_private_selection(private_ids, result)
    seed_list = _seed_list(
        manifest_path, {seed for _dir, rows in arms.values() for _s, seed in rows}
    )
    blockers: list[dict[str, Any]] = []
    jobs = []
    for controller, section in result["controllers"].items():
        if controllers and controller not in controllers:
            continue
        for group, picks in section["trajectories"].items():
            for set_name in SETS:
                pick = dict(picks[set_name])
                where = {"controller": controller, "group": group, "set": set_name}
                seed = _resolve_seed(pick, private, where, seed_list, blockers)
                if seed is None:
                    continue
                panels = []
                for arm_label, marker in pick["arms"].items():
                    plant, arm = arm_label.split("_", 1)
                    label = {
                        "controller": controller,
                        "group": group,
                        "set": set_name,
                        "arm": arm_label,
                    }
                    arm_dir, rows = arms.get((controller, plant, arm), (None, {}))
                    row = rows.get((pick["scenario_id"], seed))
                    if row is None:
                        blockers.append(rq3._blocker("trajectory_row_missing", **label))
                        continue
                    trace = _load_trace(arm_dir, row, label, blockers)
                    panels.append((arm_label, trace, _panel_data(trace, marker)))
                jobs.append((controller, group, set_name, pick, panels))
    if blockers:
        raise rq3.RQ3AnalysisRefused(blockers)
    output_dir.mkdir(parents=True, exist_ok=True)
    figures = []
    for controller, group, set_name, pick, panels in jobs:
        name = f"{controller}__{group}__{set_name}.png"
        title = (
            f"{controller} | {group} | {pick['scenario_id']} | seed index {pick['seed_index']} | "
            f"{'P1 four arms' if set_name == 'four_arm_P1' else 'P0 and P1, eight arms'}"
        )
        _render_set(output_dir, name, title, panels)
        figures.append(
            {
                "controller": controller,
                "group": group,
                "set": set_name,
                "scenario_id": pick["scenario_id"],
                "seed_index": pick["seed_index"],
                "spread": pick["spread"],
                "figure": name,
                "title": title,
                "arms": {label: data for label, _trace, data in panels},
            }
        )
    index = {
        "schema_version": SCHEMA_VERSION,
        "spec": "amendment 1 (matched four-arm sets, first guard and escape activation, "
        "termination), amendment 2 (matched eight-arm sets across plants)",
        "seed_label": "seed index of the analysis (position in the declared seed list); seed "
        "values and episode IDs are not written",
        "marker_step": "zero-based planner step k is drawn at trace frame k",
        "figures": figures,
    }
    (output_dir / INDEX_NAME).write_text(
        json.dumps(index, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return index


def main(argv: list[str] | None = None) -> int:
    """CLI entry point.

    Returns:
        0 when the figures are written, 2 when the step is refused.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--analysis", type=Path, required=True, help="rq3_analysis.json")
    parser.add_argument("--arms-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--controller", action="append", default=None)
    parser.add_argument(
        "--private-ids",
        type=Path,
        required=True,
        help="Private selection file (rq3_trajectory_ids.private.json) that the same analysis "
        "run wrote; it holds the seed of each pick and is read, never copied.",
    )
    args = parser.parse_args(argv)
    try:
        render_trajectories(
            args.analysis,
            args.arms_manifest,
            args.output_dir,
            private_ids=args.private_ids,
            controllers=args.controller,
        )
    except rq3.RQ3AnalysisRefused as refused:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        payload = {"schema_version": SCHEMA_VERSION, "blockers": refused.blockers}
        (args.output_dir / "refusal.json").write_text(
            json.dumps(payload, indent=2) + "\n", encoding="utf-8"
        )
        sys.stderr.write(f"{refused}\n")
        return 2
    return 0
