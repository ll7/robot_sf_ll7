"""Pilot gate summary of the norm-based set (scripts/validation/run_norm_set_pilot.py)."""

from __future__ import annotations

import gzip
import importlib.util
import json
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "scripts" / "validation" / "run_norm_set_pilot.py"
MAP = "maps/successor_svg_maps/norm_set_footway_1p80m_oncoming_1_v1.svg"
CELL = "norm_footway_1p80m__oncoming_1"


def _pilot():
    spec = importlib.util.spec_from_file_location("run_norm_set_pilot", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_only_development_seeds_are_accepted() -> None:
    pilot = _pilot()
    assert pilot.parse_dev_seeds("1001-1003,1200") == [1001, 1002, 1003, 1200]
    with pytest.raises(ValueError, match="development band"):
        pilot.parse_dev_seeds("1001,1201")


def _episode(run_dir: Path, seed: int, termination: str, track: list[list[float]]) -> dict:
    rel = f"episodes.trajectories/{seed}.json.gz"
    path = run_dir / "runs" / "goal__differential_drive" / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    steps = [{"robot": {"position": p}} for p in track]
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        json.dump({"map_file": MAP, "steps": steps}, handle)
    return {
        "scenario_id": CELL,
        "seed": seed,
        "algo": "goal",
        "termination_reason": termination,
        "outcome": {"route_complete": termination == "success"},
        "episode_trajectory": {"path": rel},
    }


def test_summary_counts_a_goal_zone_artefact_and_completions(tmp_path: Path) -> None:
    """A timeout that stops 0.2 m short of a target near the entry edge is an artefact."""
    pilot = _pilot()
    start = [4.5, 1.9]
    episodes = [
        # Target 0.1 m inside the entry edge (x = 28); robot stops at x = 27.9, outside.
        _episode(tmp_path, 1001, "max_steps", [start, [27.0, 1.9], [27.9, 1.9]]),
        # Timeout far from the target: not an artefact.
        _episode(tmp_path, 1002, "max_steps", [start, [10.0, 1.9]]),
        _episode(tmp_path, 1003, "success", [start, [28.5, 1.9]]),
    ]
    episodes_file = tmp_path / "runs" / "goal__differential_drive" / "episodes.jsonl"
    episodes_file.write_text("".join(json.dumps(e) + "\n" for e in episodes), encoding="utf-8")
    control = [
        {"cell": CELL, "seed": seed, "robot_start": start, "target": [28.1, 1.9], "pass": True}
        for seed in (1001, 1002, 1003)
    ]
    summary = pilot.summarize(tmp_path, control)
    (row,) = summary["cells"]
    assert row["g1_control_pass"] == "3/3"
    assert row["g2_seeds_with_a_success"] == 1
    assert row["g2_pass"] is False
    assert row["g3_artefacts"] == 1
    (artefact,) = summary["artefacts"]
    assert artefact["seed"] == 1001
    assert artefact["target_depth_in_zone_m"] == pytest.approx(0.1)
    assert artefact["robot_start_matches_control"] is True
