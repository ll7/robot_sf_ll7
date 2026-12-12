"""Perfect-perception comparison arm for 0.2.0 (campaign config, plan amendment, analysis).

The arm is the main campaign with only the visibility model switched off. Analysis fixtures
are small synthetic campaigns; seeds are development seeds only.
"""

from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path
from typing import Any

import pytest
import yaml

from robot_sf.benchmark import campaign_v0_2_0_analysis as ana
from tests.benchmark.test_campaign_v0_2_0_analysis import (
    SEEDS,
    analyze,
    full_grid,
    row,
    write_campaign,
)

ROOT = Path(__file__).resolve().parents[2]
STEM = "configs/benchmarks/paper_experiment_matrix_v2_h600_s30_benchmark_data_v0_2_0"
PLAN = ROOT / "configs/benchmarks/campaign_v0_2_0_analysis.md"
ALLOWED_DIFFERENCES = {
    ("name",),
    ("scenario_overrides", "observation_visibility", "enabled"),
}


def _load(suffix: str) -> dict[str, Any]:
    return yaml.safe_load((ROOT / f"{STEM}{suffix}.yaml").read_text(encoding="utf-8"))


def _differences(left: Any, right: Any, path: tuple = ()) -> set[tuple]:
    if isinstance(left, dict) and isinstance(right, dict):
        found: set[tuple] = set()
        for key in set(left) | set(right):
            if key not in left or key not in right:
                found.add((*path, key))
            else:
                found |= _differences(left[key], right[key], (*path, key))
        return found
    return set() if left == right else {path}


# ---------------------------------------------------------------- campaign config


def test_perfect_perception_differs_from_main_only_in_name_and_visibility() -> None:
    main, perfect = _load("_main"), _load("_perfect_perception")
    assert _differences(main, perfect) == ALLOWED_DIFFERENCES
    assert perfect["name"].endswith("_perfect_perception")
    assert main["scenario_overrides"]["observation_visibility"]["enabled"] is True
    assert perfect["scenario_overrides"]["observation_visibility"]["enabled"] is False
    assert perfect["scenario_overrides"]["robot_config"]["radius"] == 0.35
    assert (
        perfect["episode_inventory"]["expected_count"]
        == main["episode_inventory"]["expected_count"]
    )
    assert len(perfect["planners"]) == 12
    assert perfect["seed_policy"] == main["seed_policy"]
    assert "take" not in perfect["seed_policy"]


def test_diff_check_refuses_any_other_change() -> None:
    main = _load("_main")
    for mutate in (
        lambda c: c["planners"].pop(),
        lambda c: c["seed_policy"].update(take=10),
        lambda c: c["scenario_overrides"]["observation_visibility"].update(max_range_m=5.0),
        lambda c: c["scenario_overrides"]["robot_config"].update(radius=0.45),
        lambda c: c.update(scenario_matrix="other.yaml"),
    ):
        changed = yaml.safe_load(yaml.safe_dump(main))
        mutate(changed)
        assert not _differences(main, changed) <= ALLOWED_DIFFERENCES


def test_perfect_perception_campaign_resolves_the_main_inventory(tmp_path: Path) -> None:
    from tests.benchmark.test_episode_inventory_v0_2_0 import _test_campaign

    (tmp_path / "main").mkdir()
    (tmp_path / "perfect").mkdir()
    main = _test_campaign(tmp_path / "main", "_main")
    perfect = _test_campaign(tmp_path / "perfect", "_perfect_perception")
    assert [p.key for p in perfect.planners] == [p.key for p in main.planners]
    assert perfect.scenario_matrix_path.name == main.scenario_matrix_path.name


# ---------------------------------------------------------------- plan amendment


def test_plan_registers_the_perfect_perception_reading_before_any_outcome() -> None:
    text = PLAN.read_text(encoding="utf-8")
    assert "## Perfect perception" in text
    section = text.split("## Perfect perception", 1)[1].split("\n## ", 1)[0]
    assert "2026-12-11" in section
    assert "before any outcome" in section
    for needle in ("_perfect_perception", "--comparison perfect_perception", "two percentage"):
        assert needle in section, needle


# ---------------------------------------------------------------- analysis


def _write_visibility_sidecar(arm_dir: Path, record: dict[str, Any], frames: list) -> None:
    """Write a sidecar whose frames carry robot and pedestrian positions with visibility labels.

    ``frames`` lists ``[(state, distance_m), ...]`` per frame, one entry per pedestrian.
    """
    steps = [
        {
            "step": t,
            "robot": {"position": [0.0, 0.0], "velocity": [0.0, 0.0]},
            "pedestrians": [
                {"position": [distance, 0.0], "visibility_state": state} for state, distance in peds
            ],
        }
        for t, peds in enumerate(frames)
    ]
    payload = {"dt": 0.1, "steps": steps}
    compressed = gzip.compress(json.dumps(payload).encode("utf-8"), mtime=0)
    digest = hashlib.sha256(compressed).hexdigest()
    directory = arm_dir / "episodes.trajectories"
    directory.mkdir(exist_ok=True)
    (directory / f"{digest}.json.gz").write_bytes(compressed)
    record["episode_trajectory"] = {
        "path": f"episodes.trajectories/{digest}.json.gz",
        "sha256": digest,
    }
    record["algorithm_metadata"] = {
        "observation_visibility": {"enabled": True, "max_range_m": 10.0}
    }


def test_perfect_perception_is_a_registered_comparison() -> None:
    assert "perfect_perception" in ana.COMPARISONS


def test_perfect_perception_shift_is_perfect_minus_implemented(tmp_path: Path) -> None:
    """Perfect perception completes everything where implemented perception collides in b."""
    implemented_rows = [row("a", k) for k in SEEDS] + [row("b", k, "collision") for k in SEEDS]
    main = write_campaign(tmp_path / "main", {"p": implemented_rows}, scenarios=["a", "b"])
    other = write_campaign(tmp_path / "other", {"p": full_grid(["a", "b"])}, scenarios=["a", "b"])
    comparison = analyze(main, compare_root=other, comparison="perfect_perception")["comparison"]
    assert comparison["kind"] == "perfect_perception"
    assert "perfect perception minus implemented perception" in comparison["reading"]
    shift = comparison["planners"]["p"]
    assert shift["completion"]["delta"] == pytest.approx(0.5)
    assert shift["collision"]["delta"] == pytest.approx(-0.5)
    assert shift["collision"]["threshold"] == ana.COLLISION_THRESHOLD
    assert shift["completion"]["threshold"] == ana.COMPLETION_TIMEOUT_THRESHOLD


def test_occlusion_exposure_counts_decision_steps_with_a_pedestrian_hidden_in_range(
    tmp_path: Path,
) -> None:
    """Hidden within range counts; hidden beyond the 10 m range counts as range only."""
    rows = []
    for seed in SEEDS:
        record = row("a", seed)
        # The unlabelled reset frame, four decision frames and the final frame the planner
        # never acts on.
        frames = [
            [(None, 4.0)],
            [("visible", 3.0), ("occluded", 4.0)],  # hidden by occlusion
            [("visible", 3.0), ("occluded", 12.0)],  # beyond range only
            [("visible", 3.0)],
            [("visible", 3.0), ("visible", 5.0)],
            [("occluded", 4.0)],  # final frame, ignored
        ]
        rows.append(record)
        record["_frames"] = frames
    main_dir = tmp_path / "main"
    main = write_campaign(main_dir, {"p": []}, scenarios=["a"])
    arm_dir = main / "runs" / "p__differential_drive"
    for record in rows:
        _write_visibility_sidecar(arm_dir, record, record.pop("_frames"))
    (arm_dir / "episodes.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    other = write_campaign(tmp_path / "other", {"p": full_grid(["a"])}, scenarios=["a"])
    comparison = analyze(main, compare_root=other, comparison="perfect_perception")["comparison"]
    exposure = comparison["occlusion_exposure"]["p"]
    assert exposure["episodes_with_labels"] == 3
    assert exposure["episodes_without_labels"] == 0
    assert exposure["decision_steps"] == 12
    assert exposure["occlusion_hidden_share"] == pytest.approx(0.25)
    assert exposure["range_hidden_share"] == pytest.approx(0.25)
    assert exposure["occlusion_hidden_share_equal_weight"] == pytest.approx(0.25)


def test_occlusion_exposure_reports_episodes_without_labels(tmp_path: Path) -> None:
    main = write_campaign(tmp_path / "main", {"p": full_grid(["a"])}, scenarios=["a"])
    other = write_campaign(tmp_path / "other", {"p": full_grid(["a"])}, scenarios=["a"])
    comparison = analyze(main, compare_root=other, comparison="perfect_perception")["comparison"]
    exposure = comparison["occlusion_exposure"]["p"]
    assert exposure["episodes_with_labels"] == 0
    assert exposure["episodes_without_labels"] == 3
    assert exposure["occlusion_hidden_share"] is None


def test_perfect_perception_renders_its_reading_and_exposure(tmp_path: Path) -> None:
    main = write_campaign(tmp_path / "main", {"p": full_grid(["a"])}, scenarios=["a"])
    other = write_campaign(tmp_path / "other", {"p": full_grid(["a"])}, scenarios=["a"])
    result = analyze(main, compare_root=other, comparison="perfect_perception")
    text = ana.render_markdown(result)
    assert "Paired comparison: perfect_perception" in text
    assert "Occlusion exposure" in text
