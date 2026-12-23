"""Constant-velocity reference addenda of the final 0.2.0 waves.

Plan amendment 2026-12-15: ``_main_cvref`` and ``_wave_2_cvref`` run their parent wave file
restricted to Prediction Planner and Predictive CEM, each with the constant-velocity profile
instead of the profile that names the retrained predictor. These tests keep the comparison like
for like: each addendum (and its 28-worker twin) equals its parent in every key except the
campaign name, the planner list, the predictor profile of the two kept planners and the episode
count that follows from the shorter list. The reference also keeps its eight-step horizon
(test_constant_velocity_predictor_v0_2_0.py).
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
import yaml

from robot_sf.benchmark import campaign_v0_2_0_analysis as ana
from robot_sf.benchmark.camera_ready._config import _load_campaign_scenarios, load_campaign_config
from robot_sf.benchmark.camera_ready.episode_inventory import build_inventory
from robot_sf.benchmark.campaign.campaign_checkpoint_preflight import (
    iter_campaign_arm_checkpoint_references,
)
from tests.benchmark.test_campaign_v0_2_0_analysis import SEEDS, analyze, row, write_campaign

pytestmark = pytest.mark.new_feature_no_base(
    reason="The parent has no constant-velocity reference addenda."
)

ROOT = Path(__file__).resolve().parents[2]
BENCHMARKS = ROOT / "configs/benchmarks"
STEM = "paper_experiment_matrix_v2_h600_s30_benchmark_data_v0_2_0"
PLAN = BENCHMARKS / "campaign_v0_2_0_analysis.md"
PREDICTIVE = ("prediction_planner", "predictive_cem")
# (parent suffix, addendum suffix, scenarios in the parent matrix)
ADDENDA = [
    ("_main", "_main_cvref", 57),
    ("_main_w28", "_main_cvref_w28", 57),
    ("_wave_2", "_wave_2_cvref", 68),
    ("_wave_2_w28", "_wave_2_cvref_w28", 68),
]
IDS = [addendum.removeprefix("_") for _, addendum, _ in ADDENDA]
ALLOWED_DIFFERENCES = {("name",), ("planners",), ("episode_inventory", "expected_count")}
# Synthetic placeholders stand in for the sealed set when resolving episode keys; the loader
# refuses development and training seed bands under the evaluation set name.
PLACEHOLDER_SEEDS = list(range(30))


def _raw(suffix: str) -> dict[str, Any]:
    return yaml.safe_load((BENCHMARKS / f"{STEM}{suffix}.yaml").read_text(encoding="utf-8"))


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


def _expected_planners(parent: dict[str, Any]) -> list[dict[str, Any]]:
    """The parent's two predictive entries in parent order, each with its constant-velocity profile."""
    entries = []
    for entry in parent["planners"]:
        if entry["key"] in PREDICTIVE:
            expected = dict(entry)
            learned = f"configs/algos/{entry['key']}_release_v0_2_0_h20.yaml"
            assert entry["algo_config"] == learned
            expected["algo_config"] = learned.replace("_h20.yaml", "_h20_pred_cv.yaml")
            entries.append(expected)
    return entries


@pytest.mark.parametrize(("parent", "addendum", "scenarios"), ADDENDA, ids=IDS)
def test_addendum_equals_parent_except_planner_list_and_predictor(
    parent: str, addendum: str, scenarios: int
) -> None:
    """Same matrix, horizons, seed set, overrides and run settings; only the roster changes."""
    source, arm = _raw(parent), _raw(addendum)
    assert _differences(source, arm) == ALLOWED_DIFFERENCES
    base_name = source["name"].removesuffix("_w28")
    assert arm["name"] == f"{base_name}_cvref"
    assert arm["planners"] == _expected_planners(source)
    seeds = source["seed_policy"]["expected_seed_set_size"]
    assert (
        source["episode_inventory"]["expected_count"] == len(source["planners"]) * scenarios * seeds
    )
    assert arm["episode_inventory"]["expected_count"] == len(PREDICTIVE) * scenarios * seeds


def test_episode_counts_per_addendum() -> None:
    counts = {
        suffix: _raw(suffix)["episode_inventory"]["expected_count"] for _, suffix, _ in ADDENDA
    }
    assert counts == {
        "_main_cvref": 3420,
        "_main_cvref_w28": 3420,
        "_wave_2_cvref": 4080,
        "_wave_2_cvref_w28": 4080,
    }


def test_difference_check_refuses_any_other_change() -> None:
    """Mutation: a change outside the allowed keys is visible to the comparison."""
    parent = _raw("_main")
    for mutate in (
        lambda c: c["seed_policy"].update(take=10),
        lambda c: c.update(scenario_horizons="other.yaml"),
        lambda c: c["scenario_overrides"]["robot_config"].update(radius=0.45),
        lambda c: c.update(workers=12),
        lambda c: c.update(scenario_matrix="other.yaml"),
    ):
        changed = yaml.safe_load(yaml.safe_dump(parent))
        mutate(changed)
        assert not _differences(parent, changed) <= ALLOWED_DIFFERENCES


def _keys(suffix: str, tmp_path: Path) -> list[tuple]:
    """Resolve the episode keys as the runner does, on placeholder seeds."""
    cfg = load_campaign_config(BENCHMARKS / f"{STEM}{suffix}.yaml")
    seed_sets = tmp_path / f"seed-sets{suffix}.yaml"
    seed_sets.write_text(
        yaml.safe_dump({cfg.seed_policy.seed_set: PLACEHOLDER_SEEDS}), encoding="utf-8"
    )
    assert cfg.episode_inventory is not None
    cfg = replace(
        cfg,
        seed_policy=replace(cfg.seed_policy, seed_sets_path=seed_sets),
        episode_inventory=replace(
            cfg.episode_inventory,
            register_path=BENCHMARKS / "releases/foundation_register_v0_2_0.yaml",
        ),
    )
    keys = build_inventory(cfg, _load_campaign_scenarios(cfg))["episode_keys"]
    assert len(keys) == cfg.episode_inventory.expected_count
    return [tuple(key) for key in keys]


@pytest.mark.parametrize(("parent", "addendum", "scenarios"), ADDENDA, ids=IDS)
def test_addendum_keys_are_the_parent_keys_of_the_two_planners(
    parent: str, addendum: str, scenarios: int, tmp_path: Path
) -> None:
    """Every addendum episode has a parent episode with the same scenario, seed and planner key."""
    parent_keys = [key for key in _keys(parent, tmp_path) if key[0] in PREDICTIVE]
    addendum_keys = _keys(addendum, tmp_path)
    assert addendum_keys == parent_keys
    assert len({key[2] for key in addendum_keys}) == scenarios


@pytest.mark.parametrize(("parent", "addendum", "scenarios"), ADDENDA, ids=IDS)
def test_addendum_stages_no_predictor_checkpoint(
    parent: str, addendum: str, scenarios: int
) -> None:
    """The parent's predictive arms name the retrained model; the addendum's name none."""
    del scenarios

    def references(suffix: str) -> set[tuple[str, str]]:
        cfg = load_campaign_config(BENCHMARKS / f"{STEM}{suffix}.yaml")
        return {
            (ref.planner_key, ref.value)
            for ref in iter_campaign_arm_checkpoint_references(cfg)
            if ref.planner_key in PREDICTIVE
        }

    assert references(parent) == {(key, "predictive_v0_2_0_world_v2_h20") for key in PREDICTIVE}
    assert references(addendum) == set()


def test_plan_registers_the_reading_before_the_run() -> None:
    text = PLAN.read_text(encoding="utf-8")
    heading = "## Amendment 2026-12-15: constant-velocity reference addenda"
    assert heading in text
    section = text.split(heading, 1)[1].split("\n## ", 1)[0]
    for needle in (
        "`_main_cvref`",
        "`_wave_2_cvref`",
        "3,420",
        "4,080",
        "before any episode",
        "constant velocity minus",
    ):
        assert needle in section, needle
    inventory = text.split("<!-- campaign-inventory:start -->", 1)[1]
    assert "| `_main_cvref` |" in inventory
    assert "| `_wave_2_cvref` |" in inventory


def test_main_cvref_pairs_the_two_planners_against_main(tmp_path: Path) -> None:
    """The addendum pairs its two planners with main; main's other planners stay unpaired."""
    learned = [row("a", k) for k in SEEDS] + [row("b", k, "collision") for k in SEEDS]
    constant = [row(s, k) for s in ("a", "b") for k in SEEDS]
    main = write_campaign(
        tmp_path / "main",
        {"prediction_planner": learned, "predictive_cem": constant, "goal": constant},
        scenarios=["a", "b"],
    )
    other = write_campaign(
        tmp_path / "other",
        {"prediction_planner": constant, "predictive_cem": constant},
        scenarios=["a", "b"],
    )
    comparison = analyze(main, compare_root=other, comparison="main_cvref")["comparison"]
    assert comparison["kind"] == "main_cvref"
    assert comparison["paired_planners"] == list(PREDICTIVE)
    assert "constant-velocity predictor minus retrained predictor" in comparison["reading"]
    shift = comparison["planners"]["prediction_planner"]
    assert shift["completion"]["delta"] == pytest.approx(0.5)
    assert shift["collision"]["delta"] == pytest.approx(-0.5)


@pytest.mark.parametrize(
    ("arm_planners", "arm_scenarios"),
    [
        (("prediction_planner",), ("a", "b")),
        ((*PREDICTIVE, "goal"), ("a", "b")),
        (PREDICTIVE, ("a",)),
    ],
    ids=["planner_missing", "extra_planner", "scenario_missing"],
)
def test_main_cvref_needs_the_full_grid_of_both_planners(
    tmp_path: Path, arm_planners: tuple[str, ...], arm_scenarios: tuple[str, ...]
) -> None:
    """An addendum run that lacks a predictive planner, adds one or lacks main cells is refused."""
    assert ana.CV_REFERENCE_PLANNERS == PREDICTIVE
    grid = [row(s, k) for s in ("a", "b") for k in SEEDS]
    main = write_campaign(
        tmp_path / "main", dict.fromkeys((*PREDICTIVE, "goal"), grid), scenarios=["a", "b"]
    )
    arm_grid = [row(s, k) for s in arm_scenarios for k in SEEDS]
    other = write_campaign(
        tmp_path / "other", dict.fromkeys(arm_planners, arm_grid), scenarios=list(arm_scenarios)
    )
    with pytest.raises(ana.AnalysisRefused) as exc:
        analyze(main, compare_root=other, comparison="main_cvref")
    assert {blocker["code"] for blocker in exc.value.blockers} == {"unpaired_comparison"}
