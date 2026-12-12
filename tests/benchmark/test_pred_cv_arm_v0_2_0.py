"""Constant-velocity predictor arm for 0.2.0 (algo configs, campaign config, plan amendment).

The arm is _main restricted to its two predictive planners, each with only the pedestrian
predictor switched to constant velocity.
"""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any

import pytest
import yaml

from robot_sf.benchmark import campaign_v0_2_0_analysis as ana
from robot_sf.benchmark.map_runner_policies.map_runner_policy_resolution import (
    _build_socnav_config,
    _resolve_policy_search_candidate_runtime,
)
from robot_sf.planner.predictive_mppi import build_predictive_mppi_config
from robot_sf.planner.socnav import PredictionPlannerAdapter, SocNavPlannerConfig
from robot_sf.planner.socnav_base import _SOCNAV_CONFIG_INIT_KEYS
from tests.benchmark.test_campaign_v0_2_0_analysis import SEEDS, analyze, row, write_campaign

pytestmark = pytest.mark.new_feature_no_base(
    reason="The parent has no constant-velocity predictor arm."
)

ROOT = Path(__file__).resolve().parents[2]
STEM = "configs/benchmarks/paper_experiment_matrix_v2_h600_s30_benchmark_data_v0_2_0"
ALGOS = ROOT / "configs/algos"
PLAN = ROOT / "configs/benchmarks/campaign_v0_2_0_analysis.md"
PREDICTIVE = ("prediction_planner", "predictive_mppi")
SELECTOR = "predictive_pedestrian_predictor"
ALLOWED_CAMPAIGN_DIFFERENCES = {
    ("name",),
    ("planners",),
    ("episode_inventory", "expected_count"),
}


def _yaml(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _load(suffix: str) -> dict[str, Any]:
    return _yaml(ROOT / f"{STEM}{suffix}.yaml")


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


def _socnav_config(raw: dict[str, Any]) -> SocNavPlannerConfig:
    allowed = set(SocNavPlannerConfig.__dataclass_fields__) | _SOCNAV_CONFIG_INIT_KEYS
    return SocNavPlannerConfig(**{key: value for key, value in raw.items() if key in allowed})


# ---------------------------------------------------------------- algo configs


@pytest.mark.parametrize("planner", PREDICTIVE)
def test_pred_cv_algo_config_differs_from_main_only_in_the_predictor(planner: str) -> None:
    main = _yaml(ALGOS / f"{planner}_release_v0_2_0.yaml")
    cv = _yaml(ALGOS / f"{planner}_release_v0_2_0_pred_cv.yaml")
    assert _differences(main, cv) == {(SELECTOR,)}
    assert cv[SELECTOR] == "constant_velocity"
    assert SELECTOR not in main


@pytest.mark.parametrize("planner", PREDICTIVE)
def test_pred_cv_algo_config_builds_a_constant_velocity_planner(planner: str) -> None:
    """The YAML key reaches the planner through the runtime config builders."""
    raw = _yaml(ALGOS / f"{planner}_release_v0_2_0_pred_cv.yaml")
    if planner == "predictive_mppi":
        socnav = build_predictive_mppi_config(raw).socnav
    else:
        socnav = _socnav_config(raw)
    assert socnav.predictive_pedestrian_predictor == "constant_velocity"
    adapter = PredictionPlannerAdapter(socnav, allow_fallback=False)
    record = adapter.foresight_diagnostics()["pedestrian_predictor"]
    assert record["load_status"] == "not_required"


def _resolved_planner(campaign: str, key: str) -> dict[str, Any]:
    """Resolve one campaign entry the way the map runner does and flatten its config."""
    entry = next(p for p in _load(campaign)["planners"] if p["key"] == key)
    algo, raw = _resolve_policy_search_candidate_runtime(
        default_algo=entry["algo"],
        algo_config_path=str(ROOT / entry["algo_config"]),
        scenario={},
        config_root=ROOT,
    )
    if algo == "predictive_mppi":
        built = build_predictive_mppi_config(raw)
        socnav, flat = built.socnav, asdict(built)
        flat.pop("socnav")
    else:
        socnav, flat = _build_socnav_config(raw), {}
    flat.update({f"socnav.{k}": v for k, v in asdict(socnav).items()})
    flat.update({f"socnav.{k}": getattr(socnav, k) for k in _SOCNAV_CONFIG_INIT_KEYS})
    return {"algo": algo, **flat}


@pytest.mark.parametrize("planner", PREDICTIVE)
def test_pred_cv_resolved_planner_differs_from_main_only_in_the_predictor(planner: str) -> None:
    """Every value the runner builds, not only the YAML keys, equals _main except the selector."""
    main = _resolved_planner("_main", planner)
    cv = _resolved_planner("_pred_cv", planner)
    assert main["algo"] == cv["algo"] == planner
    changed = {key for key in main.keys() | cv.keys() if main.get(key) != cv.get(key)}
    assert changed == {f"socnav.{SELECTOR}"}
    assert cv[f"socnav.{SELECTOR}"] == "constant_velocity"
    assert cv["socnav.goal_tolerance"] == main["socnav.goal_tolerance"] == 0.20


def test_algo_diff_check_refuses_any_other_change() -> None:
    main = _yaml(ALGOS / "prediction_planner_release_v0_2_0.yaml")
    for mutate in (
        lambda c: c.update(predictive_model_id="other"),
        lambda c: c.update(predictive_horizon_steps=12),
        lambda c: c.pop("goal_tolerance"),
    ):
        changed = {**main, SELECTOR: "constant_velocity"}
        mutate(changed)
        assert _differences(main, changed) != {(SELECTOR,)}


# ---------------------------------------------------------------- campaign config


def test_pred_cv_campaign_differs_from_main_only_in_name_roster_and_count() -> None:
    main, arm = _load("_main"), _load("_pred_cv")
    assert _differences(main, arm) == ALLOWED_CAMPAIGN_DIFFERENCES
    assert arm["name"].endswith("_pred_cv")
    main_entries = {p["key"]: p for p in main["planners"]}
    assert [p["key"] for p in arm["planners"]] == list(PREDICTIVE)
    for entry in arm["planners"]:
        expected = dict(main_entries[entry["key"]])
        expected["algo_config"] = expected["algo_config"].replace(".yaml", "_pred_cv.yaml")
        assert entry == expected
    scenarios, seeds = 57, main["seed_policy"]["expected_seed_set_size"]
    assert arm["episode_inventory"]["expected_count"] == len(PREDICTIVE) * scenarios * seeds
    assert arm["seed_policy"] == main["seed_policy"]


def test_campaign_diff_check_refuses_any_other_change() -> None:
    main = _load("_main")
    for mutate in (
        lambda c: c["seed_policy"].update(take=10),
        lambda c: c["scenario_overrides"]["robot_config"].update(radius=0.45),
        lambda c: c.update(scenario_matrix="other.yaml"),
    ):
        changed = yaml.safe_load(yaml.safe_dump(main))
        mutate(changed)
        assert not _differences(main, changed) <= ALLOWED_CAMPAIGN_DIFFERENCES


def test_pred_cv_campaign_resolves_the_main_scenarios(tmp_path: Path) -> None:
    from tests.benchmark.test_episode_inventory_v0_2_0 import _test_campaign

    (tmp_path / "main").mkdir()
    (tmp_path / "arm").mkdir()
    main = _test_campaign(tmp_path / "main", "_main")
    arm = _test_campaign(tmp_path / "arm", "_pred_cv")
    assert [p.key for p in arm.planners] == list(PREDICTIVE)
    assert arm.scenario_matrix_path.name == main.scenario_matrix_path.name


# ---------------------------------------------------------------- plan amendment


def test_plan_registers_the_pred_cv_reading() -> None:
    text = PLAN.read_text(encoding="utf-8")
    heading = "## Amendment 2026-12-11: constant-velocity predictor arm"
    assert heading in text
    section = text.split(heading, 1)[1].split("\n## ", 1)[0]
    for needle in ("_pred_cv", "constant velocity", "3,420", "before any outcome"):
        assert needle in section, needle
    table = text.split("## Inputs and episode inventory", 1)[1].split("\n## ", 1)[0]
    assert "| `_pred_cv` | 2 | 57 | 30 | 3,420 |" in table


# ---------------------------------------------------------------- analysis


def test_pred_cv_comparison_pairs_the_two_planners_against_main(tmp_path: Path) -> None:
    """The arm pairs its two planners with main; main's other planners stay unpaired."""
    learned = [row("a", k) for k in SEEDS] + [row("b", k, "collision") for k in SEEDS]
    constant = [row(s, k) for s in ("a", "b") for k in SEEDS]
    main = write_campaign(
        tmp_path / "main",
        {"prediction_planner": learned, "predictive_mppi": constant, "goal": constant},
        scenarios=["a", "b"],
    )
    other = write_campaign(
        tmp_path / "other",
        {"prediction_planner": constant, "predictive_mppi": constant},
        scenarios=["a", "b"],
    )
    comparison = analyze(main, compare_root=other, comparison="pred_cv")["comparison"]
    assert "pred_cv" in ana.COMPARISONS
    assert comparison["kind"] == "pred_cv"
    assert comparison["paired_planners"] == list(PREDICTIVE)
    assert "constant-velocity predictor minus learned predictor" in comparison["reading"]
    shift = comparison["planners"]["prediction_planner"]
    assert shift["completion"]["delta"] == pytest.approx(0.5)
    assert shift["collision"]["delta"] == pytest.approx(-0.5)


@pytest.mark.parametrize(
    ("arm_planners", "arm_scenarios"),
    [
        (("prediction_planner",), ("a", "b")),
        (PREDICTIVE, ("a",)),
    ],
    ids=["planner_missing", "scenario_missing"],
)
def test_pred_cv_needs_the_full_grid_of_both_planners(
    tmp_path: Path, arm_planners: tuple[str, ...], arm_scenarios: tuple[str, ...]
) -> None:
    """An arm run that lacks a predictive planner or part of main's grid is refused."""
    assert ana.PRED_CV_PLANNERS == PREDICTIVE
    grid = [row(s, k) for s in ("a", "b") for k in SEEDS]
    main = write_campaign(
        tmp_path / "main", dict.fromkeys((*PREDICTIVE, "goal"), grid), scenarios=["a", "b"]
    )
    arm_grid = [row(s, k) for s in arm_scenarios for k in SEEDS]
    other = write_campaign(
        tmp_path / "other", dict.fromkeys(arm_planners, arm_grid), scenarios=list(arm_scenarios)
    )
    with pytest.raises(ana.AnalysisRefused) as exc:
        analyze(main, compare_root=other, comparison="pred_cv")
    assert {blocker["code"] for blocker in exc.value.blockers} == {"unpaired_comparison"}
