"""Pedestrian-yielding sensitivity arms for 0.2.0: inattentive and late-reacting pedestrians.

Each arm is `_main` with only its name and one pedestrian setting changed. Analysis fixtures
are small synthetic campaigns; seeds are development seeds only.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

from robot_sf.benchmark import campaign_v0_2_0_analysis as ana
from robot_sf.benchmark.camera_ready._config import _load_campaign_scenarios
from robot_sf.planner.guarded_ppo import build_guarded_ppo_fallback
from robot_sf.training.scenario_loader import build_robot_config_from_scenario, load_scenarios
from tests.benchmark.test_campaign_v0_2_0_analysis import (
    SEEDS,
    _radius_runs,
    analyze,
    bind_arm,
    full_grid,
    refusal_codes,
    row,
    write_campaign,
)
from tests.benchmark.test_episode_inventory_v0_2_0 import _test_campaign
from tests.benchmark.test_foundation_planner_pedestrian_radius import _load_test_campaign, _resolve

pytestmark = pytest.mark.new_feature_no_base(
    reason="The parent has no pedestrian-yielding sensitivity arms."
)

ROOT = Path(__file__).resolve().parents[2]
STEM = "paper_experiment_matrix_v2_h600_s30_benchmark_data_v0_2_0"
PLAN = ROOT / "configs/benchmarks/campaign_v0_2_0_analysis.md"
ARMS = {
    "_ped_inattentive": (
        ("scenario_overrides", "simulation_config", "prf_config"),
        {"is_active": False},
    ),
    "_ped_late_reaction": (
        ("scenario_overrides", "simulation_config", "pedestrian_robot_reaction_delay_s"),
        0.5,
    ),
}


def _load(suffix: str) -> dict[str, Any]:
    return yaml.safe_load((ROOT / f"configs/benchmarks/{STEM}{suffix}.yaml").read_text("utf-8"))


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


@pytest.mark.parametrize("suffix", sorted(ARMS))
def test_arm_differs_from_main_only_in_name_and_one_setting(suffix):
    main, arm = _load("_main"), _load(suffix)
    path, value = ARMS[suffix]
    assert _differences(main, arm) == {("name",), path}
    assert arm["name"] == f"{STEM}{suffix}"
    node = arm
    for key in path:
        node = node[key]
    assert node == value
    assert arm["episode_inventory"] == main["episode_inventory"]
    assert arm["episode_inventory"]["expected_count"] == 20520


@pytest.mark.parametrize("suffix", sorted(ARMS))
def test_diff_check_refuses_any_other_change(suffix):
    main, arm = _load("_main"), _load(suffix)
    allowed = {("name",), ARMS[suffix][0]}
    for mutate in (
        lambda c: c["planners"].pop(),
        lambda c: c["seed_policy"].update(take=10),
        lambda c: c["scenario_overrides"]["robot_config"].update(radius=0.45),
        lambda c: c["scenario_overrides"]["simulation_config"].update(
            pedestrian_robot_line_of_sight=True
        ),
    ):
        changed = yaml.safe_load(yaml.safe_dump(arm))
        mutate(changed)
        assert not _differences(main, changed) <= allowed


def _resolved_profiles(suffix):
    campaign, scenarios = _load_test_campaign(ROOT / f"configs/benchmarks/{STEM}{suffix}.yaml")
    scenario = next(case for case in scenarios if case["name"] == "francis2023_narrow_hallway")
    return {planner.key: _resolve(planner, scenario) for planner in campaign.planners}


@pytest.mark.parametrize("suffix", sorted(ARMS))
def test_arm_resolved_planner_profiles_match_main(suffix):
    """Use the episode resolver on every planner, including Guarded PPO's fallback."""
    main = _resolved_profiles("_main")
    arm = _resolved_profiles(suffix)
    main_fallback = build_guarded_ppo_fallback(main["guarded_ppo"][1])
    arm_fallback = build_guarded_ppo_fallback(arm["guarded_ppo"][1])
    assert type(arm_fallback) is type(main_fallback)
    assert arm_fallback.config == main_fallback.config
    assert arm == main


@pytest.mark.parametrize(
    ("suffix", "active", "delay"),
    [("_main", True, 0.0), ("_ped_inattentive", False, 0.0), ("_ped_late_reaction", True, 0.5)],
)
def test_loaded_scene_carries_the_arm_setting(tmp_path, suffix, active, delay):
    """The setting reaches the simulation settings the campaign runner builds."""
    cfg = _test_campaign(tmp_path, suffix)
    (case,) = _load_campaign_scenarios(cfg)
    case["map_file"] = str(ROOT / case["map_file"])
    config = build_robot_config_from_scenario(case, scenario_path=cfg.scenario_matrix_path)
    sim = config.sim_config
    assert sim.prf_config.is_active is active
    assert sim.pedestrian_robot_reaction_delay_s == pytest.approx(delay)
    assert sim.pedestrian_robot_line_of_sight is False
    assert sim.resolved_pedestrian_robot_force_law == "karamouzas_2014_ttc_v1"
    assert case["robot_config"]["radius"] == pytest.approx(0.35)


def test_release_matrix_sets_no_pedestrian_reaction_of_its_own():
    """No scenario overrides the arm settings, so each arm treats every scene."""
    matrix = ROOT / "configs/scenarios/classic_interactions_francis2023_release_v0_2_0.yaml"
    keys = {"prf_config", "pedestrian_robot_reaction_delay_s", "pedestrian_robot_force_law"}
    for scenario in load_scenarios(matrix):
        assert not keys & set(scenario.get("simulation_config") or {}), scenario["name"]
        assert "peds_have_robot_repulsion" not in scenario, scenario["name"]


# ---------------------------------------------------------------- plan amendment


def test_plan_registers_both_arms_before_any_outcome():
    text = PLAN.read_text(encoding="utf-8")
    heading = "## Amendment 2026-12-11: pedestrians that do not give way"
    assert heading in text
    section = text.split(heading, 1)[1].split("\n## ", 1)[0]
    for needle in (
        "_ped_inattentive",
        "_ped_late_reaction",
        "0.5 s",
        "20,520",
        "41,040",
        "before any outcome",
        "--comparison ped_inattentive",
        "--comparison ped_late_reaction",
    ):
        assert needle in section, needle
    table = text.split("## Inputs and episode inventory", 1)[1].split("\n## ", 1)[0]
    assert "`_ped_inattentive`, `_ped_late_reaction`" in table


# ---------------------------------------------------------------- analysis


@pytest.mark.parametrize("kind", ["ped_inattentive", "ped_late_reaction"])
def test_arm_is_a_registered_paired_comparison(tmp_path, kind):
    assert kind in ana.COMPARISONS
    # Every pedestrian gives way in main; in the arm the robot collides in scenario b.
    arm_rows = [row("a", k) for k in SEEDS] + [row("b", k, "collision") for k in SEEDS]
    main = write_campaign(tmp_path / "main", {"p": full_grid(["a", "b"])}, scenarios=["a", "b"])
    other = write_campaign(tmp_path / "other", {"p": arm_rows}, scenarios=["a", "b"])
    comparison = analyze(main, compare_root=other, comparison=kind)["comparison"]
    assert comparison["kind"] == kind
    assert "minus main" in comparison["reading"]
    shift = comparison["planners"]["p"]
    assert shift["completion"]["delta"] == pytest.approx(-0.5)
    assert shift["collision"]["delta"] == pytest.approx(0.5)


@pytest.mark.parametrize("kind", ["ped_inattentive", "ped_late_reaction"])
def test_arm_rows_must_record_the_registered_treatment(tmp_path, kind):
    """A run whose rows record main's pedestrian response cannot pass as the arm."""
    assert ana.comparison_treatment(kind)
    main, other = _radius_runs(tmp_path, kind)
    assert analyze(main, compare_root=other, comparison=kind, bind=False)["comparison"]
    bind_arm(other, kind, reference_for=kind)
    with pytest.raises(ana.AnalysisRefused) as exc:
        analyze(main, compare_root=other, comparison=kind, bind=False)
    assert refusal_codes(exc) == {"comparison_arm_mismatch"}
    assert {b["source"] for b in exc.value.blockers} == {"episode_rows"}


@pytest.mark.parametrize("kind", ["ped_inattentive", "ped_late_reaction"])
def test_arm_needs_the_full_reference_grid(tmp_path, kind):
    """An arm run that lacks a planner of main is refused instead of pairing a subset."""
    grid = full_grid(["a"])
    main = write_campaign(tmp_path / "main", {"x": grid, "y": grid}, scenarios=["a"])
    other = write_campaign(tmp_path / "arm", {"x": grid}, scenarios=["a"])
    with pytest.raises(ana.AnalysisRefused) as exc:
        analyze(main, compare_root=other, comparison=kind)
    assert refusal_codes(exc) == {"unpaired_comparison"}


# ---------------------------------------------------------------- per-row physics record


@pytest.mark.parametrize(
    ("setting", "recorded"),
    [
        ({}, {}),
        ({"prf_config": {"is_active": False}}, {}),
        ({"pedestrian_robot_reaction_delay_s": 0.5}, {"reaction_delay_s": 0.5}),
        ({"pedestrian_robot_line_of_sight": True}, {"line_of_sight": True}),
    ],
)
def test_row_physics_records_a_reaction_setting_only_when_set(setting, recorded):
    """Rows of the default model keep their record; each arm names its treatment."""
    from robot_sf.benchmark.effective_physics import (
        capture_effective_physics,
        validate_effective_physics,
    )
    from robot_sf.benchmark.map_runner.map_runner_env import build_env_config
    from robot_sf.gym_env.environment_factory import make_robot_env

    matrix = ROOT / "configs/scenarios/classic_interactions_francis2023_release_v0_2_0.yaml"
    scenario = next(
        dict(s) for s in load_scenarios(matrix) if s["name"] == "francis2023_narrow_hallway"
    )
    scenario["simulation_config"] = {**scenario["simulation_config"], **setting}
    env = make_robot_env(
        config=build_env_config(scenario, scenario_path=matrix), seed=1001, debug=False
    )
    try:
        env.reset(seed=1001)
        snapshot = capture_effective_physics(env)
        validate_effective_physics(snapshot, env=env)
    finally:
        env.close()
    law = snapshot["release_design_parameters"]["pedestrian_robot_force_law"]
    assert law["enabled"] is not (setting == {"prf_config": {"is_active": False}})
    assert {k: law[k] for k in ("reaction_delay_s", "line_of_sight") if k in law} == recorded
