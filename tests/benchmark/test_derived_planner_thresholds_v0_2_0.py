"""Physical planner thresholds of the 0.2.0 release are recomputed from their formulas.

Maintainer ruling 2026-12-11: thresholds that depend on robot size, pedestrian size or
braking are derived from the 0.2.0 plant (robot radius 0.35 m, pedestrian radius 0.28 m,
braking 2.5 m/s^2, 0.1 s step); no planner gets a tuning budget. Each test below reads the
plant from its owning source, recomputes the threshold and compares it with the release
config. Amendment: configs/benchmarks/campaign_v0_2_0_analysis.md.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import pytest
import yaml
from pysocialforce.config import FOUNDATION_PED_RADIUS_M

from robot_sf.benchmark.map_runner_policies.map_runner_policy_resolution import (
    _resolve_policy_search_candidate_runtime,
    resolve_episode_policy_runtime,
)
from robot_sf.common import robot_defaults
from robot_sf.planner.hybrid_rule_local_planner import stopping_distance
from scripts.benchmark.run_issue_9748_v4_tuning import _effective_config_hash

ROOT = Path(__file__).resolve().parents[2]
BENCHMARKS = ROOT / "configs/benchmarks"
CANDIDATES = ROOT / "configs/policy_search/candidates"
STEM = "paper_experiment_matrix_v2_h600_s30_benchmark_data_v0_2_0"
HYBRIDS = (
    "hybrid_rule_v4_fast_progress_static_escape",
    "hybrid_rule_v4_fast_progress_static_escape_continuous",
)
# Every 0.2.0 arm that runs the 0.2.0 plant (or a radius of its series) with the main roster.
MAIN_PLANT_ARMS = (
    "",
    "_main",
    "_speed_spread",
    "_density_high",
    "_legacy_planner_caps",
    "_perfect_perception",
    "_norm_set",
    "_radius_030",
    "_radius_040",
    "_radius_045",
    "_wave_2",
    "_obs_noise_010",
    "_latency_200ms",
    "_ped_inattentive",
    "_ped_late_reaction",
)
# Hybrid v4 derivation (#9726): stopping distance with one control step of reaction, a
# 0.1 m margin, rounded up to 0.05 m; the moderate level keeps v3's 2.0 m social centre
# distance; the static-escape floor is the centre distance at which the disc touches a wall.
BRAKING_MARGIN_M = 0.1
LEVEL_GRID_M = 0.05
SOCIAL_CENTRE_DISTANCE_M = 2.0
# The frozen 0.0.8 values the same formulas give for the 0.0.8 plant.
LEGACY_PLANT = {"robot_radius": 1.0, "ped_radius": 0.4, "decel": 1.0, "dt": 0.1}
LEGACY_VALUES = {
    "v4_stop_clearance_human": 0.15,
    "v4_slow_clearance_human": 0.35,
    "v4_moderate_clearance_human": 0.6,
    "static_clearance_escape_min_clearance": 1.0,
}
DERIVED_KEYS = frozenset(LEGACY_VALUES)


def _yaml(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _main_plant() -> dict[str, float]:
    """Read the 0.2.0 plant from the main campaign and the shared physical defaults."""
    main = _yaml(BENCHMARKS / f"{STEM}_main.yaml")
    robot = main["scenario_overrides"]["robot_config"]
    simulation = main["scenario_overrides"]["simulation_config"]
    assert robot["radius"] == robot_defaults.DEFAULT_ROBOT_RADIUS
    assert simulation["ped_radius"] == FOUNDATION_PED_RADIUS_M
    assert robot["max_linear_decel"] == robot_defaults.DEFAULT_MAX_LINEAR_DECEL
    return {
        "robot_radius": float(robot["radius"]),
        "ped_radius": float(simulation["ped_radius"]),
        "decel": float(robot["max_linear_decel"]),
        "dt": float(main["dt"]),
    }


def _round_up(value: float) -> float:
    return round(math.ceil(round(value / LEVEL_GRID_M, 9)) * LEVEL_GRID_M, 6)


def hybrid_thresholds(plant: dict[str, float], params: dict[str, Any]) -> dict[str, float]:
    """Return the hybrid v4 physical thresholds for ``plant``.

    ``params`` supplies the speeds the levels protect (``very_slow_speed`` and
    ``moderate_speed`` of the v4 base config).
    """

    def level(speed: float) -> float:
        reach = stopping_distance(speed, plant["decel"], plant["dt"]) + BRAKING_MARGIN_M
        return _round_up(reach)

    return {
        "v4_stop_clearance_human": level(float(params["very_slow_speed"])),
        "v4_slow_clearance_human": level(float(params["moderate_speed"])),
        "v4_moderate_clearance_human": round(
            SOCIAL_CENTRE_DISTANCE_M - plant["robot_radius"] - plant["ped_radius"], 6
        ),
        "static_clearance_escape_min_clearance": plant["robot_radius"],
    }


def _hybrid_base() -> dict[str, Any]:
    return _yaml(ROOT / "configs/algos/hybrid_rule_v4_clearance_braking.yaml")


def test_formula_reproduces_the_frozen_0_0_8_values():
    """The same formulas give the frozen values for the 0.0.8 plant they were set for."""
    base = _hybrid_base()
    assert hybrid_thresholds(LEGACY_PLANT, base) == LEGACY_VALUES
    for key in ("v4_stop_clearance_human", "v4_slow_clearance_human"):
        assert base[key] == LEGACY_VALUES[key]
    assert base["v4_moderate_clearance_human"] == LEGACY_VALUES["v4_moderate_clearance_human"]


@pytest.mark.parametrize("key", HYBRIDS)
def test_hybrid_release_thresholds_match_the_formula(key):
    """The 0.2.0 hybrid candidates carry the thresholds the formulas give for 0.2.0."""
    base = _hybrid_base()
    derived = _yaml(CANDIDATES / f"{key}_s30_h600_release_0_2_0_derived.yaml")
    expected = hybrid_thresholds(_main_plant(), base)
    assert expected == {
        "v4_stop_clearance_human": 0.15,
        "v4_slow_clearance_human": 0.25,
        "v4_moderate_clearance_human": 1.37,
        "static_clearance_escape_min_clearance": 0.35,
    }
    assert {name: derived["params"][name] for name in DERIVED_KEYS} == expected


@pytest.mark.parametrize("key", HYBRIDS)
def test_hybrid_derived_candidate_changes_only_thresholds_and_successor_validity(key):
    """Keep the uniform controller pinned and limit the derived changes to the agreed set."""
    uniform_path = CANDIDATES / f"{key}_s30_h600_release_0_2_0_uniform.yaml"
    derived_path = CANDIDATES / f"{key}_s30_h600_release_0_2_0_derived.yaml"
    uniform, derived = _yaml(uniform_path), _yaml(derived_path)
    assert derived["base_config_path"] == uniform["base_config_path"]
    assert derived["algo"] == uniform["algo"]
    changed = {
        name
        for name in uniform["params"].keys() | derived["params"].keys()
        if uniform["params"].get(name) != derived["params"].get(name)
    }
    assert derived["params"]["env_overrides"] == {"include_goal_next_valid": True}
    assert derived["params"]["goal_next_validity_enabled"] is True
    assert changed - DERIVED_KEYS == {"env_overrides", "goal_next_validity_enabled"}
    assert {name: derived["params"][name] for name in DERIVED_KEYS - changed} == {
        name: _hybrid_base().get(name, uniform["params"].get(name))
        for name in DERIVED_KEYS - changed
    }
    freeze = derived["release_parameter_freeze"]
    assert freeze["status"] == "frozen"
    assert freeze["source_candidate_path"] == uniform_path.relative_to(ROOT).as_posix()
    assert freeze["effective_config_sha256"] == _effective_config_hash(
        manifest=derived, candidate_path=derived_path, scenario={"name": "__default__"}
    )


@pytest.mark.parametrize("suffix", MAIN_PLANT_ARMS)
def test_main_plant_arms_run_the_derived_hybrids(suffix):
    """Every arm on the 0.2.0 plant runs the derived hybrid candidates."""
    planners = {
        entry["key"]: entry
        for entry in _yaml(BENCHMARKS / f"{STEM}{suffix}.yaml")["planners"]
        if entry["algo"] == "hybrid_rule_local_planner"
    }
    assert {key: planners[key]["algo_config"].strip() for key in HYBRIDS} == {
        key: f"configs/policy_search/candidates/{key}_s30_h600_release_0_2_0_derived.yaml"
        for key in HYBRIDS
    }


def test_legacy_plant_keeps_the_values_derived_for_its_plant():
    """The 0.0.8 plant arm keeps the uniform candidates, whose values the formulas give there."""
    planners = {
        entry["key"]: entry["algo_config"].strip()
        for entry in _yaml(BENCHMARKS / f"{STEM}_legacy_plant.yaml")["planners"]
        if entry["algo"] == "hybrid_rule_local_planner"
    }
    for key in HYBRIDS:
        assert planners[key] == (
            f"configs/policy_search/candidates/{key}_s30_h600_release_0_2_0_uniform.yaml"
        )
        uniform = _yaml(CANDIDATES / f"{key}_s30_h600_release_0_2_0_uniform.yaml")
        resolved = {**_hybrid_base(), **uniform["params"]}
        assert {name: resolved[name] for name in DERIVED_KEYS} == hybrid_thresholds(
            LEGACY_PLANT, _hybrid_base()
        )


def _main_planner(key: str) -> dict[str, Any]:
    return next(
        entry
        for entry in _yaml(BENCHMARKS / f"{STEM}_main.yaml")["planners"]
        if entry["key"] == key
    )


# The other roster planners take body sizes from the world instead of their config. The
# configured 0.4 m pedestrian radii are fallbacks for the 0.0.8 plant only.
WORLD_PEDESTRIAN_RADIUS_FIELDS = {
    "prediction_planner": ("predictive_pedestrian_radius",),
    "predictive_cem": ("predictive_pedestrian_radius",),
    "risk_dwa": ("pedestrian_radius_m",),
    "orca": ("orca_pedestrian_radius_m",),
    "social_force": ("social_force_ped_v3_default_ped_radius",),
}


@pytest.mark.parametrize("key", sorted(WORLD_PEDESTRIAN_RADIUS_FIELDS))
def test_other_planners_bind_the_world_pedestrian_radius(key):
    """On the 0.2.0 plant every configured pedestrian radius resolves to the world radius."""
    entry = _main_planner(key)
    overrides = _yaml(BENCHMARKS / f"{STEM}_main.yaml")["scenario_overrides"]
    scenario = {
        "name": "case",
        "robot_config": dict(overrides["robot_config"]),
        "simulation_config": dict(overrides["simulation_config"]),
    }
    _, resolved = resolve_episode_policy_runtime(
        default_algo=entry["algo"],
        algo_config_path=entry["algo_config"],
        scenario=scenario,
        seed=1001,
        algo_config=_yaml(ROOT / entry["algo_config"]),
    )
    for dotted in WORLD_PEDESTRIAN_RADIUS_FIELDS[key]:
        value: Any = resolved
        for part in dotted.split("."):
            value = value[part]
        assert value == _main_plant()["ped_radius"], dotted


def test_sampling_near_field_distance_stays_inert():
    """SocNav sampling's radius-derived near-field distance only scales a disabled term."""
    entry = _main_planner("socnav_sampling")
    # Resolve the profile as the runner does: the 0.2.0 release profile is a wrapper whose
    # ``base_config_path`` holds the sampling settings.
    algo, config = _resolve_policy_search_candidate_runtime(
        default_algo=entry["algo"],
        algo_config_path=str(ROOT / entry["algo_config"]),
        scenario={},
        config_root=ROOT,
    )
    assert algo == "socnav_sampling"
    assert config["sampling_repulsion_weight"] == 0.0
    assert "sampling_near_field_surface_distance" not in config
