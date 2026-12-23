"""Amendment 4: the radius-only plant P0r is the 0.2.0 plant P1 with the 1.0 m legacy radius."""

from __future__ import annotations

import dataclasses
import re
from pathlib import Path
from typing import Any

import pytest
import yaml

import robot_sf.benchmark.camera_ready._config as campaign_config
from robot_sf.benchmark.camera_ready import episode_inventory
from robot_sf.benchmark.camera_ready._route_clearance import (
    _assert_route_clearance_feasible,
    _build_route_clearance_warnings,
)
from robot_sf.sim.pedestrian_speed_model import AuthoredSpawnClearanceError
from robot_sf.training.scenario_loader import build_robot_config_from_scenario

ROOT = Path(__file__).resolve().parents[2]
BENCHMARKS = ROOT / "configs/benchmarks"
STEM = "paper_experiment_matrix_v2_h600_s30_benchmark_data_v0_2_0"
P1 = BENCHMARKS / f"{STEM}_rq3_P1.yaml"
P0R = BENCHMARKS / f"{STEM}_rq3_P0r.yaml"
BINDINGS = (
    ROOT / "configs/benchmarks/releases/benchmark_data_release_0_2_0_rq3_ablation_bindings.yaml"
)
AMENDMENT_4 = ROOT / "docs/benchmark/release_0_2_0_rq3_amendment_4.md"
EXPECTED_P0R_COUNT = 10800
# A robot of 1.0 m radius finds no goal under the later rule in one hallway, so P0r keeps the first.
GOAL_RULE = "scenario_overrides.simulation_config.robot_goal_sampling_policy"
# Public development seeds stand in for the sealed evaluation set, which is never opened here.
DEV_SEEDS = list(range(1001, 1031))


def _yaml(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _load(monkeypatch: pytest.MonkeyPatch, path: Path, seeds: list[int] = DEV_SEEDS):
    monkeypatch.setattr(campaign_config, "_resolve_seed_override", lambda _policy: seeds)
    cfg = campaign_config.load_campaign_config(path)
    return cfg, campaign_config._load_campaign_scenarios(cfg, ROOT)


def _flatten(mapping: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in mapping.items():
        dotted = f"{prefix}{key}"
        if isinstance(value, dict) and value:
            out.update(_flatten(value, f"{dotted}."))
        else:
            out[dotted] = value
    return out


def test_p0r_differs_from_p1_only_in_name_count_radius_and_scenarios() -> None:
    """The radius is the only plant change; name, count, scenario list and goal rule follow it."""
    p1, p0r = _flatten(_yaml(P1)), _flatten(_yaml(P0R))
    changed = {key for key in p1.keys() | p0r.keys() if p1.get(key) != p0r.get(key)}
    assert changed == {
        "name",
        "episode_inventory.expected_count",
        "scenario_overrides.robot_config.radius",
        "scenario_candidates",
        GOAL_RULE,
    }
    assert p1[GOAL_RULE] == "footprint_clearance_v2"
    assert GOAL_RULE not in p0r  # the scene files name footprint_clearance_v1
    assert p0r["name"] == f"{STEM}_rq3_P0r"
    assert p0r["scenario_overrides.robot_config.radius"] == 1.0
    assert p1["scenario_overrides.robot_config.radius"] == 0.45
    assert p0r["episode_inventory.expected_count"] == EXPECTED_P0R_COUNT
    # The legacy selector stays off: only the radius is legacy, not the drive or the forces.
    assert p0r["scenario_overrides.robot_config.legacy_release_0_0_8"] is False


def test_bindings_register_p0r_with_the_measured_exclusions() -> None:
    """P0r is P1 plus the radius; it drops P0's seven cells and five start-clearance cells."""
    bindings = _yaml(BINDINGS)
    plant = bindings["plant"]
    p0r = plant["P0r"]
    assert p0r["source"] == "P1"
    assert p0r["robot_config_overrides"] == {"radius": 1.0}
    assert p0r["expected_robot_radius_m"] == plant["P0"]["expected_robot_radius_m"] == 1.0
    excluded, start = set(p0r["excluded_scenarios"]), set(p0r["start_clearance_excluded"])
    assert len(excluded) == len(p0r["excluded_scenarios"]) == 12
    assert excluded == set(plant["P0"]["excluded_scenarios"]) | start
    assert not start & set(plant["P0"]["excluded_scenarios"])
    # Every registered group runs completely under P0r, so all radius readings are estimable.
    primary = _yaml(ROOT / bindings["groups"]["primary_source"])
    assert not excluded & {cell for cells in primary.values() for cell in cells}


def test_p0r_lists_the_p1_scenarios_without_its_exclusions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Same order as P1, without exactly the bound exclusions; every P0r cell also runs in P0."""
    excluded = set(_yaml(BINDINGS)["plant"]["P0r"]["excluded_scenarios"])
    p1_names = [s["name"] for s in _load(monkeypatch, P1)[1]]
    p0r_names = [s["name"] for s in _load(monkeypatch, P0R)[1]]
    assert p0r_names == [name for name in p1_names if name not in excluded]
    assert len(p0r_names) == 45
    p0_names = [s["name"] for s in _load(monkeypatch, BENCHMARKS / f"{STEM}_rq3_P0.yaml")[1]]
    assert set(p0r_names) <= set(p0_names)


def test_p0r_scenarios_resolve_the_p1_plant_with_the_legacy_radius(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every P0r scenario builds the P1 robot and simulation except radius and goal rule."""
    p1 = {s["name"]: s for s in _load(monkeypatch, P1)[1]}
    for scenario in _load(monkeypatch, P0R)[1]:
        built = build_robot_config_from_scenario(scenario, scenario_path=ROOT / "campaign.yaml")
        reference = build_robot_config_from_scenario(
            p1[scenario["name"]], scenario_path=ROOT / "campaign.yaml"
        )
        assert built.robot_config.radius == 1.0, scenario["name"]
        assert reference.robot_config.radius == 0.45, scenario["name"]
        assert dataclasses.replace(built.robot_config, radius=0.45) == reference.robot_config
        assert built.sim_config.robot_goal_sampling_policy == "footprint_clearance_v1"
        assert reference.sim_config.robot_goal_sampling_policy == "footprint_clearance_v2"
        same_goals = dataclasses.replace(
            reference.sim_config,
            robot_goal_sampling_policy=built.sim_config.robot_goal_sampling_policy,
        )
        assert built.sim_config == same_goals, scenario["name"]
        assert (
            built.sim_config.resolved_pedestrian_robot_force_law
            == reference.sim_config.resolved_pedestrian_robot_force_law
        )


def test_p0r_passes_the_route_clearance_preflight(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every listed P0r scenario has a route the 1.0 m robot body can follow (issue #3628)."""
    _cfg, scenarios = _load(monkeypatch, P0R)
    _assert_route_clearance_feasible(_build_route_clearance_warnings(scenarios))


def _full_p0r(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """Return all 57 parent scenarios under the P0r plant (no scenario_candidates filter)."""
    monkeypatch.setattr(campaign_config, "_resolve_seed_override", lambda _policy: DEV_SEEDS[:1])
    cfg = campaign_config.load_campaign_config(P0R)
    full = campaign_config._load_campaign_scenarios(
        dataclasses.replace(
            cfg, scenario_candidates=dataclasses.replace(cfg.scenario_candidates, names=())
        ),
        ROOT,
    )
    assert len(full) == 57
    return full


def test_p0r_route_exclusions_are_exactly_the_route_infeasible_cells(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With the 1.0 m radius on the P1 plant, routes fail in exactly amendment 3's seven cells."""
    p0r = _yaml(BINDINGS)["plant"]["P0r"]
    infeasible = {
        row["scenario"]
        for row in _build_route_clearance_warnings(_full_p0r(monkeypatch))
        if row["min_clearance_margin_m"] < 0.0 and not row.get("declared_infeasibility_probe")
    }
    assert infeasible == set(p0r["excluded_scenarios"]) - set(p0r["start_clearance_excluded"])


def test_p0r_start_exclusions_are_exactly_the_cells_that_refuse_to_load(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The authored-start check (#10644) refuses exactly the five bound cells with the 1.0 m robot."""
    refused = set()
    for scenario in _full_p0r(monkeypatch):
        try:
            build_robot_config_from_scenario(scenario, scenario_path=ROOT / "campaign.yaml")
        except AuthoredSpawnClearanceError:
            refused.add(scenario["name"])
    assert refused == set(_yaml(BINDINGS)["plant"]["P0r"]["start_clearance_excluded"])


def test_p0r_episode_count_matches_amendment_4(monkeypatch: pytest.MonkeyPatch) -> None:
    """P0r registers 2 controllers x 4 arms x 45 scenarios x 30 seeds = 10,800 episodes."""
    monkeypatch.setattr(episode_inventory, "sha256_file", lambda _path: "0" * 64)
    cfg, scenarios = _load(monkeypatch, P0R)
    count = len(episode_inventory.build_inventory(cfg, scenarios)["episode_keys"])
    assert count == cfg.episode_inventory.expected_count == EXPECTED_P0R_COUNT
    assert len(cfg.planners) == 8
    text = AMENDMENT_4.read_text(encoding="utf-8")
    stated = re.search(r"\| `P0r` arms \| ([\d,]+) \|", text)
    assert stated is not None
    assert int(stated.group(1).replace(",", "")) == count


def test_p0r_runs_the_p1_arms_and_seed_set() -> None:
    """Same eight planner entries and the same sealed seed set, referred to by name only."""
    p1, p0r = _yaml(P1), _yaml(P0R)
    assert p0r["planners"] == p1["planners"]
    assert p0r["seed_policy"] == p1["seed_policy"]
    assert p0r["seed_policy"]["seed_set"] == "release_eval_0_2_0"
