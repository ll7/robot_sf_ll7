"""The 0.2.0 RQ3 rerun campaigns bind every guard x escape x plant arm of the three amendments."""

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
from robot_sf.benchmark.map_runner_policies.map_runner_policy_resolution import (
    _resolve_policy_search_candidate_runtime,
)
from robot_sf.training.scenario_loader import build_robot_config_from_scenario
from scripts.benchmark.run_issue_9748_v4_tuning import _hash_mapping

ROOT = Path(__file__).resolve().parents[2]
BENCHMARKS = ROOT / "configs/benchmarks"
STEM = "paper_experiment_matrix_v2_h600_s30_benchmark_data_v0_2_0"
BINDINGS = (
    ROOT / "configs/benchmarks/releases/benchmark_data_release_0_2_0_rq3_ablation_bindings.yaml"
)
AMENDMENT_2 = ROOT / "docs/benchmark/release_0_2_0_rq3_amendment_2.md"
AMENDMENT_3 = ROOT / "docs/benchmark/release_0_2_0_rq3_amendment_3.md"
EXPECTED_COUNT = {"P1": 13680, "P0": 12000}
PLANTS = ("P1", "P0")
ARMS = {"G0E0": (True, False), "G0E1": (True, True), "G1E0": (False, False), "G1E1": (False, True)}
ESCAPE_SWITCHES = (
    "static_clearance_escape_enabled",
    "static_recenter_enabled",
    "static_corridor_transit_enabled",
    "corridor_subgoal_enabled",
)
GUARD_SWITCH = "ablation_disable_hard_guard"
# Public development seeds stand in for the sealed evaluation set, which is never opened here.
DEV_SEEDS = list(range(1001, 1031))


def _yaml(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _campaign_path(plant: str) -> Path:
    return BENCHMARKS / f"{STEM}_rq3_{plant}.yaml"


def _merge(base: dict[str, Any], extra: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in extra.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _resolve(path: Path) -> dict[str, Any]:
    algo, resolved = _resolve_policy_search_candidate_runtime(
        default_algo="hybrid_rule_local_planner",
        algo_config_path=str(path),
        scenario={"name": "__default__"},
        algo_config=_yaml(path),
    )
    assert algo == "hybrid_rule_local_planner"
    assert resolved["planner_variant"] == "hybrid_rule_v4_clearance_braking"
    return resolved


def _load(monkeypatch: pytest.MonkeyPatch, plant: str):
    monkeypatch.setattr(campaign_config, "_resolve_seed_override", lambda _policy: DEV_SEEDS)
    cfg = campaign_config.load_campaign_config(_campaign_path(plant))
    return cfg, campaign_config._load_campaign_scenarios(cfg, ROOT)


@pytest.mark.parametrize("plant", PLANTS)
def test_campaign_inherits_the_parent_and_binds_its_plant(
    monkeypatch: pytest.MonkeyPatch, plant: str
) -> None:
    """Both campaigns use the bound matrix and inherit the parent's shared settings."""
    bindings = _yaml(BINDINGS)
    parent = _yaml(ROOT / bindings["parent"]["campaign_config"])
    campaign = _yaml(_campaign_path(plant))
    expected = dict(parent)
    # The table names the ten planners of the study. Here the arms are hybrids, whose profiles only
    # drive forward.
    expected.pop("backward_driving")
    expected["scenario_matrix"] = bindings["parent"]["scenario_matrix"]
    expected["name"] = f"{STEM}_rq3_{plant}"
    expected["episode_inventory"] = {
        **parent["episode_inventory"],
        "expected_count": EXPECTED_COUNT[plant],
    }
    expected["planners"] = campaign["planners"]
    if plant == "P0":
        p0 = bindings["plant"]["P0"]
        # Amendment 3: P0 runs the parent's scenarios minus the route-infeasible cells.
        excluded = set(p0["excluded_scenarios"])
        expected["scenario_candidates"] = [
            scenario["name"]
            for scenario in _load(monkeypatch, "P1")[1]
            if scenario["name"] not in excluded
        ]
        source = _yaml(ROOT / p0["settings_source"])
        settings = {key: source.get(key) or {} for key in p0["take"]}
        expected.pop("scenario_defaults")
        if settings["scenario_defaults"]:
            expected["scenario_defaults"] = settings["scenario_defaults"]
        expected["scenario_overrides"] = _merge(
            settings["scenario_overrides"], p0["compatibility_overrides"]
        )
    assert campaign == expected
    # Seeds come from the parent's sealed release set, referred to by name only.
    assert campaign["seed_policy"] == parent["seed_policy"]
    assert campaign["seed_policy"]["seed_set"] == "release_eval_0_2_0"


@pytest.mark.parametrize("plant", PLANTS)
def test_every_arm_resolves_with_its_bound_switches(plant: str) -> None:
    """Each controller runs four arms; only the guard and escape switches move."""
    bindings = _yaml(BINDINGS)
    planners = {entry["key"]: entry for entry in _yaml(_campaign_path(plant))["planners"]}
    assert len(planners) == 2 * len(ARMS)
    for controller in bindings["controllers"]:
        frozen = _resolve(ROOT / controller["algo_config"])
        assert _hash_mapping(frozen) == controller["effective_config_sha256"]
        for arm, (guard_off, escape_on) in ARMS.items():
            entry = planners[f"{controller['main_planner_key']}_{arm}"]
            assert entry["algo"] == "hybrid_rule_local_planner"
            resolved = _resolve(ROOT / entry["algo_config"])
            if arm == "G1E1":
                assert entry["algo_config"] == controller["algo_config"]
                assert _hash_mapping(resolved) == controller["effective_config_sha256"]
                continue
            assert resolved.get(GUARD_SWITCH, False) is guard_off
            for switch in ESCAPE_SWITCHES:
                assert resolved.get(switch, False) is (
                    frozen.get(switch, False) if escape_on else False
                ), (arm, switch)
            moved = {GUARD_SWITCH, *ESCAPE_SWITCHES}
            assert {k: v for k, v in resolved.items() if k not in moved} == {
                k: v for k, v in frozen.items() if k not in moved
            }, arm


def test_plants_share_scenarios_and_bind_radius_and_reverse(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P1 lists all 57 scenarios; P0 the same minus amendment 3's seven route-infeasible cells."""
    bindings = _yaml(BINDINGS)
    loaded = {plant: _load(monkeypatch, plant)[1] for plant in PLANTS}
    names = [scenario["name"] for scenario in loaded["P1"]]
    assert len(names) == len(set(names)) == 57
    excluded = bindings["plant"]["P0"]["excluded_scenarios"]
    assert len(excluded) == len(set(excluded)) == 7
    assert set(excluded) <= set(names)
    assert [scenario["name"] for scenario in loaded["P0"]] == [
        name for name in names if name not in set(excluded)
    ]
    primary = _yaml(ROOT / bindings["groups"]["primary_source"])
    primary_names = {name for members in primary.values() for name in members}
    # The original groups are complete under both plants, so M covers all of them.
    assert primary_names <= {scenario["name"] for scenario in loaded["P0"]}
    assert set(bindings["plant_analysis"]["moderation_groups"]) == set(primary)
    assert set(bindings["groups"]["width_scaled_confinement"]) <= set(names)
    for plant, scenarios in loaded.items():
        radius = bindings["plant"][plant]["expected_robot_radius_m"]
        for scenario in scenarios:
            config = build_robot_config_from_scenario(
                scenario, scenario_path=ROOT / "campaign.yaml"
            ).robot_config
            assert config.radius == radius, (plant, scenario["name"])
            if plant == "P0":
                assert config.limited_reverse is False, scenario["name"]


@pytest.mark.parametrize("plant", PLANTS)
def test_campaign_passes_the_route_clearance_preflight(
    monkeypatch: pytest.MonkeyPatch, plant: str
) -> None:
    """Every listed scenario has a route the plant's robot body can follow (issue #3628)."""
    _cfg, scenarios = _load(monkeypatch, plant)
    _assert_route_clearance_feasible(_build_route_clearance_warnings(scenarios))


def test_p1_replays_the_registered_doorway(monkeypatch: pytest.MonkeyPatch) -> None:
    """The completed RQ3 runs used the 0.80 m opening and the 0.45 m plant."""
    _, scenarios = _load(monkeypatch, "P1")
    doorway = next(row for row in scenarios if row["name"] == "francis2023_narrow_doorway")
    assert Path(doorway["map_file"]).name == "francis2023_narrow_doorway_foundation_v1.svg"
    assert doorway["infeasibility_probe"]["opening_width_m"] == 0.80
    assert doorway["robot_config"]["radius"] == 0.45
    warnings = _build_route_clearance_warnings([doorway])
    assert warnings and warnings[0]["declared_infeasibility_probe"]


def test_excluded_cells_are_exactly_the_route_infeasible_ones(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Under the legacy plant, the parent's scenarios fail the preflight in exactly these cells."""
    bindings = _yaml(BINDINGS)
    cfg = campaign_config.load_campaign_config(_campaign_path("P0"))
    monkeypatch.setattr(campaign_config, "_resolve_seed_override", lambda _policy: DEV_SEEDS[:1])
    full = campaign_config._load_campaign_scenarios(
        dataclasses.replace(
            cfg, scenario_candidates=dataclasses.replace(cfg.scenario_candidates, names=())
        ),
        ROOT,
    )
    infeasible = {
        row["scenario"]
        for row in _build_route_clearance_warnings(full)
        if row["min_clearance_margin_m"] < 0.0 and not row.get("declared_infeasibility_probe")
    }
    assert infeasible == set(bindings["plant"]["P0"]["excluded_scenarios"])


def test_episode_count_matches_amendment_3(monkeypatch: pytest.MonkeyPatch) -> None:
    """P1 registers 13,680 episodes and P0 12,000; together they are amendment 3's 25,680."""
    monkeypatch.setattr(episode_inventory, "sha256_file", lambda _path: "0" * 64)
    counts = {}
    for plant in PLANTS:
        cfg, scenarios = _load(monkeypatch, plant)
        inventory = episode_inventory.build_inventory(cfg, scenarios)
        counts[plant] = len(inventory["episode_keys"])
        assert cfg.episode_inventory.expected_count == counts[plant]
    text = AMENDMENT_3.read_text(encoding="utf-8")
    stated = re.search(r"RQ3 robot arms after this amendment\*\* \| \*\*([\d,]+)\*\*", text)
    assert stated is not None
    assert counts == EXPECTED_COUNT
    assert sum(counts.values()) == int(stated.group(1).replace(",", "")) == 25680
