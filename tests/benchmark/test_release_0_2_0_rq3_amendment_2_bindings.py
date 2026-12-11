"""Bindings of the second 0.2.0 RQ3 amendment resolve against the 0.2.0 inputs."""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

import pytest
import yaml

import robot_sf.benchmark.camera_ready._config as campaign_config
from robot_sf.training.scenario_loader import build_robot_config_from_scenario

ROOT = Path(__file__).resolve().parents[2]
BINDINGS = (
    ROOT / "configs/benchmarks/releases/benchmark_data_release_0_2_0_rq3_ablation_bindings.yaml"
)
DEV_SEED = 1001


def _bindings() -> dict[str, Any]:
    return yaml.safe_load(BINDINGS.read_text(encoding="utf-8"))


def _merge(base: dict[str, Any], extra: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in extra.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _plant_scenarios(
    monkeypatch: pytest.MonkeyPatch, plant: str, *, compatibility: bool = True
) -> list[dict[str, Any]]:
    """Resolve the parent's scenarios with one plant, on a development seed only."""
    bindings = _bindings()
    monkeypatch.setattr(campaign_config, "_resolve_seed_override", lambda _policy: [DEV_SEED])
    parent = bindings["parent"]
    cfg = campaign_config.load_campaign_config(ROOT / parent["campaign_config"])
    cfg = dataclasses.replace(cfg, scenario_matrix_path=ROOT / parent["scenario_matrix"])
    if plant == "P0":
        p0 = bindings["plant"]["P0"]
        source = yaml.safe_load((ROOT / p0["settings_source"]).read_text(encoding="utf-8"))
        settings = {key: source.get(key) or {} for key in p0["take"]}
        overrides = settings["scenario_overrides"]
        if compatibility:
            overrides = _merge(overrides, p0["compatibility_overrides"])
        cfg = dataclasses.replace(
            cfg, scenario_defaults=settings["scenario_defaults"], scenario_overrides=overrides
        )
    return campaign_config._load_campaign_scenarios(cfg, ROOT)


def test_parent_controllers_and_plant_sources_exist() -> None:
    bindings = _bindings()
    assert (ROOT / bindings["parent"]["campaign_config"]).is_file()
    assert (ROOT / bindings["parent"]["scenario_matrix"]).is_file()
    for controller in bindings["controllers"]:
        assert (ROOT / controller["algo_config"]).is_file()
    assert (ROOT / bindings["plant"]["P0"]["settings_source"]).is_file()
    assert bindings["plant"]["P1"]["source"] == "parent"


def test_width_scaled_group_matches_scenario_matrix(monkeypatch: pytest.MonkeyPatch) -> None:
    bindings = _bindings()
    names = [scenario["name"] for scenario in _plant_scenarios(monkeypatch, "P1")]
    scaled = bindings["groups"]["width_scaled_confinement"]
    assert len(scaled) == len(set(scaled)) == 7
    assert set(scaled) == {name for name in names if name.endswith("_scaled_v1")}
    primary = yaml.safe_load((ROOT / bindings["groups"]["primary_source"]).read_text("utf-8"))
    primary_names = {name for members in primary.values() for name in members}
    assert primary_names <= set(names)
    assert not primary_names & set(scaled)


def test_plants_share_scenarios_and_bind_their_radius(monkeypatch: pytest.MonkeyPatch) -> None:
    bindings = _bindings()
    p1 = _plant_scenarios(monkeypatch, "P1")
    p0 = _plant_scenarios(monkeypatch, "P0")
    assert [s["name"] for s in p0] == [s["name"] for s in p1]
    assert len(p1) == 57
    for scenario in p0 + p1:
        assert scenario["seeds"] == [DEV_SEED]
    expected = {
        "P1": bindings["plant"]["P1"]["expected_robot_radius_m"],
        "P0": bindings["plant"]["P0"]["expected_robot_radius_m"],
    }
    for plant, scenarios in (("P1", p1), ("P0", p0)):
        for scenario in scenarios:
            config = build_robot_config_from_scenario(
                scenario, scenario_path=ROOT / "campaign.yaml"
            )
            assert config.robot_config.radius == expected[plant], scenario["name"]
            if plant == "P0":
                assert config.robot_config.limited_reverse is False


def test_legacy_plant_needs_the_reverse_compatibility_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scenario = _plant_scenarios(monkeypatch, "P0", compatibility=False)[0]
    with pytest.raises(ValueError, match="contradictory reverse settings"):
        build_robot_config_from_scenario(scenario, scenario_path=ROOT / "campaign.yaml")
