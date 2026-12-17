"""The frozen legacy-plant task groups match the two scenario matrices and the analysis accepts them."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from robot_sf.benchmark import campaign_v0_2_0_analysis as analysis
from robot_sf.training.scenario_loader import load_scenarios

ROOT = Path(__file__).resolve().parents[2]
GROUPS = ROOT / "configs/benchmarks/campaign_v0_2_0_legacy_plant_task_groups.yaml"
MATRIX_0_0_8 = ROOT / "configs/scenarios/classic_interactions_francis2023_release_0_0_8_v1.yaml"
MATRIX_0_2_0 = ROOT / "configs/scenarios/classic_interactions_francis2023_release_v0_2_0.yaml"
# Task fields of simulation_config; every other simulation and robot setting is plant.
TASK_SIMULATION_KEYS = ("ped_density",)
# Per-pedestrian plant or reading fields: speeds differ by design between the plants.
PLANT_PEDESTRIAN_KEYS = ("speed_m_s", "metadata")


def _pedestrians(scenario: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {k: v for k, v in ped.items() if k not in PLANT_PEDESTRIAN_KEYS}
        for ped in scenario.get("single_pedestrians") or []
    ]


def _task_change(old: dict[str, Any], new: dict[str, Any]) -> str:
    sim_old, sim_new = old.get("simulation_config") or {}, new.get("simulation_config") or {}
    if (
        old.get("map_file") != new.get("map_file")
        or old.get("map_id") != new.get("map_id")
        or _pedestrians(old) != _pedestrians(new)
        or any(sim_old.get(k) != sim_new.get(k) for k in TASK_SIMULATION_KEYS)
    ):
        return "changed"
    if sim_old.get("max_episode_steps") != sim_new.get("max_episode_steps"):
        return "time_budget_only"
    return "unchanged"


def _frozen() -> dict[str, list[str]]:
    return yaml.safe_load(GROUPS.read_text(encoding="utf-8"))


def test_task_groups_partition_the_shared_cells() -> None:
    groups = _frozen()
    assert set(groups) == {"changed", "time_budget_only", "unchanged"}
    listed = [cell for cells in groups.values() for cell in cells]
    old = {s["name"] for s in load_scenarios(MATRIX_0_0_8)}
    new = {s["name"] for s in load_scenarios(MATRIX_0_2_0)}
    assert len(listed) == len(set(listed)) == 48
    assert set(listed) == old == old & new


def test_task_groups_match_the_matrix_difference() -> None:
    old = {s["name"]: s for s in load_scenarios(MATRIX_0_0_8)}
    new = {s["name"]: s for s in load_scenarios(MATRIX_0_2_0)}
    derived: dict[str, list[str]] = {"changed": [], "time_budget_only": [], "unchanged": []}
    for name in sorted(old):
        derived[_task_change(old[name], new[name])].append(name)
    assert {k: sorted(v) for k, v in _frozen().items()} == derived


def test_analysis_loader_accepts_the_frozen_groups() -> None:
    groups = analysis._load_task_groups(GROUPS)
    assert sorted(groups["changed"]) == sorted(_frozen()["changed"])
    assert groups["unchanged"]
