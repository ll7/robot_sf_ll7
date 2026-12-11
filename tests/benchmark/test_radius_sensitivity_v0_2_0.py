"""0.2.0 main radius 0.35 m, the radius sensitivity arms and the doorway probe that blocks them."""

from __future__ import annotations

import math
from copy import deepcopy
from pathlib import Path

import pytest
import yaml

from robot_sf.benchmark.camera_ready._route_clearance import (
    _assert_route_clearance_feasible,
    _build_route_clearance_warnings,
)
from robot_sf.benchmark.scenario import doorway_probe
from robot_sf.benchmark.spawn_preflight import _verified_main_grid_probe
from robot_sf.common import robot_defaults
from robot_sf.training.scenario_loader import load_scenarios

pytestmark = pytest.mark.new_feature_no_base(
    reason="The parent has no 0.35 m main radius or radius sensitivity arms."
)

ROOT = Path(__file__).resolve().parents[2]
BENCHMARKS = ROOT / "configs/benchmarks"
STEM = "paper_experiment_matrix_v2_h600_s30_benchmark_data_v0_2_0"
RELEASE_MATRIX = ROOT / "configs/scenarios/classic_interactions_francis2023_release_v0_2_0.yaml"
TRAINING = ROOT / "configs/training/ppo"
RADIUS_ARMS = {"_radius_030": 0.30, "_radius_040": 0.40, "_radius_045": 0.45}
# Configs whose header says every key except these equals _main.
MAIN_COPIES = (
    "_speed_spread",
    "_legacy_planner_caps",
    "_rq3_P1",
    "_ppo_retrained",
    "_ppo_replacement",
)


def _load(suffix: str) -> dict:
    return yaml.safe_load((BENCHMARKS / f"{STEM}{suffix}.yaml").read_text(encoding="utf-8"))


def _flatten(value, prefix=""):
    if isinstance(value, dict):
        out = {}
        for key, item in value.items():
            out.update(_flatten(item, f"{prefix}.{key}" if prefix else str(key)))
        return out
    return {prefix: value}


def test_default_radius_is_half_the_vehicle_length():
    """0.35 m is half the 697 mm length of the reference delivery robot."""
    assert robot_defaults.DEFAULT_ROBOT_RADIUS == pytest.approx(0.35)
    assert robot_defaults.get_default_robot_radius() == pytest.approx(0.35)
    assert robot_defaults.RADIUS_SENSITIVITY_SERIES_M == (0.30, 0.35, 0.40, 0.45)
    assert robot_defaults.DEFAULT_ROBOT_RADIUS in robot_defaults.RADIUS_SENSITIVITY_SERIES_M
    assert robot_defaults.LEGACY_0_0_8_ROBOT_RADIUS == 1.0


def test_main_and_release_matrix_use_the_default_radius():
    """The campaign override and the release matrix both carry the single default."""
    assert _load("_main")["scenario_overrides"]["robot_config"]["radius"] == pytest.approx(
        robot_defaults.DEFAULT_ROBOT_RADIUS
    )
    raw = yaml.safe_load(RELEASE_MATRIX.read_text(encoding="utf-8"))
    assert raw["scenario_overrides"]["robot_config"]["radius"] == pytest.approx(
        robot_defaults.DEFAULT_ROBOT_RADIUS
    )
    for scenario in load_scenarios(RELEASE_MATRIX):
        assert scenario["robot_config"]["radius"] == pytest.approx(0.35), scenario["name"]


@pytest.mark.parametrize("suffix", MAIN_COPIES)
def test_main_copies_follow_the_main_radius(suffix):
    """Arms declared as copies of _main use its radius."""
    assert _load(suffix)["scenario_overrides"]["robot_config"]["radius"] == pytest.approx(0.35)


@pytest.mark.parametrize(("suffix", "radius"), sorted(RADIUS_ARMS.items()))
def test_radius_arm_differs_from_main_only_in_name_and_radius(suffix, radius):
    """Each sensitivity arm is _main with only its name and robot radius changed."""
    main = _flatten(_load("_main"))
    arm = _flatten(_load(suffix))
    changed = {key for key in main.keys() | arm.keys() if main.get(key) != arm.get(key)}
    assert changed == {"name", "scenario_overrides.robot_config.radius"}
    assert arm["name"] == f"{STEM}{suffix}"
    assert arm["scenario_overrides.robot_config.radius"] == pytest.approx(radius)
    assert radius in robot_defaults.RADIUS_SENSITIVITY_SERIES_M


def test_radius_arms_cover_the_series():
    """Main plus the three arms are exactly the registered series."""
    radii = sorted([0.35, *RADIUS_ARMS.values()])
    assert tuple(radii) == robot_defaults.RADIUS_SENSITIVITY_SERIES_M


def test_probe_opening_blocks_the_smallest_disc_and_passes_the_pedestrian():
    """The opening lies midway between the pedestrian gate and the smallest series disc."""
    smallest = min(robot_defaults.RADIUS_SENSITIVITY_SERIES_M)
    ped = doorway_probe.PROBE_PEDESTRIAN_RADIUS_M
    assert ped == pytest.approx(0.28)
    probe = doorway_probe.FOUNDATION_PROBE
    assert doorway_probe.FOUNDATION_DOOR_WIDTH_M == pytest.approx(smallest + ped)
    assert probe["opening_width_m"] == pytest.approx(0.58)
    assert probe["robot_diameter_m"] == pytest.approx(2.0 * smallest)
    assert probe["required_width_with_margin_m"] == pytest.approx(probe["robot_diameter_m"] + 0.20)
    assert 2.0 * ped < probe["opening_width_m"]
    for radius in robot_defaults.RADIUS_SENSITIVITY_SERIES_M:
        assert probe["opening_width_m"] < 2.0 * radius - 0.019


def _probe_row(radius: float) -> dict:
    row = next(
        r for r in load_scenarios(RELEASE_MATRIX) if r["name"] == "francis2023_narrow_doorway"
    )
    row["robot_config"] = {**row["robot_config"], "radius": radius}
    return row


@pytest.mark.parametrize("radius", [0.30, 0.35, 0.40, 0.45])
def test_probe_gates_verify_the_declaration_for_every_series_radius(radius):
    """Spawn and route gates accept the probe at each radius with negative clearance."""
    probe = _probe_row(radius)
    assert _verified_main_grid_probe(probe, RELEASE_MATRIX)
    probe["map_file"] = str((RELEASE_MATRIX.parent / probe["map_file"]).resolve())
    warnings = _build_route_clearance_warnings([probe])
    assert warnings[0]["min_clearance_margin_m"] == pytest.approx(0.29 - radius, abs=1e-6)
    assert warnings[0]["declared_infeasibility_probe"] is True
    _assert_route_clearance_feasible(warnings)


def test_probe_declaration_refuses_a_disc_the_opening_does_not_block():
    """A radius below the declared smallest disc is not covered by the declaration."""
    assert not _verified_main_grid_probe(_probe_row(0.25), RELEASE_MATRIX)
    changed = _probe_row(0.35)
    changed["infeasibility_probe"] = deepcopy(changed["infeasibility_probe"])
    changed["infeasibility_probe"]["opening_width_m"] = 0.80
    assert not _verified_main_grid_probe(changed, RELEASE_MATRIX)


def test_previous_probe_map_bytes_are_kept():
    """The 0.80 m map stays byte-identical as the record of the earlier runs."""
    from robot_sf.benchmark.identity.hash_utils import sha256_file

    old = ROOT / "maps/successor_svg_maps/francis2023_narrow_doorway_foundation_v1.svg"
    assert sha256_file(old) == "ec98c9dd6bea4c394a7e22139877bab2f59a27ec6cceef9fe815ed47decde108"


def test_foundation_register_records_the_new_radius_and_probe():
    """F-11 and F-18 of the register state the 0.35 m plant and the 0.50 m probe."""
    register = yaml.safe_load(
        (BENCHMARKS / "releases/foundation_register_v0_2_0.yaml").read_text(encoding="utf-8")
    )
    rows = {row["id"]: row for row in register["entries"]}
    assert rows["F-11"]["value"]["scenario_params.effective_robot_plant.radius"] == 0.35
    assert rows["F-11"]["value"]["effective_physics.clearance_definition.robot_radius_m"] == 0.35
    probe = rows["F-18"]["value"]["scenario_params.infeasibility_probe"]["$by_scenario"][
        "francis2023_narrow_doorway"
    ]
    assert probe == doorway_probe.FOUNDATION_PROBE


def _training(name: str) -> dict:
    from scripts.training.train_ppo import _load_expert_training_config_mapping

    return _load_expert_training_config_mapping(TRAINING / name)


@pytest.mark.parametrize(
    ("new", "old", "policy_id"),
    [
        (
            "expert_ppo_release_contract_b_v0_2_0_radius_035.yaml",
            "expert_ppo_release_contract_b_v0_2_0.yaml",
            "ppo_release_contract_b_v0_2_0_radius_035",
        ),
        (
            "expert_ppo_release_contract_b_v0_2_0_impulse_radius_035.yaml",
            "expert_ppo_release_contract_b_v0_2_0_impulse.yaml",
            "ppo_release_contract_b_v0_2_0_impulse_radius_035",
        ),
    ],
)
def test_radius_035_training_recipe_changes_only_world_and_policy_id(new, old, policy_id):
    """The 0.35 m recipes train in _main; the 0.45 m recipes keep their 0.45 m world."""
    new_cfg = _training(new)
    old_cfg = _training(old)
    changed = {
        key for key in new_cfg.keys() | old_cfg.keys() if new_cfg.get(key) != old_cfg.get(key)
    }
    assert changed == {"campaign_world", "policy_id"}
    assert new_cfg["policy_id"] == policy_id
    assert Path(new_cfg["campaign_world"]).name == f"{STEM}_main.yaml"
    assert Path(old_cfg["campaign_world"]).name == f"{STEM}_radius_045.yaml"
    assert "training_master_seed" not in new_cfg  # supplied and logged per run at launch


def test_radius_035_training_world_resolves_to_035():
    """The resolved training world carries the 0.35 m robot in every scene."""
    from robot_sf.training.ppo_campaign_world import load_campaign_world

    cfg = _training("expert_ppo_release_contract_b_v0_2_0_radius_035.yaml")
    world = (TRAINING / cfg["campaign_world"]).resolve()
    _, scenes = load_campaign_world(world)
    assert scenes
    assert all(math.isclose(s["robot_config"]["radius"], 0.35) for s in scenes)
