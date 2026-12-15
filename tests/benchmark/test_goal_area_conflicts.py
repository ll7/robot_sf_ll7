"""Regression cases for pedestrian sources and fixed destinations at robot arrivals."""

import pytest
import yaml

from robot_sf.benchmark import spawn_preflight as preflight
from robot_sf.common.artifact_paths import get_repository_root
from robot_sf.training.scenario_loader import build_robot_config_from_scenario

ROOT = get_repository_root()
MATRICES = ROOT / "configs/scenarios"
MAIN = MATRICES / "classic_interactions_francis2023_release_v0_2_0.yaml"
WAVE = MATRICES / "footway_wave_2_v0_2_0.yaml"
DOUBLE = "classic_realworld_double_bottleneck_high"


def _resolve(row, matrix):
    config = build_robot_config_from_scenario(row, scenario_path=matrix)
    (world,) = config.map_pool.map_defs.values()
    return world, config.sim_config


def _scene(name, matrix=MAIN):
    row = next(row for row in preflight._load_matrix(matrix) if row["name"] == name)
    return _resolve(row, matrix)


def _hits(world, settings):
    return {hit["subject"]: hit for hit in preflight.goal_area_warnings(world, settings)}


def test_double_bottleneck_has_no_source_departure_or_parking_at_arrival():
    world, settings = _scene(DOUBLE)
    hits = sorted(_hits(world, settings))
    assert not hits, ", ".join(hits)


def test_empty_control_and_route_respawn():
    world, settings = _scene("classic_bottleneck_low")
    assert not world.single_pedestrians
    assert _hits(world, settings)["zone_0"]["kind"] == "inactive_source"
    settings.ped_density_by_difficulty[settings.difficulty] = 0.1
    assert _hits(world, settings)["zone_0"]["kind"] == "repeated_source"
    # A route ends in a respawn, even if its last waypoint lies inside the goal.
    assert not any(key.startswith("end_") for key in _hits(world, settings))


def test_inclusive_thresholds_use_distance_to_rectangle():
    world, settings = _scene("francis2023_frontal_approach")
    (actor,) = world.single_pedestrians
    assert _hits(world, settings)["start_h1"]["distance_m"] == 1
    world.robot_goal_zones = [((0, 0), (2, 0), (2, 2))]
    actor.start, actor.goal = (2.6, 2.8), (6, 1)
    hits = _hits(world, settings)
    assert hits["start_h1"]["distance_m"] == pytest.approx(1)
    assert hits["end_h1"]["distance_m"] == 4
    actor.start, actor.goal = (2.8, 2.8), (6, 2.1)
    assert not _hits(world, settings)


def test_poi_and_replaced_list_do_not_leak_into_robot_relative_role():
    assert _hits(*_scene("francis2023_down_path"))["end_h1"]["distance_m"] == pytest.approx(10**0.5)
    assert not _hits(*_scene("francis2023_following_human"))


def test_turn_back_has_two_possible_ends_only_when_enabled():
    name = "wave_2_turn_back_1p80_h06"
    for suffix, expected in (("", "conditional_end"), ("__control", "end")):
        row = next(row for row in preflight._load_matrix(WAVE) if row["name"] == name + suffix)
        world, settings = _resolve(row, WAVE)
        (hit,) = preflight.goal_area_warnings(world, settings, row["metadata"])
        assert hit["kind"] == expected
        assert hit["distance_m"] == 2


def test_elevator_passenger_leaves_a_clear_entry_to_the_cabin():
    world, settings = _scene("francis2023_entering_elevator")
    (actor,) = world.single_pedestrians
    (route,) = world.robot_routes
    assert "end_h1" in _hits(world, settings)
    # Include the 0.50 m dwell radius even for the largest bodies in the panel.
    assert preflight.LineString(route.waypoints).distance(preflight.Point(actor.goal)) > (
        0.45 + 0.30 + 0.20 + 0.50
    )


def test_effective_campaign_arrivals_are_classified():
    """Review raw findings once per effective matrix, including parked width variants."""
    paths = {
        ROOT / yaml.safe_load(path.read_text())["scenario_matrix"]
        for path in (ROOT / "configs/benchmarks").glob("*benchmark_data_v0_2_0*.yaml")
    }
    assert len(paths) == 7
    unexplained = []
    for path in sorted(paths):
        for row in preflight._load_matrix(path):
            world, settings = _resolve(row, path)
            metadata = row.get("metadata", {})
            hits = preflight.goal_area_warnings(world, settings, metadata)
            if "legacy_plant" in path.name:
                # The historical comparator keeps its original poses and control density.
                continue
            reasons = metadata.get("goal_area", {})
            assert set(reasons) == {hit["subject"] for hit in hits} or not reasons, row["name"]
            for hit in hits:
                subject = hit["subject"]
                if hit["kind"] == "repeated_source" or not reasons.get(subject):
                    unexplained.append((path.stem, row["name"], subject))
    assert not unexplained, unexplained
