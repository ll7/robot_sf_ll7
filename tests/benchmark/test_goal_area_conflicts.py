"""Regression cases for pedestrian sources and fixed destinations at robot arrivals."""

from collections import Counter
from itertools import combinations
from math import dist

import numpy as np
import pytest
import yaml
from shapely.geometry import LineString, Point
from shapely.ops import substring

from robot_sf.benchmark import spawn_preflight as preflight
from robot_sf.common.artifact_paths import get_repository_root
from robot_sf.ped_npc.ped_population import PedSpawnConfig, populate_ped_routes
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
    exits = [ped.trajectory[-1] for ped in world.single_pedestrians if ped.id.startswith("l")]
    assert len(exits) == 4 and min(x for x, _ in exits) > 60
    assert min(dist(a, b) for a, b in combinations(exits, 2)) >= 2 * 0.30 + 0.20


def test_empty_control_and_route_respawn():
    world, settings = _scene("classic_bottleneck_low")
    assert not world.single_pedestrians
    assert _hits(world, settings)["zone_0"]["kind"] == "inactive_source"
    settings.ped_density_by_difficulty[settings.difficulty] = 0.1
    assert _hits(world, settings)["zone_0"]["kind"] == "repeated_source"
    world.ped_routes[0].waypoints[-1] = world.robot_goal_zones[0][0]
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
        ordinary = preflight._check_scenario((row, str(WAVE), [4001], False, False))
        release = preflight._check_release_scenario((row, str(WAVE), (4001,), 0.1, 1, 0.1, False))
        for report in (ordinary, release):
            (hit,) = report["map_warnings"]
            assert hit["kind"] == expected
            assert hit["distance_m"] == 2
            assert hit["reason"] == row["metadata"]["goal_area"]["end_h1"]


def test_null_encounter_and_reasons_leave_a_plain_endpoint_warning():
    row = next(
        row for row in preflight._load_matrix(MAIN) if row["name"] == "francis2023_down_path"
    )
    row["metadata"].update(encounter=None, goal_area=None)
    report = preflight._check_scenario((row, str(MAIN), [1001], False, False))
    (hit,) = report["map_warnings"]
    assert hit["kind"] == "end" and "reason" not in hit


@pytest.mark.parametrize("destination", ["entering_elevator", "entering_room"])
def test_shared_destination_leaves_the_arrival_area_clear(destination):
    world, settings = _scene(f"francis2023_{destination}")
    (actor,) = world.single_pedestrians
    (route,) = world.robot_routes
    assert "end_h1" in _hits(world, settings)
    # Include the 0.50 m dwell radius even for the largest bodies in the panel.
    goal = preflight._zone_polygon(world.robot_goal_zones[0])
    entry = LineString(route.waypoints).union(goal).convex_hull
    assert entry.distance(Point(actor.goal)) > 0.45 + 0.30 + 0.20 + 0.50


def test_effective_campaign_arrivals_are_classified():
    """Review raw findings once per effective matrix, including parked width variants."""
    paths = {
        ROOT / yaml.safe_load(path.read_text())["scenario_matrix"]
        for path in (ROOT / "configs/benchmarks").glob("*benchmark_data_v0_2_0*.yaml")
    }
    assert len(paths) == 7
    historical = Counter()
    for path in sorted(paths):
        for row in preflight._load_matrix(path):
            world, settings = _resolve(row, path)
            metadata = row.get("metadata", {})
            hits = preflight.goal_area_warnings(world, settings, metadata)
            if "legacy_plant" in path.name:
                # The historical comparator keeps its original poses and control density.
                historical.update(hit["kind"] for hit in hits)
                continue
            reasons = metadata.get("goal_area", {})
            assert set(reasons) == {hit["subject"] for hit in hits}, row["name"]
            for hit in hits:
                subject = hit["subject"]
                assert reasons[subject].strip()
                assert hit["kind"] != "repeated_source", row["name"]
                _check_exception(world, settings, hit)
    assert historical == {"inactive_source": 4, "start": 9, "end": 7}


def _check_exception(world, settings, hit):
    """Check the geometry behind each reason independently of the metadata."""
    kind = hit["kind"]
    if kind == "inactive_source":
        assert settings.peds_per_area_m2 == 0 and settings.population_size is None
        return
    zone = world.robot_goal_zones[hit["goal"]]
    if kind == "thin_goal":
        assert max(dist(zone[0], zone[1]), dist(zone[1], zone[2])) == pytest.approx(2)
        assert settings.robot_goal_sampling_policy == "footprint_clearance_v1"
        return
    actor_id = hit["subject"].split("_", 1)[1]
    actor = next(ped for ped in world.single_pedestrians if ped.id == actor_id)
    target = actor.trajectory[-1] if actor.trajectory else actor.goal
    assert target is not None and actor.role != "wait"
    if kind == "start":
        assert dist(actor.start, target) > 1
        return
    # Even at the edge of the dwell disc the authored entry line stays usable.
    for route in world.robot_routes:
        line = LineString(route.waypoints)
        assert substring(line, -4, line.length).distance(Point(target)) > 0.45 + 0.30 + 0.20 + 0.50


@pytest.mark.parametrize(("density", "count"), [(0.08, 23), (0.50, 138)])
@pytest.mark.parametrize("distribution", ["cluster", "spread"])
def test_apron_does_not_add_walkers_or_seed_clusters_in_the_goal(density, count, distribution):
    world, _ = _scene(DOUBLE)
    spawn = PedSpawnConfig(
        peds_per_area_m2=density,
        max_group_members=3,
        route_spawn_distribution=distribution,
        rng=np.random.default_rng(1001),
    )
    states, groups, routes, sections = populate_ped_routes(spawn, world.ped_routes)
    # Two 46 m strips at 3 m width, rounded up after applying the density.
    assert [route.total_length for route in world.ped_routes] == [46, 46]
    assert len(states) == count
    goal = preflight._zone_polygon(world.robot_goal_zones[0])
    assert min(goal.distance(Point(p)) for p in states[:, :2]) > 1
    for gid, group in enumerate(groups):
        route = routes[gid]
        assert route.waypoints[0 if route.spawn_id == 1 else -1][0] > 57
        target = route.waypoints[sections[gid] + 1]
        for slot in group:
            assert tuple(states[slot, 4:6]) == target
