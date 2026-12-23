"""A robot goal must not ask for less distance to a wall than a planner keeps itself.

Register entry A-53 asks planners with a stopping tolerance to go on until 0.20 m from the
target. A target 0.50 m from a wall leaves the 0.35 m robot only 0.15 m of free space. Planners
that keep 0.20 to 0.35 m from walls then stood still 0.21 to 0.32 m before it. Under
``footprint_clearance_v2`` such a target is drawn again, and nothing else changes.
"""

from __future__ import annotations

from functools import cache
from pathlib import Path

import numpy as np
import pytest
import yaml
from shapely.geometry import LineString, Point, Polygon

from robot_sf.nav.navigation import sample_route
from robot_sf.nav.spawn_clearance import ROBOT_GOAL_WALL_DISTANCE_M, robot_start_exclusions
from robot_sf.nav.svg_map_parser import convert_map
from robot_sf.training.scenario_loader import load_scenarios

ROOT = Path(__file__).resolve().parents[2]
BENCHMARKS = ROOT / "configs/benchmarks"
PREFIX = "paper_experiment_matrix_v2_h600_s30_benchmark_data_v0_2_0_"
CAMPAIGNS = (
    "main wave_2 norm_set main_cvref wave_2_cvref density_high speed_spread latency_200ms "
    "obs_noise_010 perfect_perception ped_inattentive ped_late_reaction ped_radius_025 "
    "ped_radius_030 radius_030 radius_040 radius_045"
).split()
RADIUS = 0.35
FOOTWAY = ROOT / "maps/successor_svg_maps/norm_set_footway_1p80m_same_direction_1_v1.svg"
WALL_KEYS = {
    "hard_obstacle_clearance",
    "first_step_obstacle_clearance",
    "hard_safety_margin",
    "orca_obstacle_margin",
    "sampling_footprint_margin",
}


def _campaign(name: str) -> dict:
    return yaml.safe_load((BENCHMARKS / f"{PREFIX}{name}.yaml").read_text(encoding="utf-8"))


@cache
def _map(path: Path):
    parsed = convert_map(str(path))
    return parsed[0] if isinstance(parsed, (list, tuple)) else parsed


def _wall_gap(map_def, goal) -> float:
    lines = [
        LineString([(x1, y1), (x2, y2)])
        for x1, x2, y1, y2 in map_def.obstacles_pysf
        if (x1, y1) != (x2, y2)
    ]
    return min(line.distance(Point(goal)) for line in lines) - RADIUS


def _draw(policy: str, seed: int):
    np.random.seed(seed)
    route = sample_route(
        _map(FOOTWAY),
        0,
        completion_policy="goal_zone_entry_v1",
        robot_radius=RADIUS,
        robot_goal_sampling_policy=policy,
    )
    return route, np.random.random()


def _wall_distances(node: object) -> list[float]:
    if not isinstance(node, dict):
        return []
    own = [float(v) for k, v in node.items() if k in WALL_KEYS and isinstance(v, (int, float))]
    return own + [value for child in node.values() for value in _wall_distances(child)]


def _planner_settings(path: Path) -> dict:
    """The profile with everything it inherits; its own values win."""
    profile = yaml.safe_load(path.read_text(encoding="utf-8"))
    base = profile.get("base_config_path")
    merged = _planner_settings(ROOT / base) if base else {}
    return {**merged, **profile, **(profile.get("params") or {})}


def test_distance_is_the_largest_one_a_release_planner_keeps() -> None:
    """The number comes from the planners' settings; a wider planner must move it."""
    kept = {
        planner["key"]: max(
            _wall_distances(_planner_settings(ROOT / planner["algo_config"])), default=0.0
        )
        for name in CAMPAIGNS
        for planner in _campaign(name)["planners"]
        if planner.get("algo_config")
    }
    assert max(kept.values()) == ROBOT_GOAL_WALL_DISTANCE_M, kept


def test_goals_keep_the_distance_and_valid_goals_stay() -> None:
    """Only a goal too close to a wall moves; starts and later random draws never change."""
    moved = 0
    for seed in range(1001, 1101):
        old, after_old = _draw("footprint_clearance_v1", seed)
        new, after_new = _draw("footprint_clearance_v2", seed)
        assert _wall_gap(_map(FOOTWAY), new[-1]) >= ROBOT_GOAL_WALL_DISTANCE_M - 1e-3
        assert new[:-1] == old[:-1]
        assert after_new == after_old
        if _wall_gap(_map(FOOTWAY), old[-1]) >= ROBOT_GOAL_WALL_DISTANCE_M + 1e-3:
            assert new[-1] == old[-1]
        moved += new[-1] != old[-1]
    assert 20 < moved < 80


def test_same_episode_gets_the_same_new_goal() -> None:
    """The replacement depends on the rejected goal alone, so a rerun repeats it."""
    assert _draw("footprint_clearance_v2", 1011)[0] == _draw("footprint_clearance_v2", 1011)[0]


@pytest.mark.parametrize("name", CAMPAIGNS)
def test_every_goal_zone_of_a_campaign_has_room(name: str) -> None:
    """All campaigns use the rule, and no goal zone is too narrow for it."""
    campaign = _campaign(name)
    settings = campaign["scenario_overrides"]
    assert settings["simulation_config"]["robot_goal_sampling_policy"] == "footprint_clearance_v2"
    radius = float(settings["robot_config"]["radius"])
    matrix = ROOT / campaign["scenario_matrix"]
    for path in {(matrix.parent / s["map_file"]).resolve() for s in load_scenarios(matrix)}:
        map_def = _map(path)
        blocked = robot_start_exclusions(map_def, radius, ROBOT_GOAL_WALL_DISTANCE_M)[0].context
        for a, b, c in map_def.robot_goal_zones:
            zone = Polygon([a, b, c, (a[0] + c[0] - b[0], a[1] + c[1] - b[1])])
            assert zone.difference(blocked).area > 0.05, (name, path.name)
