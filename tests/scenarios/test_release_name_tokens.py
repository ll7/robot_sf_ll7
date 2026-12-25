"""Readable 0.2.0 scenario names carry the sizes and counts measured on their maps."""

from itertools import pairwise
from pathlib import Path

import numpy as np
import pytest
import yaml
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

from robot_sf.benchmark.scenario.doorway_probe import FOUNDATION_DOOR_WIDTH_M
from robot_sf.gym_env.environment_factory import make_robot_env
from robot_sf.training.scenario_loader import build_robot_config_from_scenario, load_scenarios

REPO = Path(__file__).resolve().parents[2]
MATRIX = REPO / "configs/scenarios/classic_interactions_francis2023_release_v0_2_0.yaml"
NAMES = REPO / "configs/scenarios/classic_interactions_francis2023_release_v0_2_0_names.yaml"


@pytest.fixture(scope="module")
def names() -> dict[str, str]:
    """Map scenario ids to readable names."""
    cells = yaml.safe_load(NAMES.read_text(encoding="utf-8"))["cells"]
    return {row["scenario_id"]: row["name"] for row in cells}


@pytest.fixture(scope="module")
def scenarios() -> dict[str, dict]:
    """Load the release matrix by scenario id."""
    return {scenario["name"]: scenario for scenario in load_scenarios(MATRIX)}


def _route_cross_sections(scenario: dict) -> np.ndarray:
    """Free width perpendicular to the robot route, sampled every 5 cm along it."""
    config = build_robot_config_from_scenario(scenario, scenario_path=MATRIX)
    (map_def,) = config.map_pool.map_defs.values()
    walls = [Polygon(o.vertices).buffer(0) for o in map_def.obstacles if len(o.vertices) >= 3]
    walls += [LineString([(b[0], b[2]), (b[1], b[3])]) for b in map(tuple, map_def.bounds)]
    walls = unary_union(walls)
    widths = []
    for route in map_def.robot_routes:
        points = np.asarray(route.waypoints, dtype=float)
        for start, end in pairwise(points):
            length = float(np.linalg.norm(end - start))
            direction = (end - start) / length
            normal = np.array([-direction[1], direction[0]])
            for t in np.linspace(0.0, length, max(2, int(length / 0.05))):
                point = start + t * direction
                widths.append(
                    sum(
                        Point(point).distance(
                            LineString([point, point + sign * 40.0 * normal]).intersection(walls)
                        )
                        for sign in (1.0, -1.0)
                    )
                )
    return np.asarray(widths)


@pytest.mark.parametrize(
    ("scenario_id", "token", "reduce", "width_m"),
    [
        ("francis2023_narrow_doorway", "doorway_0p58m__", np.min, FOUNDATION_DOOR_WIDTH_M),
        ("francis2023_entering_elevator", "lift_door_4p8m__", np.min, 4.8),
        ("francis2023_exiting_elevator", "lift_door_4p8m__", np.min, 4.8),
        ("francis2023_pedestrian_overtaking", "corridor_10m__", np.median, 10.0),
    ],
)
def test_size_token_matches_the_measured_opening(
    names, scenarios, scenario_id, token, reduce, width_m
) -> None:
    """The name's width token is the narrowest opening, or the corridor width, on the route."""
    assert names[scenario_id].startswith(token)
    assert float(reduce(_route_cross_sections(scenarios[scenario_id]))) == pytest.approx(
        width_m, abs=0.05
    )


def test_double_bottleneck_name_counts_pedestrians_at_reset(names, scenarios) -> None:
    """8 scripted walkers plus 23 route walkers at density 0.08 are present after reset."""
    scenario_id = "classic_realworld_double_bottleneck_high"
    config = build_robot_config_from_scenario(scenarios[scenario_id], scenario_path=MATRIX)
    env = make_robot_env(config=config)
    try:
        env.reset(seed=1001)
        count = env.simulator.pysf_sim.peds.size()
    finally:
        env.close()
    assert names[scenario_id] == f"double_bottleneck_4m_5m__both_ways_{count}"
