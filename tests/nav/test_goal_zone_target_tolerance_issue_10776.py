"""Goal-zone completion must not turn a reached target into a timeout (issue #10776).

Under ``goal_zone_entry_v1`` with ``footprint_clearance_v1`` the sampled target point can
lie a few centimetres inside the goal rectangle's entry edge. A planner that stops within
its goal tolerance of that point then never puts its centre inside the rectangle, and the
episode runs to the step limit. The geometry below is the goal rectangle of
``francis2023_narrow_hallway_scaled_v1`` (2.0 m along the route, 0.4 m across it).
"""

from __future__ import annotations

from math import dist

import pytest

from robot_sf.nav.map_config import (
    GOAL_COMPLETION_POLICY_GOAL_ZONE_ENTRY_V1,
    GOAL_COMPLETION_POLICY_WAYPOINT_RADIUS_V1,
)
from robot_sf.nav.navigation import GOAL_ZONE_TARGET_TOLERANCE_M, RouteNavigator

# Goal rectangle of francis2023_narrow_hallway_scaled_v1; the route enters at x = 26.0.
HALLWAY_GOAL_ZONE = ((26.0, 2.5), (28.0, 2.5), (28.0, 2.9))
ENTRY_EDGE_X = 26.0
ROUTE_Y = 2.7
# Target forced 0.05 m inside the entry edge (the issue saw up to 0.32 m).
NEAR_EDGE_TARGET = (ENTRY_EDGE_X + 0.05, ROUTE_Y)
STEP_LIMIT = 400
STEP_M = 0.1


def _navigator(target: tuple[float, float]) -> RouteNavigator:
    navigator = RouteNavigator(
        completion_policy=GOAL_COMPLETION_POLICY_GOAL_ZONE_ENTRY_V1,
        proximity_threshold=1.0,
    )
    navigator.new_route(
        [(7.0, ROUTE_Y), (27.0, ROUTE_Y), target],
        start_pos=(4.0, ROUTE_Y),
        goal_zone=HALLWAY_GOAL_ZONE,
        spawn_id=0,
        goal_id=0,
    )
    return navigator


def _run_episode(target: tuple[float, float], stop_tolerance_m: float) -> str:
    """Drive straight at the target and stop once within ``stop_tolerance_m`` of it.

    This mimics a planner with a goal tolerance; it returns ``"success"`` when the
    completion predicate fires and ``"timeout"`` when the step limit is reached.
    """
    navigator = _navigator(target)
    pos = (4.0, ROUTE_Y)
    for _ in range(STEP_LIMIT):
        remaining = dist(pos, target)
        if remaining > stop_tolerance_m:
            advance = min(STEP_M, remaining - stop_tolerance_m)
            pos = (pos[0] + advance * (target[0] - pos[0]) / remaining, pos[1])
        navigator.update_position(pos)
        if navigator.reached_destination:
            return "success"
    return "timeout"


@pytest.mark.parametrize("stop_tolerance_m", [0.1, 0.2, GOAL_ZONE_TARGET_TOLERANCE_M])
def test_planner_stopping_within_tolerance_of_near_edge_target_is_not_a_timeout(
    stop_tolerance_m: float,
) -> None:
    """A robot that stops within the goal tolerance short of the target has arrived."""
    assert _run_episode(NEAR_EDGE_TARGET, stop_tolerance_m) == "success"


def test_target_reached_outside_rectangle_completes_within_neutral_tolerance() -> None:
    """Within the planner-neutral tolerance of the target counts, even outside the rectangle."""
    navigator = _navigator(NEAR_EDGE_TARGET)
    navigator.update_position((NEAR_EDGE_TARGET[0] - GOAL_ZONE_TARGET_TOLERANCE_M + 0.01, ROUTE_Y))
    assert navigator.reached_destination


def test_outside_rectangle_and_beyond_tolerance_does_not_complete() -> None:
    """The tolerance is a bound, not a free pass: farther away stays incomplete."""
    navigator = _navigator(NEAR_EDGE_TARGET)
    navigator.update_position((NEAR_EDGE_TARGET[0] - GOAL_ZONE_TARGET_TOLERANCE_M - 0.05, ROUTE_Y))
    assert not navigator.reached_destination


@pytest.mark.parametrize(("distance_m", "arrived"), [(0.22, False), (0.19, True)])
def test_arrival_radius_outside_rectangle(distance_m: float, arrived: bool) -> None:
    """Apply the 0.20 m arrival rule to a robot centre outside the goal rectangle."""
    navigator = _navigator(NEAR_EDGE_TARGET)
    position = (NEAR_EDGE_TARGET[0] - distance_m, ROUTE_Y)
    assert position[0] < ENTRY_EDGE_X
    navigator.update_position(position)
    assert navigator.reached_destination is arrived


def test_rectangle_entry_still_completes_far_from_target() -> None:
    """Entering the rectangle keeps completing the route, as before the fix."""
    navigator = _navigator((27.8, ROUTE_Y))
    navigator.update_position((26.01, ROUTE_Y))
    assert navigator.reached_destination


def test_waypoint_radius_policy_is_unchanged() -> None:
    """The historical waypoint-radius rule keeps its own threshold and ignores the new one."""
    navigator = RouteNavigator(
        [(0.0, 0.0), (5.0, 0.0)],
        completion_policy=GOAL_COMPLETION_POLICY_WAYPOINT_RADIUS_V1,
        proximity_threshold=0.1,
    )
    navigator.update_position((5.0 - GOAL_ZONE_TARGET_TOLERANCE_M + 0.01, 0.0))
    assert not navigator.reached_destination


def test_completion_metadata_records_the_target_tolerance() -> None:
    """Episode records state which completion rule produced them."""
    metadata = _navigator(NEAR_EDGE_TARGET).completion_metadata()
    assert metadata["schema_version"] == "success_definition.v2"
    assert metadata["criterion"] == "goal_zone_entry_or_target_radius"
    assert metadata["target_tolerance_m"] == GOAL_ZONE_TARGET_TOLERANCE_M


def test_exposure_script_flags_every_target_of_a_width_scaled_rectangle() -> None:
    """In a 0.4 m-wide rectangle every admissible target lies within the tolerance of an edge."""
    import importlib.util
    from pathlib import Path

    repo = Path(__file__).parents[2]
    spec = importlib.util.spec_from_file_location(
        "exposure", repo / "scripts/validation/check_issue_10776_goal_target_exposure.py"
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    from robot_sf.training.scenario_loader import build_robot_config_from_scenario, load_scenarios

    matrix = repo / "configs/scenarios/classic_interactions_francis2023_release_v0_2_0.yaml"
    scenario = next(
        s for s in load_scenarios(matrix) if s["name"] == "francis2023_narrow_hallway_scaled_v1"
    )
    config = build_robot_config_from_scenario(scenario, scenario_path=matrix)
    map_def = next(iter(config.map_pool.map_defs.values()))
    route = map_def.robot_routes[0]

    row = module.goal_zone_exposure(map_def, route.goal_zone, robot_radius=0.45)

    assert (row["short_side_m"], row["long_side_m"]) == (0.4, 2.0)
    assert row["exposed_share"] == 1.0
