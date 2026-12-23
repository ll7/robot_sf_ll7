"""Planning the robot's route again when a wall blocks the line to its next point."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from shapely.geometry import LineString, box

from robot_sf.benchmark.map_runner import map_runner
from robot_sf.nav.navigation import RouteNavigator
from robot_sf.nav.route_again import RouteAgain
from robot_sf.sim.sim_config import SimulationSettings
from robot_sf.training.scenario_loader import load_scenarios

RADIUS, MARGIN = 0.35, 0.35
GOAL = (10.0, 20.0)


def _wall(x0: float, y0: float, x1: float, y1: float) -> SimpleNamespace:
    return SimpleNamespace(iter_polygons=lambda: [box(x0, y0, x1, y1)])


def _door(width: float = 1.96) -> tuple[SimpleNamespace, list]:
    """Return a wall 2 m deep with one opening around y = 20 in a room of 40 m by 40 m."""
    parts = [(18.0, 0.0, 20.0, 20 - width / 2), (18.0, 20 + width / 2, 20.0, 40.0)]
    return SimpleNamespace(width=40.0, height=40.0, obstacles=[_wall(*p) for p in parts]), [
        box(*p) for p in parts
    ]


def _nav(position: tuple[float, float]) -> RouteNavigator:
    nav = RouteNavigator(waypoints=[(28.0, 20.0), GOAL], waypoint_id=1, proximity_threshold=1.35)
    nav.update_position(position)
    return nav


def test_the_route_stays_while_the_line_is_wide_enough() -> None:
    """On the line through the opening nothing is planned."""
    nav = _nav((25.0, 20.0))
    again = RouteAgain(_door()[0], radius=RADIUS, margin=MARGIN)
    again.update(nav)
    assert nav.waypoints == [(28.0, 20.0), GOAL]
    assert nav.waypoint_id == 1
    assert again.record()["routes"] == []


def test_beside_the_opening_the_new_route_leads_around_the_wall() -> None:
    """The robot gets one turning point; both parts of the way have room for its body."""
    here = (20.4, 18.0)
    nav = _nav(here)
    map_def, walls = _door()
    again = RouteAgain(map_def, radius=RADIUS, margin=MARGIN)
    again.update(nav)
    assert nav.waypoints == [here, pytest.approx((20.7, 19.72)), GOAL]
    assert nav.current_waypoint == nav.waypoints[1]
    assert nav.next_waypoint == GOAL
    first, second = LineString(nav.waypoints[:2]), LineString(nav.waypoints[1:])
    assert min(w.distance(first) for w in walls) >= 0.4 - 1e-6
    assert min(w.distance(second) for w in walls) >= RADIUS + MARGIN - 0.05
    assert again.record()["routes"] == [
        {"step": 1, "position": list(here), "points": [pytest.approx([20.7, 19.72]), list(GOAL)]}
    ]


def test_a_point_ticked_off_too_early_is_set_again_until_the_way_beyond_it_is_free() -> None:
    """Points count as reached at 1.35 m; the robot must not get the goal behind the wall back."""
    nav = _nav((20.4, 18.0))
    again = RouteAgain(_door()[0], radius=RADIUS, margin=MARGIN)
    again.update(nav)
    for y in (18.5, 18.8, 19.0, 19.2):
        nav.update_position((20.5, y))
        assert nav.current_waypoint == GOAL
        again.update(nav)
        assert nav.current_waypoint == pytest.approx((20.7, 19.72))
    nav.update_position((20.7, 19.6))
    again.update(nav)
    assert nav.current_waypoint == GOAL
    assert len(again.record()["routes"]) == 1
    assert again.record()["steps_planned"] == 5


def test_without_a_way_the_old_route_stays_and_is_noted_once() -> None:
    """An opening narrower than body and margins leaves the route as it was."""
    nav = _nav((20.8, 18.0))
    again = RouteAgain(_door(width=1.0)[0], radius=RADIUS, margin=MARGIN)
    for _ in range(3):
        again.update(nav)
    assert nav.waypoints == [(28.0, 20.0), GOAL]
    assert [r["points"] for r in again.record()["routes"]] == [None]


def test_the_late_start_waits_until_the_robot_stands_and_then_stays_on() -> None:
    """Before the robot has stood, the route is untouched; afterwards the usual rule applies."""
    nav = _nav((20.4, 18.0))
    again = RouteAgain(_door()[0], radius=RADIUS, margin=MARGIN, after_standing=True, dt=0.1)
    for step in range(1, 21):  # drives beside the wall, blocked all the time
        nav.update_position((20.4, 16.0 + 0.1 * step))
        again.update(nav)
    for _ in range(48):
        again.update(nav)
    assert nav.waypoints == [(28.0, 20.0), GOAL]
    assert again.record() | {"reason": ""} == {
        "reason": "",
        "margin_m": MARGIN,
        "after_standing": True,
        "started_step": None,
        "steps_planned": 0,
        "routes": [],
    }
    again.update(nav)  # the fiftieth place within 5 cm: it has stood for 4.9 s
    assert nav.current_waypoint == pytest.approx((20.7, 19.72))
    assert again.record()["started_step"] == 69
    nav.update_position((20.4, 18.5))  # drives again and reaches the point early; the rule stays on
    again.update(nav)
    assert nav.current_waypoint == pytest.approx((20.7, 19.72))
    assert again.record()["steps_planned"] == 2


def test_the_late_start_is_noted_even_if_no_wall_is_in_the_way() -> None:
    """A robot that waits on its line starts the rule, and its route stays."""
    here = (25.0, 20.0)  # the place at the reset is the first of the fifty
    nav = _nav(here)
    again = RouteAgain(
        _door()[0], radius=RADIUS, margin=MARGIN, after_standing=True, dt=0.1, start=here
    )
    for _ in range(60):
        again.update(nav)
    assert again.record()["started_step"] == 49
    assert again.record()["routes"] == []
    assert nav.waypoints == [(28.0, 20.0), GOAL]


def test_off_by_default_and_checked() -> None:
    """The setting is off unless a number is given."""
    off, on = SimulationSettings(), SimulationSettings(robot_route_again_margin_m=MARGIN)
    assert off.robot_route_again_margin_m is None
    assert "robot_route_again_margin_m" not in off.to_dict()
    assert on.to_dict()["robot_route_again_margin_m"] == MARGIN
    assert "robot_route_again_after_standing" not in {**off.to_dict(), **on.to_dict()}
    late = SimulationSettings(
        robot_route_again_margin_m=MARGIN, robot_route_again_after_standing=True
    )
    for settings in (off, on, late):
        assert SimulationSettings(**settings.to_dict()) == settings
    assert late.to_dict()["robot_route_again_after_standing"] is True
    assert len({str(settings.to_dict()) for settings in (off, on, late)}) == 3
    with pytest.raises(TypeError, match="robot_route_again_after_standing"):
        SimulationSettings(robot_route_again_after_standing=1)
    with pytest.raises(ValueError, match="robot_route_again_margin_m"):
        SimulationSettings(robot_route_again_margin_m=float("nan"))
    with pytest.raises(ValueError, match="needs robot_route_again_margin_m"):
        RouteAgain.from_settings(
            _door()[0],
            SimulationSettings(robot_route_again_after_standing=True),
            radius=RADIUS,
        )
    assert RouteAgain.from_settings(_door()[0], off, radius=RADIUS) is None
    with pytest.raises(ValueError, match="robot_route_again_margin_m"):
        RouteAgain(_door()[0], radius=RADIUS, margin=-0.1)


SCENES = Path("configs/scenarios/classic_interactions_francis2023_release_v0_2_0.yaml")


def _parked_trip(**settings) -> dict:
    """Drive 60 steps beside a robot that gets a zero command from the reset on."""
    scenes = {scene["name"]: dict(scene) for scene in load_scenarios(SCENES)}
    scene = scenes["classic_doorway_low_scaled_v1"]
    parked = {"interventions": {"delay_release": {"step": 0, "seconds": 1000.0}}}
    scene["simulation_config"] = {**scene["simulation_config"], **parked, **settings}
    return map_runner._run_map_episode(
        scene,
        1001,
        horizon=60,
        dt=0.1,
        record_forces=False,
        snqi_weights=None,
        snqi_baseline=None,
        algo="goal",
        scenario_path=SCENES.resolve(),
        record_simulation_step_trace=True,
    )


def test_a_real_trip_records_the_rule_only_while_it_is_on() -> None:
    """A parked robot has stood after 49 steps, since its place at the reset counts too."""
    off = _parked_trip()["algorithm_metadata"]
    late = _parked_trip(robot_route_again_margin_m=MARGIN, robot_route_again_after_standing=True)
    late = late["algorithm_metadata"]
    assert "robot_route_again" not in off
    assert late["robot_route_again"]["started_step"] == 49
    assert late["robot_route_again"]["routes"] == []
    assert off["simulation_step_trace"]["steps"] == late["simulation_step_trace"]["steps"]
