"""Planning the robot's route again when a wall blocks the line to its next point."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from shapely.geometry import LineString, box

from robot_sf.nav.navigation import RouteNavigator
from robot_sf.nav.route_again import RouteAgain
from robot_sf.sim.sim_config import SimulationSettings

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


def test_off_by_default_and_checked() -> None:
    """The setting is off unless a number is given."""
    off, on = SimulationSettings(), SimulationSettings(robot_route_again_margin_m=MARGIN)
    assert off.robot_route_again_margin_m is None
    assert "robot_route_again_margin_m" not in off.to_dict()
    assert on.to_dict()["robot_route_again_margin_m"] == MARGIN
    assert SimulationSettings(**on.to_dict()).robot_route_again_margin_m == MARGIN
    with pytest.raises(ValueError, match="robot_route_again_margin_m"):
        RouteAgain(_door()[0], radius=RADIUS, margin=-0.1)
