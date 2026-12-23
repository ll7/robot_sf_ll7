"""Planning the robot's route again when a wall blocks the line to its next point."""

from __future__ import annotations

import random
from itertools import pairwise
from pathlib import Path
from types import SimpleNamespace

import pytest
from shapely.geometry import LineString, MultiPoint, Point, box
from shapely.ops import unary_union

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


def _room(walls: list[tuple[float, float, float, float]], **settings) -> RouteAgain:
    """Return the rule in a room of 20 m by 20 m with these walls."""
    world = SimpleNamespace(width=20.0, height=20.0, obstacles=[_wall(*wall) for wall in walls])
    return RouteAgain(world, radius=RADIUS, margin=MARGIN, **settings)


def _gap(width: float) -> list[tuple[float, float, float, float]]:
    return [(9.0, 0.0, 11.0, 10 - width / 2), (9.0, 10 + width / 2, 11.0, 20.0)]


@pytest.mark.parametrize("goal", [(19.2, 10.0), (19.3, 10.0)])
def test_a_narrow_gap_stays_closed(goal) -> None:
    """The whole way needs the room, and the goal too."""
    beside = [(6.0, 0.0, 7.6, 9.3)]
    assert _room([*_gap(1.2), *beside]).shortest((3.0, 8.0), goal) is None
    assert _room([*_gap(1.39), *beside]).shortest((3.0, 8.0), goal) is None
    way = _room([*_gap(1.41), *beside]).shortest((3.0, 8.0), goal)
    assert way is not None and way[-1] == goal
    assert _room([]).shortest((3.0, 8.0), (19.31, 10.0)) is None  # less room at the edge of the map


def test_no_new_route_joins_the_way_behind_a_gap() -> None:
    """In a pocket behind a gap of 1.20 m the nearest place with the room is on the other side."""
    pocket = [*_gap(1.2), (12.2, 7.0, 20.0, 13.0)]
    inside, outside = (11.8, 10.0), (2.0, 8.0)
    assert _room(pocket).shortest(inside, outside) is None
    assert _room(pocket).shortest(outside, inside) is None


def test_the_line_to_the_first_point_has_room_for_the_body_and_the_rest_the_full_room() -> None:
    """Beside one wall the robot may start with less room, also along another one."""
    walls = [(5.0, 0.0, 6.0, 10.0), (9.0, 0.0, 11.0, 9.95), (17.0, 0.0, 20.0, 10.0)]
    near, far = (18.0, 10.4), (2.0, 8.0)
    assert _room(walls).shortest(far, near) is None  # as a goal it has too little room
    way = _room(walls).shortest(near, far)
    body = unary_union([box(*wall) for wall in walls])
    assert LineString([near, way[0]]).distance(body) >= RADIUS
    assert LineString(way).distance(body) >= RADIUS + MARGIN - 1e-6


@pytest.mark.parametrize("goal", [(18.0, 10.0), (19.65, 10.0), (19.7, 10.0), (20.0, 10.0)])
def test_no_way_through_a_wall_or_to_a_goal_that_the_body_cannot_reach(goal) -> None:
    """An unbroken wall stays closed, also for a goal at the edge of the map."""
    assert _room([(9.0, 0.0, 11.0, 20.0)]).shortest((2.0, 10.0), goal) is None


def test_a_start_near_a_wall_leaves_it_and_then_keeps_the_room() -> None:
    """The smaller room is for getting away from the wall, not for a narrow gap beside it."""
    beside_gap = (8.6, 8.9)
    assert _room(_gap(1.2)).shortest(beside_gap, (18.0, 10.0)) is None
    way = _room(_gap(1.96)).shortest(beside_gap, (18.0, 10.0))
    assert way == [pytest.approx((8.3, 9.72)), (18.0, 10.0)]


def test_the_joining_place_stays_where_the_body_cannot_go_straight_on() -> None:
    """Beside the end of a wall the straight line to the first corner would cut through it."""
    walls = [(10.9, 6.0, 11.2, 7.8), (10.0, 8.8, 10.9, 11.9)]
    way = _room(walls).shortest((11.5, 8.08), (11.0, 3.9))
    assert way == [pytest.approx((11.9, 8.08)), pytest.approx((11.9, 5.3)), (11.0, 3.9)]


def test_the_way_is_the_shortest_over_the_corners_of_the_widened_walls() -> None:
    """Corners and lines use the same widened walls, with square corners."""
    way = _room([(9.0, 8.0, 11.0, 12.0)]).shortest((2.0, 10.0), (18.0, 10.0))
    length = LineString([(2.0, 10.0), *way]).length
    assert way in (
        [(8.3, 7.3), (11.7, 7.3), (18.0, 10.0)],
        [(8.3, 12.7), (11.7, 12.7), (18.0, 10.0)],
    )
    assert length == pytest.approx(17.108392, abs=1e-6)
    walls = [(9.0, 0.0, 11.0, 10.0), (13.0, 11.2, 14.0, 20.0)]
    way = _room(walls).shortest((2.0, 7.0), (18.0, 8.81))
    assert (12.3, 10.5) in [pytest.approx(point) for point in way]


def test_every_way_keeps_the_room_of_the_widened_walls() -> None:
    """Random rooms: the full room everywhere, only the body's room up to the first point."""
    draw = random.Random(7)
    found = 0
    for _ in range(300):
        walls = []
        for _ in range(draw.randint(1, 5)):
            x, y = draw.uniform(2, 16), draw.uniform(2, 16)
            walls.append((x, y, x + draw.uniform(0.2, 3), y + draw.uniform(0.2, 6)))
        body = unary_union([box(*wall) for wall in walls]).union(
            box(-1, -1, 21, 21).difference(box(0, 0, 20, 20))
        )
        places = [(draw.uniform(0, 20), draw.uniform(0, 20)) for _ in range(2)]
        room = _room(walls)
        way = room.shortest(*places)
        if way is None:
            continue
        found += 1
        points = [places[0], *way]
        legs = [LineString(pair) for pair in pairwise(points)]
        assert min(leg.distance(body) for leg in legs) >= RADIUS - 1e-5
        assert all(leg.distance(body) >= RADIUS + MARGIN - 1e-5 for leg in legs[1:])
        # No wall lies between the robot's own line to the first point and the way with full room.
        beside = MultiPoint([places[0], room._joining_place(places[0]), way[0]]).convex_hull
        assert not beside.buffer(-1e-9).intersects(body)
        for place in points[1:]:
            assert Point(place).distance(body) >= RADIUS + MARGIN - 1e-5
    assert found > 100


def _drive(again: RouteAgain, nav: RouteNavigator, places: list[tuple[float, float]]) -> None:
    for place in places:
        nav.update_position(place)
        again.update(nav)


@pytest.mark.parametrize("dt", [0.1, 0.05])
def test_waiting_with_a_free_line_does_not_start_the_late_rule(dt) -> None:
    """A robot that waits on its line and then drives beside the wall starts it only by standing."""
    here, goal = (2.0, 10.0), (18.0, 10.0)
    nav = RouteNavigator(waypoints=[goal], pos=here, proximity_threshold=1.35)
    again = _room(_gap(1.96), after_standing=True, dt=dt, start=here)
    wait, move = round(10 / dt), round(2 / dt)
    _drive(again, nav, [here] * wait)
    beside = [(2.0, 10.0 - (step + 1) * dt) for step in range(move)]
    _drive(again, nav, beside)  # 1 m/s down; from 0.64 m on the wall is in the way
    assert again.record()["started_step"] is None
    assert again.record()["steps_planned"] == 0
    assert nav.waypoints == [goal]
    _drive(again, nav, [beside[-1]] * round(4.9 / dt))
    first = round(4.9 / dt) + move + wait
    # At 0.05 s the last step of 5 cm still lies within the place where the robot stands.
    assert again.record()["started_step"] == first - (1 if dt == 0.05 else 0)
    assert again.record()["routes"][0]["step"] == again.record()["started_step"]
    assert nav.current_waypoint == pytest.approx((8.3, 9.72))


def test_after_the_first_new_route_the_late_rule_stays_on() -> None:
    """The robot drives again, and a point reached too early is set again at once."""
    here = (20.4, 18.0)
    nav = _nav(here)
    again = RouteAgain(
        _door()[0], radius=RADIUS, margin=MARGIN, after_standing=True, dt=0.1, start=here
    )
    _drive(again, nav, [here] * 48)
    assert nav.waypoints == [(28.0, 20.0), GOAL] and again.record()["started_step"] is None
    _drive(again, nav, [here])
    assert again.record()["started_step"] == 49
    assert nav.current_waypoint == pytest.approx((20.7, 19.72))
    _drive(again, nav, [(20.4, 18.5)])
    assert nav.current_waypoint == pytest.approx((20.7, 19.72))
    assert again.record()["steps_planned"] == 2


def test_the_late_rule_without_a_way_keeps_waiting() -> None:
    """Without a way nothing changed, so the rule has not started; the attempt is recorded."""
    here = (8.6, 8.0)
    nav = RouteNavigator(waypoints=[(18.0, 10.0)], pos=here, proximity_threshold=1.35)
    again = _room(_gap(1.0), after_standing=True, dt=0.1, start=here)
    _drive(again, nav, [here] * 60)
    record = again.record()
    assert record["started_step"] is None and record["targets"] == []
    assert record["routes"] == [{"step": 49, "position": list(here), "points": None}]


def test_every_change_of_the_target_is_recorded() -> None:
    """A robot that hovers where the line just clears the wall gets another target at each step."""
    nav = RouteNavigator(waypoints=[(18.0, 10.0)], pos=(8.25, 9.2), proximity_threshold=1.35)
    again = _room(_gap(1.96))
    places = [(8.25, 9.313), (8.25, 9.325)] * 50
    _drive(again, nav, places)
    record = again.record()
    assert len(record["routes"]) == 1 and record["steps_planned"] == 50
    assert len(record["targets"]) == 100
    assert [change["step"] for change in record["targets"]] == list(range(1, 101))
    near, far = (record["targets"][index]["point"] for index in (0, 1))
    assert near == pytest.approx([8.3, 9.72]) and far == [18.0, 10.0]


def test_a_robot_in_contact_with_a_wall_gets_no_new_route() -> None:
    """Its trip has ended."""
    nav = _nav((20.34, 18.0))
    again = RouteAgain(_door()[0], radius=RADIUS, margin=MARGIN)
    again.update(nav)
    assert again.record()["routes"] == [] and again.record()["steps_planned"] == 0
    assert not again.due([(20.34, 18.0)], GOAL)
    assert again.due([(20.4, 18.0)], GOAL)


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
    """Drive 60 steps beside a wall with a robot that gets a zero command from the reset on."""
    scenes = {scene["name"]: dict(scene) for scene in load_scenarios(SCENES)}
    scene = scenes["classic_doorway_low_scaled_v1"]
    scene["simulation_config"] = {**scene["simulation_config"], **settings}

    def parked(name, config, **options):
        _, meta = map_runner._build_policy(name, config, **options)
        return lambda obs: (0.0, 0.0), meta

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
        policy_builder=parked,
    )


LATE = {"robot_route_again_margin_m": MARGIN, "robot_route_again_after_standing": True}


def test_a_real_trip_records_the_rule_only_while_it_is_on(monkeypatch) -> None:
    """A parked robot has stood after 49 steps, since its place at the reset counts too."""
    off, late = (_parked_trip(**s)["algorithm_metadata"] for s in ({}, LATE))
    assert "robot_route_again" not in off
    assert late["robot_route_again"]["started_step"] is None  # its line is free
    assert off["simulation_step_trace"]["steps"] == late["simulation_step_trace"]["steps"]
    monkeypatch.setattr(RouteAgain, "_body_passes", lambda self, *points: len(points) == 1)
    blocked = _parked_trip(**LATE)["algorithm_metadata"]["robot_route_again"]
    assert blocked["started_step"] == 49


@pytest.mark.parametrize(
    "off",
    [
        {"robot_route_again_margin_m": None},
        {"robot_route_again_margin_m": "0.35"},
        {"robot_route_again_after_standing": False},
        {"robot_route_again_after_standing": "false"},
        {"robot_route_again_after_standing": 0},
        {"robot_route_again_margin_m": 0.35, "robot_route_again_after_standing": "true"},
    ],
)
def test_off_is_written_in_one_way_only(off) -> None:
    """Writing the default would change a trip's identity and checksum, but not the trip."""
    with pytest.raises(ValueError, match="leave it out"):
        _parked_trip(**off)


def test_only_a_successful_late_route_enables_the_next_command():
    here = (20.4, 18.0)
    for late in (False, True):
        nav = _nav(here)
        rule = RouteAgain(
            _door()[0], radius=RADIUS, margin=MARGIN, after_standing=late, dt=0.1, start=here
        )
        _drive(rule, nav, [here] * 48)
        assert rule.late_command_step is None
        _drive(rule, nav, [here])
        assert rule.standing
        assert rule.late_command_step == (50 if late else None)
        _drive(rule, nav, [(20.4, 18.5)])
        assert not rule.standing
        assert rule.late_command_step == (51 if late else None)
    blocked = (8.6, 8.0)
    nav = RouteNavigator(waypoints=[(18.0, 10.0)], pos=blocked, proximity_threshold=1.35)
    rule = _room(_gap(1.0), after_standing=True, dt=0.1, start=blocked)
    _drive(rule, nav, [blocked] * 60)
    assert rule.standing and rule.late_command_step is None
