"""The check that a trip with a new route did what the rule does, and equals its reference before."""

from __future__ import annotations

import gzip
import hashlib
import json
from copy import deepcopy
from functools import cache
from pathlib import Path

import pytest

from robot_sf.nav.navigation import RouteNavigator
from robot_sf.nav.route_again import RouteAgain
from robot_sf.nav.svg_map_parser import convert_map
from scripts.validation import check_new_route_trips as check

MAP = "maps/successor_svg_maps/classic_doorway_low_scaled_v1.svg"
DIGEST = hashlib.sha256(Path(MAP).read_bytes()).hexdigest()
ROUTE = [[31.0, 13.45], [8.0, 13.45], [7.8, 13.4]]
POLICY = "goal_zone_entry_v1"
#: On the line, and beside the opening, which spans y = 12.91 to 14.87 m behind the face at x = 23 m.
FREE, STAND = (26.0, 13.45), (23.6, 11.8)
START = [(33.0, 13.45), (31.5, 13.45)]
ASIDE = [*START, *[FREE] * 3, *[STAND] * 65]
#: The same until the robot has stood for 4.9 s, then it drives around the corner.
THROUGH = [*ASIDE[:58], (23.7, 12.4), (23.7, 13.0), (23.7, 13.5), (23.0, 13.6), (22.0, 13.6)]


@cache
def _world():
    return convert_map(MAP)


def _trip(folder: Path, places, *, late=None, start=1, damage=None) -> Path:
    """Write the trip that the simulator would record on these places. ``late`` None has no rule."""
    nav = RouteNavigator(
        waypoints=[tuple(point) for point in ROUTE],
        pos=places[0],
        proximity_threshold=1.35,
        completion_policy=POLICY,
        goal_zone=_world().robot_routes[0].goal_zone,
    )
    settings = {"goal_completion_policy": POLICY}
    rule = None
    if late is not None:
        settings |= {"robot_route_again_margin_m": 0.35}
        settings |= {"robot_route_again_after_standing": True} if late else {}
        rule = RouteAgain(
            _world(), radius=0.35, margin=0.35, after_standing=late, dt=0.1, start=places[0]
        )
    frames = [{"robot": {"position": list(places[0])}}]
    for place in places[1:]:
        following = nav.next_waypoint
        goal = {"current": list(nav.current_waypoint), "next": following and list(following)}
        frames.append({"robot": {"position": list(place)}, "goal": goal})
        nav.update_position(place)
        if rule is not None:
            rule.update(nav)
    steps = len(places) - 1
    recorded = {
        "steps": frames,
        "dt": 0.1,
        "map_digest": DIGEST,
        "robot_force_samples": [{"forces": [[float(step), 0.0]]} for step in range(steps)],
        "events": [{"event_type": "near", "time_s": 0.3}, {"event_type": "end", "time_s": 99.0}],
    }
    row = {"scenario_id": "s", "seed": start, "steps": steps, "termination_reason": "max_steps"}
    row |= {"outcome": {}, "metrics": {}, "algorithm_metadata": {}}
    row.update(status="failure", git_hash="a" * 40)
    recorded["git_hash"] = row["git_hash"]
    robot = {"radius": 0.35}
    row["scenario_params"] = {
        "map_file": MAP,
        "simulation_config": settings,
        "robot_config": robot,
    }
    if rule is not None:
        row["algorithm_metadata"]["robot_route_again"] = deepcopy(rule.record())
    if damage:
        damage(recorded, row)
    arm = folder / "goal__differential_drive"
    arm.mkdir(parents=True)
    content = gzip.compress(json.dumps(recorded).encode())
    (arm / "p.gz").write_bytes(content)
    digest = hashlib.sha256(content).hexdigest()
    row["episode_trajectory"] = {"path": "p.gz", "sha256": digest}
    (arm / "episodes.jsonl").write_text(json.dumps(row) + "\n")
    return folder


def _finding(tmp_path, places, *, reference=ASIDE, late=False, damage=None) -> str:
    """Return what the check finds in one trip, or an empty text."""
    first = _trip(tmp_path / "reference", reference)
    second = _trip(tmp_path / "trip", places, late=late, damage=damage)
    result = check.check(check.load(first), check.load(second))
    assert result["trips"] == 1
    return "; ".join(finding for *_, finding in result["findings"])


def _moved(places, step) -> list[tuple[float, float]]:
    x, y = places[step]
    return [*places[:step], (x + 0.01, y), *places[step + 1 :]]


def test_the_rule_may_change_a_trip_from_the_step_after_the_new_route_on(tmp_path) -> None:
    """The robot turns aside at step 5, and stands for 4.9 s at step 54."""
    assert _finding(tmp_path / "a", ASIDE) == ""
    assert _finding(tmp_path / "b", _moved(ASIDE, 6)) == ""
    assert "step 5, robot.position" in _finding(tmp_path / "c", _moved(ASIDE, 5))
    assert _finding(tmp_path / "d", THROUGH, late=True) == ""
    assert _finding(tmp_path / "e", _moved(ASIDE, 55), late=True) == ""
    assert "step 54, robot.position" in _finding(tmp_path / "f", _moved(ASIDE, 54), late=True)


@pytest.mark.parametrize("late", [False, True])
def test_a_trip_without_a_wall_in_the_way_equals_its_reference_to_the_end(tmp_path, late) -> None:
    """Waiting on the line is no reason for a new route."""
    places = [*START, *[FREE] * 80]
    assert _finding(tmp_path / "a", places, reference=places, late=late) == ""
    text = _finding(tmp_path / "b", _moved(places, 81), reference=places, late=late)
    assert "no new route, but step 81" in text


def _rule(row) -> dict:
    return row["algorithm_metadata"]["robot_route_again"]


def _idle(recorded, row) -> None:
    """An unchanged trip that was asked for the rule."""
    _rule(row).update(started_step=None, steps_planned=0, routes=[], targets=[])
    for frame in recorded["steps"][56:]:
        frame["goal"] = deepcopy(recorded["steps"][50]["goal"])


def _unchanged_path(recorded, _row) -> None:
    """The path of the reference with the record of a changed trip."""
    for frame in recorded["steps"][56:]:
        frame["goal"] = deepcopy(recorded["steps"][50]["goal"])


def _dated_back(recorded, row) -> None:
    """The start moved to step 1, so that a changed force would lie after it."""
    record = _rule(row)
    record["started_step"] = record["routes"][0]["step"] = record["targets"][0]["step"] = 1
    recorded["robot_force_samples"][20]["forces"][0][0] += 0.5


def _failed_attempt_first(_recorded, row) -> None:
    record = _rule(row)
    record["routes"].insert(0, {**record["routes"][0], "points": None})
    record["routes"][1]["step"] = 1


def _set(**values):
    return lambda _recorded, row: _rule(row).update(**values)


def _late_route(_recorded, row) -> None:
    _rule(row)["routes"].append({**_rule(row)["routes"][0], "step": 601})


def _other_target(recorded, _row) -> None:
    recorded["steps"][-3]["goal"]["current"][0] += 0.01


def _other_margin(_recorded, row) -> None:
    row["scenario_params"]["simulation_config"]["robot_route_again_margin_m"] = 0.2


@pytest.mark.parametrize(
    ("damage", "text"),
    [
        (_idle, "record"),
        (_unchanged_path, "another point"),
        (_dated_back, "record"),
        (_failed_attempt_first, "record"),
        (_set(targets=[]), "record.targets"),
        (_set(steps_planned=0), "record.steps_planned"),
        (_set(started_step=601), "record.started_step"),
        (_set(after_standing=False), "record.after_standing"),
        (_late_route, "record.routes"),
        (_other_target, "another point"),
        (_other_margin, "record.margin_m"),
    ],
)
def test_a_record_or_path_that_the_rule_does_not_give_is_found(tmp_path, damage, text) -> None:
    """Each is found although the places before the change are untouched."""
    assert _finding(tmp_path / "whole", THROUGH, late=True) == ""
    assert text in _finding(tmp_path / "damaged", THROUGH, late=True, damage=damage)


def _force(sample):
    def damage(recorded, _row):
        recorded["robot_force_samples"][sample]["forces"][0][0] += 0.5

    return damage


def _event(index):
    def damage(recorded, _row):
        recorded["events"][index]["event_type"] = "contact"

    return damage


@pytest.mark.parametrize(
    ("damage", "text"),
    [(_force(53), "force"), (_force(56), ""), (_event(0), "events"), (_event(1), "")],
)
def test_forces_and_events_before_the_change_count(tmp_path, damage, text) -> None:
    """They are compared up to the change like the steps, and free after it."""
    found = _finding(tmp_path, THROUGH, late=True, damage=damage)
    assert (text in found) if text else found == ""


def test_records_of_the_wrong_side_and_other_maps_are_refused(tmp_path) -> None:
    """The reference has no rule, the other side has one, and both use the map of the checkout."""
    plain, ruled = _trip(tmp_path / "a", ASIDE), _trip(tmp_path / "b", ASIDE, late=False)
    for first, second, text in ((plain, plain, "no record"), (ruled, ruled, "reference has")):
        with pytest.raises(ValueError, match=text):
            check.check(check.load(first), check.load(second))

    def other_map(recorded, _row):
        recorded["map_digest"] = "0" * 64

    changed = _trip(tmp_path / "c", ASIDE, late=False, damage=other_map)
    with pytest.raises(ValueError, match="map"):
        check.check(check.load(plain), check.load(changed))


def test_a_trip_without_a_reference_fails_and_more_references_do_not(tmp_path, capsys) -> None:
    """No trip with the rule may stay unchecked. Starts are never printed."""
    first, second = (_trip(tmp_path / str(n), ASIDE, start=n) for n in (1017, 1023))
    new = _trip(tmp_path / "new", ASIDE, late=False, start=1017)
    other = _trip(tmp_path / "other", ASIDE, late=False, start=1019)
    args = ["--expected-version", "a" * 40, "--reference"]
    assert check.main([*args, str(first), str(second), "--trips", str(new)]) == 0
    assert check.main([*args, str(second), "--trips", str(new)]) == 1
    assert check.main([*args, str(first), "--trips", str(new), str(other)]) == 1
    printed = capsys.readouterr().out
    assert "1 trips checked, 0 with a finding, 1 without a reference" in printed
    assert not any(start in printed for start in ("1017", "1019", "1023"))


def test_refuse_old_route_pair(tmp_path):
    reference = _trip(tmp_path / "reference", ASIDE)
    new = _trip(tmp_path / "trip", ASIDE, late=False)
    with pytest.raises(ValueError, match="simulator version"):
        check.main(
            ["--expected-version", "b" * 40, "--reference", str(reference), "--trips", str(new)]
        )
