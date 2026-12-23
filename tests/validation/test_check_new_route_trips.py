"""The check that a trip with a new route equals its reference until the route changed."""

from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path

import pytest

from scripts.validation import check_new_route_trips as check

MAP = "maps/successor_svg_maps/classic_doorway_low_scaled_v1.svg"
DIGEST = hashlib.sha256(Path(MAP).read_bytes()).hexdigest()
#: Beside the opening, which spans y = 12.91 to 14.87 m behind the wall face at x = 23 m.
STAND, FREE, FAR = (23.6, 11.8), (26.0, 13.45), [8.0, 13.45]
NEAR = [23.7, 13.61]


def _write(
    folder: Path, places, *, targets=None, rule=None, late=False, edit=None, start=1
) -> Path:
    """Write one trip with these places; ``targets`` is the next route point after each step."""
    arm = folder / "goal__differential_drive"
    arm.mkdir(parents=True)
    steps = len(places) - 1
    targets = targets or [FAR] * steps
    frames = [{"robot": {"position": list(places[0])}}]
    for step in range(1, steps + 1):  # a step records the target that its command was made for
        before = FAR if step == 1 else targets[step - 2]
        frames.append({"robot": {"position": list(places[step])}, "goal": {"current": before}})
    recorded = {
        "steps": frames,
        "dt": 0.1,
        "map_digest": DIGEST,
        "robot_force_samples": [{"forces": [[float(step), 0.0]]} for step in range(steps)],
        "events": [{"event_type": "near", "time_s": 0.3}, {"event_type": "end", "time_s": 99.0}],
    }
    settings = {}
    if rule is not None:
        settings = {"robot_route_again_margin_m": 0.35}
        settings |= {"robot_route_again_after_standing": True} if late else {}
    row = {"scenario_id": "s", "seed": start, "steps": steps, "termination_reason": "max_steps"}
    row |= {"outcome": {}, "metrics": {}, "algorithm_metadata": {}}
    row |= {"scenario_params": {"map_file": MAP, "simulation_config": settings}}
    row |= {"effective_physics": {"clearance_definition": {"robot_radius_m": 0.35}}}
    if rule is not None:
        row["algorithm_metadata"]["robot_route_again"] = rule
    if edit:
        edit(recorded, row)
    content = gzip.compress(json.dumps(recorded).encode())
    (arm / "p.gz").write_bytes(content)
    digest = hashlib.sha256(content).hexdigest()
    row["episode_trajectory"] = {"path": "p.gz", "sha256": digest}
    (arm / "episodes.jsonl").write_text(json.dumps(row) + "\n")
    return folder


def _rule(step=None, *, late=False, started=None, points=(NEAR, FAR)) -> dict:
    routes = [] if step is None else [{"step": step, "points": points and list(points)}]
    started = (step if late else 0) if started is None else started
    return {"margin_m": 0.35, "after_standing": late, "started_step": started, "routes": routes}


def _check(tmp_path, places, *, targets=None, edit=None, late=False, rule=None, moved=None) -> str:
    """Return the first finding for one pair, or an empty text."""
    changed = list(places)
    if moved is not None:
        changed[moved] = (changed[moved][0] + 0.01, changed[moved][1])
    reference = _write(tmp_path / "ref", places)
    other = _write(tmp_path / "new", changed, targets=targets, rule=rule, late=late, edit=edit)
    result = check.check(check.load(reference), check.load(other))
    assert result["trips"] == 1
    return "; ".join(finding for *_, finding in result["findings"])


def _aside(stop: int = 70) -> list[tuple[float, float]]:
    """Drive on the line, turn aside at step 5 and stand beside the opening."""
    return [FREE] * 5 + [STAND] * (stop - 4)


def _targets(step: int, places) -> list[list[float]]:
    return [FAR] * (step - 1) + [NEAR] * (len(places) - step)


def test_a_route_that_changed_when_a_wall_came_into_the_way_passes(tmp_path) -> None:
    """The path may differ from the step after the change on, and not before."""
    places = _aside()
    new = {"rule": _rule(5), "targets": _targets(5, places)}
    assert _check(tmp_path / "a", places, **new) == ""
    assert _check(tmp_path / "b", places, **new, moved=6) == ""
    assert "step 5" in _check(tmp_path / "c", places, **new, moved=5)


def test_the_late_start_is_expected_when_the_robot_has_stood_at_the_wall(tmp_path) -> None:
    """Fifty places from step 5 on: the rule must start after step 54, not earlier or later."""
    places = _aside()
    for step in (53, 54, 55):
        rule = {"rule": _rule(step, late=True), "targets": _targets(step, places), "late": True}
        found = _check(tmp_path / str(step), places, **rule)
        assert (found == "") == (step == 54), found


@pytest.mark.parametrize("late", [False, True])
def test_a_trip_that_the_rule_had_to_change_does_not_pass_without_a_change(tmp_path, late) -> None:
    """The reference tells that a wall was in the way; an idle rule is a missing intervention."""
    found = _check(tmp_path, _aside(), rule=_rule(late=late), late=late)
    assert "never acted" in found


@pytest.mark.parametrize("late", [False, True])
def test_a_trip_without_a_wall_in_the_way_equals_its_reference_to_the_end(tmp_path, late) -> None:
    """Waiting on the line is no reason for a new route."""
    places = [FREE] * 80
    assert _check(tmp_path / "a", places, rule=_rule(late=late), late=late) == ""
    assert "step 79" in _check(tmp_path / "b", places, rule=_rule(late=late), late=late, moved=79)


@pytest.mark.parametrize(
    ("rule", "text"),
    [
        (_rule(601, late=True), "acted after step 601"),
        (_rule(1, late=True), "acted after step 1"),
        (_rule(54, late=True, started=0), "started_step"),
        (_rule(54, late=True, started=53), "started_step"),
        (_rule(54, late=False), "asked for"),
        ({**_rule(54, late=True), "margin_m": 0.2}, "asked for"),
        (_rule(54, late=True, points=None, started=54), "started_step"),
    ],
)
def test_an_impossible_record_is_found(tmp_path, rule, text) -> None:
    """The record must agree with the path, the settings and itself."""
    places = _aside()
    assert text in _check(tmp_path, places, rule=rule, late=True, targets=_targets(54, places))


def _force(recorded, _row) -> None:
    recorded["robot_force_samples"][2]["forces"][0][0] += 0.5


def _late_force(recorded, _row) -> None:
    recorded["robot_force_samples"][60]["forces"][0][0] += 0.5


def _event(recorded, _row) -> None:
    recorded["events"][0]["event_type"] = "contact"


def _end(recorded, _row) -> None:
    recorded["events"][1]["event_type"] = "contact"


@pytest.mark.parametrize(
    ("edit", "text"),
    [(_force, "force"), (_late_force, ""), (_event, "events"), (_end, "")],
)
def test_forces_and_events_before_the_change_count(tmp_path, edit, text) -> None:
    """They are compared up to the change like the steps, and free after it."""
    places = _aside()
    found = _check(tmp_path, places, rule=_rule(5), targets=_targets(5, places), edit=edit)
    assert (text in found) if text else found == ""


def test_the_route_point_after_the_step_counts(tmp_path) -> None:
    """At step 5 the robot reaches a point, and the wall is in the way of the next one."""
    places = [STAND] * 9
    toward = [[26.0, 11.8]] * 4 + [FAR] * 4

    def first_point(recorded, _row):
        recorded["steps"][1]["goal"]["current"] = toward[0]

    reference = _write(tmp_path / "ref", places, targets=toward, edit=first_point)
    for step in (4, 5, 6):
        targets = toward[: step - 1] + [NEAR] * (9 - step)
        rule = _rule(step)
        new = _write(tmp_path / str(step), places, targets=targets, rule=rule, edit=first_point)
        found = check.check(check.load(reference), check.load(new))["findings"]
        assert (not found) == (step == 5), found


def test_records_of_the_wrong_side_and_other_maps_are_refused(tmp_path) -> None:
    """The reference has no rule, the other side has one, and both use the map of the checkout."""
    places = [FREE] * 60
    plain, ruled = _write(tmp_path / "a", places), _write(tmp_path / "b", places, rule=_rule())
    for first, second, text in ((plain, plain, "no record"), (ruled, ruled, "reference has")):
        with pytest.raises(ValueError, match=text):
            check.check(check.load(first), check.load(second))

    def other_map(recorded, _row):
        recorded["map_digest"] = "0" * 64

    changed = _write(tmp_path / "c", places, rule=_rule(), edit=other_map)
    with pytest.raises(ValueError, match="map"):
        check.check(check.load(plain), check.load(changed))


def test_a_trip_without_a_reference_fails_and_more_references_do_not(tmp_path, capsys) -> None:
    """No trip with the rule may stay unchecked. Starts are never printed."""
    places = [FREE] * 60
    first = _write(tmp_path / "a", places, start=1017)
    second = _write(tmp_path / "b", places, start=1023)
    new = _write(tmp_path / "c", places, start=1017, rule=_rule())
    assert check.main(["--reference", str(first), str(second), "--trips", str(new)]) == 0
    assert check.main(["--reference", str(second), "--trips", str(new)]) == 1
    other = _write(tmp_path / "d", places, start=1019, rule=_rule())
    assert check.main(["--reference", str(first), "--trips", str(new), str(other)]) == 1
    printed = capsys.readouterr().out
    assert "1 trips checked, 0 with a finding, 1 without a reference" in printed
    assert "1017" not in printed and "1023" not in printed
