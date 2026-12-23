"""The judgement of the passage set check on paths made up by hand."""

from __future__ import annotations

import itertools
import math
from typing import TYPE_CHECKING

import pytest
from shapely.geometry import Point, box
from shapely.ops import unary_union

from robot_sf.benchmark.scenario import passage_set_cells as cells
from scripts.validation import check_passage_set as check

if TYPE_CHECKING:
    from pathlib import Path


def _opening(width: float):
    """Return a wall at x = 5 with an opening of the given width around y = 0."""
    return unary_union([box(5, -9, 5.2, -width / 2), box(5, width / 2, 5.2, 9)])


def _walk(points: list[tuple[float, float]], speed: float = 1.3) -> list[tuple[float, float]]:
    """Return positions every 0.1 s along a polyline."""
    track = [points[0]]
    for a, b in itertools.pairwise(points):
        steps = math.ceil(math.dist(a, b) / (speed * 0.1))
        track += [
            (a[0] + (b[0] - a[0]) * k / steps, a[1] + (b[1] - a[1]) * k / steps)
            for k in range(1, steps + 1)
        ]
    return track


def test_timed_path_uses_the_limits_of_the_robot() -> None:
    """10 m from rest to rest at 1.67 m/s, 1.0 and 2.5 m/s2 take 7.16 s; a bend adds its turn."""
    straight = check.timed_path([(0, 0), (4, 0), (10, 0)], {})
    assert (len(straight) - 1) * 0.1 == pytest.approx(7.16, abs=0.1)
    assert straight[10] == pytest.approx((0.5, 0.0))  # half a metre in the first second
    speeds = [math.dist(a, b) / 0.1 for a, b in itertools.pairwise(straight)]
    assert max(speeds) <= 1.67 + 1e-6
    bent = check.timed_path([(0, 0), (10, 0), (10, 10)], {})
    assert (len(bent) - 1) * 0.1 == pytest.approx(2 * 7.16 + math.pi / 2, abs=0.1)
    held = check.timed_path([(0, 0), (10, 0)], {0: 3.0})
    assert held[29] == (0, 0)
    assert len(held) == len(straight) + 30


def test_way_needs_room_for_the_body() -> None:
    """The 0.70 m disc fits through 0.72 m and not through 0.68 m."""
    route = [(0.0, 0.0), (10.0, 0.0)]
    assert check.find_way(route, [], _opening(0.68), 50.0) is None
    assert check.find_way(route, [], _opening(0.72), 50.0)["wall_gap_m"] == pytest.approx(0.01)


def test_robot_waits_until_the_person_has_left_the_opening() -> None:
    """A person comes through the opening and turns off: driving at once meets the person."""
    route = [(0.0, 0.0), (10.0, 0.0)]
    person = _walk([(10, 0), (4, 0), (2, 5)])
    walls = _opening(0.9)
    assert check.gap_to_people(check.timed_path(route, {}), [person]) < 0
    assert check.find_way(route, [person], walls, 50.0, waits=False) is None
    way = check.find_way(route, [person], walls, 50.0)
    assert way["until_s"] > 0
    assert way["people_gap_m"] >= check.PEOPLE_MARGIN_M
    earlier = check.timed_path(route, {0: way["until_s"] - check.WAIT_STEP_S})
    assert check.gap_to_people(earlier, [person]) < check.PEOPLE_MARGIN_M


def test_no_way_when_the_person_stays_in_the_opening_or_time_runs_out() -> None:
    """A person who stops in the opening blocks it for good; so does too short a limit."""
    route = [(0.0, 0.0), (10.0, 0.0)]
    assert check.find_way(route, [_walk([(10, 0), (5, 0)])], _opening(0.9), 50.0) is None
    assert check.find_way(route, [], _opening(0.9), 7.0) is None


def test_problems_of_people_are_named() -> None:
    """A walk through the door is fine; stuck, overlapping, blocked and cut walks are not."""
    door = check.load_case(cells.PEOPLE_MATRIX, "door_0p90_depth_0p26")
    (walker,) = door.walkers
    good = _walk([walker.start, *walker.trajectory])
    assert check.people_problems(door, [good]) == []
    x, y = good[20]
    stuck = good[:20] + [(x, y)] * 100
    assert check.people_problems(door, [stuck]) == ["h1 stuck", "h1 does not arrive"]
    assert "h1 jumps" in check.people_problems(door, [good[:20] + good[40:]])
    aside = _walk([walker.start, (walker.start[0], 1.1), *walker.trajectory])
    assert any("in a wall" in p for p in check.people_problems(door, [aside]))
    assert check.people_problems(door, [good, good]) == ["2 people instead of 1"]


def test_first_sight_waits_for_the_free_line_and_the_range() -> None:
    """A wall hides a person behind it, and 10 m limit the view."""
    walls = _opening(1.0)
    robot = check.timed_path([(0.0, 0.0), (10.0, 0.0)], {})
    hidden = check.first_sight(robot, [(6.0, 3.0)], walls)
    assert hidden > 0
    x = robot[round(hidden * 10)][0]
    # The line from (x, 0) to (6, 3) passes the far edge (5.2, 0.5) from x = 5.04 on.
    assert x == pytest.approx(5.04, abs=0.17)
    assert check.first_sight(robot, [(9.0, 0.0)], walls) == 0.0
    far = check.first_sight(robot, [(12.0, 0.0)], walls)
    assert robot[round(far * 10)][0] == pytest.approx(2.0, abs=0.17)


def test_only_development_starts_are_accepted(tmp_path) -> None:
    """Any other start is refused before an episode runs."""
    with pytest.raises(ValueError, match="outside the development band"):
        check.main(["--run", "--seeds", "999", "--out", str(tmp_path / "rows.jsonl")])


def test_a_folder_is_checked_like_the_committed_set(tmp_path: Path) -> None:
    """Rows of another folder are judged with the walls, people and limits of that folder."""
    scene = next(s for s in cells.people_scenes() if s.name == "door_0p90_depth_0p26")
    wider = cells.with_width(scene, 1.10)
    cells.write_folder([wider], tmp_path / "wider")
    case = check.load_case(check.matrix_for("people", tmp_path / "wider"), wider.name)
    x, y = case.facts["meeting_point"]
    assert case.walls.distance(Point(x, y)) == pytest.approx(0.55)
    (walker,) = case.walkers
    track = _walk([walker.start, *walker.trajectory])
    row = {"name": wider.name, "seed": 1001, "robot": [case.route[0]] * 2, "people": [track]}
    rows = [row | {"kind": kind, "ending": "terminated"} for kind in ("alone", "waiting")]
    rows.append(row | {"kind": "empty", "name": f"{wider.name}__empty", "ending": "success"})
    ((judged,), rest) = check.report(rows, tmp_path / "wider").values()
    assert judged["problems"] == []
    assert judged["undisturbed_gap_m"] < 0
    assert judged["ways"]["wait_at_start"]["wall_gap_m"] == pytest.approx(0.20)
    assert judged["empty_arrivals"] == "1/1"
    assert rest == {}


def test_a_folder_with_a_person_pushed_into_a_wall_is_not_fine(tmp_path: Path) -> None:
    """Two people come each way through 1.17 m. One is pushed against the frame at 1.3 m/s."""
    name = "trial_doorway_1p00_1p26_3to4_b"
    scene = next(s for s in cells.draw_proposals("trial") if s.name == name)
    folder = tmp_path / "deeper" / "trial"
    folder.parent.mkdir()
    cells.write_folder([scene], folder)
    rows = [check.run_episode(kind, name, 1001, folder, 120) for kind in ("alone", "waiting")]
    (judged,) = check.report(rows, folder)["with_people"]
    assert any(p.startswith("h1 hits a wall") for p in judged["problems"]), judged["problems"]


@pytest.mark.parametrize(("overlap_m", "contact"), [(0.0003, True), (-0.0003, False)])
def test_contact_is_judged_before_the_gap_is_rounded(overlap_m: float, contact: bool) -> None:
    """Bodies that overlap by a fraction of a millimetre touch, although the gap reads zero."""
    case = check.load_case(cells.PEOPLE_MATRIX, "opening_corridor_1p50_1p80_1_b")
    x, y = check.timed_path(list(case.route), {})[40]
    person = [(x, y + check.TOUCH_M - overlap_m)] * 3
    row = {"kind": "alone", "robot": [case.route[0]] * 3, "people": [person]}
    found = check.scenario_report(case, [row])
    assert found["undisturbed_gap_m"] == 0.0
    assert found["undisturbed_contact"] is contact
