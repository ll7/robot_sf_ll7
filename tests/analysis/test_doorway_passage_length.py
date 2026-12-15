"""Synthetic traces for the exploratory doorway passage measures."""

import pytest

from scripts.analysis.doorway_passage_length.measures import measure_passage


def _trace(robot, *pedestrians):
    frames = [
        {
            "time_s": index,
            "robot": {"position": [x, 14]},
            "pedestrians": [
                {"id": actor, "position": [path[index], 14]}
                for actor, path in enumerate(pedestrians)
            ],
        }
        for index, x in enumerate(robot)
    ]
    return {"dt": 1.0, "reset": frames[0], "steps": frames[1:]}


def test_wait_is_slow_time_in_the_entry_band_before_first_entry():
    trace = _trace(
        [24.5, 24.5, 23.8, 23.75, 22.8, 22.8, 23.5, 23.5],
        [20.4, 20.45, 20.45, 20.45, 21.3, 21.3, 21.3, 21.3],
        [19, 19, 19, 19, 19, 19, 19, 19],
    )
    report = measure_passage(trace, length_m=2)
    assert report.waiting_s == pytest.approx({"robot": 1, "pedestrian:0": 3})


@pytest.mark.parametrize(
    ("robot_x", "backed_out"),
    [
        ([25, 22.5, 23.5, 24.5], True),
        ([25, 22.5, 21.5, 20.5], False),
        ([25, 22.5, 22.3, 22.2], False),
        ([25, 23, 24, 25], False),
    ],
)
def test_backout_requires_a_passage_visit_and_exit_on_its_entry_side(robot_x, backed_out):
    report = measure_passage(_trace(robot_x), length_m=2)
    assert report.robot_backed_out is backed_out


@pytest.mark.parametrize(
    ("robot_x", "pedestrian_x", "length_m", "orders"),
    [
        ([24, 21, 20, 20], [19, 22, 24, 25], 2, ["robot"]),
        ([25, 22, 20, 19], [20, 23, 24, 24], 2, ["pedestrian"]),
        ([25, 19], [19, 25], 2, ["tie"]),
        ([24, 22.5, 22.5], [20, 21.5, 21.5], 2, ["neither"]),
        ([25, 20, 20, 20], [20, 20, 20, 24], 2, []),
        ([22.2, 21.8], [21.8, 22.2], 0.1, ["tie"]),
        ([25, 19], [5, 38], 2, []),
    ],
)
def test_far_edge_order_requires_shared_passage_time(robot_x, pedestrian_x, length_m, orders):
    report = measure_passage(_trace(robot_x, pedestrian_x), length_m=length_m)
    assert [visit.first_clearer for visit in report.overlaps] == orders
    assert all(visit.pedestrian == "pedestrian:0" for visit in report.overlaps)
