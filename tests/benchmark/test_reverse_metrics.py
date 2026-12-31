"""Reverse-driving metrics on a scripted trajectory (issue #10675)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from robot_sf.benchmark.metrics import (
    METRIC_NAMES,
    EpisodeData,
    compute_all_metrics,
    curvature_mean,
    direction_changes,
    reverse_distance_m,
    reverse_time_s,
    socnavbench_path_irregularity,
)

DT = 0.1


def _episode(speeds: list[float], *, signed: bool = True, with_reset: bool = True) -> EpisodeData:
    """Straight line along +x with heading 0; each step moves v * dt."""
    x = np.cumsum(np.asarray(speeds) * DT)
    pos = np.column_stack([x, np.zeros_like(x)])
    t = len(speeds)
    return EpisodeData(
        robot_pos=pos,
        robot_vel=np.column_stack([np.asarray(speeds), np.zeros(t)]),
        robot_acc=np.zeros((t, 2)),
        peds_pos=np.zeros((t, 0, 2)),
        ped_forces=np.zeros((t, 0, 2)),
        goal=np.array([10.0, 0.0]),
        dt=DT,
        initial_robot_pos=np.zeros(2) if with_reset else None,
        robot_forward_speed=np.asarray(speeds, dtype=float) if signed else None,
    )


FORWARD_2M_REVERSE_1M = [1.0] * 20 + [-1.0] * 10


@pytest.mark.parametrize("with_reset", [True, False])
def test_forward_two_metres_then_reverse_one_metre(with_reset):
    speeds = FORWARD_2M_REVERSE_1M if with_reset else [1.0] + FORWARD_2M_REVERSE_1M
    data = _episode(speeds, with_reset=with_reset)
    assert reverse_distance_m(data) == pytest.approx(1.0)
    assert reverse_time_s(data) == pytest.approx(1.0)
    assert direction_changes(data) == 1.0
    assert curvature_mean(data) == pytest.approx(0.0, abs=1e-12)


def test_without_signed_speed_the_reversal_still_reads_as_a_half_turn():
    """Documents the old reading that the signed record removes."""
    data = _episode(FORWARD_2M_REVERSE_1M, signed=False)
    assert curvature_mean(data) == pytest.approx(math.pi / 3.0)
    assert math.isnan(reverse_distance_m(data))
    assert math.isnan(reverse_time_s(data))
    assert math.isnan(direction_changes(data))


def test_stop_between_directions_counts_one_change_and_rocking_counts_each():
    assert direction_changes(_episode([1.0] * 5 + [0.0] * 3 + [-1.0] * 5)) == 1.0
    rocking = ([0.5] * 3 + [-0.5] * 3) * 4
    assert direction_changes(_episode(rocking)) == 7.0


def test_forward_only_episode_keeps_curvature_and_heading_metrics():
    """Forward driving: the signed record changes no existing metric column."""
    t = np.linspace(0.0, math.pi, 40)
    pos = np.column_stack([np.cos(t) * 3.0, np.sin(t) * 3.0])
    base = {
        "robot_pos": pos,
        "robot_vel": np.zeros((40, 2)),
        "robot_acc": np.zeros((40, 2)),
        "peds_pos": np.zeros((40, 0, 2)),
        "ped_forces": np.zeros((40, 0, 2)),
        "goal": np.array([-3.0, 0.0]),
        "dt": DT,
        "initial_robot_pos": np.array([3.0, 0.0]),
    }
    old = EpisodeData(**base)
    new = EpisodeData(**base, robot_forward_speed=np.full(40, 0.8))
    assert curvature_mean(new) == curvature_mean(old)
    assert socnavbench_path_irregularity(new) == socnavbench_path_irregularity(old)
    assert reverse_distance_m(new) == 0.0
    assert direction_changes(new) == 0.0


def test_path_irregularity_reads_body_heading_while_reversing():
    data = _episode([1.0] * 10 + [-1.0] * 5)
    # Goal lies ahead along +x: the body faces it throughout, reversing included.
    assert socnavbench_path_irregularity(data) == pytest.approx(0.0, abs=1e-4)  # arccos round-off


def test_new_metrics_are_columns_of_compute_all_metrics():
    for name in ("reverse_time_s", "reverse_distance_m", "direction_changes"):
        assert name in METRIC_NAMES
    values = compute_all_metrics(
        _episode(FORWARD_2M_REVERSE_1M), horizon=100, shortest_path_len=10.0
    )
    assert values["reverse_distance_m"] == pytest.approx(1.0)
    assert values["direction_changes"] == 1.0
    assert values["reverse_time_s"] == pytest.approx(1.0)


def test_misaligned_signed_speed_is_rejected():
    data = _episode(FORWARD_2M_REVERSE_1M)
    data.robot_forward_speed = data.robot_forward_speed[:-1]
    with pytest.raises(ValueError, match="one sample per robot_pos"):
        reverse_time_s(data)
