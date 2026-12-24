"""Planter decisions use the frame before the command, even at the last step."""

from types import SimpleNamespace as NS

import pytest

from robot_sf.benchmark.map_runner.episode_interventions import EpisodeInterventions


def hold(rule="clock", **extra):
    return EpisodeInterventions(
        {"planter_stop": {"rule": rule, "gap_m": 2.25}, **extra}, dt=0.1
    )


def frame(x=8.0, y=6.0, dy=0.0, robot_y=6.0):
    return NS(
        simulator=NS(robot_pos=[(6.4, robot_y)], ped_pos=[(x, y)], ped_vel=[(0.0, dy)]),
        config=NS(robot_config=NS(radius=0.35), sim_config=NS(ped_radius=0.28)),
    )


def test_clock_lifts_at_decision_and_stays_up():
    h = hold()
    command = (1.0, -0.5)
    assert h.apply(69, command, frame()) == (0.0, -0.5)
    assert h.record()["planter_stop"]["release"] is None
    assert h.apply(70, command, frame()) == command
    assert h.apply(71, command, frame()) == command
    record = h.record()["planter_stop"]
    assert record["steps_changed"] == 1
    assert record["release"]["step"] == 70
    assert record["release"]["time_s"] == 7.0
    assert record["release"]["reason"] == "clock"
