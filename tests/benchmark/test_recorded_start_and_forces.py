"""The recording says how a trip starts and whom each recorded force of the robot pushes."""

from __future__ import annotations

from functools import cache
from pathlib import Path

import numpy as np
import pytest

from robot_sf.benchmark.map_runner import map_runner
from robot_sf.benchmark.map_runner.map_runner_episode import run_map_episode
from scripts.validation.check_step_zero_seed_pairing import _load_arm

CAMPAIGN = "configs/benchmarks/paper_experiment_matrix_v2_h600_s30_benchmark_data_v0_2_0_{}.yaml"


@cache
def _trip(campaign, scene, planner="goal", seed=1001, steps=30):
    arm = _load_arm(Path(CAMPAIGN.format(campaign)))
    (spec,) = (p for p in arm.planners if p.key == planner)
    row = run_map_episode(
        {**arm.scenarios[scene], "telemetry": {"analysis_trace": "gzip"}},
        seed,
        horizon=steps,
        dt=0.1,
        record_forces=True,
        snqi_weights=None,
        snqi_baseline=None,
        algo=spec.algo,
        algo_config_path=str(spec.algo_config_path) if spec.algo_config_path else None,
        scenario_path=arm.matrix,
        policy_builder=map_runner._build_policy,
    )
    trace = row["_episode_trajectory_payload"]
    return trace["steps"], row["algorithm_metadata"]["robot_force_samples"]


def test_start_holds_the_whole_route_and_every_persons_goal():
    steps, _ = _trip("main", "classic_doorway_high_scaled_v1")
    robot, people = steps[0]["start"]["robot"], steps[0]["start"]["pedestrians"]
    assert robot["goal"] == robot["route"][-1] and robot["next_point"] == 0
    assert steps[1]["goal"]["current"] in robot["route"]
    x, y = zip(*robot["goal_zone"], strict=True)
    assert min(x) <= robot["goal"][0] <= max(x) and min(y) <= robot["goal"][1] <= max(y)
    assert [p["id"] for p in people] == [p["id"] for p in steps[0]["pedestrians"]]
    assert people[0]["path"] == [[22.25, 14.43], [30.0, 14.43], [31.5, 15.5]]
    assert people[0]["walks_toward"] == people[0]["path"][0] and people[0]["waits_on_the_way"]
    assert {p["walks"] for p in people} == {"own path"}
    assert all(p["desired_speed_m_s"] == 1.3 < p["max_speed_m_s"] for p in people)
    assert all("start" not in step for step in steps[1:])


def test_equal_starts_are_equal_in_the_recording_and_others_are_not():
    scene = "classic_cross_trap_medium"
    start = _trip("main", scene)[0][0]["start"]
    assert _trip("main", scene, planner="social_force")[0][0]["start"] == start
    assert _trip("ped_inattentive", scene)[0][0]["start"] == start
    assert _trip("main", scene, seed=1002)[0][0]["start"] != start
    # The size of the robot moves a point on the way, not the goal. Only the whole route shows it.
    usual, larger = (
        _trip(campaign, "classic_bottleneck_low")[0][0]["start"]["robot"]
        for campaign in ("main", "radius_045")
    )
    assert larger["goal"] == usual["goal"] and larger["route"] != usual["route"]


def test_visibility_at_the_reset_follows_the_robots_range():
    frame = _trip("main", "classic_cross_trap_medium")[0][0]
    here = np.array(frame["robot"]["position"])
    seen = {p["id"]: p["visibility_state"] for p in frame["start"]["pedestrians"]}
    assert set(seen.values()) == {"visible", "occluded"}
    for person in frame["pedestrians"]:
        if np.hypot(*(np.array(person["position"]) - here)) > 10.0:
            assert seen[person["id"]] == "occluded"
    full = _trip("perfect_perception", "classic_cross_trap_medium")[0][0]["start"]["pedestrians"]
    assert {p["visibility_state"] for p in full} == {"visible"}


def test_each_force_names_its_person_place_and_velocity():
    steps, forces = _trip("main", "classic_realworld_double_bottleneck_high")
    paths = [p["path"] for p in steps[0]["start"]["pedestrians"]]
    assert len(forces) == len(steps) - 1
    kept = moved = 0
    for before, after, sample in zip(steps, steps[1:], forces, strict=False):
        ids = [p["id"] for p in before["pedestrians"]]
        assert sample["ped_ids"] == ids == [p["id"] for p in after["pedestrians"]]
        for row, (old, new) in enumerate(
            zip(before["pedestrians"], after["pedestrians"], strict=True)
        ):
            if new["route_restarts"] == old["route_restarts"]:
                kept += 1
                assert sample["peds_pos"][row] == pytest.approx(old["position"], abs=1e-9)
                assert sample["peds_vel"][row] == pytest.approx(old["velocity"], abs=1e-9)
            else:
                # Set back to the start of the route in this step, before the forces are worked out.
                moved += 1
                far = np.hypot(*(np.array(sample["peds_pos"][row]) - old["position"]))
                near = np.hypot(*(np.array(sample["peds_pos"][row]) - new["position"]))
                assert paths[row] and near < 0.3 and far > 5.0
    assert kept > 500 and moved > 0


def test_forecast_gap_begins_one_frame_after_first_sight():
    steps, _ = _trip(
        "main_cvref", "francis2023_exiting_room", planner="prediction_planner", steps=40
    )
    (person,) = steps[0]["start"]["pedestrians"]
    states = [
        person["visibility_state"],
        *(s["pedestrians"][0]["visibility_state"] for s in steps[1:]),
    ]
    first = states.index("visible")
    assert 0 < first < len(steps) - 1
    gaps = [step["planner"]["forecast_gap_m"] for step in steps[1:]]  # gaps[k]: decided at frame k
    assert gaps[:first] == [None] * first and gaps[first] is not None
