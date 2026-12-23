"""Interventions in a running episode: each acts as told, and only when the scenario asks."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from robot_sf.benchmark.map_runner import map_runner
from robot_sf.benchmark.map_runner.episode_interventions import EpisodeInterventions
from robot_sf.robot.differential_drive import DifferentialDriveRobot, DifferentialDriveSettings
from robot_sf.training.scenario_loader import build_robot_config_from_scenario, load_scenarios
from tests.planner import test_release_planner_inputs as inputs

CORRIDOR = Path("configs/scenarios/counter_corridor.yaml")
HOLD = {"entry_x_m": 9.0, "exit_x_m": 13.0, "gap_m": 1.0, "deceleration_m_s2": 1.5}
R, P = 0.35, 0.28


def _scenario(name="counter_corridor_1p50_line_0p00", **interventions):
    path = CORRIDOR.with_name("counter_corridor_later.yaml") if name == LATER else CORRIDOR
    scene = dict(next(s for s in load_scenarios(path) if s["name"] == name))
    for key, value in inputs.RELEASE["scenario_defaults"].items():
        scene[key] = {**value, **(scene.get(key) or {})}
    for key, value in inputs.RELEASE["scenario_overrides"].items():
        scene[key] = {**scene.get(key, {}), **value} if isinstance(value, dict) else value
    if interventions:
        scene["simulation_config"]["interventions"] = interventions
    return scene


LATER = "counter_corridor_1p50_line_0p00_person_later"
WAITS = {"entry_x_m": 9.0, "exit_x_m": 13.0, "gap_m": 1.0, "aside_m": 1.2}

OUT = {
    "entry_x_m": 9.0,
    "exit_x_m": 13.0,
    "line_y_m": 6.0,
    "near_exit_m": 1.71,
    "gap_m": 1.0,
    "behind_m": 0.3,
    "speed_m_s": 0.5,
    "deceleration_m_s2": 1.5,
}


def _drive(scene, steps=70, dt=0.1, key="goal", seen=None, asked=None):
    """Drive one trip.

    ``seen`` collects the time step of each planner call, ``asked`` the planner's commands.
    """

    def builder(name, config, **options):
        policy, meta = map_runner._build_policy(name, config, **options)
        if seen is None and asked is None:
            return policy, meta

        def watched(obs):
            if seen is not None:
                seen.append(float(np.ravel(obs.get("sim_timestep", [np.nan]))[0]))
            command = policy(obs)
            if asked is not None:
                asked.append(tuple(float(v) for v in command))
            return command

        watched.__dict__.update(policy.__dict__)
        return watched, meta

    row = map_runner._run_map_episode(
        scene,
        1001,
        horizon=steps,
        dt=dt,
        record_forces=True,
        snqi_weights=None,
        snqi_baseline=None,
        algo=inputs.PLANNERS[key]["algo"],
        algo_config_path=inputs.PLANNERS[key].get("algo_config", "").strip() or None,
        scenario_path=CORRIDOR.resolve(),
        record_simulation_step_trace=True,
        policy_builder=builder,
    )
    trace = row["algorithm_metadata"]["simulation_step_trace"]
    frames = [trace["reset"], *trace["steps"]]
    robot = np.array([f["robot"]["position"] for f in frames])
    person = np.array([f["pedestrians"][0]["position"] for f in frames])
    return row, robot, person


def _front_gap(robot, person):
    """Smallest gap between the robot's front and the entry while the person is not yet out."""
    waiting = person[:, 0] > 9.0 - P
    return 9.0 - R - robot[waiting, 0].max()


def _is_one_metre(gap):
    return 0.97 <= gap <= 1.0


def test_measure_of_the_gap_refuses_what_the_first_version_reached():
    assert _is_one_metre(1.0) and _is_one_metre(0.97)
    assert not _is_one_metre(0.95) and not _is_one_metre(0.968) and not _is_one_metre(1.01)


@pytest.mark.parametrize("key", [inputs.HYBRID, inputs.CONTINUOUS])
@pytest.mark.parametrize(("width", "line"), [("1p50", "0p00"), ("1p80", "0p16")])
def test_robot_waits_one_metre_outside_until_the_person_is_out(key, width, line):
    name = f"counter_corridor_{width}_line_{line}"
    planner: list = []
    held, robot, person = _drive(
        _scenario(name, hold_outside=HOLD), key=key, steps=170, asked=planner
    )
    gap = _front_gap(robot, person)
    assert _is_one_metre(gap), gap
    frames = held["algorithm_metadata"]["simulation_step_trace"]["steps"]
    held_steps = [
        i
        for i, (asked, done) in enumerate(zip(planner, frames, strict=True))
        if abs(done["planner"]["selected_action"]["linear_velocity"] - asked[0]) > 1e-9
    ]
    record = held["algorithm_metadata"]["episode_interventions"]["hold_outside"]
    assert len(held_steps) == record["steps_changed"] > 5
    speed = np.array([f["planner"]["applied_plant_velocity"]["linear_m_s"] for f in frames])
    # While the hold limits the speed, the robot brakes with 1.5 m/s2 at most, to the end.
    first, last = held_steps[0], held_steps[-1]
    assert np.diff(speed[first : last + 1]).min() / 0.1 >= -1.5 - 1e-6
    # Turning is the planner's in every step.
    turns = [f["planner"]["selected_action"]["angular_velocity"] for f in frames]
    assert turns == pytest.approx([asked[1] for asked in planner])
    out = np.flatnonzero(person[:, 0] <= 9.0 - P)[0]
    assert robot[-1, 0] > robot[out, 0] + 1.0  # it goes on afterwards
    settings = held["scenario_params"]["simulation_config"]["interventions"]
    assert settings == {"hold_outside": HOLD}


@pytest.mark.parametrize("room", [0.0005, 0.002, 0.005])
def test_hold_keeps_a_small_speed_and_the_turn(room):
    """Close to its place the limit is a few cm/s. Rounding it to zero would brake too hard."""
    simulator = SimpleNamespace(
        robot_pos=[(9.0 - 1.0 - R - room, 6.0)],
        ped_pos=np.array([[11.0, 6.0]]),
        ped_vel=np.array([[-1.2, 0.0]]),
    )
    config = SimpleNamespace(
        robot_config=SimpleNamespace(radius=R), sim_config=SimpleNamespace(ped_radius=P)
    )
    env = SimpleNamespace(simulator=simulator, config=config)
    speed, turn = EpisodeInterventions({"hold_outside": HOLD}, dt=0.1).apply(0, (1.0, 0.4), env)
    # One step at this speed and then 1.5 m/s2 use up the room exactly.
    assert 0.0 < speed < 0.05
    assert speed * 0.1 + speed**2 / (2 * 1.5) == pytest.approx(room)
    assert turn == 0.4


def test_free_hybrid_enters_while_the_person_is_inside():
    free, robot, person = _drive(_scenario(), key=inputs.HYBRID, steps=90)
    assert "episode_interventions" not in free["algorithm_metadata"]
    assert _front_gap(robot, person) < 0.0


def test_later_release_changes_nothing_before_and_holds_for_its_time():
    _, free, _ = _drive(_scenario(), steps=30)
    row, held, _ = _drive(_scenario(delay_release={"step": 5, "seconds": 1.0}), steps=30)
    np.testing.assert_array_equal(held[:6], free[:6])
    speed = np.linalg.norm(np.diff(held, axis=0), axis=1) / 0.1
    assert speed[5] < speed[4] and speed[9:15].max() < 1e-9 and speed[15] > 0.05
    record = row["algorithm_metadata"]["episode_interventions"]
    assert record == {"delay_release": {"steps_changed": 10, "first_step": 5}}


def test_planner_keeps_its_period_when_the_step_is_halved():
    seen: list[float] = []
    row, robot, _ = _drive(
        _scenario(decision_period_s=0.1), steps=60, dt=0.05, key="risk_dwa", seen=seen
    )
    assert len(seen) == 30
    assert seen == pytest.approx([0.1] * 30)
    assert row["algorithm_metadata"]["episode_interventions"]["decision_period_s"] == {
        "steps_changed": 30,
        "first_step": 1,
    }
    literal: list[float] = []
    _drive(_scenario(), steps=60, dt=0.05, key="risk_dwa", seen=literal)
    assert literal == pytest.approx([0.05] * 60)
    _, whole, _ = _drive(_scenario(), steps=30, key="risk_dwa")
    assert np.linalg.norm(robot[2::2] - whole[1:], axis=1).max() < 0.06


def test_period_equal_to_the_step_changes_nothing():
    _, free, person = _drive(_scenario(), steps=40)
    _, same, same_person = _drive(_scenario(decision_period_s=0.1), steps=40)
    np.testing.assert_array_equal(free, same)
    np.testing.assert_array_equal(person, same_person)


def test_only_the_named_person_forgets_the_side():
    from tests.sim.test_walker_passes_resting_robot import _scene

    sim = _scene((9.0, 10.0), (13.0, 10.05), goal=(3.0, 10.0))
    env = type("Env", (), {"simulator": sim})()
    passing = sim.pysf_sim.peds.resting_robot_passing
    part = {"pedestrian": 0, "first_step": 12, "last_step": 14}
    interventions = EpisodeInterventions({"clear_passing_side": part}, dt=0.1)
    for step in range(20):
        before = passing._sides.copy()
        assert interventions.apply(step, (0.3, 0.1), env) == (0.3, 0.1)
        cleared = 12 <= step <= 14
        assert (passing._sides == (0 if cleared else before)).all()
        sim.step_once([(0.0, 0.0)])
        if step == 11:
            assert passing._sides[0] != 0  # there is something to forget
    assert interventions.record()["clear_passing_side"] == {"steps_changed": 3, "first_step": 12}


def test_moving_robot_ends_the_memory_without_any_intervention():
    """Clearing the side only at the restart could therefore change one step at most."""
    from tests.sim.test_walker_passes_resting_robot import _scene

    sim = _scene((9.0, 10.0), (13.0, 10.05), goal=(3.0, 10.0))
    passing = sim.pysf_sim.peds.resting_robot_passing
    for _ in range(12):
        sim.step_once([(0.0, 0.0)])
    assert passing._sides[0] != 0
    sim.robots[0].state.velocity = (0.1, 0.0)
    sim.step_once([(0.0, 0.0)])
    assert len(passing._sides) == 0


@pytest.mark.parametrize(
    ("entry", "message"),
    [
        ({}, "at least one"),
        ({"hold": {}}, "unknown or empty part"),
        ({"hold_outside": {**HOLD, "exit_x_m": 8.0}}, "before exit_x_m"),
        ({"hold_outside": {**HOLD, "deceleration_m_s2": 0}}, "too small"),
        ({"hold_outside": {"entry_x_m": 9.0}}, "missing"),
        ({"delay_release": {"step": 1.5, "seconds": 1.0}}, "whole number"),
        ({"clear_passing_side": {"pedestrian": 0, "first_step": 3, "last_step": 2}}, "after"),
        ({"decision_period_s": 0}, "positive"),
    ],
)
def test_wrong_entries_fail_when_the_scenario_loads(entry, message):
    scene = _scenario()
    scene["simulation_config"]["interventions"] = entry
    with pytest.raises(ValueError, match=message):
        build_robot_config_from_scenario(scene, scenario_path=CORRIDOR.resolve())


def test_period_must_fit_the_step():
    with pytest.raises(ValueError, match="multiple of the step"):
        EpisodeInterventions({"decision_period_s": 0.1}, dt=0.04)


@pytest.mark.parametrize("key", [inputs.HYBRID, inputs.CONTINUOUS])
def test_person_waits_outside_until_the_robot_is_out(key):
    """The robot is inside first in both trips; only the person's way differs."""
    _, robot, person = _drive(_scenario(LATER), key=key, steps=300)
    held, moved, waiting = _drive(_scenario(LATER, person_waits_outside=WAITS), key=key, steps=300)
    enters = int(np.flatnonzero(robot[:, 0] + R > 9.0)[0])
    assert person[enters, 0] - P >= 13.0  # the robot is in, the person is not
    assert int(np.flatnonzero(person[:, 0] - P < 13.0)[0]) > enters
    # Nothing differs until the robot is in.
    np.testing.assert_array_equal(robot[: enters + 1], moved[: enters + 1])
    np.testing.assert_array_equal(person[: enters + 1], waiting[: enters + 1])
    inside = (moved[:, 0] + R > 9.0) & (moved[:, 0] - R < 13.0)
    assert (waiting[inside, 0] - P >= 13.0).all()
    leaves = int(np.flatnonzero(inside)[-1]) + 1
    assert moved[leaves, 0] - R >= 13.0
    assert waiting[leaves] == pytest.approx((14.28, 7.2), abs=0.25)  # 1 m outside, 1.2 m beside
    assert np.abs(np.diff(waiting[leaves - 5 : leaves], axis=0)).max() < 1e-6  # stands
    returns = leaves + int(np.flatnonzero(waiting[leaves:, 1] < waiting[leaves, 1] - 0.02)[0])
    assert moved[returns, 0] - R >= 14.28 + P  # not in front of the robot
    after = waiting[leaves:]
    assert held["status"] == "success"  # the trip ends while the person walks on
    assert after[-1, 0] < 11.0
    through = (after[:, 0] > 9.0) & (after[:, 0] < 13.0)
    assert np.abs(after[through, 1] - 6.0).max() < 0.75 - P
    record = held["algorithm_metadata"]["episode_interventions"]["person_waits_outside"]
    assert record["first_step"] == enters and record["steps_changed"] > 20
    # Until the robot has gone past, not only until it is out: the time in between is on record.
    assert record["extra_wait_s"] == pytest.approx(0.1 * (returns - leaves), abs=0.21)
    assert record["extra_wait_s"] > 1.0


def test_person_waiting_outside_needs_a_person_who_comes_toward_the_robot():
    scene = _scenario(LATER, person_waits_outside={**WAITS, "entry_x_m": 0.5, "exit_x_m": 1.0})
    with pytest.raises(ValueError, match="nobody walks through the passage"):
        _drive(scene, steps=3)


def test_person_who_is_in_first_goes_first():
    """In the ordinary corridor the person is in before the robot, so nothing changes."""
    _, robot, person = _drive(_scenario(), steps=120, key=inputs.HYBRID)
    held, moved, waiting = _drive(
        _scenario(person_waits_outside=WAITS), steps=120, key=inputs.HYBRID
    )
    np.testing.assert_array_equal(robot, moved)
    np.testing.assert_array_equal(person, waiting)
    record = held["algorithm_metadata"]["episode_interventions"]["person_waits_outside"]
    assert record == {"steps_changed": 0, "first_step": None, "extra_wait_s": 0.0}


@pytest.mark.parametrize("key", [inputs.HYBRID, inputs.CONTINUOUS])
def test_robot_backs_out_for_the_person_inside(key):
    """Forced from outside: the planner and the robot's own setting stay without a backward gear."""
    scene = {**_scenario(LATER, robot_backs_out=OUT), "backward_driving": False}
    scene["robot_config"] = {**scene["robot_config"], "limited_reverse": False}
    plain = {**_scenario(LATER), "backward_driving": False, "robot_config": scene["robot_config"]}
    asked: list = []
    row, robot, person = _drive(scene, key=key, steps=300, asked=asked)
    _, free, _ = _drive(plain, key=key, steps=80)
    record = row["algorithm_metadata"]["episode_interventions"]["robot_backs_out"]
    first = record["first_step"]
    np.testing.assert_array_equal(robot[: first + 1], free[: first + 1])
    assert 9.0 < robot[first, 0] + R and person[first, 0] < 14.99 <= person[first - 1, 0]
    steps = row["algorithm_metadata"]["simulation_step_trace"]["steps"]
    speed = np.array([s["planner"]["applied_plant_velocity"]["linear_m_s"] for s in steps])
    done = [s["planner"]["selected_action"]["linear_velocity"] for s in steps]
    replaced = np.array([abs(d - a[0]) > 1e-9 for d, a in zip(done, asked, strict=True)])
    backward = np.flatnonzero(speed < -1e-9)
    assert backward.size and backward.min() >= first
    assert replaced[backward].all() and replaced.sum() <= record["steps_changed"]
    changed = [k for a, b in record["changed_steps"] for k in range(a, b + 1)]
    assert set(backward) <= set(changed) and len(changed) == record["steps_changed"]
    # The person's body is still outside: the rule counts the last 1.71 m before the passage.
    assert 1.5 < person[first, 0] - P - 13.0 <= 1.71
    assert speed.min() >= -0.5 - 1e-9 and min(a[0] for a in asked) >= 0.0
    # 1 m before the entry, until the person has left the passage; then it goes on and arrives.
    assert 9.0 - R - robot[first:, 0].min() == pytest.approx(1.0, abs=0.005)
    returns = backward.max() + 1 + int(np.flatnonzero(speed[backward.max() + 1 :] > 0.05)[0])
    assert person[returns, 0] <= 9.0 - P + 0.05
    assert row["status"] == "success"
    physics = row["effective_physics"]["release_design_parameters"]
    assert physics["robot_reverse_speed_cap_m_s"] == 0.0
    assert row["scenario_params"]["backward_driving"] is False


@pytest.mark.parametrize(("behind", "moves"), [(None, True), (1.5, True), (0.95, False)])
def test_robot_that_backs_out_stops_for_somebody_behind(behind, moves):
    """0.95 m between the centres leaves 0.32 m, just the 0.30 m that stay free."""
    people = [[12.0, 6.0]] + ([] if behind is None else [[10.0 - behind, 6.0]])
    drive = SimpleNamespace(pose=((10.0, 6.0), 0.0), current_speed=(0.0, 0.0))
    simulator = SimpleNamespace(robots=[drive], ped_pos=np.array(people))
    config = SimpleNamespace(
        robot_config=SimpleNamespace(radius=R), sim_config=SimpleNamespace(ped_radius=P)
    )
    env = SimpleNamespace(simulator=simulator, config=config)
    speed, _ = EpisodeInterventions({"robot_backs_out": OUT}, dt=0.1).apply(0, (1.0, 0.0), env)
    assert (speed < -0.3) is moves and speed <= 0.0


@pytest.mark.parametrize("dt", [0.1, 0.05])
def test_robot_that_backs_out_keeps_the_whole_gap_behind_it(dt):
    """On the real drive, which averages the speeds before and after a step."""
    drive = DifferentialDriveRobot(
        DifferentialDriveSettings(
            radius=R,
            max_linear_speed=1.67,
            max_angular_speed=1.0,
            max_linear_accel=1.0,
            max_linear_decel=2.5,
            max_angular_accel=3.2,
            limited_reverse=True,
            max_reverse_speed=0.5,
        )
    )
    drive.reset_state(((10.0, 6.0), 0.0))
    behind = 8.9
    simulator = SimpleNamespace(robots=[drive], ped_pos=np.array([[12.0, 6.0], [behind, 6.0]]))
    config = SimpleNamespace(
        robot_config=SimpleNamespace(radius=R), sim_config=SimpleNamespace(ped_radius=P)
    )
    env = SimpleNamespace(simulator=simulator, config=config)
    part = EpisodeInterventions({"robot_backs_out": OUT}, dt=dt)
    for step in range(round(6.0 / dt)):
        speed, turn = part.apply(step, (0.0, 0.0), env)
        now, turning = drive.current_speed
        drive.apply_action(((speed - now) / dt, (turn - turning) / dt), dt)
    gap = drive.pos[0] - R - (behind + P)
    assert drive.current_speed[0] == pytest.approx(0.0, abs=1e-6)
    assert 0.30 - 1e-9 <= gap <= 0.31


def test_backing_out_stands_alone():
    with pytest.raises(ValueError, match="stands alone"):
        EpisodeInterventions({"robot_backs_out": OUT, "hold_outside": HOLD}, dt=0.1)
