"""Switches for counter-experiments: one changed rule or number per planner.

* The moment without a permitted move. ORCA then drives the velocity that breaks its constraints
  least (van den Berg et al. 2011, section 5.3), and the bounded sampler stops. Each can use the
  other's rule.
* The sampler's gap to pedestrians, apart from its gap to walls.
* ORCA's gap to pedestrians who walk. It already keeps one to those who stand and to walls.
* What GA3C-CADRL's network sees: nobody.
* Who counts for the hybrids' 0.6 m/s band: nobody, or only people ahead.
"""

from __future__ import annotations

import json
import math
from dataclasses import replace

import numpy as np
import pytest

from robot_sf.planner import socnav_sampling_v2 as sampling
from robot_sf.planner.socnav_base import SamplingPlannerAdapter, SocNavPlannerConfig
from scripts.validation import check_solver_radii
from tests.planner import test_release_planner_inputs as inputs

base = inputs.base
SAMPLING = "socnav_sampling"


def _policy(key, base, passage, **params):
    algo, config = inputs._resolve(key, base[0], 1001)
    return inputs._policy(algo, {**config, **params}, base[0], passage, 1001)


def _people(passage, obs, places, velocities):
    """Replace the people in the observation. Places are relative to the robot, in its frame."""
    places = np.asarray(places, dtype=float).reshape(-1, 2)
    people = obs["robot_position"] + places
    obs = dict(
        obs,
        pedestrians_positions=people,
        pedestrians_velocities=np.asarray(velocities, dtype=float).reshape(-1, 2),
        pedestrians_count=np.array([len(people)]),
    )
    inputs.RobotEnv._update_occupancy_grid(passage, obs, people)
    return obs


def _surrounded(base):
    """Seven people close in on the robot. Those ahead come faster than those behind."""
    passage, obs, _, _ = inputs._passage(base[1], 16.0, 0, 0, 0, speed=0.0, people=False)
    angles = np.arange(7) * 2 * math.pi / 7
    ring = np.column_stack((np.cos(angles), np.sin(angles)))
    return passage, _people(passage, obs, ring, -ring * (1.0 + 0.5 * ring[:, :1]))


def _gap_ahead(base, distance, *, speed=0.0):
    """One person stands in the middle of a 1.80 m passage."""
    passage, obs, _, _ = inputs._passage(base[1], 1.80, 0, 0, 0, speed=speed, people=False)
    return passage, _people(passage, obs, [[distance, 0.0]], [[0.0, 0.0]])


def _breaks_a_half_plane(planner):
    """Independent look at the solver: does its velocity violate one of its own lines?"""
    sim, robot = planner._rvo2_sim, planner._rvo2_robot_id
    velocity = np.array(sim.getAgentVelocity(robot))
    lines = [sim.getAgentORCALine(robot, i) for i in range(sim.getAgentNumORCALines(robot))]
    # The permitted side is left of the direction.
    return max(
        float(np.cross([dx, dy, 0], np.append(velocity, 0) - [x, y, 0])[2] * -1)
        for x, y, dx, dy in lines
    )


def test_orca_without_a_free_velocity_moves_or_stops_as_told(base):
    passage, obs = _surrounded(base)
    own = _policy("orca", base, passage)
    velocity = own._planner_adapter.plan_velocity_world(obs)
    assert _breaks_a_half_plane(own._planner_adapter) > 0.1  # the moment is real
    assert np.linalg.norm(velocity) > 0.05

    stopping = _policy("orca", base, passage, orca_no_free_velocity_rule="stop")
    assert stopping(obs) == (0.0, 0.0)
    assert stopping._planner_adapter.diagnostics()["no_free_velocity_stops"] == 1
    assert "no_free_velocity_stops" not in own._planner_adapter.diagnostics()


@pytest.mark.parametrize("distance", [1.5, 3.0, 6.0])
def test_orca_with_a_free_velocity_does_not_notice_the_switch(base, distance):
    passage, obs = _gap_ahead(base, distance, speed=0.4)
    own = _policy("orca", base, passage)
    command = own(obs)
    assert _breaks_a_half_plane(own._planner_adapter) < 1e-4
    assert _policy("orca", base, passage, orca_no_free_velocity_rule="stop")(obs) == command


#: Two people walk and two stand. Only a velocity of exactly zero is standing.
PLACES = [[2.0, 0.6], [2.6, -0.7], [3.5, 0.2], [4.0, -0.3]]
SPEEDS = [[-0.8, 0.0], [0.0, 0.0], [1e-6, 0.0], [0.0, 0.0]]
MARGIN = {"orca_walking_margin_m": 0.12}


def _solver_input(policy, obs):
    """Drive one decision and read what RVO2 holds: radii in the order of the people, and walls."""
    planner = policy._planner_adapter
    command = policy(obs)
    sim, robot = planner._rvo2_sim, planner._rvo2_robot_id
    radii = [round(sim.getAgentRadius(i), 6) for i in planner._rvo2_ped_ids]
    walls = [sim.getObstacleVertex(i) for i in range(sim.getNumObstacleVertices())]
    lines = planner._wall_half_planes
    return command, radii, (round(sim.getAgentRadius(robot), 6), walls, lines)


def test_orca_margin_widens_only_people_who_walk(base):
    passage, obs, _, _ = inputs._passage(base[1], 3.0, 0, 0, 0, speed=0.4, people=False)
    obs = _people(passage, obs, PLACES, SPEEDS)
    command, radii, rest = _solver_input(_policy("orca", base, passage), obs)
    wider, wider_radii, wider_rest = _solver_input(_policy("orca", base, passage, **MARGIN), obs)
    assert radii == [0.28, 0.40, 0.28, 0.40]
    assert wider_radii == [0.40, 0.40, 0.40, 0.40]
    assert rest[0] == 0.35 and rest[1] and rest[2]  # the walls are there
    assert wider_rest == rest
    assert wider != command


def test_orca_margin_follows_a_person_who_stops_and_starts(base):
    """The solver is kept between decisions, so the radius must be set at every one."""
    passage, obs = _gap_ahead(base, 2.0, speed=0.4)
    policy = _policy("orca", base, passage, orca_walking_margin_m=0.06)
    seen = []
    for speed in (-0.5, 0.0, 0.0, -0.5, 0.0):
        obs = _people(passage, obs, [[2.0, 0.3]], [[speed, 0.0]])
        seen += _solver_input(policy, obs)[1]
        decision = policy._planner_adapter.diagnostics()["last_decision"]
        assert decision == {"solver_radius_m": seen[-1:], "solver_stands": [speed == 0.0]}
    assert seen == [0.34, 0.40, 0.40, 0.34, 0.40]
    record = policy._planner_adapter.diagnostics()
    assert (record["walking_margin_m"], record["walking_margin_steps"]) == (0.06, 2)
    assert record["solver_radius_person_steps"] == {"stands": {"0.4": 3}, "walks": {"0.34": 2}}
    # At the goal nothing is solved, so nothing is left over from the decision before.
    policy(dict(obs, goal_current=obs["robot_position"]))
    empty = {"solver_radius_m": None, "solver_stands": None}
    assert policy._planner_adapter.diagnostics()["last_decision"] == empty


def test_orca_margin_of_zero_is_the_release_planner(base):
    passage, obs, _, _ = inputs._passage(base[1], 3.0, 0, 0, 0, speed=0.4, people=False)
    obs = _people(passage, obs, PLACES, SPEEDS)
    own = _policy("orca", base, passage)
    zero = _policy("orca", base, passage, orca_walking_margin_m=0)
    assert _solver_input(zero, obs) == _solver_input(own, obs)
    configs = [p._planner_adapter.config for p in (own, zero)]
    assert configs[0] == configs[1] and configs[0].to_dict() == configs[1].to_dict()
    records = [p._planner_adapter.diagnostics() for p in (own, zero)]
    assert records[0] == records[1] and not any("walking" in key for key in records[0])


@pytest.mark.parametrize("frozen", [False, True])
def test_orca_margin_leaves_people_who_stand_as_older_settings_treat_them(base, frozen):
    """Without a share they are obstacles in the solver, in a frozen replay agents of 0.28 m."""
    passage, obs, _, _ = inputs._passage(base[1], 3.0, 0, 0, 0, speed=0.4, people=False)
    obs = _people(passage, obs, PLACES, SPEEDS)

    def solver(**params):
        policy = _policy("orca", base, passage, **params)
        adapter = policy._planner_adapter
        adapter.config = replace(adapter.config, orca_stationary_share=None)
        adapter._frozen_stationary_agents = frozen
        return _solver_input(policy, obs)

    _, radii, rest = solver()
    _, wider, wider_rest = solver(**MARGIN)
    assert radii == ([0.28] * 4 if frozen else [0.28] * 2)
    assert wider == ([0.40, 0.28, 0.40, 0.28] if frozen else [0.40] * 2)
    assert wider_rest == rest


def _trip(name, scene, steps=25):
    """Drive the first steps of a reference trip with the campaign's own runner and write it."""
    scenario = inputs._scenario(scene, 1002)
    scenario["simulation_config"] = {**scenario["simulation_config"], "max_episode_steps": steps}
    scenario["telemetry"] = {"analysis_trace": "gzip"}
    row = inputs.loop.run_map_episode(
        scenario,
        1002,
        horizon=steps,
        dt=inputs.DT,
        record_forces=False,
        snqi_weights=None,
        snqi_baseline=None,
        algo="orca",
        algo_config_path=str(inputs.ROOT / f"configs/algos/{name}.yaml"),
        scenario_path=inputs.MATRIX,
        policy_builder=inputs.runner._build_policy,
    )
    return row, row["_episode_trajectory_payload"]


def test_every_radius_of_a_trip_is_recorded_and_checked():
    # Two people stand in this scene and one walks up to them.
    row, path = _trip("orca_release_v0_2_0_walking_margin_012", "francis2023_join_group")
    assert row["algorithm_metadata"]["config"]["orca_walking_margin_m"] == 0.12
    counts = row["algorithm_metadata"]["planner_runtime"]["solver_radius_person_steps"]
    assert set(counts) == {"stands", "walks"} and all(set(c) == {"0.4"} for c in counts.values())
    assert sum(len(f["planner"]["solver_radius_m"]) for f in path["steps"][1:]) == sum(
        count for group in counts.values() for count in group.values()
    )
    assert check_solver_radii.finding(row, path, 0.40) is None

    assert check_solver_radii.finding(row, path, 0.34) == "step 1: radius 0.4"
    people = path["steps"][3]["planner"]["solver_radius_m"]
    people[0] = 0.28
    assert check_solver_radii.finding(row, path, 0.40) == "step 3: radius 0.28"
    del people[0]
    assert "observed people" in check_solver_radii.finding(row, path, 0.40)

    release, own = _trip("orca_release_v0_0_8", "francis2023_join_group")
    assert "margin" not in json.dumps(release["algorithm_metadata"]["planner_runtime"])
    assert "orca_walking_margin_m" not in json.dumps(release)
    assert not any("solver_radius_m" in frame.get("planner", {}) for frame in own["steps"])
    assert check_solver_radii.finding(release, own, 0.40) == "no margin to people who walk"


def test_orca_margin_reaches_the_solver_used_without_rvo2(base):
    """The fallback builds its own half-planes. A walker with the margin is one with a wider body."""
    adapter = _policy("orca", base, _gap_ahead(base, 2.0)[0], **MARGIN)._planner_adapter
    plain = replace(adapter.config, orca_walking_margin_m=0.0)

    def lines(config, radius, people):
        adapter.config = config
        built = adapter._build_orca_lines(
            robot_pos=np.zeros(2),
            robot_heading=0.0,
            robot_velocity=np.array([0.4, 0.0]),
            ped_positions=np.array(PLACES),
            ped_velocities=np.array(SPEEDS),
            robot_radius=0.35,
            ped_radius=radius,
            time_step=0.1,
            handle_stationary_pedestrians=people,
            walking_margin=config.orca_walking_margin_m,
        )
        return [(*line.point, *line.direction) for line in built]

    wider, own = lines(adapter.config, 0.28, True), lines(plain, 0.28, True)
    broad = lines(plain, 0.40, True)
    assert [wider[0], wider[2]] == [broad[0], broad[2]] != [own[0], own[2]]
    assert [wider[1], wider[3]] == [own[1], own[3]] != [broad[1], broad[3]]


def test_sampler_without_a_free_motion_stops_or_moves_as_told(base):
    passage, obs = _gap_ahead(base, inputs.R + inputs.P + 0.05)
    own = _policy(SAMPLING, base, passage)
    assert own(obs)[0] == 0.0
    assert own._planner_adapter._last_sampling_v2["all_blocked"] is True

    moving = _policy(SAMPLING, base, passage, sampling_no_free_motion_rule="least_blocked")
    assert abs(moving(obs)[0]) > 0.0
    record = moving._planner_adapter.diagnostics()
    assert record["no_free_motion_rule"] == "least_blocked"
    assert record["least_blocked_steps"] == 1
    assert "no_free_motion_rule" not in own._planner_adapter.diagnostics()


def test_sampler_with_a_free_motion_does_not_notice_the_switch(base):
    passage, obs = _gap_ahead(base, 5.0, speed=0.4)
    own = _policy(SAMPLING, base, passage)(obs)
    moving = _policy(SAMPLING, base, passage, sampling_no_free_motion_rule="least_blocked")
    assert moving(obs) == own
    assert moving._planner_adapter.diagnostics()["least_blocked_steps"] == 0


@pytest.mark.parametrize("side", [1.0, -1.0], ids=["ahead", "behind"])
def test_sampler_that_stands_beside_a_clear_move_does_not_use_the_other_rule(
    base, monkeypatch, side
):
    """Only one moving sample is clear, in one driving direction. It costs more than standing."""
    passage, obs = _gap_ahead(base, 5.0)
    # Backward samples exist only toward a goal behind the robot.
    obs = dict(obs, goal_current=obs["robot_position"] + [4.0 * side, 0.0])
    params = {"sampling_no_free_motion_rule": "least_blocked", "sampling_speed_weight": 0.0}
    clear = [None]
    rollout = sampling._rollout

    def watched(pos, heading, speed0, steer, speed, *args, **kwargs):
        points, travelled = rollout(pos, heading, speed0, steer, speed, *args, **kwargs)
        watched.speed = speed
        return points, travelled

    def blocked(start, points, *args):
        """Moving samples end blocked at their last point, except one of the wanted direction."""
        if abs(watched.speed) < 0.01:
            return points.shape[0]
        if clear[0] is None and watched.speed * side > 0:
            clear[0] = watched.speed
            return points.shape[0]
        return 0

    monkeypatch.setattr(sampling, "_rollout", watched)
    monkeypatch.setattr(sampling, "_first_blocked", blocked)
    # The clear sample is the outermost heading, so its angle cost exceeds that of standing.
    policy = _policy(SAMPLING, base, passage, **params, occupancy_angle_weight=5.0)
    speed, _ = policy(obs)
    record = policy._planner_adapter.diagnostics()
    assert clear[0] is not None and speed == 0.0
    assert (record["least_blocked_steps"], record["least_blocked_first_decision"]) == (0, None)

    # The same picture without the clear sample is the moment for the rule.
    monkeypatch.setattr(
        sampling,
        "_first_blocked",
        lambda start, points, *args: points.shape[0] if abs(watched.speed) < 0.01 else 0,
    )
    speed, _ = policy(obs)
    record = policy._planner_adapter.diagnostics()
    assert abs(speed) > 0.0
    assert (record["least_blocked_steps"], record["least_blocked_first_decision"]) == (1, 1)


def test_sampler_decides_without_a_reset(base):
    """The campaign resets each planner. Other callers create the adapter and drive at once."""
    passage, obs = _gap_ahead(base, inputs.R + inputs.P + 0.05)
    config = _policy(SAMPLING, base, passage)._planner_adapter.config
    fresh = SamplingPlannerAdapter(config=config)
    assert len(fresh.plan(obs)) == 2
    assert "least_blocked_steps" not in fresh.diagnostics()

    other = _policy(SAMPLING, base, passage, sampling_no_free_motion_rule="least_blocked")
    moving = SamplingPlannerAdapter(config=other._planner_adapter.config)
    assert moving.diagnostics()["least_blocked_steps"] == 0
    moving.plan(obs)
    assert moving.diagnostics()["least_blocked_steps"] == 1
    assert moving.diagnostics()["least_blocked_first_decision"] == 0


def _clearances_used(monkeypatch, policy, obs):
    """Centre distances below which the swept test blocks, for walls and for people."""
    used, original = set(), sampling._first_blocked

    def spy(start, points, clearance, peds, ped_radius, threshold, ped_vel, dt):
        used.add((round(threshold, 9), round(ped_radius + threshold, 9)))
        return original(start, points, clearance, peds, ped_radius, threshold, ped_vel, dt)

    monkeypatch.setattr(sampling, "_first_blocked", spy)
    policy(obs)
    return used


@pytest.mark.parametrize("distance", [inputs.R + inputs.P + 0.05, 3.0], ids=["blocked", "free"])
def test_sampler_gap_to_people_leaves_the_gap_to_walls(base, monkeypatch, distance):
    passage, obs = _gap_ahead(base, distance)
    own = _policy(SAMPLING, base, passage)
    wider = _policy(SAMPLING, base, passage, sampling_pedestrian_margin=0.10)
    assert _clearances_used(monkeypatch, own, obs) == {(0.35, 0.63)}
    assert _clearances_used(monkeypatch, wider, obs) == {(0.35, 0.73)}
    assert wider._planner_adapter.diagnostics()["pedestrian_margin_m"] == 0.10


def test_sampler_keeps_the_wider_gap_beside_a_person(base):
    """Drive past a standing person in an empty room and measure the passing gap."""

    def passing_gap(**params):
        passage, obs, _, _ = inputs._passage(base[1], 16.0, 0, 0, 0, speed=0.0, people=False)
        robot = inputs.DifferentialDriveRobot(base[1].simulator.robots[0].config)
        robot.reset_state((tuple(obs["robot_position"]), 0.0))
        passage.simulator.robots = [robot]
        policy = _policy(SAMPLING, base, passage, **params)
        person = obs["robot_position"] + [2.0, 0.1]
        gaps = []
        for _ in range(40):
            (x, y), heading = robot.pose
            speed, turn = robot.current_speed
            obs = dict(
                obs,
                robot_position=np.array([x, y]),
                robot_heading=np.array([heading]),
                robot_speed=np.array([speed, turn]),
                robot_velocity_xy=speed * inputs._axes(heading)[0],
                robot_angular_velocity=np.array([turn]),
                goal_next_valid=np.zeros(1),
                goal_next=np.zeros(2),
            )
            obs = _people(passage, obs, [person - [x, y]], [[0.0, 0.0]])
            passage.simulator.robot_poses = [robot.pose]
            action = inputs.loop._policy_command_to_env_action(
                env=passage, config=base[1].config, command=policy(obs)
            )
            robot.apply_action(robot.parse_action(action), inputs.DT)
            gaps.append(math.dist(robot.pos, person) - inputs.R - inputs.P)
        assert robot.pos[0] > person[0]
        return min(gaps)

    own, wider = passing_gap(), passing_gap(sampling_pedestrian_margin=0.10)
    assert own < 0.10 <= wider + 0.02


def test_ga3c_without_people_in_its_input_drives_as_in_an_empty_room(base):
    passage, obs = _gap_ahead(base, 2.0, speed=0.4)
    own = _policy("sacadrl", base, passage)
    hidden = _policy("sacadrl", base, passage, sacadrl_hide_people=True)
    empty = _people(passage, obs, [], [])
    before = {key: np.copy(value) for key, value in obs.items()}
    assert hidden(obs) == own(empty)
    assert own(obs) != own(empty)  # the person matters here
    assert all(np.array_equal(before[key], obs[key]) for key in obs)
    assert hidden._planner_adapter.diagnostics()["hidden_people_steps"] == 1
    assert "hidden_people_steps" not in own._planner_adapter.diagnostics()


@pytest.mark.parametrize("key", [inputs.HYBRID, inputs.CONTINUOUS])
def test_hybrid_band_can_ignore_people_behind(base, key):
    """The 0.6 m/s band runs from 0.25 to 1.37 m of surface gap."""
    passage, obs = _gap_ahead(base, 3.0, speed=0.4)

    def level(policy, *people):
        adapter = policy._planner_adapter
        places = [[side * (inputs.R + inputs.P + gap), 0.0] for side, gap in people]
        state = adapter._extract_state(_people(passage, obs, places, [[0.0, 0.0]] * len(places)))
        cap = adapter._v4_human_speed_cap(state)
        safety = adapter._last_v4_speed_safety
        assert cap <= safety["braking_cap"] + 1e-9
        return safety["level"]

    own = _policy(key, base, passage)
    ahead = _policy(key, base, passage, v4_moderate_band_people="ahead")
    never = _policy(key, base, passage, v4_moderate_clearance_human=0.25)
    front, back = 1, -1
    for people, expected in (
        ([(front, 1.0)], ("moderate", "moderate", "braking")),
        ([(back, 1.0)], ("moderate", "braking", "braking")),
        ([(back, 0.3), (front, 1.0)], ("moderate", "moderate", "braking")),
        ([(back, 0.2)], ("slow", "slow", "slow")),
        ([(back, 0.1)], ("stop", "stop", "stop")),
        ([(back, 1.5)], ("braking", "braking", "braking")),
    ):
        assert tuple(level(p, *people) for p in (own, ahead, never)) == expected, people
    safety = ahead._planner_adapter.diagnostics()["speed_safety"]
    assert safety["moderate_band_people"] == "ahead"
    assert safety["moderate_band_released_steps"] == 1
    assert "moderate_band_people" not in own._planner_adapter.diagnostics()["speed_safety"]


@pytest.mark.parametrize("key", [inputs.HYBRID, inputs.CONTINUOUS])
def test_hybrids_record_when_the_band_sets_the_speed_limit(base, key):
    """Counted in every arm: here in decisions 1 and 3 of five, with the first at 1."""
    passage, obs = _gap_ahead(base, 5.0, speed=0.4)
    gaps = (3.0, 1.0, 0.2, 0.8, 2.0)

    def record(**params):
        policy = _policy(key, base, passage, **params)
        for gap in gaps:
            policy(_people(passage, obs, [[inputs.R + inputs.P + gap, 0.0]], [[0.0, 0.0]]))
        safety = policy._planner_adapter.diagnostics()["speed_safety"]
        return safety["moderate_band_binding_steps"], safety["moderate_band_first_binding"]

    assert record() == record(v4_moderate_band_people="ahead") == (2, 1)
    assert record(v4_moderate_clearance_human=0.25) == (0, None)


def test_hybrid_band_refuses_an_unknown_choice(base):
    passage, _ = _gap_ahead(base, 3.0)
    with pytest.raises(ValueError, match="v4_moderate_band_people"):
        _policy(inputs.HYBRID, base, passage, v4_moderate_band_people="behind")


@pytest.mark.parametrize(
    ("name", "value", "error"),
    [
        ("orca_no_free_velocity_rule", "brake", ValueError),
        ("sampling_no_free_motion_rule", True, ValueError),
        ("sampling_pedestrian_margin", -0.1, ValueError),
        ("sampling_pedestrian_margin", "wide", TypeError),
        ("orca_walking_margin_m", -0.12, ValueError),
        ("orca_walking_margin_m", math.nan, ValueError),
        ("orca_walking_margin_m", True, TypeError),
        ("orca_walking_margin_m", None, TypeError),
        ("sacadrl_hide_people", 1, TypeError),
    ],
)
def test_switches_refuse_unknown_values(name, value, error):
    with pytest.raises(error, match=name):
        SocNavPlannerConfig(**{name: value})


def test_switches_enter_the_settings_only_when_changed():
    default = SocNavPlannerConfig().to_dict()
    changed = {
        "orca_no_free_velocity_rule": "stop",
        "sampling_no_free_motion_rule": "least_blocked",
        "sampling_pedestrian_margin": 0.1,
        "sacadrl_hide_people": True,
        "orca_walking_margin_m": 0.12,
    }
    assert not set(changed) & set(default)
    assert SocNavPlannerConfig(**changed).to_dict() == {**default, **changed}


@pytest.mark.parametrize(
    ("key", "file", "change"),
    [
        (
            "orca",
            "orca_release_v0_2_0_stop_without_free_velocity",
            {"orca_no_free_velocity_rule": "stop"},
        ),
        (
            SAMPLING,
            "socnav_sampling_release_v0_2_0_least_blocked",
            {"sampling_no_free_motion_rule": "least_blocked"},
        ),
        (
            SAMPLING,
            "socnav_sampling_release_v0_2_0_people_margin_010",
            {"sampling_pedestrian_margin": 0.1},
        ),
        ("orca", "orca_release_v0_2_0_people_horizon_1s", {"orca_time_horizon": 1.0}),
        ("orca", "orca_release_v0_2_0_walking_margin_012", MARGIN),
        ("sacadrl", "socnav_release_v0_2_0_hidden_people", {"sacadrl_hide_people": True}),
    ],
)
def test_profile_changes_one_setting_of_the_release_planner(base, key, file, change):
    """The campaign's own resolver, with the profile in place of the release file."""
    row = inputs.PLANNERS[key]

    def resolved(path):
        algo, config = inputs.loop.resolve_episode_policy_runtime(
            default_algo=row["algo"],
            algo_config_path=path,
            algo_config=inputs.loop._parse_algo_config(path),
            scenario=base[0],
            seed=1001,
        )
        passage, _, _, _ = inputs._passage(base[1], 1.80, 0, 0, 0, people=False)
        policy = inputs._policy(algo, config, base[0], passage, 1001)
        return policy._planner_adapter.config.to_dict()

    release = resolved(row["algo_config"])
    assert resolved(f"configs/algos/{file}.yaml") == {**release, **change}


BAND = "configs/policy_search/candidates/{}_release_0_2_0_{}.yaml"


@pytest.mark.parametrize(
    ("key", "path", "change"),
    [
        (
            "risk_dwa",
            "configs/algos/risk_dwa_release_v0_2_0_person_gap_015.yaml",
            {"safe_distance": 0.15},
        ),
        *(
            (key, BAND.format(key, tag), change)
            for key in (inputs.HYBRID, inputs.CONTINUOUS)
            for tag, change in (
                ("no_moderate_band", {"v4_moderate_clearance_human": 0.25}),
                ("moderate_band_ahead", {"v4_moderate_band_people": "ahead"}),
            )
        ),
    ],
)
def test_other_profiles_change_one_setting_too(base, key, path, change):
    row = inputs.PLANNERS[key]

    def resolved(file):
        file = file.strip()
        algo, config = inputs.loop.resolve_episode_policy_runtime(
            default_algo=row["algo"],
            algo_config_path=file,
            algo_config=inputs.loop._parse_algo_config(file),
            scenario=base[0],
            seed=1001,
        )
        passage, _, _, _ = inputs._passage(base[1], 1.80, 0, 0, 0, people=False)
        return vars(inputs._policy(algo, config, base[0], passage, 1001)._planner_adapter.config)

    assert resolved(path) == {**resolved(row["algo_config"]), **change}
