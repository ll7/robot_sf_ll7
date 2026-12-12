"""Pedestrian desired speed, speed cap and initial speed for 0.2.0 (#10526, #10640, #10644)."""

from __future__ import annotations

import copy
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from pysocialforce import Simulator as PySFSimulator
from pysocialforce.config import SimulatorConfig

from robot_sf.benchmark.effective_physics import capture_effective_physics
from robot_sf.benchmark.map_runner.map_runner_env import build_env_config
from robot_sf.benchmark.map_runner.map_runner_identity import (
    _scenario_with_episode_seed_defaults,
)
from robot_sf.gym_env.environment_factory import make_robot_env
from robot_sf.nav.spawn_clearance import SPAWN_CLEARANCE_MARGIN_M
from robot_sf.sim import pedestrian_speed_model as speed_model
from robot_sf.sim.pedestrian_speed_model import (
    FOUNDATION_SPEED_MODEL,
    LEGACY_SPEED_MODEL,
    SPREAD_SPEED_ARM,
    AuthoredSpawnClearanceError,
    draw_spread_speeds,
)
from robot_sf.sim.sim_config import SimulationSettings
from robot_sf.training.scenario_loader import load_scenarios
from tests.sim.legacy_speed_replay_digest import legacy_release_trajectories

FOUNDATION = Path("configs/scenarios/classic_interactions_francis2023_foundation_wall_v1.yaml")
RELEASE = Path("configs/scenarios/classic_interactions_francis2023_release_0_0_8_v1.yaml")
#: Robot radius of the 0.2.0 plant (#10659); set explicitly so the pins do not move
#: when the default radius changes.
FOUNDATION_ROBOT_RADIUS_M = 0.45


def _scenarios(path: Path) -> dict[str, dict]:
    return {row["name"]: copy.deepcopy(dict(row)) for row in load_scenarios(path)}


def _with_robot_radius(scenario: dict, radius: float) -> dict:
    scenario.setdefault("robot_config", {})["radius"] = radius
    return scenario


def _env(scenario: dict, seed: int, path: Path = FOUNDATION):
    scenario = _scenario_with_episode_seed_defaults(scenario, seed=seed)
    config = build_env_config(scenario, scenario_path=path)
    env = make_robot_env(config=config, seed=seed, debug=False)
    env.reset(seed=seed)
    return env


def _speeds(env) -> tuple[np.ndarray, np.ndarray, dict]:
    peds = env.simulator.pysf_sim.peds
    return (
        np.asarray(peds.desired_speeds, dtype=float).copy(),
        np.asarray(peds.speed_model_record["per_agent_speed_caps_m_s"], dtype=float),
        peds.speed_model_record,
    )


# --- 0.0.8 stays byte for byte -------------------------------------------------------


#: Trajectories of the frozen 0.0.8 path recorded from the code before this change
#: (commit 68cc51b17) with ``python -m tests.sim.legacy_speed_replay_digest <path>``.
LEGACY_TRAJECTORIES = Path(__file__).with_name("fixtures") / "legacy_0_0_8_speed_replay.npz"


def test_frozen_0_0_8_release_replays_recorded_trajectories():
    """The 0.0.8 matrix replays the recorded pedestrian states, caps and robot poses.

    The tolerance only absorbs last-bit rounding between CPUs; any change of the speed
    model moves values by far more (a 0.5 m/s spawn speed at 0.1 s steps).
    """
    recorded = np.load(LEGACY_TRAJECTORIES)
    current = legacy_release_trajectories()
    assert sorted(current) == sorted(recorded.files)
    for case, array in current.items():
        np.testing.assert_allclose(array, recorded[case], rtol=0.0, atol=1e-6, err_msg=case)


def test_release_matrix_keeps_legacy_speed_model():
    config = build_env_config(next(iter(_scenarios(RELEASE).values())), scenario_path=RELEASE)
    assert config.sim_config.pedestrian_speed_model == LEGACY_SPEED_MODEL
    assert "pedestrian_speed_model" not in config.sim_config.to_dict()


# --- three separate values ------------------------------------------------------------


def _single_ped_sim(desired: float, cap: float, velocity: float) -> PySFSimulator:
    state = np.array([[0.0, 0.0, velocity, 0.0, 200.0, 0.0, 0.5]])
    sim = PySFSimulator(state, obstacles=None, config=SimulatorConfig())
    sim.peds.assign_speed_model(np.array([desired]), np.array([cap]))
    return sim


def test_goal_force_uses_desired_speed_and_cap_limits_velocity():
    """A free walker settles at v0; a faster walker is cut to the cap, not to v0."""
    sim = _single_ped_sim(desired=1.3, cap=1.69, velocity=0.0)
    for _ in range(80):
        sim.step()
    assert np.linalg.norm(sim.peds.vel()[0]) == pytest.approx(1.3, abs=1e-3)
    assert sim.peds.max_speeds[0] == pytest.approx(1.69)

    fast = _single_ped_sim(desired=1.3, cap=1.69, velocity=3.0)
    fast.step()
    assert np.linalg.norm(fast.peds.vel()[0]) == pytest.approx(1.69)


def test_legacy_desired_speed_assignment_still_couples_cap():
    sim = _single_ped_sim(desired=1.0, cap=1.3, velocity=0.5)
    sim.peds.assign_desired_speeds(np.array([1.0]))
    assert not sim.peds.speed_caps_separate
    assert sim.peds.desired_speeds is sim.peds.max_speeds


def test_cap_below_desired_speed_is_refused():
    sim = _single_ped_sim(desired=1.3, cap=1.69, velocity=0.0)
    with pytest.raises(ValueError, match="below desired_speeds"):
        sim.peds.assign_speed_model(np.array([1.3]), np.array([1.0]))


def test_wall_profile_selects_foundation_speed_model():
    settings = SimulationSettings(obstacle_force_law="moussaid_2009_nearest_v1")
    assert settings.pedestrian_speed_model == FOUNDATION_SPEED_MODEL
    assert "pedestrian_speed_model" not in settings.to_dict()
    assert SimulationSettings(**settings.to_dict()).pedestrian_speed_model == FOUNDATION_SPEED_MODEL


def test_walkers_and_waiting_roles_get_separate_v0_cap_and_initial_speed():
    """Walkers start at v0 toward their first target; waiting roles start at rest."""
    scenario = _with_robot_radius(
        _scenarios(FOUNDATION)["francis2023_leave_group"], FOUNDATION_ROBOT_RADIUS_M
    )
    env = _env(scenario, 1001)
    try:
        desired, caps, record = _speeds(env)
        singles = env.simulator.map_def.single_pedestrians
        offset = len(desired) - len(singles)
        initial = np.asarray(record["per_agent_initial_speeds_m_s"])
        for index, ped in enumerate(singles):
            row = offset + index
            assert desired[row] == pytest.approx(1.3)
            assert caps[row] == pytest.approx(1.69)
            expected = (
                0.0 if ped.role == "wait" or (ped.goal is None and not ped.trajectory) else 1.3
            )
            assert initial[row] == pytest.approx(expected), ped.id
        assert {ped.role for ped in singles} >= {"wait", "leave"}
    finally:
        env.close()

    walker = _scenarios(FOUNDATION)["classic_station_platform_medium"]
    env = _env(_with_robot_radius(walker, FOUNDATION_ROBOT_RADIUS_M), 1001)
    try:
        _desired, _caps, record = _speeds(env)
        singles = env.simulator.map_def.single_pedestrians
        offset = len(_desired) - len(singles)
        velocities = env.simulator.pysf_state.pysf_states()[:, 2:4]
        for index, ped in enumerate(singles):
            row = offset + index
            target = np.asarray(ped.goal if ped.goal is not None else ped.trajectory[0])
            heading = target - np.asarray(ped.start)
            heading /= np.linalg.norm(heading)
            assert record["per_agent_initial_speeds_m_s"][row] == pytest.approx(1.3)
            assert velocities[row] == pytest.approx(1.3 * heading)
    finally:
        env.close()


# --- authored speeds survive (#10640) -----------------------------------------------------


@pytest.mark.parametrize("start_mode", ("walk", "wait", "stationary"))
def test_trajectory_start_waypoint_sets_live_and_recorded_speed(start_mode):
    scenario = _with_robot_radius(
        _scenarios(FOUNDATION)["francis2023_pedestrian_obstruction"], FOUNDATION_ROBOT_RADIUS_M
    )
    config = build_env_config(scenario, scenario_path=FOUNDATION)
    actor = next(iter(config.map_pool.map_defs.values())).single_pedestrians[0]
    x, y = actor.start
    target = (x, y + 1.0)
    override = {"id": "h1", "goal": None, "speed_m_s": 0.3, "trajectory": [(x, y)]}
    if start_mode != "stationary":
        override["trajectory"].extend([(x, y), target])
    if start_mode == "wait":
        override["wait_at"] = [{"waypoint_index": 1, "wait_s": 1.0}]
    scenario["single_pedestrians"] = [override]

    env = _env(scenario, 1001)
    try:
        state = env.simulator.pysf_state.pysf_states()[-1]
        initial_speed = _speeds(env)[2]["per_agent_initial_speeds_m_s"][-1]
        expected_speed = 0.3 if start_mode == "walk" else 0.0
        assert state[2:4] == pytest.approx((0.0, expected_speed))
        assert initial_speed == pytest.approx(np.linalg.norm(state[2:4]))
        assert state[4:6] == pytest.approx(target if start_mode == "walk" else (x, y))
    finally:
        env.close()


def test_authored_speed_survives_population_default():
    """An authored 0.7 m/s actor keeps v0 0.7 m/s while generated walkers get 1.3 m/s."""
    scenario = _scenarios(FOUNDATION)["classic_station_platform_medium"]
    scenario["single_pedestrians"] = [{"id": "p2", "speed_m_s": 0.7}]
    env = _env(_with_robot_radius(scenario, FOUNDATION_ROBOT_RADIUS_M), 1001)
    try:
        desired, caps, record = _speeds(env)
        singles = env.simulator.map_def.single_pedestrians
        offset = len(desired) - len(singles)
        row = offset + [ped.id for ped in singles].index("p2")
        assert offset > 0, "fixture needs generated walkers next to the scripted ones"
        assert desired[:offset] == pytest.approx(1.3)
        assert caps[:offset] == pytest.approx(1.69)
        assert desired[row] == pytest.approx(0.7)
        assert caps[row] == pytest.approx(0.91)
        assert record["per_agent_speed_sources"][row] == "authored_speed_m_s"
    finally:
        env.close()


@pytest.mark.parametrize("seed", (1001, 1002, 1003))
def test_authored_slow_actor_walks_at_its_authored_speed(seed):
    """Measured: the 0.3 m/s actor walks at 0.3 m/s (0.0.8: 1.3 x 0.3 = 0.39 m/s)."""
    scenario = _with_robot_radius(
        _scenarios(FOUNDATION)["francis2023_pedestrian_obstruction"], FOUNDATION_ROBOT_RADIUS_M
    )
    env = _env(scenario, seed)
    try:
        positions = []
        action = np.zeros(env.action_space.shape, dtype=env.action_space.dtype)
        for step in range(31):
            if step >= 5:
                positions.append(env.simulator.ped_pos[-1].copy())
            env.step(action)
        dt = env.config.sim_config.time_per_step_in_secs
        speeds = np.linalg.norm(np.diff(np.asarray(positions), axis=0), axis=1) / dt
        assert np.median(speeds) == pytest.approx(0.3, abs=1e-6)
    finally:
        env.close()


#: Effective v0 / cap of every scripted actor in the release scenarios under the
#: foundation model; scenarios without an entry use 1.3 / 1.69 m/s for every actor.
AUTHORED_SPEED_PINS = {
    "francis2023_pedestrian_obstruction": {"h1": 0.3},
    "francis2023_robot_overtaking": {"h1": 0.3},
    "francis2023_pedestrian_overtaking": {"h1": 0.8},
    "classic_realworld_double_bottleneck_high": dict.fromkeys(
        ("l1", "l2", "l3", "l4", "r1", "r2", "r3", "r4"), 0.7
    ),
}
#: Scenarios whose authored starts fail the load certificate at robot radius 0.45 m.
LOAD_FAILURES_AT_0_45 = {"francis2023_join_group": ("h3",)}


def test_effective_speed_of_every_scripted_actor_in_the_release_scenarios():
    seen_actor_rows = 0
    for name, scenario in _scenarios(FOUNDATION).items():
        scenario = _with_robot_radius(scenario, FOUNDATION_ROBOT_RADIUS_M)
        if name in LOAD_FAILURES_AT_0_45:
            continue
        config = build_env_config(
            _scenario_with_episode_seed_defaults(scenario, seed=1001), scenario_path=FOUNDATION
        )
        singles = next(iter(config.map_pool.map_defs.values())).single_pedestrians or []
        if not singles:
            continue
        env = make_robot_env(config=config, seed=1001, debug=False)
        try:
            env.reset(seed=1001)
            desired, caps, _record = _speeds(env)
        finally:
            env.close()
        offset = len(desired) - len(singles)
        for index, ped in enumerate(singles):
            expected = AUTHORED_SPEED_PINS.get(name, {}).get(ped.id, 1.3)
            assert desired[offset + index] == pytest.approx(expected), (name, ped.id)
            assert caps[offset + index] == pytest.approx(1.3 * expected), (name, ped.id)
            seen_actor_rows += 1
    assert seen_actor_rows == 37


def test_decision_16_targets_follow_from_authored_values():
    """Matrix values for decision 16 give 0.39 m/s slow actors and base-speed walkers."""
    scenarios = _scenarios(FOUNDATION)
    slow = scenarios["francis2023_pedestrian_obstruction"]
    slow["single_pedestrians"] = [{"id": "h1", "speed_m_s": 0.39}]
    env = _env(_with_robot_radius(slow, FOUNDATION_ROBOT_RADIUS_M), 1001)
    try:
        desired, caps, _ = _speeds(env)
        assert desired[-1] == pytest.approx(0.39)
        assert caps[-1] == pytest.approx(0.507)
    finally:
        env.close()
    bottleneck = scenarios["classic_realworld_double_bottleneck_high"]
    bottleneck["single_pedestrians"] = [
        {"id": actor, "speed_m_s": None}
        for actor in ("l1", "l2", "l3", "l4", "r1", "r2", "r3", "r4")
    ]
    env = _env(_with_robot_radius(bottleneck, FOUNDATION_ROBOT_RADIUS_M), 1001)
    try:
        desired, _caps, record = _speeds(env)
        assert desired[-8:] == pytest.approx(1.3)
        assert set(record["per_agent_speed_sources"][-8:]) == {"population_uniform"}
    finally:
        env.close()


# --- arms ---------------------------------------------------------------------------------

RANDOM_SPAWN_SCENARIOS = (
    "classic_cross_trap_high",
    "francis2023_circular_crossing",
    "classic_group_crossing_medium",
)


def test_uniform_arm_has_zero_spread():
    env = _env(_with_robot_radius(_scenarios(FOUNDATION)["classic_cross_trap_high"], 0.45), 1001)
    try:
        desired, caps, record = _speeds(env)
        assert len(desired) > 5
        assert np.ptp(desired) == 0.0
        assert desired[0] == 1.3
        assert np.ptp(caps) == 0.0
        assert record["arm"] == "uniform_v1"
        assert record["per_agent_spread_draws_m_s"] is None
        physics = capture_effective_physics(env)["pedestrian_speed_model"]
        assert physics["sd_m_s"] == 0.0
        assert physics["foundation_speed_record"] == record
    finally:
        env.close()


@pytest.mark.parametrize("name", RANDOM_SPAWN_SCENARIOS)
def test_spread_arm_keeps_starts_and_goals_paired(name):
    """The spread draws come from their own stream: starts and goals stay identical."""
    for seed in (1001, 1002, 1003):
        layouts = {}
        for arm in ("uniform_v1", SPREAD_SPEED_ARM):
            scenario = _with_robot_radius(_scenarios(FOUNDATION)[name], 0.45)
            scenario.setdefault("simulation_config", {})["pedestrian_speed_arm"] = arm
            env = _env(scenario, seed)
            try:
                states = env.simulator.pysf_state.pysf_states()
                layouts[arm] = (
                    states[:, 0:2].copy(),
                    states[:, 4:6].copy(),
                    np.asarray(env.simulator.robots[0].pose[0]),
                    _speeds(env),
                    capture_effective_physics(env)["pedestrian_speed_model"],
                )
            finally:
                env.close()
        uniform, spread = layouts["uniform_v1"], layouts[SPREAD_SPEED_ARM]
        np.testing.assert_array_equal(uniform[0], spread[0])
        np.testing.assert_array_equal(uniform[1], spread[1])
        np.testing.assert_array_equal(uniform[2], spread[2])
        desired, caps, record = spread[3]
        assert np.all((desired >= 0.8) & (desired <= 1.8))
        assert np.ptp(desired) > 0.0
        assert caps == pytest.approx(1.3 * desired)
        assert record["per_agent_spread_draws_m_s"] == pytest.approx(desired.tolist())
        assert spread[4]["foundation_speed_record"]["per_agent_speed_caps_m_s"] == pytest.approx(
            caps.tolist()
        )
        assert spread[4]["mean_m_s"] == 1.30
        assert spread[4]["sd_m_s"] == 0.20


def test_spread_draws_are_seeded_and_clipped():
    first = draw_spread_speeds(2000, 1001)
    np.testing.assert_array_equal(first, draw_spread_speeds(2000, 1001))
    assert not np.array_equal(first, draw_spread_speeds(2000, 1002))
    assert first.min() >= 0.8 and first.max() <= 1.8
    assert first.mean() == pytest.approx(1.30, abs=0.02)
    assert first.std() == pytest.approx(0.20, abs=0.02)


def test_truncated_spread_redraws_from_the_named_stream():
    """Use the in-range proposals of a deterministic stream in order."""

    def assign(seed):
        return speed_model.assign_foundation_speeds(
            num_peds=2000,
            single_offset=2000,
            single_pedestrians=(),
            population_desired_speed=1.30,
            population_desired_speeds=None,
            arm="spread_truncnormal_v1",
            desired_speed_seed=seed,
        ).desired_speeds

    proposals = speed_model.spread_stream(1001).normal(1.30, 0.26, size=4000)
    eligible = (0.65 <= proposals) & (proposals <= 1.95)
    assert not eligible[:2000].all()
    actual = assign(1001)
    np.testing.assert_array_equal(actual, proposals[eligible][:2000])
    assert np.all((0.65 <= actual) & (actual <= 1.95))
    np.testing.assert_array_equal(actual, assign(1001))
    assert not np.array_equal(actual, assign(1002))


# --- spawn guard fails closed (#10644) ---------------------------------------------------


def test_margin_matches_spawn_guard():
    assert speed_model.SPAWN_CLEARANCE_MARGIN_M == SPAWN_CLEARANCE_MARGIN_M


def test_fast_authored_actor_behind_robot_fails_at_load_instead_of_moving():
    """The #10644 case: a 2.78 m/s actor placed behind the robot is refused, not moved."""
    scenario = _scenarios(FOUNDATION)["francis2023_pedestrian_overtaking"]
    scenario["single_pedestrians"] = [{"id": "h1", "speed_m_s": 2.78}]
    scenario = _with_robot_radius(scenario, FOUNDATION_ROBOT_RADIUS_M)
    with pytest.raises(AuthoredSpawnClearanceError) as error:
        build_env_config(scenario, scenario_path=FOUNDATION)
    message = str(error.value)
    assert "francis2023_pedestrian_overtaking" in message
    assert "'h1'" in message
    assert "3.61 m/s" in message


def test_join_group_fails_at_load_and_legacy_still_moves_it():
    scenario = _with_robot_radius(_scenarios(FOUNDATION)["francis2023_join_group"], 0.45)
    with pytest.raises(AuthoredSpawnClearanceError, match=r"francis2023_join_group.*'h3'"):
        build_env_config(scenario, scenario_path=FOUNDATION)
    legacy = _scenarios(RELEASE)["francis2023_join_group"]
    build_env_config(legacy, scenario_path=RELEASE)


@pytest.mark.parametrize(
    ("radius", "failures"),
    [
        (
            1.0,
            {
                "francis2023_down_path",
                "francis2023_following_human",
                "francis2023_leading_human",
                "francis2023_accompanying_peer",
                "francis2023_join_group",
            },
        ),
        (0.45, set(LOAD_FAILURES_AT_0_45)),
    ],
)
def test_load_certificate_over_all_release_scenarios(radius, failures):
    failed = set()
    for name, scenario in _scenarios(FOUNDATION).items():
        try:
            build_env_config(_with_robot_radius(scenario, radius), scenario_path=FOUNDATION)
        except AuthoredSpawnClearanceError:
            failed.add(name)
    assert failed == failures


@pytest.mark.parametrize("seed", (1001, 1002, 1003, 1004, 1005))
def test_reset_never_moves_authored_starts(seed):
    for name in ("francis2023_pedestrian_overtaking", "francis2023_following_human"):
        scenario = _with_robot_radius(_scenarios(FOUNDATION)[name], FOUNDATION_ROBOT_RADIUS_M)
        env = _env(scenario, seed)
        try:
            singles = env.simulator.map_def.single_pedestrians
            positions = env.simulator.ped_pos[-len(singles) :]
            for ped, position in zip(singles, positions, strict=True):
                assert tuple(position) == pytest.approx(tuple(ped.start)), (name, seed, ped.id)
            relocation = env.simulator.last_spawn_relocation
            offset = len(env.simulator.ped_pos) - len(singles)
            if relocation is not None:
                assert all(row < offset for row in relocation.relocated)
        finally:
            env.close()


def test_reset_raises_when_robot_starts_next_to_an_authored_actor():
    """Defence behind the load certificate: a robot start outside the certified region."""
    scenario = _with_robot_radius(
        _scenarios(FOUNDATION)["francis2023_pedestrian_overtaking"], FOUNDATION_ROBOT_RADIUS_M
    )
    env = _env(scenario, 1001)
    try:
        simulator = env.simulator
        actor_start = simulator.map_def.single_pedestrians[0].start
        robot = simulator.robots[0]
        robot.reset_state(((actor_start[0] + 1.0, actor_start[1]), 0.0))
        with pytest.raises(AuthoredSpawnClearanceError, match="'h1'"):
            simulator._enforce_reset_spawn_clearance()
    finally:
        env.close()


@pytest.mark.parametrize(
    ("arm", "required_m"), [(SPREAD_SPEED_ARM, "3.45"), ("spread_truncnormal_v1", "3.65")]
)
def test_spread_spawn_clearance_uses_upper_bound_at_load(arm, required_m):
    scenario = _with_robot_radius(_scenarios(FOUNDATION)["francis2023_down_path"], 0.73)
    build_env_config(scenario, scenario_path=FOUNDATION)
    scenario.setdefault("simulation_config", {})["pedestrian_speed_arm"] = arm
    # The nearest robot start is 2.83 m away. The spread arm can require
    # 0.73 + 0.28 + 0.10 + 1.3 times the upper bound, without an episode seed.
    required_pattern = required_m.replace(".", r"\.")
    with pytest.raises(
        AuthoredSpawnClearanceError, match=rf"'h1'.*2\.83 m.*needs {required_pattern} m"
    ):
        build_env_config(scenario, scenario_path=FOUNDATION)


def test_spread_spawn_clearance_uses_upper_bound_at_reset():
    scenario = _with_robot_radius(_scenarios(FOUNDATION)["francis2023_down_path"], 0.10)
    scenario.setdefault("simulation_config", {})["pedestrian_speed_arm"] = SPREAD_SPEED_ARM
    env = _env(scenario, 1003)
    try:
        simulator = env.simulator
        x, y = simulator.map_def.single_pedestrians[0].start
        robot = simulator.robots[0]
        # The spread bound is 0.10 + 0.28 + 0.10 + 1.3 * 1.8 = 2.82 m.
        robot.reset_state(((x + 2.83, y), 0.0))
        simulator._enforce_reset_spawn_clearance()
        robot.reset_state(((x + 2.81, y), 0.0))
        with pytest.raises(AuthoredSpawnClearanceError, match=r"'h1'.*needs 2\.82 m"):
            simulator._enforce_reset_spawn_clearance()
    finally:
        env.close()


# --- review repairs ---------------------------------------------------------------------


def test_spread_arm_without_foundation_model_is_refused():
    scenario = _scenarios(RELEASE)["classic_cross_trap_high"]
    scenario.setdefault("simulation_config", {})["pedestrian_speed_arm"] = SPREAD_SPEED_ARM
    config = build_env_config(scenario, scenario_path=RELEASE)
    with pytest.raises(ValueError, match="pedestrian_speed_arm requires"):
        make_robot_env(config=config, seed=1001, debug=False)


def test_leaving_the_wall_profile_leaves_its_speed_model():
    settings = SimulationSettings(obstacle_force_law="moussaid_2009_nearest_v1")
    settings.obstacle_force_law = None
    assert settings.pedestrian_speed_model == LEGACY_SPEED_MODEL
    explicit = SimulationSettings(
        obstacle_force_law="moussaid_2009_nearest_v1",
        pedestrian_speed_model=FOUNDATION_SPEED_MODEL,
    )
    explicit.obstacle_force_law = None
    assert explicit.pedestrian_speed_model == FOUNDATION_SPEED_MODEL


@pytest.mark.parametrize("reconstruct", ("to_dict", "replace"))
@pytest.mark.parametrize("explicit", (False, True), ids=("implied", "explicit"))
def test_settings_round_trip_preserves_speed_model_origin(reconstruct, explicit):
    settings = SimulationSettings(
        obstacle_force_law="moussaid_2009_nearest_v1",
        pedestrian_speed_model=FOUNDATION_SPEED_MODEL if explicit else None,
    )
    restored = (
        SimulationSettings(**settings.to_dict()) if reconstruct == "to_dict" else replace(settings)
    )
    assert restored.pedestrian_speed_model == FOUNDATION_SPEED_MODEL
    restored.obstacle_force_law = None
    expected = FOUNDATION_SPEED_MODEL if explicit else LEGACY_SPEED_MODEL
    assert restored.pedestrian_speed_model == expected


def test_replace_recomputes_speed_model_when_wall_selector_changes():
    settings = replace(SimulationSettings(), obstacle_force_law="moussaid_2009_nearest_v1")
    assert settings.pedestrian_speed_model == FOUNDATION_SPEED_MODEL
    assert replace(settings, obstacle_force_law=None).pedestrian_speed_model == LEGACY_SPEED_MODEL
    explicit = replace(settings, pedestrian_speed_model=FOUNDATION_SPEED_MODEL)
    assert (
        replace(explicit, obstacle_force_law=None).pedestrian_speed_model == FOUNDATION_SPEED_MODEL
    )


@pytest.mark.parametrize("seed", (1001, 1002, 1003, 1004, 1005))
def test_reset_check_uses_the_load_certificate_cap_in_the_spread_arm(seed):
    """A certified actor without speed_m_s never fails at reset because of its draw."""
    scenario = _with_robot_radius(_scenarios(FOUNDATION)["francis2023_down_path"], 0.10)
    scenario.setdefault("simulation_config", {})["pedestrian_speed_arm"] = SPREAD_SPEED_ARM
    env = _env(scenario, seed)
    try:
        record = env.simulator.pysf_sim.peds.speed_model_record
        assert record["per_agent_speed_sources"][-1] == "spread_draw"
        env.simulator._enforce_reset_spawn_clearance()
    finally:
        env.close()
