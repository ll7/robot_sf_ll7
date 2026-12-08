"""Limited reverse regressions; see the PR's per-test test-value answers."""

from dataclasses import asdict
from types import SimpleNamespace

import numpy as np
import pytest

from robot_sf.planner.hybrid_rule_local_planner import (
    HYBRID_RULE_V4_CLEARANCE_BRAKING_VARIANT,
    HybridRuleCandidate,
    HybridRuleLocalPlannerAdapter,
    HybridRuleLocalPlannerConfig,
)
from robot_sf.planner.kinematics_model import resolve_benchmark_kinematics_model
from robot_sf.planner.socnav_orca import HRVOPlannerAdapter, ORCAPlannerAdapter, SocNavPlannerConfig
from robot_sf.robot.actuation_envelope import actuation_envelope_from_drive_config
from robot_sf.robot.bicycle_drive import BicycleDriveSettings, BicycleDriveState, BicycleMotion
from robot_sf.robot.differential_drive import (
    DifferentialDriveMotion,
    DifferentialDriveSettings,
    DifferentialDriveState,
)
from tests.planner.test_socnav_orca_module import _observation, _with_occupancy_grid


def _drive(cls=DifferentialDriveSettings, cap=0.5):
    # Set public attributes so the base run reaches the behavioral assertion,
    # rather than failing solely because its constructor lacks new keywords.
    drive = cls()
    if isinstance(drive, DifferentialDriveSettings):
        drive.max_linear_decel = 1.0
    drive.limited_reverse = True
    drive.max_reverse_speed = cap
    return drive


def _env(drive):
    return SimpleNamespace(
        env_config=SimpleNamespace(robot_config=drive),
        simulator=SimpleNamespace(robots=[SimpleNamespace(config=drive)]),
    )


@pytest.mark.parametrize("cap", [0.3, 0.5])
@pytest.mark.parametrize(
    "cls,motion_cls,state_cls",
    [
        (DifferentialDriveSettings, DifferentialDriveMotion, DifferentialDriveState),
        (BicycleDriveSettings, BicycleMotion, BicycleDriveState),
    ],
)
def test_drive_reverse_cap_and_acceleration(cls, motion_cls, state_cls, cap):
    drive = _drive(cls, cap)
    motion = motion_cls(drive)
    state = state_cls(pose=((0.0, 0.0), 0.0))
    speeds = []
    for _ in range(10):
        motion.move(state, (-100.0, 0.0), 0.1)
        speeds.append(state.velocity[0] if isinstance(state.velocity, tuple) else state.velocity)
    assert speeds[0] == pytest.approx(-0.1)
    assert speeds[-1] == pytest.approx(-cap)
    assert state.pose[0][0] < 0.0
    motion.move(state, (100.0, 0.0), 0.1)
    speed = state.velocity[0] if isinstance(state.velocity, tuple) else state.velocity
    assert speed == pytest.approx(-cap + 0.1)


@pytest.mark.parametrize("kinematics", ["differential_drive", "bicycle_drive"])
def test_unicycle_command_projection_accepts_and_caps_reverse(kinematics):
    model = resolve_benchmark_kinematics_model(
        robot_kinematics=kinematics,
        command_limits={
            "limited_reverse": True,
            "max_reverse_speed": 0.3,
            "bicycle_max_curvature": 0.2,
        },
    )
    assert model.project((-2.0, 0.0)) == (-0.3, 0.0)
    assert model.is_feasible((-0.3, 0.0))
    assert not model.is_feasible((-0.31, 0.0))


def _reverse_adapter(adapter_cls=ORCAPlannerAdapter):
    adapter = adapter_cls(SocNavPlannerConfig(occupancy_heading_sweep=0.0, occupancy_lookahead=1.0))
    adapter.bind_env(_env(_drive()))
    return adapter


def _escape_observation(*, front_blocked=True, pedestrians=None):
    obs = _with_occupancy_grid(_observation(goal=(-5.0, 0.0), pedestrians=pedestrians))
    obs["occupancy_grid"] = np.zeros((4, 80, 80), dtype=np.float32)
    obs["occupancy_grid_meta_origin"] = np.array([-4.0, -4.0], dtype=np.float32)
    obs["occupancy_grid_meta_resolution"] = np.array([0.1], dtype=np.float32)
    obs["occupancy_grid_meta_size"] = np.array([80.0, 80.0], dtype=np.float32)
    if front_blocked:
        # A wall 0.6 m ahead: outside the 0.5 m robot footprint, inside both
        # forward occupancy probes. Rear swept geometry remains clear.
        obs["occupancy_grid"][[0, 3], 30:50, 46:53] = 1.0
    return obs


def _project_heading(adapter, obs, degrees=180.0):
    radians = np.deg2rad(degrees)
    return adapter._velocity_world_to_command(
        velocity_world=2.0 * np.array([np.cos(radians), np.sin(radians)]),
        robot_pos=np.zeros(2),
        robot_heading=0.0,
        observation=obs,
    )


@pytest.mark.parametrize("adapter_cls", [ORCAPlannerAdapter, HRVOPlannerAdapter])
@pytest.mark.parametrize("degrees", [100.0, 180.0])
def test_orca_free_forward_turns_toward_goal_without_reverse(adapter_cls, degrees):
    adapter = _reverse_adapter(adapter_cls)
    obs = _escape_observation(front_blocked=False)
    for _ in range(6):
        assert _project_heading(adapter, obs, degrees) == pytest.approx((0.0, 1.0))


@pytest.mark.parametrize("source", ["grid", "static_geometry", "pedestrian"])
def test_orca_blocked_forward_requires_three_steps_then_reverses(source):
    adapter = _reverse_adapter()
    obs = _escape_observation()
    if source == "static_geometry":
        env = _env(_drive())
        env._get_static_grid_obstacles = lambda: (np.array([[[0.6, -1.0], [0.6, 1.0]]]), [])
        adapter.bind_env(env)
        obs = _observation(goal=(-5.0, 0.0))
    elif source == "pedestrian":
        # No grid-based forward obstruction: canonical tracked agents provide
        # a person just beyond the nose. The empty grid supplies rear coverage.
        obs = _escape_observation(front_blocked=False, pedestrians=[[1.0, 0.0]])
    assert _project_heading(adapter, obs) == pytest.approx((0.0, 1.0))
    assert _project_heading(adapter, obs) == pytest.approx((0.0, 1.0))
    assert _project_heading(adapter, obs) == pytest.approx((-0.5, 0.0))
    adapter.reset(seed=1001)
    assert _project_heading(adapter, obs) == pytest.approx((0.0, 1.0))


@pytest.mark.parametrize("refusal", ["pedestrian", "missing_geometry"])
def test_orca_reverse_projection_and_rear_pedestrian_clearance(refusal):
    adapter = _reverse_adapter()
    obs = _escape_observation()
    for _ in range(3):
        _project_heading(adapter, obs)
    assert _project_heading(adapter, obs) == pytest.approx((-0.5, 0.0))
    blocked = (
        _escape_observation(pedestrians=[[-0.95, 0.0]])
        if refusal == "pedestrian"
        else _observation(goal=(-5.0, 0.0))
    )
    assert _project_heading(adapter, blocked) == pytest.approx((0.0, 1.0))


def test_orca_reverse_hysteresis_does_not_chatter_at_ninety_degrees():
    adapter = _reverse_adapter()
    obs = _escape_observation()
    for _ in range(3):
        _project_heading(adapter, obs)
    commands = [_project_heading(adapter, obs, angle) for angle in [89.0, 91.0] * 3]
    assert [command[1] for command in commands] == [1.0] * 6
    assert all(command[0] >= 0.0 for command in commands)
    assert _project_heading(adapter, obs, 70.0)[1] == 1.0
    assert _project_heading(adapter, obs, 100.0) == pytest.approx((0.0, 1.0))
    for _ in range(3):
        _project_heading(adapter, obs)
    clear = _escape_observation(front_blocked=False)
    assert _project_heading(adapter, clear) == pytest.approx((-0.5, 0.0))
    assert _project_heading(adapter, clear) == pytest.approx((-0.5, 0.0))
    assert _project_heading(adapter, clear) == pytest.approx((0.0, 1.0))


@pytest.mark.parametrize(
    ("kind", "aware"),
    [("risk_dwa", True), ("predictive_mppi", True), ("hybrid_v3", False), ("sampling", False)],
)
def test_non_reverse_aware_adapter_warns_once_with_its_name(kind, aware):
    from loguru import logger

    from robot_sf.benchmark.map_runner_policies.map_runner_policy_common import build_adapter_policy
    from robot_sf.planner.predictive_mppi import PredictiveMPPIAdapter, PredictiveMPPIConfig
    from robot_sf.planner.risk_dwa import RiskDWAPlannerAdapter
    from robot_sf.planner.socnav import SamplingPlannerAdapter

    adapter = {
        "risk_dwa": RiskDWAPlannerAdapter,
        "predictive_mppi": lambda: PredictiveMPPIAdapter(
            PredictiveMPPIConfig(socnav=SocNavPlannerConfig(), random_seed=1001),
            allow_fallback=True,
        ),
        "hybrid_v3": lambda: HybridRuleLocalPlannerAdapter(
            HybridRuleLocalPlannerConfig(planner_variant="hybrid_rule_v3_teb_like_rollout")
        ),
        "sampling": SamplingPlannerAdapter,
    }[kind]()
    policy, _ = build_adapter_policy(
        algo_key="hybrid_rule_local_planner" if kind == "hybrid_v3" else kind,
        algo_config={},
        meta={},
        adapter=adapter,
        adapter_name=type(adapter).__name__,
        robot_kinematics="differential_drive",
        normalized_robot_command_mode=None,
    )
    messages = []
    sink = logger.add(lambda message: messages.append(str(message)), level="WARNING")
    try:
        policy._planner_bind_env(_env(DifferentialDriveSettings()))
        assert not messages
        policy._planner_bind_env(_env(_drive()))
        policy._planner_bind_env(_env(_drive()))
    finally:
        logger.remove(sink)
    warnings = [message for message in messages if "not reverse-aware" in message]
    if aware:
        # RiskDWA and predictive MPPI sample the plant's reverse range (#10675).
        assert not warnings
        return
    assert len(warnings) == 1
    assert type(adapter).__name__ in warnings[0]


def test_hybrid_reverse_rollout_and_rear_braking_contact():
    planner = HybridRuleLocalPlannerAdapter(
        HybridRuleLocalPlannerConfig(
            planner_variant=HYBRID_RULE_V4_CLEARANCE_BRAKING_VARIANT,
            static_clearance_escape_enabled=True,
            v4_reverse_candidates_enabled=True,
        )
    )
    planner.bind_env(_env(_drive(cap=0.3)))
    candidate = HybridRuleCandidate(-0.5, 0.0, "reverse_escape", ((0.4, -0.5, 0.0),))
    clipped = planner._clip_candidate(candidate, speed_cap=2.0)
    assert clipped.linear == -0.3
    assert clipped.rollout_sequence[0][1] == -0.3
    realized = planner._v4_realized_rollout_commands([(-0.3, 0.0)] * 4, current_speed=0.0, dt=0.1)
    assert np.array(realized)[:, 0] == pytest.approx([-0.1, -0.2, -0.3, -0.3])
    state = {
        "robot_pos": np.zeros(2),
        "heading": 0.0,
        "current_speed": -0.3,
        "ped_pos": np.array([[-1.43, 0.0]]),
        "ped_vel": np.zeros((1, 2)),
        "dt": 0.1,
    }
    assert planner._v4_braking_rejection(candidate=clipped, state=state, collision_radius=1.4)


@pytest.mark.parametrize("cls", [DifferentialDriveSettings, BicycleDriveSettings])
def test_reverse_plant_provenance_is_opt_in(cls):
    legacy = _drive(cls)
    legacy.limited_reverse = False
    drive = _drive(cls)
    assert asdict(drive) == asdict(legacy)
    old = actuation_envelope_from_drive_config(legacy)
    assert "reverse_drive" not in old
    new = actuation_envelope_from_drive_config(drive)
    assert new["reverse_drive"] == {
        "schema_version": "limited_reverse.v1",
        "max_reverse_speed_m_s": 0.5,
    }


def test_unified_scenario_config_and_environment_identity():
    from robot_sf.gym_env.robot_env import _stable_config_hash
    from robot_sf.gym_env.unified_config import RobotSimulationConfig
    from robot_sf.training.scenario_loader import _apply_robot_overrides

    legacy = RobotSimulationConfig()
    enabled = RobotSimulationConfig()
    _apply_robot_overrides(enabled, {"limited_reverse": True})
    assert enabled.robot_config.min_linear_speed == -0.5
    assert _stable_config_hash(enabled) != _stable_config_hash(legacy)
    capped = RobotSimulationConfig()
    _apply_robot_overrides(
        capped, {"type": "bicycle_drive", "limited_reverse": True, "max_reverse_speed": 0.3}
    )
    assert capped.robot_config.min_velocity == -0.3
    assert asdict(enabled.robot_config) == asdict(legacy.robot_config)


@pytest.mark.parametrize("kind", ["differential", "bicycle"])
def test_velocity_action_adapter_keeps_reverse_through_acceleration(kind):
    from robot_sf.planner.classic_planner_adapter import PlannerActionAdapter
    from robot_sf.robot.bicycle_drive import BicycleDriveRobot
    from robot_sf.robot.differential_drive import DifferentialDriveRobot

    robot = (
        DifferentialDriveRobot(_drive(cap=0.3))
        if kind == "differential"
        else BicycleDriveRobot(_drive(BicycleDriveSettings, cap=0.3))
    )
    adapter = PlannerActionAdapter(robot, robot.action_space, 0.1)
    assert robot.observation_space.low[0] == pytest.approx(-0.3)
    for expected in [-0.1, -0.2, -0.3, -0.3]:
        action = adapter.from_velocity_command((-2.0, 0.0))
        robot.apply_action(action, 0.1)
        assert robot.current_speed[0] == pytest.approx(expected)


def test_policy_binding_preserves_live_reverse_commands():
    from robot_sf.benchmark.map_runner_policies.map_runner_policy_common import build_adapter_policy

    adapter = ORCAPlannerAdapter(
        SocNavPlannerConfig(occupancy_heading_sweep=0.0, occupancy_lookahead=1.0)
    )
    policy, _ = build_adapter_policy(
        algo_key="orca",
        algo_config={},
        meta={},
        adapter=adapter,
        adapter_name="ORCAPlannerAdapter",
        robot_kinematics="differential_drive",
        normalized_robot_command_mode=None,
    )
    policy._planner_bind_env(_env(_drive(cap=0.3)))
    assert policy._kinematics_model.project((-1.0, 0.0)) == (-0.3, 0.0)
    policy._planner_bind_env(_env(DifferentialDriveSettings()))
    assert policy._kinematics_model.project((-1.0, 0.0)) == (0.0, 0.0)


@pytest.mark.parametrize("value", [0.0, -0.5, float("nan"), float("inf"), True])
def test_scenario_rejects_invalid_reverse_cap(value):
    from robot_sf.training.scenario_loader import _differential_robot_settings

    with pytest.raises(ValueError, match="max_reverse_speed"):
        _differential_robot_settings({"limited_reverse": True, "max_reverse_speed": value})


def test_socnav_runner_binding_keeps_reverse_in_the_executed_policy():
    from robot_sf.benchmark.map_runner.map_runner import _build_policy

    policy, _ = _build_policy("orca", {"occupancy_heading_sweep": 0.0, "occupancy_lookahead": 1.0})
    policy._planner_bind_env(_env(_drive(cap=0.3)))
    obs = _escape_observation()
    assert policy(obs) == pytest.approx((0.0, 1.0))
    assert policy(obs) == pytest.approx((0.0, 1.0))
    linear, angular = policy(obs)
    assert linear == pytest.approx(-0.3)
    assert abs(angular) <= 1.0
    policy._planner_bind_env(_env(DifferentialDriveSettings()))
    assert policy(obs)[0] == 0.0


def test_hybrid_static_escape_reverses_but_rejects_a_rear_wall():
    planner = HybridRuleLocalPlannerAdapter(
        HybridRuleLocalPlannerConfig(
            planner_variant=HYBRID_RULE_V4_CLEARANCE_BRAKING_VARIANT,
            static_clearance_escape_enabled=True,
            continuous_static_clearance_enabled=True,
        )
    )
    env = _env(_drive(cap=0.3))
    env.simulator.map_def = SimpleNamespace(width=20.0, height=20.0)
    env.simulator.get_obstacle_lines = lambda: np.array([[8.65, 0.0, 8.65, 20.0]])
    planner.bind_env(env)
    candidate = HybridRuleCandidate(-0.3, 0.0, "reverse_escape")
    assert planner._static_clearance_escape_allowed(
        candidate=candidate,
        initial_clearance=1.0,
        current_min_clearance=1.0,
        hard_static_clearance=1.2,
    )
    obs = _with_occupancy_grid(_observation())
    state = planner._extract_state(obs)
    state.update(
        robot_pos=np.array([10.0, 10.0]),
        current_speed=-0.3,
        goal=np.array([15.0, 10.0]),
        robot_radius=1.0,
    )
    evaluation = planner._evaluate_candidate(
        candidate=candidate, observation=obs, state=state, speed_cap=2.0, nearest_ped=float("inf")
    )
    assert not evaluation["accepted"]
    assert evaluation["reason"] == "static_collision"


def test_orca_front_pedestrian_does_not_refuse_rear_escape():
    """A nose-to-nose pedestrian must block entry without blocking clear rear travel."""
    adapter = _reverse_adapter()
    adapter.reset(seed=1001)
    obs = _escape_observation(front_blocked=False, pedestrians=[[0.85, 0.0]])
    assert _project_heading(adapter, obs) == pytest.approx((0.0, 1.0))
    assert _project_heading(adapter, obs) == pytest.approx((0.0, 1.0))
    assert _project_heading(adapter, obs) == pytest.approx((-0.5, 0.0))


@pytest.mark.parametrize("position", [(0.0, 0.8), (-0.05, 0.1)])
def test_orca_side_or_rear_pedestrian_does_not_count_as_forward_blockage(position):
    """Nearby lateral/rear discs are not evidence of obstruction ahead of the nose."""
    adapter = _reverse_adapter()
    adapter.reset(seed=1001)
    obs = _escape_observation(front_blocked=False, pedestrians=[position])
    for _ in range(3):
        assert not adapter._use_reverse_escape(np.pi, np.zeros(2), 0.0, obs)
        assert adapter._reverse_blocked_steps == 0


def test_orca_exact_110_degree_reverse_entry_includes_roundoff():
    """The documented inclusive entry boundary survives wrapped-angle roundoff."""
    adapter = _reverse_adapter()
    adapter.reset(seed=1001)
    obs = _escape_observation()
    for _ in range(2):
        assert _project_heading(adapter, obs, 110.0) == pytest.approx((0.0, 1.0))
    assert _project_heading(adapter, obs, 110.0) == pytest.approx((-0.5, -1.0))


def test_orca_reverse_exit_uses_shorter_alignment_after_goal_swing():
    """Rear alignment increases forward error; a changed target can favor forward again."""
    adapter = _reverse_adapter()
    adapter.reset(seed=1001)
    obs = _escape_observation()
    for _ in range(3):
        _project_heading(adapter, obs)
    # The robot's own reverse-aligned rotation heads toward 180 degrees of
    # forward error, not the old 70-degree exit. Retain a stable escape here.
    heading = 0.0
    direction = 2.0 * np.array([np.cos(np.deg2rad(110)), np.sin(np.deg2rad(110))])
    for _ in range(3):
        command = adapter._velocity_world_to_command(
            velocity_world=direction, robot_pos=np.zeros(2), robot_heading=heading, observation=obs
        )
        assert command[0] < 0.0
        heading += command[1] * 0.1
    # Swing the world target so forward alignment is strictly shorter than
    # reverse alignment: 85 vs 95 degrees. Forward translation/turn must resume.
    target_heading = heading + np.deg2rad(85.0)
    command = adapter._velocity_world_to_command(
        velocity_world=2.0 * np.array([np.cos(target_heading), np.sin(target_heading)]),
        robot_pos=np.zeros(2),
        robot_heading=heading,
        observation=obs,
    )
    assert command == pytest.approx((2.0 * np.cos(np.deg2rad(85.0)), 1.0))
    assert not adapter._reverse_mode


@pytest.mark.parametrize("kind", ["function", "partial"])
def test_non_adapter_policy_has_no_misnamed_reverse_warning(monkeypatch, kind):
    """The real runner must not describe plain policies as unsupported 'function' adapters."""
    from functools import partial

    from loguru import logger

    from robot_sf.benchmark.map_runner import map_runner_episode as episode

    def policy(obs):
        return (0.0, 0.0)

    if kind == "partial":
        policy = partial(policy)
    env = _env(_drive())
    env.close = lambda: None
    monkeypatch.setattr(episode, "make_robot_env", lambda **kwargs: env)

    # Stop at the existing setup boundary, after its real warning call and
    # before reset/step. No test seam is added to production.
    def stop_before_reset(*args, **kwargs):
        raise RuntimeError("witness stops before reset")

    monkeypatch.setattr(episode, "_prepare_episode_env", stop_before_reset)
    runtime = SimpleNamespace(
        policy_fn=policy,
        planner_bind_env=None,
        planner_reset=None,
        planner_stats=None,
        planner_close=None,
    )
    args = SimpleNamespace(
        planner_runtime=runtime,
        config=env.env_config,
        seed=1001,
        scenario={},
        expected_population_size=None,
        pedestrian_control_trace_label_builder=None,
    )
    messages = []
    sink = logger.add(lambda message: messages.append(str(message)), level="WARNING")
    try:
        with pytest.raises(RuntimeError, match="witness stops before reset"):
            episode._setup_and_run_step_loop(args)
    finally:
        logger.remove(sink)
    assert not [message for message in messages if "not reverse-aware" in message], messages


@pytest.mark.parametrize(
    ("conversion", "target", "rear_blocked", "expected_speed"),
    [
        ("reverse_capable", (-5.0, 0.0), False, -1.67),
        ("reverse_capable", (-0.5, 0.0), True, 0.0),
        ("reverse_capable", (5.0, 0.0), False, 1.67),
        ("forward_only", (-5.0, 0.0), False, 0.0),
    ],
)
def test_orca_selectable_conversion_with_symmetric_drive(
    conversion, target, rear_blocked, expected_speed, monkeypatch
):
    """Check the first command and the guard with a drive that can reverse."""
    config = SocNavPlannerConfig(occupancy_heading_sweep=0.0, occupancy_lookahead=0.0)
    # Set the selector directly so the test reaches the command on pre-change code.
    config.orca_velocity_conversion = conversion
    adapter = ORCAPlannerAdapter(config)
    drive = _drive(cap=1.67)
    drive.max_linear_speed = 1.67
    drive.max_linear_decel = 2.5
    adapter.bind_env(_env(drive))
    obs = _escape_observation(pedestrians=[[-0.95, 0.0]] if rear_blocked else None)
    if target[0] > 0.0:
        obs = _escape_observation(front_blocked=False)
    monkeypatch.setattr(adapter, "plan_velocity_world", lambda _obs: np.asarray(target))

    linear, angular = adapter.plan(obs)
    assert linear == pytest.approx(expected_speed)
    assert abs(angular) <= 1.0
