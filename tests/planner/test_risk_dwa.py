"""Contract and numeric-parity tests for the RiskDWA rollout vectorization.

These tests gate the behavior-changing vectorization required by issue #5412:
the vectorized rollout must reproduce the legacy step-by-step scalar loop
within an explicitly documented tolerance on a fixed seed/observation set.
"""

from __future__ import annotations

from dataclasses import replace
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from robot_sf.benchmark.map_runner_policies.map_runner_policy_resolution import (
    resolve_episode_policy_runtime,
)
from robot_sf.common.math_utils import wrap_angle_pi
from robot_sf.gym_env.environment_factory import make_robot_env
from robot_sf.planner.guarded_ppo import (
    GuardedPPOAdapter,
    build_guarded_ppo_config,
    build_guarded_ppo_fallback,
)
from robot_sf.planner.risk_dwa import (
    RiskDWAPlannerAdapter,
    RiskDWAPlannerConfig,
    build_risk_dwa_config,
)
from robot_sf.robot.differential_drive import DifferentialDriveRobot, DifferentialDriveSettings
from robot_sf.training.scenario_loader import build_robot_config_from_scenario


def _observation(
    *,
    robot: tuple[float, float] = (0.0, 0.0),
    heading: float = 0.0,
    speed: float = 0.0,
    goal: tuple[float, float] = (3.0, 0.0),
    pedestrians: list[tuple[float, float]] | None = None,
    pedestrian_velocities: list[tuple[float, float]] | None = None,
) -> dict[str, object]:
    """Build a minimal structured observation accepted by RiskDWA."""
    positions = [] if pedestrians is None else pedestrians
    return {
        "robot": {
            "position": np.asarray(robot, dtype=float),
            "heading": np.asarray([heading], dtype=float),
            "speed": np.asarray([speed], dtype=float),
            "angular_velocity": np.asarray([0.0], dtype=float),
        },
        "goal": {
            "current": np.asarray(goal, dtype=float),
            "next": np.asarray(goal, dtype=float),
        },
        "pedestrians": {
            "positions": np.asarray(positions, dtype=float),
            "velocities": np.asarray(
                [] if pedestrian_velocities is None else pedestrian_velocities, dtype=float
            ),
            "count": np.asarray([len(positions)], dtype=float),
        },
    }


def _flat_observation(
    *,
    heading: float,
    pedestrian_velocities: list[tuple[float, float]],
) -> dict[str, object]:
    """Build a flat map-runner observation using the producer frame contract."""
    count = len(pedestrian_velocities)
    return {
        "robot_position": np.asarray([0.0, 0.0], dtype=float),
        "robot_heading": np.asarray([heading], dtype=float),
        "robot_speed": np.asarray([0.0], dtype=float),
        "goal_current": np.asarray([4.0, 0.0], dtype=float),
        "goal_next": np.asarray([4.0, 0.0], dtype=float),
        "pedestrians_positions": np.asarray([[1.0, 0.5]] * count, dtype=float),
        "pedestrians_velocities": np.asarray(pedestrian_velocities, dtype=float),
        "pedestrians_count": np.asarray([count], dtype=float),
    }


def test_release_dynamic_window_scores_only_next_step_reachable_commands() -> None:
    """At rest the 1 m/s² drive can change either velocity by 0.1 in 0.1 s."""
    release_path = Path(__file__).parents[2] / "configs/algos/risk_dwa_release_v0_0_8.yaml"
    release = build_risk_dwa_config(yaml.safe_load(release_path.read_text(encoding="utf-8")))
    observation = _observation(goal=(5.0, 0.0))
    command = RiskDWAPlannerAdapter(release).plan(observation)
    assert 0.0 <= command[0] <= 0.1 + 1e-12
    assert abs(command[1]) <= 0.1 + 1e-12
    assert command[0] == pytest.approx(0.1)
    assert release.dynamic_window_version == "drive_limited_v2"

    historical_path = Path(__file__).parents[2] / "configs/algos/risk_dwa_camera_ready.yaml"
    historical = build_risk_dwa_config(yaml.safe_load(historical_path.read_text(encoding="utf-8")))
    assert historical.dynamic_window_version == "fixed_v1"
    legacy = RiskDWAPlannerAdapter(replace(release, dynamic_window_version="fixed_v1"))
    assert legacy.plan(observation)[0] > 0.1

    moving = _observation(speed=0.7, goal=(0.0, 0.0))
    moving["robot"]["angular_velocity"] = np.asarray([0.4])
    braking = RiskDWAPlannerAdapter(release).plan(moving)
    assert braking == pytest.approx((0.6, 0.3))


@pytest.mark.parametrize("limited_reverse", [True, False], ids=["main", "legacy_plant"])
def test_dynamic_window_matches_one_step_drive(limited_reverse: bool) -> None:
    """Saturated drive commands attain the window edges and all sampled commands fit."""
    dt = 0.1
    settings = DifferentialDriveSettings(
        max_linear_speed=1.67,
        max_angular_speed=1.0,
        max_linear_accel=1.0,
        max_linear_decel=2.5 if limited_reverse else 1.0,
        max_angular_accel=3.2 if limited_reverse else 1.0,
        limited_reverse=limited_reverse,
        max_reverse_speed=0.5,
    )
    plant = DifferentialDriveRobot(settings)
    planner = RiskDWAPlannerAdapter(
        RiskDWAPlannerConfig(
            max_linear_speed=settings.max_linear_speed,
            max_angular_speed=settings.max_angular_speed,
            dynamic_window_version="drive_limited_v2",
            dynamic_window_dt=dt,
        )
    )
    planner.bind_env(SimpleNamespace(simulator=SimpleNamespace(robots=[plant])))

    if limited_reverse:
        # A step beginning at rest has the full 0.1 s to accelerate in reverse.
        assert planner._dynamic_window(_observation(), 0.0, 1.67)[:2] == (-0.1, 0.1)
        # Braking from 0.15 m/s takes 0.06 s, leaving 0.04 s to reverse.
        window = planner._dynamic_window(_observation(speed=0.15), 0.15, 1.67)
        assert window[:2] == pytest.approx((-0.04, 0.25), abs=1e-12)
        # If a reduced speed cap cannot be reached, offer the closest reachable speed.
        window = planner._dynamic_window(_observation(speed=-0.5), -0.5, 0.15)
        assert window[:2] == (-0.25, -0.25)

    speeds = {*np.linspace(settings.min_linear_speed, 1.67, 45), 0.0, 0.15, 0.25}
    if limited_reverse:
        speeds.update((-0.25, -0.15))
    rates = (-1.0, -0.9, -0.15, 0.0, 0.15, 0.9, 1.0)
    linear_commands = (-4.0, -2.0, -1.0, -0.3, 0.0, 0.3, 1.0, 2.0, 4.0)
    angular_commands = (-4.0, -1.0, 0.0, 1.0, 4.0)

    for speed, rate in product(sorted(speeds), rates):
        observation = _observation(speed=speed)
        observation["robot"]["angular_velocity"] = np.asarray([rate])
        window = planner._dynamic_window(observation, speed, settings.max_linear_speed)
        reached = []
        for action in product(linear_commands, angular_commands):
            plant.state.velocity = (speed, rate)
            plant.apply_action(action, dt)
            reached.append(plant.current_speed)
        linear, angular = zip(*reached, strict=True)
        assert window == (min(linear), max(linear), min(angular), max(angular)), (speed, rate)


@pytest.mark.parametrize("algo", ["risk_dwa", "guarded_ppo"])
@pytest.mark.parametrize(
    ("campaign", "limits"),
    [("main", (2.5, 3.2)), ("legacy_plant", (1.0, 1.0))],
)
def test_release_dynamic_window_binds_plant_limits_after_reset(algo, campaign, limits):
    """Both release DWA entry points use the braking and turn limits of the reset robot."""
    root = Path(__file__).parents[2]
    campaign_path = root / (
        "configs/benchmarks/paper_experiment_matrix_v2_h600_s30_benchmark_data_v0_2_0_"
        f"{campaign}.yaml"
    )
    campaign_config = yaml.safe_load(campaign_path.read_text(encoding="utf-8"))
    overrides = campaign_config["scenario_overrides"]
    scenario = {key: overrides[key] for key in ("robot_config", "simulation_config")}
    env_config = build_robot_config_from_scenario(scenario, scenario_path=campaign_path)
    # The waves left guarded PPO out on 2026-12-14; its release presets stay for the PPO path.
    guarded_presets = {
        "main": "configs/algos/guarded_ppo_release_v0_2_0.yaml",
        "legacy_plant": "configs/algos/guarded_ppo_release_v0_2_0_legacy_plant.yaml",
    }
    spec = next(
        (row for row in campaign_config["planners"] if row["key"] == algo),
        {"algo_config": guarded_presets[campaign]} if algo == "guarded_ppo" else None,
    )
    _, algo_config = resolve_episode_policy_runtime(
        default_algo=algo,
        algo_config_path=str(root / spec["algo_config"]),
        scenario=scenario,
        seed=1001,
        config_root=root,
    )
    if algo == "guarded_ppo":
        dwa = build_guarded_ppo_fallback(algo_config)
        planner = GuardedPPOAdapter(build_guarded_ppo_config(algo_config), fallback_adapter=dwa)
    else:
        planner = dwa = RiskDWAPlannerAdapter(build_risk_dwa_config(algo_config))
    assert isinstance(dwa, RiskDWAPlannerAdapter)

    env = make_robot_env(config=env_config, seed=1001)
    try:
        env.reset(seed=1001)
        planner.bind_env(env)
        if algo == "guarded_ppo" and campaign == "main":
            world_radius = env.simulator.config.ped_radius
            assert planner.config.pedestrian_radius_m == pytest.approx(world_radius)
            assert dwa.config.pedestrian_radius_m == pytest.approx(world_radius)
        drive = env.simulator.robots[0].config
        assert (drive.max_linear_decel, drive.max_angular_accel) == limits
        assert (dwa.config.max_linear_decel, dwa.config.max_angular_accel) == limits
        assert dwa.diagnostics()["dynamic_window_limits"] == dict(
            zip(("max_linear_decel", "max_angular_accel"), limits, strict=True)
        )
    finally:
        env.close()


def test_release_risk_dwa_horizon_scoring_sees_pedestrian_crossing_at_one_second() -> None:
    """Horizon scoring only: a prescribed 0.5 m/s command bypasses the rest window."""
    release_path = Path(__file__).parents[2] / "configs/algos/risk_dwa_release_v0_0_8.yaml"
    release = build_risk_dwa_config(yaml.safe_load(release_path.read_text(encoding="utf-8")))
    assert release.rollout_dt * release.rollout_steps == pytest.approx(1.6)
    observation = _observation(
        goal=(5.0, 0.0),
        pedestrians=[(0.5, 2.7)],
        pedestrian_velocities=[(0.0, -1.0)],
    )
    robot_pos, heading, goal, ped_pos, ped_vel = RiskDWAPlannerAdapter(
        release
    )._extract_robot_goal_ped(observation)
    assert np.hypot(0.1, 1.9) - 1.4 > release.safe_distance  # t=0.8 s
    assert 1.7 - 1.4 < release.safe_distance  # t=1.0 s

    def score(config: RiskDWAPlannerConfig) -> float:
        planner = RiskDWAPlannerAdapter(config)
        plant = DifferentialDriveSettings(radius=1.0)
        planner.bind_env(SimpleNamespace(config=SimpleNamespace(robot_config=plant)))
        return planner._rollout_score(
            robot_pos=robot_pos,
            heading=heading,
            goal=goal,
            command=(0.5, 0.0),
            ped_pos=ped_pos,
            ped_vel=ped_vel,
            observation=observation,
            current_speed=0.0,
        )

    assert np.isfinite(score(replace(release, rollout_steps=8)))
    assert score(release) == float("-inf")


def test_risk_dwa_goal_target_versions_follow_route_contract() -> None:
    """V2 tracks the active stage and ignores the absent-next zero sentinel."""
    legacy = RiskDWAPlannerAdapter(build_risk_dwa_config({}))
    corrected = RiskDWAPlannerAdapter(
        build_risk_dwa_config({"goal_target_version": "active_waypoint_v2"})
    )
    first_stage = _observation(robot=(5.0, 5.0), goal=(8.0, 5.0))
    first_stage["goal"]["next"] = np.asarray([8.0, 8.0])
    final_stage = _observation(robot=(5.0, 5.0), goal=(8.0, 5.0))
    final_stage["goal"]["next"] = np.zeros(2)

    np.testing.assert_array_equal(legacy._extract_robot_goal_ped(first_stage)[2], [8.0, 8.0])
    np.testing.assert_array_equal(corrected._extract_robot_goal_ped(first_stage)[2], [8.0, 5.0])
    np.testing.assert_array_equal(legacy._extract_robot_goal_ped(final_stage)[2], [0.0, 0.0])
    np.testing.assert_array_equal(corrected._extract_robot_goal_ped(final_stage)[2], [8.0, 5.0])

    first_stage["goal"]["current"] = np.asarray([8.0, 8.0])
    first_stage["goal"]["next"] = np.zeros(2)
    np.testing.assert_array_equal(corrected._extract_robot_goal_ped(first_stage)[2], [8.0, 8.0])

    flat_final = {
        "robot_position": np.asarray([5.0, 5.0]),
        "robot_heading": np.asarray([0.0]),
        "robot_speed": np.asarray([0.0]),
        "goal_current": np.asarray([8.0, 5.0]),
        "goal_next": np.zeros(2),
        "pedestrians_positions": np.zeros((0, 2)),
        "pedestrians_velocities": np.zeros((0, 2)),
        "pedestrians_count": np.asarray([0]),
    }
    np.testing.assert_array_equal(legacy._extract_robot_goal_ped(flat_final)[2], [0.0, 0.0])
    np.testing.assert_array_equal(corrected._extract_robot_goal_ped(flat_final)[2], [8.0, 5.0])

    # At the active stage, only v2 stops; v1 still drives toward the later waypoint.
    at_stage = _observation(robot=(8.0, 5.0), goal=(8.0, 5.0))
    at_stage["goal"]["next"] = np.asarray([8.0, 8.0])
    assert corrected.plan(at_stage) == (0.0, 0.0)
    assert legacy.plan(at_stage)[0] > 0.0


def test_risk_dwa_v2_config_changes_only_route_selector() -> None:
    """The new YAML binds the correction without mutating historical settings."""
    legacy_path = Path("configs/algos/risk_dwa_camera_ready.yaml")
    corrected_path = Path("configs/algos/risk_dwa_camera_ready_goal_v2.yaml")
    legacy = yaml.safe_load(legacy_path.read_text())
    corrected = yaml.safe_load(corrected_path.read_text())
    assert corrected.pop("goal_target_version") == "active_waypoint_v2"
    assert corrected == legacy
    assert build_risk_dwa_config(legacy).goal_target_version == "legacy_next_goal_v1"


def test_risk_dwa_goal_target_version_fails_closed() -> None:
    """An unknown release selector cannot silently fall back to historical behavior."""
    with pytest.raises(ValueError, match="Unsupported goal_target_version"):
        build_risk_dwa_config({"goal_target_version": "unknown"})


def _scalar_rollout_score(  # noqa: PLR0913
    planner: RiskDWAPlannerAdapter,
    *,
    robot_pos: np.ndarray,
    heading: float,
    goal: np.ndarray,
    command: tuple[float, float],
    ped_pos: np.ndarray,
    ped_vel: np.ndarray,
    observation: dict[str, object],
    current_speed: float,
    config: RiskDWAPlannerConfig,
) -> float:
    """Faithful scalar reimplementation of the legacy RiskDWA rollout loop.

    Used only as a numeric-parity reference; it mirrors the pre-vectorization
    step-by-step pose integration (accumulated orientation ``o += w*dt`` and
    per-step ``min`` over pedestrian and obstacle clearance) so the vectorized
    path can be gated against it.
    """
    from robot_sf.common.math_utils import wrap_angle_pi as _wa

    dt = float(config.rollout_dt)
    x = np.array(robot_pos, dtype=float)
    theta = float(heading)
    start_dist = float(np.linalg.norm(goal - x))
    min_ped_clear = float("inf")
    min_obs_clear = float("inf")
    steps = int(config.rollout_steps)
    for step in range(max(steps, 1)):
        t = (step + 1) * dt
        x = x + np.array(
            [
                float(command[0]) * np.cos(theta) * dt,
                float(command[0]) * np.sin(theta) * dt,
            ]
        )
        theta = _wa(theta + float(command[1]) * dt)
        if ped_pos.size > 0:
            ped_t = ped_pos + ped_vel * t
            ped_dist = np.linalg.norm(ped_t - x[None, :], axis=1)
            min_ped_clear = min(min_ped_clear, float(np.min(ped_dist)))
        min_obs_clear = min(min_obs_clear, planner._min_obstacle_clearance(x, observation))

    end_dist = float(np.linalg.norm(goal - x))
    progress = start_dist - end_dist
    goal_heading = float(np.arctan2(goal[1] - x[1], goal[0] - x[0]))
    heading_score = float(np.cos(_wa(goal_heading - theta)))
    smooth_penalty = abs(float(command[0]) - float(current_speed)) + 0.2 * abs(float(command[1]))

    ped_risk = max(0.0, float(config.near_distance) - min_ped_clear)
    obs_risk = max(0.0, float(config.near_distance) - min_obs_clear)
    ttc = planner._ttc_proxy(robot_pos, command, ped_pos, ped_vel, heading)
    ttc_term = 0.0 if not np.isfinite(ttc) else 1.0 / max(ttc, 1e-3)

    return (
        float(config.goal_progress_weight) * progress
        + float(config.heading_weight) * heading_score
        + float(config.ped_clearance_weight) * min(min_ped_clear, 2.0)
        + float(config.obstacle_clearance_weight) * min(min_obs_clear, 2.0)
        - 2.0 * ped_risk
        - 1.5 * obs_risk
        - float(config.ttc_weight) * ttc_term
        - float(config.smoothness_weight) * smooth_penalty
    )


def test_risk_dwa_vectorized_rollout_matches_scalar_reference() -> None:
    """The vectorized rollout must reproduce finite scalar scores for a fixed seed set.

    This is the numeric-parity gate required by issue #5412 for the
    behavior-changing RiskDWA vectorization: outputs must stay within 1e-9 of
    the legacy step-by-step loop on a fixed observation/command grid.
    """
    config = RiskDWAPlannerConfig(rollout_steps=20)
    rng = np.random.default_rng(5412)
    obs = _observation(
        robot=(0.0, 0.0),
        heading=0.0,
        goal=(5.0, 2.0),
        pedestrians=[tuple(p) for p in rng.uniform(-2.0, 2.0, size=(6, 2))],
        pedestrian_velocities=[tuple(v) for v in rng.uniform(-0.5, 0.5, size=(6, 2))],
    )
    planner = RiskDWAPlannerAdapter(config)
    robot_pos, heading, goal, ped_pos, ped_vel = planner._extract_robot_goal_ped(obs)
    current_speed = 0.0

    worst_finite_drift = 0.0
    for v in np.linspace(0.0, 1.2, 7):
        for w in np.linspace(-1.2, 1.2, 11):
            cmd = (float(v), float(w))
            vec = planner._rollout_score(
                robot_pos=robot_pos,
                heading=heading,
                goal=goal,
                command=cmd,
                ped_pos=ped_pos,
                ped_vel=ped_vel,
                observation=obs,
                current_speed=current_speed,
            )
            scalar = _scalar_rollout_score(
                planner,
                robot_pos=robot_pos,
                heading=heading,
                goal=goal,
                command=cmd,
                ped_pos=ped_pos,
                ped_vel=ped_vel,
                observation=obs,
                current_speed=current_speed,
                config=config,
            )
            if not np.isfinite(vec) and not np.isfinite(scalar):
                continue
            worst_finite_drift = max(worst_finite_drift, abs(vec - scalar))
            assert abs(vec - scalar) <= 1e-9, (
                f"score parity violated for {cmd}: vec={vec}, scalar={scalar}"
            )
    assert worst_finite_drift <= 1e-9


def test_risk_dwa_vectorized_rollout_parity_fixture() -> None:
    """Vectorized rollout preserves the scalar parity point for the issue fixture."""
    config = RiskDWAPlannerConfig(rollout_steps=15)
    obs = _observation(
        goal=(3.0, 0.0),
        pedestrians=[(0.6, 0.8)],
        pedestrian_velocities=[(0.0, -1.0)],
    )
    planner = RiskDWAPlannerAdapter(config)
    robot_pos, heading, goal, ped_pos, ped_vel = planner._extract_robot_goal_ped(obs)
    command = (0.5, 0.2)
    vec = planner._rollout_score(
        robot_pos=robot_pos,
        heading=heading,
        goal=goal,
        command=command,
        ped_pos=ped_pos,
        ped_vel=ped_vel,
        observation=obs,
        current_speed=0.0,
    )
    scalar = _scalar_rollout_score(
        planner,
        robot_pos=robot_pos,
        heading=heading,
        goal=goal,
        command=command,
        ped_pos=ped_pos,
        ped_vel=ped_vel,
        observation=obs,
        current_speed=0.0,
        config=config,
    )
    assert vec == pytest.approx(scalar, rel=0.0, abs=1e-9)


def test_risk_dwa_vectorized_rollout_prediction_parity_multiple_pedestrians() -> None:
    """Pedestrian clearance broadcasts over every active pedestrian."""
    config = RiskDWAPlannerConfig(rollout_steps=15)
    obs = _observation(
        goal=(3.0, 0.0),
        pedestrians=[(1.5, 1.5), (-1.5, 1.5), (1.5, -1.5)],
        pedestrian_velocities=[(0.0, -0.2), (0.2, 0.0), (-0.1, 0.1)],
    )
    planner = RiskDWAPlannerAdapter(config)
    robot_pos, heading, goal, ped_pos, ped_vel = planner._extract_robot_goal_ped(obs)
    command = (0.5, 0.2)
    vectorized = planner._rollout_score(
        robot_pos=robot_pos,
        heading=heading,
        goal=goal,
        command=command,
        ped_pos=ped_pos,
        ped_vel=ped_vel,
        observation=obs,
        current_speed=0.0,
    )
    scalar = _scalar_rollout_score(
        planner,
        robot_pos=robot_pos,
        heading=heading,
        goal=goal,
        command=command,
        ped_pos=ped_pos,
        ped_vel=ped_vel,
        observation=obs,
        current_speed=0.0,
        config=config,
    )
    assert vectorized == pytest.approx(scalar, rel=0.0, abs=1e-9)


def test_risk_dwa_vectorized_rollout_trajectory_matches_scalar() -> None:
    """The rollout trajectory matches the step-by-step scalar integration.

    The helper intentionally retains the legacy sequential heading and position
    recurrence; the planner score is gated separately by the parity tests above.
    """
    config = RiskDWAPlannerConfig()
    rng = np.random.default_rng(7)
    worst = 0.0
    for _ in range(10):
        robot_pos = rng.uniform(-5.0, 5.0, size=2)
        heading = float(rng.uniform(-np.pi, np.pi))
        command = (float(rng.uniform(0.0, 1.2)), float(rng.uniform(-1.2, 1.2)))
        steps = int(rng.integers(1, 30))
        traj, _ = RiskDWAPlannerAdapter(config)._rollout_trajectory(
            robot_pos=robot_pos, heading=heading, command=command, steps=steps
        )
        dt = float(config.rollout_dt)
        pos = np.array(robot_pos, dtype=float)
        theta = float(heading)
        for _ in range(steps):
            pos = pos + np.array([command[0] * np.cos(theta) * dt, command[0] * np.sin(theta) * dt])
            theta = wrap_angle_pi(theta + command[1] * dt)
        worst = max(worst, float(np.max(np.abs(traj[-1] - pos))))
    assert worst <= 1e-9


def test_risk_dwa_plan_picks_feasible_command() -> None:
    """Planning produces a goal-directed, dynamically bounded command."""
    config = RiskDWAPlannerConfig()
    obs = _observation(robot=(0.0, 0.0), heading=0.0, goal=(4.0, 0.0))
    planner = RiskDWAPlannerAdapter(config)
    command = planner.plan(obs)
    assert abs(command[0]) <= config.max_linear_speed + 1e-9
    assert abs(command[1]) <= config.max_angular_speed + 1e-9
    assert command[0] > 0.0


def test_risk_dwa_plan_stops_at_goal() -> None:
    """At the goal the planner returns the zero command."""
    config = RiskDWAPlannerConfig()
    obs = _observation(robot=(0.0, 0.0), heading=0.0, goal=(0.1, 0.0))
    planner = RiskDWAPlannerAdapter(config)
    assert planner.plan(obs) == (0.0, 0.0)


@pytest.mark.parametrize("flat", [False, True], ids=["structured", "flat"])
def test_risk_dwa_observation_rotates_pedestrian_velocity_to_world(flat: bool) -> None:
    """SocNav ego velocities are converted before world-frame prediction."""
    heading = float(np.pi / 2.0)
    ego_velocity = (1.25, -0.5)
    planner = RiskDWAPlannerAdapter()
    observation = (
        _flat_observation(heading=heading, pedestrian_velocities=[ego_velocity])
        if flat
        else _observation(
            heading=heading,
            pedestrians=[(1.0, 0.5)],
            pedestrian_velocities=[ego_velocity],
        )
    )

    _robot_pos, _heading, _goal, _ped_pos, ped_vel = planner._extract_robot_goal_ped(observation)

    np.testing.assert_allclose(ped_vel, np.asarray([[0.5, 1.25]]), rtol=0.0, atol=1e-12)


def test_risk_dwa_ignores_padded_flat_rows_when_visible_count_is_zero(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A zero visible count removes padded rows before the planner scores rollouts."""
    observation = _flat_observation(
        heading=float(np.pi / 2.0),
        pedestrian_velocities=[(2.0, 1.0)] * 4,
    )
    observation["pedestrians_count"] = np.asarray([0], dtype=float)
    planner = RiskDWAPlannerAdapter()
    original_score = planner._rollout_score
    scored_rows: list[tuple[np.ndarray, np.ndarray]] = []

    def check_empty_pedestrians(**kwargs: object) -> float:
        ped_pos = np.asarray(kwargs["ped_pos"])
        ped_vel = np.asarray(kwargs["ped_vel"])
        scored_rows.append((ped_pos, ped_vel))
        assert ped_pos.shape == ped_vel.shape == (0, 2)
        return original_score(**kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(planner, "_rollout_score", check_empty_pedestrians)
    command = planner.plan(observation)

    assert scored_rows
    assert all(
        positions.shape == velocities.shape == (0, 2) for positions, velocities in scored_rows
    )
    assert np.all(np.isfinite(command))


@pytest.mark.parametrize(
    ("count_value", "expected_rows"),
    [
        (np.asarray([2], dtype=float), 2),
        (np.asarray([8], dtype=float), 4),
    ],
    ids=["positive-count", "overlarge-count"],
)
def test_risk_dwa_flat_count_truncates_only_to_available_rows(
    count_value: np.ndarray, expected_rows: int
) -> None:
    """An explicit flat count bounds padded rows without inventing rows."""
    observation = _flat_observation(
        heading=float(np.pi / 2.0),
        pedestrian_velocities=[(2.0, 1.0)] * 4,
    )
    observation["pedestrians_count"] = count_value

    _robot_pos, _heading, _goal, ped_pos, ped_vel = RiskDWAPlannerAdapter()._extract_robot_goal_ped(
        observation
    )

    assert ped_pos.shape == ped_vel.shape == (expected_rows, 2)
    np.testing.assert_allclose(ped_pos, np.asarray([[1.0, 0.5]] * expected_rows))
    np.testing.assert_allclose(ped_vel, np.asarray([[-1.0, 2.0]] * expected_rows))


@pytest.mark.parametrize(
    "count_value", [None, np.asarray([], dtype=float)], ids=["absent", "empty"]
)
def test_risk_dwa_flat_missing_or_empty_count_preserves_padded_rows(
    count_value: np.ndarray | None,
) -> None:
    """Flat observations without a usable count retain their full buffers."""
    observation = _flat_observation(
        heading=float(np.pi / 2.0),
        pedestrian_velocities=[(2.0, 1.0)] * 4,
    )
    if count_value is None:
        del observation["pedestrians_count"]
    else:
        observation["pedestrians_count"] = count_value

    _robot_pos, _heading, _goal, ped_pos, ped_vel = RiskDWAPlannerAdapter()._extract_robot_goal_ped(
        observation
    )

    assert ped_pos.shape == ped_vel.shape == (4, 2)
    np.testing.assert_allclose(ped_pos, np.asarray([[1.0, 0.5]] * 4))
    np.testing.assert_allclose(ped_vel, np.asarray([[-1.0, 2.0]] * 4))


@pytest.mark.parametrize(
    "count_value", [None, np.asarray([], dtype=float)], ids=["absent", "empty"]
)
def test_risk_dwa_nested_missing_or_empty_count_preserves_padded_rows(
    count_value: np.ndarray | None,
) -> None:
    """Nested observations retain their buffers when count is absent or empty."""
    observation = _observation(
        heading=float(np.pi / 2.0),
        pedestrians=[(1.0, 0.5)] * 4,
        pedestrian_velocities=[(2.0, 1.0)] * 4,
    )
    nested_pedestrians = observation["pedestrians"]
    assert isinstance(nested_pedestrians, dict)
    if count_value is None:
        del nested_pedestrians["count"]
    else:
        nested_pedestrians["count"] = count_value

    _robot_pos, _heading, _goal, ped_pos, ped_vel = RiskDWAPlannerAdapter()._extract_robot_goal_ped(
        observation
    )

    assert ped_pos.shape == ped_vel.shape == (4, 2)
    np.testing.assert_allclose(ped_pos, np.asarray([[1.0, 0.5]] * 4))
    np.testing.assert_allclose(ped_vel, np.asarray([[-1.0, 2.0]] * 4))


def test_risk_dwa_normalized_none_count_preserves_padded_rows() -> None:
    """A normalized ``None`` count is absent, not an explicit zero count."""
    observation = _observation(
        heading=float(np.pi / 2.0),
        pedestrians=[(1.0, 0.5)] * 4,
        pedestrian_velocities=[(2.0, 1.0)] * 4,
    )
    nested_pedestrians = observation["pedestrians"]
    assert isinstance(nested_pedestrians, dict)
    nested_pedestrians["count"] = None

    _robot_pos, _heading, _goal, ped_pos, ped_vel = RiskDWAPlannerAdapter()._extract_robot_goal_ped(
        observation
    )

    assert ped_pos.shape == ped_vel.shape == (4, 2)
    np.testing.assert_allclose(ped_pos, np.asarray([[1.0, 0.5]] * 4))
    np.testing.assert_allclose(ped_vel, np.asarray([[-1.0, 2.0]] * 4))


def test_surface_v2_rejects_commands_inside_physical_clearance_margin() -> None:
    """The 0.0.8 hard gate rejects circle-surface gaps below safe_distance."""
    config = RiskDWAPlannerConfig(
        rollout_steps=1,
        rollout_dt=0.1,
        clearance_model="surface_v2",
        robot_radius_m=1.0,
        pedestrian_radius_m=0.4,
        safe_distance=0.35,
    )
    planner = RiskDWAPlannerAdapter(config)
    observation = _observation(pedestrians=[(1.7, 0.0)], pedestrian_velocities=[(0.0, 0.0)])
    robot_pos, heading, goal, ped_pos, ped_vel = planner._extract_robot_goal_ped(observation)

    unsafe = planner._rollout_score(
        robot_pos=robot_pos,
        heading=heading,
        goal=goal,
        command=(0.0, 0.0),
        ped_pos=ped_pos,
        ped_vel=ped_vel,
        observation=observation,
        current_speed=0.0,
    )
    assert unsafe == float("-inf")

    observation = _observation(pedestrians=[(1.8, 0.0)], pedestrian_velocities=[(0.0, 0.0)])
    robot_pos, heading, goal, ped_pos, ped_vel = planner._extract_robot_goal_ped(observation)
    safe = planner._rollout_score(
        robot_pos=robot_pos,
        heading=heading,
        goal=goal,
        command=(0.0, 0.0),
        ped_pos=ped_pos,
        ped_vel=ped_vel,
        observation=observation,
        current_speed=0.0,
    )
    assert np.isfinite(safe)


def test_surface_v2_ttc_reports_contact_time_for_circle_radii() -> None:
    """Risk-DWA TTC reaches the physical contact boundary before centre overlap."""
    planner = RiskDWAPlannerAdapter(
        RiskDWAPlannerConfig(
            clearance_model="surface_v2",
            robot_radius_m=1.0,
            pedestrian_radius_m=0.4,
        )
    )
    ttc = planner._ttc_proxy(
        np.asarray([0.0, 0.0]),
        (0.0, 0.0),
        np.asarray([[3.0, 0.0]]),
        np.asarray([[-1.0, 0.0]]),
        0.0,
    )
    assert ttc == pytest.approx(1.6)


def test_surface_v2_config_requires_positive_body_radii() -> None:
    """Surface-clearance configs must declare actual body extents."""
    with pytest.raises(ValueError, match="pedestrian_radius must be finite and positive"):
        RiskDWAPlannerConfig(
            clearance_model="surface_v2",
            robot_radius_m=1.0,
            pedestrian_radius_m=0.0,
        )


def test_release_all_rejected_commands_report_least_bad_recovery_and_reset_flag() -> None:
    """An overlapping obstacle rejects every candidate; move away while respecting the window."""
    release_path = Path(__file__).parents[2] / "configs/algos/risk_dwa_release_v0_0_8.yaml"
    planner = RiskDWAPlannerAdapter(build_risk_dwa_config(yaml.safe_load(release_path.read_text())))
    plant = DifferentialDriveSettings(radius=1.0)
    planner.bind_env(SimpleNamespace(config=SimpleNamespace(robot_config=plant)))
    observation = _observation(robot=(1.1, 1.1), speed=0.7, goal=(5.0, 1.1))
    observation["robot"]["angular_velocity"] = np.asarray([0.4])
    grid = np.zeros((1, 20, 20))
    grid[0, 5, 5] = 1.0
    observation["occupancy_grid"] = grid
    observation["occupancy_grid_meta"] = {
        "origin": [0.0, 0.0],
        "size": [4.0, 4.0],
        "resolution": [0.2],
        "channel_indices": [0, -1, -1, 0],
        "use_ego_frame": [0.0],
    }
    assert planner.plan(observation) == pytest.approx((0.8, 0.3))
    diagnostics = planner.diagnostics()
    assert diagnostics.get("no_admissible_command") is True
    assert diagnostics.get("no_admissible_command_count") == 1
    assert diagnostics["last_decision"]["no_admissible_command"] is True
    planner.plan(observation)
    assert planner.diagnostics()["no_admissible_command_count"] == 2
    planner.plan(_observation(goal=(5.0, 0.0)))
    assert planner.diagnostics()["no_admissible_command"] is False
    assert planner.diagnostics()["no_admissible_command_count"] == 2
    planner.plan(_observation(goal=(0.0, 0.0)))
    assert planner.diagnostics()["no_admissible_command"] is False
    planner.reset()
    assert planner.diagnostics() == RiskDWAPlannerAdapter(planner.config).diagnostics()
