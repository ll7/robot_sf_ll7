"""Measure the 0.2.0 planner inputs against independent geometry in metres.

The synthetic passage varies grid origin independently of robot pose. Real-map
checks use simulator line segments and pre-action state, never the raster as
ground truth.
"""

from __future__ import annotations

import math
from copy import copy
from functools import cache
from itertools import product
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import yaml
from numpy.testing import assert_allclose

from robot_sf.benchmark.map_runner import map_runner as runner
from robot_sf.benchmark.map_runner import map_runner_episode as loop
from robot_sf.benchmark.map_runner.map_runner_env import (
    apply_map_runner_socnav_observation_version,
    build_env_config,
)
from robot_sf.benchmark.map_runner_policies.planner_speed_profile import (
    resolve_planner_speed_profile,
)
from robot_sf.gym_env.robot_env import RobotEnv
from robot_sf.nav.occupancy_grid import OccupancyGrid
from robot_sf.planner import socnav_sampling_v2 as sampling
from robot_sf.planner.socnav import ORCAPlannerAdapter, SocNavPlannerConfig
from robot_sf.robot.differential_drive import DifferentialDriveRobot
from robot_sf.robot.reverse_drive import plant_reverse_binding
from robot_sf.sensor.socnav_observation import SocNavObservationFusion
from robot_sf.training.scenario_loader import load_scenarios

ROOT = Path(__file__).resolve().parents[2]
MAIN = (
    ROOT / "configs/benchmarks/paper_experiment_matrix_v2_h600_s30_benchmark_data_v0_2_0_main.yaml"
)
RELEASE = yaml.safe_load(MAIN.read_text(encoding="utf-8"))
MATRIX = ROOT / RELEASE["scenario_matrix"]
PLANNERS = {row["key"]: row for row in RELEASE["planners"]}
HYBRID = "hybrid_rule_v4_fast_progress_static_escape"
CONTINUOUS = HYBRID + "_continuous"
WIDTHS = (0.90, 1.22, 1.80, 2.50)
CASES = tuple(product(WIDTHS, (0.0, 0.10), (0.0, 0.065, 0.135), range(4)))
R, P, DT = 0.35, 0.28, 0.10
CELL = 0.20
EPS = 1e-5
LIMITS = {
    "max_linear_speed": 1.67,
    "min_linear_speed": -0.5,
    "max_angular_speed": 1.0,
    "max_linear_accel": 1.0,
    "max_linear_decel": 2.5,
    "max_angular_accel": 3.2,
}


@cache
def _scenarios():
    return {s["name"]: s for s in load_scenarios(MATRIX)}


def _scenario(name, start):
    assert 1001 <= start <= 1030
    scene = loop._scenario_with_episode_seed_defaults(_scenarios()[name], seed=start)
    for k, defaults in RELEASE["scenario_defaults"].items():
        scene[k] = {**defaults, **scene.get(k, {})}
    for k, value in RELEASE["scenario_overrides"].items():
        scene[k] = {**scene.get(k, {}), **value} if isinstance(value, dict) else value
    return scene


def _resolve(key, scene, start):
    row = PLANNERS[key]
    path = row.get("algo_config")
    return loop.resolve_episode_policy_runtime(
        default_algo=row["algo"],
        algo_config_path=path,
        algo_config=loop._parse_algo_config(path),
        scenario=scene,
        seed=start,
    )


def _environment(scene, cfg, start):
    config = build_env_config(scene, scenario_path=MATRIX)
    config.sim_config.time_per_step_in_secs = RELEASE["dt"]
    apply_map_runner_socnav_observation_version(config, scene)
    loop._apply_policy_env_observation_overrides(config, cfg)
    env = loop.make_robot_env(config=config, seed=start, debug=False)
    obs = loop._observation_in_v1_layout(env, env.reset(seed=start)[0])
    return env, obs


def _bind(fn, env, start):
    loop._reset_episode_planner(
        env, start, getattr(fn, "_planner_bind_env", None), getattr(fn, "_planner_reset", None)
    )


def _policy(algo, cfg, scene, env, start):
    effective, cap = resolve_planner_speed_profile(
        algo, cfg, env=env, profile=scene["planner_speed_profile"]
    )
    assert cap == 1.67
    fn, _ = runner.build_map_policy(algo, effective, robot_kinematics="differential_drive")
    _bind(fn, env, start)
    return fn


def _axes(theta):
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[c, s], [-s, c]])


def _passage(base, width, offset, phase, turn, *, speed=0.4, people=True):
    theta = (0.0, math.pi / 2, math.pi, -math.pi / 2)[turn]
    axes = _axes(theta)
    forward, left = axes
    centre = np.array([18.0, 18.0])
    pos = centre + offset * left
    lines = [
        tuple(tuple(centre + x * forward + y * left) for x in (-9.0, 9.0))
        for y in (-width / 2, width / 2)
    ]
    world = SimpleNamespace(width=36.0, height=36.0, obstacles=lines, bounds=[])
    sim = SimpleNamespace(
        robots=base.simulator.robots,
        map_def=world,
        get_obstacle_lines=lambda: np.reshape(lines, (-1, 4)),
        iter_obstacle_segments=lambda: lines,
        config=base.simulator.config,
        robot_poses=[(tuple(pos), theta)],
    )
    env = SimpleNamespace(
        simulator=sim,
        config=base.config,
        map_def=world,
        _get_static_grid_obstacles=lambda: (lines, []),
        occupancy_grid=OccupancyGrid(base.config.grid_config),
        include_grid_in_observation=True,
        state=SimpleNamespace(sensors=None),
    )
    ped = np.array([pos + 1.25 * forward - 0.08 * left])[: int(people)]
    vel = np.array([[-0.45, 0.17]])[: int(people)] @ axes
    obs = {
        "robot_position": pos,
        "robot_heading": np.array([theta]),
        "robot_radius": np.array([R]),
        "robot_speed": np.array([speed, 0.0]),
        "robot_velocity_xy": speed * forward,
        "robot_angular_velocity": np.zeros(1),
        "goal_current": centre + 4.0 * forward,
        "goal_next": centre + 6.0 * forward + left,
        "goal_next_valid": np.ones(1),
        "pedestrians_positions": ped,
        "pedestrians_velocities": vel @ axes.T,
        "pedestrians_radius": np.array([P]),
        "pedestrians_count": np.array([len(ped)]),
        "sim_timestep": np.array([DT]),
        "map_size": np.array([36.0, 36.0]),
    }
    # Translating walls, robot and ego grid together would repeat one phase.
    # Use the environment's actual radius selection and metadata packing.
    with patch.object(
        env.occupancy_grid, "_compute_grid_origin", return_value=(-16.0, -16.0 + phase)
    ):
        RobotEnv._update_occupancy_grid(env, obs, ped)
    return env, obs, ped, vel


def _remove(obs, *, walls=False, people=False):
    grid = obs["occupancy_grid"].copy()
    new = dict(obs, occupancy_grid=grid)
    if walls:
        grid[0] = 0
    if people:
        grid[1] = 0
        for key in ("positions", "velocities", "count"):
            new["pedestrians_" + key] = np.zeros_like(obs["pedestrians_" + key])
    grid[2] = np.maximum(grid[0], grid[1])
    return new


def _limits(drive):
    for k, v in LIMITS.items():
        assert getattr(drive, k) == pytest.approx(v), k
    assert drive.radius == pytest.approx(R)


def _check_drive(key, a, obs):
    assert obs["sim_timestep"][0] == pytest.approx(DT)
    assert obs["robot_radius"][0] == pytest.approx(R)
    if key == "goal":
        return
    assert a.config.max_linear_speed == pytest.approx(1.67)
    if key in (HYBRID, CONTINUOUS):
        limits = a._v4_drive_limits()
        for k, v in LIMITS.items():
            assert limits[k] == pytest.approx(v)
        assert a._max_angular_speed() == 1.0
        assert a.config.continuous_static_clearance_enabled
        assert a.config.corridor_subgoal_use_continuous_static_check
        assert a.config.hard_safety_margin == pytest.approx(0.2 if key == CONTINUOUS else 0.05)
        # Configured sampling and rollout intervals differ from the sensor tick.
        assert (a.config.control_period, a.config.rollout_dt) == (0.6, 0.2)
        return
    assert a.config.max_angular_speed == 1.0
    if key in ("risk_dwa", "predictive_cem"):
        _limits(a._drive_settings)
        assert a.config.rollout_dt == DT
        if key == "risk_dwa":
            assert a.config.dynamic_window_dt == DT
            assert (
                a.config.max_linear_accel,
                a.config.max_linear_decel,
                a.config.max_angular_accel,
            ) == (1.0, 2.5, 3.2)
    elif key == "prediction_planner":
        _limits(a._prediction_drive_settings)
    else:
        assert a._simulation_timestep(obs) == pytest.approx(DT)
        if key != "sacadrl":
            _limits(a._sampling_drive_settings)


def _force(pos, velocity, ped, vel):
    total = np.zeros(2)
    for person, motion in zip(ped, vel, strict=True):
        delta = pos - person
        dist = math.hypot(*delta)
        direction = delta / dist + 2 * (motion - velocity)
        if np.any(direction):
            total += (
                6.0 * math.exp(-max(0.0, dist - R - P) / 0.5) * direction / math.hypot(*direction)
            )
    return total


def _agent_rows(a, obs, ped, vel):
    vec, speed, distance = a._build_network_input(obs)
    assert speed == pytest.approx(1.67)
    pos = obs["robot_position"]
    target = obs["goal_current"] - pos
    if np.linalg.norm(target) <= 5.0 or a._bound_route is None:
        assert distance == pytest.approx(min(np.linalg.norm(target), 5.0))
        angle = math.atan2(target[1], target[0])
        assert math.remainder(
            obs["robot_heading"][0] - angle - vec[0, 2], 2 * math.pi
        ) == pytest.approx(0.0, abs=EPS)
    else:
        assert 0 < distance <= 5.0 + EPS
        angle = obs["robot_heading"][0] - vec[0, 2]
    frame = _axes(angle)
    n = min(len(ped), 19)
    assert vec.shape == (1, 5 + 19 * 7)
    assert_allclose(vec[0, [0, 3, 4]], [n, 1.67, R], atol=EPS)
    states = vec[0, 5:].reshape(-1, 7)
    for i, idx in enumerate(np.argsort(np.linalg.norm(ped - pos, axis=1))[:n]):
        d = ped[idx] - pos
        assert_allclose(
            states[i],
            [*(frame @ d), *(frame @ vel[idx]), P, R + P, math.hypot(*d) - R - P],
            atol=EPS,
        )
    assert not states[n:].any()


def _forecast(key, a, obs, ped, vel):
    predictor = a if key == "prediction_planner" else a._predictor
    assert predictor.config.predictive_rollout_dt == DT
    assert predictor.config.predictive_robot_radius == pytest.approx(R)
    assert predictor.config.predictive_pedestrian_radius == pytest.approx(P)
    pos = obs["robot_position"]
    axes = _axes(obs["robot_heading"][0])
    # Inspect the pre-inference geometry without requiring a model download.
    with patch.object(predictor, "_ensure_model", return_value=None):
        state, mask, _, _ = predictor._build_model_input(obs)
    n = min(len(ped), 16)
    assert_allclose(mask, np.arange(16) < n)
    assert_allclose(state[:n, :2], (ped[:n] - pos) @ axes.T, atol=EPS)
    assert_allclose(state[:n, 2:4], vel[:n] @ axes.T, atol=EPS)
    # Standing forecast isolates geometry from forecast error.
    distances = np.linalg.norm(state[:n, :2], axis=1)
    if key == "prediction_planner":
        gap = predictor._min_predicted_distance(future_peds=state[:, None, :2], mask=mask)
        assert gap == pytest.approx(min(distances, default=math.inf) - R - P, abs=EPS)
    else:
        assert_allclose(a._extract_state(obs)[3], obs["goal_current"])
        assert_allclose(a._pedestrian_clearance(distances), distances - R - P, atol=EPS)


def _sampler(a, obs, ped):
    pos = obs["robot_position"]
    robot, _, people = a._socnav_fields(obs)
    count = int(people["count"][0])
    rows = people["positions"][:count]
    assert_allclose(rows, ped, atol=EPS)
    velocity = sampling._pedestrian_world_velocities(
        a.config, people, rows, obs["robot_heading"][0]
    )
    assert not velocity.any()  # Prediction disabled by the release sampler.
    if not count:
        return
    # Isolate person blocking from wall rejection and bracket contact by 5 mm.
    empty = sampling._ObstacleClearance(a, _remove(obs, walls=True))
    delta = pos - ped[0]
    distance = np.linalg.norm(delta)
    if distance <= R + P + 0.005:
        points = np.array([pos, ped[0]])
        expected = 0 if distance < R + P else 1
    else:
        points = ped[0] + np.array([[0.635], [0.625]]) * delta / distance
        expected = 1
    threshold = robot["radius"][0] + a.config.sampling_footprint_margin
    assert (
        sampling._first_blocked(pos, points, empty, rows, people["radius"], threshold, velocity, DT)
        == expected
    )


def _check_people(key, fn, obs, ped, vel, scene=None):
    a = getattr(fn, "_planner_adapter", None)
    _check_drive(key, a, obs)
    pos = obs["robot_position"]
    heading = obs["robot_heading"][0]
    speed = obs["robot_speed"][0]
    velocity = speed * _axes(heading)[0]
    goal = obs["goal_current"]
    assert obs["pedestrians_radius"][0] == pytest.approx(P)
    if key in ("goal", "sacadrl"):
        command = fn(obs)
        assert_allclose(fn(_remove(obs, walls=True)), command)
        if key == "goal":
            assert_allclose(fn(_remove(obs, people=True)), command)
            dx, dy = goal - pos
            error = math.remainder(math.atan2(dy, dx) - heading, 2 * math.pi)
            assert_allclose(
                command,
                [min(math.hypot(dx, dy), 1.67 * (1 - abs(error) / math.pi)), np.clip(error, -1, 1)],
                atol=EPS,
            )
        else:
            _agent_rows(a, obs, ped, vel)
    elif key == "social_force":
        robot, _, people = a._socnav_fields(obs)
        force = a._compute_social_force(pos, velocity, people, heading, robot["radius"][0])
        assert_allclose(force, _force(pos, velocity, ped, vel), atol=EPS)
        assert a.config.social_force_desired_speed == pytest.approx(1.67)
    elif key == "orca":
        assert scene.time_step == pytest.approx(DT)
        assert scene.max_neighbors == 10
        assert scene.max_speed == pytest.approx(1.67)
        assert scene.robot_radius == pytest.approx(R)
        assert scene.ped_radius == pytest.approx(P)
        assert_allclose(scene.robot_pos, pos, atol=EPS)
        assert_allclose(scene.robot_velocity_world, velocity, atol=EPS)
        assert_allclose(scene.ped_positions, ped, atol=EPS)
        assert_allclose(scene.ped_vel_world, vel, atol=EPS)
    elif key == "socnav_sampling":
        _sampler(a, obs, ped)
    elif key == "risk_dwa":
        x, theta, target, rows, motion = a._extract_robot_goal_ped(obs)
        assert_allclose(x, pos)
        assert theta == pytest.approx(heading)
        assert_allclose(target, goal)
        assert_allclose(rows, ped, atol=EPS)
        assert_allclose(motion, vel, atol=EPS)
        gap, _ = a._rollout_min_clearance(
            positions=pos[None], steps=1, ped_pos=rows, ped_vel=motion, observation=obs
        )
        assert gap == pytest.approx(
            min(np.linalg.norm(ped + DT * vel - pos, axis=1), default=math.inf) - R - P, abs=EPS
        )
        assert a.config.robot_radius_m == pytest.approx(R)
    elif key in (HYBRID, CONTINUOUS):
        state = a._extract_state(obs)
        assert state["dt"] == pytest.approx(DT)
        assert state["robot_radius"] == pytest.approx(R)
        assert state["ped_radius"] == pytest.approx(P)
        assert_allclose(state["ped_pos"], ped, atol=EPS)
        assert_allclose(state["ped_vel"], vel, atol=EPS)
        assert_allclose(
            a._v4_surface_clearances(state), np.linalg.norm(ped - pos, axis=1) - R - P, atol=EPS
        )
        switch = obs["goal_next_valid"][0] and np.linalg.norm(goal - pos) <= 0.9
        assert_allclose(state["goal"], obs["goal_next"] if switch else goal)
    else:
        assert key in ("prediction_planner", "predictive_cem")
        _forecast(key, a, obs, ped, vel)


def _orca_scene(fn, obs):
    a = fn._planner_adapter
    with patch.object(a, "_rvo2_simulator_for", wraps=a._rvo2_simulator_for) as spy:
        command = fn(obs)
        assert spy.call_count == 1
        return command, spy.call_args.args[0]


def _orca_intrusion(a, scene, pos, theta, width, true_distance):
    boxes = np.asarray(scene.obstacle_vertices)
    assert boxes.size
    if width is not None:
        # Group by wall and read the full lateral envelope, including
        # overlapping squares. Keep a negative width if the passage closes.
        lateral = (boxes - pos) @ _axes(theta)[1]
        positive = lateral.mean(axis=1) > 0
        opening = lateral[positive].min() - lateral[~positive].max()
        assert a.config.orca_obstacle_margin == pytest.approx(0.12)
        return width - 2 * 0.12 - opening
    delta = np.maximum(boxes.min(axis=1) - pos, pos - boxes.max(axis=1))
    nearest = np.min(
        np.linalg.norm(np.maximum(delta, 0), axis=1) + np.minimum(delta.max(axis=1), 0)
    )
    return true_distance - 0.12 - nearest


def _social_wall(a, obs, pos, theta, width, true_distance):
    points, normals, distances = a._visible_obstacle_points(obs, pos, theta)
    robot, _, _ = a._socnav_fields(obs)
    actual = a._compute_obstacle_force_v2(obs, pos, theta, robot)
    magnitudes = 5 * np.exp(-np.maximum(distances - R, 0.0) / 0.6)
    assert_allclose(actual, magnitudes @ normals, atol=EPS)
    assert_allclose(np.linalg.norm(points - pos, axis=1), distances, atol=EPS)
    measured = min(distances, default=math.inf)
    if width is not None:
        sides = (points - pos) @ _axes(theta)[1]
        assert min(sides) < 0 < max(sides)
        for sign in (-1, 1):
            expected = width / 2 - sign * (width / 2 - true_distance)
            error = expected - min(distances[sign * sides > 0])
            assert -EPS <= error <= math.sqrt(2) * CELL + EPS
    return measured


def _wall(key, a, obs, true_distance, scene=None, *, width=None):
    """Return signed excess intrusion (positive into free space), excluding margins."""
    pos = obs["robot_position"].astype(float)
    theta = obs["robot_heading"][0]
    if key in ("goal", "sacadrl"):
        return None
    if key == "orca":
        return _orca_intrusion(a, scene, pos, theta, width, true_distance)
    if key == "social_force":
        measured = _social_wall(a, obs, pos, theta, width, true_distance)
    elif key == "socnav_sampling":
        measured = sampling._ObstacleClearance(a, obs)(pos[None])[0]
    elif key in (HYBRID, CONTINUOUS):
        # The score is a centre distance. The optional continuous
        # rejection takes a disk radius, not a surface-distance threshold.
        assert a._continuous_static_collision(pos, true_distance - 0.005) is False
        assert a._continuous_static_collision(pos, true_distance + 0.005) is True
        measured = a._min_obstacle_clearance(pos, obs)
        if math.isinf(measured) and true_distance > 12 * CELL - math.sqrt(2) * CELL:
            return None
    else:
        if key == "prediction_planner":
            gap = a._static_footprint_clearance(obs, np.zeros((1, 2)))
        elif key == "risk_dwa":
            gap = a._exact_rollout_clearances(pos[None])[0]
        else:
            assert key == "predictive_cem"
            gap = a._min_obstacle_clearance(pos, obs)
            assert_allclose(
                a._batch_obstacle_clearances(pos[None], pos[None], obs, None), [gap], atol=EPS
            )
        return true_distance - R - gap
    return true_distance - measured


@pytest.fixture(scope="module")
def base():
    scene = _scenario("classic_doorway_medium", 1001)
    env, _ = _environment(scene, {}, 1001)
    _limits(env.simulator.robots[0].config)
    yield scene, env
    env.close()


def _matrix(key, base):
    if key == "sacadrl":
        pytest.importorskip(
            "tensorflow", reason="GA3C command comparison requires the sacadrl extra"
        )
    scene, env = base
    fn = _policy(*_resolve(key, scene, 1001), scene, env, 1001)
    a = getattr(fn, "_planner_adapter", None)
    results = {}
    for case in CASES:
        width, offset, _, _ = case
        passage, obs, ped, vel = _passage(env, *case)
        _bind(fn, passage, 1001)
        solver = _orca_scene(fn, obs)[1] if key == "orca" else None
        _check_people(key, fn, obs, ped, vel, solver)
        results[case] = _wall(key, a, obs, width / 2 - offset, solver, width=width)
    return results


@pytest.mark.parametrize(
    "key",
    [
        "goal",
        "social_force",
        "sacadrl",
        "risk_dwa",
        "prediction_planner",
        "predictive_cem",
        "orca",
        "socnav_sampling",
        HYBRID,
        CONTINUOUS,
    ],
)
def test_passage_inputs(key, base):
    """Compare walls, people, size, limits and goal in 96 straight placements."""
    results = _matrix(key, base)
    if key in ("goal", "sacadrl"):
        return
    assert all(math.isfinite(v) for v in results.values())
    if key == "orca":
        # The reference is width minus BOTH registered margins.
        assert min(results.values()) >= -0.01
        assert max(results.values()) < 0.97
        low, high = -0.01, 0.01
    elif key in ("social_force", "socnav_sampling"):
        low, high = -EPS, math.sqrt(2) * CELL + EPS
    else:
        low, high = -0.01, 0.01
    failures = {case: v for case, v in results.items() if not low <= v <= high}
    if failures:
        case = max(failures, key=lambda c: abs(failures[c]))
        w, offset, phase, turn = case
        raise AssertionError(
            f"{key}: {len(failures)}/{len(results)} outside [{low:.5f}, {high:.5f}] m, "
            f"worst signed intrusion {failures[case]:+.5f} m at width={w}, offset={offset}, "
            f"grid shift={phase}, quarter turns={turn}"
        )


def test_late_detection_loss_and_reacquisition(base):
    """A lost row coasts for five 100 ms ticks, then expires."""
    _, env = base
    sensor = SocNavObservationFusion(env.simulator, env.config, 64)

    def present(x):
        return sensor._prepare_pedestrian_rows(
            ped_positions=np.array([[x, 1.0]]),
            ped_velocities=np.array([[0.4, -0.2]]),
            robot_pos=np.array([1.0, 1.0]),
            heading=0.0,
        )

    # Isolate the 10 m range gate from the particular map's walls.
    with patch.object(sensor, "_statically_occluded", return_value=False):
        assert len(present(11.1)[0]) == 0
        assert_allclose(present(10.9)[0], [[10.9, 1.0]])
        for tick in range(1, 6):
            pos, vel, _ = present(14.0)
            assert_allclose(pos, [[10.9 + 0.04 * tick, 1.0 - 0.02 * tick]], atol=EPS)
            assert_allclose(vel, [[0.4, -0.2]])
            assert sensor.current_pedestrian_visibility == (False,)
        assert len(present(14.0)[0]) == 0
        assert_allclose(present(6.0)[0], [[6.0, 1.0]])
        assert sensor.current_pedestrian_visibility == (True,)


def test_closest_first_and_planner_caps(base):
    """Force overflow upstream, then use the selected rows at planner boundaries."""
    scene, env = base
    assert env.state.sensors.wrapped_adapter.max_pedestrians == 64
    sensor = SocNavObservationFusion(env.simulator, env.config, 64)
    passage, obs, _, _ = _passage(env, 2.50, 0.0, 0.0, 1)
    pos = obs["robot_position"]
    d = np.arange(67, 0, -1) * 0.1 + 1.0
    xy = pos + np.column_stack([np.zeros_like(d), d])
    velocities = np.column_stack([d / 10, -d / 8])
    with patch.object(sensor, "_visible_pedestrian_mask", return_value=np.ones(len(d), dtype=bool)):
        ped, vel, _ = sensor._prepare_pedestrian_rows(
            ped_positions=xy, ped_velocities=velocities, robot_pos=pos, heading=math.pi / 2
        )
    assert_allclose(ped, xy[::-1][:64], atol=EPS)
    assert_allclose(vel, velocities[::-1][:64], atol=EPS)
    obs.update(
        pedestrians_positions=ped,
        pedestrians_velocities=vel @ _axes(math.pi / 2).T,
        pedestrians_count=np.array([64]),
    )
    RobotEnv._update_occupancy_grid(passage, obs, ped)
    for key in PLANNERS:
        fn = _policy(*_resolve(key, scene, 1001), scene, passage, 1001)
        if key == "sacadrl":
            _agent_rows(fn._planner_adapter, obs, ped, vel)
            continue
        solver = _orca_scene(fn, obs)[1] if key == "orca" else None
        _check_people(key, fn, obs, ped, vel, solver)


def test_grid_body_matches_sensor(base):
    """Measure radii sent to rasterization before quantization."""
    _, env = base
    assert env._last_grid_ped_radii.size > 0
    assert_allclose(env._last_grid_ped_radii, P, atol=0.01)


def test_pedestrian_grid_registration(base):
    """Separate a half-cell shift on each axis from radius error."""
    _, env = base
    grid = OccupancyGrid(env.config.grid_config)
    point = np.array([[1.0, 0.0]])
    grid.generate(obstacles=[], pedestrians=(point, np.array([P])), robot_pose=((0.0, 0.0), 0.0))
    rows, cols = np.nonzero(grid.to_observation()[1])
    centres = grid.metadata()["origin"] + (np.column_stack((cols, rows)) + 0.5) * CELL
    offset = centres.mean(axis=0) - point[0]
    assert_allclose(offset, 0, atol=0.01)


@pytest.mark.parametrize("algo", ["ppo", "sac", "guarded_ppo"])
def test_checkpoint_grid_keeps_training_layout(base, algo):
    """Changing defaults for planners must not silently shift a policy's tensor."""
    scene, _ = base
    config = build_env_config(scene, scenario_path=MATRIX)
    apply_map_runner_socnav_observation_version(config, scene, algo=algo)
    assert config.grid_config.pedestrian_observation_version == "v1"
    assert not config.grid_config.cell_centered_circles


@pytest.mark.parametrize(("algo", "version"), [("orca", "v2"), ("guarded_ppo", "v1")])
def test_episode_preparation_passes_the_planner_name(base, algo, version):
    """The episode loop itself must tell the grid producer who reads the grid."""
    scene, _ = base
    config = build_env_config(scene, scenario_path=MATRIX)
    loop._prepare_policy_and_observation_contract(
        scenario=scene,
        algo=algo,
        policy_cfg={},
        config=config,
        observation_mode="socnav_state",
        observation_level=None,
        robot_kinematics="differential_drive",
        robot_command_mode="vx_vy",
        adapter_impact_eval=False,
        benchmark_track=None,
        track_schema_version=None,
        actuation_profile=None,
        policy_builder=lambda *args, **kwargs: (lambda obs: (0.0, 0.0), {"algorithm": algo}),
    )
    grid = config.grid_config
    assert grid.pedestrian_observation_version == version
    assert grid.cell_centered_circles == grid.intersected_wall_cells == (version == "v2")


def test_frozen_scenario_keeps_its_grid(base):
    """A 0.0.8 scenario must not receive the corrected layout."""
    scene, _ = base
    config = build_env_config(scene, scenario_path=MATRIX)
    frozen = {**scene, "robot_config": {**scene["robot_config"], "legacy_release_0_0_8": True}}
    apply_map_runner_socnav_observation_version(config, frozen, algo="orca")
    grid = config.grid_config
    assert grid.pedestrian_observation_version == "v1"
    assert not (grid.cell_centered_circles or grid.intersected_wall_cells)


@pytest.mark.parametrize("key", PLANNERS)
def test_current_target(key, base):
    """Check arrival handling with a distinct successor."""
    scene, env = base
    passage, obs, _, _ = _passage(env, 2.50, 0.0, 0.0, 0, speed=0.0, people=False)
    fn = _policy(*_resolve(key, scene, 1001), scene, passage, 1001)
    obs["goal_current"] = obs["robot_position"].copy()
    if key in (HYBRID, CONTINUOUS):
        a = fn._planner_adapter
        assert_allclose(a._extract_state(obs)["goal"], obs["goal_next"])
        obs.update(goal_next=np.zeros(2), goal_next_valid=np.zeros(1))
        assert_allclose(a._extract_state(obs)["goal"], obs["goal_current"])
    else:
        assert_allclose(fn(obs), [0, 0], atol=EPS)


def test_native_command_limits(base):
    """Check absolute-velocity to acceleration conversion and asymmetric braking."""
    _, env = base
    robot = DifferentialDriveRobot(env.simulator.robots[0].config)
    passage = SimpleNamespace(
        simulator=SimpleNamespace(robots=[robot], config=env.simulator.config)
    )
    # The runner converts target m/s and rad/s to accelerations. A planner
    # may request an unreachable target, so test the realised plant velocity.
    for current, command, expected in [
        ((0.0, 0.0), (1.67, 1.0), (0.1, 0.32)),
        ((1.6, 0.9), (1.67, 1.0), (1.67, 1.0)),
        ((0.8, 0.5), (0.0, -1.0), (0.55, 0.18)),
        ((0.0, 0.0), (-0.5, -1.0), (-0.1, -0.32)),
        ((-0.45, -0.9), (-0.5, -1.0), (-0.5, -1.0)),
    ]:
        robot.state.velocity = current
        action = loop._policy_command_to_env_action(env=passage, config=env.config, command=command)
        robot.apply_action(robot.parse_action(action), DT)
        assert_allclose(robot.current_speed, expected, atol=EPS)


@pytest.mark.parametrize("key", ["social_force", "socnav_sampling"])
def test_oblique_platform_wall(base, key):
    """Reduce a recorded platform approach to its nearest horizontal wall at y=1."""
    scene, env = base
    passage, obs, _, _ = _passage(env, 2.50, 0.0, 0.0, 0, people=False)
    pos = np.array([5.62101932866559, 3.5637652381306895])
    yaw = 0.6965969357033903
    passage.simulator.robot_poses = [(tuple(pos), yaw)]
    passage.map_def.obstacles[:] = [((84.0, 1.0), (0.0, 1.0))]
    obs.update(robot_position=pos, robot_heading=np.array([yaw]))
    RobotEnv._update_occupancy_grid(passage, obs, np.empty((0, 2)))
    fn = _policy(*_resolve(key, scene, 1001), scene, passage, 1001)
    error = _wall(key, fn._planner_adapter, obs, pos[1] - 1.0)
    assert -EPS <= error <= math.sqrt(2) * CELL + EPS


@pytest.mark.parametrize(
    "key", [key for key in PLANNERS if key not in ("goal", "sacadrl", "risk_dwa")]
)
def test_grid_squares_near_oblique_walls(base, key):
    """Slanted walls have no holes and protrude at most one cell diagonal.

    ORCA's probes, the CEM path cost and the hybrids' route search read these
    squares as well. Build the grid that each planner receives in an episode.
    """
    scene, _ = base
    config = build_env_config(scene, scenario_path=MATRIX)
    apply_map_runner_socnav_observation_version(config, scene, algo=PLANNERS[key]["algo"])
    grid = OccupancyGrid(config.grid_config)
    rng = np.random.default_rng(1001)
    errors = []
    for _ in range(400):
        distance, bearing, x, y = rng.uniform([0.36, -math.pi, 5, 5], [2.5, math.pi, 15, 15])
        normal, along = _axes(bearing)
        foot = np.array([x, y]) + distance * normal
        wall = (tuple(foot - 9 * along), tuple(foot + 9 * along))
        grid.generate(obstacles=[wall], pedestrians=[], robot_pose=((x, y), 0.0), ego_frame=False)
        filled = grid.to_observation()[0] > 0.5
        origin = np.asarray(grid.metadata()["origin"])[:2]
        centres = origin + (np.argwhere(filled)[:, ::-1] + 0.5) * CELL
        gaps = np.maximum(np.abs(centres) - CELL / 2, 0)
        errors.append(distance - np.min(np.linalg.norm(gaps, axis=1)))
        # Every centimetre of the wall lies in a filled square: no holes.
        points = distance * normal + np.arange(-8.995, 9, 0.01)[:, None] * along
        cols, rows = np.floor((points - origin) / CELL).astype(int).T
        assert filled[rows, cols].all()
    assert min(errors) >= -EPS
    assert max(errors) <= math.sqrt(2) * CELL + EPS


def test_sampler_and_force_call_arguments(base):
    """Protect the actual call sites as well as the geometric primitives."""
    scene, env = base
    passage, obs, ped, vel = _passage(env, 1.8, 0.1, 0.0, 1)
    sampler = _policy(*_resolve("socnav_sampling", scene, 1001), scene, passage, 1001)
    with patch.object(sampling, "_first_blocked", wraps=sampling._first_blocked) as calls:
        sampler(obs)
    assert calls.call_count > 0
    for call in calls.call_args_list:
        start, _, _, rows, radius, threshold, forecast, dt = call.args
        assert_allclose(start, obs["robot_position"])
        assert_allclose(rows, ped)
        assert_allclose([radius, threshold, dt], [P, R, DT])
        assert_allclose(forecast, np.zeros_like(vel))
    force = _policy(*_resolve("social_force", scene, 1001), scene, passage, 1001)
    adapter = force._planner_adapter
    with patch.object(
        adapter, "_compute_ped_surface_v3", wraps=adapter._compute_ped_surface_v3
    ) as calls:
        force(obs)
    assert calls.call_count == 1
    pos, speed, rows, motion, _, radius = calls.call_args.args
    assert_allclose(pos, obs["robot_position"])
    assert_allclose(speed, [0.0, 0.4], atol=EPS)
    assert_allclose(rows, ped)
    assert_allclose(motion, vel, atol=EPS)
    assert radius == pytest.approx(R)


@pytest.mark.parametrize("quantity", ["wall", "motion"])
def test_cem_proposal_inputs(base, quantity):
    """The prediction anchor also scores paths before CEM samples around its command."""
    scene, env = base
    fn = _policy(*_resolve("predictive_cem", scene, 1001), scene, env, 1001)
    for case in CASES:
        passage, obs, _, _ = _passage(env, *case, speed=0.0)
        _bind(fn, passage, 1001)
        anchor = fn._planner_adapter._predictor
        if quantity == "wall":
            actual = anchor._static_footprint_clearance(obs, np.zeros((1, 2)))
            expected = case[0] / 2 - case[1] - R
            assert actual == pytest.approx(expected, abs=0.01)
        else:
            x = anchor._rollout_robot(v=1.67, w=0.0, dt=DT, steps=1, observation=obs)[0, 0]
            # From rest, 1 m/s² for 100 ms gives 5 mm of trapezoidal travel.
            assert x == pytest.approx(0.005)


@pytest.mark.parametrize("path", ["sampler", "native", "prediction"])
def test_reversal_rollout_matches_runner(base, path):
    """An isolated velocity request, independent of which lattice points are selected."""
    from robot_sf.planner.drive_rollout import native_drive_rollout

    scene, env = base
    passage, obs, _, _ = _passage(env, 2.50, 0.0, 0.0, 0, speed=0.10, people=False)
    robot = DifferentialDriveRobot(env.simulator.robots[0].config)
    passage.simulator.robots = [robot]
    robot.state.velocity = (0.10, 0.0)
    robot.state.wheel_speeds = robot.movement._resulting_wheel_speeds(robot.current_speed)
    target = (-0.05, 0.0)
    action = loop._policy_command_to_env_action(env=passage, config=env.config, command=target)
    robot.apply_action(robot.parse_action(action), DT)
    assert_allclose(robot.current_speed, target, atol=EPS)
    expected = 0.5 * (0.1 - 0.05) * DT
    assert robot.pos[0] == pytest.approx(expected)
    if path == "native":
        # Used by CEM scoring and the social-force reverse guard.
        positions, _, velocities = native_drive_rollout(
            np.array([target]), robot.config, 0.1, 0.0, DT
        )
        assert_allclose(velocities[0], target, atol=EPS)
    elif path == "prediction":
        fn = _policy(*_resolve("prediction_planner", scene, 1001), scene, passage, 1001)
        positions = fn._planner_adapter._rollout_robot(
            v=target[0], w=0.0, dt=DT, steps=1, observation=obs
        )
    else:
        positions, _ = sampling._rollout(
            np.zeros(2),
            0.0,
            0.1,
            0.0,
            target[0],
            DT,
            DT,
            (1.0, 1.0, 1.0, 2.5),
            settings=robot.config,
        )
    x = positions[0, 0]
    assert x == pytest.approx(expected)


@pytest.mark.parametrize("key", ["prediction_planner", "predictive_cem"])
def test_empty_goal_lattice(base, key):
    """The slow forward commands remain reachable without a nearby pedestrian."""
    scene, env = base
    passage, _, _, _ = _passage(env, 2.50, 0, 0, 0, speed=0, people=False)
    fn = _policy(*_resolve(key, scene, 1001), scene, passage, 1001)
    planner = fn._planner_adapter
    anchor = getattr(planner, "_predictor", planner)
    candidates = anchor._candidate_set(future_peds=np.empty((0, 20, 2)), mask=np.zeros(0))
    straight = {v for v, w in candidates if w == 0}
    assert anchor.config.goal_tolerance == 0.20
    assert {ratio * 1.67 for ratio in (0.1, 0.2, 0.35, 0.5)} <= straight


def _observe(passage, robot, obs):
    """Return the observation after the robot moved, with a freshly drawn grid."""
    passage.simulator.robot_poses = [robot.pose]
    pos, heading = robot.pose
    speed, turn = robot.current_speed
    obs = dict(
        obs,
        robot_position=np.asarray(pos),
        robot_heading=np.array([heading]),
        robot_speed=np.array([speed, turn]),
        robot_velocity_xy=speed * _axes(heading)[0],
        robot_angular_velocity=np.array([turn]),
    )
    RobotEnv._update_occupancy_grid(passage, obs, obs["pedestrians_positions"])
    return obs


def _drive_to(base, key, distance, bearing, ticks=200):
    """Drive from rest in an empty 8 m wide room as the episode loop does.

    Returns:
        Final distance between the robot centre and the goal in metres.
    """
    scene, env = base
    passage, obs, _, _ = _passage(env, 8.0, 0, 0, 0, speed=0, people=False)
    robot = DifferentialDriveRobot(env.simulator.robots[0].config)
    start = np.array([18.0, 18.0])
    robot.reset_state((tuple(start), 0.0))
    passage.simulator.robots = [robot]
    goal = start + distance * _axes(bearing)[0]
    obs.update(goal_current=goal, goal_next_valid=np.zeros(1), goal_next=np.zeros(2))
    fn = _policy(*_resolve(key, scene, 1001), scene, passage, 1001)
    # Without this binding every reverse command is cut to zero, which the
    # episode loop never does.
    with plant_reverse_binding(robot.config):
        for _ in range(ticks):
            obs = _observe(passage, robot, obs)
            action = loop._policy_command_to_env_action(
                env=passage, config=env.config, command=fn(obs)
            )
            robot.apply_action(robot.parse_action(action), DT)
            if math.dist(robot.pos, goal) <= 0.20:
                break
    return math.dist(robot.pos, goal)


# The goal baseline and GA3C-CADRL have no stopping tolerance.
STOPPING = [key for key in PLANNERS if key not in ("goal", "sacadrl")]
STANDS_BESIDE_GOAL = pytest.mark.xfail(
    strict=True, reason="Reported property: with the goal beside it, standing wins from rest"
)


@pytest.mark.parametrize(("distance", "degrees", "ticks"), [(0.36, 0, 60), (0.8, 150, 200)])
@pytest.mark.parametrize("key", STOPPING)
def test_empty_room_reaches_the_stop_circle(base, key, distance, degrees, ticks):
    """Register entry A-53: a planner with a stopping tolerance goes on until 0.20 m.

    The short limit matters: a standing CEM can be freed by a lucky draw.
    """
    assert _drive_to(base, key, distance, math.radians(degrees), ticks) <= 0.20


@pytest.mark.parametrize(
    ("key", "distance", "degrees"),
    [
        *((key, 0.6, 90) for key in STOPPING if key != "predictive_cem"),
        # Further places where ORCA, turning backward too slowly, circled the goal.
        *((key, *at) for key in ("orca", "social_force") for at in [(0.3, 110), (0.8, 110)]),
        pytest.param("predictive_cem", 0.6, 90, marks=STANDS_BESIDE_GOAL),
        pytest.param("prediction_planner", 0.28, 115, marks=STANDS_BESIDE_GOAL),
    ],
)
def test_empty_room_goal_beside_the_robot(base, key, distance, degrees):
    """The same promise with the goal to the side, where a held command gains least."""
    assert _drive_to(base, key, distance, math.radians(degrees)) <= 0.20


@pytest.mark.parametrize("degrees", [-120, 120])
def test_orca_backing_up_is_not_standing_still(base, degrees):
    """The way goes back past a wall, 4 m to a goal 0.54 m beside it.

    Compared with its sign, a backward speed counted as standing still. The correction for a
    robot that stands then pushed it to the left on every step and it never arrived.
    """
    assert _drive_to(base, "orca", 4.0, math.radians(degrees), ticks=600) <= 0.20


@pytest.mark.parametrize("speed", [-0.5, 0.5])
def test_orca_counts_only_a_slow_robot_as_standing(speed):
    adapter = ORCAPlannerAdapter(SocNavPlannerConfig())
    direct = {"goal": np.array([5.0, 0.0]), "robot_pos": np.zeros(2), "robot_heading": 0.0}
    for value, standing in ((speed, False), (0.1 * speed, True)):
        adapter.reset()
        for _ in range(6):
            adapter._apply_commit_bias(
                preferred_velocity_world=np.array([0.5, 0.0]),
                ped_positions=np.empty((0, 2)),
                observation={},
                current_speed=value,
                **direct,
            )
        assert (adapter._stall_cycles > 0) is standing


@pytest.mark.parametrize("name", ["h20", "best_plan"])
def test_cem_comparison_decides_in_the_doorway(base, name):
    """A recorded standstill 0.347 m beside the wall of a 1.96 m doorway, goal behind.

    The search finds a permitted plan that beats standing. The release compares its first
    command held for 2 s and stands. The counter-experiment compares the plan and moves.
    """
    scene, env = base
    config = f"configs/algos/predictive_cem_release_v0_2_0_{name}.yaml"
    with patch.dict(PLANNERS["predictive_cem"], algo_config=config):
        algo, settings = _resolve("predictive_cem", scene, 1001)
    assert settings.get("execute_best_plan", False) == (name == "best_plan")
    passage, obs, _, _ = _passage(env, 1.96, 0, 0, 0, speed=0, people=False)
    robot = DifferentialDriveRobot(env.simulator.robots[0].config)
    robot.reset_state(((18.0, 18.0 + 0.98 - R - 0.347), -0.06))
    passage.simulator.robots = [robot]
    obs.update(goal_current=np.array([4.5, 17.55]), goal_next_valid=np.zeros(1))
    obs = _observe(passage, robot, obs)
    fn = _policy(algo, settings, scene, passage, 1001)
    with plant_reverse_binding(robot.config):
        commands = []
        for stream in range(3):
            fn._planner_adapter._rng = np.random.default_rng(stream)
            commands.append(fn(obs))
    moves = np.abs(commands).max(axis=1) > 1e-9
    assert moves.all() if name == "best_plan" else not moves.any()


def _held_speeds(key, fn, obs):
    """Return forward speeds tried from rest and the seconds each one is held."""
    a = fn._planner_adapter
    nobody = {"future_peds": np.empty((0, 20, 2)), "mask": np.zeros(0)}
    if key in (HYBRID, CONTINUOUS):
        state = a._extract_state(obs)
        tried = [c.linear for c in a._generate_candidates({**state, "observation": obs}, 1.67)]
        return tried, a.config.rollout_horizon
    if key == "risk_dwa":
        low, high, _, _ = a._dynamic_window(obs, 0.0, 1.67)
        tried = np.clip((*a.config.linear_candidates, low, high), low, high)
        return tried, a.config.rollout_steps * a.config.rollout_dt
    anchor = getattr(a, "_predictor", a)
    tried = [v for v, _ in anchor._candidate_set(**nobody)]
    return tried, anchor.config.predictive_horizon_steps * anchor.config.predictive_rollout_dt


@pytest.mark.parametrize(
    "key", ["risk_dwa", "prediction_planner", "predictive_cem", HYBRID, CONTINUOUS]
)
def test_slowest_held_speed_ends_nearer_to_the_goal(base, key):
    """Slowest speed times look-ahead stays below twice the stop circle.

    These five planners hold a speed over their look-ahead and score where it
    ends. A straight drive of length s from distance d ends nearer only if
    s < 2 d. The smallest d outside the stop circle is its radius.
    """
    scene, env = base
    passage, obs, _, _ = _passage(env, 8.0, 0, 0, 0, speed=0, people=False)
    obs.update(goal_current=obs["robot_position"] + [0.21, 0.0], goal_next_valid=np.zeros(1))
    fn = _policy(*_resolve(key, scene, 1001), scene, passage, 1001)
    speeds, held = _held_speeds(key, fn, obs)
    slowest = min(v for v in speeds if v > 1e-6)
    assert slowest * held < 2 * fn._planner_adapter.config.goal_tolerance


@pytest.mark.parametrize(("frozen", "difference"), [(False, 0.0), (True, 1.6)])
def test_cem_terminal_bearing_inside_goal(base, frozen, difference):
    """Two equal endpoint errors inside the stop circle require no final yaw.

    The frozen score still charges both signs of the 0.8 heading weight.
    """
    scene, env = base
    passage, obs, _, _ = _passage(env, 2.50, 0, 0, 0, speed=0.2, people=False)
    world = _frozen(passage) if frozen else passage
    fn = _policy(*_resolve("predictive_cem", scene, 1001), scene, world, 1001)
    planner = fn._planner_adapter
    pos = obs["robot_position"]
    command = (0.2, 0.0)
    sequence = np.tile(command, (20, 1))
    # The measured speed is already 0.2 m/s, so travel is exactly 0.4 m.
    costs = []
    for distance in (0.35, 0.45):
        inputs = {
            "robot_pos": pos,
            "heading": 0.0,
            "goal": pos + [distance, 0.0],
            "future": np.empty((0, 20, 2)),
            "mask": np.zeros(0),
            "observation": obs,
            "anchor_action": command,
        }
        scalar = planner._sequence_rollout(sequence, **inputs)
        batch = planner._batch_sequence_rollout(sequence[None], **inputs)
        assert batch[0] == pytest.approx(scalar)
        assert scalar < planner.config.invalid_sequence_cost
        costs.append(scalar + planner.config.goal_progress_weight * (distance - 0.05))
    assert costs[0] - costs[1] == pytest.approx(difference, abs=1e-6)


def _frozen(passage):
    """Mark the world as the scenario loader marks a verified 0.0.8 scenario."""
    world = copy(passage)
    world.config = copy(passage.config)
    world.config.sim_config = copy(passage.config.sim_config)
    world.config.sim_config.frozen_wall_distance = True
    return world


def _frozen_passage(env, **kwargs):
    """The passage with the grid drawn as in 0.0.8."""
    drawn = copy(env)
    drawn.config = copy(env.config)
    drawn.config.grid_config = copy(env.config.grid_config)
    drawn.config.grid_config.intersected_wall_cells = False
    drawn.config.grid_config.cell_centered_circles = False
    drawn.config.grid_config.pedestrian_observation_version = "v1"
    passage, obs, _, _ = _passage(drawn, 1.22, 0.10, 0.065, 0, speed=0.2, people=False)
    return _frozen(passage), obs


@pytest.mark.parametrize(
    ("key", "distance"),
    [("socnav_sampling", 0.39405219624), (HYBRID, 0.60000000894), (CONTINUOUS, 0.60000000894)],
)
def test_frozen_replay_keeps_wall_readings(base, key, distance):
    """Values recorded at 107a7f4bb. The wall is 0.51 m from the robot centre."""
    scene, env = base
    frozen, obs = _frozen_passage(env)
    a = _policy(*_resolve(key, scene, 1001), scene, frozen, 1001)._planner_adapter
    pos = obs["robot_position"]
    if key == "socnav_sampling":
        measured = sampling._ObstacleClearance(a, obs)(pos[None])[0]
    else:
        measured = a._min_obstacle_clearance(pos, obs)
    assert measured == pytest.approx(distance)


def test_frozen_replay_keeps_predictive_commands(base):
    """With nobody near, the frozen lattice has no slow samples."""
    scene, env = base
    frozen, _ = _frozen_passage(env)
    a = _policy(*_resolve("prediction_planner", scene, 1001), scene, frozen, 1001)._planner_adapter
    lattice = a._candidate_set(future_peds=np.empty((0, 20, 2)), mask=np.zeros(0))
    ratios = {round(v / 1.67, 3) for v, w in lattice if w == 0}
    assert ratios == {-0.299, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0}


def test_frozen_rebinding_drops_current_proposal_inputs(base):
    """Reuse a planner across two worlds without leaking map or drive state."""
    scene, env = base
    passage, obs, _, _ = _passage(env, 1.80, 0, 0, 0, speed=0, people=False)
    fn = _policy(*_resolve("predictive_cem", scene, 1001), scene, passage, 1001)
    anchor = fn._planner_adapter._predictor
    frozen = _frozen(passage)
    for target, travel in [(passage, 0.005), (frozen, 0.167), (passage, 0.005)]:
        _bind(fn, target, 1001)
        x = anchor._rollout_robot(v=1.67, w=0.0, dt=DT, steps=1, observation=obs)[0, 0]
        assert x == pytest.approx(travel)
        gap = anchor._static_footprint_clearance(obs, np.zeros((1, 2)))
        assert gap == pytest.approx(math.inf if target is frozen else 0.55)


@pytest.mark.parametrize("algo", ["socnav_sampling", "social_force", "orca", "prediction_planner"])
def test_wall_grid_scope(base, algo):
    """Every planner on the current plant requests crossed wall cells."""
    scene, _ = base
    config = build_env_config(scene, scenario_path=MATRIX)
    apply_map_runner_socnav_observation_version(config, scene, algo=algo)
    assert config.grid_config.intersected_wall_cells
    assert config.grid_config.pedestrian_observation_version == "v2"
    assert config.grid_config.cell_centered_circles
