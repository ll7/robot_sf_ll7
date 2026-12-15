"""Regression cases for adapted ORCA at the solver and drive boundaries."""

from collections import deque
from dataclasses import replace
from math import sqrt
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from robot_sf.benchmark.camera_ready._config import _load_campaign_scenarios, load_campaign_config
from robot_sf.benchmark.camera_ready._config_types import SeedPolicy
from robot_sf.benchmark.map_runner.map_runner import _run_map_episode
from robot_sf.benchmark.map_runner_policies.map_runner_actions import policy_command_to_env_action
from robot_sf.benchmark.map_runner_policies.map_runner_policy_resolution import _build_socnav_config
from robot_sf.planner.socnav import ORCAPlannerAdapter
from robot_sf.robot.differential_drive import DifferentialDriveRobot, DifferentialDriveSettings

ROOT = Path(__file__).resolve().parents[2]


def _adapter(**overrides):
    settings = {
        "orca_velocity_conversion": "forward_only",
        "orca_drive_check": True,
        "orca_moving_buffer": 0.06,
        "orca_moving_share": 1.0,
        "orca_stationary_share": 0.5,
        "orca_time_horizon": 2.0,
        "max_linear_speed": 1.67,
        "max_angular_speed": 1.0,
    }
    return ORCAPlannerAdapter(_build_socnav_config({**settings, **overrides}))


def _scene(position=(2.0, 0.0), velocity=(0.0, -0.2)):
    return {
        "robot": {"position": [0.0, 0.0], "heading": [0.0], "speed": [0.4], "radius": [0.35]},
        "goal": {"current": [5.0, 0.0]},
        "pedestrians": {
            "count": [1],
            "positions": [position],
            "velocities": [velocity],
            "radius": [0.28],
        },
        "sim": {"timestep": [0.1]},
    }


def _drive(queue=()):
    drive = DifferentialDriveSettings(
        radius=0.35,
        max_linear_speed=1.67,
        max_linear_accel=1.0,
        max_linear_decel=2.5,
        max_angular_speed=1.0,
        max_angular_accel=3.2,
    )
    robot = DifferentialDriveRobot(drive)
    robot.apply_action((1.0, 0.0), 0.4)
    robot.state.pose = ((0.0, 0.0), 0.0)
    sim = SimpleNamespace(robots=[robot], config=SimpleNamespace(time_per_step_in_secs=0.1))
    return SimpleNamespace(
        simulator=sim,
        config=SimpleNamespace(robot_config=drive, sim_config=sim.config),
        latency_command_semantics="velocity_setpoint" if queue else "acceleration",
        _action_latency_queue=deque(queue),
        _action_latency_steps=len(queue),
    )


@pytest.mark.parametrize("native", [False, True])
def test_crossing_offset_and_cached_radius(native):
    """The cut-off circle has centre (1, -0.2) and radius 0.69 / 2 in velocity space."""
    adapter = _adapter()
    obs = _scene()
    centre = np.array([1.0, -0.2])
    normal = np.array([-3.0, 1.0]) / sqrt(10)
    expected = centre + 0.345 * normal
    if not native:
        (line,) = adapter._build_orca_lines(
            robot_pos=np.zeros(2),
            robot_heading=0.0,
            robot_velocity=np.array([0.4, 0.0]),
            ped_positions=np.array([[2.0, 0.0]]),
            ped_velocities=np.array([[0.0, -0.2]]),
            robot_radius=0.35,
            ped_radius=0.28,
            time_step=0.1,
            handle_stationary_pedestrians=True,
        )
        np.testing.assert_allclose(line.point, expected)
        return
    velocity = adapter.plan_velocity_world(obs)
    sim = adapter._rvo2_sim
    (agent,) = adapter._rvo2_ped_ids
    assert sim.getAgentRadius(agent) == pytest.approx(0.34)
    assert (velocity - expected) @ normal == pytest.approx(0.0, abs=1e-6)
    for motion, radius in [((0.0, 0.0), 0.40), ((0.0, -0.2), 0.34)]:
        adapter.plan_velocity_world(_scene(velocity=motion))
        assert adapter._rvo2_sim is sim
        assert sim.getAgentRadius(agent) == pytest.approx(radius)


def test_native_wall_and_standing_line_keep_priority_and_offsets(monkeypatch):
    """The nearer standing agent comes first in RVO2 even though it has the larger ID."""
    adapter = _adapter()
    obs = _scene()
    obs["pedestrians"].update(
        count=[2], positions=[[2.0, 0.0], [1.0, 0.5]], velocities=[[0.0, -0.2], [0.0, 0.0]]
    )
    monkeypatch.setattr(
        adapter,
        "_extract_obstacles_from_grid",
        lambda *_: (np.array([[0.0, -1.0]]), np.array([0.2])),
    )
    solved = []
    solve = adapter._solve_orca_velocity

    def capture(lines, preferred, *, num_obstacle_lines):
        solved.append((lines, num_obstacle_lines))
        return solve(lines, preferred, num_obstacle_lines=num_obstacle_lines)

    monkeypatch.setattr(adapter, "_solve_orca_velocity", capture)
    adapter.plan_velocity_world(obs)
    ((lines, walls),) = solved
    sim = adapter._rvo2_sim
    assert walls > 0 and len(lines) == walls + 2
    assert sim.getAgentAgentNeighbor(0, 0) == adapter._rvo2_ped_ids[1]
    for index, line in enumerate(lines):
        raw = np.array(sim.getAgentORCALine(0, index))
        expected = raw[:2] if index <= walls else 2 * raw[:2] - [0.4, 0.0]
        np.testing.assert_allclose(line.point, expected)
        np.testing.assert_allclose(line.direction, raw[2:])


def _turn(adapter, obs):
    return adapter._velocity_world_to_command(
        velocity_world=np.array([0.5, sqrt(3) / 2]),
        robot_pos=np.zeros(2),
        robot_heading=0.0,
        observation=obs,
    )


def test_turn_brakes_before_swept_contact_after_runner_conversion():
    """At 60 degrees the old 0.5 m/s target advances 4.5 cm into a 4 cm gap."""
    env = _drive()
    adapter = _adapter(orca_moving_buffer=0.0)
    adapter.bind_env(env)
    command = _turn(adapter, _scene((0.67, 0.01), (0.0, -0.1)))
    action = policy_command_to_env_action(env=env, config=env.config, command=command)
    robot = env.simulator.robots[0]
    robot.apply_action(action, 0.1)
    assert np.linalg.norm(np.array(robot.pos) - [0.67, 0]) >= 0.63
    assert robot.current_speed == pytest.approx(command)
    assert 0.15 - 1e-8 <= command[0] <= 0.2 and 0 < command[1] <= 0.32 + 1e-8
    assert adapter.diagnostics()["drive_infeasible"] == 0


def test_pending_command_makes_collision_unavoidable():
    """The queued translation alone crosses the contact boundary before this turn."""
    env = _drive([(0.5, 0.0)])
    adapter = _adapter(orca_moving_buffer=0.0)
    adapter.bind_env(env)
    command = _turn(adapter, _scene((0.67, 0.01), (0.0, -0.1)))
    assert list(env._action_latency_queue) == [(0.5, 0.0)]
    assert command[0] == pytest.approx(0.25)
    assert adapter.diagnostics()["drive_infeasible"] == 1


def test_unbound_brake_and_live_stationary_clearance():
    """The standing margin consumes the last 12 cm of forward clearance."""
    adapter = _adapter(orca_stationary_braking=True)
    obs = _scene((0.75, 0.0), (0.0, 0.0))
    assert _turn(adapter, obs) == (0.0, 0.0)
    assert adapter.diagnostics()["drive_infeasible"] == 1
    assert adapter.diagnostics()["drive_unchecked"] == 1
    adapter.bind_env(_drive())
    assert adapter._stationary_forward_speed_limit(np.zeros(2), 0.0, obs) == pytest.approx(0.0)


def test_foundation_reset_uses_checked_native_preset(monkeypatch):
    """Exercise campaign loading, the preset overlay, plant binding and a real runner action."""
    path = (
        ROOT
        / "configs/benchmarks/paper_experiment_matrix_v2_h600_s30_benchmark_data_v0_2_0_main.yaml"
    )
    campaign = replace(
        load_campaign_config(path), seed_policy=SeedPolicy(mode="fixed-list", seeds=(1001,))
    )
    scenario = next(
        s for s in _load_campaign_scenarios(campaign) if s["name"] == "francis2023_leave_group"
    )
    # This one-step reset probe has no campaign outcome.
    scenario["metadata"].pop("scenario_horizon", None)
    planner = next(p for p in campaign.planners if p.key == "orca")
    preset = yaml.safe_load((ROOT / "configs/algos/orca_release_v0_2_0.yaml").read_text())
    seen = []
    plan = ORCAPlannerAdapter.plan

    def capture(adapter, observation):
        command = plan(adapter, observation)
        seen.append(adapter)
        return command

    monkeypatch.setattr(ORCAPlannerAdapter, "plan", capture)
    episode = _run_map_episode(
        scenario,
        1001,
        horizon=1,
        dt=0.1,
        record_forces=False,
        snqi_weights=None,
        snqi_baseline=None,
        algo="orca",
        scenario_path=ROOT / "scoped_scenarios.json",
        algo_config_path=str(planner.algo_config_path),
    )
    (adapter,) = seen
    config = adapter.config.to_dict()
    assert config.get("orca_drive_check") is True
    # The runner owns the signed action range. The adapter owns the forward selector.
    assert episode["algorithm_metadata"]["config"]["allow_backwards"] is preset.pop(
        "allow_backwards"
    )
    assert all(config[key] == value for key, value in preset.items())
    assert config["orca_pedestrian_radius_m"] == pytest.approx(0.28)
    assert adapter._rvo2_sim is not None and not adapter._allow_fallback
    assert adapter.diagnostics()["drive_checked"] == 1
    assert adapter.diagnostics()["drive_unchecked"] == 0


def test_sweep_rejects_wall_reached_only_during_braking(monkeypatch):
    """The first step fits, but stopping from the old target needs another 5 cm."""
    adapter = _adapter()
    adapter.bind_env(_drive())
    monkeypatch.setattr(
        adapter,
        "_extract_obstacles_from_grid",
        lambda *_: (np.array([[0.61, 0.0]]), np.array([0.2])),
    )
    command = _turn(adapter, _scene())
    assert 0.15 - 1e-8 <= command[0] < 0.4
    assert adapter.diagnostics()["drive_infeasible"] == 0


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("orca_moving_buffer", -0.01),
        ("orca_moving_buffer", float("nan")),
        ("orca_moving_share", 0.75),
        ("orca_moving_share", True),
        ("orca_drive_check", "false"),
    ],
)
def test_invalid_adaptation_is_rejected(key, value):
    """Malformed settings must fail before the first command."""
    with pytest.raises(ValueError, match=key):
        _adapter(**{key: value})


def test_realized_turn_obeys_native_line_and_acceleration():
    """A speed along the current heading can violate a feasible planar velocity."""
    adapter = _adapter()
    env = _drive()
    adapter.bind_env(env)
    obs = _scene((1.45, 0.0), (0.0, -0.2))
    command = adapter.plan(obs)
    action = policy_command_to_env_action(env=env, config=env.config, command=command)
    robot = env.simulator.robots[0]
    robot.apply_action(action, 0.1)
    assert robot.current_speed == pytest.approx(command)
    assert adapter.diagnostics()["drive_infeasible"] == 0
    x, y, dx, dy = adapter._rvo2_sim.getAgentORCALine(0, 0)
    # Full responsibility doubles the native offset from (0.4, 0).
    heading = robot.pose[1]
    vx, vy = command[0] * np.array([np.cos(heading), np.sin(heading)])
    offset = dx * (vy - 2 * y) - dy * (vx - (2 * x - 0.4))
    assert offset >= -1.01e-6


def test_checked_preset_cannot_silently_fall_back(monkeypatch):
    """The diagnostic Python solver cannot supply a release command."""
    from robot_sf.planner import socnav

    adapter = ORCAPlannerAdapter(_adapter().config, allow_fallback=True)
    monkeypatch.setattr(socnav, "rvo2", None)
    with pytest.raises(RuntimeError, match="rvo2 is required"):
        adapter.plan(_scene())
