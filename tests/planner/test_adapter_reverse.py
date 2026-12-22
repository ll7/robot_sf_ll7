"""Adapters offer the plant's reverse range only when the bound plant allows it (#10675).

Each test binds a planner to a live-shaped environment whose differential-drive
plant either allows limited reverse (cap 1.67 m/s, equal to the forward cap) or
is forward-only. The scene is the reverse probe: the goal lies directly behind
the robot with a wall at or just ahead of its front surface. With reverse
enabled, the planner must be able to command a negative speed within the cap;
with reverse disabled, it must never command one.

No pedestrian stands in the probe: the prediction planner widens its
pedestrian margin with |v| in every direction, so with a person 0.3 m in front
its own cost prefers stopping to backing away (method behaviour, reported in
the PR rather than changed here).
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from robot_sf.benchmark.map_runner.map_runner import _build_socnav_config
from robot_sf.planner.classic_planner_adapter import PlannerActionAdapter
from robot_sf.planner.predictive_cem import PredictiveCEMAdapter, build_predictive_cem_config
from robot_sf.planner.risk_dwa import RiskDWAPlannerAdapter, build_risk_dwa_config
from robot_sf.planner.socnav_base import SamplingPlannerAdapter
from robot_sf.planner.socnav_prediction import PredictionPlannerAdapter
from robot_sf.planner.socnav_social_force import SocialForcePlannerAdapter
from robot_sf.robot.differential_drive import DifferentialDriveRobot, DifferentialDriveSettings
from robot_sf.robot.reverse_drive import plant_reverse_speed

REPO = Path(__file__).resolve().parents[2]
CAP = 1.67  # Foundation 0.2.0: reverse cap equals the forward cap (author, #10675).
WALL_X = 1.1  # Front blocked: wall surface 0.1 m in front of the 1.0 m release robot body.
STEPS = 12


def _release(name: str) -> dict:
    return yaml.safe_load((REPO / "configs/algos" / name).read_text(encoding="utf-8"))


def _drive(*, reverse: bool) -> DifferentialDriveSettings:
    if reverse:
        return DifferentialDriveSettings(
            radius=1.0, max_linear_speed=CAP, limited_reverse=True, max_reverse_speed=CAP
        )
    return DifferentialDriveSettings(radius=1.0, max_linear_speed=CAP)


def _wall_segments(wall_x: float = WALL_X) -> list[tuple[tuple[float, float], tuple[float, float]]]:
    return [((wall_x, -3.0), (wall_x, 3.0))]


def _env(drive: DifferentialDriveSettings, wall_x: float = WALL_X) -> SimpleNamespace:
    segments = _wall_segments(wall_x)
    simulator = SimpleNamespace(
        robots=[SimpleNamespace(config=drive)],
        iter_obstacle_segments=lambda: list(segments),
        map_def=None,
    )
    return SimpleNamespace(
        env_config=SimpleNamespace(robot_config=drive),
        simulator=simulator,
        map_def=None,
        _get_static_grid_obstacles=lambda: (list(segments), []),
    )


def _observation(*, speed: float = 0.0, wall_x: float = WALL_X) -> dict:
    """Robot at the origin facing +x, goal 5 m behind, wall directly in front."""
    grid = np.zeros((4, 80, 80), dtype=np.float32)
    # Ego-frame grid, origin (-4, -4), 0.1 m cells: column index is x.
    column = round((wall_x + 4.0) / 0.1)
    grid[[0, 3], :, column : column + 3] = 1.0
    peds = np.zeros((0, 2), dtype=np.float32)
    return {
        "robot": {
            "position": np.array([0.0, 0.0], dtype=np.float32),
            "heading": np.array([0.0], dtype=np.float32),
            "speed": np.array([speed], dtype=np.float32),
            "angular_velocity": np.array([0.0], dtype=np.float32),
            "radius": np.array([1.0], dtype=np.float32),
        },
        "goal": {
            "current": np.array([-5.0, 0.0], dtype=np.float32),
            "next": np.array([-5.0, 0.0], dtype=np.float32),
        },
        "pedestrians": {
            "positions": peds,
            "velocities": np.zeros_like(peds),
            "radius": np.array([0.4], dtype=np.float32),
            "count": np.array([0.0], dtype=np.float32),
        },
        "map": {"size": np.array([20.0, 20.0], dtype=np.float32)},
        "sim": {"timestep": np.array([0.1], dtype=np.float32)},
        "occupancy_grid": grid,
        "occupancy_grid_meta_origin": np.array([-4.0, -4.0], dtype=np.float32),
        "occupancy_grid_meta_resolution": np.array([0.1], dtype=np.float32),
        "occupancy_grid_meta_size": np.array([8.0, 8.0], dtype=np.float32),
        "occupancy_grid_meta_use_ego_frame": np.array([1.0], dtype=np.float32),
        "occupancy_grid_meta_channel_indices": np.array([0.0, 1.0, 2.0, 3.0], dtype=np.float32),
    }


def _drive_speeds(adapter, *, reverse: bool, wall_x: float = WALL_X) -> list[float]:
    """Run the planner closed-loop on speed only (pose fixed) and return its commands.

    The pose stays fixed so the scene keeps the probe geometry; the observed
    speed follows the plant's acceleration-limited response to each command,
    which lets a dynamic-window planner widen its reachable reverse window.
    """
    drive = _drive(reverse=reverse)
    adapter.bind_env(_env(drive, wall_x))
    speed = 0.0
    commands = []
    for _ in range(STEPS):
        linear, _angular = adapter.plan(_observation(speed=speed, wall_x=wall_x))
        commands.append(float(linear))
        step = float(np.clip(linear - speed, -drive.max_linear_decel * 0.1, 0.1))
        speed = float(np.clip(speed + step, drive.min_linear_speed, drive.max_linear_speed))
    return commands


def _risk_dwa() -> RiskDWAPlannerAdapter:
    return RiskDWAPlannerAdapter(build_risk_dwa_config(_release("risk_dwa_release_v0_0_8.yaml")))


def _social_force() -> SocialForcePlannerAdapter:
    return SocialForcePlannerAdapter(
        _build_socnav_config(_release("social_force_release_v0_0_8.yaml"))
    )


def _sampling() -> SamplingPlannerAdapter:
    return SamplingPlannerAdapter(
        _build_socnav_config(_release("socnav_sampling_release_v0_0_8.yaml"))
    )


def _prediction() -> PredictionPlannerAdapter:
    cfg = _release("prediction_planner_release_v0_0_8.yaml")
    return PredictionPlannerAdapter(config=_build_socnav_config(cfg), allow_fallback=True)


class _ConstantVelocityPredictor(PredictionPlannerAdapter):
    """Prediction planner without the learned checkpoint (constant-velocity fallback)."""

    def _predict_trajectories(self, state, mask):  # type: ignore[override]
        return self._constant_velocity_prediction(state, mask)


def _cem() -> PredictiveCEMAdapter:
    cfg = build_predictive_cem_config(_release("predictive_mppi_release_v0_0_8.yaml"))
    adapter = PredictiveCEMAdapter(cfg, allow_fallback=True)
    predictor = _ConstantVelocityPredictor(config=cfg.socnav, allow_fallback=True)
    adapter._predictor = predictor
    return adapter


PLANNERS = {
    "risk_dwa": _risk_dwa,
    "social_force": _social_force,
    "socnav_sampling": _sampling,
    "prediction_planner": _prediction,
    "predictive_mppi": _cem,
}


def test_plant_reverse_speed_reads_the_bound_plant() -> None:
    assert plant_reverse_speed(_drive(reverse=True)) == pytest.approx(CAP)
    assert plant_reverse_speed(_drive(reverse=False)) == 0.0
    assert plant_reverse_speed(DifferentialDriveSettings(allow_backwards=True)) == 2.0
    assert plant_reverse_speed(None) == 0.0


@pytest.mark.parametrize("planner", sorted(PLANNERS))
def test_reverse_enabled_planner_can_back_away_within_cap(planner: str) -> None:
    # A slow turning arc fits in 10 cm. For the sampler, make any initial
    # forward displacement violate the body clearance, in both map and grid.
    wall_x = _drive(reverse=True).radius if planner == "socnav_sampling" else WALL_X
    commands = _drive_speeds(PLANNERS[planner](), reverse=True, wall_x=wall_x)
    assert min(commands) < 0.0, commands
    assert min(commands) >= -CAP - 1e-9


def test_sampler_keeps_forward_tie_when_the_turn_fits() -> None:
    """The original 10 cm gap fits a slow turn even throughout its full horizon."""
    adapter = _sampling()
    commands = _drive_speeds(adapter, reverse=True)
    gap = WALL_X - _drive(reverse=True).radius
    assert all(0 < speed * adapter.config.sampling_horizon_s < gap for speed in commands)


@pytest.mark.parametrize("rear_wall", [True, False], ids=["rear-wall", "clear-rear"])
def test_social_force_reverse_respects_rear_clearance(rear_wall: bool) -> None:
    """A pedestrian ahead can induce backing only while the rear path has room."""
    dt = 0.1
    wall_x = -WALL_X
    drive = _drive(reverse=True)
    robot = DifferentialDriveRobot(drive)
    action_adapter = PlannerActionAdapter(robot, robot.action_space, dt)
    adapter = _social_force()
    adapter.bind_env(SimpleNamespace(env_config=SimpleNamespace(robot_config=drive)))

    observation = _observation()
    observation["pedestrians"].update(
        positions=np.array([[1.42, 0.0]]), velocities=np.zeros((1, 2)), count=np.array([1.0])
    )
    observation["occupancy_grid_meta_use_ego_frame"] = np.array([0.0])
    grid = observation["occupancy_grid"]
    grid.fill(0.0)
    if rear_wall:
        # World-frame wall occupies cells up to x = -1.1 throughout the rollout.
        column = round((wall_x + 4.0) / 0.1)
        grid[[0, 3], :, column - 3 : column] = 1.0

    clearances = []
    speeds = []
    for _ in range(STEPS):
        position, heading = robot.pose
        linear, angular = robot.current_speed
        observation["robot"].update(
            position=np.array(position),
            heading=np.array([heading]),
            speed=np.array([linear]),
            angular_velocity=np.array([angular]),
        )
        command = adapter.plan(observation)
        robot.apply_action(action_adapter.from_velocity_command(command), dt)
        clearances.append(robot.pos[0] - drive.radius - wall_x)
        speeds.append(robot.current_speed[0])

    if rear_wall:
        assert min(clearances) > 0.0, clearances
    else:
        assert min(speeds) < 0.0, speeds


@pytest.mark.parametrize("planner", sorted(PLANNERS))
def test_reverse_disabled_planner_never_commands_negative_speed(planner: str) -> None:
    commands = _drive_speeds(PLANNERS[planner](), reverse=False)
    assert min(commands) >= 0.0, commands


@pytest.mark.parametrize("planner", sorted(PLANNERS))
def test_reverse_aware_adapter_suppresses_the_unsupported_warning(planner: str) -> None:
    assert getattr(PLANNERS[planner](), "reverse_aware", False) is True


def test_sampling_offers_no_reverse_sample_toward_a_heading_ahead() -> None:
    """Backing toward a target ahead is a brake-and-turn the speed term misprices."""
    from robot_sf.planner.socnav_sampling_v2 import _heading_motions

    ahead = _heading_motions(0.2, 0.0, 1.0, CAP, (1.0, 0.5, 0.0))
    behind = _heading_motions(np.pi, 0.0, 1.0, CAP, (1.0, 0.5, 0.0))
    assert [m[3] for m in ahead] == [1.0, 1.0, 1.0]
    assert [m[3] for m in behind] == [1.0, 1.0, 1.0, -1.0, -1.0]
    assert all(m[2] > 0.0 for m in behind if m[3] < 0.0)


def test_sampling_reverse_latch_ignores_single_step_dither() -> None:
    """Reverse must win three consecutive steps to start and lose three to stop."""
    from robot_sf.planner.socnav_sampling_v2 import _latched_best

    adapter = SamplingPlannerAdapter()
    forward, reverse = {"cost": 0.5, "direction": 1.0}, {"cost": 0.1, "direction": -1.0}
    worse = {"cost": 0.9, "direction": -1.0}
    picks = [_latched_best(adapter, forward, r)["direction"] for r in [reverse, worse] * 4]
    assert picks == [1.0] * 8
    picks = [_latched_best(adapter, forward, reverse)["direction"] for _ in range(4)]
    assert picks == [1.0, 1.0, -1.0, -1.0]
    picks = [_latched_best(adapter, forward, worse)["direction"] for _ in range(3)]
    assert picks == [-1.0, -1.0, 1.0]
    adapter.reset()
    assert _latched_best(adapter, forward, reverse)["direction"] == 1.0
    assert _latched_best(adapter, forward, None) is forward
