"""Check the risk model, plant rollout and map-runner binding on development inputs."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml
from scipy.stats import ncx2
from shapely.geometry import Polygon

from robot_sf.benchmark.map_runner.map_runner import build_map_policy
from robot_sf.planner import dra_mppi_corridor, dra_mppi_risk, drive_rollout
from robot_sf.planner.clearance_geometry import StaticObstacleClearance
from robot_sf.planner.dra_mppi import DRAMPPIAdapter, DRAMPPIConfig
from robot_sf.planner.drive_rollout import native_drive_rollout, native_drive_rollout_batch
from robot_sf.robot.differential_drive import DifferentialDriveSettings

_DEV_SEED = 1031


@pytest.mark.parametrize("interpret_kernel", [False, True], ids=["compiled", "python"])
def test_joint_collision_probability_integrates_each_pedestrian_first(
    monkeypatch: pytest.MonkeyPatch, interpret_kernel: bool
) -> None:
    """Two individually sub-threshold pedestrians can exceed the joint threshold."""
    integrate = dra_mppi_risk.joint_collision_probabilities
    if interpret_kernel:
        # Use the same kernels without JIT so CI can trace the executed branches.
        integrate = integrate.py_func
        for name in ("_prepare_densities", "_disk_probability"):
            monkeypatch.setattr(dra_mppi_risk, name, getattr(dra_mppi_risk, name).py_func)
    radius = 1.4
    sigma = 0.09
    means = np.array([[[1.56, 0.0]], [[0.0, -1.56]]])
    rollout = np.array([[[0.0, 0.0]], [[0.05, 0.02]], [[-0.1, 0.0]]])
    shifts = np.random.default_rng(_DEV_SEED).random((24, 1, 2))
    estimate = np.mean(
        [integrate(rollout, means, np.array([sigma]), radius, shift, 160, 125) for shift in shifts],
        axis=0,
    )
    # For a Gaussian with isotropic covariance, the scaled squared separation
    # follows a noncentral chi-square distribution with two degrees of freedom.
    noncentrality = ((rollout[:, None] - means[None, :]) ** 2).sum(axis=-1) / sigma**2
    marginal = ncx2.cdf((radius / sigma) ** 2, df=2, nc=noncentrality)
    expected = 1.0 - np.prod(1.0 - marginal, axis=1)
    assert (marginal[0] < 0.05).all()
    assert estimate[0, 0] > 0.05
    np.testing.assert_allclose(estimate, expected, atol=0.006, rtol=0.0)


def test_batched_native_drive_matches_scalar_and_brakes() -> None:
    """Batched forecasts preserve the drive's wheel integration and asymmetric braking."""
    drive = DifferentialDriveSettings(max_linear_decel=1.6, max_angular_accel=0.7)
    sequence = np.random.default_rng(_DEV_SEED).normal(0.6, 0.8, size=(5, 8, 2))
    batch = native_drive_rollout_batch(sequence, drive, 0.8, -0.24, 0.1, braking_tail=True)
    for index, controls in enumerate(sequence):
        original = native_drive_rollout(controls, drive, 0.8, -0.24, 0.1)
        for output, expected in zip(batch, original, strict=True):
            np.testing.assert_allclose(output[index, : len(expected)], expected, atol=1e-14, rtol=0)
        assert abs(batch[2][index, -1, 0]) <= 1e-9


@pytest.mark.parametrize("interpret_kernel", [False, True], ids=["compiled", "python"])
def test_batched_native_drive_brakes_from_reverse_and_pads_stopped_pose(
    monkeypatch: pytest.MonkeyPatch, interpret_kernel: bool
) -> None:
    """The reverse stop uses forward acceleration and preserves the stopped pose."""
    if interpret_kernel:
        monkeypatch.setattr(
            drive_rollout, "_native_drive_batch", drive_rollout._native_drive_batch.py_func
        )
    drive = DifferentialDriveSettings(
        max_linear_speed=1.0, allow_backwards=True, max_linear_accel=0.5, max_linear_decel=1.0
    )
    commands = np.array([[[-1.0, 0.0]], [[0.0, 0.0]]])
    positions, headings, velocities = native_drive_rollout_batch(
        commands, drive, -1.0, 0.0, 0.5, braking_tail=True
    )

    # Each braking tick gains 0.25 m/s. Average endpoint speeds give the
    # displacement per tick. The second sample starts braking one tick sooner.
    np.testing.assert_allclose(
        velocities[:, :, 0], [[-1.0, -0.75, -0.5, -0.25, 0.0], [-0.75, -0.5, -0.25, 0.0, 0.0]]
    )
    np.testing.assert_allclose(
        positions[:, :, 0],
        [[-0.5, -0.9375, -1.25, -1.4375, -1.5], [-0.4375, -0.75, -0.9375, -1, -1]],
    )
    np.testing.assert_array_equal(positions[:, :, 1], 0.0)
    np.testing.assert_array_equal(headings, 0.0)
    np.testing.assert_array_equal(velocities[:, :, 1], 0.0)


def test_batched_native_drive_rejects_missing_braking_limit() -> None:
    """Reject an incomplete drive configuration before forecasting its stopping path."""
    drive = DifferentialDriveSettings()
    drive.max_linear_decel = None
    with pytest.raises(ValueError, match="requires a linear braking deceleration limit"):
        native_drive_rollout_batch(np.zeros((1, 1, 2)), drive, 0.8, 0.0, 0.1, braking_tail=True)


def test_batched_clearance_preserves_sweep_and_signed_solid_depth() -> None:
    """Endpoints in free space can have a crossing motion segment."""
    polygon = Polygon([(2, 2), (4, 2), (4, 4), (2, 4)])
    geometry = StaticObstacleClearance([[(0, 0), (0, 5)]], [polygon])
    previous = np.array([[-1.0, 1.0], [3.0, 1.0], [6.0, 0.0], [1.0, 3.0]])
    positions = np.array([[1.0, 1.0], [3.0, 3.0], [6.0, 0.0], [5.0, 3.0]])
    clear = geometry.rollout_clearance(np.stack((previous, positions), axis=1), radius=1.0)
    np.testing.assert_allclose(clear, [-1.0, -2.0, np.sqrt(8.0) - 1.0, -1.0])


def _environment(half_width=1.3):
    walls = [[(-2.0, y), (10.0, y)] for y in (-half_width, half_width)]
    return SimpleNamespace(
        _get_static_grid_obstacles=lambda: (walls, []),
        simulator=SimpleNamespace(
            robots=[SimpleNamespace(config=DifferentialDriveSettings())],
        ),
    )


def _observation(peds=()) -> dict:
    return {
        "robot": {"position": [0.0, 0.0], "heading": [0.0], "speed": [0.0, 0.0]},
        "goal": {"current": [8.0, 0.0], "next": [0.0, 0.0]},
        "pedestrians": {"positions": peds, "count": [len(peds)], "radius": [0.4]},
        "sim": {"timestep": [0.1]},
    }


def test_registered_dra_policy_uses_risk_and_restarts_its_warm_start() -> None:
    """The first command on a clear corridor repeats after reset and yields to contact risk."""
    policy, meta = build_map_policy(
        "dra_mppi",
        {"allow_testing_algorithms": True, "random_seed": _DEV_SEED},
        robot_kinematics="differential_drive",
    )
    assert meta["canonical_algorithm"] == "dra_mppi"
    assert isinstance(vars(policy)["_planner_adapter"], DRAMPPIAdapter)
    vars(policy)["_planner_bind_env"](_environment())
    first = policy(_observation())
    assert 0 < first[0] <= 1.5
    assert abs(first[1]) <= 1.0

    vars(policy)["_planner_reset"]()
    near = policy(_observation([(1.54, 0.0)]))
    assert near[0] < first[0]
    vars(policy)["_planner_reset"]()
    assert policy(_observation()) == first


def test_dra_reset_keeps_configured_random_stream_with_an_episode_seed() -> None:
    """The planner restarts its configured samples even when given an episode seed."""
    adapter = DRAMPPIAdapter(DRAMPPIConfig(random_seed=_DEV_SEED))
    adapter.bind_env(_environment())
    observation = _observation([(2.3, 0.2)])
    first = adapter.plan(observation)
    adapter.plan(observation)

    for seed in (1001, 1002):
        adapter.reset(seed=seed)
        assert adapter.plan(observation) == first


def _corridor_policy():
    source = Path(__file__).resolve().parents[2] / "configs/algos/dra_mppi_r2.yaml"
    policy, _ = build_map_policy(
        "dra_mppi",
        yaml.safe_load(source.read_text()),
        robot_kinematics="differential_drive",
    )
    vars(policy)["_planner_bind_env"](_environment(half_width=2.2))
    return policy


@pytest.mark.parametrize("interpret_kernel", [False, True], ids=["compiled", "python"])
def test_corridor_passing_controls_offer_bounded_approaches_and_stops(
    monkeypatch: pytest.MonkeyPatch, interpret_kernel: bool
) -> None:
    """The planner can steer toward either lane and stop at several horizons."""
    sample_controls = dra_mppi_corridor.passing_controls
    if interpret_kernel:
        sample_controls = sample_controls.py_func
        for name in ("_steering_error", "_steering_target"):
            monkeypatch.setattr(dra_mppi_corridor, name, getattr(dra_mppi_corridor, name).py_func)

    left, left_yield = sample_controls(1.0, 2 * np.pi, 4, 0.1, 1.5, 0.5, 1.0)
    right, right_yield = sample_controls(-1.0, 0.0, 4, 0.1, 1.5, 0.5, 1.0)
    speeds, turns = left[:, :, 0], left[:, :, 1]
    moving = speeds > 0.0

    assert set(moving.sum(axis=1)) == {1, 2, 3, 4}
    assert not np.any(~moving[:, :-1] & moving[:, 1:])
    assert ((speeds >= 0.0) & (speeds <= 1.5)).all()
    assert (np.abs(turns) <= 0.5).all()
    assert (turns[:, 0] > 0.0).all()
    assert left_yield == 0.5
    assert right_yield == -0.5
    np.testing.assert_allclose(speeds, right[:, :, 0], atol=1e-12, rtol=0.0)
    np.testing.assert_allclose(turns, -right[:, :, 1], atol=1e-12, rtol=0.0)


def test_corridor_profile_steers_away_from_a_waiting_walker() -> None:
    """A visible walker ahead changes the early approach on either side of the aisle."""
    policy = _corridor_policy()
    for lateral in (-0.4, 0.4):
        vars(policy)["_planner_reset"]()
        speed, turn = policy(_observation([(6.5, lateral)]))
        assert speed > 0.0
        assert turn * np.sign(lateral) < -0.25


def test_corridor_profile_yields_until_a_risk_feasible_pass_returns() -> None:
    """A central oncoming walker closes every pass, while a clear lane restores motion."""
    policy = _corridor_policy()
    observation = _observation([(2.9, 0.1)])
    observation["robot"]["speed"] = [0.8, 0.0]
    observation["pedestrians"]["velocities"] = [(-1.2, 0.0)]
    speed, turn = policy(observation)
    diagnostics = vars(policy)["_planner_adapter"].diagnostics()
    assert diagnostics["all_rollouts_over_risk_steps"] == 1
    assert speed == 0.0
    assert turn < -0.25
    assert diagnostics["corridor_yield_steps"] == 1
    assert diagnostics["yield_guard_rejections"] == 0
    assert policy(_observation())[0] > 0.0


def test_corridor_braking_guard_rejects_contact_during_the_stop() -> None:
    """Initial separation alone cannot justify a steered stop with a moving walker."""
    policy = _corridor_policy()
    observation = _observation([(1.75, 0.1)])
    observation["robot"]["speed"] = [1.1, 0.0]
    observation["pedestrians"]["velocities"] = [(-1.2, 0.0)]
    assert policy(observation) == (0.0, 0.0)
    assert vars(policy)["_planner_adapter"].diagnostics()["yield_guard_rejections"] == 1


def _crossing_observation(x, pedestrian=None, velocity=None):
    observation = _observation([] if pedestrian is None else [pedestrian])
    observation["robot"]["position"] = [x, 0.0]
    observation["robot"]["speed"] = [1.4, 0.0]
    observation["goal"]["current"] = [12.0, 0.0]
    if velocity is not None:
        observation["pedestrians"]["velocities"] = [velocity]
    return observation


def _approaching_crossing_policy(*, opening=True):
    policy, _ = build_map_policy(
        "dra_mppi",
        {"allow_testing_algorithms": True, "crossing_yield": True, "random_seed": 7023},
        robot_kinematics="differential_drive",
    )
    extents = [(-3.0, 1.0), (6.2, 15.0)] if opening else [(-3.0, 15.0)]
    walls = [[(start, y), (end, y)] for start, end in extents for y in (-2.2, 2.2)]
    vars(policy)["_planner_bind_env"](
        SimpleNamespace(
            _get_static_grid_obstacles=lambda: (walls, []),
            simulator=SimpleNamespace(robots=[SimpleNamespace(config=DifferentialDriveSettings())]),
        )
    )
    policy(_crossing_observation(-0.28))
    policy(_crossing_observation(-0.14))
    return policy


def test_crossing_profile_yields_and_resumes_progress_when_the_gap_opens() -> None:
    """A close transverse walker requires yielding before entering the crossing."""
    policy = _approaching_crossing_policy()
    walker = _crossing_observation(0.0, (1.6, -1.5), (0.0, 0.9))
    assert policy(walker) == (0.0, 0.0)

    clear = _crossing_observation(0.0)
    clear["robot"]["speed"] = [0.0, 0.0]
    assert policy(clear)[0] > 0.0

    corridor = _approaching_crossing_policy(opening=False)
    assert corridor(walker)[0] > 0.0


def test_crossing_profile_uses_a_sample_that_can_brake_behind_a_walker() -> None:
    """An eligible sampled approach keeps moving when the blended command is too fast."""
    policy = _approaching_crossing_policy()
    walker = _crossing_observation(0.0, (2.8, -2.4), (0.0, 0.9))
    assert 0.0 < policy(walker)[0] < 1.2
