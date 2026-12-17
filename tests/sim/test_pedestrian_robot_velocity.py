"""Acceptance tests for the robot-only anticipatory force profile."""

import os
import platform
import subprocess
import sys
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest

from robot_sf.benchmark.map_runner.map_runner_env import build_env_config
from robot_sf.gym_env.environment_factory import make_robot_env
from robot_sf.gym_env.unified_config import RobotSimulationConfig
from robot_sf.ped_npc.ped_robot_force import TTC_CLEARANCE_MARGIN_M, PedRobotForce
from robot_sf.sim.sim_config import SimulationSettings
from robot_sf.training.scenario_loader import _apply_simulation_overrides, load_scenarios
from tests.sim.test_pedestrian_desired_speed import _build_simulator

POSITION_ONLY = "inverse_cubic_center_distance_v1"
WALL = "moussaid_2009_nearest_v1"
TTC = "karamouzas_2014_ttc_v1"


def _simulator(law=None, *, population=1, steering=True):
    settings = SimulationSettings(
        obstacle_force_law=WALL,
        pedestrian_seed=1001,
        population_size=population,
        stopped_robot_steering=steering,
    )
    if law is not None:
        _apply_simulation_overrides(
            RobotSimulationConfig(sim_config=settings), {"pedestrian_robot_force_law": law}
        )
    return _build_simulator(settings)


def _head_on_force(sim, distance, robot_speed):
    robot = sim.robots[0]
    robot.state.pose = ((5.0 + distance, 5.0), 0.0)
    robot.state.velocity = (robot_speed, 0.0)
    sim.pysf_sim.peds.state[0, :4] = (5.0, 5.0, 0.8, 0.0)
    sim.pysf_sim.compute_forces()
    component = next(force for force in sim.pysf_sim.forces if isinstance(force, PedRobotForce))
    return component.last_forces[0].copy()


def test_approaching_robot_triggers_avoidance_at_a_greater_distance():
    sim = _simulator()
    distances = np.linspace(8.0, 2.0, 31)
    threshold_m_s2 = 0.05

    def onset(speed):
        return next(d for d in distances if -_head_on_force(sim, d, speed)[0] >= threshold_m_s2)

    assert onset(-1.0) > onset(0.0), "approach must increase the avoidance onset distance"


def test_receding_robot_produces_less_avoidance():
    sim = _simulator()
    approaching = _head_on_force(sim, 3.0, -1.0)
    receding = _head_on_force(sim, 3.0, 1.0)
    assert np.linalg.norm(receding) < np.linalg.norm(approaching)
    np.testing.assert_array_equal(receding, [0.0, 0.0])


def test_stationary_robot_still_has_ttc_for_a_walker():
    sim = _simulator()
    # Keep the analytic comparison inside the inverse-cubic activation range.
    distance = 2.5
    closing_speed = 0.8
    radius_sum = sim.robots[0].config.radius + sim.pysf_sim.peds.agent_radius
    tau = (distance - radius_sum - TTC_CLEARANCE_MARGIN_M) / closing_speed
    # In a collinear approach, the TTC gradient magnitude is 1 / closing_speed.
    expected = 1.5 * np.exp(-tau / 3.0) * (2.0 / tau + 1.0 / 3.0) / tau**2 / closing_speed
    np.testing.assert_allclose(_head_on_force(sim, distance, 0.0), [-expected, 0], atol=1e-12)

    legacy = _simulator(POSITION_ONLY)
    np.testing.assert_allclose(
        _head_on_force(legacy, distance, 0.0), [-10.0 / distance**3, 0], atol=1e-12
    )
    assert abs(expected - 10.0 / distance**3) > 1e-3
    np.testing.assert_array_equal(_head_on_force(legacy, 3.0, 0.0), [0.0, 0.0])


@pytest.mark.parametrize(
    "selection", [{"obstacle_force_law": WALL}, {"pedestrian_robot_force_law": TTC}]
)
@pytest.mark.parametrize(
    ("field", "value"),
    [("force_multiplier", 0.0), ("activation_threshold", 2.0), ("robot_radius", 1.0)],
)
def test_ttc_scenario_rejects_inapplicable_overrides(selection, field, value):
    """Reject explicit unused overrides for both implicit and explicit TTC selection."""
    config = RobotSimulationConfig()
    with pytest.raises(ValueError, match=rf"prf_config.*{field}"):
        _apply_simulation_overrides(config, {**selection, "prf_config": {field: value}})


@pytest.mark.parametrize(
    ("field", "value"), [("force_multiplier", 0.0), ("activation_threshold", 1.0)]
)
def test_ttc_simulator_rejects_programmatic_inverse_cubic_calibration(field, value):
    """Keep direct settings construction from bypassing TTC calibration validation."""
    settings = SimulationSettings(obstacle_force_law=WALL, population_size=1, pedestrian_seed=1001)
    setattr(settings.prf_config, field, value)
    with pytest.raises(ValueError, match=field):
        _build_simulator(settings)


def test_inverse_cubic_selector_still_honors_scenario_multiplier():
    """Allow the legacy calibration when a foundation scenario selects inverse cubic."""
    settings = SimulationSettings(obstacle_force_law=WALL, population_size=1, pedestrian_seed=1001)
    _apply_simulation_overrides(
        RobotSimulationConfig(sim_config=settings),
        {"pedestrian_robot_force_law": POSITION_ONLY, "prf_config": {"force_multiplier": 0.0}},
    )
    np.testing.assert_array_equal(_head_on_force(_build_simulator(settings), 3.0, 0.0), [0, 0])


@pytest.mark.new_feature_no_base(reason="the published TTC force law is absent on main")
@pytest.mark.parametrize(
    ("ped_velocity", "goal_offset", "weight"),
    [
        ((-0.8, 0), (1, 0), 1.0),  # Robot ahead, even though the goal is behind.
        ((0, 0.8), (-1, 0), 0.5),  # Robot at the side.
        ((0.8, 0), (-1, 0), 0.0),  # Robot directly behind.
        ((0, 0), (-1, 0), 1.0),  # Stopped, goal toward the robot.
        ((0, 0), (0, 1), 0.5),  # Stopped, waypoint to the side.
        ((-0.1, 0), (1, 0), 0.0),  # Exactly at the speed threshold, use the goal.
        ((0, 0), (0, 0), 1.0),  # No heading at the current goal position.
        ((0, 0), (np.nan, np.nan), 1.0),  # No finite goal direction.
    ],
    ids=[
        "front",
        "side",
        "behind",
        "stopped-front",
        "stopped-side",
        "at-threshold",
        "at-goal",
        "missing-goal",
    ],
)
def test_ttc_weights_capped_acceleration_using_pedestrian_heading(
    ped_velocity, goal_offset, weight
):
    """Keep the incoming relative trajectory the same while varying pedestrian heading."""
    sim = _simulator()
    robot = sim.robots[0]
    peds = sim.pysf_sim.peds
    ped_position = np.array([5.0, 5.0])
    distance = peds.agent_radius + robot.config.radius + TTC_CLEARANCE_MARGIN_M + 0.01
    # A close collinear approach saturates the cap before angular weighting.
    # Convert the desired world velocity to the differential-drive forward axis.
    vx, vy = ped_velocity[0] + 1.0, ped_velocity[1]
    robot.state.pose = ((ped_position[0] - distance, ped_position[1]), float(np.arctan2(vy, vx)))
    robot.state.velocity = (float(np.hypot(vx, vy)), 0.0)
    peds.state[0, :6] = (*ped_position, *ped_velocity, *(ped_position + goal_offset))
    component = next(force for force in sim.pysf_sim.forces if isinstance(force, PedRobotForce))
    np.testing.assert_allclose(component()[0], [2.9 * weight, 0.0], atol=1e-12)


def test_ttc_keeps_full_weight_for_nonfinite_goals_after_fast_distance_compiles(tmp_path):
    """Compile both distance callers in one process with an empty Numba cache."""
    command = """
import numpy as np

from robot_sf.common.geometry import euclid_dist
from robot_sf.ped_npc.ped_robot_force import ttc_robot_force

euclid_dist((3.0, 0.0), (0.0, 0.0))
goals = np.array([[np.nan, np.nan], [np.nan, 0.0], [0.0, np.inf]])
positions = np.tile([3.0, 0.0], (len(goals), 1))
forces = np.zeros_like(positions)
ttc_robot_force(forces, positions, np.zeros_like(positions), goals, (0.0, 0.0), (0.0, 0.0), 3.0)
np.testing.assert_allclose(forces, np.tile([2.9, 0.0], (len(goals), 1)), atol=1e-12, rtol=0)
"""
    subprocess.run(
        [sys.executable, "-c", command],
        env={**os.environ, "NUMBA_CACHE_DIR": str(tmp_path)},
        check=True,
    )


@pytest.mark.new_feature_no_base(reason="the published TTC kernel is absent on the base")
@pytest.mark.parametrize("compiled", [False, True], ids=["python", "numba"])
def test_ttc_force_is_bounded_at_contact_and_zero_for_a_miss(compiled):
    """Check the same force limits in Python and in the simulation's compiled kernel."""
    from robot_sf.ped_npc.ped_robot_force import ttc_robot_force

    relative_states = np.array(
        [
            [-5.06, 0, 1, 0],  # Two seconds to entry into the avoidance radius.
            [3, 0, 0, 0],  # The bodies touch.
            [3, 0, 1, 0],  # Touching with the robot directly behind.
            [0, 0, 0, 0],  # Coincident centres have no outward direction.
            [7, 0, -1, 0],  # The collision lies outside the horizon.
            [2, 3.07, -1, 0],  # A near graze outside the avoidance radius.
            [5, 0, 1, 0],  # The bodies move apart.
            [3.07, 0, -1, 0],  # Imminent entry saturates the acceleration.
            [5, 4, -1, 0],  # The paths miss.
        ]
    )
    evaluate = ttc_robot_force if compiled else getattr(ttc_robot_force, "py_func", None)
    assert callable(evaluate)
    forces = np.zeros((len(relative_states), 2))
    positions = relative_states[:, :2]
    evaluate(forces, positions, relative_states[:, 2:], positions, (0, 0), (0, 0), 3.0)

    approach = 1.5 * np.exp(-2.0 / 3.0) * (1.0 + 1.0 / 3.0) / 4.0
    np.testing.assert_allclose(forces[:, 0], [-approach, 2.9, 0, 0, 0, 0, 0, 2.9, 0], atol=1e-12)
    np.testing.assert_array_equal(forces[:, 1], 0)


def test_robot_avoidance_preserves_wall_and_pedestrian_body_clearance():
    sim = _simulator(population=2)
    robot = sim.robots[0]
    robot.state.pose = ((5.0, 1.65), -np.pi / 2.0)
    robot.state.velocity = (1.8, 0.0)
    peds = sim.pysf_sim.peds
    # Face the approaching robot to produce a TTC impulse toward the nearby wall.
    peds.state[:, :6] = [[5, 0.30, 0, 0.11, 5, 0], [5.65, 0.30, -1, 0, 3, 0.30]]
    old = peds.pos().copy()
    force = sim.pysf_sim.compute_forces()
    component = next(force for force in sim.pysf_sim.forces if isinstance(force, PedRobotForce))
    assert component.last_forces[0, 1] < 0.0
    proposed = peds.capped_velocity(peds.vel() + peds.d_t * force, peds.max_speeds)
    assert old[0, 1] + peds.d_t * proposed[0, 1] < peds.agent_radius
    peds.step(force, sim.groups.groups_as_lists)

    # Reuse the swept-disc and wall tolerances from the foundation contact checks.
    for fraction in np.linspace(0.0, 1.0, 31):
        xy = old + fraction * (peds.pos() - old)
        assert xy[:, 1].min() >= peds.agent_radius - 1e-12
        assert np.linalg.norm(xy[0] - xy[1]) >= 2.0 * peds.agent_radius - 1e-12
        assert (
            np.linalg.norm(xy - robot.pos, axis=1).min()
            >= peds.agent_radius + robot.config.radius - 1e-12
        )


def _legacy_release_digest(*, foundation_rollback=False):
    path = Path("configs/scenarios/classic_interactions_francis2023_release_0_0_8_v1.yaml")
    row = next(row for row in load_scenarios(path) if row["name"] == "classic_group_crossing_high")
    if foundation_rollback:
        row["simulation_config"] = {
            **row["simulation_config"],
            "obstacle_force_law": WALL,
            "pedestrian_robot_force_law": POSITION_ONLY,
        }
    env = make_robot_env(build_env_config(row, scenario_path=path), seed=1001)
    digest = sha256()
    try:
        env.reset(seed=1001)
        for _ in range(16):
            action = np.array([0.5, 0.1], dtype=env.action_space.dtype)
            env.step(action)
            sim = env.simulator
            for value in (sim.pysf_sim.peds.state, sim.robot_pos, sim.last_robot_ped_forces):
                digest.update(np.asarray(value, dtype="<f8").tobytes())
    finally:
        env.close()
    return digest.hexdigest()


@pytest.mark.parametrize(
    ("foundation_rollback", "expected_digest"),
    [
        (False, "f9b0eb37a1656ec5c3b408fa1b7db494243170591a7ca75f7bbbfdb13f47738c"),
        # The foundation profile binds A = 4.5 and the 0.8 m group repulsion threshold (F-32).
        (True, "1659974410dd11b18ea24c887c05b217e1b937f22b005b5f6fce87197c5dd50e"),
    ],
    ids=["0.0.8-release", "foundation-rollback"],
)
def test_legacy_release_trajectory_is_byte_identical(foundation_rollback, expected_digest):
    """Replay the legacy force under both selectors in a fresh interpreter.

    On the reference platform the bytes must equal the pinned digest. Elsewhere two fresh
    interpreters must produce the same bytes, because the pinned value is not defined there.
    """
    command = (
        "from tests.sim.test_pedestrian_robot_velocity import _legacy_release_digest; "
        f"print(_legacy_release_digest(foundation_rollback={foundation_rollback!r}))"
    )

    def replay() -> str:
        return subprocess.check_output(
            [sys.executable, "-c", command],
            text=True,
            env={**os.environ, "PYTHONHASHSEED": "1001"},
        ).strip()

    digest = replay()
    if _digest_is_pinned(sys.platform, platform.machine()):
        assert digest == expected_digest
    else:
        assert digest == replay()


def _digest_is_pinned(system: str, machine: str) -> bool:
    """Return whether the pinned digests apply to this platform.

    The digests were recorded on Linux x86-64, the platform of the frozen campaigns. The
    pedestrian force kernels compile with ``fastmath=True`` (fast-pysf/pysocialforce/forces.py),
    so their last bits depend on the code numba emits for the CPU: on one Linux x86-64 host,
    ``NUMBA_CPU_NAME=generic`` alone changes both digests, and the macOS arm64 runners produce
    other digests that agree across Python 3.11 and 3.13.
    """
    return system == "linux" and machine in {"x86_64", "AMD64"}


@pytest.mark.parametrize(
    ("system", "machine", "pinned"),
    [("linux", "x86_64", True), ("darwin", "arm64", False), ("linux", "aarch64", False)],
)
def test_legacy_digest_is_pinned_only_on_the_reference_platform(system, machine, pinned):
    """The pinned digests bind the reference build; other platforms check run-to-run identity."""
    assert _digest_is_pinned(system, machine) is pinned
