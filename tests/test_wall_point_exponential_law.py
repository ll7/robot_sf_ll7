"""The centre-distance law, paired register and released integration path."""

import subprocess
import sys
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest
from numba import njit
from pysocialforce.config import FOUNDATION_WALL_PAIRS, SimulatorConfig
from pysocialforce.forces import ObstacleForce
from pysocialforce.simulator import Simulator

from robot_sf.sim.fast_pysf_wrapper import FastPysfWrapper
from robot_sf.training.scenario_loader import build_robot_config_from_scenario, load_scenarios

REGISTERS = ["moussaid_2009_nearest_v1", "moussaid_2010_nearest_v1"]
WALL = [(-3, 3, 0, 0)]


def _sim(register, walls, points, *, contact=True):
    cfg = SimulatorConfig()
    cfg.obstacle_force_config.law_version = register
    cfg.scene_config.agent_radius = 0.28
    if contact:
        cfg.pedestrian_contact_rule = "projection_v2"
    state = [[x, y, 0, 0, x + 5, y, 0.5] for x, y in points]
    return Simulator(np.array(state), obstacles=walls, config=cfg)


@pytest.mark.parametrize(("register", "amplitude"), tuple(zip(REGISTERS, [3, 10], strict=True)))
def test_scalar_batch_and_runtime_use_one_amplitude(register, amplitude):
    points = np.array([[0, 0.1], [1, 0.28], [0, -0.1], [0, 0], [1, 1]])
    sim = _sim(register, WALL, points)
    force = next(force for force in sim.forces if isinstance(force, ObstacleForce))
    wrapper = FastPysfWrapper(sim)
    expected = np.column_stack(
        (
            np.zeros(len(points)),
            amplitude * np.exp(-abs(points[:, 1]) / 0.1) * np.sign(points[:, 1]),
        )
    )
    np.testing.assert_allclose(force(), expected, atol=1e-8, rtol=0)
    np.testing.assert_allclose(
        wrapper._compute_obstacle_forces_at_points(points), expected, atol=1e-8, rtol=0
    )
    for point, vector in zip(points, expected, strict=True):
        np.testing.assert_allclose(
            wrapper._compute_obstacle_force_at_point(point), vector, atol=1e-8, rtol=0
        )
    metadata = force.law_metadata()
    assert len(metadata["register_sha256"]) == 64
    assert metadata["parameters"]["amplitude_m_s2"] == amplitude


@pytest.mark.parametrize("register", REGISTERS)
def test_distinct_ties_ignore_duplicates_reversal_split_and_order(register):
    left = (-2, -0.5, 0, 0)
    right = (0.5, 2, 0, 0)
    points = [[-1.0, 0.28], [0, 0], [-1e-6, -0.2], [1e-6, -0.2]]
    base = _sim(register, [left, right], points)
    variant = _sim(
        register,
        [(2, 1, 0, 0), (1, 0.5, 0, 0), (-0.5, -2, 0, 0), left, right, right],
        points,
    )

    def force(sim):
        return next(force for force in sim.forces if isinstance(force, ObstacleForce))()

    before = force(base)
    np.testing.assert_allclose(force(variant), before, atol=1e-8, rtol=0)
    np.testing.assert_allclose(before[1], [0, 0], atol=1e-8, rtol=0)
    assert before[2, 0] > 0 > before[3, 0]


@pytest.mark.parametrize("register", REGISTERS)
def test_requires_native_contact_even_without_segments(register):
    with pytest.raises(ValueError, match="requires projection_v2"):
        _sim(register, [], [[0, 0]], contact=False)


def test_foundation_matrix_keeps_release_ids_and_binds_register():
    path = Path("configs/scenarios/classic_interactions_francis2023_foundation_wall_v1.yaml")
    release = load_scenarios(
        path.with_name("classic_interactions_francis2023_release_0_0_8_v1.yaml")
    )
    candidate = load_scenarios(path)
    assert len(candidate) == 48
    assert [row["name"] for row in candidate] == [row["name"] for row in release]
    assert {row["simulation_config"]["obstacle_force_law"] for row in candidate} == {REGISTERS[0]}
    for register in REGISTERS:
        row = dict(candidate[0])
        row["simulation_config"] = {**row["simulation_config"], "obstacle_force_law": register}
        config = build_robot_config_from_scenario(row, scenario_path=path).sim_config
        assert config.ped_radius == 0.28
        assert config.desired_speed_mean == 1.3
        assert config.desired_speed_std == FOUNDATION_WALL_PAIRS[register][1]


def _legacy_wall_state_digest() -> str:
    """Return the digest for all steps of the frozen release-law fixture."""
    cfg = SimulatorConfig()
    cfg.obstacle_force_config.law_version = "legacy_v1"
    cfg.social_force_config.kernel_version = "wrapped_v2"
    state = np.array([[-3, 0, 1, 0, 8, 0, 0.5], [-2, 1.0, 1, 0, 8, 1.0, 0.5]])
    sim = Simulator(state, obstacles=[(0, 0, -4, -0.5), (0, 0, 0.5, 4)], config=cfg)
    rows = [sim.peds.state.copy()]
    for _ in range(60):
        sim.step()
        rows.append(sim.peds.state.copy())
    return sha256(np.asarray(rows, dtype="<f8").tobytes()).hexdigest()


def _compile_strict_integer_square():
    @njit
    def square(value):
        return pow(value, 2)

    square(2.0)


@pytest.mark.parametrize("warm_strict_math", [False, True])
def test_frozen_legacy_wall_state_digest(warm_strict_math):
    """Replay the direct simulator fixture cold and after compiling a strict square."""
    command = (
        "from tests import test_wall_point_exponential_law as wall; "
        f"{'wall._compile_strict_integer_square(); ' if warm_strict_math else ''}"
        "print(wall._legacy_wall_state_digest())"
    )
    digest = subprocess.check_output([sys.executable, "-c", command], text=True).strip()
    assert digest == "3567ab1c9e5036e8da0884cf021cfad831490b1f42b1e89755e7d456909a0e07"


@pytest.mark.parametrize("register", REGISTERS)
def test_empty_geometry_keeps_free_walking_and_contact_active(register):
    """The native empty-scene representation produces zero wall acceleration."""
    sim = _sim(register, [], [[0, 0]])
    sim.peds.state[0, 4:6] = [30, 0]
    sim.peds.assign_desired_speeds(np.array([1.3]))
    wall = next(force for force in sim.forces if isinstance(force, ObstacleForce))
    np.testing.assert_array_equal(wall(), [[0, 0]])
    sim.step(100)
    assert sim.peds.vel()[0, 0] == pytest.approx(1.3)
    assert sim.contact_projection_fallback_count == 0
