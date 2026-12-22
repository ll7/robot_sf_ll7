"""Check that fresh processes can reuse the simulator's compiled kernels."""

import json
import os
import platform
import subprocess
import sys
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pytest
from pysocialforce.contact import _project
from pysocialforce.forces import _cached_social_force, all_moussaid_wall_forces

from robot_sf.sensor.range_sensor import raycast

DISK_CACHE_SWITCH = "ROBOT_SF_NUMBA_DISK_CACHE"
# Base 301aaa748 (no disk cache) produced these 16-step rollouts on the reference platform.
FOUNDATION_ENV_BASE_DIGEST = "083cc18af484c9f4cac917f20810c711ef5f2bd9090616331868f47cd5b353b9"
FOUNDATION_SIMULATOR_BASE_DIGEST = (
    "c626b68a667b9ad7ac47569d8c7a274075556b40bd15ac2f78ab232d1080495b"
)


def _cache_env(cache_dir: str, *, disk_cache: bool) -> dict[str, str]:
    """Return a subprocess environment with a private Numba cache directory.

    Returns:
        Environment with the disk-cache switch set or removed.
    """
    env = dict(os.environ, NUMBA_CACHE_DIR=cache_dir, NUMBA_DEBUG_CACHE="0", PYTHONHASHSEED="1001")
    env.pop(DISK_CACHE_SWITCH, None)
    if disk_cache:
        env[DISK_CACHE_SWITCH] = "1"
    return env


def _fixed_kernel_calls() -> dict:
    """Run fixed force, contact and sensor inputs.

    Returns:
        Kernel outputs and the number of disk cache hits for each kernel.
    """
    positions = np.array([[0.0, 0.0], [1.0, 0.0]])
    velocity = np.zeros_like(positions)
    walls = np.array([[2.0, -1.0, 2.0, 1.0, 0.0, 0.0]])
    force = _cached_social_force(positions, velocity, 2.0, 2, 3, 2.0, 0.35, True)
    wall_force = np.zeros_like(positions)
    evaluated = all_moussaid_wall_forces(wall_force, positions, walls, 2.0)

    proposal = np.array([[0.5, 0.0], [-0.5, 0.0]])
    status = _project(
        positions,
        proposal,
        np.ones(2),
        walls,
        0.25,
        0.125,
        np.zeros(2, dtype=bool),
        (np.empty((3, 2), dtype=np.int64), np.empty((3, 2)), np.empty(3), np.zeros((2, 3))),
        3,
        (np.array([[0, 1]]), np.arange(2)),
        (np.array([[0.0, 2.0, 4.0]]), np.empty((0, 4)), velocity, np.zeros(2)),
    )
    ranges = raycast(
        (0.0, 0.0),
        walls[:, :4],
        8.0,
        np.empty((0, 2)),
        0.25,
        np.array([0.0]),
        enemy_pos=None,
        enemy_radius=0.0,
        other_robot_circles=None,
    )
    kernels = (_cached_social_force, all_moussaid_wall_forces, _project, raycast)
    return {
        "outputs": {
            "contact_status": status,
            "velocity": proposal.tolist(),
            "ranges": ranges.tolist(),
            "social_force": force.tobytes().hex(),
            "wall_evaluated": evaluated,
            "wall_force": wall_force.tobytes().hex(),
        },
        "hits": {kernel.__name__: sum(kernel.stats.cache_hits.values()) for kernel in kernels},
    }


def test_simulation_kernels_reuse_disk_cache() -> None:
    """Cold and fresh cache-hit processes produce the same force, contact and range outputs."""
    command = [sys.executable, str(Path(__file__).resolve())]
    with TemporaryDirectory() as cache_dir:
        env = _cache_env(cache_dir, disk_cache=True)
        cold, warm = [
            json.loads(subprocess.check_output(command, env=env, text=True, timeout=120))
            for _ in range(2)
        ]

    assert warm["outputs"] == cold["outputs"]
    assert warm["outputs"]["ranges"] == [2.0]
    assert warm["outputs"]["contact_status"] == [False, 0]
    assert warm["outputs"]["velocity"] == [[0.5, 0.0], [-0.5, 0.0]]
    assert cold["hits"] == dict.fromkeys(cold["hits"], 0)
    assert warm["hits"] == dict.fromkeys(cold["hits"], 1)


@pytest.mark.parametrize(
    "prime",
    [
        "from pysocialforce.forces import normalize; normalize(np.array([[11., 0.], [10., 0.]]))",
        "from pysocialforce.config import SimulatorConfig; "
        "from pysocialforce.forces import social_force; "
        "cfg = SimulatorConfig().social_force_config; "
        "state = np.array([[-3, 0, 1, 0, 8, 0, .5], [-2, 1., 1, 0, 8, 1., .5]]); "
        "social_force(state[:, :2], state[:, 2:4], cfg.activation_threshold, cfg.n, "
        "cfg.n_prime, cfg.lambda_importance, cfg.gamma, True)",
    ],
    ids=["normalization-only", "direct-social-force"],
)
def test_legacy_replay_preserves_rounding_after_partial_cache_prime(prime: str) -> None:
    """Preserve the frozen wall replay after other processes have run force kernels."""
    with TemporaryDirectory() as cache_dir:
        env = _cache_env(cache_dir, disk_cache=True)
        subprocess.run(
            [sys.executable, "-c", f"import numpy as np; {prime}"],
            env=env,
            check=True,
            timeout=120,
        )
        replay = (
            "from tests.test_wall_point_exponential_law import _legacy_wall_state_digest; "
            "print(_legacy_wall_state_digest())"
        )
        digest = subprocess.check_output(
            [sys.executable, "-c", replay], env=env, text=True, timeout=120
        ).strip()
    assert digest == "3567ab1c9e5036e8da0884cf021cfad831490b1f42b1e89755e7d456909a0e07"


@pytest.mark.parametrize(
    ("foundation_rollback", "expected_digest"),
    [
        (False, "f9b0eb37a1656ec5c3b408fa1b7db494243170591a7ca75f7bbbfdb13f47738c"),
        (True, "1659974410dd11b18ea24c887c05b217e1b937f22b005b5f6fce87197c5dd50e"),
    ],
    ids=["0.0.8", "foundation-rollback"],
)
def test_legacy_sensor_replay_matches_after_cache_prime(
    foundation_rollback: bool, expected_digest: str
) -> None:
    """Keep the released trajectory equal with an empty and a populated sensor cache.

    On the reference platform both runs must equal the digests pinned in
    ``test_legacy_release_trajectory_is_byte_identical``.
    """
    from tests.sim.test_pedestrian_robot_velocity import _digest_is_pinned

    replay = (
        "from tests.sim.test_pedestrian_robot_velocity import _legacy_release_digest; "
        f"print(_legacy_release_digest(foundation_rollback={foundation_rollback!r}))"
    )
    with TemporaryDirectory() as cache_dir:
        env = _cache_env(cache_dir, disk_cache=True)
        cold, warm = [
            subprocess.check_output(
                [sys.executable, "-c", replay], env=env, text=True, timeout=120
            ).strip()
            for _ in range(2)
        ]
    assert warm == cold
    if _digest_is_pinned(sys.platform, platform.machine()):
        assert cold == expected_digest


def _foundation_env_digest(steps: int = 16) -> str:
    """Roll out the 0.2.0 benchmark environment with SocNav observations and the grid.

    Returns:
        SHA-256 of the pedestrian states after each step.
    """
    from robot_sf.benchmark.map_runner.map_runner_env import build_env_config
    from robot_sf.gym_env.environment_factory import make_robot_env
    from robot_sf.training.scenario_loader import load_scenarios

    path = Path("configs/scenarios/classic_interactions_francis2023_release_v0_2_0.yaml")
    row = next(row for row in load_scenarios(path) if row["name"] == "classic_group_crossing_high")
    config = build_env_config(row, scenario_path=path)
    assert not config.sim_config.frozen_wall_distance
    env = make_robot_env(config, seed=1001)
    rng = np.random.default_rng(1001)
    digest = sha256()
    try:
        env.reset(seed=1001)
        for _ in range(steps):
            env.step(rng.uniform(-0.2, 0.2, 2).astype(env.action_space.dtype))
            digest.update(np.asarray(env.simulator.pysf_sim.peds.state, dtype="<f8").tobytes())
    finally:
        env.close()
    return digest.hexdigest()


def _foundation_simulator_digest(steps: int = 16) -> str:
    """Roll out a direct pedestrian simulation with the 0.2.0 wall law.

    Returns:
        SHA-256 of the pedestrian states after each step.
    """
    from pysocialforce import Simulator
    from pysocialforce.config import FOUNDATION_PED_RADIUS_M, SimulatorConfig

    config = SimulatorConfig()
    config.obstacle_force_config.law_version = "moussaid_2009_nearest_v1"
    config.pedestrian_contact_rule = "projection_v2"
    config.scene_config.agent_radius = FOUNDATION_PED_RADIUS_M
    rng = np.random.default_rng(1001)
    state = np.zeros((12, 7))
    grid_x, grid_y = np.meshgrid(np.arange(4) * 2.0, np.arange(3) * 2.0)
    state[:, 0], state[:, 1] = grid_x.ravel(), grid_y.ravel()
    state[:, 2:4] = rng.uniform(-0.5, 0.5, (12, 2))
    state[:, 4:6] = rng.uniform(0, 8, (12, 2))
    state[:, 6] = 0.5
    walls = [(-1.0, 9.0, -1.0, -1.0), (9.0, 9.0, -1.0, 9.0)]
    sim = Simulator(state=state, obstacles=walls, config=config)
    digest = sha256()
    for _ in range(steps):
        sim.step_once()
        digest.update(np.asarray(sim.peds.state, dtype="<f8").tobytes())
    return digest.hexdigest()


def _rollout(name: str, cache_dir: str, *, disk_cache: bool) -> str:
    """Run one rollout helper in a fresh interpreter.

    Returns:
        The helper's digest.
    """
    command = f"from tests.test_numba_kernel_cache import {name}; print({name}())"
    return subprocess.check_output(
        [sys.executable, "-c", command],
        env=_cache_env(cache_dir, disk_cache=disk_cache),
        text=True,
        timeout=300,
    ).strip()


def _assert_base_digests(env_digest: str, simulator_digest: str) -> None:
    from tests.sim.test_pedestrian_robot_velocity import _digest_is_pinned

    if _digest_is_pinned(sys.platform, platform.machine()):
        assert env_digest == FOUNDATION_ENV_BASE_DIGEST
        assert simulator_digest == FOUNDATION_SIMULATOR_BASE_DIGEST


def test_default_runs_share_no_compiled_kernels_between_workflows() -> None:
    """Without the switch, 0.2.0 rollouts keep base bytes whatever ran before them.

    The benchmark environment and a direct simulation compile the force kernels in different
    orders, and compiled rounding depends on that order. Neither may write simulation kernels
    to the shared cache, so each one reproduces its own bytes after the other has run.
    """
    with TemporaryDirectory() as shared:
        env_first = _rollout("_foundation_env_digest", shared, disk_cache=False)
        simulator_after_env = _rollout("_foundation_simulator_digest", shared, disk_cache=False)
        env_after_simulator = _rollout("_foundation_env_digest", shared, disk_cache=False)
        written = sorted(path.name for path in Path(shared).rglob("*.nbi"))

    assert env_after_simulator == env_first
    _assert_base_digests(env_first, simulator_after_env)
    # Only the kernel that the base already cached may appear.
    assert all(name.startswith("ped_robot_force.ttc_robot_force-") for name in written)


@pytest.mark.parametrize(
    "helper",
    ["_foundation_env_digest", "_foundation_simulator_digest"],
    ids=["benchmark-environment", "direct-simulator"],
)
def test_opt_in_cache_reproduces_its_own_workflow(helper: str) -> None:
    """With the switch, a workflow reading its own cache reproduces its empty-cache bytes."""
    with TemporaryDirectory() as private:
        cold = _rollout(helper, private, disk_cache=True)
        warm = _rollout(helper, private, disk_cache=True)
    assert warm == cold
    if helper == "_foundation_env_digest":
        _assert_base_digests(cold, FOUNDATION_SIMULATOR_BASE_DIGEST)
    else:
        _assert_base_digests(FOUNDATION_ENV_BASE_DIGEST, cold)


if __name__ == "__main__":
    print(json.dumps(_fixed_kernel_calls()))
