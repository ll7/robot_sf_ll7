"""Check that fresh processes can reuse the simulator's compiled kernels."""

import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pytest
from pysocialforce.contact import _project
from pysocialforce.forces import _cached_social_force, all_moussaid_wall_forces

from robot_sf.sensor.range_sensor import raycast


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
        (np.array([[0.0, 2.0, 4.0]]), np.empty((0, 4)), velocity),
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
        env = dict(os.environ, NUMBA_CACHE_DIR=cache_dir, NUMBA_DEBUG_CACHE="0")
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
        env = dict(os.environ, NUMBA_CACHE_DIR=cache_dir, NUMBA_DEBUG_CACHE="0")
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


@pytest.mark.parametrize("foundation_rollback", [False, True], ids=["0.0.8", "foundation-rollback"])
def test_legacy_sensor_replay_matches_after_cache_prime(foundation_rollback: bool) -> None:
    """Keep the released trajectory equal with an empty and a populated sensor cache."""
    replay = (
        "from tests.sim.test_pedestrian_robot_velocity import _legacy_release_digest; "
        f"print(_legacy_release_digest(foundation_rollback={foundation_rollback!r}))"
    )
    with TemporaryDirectory() as cache_dir:
        env = dict(
            os.environ, NUMBA_CACHE_DIR=cache_dir, NUMBA_DEBUG_CACHE="0", PYTHONHASHSEED="1001"
        )
        cold, warm = [
            subprocess.check_output(
                [sys.executable, "-c", replay], env=env, text=True, timeout=120
            ).strip()
            for _ in range(2)
        ]
    assert warm == cold


if __name__ == "__main__":
    print(json.dumps(_fixed_kernel_calls()))
