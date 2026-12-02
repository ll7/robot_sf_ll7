"""Measure reference and opt-in kernels with reproducible, deterministic inputs."""

import argparse
import json
import statistics
import time
from collections.abc import Callable
from functools import partial

import numpy as np
from numba import njit
from pysocialforce import forces
from shapely import Polygon

from robot_sf.planner.clearance_geometry import StaticObstacleClearance
from robot_sf.planner.drive_rollout import native_drive_rollout
from robot_sf.planner.grid_route import GridRoutePlannerAdapter
from robot_sf.planner.predictive_mppi import PredictiveMPPIConfig
from robot_sf.planner.socnav_base import SocNavPlannerConfig
from robot_sf.planner.socnav_occupancy import OccupancyAwarePlannerMixin
from robot_sf.robot.differential_drive import DifferentialDriveSettings
from scripts.benchmark.perfplan import drive, geometry, grid_route, occupancy
from scripts.benchmark.perfplan.forces import fused_legacy_wall_force, fused_social_force
from scripts.benchmark.perfplan.mppi_backends import BatchedCoastMPPI, NumbaDriveMPPI

ATOL = 1e-12
RTOL = 1e-12


def timing(fn: Callable, repeats: int) -> tuple[dict, np.ndarray]:
    """Measure the first call separately from the warmed repeating batches."""
    started = time.perf_counter()
    result = np.asarray(fn())
    first = time.perf_counter() - started
    elapsed = []
    for _ in range(5):
        started = time.perf_counter()
        for _ in range(repeats):
            fn()
        elapsed.append((time.perf_counter() - started) / repeats)
    return {
        "first_call_seconds": first,
        "warm_median_seconds": statistics.median(elapsed),
        "warm_min_seconds": min(elapsed),
        "warm_max_seconds": max(elapsed),
    }, result


def compare(reference: np.ndarray, candidate: np.ndarray) -> dict:
    """Classify kernel arrays using exact bytes followed by a fixed tolerance."""
    if reference.shape != candidate.shape:
        return {"equivalence": "different", "same_shape": False}
    exact = reference.dtype == candidate.dtype and reference.tobytes() == candidate.tobytes()
    close = np.allclose(reference, candidate, rtol=RTOL, atol=ATOL)
    finite = np.isfinite(reference) & np.isfinite(candidate)
    error = np.subtract(reference[finite], candidate[finite], dtype=np.float64)
    return {
        "equivalence": "byte-identical" if exact else "within-tolerance" if close else "different",
        "max_absolute_error": float(np.max(np.abs(error), initial=0)),
    }


def experiment(methods: dict[str, Callable], repeats: int) -> dict:
    """Compare later methods to the first method and report median speedups."""
    timings = {}
    reference_time = None
    reference = None
    for name, fn in methods.items():
        result, values = timing(fn, repeats)
        if reference_time is None:
            reference_time = result["warm_median_seconds"]
            reference = values
        result.update(compare(reference, values))
        result["speedup_vs_reference"] = reference_time / result["warm_median_seconds"]
        timings[name] = result
    return timings


def clearance_fixture(count: int) -> dict[str, Callable]:
    """Provide stationary, crossing, outside and solid-interior queries."""
    obstacle = StaticObstacleClearance(
        [[(0.0, -3.0), (0.0, 4.0)], [(2.0, 2.0), (6.0, 6.0)]],
        [Polygon([(2.0, 2.0), (4.0, 2.0), (4.0, 4.0), (2.0, 4.0)])],
    )
    axis = np.linspace(-4.0, 6.0, count)
    points = np.column_stack((axis, axis[::-1]))
    previous = points.copy()
    previous[::2] += [1.5, 0.3]
    radius = 1.0

    def scalar():
        return np.array(
            [
                min(obstacle.clearance(point, radius), obstacle.clearance(point, radius, before))
                for point, before in zip(points, previous, strict=True)
            ]
        )

    return {
        "scalar": scalar,
        "numpy_geos": partial(geometry.batch_clearance, obstacle, points, previous, radius),
    }


def drive_fixture(samples: int, use_cuda: bool) -> dict[str, Callable]:
    """Use eight-step commands with steering, reverse and asymmetric terminal braking."""
    axis = np.arange(samples * 8, dtype=float).reshape(samples, 8)
    batch = np.stack((0.55 + 1.1 * np.cos(axis), np.sin(axis)), axis=-1)
    settings = DifferentialDriveSettings(max_linear_decel=0.85, limited_reverse=True)
    speed, angular_speed, dt = 0.37, 0.1, 0.1
    params, tail = drive.rollout_parameters(settings, speed, dt)

    def pack(rows):
        lengths = [len(row) for row in rows]
        return np.concatenate((lengths, np.concatenate(rows).ravel()))

    def reference():
        return pack(
            [
                np.column_stack(native_drive_rollout(commands, settings, speed, angular_speed, dt))
                for commands in batch
            ]
        )

    def compiled(integrator):
        states, lengths = integrator(batch, speed, angular_speed, dt, params, tail)
        return pack([state[:length] for state, length in zip(states, lengths, strict=True)])

    methods = {"scalar": reference, "numba": partial(compiled, drive.integrate_batch)}
    if use_cuda:
        from scripts.benchmark.perfplan.cuda_drive import integrate_cuda

        methods["cuda_including_transfers"] = partial(compiled, integrate_cuda)
    return methods


@njit(fastmath=True)
def reference_neighbour_preparation(positions, velocities, activation_threshold):
    """Time the selection and gather operations in the stock pair kernel."""
    checksum = 0.0
    for i in range(len(positions)):
        offsets = positions[i] - positions
        close = np.sum(offsets**2, axis=1) <= activation_threshold**2
        close[i] = False
        ids = np.where(close)[0]
        xy = offsets[ids]
        dv = velocities[ids] - velocities[i]
        # Consume the gathered rows so the compiler retains both arrays.
        checksum += xy.sum() + dv.sum()
    return checksum


def force_fixture(count: int, use_rust: bool, *, strided: bool = True) -> dict:
    """Generate strided float64 fast-pysf-like state arrays and wall segments."""
    axis = np.arange(count, dtype=float)
    state = np.column_stack(
        (12 * np.cos(axis), 12 * np.sin(axis * 0.7), np.sin(axis * 0.3), np.cos(axis), axis)
    )
    pos, vel = state[:, :2], state[:, 2:4]
    if not strided:
        pos, vel = np.ascontiguousarray(pos), np.ascontiguousarray(vel)
    params = (pos, vel, 20.0, 2, 3, 2.0, 0.35, True)
    walls = np.column_stack(
        (
            axis,
            np.zeros_like(axis),
            axis,
            np.full_like(axis, 15),
            np.ones_like(axis),
            np.zeros_like(axis),
        )
    )

    def wall(kernel):
        result = np.zeros_like(pos)
        kernel(result, pos, walls, -0.57)
        return result

    pair_methods = {
        "stock_numba": partial(forces.social_force, *params),
        "fused_numba": partial(fused_social_force, *params),
    }
    if use_rust:
        from perfplan_rust_force import social_force

        pair_methods["rust_pyo3"] = partial(social_force, *params)
    return {
        "pair": pair_methods,
        "wall": {
            "stock_numba": partial(wall, forces.all_obstacle_forces),
            "fused_numba": partial(wall, fused_legacy_wall_force),
        },
        "neighbour_preparation": partial(reference_neighbour_preparation, pos, vel, params[2]),
    }


def path_fixture() -> dict[str, Callable]:
    """Compare nontrivial cell values, outer boundaries and rotated robot frames."""
    planner = OccupancyAwarePlannerMixin()
    grid = (np.arange(3 * 20 * 20).reshape(3, 20, 20) % 17 / 17).astype(np.float32)
    headings = np.linspace(0.0, 2 * np.pi, 16)

    def evaluate(fn):
        result = []
        for ego in (0.0, 1.0):
            meta = {
                "origin": [-2.0, -2.0],
                "size": [4.0, 4.0],
                "resolution": [0.2],
                "use_ego_frame": [ego],
                "robot_pose": [0.1, -0.05, 0.32],
                "channel_indices": [0, 1, -1, 2],
            }
            for heading in headings:
                direction = np.array([np.cos(heading), np.sin(heading)])
                result.append(fn(planner, np.zeros(2), direction, {}, 2.8, 8, (grid, meta)))
        return np.asarray(result)

    return {
        "scalar": partial(evaluate, OccupancyAwarePlannerMixin._path_penalty),
        "numpy": partial(evaluate, occupancy.vectorized_path_penalty),
    }


def coast_fixture() -> dict[str, Callable]:
    """Reuse identical valid terminal segments for scalar and batched GEOS."""
    config = PredictiveMPPIConfig(socnav=SocNavPlannerConfig(), clearance_model="surface_v2")
    reference = NumbaDriveMPPI(config=config)
    candidate = BatchedCoastMPPI(config=config)
    obstacle = StaticObstacleClearance(
        [[(1.0, -3.0), (1.0, 4.0)]],
        [Polygon([(2.0, 0.1), (3.0, 0.1), (3.0, 2.0), (2.0, 2.0)])],
    )
    reference._static_clearance = obstacle
    candidate._static_clearance = obstacle
    horizon = 8
    axis = np.arange(128 * horizon, dtype=float).reshape(128, horizon)
    commands = np.stack((0.7 + 0.5 * np.cos(axis), np.sin(axis)), axis=-1)
    settings = DifferentialDriveSettings()
    params, tail = drive.rollout_parameters(settings, 0.5, 0.1)
    states, lengths = drive.integrate_batch(commands, 0.5, 0.3, 0.1, params, tail)
    rotation = np.array([[np.cos(0.7), -np.sin(0.7)], [np.sin(0.7), np.cos(0.7)]])
    inputs = (states, lengths, horizon, np.array([0.3, -0.2]), rotation)
    return {
        "scalar": partial(reference._coast_clearances, *inputs),
        "numpy_geos": partial(candidate._coast_clearances, *inputs),
    }


def route_fixture() -> dict:
    """Compare grid routes' two costly kernels with occupied, empty and edge cases."""
    planner = GridRoutePlannerAdapter()
    row, col = np.indices((160, 160))
    blocked = ((row % 12 < 3) & (col % 15 < 5)) | (row == 0) | (col == 159)
    empty = np.zeros_like(blocked)

    def dilate(kernel):
        return np.stack(
            [
                kernel(blocked, inflation_cells=3),
                kernel(empty, inflation_cells=3),
                kernel(blocked, inflation_cells=0),
            ]
        )

    def clearance(kernel):
        return np.stack([kernel(blocked), kernel(empty)])

    return {
        "inflation": {
            "scalar": partial(dilate, planner._inflate_obstacles),
            "compiled": partial(dilate, partial(grid_route.compiled_inflation, planner)),
        },
        "clearance": {
            "scalar": partial(clearance, planner._compute_clearance_map),
            "compiled": partial(clearance, grid_route.compiled_clearance_map),
        },
    }


def dispatcher_info(dispatcher) -> dict:
    """Read nopython and object-mode state from warmed Numba specializations."""
    return {
        "nopython_specializations": len(dispatcher.nopython_signatures),
        "objectmode_specializations": sum(
            item.objectmode for item in dispatcher.overloads.values()
        ),
    }


def main() -> None:
    """Emit the timing and numeric results as JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cuda", action="store_true")
    parser.add_argument("--rust", action="store_true")
    parser.add_argument("--repeats", type=int, default=20)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    data = {"atol": ATOL, "rtol": RTOL, "force": {}}
    data["clearance"] = experiment(clearance_fixture(128), args.repeats)
    data["drive"] = {
        count: experiment(drive_fixture(count, args.cuda), max(1, args.repeats // (count // 128)))
        for count in (128, 2048)
    }
    data["path_occupancy"] = experiment(path_fixture(), args.repeats)
    data["coast_clearance"] = experiment(coast_fixture(), args.repeats)
    data["route_grid"] = {
        label: experiment(methods, args.repeats) for label, methods in route_fixture().items()
    }

    for count in (5, 32, 128):
        fixture = force_fixture(count, args.rust)
        prep_time, _ = timing(fixture["neighbour_preparation"], args.repeats)
        data["force"][count] = {
            "pair": experiment(fixture["pair"], args.repeats),
            "wall": experiment(fixture["wall"], args.repeats),
            "neighbour_preparation_proxy": prep_time,
        }
    # The independent site in the runtime selects this dispatcher when it releases the GIL.
    forces._social_force_gil_releasing(
        *force_fixture(5, False, strided=False)["pair"]["stock_numba"].args
    )
    data["numba"] = {
        kernel.__name__: dispatcher_info(kernel)
        for kernel in (
            forces.social_force,
            forces.all_obstacle_forces,
            fused_social_force,
            fused_legacy_wall_force,
            drive.integrate_batch,
        )
    }
    data["numba"]["stock_social_force_nogil"] = dispatcher_info(forces._social_force_gil_releasing)
    print(json.dumps(data, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
