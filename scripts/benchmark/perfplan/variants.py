"""Activate experimental kernels for the current diagnostic process only."""

from contextlib import ExitStack, contextmanager
from unittest.mock import patch

MPPI_VARIANTS = (
    "numpy",
    "numba",
    "cuda",
    "numpy-numba",
    "numpy-cuda",
    "numpy-numba-path",
    "numpy-numba-path-coast",
)
VARIANTS = ("baseline", *MPPI_VARIANTS, "numpy-path", "fused-forces", "rust-force", "grid-route")


@contextmanager
def activate(variant: str):
    """Temporarily bind the requested prototype to the normal map runner."""
    with ExitStack() as stack:
        if variant in {"numpy-path", "numpy-numba-path", "numpy-numba-path-coast"}:
            from scripts.benchmark.perfplan.occupancy import vectorized_path_penalty

            stack.enter_context(
                patch(
                    "robot_sf.planner.socnav_occupancy.OccupancyAwarePlannerMixin._path_penalty",
                    vectorized_path_penalty,
                )
            )
        if variant in MPPI_VARIANTS:
            from scripts.benchmark.perfplan.geometry import VectorizedGeometryMPPI
            from scripts.benchmark.perfplan.mppi_backends import (
                BatchedCoastMPPI,
                CombinedCudaMPPI,
                CombinedNumbaMPPI,
                CudaDriveMPPI,
                NumbaDriveMPPI,
            )

            adapter = {
                "numpy": VectorizedGeometryMPPI,
                "numba": NumbaDriveMPPI,
                "cuda": CudaDriveMPPI,
                "numpy-numba": CombinedNumbaMPPI,
                "numpy-numba-path": CombinedNumbaMPPI,
                "numpy-numba-path-coast": BatchedCoastMPPI,
                "numpy-cuda": CombinedCudaMPPI,
            }[variant]
            stack.enter_context(
                patch("robot_sf.benchmark.map_runner.map_runner.PredictiveMPPIAdapter", adapter)
            )
        elif variant == "grid-route":
            from robot_sf.planner.grid_route import GridRoutePlannerAdapter
            from scripts.benchmark.perfplan.grid_route import (
                compiled_clearance_map,
                compiled_inflation,
            )

            stack.enter_context(
                patch.object(GridRoutePlannerAdapter, "_inflate_obstacles", compiled_inflation)
            )
            stack.enter_context(
                patch.object(
                    GridRoutePlannerAdapter,
                    "_compute_clearance_map",
                    staticmethod(compiled_clearance_map),
                )
            )
        elif variant in {"fused-forces", "rust-force"}:
            from scripts.benchmark.perfplan.forces import (
                fused_legacy_wall_force,
                fused_social_force,
            )

            if variant == "rust-force":
                from perfplan_rust_force import social_force as social
            else:
                social = fused_social_force
                stack.enter_context(
                    patch("pysocialforce.forces.all_obstacle_forces", fused_legacy_wall_force)
                )
            stack.enter_context(patch("pysocialforce.forces.social_force", social))
            stack.enter_context(patch("pysocialforce.forces._social_force_gil_releasing", social))
        yield
