"""Opt-in planner subclasses used only by the performance study runner."""

from collections.abc import Callable

import numpy as np

from robot_sf.planner.predictive_mppi import PredictiveMPPIAdapter
from scripts.benchmark.perfplan.drive import integrate_batch, rollout_parameters
from scripts.benchmark.perfplan.geometry import VectorizedGeometryMPPI


class NumbaDriveMPPI(PredictiveMPPIAdapter):
    """Accelerate only the physical recurrence within the candidate batch."""

    _integrator: Callable = staticmethod(integrate_batch)

    def _batch_native_rollouts(self, batch, observation, robot_pos, heading):
        robot_state, _, _ = self._predictor._socnav_fields(observation)
        _, _, speed, _ = self._extract_state(observation)
        angular = float(self._as_1d_float(robot_state.get("angular_velocity", [0.0]), pad=1)[0])
        dt = float(self.config.rollout_dt)
        params, tail = rollout_parameters(self._drive_settings, speed, dt)
        states, lengths = self._integrator(batch, speed, angular, dt, params, tail)
        horizon = batch.shape[1]
        cos_h, sin_h = np.cos(heading), np.sin(heading)
        rotation = np.array([[cos_h, -sin_h], [sin_h, cos_h]])
        # The scalar geometry and coordinate transform also used by the reference
        # arbitration path stay in the loop for terminal braking.
        rollouts = []
        for state, length in zip(states, lengths, strict=True):
            positions = np.ascontiguousarray(state[:length, :2])
            previous = robot_pos + rotation @ positions[horizon - 1]
            coast = float("inf")
            for local_point in positions[horizon:]:
                point = robot_pos + rotation @ local_point
                coast = min(coast, self._exact_obstacle_clearance(point, previous=previous))
                previous = point
            rollouts.append((positions[:horizon], state[:horizon, 2], coast))
        return rollouts


class CudaDriveMPPI(NumbaDriveMPPI):
    """Run the same numeric sub-batch on CUDA with mandatory host read-back."""

    @staticmethod
    def _integrator(sequences, speed, angular_speed, dt, params, tail):
        from scripts.benchmark.perfplan.cuda_drive import integrate_cuda

        return integrate_cuda(sequences, speed, angular_speed, dt, params, tail)


class CombinedNumbaMPPI(NumbaDriveMPPI, VectorizedGeometryMPPI):
    """Combine the CPU recurrence and vectorized geometry prototypes."""


class CombinedCudaMPPI(CudaDriveMPPI, VectorizedGeometryMPPI):
    """Combine the CUDA recurrence and vectorized geometry prototypes."""
