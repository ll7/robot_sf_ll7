"""Opt-in planner subclasses used only by the performance study runner."""

from collections.abc import Callable

import numpy as np

from robot_sf.planner.predictive_mppi import PredictiveMPPIAdapter
from scripts.benchmark.perfplan.drive import integrate_batch, rollout_parameters
from scripts.benchmark.perfplan.geometry import VectorizedGeometryMPPI, batch_clearance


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
        coast_clearances = self._coast_clearances(states, lengths, horizon, robot_pos, rotation)
        return [
            (np.ascontiguousarray(state[:horizon, :2]), state[:horizon, 2], float(coast))
            for state, coast in zip(states, coast_clearances, strict=True)
        ]

    def _coast_clearances(self, states, lengths, horizon, robot_pos, rotation):
        coast_clearances = np.full(len(states), np.inf)
        for sample, (state, length) in enumerate(zip(states, lengths, strict=True)):
            positions = np.ascontiguousarray(state[:length, :2])
            previous = robot_pos + rotation @ positions[horizon - 1]
            for local_point in positions[horizon:]:
                point = robot_pos + rotation @ local_point
                coast_clearances[sample] = min(
                    coast_clearances[sample],
                    self._exact_obstacle_clearance(point, previous=previous),
                )
                previous = point
        return coast_clearances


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


class BatchedCoastMPPI(CombinedNumbaMPPI):
    """Batch static clearance over all valid terminal braking segments."""

    def _coast_clearances(self, states, lengths, horizon, robot_pos, rotation):
        coast_clearances = np.full(len(states), np.inf)
        terminal_steps = np.arange(horizon, states.shape[1])
        samples, columns = np.nonzero(terminal_steps < lengths[:, None])
        if not len(samples):
            return coast_clearances
        steps = terminal_steps[columns]
        endpoints = np.stack((states[samples, steps - 1, :2], states[samples, steps, :2]), axis=1)
        world = robot_pos + (rotation @ endpoints[..., None])[..., 0]
        distances = batch_clearance(
            self._static_clearance,
            world[:, 1],
            world[:, 0],
            float(self.config.socnav.predictive_robot_radius),
            include_endpoint=False,
        )
        np.minimum.at(coast_clearances, samples, distances)
        return coast_clearances
