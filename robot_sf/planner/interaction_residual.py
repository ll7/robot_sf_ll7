"""Experimental 0.1 s pedestrian forecasts from observable interaction vectors."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch
from torch import Tensor, nn

from robot_sf.planner.obstacle_features import (
    PREDICTIVE_EGO_FEATURE_DIM,
    PREDICTIVE_EGO_FEATURE_SCHEMA,
)

if TYPE_CHECKING:
    from robot_sf.planner.predictive_model import PredictiveModelConfig

DT = 0.1
SINGLE_FRAME = 4
TWO_FRAMES = 6


class MotionHistory:
    """Keep one observation per planner instance. Never associate by sorted row number."""

    def __init__(self) -> None:
        """Start with no associated observations."""
        self.previous: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None

    def update(self, positions: np.ndarray, velocities: np.ndarray, heading: float) -> np.ndarray:
        """Estimate acceleration in the current robot frame for uniquely matched walkers.

        Semi-implicit integration gives p_previous = p_now - dt * v_now. Compare
        in world coordinates with a small tolerance for single-precision positions.

        Returns:
            Acceleration vectors, zero for new, missing or ambiguous observations.
        """
        c, s = np.cos(heading), np.sin(heading)
        rotation = np.array([[c, -s], [s, c]])
        world_velocity = velocities @ rotation.T
        if self.previous is None:
            self.previous = positions.copy(), world_velocity, np.zeros_like(world_velocity)
            return np.zeros_like(velocities)
        old_position, old_velocity, old_acceleration = self.previous
        # MPPI scores the frame and then asks the prediction planner for an anchor.
        if np.array_equal(old_position, positions) and np.array_equal(old_velocity, world_velocity):
            return old_acceleration @ rotation
        back = positions - DT * world_velocity
        matches = np.linalg.norm(back[:, None] - old_position[None, :], axis=-1) < 1e-4
        pairs = matches & (matches.sum(0) == 1) & (matches.sum(1, keepdims=True) == 1)
        change = world_velocity - pairs @ old_velocity
        acceleration = np.where(pairs.any(1, keepdims=True), change / DT, 0.0)
        self.previous = positions.copy(), world_velocity, acceleration
        return acceleration @ rotation


def _norm(vector: Tensor) -> Tensor:
    return torch.linalg.vector_norm(vector, dim=-1, keepdim=True)


def _direction(vector: Tensor) -> Tensor:
    return vector / _norm(vector).clamp_min(1e-8)


def _encounter(offset: Tensor, relative: Tensor, radius: float) -> Tensor:
    """Weight direction at closest approach by time and clearance for closing pairs.

    Returns:
        One vector per pair, zero for diverging and distant encounters.
    """
    time = -(offset * relative).sum(-1, keepdim=True) / relative.square().sum(
        -1, keepdim=True
    ).clamp_min(1e-8)
    nearest = offset + time * relative
    clearance = (_norm(nearest) - radius).clamp_min(0)
    weight = torch.exp(-time.clamp_min(0) / 0.85 - clearance / 0.18)
    return _direction(nearest) * weight * (time > 0) * (time < 3.0)


def interaction_vectors(state: Tensor, mask: Tensor) -> Tensor:
    """Build the same local vectors for fitting and serving.

    Returns:
        Batch by walker by coordinate by feature. All padded rows are zero.
    """
    state = state.double()
    position, velocity = state[..., :2], state[..., 2:4]
    speed = _norm(velocity)
    # Discount the nominal speed prior for authored slow walkers and stops.
    drift = 1.30 - speed
    recovery = _direction(velocity) * drift * torch.exp(-((drift / 0.36) ** 4))
    relative = velocity.clone()
    relative[..., 0] -= state[..., 4]
    robot = _encounter(position, relative, 0.69)
    offset = position.unsqueeze(2) - position.unsqueeze(1)
    difference = velocity.unsqueeze(2) - velocity.unsqueeze(1)
    valid = mask[:, None, :, None]
    approaching = (_encounter(offset, difference, 0.56) * valid).sum(2)
    spacing = (_direction(offset) * torch.exp(-_norm(offset) / 0.35) * valid).sum(2)
    vectors = [recovery, robot, approaching, spacing]
    if state.shape[-1] == PREDICTIVE_EGO_FEATURE_DIM + 2:
        acceleration = state[..., -2:]
        smooth = acceleration / (1 + _norm(acceleration))
        vectors.extend([smooth, acceleration - smooth])
    return torch.stack(vectors, dim=-1) * mask[..., None, None] * (speed[..., None] > 0.02)


class InteractionResidual(nn.Module):
    """Add a fitted linear combination of interaction vectors at each lead time."""

    interaction_dt = DT
    coefficients: Tensor

    def __init__(self, config: PredictiveModelConfig, coefficients: Tensor) -> None:
        """Validate the fitted horizon and select the observation history length."""
        super().__init__()
        if (
            config.input_dim != PREDICTIVE_EGO_FEATURE_DIM
            or config.feature_schema_name != PREDICTIVE_EGO_FEATURE_SCHEMA
        ):
            raise ValueError("Interaction residual requires predictive_ego_v1")
        if (
            not isinstance(coefficients, Tensor)
            or not coefficients.is_floating_point()
            or coefficients.ndim != 2
            or coefficients.shape[0] != config.horizon_steps
            or config.horizon_steps < 1
            or coefficients.shape[1] not in {SINGLE_FRAME, TWO_FRAMES}
            or not torch.isfinite(coefficients).all()
        ):
            raise ValueError("Invalid interaction residual coefficients")
        self.config = config
        self.register_buffer("coefficients", coefficients.double())
        self.motion_history = MotionHistory() if coefficients.shape[1] == TWO_FRAMES else None

    def forward(self, state: Tensor, mask: Tensor) -> dict[str, Tensor]:
        """Return relative positions at successive leads, with padding masked."""
        width = self.config.input_dim + (2 if self.motion_history is not None else 0)
        if state.shape[-1] != width:
            raise ValueError(f"Expected {width} prepared interaction inputs")
        vectors = interaction_vectors(state, mask)
        correction = (vectors @ self.coefficients.T).transpose(-1, -2)
        time = DT * torch.arange(
            1, self.config.horizon_steps + 1, device=state.device, dtype=torch.float64
        )
        future = state[:, :, None, :2] + time[:, None] * state[:, :, None, 2:4] + correction
        return {"future_positions": future.to(state.dtype) * mask[:, :, None, None]}
