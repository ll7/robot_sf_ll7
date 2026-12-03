"""Opt-in force factories used by the narrow-opening development experiment."""

from __future__ import annotations

from dataclasses import dataclass
from math import exp, hypot, sqrt
from typing import cast

import numpy as np
from numba import njit
from pysocialforce.forces import DesiredForce, SocialForce
from pysocialforce.simulator import ForceFactory, Simulator, make_forces


@dataclass(frozen=True)
class Opening:
    """Straight opening centred at the origin with normal along x."""

    width: float
    depth: float
    wait_s: float = 3.0


class Fluctuation:
    """Isotropic uniform-disc acceleration keyed by seed and native step."""

    def __init__(self, sim: Simulator, seed: int, amplitude: float):
        """Bind the independent fluctuation stream to this simulator."""
        self.sim = sim
        self.seed = seed
        self.amplitude = amplitude

    def __call__(self) -> np.ndarray:
        """Return the same acceleration on every query of this step."""
        rng = np.random.default_rng(np.random.SeedSequence(self.seed, spawn_key=(1, self.sim.t)))
        u = rng.random((2, self.sim.peds.size()))
        angle = 2 * np.pi * u[0]
        return (
            self.amplitude
            * np.sqrt(u[1, :, None])
            * np.column_stack((np.cos(angle), np.sin(angle)))
        )


@njit(cache=True)
def _anticipation(position: np.ndarray, velocity: np.ndarray, diameter: float) -> np.ndarray:
    """Capped acceleration from the projected disc collision time."""
    result = np.zeros_like(position)
    for i in range(len(position)):
        for j in range(i):
            x, y = position[i] - position[j]
            vx, vy = velocity[i] - velocity[j]
            speed_sq = vx * vx + vy * vy
            closing = -(x * vx + y * vy)
            gap_sq = x * x + y * y - diameter * diameter
            discriminant = closing * closing - speed_sq * gap_sq
            if gap_sq <= 0 or closing <= 0 or discriminant <= 0:
                continue
            root = sqrt(discriminant)
            # Equivalent to (closing - root) / speed_sq without cancellation.
            ttc = gap_sq / (closing + root)
            if ttc > 6.0:
                continue
            tau = max(ttc, 0.1)
            strength = 1.5 * exp(-tau / 3.0) / tau**2 * (2.0 / tau + 1.0 / 3.0)
            acceleration = min(4.0, strength * diameter / root)
            fx = acceleration * (x + vx * ttc) / diameter
            fy = acceleration * (y + vy * ttc) / diameter
            result[i, 0] += fx
            result[i, 1] += fy
            result[j, 0] -= fx
            result[j, 1] -= fy
    return result


@njit(cache=True)
def _contact(position: np.ndarray, velocity: np.ndarray, diameter: float) -> np.ndarray:
    """Pairwise compression and tangential damping in acceleration units."""
    result = np.zeros_like(position)
    for i in range(len(position)):
        for j in range(i):
            x, y = position[i] - position[j]
            distance = hypot(x, y)
            overlap = diameter - distance
            if overlap <= 0:
                continue
            vx, vy = velocity[j] - velocity[i]
            if distance > 0:
                nx, ny = x / distance, y / distance
            else:
                # A coincident pair has no geometric normal. Prefer the
                # relative velocity, with a fixed axis for coincident rest.
                relative_speed = hypot(vx, vy)
                nx, ny = (
                    (vx / relative_speed, vy / relative_speed) if relative_speed else (1.0, 0.0)
                )
            tx, ty = -ny, nx
            friction = 8.0 * overlap * (vx * tx + vy * ty)
            fx = 50.0 * overlap * nx + friction * tx
            fy = 50.0 * overlap * ny + friction * ty
            result[i, 0] += fx
            result[i, 1] += fy
            result[j, 0] -= fx
            result[j, 1] -= fy
    return result


class YieldAtOpening(DesiredForce):
    """Replace the goal drive for waiting walkers using a two-way reservation."""

    def __init__(self, desired: DesiredForce, sim: Simulator, opening: Opening):
        """Bind a fresh reservation to one native trial."""
        super().__init__(desired.config, desired.peds)
        self.sim = sim
        self.opening = opening
        self.owner = 0
        self.wait_since: int | None = None
        self.step = -1
        self.waiting = np.zeros(self.peds.size(), dtype=bool)

    def _update_reservation(self, direction, progress, approaching, committed) -> None:
        if not np.any(approaching | committed):
            self.owner = 0
            self.wait_since = None
            self.waiting = np.zeros_like(approaching)
            return
        if not self.owner:
            # Give an already committed walker priority, then prefer the nearest.
            candidates = np.flatnonzero(committed if np.any(committed) else approaching)
            self.owner = int(direction[candidates[np.argmax(progress[candidates])]])
        other_waits = np.any(approaching & (direction == -self.owner))
        owner_approaches = np.any(approaching & (direction == self.owner))
        if other_waits and self.wait_since is None:
            self.wait_since = self.sim.t
        elif not other_waits:
            self.wait_since = None

        handoff_due = self.wait_since is not None and (
            (self.sim.t - self.wait_since) * self.peds.d_t >= self.opening.wait_s
            or not owner_approaches
        )
        if handoff_due and not np.any(committed):
            self.owner = -self.owner
            self.wait_since = self.sim.t if owner_approaches else None
            handoff_due = False

        positive_occupant = np.any(committed & (direction > 0))
        negative_occupant = np.any(committed & (direction < 0))
        oppose_occupant = np.where(direction > 0, negative_occupant, positive_occupant)
        self.waiting = approaching & ((direction != self.owner) | handoff_due | oppose_occupant)

    def __call__(self) -> np.ndarray:
        """Brake at a holding line, and let committed walkers clear."""
        force = super().__call__()
        x, y = self.peds.pos().T
        direction = np.sign(self.peds.goal()[:, 0])
        progress = x * direction
        edge = self.opening.depth / 2 + self.peds.agent_radius
        if self.step != self.sim.t:
            committed = (
                (direction != 0) & (np.abs(x) <= edge) & (np.abs(y) < self.opening.width / 2)
            )
            approaching = (progress < 0) & (progress >= -(edge + 2.4)) & ~committed
            if (
                self.opening.width <= 4 * self.peds.agent_radius + 0.05
                and np.any(direction > 0)
                and np.any(direction < 0)
            ):
                self._update_reservation(direction, progress, approaching, committed)
            self.step = self.sim.t
        waiting = self.waiting
        target_velocity = np.zeros((int(waiting.sum()), 2))
        remaining = -progress[waiting] - (edge + 0.8)
        target_velocity[:, 0] = direction[waiting] * np.clip(remaining / 0.5, -0.65, 1.3)
        force[waiting] = (
            (target_velocity - self.peds.vel()[waiting])
            / self.config.relaxation_time
            * self.config.factor
        )
        return force


def remedy_factory(
    *,
    seed: int,
    fluctuation: float = 0.0,
    anticipation: bool = False,
    contact: bool = False,
    opening: Opening | None = None,
) -> ForceFactory:
    """Build the force factory for an explicitly selected development profile.

    Stateful terms are keyed by the native Simulator.step clock. Construct a
    fresh simulator for each trial, and advance with step rather than step_once.
    """

    def build(context, config):
        sim = cast("Simulator", context)
        forces = make_forces(sim, config)
        peds = sim.peds
        diameter = 2 * peds.agent_radius
        if anticipation:
            index = next(i for i, force in enumerate(forces) if isinstance(force, SocialForce))
            forces[index] = lambda: _anticipation(peds.pos(), peds.vel(), diameter)
        if contact:
            forces.append(lambda: _contact(peds.pos(), peds.vel(), diameter))
        if fluctuation:
            forces.append(Fluctuation(sim, seed, fluctuation))
        if opening is not None:
            desired = forces[0]
            assert isinstance(desired, DesiredForce)
            forces[0] = YieldAtOpening(desired, sim, opening)
        return forces

    return build
