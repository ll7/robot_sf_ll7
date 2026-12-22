"""Position-based and anticipatory robot forces for pedestrian Social Force simulations."""

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from math import exp, hypot, isclose, isfinite, sqrt
from typing import cast

import numba
import numba.extending
import numpy as np
from pysocialforce.contact import RULE as CONTACT_RULE
from pysocialforce.contact import STOPPED_ROBOT_BRAKING_RULE
from pysocialforce.scene import PedState

from robot_sf.common.geometry import euclid_dist
from robot_sf.common.robot_defaults import DEFAULT_ROBOT_RADIUS
from robot_sf.common.types import Vec2D

POSITION_ONLY_ROBOT_FORCE = "inverse_cubic_center_distance_v1"
TTC_ROBOT_FORCE = "karamouzas_2014_ttc_v1"
TTC_ENERGY_SCALE = 1.5
TTC_DECAY_TIME_S = 3.0
TTC_HORIZON_S = 3.0
TTC_MAX_ACCELERATION_M_S2 = 2.9
TTC_CLEARANCE_MARGIN_M = 0.06
STOPPED_ROBOT_MAX_DECELERATION_M_S2 = 2.5
#: Robot speed (m/s) below which the whole system treats the robot as at rest: pedestrians brake
#: for it as for a fixed disc, and contact attribution calls a contact with it passive.
ROBOT_REST_SPEED_M_S = 0.05
TTC_HEADING_SPEED_THRESHOLD_M_S = 0.1
TTC_REAR_WEIGHT = 0.0
TTC_PAPER = "https://doi.org/10.1103/PhysRevLett.113.238701"
TTC_SUPPLEMENT = "https://arxiv.org/pdf/1412.1082#page=10"
TTC_IMPLEMENTATION_TALK = (
    "https://media.gdcvault.com/gdc2015/presentations/Karamouzas_Ioannis_"
    "ForceBasedAnticipatory.pdf#page=21"
)


def ttc_robot_force_register() -> dict:
    """Return the parameters and provenance for the robot TTC profile."""
    return {
        "energy_scale": TTC_ENERGY_SCALE,
        "energy_exponent": -2,
        "decay_time_s": TTC_DECAY_TIME_S,
        "horizon_s": TTC_HORIZON_S,
        "max_acceleration_m_s2": TTC_MAX_ACCELERATION_M_S2,
        "clearance_margin_m": TTC_CLEARANCE_MARGIN_M,
        "stopped_robot_contact_rule": CONTACT_RULE,
        "stopped_robot_braking_rule": STOPPED_ROBOT_BRAKING_RULE,
        "stopped_robot_max_deceleration_m_s2": STOPPED_ROBOT_MAX_DECELERATION_M_S2,
        "robot_rest_speed_m_s": ROBOT_REST_SPEED_M_S,
        "robot_rest_speed_source": (
            "Same speed at which contact attribution calls the robot at rest; pedestrians may "
            "brake for a robot slower than this as for a standing one."
        ),
        "stopped_robot_max_deceleration_source": (
            "Parisi, Negri and Bruno (2016), Experimental characterization of collision "
            "avoidance in pedestrian dynamics, Table II, https://doi.org/10.1103/PhysRevE.94.022318. "
            "The mean magnitude of measured abrupt stopping deceleration sets the model cap."
        ),
        "paper": TTC_PAPER,
        "supplement": TTC_SUPPLEMENT,
        "horizon_source": TTC_IMPLEMENTATION_TALK,
        "cap_source": (
            "30 s head-on clearance sweep at the 0.1 s foundation step. Exceeds the "
            "nominal goal acceleration (1.30 m/s / 0.5 s, DesiredForceConfig.relaxation_time)."
        ),
        "clearance_margin_source": (
            "30 s head-on and tangent clearance probes at the 0.1 s foundation step."
        ),
        "heading_weight": {
            "lambda": TTC_REAR_WEIGHT,
            "speed_threshold_m_s": TTC_HEADING_SPEED_THRESHOLD_M_S,
            "rule": (
                "After the cap, use velocity above the speed threshold, otherwise the "
                "current goal direction or full weight if no goal direction is defined"
            ),
            "source": (
                "Helbing & Johansson (2009), Eqs. 10–11, https://arxiv.org/abs/1309.1609; "
                "lambda=0 is the author's assumption of zero response directly behind"
            ),
        },
    }


@dataclass
class PedRobotForceConfig:
    """Configuration for robot-to-pedestrian force computation."""

    is_active: bool = True
    robot_radius: float = DEFAULT_ROBOT_RADIUS
    activation_threshold: float = 2.0
    force_multiplier: float = 10.0


def reaction_delay_steps(delay_s: float, dt: float) -> int:
    """Return the pedestrian reaction delay as a whole number of simulation steps.

    Raises:
        ValueError: When the delay is not a whole number of steps.
    """
    steps = round(delay_s / dt)
    if not isclose(steps * dt, delay_s, rel_tol=0.0, abs_tol=1e-9):
        raise ValueError(
            f"pedestrian_robot_reaction_delay_s={delay_s} is not a whole number of "
            f"{dt} s simulation steps"
        )
    return int(steps)


class PerceivedRobotState:
    """Robot position and velocity as pedestrians perceive them, ``delay_steps`` steps late.

    The simulator calls ``record`` once per step after the robot has moved and ``clear``
    at every reset. Until ``delay_steps`` steps of the episode have passed, pedestrians
    perceive the first state of the episode. The state history holds no random draw, so
    the delay is deterministic.
    """

    def __init__(
        self,
        get_robot_pos: Callable[[], Vec2D],
        get_robot_velocity: Callable[[], Vec2D],
        delay_steps: int,
    ) -> None:
        """Keep the last ``delay_steps + 1`` robot states.

        Raises:
            ValueError: When ``delay_steps`` is negative.
        """
        if delay_steps < 0:
            raise ValueError("delay_steps must be >= 0")
        self._get_robot_pos = get_robot_pos
        self._get_robot_velocity = get_robot_velocity
        self.delay_steps = delay_steps
        self._history: deque[tuple[Vec2D, Vec2D]] = deque(maxlen=delay_steps + 1)

    def clear(self) -> None:
        """Forget the previous episode."""
        self._history.clear()

    def record(self) -> None:
        """Store the current robot state; call once per simulation step."""
        pos = self._get_robot_pos()
        velocity = self._get_robot_velocity()
        self._history.append(
            ((float(pos[0]), float(pos[1])), (float(velocity[0]), float(velocity[1])))
        )

    def _oldest(self) -> tuple[Vec2D, Vec2D]:
        if not self._history:
            self.record()
        return self._history[0]

    def pos(self) -> Vec2D:
        """Return the perceived robot position."""
        return self._oldest()[0]

    def velocity(self) -> Vec2D:
        """Return the perceived robot velocity."""
        return self._oldest()[1]


@numba.njit(cache=True)
def wall_hides_robot(
    ped_positions: np.ndarray, robot_pos: np.ndarray, segments: np.ndarray
) -> np.ndarray:
    """Return, per pedestrian, whether a wall segment crosses the line to the robot centre.

    ``segments`` holds rows ``(start_x, start_y, end_x, end_y)``. Only a proper crossing
    hides the robot; touching a segment end or running along a segment does not.

    Returns:
        Boolean array of shape ``(num_peds,)``.
    """
    hidden = np.zeros(ped_positions.shape[0], dtype=np.bool_)
    rx, ry = robot_pos[0], robot_pos[1]
    for i in range(ped_positions.shape[0]):
        px, py = ped_positions[i, 0], ped_positions[i, 1]
        for j in range(segments.shape[0]):
            ax, ay, bx, by = segments[j, 0], segments[j, 1], segments[j, 2], segments[j, 3]
            side_p = (bx - ax) * (py - ay) - (by - ay) * (px - ax)
            side_r = (bx - ax) * (ry - ay) - (by - ay) * (rx - ax)
            side_a = (rx - px) * (ay - py) - (ry - py) * (ax - px)
            side_b = (rx - px) * (by - py) - (ry - py) * (bx - px)
            if side_p * side_r < 0.0 and side_a * side_b < 0.0:
                hidden[i] = True
                break
    return hidden


class PedRobotForce:
    """PySocialForce-compatible robot interaction force for pedestrians.

    Read the current pedestrian and robot state at force evaluation time.
    The resulting force array has shape ``(num_peds, 2)`` and is stored in
    ``last_forces`` for diagnostics.
    """

    def __init__(
        self,
        config: PedRobotForceConfig,
        peds: PedState,
        get_robot_pos: Callable[[], Vec2D],
        get_ped_response_multipliers: Callable[[], np.ndarray | None] | None = None,
        *,
        law: str = POSITION_ONLY_ROBOT_FORCE,
        get_robot_velocity: Callable[[], Vec2D] | None = None,
        steering: bool = True,
        braking: bool = True,
    ):
        """Create a robot-aware pedestrian force.

        Args:
            config: Force activation, geometry, and scaling parameters.
            peds: PySocialForce pedestrian state backing the current simulation.
            get_robot_pos: Callback returning the robot position in world coordinates.
            get_ped_response_multipliers: Callback returning a float array of shape (num_peds,)
            law: Selected robot interaction law.
            get_robot_velocity: World-frame velocity callback required by the TTC law.
            steering: Whether to keep the part of the force across the walking direction.
            braking: Whether to keep the part along the walking direction.
        """
        if law == TTC_ROBOT_FORCE:
            if get_robot_velocity is None:
                raise ValueError("the TTC robot force requires a robot velocity callback")
            for name in ("activation_threshold", "force_multiplier"):
                if getattr(config, name) != getattr(PedRobotForceConfig, name):
                    raise ValueError(f"{TTC_ROBOT_FORCE} does not support prf_config.{name}")
        self.config = config
        self.peds = peds
        self.get_robot_pos = get_robot_pos
        self.get_ped_response_multipliers = get_ped_response_multipliers
        self.law = law
        self.get_robot_velocity = get_robot_velocity
        self.steering = steering
        self.braking = braking
        self.last_forces = 0.0

    def __call__(self) -> np.ndarray:
        """Return the latest robot-to-pedestrian forces computed for the simulation step."""
        ped_positions = self.peds.pos()
        robot_pos = self.get_robot_pos()
        forces = np.zeros((self.peds.size(), 2))
        if self.law == TTC_ROBOT_FORCE:
            # Construction requires this callback for the TTC profile.
            get_robot_velocity = cast("Callable[[], Vec2D]", self.get_robot_velocity)
            ttc_robot_force(
                forces,
                ped_positions,
                self.peds.vel(),
                self.peds.goal(),
                robot_pos,
                get_robot_velocity(),
                self.peds.agent_radius + self.config.robot_radius,
            )
        else:
            # Keep the association of the legacy additions for bitwise replay.
            threshold = (
                self.config.activation_threshold + self.peds.agent_radius + self.config.robot_radius
            )
            ped_robot_force(forces, ped_positions, robot_pos, threshold)
            forces = forces * self.config.force_multiplier
        if self.get_ped_response_multipliers is not None:
            multipliers = self.get_ped_response_multipliers()
            if multipliers is not None:
                multipliers = np.asarray(multipliers, dtype=float)
                # Guard against a stale/mismatched multiplier vector (issue #4618 R6):
                # the pedestrian count can change (e.g. an appended ego row), so only
                # scale when the per-pedestrian multipliers line up with the force rows.
                if multipliers.shape[0] == forces.shape[0]:
                    forces = forces * multipliers[:, np.newaxis]
        if not (self.steering and self.braking):
            forces = self._keep_active_parts(forces)
        self.last_forces = forces
        return forces

    def _keep_active_parts(self, forces: np.ndarray) -> np.ndarray:
        """Split each force at the walking direction and drop the part that is switched off.

        The direction follows the heading weight of the force: the velocity above 0.1 m/s,
        otherwise the way to the target. A pedestrian without a direction can only step aside.

        Returns:
            The remaining force per pedestrian.
        """
        direction = np.array(self.peds.vel(), dtype=float)
        slow = np.hypot(*direction.T) <= TTC_HEADING_SPEED_THRESHOLD_M_S
        direction[slow] = (self.peds.goal() - self.peds.pos())[slow]
        length = np.hypot(*direction.T)
        moves = np.isfinite(length) & (length > 0.0)
        unit = np.zeros_like(direction)
        unit[moves] = direction[moves] / length[moves, np.newaxis]
        along = np.sum(forces * unit, axis=1)[:, np.newaxis] * unit
        kept = np.zeros_like(forces)
        if self.braking:
            kept += along
        if self.steering:
            kept += forces - along
        return kept


@numba.extending.register_jitable
def _ttc_heading_weight(
    velocity: np.ndarray,
    goal: np.ndarray,
    position: np.ndarray,
    toward_robot_x: float,
    toward_robot_y: float,
) -> float:
    """Weight the TTC response by the pedestrian's forward direction.

    Returns:
        The angular weight, or full weight if the heading is undefined.
    """
    heading_x, heading_y = velocity[0], velocity[1]
    speed = hypot(heading_x, heading_y)
    if speed <= TTC_HEADING_SPEED_THRESHOLD_M_S:
        heading_x, heading_y = goal[0] - position[0], goal[1] - position[1]
        # A previously compiled fast-math caller can mark Numba's hypot as finite.
        if not isfinite(heading_x) or not isfinite(heading_y):
            return 1.0
        speed = hypot(heading_x, heading_y)
        if speed == 0.0 or not isfinite(speed):
            return 1.0
    cosine = (heading_x / speed) * toward_robot_x + (heading_y / speed) * toward_robot_y
    cosine = min(1.0, max(-1.0, cosine))
    return TTC_REAR_WEIGHT + (1.0 - TTC_REAR_WEIGHT) * (1.0 + cosine) / 2.0


@numba.njit(cache=True)
def ttc_robot_force(
    out_forces: np.ndarray,
    ped_positions: np.ndarray,
    ped_velocities: np.ndarray,
    ped_goals: np.ndarray,
    robot_pos: Vec2D,
    robot_velocity: Vec2D,
    radius_sum: float,
) -> None:
    """Apply the TTC gradient using a clearance margin beyond the summed body radii."""
    radius_sum += TTC_CLEARANCE_MARGIN_M
    for i, position in enumerate(ped_positions):
        x, y = position[0] - robot_pos[0], position[1] - robot_pos[1]
        distance = hypot(x, y)
        if distance <= radius_sum:
            # Inside the avoidance radius there is no future entry time.
            if distance > 0.0:
                weight = _ttc_heading_weight(
                    ped_velocities[i], ped_goals[i], position, -x / distance, -y / distance
                )
                magnitude = TTC_MAX_ACCELERATION_M_S2 * weight
                out_forces[i, 0] = magnitude * x / distance
                out_forces[i, 1] = magnitude * y / distance
            continue

        vx = ped_velocities[i, 0] - robot_velocity[0]
        vy = ped_velocities[i, 1] - robot_velocity[1]
        a = vx * vx + vy * vy
        b = -(x * vx + y * vy)
        c = (distance - radius_sum) * (distance + radius_sum)
        discriminant = b * b - a * c
        if b <= 0.0 or discriminant <= 0.0:
            # The bodies diverge, miss, or just graze (the gradient is undefined).
            continue
        root = sqrt(discriminant)
        tau = c / (b + root)  # Equivalent to (b - root) / a, without cancellation.
        if tau > TTC_HORIZON_S:
            continue

        # At first contact q = r + tau*v has length radius_sum and ∇tau = q/root.
        # Compare against the cap before division, including at a near-grazing contact.
        numerator = TTC_ENERGY_SCALE * exp(-tau / TTC_DECAY_TIME_S)
        numerator *= radius_sum * (2.0 + tau / TTC_DECAY_TIME_S)
        denominator = root * tau**3
        magnitude = TTC_MAX_ACCELERATION_M_S2
        if numerator < magnitude * denominator:
            magnitude = numerator / denominator
        magnitude *= _ttc_heading_weight(
            ped_velocities[i], ped_goals[i], position, -x / distance, -y / distance
        )
        out_forces[i, 0] = magnitude * (x + tau * vx) / radius_sum
        out_forces[i, 1] = magnitude * (y + tau * vy) / radius_sum


@numba.njit(fastmath=True)
def ped_robot_force(
    out_forces: np.ndarray,
    ped_positions: np.ndarray,
    robot_pos: Vec2D,
    threshold: float,
) -> None:
    """Compute repulsive forces applied by the robot to each nearby pedestrian.

    Args:
        out_forces: Output array mutated in-place with per-pedestrian force vectors.
        ped_positions: Current pedestrian positions, shape ``(num_peds, 2)``.
        robot_pos: Robot position in world coordinates.
        threshold: Distance cutoff beyond which forces are not applied.

    Notes:
        ``out_forces`` is modified in place and not returned.
    """
    # Iterate over all pedestrians
    for i, ped_pos in enumerate(ped_positions):
        # Compute the Euclidean distance between the pedestrian and the robot
        distance = euclid_dist(robot_pos, ped_pos)
        # If the distance is less than or equal to the threshold
        if distance <= threshold:
            # Compute the derivative of the Euclidean distance
            dx_dist, dy_dist = der_euclid_dist(ped_pos, robot_pos, distance)
            # Compute the force using the potential field method and store it in the
            # `out_forces` array
            out_forces[i] = potential_field_force(distance, dx_dist, dy_dist)


@numba.njit(fastmath=True)
def der_euclid_dist(p1: Vec2D, p2: Vec2D, distance: float) -> Vec2D:
    # info: distance is an expensive operation and therefore pre-computed
    """Return the derivative of Euclidean distance with respect to ``p1``.

    Args:
        p1: Point whose distance derivative is being evaluated.
        p2: Reference point for the distance calculation.
        distance: Precomputed Euclidean distance between ``p1`` and ``p2``.

    Returns:
        Unit vector pointing from ``p2`` toward ``p1``.

    Notes:
        ``distance`` must be positive; callers precompute it to avoid duplicate
        square-root work inside the numba kernel.
    """
    dx1_dist = (p1[0] - p2[0]) / distance
    dy1_dist = (p1[1] - p2[1]) / distance
    return dx1_dist, dy1_dist


@numba.njit(fastmath=True)
def potential_field_force(dist: float, dx_dist: float, dy_dist: float) -> tuple[float, float]:
    """Compute the inverse-cubic potential-field force for one pedestrian.

    Args:
        dist: Distance from the pedestrian to the robot.
        dx_dist: X component of the distance derivative.
        dy_dist: Y component of the distance derivative.

    Returns:
        Force vector in world-coordinate units.
    """
    der_potential = 1 / pow(dist, 3)
    return der_potential * dx_dist, der_potential * dy_dist
