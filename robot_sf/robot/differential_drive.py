"""Differential Drive Robot Model"""

from dataclasses import InitVar, dataclass, field
from math import cos, isfinite, sin
from numbers import Real

import numpy as np
from gymnasium import spaces

from robot_sf.common.math_utils import clip_scalar
from robot_sf.common.robot_defaults import (
    DEFAULT_MAX_ANGULAR_ACCEL,
    DEFAULT_MAX_ANGULAR_SPEED,
    DEFAULT_MAX_LINEAR_ACCEL,
    DEFAULT_MAX_LINEAR_DECEL,
    DEFAULT_ROBOT_RADIUS,
    require_robot_radius,
)
from robot_sf.common.types import DifferentialDriveAction, PolarVec2D, RobotPose, Vec2D
from robot_sf.robot.reverse_drive import reverse_identity, validate_reverse_settings

WheelSpeedState = tuple[float, float]
"""Left and right wheel angular velocities in radians per second."""


def integrate_drive_velocity(
    speed: float,
    requested_accel: float,
    dt: float,
    *,
    accel_limit: float,
    brake_limit: float | None = None,
) -> float:
    """Integrate one axis of the drive before applying its speed bounds.

    A request against motion uses the braking limit until zero. The
    acceleration limit applies for the rest of the step in the new direction.

    Returns:
        The signed velocity at the end of the step.
    """
    if brake_limit is None:
        brake_limit = accel_limit
    braking = speed > 0.0 > requested_accel or speed < 0.0 < requested_accel
    limit = brake_limit if braking else accel_limit
    accel = clip_scalar(requested_accel, -limit, limit)

    # Equal limits need no split. Keep the legacy arithmetic in that case.
    if braking and brake_limit != accel_limit:
        time_to_stop = abs(speed / accel)
        if time_to_stop <= dt:
            restart_accel = clip_scalar(requested_accel, -accel_limit, accel_limit)
            return restart_accel * (dt - time_to_stop)
    return speed + accel * dt


@dataclass
class DifferentialDriveSettings:
    """
    Configuration settings for a differential drive robot, including physical
    characteristics and speed limitations.
    """

    # Robot collision radius used by physics/metrics (not kinematics or grid rasterization).
    # References the authoritative default from robot_sf.common.robot_defaults.
    radius: float = DEFAULT_ROBOT_RADIUS
    # Maximum linear velocity the robot can achieve
    max_linear_speed: float = 2.0
    # Maximum angular velocity the robot can achieve
    max_angular_speed: float = DEFAULT_MAX_ANGULAR_SPEED
    # Radius of the wheels (used to calculate rotations from linear movement)
    wheel_radius: float = 0.05
    # Distance between the centers of the two wheels of the robot
    interaxis_length: float = 0.3
    # Whether backwards motion is allowed (enables negative linear speed)
    allow_backwards: bool = False
    # Maximum linear acceleration (m/s^2) accepted as an action; the per-step
    # velocity delta is max_linear_accel * d_t (see issue #3711)
    max_linear_accel: float = DEFAULT_MAX_LINEAR_ACCEL
    # Maximum angular acceleration (rad/s^2) accepted as an action; the per-step
    # angular velocity delta is max_angular_accel * d_t (see issue #3711)
    max_angular_accel: float = DEFAULT_MAX_ANGULAR_ACCEL
    # Keep this new field after the existing positional settings so callers using
    # the prior dataclass positional form still pass ``max_angular_accel`` in its
    # original slot.
    # Maximum linear braking deceleration magnitude (m/s^2). An explicit None
    # selects symmetric acceleration and braking for historical callers.
    max_linear_decel: float | None = DEFAULT_MAX_LINEAR_DECEL

    # InitVars keep dataclasses.asdict() byte-identical for historical configs.
    # Explicit limited_reverse selects the versioned plant, independently of the
    # legacy allow_backwards flag (which retains full-speed reverse semantics).
    limited_reverse: InitVar[bool] = False
    max_reverse_speed: InitVar[float] = 0.5

    def __post_init__(self, limited_reverse: bool, max_reverse_speed: float):
        """
        Post-initialization processing to ensure valid configuration values.

        Raises:
            ValueError: If any of the provided settings are not within the
                        expected positive, non-zero ranges.
        """
        validate_reverse_settings(limited_reverse, max_reverse_speed)
        self.limited_reverse = limited_reverse
        self.max_reverse_speed = float(max_reverse_speed)

        self.radius = require_robot_radius(self.radius)
        if self.wheel_radius <= 0:
            raise ValueError("Robot's wheel radius must be positive and non-zero!")
        if self.max_linear_speed <= 0 or self.max_angular_speed <= 0:
            raise ValueError(
                "Robot's max. linear and angular speeds must be positive and non-zero!",
            )
        if self.max_linear_accel <= 0 or self.max_angular_accel <= 0:
            raise ValueError(
                "Robot's max. linear and angular accelerations must be positive and non-zero!",
            )
        # Explicit None preserves the symmetric braking used by historical callers.
        if self.max_linear_decel is None:
            self.max_linear_decel = self.max_linear_accel
        if (
            isinstance(self.max_linear_decel, bool)
            or not isinstance(self.max_linear_decel, Real)
            or not isfinite(self.max_linear_decel)
            or self.max_linear_decel <= 0
        ):
            raise ValueError(
                "Robot's max. linear braking deceleration (max_linear_decel) "
                "must be positive and non-zero!",
            )
        if self.interaxis_length <= 0:
            raise ValueError("Robot's interaxis length must be positive and non-zero!")

    @property
    def min_linear_speed(self) -> float:
        """Return the minimum linear speed based on allow_backwards."""
        if self.limited_reverse:
            return -self.max_reverse_speed
        return -self.max_linear_speed if self.allow_backwards else 0.0

    def _config_hash_overrides(self) -> dict:
        """Bind the opt-in plant version and cap in canonical config identity.

        Returns:
            Opt-in selectors, or no additions for legacy settings.
        """
        return reverse_identity(self)


@dataclass
class DifferentialDriveState:
    """Differential drive model for wheeled vehicles."""

    pose: RobotPose = ((0.0, 0.0), 0.0)
    velocity: PolarVec2D = (0.0, 0.0)
    last_wheel_speeds: WheelSpeedState = (0.0, 0.0)
    """Previous left/right wheel angular velocities in radians per second."""
    wheel_speeds: WheelSpeedState = (0.0, 0.0)
    """Current left/right wheel angular velocities in radians per second."""


@dataclass
class DifferentialDriveMotion:
    """
    Class providing functionality for simulating or controlling the motion
    of a differential drive robot based on its settings and current state.
    """

    config: DifferentialDriveSettings

    def move(self, state: DifferentialDriveState, action: PolarVec2D, d_t: float) -> None:
        """
        Updates the robot's state including position and velocity based on
        the action taken and elapsed time.

        :param state: The current state of the differential drive.
        :param action: The commanded linear/angular acceleration (a_linear, a_angular).
        :param d_t: The time elapsed since the last update in seconds.
        """
        robot_vel = self._robot_velocity(state.velocity, action, d_t)
        new_wheel_speeds = self._resulting_wheel_speeds(robot_vel)
        distance = self._covered_distance(state.wheel_speeds, new_wheel_speeds, d_t)
        new_orient = self._new_orientation(state.pose[1], state.wheel_speeds, new_wheel_speeds, d_t)
        state.pose = self._compute_odometry(state.pose, (distance, new_orient))
        state.last_wheel_speeds = state.wheel_speeds
        state.wheel_speeds = new_wheel_speeds
        state.velocity = robot_vel

    def _robot_velocity(self, velocity: PolarVec2D, action: PolarVec2D, d_t: float) -> PolarVec2D:
        """
        Computes the new polar velocity vector from the current velocity and the
        commanded acceleration integrated over the timestep.

        A linear command that increases speed magnitude uses the acceleration limit.
        A command that opposes motion uses the braking limit until the robot stops.
        During any time left in the step, the acceleration limit applies in the
        new direction. Angular acceleration has the same limit in either direction.

        Args:
            velocity: The current velocity of the robot (linear speed, angular speed).
            action: The commanded acceleration to apply (a_linear, a_angular).
            d_t: The time elapsed since the last update in seconds.

        Returns:
            PolarVec2D: The new velocity clipped by configured accel and speed limits.
        """
        dot_x = integrate_drive_velocity(
            velocity[0],
            action[0],
            d_t,
            accel_limit=self.config.max_linear_accel,
            brake_limit=self.config.max_linear_decel,
        )
        dot_orient = integrate_drive_velocity(
            velocity[1], action[1], d_t, accel_limit=self.config.max_angular_accel
        )
        dot_x = clip_scalar(dot_x, self.config.min_linear_speed, self.config.max_linear_speed)
        angular_max = self.config.max_angular_speed
        dot_orient = clip_scalar(dot_orient, -angular_max, angular_max)
        return dot_x, dot_orient

    def _resulting_wheel_speeds(self, movement: PolarVec2D) -> WheelSpeedState:
        """
        Calculates the wheel speeds resulting from a given robot movement.

        Args:
            movement: The robot movement as a polar vector ``(speed, orientation)``.

        Returns:
            tuple[float, float]: The wheel speeds ``(left, right)`` in radians/sec.
        """
        dot_x, dot_orient = movement
        diff = self.config.interaxis_length * dot_orient / 2
        new_left_wheel_speed = (dot_x - diff) / self.config.wheel_radius
        new_right_wheel_speed = (dot_x + diff) / self.config.wheel_radius
        return new_left_wheel_speed, new_right_wheel_speed

    def _covered_distance(
        self,
        last_wheel_speeds: WheelSpeedState,
        new_wheel_speeds: WheelSpeedState,
        d_t: float,
    ) -> float:
        """
        Computes the distance covered by the robot over the time interval ``d_t``.

        Args:
            last_wheel_speeds: The previous left/right wheel angular velocities in rad/s.
            new_wheel_speeds: The updated left/right wheel angular velocities in rad/s.
            d_t: The time elapsed since last speeds measurement.

        Returns:
            float: The covered distance during ``d_t`` (meters).
        """
        avg_left_speed = (last_wheel_speeds[0] + new_wheel_speeds[0]) / 2
        avg_right_speed = (last_wheel_speeds[1] + new_wheel_speeds[1]) / 2
        average_velocity = (avg_left_speed + avg_right_speed) / 2
        # Linear velocity v = r * (wl + wr) / 2. Using trapezoidal integration yields
        # v_avg = r * average_velocity (where average_velocity = (wl + wr) / 2).
        # References: Dudek & Jenkin (CMP Robotics), Siegwart & Nourbakhsh (AMR).
        return self.config.wheel_radius * average_velocity * d_t

    def _new_orientation(
        self,
        robot_orient: float,
        last_wheel_speeds: WheelSpeedState,
        wheel_speeds: WheelSpeedState,
        d_t: float,
    ) -> float:
        """
        Determines the new orientation of the robot after updating its wheel speeds.

        Args:
            robot_orient: The prior orientation angle of the robot (radians).
            last_wheel_speeds: The previous left/right wheel angular velocities in rad/s.
            wheel_speeds: The new left/right wheel angular velocities in rad/s.
            d_t: Time elapsed (seconds).

        Returns:
            float: The updated orientation angle (radians).
        """
        last_wheel_speed_left, last_wheel_speed_right = last_wheel_speeds
        wheel_speed_left, wheel_speed_right = wheel_speeds

        # Angular velocity omega = r / L * (wr - wl). Use trapezoidal integration
        # over wheel speeds for the step.
        # References: Dudek & Jenkin (CMP Robotics), Siegwart & Nourbakhsh (AMR).
        right_left_diff = (last_wheel_speed_right + wheel_speed_right) / 2 - (
            last_wheel_speed_left + wheel_speed_left
        ) / 2
        diff = self.config.wheel_radius / self.config.interaxis_length * right_left_diff * d_t
        new_orient = robot_orient + diff
        return new_orient

    def _compute_odometry(self, old_pose: RobotPose, movement: PolarVec2D) -> RobotPose:
        """
        Computes and returns the new odometry of the robot.

        Args:
            old_pose: The previous pose of the robot ``((x, y), orientation)``.
            movement: The movement made by the robot ``(distance, new orientation)``.

        Returns:
            RobotPose: The updated pose ``((x, y), orientation)``.
        """
        distance_covered, new_orient = movement
        (robot_x, robot_y), old_orient = old_pose
        rel_rotation = (old_orient + new_orient) / 2
        new_x = robot_x + distance_covered * cos(rel_rotation)
        new_y = robot_y + distance_covered * sin(rel_rotation)
        return (new_x, new_y), new_orient


@dataclass
class DifferentialDriveRobot:
    """
    A robot with differential drive behavior that defines its movement,
    action and observation space.
    """

    config: DifferentialDriveSettings  # Configuration settings for the robot
    # Default state of the robot on initialization
    state: DifferentialDriveState = field(default_factory=DifferentialDriveState)
    # Movement logic for the robot based on the config; initialized post-creation
    movement: DifferentialDriveMotion = field(init=False)

    def __post_init__(self):
        """Initializes the movement behavior of the robot after class creation."""
        self.movement = DifferentialDriveMotion(self.config)

    @property
    def observation_space(self) -> spaces.Box:
        """
        Defines the observation space for the robot based on its configuration.

        Returns:
            Box: An instance of gymnasium.spaces.Box representing the continuous
                 observation space where each observation is a vector containing
                 linear and angular speeds.
        """
        high = np.array(
            [self.config.max_linear_speed, self.config.max_angular_speed],
            dtype=np.float32,
        )
        low = np.array(
            [self.config.min_linear_speed, -self.config.max_angular_speed],
            dtype=np.float32,
        )
        return spaces.Box(low=low, high=high, dtype=np.float32)

    @property
    def action_space(self) -> spaces.Box:
        """
        Defines the action space for the robot based on its configuration.

        Returns:
            Box: An instance of gymnasium.spaces.Box representing the continuous
            action space where each action is a vector containing commanded
            linear and angular accelerations (integrated over d_t per step).
        """
        high = np.array(
            [self.config.max_linear_accel, self.config.max_angular_accel],
            dtype=np.float32,
        )
        low = np.array(
            [-self.config.max_linear_decel, -self.config.max_angular_accel],
            dtype=np.float32,
        )
        return spaces.Box(low=low, high=high, dtype=np.float32)

    @property
    def pos(self) -> Vec2D:
        """
        Current position of the robot.

        Returns:
            Vec2D: The x-y coordinates representing the current position.
        """
        return self.state.pose[0]

    @property
    def pose(self) -> RobotPose:
        """
        Current pose (position and orientation) of the robot.

        Returns:
            RobotPose: The pose representing the robot's current position and
                orientation.
        """
        return self.state.pose

    @property
    def current_speed(self) -> PolarVec2D:
        """
        Current speed of the robot in polar coordinates (linear and angular).

        Returns:
            PolarVec2D: The current speed of the robot.
        """
        return self.state.velocity

    def apply_action(self, action: DifferentialDriveAction, d_t: float) -> None:
        """
        Applies an action to the robot over a time interval.

        Args:
            action: The action to be applied represented by commanded linear and
                    angular accelerations.
            d_t: The duration in seconds over which to apply the action.
        """
        self.movement.move(self.state, action, d_t)

    def reset_state(self, new_pose: RobotPose) -> None:
        """
        Resets the robot's state to a new pose.

        Args:
            new_pose: The new pose to set as the current state.
        """
        self.state = DifferentialDriveState(new_pose)

    def parse_action(self, action: np.ndarray) -> DifferentialDriveAction:
        """
        Parses a numpy array into a DifferentialDriveAction.

        Args:
            action: A numpy array containing linear and angular components.

        Returns:
            DifferentialDriveAction: The tuple with linear and angular acceleration.
        """
        return (action[0], action[1])
