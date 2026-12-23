"""
Extended robot environment with image-based observation space support.
"""

from collections.abc import Callable
from typing import TYPE_CHECKING, cast

from robot_sf.gym_env.env_config import RobotEnvSettings
from robot_sf.gym_env.env_util import (
    create_spaces_with_image,
    init_collision_and_sensors_with_image,
)
from robot_sf.gym_env.reward import simple_reward
from robot_sf.gym_env.robot_env import RobotEnv
from robot_sf.robot.robot_state import RobotState

if TYPE_CHECKING:
    from robot_sf.sensor.sensor_fusion import SensorFusion

__all__ = ["RobotEnvWithImage"]


class RobotEnvWithImage(RobotEnv):
    """
    Extended Robot Environment that supports image-based observations.

    This environment captures visual information from the pygame rendering system
    and includes it in the observation space for reinforcement learning.
    """

    def __init__(  # noqa: PLR0913
        self,
        env_config: RobotEnvSettings | None = None,
        reward_func: Callable[[dict], float] = simple_reward,
        debug: bool = False,
        recording_enabled: bool = False,
        record_video: bool = False,
        video_path: str | None = None,
        video_fps: float | None = None,
        peds_have_obstacle_forces: bool = True,
        use_jsonl_recording: bool = False,
        recording_dir: str = "recordings",
        suite_name: str = "robot_sim",
        scenario_name: str = "default",
        algorithm_name: str = "manual",
        recording_seed: int | None = None,
        asymmetric_critic: bool = False,
    ):
        """Initialize the robot environment variant with image observations.

        Args:
            env_config: Robot environment settings including ``image_config``.
            reward_func: Reward callable for the robot agent.
            debug: Enables visualization hooks (forced ``True`` when ``use_image_obs`` is set).
            recording_enabled: Enable ``VisualizableSimState`` recording.
            record_video: Save rendered frames to ``video_path``.
            video_path: Output path for recorded video files.
            video_fps: Override video recording FPS.
            peds_have_obstacle_forces: Deprecated. Controls static obstacle forces for pedestrians.
            use_jsonl_recording: Enable JSONL recording mode.
            recording_dir: Directory for recorded artifacts.
            suite_name: Suite identifier stored in metadata.
            scenario_name: Scenario identifier stored in metadata.
            algorithm_name: Algorithm identifier stored in metadata.
            recording_seed: Optional seed stored with metadata.
            asymmetric_critic: When True, expose critic-only privileged state in observations.
        """
        if env_config is None:
            env_config = RobotEnvSettings()
        # Force debug mode if image observations are enabled to ensure SimulationView is created
        if env_config.use_image_obs:
            debug = True

        # Initialize the base robot environment
        super().__init__(
            env_config=env_config,
            reward_func=reward_func,
            debug=debug,
            recording_enabled=recording_enabled,
            record_video=record_video,
            video_path=video_path,
            video_fps=video_fps,
            peds_have_obstacle_forces=peds_have_obstacle_forces,
            use_jsonl_recording=use_jsonl_recording,
            recording_dir=recording_dir,
            suite_name=suite_name,
            scenario_name=scenario_name,
            algorithm_name=algorithm_name,
            recording_seed=recording_seed,
            asymmetric_critic=asymmetric_critic,
        )

        # Store configuration for factory pattern compatibility
        self.config = env_config

        # Override spaces initialization to include image observations
        self.action_space, self.observation_space, orig_obs_space = create_spaces_with_image(
            env_config,
            self.map_def,
        )
        self._apply_asymmetric_critic_observation_space(env_config)

        # Override sensor initialization to include image sensors
        occupancies, sensors = init_collision_and_sensors_with_image(
            self.simulator,
            env_config,
            orig_obs_space,
            sim_view=getattr(self, "sim_ui", None),
        )

        occupancies[0].seed_lidar(env_config.sim_config.pedestrian_seed)
        # Setup initial state of the robot with the new sensor fusion
        self.state = RobotState(
            self.simulator.robot_navs[0],
            occupancies[0],
            cast("SensorFusion", sensors[0]),
            env_config.sim_config.time_per_step_in_secs,
            env_config.sim_config.sim_time_in_secs,
            episode_step_limit=env_config.sim_config.episode_step_limit,
        )
