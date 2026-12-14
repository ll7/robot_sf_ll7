"""Observation, command and reward contracts for the PPO comparison."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import gymnasium as gym
import numpy as np

from robot_sf.benchmark.map_runner.map_runner_env import build_env_config
from robot_sf.benchmark.map_runner.map_runner_identity import _scenario_with_episode_seed_defaults
from robot_sf.benchmark.map_runner.map_runner_observations import (
    extract_ppo_pedestrians,
    normalize_map_observation,
    pedestrians_in_robot_frame,
)
from robot_sf.benchmark.scenario.footway_encounter import (
    prepare_encounter,
    validate_encounter_layout,
)
from robot_sf.feature_extractors.map_wall_distances import (
    WALL_DISTANCE_KEY,
    WALL_DISTANCE_SHAPE,
    MapWallDistances,
)
from robot_sf.gym_env.reward import route_completion_v3_reward
from robot_sf.robot.action_adapters import (
    reachable_velocity_target,
    unicycle_velocity_target_to_acceleration,
)
from robot_sf.robot.differential_drive import DifferentialDriveSettings
from robot_sf.training.ppo_campaign_world import campaign_scenario_path

if TYPE_CHECKING:
    from collections.abc import Mapping

    from robot_sf.gym_env.unified_config import RobotSimulationConfig

GRID_VERSION = "v2"
OBSERVATION_VERSION = "comparison_ego_v2"
ACTION_SCHEMAS = {False: "comparison_velocity_delta_v1", True: "comparison_reachable_v1"}
_SLOTS = 64
_REWARD_FIELDS = (
    "distance_to_goal",
    "prev_distance_to_goal",
    "is_route_complete",
    "is_pedestrian_collision",
    "is_obstacle_collision",
    "is_robot_collision",
    "is_timesteps_exceeded",
)


def comparison_scene(scene: Mapping[str, Any]) -> dict[str, Any]:
    """Use current perception and the global body radius for the new model input.

    Returns:
        The scenario with comparison observation settings.
    """
    return {
        **scene,
        "occupancy_grid": {"observation_version": GRID_VERSION},
        "observation_visibility": {
            **scene["observation_visibility"],
            "memory_for_lost_pedestrians": False,
        },
    }


def build_comparison_world(scene: Mapping[str, Any], seed: int) -> RobotSimulationConfig:
    """Resolve the same per-episode encounter nuisance draws as the benchmark runner.

    Returns:
        The seeded environment config with the Wave-2 trigger installed.
    """
    scenario = _scenario_with_episode_seed_defaults(comparison_scene(scene), seed=seed)
    runtime_scenario, encounter = prepare_encounter(scenario, seed)
    config = build_env_config(runtime_scenario, scenario_path=campaign_scenario_path())
    if getattr(config.grid_config, "pedestrian_observation_version", None) != GRID_VERSION:
        raise RuntimeError("PPO comparison requires the benchmark pedestrian grid v2")
    if encounter is not None:
        validate_encounter_layout(config, scenario["metadata"]["encounter"])
    steps = scenario["simulation_config"]["max_episode_steps"]
    dt = config.sim_config.time_per_step_in_secs
    if dt != 0.1:
        raise ValueError("PPO comparison requires the campaign's 0.1 s timestep")
    config.sim_config.episode_step_limit = steps
    config.sim_config.sim_time_in_secs = steps * dt
    config.include_goal_next_valid = True
    config.sim_config.pedestrian_seed = seed
    # Observation v2 publishes the pedestrian list in the robot frame; the policy
    # input below is the same tensor as under v1 (comparison_ego_v2 unchanged).
    config.socnav_observation_version = "v2"
    return config


def _next_goal(goal: dict[str, Any]) -> tuple[np.ndarray, bool]:
    """Resolve the next waypoint even when an older runner has no validity field.

    Returns:
        The next point in map coordinates and its validity.
    """
    next_goal = np.asarray(goal["next"], dtype=np.float32)
    flag = goal.get("next_valid")
    if flag is not None:
        return next_goal, bool(np.asarray(flag).item())
    return next_goal, bool(np.any(next_goal))


def comparison_observation_space() -> gym.spaces.Dict:
    """Declare fixed sizes across maps, including the shared wall branch.

    Returns:
        The policy input space for all eight runs.
    """
    return gym.spaces.Dict(
        occupancy_grid=gym.spaces.Box(0, 1, shape=(3, 160, 160), dtype=np.float32),
        wall_distances=gym.spaces.Box(-1, 1, shape=WALL_DISTANCE_SHAPE, dtype=np.float32),
        goal_current=gym.spaces.Box(-np.inf, np.inf, shape=(2,), dtype=np.float32),
        goal_next=gym.spaces.Box(-np.inf, np.inf, shape=(2,), dtype=np.float32),
        goal_next_valid=gym.spaces.Box(0, 1, shape=(1,), dtype=np.float32),
        robot_speed=gym.spaces.Box(-np.inf, np.inf, shape=(2,), dtype=np.float32),
        drive_limits=gym.spaces.Box(-np.inf, np.inf, shape=(7,), dtype=np.float32),
        pedestrians_positions=gym.spaces.Box(-10, 10, shape=(_SLOTS, 2), dtype=np.float32),
        pedestrians_velocities=gym.spaces.Box(-np.inf, np.inf, shape=(_SLOTS, 2), dtype=np.float32),
        pedestrians_count=gym.spaces.Box(0, _SLOTS, shape=(1,), dtype=np.float32),
        pedestrians_radius=gym.spaces.Box(0, np.inf, shape=(1,), dtype=np.float32),
    )


class ComparisonControllerInput:
    """Build the policy view from the map, drive limits and public observation."""

    def __init__(self, env: Any, *, walls: bool) -> None:
        """Bind only the static map and the vehicle model from the environment."""
        base = env.unwrapped
        self.drive = base.config.robot_config
        if not isinstance(self.drive, DifferentialDriveSettings):
            raise ValueError("PPO comparison requires differential drive")
        self.dt = base.config.sim_config.time_per_step_in_secs
        self._wall_distances = (
            MapWallDistances(base.map_def, robot_radius=self.drive.radius) if walls else None
        )
        self._constant_walls = np.zeros(WALL_DISTANCE_SHAPE, dtype=np.float32)
        self._limits = np.asarray(
            [
                self.drive.min_linear_speed,
                self.drive.max_linear_speed,
                self.drive.max_angular_speed,
                self.drive.max_linear_accel,
                self.drive.max_linear_decel,
                self.drive.max_angular_accel,
                self.dt,
            ],
            dtype=np.float32,
        )

    def observe(self, observation: dict[str, Any]) -> dict[str, np.ndarray]:
        """Express current pedestrian positions and relative velocities in vehicle axes.

        Returns:
            The fixed-size input for both the actor and the value network.
        """
        obs = normalize_map_observation(observation)
        robot, goal, people = obs["robot"], obs["goal"], obs["pedestrians"]
        position = np.asarray(robot["position"], dtype=np.float32)
        heading = float(np.asarray(robot["heading"]).item())
        speed = np.asarray(robot["speed"], dtype=np.float32)
        c, s = np.cos(heading), np.sin(heading)
        world_to_ego = np.asarray([[c, -s], [s, c]], dtype=np.float32)
        next_goal, valid = _next_goal(goal)
        ped_pos, ped_vel, radius = extract_ppo_pedestrians(people)
        count = min(len(ped_pos), _SLOTS)
        positions = np.zeros((_SLOTS, 2), dtype=np.float32)
        velocities = np.zeros_like(positions)
        if pedestrians_in_robot_frame(obs):
            # Observation v2 already applied this rotation with the same float32 matrix.
            positions[:count] = ped_pos[:count]
        else:
            positions[:count] = (ped_pos[:count] - position) @ world_to_ego
        velocities[:count] = ped_vel[:count] - np.asarray([speed[0], 0.0])
        grid = np.asarray(obs["occupancy_grid"], dtype=np.float32)
        return {
            "occupancy_grid": grid,
            WALL_DISTANCE_KEY: (
                self._wall_distances(tuple(position), heading)
                if self._wall_distances is not None
                else self._constant_walls
            ),
            "goal_current": (np.asarray(goal["current"], dtype=np.float32) - position)
            @ world_to_ego,
            "goal_next": (next_goal - position) @ world_to_ego
            if valid
            else np.zeros_like(position),
            "goal_next_valid": np.asarray([valid], dtype=np.float32),
            "robot_speed": speed,
            "drive_limits": self._limits,
            "pedestrians_positions": positions,
            "pedestrians_velocities": velocities,
            "pedestrians_count": np.asarray([count], dtype=np.float32),
            "pedestrians_radius": np.asarray([radius], dtype=np.float32),
        }

    def target(self, action: np.ndarray, speed: np.ndarray, *, reachable: bool) -> np.ndarray:
        """Return the velocity setpoint in the selected action schema."""
        if reachable:
            return reachable_velocity_target(action, speed, self.dt, drive=self.drive)
        return np.clip(
            speed + action,
            [self.drive.min_linear_speed, -self.drive.max_angular_speed],
            [self.drive.max_linear_speed, self.drive.max_angular_speed],
        )


def comparison_reward(
    meta: Mapping[str, Any],
    relative_pedestrians: np.ndarray,
    *,
    radius_sum: float,
    ego_jerk: float = 0.0,
) -> float:
    """Apply route completion weights to own-route progress and visible proximity.

    Returns:
        The running reward with contact, arrival and timeout as episode events.
    """
    allowed = {key: meta.get(key) for key in _REWARD_FIELDS}
    near_miss = 0.0
    if len(relative_pedestrians):
        clearance = np.linalg.norm(relative_pedestrians, axis=1).min() - radius_sum
        if not any(allowed[key] for key in _REWARD_FIELDS[3:6]):
            near_miss = float(np.clip(1.0 - clearance / 0.5, 0.0, 1.0))
    allowed.update(near_misses=near_miss, jerk_mean=ego_jerk)
    return route_completion_v3_reward(allowed)


class PPOComparisonEnv(gym.Wrapper):
    """Expose the same policy view and drive mapping at training and inference."""

    def __init__(
        self,
        env: gym.Env,
        *,
        scenario: str,
        walls: bool,
        reachable: bool,
        delta_bounds: tuple[float, float],
    ) -> None:
        """Expose fixed action limits independent of the currently sampled scenario."""
        super().__init__(env)
        self.scenario = scenario
        self.reachable = reachable
        self.walls = walls
        self.controller: ComparisonControllerInput | None = None
        high = (
            np.ones(2, dtype=np.float32)
            if reachable
            else np.asarray(delta_bounds, dtype=np.float32)
        )
        self.action_space = gym.spaces.Box(low=-high, high=high, dtype=np.float32)
        self.observation_space = comparison_observation_space()
        self._speed = np.zeros(2, dtype=np.float32)
        self._acceleration = 0.0

    def reset(self, *, seed: int | None = None, options: dict | None = None) -> tuple[dict, dict]:
        """Bind the reset map and capture the starting vehicle speed.

        Returns:
            The initial policy observation and the reset metadata.
        """
        raw, info = self.env.reset(seed=seed, options=options)
        self.controller = ComparisonControllerInput(self.env, walls=self.walls)
        obs = self.controller.observe(raw)
        self._speed = obs["robot_speed"]
        self._acceleration = 0.0
        return obs, info

    def step(self, action: np.ndarray) -> tuple[dict, float, bool, bool, dict]:
        """Convert a policy command once and compute the reward from allowed inputs.

        Returns:
            The policy observation, reward, episode flags and compact telemetry.
        """
        controller = self.controller
        if controller is None:
            raise RuntimeError("reset the comparison environment before stepping")
        target = controller.target(action, self._speed, reachable=self.reachable)
        command = unicycle_velocity_target_to_acceleration(
            target, self._speed, controller.dt, drive=controller.drive
        )
        raw, _, terminated, truncated, info = self.env.step(command)
        obs = controller.observe(raw)
        speed = obs["robot_speed"]
        acceleration = float(speed[0] - self._speed[0]) / controller.dt
        jerk = abs(acceleration - self._acceleration) / controller.dt
        self._acceleration = acceleration
        self._speed = speed
        count = int(obs["pedestrians_count"].item())
        meta = info["meta"]
        reward = comparison_reward(
            meta,
            obs["pedestrians_positions"][:count],
            radius_sum=controller.drive.radius + float(obs["pedestrians_radius"].item()),
            ego_jerk=jerk,
        )
        return (
            obs,
            reward,
            terminated,
            truncated,
            {
                "scenario": self.scenario,
                "is_success": info["is_success"],
                "wall_contact": bool(meta["is_obstacle_collision"]),
                "pedestrian_contact": bool(meta["is_pedestrian_collision"]),
                "timeout": truncated,
            },
        )
