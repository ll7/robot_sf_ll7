"""Environment and checkpoint adapters for PPO on a frozen campaign world."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Any, cast

import gymnasium as gym
import numpy as np

from robot_sf.baselines.ppo import PPOPlanner, PPOPlannerConfig
from robot_sf.benchmark.camera_ready._config import _load_campaign_scenarios, load_campaign_config
from robot_sf.benchmark.camera_ready._config_types import SeedPolicy
from robot_sf.benchmark.map_runner_policies.map_runner_policy_actions import ppo_action_to_unicycle
from robot_sf.benchmark.map_runner_policies.map_runner_policy_metadata import attach_planner_reset
from robot_sf.common.artifact_paths import get_repository_root
from robot_sf.robot.action_adapters import unicycle_velocity_target_to_acceleration
from robot_sf.robot.differential_drive import DifferentialDriveSettings
from robot_sf.robot.reverse_drive import bound_drive_settings, plant_reverse_cap
from robot_sf.training.scenario_loader import scenario_robot_settings, select_scenario

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence
    from pathlib import Path

    from robot_sf.benchmark.camera_ready._config_types import CampaignConfig
    from robot_sf.benchmark.types import EpisodeRecordDict
    from robot_sf.gym_env.robot_env import RobotEnv

CAMPAIGN_DELTA_SCHEMA = "campaign_velocity_delta_v1"


def load_campaign_world(path: Path) -> tuple[CampaignConfig, list[Mapping[str, Any]]]:
    """Resolve campaign worlds and horizons without opening the evaluation seed set.

    Returns:
        The campaign configuration and its resolved scenes with seed fields removed.
    """
    cfg = load_campaign_config(path)
    resolved = _load_campaign_scenarios(replace(cfg, seed_policy=SeedPolicy()))
    return cfg, [
        {key: value for key, value in scene.items() if key != "seeds"} for scene in resolved
    ]


def campaign_scenario_path() -> Path:
    """Use the campaign runner's anchor for repository-relative map references.

    Returns:
        The synthetic scenario path passed to the map loader.
    """
    return get_repository_root() / "scoped_scenarios.json"


def campaign_delta_bounds(scenarios: Sequence[Mapping[str, Any]]) -> tuple[float, float]:
    """Use a common symmetric PPO Box even when a scene has a lower plant speed cap.

    Returns:
        The largest forward and angular limits in the resolved training scenes.
    """
    drives = []
    for scene in scenarios:
        drive = scenario_robot_settings(scene["robot_config"])
        if not isinstance(drive, DifferentialDriveSettings) or plant_reverse_cap(drive) <= 0.0:
            raise ValueError(
                "campaign velocity_delta training requires reverse-capable differential drive"
            )
        drives.append(drive)
    return (
        max(drive.max_linear_speed for drive in drives),
        max(drive.max_angular_speed for drive in drives),
    )


class CampaignVelocityDelta(gym.ActionWrapper):
    """Map a symmetric velocity delta to an acceleration for the live plant."""

    def __init__(self, env: gym.Env, bounds: tuple[float, float]) -> None:
        """Expose policy bounds independently of an individual scene’s plant limits."""
        super().__init__(env)
        high = np.asarray(bounds, dtype=np.float32)
        self.action_space = gym.spaces.Box(low=-high, high=high, dtype=np.float32)

    def action(self, action: np.ndarray) -> np.ndarray:
        """Add the signed delta, clip to the scene's target limits and request acceleration.

        Returns:
            The acceleration command to the existing differential-drive integrator.
        """
        action = np.asarray(action, dtype=float)
        if action.shape != (2,) or not np.isfinite(action).all():
            raise ValueError("velocity_delta requires two finite policy outputs")
        env = cast("RobotEnv", self.env.unwrapped)
        robot = env.simulator.robots[0]
        drive = robot.config
        if not isinstance(drive, DifferentialDriveSettings):
            raise ValueError("campaign velocity_delta requires a differential-drive environment")
        current_speed = np.asarray(robot.current_speed)
        target = np.clip(
            current_speed + action,
            [drive.min_linear_speed, -drive.max_angular_speed],
            [drive.max_linear_speed, drive.max_angular_speed],
        )
        return unicycle_velocity_target_to_acceleration(
            target, current_speed, env.config.sim_config.time_per_step_in_secs
        )


def is_development_seed(seed: int) -> bool:
    """Return whether the seed belongs to a permitted development band."""
    return type(seed) is int and (1001 <= seed <= 1200 or 4001 <= seed <= 4600)


class CampaignPPOPlanner(PPOPlanner):
    """Opt into reverse for a checkpoint written with campaign velocity deltas."""

    def __init__(self, checkpoint: Path, *, device: str = "cpu") -> None:
        """Load a trained checkpoint and require its recorded action schema."""
        super().__init__(
            PPOPlannerConfig(
                model_path=str(checkpoint.resolve()),
                device=device,
                obs_mode="dict",
                action_space="unicycle",
                action_semantics="velocity_delta",
                fallback_to_goal=False,
            )
        )
        if getattr(self._model, "campaign_action_schema", None) != CAMPAIGN_DELTA_SCHEMA:
            self.close()
            raise ValueError("checkpoint lacks the campaign velocity_delta action schema")

    def bind_env(self, env: Any) -> None:
        """Use the speed limits of the scene that will execute this checkpoint."""
        super().bind_env(env)
        drive = bound_drive_settings(env)
        if not isinstance(drive, DifferentialDriveSettings):
            raise ValueError("campaign velocity_delta requires a differential-drive environment")
        self.config.v_max = drive.max_linear_speed
        self.config.omega_max = drive.max_angular_speed
        self._reverse_cap = plant_reverse_cap(drive)


def evaluate_campaign_checkpoint(
    campaign_path: Path, checkpoint: Path, *, scenario_name: str, seed: int, device: str = "cpu"
) -> EpisodeRecordDict:
    """Run one development episode with a retrained policy in the campaign's map runner.

    Returns:
        The benchmark episode record.
    """
    from robot_sf.benchmark.map_runner.map_runner import _run_map_episode  # noqa: PLC0415

    if not is_development_seed(seed):
        raise ValueError("campaign checkpoint evaluation requires a development seed")
    cfg, scenes = load_campaign_world(campaign_path)
    scenario = dict(select_scenario(scenes, scenario_name))
    planner = CampaignPPOPlanner(checkpoint, device=device)

    def build_policy(
        algo: str,
        algo_config: dict[str, Any],
        *,
        robot_kinematics: str | None,
        **_kwargs: Any,
    ) -> tuple[Callable[[dict[str, Any]], tuple[float, float]], dict[str, Any]]:
        def policy(obs: dict[str, Any]) -> tuple[float, float]:
            command = planner.step(obs)
            linear, angular, _ = ppo_action_to_unicycle(
                command, obs, algo_config, robot_kinematics=robot_kinematics
            )
            return linear, angular

        policy.__dict__["_planner_bind_env"] = planner.bind_env
        attach_planner_reset(policy, planner)
        return policy, {"algorithm": algo, **planner.get_metadata()}

    try:
        return _run_map_episode(
            scenario,
            seed,
            horizon=cfg.horizon,
            dt=cfg.dt,
            record_forces=cfg.record_forces,
            snqi_weights=None,
            snqi_baseline=None,
            algo="ppo",
            scenario_path=campaign_scenario_path(),
            observation_mode="socnav_state",
            algo_config={
                "model_path": str(checkpoint.resolve()),
                "action_semantics": "velocity_delta",
                "action_space": "unicycle",
                "fallback_to_goal": False,
                "obs_mode": "dict",
                "profile": "experimental",
            },
            policy_builder=build_policy,
        )
    finally:
        planner.close()
