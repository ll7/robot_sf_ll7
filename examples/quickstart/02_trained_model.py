"""Let a bundled PPO policy drive one episode in a setting that approximates its training.

Usage:
    uv run python examples/quickstart/02_trained_model.py

Prerequisites:
    - model/ppo_model_retrained_10m_2025-02-01.zip (bundled)

Expected Output:
    - Prints the progress along the route while the policy drives.
    - Reports how the episode ended and that the policy chose every step.

Limitations:
    - The policy dates from February 2025. It reads a LiDAR scan and the way to the next
      waypoint, and it drives a robot of 1.0 m radius. The 0.2.0 campaigns use another robot
      and other observations, so this policy is not one of their planners.
    - It can speed up and steer but not brake, and it often touches people or walls. From 12
      starts it arrived twice. The seed below is one of these two.
    - `ROBOT_SF_EXAMPLES_MAX_STEPS` shortens the episode.

References:
    - model/registry.md
    - docs/dev_guide.md#quickstart
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

# This import also prepares PyTorch, so it has to precede Stable-Baselines3.
from robot_sf.common.seed import set_global_seed
from robot_sf.gym_env.environment_factory import make_robot_env
from robot_sf.gym_env.unified_config import RobotSimulationConfig
from robot_sf.robot.differential_drive import DifferentialDriveSettings
from robot_sf.sensor.goal_sensor import TARGET_DISTANCE_CAP_M
from robot_sf.sensor.range_sensor import LidarScannerSettings
from robot_sf.sim.sim_config import SimulationSettings

if TYPE_CHECKING:
    from stable_baselines3 import PPO

    from robot_sf.gym_env.robot_env import RobotEnv

MODEL_PATH = Path(__file__).resolve().parents[2] / "model/ppo_model_retrained_10m_2025-02-01.zip"
SEED = 1007
REPORT_EVERY = 100


class PolicyMismatchError(RuntimeError):
    """The weights do not load or do not fit the environment."""


def _step_budget(default: int) -> int:
    """Return a smaller step budget when the example runs in smoke mode."""
    override = os.environ.get("ROBOT_SF_EXAMPLES_MAX_STEPS")
    if override:
        try:
            return max(1, int(override))
        except ValueError:  # pragma: no cover - defensive guard
            pass
    if os.environ.get("ROBOT_SF_FAST_DEMO", "0") == "1":
        return min(default, 4)
    return default


def training_config() -> RobotSimulationConfig:
    """Return settings that approximate the training of the policy.

    In training an action changed the speed at once, and the robot covered half the distance
    that its speed reading promised. A top speed of 1.0 instead of 2.0 m/s and acceleration
    limits that allow the full change within one step of 0.1 s give the same motion.

    Three differences remain. The LiDAR noise of the training is left out, because no seed
    controls it: 0.5 % of the rays were lost and 0.2 % shortened. The stacked sensor history
    starts with copies of the first reading, in training it started with zeros. Goal distances
    are clipped at 50 m, in training they were not.
    """
    return RobotSimulationConfig(
        sim_config=SimulationSettings(
            stack_steps=3, difficulty=0, ped_density_by_difficulty=[0.04]
        ),
        lidar_config=LidarScannerSettings(scan_noise=[0.0, 0.0]),
        robot_config=DifferentialDriveSettings(
            radius=1.0,
            max_linear_speed=1.0,
            max_angular_speed=0.5,
            max_linear_accel=10.0,
            max_linear_decel=10.0,
            max_angular_accel=5.0,
        ),
    )


def load_policy(env: RobotEnv) -> PPO:
    """Load the bundled policy and stop unless it fits the environment.

    Returns:
        The policy, on the CPU.
    """
    from stable_baselines3 import PPO

    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"The trained model is missing: {MODEL_PATH}")
    try:
        policy = PPO.load(MODEL_PATH, device="cpu")
    except Exception as error:
        # The library raises many types here, among them ValueError, RuntimeError and KeyError.
        raise PolicyMismatchError(
            f"The weights do not load: {MODEL_PATH}\n  {type(error).__name__}: {error}"
        ) from error
    if policy.observation_space != env.observation_space:
        raise PolicyMismatchError(
            "The policy cannot read this environment's observation.\n"
            f"  trained with: {policy.observation_space}\n"
            f"  offered:      {env.observation_space}"
        )
    return policy


def drive(max_steps: int) -> dict[str, Any]:
    """Run one episode in which the policy chooses every command.

    Returns:
        How the episode ended, the steps, the steps chosen by the policy and the route progress.
    """
    set_global_seed(SEED)
    env = make_robot_env(config=training_config(), seed=SEED, debug=False)
    try:
        policy = load_policy(env)
        # The policy names a change of speed per step, the environment expects an acceleration.
        to_acceleration = env.action_space.high / policy.action_space.high
        observation, _ = env.reset(seed=SEED)
        # Goal distances were divided by the size of the map in training, now by a fixed cap.
        # The factor corrects distances up to the cap. Longer ones stay clipped.
        distance_scale = TARGET_DISTANCE_CAP_M / env.simulator.map_def.max_target_dist
        route = env.simulator.robot_navs[0]
        waypoints = len(route.waypoints)
        steps = policy_steps = 0
        outcome = "still driving"
        while steps < max_steps:
            observation["drive_state"][:, 2] *= distance_scale
            # Sampling is how the policy drove in training. Its mean action often stands still.
            action, _ = policy.predict(observation, deterministic=False)
            policy_steps += 1
            observation, _, terminated, truncated, info = env.step(action * to_acceleration)
            steps += 1
            if steps % REPORT_EVERY == 0:
                print(f"  {steps * 0.1:5.1f} s: waypoint {route.waypoint_id + 1} of {waypoints}")
            if terminated or truncated:
                outcome = _outcome(info["meta"])
                break
        return {
            "outcome": outcome,
            "steps": steps,
            "policy_steps": policy_steps,
            "waypoints_reached": route.waypoint_id,
            "waypoints": waypoints,
        }
    finally:
        env.close()


def _outcome(meta: dict[str, Any]) -> str:
    """Return the end of the episode in words."""
    for key, text in (
        ("is_route_complete", "arrived"),
        ("is_pedestrian_collision", "touched a person"),
        ("is_obstacle_collision", "touched a wall"),
        ("is_timesteps_exceeded", "ran out of time"),
    ):
        if meta.get(key):
            return text
    return "ended"


def main() -> int:
    """Run the example and return the exit code."""
    print(f"Driving with {MODEL_PATH.name}")
    try:
        result = drive(_step_budget(2000))
    except (FileNotFoundError, PolicyMismatchError) as error:
        print(f"The trained model cannot drive here. {error}", file=sys.stderr)
        return 1
    print(f"The robot {result['outcome']} after {result['steps'] * 0.1:.1f} s.")
    print(f"Steps driven by the policy: {result['policy_steps']} of {result['steps']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
