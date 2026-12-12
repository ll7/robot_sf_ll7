"""
Generate a random policy to test the environment
"""

from loguru import logger

from robot_sf.gym_env.robot_env import RobotEnv


def benchmark():
    """Run a random policy benchmark to test the environment.

    Generates random actions and runs the environment for a fixed
    number of steps, logging episode rewards and progress.
    """
    total_steps = 20000
    env = RobotEnv(debug=True)
    env.reset()
    env.render()

    print("start of simulation")

    episode = 0
    ep_rewards = 0
    for _ in range(total_steps):
        rand_action = env.action_space.sample()
        _, reward, terminated, truncated, _ = env.step(rand_action)
        done = terminated or truncated
        env.render()
        ep_rewards += reward

        if done:
            episode += 1
            logger.info(f"end of episode {episode}, total rewards {ep_rewards}")
            ep_rewards = 0
            _ = env.reset()
    env.close()

    print("end of simulation")


if __name__ == "__main__":
    benchmark()
