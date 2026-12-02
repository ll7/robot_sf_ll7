"""Low-overhead process timers around the episode boundaries under study."""

import time
from collections import Counter
from contextlib import ExitStack, contextmanager
from functools import wraps
from unittest.mock import patch

from pysocialforce import forces
from pysocialforce.simulator import Simulator as ForceSimulator

from robot_sf.benchmark.map_runner import map_runner_episode
from robot_sf.nav.navigation import RouteNavigator
from robot_sf.nav.occupancy_grid import OccupancyGrid
from robot_sf.robot.differential_drive import DifferentialDriveRobot
from robot_sf.robot.robot_state import RobotState
from robot_sf.sim.simulator import Simulator


@contextmanager
def stage_times():
    """Track nested phase CPU time and call counts for a single in-process worker."""
    seconds: Counter = Counter()
    active: Counter = Counter()
    calls: Counter = Counter()

    def attach(stack, owner, name, key, *, inside=None, outside=None):
        target = getattr(owner, name)

        @wraps(target)
        def timed(*args, **kwargs):
            if (inside is not None and not active[inside]) or active[outside]:
                return target(*args, **kwargs)
            started = time.process_time()
            active[key] += 1
            try:
                return target(*args, **kwargs)
            finally:
                active[key] -= 1
                if not active[key]:
                    seconds[key] += time.process_time() - started
                    calls[key] += 1

        stack.enter_context(patch.object(owner, name, timed))

    with ExitStack() as stack:
        attach(stack, map_runner_episode, "_execute_step_loop", "loop")
        attach(stack, map_runner_episode, "_step_policy_inference", "inference", inside="loop")
        for name in (
            "apply_observation_noise",
            "merge_observation_noise_stats",
            "_apply_tracking_precision_to_observation",
            "evaluate_effective_view_integrity",
        ):
            attach(stack, map_runner_episode, name, "policy_prep", inside="inference")
        attach(stack, Simulator, "step_once", "plant", inside="loop")
        attach(stack, DifferentialDriveRobot, "apply_action", "robot_dynamics", inside="plant")
        attach(stack, RouteNavigator, "update_position", "navigation", inside="plant")
        attach(stack, ForceSimulator, "compute_forces", "fast_pysf_forces", inside="plant")
        attach(
            stack,
            forces.SocialForce,
            "__call__",
            "pair_force_including_search",
            inside="fast_pysf_forces",
        )
        attach(stack, forces.ObstacleForce, "__call__", "wall_force", inside="fast_pysf_forces")
        attach(stack, RobotState, "step", "observation_state", inside="loop")
        attach(
            stack,
            OccupancyGrid,
            "generate",
            "occupancy_generation",
            inside="loop",
            outside="observation_state",
        )
        attach(
            stack,
            OccupancyGrid,
            "to_observation",
            "occupancy_export",
            inside="loop",
            outside="observation_state",
        )
        result: dict = {}
        yield result

    pedestrian = seconds["plant"] - seconds["robot_dynamics"] - seconds["navigation"]
    sensing = sum(
        seconds[name]
        for name in ("observation_state", "occupancy_generation", "occupancy_export", "policy_prep")
    )
    decision = seconds["inference"] - seconds["policy_prep"]
    result.update(seconds)
    result.update(
        pedestrian=pedestrian,
        sensing=sensing,
        decision_boundary=decision,
        decision_calls=calls["inference"],
        runner_and_navigation_residual=(
            seconds["loop"] - pedestrian - sensing - decision - seconds["robot_dynamics"]
        ),
    )
