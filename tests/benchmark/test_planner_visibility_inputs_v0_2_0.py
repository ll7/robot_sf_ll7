"""Every 0.2.0 planner sees only the pedestrians the visibility model lets through.

The 0.2.0 main campaign turns on the observation visibility model (360 degrees, 10 m,
static and dynamic occlusion, 0.5 s memory). These tests build one small world with
four pedestrians: one in the open, one that hides a second one behind its body
(dynamic occlusion) and one behind a wall (static occlusion). For each of the 12
planners of the main campaign they check through the map-runner policy builder that

* the observation handed to the planner (pedestrian rows and occupancy grid) is the
  same as in a world without the two hidden pedestrians;
* the planner reads no pedestrian state from the environment it is bound to, so its
  first command is the same in both worlds;
* with the visibility model off the same observation includes both hidden pedestrians.

The world is a test fixture, not benchmark evidence.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

from robot_sf.benchmark.map_runner.map_runner import build_map_policy
from robot_sf.benchmark.map_runner_policies.map_runner_actions import (
    policy_command_to_env_action,
)
from robot_sf.benchmark.map_runner_policies.map_runner_policy_resolution import (
    resolve_episode_policy_runtime,
)
from robot_sf.gym_env.environment_factory import make_robot_env
from robot_sf.gym_env.unified_config import ObservationVisibilitySettings
from robot_sf.nav.global_route import GlobalRoute
from robot_sf.nav.map_config import MapDefinition, SinglePedestrianDefinition
from robot_sf.nav.obstacle import Obstacle
from tests.metamorphic.planner_arms import (
    MAP_SIZE,
    _bounds,
    identity,
    robot_env_config,
)

ROOT = Path(__file__).resolve().parents[2]
MAIN = "configs/benchmarks/paper_experiment_matrix_v2_h600_s30_benchmark_data_v0_2_0_main.yaml"
REGISTRY = ROOT / "model/registry.yaml"
SEED = 7

START, GOAL = (3.0, 10.0), (15.0, 10.0)
VISIBLE = {"open": (8.0, 9.0), "occluder": (5.0, 8.0)}
# (5, 8) lies on the robot's line of sight to (7, 6); the wall spans x 5.5-6.0, y 11-13
# and cuts the line of sight to (8, 12.2).
HIDDEN = {"behind_pedestrian": (7.0, 6.0), "behind_wall": (8.0, 12.2)}
WALL = [(5.5, 11.0), (6.0, 11.0), (6.0, 13.0), (5.5, 13.0)]


def _main_campaign() -> dict[str, Any]:
    return yaml.safe_load((ROOT / MAIN).read_text(encoding="utf-8"))


MAIN_PLANNERS = tuple(_main_campaign()["planners"])


def _scene(*, hidden: bool) -> MapDefinition:
    route = GlobalRoute(
        spawn_id=0,
        goal_id=0,
        waypoints=[START, GOAL],
        spawn_zone=(START, START, START),
        goal_zone=(GOAL, GOAL, GOAL),
    )
    placed = {**VISIBLE, **(HIDDEN if hidden else {})}
    pedestrians = [
        SinglePedestrianDefinition(id=name, start=xy, goal=(xy[0], 1.0), speed_m_s=0.5)
        for name, xy in placed.items()
    ]
    return MapDefinition(
        width=MAP_SIZE,
        height=MAP_SIZE,
        obstacles=[Obstacle(WALL)],
        robot_spawn_zones=[(START, START, START)],
        ped_spawn_zones=[],
        robot_goal_zones=[(GOAL, GOAL, GOAL)],
        bounds=_bounds(identity),
        robot_routes=[route],
        ped_goal_zones=[],
        ped_crowded_zones=[],
        ped_routes=[],
        single_pedestrians=pedestrians,
    )


def _env(*, hidden: bool, visibility: bool):
    """Build the map-runner style env with the main campaign's visibility settings.

    Returns:
        The environment and its reset observation.
    """
    config = robot_env_config(_scene(hidden=hidden), max_steps=10)
    settings = dict(_main_campaign()["scenario_overrides"]["observation_visibility"])
    settings["enabled"] = visibility
    config.observation_visibility = ObservationVisibilitySettings(**settings)
    # The release PPO checkpoints expect 64 pedestrian slots.
    config.sim_config.max_total_pedestrians = 64
    env = make_robot_env(config=config, seed=SEED)
    observation, _ = env.reset(seed=SEED)
    return env, observation


def _rows(observation: dict[str, Any]) -> list[tuple[float, float]]:
    count = int(np.asarray(observation["pedestrians_count"]).reshape(-1)[0])
    rows = np.asarray(observation["pedestrians_positions"], dtype=float)[:count]
    return [(round(float(x), 3), round(float(y), 3)) for x, y in rows]


def _assert_same_observation(left: dict[str, Any], right: dict[str, Any]) -> None:
    assert sorted(left) == sorted(right)
    for key in left:
        np.testing.assert_array_equal(np.asarray(left[key]), np.asarray(right[key]), err_msg=key)


class _ReadLog:
    """Forward attribute reads to a target and log their names."""

    def __init__(self, target: Any, log: list[str], prefix: str) -> None:
        object.__setattr__(self, "_target", target)
        object.__setattr__(self, "_log", log)
        object.__setattr__(self, "_prefix", prefix)

    def __getattr__(self, name: str) -> Any:
        self._log.append(self._prefix + name)
        value = getattr(self._target, name)
        if name == "simulator":
            return _ReadLog(value, self._log, "simulator.")
        return value


def _pedestrian_reads(log: list[str]) -> list[str]:
    """Return logged reads of simulator pedestrian state."""
    hits = []
    for entry in log:
        name = entry.rsplit(".", 1)[-1].lower()
        if name.startswith("ped") or "pedestrian" in name or "pysf" in name:
            hits.append(entry)
    return hits


def _missing_checkpoint(algo_config: dict[str, Any]) -> str | None:
    """Name a registry checkpoint the planner needs that is not staged locally."""
    entries = {
        entry["model_id"]: entry
        for entry in yaml.safe_load(REGISTRY.read_text(encoding="utf-8"))["models"]
    }
    for key in ("model_id", "predictive_model_id"):
        model_id = algo_config.get(key)
        if not model_id:
            continue
        local = entries.get(model_id, {}).get("local_path")
        if local and not (ROOT / local).exists():
            return f"{model_id} not staged at {local}"
    return None


def _bound_policy(planner: dict[str, Any], env: Any, log: list[str]):
    profile = planner.get("algo_config")
    algo, algo_config = resolve_episode_policy_runtime(
        default_algo=planner["algo"],
        algo_config_path=str(ROOT / profile) if profile else None,
        scenario={
            "robot_config": {"legacy_release_0_0_8": False},
            "simulation_config": {"ped_radius": env.env_config.sim_config.ped_radius},
        },
        seed=SEED,
        config_root=ROOT,
    )
    missing = _missing_checkpoint(algo_config)
    if missing:
        pytest.skip(missing)
    policy, _meta = build_map_policy(algo, dict(algo_config), robot_kinematics="differential_drive")
    bind_env = getattr(policy, "_planner_bind_env", None)
    if callable(bind_env):
        bind_env(_ReadLog(env, log, "env."))
    reset = getattr(policy, "reset", None)
    if callable(reset):
        try:
            reset(seed=SEED)
        except TypeError:
            reset()
    return policy


def test_visibility_model_removes_both_hidden_pedestrians_from_the_observation() -> None:
    env_hidden, observation_hidden = _env(hidden=True, visibility=True)
    env_absent, observation_absent = _env(hidden=False, visibility=True)
    try:
        positions = {tuple(p) for p in np.asarray(env_hidden.simulator.ped_pos, dtype=float)}
        assert {tuple(map(float, xy)) for xy in HIDDEN.values()} <= positions
        assert sorted(_rows(observation_hidden)) == sorted(VISIBLE.values())
        # Rows, velocities, count and the occupancy grid's pedestrian channel all match a
        # world in which the hidden pedestrians do not exist.
        _assert_same_observation(observation_hidden, observation_absent)
    finally:
        env_hidden.close()
        env_absent.close()


def test_without_the_visibility_model_the_observation_holds_every_pedestrian() -> None:
    env_hidden, observation_hidden = _env(hidden=True, visibility=False)
    env_absent, observation_absent = _env(hidden=False, visibility=False)
    try:
        assert sorted(_rows(observation_hidden)) == sorted([*VISIBLE.values(), *HIDDEN.values()])
        assert not np.array_equal(
            observation_hidden["occupancy_grid"], observation_absent["occupancy_grid"]
        )
    finally:
        env_hidden.close()
        env_absent.close()


def test_main_campaign_roster_is_covered() -> None:
    assert len(MAIN_PLANNERS) == 12
    assert _main_campaign()["scenario_overrides"]["observation_visibility"]["enabled"] is True


@pytest.mark.parametrize("planner", MAIN_PLANNERS, ids=lambda entry: entry["key"])
def test_planner_reads_no_hidden_pedestrian(planner: dict[str, Any]) -> None:
    env_hidden, observation_hidden = _env(hidden=True, visibility=True)
    env_absent, observation_absent = _env(hidden=False, visibility=True)
    log: list[str] = []
    try:
        policy_hidden = _bound_policy(planner, env_hidden, log)
        policy_absent = _bound_policy(planner, env_absent, [])
        command_hidden = policy_hidden(observation_hidden)
        command_absent = policy_absent(observation_absent)
        np.testing.assert_array_equal(
            np.asarray(command_hidden, dtype=float), np.asarray(command_absent, dtype=float)
        )
        # Keep planning for two more steps: a planner that kept a handle to the simulator
        # would read pedestrian state now.
        config = env_hidden.env_config
        observation, command = observation_hidden, command_hidden
        for _ in range(2):
            action = policy_command_to_env_action(env=env_hidden, config=config, command=command)
            observation, *_ = env_hidden.step(action)
            command = policy_hidden(observation)
        assert _pedestrian_reads(log) == []
    finally:
        env_hidden.close()
        env_absent.close()
