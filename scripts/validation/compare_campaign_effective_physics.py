#!/usr/bin/env python3
"""Compare two campaign worlds at reset using a development seed.

Run from the repository root with `python -m scripts.validation.compare_campaign_effective_physics`.
The goal planner probes the live world before any action. Planner entries show
inputs resolved for the policy builder, before adapter construction.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, fields, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, NoReturn

from numpy.linalg import norm

from robot_sf.benchmark.algorithm_metadata import resolve_learned_checkpoint_observation_contract
from robot_sf.benchmark.camera_ready._config import (
    _apply_fixed_campaign_horizon,
    _campaign_scenario_id,
    _load_campaign_scenarios,
    _scenario_with_kinematics,
    load_campaign_config,
)
from robot_sf.benchmark.camera_ready._config_types import SeedPolicy
from robot_sf.benchmark.camera_ready._util import (
    _kinematics_matrix_or_default,
    _latency_stress_metadata,
    _synthetic_actuation_metadata,
)
from robot_sf.benchmark.camera_ready.campaign import _resolve_arm_safety_wrapper
from robot_sf.benchmark.effective_physics import capture_effective_physics
from robot_sf.benchmark.map_runner.map_runner import build_map_policy
from robot_sf.benchmark.map_runner.map_runner_episode import run_map_episode
from robot_sf.benchmark.map_runner.map_runner_identity import _scenario_with_episode_seed_defaults
from robot_sf.benchmark.map_runner_policies.map_runner_policy_resolution import (
    _parse_algo_config,
    resolve_episode_policy_runtime,
)
from robot_sf.benchmark.map_runner_policies.planner_speed_profile import (
    resolve_planner_speed_profile,
)
from robot_sf.common.artifact_paths import get_repository_root

if TYPE_CHECKING:
    from robot_sf.benchmark.camera_ready._config_types import CampaignConfig


class _ProbeComplete(Exception):
    """Stop the runner at its post-reset hook and let it close the environment."""


def _check_development_seed(seed: int) -> None:
    if not (1001 <= seed <= 1200 or 4001 <= seed <= 4600):
        raise ValueError("use a development seed in 1001–1200 or 4001–4600")


def _settings(settings: Any) -> dict[str, Any]:
    """Read settings without derived dataclass caches such as LiDAR ray arrays."""
    return {field.name: getattr(settings, field.name) for field in fields(settings) if field.init}


def _planner_inputs(
    cfg: CampaignConfig, scenario: dict[str, Any], env: Any, seed: int
) -> dict[str, Any]:
    """Resolve the enabled roster's policy inputs without loading any weights."""
    planners = {}
    speed_profile = scenario.get("planner_speed_profile")
    for planner in cfg.planners:
        if not planner.enabled:
            continue
        path = str(planner.algo_config_path) if planner.algo_config_path is not None else None
        algo, inputs = resolve_episode_policy_runtime(
            default_algo=planner.algo,
            algo_config_path=path,
            algo_config=_parse_algo_config(path),
            scenario=scenario,
            seed=seed,
        )
        if speed_profile is not None:
            inputs, _ = resolve_planner_speed_profile(algo, inputs, env=env, profile=speed_profile)
        observation = resolve_learned_checkpoint_observation_contract(
            algo, inputs, observation_mode=planner.observation_mode or cfg.observation_mode
        )
        planners[planner.key] = {
            "algorithm": algo,
            "config_file": _display_path(planner.algo_config_path),
            "inputs": inputs,
            "observation_contract": observation,
            "runner_horizon_override_steps": planner.horizon_override,
            "dt_override_s": planner.dt_override,
            "adapter_impact_eval": planner.adapter_impact_eval,
            "safety_wrapper": _resolve_arm_safety_wrapper(cfg=cfg, planner=planner),
        }
    return planners


def _display_path(path: Path | None) -> str | None:
    """Prefer a repository-relative path for a file inside the repository."""
    if path is None:
        return None
    root = get_repository_root()
    return path.relative_to(root).as_posix() if path.is_relative_to(root) else path.as_posix()


def _world_snapshot(env: Any) -> dict[str, Any]:
    """Read the physics record and the settings it does not cover."""
    config = env.config
    sim = env.simulator
    drive = sim.robots[0].config
    backend = sim.pysf_sim.config
    peds = sim.pysf_sim.peds
    nav = sim.robot_navs[0]
    grid = config.grid_config
    grid_settings = (
        {
            **asdict(grid),
            "channels": [channel.value for channel in grid.channels],
            "dtype": grid.dtype.__name__,
        }
        if grid is not None
        else None
    )
    return {
        "effective_physics": capture_effective_physics(env),
        "robot_drive": {
            **asdict(drive),
            "min_linear_speed": getattr(drive, "min_linear_speed", None),
            "limited_reverse": getattr(drive, "limited_reverse", None),
        },
        "pedestrian_goal_force": asdict(backend.desired_force_config),
        "pedestrian_desired_speeds_m_s": peds.desired_speeds.tolist(),
        "pedestrian_initial_speeds_m_s": norm(sim.ped_vel, axis=1).tolist(),
        "pedestrian_grouping": {
            "enabled": backend.scene_config.enable_group,
            "fraction": sim.config.groups,
            "max_size": sim.config.max_peds_per_group,
            "allocation": sim.config.group_allocation_mode,
        },
        "pedestrian_spawn": {
            "density_per_m2": sim.config.peds_per_area_m2,
            "route_distribution": sim.config.route_spawn_distribution,
            "route_jitter_fraction": sim.config.route_spawn_jitter_frac,
        },
        "initial_state": {
            "robot_pose": sim.robot_poses[0],
            "goals": [list(point) for point in nav.waypoints],
            "completion_policy": nav.completion_policy,
            "pedestrian_positions": sim.ped_pos.tolist(),
            "group_membership": sim._oracle_group_snapshot(),
        },
        "wall_preprocessing_resolution": backend.scene_config.resolution,
        "map": {
            "id": config.map_id,
            "width_m": sim.map_def.width,
            "height_m": sim.map_def.height,
            "wall_segments": sim.map_def.obstacles_pysf,
        },
        "sensing": {
            "environment_observation_mode": config.observation_mode.value,
            "visibility": config.observation_visibility.effective_metadata(),
            "lidar_settings": _settings(config.lidar_config),
            "occupancy_grid_settings": grid_settings,
            "occupancy_grid_in_observation": config.include_grid_in_observation,
            "observation_stack": asdict(config.observation_stack),
        },
        "simulator": {
            "dt_s": sim.config.time_per_step_in_secs,
            "horizon_steps": env.state.max_sim_steps,
            "time_limit_s": sim.config.sim_time_in_secs,
            "goal_radius_m": sim.config.goal_radius,
            "robot_goal_sampling_policy": sim.robot_goal_sampling_policy,
            "action_latency_steps": sim.config.resolved_action_latency_steps,
        },
    }


def snapshot_campaign(
    path: Path, scenario_id: str, seed: int, kinematics: str | None = None
) -> dict[str, Any]:
    """Resolve a campaign scenario, reset it via the map runner and return the witness."""
    _check_development_seed(seed)
    cfg = replace(
        load_campaign_config(path), seed_policy=SeedPolicy(mode="fixed-list", seeds=(seed,))
    )
    modes = _kinematics_matrix_or_default(cfg.kinematics_matrix)
    if kinematics is None and len(modes) == 1:
        kinematics = modes[0]
    if kinematics not in modes:
        raise ValueError(f"{cfg.name}: choose --kinematics from {', '.join(modes)}")

    matches = [
        scenario
        for scenario in _load_campaign_scenarios(cfg)
        if _campaign_scenario_id(scenario) == scenario_id
    ]
    if len(matches) != 1:
        raise ValueError(
            f"{cfg.name}: expected one scenario named {scenario_id!r}, got {len(matches)}"
        )
    scenario = _scenario_with_kinematics(
        matches[0], kinematics=kinematics, holonomic_command_mode=cfg.holonomic_command_mode
    )
    goal = next((p for p in cfg.planners if p.enabled and p.algo == "goal"), None)
    horizon = goal.horizon_override if goal and goal.horizon_override is not None else cfg.horizon
    dt = goal.dt_override if goal and goal.dt_override is not None else cfg.dt
    [scenario] = _apply_fixed_campaign_horizon(
        [scenario],
        horizon=horizon,
        horizon_policy=cfg.horizon_policy,
        protocol_version=cfg.protocol_version,
    )
    scenario = _scenario_with_episode_seed_defaults(scenario, seed=seed)
    schedule = scenario.get("metadata", {}).get("scenario_horizon")

    def capture_at_reset(env: Any, _observation: Any) -> NoReturn:
        world = _world_snapshot(env)
        world.update(
            map_file=scenario.get("map_file"),
            runner={
                "scenario_horizon": schedule,
                "campaign_horizon_steps": cfg.horizon,
                "horizon_argument_steps": horizon,
                "scenario_max_steps": scenario.get("simulation_config", {}).get(
                    "max_episode_steps"
                ),
                "planner_speed_profile": scenario.get("planner_speed_profile"),
                "observation_noise": cfg.observation_noise,
            },
            planner_inputs=_planner_inputs(cfg, scenario, env, seed),
        )
        raise _ProbeComplete(world)

    try:
        run_map_episode(
            scenario,
            seed,
            horizon=horizon,
            dt=dt,
            record_forces=cfg.record_forces,
            snqi_weights=None,
            snqi_baseline=None,
            algo="goal",
            scenario_path=get_repository_root() / "scoped_scenarios.json",
            algo_config_path=str(goal.algo_config_path) if goal and goal.algo_config_path else None,
            observation_mode=(goal.observation_mode if goal else None) or cfg.observation_mode,
            observation_noise=cfg.observation_noise,
            synthetic_actuation_profile=_synthetic_actuation_metadata(
                cfg.synthetic_actuation_profile
            ),
            latency_stress_profile=_latency_stress_metadata(cfg.latency_stress_profile, dt=dt),
            safety_wrapper=_resolve_arm_safety_wrapper(cfg=cfg, planner=goal)
            if goal is not None
            else cfg.safety_wrapper,
            pair_reset_hook=capture_at_reset,
            policy_builder=build_map_policy,
        )
    except _ProbeComplete as probe:
        return probe.args[0]
    raise RuntimeError("The map runner did not reach the post-reset hook")


def _leaves(value: Any, path: str = "") -> dict[str, Any]:
    """Flatten parameter mappings while keeping scalar vectors together."""
    if isinstance(value, dict) and value:
        return {
            leaf: item
            for key, child in value.items()
            for leaf, item in _leaves(child, f"{path}.{key}" if path else key).items()
        }
    if isinstance(value, list) and any(isinstance(item, dict) for item in value):
        return {
            leaf: item
            for index, child in enumerate(value)
            for leaf, item in _leaves(child, f"{path}[{index}]").items()
        }
    return {path: value}


def main(argv: list[str] | None = None) -> int:
    """Print a side-by-side parameter table or the full nested records as JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("left", type=Path, help="first campaign YAML")
    parser.add_argument("right", type=Path, help="second campaign YAML")
    parser.add_argument("--scenario", required=True, help="scenario ID present in both campaigns")
    parser.add_argument("--seed", required=True, type=int, help="development seed")
    parser.add_argument("--kinematics", help="drive type if either campaign lists several")
    parser.add_argument("--json", action="store_true", help="emit nested records as JSON")
    args = parser.parse_args(argv)
    try:
        left = snapshot_campaign(args.left, args.scenario, args.seed, args.kinematics)
        right = snapshot_campaign(args.right, args.scenario, args.seed, args.kinematics)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    if args.json:
        print(
            json.dumps(
                {"scenario": args.scenario, "seed": args.seed, "left": left, "right": right},
                indent=2,
                sort_keys=True,
                allow_nan=False,
            )
        )
    else:
        left_rows, right_rows = _leaves(left), _leaves(right)
        print(f"parameter\t{args.left.name}\t{args.right.name}")
        for path in sorted(left_rows.keys() | right_rows.keys()):
            left_value = json.dumps(left_rows[path], sort_keys=True) if path in left_rows else "—"
            right_value = (
                json.dumps(right_rows[path], sort_keys=True) if path in right_rows else "—"
            )
            print(f"{path}\t{left_value}\t{right_value}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
