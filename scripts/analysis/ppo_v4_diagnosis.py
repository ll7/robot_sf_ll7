"""Measure the v4 A PPO policy on paired development runs."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import multiprocessing
import subprocess
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import yaml
from loguru import logger

from robot_sf.baselines.ppo import CAMPAIGN_DELTA_SCHEMA, PPOPlanner
from robot_sf.benchmark.camera_ready._config import _apply_scenario_horizon_schedule
from robot_sf.benchmark.map_runner.map_runner_env import build_env_config
from robot_sf.benchmark.map_runner.map_runner_identity import _scenario_with_episode_seed_defaults
from robot_sf.benchmark.map_runner.map_runner_observations import normalize_map_observation
from robot_sf.benchmark.map_runner_policies.map_runner_actions import policy_command_to_env_action
from robot_sf.benchmark.map_runner_policies.map_runner_policy_resolution import (
    _apply_world_pedestrian_radius,
)
from robot_sf.benchmark.map_runner_policies.planner_speed_profile import (
    resolve_planner_speed_profile,
)
from robot_sf.gym_env.environment_factory import make_robot_env
from robot_sf.models import get_registry_entry, resolve_model_path, sha256_of_file
from robot_sf.planner.drive_rollout import native_drive_rollout
from robot_sf.planner.guarded_ppo import (
    GuardedPPOAdapter,
    build_guarded_ppo_config,
    build_guarded_ppo_fallback,
)
from robot_sf.planner.kinematics_model import (
    bind_projection_to_plant,
    resolve_benchmark_kinematics_model,
)
from robot_sf.robot.action_adapters import unicycle_velocity_target_to_acceleration
from robot_sf.robot.reverse_drive import plant_reverse_cap
from robot_sf.training.scenario_loader import load_scenarios


@dataclass(frozen=True)
class Command:
    """Velocity stages in m/s and rad/s, with acceleration in m/s² and rad/s²."""

    delta: np.ndarray
    target: tuple[float, float]
    acceleration: np.ndarray
    reachable: tuple[float, float]


def map_command(mean, action_space, planner, robot, dt, *, observed_speed=None):
    """Trace the actor mean through the benchmark drive path.

    Returns:
        Clipped delta, bounded velocity target, acceleration and one-step velocity.
    """
    if np.shape(mean) != (2,) or not np.isfinite(mean).all():
        raise ValueError("Expected two finite actor means")
    delta = np.clip(mean, action_space.low, action_space.high)
    speed = np.asarray(robot.current_speed)
    policy_speed = speed if observed_speed is None else np.asarray(observed_speed, dtype=float)
    action = planner._action_vec_to_dict_from_array(delta, policy_speed)
    target = (action["v"], action["omega"])
    acceleration = unicycle_velocity_target_to_acceleration(target, speed, dt, drive=robot.config)
    reachable = robot.movement._robot_velocity(robot.current_speed, acceleration, dt)
    return Command(delta, target, acceleration, reachable)


def perturb_observation(observation, variant, *, shift=None):
    """Copy the model input and apply one controlled change."""
    if variant not in PROBES and variant != "translate":
        raise ValueError(f"Unknown observation perturbation {variant}")
    result = {key: value.copy() for key, value in observation.items()}
    count = int(result["pedestrians_count"].item())
    positions = result["pedestrians_positions"]
    velocities = result["pedestrians_velocities"]
    if variant in {"walls", "people"}:
        grid = result["occupancy_grid"]
        walls, people, _, combined = result["occupancy_grid_meta_channel_indices"]
        grid[walls if variant == "walls" else people].fill(0)
        np.maximum(grid[walls], grid[people], out=grid[combined])
    if variant in {"list", "people"}:
        positions.fill(0)
        velocities.fill(0)
        result["pedestrians_count"].fill(0)
    elif variant == "velocities":
        velocities[:count] = 0
    elif variant == "reverse_velocities":
        velocities[:count] *= -1
    elif variant == "swap":
        if count >= 2:
            positions[[0, 1]] = positions[[1, 0]]
            velocities[[0, 1]] = velocities[[1, 0]]
    elif variant == "translate":
        for key in ("robot_position", "goal_current", "occupancy_grid_meta_robot_pose"):
            result[key][:2] += shift
        # Zero is the absent-next-waypoint sentinel in this checkpoint.
        result["goal_next"] += np.asarray(shift) * bool(result["goal_next"].any())
        positions[:count] += shift
    return result


MODEL_ID = "ppo_release_contract_b_v0_2_0_impulse_selected_a"
WORLD = Path(
    "configs/benchmarks/paper_experiment_matrix_v2_h600_s30_benchmark_data_v0_2_0_main.yaml"
)
GUARD = Path("configs/algos/guarded_ppo_release_v0_2_0_retrained.yaml")
SCENARIOS = (
    "classic_bottleneck_low",
    "classic_bottleneck_medium",
    "classic_bottleneck_high",
    "classic_doorway_low",
    "classic_doorway_high",
    "classic_group_crossing_medium",
    "francis2023_blind_corner",
    "francis2023_narrow_hallway",
    "francis2023_pedestrian_overtaking",
    "francis2023_frontal_approach",
    "francis2023_intersection_wait",
    "francis2023_narrow_doorway",
)
ARMS = ("reference", "walls", "people", "velocities", "guard", "guard_escape")
PROBES = ("walls", "list", "people", "velocities", "reverse_velocities", "swap", "noop")
EPS = 1e-5


def development_seed(value: str) -> int:
    """Accept only the authorized development interval."""
    seed = int(value)
    if not 1001 <= seed <= 1200:
        raise argparse.ArgumentTypeError("Use a development seed between 1001 and 1200")
    return seed


def experiment_scenarios():
    """Apply the authored world and horizon settings without loading a seed manifest."""
    world = yaml.safe_load(WORLD.read_text())
    matrix = Path(world["scenario_matrix"])
    scenes = {scene["name"]: scene for scene in load_scenarios(matrix)}
    selected = []
    for name in SCENARIOS:
        scene = {key: value for key, value in scenes[name].items() if key != "seeds"}
        for section, values in world["scenario_defaults"].items():
            scene[section] = {**values, **scene.get(section, {})}
        for section, values in world["scenario_overrides"].items():
            scene[section] = (
                {**scene.get(section, {}), **values} if isinstance(values, dict) else values
            )
        selected.append(scene)
    selected = _apply_scenario_horizon_schedule(
        selected,
        schedule_path=Path(world["scenario_horizons"]),
        expected_sha256=world["scenario_horizons_sha256"],
        protocol_version=world["protocol_version"],
    )
    return matrix, float(world["dt"]), selected


def make_planner():
    """Load the selected CPU policy and verify its registry identity and action schema."""
    entry = get_registry_entry(MODEL_ID)
    path = resolve_model_path(MODEL_ID)
    if path.stat().st_size != entry["size_bytes"] or sha256_of_file(path) != entry["sha256"]:
        raise ValueError("Selected weights differ from the registry")
    planner = PPOPlanner(
        {
            "model_id": MODEL_ID,
            "device": "cpu",
            "obs_mode": "dict",
            "action_space": "unicycle",
            "deterministic": True,
            "fallback_to_goal": False,
        }
    )
    model = planner._model
    if model is None or planner.get_metadata()["status"] != "ok":
        raise RuntimeError("The selected PPO model failed to load")
    if (
        model.campaign_action_schema != CAMPAIGN_DELTA_SCHEMA
        or model.policy.squash_output
        or model.action_space.shape != (2,)
        or not np.allclose(model.action_space.high, [1.67, 1.0], rtol=0, atol=EPS)
        or not np.array_equal(model.action_space.low, -model.action_space.high)
    ):
        raise ValueError("Unexpected action contract for v4 A")
    model.policy.set_training_mode(False)
    return planner


def ready_observation(planner, observation, robot, dt):
    """Check all declared fields before alignment can synthesize values."""
    model_spaces = planner._model.observation_space.spaces
    if any(key not in observation or observation[key] is None for key in model_spaces):
        raise ValueError("A required checkpoint input is missing")
    fitted = planner._build_model_obs_dict(observation)
    for key, space in model_spaces.items():
        field = fitted[key]
        if field.shape != space.shape or field.dtype != space.dtype or not np.isfinite(field).all():
            raise ValueError(f"Invalid checkpoint input {key}")
    grid = fitted["occupancy_grid"]
    indices = fitted["occupancy_grid_meta_channel_indices"]
    count = fitted["pedestrians_count"].item()
    if (
        grid.shape != (3, 160, 160)
        or set(indices[[0, 1, 3]]) != {0, 1, 2}
        or not np.isclose(fitted["occupancy_grid_meta_resolution"].item(), 0.2)
        or fitted["occupancy_grid_meta_use_ego_frame"].item() != 1
        or not np.isclose(fitted["sim_timestep"].item(), dt)
        or not np.allclose(fitted["robot_speed"], robot.current_speed, rtol=0, atol=EPS)
        or not (0 <= count <= len(fitted["pedestrians_positions"]) and count == int(count))
    ):
        raise ValueError("Grid, count, timestep or speed differs from the checkpoint contract")
    return fitted


def actor_means(model, observations):
    """Run the deterministic policy distribution before the SB3 action clip."""
    payload = (
        observations[0]
        if len(observations) == 1
        else {key: np.stack([obs[key] for obs in observations]) for key in observations[0]}
    )
    tensor, _ = model.policy.obs_to_tensor(payload)
    with torch.inference_mode():
        means = model.policy.get_distribution(tensor).mode().cpu().numpy()
    if means.shape != (len(observations), 2) or not np.isfinite(means).all():
        raise ValueError("Invalid deterministic PPO prediction")
    return means


def translation(observation):
    """Pick a common nonzero translation inside the map for all valid positions."""
    count = int(observation["pedestrians_count"].item())
    points = np.vstack(
        [
            observation["robot_position"],
            observation["goal_current"],
            observation["pedestrians_positions"][:count],
        ]
    )
    for shift in ((0.5, 0.0), (-0.5, 0.0), (0.0, 0.5), (0.0, -0.5)):
        shifted = points + shift
        if (shifted >= 0).all() and (shifted <= observation["map_size"]).all():
            return shift
    raise ValueError("No half-meter translation fits the last-waypoint observation")


def segment_clearances(points, segments, radius):
    """Compute free wall clearance, including the simulator's outer boundary."""
    starts = segments[:, 0]
    direction = segments[:, 1] - starts
    relative = np.atleast_2d(points)[:, None, :] - starts
    norm = np.sum(direction**2, axis=1)
    fraction = np.clip(np.sum(relative * direction, axis=2) / np.where(norm, norm, 1), 0, 1)
    return (
        np.min(np.linalg.norm(relative - fraction[:, :, None] * direction, axis=2), axis=1) - radius
    )


def brake_clearance(robot, dt, segments):
    """Sample the native drive path for one hold step followed by braking."""
    speed, turn = robot.current_speed
    points, _, _ = native_drive_rollout(np.array([[speed, turn]]), robot.config, speed, turn, dt)
    (x, y), angle = robot.pose
    c, s = np.cos(angle), np.sin(angle)
    world = np.vstack(([x, y], points @ np.array([[c, s], [-s, c]]) + [x, y]))
    return float(segment_clearances(world, segments, robot.config.radius).min())


def position_context(env, robot, segments):
    """Measure physical distance and progress for reporting only."""
    sim = env.simulator
    radius = robot.config.radius
    pos = np.asarray(robot.pos)
    physical = np.asarray(sim.ped_pos).reshape(-1, 2)
    ped_clearance = np.linalg.norm(physical - pos, axis=1) - radius - sim.config.ped_radius
    nav = sim.robot_navs[0]
    remaining = np.asarray(nav.waypoints[nav.waypoint_id :]).reshape(-1, 2)
    route = np.vstack([pos, remaining])
    return {
        "wall": float(segment_clearances(pos, segments, radius)[0]),
        "pedestrian": float(ped_clearance.min()) if len(ped_clearance) else None,
        "waypoint": int(nav.waypoint_id),
        "route_remaining": float(np.linalg.norm(np.diff(route, axis=0), axis=1).sum()),
    }


def visible_motion(robot, obs):
    """Classify nearby visible pedestrians by speed and radial motion."""
    pos = np.asarray(robot.pos)
    count = int(obs["pedestrians_count"].item())
    relative = obs["pedestrians_positions"][:count] - pos
    velocity = obs["pedestrians_velocities"][:count]
    distances = np.linalg.norm(relative, axis=1)
    moving = (distances < 3) & (np.linalg.norm(velocity, axis=1) > 0.05)
    # Radial component of world pedestrian velocity relative to a stationary robot position.
    c, s = np.cos(robot.pose[1]), np.sin(robot.pose[1])
    radial = np.sum((velocity @ np.array([[c, s], [-s, c]])) * relative, axis=1)
    return {
        "moving_pedestrian": bool(moving.any()),
        "approaching": bool((moving & (radial < -0.05 * distances)).any()),
        "receding": bool((moving & (radial > 0.05 * distances)).any()),
        "visible_count": count,
    }


def command_row(mean, stages):
    """Serialize all command stages with signed linear and angular components."""
    return {
        "mean": mean.tolist(),
        "delta": stages.delta.tolist(),
        "target": stages.target,
        "acceleration": stages.acceleration.tolist(),
        "reachable": stages.reachable,
    }


def same_state_probes(planner, robot, dt, observation, mean, *, final_waypoint):
    """Measure changed inputs against an unchanged copy in one inference batch."""
    variants = {name: perturb_observation(observation, name) for name in PROBES}
    if final_waypoint:
        variants["translate"] = perturb_observation(
            observation, "translate", shift=translation(observation)
        )
    model = planner._model
    means = actor_means(model, list(variants.values()))
    if not np.allclose(means[list(variants).index("noop")], mean, atol=EPS, rtol=EPS):
        raise ValueError("Unchanged observation produced a different actor mean")
    return {
        name: command_row(
            other,
            map_command(
                other,
                model.action_space,
                planner,
                robot,
                dt,
                observed_speed=observation["robot_speed"],
            ),
        )
        for name, other in zip(variants, means, strict=True)
    }


def make_guard(config, scene, env, seed, *, escape):
    """Build the release guard with the runtime world radius and optional escape."""
    effective = _apply_world_pedestrian_radius("guarded_ppo", config, scene)
    effective = {
        **effective,
        "fallback_risk_dwa": {**effective["fallback_risk_dwa"], "progress_escape_enabled": escape},
    }
    guard = GuardedPPOAdapter(
        config=build_guarded_ppo_config(effective),
        fallback_adapter=build_guarded_ppo_fallback(effective),
    )
    guard.bind_env(env)
    guard.reset(seed=seed)
    return guard


def reset_signature(env, obs):
    """Hash the visible input, full simulated start and route for pairing."""
    digest = hashlib.sha256()
    sim = env.simulator
    for value in (
        sim.ped_pos,
        sim.ped_vel,
        sim.robot_navs[0].waypoints,
        *(obs[key] for key in sorted(obs)),
    ):
        digest.update(np.asarray(value).tobytes())
    return digest.hexdigest()


def episode_step(env, planner, guard, arm, raw, segments, step, *, projection):
    """Execute one action and keep counterfactual commands off the live plant."""
    dt = env.env_config.sim_config.time_per_step_in_secs
    robot = env.simulator.robots[0]
    obs = ready_observation(planner, raw, robot, dt)
    model = planner._model
    input_obs = perturb_observation(obs, arm) if arm in {"walls", "people", "velocities"} else obs
    mean = actor_means(model, [input_obs])[0]
    stages = map_command(
        mean, model.action_space, planner, robot, dt, observed_speed=obs["robot_speed"]
    )
    if step == 0 and input_obs is obs:
        actual = planner.step(normalize_map_observation(raw))
        if not np.allclose([actual["v"], actual["omega"]], stages.target, rtol=0, atol=EPS):
            raise ValueError("Measured target disagrees with the standard PPO adapter")
    context = {
        **position_context(env, robot, segments),
        **visible_motion(robot, obs),
        "brake_clearance": brake_clearance(robot, dt, segments),
    }
    row = {
        **context,
        **command_row(mean, stages),
        "step": step + 1,
        "before": robot.current_speed,
        "observed_before": obs["robot_speed"].tolist(),
    }
    if arm == "reference":
        nav = env.simulator.robot_navs[0]
        row["probes"] = same_state_probes(
            planner, robot, dt, obs, mean, final_waypoint=nav.waypoint_id == len(nav.waypoints) - 1
        )
    selected = stages.target
    if guard is not None:
        decision = guard.choose_command_decision(normalize_map_observation(raw), selected)
        selected = decision.filtered_action
        row["guard"] = {
            "decision": decision.decision_label,
            "reason": decision.intervention_reason,
            "constraints": decision.violated_constraints,
            "intervened": decision.intervened,
            "best_effort": decision.hard_constraint_violation,
        }
    selected = projection.project(selected)
    native = policy_command_to_env_action(env=env, config=env.env_config, command=selected)
    expected = robot.movement._robot_velocity(robot.current_speed, native, dt)
    new_obs, _, terminated, truncated, info = env.step(native)
    row.update(selected=selected, applied=robot.current_speed, applied_acceleration=native.tolist())
    if not np.allclose(row["applied"], expected, rtol=0, atol=EPS):
        raise ValueError("Live drive did not execute the traced command")
    return row, new_obs, terminated, truncated, info


def episode_outcome(row, success, terminated, exhausted):
    """Give contact priority and refuse an unexplained termination."""
    if row["wall_contact"] and row["pedestrian_contact"]:
        return "both_contacts"
    if row["wall_contact"]:
        return "wall"
    if row["pedestrian_contact"]:
        return "pedestrian"
    if success:
        return "goal"
    if exhausted:
        return "timeout"
    if terminated:
        raise ValueError("Episode terminated without a known outcome")
    return None


def episode_config(matrix, dt, scene, seed):
    """Build the environment at the selected episode budget."""
    seed = development_seed(str(seed))
    runtime_scene = _scenario_with_episode_seed_defaults({**scene, "seeds": [seed]}, seed=seed)
    config = build_env_config(runtime_scene, scenario_path=matrix)
    steps = int(scene["simulation_config"]["max_episode_steps"])
    config.sim_config.time_per_step_in_secs = dt
    config.sim_config.episode_step_limit = steps
    config.sim_config.sim_time_in_secs = steps * dt
    return config


def roll_episode(planner, matrix, dt, scene, seed, arm, guard_config):
    """Run one arm from a fresh reset, ending at first contact or route completion."""
    config = episode_config(matrix, dt, scene, seed)
    steps = config.sim_config.episode_step_limit
    env = make_robot_env(config=config, seed=seed, debug=False)
    guard = None
    try:
        raw, _ = env.reset(seed=seed)
        robot = env.simulator.robots[0]
        planner.bind_env(env)
        planner.reset(seed=seed)
        algo = "guarded_ppo" if arm.startswith("guard") else "ppo"
        bound_config, _ = resolve_planner_speed_profile(
            algo, guard_config, env=env, profile=scene["planner_speed_profile"]
        )
        projection = bind_projection_to_plant(
            resolve_benchmark_kinematics_model(
                robot_kinematics="differential_drive", command_limits=bound_config
            ),
            plant_reverse_cap(robot.config),
        )
        if algo == "guarded_ppo":
            guard = make_guard(bound_config, scene, env, seed, escape=arm == "guard_escape")
        segments = np.asarray(list(env.simulator.iter_obstacle_segments()), dtype=float)
        if segments.ndim != 3 or segments.shape[1:] != (2, 2) or not np.isfinite(segments).all():
            raise ValueError("Missing or invalid simulator wall geometry")
        start = reset_signature(env, raw)
        rows = []
        for step in range(steps):
            row, raw, done, truncated, info = episode_step(
                env, planner, guard, arm, raw, segments, step, projection=projection
            )
            after = position_context(env, robot, segments)
            meta = info["meta"]
            row.update(
                post_wall=after["wall"],
                post_pedestrian=after["pedestrian"],
                post_route_remaining=after["route_remaining"],
                wall_contact=bool(meta["is_obstacle_collision"]),
                pedestrian_contact=bool(meta["is_pedestrian_collision"]),
            )
            rows.append(row)
            outcome = episode_outcome(row, info["success"], done, truncated or step + 1 == steps)
            if outcome:
                break
        return {
            "arm": arm,
            "reset": start,
            "outcome": outcome,
            "steps": rows,
            "horizon": steps,
            "guard_reasons": dict(
                Counter(
                    row["guard"]["reason"]
                    for row in rows
                    if "guard" in row and row["guard"]["intervened"]
                )
            ),
        }
    finally:
        if guard is not None:
            guard.close()
        env.close()


def init_worker():
    """Load one reusable model per CPU worker."""
    global WORKER_PLANNER
    logger.remove()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    WORKER_PLANNER = make_planner()


def run_pair(out, matrix, dt, scene, seed):
    """Write all six arms together only after their reset signatures agree."""
    seed = development_seed(str(seed))
    config = yaml.safe_load(GUARD.read_text())
    episodes = [roll_episode(WORKER_PLANNER, matrix, dt, scene, seed, arm, config) for arm in ARMS]
    name = scene["name"]
    if len({episode["reset"] for episode in episodes}) != 1:
        raise ValueError(f"Different reset states for {name} at development seed {seed}")
    reference = episodes[0]["steps"]
    coverage = (
        any(row["wall"] < 1 for row in reference),
        any(row["moving_pedestrian"] for row in reference),
    )
    path = out / f"{name}-{seed}.json.gz"
    staged = path.with_suffix(".tmp")
    with gzip.open(staged, "wt", encoding="utf-8") as file:
        json.dump(
            {"scenario": name, "seed": seed, "dt": dt, "episodes": episodes},
            file,
            allow_nan=False,
            separators=(",", ":"),
        )
    staged.replace(path)
    return name, seed, coverage


def run_batch(pool, out, matrix, dt, scenes, seeds):
    """Execute matched starts and return counts for the one-time extension rule."""
    pending = {
        pool.submit(run_pair, out, matrix, dt, scene, seed): (scene["name"], seed)
        for scene in scenes
        for seed in seeds
    }
    walls = moving = 0
    for future in as_completed(pending):
        try:
            name, seed, (near_wall, moving_pedestrian) = future.result()
        except Exception as exc:
            for job in pending:
                job.cancel()
            name, seed = pending[future]
            raise RuntimeError(f"Unresolved pair {name}, development seed {seed}") from exc
        print(f"Completed {name}, development seed {seed}", flush=True)
        walls += near_wall
        moving += moving_pedestrian
    return {"pairs": len(pending), "near_wall": walls, "moving_pedestrian": moving}


def main():
    """Run only the diagnostic and write local, reconstructable paired traces."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="New directory for gzip traces")
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=1)
    parser.add_argument("--scenario", choices=SCENARIOS, help="Run one scenario for a smoke check")
    parser.add_argument("--seed", type=development_seed, help="Use one development start for smoke")
    args = parser.parse_args()
    logger.remove()
    if (args.seed is None) != (args.scenario is None):
        parser.error("--seed and --scenario must be given together for a smoke run")
    matrix, dt, scenes = experiment_scenarios()
    if args.scenario:
        scenes = [scene for scene in scenes if scene["name"] == args.scenario]
    args.out.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(
        max_workers=args.workers,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=init_worker,
    ) as pool:
        initial = run_batch(
            pool, args.out, matrix, dt, scenes, [args.seed] if args.seed else range(1001, 1005)
        )
        extended = None
        if not args.scenario and min(initial["near_wall"], initial["moving_pedestrian"]) < 20:
            extended = run_batch(pool, args.out, matrix, dt, scenes, range(1005, 1009))
    schedule = Path(yaml.safe_load(WORLD.read_text())["scenario_horizons"])
    receipt = {
        "source_head": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "script_sha256": sha256_of_file(Path(__file__)),
        "model_id": MODEL_ID,
        "model_sha256": get_registry_entry(MODEL_ID)["sha256"],
        "inputs": {str(path): sha256_of_file(path) for path in (WORLD, GUARD, matrix, schedule)},
        "torch": torch.__version__,
        "initial": initial,
        "extended": extended,
        "workers": args.workers,
        "scope": "Development diagnosis only",
    }
    (args.out / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    main()
