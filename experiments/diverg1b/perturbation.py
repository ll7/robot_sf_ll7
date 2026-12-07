"""One-pedestrian reset intervention for the DIVERG1b diagnostic."""

from __future__ import annotations

import hashlib
from typing import Any

import numpy as np
import torch

from robot_sf.benchmark.simulator_counterfactual_adapter import SimulatorCounterfactualModel
from robot_sf.benchmark.three_width_doorway_application import (
    _receipt_digest,
    capture_portable_reset,
)
from robot_sf.gym_env.robot_env import _flatten_occupancy_grid_metadata
from robot_sf.nav.spawn_clearance import robot_obstacle_clearance
from robot_sf.sim.spawn_validation import reset_spawn_clearance


class InvalidStart(ValueError):
    """The prescribed intervention cannot be applied to this start."""


def shifted_position(sim: Any, shift_m: float) -> np.ndarray:
    """Calculate the candidate without mutating state, rejecting a new overlap."""
    positions = np.asarray(sim.ped_pos)
    if not len(positions) or not np.isfinite(positions).all():
        raise InvalidStart("no finite pedestrian slot zero")
    start = positions[0]
    candidate = start.copy()
    candidate[0] += shift_m
    radius = float(sim.config.ped_radius)

    if reset_spawn_clearance(sim)["overlap"]:
        raise InvalidStart("unperturbed robot starts in overlap")
    if shift_m == 0:
        return candidate
    if robot_obstacle_clearance(sim.map_def, tuple(candidate), radius) < 0:
        raise InvalidStart("shifted pedestrian overlaps a wall or map boundary")
    for robot in sim.robots:
        if np.linalg.norm(candidate - robot.pose[0]) < radius + float(robot.config.radius):
            raise InvalidStart("shifted pedestrian overlaps the robot")
    old_distances = np.linalg.norm(positions[1:] - start, axis=1)
    new_distances = np.linalg.norm(positions[1:] - candidate, axis=1)
    if np.any((new_distances < 2 * radius) & (old_distances >= 2 * radius)):
        raise InvalidStart("shifted pedestrian creates a new pedestrian overlap")
    return candidate


def rng_digest(env: Any, snapshot: Any) -> str:
    """Fingerprint the CPU streams available at the first command."""
    return _receipt_digest(
        {
            "numpy": snapshot.global_rng_state,
            "python": snapshot.python_random_state,
            "behavior": snapshot.behavior_rng_states,
            "simulator": snapshot.simulator_rng_states,
            "gym": env.np_random.bit_generator.state,
            "torch_cpu": hashlib.sha256(torch.random.get_rng_state().numpy().tobytes()).hexdigest(),
        }
    )


def state_digest(env: Any, obs: Any, snapshot: Any) -> str:
    """Fingerprint reset fields independently initialized from the shifted coordinate."""
    state = capture_portable_reset(env, obs, snapshot)
    for pedestrian in state["pedestrians"]:
        pedestrian.pop("position")
    state["pysf_rows_except_slot_zero_x"] = [snapshot.pysf_state[0, 1:], snapshot.pysf_state[1:]]
    state["angular_velocities"] = snapshot.ped_angular_velocities
    state["robot_body_velocities"] = [robot.state.velocity for robot in env.simulator.robots]
    state["groups"] = {
        key: sorted(members) for key, members in (snapshot.pedestrian_groups or {}).items()
    }
    state["group_lookup"] = snapshot.pedestrian_group_by_ped
    state["speed_caps"] = snapshot.ped_max_speeds
    return _receipt_digest(state)


def refresh_observation(env: Any, obs: dict) -> None:
    """Rebuild the sensors, optional grid and derived state from the edited start."""
    sim = env.simulator
    env.state.sensors.reset_cache()
    refreshed = env.state.sensors.next_obs()
    env._prime_snqi_proxy_state()
    if getattr(env, "_wrap_obs_as_dict", False) and not isinstance(refreshed, dict):
        refreshed = {"agent_obs": refreshed}
    grid = env.occupancy_grid
    if grid is not None:
        env._clear_grid_obstacle_cache()
        obstacles, polygons = env._get_static_grid_obstacles()
        radii = getattr(sim, "ped_radii", None)
        if radii is None:
            radii = np.full(len(sim.ped_pos), 0.35)
        grid.generate(
            obstacles=obstacles,
            pedestrians=(np.asarray(sim.ped_pos, dtype=float), np.asarray(radii, dtype=float)),
            robot_pose=sim.robot_poses[0],
            ego_frame=False,
            obstacle_polygons=polygons,
        )
        if env.include_grid_in_observation:
            refreshed["occupancy_grid"] = grid.to_observation()
            refreshed.update(_flatten_occupancy_grid_metadata(grid.metadata_observation()))
    refreshed = env._attach_asymmetric_critic_state(refreshed)
    if not isinstance(refreshed, dict) or set(refreshed) != set(obs):
        raise InvalidStart("recomputed observation differs in schema from reset")
    obs.update(refreshed)


def apply_shift(env: Any, obs: dict, shift_m: float) -> dict[str, str]:
    """Apply one x-coordinate shift and rebuild the usual reset sensor observation."""
    sim = env.simulator
    adapter = SimulatorCounterfactualModel(sim)
    before = adapter.snapshot()
    before_xy = sim.ped_pos[0].copy() if len(sim.ped_pos) else None
    candidate = shifted_position(sim, shift_m)
    original_state = state_digest(env, obs, before)
    original_rng = rng_digest(env, before)
    original_obs = _receipt_digest(obs)

    if shift_m:
        sim.pysf_state.pysf_states()[0, 0] = candidate[0]
    # Rebuild the release's reset observation on every arm.
    refresh_observation(env, obs)

    after = adapter.snapshot()
    final_state = state_digest(env, obs, after)
    final_rng = rng_digest(env, after)
    final_obs = _receipt_digest(obs)
    if final_state != original_state or final_rng != original_rng:
        raise InvalidStart("intervention changed an independent reset field or RNG")
    if shift_m == 0 and final_obs != original_obs:
        raise InvalidStart("unchanged observation was altered by rebuilding the cache")
    reset = capture_portable_reset(env, obs, after)
    return {
        "actor_id": reset["pedestrians"][0]["actor_id"],
        "before_xy": _receipt_digest(before_xy),
        "after_xy": _receipt_digest(sim.ped_pos[0]),
        "unchanged_state": final_state,
        "initial_observation": original_obs,
        "final_observation": final_obs,
        "rng": final_rng,
    }
