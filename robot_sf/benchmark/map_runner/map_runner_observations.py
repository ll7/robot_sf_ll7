"""Observation bridge helpers for map-runner policy adapters."""

from __future__ import annotations

from typing import Any

import numpy as np

from robot_sf.sensor.socnav_pedestrian_frame import (
    FLAT_PEDESTRIAN_LIST_VERSION_KEY,
    PEDESTRIAN_LIST_V2_MARKER,
    PEDESTRIAN_LIST_VERSION_FIELD,
    robot_to_world_rows,
    world_to_robot_rows,
)


def _default_if_none(value: Any, default: Any) -> Any:
    """Return ``default`` when a parsed observation field is explicitly null."""
    return default if value is None else value


def normalize_map_observation(obs: dict[str, Any]) -> dict[str, Any]:
    """Normalize flattened SocNav observations into the nested adapter contract.

    The map environment flattens the structured observation when an occupancy grid
    is present. Planner bridges should see the same robot/goal/pedestrian fields in
    either mode so that adding a grid does not silently turn the state into zeros.

    Flat-observation frame contract (issue #9752; the single place it is
    documented — producer: ``SocNavObservationFusion.next_obs``):
    ``robot_position``/``goal_current`` are world-frame meters;
    ``robot_heading`` is the world-frame CCW yaw in radians;
    ``pedestrians_velocities`` are **robot-ego-frame** meters per second
    (world velocities rotated by ``-heading``). ``pedestrians_positions`` are
    world-frame meters under observation v1 and robot-frame meters under
    observation v2, which also carries ``pedestrians_observation_version == 2``.
    Radii, speeds, counts, and timesteps are frame-free scalars. This bridge
    copies values unchanged and performs no frame conversion: every consumer
    must convert ego velocities to its working frame (see
    ``_ego_velocity_to_world`` in the hybrid planner), and world-frame consumers
    receive v2 observations through :func:`pedestrians_to_world_frame`.

    Returns:
        dict[str, Any]: Original payload with flattened fields mirrored into nested blocks.
    """
    if any(key in obs for key in ("robot", "goal", "pedestrians", "sim")):
        return obs
    if not any(key in obs for key in ("robot_position", "goal_current", "pedestrians_positions")):
        return obs
    normalized = dict(obs)
    normalized.update(
        {
            "robot": {
                "position": obs.get("robot_position"),
                "velocity": obs.get("robot_velocity_xy"),
                "heading": obs.get("robot_heading"),
                "speed": obs.get("robot_speed"),
                "radius": obs.get("robot_radius"),
            },
            "goal": {
                "current": obs.get("goal_current"),
                "next": obs.get("goal_next"),
                **({"next_valid": obs["goal_next_valid"]} if "goal_next_valid" in obs else {}),
            },
            "pedestrians": {
                "positions": obs.get("pedestrians_positions"),
                "velocities": obs.get("pedestrians_velocities"),
                "radius": obs.get("pedestrians_radius"),
                "count": obs.get("pedestrians_count"),
                **(
                    {PEDESTRIAN_LIST_VERSION_FIELD: obs[FLAT_PEDESTRIAN_LIST_VERSION_KEY]}
                    if FLAT_PEDESTRIAN_LIST_VERSION_KEY in obs
                    else {}
                ),
            },
            "sim": {"timestep": obs.get("sim_timestep", obs.get("dt"))},
        }
    )
    return normalized


def pedestrians_in_robot_frame(obs: dict[str, Any]) -> bool:
    """Return whether a SocNav observation carries the observation-v2 pedestrian list.

    Returns:
        bool: True when the pedestrian positions are in the robot frame.
    """
    marker = obs.get(FLAT_PEDESTRIAN_LIST_VERSION_KEY)
    if marker is None and isinstance(obs.get("pedestrians"), dict):
        marker = obs["pedestrians"].get(PEDESTRIAN_LIST_VERSION_FIELD)
    if marker is None:
        return False
    values = np.asarray(marker, dtype=float).reshape(-1)
    if values.size != 1 or values[0] != PEDESTRIAN_LIST_V2_MARKER:
        raise ValueError(f"unsupported pedestrian list version marker: {marker!r}")
    return True


def _rows_to_world(
    positions: Any,
    count: Any,
    robot_position: Any,
    heading: Any,
    world_rows: np.ndarray | None,
) -> np.ndarray:
    """Return a copy of the padded position block with its live rows in world coordinates.

    ``world_rows`` are the producer's own world rows for this observation. They are used
    only when rotating them reproduces every published robot-frame row bit for bit;
    otherwise the rows are inverted in float64.

    Returns:
        np.ndarray: float32 rows; padded rows stay zero.
    """
    block = np.array(positions, dtype=np.float32, copy=True)
    rows = block.reshape(-1, 2)
    live = int(np.asarray(count, dtype=float).reshape(-1)[0])
    live = max(0, min(live, rows.shape[0]))
    angle = float(np.asarray(heading, dtype=np.float32).reshape(-1)[0])
    if world_rows is not None:
        candidate = np.asarray(world_rows, dtype=np.float32).reshape(-1, 2)
        if candidate.shape[0] == live and np.array_equal(
            world_to_robot_rows(candidate, robot_position, angle), rows[:live]
        ):
            rows[:live] = candidate
            return block
    rows[:live] = robot_to_world_rows(rows[:live], robot_position, angle)
    return block


def pedestrians_to_world_frame(obs: Any, *, world_rows: np.ndarray | None = None) -> Any:
    """Return an observation-v2 payload in the historical v1 layout; pass others through.

    World-frame consumers (the planner adapters, observation noise, tracking
    precision and visibility trace labels in the map runner) keep reading v1.
    The version leaf is dropped, so keys, shapes and dtypes equal v1.

    Pass the producer's world rows for this observation (the environment's
    ``state.sensors.current_world_pedestrian_positions``) to get the v1 values
    bit for bit; they are accepted only if rotating them reproduces the published
    rows exactly. Without them the rotation is inverted in float64 from the
    published robot position and heading. That inverse cannot always be exact:
    float32 robot-frame rows can merge neighbouring world values, so a world
    coordinate can then differ from its v1 value by one float32 rounding step.

    Returns:
        The same object for v1 or non-SocNav payloads; otherwise a shallow copy
        with world-frame pedestrian positions.
    """
    if not isinstance(obs, dict) or not pedestrians_in_robot_frame(obs):
        return obs
    converted = dict(obs)
    if FLAT_PEDESTRIAN_LIST_VERSION_KEY in converted:
        converted.pop(FLAT_PEDESTRIAN_LIST_VERSION_KEY)
        converted["pedestrians_positions"] = _rows_to_world(
            obs["pedestrians_positions"],
            obs["pedestrians_count"],
            obs["robot_position"],
            obs["robot_heading"],
            world_rows,
        )
    nested = converted.get("pedestrians")
    if isinstance(nested, dict) and PEDESTRIAN_LIST_VERSION_FIELD in nested:
        pedestrians = dict(nested)
        pedestrians.pop(PEDESTRIAN_LIST_VERSION_FIELD)
        if FLAT_PEDESTRIAN_LIST_VERSION_KEY in obs:
            # A normalized flat payload mirrors the same rows; reuse the converted block.
            pedestrians["positions"] = converted["pedestrians_positions"]
        else:
            robot = obs["robot"]
            pedestrians["positions"] = _rows_to_world(
                nested["positions"],
                nested["count"],
                robot["position"],
                robot["heading"],
                world_rows,
            )
        converted["pedestrians"] = pedestrians
    return converted


def normalize_xy_rows(values: Any) -> np.ndarray:
    """Normalize scalar/list/ndarray payloads to an ``(N, 2)`` float array.

    Returns:
        np.ndarray: ``(N, 2)`` array, or ``(0, 2)`` when input is empty/malformed.
    """
    if values is None:
        return np.zeros((0, 2), dtype=float)
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return np.zeros((0, 2), dtype=float)
    if arr.ndim == 1:
        if arr.size % 2 != 0:
            return np.zeros((0, 2), dtype=float)
        return arr.reshape(-1, 2)
    if arr.ndim == 2:
        if arr.shape[1] == 2:
            return arr
        if arr.shape[1] > 2:
            return arr[:, :2]
        return np.pad(arr, ((0, 0), (0, 2 - arr.shape[1])), constant_values=0.0)
    return np.zeros((0, 2), dtype=float)


def extract_ppo_pedestrians(
    pedestrians: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, float]:
    """Extract count-aware pedestrian positions, velocities, and shared radius.

    Returns:
        tuple[np.ndarray, np.ndarray, float]: Pedestrian positions, velocities, and radius.
    """
    ped_pos = normalize_xy_rows(_default_if_none(pedestrians.get("positions"), []))
    ped_count_source = _default_if_none(pedestrians.get("count"), [ped_pos.shape[0]])
    ped_count_arr = np.asarray(ped_count_source, dtype=float).reshape(-1)
    ped_count = int(ped_count_arr[0]) if ped_count_arr.size else int(ped_pos.shape[0])
    ped_count = max(0, min(ped_count, int(ped_pos.shape[0])))
    ped_pos = ped_pos[:ped_count]

    ped_vel = normalize_xy_rows(_default_if_none(pedestrians.get("velocities"), []))
    if ped_vel.shape[0] < ped_count:
        ped_vel = np.pad(
            ped_vel,
            ((0, ped_count - ped_vel.shape[0]), (0, 0)),
            constant_values=0.0,
        )
    ped_vel = ped_vel[:ped_count]

    radius = np.asarray(pedestrians.get("radius"), dtype=float).reshape(-1)
    if radius.size != 1 or not np.isfinite(radius[0]) or radius[0] <= 0.0:
        raise ValueError("PPO observation requires a positive, finite pedestrians.radius")
    return ped_pos, ped_vel, float(radius[0])


def extract_ppo_dt(obs: dict[str, Any]) -> float:
    """Resolve PPO dt from structured sim metadata first, then fallback fields.

    Returns:
        float: Timestep for PPO planner observations.
    """
    sim_info = obs.get("sim")
    if isinstance(sim_info, dict) and "timestep" in sim_info:
        dt_source = sim_info.get("timestep")
    else:
        dt_source = obs.get("dt", 0.1)
    dt_raw = np.asarray(0.1 if dt_source is None else dt_source, dtype=float).reshape(-1)
    return float(dt_raw[0]) if dt_raw.size else 0.1


def obs_to_ppo_format(obs: dict[str, Any]) -> dict[str, Any]:
    """Convert map-runner observations into the PPO baseline observation contract.

    Returns:
        Mapping compatible with ``robot_sf.baselines.ppo.PPOPlanner.step``.
    """
    obs = normalize_map_observation(obs)
    robot = obs.get("robot", {}) if isinstance(obs.get("robot"), dict) else {}
    goal = obs.get("goal", {}) if isinstance(obs.get("goal"), dict) else {}
    pedestrians = obs.get("pedestrians", {}) if isinstance(obs.get("pedestrians"), dict) else {}

    robot_pos = np.asarray(
        _default_if_none(robot.get("position"), [0.0, 0.0]), dtype=float
    ).reshape(-1)
    robot_vel = np.asarray(
        _default_if_none(robot.get("velocity"), [0.0, 0.0]), dtype=float
    ).reshape(-1)
    if robot_vel.size < 2:
        speed = float(
            np.asarray(_default_if_none(robot.get("speed"), [0.0]), dtype=float).reshape(-1)[0]
        )
        heading = float(
            np.asarray(_default_if_none(robot.get("heading"), [0.0]), dtype=float).reshape(-1)[0]
        )
        robot_vel = np.array([speed * np.cos(heading), speed * np.sin(heading)], dtype=float)
    robot_goal = np.asarray(_default_if_none(goal.get("current"), [0.0, 0.0]), dtype=float).reshape(
        -1
    )
    robot_heading = float(
        np.asarray(_default_if_none(robot.get("heading"), [0.0]), dtype=float).reshape(-1)[0]
    )
    robot_radius = float(
        np.asarray(_default_if_none(robot.get("radius"), [0.3]), dtype=float).reshape(-1)[0]
    )

    ped_pos, ped_vel, ped_radius = extract_ppo_pedestrians(pedestrians)

    agents = []
    for idx in range(ped_pos.shape[0]):
        vel = ped_vel[idx] if idx < ped_vel.shape[0] else np.zeros(2, dtype=float)
        agents.append(
            {
                "position": [float(ped_pos[idx, 0]), float(ped_pos[idx, 1])],
                "velocity": [float(vel[0]), float(vel[1])],
                "radius": ped_radius,
            }
        )

    dt = extract_ppo_dt(obs)
    return {
        "dt": dt,
        "robot": {
            "position": [float(robot_pos[0]), float(robot_pos[1])]
            if robot_pos.size >= 2
            else [0.0, 0.0],
            "velocity": [float(robot_vel[0]), float(robot_vel[1])]
            if robot_vel.size >= 2
            else [0.0, 0.0],
            "goal": [float(robot_goal[0]), float(robot_goal[1])]
            if robot_goal.size >= 2
            else [0.0, 0.0],
            "heading": robot_heading,
            "radius": robot_radius,
        },
        "agents": agents,
        "obstacles": [],
    }


def obs_to_external_mpc_format(obs: dict[str, Any]) -> dict[str, Any]:
    """Convert map-runner observations into the external MPC wrapper contract.

    Returns:
        dict[str, Any]: Structured observation with obstacles preserved when present.

    The external MPC wrappers use the same robot/human fields as the PPO bridge,
    but they may also reason about obstacle payloads when the upstream contract
    exposes them, so preserve the raw obstacle list when available.
    """
    payload = obs_to_ppo_format(obs)
    obstacles = obs.get("obstacles")
    if isinstance(obstacles, list):
        payload["obstacles"] = obstacles
    return payload


def obs_to_brne_format(obs: dict[str, Any]) -> dict[str, Any]:
    """Convert a map-runner observation into the BRNE baseline contract.

    BRNE consumes the canonical ``dt``/``robot``/``agents`` payload used by the
    baseline registry. The SocNav observation contract stores pedestrian
    velocities in the robot ego frame, so this bridge rotates them back into
    world coordinates before passing them to BRNE's world-frame predictor. Map
    observations expose heading and speed separately, so the bridge also
    reconstructs a world-frame robot velocity when an explicit vector is
    unavailable. Static obstacles are preserved for provenance even though the
    bounded upstream BRNE core only uses corridor bounds.

    Returns:
        Mapping compatible with :class:`robot_sf.baselines.brne.BRNEPlanner`.
    """
    normalized = normalize_map_observation(obs)
    payload = obs_to_ppo_format(normalized)
    robot_source = normalized.get("robot") if isinstance(normalized.get("robot"), dict) else {}
    robot = payload["robot"]

    explicit_velocity = robot_source.get("velocity")
    if explicit_velocity is None:
        explicit_velocity = robot_source.get("velocity_xy")
    if explicit_velocity is None:
        speed_values = np.asarray(robot_source.get("speed", [0.0]), dtype=float).reshape(-1)
        heading_values = np.asarray(robot_source.get("heading", [0.0]), dtype=float).reshape(-1)
        speed = float(speed_values[0]) if speed_values.size else 0.0
        heading = float(heading_values[0]) if heading_values.size else 0.0
        explicit_velocity = [speed * np.cos(heading), speed * np.sin(heading)]
    velocity = np.asarray(explicit_velocity, dtype=float).reshape(-1)
    if velocity.size < 2 or not np.all(np.isfinite(velocity[:2])):
        velocity = np.zeros(2, dtype=float)
    robot["velocity"] = [float(velocity[0]), float(velocity[1])]

    heading = float(robot.get("heading", 0.0))
    cos_h = np.cos(heading)
    sin_h = np.sin(heading)
    for agent in payload["agents"]:
        ego_velocity = np.asarray(agent.get("velocity", [0.0, 0.0]), dtype=float).reshape(-1)
        if ego_velocity.size < 2 or not np.all(np.isfinite(ego_velocity[:2])):
            world_velocity = np.zeros(2, dtype=float)
        else:
            world_velocity = np.array(
                [
                    cos_h * ego_velocity[0] - sin_h * ego_velocity[1],
                    sin_h * ego_velocity[0] + cos_h * ego_velocity[1],
                ],
                dtype=float,
            )
        agent["velocity"] = [float(world_velocity[0]), float(world_velocity[1])]

    obstacles = normalized.get("obstacles")
    payload["obstacles"] = obstacles if isinstance(obstacles, list) else []
    return payload
