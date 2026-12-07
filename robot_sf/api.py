"""Public API facade for Robot SF.

Provides ergonomic, lightweight entry points for scenario loading,
environment construction, and episode execution.
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from robot_sf.baselines.interface import Observation, PlannerProtocol
from robot_sf.benchmark.types import EpisodeRecord, MetricsBundle, ScenarioSpec


def _find_repo_root() -> Path:
    """Resolve the repository root directory.

    Returns:
        Path: Absolute path to the repository root.
    """
    return Path(__file__).resolve().parent.parent


def _resolve_scenario_path(scenario_id: str | Path) -> Path:
    """Locate a scenario YAML file from an ID, name, or path.

    Args:
        scenario_id: Direct file path, path relative to configs/scenarios, or stem name.

    Returns:
        Path: Resolved absolute path to the scenario YAML file.

    Raises:
        FileNotFoundError: If the scenario file cannot be located.
    """
    candidate_path = Path(scenario_id)
    if candidate_path.is_file():
        return candidate_path.resolve()

    scenarios_root = _find_repo_root() / "configs" / "scenarios"
    candidates = (
        scenarios_root / candidate_path,
        scenarios_root / f"{candidate_path}.yaml",
        scenarios_root / "single" / candidate_path,
        scenarios_root / "single" / f"{candidate_path}.yaml",
    )
    for cand in candidates:
        if cand.is_file():
            return cand.resolve()

    stem_query = candidate_path.stem
    for match in scenarios_root.glob("**/*.yaml"):
        if match.stem == stem_query or match.name == str(candidate_path):
            return match.resolve()

    if not scenarios_root.is_dir():
        raise FileNotFoundError(
            f"Scenario {scenario_id!r} could not be resolved: the installed package does "
            "not ship the configs/scenarios asset tree. Install from a source checkout "
            "or pass an explicit scenario file path."
        )

    raise FileNotFoundError(
        f"Scenario {scenario_id!r} could not be resolved to a valid scenario YAML file."
    )


def _scenario_query_values(scenario_id: str | Path) -> set[str]:
    """Return normalized identifier spellings accepted for scenario lookup."""
    query = str(scenario_id).strip()
    values = {query.casefold()}
    if Path(query).suffix.lower() in {".yaml", ".yml"}:
        values.add(Path(query).stem.casefold())
    return values


def _scenario_matches(scenario: Mapping[str, Any], query_values: set[str]) -> bool:
    """Return whether a loaded scenario carries one of the requested identifiers."""
    for key in ("name", "scenario_id", "id"):
        value = scenario.get(key)
        if isinstance(value, str) and value.strip().casefold() in query_values:
            return True
    return False


def _scenario_manifest_precedence(manifest_path: Path, scenarios_root: Path) -> int:
    """Return the lookup precedence for a scenario manifest.

    Canonical single-scenario and archetype definitions take precedence over
    aggregate manifests that re-export them.  The precedence is deliberately
    limited to lookup routing: conflicting entries within the selected source
    class still remain ambiguous and fail closed.
    """
    try:
        relative_parts = manifest_path.resolve().relative_to(scenarios_root.resolve()).parts
    except ValueError:
        return 3
    if len(relative_parts) >= 2 and relative_parts[-2] in {"archetypes", "single"}:
        return 0
    if len(relative_parts) == 1:
        return 1
    if "sets" in relative_parts:
        return 2
    if "generated" in relative_parts:
        return 3
    return 1


def _scenario_lookup_key(scenario: Mapping[str, Any], manifest_path: Path) -> str:
    """Return a canonical comparison key for equivalent scenario definitions.

    Scenario loader output is rebased to the manifest root, so equivalent
    entries can spell the same map or route file with different relative paths.
    Normalize those path-bearing fields before comparing entries while keeping
    every other scenario value exact.
    """

    def normalize(value: Any, *, key: str | None = None) -> Any:
        if isinstance(value, Mapping):
            return {
                str(child_key): normalize(child_value, key=str(child_key))
                for child_key, child_value in value.items()
            }
        if isinstance(value, list):
            return [normalize(item) for item in value]
        if key in {"map_file", "route_overrides_file"} and isinstance(value, str):
            path = Path(value)
            if not path.is_absolute():
                path = manifest_path.parent / path
            return path.resolve().as_posix()
        return value

    return json.dumps(normalize(scenario), sort_keys=True, separators=(",", ":"), default=str)


def _find_scenario_in_manifests(
    scenario_id: str | Path,
    scenarios_root: Path,
) -> tuple[Path, Mapping[str, Any], list[Mapping[str, Any]]] | None:
    """Find a named scenario entry when no manifest filename matches the query.

    Returns:
        A tuple containing the manifest path, matching entry, and all entries
        loaded from that manifest; ``None`` when no manifest contains a match.
    """
    from robot_sf.training.scenario_loader import load_scenarios  # noqa: PLC0415

    query_values = _scenario_query_values(scenario_id)
    manifest_paths = sorted({*scenarios_root.glob("**/*.yaml"), *scenarios_root.glob("**/*.yml")})
    matches: list[tuple[Path, Mapping[str, Any], list[Mapping[str, Any]]]] = []
    for manifest_path in manifest_paths:
        try:
            # A lookup scan lists scenarios without running them, so it skips the
            # runtime authored-pose check (#10673) and stays import-light.
            loaded = load_scenarios(manifest_path, check_authored_poses=False)
        except (OSError, ValueError):
            # The directory also contains auxiliary YAML files and manifests
            # whose includes may be unavailable in a partial checkout. They
            # cannot satisfy this lookup, so continue searching usable files.
            continue
        for scenario in loaded:
            if _scenario_matches(scenario, query_values):
                matches.append((manifest_path.resolve(), scenario, loaded))

    if not matches:
        return None

    best_precedence = min(
        _scenario_manifest_precedence(path, scenarios_root) for path, _entry, _loaded in matches
    )
    canonical_matches = [
        match
        for match in matches
        if _scenario_manifest_precedence(match[0], scenarios_root) == best_precedence
    ]
    unique_matches: dict[str, tuple[Path, Mapping[str, Any], list[Mapping[str, Any]]]] = {}
    for match in sorted(canonical_matches, key=lambda item: item[0].as_posix()):
        unique_matches.setdefault(_scenario_lookup_key(match[1], match[0]), match)

    if len(unique_matches) > 1:
        locations = ", ".join(str(path) for path, _entry, _loaded in unique_matches.values())
        raise ValueError(f"Scenario {scenario_id!r} is ambiguous; found matches in {locations}")
    return next(iter(unique_matches.values()))


def load_scenario(scenario_id: str | Path) -> dict[str, Any]:
    """Resolve and load a scenario definition from ``configs/scenarios/*.yaml``.

    Args:
        scenario_id: Either a direct file path, a path relative to configs/scenarios,
            or a scenario identifier / file stem.

    Returns:
        Loaded scenario definition dictionary with ``__scenario_path__`` attached.

    Raises:
        FileNotFoundError: If the scenario file cannot be located.
        ValueError: If no matching scenario is found within the file.
    """
    from robot_sf.training.scenario_loader import load_scenarios  # noqa: PLC0415

    scenarios_root = _find_repo_root() / "configs" / "scenarios"
    selected: dict[str, Any] | None = None
    try:
        resolved_path = _resolve_scenario_path(scenario_id)
    except FileNotFoundError:
        manifest_match = _find_scenario_in_manifests(scenario_id, scenarios_root)
        if manifest_match is None:
            raise
        resolved_path, matching_scenario, loaded = manifest_match
        selected = dict(matching_scenario)
    else:
        loaded = load_scenarios(resolved_path)
    if not loaded:
        raise ValueError(f"No scenarios found in {resolved_path}")

    if selected is None:
        query_values = _scenario_query_values(scenario_id)
        for scenario in loaded:
            if _scenario_matches(scenario, query_values):
                selected = dict(scenario)
                break
    if selected is None:
        selected = dict(loaded[0])

    selected["__scenario_path__"] = str(resolved_path)
    return selected


def make_env(
    *,
    scenario: str | Path | Mapping[str, Any] | None = None,
    seed: int | None = None,
    **kwargs: Any,
) -> Any:
    """Create a robot simulation environment with an ergonomic keyword-only API.

    This function wraps :func:`robot_sf.gym_env.environment_factory.make_robot_env`
    and optionally builds the required simulation configuration directly from a scenario ID or file.

    Args:
        scenario: Optional scenario identifier, path, or dictionary.
        seed: Deterministic random seed.
        **kwargs: Additional options forwarded to :func:`make_robot_env`.

    Returns:
        Gymnasium environment instance.
    """
    from robot_sf.gym_env.environment_factory import make_robot_env  # noqa: PLC0415
    from robot_sf.training.scenario_loader import (  # noqa: PLC0415
        build_robot_config_from_scenario,
    )

    scenario_name = (
        str(kwargs["scenario_name"]) if kwargs.get("scenario_name") is not None else "default"
    )
    if scenario is not None:
        if isinstance(scenario, (str, Path)):
            sc_dict = load_scenario(scenario)
        elif isinstance(scenario, Mapping):
            sc_dict = dict(scenario)
        else:
            raise TypeError(
                f"scenario must be a str, Path, or Mapping, got {type(scenario).__name__}"
            )

        scenario_path_str = sc_dict.get("__scenario_path__")
        if scenario_path_str is None:
            relative_assets = [
                field
                for field in ("map_file", "route_overrides_file")
                if isinstance(sc_dict.get(field), (str, Path))
                and not Path(sc_dict[field]).is_absolute()
            ]
            if relative_assets:
                fields = ", ".join(relative_assets)
                raise ValueError(
                    "scenario mappings with relative asset paths ("
                    f"{fields}) must preserve the source metadata returned by load_scenario "
                    "or use absolute paths"
                )
            sc_path = _find_repo_root() / "configs" / "scenarios" / "scenario.yaml"
        else:
            sc_path = Path(scenario_path_str)
        inferred_scenario_name = str(
            sc_dict.get("name") or sc_dict.get("scenario_id") or sc_dict.get("id") or scenario
        )
        config = build_robot_config_from_scenario(sc_dict, scenario_path=sc_path)
        kwargs.setdefault("config", config)
        if kwargs.get("scenario_name") is None:
            kwargs["scenario_name"] = inferred_scenario_name
        scenario_name = str(kwargs["scenario_name"])

    env = make_robot_env(seed=seed, **kwargs)
    env.scenario_id = scenario_name
    if seed is not None:
        env.applied_seed = seed
    return env


def _planner_action_to_env_action(action: Any, planner: Any, env: Any) -> Any:
    """Convert a protocol action mapping into the environment action array.

    Baseline planners expose velocity commands as ``{"v", "omega"}`` or
    ``{"vx", "vy"}``, while :class:`RobotEnv` consumes its configured native
    action vector (often an acceleration command). The shared map-runner
    converter owns that kinematics projection; raw arrays and other array-like
    callable outputs remain compatible with Gymnasium environments.

    Returns:
        Action compatible with the environment's action space.
    """
    if not isinstance(action, Mapping):
        return action

    planner_type = type(planner).__name__
    if "v" in action and "omega" in action:
        command: tuple[float, float] | dict[str, Any] = (
            float(action["v"]),
            float(action["omega"]),
        )
    elif "vx" in action and "vy" in action:
        command = {
            "command_kind": "holonomic_vxy_world",
            "vx": float(action["vx"]),
            "vy": float(action["vy"]),
        }
    else:
        raise ValueError(
            f"{planner_type}.step() action must contain v/omega or vx/vy keys; got {dict(action)!r}"
        )

    values = (command["vx"], command["vy"]) if isinstance(command, dict) else command
    if not all(math.isfinite(float(value)) for value in values):
        raise ValueError(f"{planner_type}.step() action values must be finite; got {action!r}")

    from robot_sf.benchmark.map_runner_policies.map_runner_actions import (  # noqa: PLC0415
        policy_command_to_env_action,
    )

    return policy_command_to_env_action(
        env=env,
        config=getattr(env, "config", None),
        command=command,
    )


def _benchmark_observation_from_env(
    env: Any,
    previous_position: np.ndarray | None,
) -> Observation | None:
    """Build the canonical benchmark Observation from the env's simulator state.

    Built-in baseline planners (``robot_sf.baselines``) consume the world-frame
    ``Observation`` payload, not the learned-policy feature dictionary that
    ``RobotEnv`` observations carry. Returns ``None`` when the environment does
    not expose the simulator contract.

    Returns:
        The planner-facing canonical Observation payload, or ``None``.
    """
    simulator = getattr(env, "simulator", None)
    if simulator is None:
        return None
    try:
        robot_pose = simulator.robot_poses[0]
        goal = simulator.goal_pos[0]
        ped_positions = np.asarray(simulator.ped_pos, dtype=float)
        ped_velocities = np.asarray(simulator.ped_vel, dtype=float)
        dt = float(env.env_config.sim_config.time_per_step_in_secs)
        radius = float(simulator.robots[0].config.radius)
    except (AttributeError, IndexError, TypeError):
        return None

    position = np.asarray(robot_pose[0], dtype=float)
    if previous_position is None:
        velocity = np.zeros(2, dtype=float)
    else:
        velocity = (position - previous_position) / max(dt, 1e-9)

    agents = [
        {
            "position": [float(x), float(y)],
            "velocity": [float(vx), float(vy)],
        }
        for (x, y), (vx, vy) in zip(ped_positions, ped_velocities, strict=False)
    ]
    return Observation(
        dt=dt,
        robot={
            "position": [float(position[0]), float(position[1])],
            "velocity": [float(velocity[0]), float(velocity[1])],
            "goal": [float(goal[0]), float(goal[1])],
            "radius": radius,
        },
        agents=agents,
        obstacles=_benchmark_obstacles_from_simulator(simulator),
    )


def _benchmark_obstacles_from_simulator(simulator: Any) -> list[list[float]]:
    """Return static obstacle segments in the canonical PySocialForce format.

    ``MapDefinition.obstacles_pysf`` stores segments as ``[x1, x2, y1, y2]``
    and includes the map bounds.  Passing that representation through keeps
    the built-in SocialForce planner's obstacle forces aligned with the
    environment's pedestrian simulator.

    Returns:
        A JSON-friendly list of obstacle segments, or an empty list when the
        simulator does not expose a map obstacle contract.
    """
    map_def = getattr(simulator, "map_def", None)
    raw_obstacles = getattr(map_def, "obstacles_pysf", None)
    if raw_obstacles is None:
        return []
    try:
        obstacles: list[list[float]] = []
        for segment in raw_obstacles:
            values = np.asarray(segment, dtype=float).reshape(-1)
            if values.size != 4:
                return []
            obstacles.append([float(value) for value in values])
    except (TypeError, ValueError):
        return []
    return obstacles


def _planner_uses_benchmark_observation(planner: Any) -> bool:
    """Return whether a planner declares the built-in baseline observation contract.

    The public facade keeps custom and dict-native step-method planners on the
    raw environment observation path.  Baseline planner classes live under
    ``robot_sf.baselines``; their optional ``obs_mode=dict`` configuration is
    an explicit exception for native dictionary policies.
    """
    planner_module = getattr(type(planner), "__module__", "")
    if not planner_module.startswith("robot_sf.baselines."):
        return False
    config = getattr(planner, "config", None)
    configured_mode = (
        config.get("obs_mode") if isinstance(config, Mapping) else getattr(config, "obs_mode", None)
    )
    return str(configured_mode).strip().lower() not in {"dict", "native_dict", "multi_input"}


def _extract_action(planner: Any, obs: Any, env: Any) -> Any:
    """Generate and normalize an action from a planner, callable, or zeros.

    Returns:
        Action compatible with the environment's action space.
    """
    if planner is not None:
        planner_step = getattr(planner, "step", None)
        if callable(planner_step):
            raw_action = planner_step(obs)
        elif callable(planner):
            raw_action = planner(obs)
        else:
            raise TypeError(
                "planner must provide a callable step() method or be callable; "
                f"got {type(planner).__name__}"
            )
    else:
        raw_action = np.zeros(2, dtype=np.float32)
    return _planner_action_to_env_action(raw_action, planner, env)


def _extract_metrics(
    last_info: dict[str, Any], steps: int, total_reward: float, duration: float
) -> dict[str, float]:
    """Extract metrics dictionary from step outcomes.

    Returns:
        Dictionary mapping metric names to scalar float values.
    """
    meta = last_info.get("meta", {}) if isinstance(last_info, dict) else {}
    metrics_values: dict[str, float] = {
        "success": float(last_info.get("success", meta.get("is_route_complete", False))),
        "collision": float(last_info.get("collision", meta.get("collision", False))),
        "steps": float(steps),
        "total_reward": float(total_reward),
        "duration_s": float(duration),
    }
    for k, v in meta.items():
        if isinstance(v, (int, float, bool)) and not isinstance(v, (list, dict)):
            metrics_values[str(k)] = float(v)
    return metrics_values


def run_episode(
    env: Any,
    *,
    planner: Any = None,
    max_steps: int | None = None,
    seed: int | None = None,
) -> EpisodeRecord:
    """Execute a single episode in the provided environment and return an EpisodeRecord.

    Args:
        env: The Gymnasium simulation environment.
        planner: Optional planner implementing :class:`PlannerProtocol` or a callable action
            generator. Built-in baseline planners using the canonical contract receive a
            world-frame :class:`~robot_sf.baselines.interface.Observation`, including static
            obstacle segments; callable-only, custom step-method, and explicitly dict-native
            planners receive the raw environment observation.
        max_steps: Maximum step limit before truncating the episode.
        seed: Seed to pass to ``env.reset()``. Defaults to ``env.applied_seed`` or 0.

    Returns:
        An :class:`EpisodeRecord` containing episode metrics and metadata.
    """
    if max_steps is not None and (isinstance(max_steps, bool) or not isinstance(max_steps, int)):
        raise TypeError("max_steps must be a positive integer or None")
    if max_steps is not None and max_steps <= 0:
        raise ValueError("max_steps must be a positive integer or None")

    resolved_seed = seed if seed is not None else getattr(env, "applied_seed", None) or 0

    obs, info = env.reset(seed=resolved_seed)
    if planner is not None and hasattr(planner, "reset"):
        planner.reset(seed=resolved_seed)

    steps = 0
    total_reward = 0.0
    done = False
    start_time = time.perf_counter()
    last_info = info or {}
    previous_position: np.ndarray | None = None
    use_benchmark_observation = planner is not None and _planner_uses_benchmark_observation(planner)

    while not done:
        # Explicit facade contract: canonical built-in baseline planners receive
        # a world-frame Observation built from simulator state; callable-only,
        # custom step-method, and dict-native planners receive the raw
        # environment observation (learned-policy dictionaries).
        planner_obs: Any = obs
        benchmark_obs: Observation | None = None
        if use_benchmark_observation:
            benchmark_obs = _benchmark_observation_from_env(env, previous_position)
            if benchmark_obs is not None:
                planner_obs = benchmark_obs
                robot_position = np.asarray(benchmark_obs.robot["position"], dtype=float)
        action = _extract_action(planner, planner_obs, env)
        obs, reward, terminated, truncated, last_info = env.step(action)
        total_reward += float(reward)
        steps += 1
        if max_steps is not None and steps >= max_steps:
            truncated = True
        done = terminated or truncated
        if use_benchmark_observation and benchmark_obs is not None:
            previous_position = robot_position.copy()

    duration = time.perf_counter() - start_time
    metrics_values = _extract_metrics(last_info, steps, total_reward, duration)

    meta = last_info.get("meta", {}) if isinstance(last_info, dict) else {}
    scenario_id = (
        getattr(env, "scenario_id", None)
        or meta.get("scenario_name")
        or meta.get("scenario_id")
        or "default"
    )
    from robot_sf.benchmark.utils import compute_episode_id  # noqa: PLC0415

    episode_id = compute_episode_id({"id": str(scenario_id)}, int(resolved_seed))

    algo_name = None
    if planner is not None:
        algo_name = (
            getattr(planner, "name", None) or getattr(planner, "__class__", type(planner)).__name__
        )
    else:
        algo_name = "zero_action"

    return EpisodeRecord(
        version="v1",
        episode_id=episode_id,
        scenario_id=str(scenario_id),
        seed=int(resolved_seed),
        metrics=MetricsBundle(values=metrics_values),
        algo=algo_name,
        horizon=steps,
        timing={"wall_time_s": duration},
        raw={
            "last_info_scalars": {
                k: v for k, v in last_info.items() if isinstance(v, (int, float, str, bool))
            }
        },
    )


__all__ = [
    "EpisodeRecord",
    "PlannerProtocol",
    "ScenarioSpec",
    "load_scenario",
    "make_env",
    "run_episode",
]
