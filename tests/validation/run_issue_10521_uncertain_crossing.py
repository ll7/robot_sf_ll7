"""Qualify one timed pedestrian track loss using benchmark episodes and solo controls."""

from __future__ import annotations

import argparse
import json
import math
from functools import wraps
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import yaml
from shapely.geometry import LineString, Polygon

from robot_sf.benchmark.map_runner.map_runner import _build_policy, _run_map_episode
from robot_sf.benchmark.map_runner.map_runner_env import build_env_config
from robot_sf.benchmark.seed_bands import DEV_SEEDS
from robot_sf.nav.occupancy_grid import OBSERVATION_CHANNEL_ORDER, GridChannel
from robot_sf.planner.socnav_orca import ORCAPlannerAdapter
from robot_sf.scenario_certification.feasibility_diagnostics import make_actor_free_scenario
from robot_sf.training.scenario_loader import load_scenarios
from tests.validation.run_issue_10520_passable_doorway import _pedestrian_control, _wall_clearance

if TYPE_CHECKING:
    from collections.abc import Callable

Frame = dict[str, Any]
TRACK_FIELDS = ("pedestrians_positions", "pedestrians_velocities", "pedestrians_count")
GRID_CHANNELS = (GridChannel.OBSTACLES, GridChannel.PEDESTRIANS, GridChannel.COMBINED)


def _grid_channels(observation: dict) -> tuple[int, int, int]:
    """Resolve the three expected occupancy layers from the live observation metadata.

    Returns:
        Obstacle, pedestrian and combined channel indices.
    """
    indices = observation["occupancy_grid_meta_channel_indices"]
    static, pedestrian, combined = (
        int(indices[OBSERVATION_CHANNEL_ORDER.index(channel)]) for channel in GRID_CHANNELS
    )
    if sorted((static, pedestrian, combined)) != [0, 1, 2]:
        raise ValueError("unexpected crossing observation grid channels")
    return static, pedestrian, combined


def _pedestrian_view(observation: dict, channels: tuple[int, int, int]) -> dict:
    """Snapshot the planner-facing track buffers and pedestrian occupancy.

    Returns:
        JSON-safe active rows, buffer occupancy and grid-layer evidence.
    """
    positions, velocities, count_buffer = (observation[field] for field in TRACK_FIELDS)
    count = int(count_buffer[0])
    static, pedestrian, combined = channels
    grid = observation["occupancy_grid"]
    return {
        "count": count,
        "positions": positions[:count].tolist(),
        "velocities": velocities[:count].tolist(),
        "position_entries": int(np.count_nonzero(positions)),
        "velocity_entries": int(np.count_nonzero(velocities)),
        "pedestrian_cells": int(np.count_nonzero(grid[pedestrian])),
        "combined_equals_static": bool(np.array_equal(grid[combined], grid[static])),
    }


def observe_policy(policy: Callable, loss_steps: range, samples: list[dict]) -> Callable:
    """Wrap the real map planner while preserving its lifecycle and observation layout.

    Returns:
        A policy that forwards original inputs outside the loss window.
    """
    adapter = getattr(policy, "_planner_adapter", None)

    @wraps(policy)
    def observed(observation: dict) -> Any:
        """Send the selected observation to the downstream planner and record its input."""
        step = len(samples)
        channels = _grid_channels(observation)
        source = _pedestrian_view(observation, channels)
        planner_observation = observation
        if step in loss_steps:
            # The stock episode noise setting is static. Gate the existing padded
            # SocNav representation here and remove the matching occupancy evidence.
            static, pedestrian, combined = channels
            grid = observation["occupancy_grid"].copy()
            grid[pedestrian].fill(0)
            grid[combined] = grid[static]
            planner_observation = {
                **observation,
                **{field: np.zeros_like(observation[field]) for field in TRACK_FIELDS},
                "occupancy_grid": grid,
            }
        received = _pedestrian_view(planner_observation, channels)
        command = policy(planner_observation)
        samples.append(
            {
                "step": step,
                "source": source,
                "planner": received,
                "pass_through": planner_observation is observation,
                "rvo2_pedestrian_agents": (
                    len(adapter._rvo2_ped_ids)
                    if isinstance(adapter, ORCAPlannerAdapter) and adapter._rvo2_sim is not None
                    else None
                ),
            }
        )
        return command

    return observed


def validate_observations(samples: list[dict], loss_steps: range, *, expected_count: int) -> None:
    """Require actual loss, exact pass-through and visible samples on both boundaries."""
    if loss_steps and not (0 < loss_steps.start < loss_steps.stop < len(samples)):
        raise ValueError("episode does not cover both loss boundaries")
    for step, sample in enumerate(samples):
        source, planner = sample["source"], sample["planner"]
        if sample["step"] != step or source["count"] != expected_count:
            raise ValueError(f"unexpected source observations at step {step}")
        if expected_count and (source["pedestrian_cells"] == 0 or source["combined_equals_static"]):
            raise ValueError(f"source pedestrian is absent from the occupancy grid at step {step}")
        if step in loss_steps:
            if (
                sample["pass_through"]
                or any(
                    planner[field]
                    for field in (
                        "count",
                        "position_entries",
                        "velocity_entries",
                        "pedestrian_cells",
                    )
                )
                or not planner["combined_equals_static"]
            ):
                raise ValueError(f"loss missing at step {step}")
        elif not sample["pass_through"] or planner != source:
            raise ValueError(f"changed outside the window at step {step}")


def _robot_trial(
    scenario: dict,
    path: Path,
    seed: int,
    planner: str,
    settings: dict,
    loss_steps: range | None = None,
) -> dict:
    """Run the standard episode with an optional planner-input witness.

    Returns:
        Truth frames, planner observations, outcome metrics and typed contact events.
    """
    samples: list[dict] = []

    def builder(*args: Any, **kwargs: Any) -> tuple[Callable, dict]:
        """Preserve the resolved planner and explicitly reject its fallback arm."""
        policy, metadata = _build_policy(*args, **kwargs)
        if planner == "orca":
            adapter = getattr(policy, "_planner_adapter", None)
            if not isinstance(adapter, ORCAPlannerAdapter) or adapter._allow_fallback:
                raise ValueError("crossing proof requires ORCA with fallback disabled")
        return observe_policy(policy, loss_steps or range(0), samples), metadata

    record = _run_map_episode(
        scenario,
        seed,
        horizon=None,
        dt=None,
        record_forces=False,
        snqi_weights=None,
        snqi_baseline=None,
        algo=planner,
        algo_config=settings,
        scenario_path=path,
        record_simulation_step_trace=True,
        policy_builder=builder if loss_steps is not None else None,
    )
    metadata = record["algorithm_metadata"]
    if metadata["status"] != "ok" or metadata["algorithm"] != planner:
        raise ValueError(f"planner {planner} did not run as requested")
    trace = metadata["simulation_step_trace"]
    wire_record: dict[str, Any] = dict(record)
    ledger = wire_record["event_ledger"]
    if not isinstance(ledger, dict):
        raise ValueError("invalid event ledger in the episode record")
    metrics = dict(record["metrics"])
    return {
        "frames": [{"time_s": 0.0, **trace["reset"]}, *trace["steps"]],
        "observations": samples,
        "metrics": {
            key: metrics[key]
            for key in ("success", "collisions", "ped_collision_count", "obstacle_collision_count")
        },
        "outcome": wire_record["outcome"],
        "termination": record["termination_reason"],
        "contacts": ledger["collision_events"],
        "effective_physics": wire_record["effective_physics"],
    }


def _robot_position(frame: Frame) -> list[float]:
    """Return the robot center from a truth frame."""
    return frame["robot"]["position"]


def _pedestrian_position(frame: Frame) -> list[float]:
    """Return the sole pedestrian center and reject missing or extra truth actors."""
    (pedestrian,) = frame["pedestrians"]
    return pedestrian["position"]


def _check_trial(trial: dict, radius_sum: float, dt: float, *, contact_required: bool) -> dict:
    """Match post-step disc contact to the runtime event, outcome and metric.

    Returns:
        Minimum sample clearance and first contact time.
    """
    frames = trial["frames"]
    clearances = [
        math.dist(_robot_position(frame), _pedestrian_position(frame)) - radius_sum
        for frame in frames
    ]
    contact_steps = [step for step, clearance in enumerate(clearances) if clearance < 0]
    flagged_steps = [
        step for step, frame in enumerate(frames[1:], 1) if frame["collision"]["pedestrian"]
    ]
    if 0 in contact_steps or flagged_steps != contact_steps:
        raise ValueError("pedestrian contact flags disagree with simulator disc geometry")
    if any(frame["collision"]["obstacle"] or frame["collision"]["robot"] for frame in frames[1:]):
        raise ValueError("unexpected wall or robot contact")
    if bool(contact_steps) != contact_required:
        raise ValueError("crossing did not produce the declared contact outcome")
    if (
        trial["metrics"]["ped_collision_count"] != len(contact_steps)
        or trial["metrics"]["collisions"] != len(contact_steps)
        or trial["metrics"]["obstacle_collision_count"] != 0
        or trial["outcome"]["collision_event"] != bool(contact_steps)
    ):
        raise ValueError("episode outcome or metrics disagree with truth contacts")
    if contact_steps and (
        trial["termination"] != "collision"
        or trial["metrics"]["success"] != 0
        or len(trial["contacts"]) != len(contact_steps)
        or any(
            event["collision_partner_type"] != "pedestrian"
            or event["collision_partner_id"] != "0"
            or event["exact_event_source"] != "runtime.step.meta.is_pedestrian_collision"
            or not math.isclose(event["collision_time"], step * dt)
            for event, step in zip(trial["contacts"], contact_steps, strict=True)
        )
    ):
        raise ValueError("contact event identity, timing or termination disagrees with truth")
    if not contact_steps and (
        trial["termination"] != "success"
        or trial["metrics"]["success"] != 1
        or not trial["outcome"]["route_complete"]
        or trial["contacts"]
    ):
        raise ValueError("contact-free crossing did not finish cleanly")
    return {
        "min_clearance_m": min(clearances),
        "first_contact_s": contact_steps[0] * dt if contact_steps else None,
    }


def _check_bound_observations(trial: dict, loss_steps: range, dt: float, *, orca: bool) -> None:
    """Check recovery against current truth and the actual RVO2 agent population."""
    samples, frames = trial["observations"], trial["frames"]
    if len(samples) != len(frames) - 1:
        raise ValueError("planner inputs do not align with the pre-action truth frames")
    validate_observations(samples, loss_steps, expected_count=1)
    actor_id = frames[0]["pedestrians"][0]["actor_id"]
    for sample, frame in zip(samples, frames[:-1], strict=True):
        if (
            not math.isclose(frame["time_s"], sample["step"] * dt)
            or frame["pedestrians"][0]["actor_id"] != actor_id
            or math.dist(sample["source"]["positions"][0], _pedestrian_position(frame)) > 1e-5
        ):
            raise ValueError("source observations disagree with simulator truth")
        if orca and sample["rvo2_pedestrian_agents"] != sample["planner"]["count"]:
            raise ValueError("RVO2 did not consume the declared pedestrian population")
    if frames[-1]["pedestrians"][0]["actor_id"] != actor_id:
        raise ValueError("truth pedestrian identity changed at termination")


def _solo_conflict(robot: list[Frame], ped: list[Frame], radius_sum: float, dt: float) -> float:
    """Find the first synchronous solo sample inside the combined disc radius.

    Returns:
        Hypothetical contact time in seconds.
    """
    for index in range(min(len(robot), len(ped))):
        robot_frame, ped_frame = robot[index], ped[index]
        if not (
            math.isclose(robot_frame["time_s"], index * dt)
            and math.isclose(ped_frame["time_s"], index * dt)
        ):
            raise ValueError("solo control clocks do not align")
        if math.dist(_robot_position(robot_frame), _pedestrian_position(ped_frame)) < radius_sum:
            return index * dt
    raise ValueError("solo controls never reach the conflict simultaneously")


def _validate_pair(
    trials: dict[str, dict],
    robot_only: list[Frame],
    pedestrian_only: list[Frame],
    loss: range,
    dt: float,
    radius_sum: float,
) -> dict:
    """Check matched truth, oracle equivalence and each arm's declared outcome.

    Returns:
        Per-arm minimum truth clearances and contact times.
    """
    stock, oracle, treatment = (trials[arm] for arm in ("stock_oracle", "oracle", "loss"))
    if any(oracle[key] != stock[key] for key in stock if key != "observations"):
        raise ValueError("instrumented oracle differs from the ordinary benchmark episode")
    if treatment["frames"][: loss.start + 1] != oracle["frames"][: loss.start + 1]:
        raise ValueError("loss arm differs before the first affected action")
    findings = {}
    for name, trial in trials.items():
        frames = trial["frames"]
        if frames[0]["robot"] != robot_only[0]["robot"]:
            raise ValueError("solo and paired trials do not share the robot reset pose")
        if any(
            _pedestrian_position(frame) != _pedestrian_position(solo)
            for frame, solo in zip(frames, pedestrian_only[: len(frames)], strict=True)
        ):
            raise ValueError("paired simulation changed the solo pedestrian trajectory")
        if name != "stock_oracle":
            _check_bound_observations(
                trial, range(0) if name == "oracle" else loss, dt, orca=name != "contact_control"
            )
        finding = _check_trial(
            trial, radius_sum, dt, contact_required=name in ("loss", "contact_control")
        )
        if finding["first_contact_s"] is not None and finding["first_contact_s"] <= loss.stop * dt:
            raise ValueError("truth contact occurred before a recovered track reached the planner")
        findings[name] = finding
    return findings


def run_proof(config_path: Path, trace_path: Path) -> dict:
    """Run the matched crossing, its stock oracle and its controls.

    Returns:
        Per-seed proof summaries. Full input and truth traces go to the requested file.
    """
    launch = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if launch["schema_version"] != "robot_sf.uncertain_crossing_proof.v1":
        raise ValueError("unexpected crossing proof version")
    scenario_path = (config_path.parent / launch["scenario_matrix"]).resolve()
    (loaded,) = load_scenarios(scenario_path)
    scenario = dict(loaded)
    seeds = scenario["seeds"]
    if not seeds or len(set(seeds)) != len(seeds) or any(seed not in DEV_SEEDS for seed in seeds):
        raise ValueError("crossing proof requires unique development seeds")
    config = build_env_config(scenario, scenario_path=scenario_path)
    robot_radius, ped_radius = config.robot_config.radius, config.sim_config.ped_radius
    radius_sum = robot_radius + ped_radius
    dt = config.sim_config.time_per_step_in_secs
    horizon = scenario["simulation_config"]["max_episode_steps"]
    loss = range(launch["loss"]["first_step"], launch["loss"]["end_step"])
    if not 0 < loss.start < loss.stop < horizon:
        raise ValueError("loss must start after reset and end before the horizon")
    (map_def,) = config.map_pool.map_defs.values()
    walls = [Polygon(obstacle.vertices) for obstacle in map_def.obstacles]
    (actor,) = scenario["single_pedestrians"]
    ped_route = LineString([actor["start"], actor["goal"]])
    orca, goal = launch["planners"]["orca"], launch["planners"]["goal"]
    if orca.get("allow_fallback") is not False:
        raise ValueError("ORCA fallback must be explicitly disabled")
    results = []
    with trace_path.open("x", encoding="utf-8") as stream:
        for seed in seeds:
            robot_only = _robot_trial(
                make_actor_free_scenario(scenario), scenario_path, seed, "orca", orca
            )
            pedestrian_only = _pedestrian_control(config, seed, horizon, dt)
            stock = _robot_trial(scenario, scenario_path, seed, "orca", orca)
            oracle = _robot_trial(scenario, scenario_path, seed, "orca", orca, range(0))
            treatment = _robot_trial(scenario, scenario_path, seed, "orca", orca, loss)
            contact = _robot_trial(scenario, scenario_path, seed, "goal", goal, loss)
            trials = {
                "stock_oracle": stock,
                "oracle": oracle,
                "loss": treatment,
                "contact_control": contact,
            }
            stream.write(
                json.dumps(
                    {
                        "seed": seed,
                        "dt_s": dt,
                        "loss_steps": [loss.start, loss.stop],
                        "robot_radius_m": robot_radius,
                        "pedestrian_radius_m": ped_radius,
                        "robot_only": robot_only,
                        "pedestrian_only": pedestrian_only,
                        **trials,
                    },
                    sort_keys=True,
                    allow_nan=False,
                )
                + "\n"
            )

            robot_frames = robot_only["frames"]
            clearances = {
                "robot_swept_m": _wall_clearance(robot_frames, walls, "robot", robot_radius),
                "pedestrian_swept_m": _wall_clearance(
                    pedestrian_only, walls, "pedestrian", ped_radius
                ),
                "pedestrian_centerline_m": min(ped_route.distance(wall) for wall in walls)
                - ped_radius,
            }
            if (
                min(clearances.values()) <= 0
                or robot_only["termination"] != "success"
                or robot_only["outcome"]["collision_event"]
                or math.dist(_pedestrian_position(pedestrian_only[-1]), actor["goal"]) > 0.5
            ):
                raise ValueError("solo approaches are not traversable")
            conflict_s = _solo_conflict(robot_frames, pedestrian_only, radius_sum, dt)
            if loss.stop * dt >= conflict_s:
                raise ValueError("the track does not recover before the solo conflict")
            findings = _validate_pair(trials, robot_frames, pedestrian_only, loss, dt, radius_sum)
            results.append(
                {
                    "seed": seed,
                    "solo_conflict_s": conflict_s,
                    "loss_input_steps": [loss.start, loss.stop],
                    "recovery_s": loss.stop * dt,
                    "rvo2_verified_calls": len(oracle["observations"])
                    + len(treatment["observations"]),
                    "clearances": clearances,
                    "trials": findings,
                }
            )
    return {"dt_s": dt, "trials": results}


def main() -> int:
    """Run the versioned development launch and print its concise findings."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--traces", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run_proof(args.config, args.traces), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
