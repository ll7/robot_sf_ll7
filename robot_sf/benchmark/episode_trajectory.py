"""Per-episode trajectory sidecars and columns derived from trace predicates."""

from __future__ import annotations

import gzip
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import numpy as np

from robot_sf.benchmark.analysis_trace import canonical_json, trace_artifact_sha256
from robot_sf.benchmark.json_artifacts import json_artifact
from robot_sf.benchmark.planner_inclusion import to_jsonable_payload
from robot_sf.ped_npc.walks import people_of

TRAJECTORY_SCHEMA_VERSION = "episode-trajectory.v1"
_COUNTERS = ("contact_projection_fallback_count", "contact_projection_unresolved_count")


def trajectory_diagnostics(
    simulator: Any, actor_ids: list[str] | None, *, route_restarts: dict[str, int]
) -> dict[str, Any]:
    """Snapshot group membership, route restarts and cumulative contact diagnostics.

    ``route_restarts`` counts, per simulator row, how often the person was set back to the
    start of the route. Rows that were never set back may be absent.

    Returns:
        Per-frame diagnostics. An empty group map means no groups were present.
    """
    groups = getattr(getattr(simulator, "groups", None), "groups", None)
    membership = None
    if groups is not None:
        membership = {
            str(group_id): [
                actor_ids[slot] if actor_ids is not None and slot < len(actor_ids) else str(slot)
                for slot in sorted(members)
            ]
            for group_id, members in groups.items()
            if members
        }
    diagnostics: dict[str, Any] = {
        "pedestrian_groups": membership,
        "pedestrian_route_restarts": {
            actor_ids[int(slot)]
            if actor_ids is not None and int(slot) < len(actor_ids)
            else slot: count
            for slot, count in route_restarts.items()
        },
    }
    contact_solver = getattr(simulator, "pysf_sim", None)
    counters = {
        key: int(value)
        for key in _COUNTERS
        if (value := getattr(contact_solver, key, None)) is not None
    }
    if counters:
        diagnostics["contact_fallback_counters"] = counters
    return diagnostics


def sight_of(sensors: Any, count: int) -> list[tuple[str | None, int | None]]:
    """Say for each person what the robot's sensor knows of them in its latest observation.

    ``measured``: this observation holds a measurement of the person, exact or noisy.
    ``remembered``: the person was not measured, the row is carried on from the last measurement.
    ``absent``: the observation has no row for them. The second value is the row in the list that
    the planner gets, which is sorted by distance and can change from frame to frame.

    Returns:
        One pair per simulator row. Both are None if the sensor does not tell.

    Raises:
        ValueError: If the sensor's rows do not belong to these people.
    """
    sensor = getattr(sensors, "wrapped_adapter", sensors)
    rows = getattr(sensor, "current_source_indices", None)
    live = getattr(sensor, "current_pedestrian_visibility", None)
    if rows is None or live is None:
        return [(None, None)] * count
    if len(rows) != len(live) or len(set(rows)) != len(rows) or not set(rows) <= set(range(count)):
        raise ValueError("the rows of the observation do not belong to the people of this frame")
    sight: list[tuple[str | None, int | None]] = [("absent", None)] * count
    for place, (person, measured) in enumerate(zip(rows, live, strict=True)):
        sight[person] = ("measured" if measured else "remembered", place)
    return sight


def start_state(simulator: Any, people: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Describe the start of a trip beyond places: routes, goals, speeds and first sight.

    Two trips begin alike if this block, the places, the headings and the groups of their first
    frames are equal. ``people`` holds one entry per simulator row with the person's identifier and
    whether the observation of the first decision shows them.

    Returns:
        The robot's whole route with its goal, and where each person walks and how fast. None for a
        simulator that does not tell.
    """
    navigators = getattr(simulator, "robot_navs", None)
    crowd = getattr(getattr(simulator, "pysf_sim", None), "peds", None)
    if not navigators or not getattr(navigators[0], "waypoints", None) or crowd is None:
        return None
    navigator = navigators[0]
    points = [[float(x), float(y)] for x, y in navigator.waypoints]
    zone = getattr(navigator, "goal_zone", None)
    robot = {
        "route": points,
        "next_point": int(navigator.waypoint_id),
        "goal": points[-1],
        "goal_zone": [[float(x), float(y)] for x, y in zone] if zone is not None else None,
    }
    most = np.asarray(crowd.max_speeds, dtype=float).reshape(-1)
    wanted = getattr(crowd, "desired_speeds", None)
    columns = {
        "speed_m_s": np.linalg.norm(np.asarray(crowd.vel(), dtype=float).reshape(-1, 2), axis=1),
        "desired_speed_m_s": most if wanted is None else np.asarray(wanted, dtype=float),
        "max_speed_m_s": most,
        "walks_toward": np.asarray(crowd.goal(), dtype=float).reshape(-1, 2),
    }
    walks = people_of(simulator)
    if any(len(column) != len(people) for column in (walks, *columns.values())):
        return None
    rows = [
        {**person, **{name: column[i].tolist() for name, column in columns.items()}, **walk}
        for i, (person, walk) in enumerate(zip(people, walks, strict=True))
    ]
    return {"robot": robot, "pedestrians": rows}


def _predicate_columns(record: dict[str, Any], trace: dict[str, Any]) -> dict[str, str]:
    """Evaluate the workbench predicates on the same frames that are exported.

    Returns:
        One status per predicate, including unavailable input and evaluated absence.
    """
    from robot_sf.analysis_workbench.simulation_trace_export import (  # noqa: PLC0415
        SIMULATION_TRACE_EXPORT_SCHEMA_VERSION,
        SimulationTraceExport,
        SimulationTraceFrame,
        SimulationTraceSource,
    )
    from robot_sf.analysis_workbench.trace_failure_predicates import (  # noqa: PLC0415
        TRACE_FAILURE_PREDICATE_IDS,
        VALIDITY_STATUS_NO_PREDICATE_OBSERVED,
        VALIDITY_STATUS_UNAVAILABLE_DATA,
        VALIDITY_STATUS_VALID,
        extract_trace_failure_predicates,
    )

    frames = []
    has_deadlock_channel = False
    for step in trace["steps"]:
        planner = dict(step.get("planner", {}))
        if "reported_event" in planner:
            has_deadlock_channel = True
        if step is trace["steps"][-1] and record["outcome"]["timeout_event"]:
            planner["event"] = "timeout"
        # The predicate concerns the nearest pedestrian on the frame; a blocked
        # view of some other pedestrian does not determine that event.
        if step["pedestrians"] and all(value is not None for value in step["robot"]["position"]):
            x, y = step["robot"]["position"]
            candidates = (actor for actor in step["pedestrians"] if None not in actor["position"])
            nearest = min(
                candidates,
                key=lambda actor: (actor["position"][0] - x) ** 2 + (actor["position"][1] - y) ** 2,
                default={},
            )
            visibility = nearest.get("visibility_state")
            if visibility in {"visible", "occluded"}:
                planner["occluded"] = visibility == "occluded"
        frames.append(
            SimulationTraceFrame(
                step=step["step"],
                time_s=step["time_s"],
                robot={**step["robot"], "radius": step["robot"]["radius_m"]},
                pedestrians=[
                    {**actor, "radius": actor["radius_m"]} for actor in step["pedestrians"]
                ],
                planner=planner,
            )
        )
    typed = SimulationTraceExport(
        schema_version=SIMULATION_TRACE_EXPORT_SCHEMA_VERSION,
        trace_id=record["episode_id"],
        source=SimulationTraceSource(
            scenario_id=record["scenario_id"],
            seed=record["seed"],
            planner_id=record["algo"],
            episode_id=record["episode_id"],
            generated_by="benchmark_map_runner",
        ),
        evidence_boundary="analysis_workbench_only",
        coordinate_frame=trace["coordinate_frame"],
        units=trace["units"],
        frames=frames,
    )
    matrix = {
        "matrix": {
            "required_trace_fields_by_predicate": {
                "late_evasive_reaction": [
                    "planner.selected_action.linear_velocity",
                    "planner.selected_action.angular_velocity",
                ],
                "oscillatory_local_control": ["planner.selected_action.angular_velocity"],
            },
        },
    }
    statuses = dict.fromkeys(TRACE_FAILURE_PREDICATE_IDS, VALIDITY_STATUS_NO_PREDICATE_OBSERVED)
    if not has_deadlock_channel:
        statuses["bottleneck_deadlock"] = VALIDITY_STATUS_UNAVAILABLE_DATA
    for event in extract_trace_failure_predicates(typed, matrix=matrix)["predicates"]:
        predicate = event["predicate_id"]
        if statuses[predicate] != VALIDITY_STATUS_VALID:
            statuses[predicate] = event["validity_status"]
    return {f"trace_failure_{name}": status for name, status in statuses.items()}


def prepare_episode_trajectory(
    record: dict[str, Any],
    *,
    diagnostics: list[dict[str, Any]],
    initial_pedestrian_headings: list[float] | None,
) -> None:
    """Stage a trajectory for the episode writer and add its predicate columns."""
    metadata = record["algorithm_metadata"]
    trace = metadata.pop("analysis_trace", None)
    if trace is None:
        raise ValueError("episode trajectory unavailable: analysis trace could not be built")
    trace["schema_version"] = TRAJECTORY_SCHEMA_VERSION
    trace["episode_id"] = record["episode_id"]
    trace["seed"] = record["seed"]
    for frame, snapshot in zip(trace["steps"], diagnostics, strict=True):
        if "robot_velocity" in snapshot:
            frame["robot"]["velocity"] = snapshot.pop("robot_velocity")
        velocities = snapshot.pop("pedestrian_velocities", {})
        restarts = snapshot.pop("pedestrian_route_restarts")
        sight = snapshot.pop("pedestrian_sight", {})
        for actor in frame["pedestrians"]:
            actor["observed"], actor["observed_row"] = sight.get(str(actor["id"]), (None, None))
            actor["route_restarts"] = restarts.get(str(actor["id"]), 0)
            actor["velocity"] = velocities.get(str(actor["id"]), actor["velocity"])
        frame.update(snapshot)
    for slot, actor in enumerate(trace["steps"][0]["pedestrians"]):
        actor["heading"] = (
            initial_pedestrian_headings[slot] if initial_pedestrian_headings is not None else None
        )
    trace = to_jsonable_payload(json_artifact(trace))
    record.update(_predicate_columns(record, trace))
    record["_episode_trajectory_payload"] = trace


def write_episode_trajectory(record: dict[str, Any], output: Path) -> None:
    """Write the sidecar atomically before a JSONL row can reference it."""
    trace = record.get("_episode_trajectory_payload")
    if trace is None:
        return
    force_samples = record["algorithm_metadata"].pop("robot_force_samples", None)
    if force_samples is not None:
        trace["robot_force_samples"] = to_jsonable_payload(force_samples)
        missing = record.get("nonfinite_values", {})
        for pointer in list(missing):
            if pointer.startswith("/algorithm_metadata/robot_force_samples/"):
                trace.setdefault("nonfinite_values", {})[
                    pointer.removeprefix("/algorithm_metadata")
                ] = missing.pop(pointer)
        if not missing:
            record.pop("nonfinite_values", None)
    trace["artifact_sha256"] = trace_artifact_sha256(trace)
    record["provenance"]["artifact_sha256"] = trace["artifact_sha256"]
    compressed = gzip.compress(canonical_json(trace).encode("utf-8"), compresslevel=3, mtime=0)
    digest = sha256(compressed).hexdigest()
    directory = output.with_name(f"{output.stem}.trajectories")
    directory.mkdir(parents=True, exist_ok=True)
    destination = directory / f"{digest}.json.gz"
    handle = NamedTemporaryFile(dir=directory, delete=False)
    temporary = Path(handle.name)
    try:
        with handle:
            handle.write(compressed)
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    record["episode_trajectory"] = {
        "schema_version": TRAJECTORY_SCHEMA_VERSION,
        "path": destination.relative_to(output.parent).as_posix(),
        "sha256": digest,
        "bytes": len(compressed),
    }
    del record["_episode_trajectory_payload"]
