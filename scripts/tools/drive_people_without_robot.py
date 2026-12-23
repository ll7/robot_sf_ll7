"""Run recorded trips once more without the robot, people only.

How much later people reach a place because of the robot needs the same start without it::

    uv run python scripts/tools/drive_people_without_robot.py --recorded RUN ... --out OUT --share 0/4

Each RUN is a folder with ``episodes.jsonl`` files and their paths, at any depth. Every scene and
start in them is run once, however many planners drove it. The world is built and reset exactly as
for the trip, with the robot, because its size takes part in placing people. Before a run counts,
three things must equal every recording of this start: places and speeds at the reset, everybody's
walking speed, and places and speeds one step later (people move before the robot does, so this step
needs no planner). Only then the robot and its force on people are taken out, and nothing else.
The run lasts to the time limit of the trip.

OUT holds ``trips_<share>.jsonl`` with one line per run and ``paths/`` with one compressed JSON file
per run: people's places and speeds for the reset and every step, and how often each one was set back
to the start of a route. People keep the row they have in the recorded paths. ``people`` says who
walks to a place of their own and who follows a script that needs the robot. A second start skips
runs that are complete. Starts are never printed.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

from robot_sf.benchmark.map_runner.map_runner_env import build_env_config
from robot_sf.benchmark.map_runner.map_runner_episode import _read_pedestrian_respawn_epochs
from robot_sf.benchmark.scenario.footway_encounter import prepare_encounter
from robot_sf.benchmark.utils import _git_hash_fallback
from robot_sf.common.artifact_paths import get_repository_root
from robot_sf.gym_env.environment_factory import make_robot_env
from robot_sf.ped_npc.ped_robot_force import PedRobotForce

SCHEMA = "people-without-robot.v1"
TOLERANCE = 1e-9


def recorded_trips(folders: list[Path]) -> dict[tuple[str, int], list[tuple[dict, Path]]]:
    """Return the rows of every scene and start with their path files."""
    trips: dict[tuple[str, int], list[tuple[dict, Path]]] = {}
    for folder in folders:
        files = sorted(folder.rglob("episodes.jsonl"))
        if not files:
            raise FileNotFoundError(f"no episodes.jsonl in {folder}")
        for file in files:
            for line in file.read_text(encoding="utf-8").splitlines():
                row = json.loads(line)
                path = file.parent / row["episode_trajectory"]["path"]
                trips.setdefault((row["scenario_id"], int(row["seed"])), []).append((row, path))
    return trips


def _state(simulator: Any) -> np.ndarray:
    places = np.asarray(simulator.ped_pos, dtype=float).reshape(-1, 2)
    speeds = np.asarray(simulator.ped_vel, dtype=float).reshape(-1, 2)
    return np.column_stack((places, speeds)).copy()


def _recorded_state(frame: dict[str, Any]) -> np.ndarray:
    people = sorted(frame["pedestrians"], key=lambda p: int(p["actor_id"].rsplit("-", 1)[-1]))
    return np.array([[*p["position"], *p["velocity"]] for p in people]).reshape(-1, 4)


def _speeds(record: dict[str, Any] | None) -> dict[str, Any]:
    return {} if record is None else json.loads(json.dumps(record))


def _difference(name: str, scene: str, here: np.ndarray, there: np.ndarray) -> float:
    """Return the largest difference, or refuse the run."""
    if here.shape != there.shape:
        raise ValueError(f"{scene}: {name}: {len(here)} people, recorded {len(there)}")
    largest = float(np.abs(here - there).max(initial=0.0))
    if not largest <= TOLERANCE:
        raise ValueError(f"{scene}: {name} differ from the recorded trip by {largest:.3g}")
    return largest


def people_of(simulator: Any) -> list[dict[str, Any]]:
    """Return for each person what decides where they walk."""
    people = [{"walks": "random targets"} for _ in simulator.ped_pos]
    for behavior in simulator.peds_behaviors:
        for group, navigator in getattr(behavior, "navigators", {}).items():
            for row in behavior.groups.groups[group]:
                path = navigator.waypoints[navigator.waypoint_id :]
                people[behavior.global_ped_offset + row] = {"walks": "route", "path": path}
        for runtime in getattr(behavior, "_runtimes", []):
            entry = runtime.definition
            path = entry.trajectory or ([entry.goal] if entry.goal is not None else [])
            if entry.hold_until_robot_within_m is not None or "approach_event" in entry.metadata:
                walks = "waits for the robot"
            elif entry.role in ("follow", "accompany") or (entry.role == "lead" and not path):
                walks = "with the robot"
            elif entry.role in ("wait", "join", "leave") or not path:
                walks = "script without a destination"
            else:
                walks = "own path"
            people[runtime.ped_id] = {
                "walks": walks,
                "path": path,
                "role": entry.role,
                "start_delay_s": float(entry.start_delay_s),
                "waits_on_the_way": bool(entry.wait_at),
            }
    return people


def take_robot_out(simulator: Any) -> None:
    """Remove the robot and its force on people; every other force stays.

    The callbacks of the people read these same lists, so the lists are emptied, not replaced. A
    scene may switch the robot's force off; then there is none to remove.
    """
    simulator.robots.clear()
    simulator.robot_navs.clear()
    if simulator.perceived_robots is not None:
        simulator.perceived_robots.clear()
    forces = simulator.pysf_sim.forces
    of_robot = [force for force in forces if isinstance(force, PedRobotForce)]
    if len(of_robot) != int(bool(simulator.config.prf_config.is_active)):
        raise ValueError("the scene's switch and the robot's force on people disagree")
    for force in of_robot:
        forces.remove(force)
    discs = simulator.pysf_sim.peds.get_contact_fixed_discs
    if simulator.robot_poses or (discs is not None and discs()):
        raise ValueError("people still see a robot")


def run(rows: list[tuple[dict[str, Any], Path]]) -> dict[str, Any]:
    """Run one start without the robot after checking it against every recording of it."""
    row = rows[0][0]
    scene, start = row["scenario_id"], int(row["seed"])
    root = get_repository_root()
    scenario = json.loads(json.dumps(row["scenario_params"]))
    scenario["map_file"] = str(root / scenario["map_file"])
    limit, dt = int(scenario["run_horizon"]), float(scenario["run_dt"])
    prepared, _ = prepare_encounter(scenario, start)
    config = build_env_config(prepared, scenario_path=root / "configs/scenarios/scene.yaml")
    config.sim_config.time_per_step_in_secs = dt
    config.sim_config.sim_time_in_secs = dt * limit
    env = make_robot_env(config=config, seed=start, debug=False)
    try:
        env.reset(seed=start)
        simulator = env.simulator
        first, speeds = _state(simulator), _speeds(simulator.pysf_sim.peds.speed_model_record)
        simulator.step_once([(0.0, 0.0)])
        second = _state(simulator)
        largest = 0.0
        for recorded, path in rows:
            if int(recorded["scenario_params"]["run_horizon"]) != limit:
                raise ValueError(f"{scene}: recordings with different time limits")
            model = recorded["effective_physics"]["pedestrian_speed_model"]
            if speeds != model.get("foundation_speed_record", {}):
                raise ValueError(f"{scene}: walking speeds differ from the recorded trip")
            frames = json.loads(gzip.decompress(path.read_bytes()))["steps"]
            for name, here, frame in (
                ("reset", first, frames[0]),
                ("first step", second, frames[1]),
            ):
                largest = max(largest, _difference(name, scene, here, _recorded_state(frame)))
        env.reset(seed=start)
        simulator = env.simulator
        _difference("second reset", scene, _state(simulator), first)
        people = people_of(simulator)
        take_robot_out(simulator)
        frames = [{"people": _state(simulator).tolist(), "restarts": {}}]
        for _ in range(limit):
            simulator.step_once([])
            restarts = _read_pedestrian_respawn_epochs(simulator)
            frames.append({"people": _state(simulator).tolist(), "restarts": restarts})
        if not np.isfinite([p for f in frames for p in f["people"]]).all():
            raise ValueError(f"{scene}: places that are not numbers")
    finally:
        env.close()
    return {
        "schema_version": SCHEMA,
        "scenario_id": scene,
        "seed": start,
        "dt": dt,
        "steps": limit,
        "git_hash": _git_hash_fallback(),
        "recorded_git_hashes": sorted({r["git_hash"] for r, _ in rows}),
        "recorded_planners": sorted({p.parent.parent.name for _, p in rows}),
        "largest_difference": largest,
        "people": people,
        "columns": ["x_m", "y_m", "vx_m_s", "vy_m_s"],
        "frames": frames,
    }


def main(argv: list[str] | None = None) -> int:
    """Run one share of the recorded starts.

    Returns:
        0 when every run of the share is there, 1 when a start was refused.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--recorded", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--share", default="0/1", help="part i of n, written i/n")
    args = parser.parse_args(argv)
    part, parts = (int(v) for v in args.share.split("/"))
    if not 0 <= part < parts:
        parser.error("--share needs i/n with 0 <= i < n")
    trips = recorded_trips(args.recorded)
    log = args.out / f"trips_{part}_of_{parts}.jsonl"
    (args.out / "paths").mkdir(parents=True, exist_ok=True)
    done = {}
    for line in log.read_text(encoding="utf-8").splitlines() if log.exists() else ():
        entry = json.loads(line)
        done[entry["scenario_id"], entry["seed"]] = entry
    refused = 0
    for key in sorted(trips)[part::parts]:
        if key in done and (args.out / done[key]["path"]).is_file():
            continue
        try:
            result = run(trips[key])
        except ValueError as error:
            refused += 1
            print(f"refused: {error}", file=sys.stderr)
            continue
        data = gzip.compress(json.dumps(result, separators=(",", ":")).encode(), mtime=0)
        digest = hashlib.sha256(data).hexdigest()
        path = args.out / "paths" / f"{digest}.json.gz"
        path.write_bytes(data)
        entry = {k: v for k, v in result.items() if k not in ("frames", "people", "columns")}
        entry |= {"path": f"paths/{path.name}", "sha256": digest, "recordings": len(trips[key])}
        with log.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(entry) + "\n")
    print(f"share {args.share}: {len(sorted(trips)[part::parts])} starts, {refused} refused")
    return int(refused > 0)


if __name__ == "__main__":
    raise SystemExit(main())
