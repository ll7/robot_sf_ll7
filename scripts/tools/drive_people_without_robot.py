"""Run people alone, and replay recorded trips until everybody is at their goal.

How much later people reach their goal because of the robot needs two runs of the same start: one
without the robot, and the recorded trip continued after the robot has arrived::

    uv run python scripts/tools/drive_people_without_robot.py --recorded RUN ... --out OUT --share 0/4

Each RUN is a folder with ``episodes.jsonl`` files and their paths, at any depth.

*Without the robot.* Every scene and start in the recordings is run once, however many planners drove
it. The world is built and reset exactly as for the trip, with the robot, because its size takes part
in placing people. A run counts only if three things equal every recording of this start: places and
speeds at the reset, everybody's walking speed, and places and speeds one step later (people move
before the robot does, so this step needs no planner). Then the robot and its force on people are
taken out, and nothing else. The run lasts to the time limit of the trip.

*Replay.* Every recorded trip in which the robot arrived is played once more with the recorded
commands and without a planner. When the robot arrives, it is taken out in the same way, and
everybody walks on until all who have a goal of their own are there, at most to the time limit. A
replay counts only if every arrival in the recorded part comes out in the same step, for both radii,
and nobody else arrives in it. A trip that fails is not stored but listed with its reason.

An arrival is the first step within 0.50 m (check: 0.20 m) of the last point of a single person's
path, or the first change of route of a group's member.

OUT holds ``trips_<share>.jsonl`` with one line per run, ``not_read_<share>.jsonl`` with the refused
ones and ``paths/`` with one compressed JSON file per run: people's places and speeds for the reset
and every step, and how often each one was set back to the start of a route. People keep the row they
have in the recorded paths. ``people`` says who walks to a place of their own and who follows a script
that needs the robot. A second start skips runs that are complete. Starts are never printed.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import sys
from collections import Counter
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from robot_sf.benchmark.map_runner.map_runner_env import build_env_config
from robot_sf.benchmark.map_runner.map_runner_episode import _read_pedestrian_respawn_epochs
from robot_sf.benchmark.scenario.footway_encounter import prepare_encounter
from robot_sf.benchmark.utils import _git_hash_fallback
from robot_sf.common.artifact_paths import get_repository_root
from robot_sf.gym_env.environment_factory import make_robot_env
from robot_sf.ped_npc.ped_robot_force import PedRobotForce

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

SCHEMA = "people-without-robot.v2"
TOLERANCE = 1e-9
#: Distance from the goal at which a single person has arrived, and the stricter check.
RADII_M = (0.50, 0.20)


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


def planner_of(path: Path) -> str:
    """Return the planner that a recorded path belongs to, from the campaign's folder."""
    return path.parent.parent.name.split("__")[0]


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


@contextmanager
def _world(row: dict[str, Any]) -> Iterator[Any]:
    """Open the world of a recorded trip, reset to its start."""
    root, start = get_repository_root(), int(row["seed"])
    scenario = json.loads(json.dumps(row["scenario_params"]))
    scenario["map_file"] = str(root / scenario["map_file"])
    prepared, _ = prepare_encounter(scenario, start)
    config = build_env_config(prepared, scenario_path=root / "configs/scenarios/scene.yaml")
    config.sim_config.time_per_step_in_secs = float(scenario["run_dt"])
    config.sim_config.sim_time_in_secs = float(scenario["run_dt"]) * int(scenario["run_horizon"])
    env = make_robot_env(config=config, seed=start, debug=False)
    try:
        env.reset(seed=start)
        yield env
    finally:
        env.close()


def _steps_of(path: Path) -> list[dict[str, Any]]:
    return json.loads(gzip.decompress(path.read_bytes()))["steps"]


def _check_speeds(simulator: Any, row: dict[str, Any]) -> None:
    speeds = _speeds(simulator.pysf_sim.peds.speed_model_record)
    model = row["effective_physics"]["pedestrian_speed_model"]
    if speeds != model.get("foundation_speed_record", {}):
        raise ValueError(f"{row['scenario_id']}: walking speeds differ from the recorded trip")


def _frame(simulator: Any) -> dict[str, Any]:
    restarts = _read_pedestrian_respawn_epochs(simulator)
    return {"people": _state(simulator).tolist(), "restarts": restarts}


def arrivals(
    people: list[dict[str, Any]], frames: list[dict[str, Any]], radius: float
) -> list[int | None]:
    """Return for each person the first step at their goal; None if it never comes or has no goal."""
    places = np.array([f["people"] for f in frames], dtype=float).reshape(len(frames), -1, 4)
    steps: list[int | None] = []
    for row, person in enumerate(people):
        if person["walks"] == "own path":
            there = np.linalg.norm(places[:, row, :2] - person["path"][-1], axis=1) <= radius
        elif person["walks"] == "route":
            there = np.array([f["restarts"].get(str(row), 0) > 0 for f in frames])
        else:
            there = np.zeros(1, dtype=bool)
        steps.append(int(there.argmax()) if there.any() else None)
    return steps


def _result(kind: str, row: dict[str, Any], **values: Any) -> dict[str, Any]:
    if not np.isfinite([p for f in values["frames"] for p in f["people"]]).all():
        raise ValueError(f"{row['scenario_id']}: places that are not numbers")
    return {
        "schema_version": SCHEMA,
        "kind": kind,
        "scenario_id": row["scenario_id"],
        "seed": int(row["seed"]),
        "dt": float(row["scenario_params"]["run_dt"]),
        "steps": len(values["frames"]) - 1,
        "git_hash": _git_hash_fallback(),
        "columns": ["x_m", "y_m", "vx_m_s", "vy_m_s"],
        **values,
    }


def run(rows: list[tuple[dict[str, Any], Path]]) -> dict[str, Any]:
    """Run one start without the robot after checking it against every recording of it."""
    row = rows[0][0]
    scene, start = row["scenario_id"], int(row["seed"])
    limit = int(row["scenario_params"]["run_horizon"])
    with _world(row) as env:
        simulator = env.simulator
        first = _state(simulator)
        for recorded, _ in rows:
            _check_speeds(simulator, recorded)
        simulator.step_once([(0.0, 0.0)])
        second = _state(simulator)
        largest = 0.0
        for recorded, path in rows:
            if int(recorded["scenario_params"]["run_horizon"]) != limit:
                raise ValueError(f"{scene}: recordings with different time limits")
            steps = _steps_of(path)
            for name, here, frame in (
                ("reset", first, steps[0]),
                ("first step", second, steps[1]),
            ):
                largest = max(largest, _difference(name, scene, here, _recorded_state(frame)))
        env.reset(seed=start)
        simulator = env.simulator
        _difference("second reset", scene, _state(simulator), first)
        people = people_of(simulator)
        take_robot_out(simulator)
        frames = [_frame(simulator)]
        for _ in range(limit):
            simulator.step_once([])
            frames.append(_frame(simulator))
    return _result(
        "without robot",
        row,
        recorded_git_hashes=sorted({r["git_hash"] for r, _ in rows}),
        recorded_planners=sorted({planner_of(p) for _, p in rows}),
        largest_difference=largest,
        people=people,
        frames=frames,
    )


def replay(row: dict[str, Any], path: Path) -> dict[str, Any]:
    """Play a recorded trip with its commands, take the robot out and let everybody walk on."""
    scene, limit = row["scenario_id"], int(row["scenario_params"]["run_horizon"])
    recorded = _steps_of(path)
    with _world(row) as env:
        simulator = env.simulator
        _check_speeds(simulator, row)
        _difference("reset", scene, _state(simulator), _recorded_state(recorded[0]))
        people = people_of(simulator)
        frames, robot = [_frame(simulator)], [list(simulator.robots[0].pos)]
        for step in recorded[1:]:
            command = step["controls"]["environment_action"]
            if command["kind"] != "acceleration":
                raise ValueError(f"{scene}: recorded commands are no accelerations")
            simulator.step_once([(command["linear_velocity"], command["angular_velocity"])])
            frames.append(_frame(simulator))
            robot.append(list(simulator.robots[0].pos))
        seen = [
            {
                "people": _recorded_state(step).tolist(),
                "restarts": {
                    p["actor_id"].rsplit("-", 1)[-1]: p["route_restarts"]
                    for p in step["pedestrians"]
                },
            }
            for step in recorded
        ]
        late = {
            radius: (arrivals(people, frames, radius), arrivals(people, seen, radius))
            for radius in RADII_M
        }
        if wrong := sum(
            a != b for here, there in late.values() for a, b in zip(here, there, strict=True)
        ):
            raise ValueError(f"{scene}: {wrong} arrivals differ from the recorded trip")
        away = np.abs(np.array(robot) - [step["robot"]["position"] for step in recorded]).max()
        apart = [np.array(a["people"]) - b["people"] for a, b in zip(frames, seen, strict=True)]
        take_robot_out(simulator)
        goals = [i for i, person in enumerate(people) if person["walks"] in ("own path", "route")]
        others = len(goals) < len(people)
        while len(frames) <= limit:
            if not others and len(frames) % 10 == 0:
                there = arrivals(people, frames, min(RADII_M))
                if all(there[i] is not None for i in goals):
                    break
            simulator.step_once([])
            frames.append(_frame(simulator))
    return _result(
        "replay",
        row,
        planner=planner_of(path),
        recorded_git_hash=row["git_hash"],
        robot_taken_out_at_step=len(recorded) - 1,
        largest_difference=max((float(np.abs(d).max(initial=0.0)) for d in apart), default=0.0),
        largest_robot_difference_m=float(away),
        people=people,
        frames=frames,
    )


def _jobs(
    scene: str, rows: list[tuple[dict[str, Any], Path]], count: Counter[str]
) -> Iterator[tuple[str | None, Callable[[], dict[str, Any]]]]:
    """Yield the run without the robot and one replay for each planner whose robot arrived."""
    planners = [planner_of(path) for _, path in rows]
    if len(set(planners)) != len(planners):
        raise RuntimeError(f"{scene}: a planner has more than one recording of a start")
    count["starts without the robot"] += 1
    yield None, partial(run, rows)
    for row, path in rows:
        if row["termination_reason"] == "success":
            count["replays"] += 1
            yield planner_of(path), partial(replay, row, path)
        else:
            count["trips in which the robot did not arrive"] += 1


def _store(out: Path, log: Path, result: dict[str, Any]) -> None:
    """Write one run and its line."""
    data = gzip.compress(json.dumps(result, separators=(",", ":")).encode(), mtime=0)
    digest = hashlib.sha256(data).hexdigest()
    path = out / "paths" / f"{digest}.json.gz"
    path.write_bytes(data)
    entry = {k: v for k, v in result.items() if k not in ("frames", "people", "columns")}
    entry |= {"path": f"paths/{path.name}", "sha256": digest}
    with log.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(entry) + "\n")


def main(argv: list[str] | None = None) -> int:
    """Run one share of the recorded starts.

    Returns:
        0 when every run of the share is there, 1 when a run was refused.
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
    done = set()
    for line in log.read_text(encoding="utf-8").splitlines() if log.exists() else ():
        entry = json.loads(line)
        if (args.out / entry["path"]).is_file():
            done.add((entry["scenario_id"], entry["seed"], entry.get("planner")))
    count: Counter[str] = Counter()
    refused = []
    for (scene, start), rows in sorted(trips.items())[part::parts]:
        for planner, job in _jobs(scene, rows, count):
            if (scene, start, planner) in done:
                continue
            try:
                result = job()
            except ValueError as error:
                refused.append({"scenario_id": scene, "seed": start, "planner": planner})
                refused[-1]["reason"] = str(error)
                print(f"refused: {planner or 'without robot'}: {error}", file=sys.stderr)
                continue
            _store(args.out, log, result)
    listed = "".join(json.dumps(entry) + "\n" for entry in refused)
    (args.out / f"not_read_{part}_of_{parts}.jsonl").write_text(listed, encoding="utf-8")
    print(f"share {args.share}: {dict(count)}, refused {len(refused)}")
    return int(bool(refused))


if __name__ == "__main__":
    raise SystemExit(main())
