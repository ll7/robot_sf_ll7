"""Run people alone, and replay recorded trips until everybody is at their goal.

How much later people reach their goal because of the robot needs two runs of the same start: one
without the robot, and the recorded trip continued after the robot has arrived::

    uv run python -m scripts.tools.drive_people_without_robot --recorded RUN ... --out OUT \\
        --share 0/4 --expected-version COMMIT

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
replay counts only if the robot is where the recording has it in every step and reaches its goal in
the last one and not before, and if every arrival of a person in the recorded part comes out in the
same step, for both radii, and nobody else arrives in it.

*Not read.* A recording is checked before it is used: checksum, number and order of the steps, and
every value that is needed. Scene, start, time limit, time step and ending are taken from the stored
path, and the row has to say the same. A trip that fails any check is listed with its reason, and the
others go on. Rows that cannot be read at all are listed by the first share, with their line.

*Not for the delay.* Somebody who follows, accompanies or waits for the robot has no goal without it
and would walk to its last place. Runs of such scenes carry ``readable_for_delay: false``.

An arrival is the first step within 0.50 m (check: 0.20 m) of the last point of a single person's
path, or the first change of route of a group's member.

OUT holds ``trips_<share>.jsonl`` with one line per run, ``not_read_<share>.jsonl`` with the refused
ones and ``paths/`` with one compressed JSON file per run: people's places and speeds for the reset
and every step, and how often each one was set back to the start of a route. People keep the row they
have in the recorded paths. ``people`` says who walks to a place of their own and who follows a script
that needs the robot. A second start skips runs that are complete, undamaged, and made by this version
from the same recordings. Starts are never printed.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import sys
import zlib
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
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
from robot_sf.training.scenario_loader import check_separate_conditions
from scripts.validation.trip_version import add_expected_version, check_version

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator

SCHEMA = "people-without-robot.v2"
TOLERANCE = 1e-9
#: Distance from the goal at which a single person has arrived, and the stricter check.
RADII_M = (0.50, 0.20)
#: Largest distance between the replayed and the recorded robot, in metres.
ROBOT_TOLERANCE_M = 1e-6
#: People who need the robot to know where to go.
TIED = ("with the robot", "waits for the robot")


@dataclass(frozen=True)
class Recording:
    """What is needed of one recorded trip, checked and taken out of its files."""

    row: dict[str, Any]
    planner: str
    states: list[np.ndarray]
    restarts: list[dict[str, int]]
    commands: list[tuple[float, float]]
    robot: np.ndarray
    limit: int
    arrived: bool
    digest: str


def _check_row(row: dict[str, Any], stored: dict[str, Any]) -> None:
    """Refuse a row that says something else than the header of its stored path."""
    scenario = row["scenario_params"]
    check_separate_conditions(scenario, replay=True)
    for name, said in (
        ("git_hash", [row["git_hash"]]),
        ("scenario_id", [row["scenario_id"]]),
        ("seed", [row["seed"]]),
        ("horizon", [row["horizon"], scenario["run_horizon"]]),
        ("dt", [scenario["run_dt"]]),
        ("termination_reason", [row["termination_reason"]]),
    ):
        if any(value != stored[name] for value in said):
            raise ValueError(f"the row has another {_HEADER_NAMES[name]} than the recording")


_HEADER_NAMES = {
    "git_hash": "simulator version",
    "scenario_id": "scene",
    "seed": "start",
    "horizon": "time limit",
    "dt": "time step",
    "termination_reason": "ending",
}


def read_recording(row: dict[str, Any], path: Path) -> Recording:
    """Read and check one recorded trip.

    Raises:
        ValueError: When the files do not fit each other or a value is missing.
    """
    scene = row["scenario_id"]
    try:
        data = path.read_bytes()
        checksum = hashlib.sha256(data).hexdigest()
        if checksum != row["episode_trajectory"]["sha256"]:
            raise ValueError("the path does not fit its checksum")
        stored = json.loads(gzip.decompress(data))
        steps = stored["steps"]
        _check_row(row, stored)
        if len(steps) != int(row["steps"]) + 1:
            raise ValueError(f"{len(steps) - 1} steps, the row has {row['steps']}")
        if [step["step"] for step in steps] != list(range(len(steps))):
            raise ValueError("steps out of order")
        commands = []
        for step in steps[1:]:
            command = step["controls"]["environment_action"]
            if command["kind"] != "acceleration":
                raise ValueError("commands are no accelerations")
            commands.append((float(command["linear_velocity"]), float(command["angular_velocity"])))
        restarts = [
            {
                p["actor_id"].rsplit("-", 1)[-1]: int(p["route_restarts"])
                for p in step["pedestrians"]
            }
            for step in steps
        ]
        return Recording(
            row=row,
            planner=planner_of(path),
            states=[_recorded_state(step) for step in steps],
            restarts=restarts,
            commands=commands,
            robot=np.array([step["robot"]["position"] for step in steps], dtype=float),
            limit=int(stored["horizon"]),
            arrived=stored["termination_reason"] == "success",
            digest=hashlib.sha256(
                (checksum + json.dumps(row, sort_keys=True)).encode()
            ).hexdigest(),
        )
    except (LookupError, TypeError, OSError, EOFError, zlib.error) as error:
        raise ValueError(f"{scene}: damaged recording: {type(error).__name__} {error}") from error
    except ValueError as error:
        raise ValueError(f"{scene}: damaged recording: {error}") from error


def recorded_trips(
    folders: list[Path],
    *,
    expected_version: str,
) -> tuple[dict[tuple[str, int], list[tuple[dict, Path]]], list[tuple[str, str]]]:
    """Return the rows of every scene and start with their path files.

    Returns:
        The rows, and the planner and the reason for each row that cannot be read.
    """
    trips: dict[tuple[str, int], list[tuple[dict, Path]]] = {}
    damaged = []
    for folder in folders:
        files = sorted(folder.rglob("episodes.jsonl"))
        if not files:
            raise FileNotFoundError(f"no episodes.jsonl in {folder}")
        for file in files:
            for number, line in enumerate(file.read_text(encoding="utf-8").splitlines(), start=1):
                try:
                    row = json.loads(line)
                    path = file.parent / row["episode_trajectory"]["path"]
                    key = str(row["scenario_id"]), int(row["seed"])
                except (LookupError, TypeError, ValueError) as error:
                    reason = f"damaged row {number} of {file}: {type(error).__name__}"
                    damaged.append((file.parent.name.split("__")[0], reason))
                    continue
                check_version(row, expected_version)
                trips.setdefault(key, []).append((row, path))
    return trips, damaged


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
    check_separate_conditions(scenario, replay=True)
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


def _check_speeds(speeds: dict[str, Any], row: dict[str, Any]) -> None:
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
        "readable_for_delay": all(p["walks"] not in TIED for p in values["people"]),
        "git_hash": _git_hash_fallback(),
        "columns": ["x_m", "y_m", "vx_m_s", "vy_m_s"],
        **values,
    }


def run(recordings: list[Recording]) -> tuple[dict[str, Any] | None, dict[str, str]]:
    """Run one start without the robot after checking it against its recordings.

    Returns:
        The run, and for each planner whose recording does not start like it the reason. There is no
        run when that is so for all of them.
    """
    row = recordings[0].row
    scene, start = row["scenario_id"], int(row["seed"])
    limit = recordings[0].limit
    if len({recording.limit for recording in recordings}) > 1:
        reason = f"{scene}: recordings of this start have different time limits"
        return None, {recording.planner: reason for recording in recordings}
    with _world(row) as env:
        simulator = env.simulator
        first = _state(simulator)
        speeds = _speeds(simulator.pysf_sim.peds.speed_model_record)
        simulator.step_once([(0.0, 0.0)])
        second = _state(simulator)
        largest, other = 0.0, {}
        for recording in recordings:
            try:
                _check_speeds(speeds, recording.row)
                for name, here, there in (
                    ("reset", first, recording.states[0]),
                    ("first step", second, recording.states[1]),
                ):
                    largest = max(largest, _difference(name, scene, here, there))
            except ValueError as error:
                other[recording.planner] = str(error)
        same = [r for r in recordings if r.planner not in other]
        if not same:
            return None, other
        env.reset(seed=start)
        simulator = env.simulator
        _difference("second reset", scene, _state(simulator), first)
        people = people_of(simulator)
        take_robot_out(simulator)
        frames = [_frame(simulator)]
        for _ in range(limit):
            simulator.step_once([])
            frames.append(_frame(simulator))
    result = _result(
        "without robot",
        row,
        recorded_git_hashes=sorted({r.row["git_hash"] for r in same}),
        recorded_planners=sorted(r.planner for r in same),
        largest_difference=largest,
        people=people,
        frames=frames,
    )
    return result, other


def replay(recording: Recording) -> dict[str, Any]:
    """Play a recorded trip with its commands, take the robot out and let everybody walk on."""
    row = recording.row
    scene, limit = row["scenario_id"], recording.limit
    with _world(row) as env:
        simulator = env.simulator
        _check_speeds(_speeds(simulator.pysf_sim.peds.speed_model_record), row)
        _difference("reset", scene, _state(simulator), recording.states[0])
        people = people_of(simulator)
        frames, robot, there = [_frame(simulator)], [list(simulator.robots[0].pos)], [False]
        for command in recording.commands:
            simulator.step_once([command])
            frames.append(_frame(simulator))
            robot.append(list(simulator.robots[0].pos))
            there.append(bool(simulator.robot_navs[0].reached_destination))
        away = float(np.abs(np.array(robot) - recording.robot).max())
        if not away <= ROBOT_TOLERANCE_M:
            raise ValueError(f"{scene}: the robot is up to {away:.3g} m from the recorded one")
        if not there[-1] or any(there[:-1]):
            raise ValueError(f"{scene}: the robot does not arrive in the last recorded step")
        seen = [
            {"people": state.tolist(), "restarts": restarts}
            for state, restarts in zip(recording.states, recording.restarts, strict=True)
        ]
        wrong = sum(
            here != recorded
            for radius in RADII_M
            for here, recorded in zip(
                arrivals(people, frames, radius), arrivals(people, seen, radius), strict=True
            )
        )
        if wrong:
            raise ValueError(f"{scene}: {wrong} arrivals differ from the recorded trip")
        apart = [
            np.abs(np.array(frame["people"]).reshape(-1, 4) - state).max(initial=0.0)
            for frame, state in zip(frames, recording.states, strict=True)
        ]
        take_robot_out(simulator)
        goals = [i for i, person in enumerate(people) if person["walks"] in ("own path", "route")]
        others = len(goals) < len(people)
        while len(frames) <= limit:
            if not others and len(frames) % 10 == 0:
                at_goal = arrivals(people, frames, min(RADII_M))
                if all(at_goal[i] is not None for i in goals):
                    break
            simulator.step_once([])
            frames.append(_frame(simulator))
    return _result(
        "replay",
        row,
        planner=recording.planner,
        recorded_git_hash=row["git_hash"],
        robot_taken_out_at_step=len(recording.commands),
        largest_difference=float(max(apart)),
        largest_robot_difference_m=away,
        people=people,
        frames=frames,
    )


def _inputs(recordings: list[Recording]) -> str:
    """Return one checksum of everything a run depends on."""
    parts = [SCHEMA, _git_hash_fallback(), *sorted(f"{r.planner}:{r.digest}" for r in recordings)]
    return hashlib.sha256("|".join(parts).encode()).hexdigest()


class _Share:
    """One share of the starts: what is complete, what was refused, and where it is written."""

    def __init__(self, out: Path, share: str) -> None:
        """Keep the lines of earlier runs whose files are undamaged, also of one that was cut off."""
        self.out, name = out, share.replace("/", "_of_")
        self.log, self.listed = out / f"trips_{name}.jsonl", out / f"not_read_{name}.jsonl"
        (out / "paths").mkdir(parents=True, exist_ok=True)
        self.new = self.log.with_suffix(".new")
        self.earlier: dict[tuple[str, int, str | None, str], dict[str, Any]] = {}
        files = [file for file in (self.log, self.new) if file.exists()]
        for line in [v for f in files for v in f.read_text(encoding="utf-8").splitlines()]:
            try:
                entry = json.loads(line)
            except ValueError:
                continue  # the last line of a run that was cut off
            path = out / entry["path"]
            if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == entry["sha256"]:
                key = entry["scenario_id"], entry["seed"], entry.get("planner"), entry["inputs"]
                self.earlier[key] = entry
        self._put(self.earlier.values())
        self.refused: list[dict[str, Any]] = []
        self.count: Counter[str] = Counter()

    def _put(self, entries: Iterable[dict[str, Any]]) -> None:
        """Replace the lines in one step and begin a new file for this run."""
        kept = self.log.with_suffix(".kept")
        kept.write_text("".join(json.dumps(entry) + "\n" for entry in entries), encoding="utf-8")
        kept.replace(self.log)
        self.new.write_text("", encoding="utf-8")

    def refuse(
        self, scene: str | None, start: int | None, planner: str | None, reason: str
    ) -> None:
        """List a trip that is not read."""
        self.refused.append(
            {"scenario_id": scene, "seed": start, "planner": planner, "reason": reason}
        )
        print(f"refused: {planner or 'without robot'}: {reason}", file=sys.stderr)

    def store(self, result: dict[str, Any], inputs: str) -> None:
        """Write one run and its line."""
        data = gzip.compress(json.dumps(result, separators=(",", ":")).encode(), mtime=0)
        digest = hashlib.sha256(data).hexdigest()
        path = self.out / "paths" / f"{digest}.json.gz"
        path.write_bytes(data)
        entry = {k: v for k, v in result.items() if k not in ("frames", "people", "columns")}
        self.keep(entry | {"inputs": inputs, "path": f"paths/{path.name}", "sha256": digest})

    def keep(self, entry: dict[str, Any]) -> None:
        """Add the line of a complete run."""
        with self.new.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(entry) + "\n")

    def _read(
        self, scene: str, start: int, rows: list[tuple[dict[str, Any], Path]]
    ) -> list[Recording]:
        """Return the intact recordings of a start and list the others."""
        planners = [planner_of(path) for _, path in rows]
        if len(set(planners)) != len(planners):
            raise RuntimeError(f"{scene}: a planner has more than one recording of a start")
        recordings, reason = [], ""
        for row, path in rows:
            try:
                recordings.append(read_recording(row, path))
            except ValueError as error:
                reason = str(error)
                self.refuse(scene, start, planner_of(path), reason)
        if not recordings:
            self.refuse(scene, start, None, f"no recording can be read: {reason}")
        return recordings

    def _without_robot(self, scene: str, start: int, recordings: list[Recording]) -> dict[str, str]:
        """Run the start without the robot; return the recordings that begin otherwise."""
        inputs = _inputs(recordings)
        if entry := self.earlier.get((scene, start, None, inputs)):
            self.keep(entry)
            return entry["other_starts"]
        try:
            result, other = run(recordings)
        except ValueError as error:
            result, other = None, {recording.planner: str(error) for recording in recordings}
        if result is None:
            self.refuse(scene, start, None, next(iter(other.values())))
        else:
            self.store(result | {"other_starts": other}, inputs)
        return other

    def _replay(self, scene: str, start: int, recording: Recording) -> None:
        inputs = _inputs([recording])
        if entry := self.earlier.get((scene, start, recording.planner, inputs)):
            self.keep(entry)
            return
        try:
            self.store(replay(recording), inputs)
        except ValueError as error:
            self.refuse(scene, start, recording.planner, str(error))

    def start(self, scene: str, start: int, rows: list[tuple[dict[str, Any], Path]]) -> None:
        """Run one start without the robot and replay its trips."""
        self.count["starts without the robot"] += 1
        recordings = self._read(scene, start, rows)
        other = self._without_robot(scene, start, recordings) if recordings else {}
        for recording in recordings:
            if recording.planner in other:
                self.refuse(scene, start, recording.planner, other[recording.planner])
            elif recording.arrived:
                self.count["replays"] += 1
                self._replay(scene, start, recording)
            else:
                self.count["trips in which the robot did not arrive"] += 1

    def finish(self) -> None:
        """Put the lines and the list in place."""
        self.new.replace(self.log)
        listed = "".join(json.dumps(entry) + "\n" for entry in self.refused)
        self.listed.write_text(listed, encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    """Run one share of the recorded starts.

    Returns:
        0 when every run of the share is there, 1 when a run was refused.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_expected_version(parser)
    parser.add_argument("--recorded", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--share", default="0/1", help="part i of n, written i/n")
    args = parser.parse_args(argv)
    part, parts = (int(v) for v in args.share.split("/"))
    if not 0 <= part < parts:
        parser.error("--share needs i/n with 0 <= i < n")
    trips, damaged = recorded_trips(args.recorded, expected_version=args.expected_version)
    share = _Share(args.out, args.share)
    for planner, reason in damaged if part == 0 else ():
        share.refuse(None, None, planner, reason)
    for (scene, start), rows in sorted(trips.items())[part::parts]:
        share.start(scene, start, rows)
    share.finish()
    print(f"share {args.share}: {dict(share.count)}, refused {len(share.refused)}")
    return int(bool(share.refused))


if __name__ == "__main__":
    raise SystemExit(main())
