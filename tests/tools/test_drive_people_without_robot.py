"""People alone: the same start as the recorded trip, and only the robot is gone."""

from __future__ import annotations

import gzip
import hashlib
import json
import math
from typing import TYPE_CHECKING
from unittest.mock import patch

import numpy as np
import pytest

from robot_sf.benchmark.episode_trajectory import write_episode_trajectory
from robot_sf.benchmark.map_runner import map_runner
from scripts.tools import drive_people_without_robot as alone
from tests.planner import test_release_planner_inputs as inputs

if TYPE_CHECKING:
    from pathlib import Path

#: The goal baseline changes somebody's walk in this scene from step 31 on.
STEPS = 60


def _record(
    folder: Path, scene: str = "francis2023_crowd_navigation", steps: int = STEPS, **changes
) -> Path:
    """Drive the goal baseline and store the trip as a campaign does."""
    scenario = {**inputs._scenario(scene, 1001), **changes, "telemetry": {"analysis_trace": "gzip"}}
    scenario["simulation_config"] = {**scenario["simulation_config"], "max_episode_steps": steps}
    row = map_runner._run_map_episode(
        scenario,
        1001,
        horizon=steps,
        dt=0.1,
        record_forces=True,
        snqi_weights=None,
        snqi_baseline=None,
        algo="goal",
        algo_config_path=None,
        scenario_path=inputs.MATRIX.resolve(),
        record_simulation_step_trace=True,
    )
    # A campaign names the map from the repository's root.
    place = (inputs.MATRIX.parent / row["scenario_params"]["map_file"]).resolve()
    row["scenario_params"]["map_file"] = str(place.relative_to(alone.get_repository_root()))
    file = folder / "goal" / "episodes.jsonl"
    file.parent.mkdir(parents=True)
    write_episode_trajectory(row, file)
    file.write_text(json.dumps(row) + "\n", encoding="utf-8")
    return file


def _path_of(file: Path) -> Path:
    row = json.loads(file.read_text())
    return file.parent / row["episode_trajectory"]["path"]


def _drive(out, *folders):
    return alone.main(
        [
            "--expected-version",
            alone._git_hash_fallback(),
            "--recorded",
            *map(str, folders),
            "--out",
            str(out),
        ]
    )


def _run(tmp_path, file):
    out = tmp_path / "out"
    code = _drive(out, file.parent)
    lines = [json.loads(v) for p in out.glob("trips_*.jsonl") for v in p.read_text().splitlines()]
    return code, out, lines


def test_people_start_as_recorded_and_walk_on_without_the_robot(tmp_path, capsys):
    file = _record(tmp_path)
    code, out, (line,) = _run(tmp_path, file)
    assert code == 0 and line["largest_difference"] <= 1e-9
    assert line["steps"] == STEPS and line["recorded_planners"] == ["goal"]
    result = json.loads(gzip.decompress((out / line["path"]).read_bytes()))
    recorded = json.loads(gzip.decompress(_path_of(file).read_bytes()))["steps"]
    here = np.array([frame["people"] for frame in result["frames"]])
    there = np.array([alone._recorded_state(frame) for frame in recorded])
    assert here.shape == (STEPS + 1, len(result["people"]), 4) and here.shape[1] > 0
    np.testing.assert_allclose(here[0], there[0], atol=1e-9)
    shared = min(len(here), len(there))
    assert np.abs(here[:shared] - there[:shared]).max() > 0.01  # the robot changed their walk
    printed = "".join(capsys.readouterr()).splitlines()
    (summary,) = [v for v in printed if v.startswith("share")]
    assert "'starts without the robot': 1" in summary and "refused 0" in summary
    assert "replays" not in summary and "'trips in which the robot did not arrive': 1" in summary
    # A second start has nothing to do.
    before = (out / line["path"]).stat().st_mtime_ns
    _, _, again = _run(tmp_path, file)
    assert again == [line] and (out / line["path"]).stat().st_mtime_ns == before


def test_scene_that_switches_the_robots_force_off(tmp_path):
    """People who ignore the robot have no such force; the run must work and lose nothing else."""
    file = _record(tmp_path, peds_have_robot_repulsion=False)
    row = json.loads(file.read_text())
    assert row["scenario_params"]["peds_have_robot_repulsion"] is False
    code, _, (line,) = _run(tmp_path, file)
    assert code == 0 and line["steps"] == STEPS


@pytest.mark.parametrize("column", ["position", "velocity"])
def test_a_recording_of_another_start_is_refused(tmp_path, capsys, column):
    file = _record(tmp_path)

    def shift(steps):
        steps[0]["pedestrians"][0][column][0] += 1.1e-5

    _change(file, shift)
    code, _, lines = _run(tmp_path, file)
    assert code == 1 and not lines
    assert "reset differ from the recorded trip" in capsys.readouterr().err


def test_rounding_at_the_reset_and_another_first_step_are_written_down(tmp_path):
    file = _record(tmp_path)

    def shift(steps):
        steps[0]["pedestrians"][0]["position"][0] += 0.9e-5
        steps[1]["pedestrians"][0]["position"][0] += 0.02

    _change(file, shift)
    code, _, (line,) = _run(tmp_path, file)
    assert code == 0 and line["kind"] == "without robot"
    assert line["largest_difference"] == pytest.approx(0.9e-5, rel=1e-3)
    assert line["largest_difference_after_one_step"] == pytest.approx(0.02, abs=1e-6)


@pytest.mark.parametrize(("change", "same"), [("one bit", True), (2e-9, False)])
def test_walking_speeds_are_compared_within_1e_9(change, same):
    """Another type of computer may round the last binary digit of a speed differently."""
    here = {"model": "m", "per_agent_desired_speeds_m_s": [1.3, 1.2]}
    speed = math.nextafter(1.3, 2.0) if change == "one bit" else 1.3 + change
    there = {**here, "per_agent_desired_speeds_m_s": [speed, 1.2]}
    physics = {"pedestrian_speed_model": {"foundation_speed_record": there}}
    row = {"scenario_id": "s", "effective_physics": physics}
    if same:
        alone._check_speeds(here, row)
    else:
        with pytest.raises(ValueError, match="walking speeds differ"):
            alone._check_speeds(here, row)


def test_other_walking_speeds_are_refused(tmp_path, capsys):
    file = _record(tmp_path)
    row = json.loads(file.read_text())
    record = row["effective_physics"]["pedestrian_speed_model"]["foundation_speed_record"]
    record["per_agent_desired_speeds_m_s"][0] += 0.01
    file.write_text(json.dumps(row) + "\n")
    code, _, lines = _run(tmp_path, file)
    assert code == 1 and not lines and "walking speeds differ" in capsys.readouterr().err


#: People on routes in groups, and one person on a path of their own. The robot arrives in both.
ARRIVES = {"classic_head_on_corridor_low": "route", "francis2023_intersection_wait": "own path"}


def _change(file: Path, change, *, sealed: bool = True) -> None:
    """Change the stored path of the recording; ``sealed`` makes the row's checksum fit."""
    path, row = _path_of(file), json.loads(file.read_text())
    recorded = json.loads(gzip.decompress(path.read_bytes()))
    change(recorded["steps"])
    data = gzip.compress(json.dumps(recorded).encode())
    path.write_bytes(data)
    if sealed:
        row["episode_trajectory"] |= {
            "sha256": hashlib.sha256(data).hexdigest(),
            "bytes": len(data),
        }
        file.write_text(json.dumps(row) + "\n")


def _copy(file: Path, folder: Path) -> Path:
    """Copy a recording, so that a test may damage it."""
    copied = folder / "goal" / "episodes.jsonl"
    _path = copied.parent / _path_of(file).relative_to(file.parent)
    _path.parent.mkdir(parents=True)
    copied.write_text(file.read_text())
    _path.write_bytes(_path_of(file).read_bytes())
    return copied


def _not_read(out: Path) -> list[dict]:
    text = (out / "not_read_0_of_1.jsonl").read_text()
    return [json.loads(line) for line in text.splitlines()]


@pytest.fixture(scope="module", params=ARRIVES)
def arrived(request, tmp_path_factory):
    file = _record(tmp_path_factory.mktemp("arrived"), request.param, steps=600)
    assert json.loads(file.read_text())["termination_reason"] == "success"
    return file, ARRIVES[request.param]


def test_replay_repeats_the_trip_and_walks_on_without_the_robot(arrived, tmp_path):
    file, walks = arrived
    code, out, lines = _run(tmp_path, file)
    assert code == 0 and (out / "not_read_0_of_1.jsonl").read_text() == ""
    (line,) = [v for v in lines if v["kind"] == "replay"]
    assert line["planner"] == "goal" and line["largest_difference"] <= 1e-9
    assert line["largest_robot_difference_m"] <= 1e-9
    result = json.loads(gzip.decompress((out / line["path"]).read_bytes()))
    recorded = json.loads(gzip.decompress(_path_of(file).read_bytes()))["steps"]
    assert line["robot_taken_out_at_step"] == len(recorded) - 1 < line["steps"]
    assert line["steps"] == 600  # to the time limit, as without the robot
    for frame, there in zip(result["frames"], recorded, strict=False):
        np.testing.assert_allclose(frame["people"], alone._recorded_state(there), atol=1e-9)
    people = result["people"]
    own = [i for i, p in enumerate(people) if p["walks"] in ("own path", "route")]
    assert walks in {people[i]["walks"] for i in own}
    there = alone.arrivals(people, result["frames"], 0.50)
    assert all(there[i] is not None for i in own)
    for i in own:
        if people[i]["walks"] == "own path":
            places = np.array([f["people"][i][:2] for f in result["frames"]])
            gap = np.linalg.norm(places - people[i]["path"][-1], axis=1)
            assert gap[there[i]] <= 0.50 and (gap[: there[i]] > 0.50).all()


def test_replay_with_another_arrival_is_not_read_but_listed(arrived, tmp_path):
    """Somebody whom the recording has at their goal earlier than the replay."""
    file, walks = arrived
    copied = _copy(file, tmp_path)
    row, path = json.loads(copied.read_text()), _path_of(copied)
    people = alone.replay(alone.read_recording(row, path))["people"]
    who = next(i for i, p in enumerate(people) if p["walks"] == walks)

    def arrive(steps):
        if walks == "route":
            steps[5]["pedestrians"][who]["route_restarts"] = 1
        else:
            steps[5]["pedestrians"][who]["position"] = people[who]["path"][-1]

    _change(copied, arrive)
    code, out, lines = _run(tmp_path, copied)
    assert code == 1 and [v["kind"] for v in lines] == ["without robot"]
    (entry,) = [json.loads(v) for v in (out / "not_read_0_of_1.jsonl").read_text().splitlines()]
    assert entry["planner"] == "goal" and "arrivals differ" in entry["reason"]


@pytest.mark.parametrize(("drift", "reported"), [(0.9e-5, False), (1.1e-5, True), (0.01, True)])
@pytest.mark.parametrize("who", ["robot", "people"])
def test_drift_is_written_down_and_the_replay_still_read(arrived, tmp_path, who, drift, reported):
    file, _ = arrived
    copied = _copy(file, tmp_path)

    def move(steps):
        body = steps[20]["robot"] if who == "robot" else steps[20]["pedestrians"][0]
        body["position"][1] += drift

    _change(copied, move)
    code, _, lines = _run(tmp_path, copied)
    assert code == 0 and [v["kind"] for v in lines] == ["without robot", "replay"]
    other = {"robot": "people", "people": "robot"}[who]
    assert lines[1][f"{who}_drift_m"] == pytest.approx(drift, abs=1e-8)
    assert lines[1][f"{other}_drift_m"] <= 1e-8
    assert lines[1]["drift_to_report"] is reported


def _cut(steps):
    del steps[2:]


def _stand(steps):
    for step in steps[1:]:
        step["controls"]["environment_action"] |= {"linear_velocity": 0.0, "angular_velocity": 0.0}


def _one_more(steps):
    steps.append(steps[-1])


def _swap(steps):
    steps[7], steps[8] = steps[8], steps[7]


def _no_restarts(steps):
    del steps[3]["pedestrians"][0]["route_restarts"]


def _no_command(steps):
    steps[4]["controls"]["environment_action"] = None


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        (_cut, "steps"),
        (_one_more, "steps"),
        (_swap, "order"),
        (_stand, "robot"),
        (_no_restarts, "route_restarts"),
        (_no_command, "damaged"),
    ],
)
def test_damaged_recording_is_listed_and_the_others_go_on(arrived, tmp_path, change, reason):
    """The damaged trip stands first; the intact one after it is still read."""
    file, _ = arrived
    bad = _copy(file, tmp_path / "a")
    _change(bad, change)
    good = _copy(file, tmp_path / "b")
    good.parent.rename(tmp_path / "b" / "other")
    out = tmp_path / "out"
    code = _drive(out, tmp_path / "a", tmp_path / "b")
    lines = [json.loads(v) for v in (out / "trips_0_of_1.jsonl").read_text().splitlines()]
    assert code == 1
    assert [(v["kind"], v.get("planner")) for v in lines] == [
        ("without robot", None),
        ("replay", "other"),
    ]
    refused = {v["planner"]: v["reason"] for v in _not_read(out)}
    assert list(refused) == ["goal"] and reason in refused["goal"]


def test_right_steps_but_no_arrival_is_not_read(arrived, tmp_path):
    """Row, checksum and robot fit, but the robot is not at its goal when the recording ends."""
    file, _ = arrived
    copied = _copy(file, tmp_path)

    def cut(steps):
        del steps[-3:]

    _change(copied, cut)
    row = json.loads(copied.read_text())
    copied.write_text(json.dumps({**row, "steps": row["steps"] - 3}) + "\n")
    code, out, _ = _run(tmp_path, copied)
    (entry,) = _not_read(out)
    assert code == 1 and "does not arrive" in entry["reason"]


def test_path_that_does_not_fit_its_checksum_is_not_read(arrived, tmp_path):
    copied = _copy(arrived[0], tmp_path)
    _change(copied, lambda steps: None, sealed=False)
    path = _path_of(copied)
    path.write_bytes(path.read_bytes() + b"x")
    code, out, lines = _run(tmp_path, copied)
    assert code == 1 and not lines
    assert all("checksum" in v["reason"] for v in _not_read(out))


def test_resuming_reads_changed_recordings_again(arrived, tmp_path):
    copied = _copy(arrived[0], tmp_path)
    code, out, lines = _run(tmp_path, copied)
    assert code == 0 and len(lines) == 2
    _change(copied, _stand)
    code, out, lines = _run(tmp_path, copied)
    assert code == 1 and [v["kind"] for v in lines] == ["without robot"]
    assert [v["planner"] for v in _not_read(out)] == ["goal"]
    # A result that was damaged after it was written is driven anew as well.
    (out / lines[0]["path"]).write_bytes(b"x")
    _, out, (line,) = _run(tmp_path, copied)
    data = (out / line["path"]).read_bytes()
    assert hashlib.sha256(data).hexdigest() == line["sha256"]


def _two(arrived, tmp_path, change) -> tuple[int, Path, list[dict]]:
    """Read a trip whose row was changed, and after it an intact one of another planner."""
    file, _ = arrived
    bad = _copy(file, tmp_path / "a")
    bad.write_text(change(bad.read_text()))
    _copy(file, tmp_path / "b").parent.rename(tmp_path / "b" / "other")
    out = tmp_path / "out"
    code = _drive(out, tmp_path / "a", tmp_path / "b")
    return code, out, [json.loads(v) for v in (out / "trips_0_of_1.jsonl").read_text().splitlines()]


def _with(**changes):
    def change(text):
        row = json.loads(text)
        for key, value in changes.items():
            section, _, name = key.rpartition("__")
            (row[section] if section else row)[name] = value
        return json.dumps(row) + "\n"

    return change


@pytest.mark.parametrize(
    ("changes", "name"),
    [
        ({"scenario_params__run_horizon": 60}, "time limit"),
        ({"horizon": 60}, "time limit"),
        ({"scenario_params__run_dt": 0.2}, "time step"),
        ({"termination_reason": "succesS"}, "ending"),
        ({"termination_reason": "collision"}, "ending"),
    ],
)
def test_row_that_contradicts_its_recording_is_not_read(arrived, tmp_path, changes, name):
    """One wrong character in the row, with an intact path and checksum."""
    code, out, lines = _two(arrived, tmp_path, _with(**changes))
    assert code == 1
    assert [(v["kind"], v.get("planner")) for v in lines] == [
        ("without robot", None),
        ("replay", "other"),
    ]
    assert lines[0]["steps"] == 600  # the limit of the intact recording
    (entry,) = _not_read(out)
    assert entry["planner"] == "goal" and name in entry["reason"]


@pytest.mark.parametrize(
    "change",
    [
        lambda text: text[:-30],
        lambda text: text.replace('"path":', '"paht":'),
        lambda text: text.replace('"seed": 1001', '"seed": "x"'),
    ],
)
def test_damaged_row_is_listed_and_the_others_go_on(arrived, tmp_path, change):
    code, out, lines = _two(arrived, tmp_path, change)
    assert code == 1 and [v["kind"] for v in lines] == ["without robot", "replay"]
    (entry,) = _not_read(out)
    assert entry["planner"] == "goal" and "damaged row 1" in entry["reason"]


def test_every_recording_is_listed_when_none_starts_like_the_run(arrived, tmp_path):
    def shift(steps):
        steps[0]["pedestrians"][0]["position"][0] += 1e-3

    for name in ("a", "b"):
        _change(_copy(arrived[0], tmp_path / name), shift)
    (tmp_path / "b" / "goal").rename(tmp_path / "b" / "other")
    out = tmp_path / "out"
    code = _drive(out, tmp_path / "a", tmp_path / "b")
    assert code == 1 and (out / "trips_0_of_1.jsonl").read_text() == ""
    entries = _not_read(out)
    assert {v["planner"] for v in entries} == {"goal", "other", None}
    assert all("reset differ" in v["reason"] for v in entries)


def test_run_that_was_cut_off_goes_on_where_it_stopped(arrived, tmp_path):
    copied = _copy(arrived[0], tmp_path)
    with (
        patch.object(alone, "replay", side_effect=KeyboardInterrupt),
        pytest.raises(KeyboardInterrupt),
    ):
        _run(tmp_path, copied)
    with next((tmp_path / "out").glob("*.new")).open("a") as stream:
        stream.write('{"scenario_id": "x", "inner": {}')  # the last line is incomplete
    with patch.object(alone, "run", side_effect=AssertionError("done before the stop")):
        code, _, lines = _run(tmp_path, copied)
    assert code == 0 and [v["kind"] for v in lines] == ["without robot", "replay"]
    assert _run(tmp_path, copied)[2] == lines


@pytest.mark.parametrize(
    ("scene", "readable"),
    [("francis2023_accompanying_peer", False), ("francis2023_intersection_wait", True)],
)
def test_scenes_with_somebody_tied_to_the_robot_are_marked(tmp_path, scene, readable):
    """Without the robot they would walk on to its last place; that is no delay."""
    _, out, lines = _run(tmp_path, _record(tmp_path, scene, steps=5))
    assert [v["readable_for_delay"] for v in lines] == [readable]
    result = json.loads(gzip.decompress((out / lines[0]["path"]).read_bytes()))
    tied = any(p["walks"] == "with the robot" for p in result["people"])
    assert tied is not readable and result["readable_for_delay"] is readable


def test_replay_refuses_old_recordings(tmp_path):
    file = _record(tmp_path, steps=2)
    out = tmp_path / "out"
    with pytest.raises(ValueError, match="simulator version"):
        alone.main(
            ["--expected-version", "b" * 40, "--recorded", str(file.parent), "--out", str(out)]
        )
    assert not out.exists()
