"""People alone: the same start as the recorded trip, and only the robot is gone."""

from __future__ import annotations

import gzip
import json
from typing import TYPE_CHECKING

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


def _record(folder: Path, scene: str = "francis2023_crowd_navigation", **changes) -> Path:
    """Drive the goal baseline for a few steps and store it as a campaign does."""
    scenario = {**inputs._scenario(scene, 1001), **changes, "telemetry": {"analysis_trace": "gzip"}}
    scenario["simulation_config"] = {**scenario["simulation_config"], "max_episode_steps": STEPS}
    row = map_runner._run_map_episode(
        scenario,
        1001,
        horizon=STEPS,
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


def _run(tmp_path, file):
    out = tmp_path / "out"
    code = alone.main(["--recorded", str(file.parent), "--out", str(out)])
    lines = [json.loads(v) for p in out.glob("trips_*") for v in p.read_text().splitlines()]
    return code, out, lines


def test_people_start_as_recorded_and_walk_on_without_the_robot(tmp_path, capsys):
    file = _record(tmp_path)
    code, out, (line,) = _run(tmp_path, file)
    assert code == 0 and line["largest_difference"] <= 1e-9
    assert line["steps"] == STEPS and line["recordings"] == 1
    result = json.loads(gzip.decompress((out / line["path"]).read_bytes()))
    recorded = json.loads(gzip.decompress(_path_of(file).read_bytes()))["steps"]
    here = np.array([frame["people"] for frame in result["frames"]])
    there = np.array([alone._recorded_state(frame) for frame in recorded])
    assert here.shape == (STEPS + 1, len(result["people"]), 4) and here.shape[1] > 0
    np.testing.assert_allclose(here[0], there[0], atol=1e-9)
    shared = min(len(here), len(there))
    assert np.abs(here[:shared] - there[:shared]).max() > 0.01  # the robot changed their walk
    printed = "".join(capsys.readouterr()).splitlines()
    assert [v for v in printed if v.startswith("share")] == ["share 0/1: 1 starts, 0 refused"]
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


@pytest.mark.parametrize(("frame", "name"), [(0, "reset"), (1, "first step")])
@pytest.mark.parametrize("column", ["position", "velocity"])
def test_a_recording_that_starts_differently_is_refused(tmp_path, capsys, frame, name, column):
    file = _record(tmp_path)
    path = _path_of(file)
    changed = json.loads(gzip.decompress(path.read_bytes()))
    changed["steps"][frame]["pedestrians"][0][column][0] += 1e-6
    path.write_bytes(gzip.compress(json.dumps(changed).encode()))
    code, _, lines = _run(tmp_path, file)
    assert code == 1 and not lines
    assert f"{name} differ from the recorded trip" in capsys.readouterr().err


def test_other_walking_speeds_are_refused(tmp_path, capsys):
    file = _record(tmp_path)
    row = json.loads(file.read_text())
    record = row["effective_physics"]["pedestrian_speed_model"]["foundation_speed_record"]
    record["per_agent_desired_speeds_m_s"][0] += 0.01
    file.write_text(json.dumps(row) + "\n")
    code, _, lines = _run(tmp_path, file)
    assert code == 1 and not lines and "walking speeds differ" in capsys.readouterr().err
