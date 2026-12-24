"""Private queue rehearsal with synthetic records only."""

import gzip
import hashlib
import json
from pathlib import Path

import pytest
import yaml

from scripts.tools import select_late_turns as turns


def _trip(scene, number, *, outside):
    settings = {"robot_route_again_margin_m": 0.35, "robot_route_again_after_standing": True}
    point = [23.7, 13.61]
    rule = {
        "after_standing": True,
        "margin_m": 0.35,
        "started_step": 50,
        "routes": [{"step": 50, "points": [point]}],
        "targets": [{"step": 50, "point": point}],
    }
    cfg = yaml.safe_load(Path("configs/algos/predictive_cem_release_v0_2_0_h20.yaml").read_text())
    cfg["max_linear_speed"] = 1.67
    common = {
        "seed": number,
        "scenario_id": scene,
        "episode_id": str(number) + scene,
        "git_hash": "a" * 40,
        "horizon": 600,
        "termination_reason": "max_steps",
    }
    frame = {
        "robot": {"position": [24, 12] if outside else [22, 14]},
        "pedestrians": [],
        "goal": {"current": point},
    }
    svg = Path("maps/successor_svg_maps") / f"{scene}.svg"
    trace = {
        **common,
        "planner": turns.CEM,
        "dt": 0.1,
        "actor_geometry": {"robot_radius_m": 0.35, "pedestrian_radius_m": 0.28},
        "map_digest": hashlib.sha256(svg.read_bytes()).hexdigest(),
        "steps": [{**frame, "step": i} for i in range(601)],
    }
    meta = {
        "config": cfg,
        "status": "ok",
        "robot_route_again": rule,
        "planner_runtime": {"foresight_prediction": {"load_status": "loaded"}},
    }
    row = {
        **common,
        "algo": turns.CEM,
        "algorithm_metadata": meta,
        "steps": 600,
        "scenario_params": {"simulation_config": settings},
        "status": "failure",
        "spawn_validity": {"invalid_run": False},
        "integrity": {"contradictions": []},
        "provenance": {"git_hash": common["git_hash"]},
        "outcome": {"timeout_event": True},
    }
    return row, trace


def _inputs(root, count):
    directory = root / "in" / "predictive_cem__drive"
    directory.mkdir(parents=True)
    pool = list(range(30, 0, -1))
    (root / "draw.yaml").write_text(yaml.safe_dump(pool))
    lines = []
    for scene in turns.DOORWAYS:
        for index, number in enumerate(pool):
            row, trace = _trip(
                scene,
                number,
                outside=(scene == turns.DOORWAYS[1] and index < count)
                or (scene == turns.DOORWAYS[0] and index < 2),
            )
            if scene == turns.DOORWAYS[0] and index < 4:
                status, reason = [
                    ("collision", "collision"),
                    ("success", "success"),
                    ("failure", "terminated"),
                    ("failure", "truncated"),
                ][index]
                row["status"] = status
                row["termination_reason"] = trace["termination_reason"] = reason
                row["outcome"]["timeout_event"] = reason == "truncated"
                if status in ("collision", "success"):
                    row["steps"] = 100
                    trace["steps"] = trace["steps"][:101]
            data = gzip.compress(json.dumps(trace).encode(), compresslevel=1)
            file = directory / f"{len(lines)}.gz"
            file.write_bytes(data)
            row["episode_trajectory"] = {
                "path": file.name,
                "sha256": hashlib.sha256(data).hexdigest(),
            }
            lines.append(json.dumps(row))
    (directory / "episodes.jsonl").write_text("\n".join(reversed(lines)))
    return pool


def _run(root, version="a" * 40):
    return turns.main(
        [
            "--expected-version",
            version,
            "--trips",
            str(root / "in"),
            "--starts-file",
            str(root / "draw.yaml"),
            "--out",
            str(root / "out"),
        ]
    )


@pytest.mark.parametrize("count", [1, 2, 0], ids=["single", "tie", "none"])
def test_silent_queue(tmp_path, capsys, count):
    pool = _inputs(tmp_path, count)
    assert _run(tmp_path) == 0
    captured = capsys.readouterr()
    assert not captured.out and not captured.err
    out = tmp_path / "out"
    assert out.stat().st_mode & 0o077 == 0
    inventory = json.loads((out / "want_rturn.json").read_text())
    queue = (out / "queue_rturn_here.txt").read_text().splitlines()
    assert sorted(queue) == sorted(inventory)
    assert sum(inventory.values()) == 4 * count
    seen = set()
    for part in queue:
        cfg = yaml.safe_load((out / "cfg" / f"{part}.yaml").read_text())
        assert cfg["scenario_candidates"] == [turns.DOORWAYS[1]]
        assert cfg["scenario_overrides"]["simulation_config"]["robot_route_again_after_standing"]
        seeds = yaml.safe_load(Path(cfg["seed_policy"]["seed_sets_path"]).read_text())
        assert seeds["starts"] == pool[:count]
        (planner,) = cfg["planners"]
        assert planner["key"] == turns.CEM
        profile = yaml.safe_load(
            (Path("configs/algos") / Path(planner["algo_config"]).name).read_text()
        )
        assert profile["base_config_path"].endswith("predictive_cem_release_v0_2_0_h20.yaml")
        seen.add(profile["params"]["late_route_turn"])
    assert seen == ({"offer", "no_penalty", "both", "priority"} if count else set())


@pytest.mark.parametrize("change", ["no_route", "last_step", "moving", "person", "arrived", "edge"])
def test_exclusions(change):
    row, t = _trip(turns.DOORWAYS[0], 1, outside=True)
    rule = row["algorithm_metadata"]["robot_route_again"]
    if change == "no_route":
        rule.update(started_step=None, routes=[{"step": 50, "points": None}], targets=[])
    if change == "last_step":
        rule.update(started_step=600, routes=[{"step": 600, "points": [[24, 12]]}])
    if change == "moving":
        t["steps"][-50]["robot"] = {"position": [24.06, 12]}
    if change == "person":
        t["steps"][-1]["pedestrians"] = [{"position": [20.8, 14]}]
    if change == "arrived":
        row["outcome"]["timeout_event"] = False
    if change == "edge":
        t["steps"][-1]["robot"] = {"position": [23.34, 14]}
        for f in t["steps"][-50:]:
            f["robot"] = t["steps"][-1]["robot"]
    assert not turns.eligible(row, t)


@pytest.mark.parametrize(
    ("robot", "person", "taken"),
    [
        ([23.35, 14], None, False),  # the robot's edge just touches the opening
        ([23.351, 14], None, True),
        ([24, 12], [20.72, 14], False),  # so does the person's
        ([24, 12], [20.719, 14], True),
    ],
)
def test_a_body_that_just_touches_the_opening_is_not_outside(robot, person, taken):
    row, trace = _trip(turns.DOORWAYS[0], 1, outside=True)
    for frame in trace["steps"][-60:]:
        frame["robot"] = {"position": robot}
    trace["steps"][-1]["pedestrians"] = [{"position": person}] if person else []
    assert turns.eligible(row, trace) is taken


def test_refuse_old_queue_inputs(tmp_path, capsys):
    _inputs(tmp_path, 1)
    assert _run(tmp_path, "b" * 40) == 1
    assert not (tmp_path / "out").exists()
    assert capsys.readouterr() == ("", "Unexpected simulator version\n")


def test_refuse_damaged_or_incomplete_inventory(tmp_path, capsys):
    _inputs(tmp_path, 1)
    path = next((tmp_path / "in").rglob("episodes.jsonl"))
    lines = path.read_text().splitlines()
    row = json.loads(lines[0])
    for reason, incorrect in (
        ("Incomplete or unexpected CEM inventory", lines[1:]),
        ("Duplicate or empty trip inventory", [*lines, lines[0]]),
        (
            "Invalid trip status or ending",
            [json.dumps({**row, "status": "private-result"}), *lines[1:]],
        ),
        (
            "Invalid trip status or ending",
            [json.dumps({**row, "termination_reason": "error"}), *lines[1:]],
        ),
        ("Incomplete or unexpected CEM inventory", [json.dumps({**row, "seed": 78}), *lines[1:]]),
    ):
        path.write_text("\n".join(incorrect))
        assert _run(tmp_path) == 1
        assert not (tmp_path / "out").exists()
        assert capsys.readouterr() == ("", reason + "\n")
    path.write_text("\n".join(lines))
    (path.parent / row["episode_trajectory"]["path"]).write_bytes(b"damaged")
    assert _run(tmp_path) == 1
    assert not (tmp_path / "out").exists()
    assert capsys.readouterr() == ("", "Missing or damaged trip recording\n")


def test_idle_host_keeps_the_ordinary_queue_format(tmp_path):
    turns.parts.write_parts([], out=tmp_path, at=".", label="empty", hosts="here")
    assert (tmp_path / "queue_rempty_here.txt").read_bytes() == b"\n"
