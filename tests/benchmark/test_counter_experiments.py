"""Scenes, table and part files of the counter-experiments."""

from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path

import pytest
import yaml
from shapely.geometry import LineString, box
from shapely.ops import unary_union

from robot_sf.benchmark.map_runner import map_runner
from robot_sf.benchmark.scenario import counter_scene_cells as cells
from robot_sf.benchmark.scenario import passage_set_cells as passages
from robot_sf.training.scenario_loader import build_robot_config_from_scenario, load_scenarios
from scripts.tools import build_counter_experiment_parts as parts
from scripts.tools import choose_trips_that_stood as chooser
from scripts.validation import compare_trips

CONFIGS = Path("configs/scenarios")


def _scenes(name):
    return {s["name"]: dict(s) for s in load_scenarios(CONFIGS / name)}


def _map(scene, path):
    config = build_robot_config_from_scenario(scene, scenario_path=(CONFIGS / path).resolve())
    (world,) = config.map_pool.map_defs.values()
    return world


def _start(scene, path, seed=1002):
    """Reset one trip and return its first frame."""
    row = map_runner._run_map_episode(
        scene,
        seed,
        horizon=1,
        dt=0.1,
        record_forces=False,
        snqi_weights=None,
        snqi_baseline=None,
        algo="goal",
        scenario_path=(CONFIGS / path).resolve(),
        record_simulation_step_trace=True,
    )
    return row["algorithm_metadata"]["simulation_step_trace"]["reset"]


def test_files_are_the_generator_output():
    files = cells.render_all()
    assert {p for p in files if p.suffix == ".svg"} == set(cells.MAP_DIR.glob("*.svg"))
    for path, text in files.items():
        assert path.read_text(encoding="utf-8") == text, path.name


@pytest.mark.parametrize("name", cells.DOORWAYS)
def test_doorway_without_people_changes_only_the_people(name):
    main, own = "classic_interactions_francis2023_release_v0_2_0.yaml", "counter_doorways.yaml"
    scenes = _scenes(own)
    original = _scenes(main)[name]
    empty = scenes[f"{name}__no_people"]
    before, after = _map(original, main), _map(empty, own)
    old, new = before.robot_routes[0], after.robot_routes[0]
    assert (new.waypoints, new.spawn_zone, new.goal_zone) == (
        old.waypoints,
        old.spawn_zone,
        old.goal_zone,
    )
    first, second = _start(original, main), _start(empty, own)
    assert first["robot"]["position"] == second["robot"]["position"]
    assert first["pedestrians"] and not second["pedestrians"]


@pytest.mark.parametrize("name", cells.DOORWAYS)
def test_the_opening_used_for_counting_is_the_one_of_the_map(name):
    main = "classic_interactions_francis2023_release_v0_2_0.yaml"
    walls = unary_union(
        [p for o in _map(_scenes(main)[name], main).obstacles for p in o.iter_polygons()]
    )
    opening = box(*cells.DOORWAY_OPENING)
    x0, y0, x1, y1 = cells.DOORWAY_OPENING
    assert opening.intersection(walls).area == pytest.approx(0.0, abs=1e-9)
    # A hair wider touches both wall pieces, a hair deeper leaves them on either side.
    assert box(x0, y0 - 0.001, x1, y0).difference(walls).area == pytest.approx(0.0, abs=1e-9)
    assert box(x0, y1, x1, y1 + 0.001).difference(walls).area == pytest.approx(0.0, abs=1e-9)
    for x in (x0 - 0.001, x1 + 0.001):
        assert not LineString([(x, y0 - 0.5), (x, y1 + 0.5)]).intersects(walls)


def test_empty_sidewalks_are_the_five_layouts():
    full, own = "sidewalk_norm_set_v0_2_0.yaml", "counter_sidewalks_empty.yaml"
    originals, empty = _scenes(full), _scenes(own)
    assert len(originals) == 21 and len(empty) == 5

    def layout(world):
        lines = sorted(str(o.vertices) for o in world.obstacles)
        route = world.robot_routes[0]
        return str((lines, route.waypoints, route.spawn_zone, route.goal_zone))

    covered = [layout(_map(s, own)) for s in empty.values()]
    assert len(set(covered)) == 5
    assert {layout(_map(s, full)) for s in originals.values()} == set(covered)
    for name, scene in empty.items():
        start = _start(scene, own)
        assert not start["pedestrians"]
        original = _start(originals[name.removesuffix("__no_people")], full)
        assert start["robot"]["position"] == original["robot"]["position"]


def test_corridors_and_doors_have_the_named_size():
    rows = [*cells.corridor_scenes(), *cells.door_scenes(), *cells.empty_door_scenes()]
    assert len({scene.name for scene in rows}) == 6 + 20 + 4
    for scene in rows:
        walls = unary_union([_box(b) for b in scene.walls])
        x = (passages.OPENING_X + scene.far_x) / 2
        free = LineString([(x, 1.0), (x, 11.0)]).difference(walls).length
        assert free == pytest.approx(scene.facts["width_m"], abs=1e-6)
        assert scene.far_x - passages.OPENING_X == pytest.approx(scene.facts["depth_m"])
    walkers = {v: w for v, (w, _) in cells._door_walkers().items()}
    assert {w.speed for w in walkers.values()} == {1.3}


#: An undisturbed robot reaches the point 1.5 m before the entry 3.829 s after the start: 1.67 s to
#: speed up to 1.67 m/s at 1 m/s2, then 3.6056 m at that speed.
ROBOT_AT_POINT_S = 3.829


@pytest.mark.parametrize("width", ["1p25", "1p35", "1p45", "1p85"])
@pytest.mark.parametrize(
    ("variant", "axis", "place", "expected"),
    [
        ("crossing", 1, 6.0, ROBOT_AT_POINT_S),
        ("crossing_later", 1, 6.0, ROBOT_AT_POINT_S + 2.0),
        ("toward", 0, 7.5, ROBOT_AT_POINT_S),
    ],
)
def test_person_alone_is_at_the_meeting_point_in_time(width, variant, axis, place, expected):
    walked = _walk_alone(f"counter_door_{width}_{variant}", 70)
    place_at = [position[axis] - place for position in walked]
    after = next(i for i, left in enumerate(place_at) if left <= 0.0)
    share = place_at[after - 1] / (place_at[after - 1] - place_at[after])
    assert (after - 1 + share) * 0.1 == pytest.approx(expected, abs=0.05)


@pytest.mark.parametrize("width", ["1p25", "1p85"])
def test_person_in_the_opening_stands_for_the_whole_wait(width):
    at_once = _walk_alone(f"counter_door_{width}_from_opening", 25)
    later = _walk_alone(f"counter_door_{width}_from_opening_later", 25)
    assert later[0] == at_once[0]
    assert at_once[1][0] < at_once[0][0]  # walks in the first step
    assert all(position == later[0] for position in later[:21])  # still there at 2.0 s
    assert later[21][0] < later[0][0]


def _walk_alone(name, steps):
    """Positions of the person beside a parked robot that nobody minds, from the reset on."""
    path = "counter_doors_people.yaml"
    scene = _scenes(path)[name]
    scene["simulation_config"] = {
        **scene["simulation_config"],
        "prf_config": {"is_active": False},
        "interventions": {"delay_release": {"step": 0, "seconds": 1000.0}},
        "desired_speed_mean": 1.3,
        "desired_speed_std": 0.0,
    }
    row = map_runner._run_map_episode(
        scene,
        1001,
        horizon=steps,
        dt=0.1,
        record_forces=False,
        snqi_weights=None,
        snqi_baseline=None,
        algo="goal",
        scenario_path=(CONFIGS / path).resolve(),
        record_simulation_step_trace=True,
    )
    trace = row["algorithm_metadata"]["simulation_step_trace"]
    frames = [trace["reset"], *trace["steps"]]
    return [f["pedestrians"][0]["position"] for f in frames]


def _box(area):
    x, y, width, height = area
    return box(x, y, x + width, y + height)


def test_every_condition_changes_its_campaign_and_counts_the_planned_trips():
    trips = {}
    for name, condition in parts.conditions().items():
        campaign, limits = parts.campaign_for(name, condition)
        trips[name] = len(limits) * len(campaign["planners"]) * condition["starts"]
        for entry in campaign["planners"]:
            if entry.get("algo_config"):
                assert Path(entry["algo_config"].strip()).is_file()
    assert trips["people_only_brake"] == trips["people_only_step_aside"] == 5700
    assert trips["people_neither"] == 570
    assert trips["corridor"] + trips["corridor_hold_outside"] == 900
    assert trips["corridor_orca_horizon_1s"] == 180
    assert trips["passages_people"] == 6000 and trips["passages_empty_and_probes"] == 4200
    assert trips["doors_people"] + trips["doors_empty"] == 2400
    assert trips["sidewalks_empty"] == 500 and trips["hidden_people"] <= 240
    assert trips["half_step"] == 1600
    assert sum(n for name, n in trips.items() if name.startswith("repeat_")) == 308
    assert trips["following_rule"] == 3300
    assert trips["other_computer"] == trips["without_recording"] == 60
    # 6.1: the new route for all ten; the late start for at most every trip of three planners.
    assert trips["doorway_route_again"] == trips["doorway_no_people"] == 900
    assert trips["doorway_route_again_after_standing"] == 270
    assert not [name for name in trips if "point" in name]


def test_the_new_route_changes_its_setting_and_nothing_else():
    table = parts.conditions()
    names = ("doorway_route_again", "doorway_route_again_after_standing")
    again, late = (parts.campaign_for(name, table[name])[0] for name in names)
    main = yaml.safe_load(Path(parts.CAMPAIGN.format("main")).read_text())
    settings = [c["scenario_overrides"]["simulation_config"] for c in (main, again, late)]
    on = {"robot_route_again_margin_m": 0.35}
    assert settings[1] == {**settings[0], **on}
    assert settings[2] == {**settings[1], "robot_route_again_after_standing": True}
    for campaign in (again, late):
        assert campaign["scenario_matrix"] == main["scenario_matrix"]
        assert campaign["scenario_horizons"] == main["scenario_horizons"]
        assert campaign["backward_driving"] == main["backward_driving"]
        assert campaign["scenario_candidates"] == list(cells.DOORWAYS)
    assert again["planners"] == main["planners"]
    assert [p["key"] for p in late["planners"]] == list(chooser.PLANNERS)


def test_halved_step_doubles_every_time_limit():
    table = parts.conditions()
    _, half = parts.campaign_for("half", table["half_step"])
    _, whole = parts.campaign_for(
        "whole", {k: v for k, v in table["half_step"].items() if k in ("campaign", "scenarios")}
    )
    assert half == {name: 2 * steps for name, steps in whole.items()} and len(half) == 16


def test_parts_cover_each_trip_once(tmp_path):
    chosen = "corridor,corridor_hold_outside,people_neither"
    arguments = ["--round", "t", "--out", str(tmp_path), "--only", chosen, "--hosts", "a,b"]
    assert parts.main([*arguments, "--hours", "0.05"]) == 0
    seen = []
    for name in json.loads((tmp_path / "want_rt.json").read_text()):
        part = yaml.safe_load((tmp_path / "cfg" / f"{name}.yaml").read_text())
        starts = yaml.safe_load((tmp_path / "cfg" / f"starts_{name}.yaml").read_text())["starts"]
        condition = name.rsplit("_", 3)[0]
        (planner,) = part["planners"]
        seen += [
            (condition, planner["key"], s, n) for s in part["scenario_candidates"] for n in starts
        ]
    assert len(seen) == len(set(seen)) == 540 + 360 + 570
    queued = [n for h in "ab" for n in (tmp_path / f"queue_rt_{h}.txt").read_text().split()]
    assert sorted(queued) == sorted(json.loads((tmp_path / "want_rt.json").read_text()))


def _output(folder, *, x=1.0, ending="success", seed=1, steps=3, cut=0, reward=0.5, metric=0.0):
    arm = folder / "goal__differential_drive"
    arm.mkdir(parents=True)
    path = [
        {"robot": {"position": [x, 2.0]}, "events": [], "rl": {"reward": reward}}
        for _ in range(steps + 1 - cut)
    ]
    content = gzip.compress(json.dumps({"steps": path, "git_hash": folder.name}).encode())
    (arm / "p.gz").write_bytes(content)
    entry = {"path": "p.gz", "sha256": hashlib.sha256(content).hexdigest()}
    row = {"scenario_id": "s", "seed": seed, "termination_reason": ending, "steps": steps}
    row |= {"outcome": {}, "metrics": {"m": metric}, "episode_trajectory": entry}
    row |= {"event_ledger": {"software_commit": folder.name}}
    (arm / "episodes.jsonl").write_text(json.dumps(row) + "\n")
    return str(folder)


def _compare(first, second, *options):
    firsts = [first] if isinstance(first, str) else first
    return compare_trips.main(["--first", *firsts, "--second", second, *options])


def test_trip_comparison_finds_each_kind_of_difference(tmp_path, capsys):
    same = _output(tmp_path / "a")
    assert _compare(same, _output(tmp_path / "b")) == 0  # only the commit differs
    moved = _output(tmp_path / "c", x=1.0 + 1e-6)
    assert _compare(same, moved) == 1
    assert "goal, s: step 0, robot.position" in capsys.readouterr().out
    assert _compare(same, moved, "--tolerance", "1e-5") == 0
    assert _compare(same, moved, "--no-paths") == 0
    for name, change in {
        "d": {"ending": "collision"},
        "e": {"seed": 2},
        "f": {"reward": 0.6},
        "g": {"metric": 1.0},
    }.items():
        assert _compare(same, _output(tmp_path / name, **change)) == 1, change


def test_trip_comparison_notices_a_missing_last_frame(tmp_path, capsys):
    same, shorter = _output(tmp_path / "a"), _output(tmp_path / "b", steps=2)
    assert _compare(same, shorter) == _compare(shorter, same) == 1
    assert "step 3, number of recorded steps" in capsys.readouterr().out
    # A path that lacks its last frame, and two that lack the same one.
    cut, twin = _output(tmp_path / "c", cut=1), _output(tmp_path / "d", cut=1)
    for pair in ((same, cut), (cut, same), (cut, twin)):
        with pytest.raises(ValueError, match="incomplete path"):
            _compare(*pair)


def test_trip_comparison_refuses_a_trip_in_two_parts_and_a_damaged_path(tmp_path):
    first, twin = _output(tmp_path / "a"), _output(tmp_path / "b")
    with pytest.raises(ValueError, match="the same trip twice"):
        _compare([first, twin], first)
    assert _compare([first, _output(tmp_path / "c", seed=2)], twin, "--common") == 0
    (tmp_path / "b/goal__differential_drive/p.gz").write_bytes(b"x")
    with pytest.raises(ValueError, match="damaged"):
        _compare(first, twin)


def _again(folder, start, *, margin=0.35, started=0, routes=(), **trip):
    """Write a trip that recorded the new-route rule."""
    out = _output(folder, seed=start, **trip)
    file = folder / "goal__differential_drive/episodes.jsonl"
    row = json.loads(file.read_text())
    row["algorithm_metadata"] = {
        "robot_route_again": {
            "margin_m": margin,
            "after_standing": started != 0,
            "started_step": started,
            "steps_planned": len(routes),
            "routes": [{"step": s, "points": p} for s, p in routes],
        }
    }
    file.write_text(json.dumps(row) + "\n")
    return out


def _move(folder, step):
    """Move the robot in one recorded step of a written trip."""
    arm = folder / "goal__differential_drive"
    recorded = json.loads(gzip.decompress((arm / "p.gz").read_bytes()))
    recorded["steps"][step]["robot"]["position"][0] += 0.5
    content = gzip.compress(json.dumps(recorded).encode())
    (arm / "p.gz").write_bytes(content)
    row = json.loads((arm / "episodes.jsonl").read_text())
    row["episode_trajectory"]["sha256"] = hashlib.sha256(content).hexdigest()
    (arm / "episodes.jsonl").write_text(json.dumps(row) + "\n")


NEW, NONE = (2, [[1.0, 2.0]]), (1, None)


@pytest.mark.parametrize(
    ("moved", "trip", "expected"),
    [
        (3, {"routes": [NEW]}, 0),  # the first step that the new route can change
        (2, {"routes": [NEW]}, 1),  # planned at the end of step 2, so this step is still equal
        (3, {"routes": [NONE, NEW]}, 0),  # no way was found at step 1: nothing changed there
        (3, {"routes": [NONE]}, 1),  # never a new route: equal to the end
        (3, {}, 1),
        (None, {}, 0),
        (3, {"routes": [NEW], "started": 2}, 0),
        (3, {"routes": [NEW], "started": None}, 1),  # the late start never began
        (3, {"routes": [NEW], "started": 3}, 1),  # planned before it began
    ],
)
def test_a_trip_equals_its_reference_until_its_route_changes(tmp_path, moved, trip, expected):
    reference = _output(tmp_path / "a", steps=5)
    changed = _again(tmp_path / "b", 1, steps=5, **trip)
    if moved is not None:
        _move(tmp_path / "b", moved)
    assert _compare(reference, changed, "--until-new-route") == expected


def test_the_check_needs_the_record_of_the_rule_on_the_second_side(tmp_path):
    reference = _output(tmp_path / "a")
    with pytest.raises(ValueError, match="no new-route record"):
        _compare(reference, _output(tmp_path / "b"), "--until-new-route")
    changed = _again(tmp_path / "c", 1)
    with pytest.raises(ValueError, match="reference has a new route"):
        _compare(changed, changed, "--until-new-route")


def _reference(
    folder, *, places=None, person=(30.0, 14.0), ending="max_steps", starts=(1, 2), **more
):
    """Write reference trips of the three planners at the three doors; all end outside."""
    outside = [[23.5, 11.8]] * 60
    for planner in chooser.PLANNERS:
        arm = folder / f"{planner}__differential_drive"
        arm.mkdir(parents=True)
        lines = []
        for scene in cells.DOORWAYS:
            for start in starts:
                path = places or outside
                frames = [
                    {"robot": {"position": p}, "pedestrians": [{"position": list(person)}]}
                    for p in path
                ]
                content = gzip.compress(json.dumps({"steps": frames, "dt": 0.1}).encode())
                name = f"{scene}_{start}.gz"
                (arm / name).write_bytes(content)
                clear = {"robot_radius_m": 0.35, "pedestrian_radius_m": 0.28}
                row = {"scenario_id": scene, "seed": start, "steps": len(frames) - 1}
                row |= {"termination_reason": ending, "algorithm_metadata": {}}
                row |= {"outcome": {"timeout_event": ending == "max_steps"}}
                row |= {"effective_physics": {"clearance_definition": clear}}
                digest = hashlib.sha256(content).hexdigest()
                row |= {"episode_trajectory": {"path": name, "sha256": digest}, **more}
                lines.append(json.dumps(row))
        (arm / "episodes.jsonl").write_text("\n".join(lines) + "\n")
    return folder


def _choose(folder, *options):
    file = folder.parent / f"{folder.name}_trips.yaml"
    chooser.main(["--reference", str(folder), "--out", str(file), "--starts", "2", *options])
    return file


INSIDE, CREEPS = [[22.0, 13.9]] * 60, [[23.5, 11.0 + 0.002 * i] for i in range(60)]


@pytest.mark.parametrize(
    ("trip", "chosen"),
    [
        ({}, True),
        ({"places": INSIDE}, False),
        ({"places": [[23.34, 13.9]] * 60}, False),  # its front is 1 cm inside
        ({"places": [[23.36, 13.9]] * 60}, True),
        ({"places": CREEPS}, False),  # 10 cm in 4.9 s
        ({"places": [[23.5, 11.8]] * 49}, False),
        ({"person": (22.0, 13.9)}, False),
        ({"person": (23.27, 13.9)}, False),
        ({"ending": "success"}, False),
    ],
)
def test_the_chooser_takes_the_trips_that_stand_outside_an_empty_opening(tmp_path, trip, chosen):
    file = _choose(_reference(tmp_path / "ref", **trip))
    content = yaml.safe_load(file.read_text())
    every = {p: {s: [1, 2] for s in cells.DOORWAYS} for p in chooser.PLANNERS}
    assert content["trips"] == (every if chosen else {})
    assert file.stat().st_mode & 0o777 == 0o600


def test_the_chooser_never_prints_a_start_or_a_count(tmp_path, capsys):
    file = _choose(_reference(tmp_path / "ref", starts=(1017, 1023)))
    assert "".join(capsys.readouterr()) == f"wrote {file}\n"


def test_the_chooser_refuses_a_reference_that_is_not_complete_or_not_the_reference(tmp_path):
    with pytest.raises(ValueError, match="starts"):
        _choose(_reference(tmp_path / "short", starts=(1,)))
    uneven = _reference(tmp_path / "uneven", starts=(1, 2))
    file = uneven / f"{chooser.PLANNERS[1]}__differential_drive/episodes.jsonl"
    file.write_text(file.read_text().replace('"seed": 2', '"seed": 3'))
    with pytest.raises(ValueError, match="same starts"):  # as many, but others
        _choose(uneven)
    with pytest.raises(ValueError, match="new route"):
        record = {"algorithm_metadata": {"robot_route_again": {"started_step": 0}}}
        _choose(_reference(tmp_path / "again", **record))
    complete = _reference(tmp_path / "ref")
    _choose(complete)
    with pytest.raises(FileExistsError):
        _choose(complete)


def test_the_late_trips_become_parts_and_only_with_the_chosen_list(tmp_path, capsys):
    trips = {
        "prediction_planner": {cells.DOORWAYS[0]: [1001, 1004], cells.DOORWAYS[2]: [1002]},
        "predictive_cem": {cells.DOORWAYS[1]: [1003]},
    }
    file = tmp_path / "trips.yaml"
    file.write_text(yaml.safe_dump({"rule": chooser.RULE, "trips": trips}))
    late = "doorway_route_again_after_standing"
    arguments = ["--round", "t", "--only", f"{late},doorway_route_again", "--starts", "4"]
    assert parts.main([*arguments, "--out", str(tmp_path / "without")]) == 0
    assert f"{late} left out" in capsys.readouterr().out
    wanted = json.loads((tmp_path / "without/want_rt.json").read_text())
    assert not [name for name in wanted if late in name] and sum(wanted.values()) == 120
    out = tmp_path / "with"
    assert parts.main([*arguments, "--out", str(out), "--trips", str(file)]) == 0
    seen = {}
    for name in json.loads((out / "want_rt.json").read_text()):
        if late in name:
            part = yaml.safe_load((out / "cfg" / f"{name}.yaml").read_text())
            ((planner,), (scene,)) = part["planners"], part["scenario_candidates"]
            starts = yaml.safe_load((out / "cfg" / f"starts_{name}.yaml").read_text())["starts"]
            assert name.rsplit("_", 3)[0] == f"rt_{late}"
            seen.setdefault(planner["key"], {}).setdefault(scene, []).extend(starts)
    assert seen == trips
    file.write_text(yaml.safe_dump({"rule": "chosen_by_hand", "trips": trips}))
    with pytest.raises(ValueError, match="another rule"):
        parts.main([*arguments, "--out", str(tmp_path / "hand"), "--trips", str(file)])
    trips["risk_dwa"] = {cells.DOORWAYS[0]: [1009]}
    file.write_text(yaml.safe_dump({"rule": chooser.RULE, "trips": trips}))
    with pytest.raises(ValueError, match="not among the starts"):
        parts.main([*arguments, "--out", str(tmp_path / "wrong"), "--trips", str(file)])
