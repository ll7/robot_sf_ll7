"""Scenes, table and part files of the counter-experiments."""

from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import yaml
from shapely.geometry import LineString
from shapely.ops import unary_union

from robot_sf.benchmark.map_runner import map_runner
from robot_sf.benchmark.scenario import counter_scene_cells as cells
from robot_sf.benchmark.scenario import passage_set_cells as passages
from robot_sf.training.scenario_loader import build_robot_config_from_scenario, load_scenarios
from scripts.tools import build_counter_experiment_parts as parts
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


def test_main_set_without_people_changes_nothing_else():
    full, own = "classic_interactions_francis2023_release_v0_2_0.yaml", "counter_main_empty.yaml"
    originals, empty = _scenes(full), _scenes(own)
    assert list(originals) == list(empty) and len(empty) == 57
    for name, scene in empty.items():
        scene = dict(scene)
        assert scene.pop("_diagnostic_remove_pedestrian_actors") is True
        assert scene == originals[name]
        start, original = _start(empty[name], own), _start(originals[name], full)
        assert not start["pedestrians"]
        assert start["robot"] == original["robot"], name
    condition = parts.conditions()["main_no_people"]
    own_campaign, limits = parts.campaign_for("empty", condition)
    with_people = {k: v for k, v in condition.items() if k != "scenario_matrix"}
    campaign, expected = parts.campaign_for("full", with_people)
    assert limits == expected and len(limits) == 57
    changed = {k for k in campaign if campaign[k] != own_campaign.get(k)}
    assert changed <= {"name", "scenario_matrix"}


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
    later = _walk_alone(f"counter_door_{width}_from_opening_later", 175)
    assert later[0] == at_once[0]
    assert at_once[1][0] < at_once[0][0]  # walks in the first step
    assert all(position == later[0] for position in later[:101])  # still there at 10.0 s
    assert later[101][0] < later[0][0]
    # An undisturbed robot is at the entry long before, and the walk is over 17.5 s after the reset.
    assert passages.robot_time(passages.OPENING_X - passages.START_X) < 5.0
    scene = _scenes("counter_doors_people.yaml")[f"counter_door_{width}_from_opening_later"]
    goal = scene["single_pedestrians"][0]["trajectory"][-1]
    assert np.hypot(later[-1][0] - goal[0], later[-1][1] - goal[1]) < 0.5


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
    from shapely.geometry import box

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
    assert trips["main_no_people"] == 17_100
    assert trips["corridor"] + trips["corridor_hold_outside"] == 900
    assert trips["corridor_orca_horizon_1s"] == 180
    three = ("corridor_person_later", "corridor_robot_backs_out", "corridor_person_waits_outside")
    assert [trips[name] for name in three] == [60, 60, 60]
    assert trips["passages_people"] == 6000 and trips["passages_empty_and_probes"] == 4200
    assert trips["doors_people"] + trips["doors_empty"] == 2400
    assert trips["sidewalks_empty"] == 500 and trips["hidden_people"] <= 240
    assert trips["half_step"] == 1600
    planter = {name: n for name, n in trips.items() if name.startswith("repeat_planter_")}
    assert trips["repeat_planter_braking_on"] == trips["repeat_planter_braking_off"] == 29
    assert sum(planter.values()) == 42 + 58
    assert trips["repeat_risk_dwa_brakes"] == trips["repeat_predictive_cem_brakes"] == 2
    assert trips["orca_walking_gap"] == 1710 and trips["orca_walking_gap_events"] == 1140
    assert trips["repeat_orca_walking_gap"] == trips["repeat_orca_walking_gap_events"] == 2
    assert trips["blind_corner_full_view"] == 1800
    assert trips["repeat_blind_corner_full_view"] == 20
    repeats = sum(n for name, n in trips.items() if name.startswith("repeat_"))
    assert repeats == 308 + 100 + 4 + 20 + 4
    assert trips["following_rule"] == 3300
    assert trips["other_computer"] == trips["without_recording"] == trips["computing_time"] == 60
    assert trips["passable_passages"] == 1400
    assert trips["doorway_no_pause"] == 1 and trips["people_neither_rest"] == 5130
    # 6.1: the new route for all ten; the late start for every trip of three planners.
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
    planners = ["prediction_planner", "predictive_cem", "risk_dwa"]
    assert [p["key"] for p in late["planners"]] == planners


def test_doorway_without_the_pause_changes_only_the_pause():
    main, own = (
        "classic_interactions_francis2023_release_v0_2_0.yaml",
        "counter_doorway_no_pause.yaml",
    )
    originals, scenes = _scenes(main), _scenes(own)
    assert list(scenes) == ["classic_doorway_high_scaled_v1__no_pause"]
    for name, scene in scenes.items():
        original = originals[name.removesuffix("__no_pause")]
        paused = [
            p["wait_at"][0]["wait_s"] for p in original["single_pedestrians"] if "wait_at" in p
        ]
        assert paused == [5.0]
        assert not any("wait_at" in person for person in scene["single_pedestrians"])
        walks = [
            {k: v for k, v in person.items() if k != "wait_at"}
            for person in original["single_pedestrians"]
        ]
        assert scene["single_pedestrians"] == walks
        assert _start(scene, own) == _start(original, main)
    limits = [
        parts.campaign_for(n, parts.conditions()[n])[1]
        for n in ("doorway_no_pause", "doorway_route_again")
    ]
    assert set(limits[0].values()) == set(limits[1].values()) == {600}


def _built(folder, *arguments):
    """Planner, scene and starts of every part that the tool writes."""
    assert parts.main(["--round", "t", "--out", str(folder), *arguments]) == 0
    built = set()
    for name in json.loads((folder / "want_rt.json").read_text()):
        part = yaml.safe_load((folder / "cfg" / f"{name}.yaml").read_text())
        starts = yaml.safe_load((folder / "cfg" / f"starts_{name}.yaml").read_text())["starts"]
        (planner,) = part["planners"]
        built |= {(planner["key"], s, n) for s in part["scenario_candidates"] for n in starts}
    return built


def test_starts_come_in_draw_order_from_the_draw_of_the_condition(tmp_path):
    draws = {"old": list(range(530, 500, -1)), "new": list(range(910, 900, -1))}
    files = {name: tmp_path / f"{name}.yaml" for name in draws}
    for name, path in files.items():
        path.write_text(yaml.safe_dump(draws[name]))
    options = ["--starts-file", str(files["old"]), "--new-starts-file", str(files["new"])]

    def starts(name):
        return {n for _, _, n in _built(tmp_path / name, "--only", name, *options)}

    assert starts("people_neither") == {530}
    assert starts("people_neither_rest") == set(range(521, 530))
    assert starts("people_only_brake") == set(range(521, 531))
    assert starts("doors_empty") == set(range(901, 911))
    assert starts("passages_empty_and_probes") == set(range(906, 911))
    assert starts("passable_passages") == set(range(1001, 1201))  # never the draw
    with pytest.raises(ValueError, match="no file with the starts of the draw 'new'"):
        parts.main(
            ["--round", "t", "--out", str(tmp_path / "x"), "--only", "doors_empty", *options[:2]]
        )


def test_the_neither_panel_is_complete_with_its_rest(tmp_path):
    first = _built(tmp_path / "a", "--only", "people_neither")
    rest = _built(tmp_path / "b", "--only", "people_neither_rest")
    both = _built(tmp_path / "c", "--only", "people_only_brake")
    assert len(first) == 570 and len(rest) == 5130 and not first & rest
    assert first | rest == both


def test_later_conditions_are_built_only_by_name(tmp_path):
    later = {n for n, c in parts.conditions().items() if c["use"] == "later"}
    assert later == {"doorway_no_pause", "people_neither_rest"}
    parts.main(["--round", "t", "--out", str(tmp_path), "--starts", "1"])
    names = {n.rsplit("_", 3)[0] for n in json.loads((tmp_path / "want_rt.json").read_text())}
    assert names == {f"rt_{n}" for n in set(parts.conditions()) - later}
    hybrid = "hybrid_rule_v4_fast_progress_static_escape_continuous"
    pause = {(hybrid, "classic_doorway_high_scaled_v1__no_pause", 1001)}
    assert _built(tmp_path / "one", "--only", "doorway_no_pause") == pause
    # A larger number of starts does not reach the rest of the panel.
    assert len(_built(tmp_path / "more", "--only", "people_neither", "--starts", "10")) == 570
    chosen = [
        "--only",
        "corridor",
        "--planners",
        "orca",
        "--scenes",
        "counter_corridor_1p50_line_0p00",
    ]
    assert len(_built(tmp_path / "two", *chosen)) == 30
    with pytest.raises(ValueError, match="does not have"):
        _built(tmp_path / "none", *chosen[:2], "--planners", "nobody")


CORNERS = [f"wave_2_blind_corner_{w}_{h}" for w in ("1p80", "2p50") for h in ("h06", "h10", "h16")]


def test_blind_corners_with_full_view_change_the_view_and_nothing_else():
    table = parts.conditions()
    name = "blind_corner_full_view"
    condition = table[name]
    assert (condition["section"], condition["starts"], condition["use"]) == ("7.5", 30, "study")
    campaign, limits = parts.campaign_for(name, condition)
    events, all_limits = parts.campaign_for(name, {"campaign": "wave_2"})
    assert campaign["scenario_candidates"] == list(limits) == CORNERS
    assert limits == {scene: all_limits[scene] for scene in CORNERS}
    view = campaign["scenario_overrides"]["observation_visibility"]
    assert view.pop("enabled") is False
    assert events["scenario_overrides"]["observation_visibility"].pop("enabled") is True
    assert {**campaign, "scenario_candidates": events["scenario_candidates"]} == events
    # The same switch as the campaign with full view.
    full, _ = parts.campaign_for("full", {"campaign": "perfect_perception"})
    assert full["scenario_overrides"]["observation_visibility"] == {**view, "enabled": False}
    repeat = table[f"repeat_{name}"]
    shared = {"section": "3", "starts": 1, "use": "check", "repeat_of": name}
    assert repeat == {**condition, **shared, "scenarios": [CORNERS[1], CORNERS[4]]}


def test_orca_with_a_gap_to_walkers_changes_its_profile_and_nothing_else():
    """The partners are ORCA's own trips of the reference and of the events, on the same starts."""
    table = parts.conditions()
    profile = "configs/algos/orca_release_v0_2_0_walking_margin_012.yaml"
    for name, partner in (("orca_walking_gap", "main"), ("orca_walking_gap_events", "wave_2")):
        condition = table[name]
        assert (condition["campaign"], condition["starts"]) == (partner, 30)
        assert (condition["planners"], condition["use"]) == ({"orca": profile}, "study")
        campaign, limits = parts.campaign_for(name, condition)
        own, own_limits = parts.campaign_for(name, {"campaign": partner})
        (planner,), (release,) = (
            [entry for entry in c["planners"] if entry["key"] == "orca"] for c in (campaign, own)
        )
        assert planner == {**release, "algo_config": profile}
        same = {"planners": own["planners"], "scenario_candidates": own["scenario_candidates"]}
        assert {**campaign, **same} == own
        # Every reference scene, and every event without its control.
        scenes = [s for s in own_limits if not s.endswith("__control")]
        assert campaign["scenario_candidates"] == list(limits) == scenes
        assert limits == {scene: own_limits[scene] for scene in scenes}
        assert len(scenes) == {"main": 57, "wave_2": 38}[partner]

        repeat = table[f"repeat_{name}"]
        shared = {"section": "3", "starts": 1, "scenes_per_campaign": 2, "use": "check"}
        assert repeat == {**condition, **shared, "repeat_of": name}
        twice = parts.campaign_for(name, repeat)[0]["scenario_candidates"]
        assert len(twice) == 2 and set(twice) < set(scenes)


@pytest.mark.parametrize("name", ["risk_dwa_brakes", "predictive_cem_brakes"])
def test_the_brake_swap_is_repeated_in_the_two_scenes_of_the_campaigns(name):
    table = parts.conditions()
    repeat, first = table[f"repeat_{name}"], table[name]
    shared = {"section": "3", "starts": 1, "scenes_per_campaign": 2, "use": "check"}
    assert repeat == {**first, **shared, "repeat_of": name}
    _, scenes = parts.campaign_for(name, repeat)
    _, others = parts.campaign_for("main", table["repeat_main"])
    assert scenes == others


def test_the_smaller_empty_panel_is_marked_as_a_repeat():
    table = parts.conditions()
    marked = {n: c["repeat_of"] for n, c in table.items() if "repeat_of" in c}
    assert marked.pop("doorway_no_people") == "main_no_people"
    for response in ("on", "off"):
        assert marked.pop(f"repeat_planter_braking_{response}") == f"planter_short_edge_{response}"
    assert all(name == f"repeat_{of}" for name, of in marked.items())
    (small, _), (large, _) = (
        parts.campaign_for(n, table[n]) for n in ("doorway_no_people", "main_no_people")
    )
    scenes = {s.removesuffix("__no_people") for s in small["scenario_candidates"]}
    assert scenes < set(large["scenario_candidates"])
    assert small["planners"] == large["planners"]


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
