"""Independent measurements of the empty passages and their campaign assignments."""

import hashlib
import json
import math
from pathlib import Path

import pytest
import yaml
from shapely import LineString, Point, union_all
from shapely.affinity import scale

from robot_sf.benchmark.backward_driving import apply_state
from robot_sf.benchmark.map_runner import map_runner
from robot_sf.benchmark.scenario import narrow_courses as courses
from robot_sf.training.scenario_loader import build_robot_config_from_scenario, load_scenarios
from scripts.tools import build_counter_experiment_parts as parts
from scripts.validation import narrow_rows


def test_narrow_campaign():
    table = parts.conditions()
    assert "narrow_courses" in table, "missing empty passage campaign"
    condition = table["narrow_courses"]
    campaign, limits = parts.campaign_for("narrow_courses", condition)
    pieces = parts.parts_of("check", campaign, limits, list(range(condition["starts"])), 1.0)
    assert sum(len(part["scenario_candidates"]) * len(pool) for _, _, part, pool in pieces) == 550
    widths = yaml.safe_load(courses.WIDTHS.read_text())["widths_cm"]
    cells = set()
    for _, _, part, panel in pieces:
        (planner,) = part["planners"]
        key = courses.KEYS[planner["key"]]
        for scene in part["scenario_candidates"]:
            assert limits[scene] == 492
            _, kind, cm = scene.split("_")
            cells.add((key, kind, int(cm), panel[0]))
    assert cells == {
        (key, kind, width, i)
        for key, predictions in widths.items()
        for kind, cm in predictions.items()
        for width in (cm, cm - 10)
        if width > 70
        for i in range(10)
    }


def _world(scenario):
    config = build_robot_config_from_scenario(scenario, scenario_path=courses.MATRIX)
    (world,) = config.map_pool.map_defs.values()
    return world


def _walls(world):
    return union_all([p for wall in world.obstacles for p in wall.iter_polygons()])


def test_generated_files():
    files = courses.render_all()
    assert set(courses.MAP_DIR.glob("*.svg")) == {p for p in files if p.suffix == ".svg"}
    for path, content in files.items():
        assert path.read_text() == content


@pytest.mark.parametrize("kind", ["straight", "left", "right"])
def test_openings_and_route(kind):
    cases = [s for s in load_scenarios(courses.MATRIX) if s["narrow_course"] == kind]
    assert cases
    for scene in cases:
        world = _world(scene)
        walls = _walls(world)
        width = scene["metadata"]["passage_set"]["width_cm"] / 100
        x = 6 if kind == "straight" else 4.25
        cuts = [LineString([(x, 0), (x, 12)])]
        if kind != "straight":
            cuts.append(LineString([(0, 6), (14, 6)]))
        for cut in cuts:
            assert cut.difference(walls).length == pytest.approx(width, abs=0.001), "free width"
        route = world._narrow_route
        assert LineString(route).distance(walls) > 0.35, "disc clearance"
        assert Point(route[-1]).distance(walls) >= 0.70
        assert not world.single_pedestrians
        if kind == "straight":
            assert len(route) == 2
        else:
            assert len(route) == 3
            # Independent intersection of the inside faces after widening by half width less 1 cm.
            assert route[1] == pytest.approx((6.24, 4.26 if kind == "left" else 7.74))


def test_reflection_including_unpaired_widths():
    for scene in load_scenarios(courses.MATRIX):
        if scene["narrow_course"] == "straight":
            continue
        a, b = (_world({**scene, "narrow_course": kind}) for kind in ("left", "right"))
        expected = scale(_walls(a), xfact=1, yfact=-1, origin=(0, 6))
        assert expected.symmetric_difference(_walls(b)).area < 1e-10, "mirror walls"
        for first, second in (
            (a._narrow_route, b._narrow_route),
            (a.robot_goal_zones[0], b.robot_goal_zones[0]),
            (a.robot_spawn_zones[0], b.robot_spawn_zones[0]),
        ):
            for (x, y), other in zip(first, second, strict=True):
                assert tuple(other) == pytest.approx((x, 12 - y))


def _drive(scene, matrix, horizon):
    return map_runner._run_map_episode(
        scene,
        1001,
        horizon=horizon,
        dt=0.1,
        record_forces=False,
        snqi_weights=None,
        snqi_baseline=None,
        algo="goal",
        scenario_path=matrix,
        record_simulation_step_trace=True,
    )


@pytest.fixture(scope="module")
def bend():
    cases = load_scenarios(courses.MATRIX)
    scene = max(
        (s for s in cases if s["narrow_course"] == "left"),
        key=lambda s: s["metadata"]["passage_set"]["width_cm"],
    )
    scene = apply_state(dict(scene), False)
    return json.loads(json.dumps(_drive(scene, courses.MATRIX, None), default=float))


def test_live_release(bend):
    meta = bend["algorithm_metadata"]
    assert meta["narrow_course"]["completion"]["proximity_threshold_m"] == 1.35, "release"
    trace = meta["simulation_step_trace"]
    frames = [trace["reset"], *trace["steps"]]
    turn, goal = meta["narrow_course"]["targets"]
    before = [math.dist(f["robot"]["position"], turn) for f in frames[:-1]]
    i = next(i for i, d in enumerate(before) if d <= 1.35)
    assert i > 0
    assert all(f["goal"]["current"] == turn for f in trace["steps"][:i])
    assert all(f["goal"]["current"] == goal for f in trace["steps"][i:])


def test_empty_trip(bend):
    trace = bend["algorithm_metadata"]["simulation_step_trace"]
    assert all(not f["pedestrians"] for f in [trace["reset"], *trace["steps"]]), "people"


def test_private_row(bend):
    data = narrow_rows.trial(bend, "goal", 0, fresh=False)
    assert data["end"] == "arrival"
    assert data["arrival_s"] == data["steps"] / 10 and data["arrived_by_20s"]
    assert len(data["path"]) == len(data["controls"]) + 1 == data["steps"] + 1
    assert data["fresh"] is False
    assert data["people"] == [] and data["map"]["sha256"]
    assert data["path"][0][:2] == data["route"][0]
    assert data["path"][0][2] == 0


def test_existing_door_trace():
    matrix = Path("configs/scenarios/counter_doors_empty.yaml").resolve()
    row = _drive(load_scenarios(matrix)[0], matrix, 3)
    assert "narrow_course" not in row["algorithm_metadata"]
    trace = json.dumps(row["algorithm_metadata"]["simulation_step_trace"], sort_keys=True)
    # Complete reset and three decisions captured on the parent revision.
    assert (
        hashlib.sha256(trace.encode()).hexdigest()
        == "d9692a6d88a323b0564c8072f7dc83b6d08d8b332224666523c62502233e83c0"
    ), "ordinary door changed"


def test_unavailable_metric_is_distinct_from_planner_fallback(bend):
    meta = bend["algorithm_metadata"]
    bad = {**meta, "planner_runtime": {"fallback_triggered": True}}
    with pytest.raises(ValueError, match="Planner fallback"):
        narrow_rows.trial({**bend, "algorithm_metadata": bad}, "goal", 0, fresh=False)


def test_ten_poses_are_new_and_paired():
    campaign, limits = parts.campaign_for("narrow_courses", parts.conditions()["narrow_courses"])

    def displacements(count):
        result = {}
        for _, _, part, panel in parts.parts_of("check", campaign, limits, list(range(count)), 1.0):
            offset = part["scenario_overrides"]["simulation_config"]["narrow_course_offset_m"]
            assert result.setdefault(panel[0], offset) == offset
        return set(result.values())

    pilot, fresh = displacements(3), displacements(10)
    assert len(pilot) == 3 and len(fresh) == 10
    assert pilot.isdisjoint(fresh), "repeated pilot poses"


def test_export_requires_expected_version(bend, tmp_path, monkeypatch):
    data = narrow_rows.trial(bend, "goal", 0, fresh=False)
    monkeypatch.setattr(courses, "cells", lambda: {"goal": [(data["kind"], data["cm"])]})
    panel = list(narrow_rows.DEV_SEEDS[:3])
    folder = tmp_path / "goal"
    folder.mkdir()
    rows = []
    params = bend["scenario_params"]
    for i, seed in enumerate(panel):
        sim = {**params["simulation_config"], "narrow_course_offset_m": courses.displacement(i, 3)}
        rows.append({**bend, "seed": seed, "scenario_params": {**params, "simulation_config": sim}})
    source = folder / "episodes.jsonl"
    source.write_text("\n".join(map(json.dumps, rows)))
    out = tmp_path / "trips.jsonl"
    with pytest.raises(ValueError, match="simulator version"):
        narrow_rows.export([folder], panel, out, fresh=False, expected_version="b" * 40)
    assert not out.exists()
    narrow_rows.export([folder], panel, out, fresh=False, expected_version=bend["git_hash"])
    assert [json.loads(line)["version"] for line in out.read_text().splitlines()] == [
        bend["git_hash"]
    ] * 3
    original = out.read_bytes()
    rows[-1]["git_hash"] = "b" * 40
    source.write_text("\n".join(map(json.dumps, rows)))
    with pytest.raises(ValueError, match="simulator version"):
        narrow_rows.export([folder], panel, out, fresh=False, expected_version=bend["git_hash"])
    assert out.read_bytes() == original
