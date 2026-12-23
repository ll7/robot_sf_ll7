"""Standing rules for scripted people in every 0.2.0 scenario.

1. Nobody ends in the robot's way unless the scene says why.
2. Nobody changes speed faster than the walking model can.
3. Without its event, a control lets a robot arrive that ignores people.
4. No script leads a person into a wall. The scenes that still do are listed by name.
"""

from __future__ import annotations

import json
from copy import deepcopy
from dataclasses import replace
from functools import cache
from itertools import combinations
from math import dist
from pathlib import Path

import numpy as np
import pytest
import yaml
from shapely.geometry import Point

from robot_sf.benchmark import spawn_preflight as preflight
from robot_sf.benchmark.camera_ready._config import (
    _load_campaign_scenarios_with_sources,
    load_campaign_config,
)
from robot_sf.benchmark.camera_ready._config_types import SeedPolicy
from robot_sf.benchmark.map_runner.map_runner import (
    _run_map_episode,
    _validate_behavior_sanity,
)
from robot_sf.benchmark.scenario.scripted_people import (
    FREE_GAP_M,
    resting_places,
    robot_way,
    robot_way_findings,
    walk_script,
    wall_impacts,
)
from robot_sf.ped_npc.ped_robot_force import STOPPED_ROBOT_MAX_DECELERATION_M_S2
from robot_sf.sim.simulator import init_simulators
from robot_sf.training.scenario_loader import build_robot_config_from_scenario, load_scenarios

ROOT = Path(__file__).resolve().parents[2]
STEM = "configs/benchmarks/paper_experiment_matrix_v2_h600_s30_benchmark_data_v0_2_0"
SCOPED = ROOT / "scoped_scenarios.json"
SUITES = ("_main", "_norm_set", "_wave_2")
#: The frozen comparator keeps the poses it was published with.
MATRICES = sorted(
    {
        yaml.safe_load(path.read_text())["scenario_matrix"]
        for path in ROOT.glob(f"{STEM}*.yaml")
        if "legacy_plant" not in path.name
    }
)
RELAXATION_S = 0.5
#: Scripts that lead a person into a wall on purpose or through other people, with the reason. An
#: entry that is no longer needed fails.
KNOWN_WALL_IMPACTS = {
    ("francis2023_entering_elevator", "h1"): "walks to the back wall of the elevator",
    ("classic_doorway_high_scaled_v1", "h3"): "pushed aside by two people who wait in the doorway",
}


@cache
def _campaign_rows(suite: str) -> dict[str, dict]:
    """Return the scenarios of one suite with its campaign settings."""
    campaign = load_campaign_config(ROOT / f"{STEM}{suite}.yaml", repository_root=ROOT)
    dev = replace(campaign, seed_policy=SeedPolicy(mode="fixed-list", seeds=(1001,)))
    loaded, _ = _load_campaign_scenarios_with_sources(dev, repository_root=ROOT)
    return {row["name"]: row for row in loaded}


@pytest.mark.parametrize("matrix", MATRICES)
def test_the_campaign_runner_accepts_every_scenario(matrix):
    """A behavior named in the metadata needs the matching role or wait of its people."""
    contradictions = {
        row["name"]: errors
        for row in load_scenarios(ROOT / matrix)
        if (errors := _validate_behavior_sanity(row))
    }
    assert not contradictions


def _people_whose_target_turns(row: dict, scenario_path: Path) -> set[str]:
    """Ask the simulator itself: turn the robot on the spot and see whose target moves."""
    row = {**row, "simulation_config": {**(row.get("simulation_config") or {}), "ped_density": 0.0}}
    config = build_robot_config_from_scenario(row, scenario_path=scenario_path)
    (world,) = config.map_pool.map_defs.values()
    targets = []
    for heading in (0.0, np.pi / 2, np.pi):
        simulator = init_simulators(config, world, random_start_pos=False)[0]
        simulator.robots[0].state.pose = (world.robot_routes[0].waypoints[0], heading)
        for behavior in simulator.peds_behaviors:
            behavior.step()
        people = [person.id for person in world.single_pedestrians]
        targets.append(np.array(simulator.pysf_sim.peds.goal()[-len(people) :]))
    moved = np.max([np.abs(other - targets[0]).max(axis=1) for other in targets[1:]], axis=0)
    return {name for name, shift in zip(people, moved, strict=True) if shift > 1e-9}


@pytest.mark.parametrize("matrix", MATRICES)
def test_only_named_people_aim_at_a_point_that_turns_with_the_robot(matrix):
    """Such a target jumps to the other side when the robot turns. Two scenes are about it."""
    tied = {
        (row["name"], person)
        for row in preflight._load_matrix(ROOT / matrix)
        if row.get("single_pedestrians")
        for person in _people_whose_target_turns(row, ROOT / matrix)
    }
    assert tied <= {("francis2023_leading_human", "h1"), ("francis2023_accompanying_peer", "h1")}


@pytest.mark.parametrize(
    ("change", "tied"),
    [({}, set()), ({"role": "follow"}, {"h1"}), ({"role": "lead"}, set())],
)
def test_a_role_beside_a_walk_of_its_own_is_noticed(change, tied):
    """Only a leader with a walk of its own keeps to it. A follower turns with the robot anyway."""
    row = deepcopy(_campaign_rows("_wave_2")["wave_2_approach_1p80"])
    row["single_pedestrians"][0].update(change, start_delay_s=0.0)
    assert _people_whose_target_turns(row, SCOPED) == tied


@pytest.mark.parametrize("family", ["side_entry", "delayed_second"])
@pytest.mark.parametrize("width", ["1p80", "2p50"])
def test_the_pause_after_the_crossing_keeps_its_length(family, width):
    """The crossing person stands for the authored time and only then walks on."""
    row = _campaign_rows("_wave_2")[f"wave_2_{family}_{width}_h16"]
    encounter = row["metadata"]["encounter"]
    walk = walk_script(row, scenario_path=SCOPED)
    person = walk.names.index("event")
    crossed = int(np.argmax(walk.positions[:, person, 1] < encounter["route_y"]))
    # Slower than one braking step of 0.25 m/s, then on along the footway.
    slow = np.linalg.norm(walk.velocities[crossed:, person], axis=1) <= 0.26
    rest = crossed + int(np.argmax(slow))
    onward = rest + int(np.argmax(walk.velocities[rest:, person, 0] > 0.05))
    assert (onward - rest) * walk.dt == pytest.approx(encounter["linger"]["seconds"], abs=0.3)


@pytest.mark.parametrize("name", ["wave_2_approach_1p80", "wave_2_approach_2p50"])
def test_the_approaching_person_meets_the_robot_and_walks_on(name):
    """The scene is an oncoming approach and a pass on a fixed path, not a pursuit."""
    walk = walk_script(_campaign_rows("_wave_2")[name], scenario_path=SCOPED)
    person, robot = walk.positions[:, 0], walk.robot
    gap = np.linalg.norm(person - robot, axis=1)
    assert person[0, 0] - robot[0, 0] == pytest.approx(5.0)
    # Straight walk of 5.0 m at 1.3 and up to 1.67 m/s, bodies of 0.35 m and 0.28 m.
    assert gap.min() < 0.63 and gap.argmin() * walk.dt == pytest.approx(2.4, abs=0.2)
    # The person never turns round and comes to rest at the end of the footway.
    assert np.diff(person[:, 0]).max() < 0.02
    assert person[-1, 0] < 2.0 and np.linalg.norm(walk.velocities[-1]) < 0.02


@pytest.mark.parametrize("matrix", MATRICES)
def test_nobody_ends_in_the_robots_way_without_a_stated_reason(matrix):
    """Static rule over every live matrix, including the arms outside the release campaigns."""
    for row in preflight._load_matrix(ROOT / matrix):
        config = build_robot_config_from_scenario(row, scenario_path=ROOT / matrix)
        (world,) = config.map_pool.map_defs.values()
        metadata = row.get("metadata") or {}
        found = robot_way_findings(
            world,
            robot_radius=config.robot_config.radius,
            ped_radius=config.sim_config.ped_radius,
            metadata=metadata,
        )
        reasons = metadata.get("robot_way") or {}
        assert {hit["subject"] for hit in found} == set(reasons), (row["name"], found)
        assert all(str(reason).strip() for reason in reasons.values()), row["name"]
        ends = [p for key, p in resting_places(world, metadata).items() if key.startswith("end_")]
        for a, b in combinations(ends, 2):
            assert dist(a, b) >= 2 * config.sim_config.ped_radius, (row["name"], a, b)


@pytest.mark.parametrize("suite", SUITES)
def test_scripts_play_without_jumps_and_leave_the_way_free(suite):
    """Play every script: ordinary speed changes, and the way is free when it is over."""
    for name, row in _campaign_rows(suite).items():
        if not row.get("single_pedestrians"):
            continue
        walk = walk_script(row, scenario_path=SCOPED)
        speeds = np.linalg.norm(walk.velocities, axis=-1)
        drops = (speeds[:-1] - speeds[1:]) / walk.dt
        drops[walk.touching[1:] | walk.touching[:-1]] = 0.0
        # The goal force changes a velocity by at most twice the walking speed per relaxation
        # time. A script that writes a speed goes beyond that.
        limit = 1.02 * 2 * np.maximum(speeds.max(axis=0), 0.5) / RELAXATION_S
        config = build_robot_config_from_scenario(row, scenario_path=SCOPED)
        (world,) = config.map_pool.map_defs.values()
        way, metadata = robot_way(world), row.get("metadata") or {}
        body = config.robot_config.radius + config.sim_config.ped_radius
        for index, person in enumerate(world.single_pedestrians):
            if person.role in {"follow", "accompany", "lead"} and not person.trajectory:
                continue  # The place depends on a robot that this play removes from the map.
            assert drops[:, index].max() <= limit[index], (name, person.id)
            if any(key.endswith(f"_{person.id}") for key in metadata.get("robot_way") or {}):
                continue
            gap = way.distance(Point(walk.positions[-1, index])) - body
            assert gap >= FREE_GAP_M, (name, person.id, walk.positions[-1, index])


@pytest.mark.parametrize("suite", SUITES)
def test_no_script_leads_a_person_into_a_wall(suite):
    """A wall may be touched. It must not take more speed than a person can brake in that step.

    Nobody reacts to the robot here, so an impact belongs to the script or to the other people.
    """
    found = {}
    for name, row in _campaign_rows(suite).items():
        if not row.get("single_pedestrians"):
            continue
        config = build_robot_config_from_scenario(row, scenario_path=SCOPED)
        (world,) = config.map_pool.map_defs.values()
        # The place of these people depends on a robot that this play removes from the map.
        led = {
            person.id
            for person in world.single_pedestrians
            if person.role in {"follow", "accompany", "lead"} and not person.trajectory
        }
        for seed in (1001, 1002):
            for hit in wall_impacts(
                walk_script(row, scenario_path=SCOPED, seed=seed),
                world,
                ped_radius=config.sim_config.ped_radius,
                braking_m_s2=STOPPED_ROBOT_MAX_DECELERATION_M_S2,
            ):
                if hit["person"] not in led:
                    found[name, hit["person"]] = hit
    known = {key for key in KNOWN_WALL_IMPACTS if key[0] in _campaign_rows(suite)}
    assert set(found) - known == set(), {key: found[key] for key in set(found) - known}
    assert known - set(found) == set(), "no longer needed"


def _old_script(row: dict, old_end: dict[str, tuple]) -> dict:
    """Return the scene with scripts that stop at the old ends."""
    cut = deepcopy(row)
    for person in cut["single_pedestrians"]:
        if person["id"] in old_end:
            path = [tuple(map(float, point)) for point in person["trajectory"]]
            last = path.index(old_end[person["id"]])
            person["trajectory"] = person["trajectory"][: last + 1]
            waits = [r for r in person.get("wait_at") or [] if r["waypoint_index"] <= last]
            person["wait_at"] = waits or None
    encounter = cut["metadata"].get("encounter")
    if encounter:
        encounter.pop("linger", None)
        encounter.pop("exit", None)
    return cut


@pytest.mark.parametrize(
    ("suite", "name", "person", "old_end", "pause_s"),
    [
        ("_main", "francis2023_blind_corner", "h1", (27.0, 26.0), 0.0),
        ("_main", "classic_doorway_low_scaled_v1", "h1", (30.0, 14.43), 0.0),
        ("_norm_set", "norm_footway_1p80m__oncoming_1", "h1", (7.5, 1.38), 0.0),
        ("_norm_set", "norm_building_door_0p90m__oncoming_1", "h1", (7.5, 1.38), 0.0),
        ("_wave_2", "wave_2_side_entry_1p80_h16", "event", (14.0, 1.48), 2.0),
        ("_wave_2", "wave_2_side_entry_2p50_h06", "event", (14.0, 1.83), 2.0),
        ("_wave_2", "wave_2_blind_corner_2p50_h10", "event", (7.0, 1.4), 0.0),
        ("_wave_2", "wave_2_turn_back_1p80_h10", "h1", (8.5, 1.56), 0.0),
    ],
)
def test_the_way_out_leaves_the_encounter_untouched(suite, name, person, old_end, pause_s):
    """The walk is the same to the last bit until the person leaves the old end of the script."""
    row = _campaign_rows(suite)[name]
    turn_back = "turn_back" in name
    now = walk_script(row, scenario_path=SCOPED)
    cut = _old_script(row, {} if turn_back else {person: old_end})
    before = walk_script(cut, scenario_path=SCOPED)
    index = now.names.index(person)
    # The seeded start offset shifts the place a turning walker returns to by up to 0.06 m.
    home = now.positions[0, index] if turn_back else np.array(old_end)
    distance = np.linalg.norm(before.positions[:, index] - home, axis=1)
    first = 10 if turn_back else 0
    there = distance <= 0.2
    script = next(p for p in row["single_pedestrians"] if p["id"] == person)
    stops = {rule["waypoint_index"] for rule in script.get("wait_at") or []}
    if any(tuple(map(float, script["trajectory"][i])) == old_end for i in stops):
        # The person brakes to this point, and the pause starts at rest.
        there &= np.linalg.norm(before.velocities[:, index], axis=1) < 1e-9
    arrived = first + int(np.argmax(there[first:]))
    leaves = arrived + round(pause_s / now.dt)
    assert arrived > 10
    assert np.array_equal(now.positions[: leaves + 1], before.positions[: leaves + 1])
    assert not np.array_equal(now.positions[: leaves + 5], before.positions[: leaves + 5])
    # The person and the passing robot are closest before that.
    gap = np.linalg.norm(now.positions[:, index] - now.robot, axis=1)
    assert int(gap.argmin()) <= leaves


def _controls() -> dict[str, dict]:
    """Return one control per distinct scene. Headways that change nothing are left out."""
    distinct: dict[str, dict] = {}
    for name, row in _campaign_rows("_wave_2").items():
        encounter = row["metadata"].get("encounter")
        if encounter and not encounter["enabled"]:
            key = json.dumps([row["map_file"], row["single_pedestrians"]], sort_keys=True)
            distinct.setdefault(key, {name: row})
    return {name: row for entry in distinct.values() for name, row in entry.items()}


def test_every_control_lets_a_robot_arrive_that_ignores_people():
    """The goal baseline drives through each control.

    In two families the robot closes on a slower walker ahead, with or without the event. A robot
    that ignores people must run into that walker from behind, so it drives below 1 m/s there.
    """
    controls = _controls()
    families = [row["metadata"]["encounter"]["family"] for row in controls.values()]
    assert set(families) == {
        "side_entry",
        "blind_corner",
        "lead_stop",
        "delayed_second",
        "turn_back",
    }
    for (name, row), family in zip(controls.items(), families, strict=True):
        scene = deepcopy(row)
        if family in {"lead_stop", "turn_back"}:
            scene["robot_config"]["max_linear_speed"] = 0.9
        record = _run_map_episode(
            scene,
            1001,
            horizon=None,
            dt=None,
            record_forces=False,
            snqi_weights=None,
            snqi_baseline=None,
            algo="goal",
            scenario_path=SCOPED,
        )
        assert record["outcome"]["route_complete"], (name, record["termination_reason"])
