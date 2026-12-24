"""Paired encounter coverage through the 0.2.0 map episode runner."""

from __future__ import annotations

import hashlib
from copy import deepcopy
from dataclasses import replace
from math import hypot
from pathlib import Path

import numpy as np
import pytest
import yaml

from robot_sf.benchmark.camera_ready._config import (
    _load_campaign_scenarios_with_sources,
    load_campaign_config,
)
from robot_sf.benchmark.camera_ready._config_types import SeedPolicy
from robot_sf.benchmark.camera_ready._route_clearance import (
    RouteClearanceError,
    _assert_route_clearance_feasible,
    _build_route_clearance_warnings,
)
from robot_sf.benchmark.camera_ready.episode_inventory import build_inventory
from robot_sf.benchmark.map_runner.map_runner import _run_map_episode, _write_validated
from robot_sf.benchmark.schema_validator import load_schema
from robot_sf.training.scenario_loader import load_scenarios

ROOT = Path(__file__).resolve().parents[2]
CAMPAIGN = ROOT / (
    "configs/benchmarks/paper_experiment_matrix_v2_h600_s30_benchmark_data_v0_2_0_wave_2.yaml"
)
TRIGGER_FAMILIES = (
    "side_entry",
    "blind_corner",
    "lead_stop",
    "delayed_second",
    "turn_back",
)


@pytest.fixture(scope="module")
def scenarios():
    """Load the scenarios with release overrides, before dispatch."""
    assert CAMPAIGN.is_file(), "Wave 2 campaign config is missing"
    campaign = load_campaign_config(CAMPAIGN, repository_root=ROOT)
    dev = replace(campaign, seed_policy=SeedPolicy(mode="fixed-list", seeds=(1001, 1002)))
    loaded, _ = _load_campaign_scenarios_with_sources(dev, repository_root=ROOT)
    return {entry["name"]: entry for entry in loaded}


def test_release_matrix_loads_and_pairs_every_headway(scenarios):
    """The executable inventory contains all three headways at two levels and matched twins."""
    campaign = yaml.safe_load(CAMPAIGN.read_text())
    schedule = ROOT / campaign["scenario_horizons"]
    assert hashlib.sha256(schedule.read_bytes()).hexdigest() == campaign["scenario_horizons_sha256"]
    assert set(scenarios) == yaml.safe_load(schedule.read_text())["scenarios"].keys()
    assert len(campaign["planners"]) == 10
    assert campaign["seed_policy"]["expected_seed_set_size"] == 30
    assert campaign["episode_inventory"]["expected_count"] == len(scenarios) * 10 * 30
    for family in TRIGGER_FAMILIES:
        event_rows = [
            row
            for row in scenarios.values()
            if row["metadata"].get("encounter", {}).get("family") == family
            and row["metadata"]["encounter"]["enabled"]
        ]
        assert sorted(row["metadata"]["encounter"]["headway_s"] for row in event_rows) == [
            0.6,
            0.6,
            1.0,
            1.0,
            1.6,
            1.6,
        ]
        for row in event_rows:
            twin = scenarios[f"{row['name']}__control"]
            expected = deepcopy(row)
            expected["name"] = twin["name"]
            encounter = expected["metadata"]["encounter"]
            encounter["enabled"] = False
            if encounter["action"] == "release":
                actor = next(
                    ped for ped in expected["single_pedestrians"] if ped["id"] == encounter["actor"]
                )
                for field in ("hold_until_robot_within_m", "hold_ref_point", "hold_timeout_s"):
                    del actor[field]
                actor["role"] = "wait"
                # The held actor never walks, so the control has no walk to explain near the goal.
                area = expected["metadata"].get("goal_area", {})
                area.pop(f"end_{actor['id']}", None)
                if not area:
                    expected["metadata"].pop("goal_area", None)
            assert twin == expected


def test_full_wave_2_inventory_uses_all_planners_and_cells(scenarios):
    """Expand the inventory without reading evaluation identities or stepping a planner."""
    cfg = load_campaign_config(CAMPAIGN, repository_root=ROOT)
    register = ROOT / "configs/benchmarks/releases/foundation_register_v0_2_0.yaml"
    inventory_cfg = replace(
        cfg, episode_inventory=replace(cfg.episode_inventory, register_path=register)
    )
    rows = [dict(row, seeds=list(range(4001, 4031))) for row in scenarios.values()]
    keys = build_inventory(inventory_cfg, rows)["episode_keys"]
    assert len(keys) == 20400
    assert {key[2] for key in keys} == set(scenarios)
    assert {key[0] for key in keys} == {planner.key for planner in cfg.planners}
    assert sorted({key[3] for key in keys}) == list(range(4001, 4031))


NON_YIELDING = ("wave_2_non_yielding_1p80", "wave_2_non_yielding_2p50")


def test_every_wave_2_reset_has_the_registered_drive_and_pedestrian_response(scenarios):
    """Each reset matches the register: backward gear by planner, avoidance off only when oncoming."""
    from robot_sf.benchmark.backward_driving import apply_state, state_for
    from robot_sf.benchmark.effective_physics import capture_effective_physics
    from robot_sf.benchmark.identity.foundation_register import compare_episode, load_register
    from robot_sf.benchmark.map_runner.map_runner_env import build_env_config
    from robot_sf.gym_env.environment_factory import make_robot_env

    register = load_register(ROOT / "configs/benchmarks/releases/foundation_register_v0_2_0.yaml")
    entries = [entry for entry in register if entry["id"] in {"F-12", "F-14"}]
    table = load_campaign_config(CAMPAIGN, repository_root=ROOT).backward_driving
    response = {}
    for name, scene in scenarios.items():
        planner = "social_force" if len(response) % 2 else "goal"
        row = apply_state(scene, state_for(table, planner))
        env = make_robot_env(
            config=build_env_config(row, scenario_path=ROOT / "scoped_scenarios.json"),
            seed=1001,
            debug=False,
        )
        try:
            env.reset(seed=1001)
            physics = capture_effective_physics(env)
        finally:
            env.close()
        episode = {"effective_physics": physics, "scenario_id": name, "algo": planner}
        compare_episode(entries, episode)
        design = physics["release_design_parameters"]
        assert design["robot_reverse_speed_cap_m_s"] == (0.5 if table[planner] else 0.0), name
        response[name] = design["pedestrian_robot_force_law"]["enabled"]
    assert sorted(name for name, enabled in response.items() if not enabled) == list(NON_YIELDING)
    assert len(response) == 68


def test_wave_2_passability(scenarios):
    """Feasible cells pass the standard route preflight with the requested footprint."""
    assert {row["robot_config"]["radius"] for row in scenarios.values()} == {0.35}
    feasible = [row for row in scenarios.values() if not row["metadata"].get("infeasible")]
    measured = _build_route_clearance_warnings(feasible, margin_warn_threshold_m=10.0)
    assert {row["scenario"] for row in measured} == set(scenarios)
    _assert_route_clearance_feasible(measured)


def test_declared_closure_refuses_route_preflight():
    """A full-width closure is identified by the real preflight and stays outside the campaign."""
    path = ROOT / "configs/scenarios/footway_wave_2_infeasible_v0_2_0.yaml"
    (closure,) = load_scenarios(path)
    assert closure["metadata"]["infeasible"] == "full-width fixed closure"
    assert closure["robot_config"]["radius"] == 0.35
    resolved = dict(closure, map_file=str((path.parent / closure["map_file"]).resolve()))
    warnings = _build_route_clearance_warnings([resolved])
    assert warnings[0]["min_clearance_margin_m"] == -0.35
    with pytest.raises(RouteClearanceError, match="wave_2_closed_1p80"):
        _assert_route_clearance_feasible(warnings)


def run_episode(row, seed, planner="goal"):
    """Run one development episode with the ordinary map episode runner."""
    assert 1001 <= seed <= 1010
    return _run_map_episode(
        row,
        seed,
        horizon=None,
        dt=None,
        record_forces=False,
        snqi_weights=None,
        snqi_baseline=None,
        algo=planner,
        scenario_path=ROOT / "scoped_scenarios.json",
        record_simulation_step_trace=True,
    )


def test_door_event_and_control_are_written(scenarios, tmp_path):
    """The runner records the actual trigger and keeps paired seed variation identical."""
    name = "wave_2_side_entry_1p80_h10"
    event = run_episode(scenarios[name], 1001)
    control = run_episode(scenarios[f"{name}__control"], 1001)
    first = event["algorithm_metadata"]["encounter"]
    twin = control["algorithm_metadata"]["encounter"]
    assert first["trigger_fired"] is True
    assert 0 < first["trigger_time_s"] < event["steps"] * 0.1
    assert twin["trigger_fired"] is False
    assert twin["trigger_time_s"] is None
    assert first["required_deceleration_m_s2"] > 0.0
    assert twin["required_deceleration_m_s2"] is None
    assert (
        first["impact_speed_m_s"] == event["first_pedestrian_contact"]["robot_speed_at_contact_m_s"]
    )
    assert first["first_visible_time_s"] > first["trigger_time_s"]
    for row, moved in ((event, True), (control, False)):
        trace = row["algorithm_metadata"]["simulation_step_trace"]
        start_y = trace["reset"]["pedestrians"][0]["position"][1]
        end_y = trace["steps"][-1]["pedestrians"][0]["position"][1]
        assert (start_y - end_y > 0.5) == moved
    assert first["variation"] == twin["variation"]
    second_seed = run_episode(scenarios[name], 1002)["algorithm_metadata"]["encounter"]
    assert all(first["variation"][k] != second_seed["variation"][k] for k in first["variation"])
    for row, receipt in ((event, first), (control, twin)):
        assert receipt["minimum_distance_m"] == row["metrics"]["min_distance"]
        assert receipt.keys() >= {"impact_speed_m_s", "required_deceleration_m_s2", "response"}
        assert receipt["response"] in {"brake", "evade", "both", "none"}
    path = tmp_path / "episodes.jsonl"
    schema = load_schema(ROOT / "robot_sf/benchmark/schemas/episode.schema.v1.json")
    for row in (event, control):
        _write_validated(path, schema, row)
    assert '"trigger_fired": true' in path.read_text()
    assert '"trigger_fired": false' in path.read_text()


@pytest.mark.parametrize(
    ("speed", "lateral", "response"),
    [(1.0, 0.0, "none"), (0.5, 0.0, "brake"), (1.0, 0.3, "evade"), (0.5, 0.3, "both")],
)
@pytest.mark.new_feature_no_base(reason="The base has no wave 2 response classifier.")
def test_response_uses_speed_and_lateral_motion(speed, lateral, response):
    """Heading north makes westward motion lateral, independent of speed loss."""
    from robot_sf.benchmark.scenario.footway_encounter import classify_response

    positions = np.array([[3.0, 4.0], [3.0 - lateral, 4.2]])
    assert classify_response(positions, np.array([1.0, speed]), np.pi / 2) == response


@pytest.mark.parametrize(
    ("scenario_name", "final_velocity"),
    [("wave_2_lead_stop_1p80_h16", 0.0), ("wave_2_turn_back_1p80_h16", -0.5)],
)
def test_moving_event_changes_velocity_gradually(scenarios, scenario_name, final_velocity):
    """The stop and reversal change motion over several frames after the event."""
    row = run_episode(scenarios[scenario_name], 1001)
    metadata = row["algorithm_metadata"]
    trigger = metadata["encounter"]["trigger_step"]
    assert trigger is not None
    trace = metadata["simulation_step_trace"]["steps"]
    velocity = [frame["pedestrians"][0]["velocity"][0] for frame in trace]
    assert 0.0 < velocity[trigger] < velocity[trigger - 1]
    assert min(velocity[trigger + 1 :]) <= final_velocity + 1e-8


@pytest.mark.parametrize("width", ["1p80", "2p50"])
def test_long_headway_turn_back_has_forward_motion_before_trigger(scenarios, width):
    """Both turn-back layouts show the actor walking forward before the trigger."""
    name = f"wave_2_turn_back_{width}_h16"
    event = run_episode(scenarios[name], 1001)["algorithm_metadata"]
    trigger = event["encounter"]["trigger_step"]
    assert trigger is not None and trigger > 0
    frames = event["simulation_step_trace"]["steps"]
    assert frames[trigger - 1]["pedestrians"][0]["velocity"][0] > 0.0
    assert min(frame["pedestrians"][0]["velocity"][0] for frame in frames[trigger:]) < 0.0
    control = run_episode(scenarios[f"{name}__control"], 1001)["algorithm_metadata"]
    assert control["encounter"]["trigger_step"] is None
    assert event["simulation_step_trace"]["reset"] == control["simulation_step_trace"]["reset"]


def test_short_headway_leader_stops_by_contact(scenarios):
    """The faster braking still starts with forward motion and reaches rest by contact."""
    row = run_episode(scenarios["wave_2_lead_stop_2p50_h06"], 1009)
    metadata = row["algorithm_metadata"]
    trigger = metadata["encounter"]["trigger_step"]
    frames = metadata["simulation_step_trace"]["steps"]
    contact = next(frame for frame in frames if frame["collision"]["pedestrian"])
    assert trigger is not None and trigger > 0
    assert frames[trigger - 1]["pedestrians"][0]["velocity"][0] > 0.0
    assert hypot(*contact["pedestrians"][0]["velocity"]) <= 0.01


@pytest.mark.parametrize("family", ["queue_release", "clutter"])
@pytest.mark.parametrize("width", ["1p80", "2p50"])
def test_goal_observes_timed_releases(scenarios, family, width):
    """Goal sees each actor leave on schedule and passes the approach without a wall hit."""
    scenario = scenarios[f"wave_2_{family}_{width}"]
    row = run_episode(scenario, 1001 if family == "queue_release" else 1003)
    trace = row["algorithm_metadata"]["simulation_step_trace"]
    frames = trace["steps"]
    assert not any(frame["collision"]["obstacle"] for frame in frames)
    for slot, ped in enumerate(scenario["single_pedestrians"]):
        start = trace["reset"]["pedestrians"][slot]["position"]
        moved = next(
            (f["time_s"] for f in frames if f["pedestrians"][slot]["position"] != start), None
        )
        assert moved == pytest.approx(ped["start_delay_s"], abs=0.1)


@pytest.mark.parametrize(
    ("name", "actor_index", "field", "value", "expected_message"),
    [
        ("wave_2_lead_stop_1p80_h10", 0, "trajectory", [[7.5, 1.9]], "walk in increasing x"),
        ("wave_2_side_entry_1p80_h10", 0, "start", [14.0, 3.9], "hold at reset"),
        (
            "wave_2_side_entry_1p80_h10",
            0,
            "wait_at",
            [{"waypoint_index": 1, "wait_s": 0.0}],
            "follow its trajectory from reset",
        ),
        # The pause after the crossing has one owner. A second timer there would end it early.
        (
            "wave_2_side_entry_1p80_h16",
            0,
            "wait_at",
            [{"waypoint_index": 2, "wait_s": 0.5}],
            "pause after the crossing",
        ),
        (
            "wave_2_delayed_second_1p80_h10",
            0,
            "trajectory",
            [[14.0, 3.8]],
            "first pedestrian must clear toward decreasing y",
        ),
    ],
)
def test_encounter_refuses_unauthored_layout(
    scenarios, name, actor_index, field, value, expected_message
):
    """The runner refuses directions and hold placements that invalidate the trigger clock."""
    row = deepcopy(scenarios[name])
    row["single_pedestrians"][actor_index][field] = value
    with pytest.raises(ValueError, match=expected_message):
        run_episode(row, 1001)


DEVELOPMENT_SEEDS = range(1001, 1011)
RETIMED = (
    "wave_2_queue_release_1p80",
    "wave_2_queue_release_2p50",
    "wave_2_clutter_1p80",
    "wave_2_clutter_2p50",
    "wave_2_turn_back_1p80_h16",
    "wave_2_turn_back_2p50_h16",
    "wave_2_lead_stop_2p50_h06",
)


def _first_motion(frames, slot):
    """Return the first frame index whose pedestrian speed exceeds 0.01 m/s, or None."""
    return next(
        (
            i
            for i, frame in enumerate(frames)
            if hypot(*frame["pedestrians"][slot]["velocity"]) > 0.01
        ),
        None,
    )


@pytest.mark.parametrize("name", RETIMED)
def test_retimed_encounter_happens_with_the_robot_present(scenarios, name):
    """Goal, the earliest possible arrival, still meets each retimed encounter on ten seeds.

    Timed releases start while the robot is behind the front walker. The turning leader walks
    forward before the trigger. The short stop on the wide footway reaches rest before contact.
    """
    scenario = scenarios[name]
    family = scenario["metadata"].get("family") or scenario["metadata"]["encounter"]["family"]
    for seed in DEVELOPMENT_SEEDS:
        metadata = run_episode(scenario, seed)["algorithm_metadata"]
        trace = metadata["simulation_step_trace"]
        frames = trace["steps"]
        if family in {"queue_release", "clutter"}:
            moves = [
                _first_motion(frames, slot) for slot in range(len(trace["reset"]["pedestrians"]))
            ]
            assert None not in moves, (name, seed)
            first = min(moves)
            front_x = max(ped["position"][0] for ped in trace["reset"]["pedestrians"])
            assert frames[first]["robot"]["position"][0] < front_x, (name, seed)
            continue
        trigger = metadata["encounter"]["trigger_step"]
        assert metadata["encounter"]["trigger_fired"] is True, (name, seed)
        assert trigger is not None and trigger > 0, (name, seed)
        velocity = [frame["pedestrians"][0]["velocity"] for frame in frames]
        if family == "turn_back":
            assert max(v[0] for v in velocity[:trigger]) > 0.10, (name, seed)
            assert min(v[0] for v in velocity[trigger:]) < -0.10, (name, seed)
        else:
            contact = next(
                (i for i, frame in enumerate(frames) if frame["collision"]["pedestrian"]),
                len(frames) - 1,
            )
            assert min(hypot(*v) for v in velocity[trigger:contact]) <= 0.01, (name, seed)


@pytest.mark.parametrize("family", TRIGGER_FAMILIES)
def test_twins_share_the_full_reset_state(scenarios, family):
    """The paired analysis compares every step-zero field, speeds included, of both twins."""
    from scripts.validation.check_step_zero_seed_pairing import _snapshot

    class Captured(Exception):
        pass

    states = []

    def capture(env, _observation):
        states.append(_snapshot(env))
        raise Captured

    name = f"wave_2_{family}_2p50_h10"
    for scenario in (scenarios[name], scenarios[f"{name}__control"]):
        with pytest.raises(Captured):
            _run_map_episode(
                scenario,
                1001,
                horizon=None,
                dt=None,
                record_forces=False,
                snqi_weights=None,
                snqi_baseline=None,
                algo="goal",
                scenario_path=ROOT / "scoped_scenarios.json",
                pair_reset_hook=capture,
            )
    walks = [state.pop("walks") for state in states]
    assert states[0] == states[1]
    # What the person will do is the event itself and the only difference between the twins.
    assert walks[0] != walks[1]
