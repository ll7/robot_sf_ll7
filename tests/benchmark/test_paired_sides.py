"""Checks on the paired side table and a contact within a turning step."""

from __future__ import annotations

import json
from copy import deepcopy
from types import SimpleNamespace

import pytest

from robot_sf.benchmark.mirrored_side import MIRROR, side_row
from scripts.validation import paired_sides


def test_recount_records_both_partners_in_time_order():
    wall = SimpleNamespace(obstacles_pysf=[(-3, 3, 1, 1)])
    events = [
        {"collision_partner_type": partner, "collision_partner_id": "0", "collision_time": 0.1}
        for partner in ("static_geometry", "pedestrian")
    ]
    row = {
        "scenario_params": {"side_test": MIRROR},
        "event_ledger": {"collision_events": events},
        "scenario_id": "turn",
        "algo": "orca",
        "seed": 1,
    }
    frames = [
        {
            "robot": {"position": [0, y], "heading": 0, "radius_m": 0.5},
            "pedestrians": [{"position": [0, y + d], "radius_m": 0.25, "id": "simulator-slot-0"}],
        }
        for y, d in ((0, -1), (1, 0))
    ]
    result = side_row(row, {"steps": frames, "dt": 0.1}, wall)
    assert result["first_contact_side"] == "right"
    assert paired_sides._label(result) == "pedestrian right + static_geometry left"
    assert [c["step_fraction"] for c in result["contacts"]] == pytest.approx([0.25, 0.5])


def test_pair_refuses_changed_draw_and_drive():
    a = {
        "algo": "orca",
        "scenario_params": {"metadata": {"encounter": {}}, "backward_driving": True},
        "algorithm_metadata": {"encounter": {"variation": {"trigger_jitter_s": 0.01}}},
    }
    b = deepcopy(a)
    b["scenario_params"]["side_test"] = MIRROR
    b["algorithm_metadata"]["encounter"]["variation"]["trigger_jitter_s"] = -0.01
    with pytest.raises(ValueError, match="draws"):
        paired_sides._pair((a, None), (b, None))
    b["scenario_params"]["backward_driving"] = False
    with pytest.raises(ValueError, match="settings"):
        paired_sides._pair((a, None), (b, None))


def test_missing_or_duplicate_original_fails(tmp_path):
    wanted = {("orca", "turn", 1)}
    folder = tmp_path / "orca__differential_drive"
    folder.mkdir()
    with pytest.raises(ValueError, match="Missing"):
        paired_sides._originals([tmp_path], wanted)
    row = json.dumps({"scenario_id": "turn", "seed": 1}) + "\n"
    (folder / "episodes.jsonl").write_text(row * 2)
    with pytest.raises(ValueError, match="Duplicate"):
        paired_sides._originals([tmp_path], wanted)


@pytest.fixture
def trips(monkeypatch):
    """Two clean trips with in-memory recordings on a real map."""
    params = {
        "metadata": {},
        "backward_driving": False,
        "map_file": "maps/successor_svg_maps/classic_doorway_high_scaled_v1.svg",
    }
    config = paired_sides.build_env_config(
        params, scenario_path=paired_sides.REPO / "scoped_scenarios.json"
    )
    (world,) = config.map_pool.map_defs.values()
    monkeypatch.setattr(paired_sides, "recording", lambda row, trace: trace)
    pair = []
    for mirrored in (False, True):
        identity = {
            "scenario_id": "doorway",
            "seed": 1,
            "episode_id": str(mirrored),
            "git_hash": "a" * 40,
        }
        row = {
            **identity,
            "algo": "sacadrl",
            "status": "failure",
            "termination_reason": "max_steps",
            "scenario_params": {**params, "side_test": MIRROR} if mirrored else params,
            "algorithm_metadata": {},
            "provenance": {"git_hash": identity["git_hash"]},
            "event_ledger": {"collision_events": []},
        }
        robot = {
            "position": [1, world.height / 2],
            "velocity": [0, 0],
            "radius_m": 0.3,
            "heading": 0,
        }
        ped = {**robot, "id": "p", "position": [2, world.height - 1 if mirrored else 1]}
        frame = {"robot": robot, "pedestrians": [ped]}
        trace = {**identity, "map_digest": paired_sides.map_digest(params), "steps": [frame]}
        if mirrored:
            row["side_test"] = side_row(row, trace, world)
        pair.append((row, trace))
    return pair


@pytest.mark.parametrize(
    "runtime",
    [
        {"checkpoint_provenance": {"fallback_triggered": True}},
        {"foresight_prediction": {"fallback_used": True}},
        {"fallback_count": 1},
        {"fallback_triggered": True},
        {"proxemic_costmap": {"fallback_or_degraded": True}},
    ],
)
def test_pair_refuses_planner_fallback(trips, runtime):
    trips[1][0]["algorithm_metadata"]["planner_runtime"] = runtime
    with pytest.raises(ValueError, match="fallback"):
        paired_sides._pair(*trips)


@pytest.mark.parametrize("source", ["pair", "provenance", "recording", "unknown"])
def test_pair_refuses_unverified_simulator_version(trips, source):
    row, trace = trips[0]
    if source == "pair":
        row["git_hash"] = row["provenance"]["git_hash"] = trace["git_hash"] = "b" * 40
    elif source == "unknown":
        for row, trace in trips:
            row["git_hash"] = row["provenance"]["git_hash"] = trace["git_hash"] = "unknown"
    elif source == "provenance":
        row["provenance"]["git_hash"] = "b" * 40
    else:
        trace["git_hash"] = "b" * 40
    with pytest.raises(ValueError, match="simulator"):
        paired_sides._pair(*trips)


def _add_steps(trips):
    for sign, (_, trace) in zip((1, -1), trips, strict=True):
        for _ in range(3):
            frame = deepcopy(trace["steps"][0])
            frame["controls"] = {"applied": {"linear_m_s": 0.5, "turn_rate_rad_s": sign * 0.2}}
            trace["steps"].append(frame)
    return trips[1][1]["steps"]


@pytest.mark.parametrize("drift", [1, 2, 3])
def test_pair_refuses_early_pedestrian_drift(trips, drift):
    mirror = _add_steps(trips)
    mirror[3]["controls"]["applied"]["turn_rate_rad_s"] = 0.2
    mirror[drift]["pedestrians"][0]["position"][1] += 0.3
    with pytest.raises(ValueError, match="pedestrian position"):
        paired_sides._pair(*trips)


def test_pair_refuses_missing_command(trips):
    mirror = _add_steps(trips)
    mirror[1]["controls"]["applied"] = None
    with pytest.raises(ValueError, match="command"):
        paired_sides._pair(*trips)


@pytest.mark.parametrize("field", ["linear_m_s", "turn_rate_rad_s"])
def test_pair_allows_drift_after_different_command(trips, field):
    mirror = _add_steps(trips)
    mirror[2]["controls"]["applied"][field] += 0.1
    mirror[3]["pedestrians"][0]["position"][1] += 0.3
    paired_sides._pair(*trips)


def test_refuse_matching_pair_from_old_version(trips, tmp_path, monkeypatch):
    condition = {"side_test": MIRROR, "planners": ["sacadrl"], "scenarios": ["doorway"]}
    monkeypatch.setattr(paired_sides, "conditions", lambda: {"side": condition})
    key = ("sacadrl", "doorway", 1)
    monkeypatch.setattr(paired_sides, "load", lambda *_: {key: trips[1]})
    monkeypatch.setattr(paired_sides, "_originals", lambda *_: {key: trips[0]})
    starts = tmp_path / "draw.yaml"
    starts.write_text("[1]")
    out = tmp_path / "sides.jsonl"
    args = ["--original", "a", "--mirrored", "b", "--starts-file", str(starts), "--out", str(out)]
    with pytest.raises(ValueError, match="simulator version"):
        paired_sides.main([*args, "--expected-version", "b" * 40])
    assert not out.exists()
    assert paired_sides.main([*args, "--expected-version", "a" * 40]) == 0
    assert len(out.read_text().splitlines()) == 2
