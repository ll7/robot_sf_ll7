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
