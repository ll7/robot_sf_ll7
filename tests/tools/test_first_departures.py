"""The first departure is the same however the output is split into files."""

import json
import random

import pytest
import yaml

from robot_sf.training.scenario_loader import load_scenarios
from scripts.tools import first_departures as tool


def _case(planner, campaign, scenario, start, step, kind):
    return dict(
        zip(
            ("planner", "campaign", "scenario", "start", "step", "kind"),
            (planner, campaign, scenario, start, step, kind),
            strict=True,
        )
    )


CASES = [
    _case("orca", "ped_inattentive", "classic_bottleneck_low", 1, 5, "contact"),
    _case("orca", "main", "francis2023_robot_overtaking", 2, 9, "contact"),
    _case("orca", "main", "classic_doorway_low", 7, 30, "contact"),  # first: a family further up
    _case("orca", "main", "classic_doorway_low", 7, 40, "contact"),
    _case("orca", "main", "classic_doorway_low", 11, 3, "contact"),
    _case("orca", "main", "classic_bottleneck_low", 1, 1, "unknown"),
    _case("orca", "main", "classic_doorway_low", 2, 8, "clean"),
    _case("orca", "wave_2", "wave_2_clutter_1p80", 1, 8, "clean"),
    _case("risk_dwa", "norm_set", "norm_footway_1p80m__oncoming_1", 3, 8, "contact"),
    _case("goal", "main", "classic_doorway_low", 3, 8, "clean"),  # no contact, nothing to repeat
]


def test_order_is_campaign_scene_start_time():
    for turn in range(20):
        random.Random(turn).shuffle(cases := list(CASES))
        picks = tool.first_cases(cases)
        assert picks["orca"] == {"contact": CASES[2], "clean": CASES[6]}
        assert picks["risk_dwa"] == {"contact": CASES[8], "clean": None}
        assert set(picks) == {"orca", "risk_dwa"}


@pytest.mark.parametrize("change", [{}, {"kind": "maybe"}])
def test_a_case_twice_or_of_an_unknown_kind_is_refused(change):
    with pytest.raises(ValueError):
        tool.first_cases([*CASES, CASES[0] | change])


def test_every_campaign_and_scene_has_one_place():
    campaigns, scenes = tool.case_order()
    reference = "configs/scenarios/classic_interactions_francis2023_release_v0_2_0.yaml"
    names = [str(s.get("name") or s["id"]) for s in load_scenarios(tool.REPO / reference)]
    assert len(campaigns) == 17 and len(scenes) == 57 + 21 + 68
    assert sorted(names) == sorted(yaml.safe_load(tool.ORDER.read_text())["scenes"])


def test_picks_are_written_without_printing_a_start(tmp_path, capsys):
    (tmp_path / "cases.jsonl").write_text("".join(json.dumps(case) + "\n" for case in CASES))
    out = tmp_path / "picks.json"
    assert tool.main(["--cases", str(tmp_path / "cases.jsonl"), "--out", str(out)]) == 0
    assert json.loads(out.read_text())["orca"]["contact"]["start"] == 7
    assert capsys.readouterr().out == (
        "2 planners with a contact after a departure, 1 with a clean case\n"
    )
