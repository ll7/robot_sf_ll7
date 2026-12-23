"""One change at a time, including recordings read after the trip."""

from itertools import combinations
from pathlib import Path

import pytest

from robot_sf.training.scenario_loader import build_robot_config_from_scenario, load_scenarios
from scripts.tools import build_counter_experiment_parts as parts
from scripts.tools import drive_people_without_robot as alone

MAIN = Path("configs/scenarios/classic_interactions_francis2023_release_v0_2_0.yaml")
OPTIONS = ("route", "side", "empty", "wait", "back", "course")


def _options(*names):
    table = parts.conditions()
    settings = {}
    scene = {"simulation_config": settings}
    for name in names:
        if name == "course":
            scene["narrow_course"] = "right"
        elif name == "side":
            scene["side_test"] = table["mirrored_doorway"]["side_test"]
        elif name == "empty":
            scene["_diagnostic_remove_pedestrian_actors"] = True
        elif name == "route":
            settings.update(table["doorway_route_again_after_standing"]["simulation_config"])
        else:
            key = "corridor_person_waits_outside" if name == "wait" else "corridor_robot_backs_out"
            settings.setdefault("interventions", {}).update(
                table[key]["simulation_config"]["interventions"]
            )
    return scene


@pytest.mark.parametrize(("first", "second"), tuple(combinations(OPTIONS, 2)))
def test_separate_conditions(first, second):
    scene = next(s for s in load_scenarios(MAIN) if s["name"] == "classic_doorway_high_scaled_v1")
    if second == "course":
        scene = next(
            s
            for s in load_scenarios(MAIN.with_name("narrow_courses.yaml"))
            if s["narrow_course"] == "right"
        )
    with pytest.raises(ValueError, match="separate conditions|stands alone"):
        build_robot_config_from_scenario({**scene, **_options(first, second)}, scenario_path=MAIN)


@pytest.mark.parametrize("option", OPTIONS)
def test_replay_refuses_changed_trips(option, tmp_path):
    import json

    from tests.tools.test_drive_people_without_robot import _path_of, _record

    file = _record(tmp_path, steps=2)
    row = json.loads(file.read_text())
    row["scenario_params"].update(_options(option))
    with pytest.raises(ValueError, match="separate conditions"):
        alone.read_recording(row, _path_of(file))
