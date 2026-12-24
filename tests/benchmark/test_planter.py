"""Planter decisions use the frame before the command, even at the last step."""

from types import SimpleNamespace as NS

import pytest

from robot_sf.benchmark.map_runner.episode_interventions import EpisodeInterventions


def hold(rule="clock", **extra):
    return EpisodeInterventions({"planter_stop": {"rule": rule, "gap_m": 2.25}, **extra}, dt=0.1)


def frame(x=8.0, y=6.0, dy=0.0, robot_y=6.0):
    return NS(
        simulator=NS(robot_pos=[(6.4, robot_y)], ped_pos=[(x, y)], ped_vel=[(0.0, dy)]),
        config=NS(robot_config=NS(radius=0.35), sim_config=NS(ped_radius=0.28)),
    )


def observed(h, **kwargs):
    env = frame(**kwargs)
    h.observation(
        {
            "robot": {"heading": [0]},
            "pedestrians": {
                "count": [1],
                "positions": env.simulator.ped_pos,
                "velocities": env.simulator.ped_vel,
            },
        }
    )
    return env


def test_clock_lifts_at_decision_and_stays_up():
    h = hold()
    command = (1.0, -0.5)
    assert h.apply(69, command, frame()) == (0.0, -0.5)
    assert h.record()["planter_stop"]["release"] is None
    assert h.apply(70, command, frame()) == command
    assert h.apply(71, command, frame()) == command
    record = h.record()["planter_stop"]
    assert record["steps_changed"] == 1
    assert record["release"]["step"] == 70
    assert record["release"]["time_s"] == 7.0
    assert record["release"]["reason"] == "clock"


def test_edge_whole_body_and_no_rearming():
    h = hold("edge")
    assert h.apply(0, (1, 0), observed(h, x=8.721))[0] == 0
    assert h.apply(1, (1, 0), observed(h, x=8.72))[0] == 1
    assert h.apply(2, (1, 0), observed(h, x=8.8))[0] == 1
    assert h.record()["planter_stop"]["release"]["step"] == 1


def test_path_includes_interior_tangency_and_actual_robot_offset():
    h = hold("path")
    for step, f in enumerate(
        (
            frame(y=6.63),
            frame(y=7, dy=-2),
            frame(y=6.7, x=6.5, robot_y=6.2),
            frame(y=6.2, dy=1.5),
        )
    ):
        h.observation(
            {
                "robot": {"heading": [0]},
                "pedestrians": {
                    "count": [1],
                    "positions": f.simulator.ped_pos,
                    "velocities": f.simulator.ped_vel,
                },
            }
        )
        assert h.apply(step, (1, 0), f)[0] == 0
    assert h.apply(4, (1, 0), observed(h, y=6.64, dy=0.1))[0] == 1
    r = h.record()["planter_stop"]
    assert r["release"]["clearance_m"] == pytest.approx(0.01)
    assert r["last_held"]["clearance_m"] < 0


def test_no_mixed_or_unknown_planter_rule():
    with pytest.raises(ValueError, match="planter_stop"):
        hold("oracle")
    with pytest.raises(ValueError, match="stands alone"):
        hold("path", decision_period_s=0.2)


def test_registered_campaign_grid():
    from scripts.tools import build_counter_experiment_parts as parts

    table = {k: v for k, v in parts.conditions().items() if k.startswith("planter_")}
    assert len(table) == 14
    cells = set()
    for name, condition in table.items():
        campaign, limits = parts.campaign_for(name, condition)
        assert [p["key"] for p in campaign["planners"]] == ["goal"]
        assert condition["starts"] == 30 and condition["use"] == "study"
        assert len(limits) == 3 and set(limits.values()) == {515}
        sc = campaign["scenario_overrides"]["simulation_config"]
        settings = sc["interventions"]["planter_stop"]
        for scene in limits:
            cells.add(
                (
                    scene,
                    settings["rule"],
                    settings["gap_m"],
                    sc.get("prf_config", {}).get("is_active", True),
                    sc.get("pedestrian_robot_steering", True),
                    sc.get("pedestrian_robot_braking", True),
                )
            )
    assert len(cells) == 42


def test_one_response_at_a_time_changes_only_that_switch():
    """The two extra cells differ from the responding one in a single setting each."""
    from scripts.tools import build_counter_experiment_parts as parts

    table = parts.conditions()
    name = "planter_short_edge_"
    base, limits = parts.campaign_for(name + "on", table[name + "on"])
    for ending, switch in (
        ("only_brake", "pedestrian_robot_steering"),
        ("only_step_aside", "pedestrian_robot_braking"),
    ):
        campaign, same = parts.campaign_for(name + ending, table[name + ending])
        assert campaign["scenario_overrides"]["simulation_config"].pop(switch) is False
        assert {**campaign, "name": base["name"]} == base and same == limits


def test_unseen_person_does_not_clear_path_even_if_simulator_knows_position():
    h = hold("path")
    h.observation({"pedestrians_count": [0]})
    assert h.apply(0, (1, 0), frame(y=8)) == (0, 0)
    h.observation(
        {
            "robot_heading": [0],
            "pedestrians_count": [1],
            "pedestrians_positions": [[8, 7]],
            "pedestrians_velocities": [[0, 0]],
        }
    )
    assert h.apply(1, (1, 0), frame(y=6)) == (1, 0)
    assert h.record()["planter_stop"]["last_held"]["visible"] is False


def test_rotate_track_to_map_and_exclude_remembered_person():
    from math import pi

    h = hold("path")
    env = frame(y=7)
    env.state = NS(sensors=NS(current_pedestrian_visibility=(True,)))
    obs = {
        "robot_heading": [pi / 2],
        "pedestrians_count": [1],
        "pedestrians_positions": [[8, 7]],
        "pedestrians_velocities": [[-1, 0]],
    }
    h.observation(obs)
    assert h.apply(0, (1, 0), env)[0] == 0  # walking down across the strip
    env.state.sensors.current_pedestrian_visibility = (False,)
    h.observation({**obs, "pedestrians_velocities": [[1, 0]]})
    assert h.apply(1, (1, 0), env)[0] == 0
    checks = h.record()["planter_stop"]["observations"]
    assert checks[0]["velocity_m_s"] == pytest.approx([0, -1])
    assert not checks[1]["visible"]


def test_replay_copy_keeps_source_and_separates_conditions():
    from scripts.tools.replay_planter import replay_input

    settings = {"planter_stop": {"rule": "path", "gap_m": 2.25}}
    row = {
        "scenario_id": "counter_planter_1p18",
        "algorithm_metadata": {"episode_interventions": {"planter_stop": {"release": None}}},
        "scenario_params": {
            "simulation_config": {"interventions": settings, "prf_config": {"is_active": False}}
        },
    }
    name, replay = replay_input(row)
    assert name == "planter_short_path_off"
    assert replay["scenario_params"]["simulation_config"] == {"prf_config": {"is_active": False}}
    assert row["scenario_params"]["simulation_config"]["interventions"] == settings
    settings["delay_release"] = {"step": 0, "seconds": 1}
    with pytest.raises(ValueError):
        replay_input(row)


@pytest.mark.parametrize(
    ("settings", "ending"),
    [
        ({}, "on"),
        ({"prf_config": {"is_active": False}}, "off"),
        ({"pedestrian_robot_steering": False}, "only_brake"),
        ({"pedestrian_robot_braking": False}, "only_step_aside"),
    ],
)
def test_replay_names_the_condition_like_the_table(settings, ending):
    from scripts.tools.build_counter_experiment_parts import conditions
    from scripts.tools.replay_planter import planter_conditions, replay_input

    row = {
        "scenario_id": "counter_planter_1p18",
        "algorithm_metadata": {"episode_interventions": {"planter_stop": {"release": None}}},
        "scenario_params": {
            "simulation_config": {
                "interventions": {"planter_stop": {"rule": "edge", "gap_m": 2.25}},
                **settings,
            }
        },
    }
    name, _ = replay_input(row)
    assert name == f"planter_short_edge_{ending}" and name in planter_conditions()
    assert planter_conditions() == {k for k in conditions() if k.startswith("planter_")}


def test_each_planter_condition_is_repeated_once_in_every_scene():
    from scripts.tools import build_counter_experiment_parts as parts

    table = parts.conditions()
    planter = [name for name in table if name.startswith("planter_")]
    repeats = {n: c for n, c in table.items() if n.startswith("repeat_planter_")}
    repeats = {n: c for n, c in repeats.items() if "_braking_" not in n}
    assert set(repeats) == {f"repeat_{name}" for name in planter}
    for name, condition in repeats.items():
        first = condition["repeat_of"]
        assert name == f"repeat_{first}"
        assert (condition["starts"], condition["use"]) == (1, "check")
        same = {**table[first], "starts": 1, "use": "check", "section": "3", "repeat_of": first}
        assert condition == same


def test_the_two_ends_of_the_braking_test_are_repeated_on_every_start():
    from scripts.tools import build_counter_experiment_parts as parts

    table = parts.conditions()
    draw = {"campaigns": list(range(100, 130)), "new": None, "development": []}
    for response in ("on", "off"):
        first, braking = f"planter_short_edge_{response}", f"repeat_planter_braking_{response}"
        others = {"section", "starts", "skip_starts", "scenarios", "use", "repeat_of"}
        same = {k: v for k, v in table[braking].items() if k not in others}
        assert same == {k: v for k, v in table[first].items() if k not in others}
        assert table[braking]["repeat_of"] == first and table[braking]["use"] == "check"
        campaign, _ = parts.campaign_for(braking, table[braking])
        assert campaign["scenario_candidates"] == ["counter_planter_1p18"]
        once, rest = (
            parts.starts_of(n, table[n], draw, None) for n in (f"repeat_{first}", braking)
        )
        assert once + rest == parts.starts_of(first, table[first], draw, None)
