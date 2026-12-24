"""Final arbitration and recording for the two Section 6.3 brake conditions."""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np
import pytest
import yaml

from robot_sf.planner.predictive_cem import PredictiveCEMAdapter, build_predictive_cem_config
from robot_sf.planner.risk_dwa import RiskDWAPlannerAdapter, build_risk_dwa_config
from scripts.tools import build_counter_experiment_parts as parts
from tests.planner.test_predictive_cem_planner import _StubPredictor
from tests.planner.test_risk_dwa import _observation

BUILD = {"risk_dwa": build_risk_dwa_config, "predictive_cem": build_predictive_cem_config}


def _planner(key, **settings):
    if key == "risk_dwa":
        return RiskDWAPlannerAdapter(
            build_risk_dwa_config(
                dict(
                    settings,
                    clearance_model="surface_v2",
                    robot_radius_m=0.35,
                    pedestrian_radius_m=0.28,
                    dynamic_window_version="drive_limited_v2",
                )
            )
        )
    planner = PredictiveCEMAdapter(build_predictive_cem_config(settings), allow_fallback=True)
    planner._predictor = _StubPredictor(np.zeros((1, 8, 2)))
    return planner


@pytest.mark.parametrize("key", BUILD)
def test_brake_only_after_all_finalists_fail(key, monkeypatch):
    """First drive freely, then move away from a close person, then reach the goal."""
    own = _planner(key)
    off = _planner(key, emergency_choice="least_shortfall")
    brake = _planner(key, emergency_choice="brake")
    trapped = _observation(speed=0.7, pedestrians=[(-0.1, 0.0)], pedestrian_velocities=[(0, 0)])
    trapped["robot"]["angular_velocity"] = np.array([0.6])
    observations = [_observation(), trapped, _observation(goal=(0, 0)), _observation()]
    for step, obs in enumerate(observations, 1):
        command = own.plan(obs)
        assert struct.pack("!dd", *command) == struct.pack("!dd", *off.plan(obs))
        assert own.diagnostics() == off.diagnostics()
        assert "emergency" not in own.diagnostics()
        other = brake.plan(obs)
        record = brake.diagnostics()
        assert bool(record["no_admissible_command"]) == (step == 2)
        if step == 2:
            assert command != (0.0, 0.0)
            assert other == (0.0, 0.0)
            assert record["recovery_kind"] == "brake"
        else:
            assert other == command
    assert record["emergency"] == {"choice": "brake", "acted_steps": [2], "changed_steps": [2]}

    # On a tie where standing already wins, record use without claiming a difference.
    monkeypatch.setattr(brake, "_infeasible_command_rank", lambda cmd, **kw: cmd == (0, 0))
    stationary = _observation(pedestrians=[(-0.1, 0.0)], pedestrian_velocities=[(0, 0)])
    assert brake.plan(stationary) == (0.0, 0.0)
    assert brake.diagnostics()["emergency"] == {
        "choice": "brake",
        "acted_steps": [2, 5],
        "changed_steps": [2],
    }
    assert record["emergency"]["acted_steps"] == [2]


@pytest.mark.parametrize("key", BUILD)
def test_emergency_choice_rejects_an_unknown_rule(key):
    with pytest.raises(ValueError, match="emergency_choice"):
        BUILD[key]({"emergency_choice": "stop"})


@pytest.mark.parametrize("key", BUILD)
def test_brake_campaign_changes_only_the_emergency_choice(key):
    name = key + "_brakes"
    condition = parts.conditions()[name]
    assert (condition["section"], condition["starts"], condition["use"]) == ("6.3", 30, "study")
    campaign, limits = parts.campaign_for(name, condition)
    reference, expected = parts.campaign_for(name, {"campaign": "main", "planners": {key: None}})
    assert len(limits) == 57 and limits == expected
    (row,) = campaign["planners"]
    assert row["key"] == key
    changed = yaml.safe_load(Path(row["algo_config"]).read_text())
    row["algo_config"] = reference["planners"][0]["algo_config"]
    assert campaign == reference
    original = yaml.safe_load(Path(row["algo_config"]).read_text())
    assert changed == {**original, "emergency_choice": "brake"}
    assert BUILD[key](changed).emergency_choice == changed["emergency_choice"]
    assert BUILD[key](original).emergency_choice == "least_shortfall"


@pytest.mark.parametrize("key", BUILD)
def test_record_matches_the_first_changed_command_on_a_trip(key, monkeypatch):
    """Force an empty final set only at decision two of a real map-runner trip."""
    from robot_sf.benchmark.map_runner.map_runner import _run_map_episode
    from robot_sf.training.scenario_loader import load_scenarios

    path = Path("configs/scenarios/canary_corridor.yaml")
    draw = parts._pools(None, None)["development"][0]
    cls = RiskDWAPlannerAdapter if key == "risk_dwa" else PredictiveCEMAdapter
    score_name = "_rollout_score" if key == "risk_dwa" else "_sequence_rollout"
    plan, score = cls.plan, getattr(cls, score_name)
    commands = []

    def drive(self, observation):
        command = plan(self, observation)
        commands.append(struct.pack("!dd", *command))
        return command

    def reject_second(self, *args, **kwargs):
        if len(commands) == 1:
            return -np.inf if key == "risk_dwa" else self.config.invalid_sequence_cost
        return score(self, *args, **kwargs)

    monkeypatch.setattr(cls, "plan", drive)
    monkeypatch.setattr(cls, score_name, reject_second)
    monkeypatch.setattr(cls, "_infeasible_command_rank", lambda self, cmd, **kw: cmd[0])

    def trip(**settings):
        commands.clear()
        if key == "predictive_cem":
            settings["predictive_pedestrian_predictor"] = "constant_velocity"
        row = _run_map_episode(
            dict(load_scenarios(path)[0]),
            draw,
            horizon=4,
            dt=0.1,
            record_forces=False,
            snqi_weights=None,
            snqi_baseline=None,
            algo=key,
            algo_config=settings,
            scenario_path=path,
            record_simulation_step_trace=True,
        )
        metadata = row["algorithm_metadata"]
        steps = metadata["simulation_step_trace"]["steps"]
        assert len(steps) == len(commands) == 4
        assert [
            i for i, step in enumerate(steps, 1) if step["planner"]["no_admissible_command"]
        ] == [2]
        return commands.copy(), steps, metadata

    reference, frames, _ = trip()
    off, repeated, _ = trip(emergency_choice="least_shortfall")
    assert reference == off and frames == repeated
    brake, _, meta = trip(emergency_choice="brake")
    assert reference[0] == brake[0] and reference[1] != brake[1]
    assert brake[1] == struct.pack("!dd", 0.0, 0.0)
    assert meta["config"]["emergency_choice"] == "brake"
    assert meta["planner_runtime"]["emergency"] == {
        "choice": "brake",
        "acted_steps": [2],
        "changed_steps": [2],
    }
