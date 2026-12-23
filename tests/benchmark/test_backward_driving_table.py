"""One table decides which planners drive backward, and every row says so."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from robot_sf.benchmark.backward_driving import (
    apply_state,
    parse_backward_driving,
    state_for,
)
from robot_sf.benchmark.camera_ready import campaign as runner
from robot_sf.benchmark.camera_ready._config import load_campaign_config
from tests.planner import test_release_planner_inputs as inputs

BENCHMARKS = Path("configs/benchmarks")
TABLE = BENCHMARKS / "backward_driving_v0_2_0.yaml"
STEM = "paper_experiment_matrix_v2_h600_s30_benchmark_data_v0_2_0_"
ARMS = (
    "main main_cvref ped_inattentive ped_late_reaction radius_030 radius_040 radius_045 "
    "perfect_perception obs_noise_010 latency_200ms speed_spread density_high ped_radius_025 "
    "ped_radius_030 norm_set wave_2 wave_2_cvref"
).split()


def _table(**changes):
    table = yaml.safe_load(TABLE.read_text(encoding="utf-8"))
    table["planners"].update(changes)
    return table


def test_only_the_two_methods_that_choose_any_direction_drive_backward():
    table = _table()["planners"]
    assert set(table) == set(inputs.PLANNERS)
    assert {key for key, allowed in table.items() if allowed} == {"orca", "social_force"}


def test_every_campaign_names_the_one_table_and_nothing_else_decides():
    for arm in ARMS:
        for twin in ("", "_w28"):
            text = yaml.safe_load((BENCHMARKS / f"{STEM}{arm}{twin}.yaml").read_text())
            assert text["backward_driving"] == str(TABLE)
            assert "limited_reverse" not in json.dumps(text.get("scenario_overrides", {}))
    assert set(_table()["planners"]) == set(inputs.PLANNERS)


def _write(tmp_path, table, planners=None):
    text = yaml.safe_load((BENCHMARKS / f"{STEM}main.yaml").read_text(encoding="utf-8"))
    text["backward_driving"] = table
    text["scenario_candidates"] = ["classic_doorway_low_scaled_v1"]
    text.pop("episode_inventory")
    text["seed_policy"] = {"mode": "fixed-list", "seeds": [1001]}
    for entry in text["planners"]:
        entry.update((planners or {}).get(entry["key"], {}))
    path = tmp_path / "campaign.yaml"
    path.write_text(yaml.safe_dump(text), encoding="utf-8")
    return path


def _scenarios_of(cfg, tmp_path):
    """The scenarios each planner gets, through the campaign's own preparation."""
    from robot_sf.benchmark.camera_ready._config import _load_campaign_scenarios

    scenarios = _load_campaign_scenarios(cfg)
    context = type("Context", (), {"cfg": cfg, "runs_dir": tmp_path, "scenarios": scenarios})()
    return {
        planner.key: runner._prepare_campaign_planner_variant_run(
            context,
            planner=planner,
            kinematics="differential_drive",
            active_observation_mode="x",
            log_run=False,
        ).scoped_scenarios[0]
        for planner in cfg.planners
    }


@pytest.mark.parametrize("allowed", [True, False])
def test_table_gives_or_takes_the_robots_backward_gear(tmp_path, allowed):
    before = _scenarios_of(load_campaign_config(_write(tmp_path, None)), tmp_path)
    table = _table(socnav_sampling=allowed)
    after = _scenarios_of(load_campaign_config(_write(tmp_path, table)), tmp_path)
    for key, scenario in after.items():
        wanted = allowed if key == "socnav_sampling" else key in ("orca", "social_force")
        assert scenario.pop("backward_driving") is wanted
        assert scenario["robot_config"].pop("limited_reverse") is wanted
        before[key]["robot_config"].pop("limited_reverse")
        assert scenario == before[key]  # nothing else changes


def test_campaign_refuses_a_profile_that_disagrees(tmp_path):
    changes = {"orca": False, inputs.HYBRID: True, inputs.CONTINUOUS: True}
    for key, allowed in changes.items():
        with pytest.raises(ValueError, match=f"{key}: the profile and the campaign disagree"):
            load_campaign_config(_write(tmp_path, _table(**{key: allowed})))
    profile = tmp_path / "orca.yaml"
    profile.write_text("orca_velocity_conversion: forward_only\n", encoding="utf-8")
    other = {"orca": {"algo_config": str(profile)}}
    with pytest.raises(ValueError, match="orca: the profile"):
        load_campaign_config(_write(tmp_path, _table(), other))
    cfg = load_campaign_config(_write(tmp_path, _table(orca=False), other))
    assert state_for(cfg.backward_driving, "orca", profile) is False


@pytest.mark.parametrize("key", ["prediction_planner", "predictive_cem"])
def test_campaign_refuses_a_profile_that_adds_backward_moves(tmp_path, key):
    release = Path(inputs.PLANNERS[key]["algo_config"])
    profile = tmp_path / f"{key}.yaml"
    text = release.read_text(encoding="utf-8")
    profile.write_text(text + "\npredictive_allow_reverse_candidates: true\n", encoding="utf-8")
    other = {key: {"algo_config": str(profile)}}
    with pytest.raises(ValueError, match=f"{key}: the profile adds backward moves"):
        load_campaign_config(_write(tmp_path, _table(), other))
    load_campaign_config(_write(tmp_path, _table(**{key: True}), other))


@pytest.mark.parametrize("section", ["scenario_defaults", "scenario_overrides"])
@pytest.mark.parametrize("setting", [{"limited_reverse": True}, {"allow_backwards": True}])
def test_campaign_refuses_a_second_place_for_the_gear(tmp_path, section, setting):
    path = _write(tmp_path, _table())
    text = yaml.safe_load(path.read_text(encoding="utf-8"))
    robot = text.setdefault(section, {}).setdefault("robot_config", {})
    robot.update(setting)
    path.write_text(yaml.safe_dump(text), encoding="utf-8")
    with pytest.raises(ValueError, match=f"{section}.robot_config.* only backward_driving"):
        load_campaign_config(path)


def test_campaign_refuses_an_unnamed_planner_and_wrong_entries(tmp_path):
    table = _table()
    del table["planners"]["goal"]
    with pytest.raises(ValueError, match="does not name planner goal"):
        load_campaign_config(_write(tmp_path, table))
    for value in ("no", None, 0, {"allowed": False}):
        with pytest.raises(ValueError, match="true or false"):
            parse_backward_driving({"schema_version": 1, "planners": {"a": value}}, read=str)
    with pytest.raises(ValueError, match="no backward command"):
        parse_backward_driving({"schema_version": 1, "planners": {"goal": True}}, read=str)
    with pytest.raises(ValueError, match="no limit"):
        apply_state({"robot_config": {}}, True)
    assert parse_backward_driving(None, read=str) is None


def test_forward_only_robot_still_turns_on_the_spot():
    drive = inputs.DifferentialDriveRobot(
        inputs.build_env_config(
            {
                **inputs._scenario("classic_doorway_low_scaled_v1", 1001),
                "robot_config": {"radius": 0.35, "limited_reverse": False},
            },
            scenario_path=inputs.MATRIX,
        ).robot_config
    )
    drive.reset_state(((5.0, 5.0), 0.0))
    for _ in range(10):
        drive.apply_action((-1.0, 1.0), 0.1)
    assert drive.current_speed[0] == 0.0
    assert drive.pose[0] == pytest.approx((5.0, 5.0))
    assert drive.pose[1] > 0.2
