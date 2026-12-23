"""The register checksum is issued only after every episode value agrees."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
import yaml

from robot_sf.benchmark.identity.foundation_register import (
    FOUNDATION_REGISTER_SOURCE,
    MISSING,
    frozen_register_json,
    load_register,
    value_for_episode,
)
from robot_sf.benchmark.scenario.doorway_probe import FOUNDATION_PROBE
from scripts.tools.check_foundation_register import main

if TYPE_CHECKING:
    from typing import Any

_RADIUS = "effective_physics.radius_roles.physical_contact_m"
_REGISTER_JSON = (
    '[["F-05","plant-rule",{"effective_physics.radius_roles.physical_contact_m":0.28}]]'
)


@pytest.fixture
def register_inputs(tmp_path: Path) -> tuple[Path, Path, dict]:
    """Build a single-value register and an effective episode witness.

    Returns:
        The input paths and the editable register payload.
    """
    register_path = tmp_path / "register.yaml"
    episode_path = tmp_path / "episodes.jsonl"
    register = {
        "schema": "foundation-register.v1",
        "release": "0.2.0",
        "entries": [{"id": "F-05", "kind": "plant-rule", "value": {_RADIUS: 0.28}}],
    }
    register_path.write_text(yaml.safe_dump(register), encoding="utf-8")
    return register_path, episode_path, register


def _write_rows(path: Path, *radii: float | None) -> None:
    for radius in radii:
        row = {
            "effective_physics": {
                "schema_version": "effective-physics.v1",
                "radius_roles": {} if radius is None else {"physical_contact_m": radius},
            },
            "seed": 1001,
        }
        with path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row) + "\n")


def test_match_issues_canonical_checksum(register_inputs, capsys) -> None:
    """Matching rows produce the SHA-256 of the documented frozen JSON bytes."""
    register_path, episode_path, _ = register_inputs
    _write_rows(episode_path, 0.28, 0.28)
    assert main(["--register", str(register_path), "check", str(episode_path)]) == 0
    assert json.loads(capsys.readouterr().out) == {
        "register_sha256": hashlib.sha256(_REGISTER_JSON.encode()).hexdigest(),
        "episodes": 2,
        "mismatches": 0,
    }


@pytest.mark.parametrize(
    ("radius", "diagnostic"), [(0.4, "mismatch"), (None, "missing episode field")]
)
def test_one_bad_row_refuses_checksum(register_inputs, capsys, radius, diagnostic) -> None:
    """A later mismatch or missing key still fails the entire command."""
    register_path, episode_path, _ = register_inputs
    _write_rows(episode_path, 0.28, radius)
    assert main(["--register", str(register_path), "check", str(episode_path)]) == 2
    result = capsys.readouterr()
    assert result.out == ""
    assert ":2: F-05:" in result.err
    assert diagnostic in result.err
    assert _RADIUS in result.err


def test_pending_register_refuses_checksum(register_inputs, capsys) -> None:
    """Matching available snapshots cannot clear an unresolved entry."""
    register_path, episode_path, register = register_inputs
    register["entries"][0]["pending"] = "pending #10676"
    register_path.write_text(yaml.safe_dump(register), encoding="utf-8")
    _write_rows(episode_path, 0.28)
    assert main(["--register", str(register_path), "check", str(episode_path)]) == 2
    result = capsys.readouterr()
    assert result.out == ""
    assert "F-05 (pending #10676)" in result.err


@pytest.mark.parametrize(
    ("scenario_id", "cap", "probe", "diagnostic"),
    [
        ("crossing", 1.67, None, None),
        ("overtaking", 0.7, None, None),
        ("overtaking", 1.67, None, "max_linear_speed mismatch"),
        ("doorway", 1.67, "timeout", None),
        ("doorway", 1.67, None, "missing episode field scenario_params.probe.expected_outcome"),
        (None, 1.67, None, "missing scenario_id for scenario-specific value"),
    ],
)
def test_scenario_specific_values(
    register_inputs, capsys, scenario_id, cap, probe, diagnostic
) -> None:
    """Check defaults, exceptions and fields that apply only to a declared probe."""
    register_path, episode_path, register = register_inputs
    register["entries"][0]["value"] = {
        "scenario_params.effective_robot_plant.max_linear_speed": {
            "$by_scenario": {"default": 1.67, "overtaking": 0.7}
        },
        "scenario_params.probe.expected_outcome": {"$by_scenario": {"doorway": "timeout"}},
    }
    register_path.write_text(yaml.safe_dump(register), encoding="utf-8")
    row = {
        "effective_physics": {"schema_version": "effective-physics.v1"},
        "scenario_params": {"effective_robot_plant": {"max_linear_speed": cap}},
    }
    if scenario_id is not None:
        row["scenario_id"] = scenario_id
    if probe is not None:
        row["scenario_params"]["probe"] = {"expected_outcome": probe}
    episode_path.write_text(json.dumps(row) + "\n", encoding="utf-8")

    assert main(["--register", str(register_path), "check", str(episode_path)]) == (
        0 if diagnostic is None else 2
    )
    result = capsys.readouterr()
    if diagnostic is None:
        assert json.loads(result.out)["mismatches"] == 0
    else:
        assert diagnostic in result.err


@pytest.mark.parametrize(
    ("planner", "cap", "diagnostic"),
    [
        ("orca", 0.5, None),
        ("goal", 0.0, None),
        ("orca", 0.0, "robot_reverse_speed_cap_m_s mismatch"),
        ("goal", 0.5, "robot_reverse_speed_cap_m_s mismatch"),
        (None, 0.0, "missing algo for planner-specific value"),
    ],
)
def test_planner_specific_values(register_inputs, capsys, planner, cap, diagnostic) -> None:
    """A value per planner accepts its own planners only."""
    register_path, episode_path, register = register_inputs
    field = "effective_physics.release_design_parameters.robot_reverse_speed_cap_m_s"
    register["entries"][0]["value"] = {field: {"$by_planner": {"default": 0.0, "orca": 0.5}}}
    register_path.write_text(yaml.safe_dump(register), encoding="utf-8")
    row = {
        "effective_physics": {
            "schema_version": "effective-physics.v1",
            "release_design_parameters": {"robot_reverse_speed_cap_m_s": cap},
        }
    }
    if planner is not None:
        row["algo"] = planner
    episode_path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    status = main(["--register", str(register_path), "check", str(episode_path)])
    assert status == (0 if diagnostic is None else 2)
    assert diagnostic is None or diagnostic in capsys.readouterr().err


def test_reverse_driving_of_the_register_equals_the_table_of_the_campaigns() -> None:
    """F-12 and the table must name the same planners."""
    root = Path(__file__).resolve().parents[2]
    register = {e["id"]: e for e in load_register(root / FOUNDATION_REGISTER_SOURCE)}
    (value,) = register["F-12"]["value"].values()
    table = yaml.safe_load((root / "configs/benchmarks/backward_driving_v0_2_0.yaml").read_text())
    allowed = {planner for planner, may in table["planners"].items() if may}
    cases = dict(value["$by_planner"])
    assert cases.pop("default") == 0.0
    assert cases == dict.fromkeys(allowed, 0.5)


def test_materialize_hashes_frozen_values_only(register_inputs, tmp_path) -> None:
    """The staged file gives the campaign the same checksum as the comparator."""
    register_path, _, register = register_inputs
    output = tmp_path / "staged.yaml"
    args = ["--register", str(register_path), "materialize", "--output", str(output)]
    assert main(args) == 0
    assert output.read_bytes() == _REGISTER_JSON.encode()

    entry: dict[str, Any] = register["entries"][0]
    entry["note"] = "Provenance clarification"
    register_path.write_text(yaml.safe_dump(register), encoding="utf-8")
    assert main(args) == 0
    assert output.read_bytes() == _REGISTER_JSON.encode()

    entry["value"][_RADIUS] = 0.29
    register_path.write_text(yaml.safe_dump(register), encoding="utf-8")
    assert main(args) == 0
    assert output.read_bytes() == _REGISTER_JSON.replace("0.28", "0.29").encode()


def test_checked_in_register_records_foundation_items() -> None:
    """Keep every resolved item and the doorway rule in the register projection."""
    root = Path(__file__).resolve().parents[2]
    entries = load_register(root / FOUNDATION_REGISTER_SOURCE)
    assert [entry["id"] for entry in entries] == [f"F-{n:02}" for n in range(1, 33)]
    assert all("pending" not in entry for entry in entries)
    projected = json.loads(frozen_register_json(entries))
    assert {kind for _, kind, _ in projected} == {"metric", "outcome-rule", "plant-rule"}
    door = next(item[2] for item in projected if item[0] == "F-18")
    probe = door["scenario_params.infeasibility_probe"]["$by_scenario"][
        "francis2023_narrow_doorway"
    ]
    assert probe == FOUNDATION_PROBE


def test_metric_parameters_bind_comfort_definition(register_inputs, capsys) -> None:
    """The register can bind the recorded comfort-event definition."""
    register_path, episode_path, register = register_inputs
    field = "metric_parameters.threshold_profile.comfort_force_definition"
    register["entries"][0] = {
        "id": "F-22",
        "kind": "metric",
        "value": {field: "recorded_robot_pedestrian_force_magnitude"},
    }
    register_path.write_text(yaml.safe_dump(register), encoding="utf-8")
    row = {
        "effective_physics": {"schema_version": "effective-physics.v1"},
        "metric_parameters": {"threshold_profile": {"comfort_force_definition": "total_force"}},
    }
    episode_path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    assert main(["--register", str(register_path), "check", str(episode_path)]) == 2
    assert f"F-22: {field} mismatch" in capsys.readouterr().err

    row["metric_parameters"]["threshold_profile"]["comfort_force_definition"] = (
        "recorded_robot_pedestrian_force_magnitude"
    )
    episode_path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    assert main(["--register", str(register_path), "check", str(episode_path)]) == 0


def _record_field(episode, field, value):
    """Set a dotted episode field or, for ``{$absent: true}``, leave it unrecorded."""
    target = episode
    *parents, key = field.split(".")
    for parent in parents:
        target = target.setdefault(parent, {})
    if value == {"$absent": True}:
        target.pop(key, None)
    else:
        target[key] = value


@pytest.mark.parametrize(
    ("arm", "changes"),
    [
        *[
            (
                f"radius_{cm:03}",
                {
                    "scenario_params.effective_robot_plant.radius": cm / 100,
                    "effective_physics.clearance_definition.robot_radius_m": cm / 100,
                },
            )
            for cm in (30, 40, 45)
        ],
        ("perfect_perception", {"algorithm_metadata.observation_visibility.enabled": False}),
        ("obs_noise_010", {"algorithm_metadata.observation_visibility.tracking_noise_std_m": 0.1}),
        (
            "legacy_planner_caps",
            {"algorithm_metadata.planner_speed_profile.name": "legacy_planner_caps"},
        ),
        (
            "latency_200ms",
            {"action_latency.effective_steps": 2, "action_latency.effective_ms": 200.0},
        ),
        (
            "speed_spread",
            {
                "effective_physics.pedestrian_speed_model.sd_m_s": 0.26,
                "effective_physics.pedestrian_speed_model.foundation_speed_record.arm": "spread_truncnormal_v1",
            },
        ),
        (
            "ped_inattentive",
            {
                "effective_physics.release_design_parameters.pedestrian_robot_force_law.enabled": False,
                "effective_physics.release_design_parameters.pedestrian_robot_force_law.ttc_register.stopped_robot_braking_rule": "stopping_distance_v1",
                "effective_physics.release_design_parameters.pedestrian_robot_force_law.ttc_register.stopped_robot_braking_enabled": False,
                "effective_physics.release_design_parameters.pedestrian_robot_force_law.ttc_register.stopped_robot_surface_gap_m": 0.0,
                "effective_physics.release_design_parameters.pedestrian_robot_force_law.ttc_register.stopped_robot_gap_activation": "off",
                "effective_physics.release_design_parameters.pedestrian_robot_force_law.ttc_register.resting_robot_passing_rule": "off",
                "effective_physics.release_design_parameters.pedestrian_robot_steering_enabled": False,
            },
        ),
        (
            "ped_late_reaction",
            {
                "effective_physics.release_design_parameters.pedestrian_robot_force_law.reaction_delay_s": 0.5
            },
        ),
    ],
)
def test_arm_receipt_requires_only_the_declared_treatment(tmp_path, capsys, arm, changes):
    """The reference digest survives the contrast, but a second change invalidates it."""
    entries = load_register(Path(FOUNDATION_REGISTER_SOURCE))
    row = {
        "scenario_id": "francis2023_pedestrian_overtaking",
        "algo": "goal",
        "effective_physics": {"schema_version": "effective-physics.v1"},
        "action_latency": {"effective_steps": 0, "effective_ms": 0.0},
    }
    for entry in entries:
        for field, value in (entry["value"] or {}).items():
            value = value_for_episode(row, entry["id"], value)
            if value is not MISSING:
                _record_field(row, field, value)
    path = tmp_path / "episodes.jsonl"
    path.write_text(json.dumps(row) + "\n")
    assert main(["check", str(path)]) == 0
    reference = json.loads(capsys.readouterr().out)
    args = ["check", "--arm", arm, str(path)]
    assert main(args) == 2
    # A main row lacks a field that only the arm records, such as the reaction delay.
    assert re.search("mismatch|missing episode field", capsys.readouterr().err)
    for field, value in changes.items():
        _record_field(row, field, value)
    path.write_text(json.dumps(row) + "\n")
    assert main(["check", str(path)]) == 2
    assert "mismatch" in capsys.readouterr().err
    assert main(args) == 0
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["register_sha256"] == reference["register_sha256"]
    assert receipt["arm"] == arm
    assert receipt["changes"] == changes
    _record_field(row, "scenario_params.effective_robot_plant.max_linear_speed", 1.67)
    path.write_text(json.dumps(row) + "\n")
    assert main(args) == 2
    result = capsys.readouterr()
    assert "F-09" in result.err and not result.out


def test_probe_denominator_is_bound_to_the_campaign():
    """The historical fourteen-planner count cannot describe a twelve-planner campaign."""
    metric = FOUNDATION_PROBE["safe_failure_metric"]
    assert isinstance(metric, dict)
    assert metric["denominator"] == "all_registered_probe_episodes"


@pytest.mark.parametrize(
    ("arm", "scenario"),
    [
        ("legacy_plant", "francis2023_narrow_doorway"),
        ("rq3_P1", "francis2023_narrow_doorway"),
        ("rq3_P0", "francis2023_narrow_hallway_scaled_v1"),
        ("rq3_P0r", "francis2023_narrow_hallway_scaled_v1"),
    ],
)
def test_historical_plant_receipt_preserves_its_geometry(tmp_path, capsys, arm, scenario):
    """Use the Goal policy to witness the bound plant without any learned weights."""
    from robot_sf.benchmark.camera_ready._config import _load_campaign_scenarios
    from robot_sf.benchmark.map_runner.map_runner import _build_policy
    from robot_sf.benchmark.map_runner.map_runner_episode import run_map_episode
    from tests.benchmark.test_episode_inventory_v0_2_0 import ROOT, _development_campaign

    scenes = _load_campaign_scenarios(_development_campaign(arm))
    case = next(scene for scene in scenes if scene["name"] == scenario)
    case["simulation_config"]["max_episode_steps"] = 2
    case["telemetry"] = {"analysis_trace": "gzip"}
    row = run_map_episode(
        case,
        1001,
        horizon=None,
        dt=0.1,
        algo="goal",
        record_forces=True,
        snqi_weights=None,
        snqi_baseline=None,
        scenario_path=ROOT / "scoped_scenarios.json",
        policy_builder=_build_policy,
    )
    path = tmp_path / "episodes.jsonl"
    # The receipt uses only register fields, without the in-memory trajectory payload.
    record: dict[str, Any] = dict(row)
    evidence = {
        key: record[key]
        for key in (
            "scenario_id",
            "scenario_params",
            "algorithm_metadata",
            "effective_physics",
            "metrics",
            "metric_parameters",
            "action_latency",
            "algo",
        )
    }
    path.write_text(json.dumps(evidence) + "\n")
    args = ["check", "--arm", arm, str(path)]
    status = main(args)
    result = capsys.readouterr()
    assert status == 0, result.err
    receipt = json.loads(result.out)
    assert receipt["arm"] == arm
    if arm == "rq3_P0r":
        assert receipt["changes"] == {
            "scenario_params.effective_robot_plant.radius": 1.0,
            "effective_physics.clearance_definition.robot_radius_m": 1.0,
            "effective_physics.release_design_parameters.robot_reverse_speed_cap_m_s": 0.5,
        }
    if arm in {"legacy_plant", "rq3_P0"}:
        evidence["algorithm_metadata"]["planner_speed_profile"] = {"name": None}
        path.write_text(json.dumps(evidence) + "\n")
        assert main(args) == 2
        assert "expected absent" in capsys.readouterr().err
        del evidence["algorithm_metadata"]["planner_speed_profile"]
    evidence["effective_physics"]["clearance_definition"]["robot_radius_m"] = 0.35
    path.write_text(json.dumps(evidence) + "\n")
    assert main(args) == 2
    result = capsys.readouterr()
    assert "F-11: effective_physics.clearance_definition.robot_radius_m mismatch" in result.err
    assert not result.out


def test_malformed_comparison_cannot_issue_receipt(register_inputs, capsys):
    """A comparison must be a mapping of named changes to existing register fields."""
    register_path, episode_path, register = register_inputs
    _write_rows(episode_path, 0.28)
    register["entries"][0]["comparisons"] = ["radius_030"]
    register_path.write_text(yaml.safe_dump(register))
    assert (
        main(["--register", str(register_path), "check", "--arm", "radius_030", str(episode_path)])
        == 2
    )
    result = capsys.readouterr()
    assert "invalid comparisons" in result.err and not result.out
