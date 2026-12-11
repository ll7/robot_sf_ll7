"""The register checksum is issued only after every episode value agrees."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
import yaml

from robot_sf.benchmark.identity.foundation_register import (
    FOUNDATION_REGISTER_SOURCE,
    frozen_register_json,
    load_register,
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
