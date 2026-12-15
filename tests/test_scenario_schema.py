"""Verify scenario schema validation and CLI reporting behaviors."""

from __future__ import annotations

import json
from pathlib import Path

import yaml

from robot_sf.benchmark.cli import cli_main
from robot_sf.benchmark.runner import load_scenario_matrix
from robot_sf.benchmark.scenario.scenario_schema import (
    SCHEMA_FILE,
    load_scenario_schema,
    validate_scenario_list,
)


def test_scenario_schema_file_uses_canonical_schemas_directory():
    """Protect the canonical plural schema directory for the scenario matrix schema."""
    assert SCHEMA_FILE.as_posix().endswith("robot_sf/benchmark/schemas/scenarios.schema.json")
    assert SCHEMA_FILE.exists()
    assert not SCHEMA_FILE.parent.with_name("schema").joinpath("scenarios.schema.json").exists()
    assert load_scenario_schema()["$id"] == "https://ll7.github.io/robot_sf/scenarios.schema.json"


def test_legacy_scenario_schema_import_is_identity_preserving():
    """Keep the historical flat module path bound to the canonical scenario module."""
    import robot_sf.benchmark.scenario.scenario_schema as canonical
    import robot_sf.benchmark.scenario_schema as legacy

    assert legacy is canonical
    assert legacy.SCHEMA_FILE == canonical.SCHEMA_FILE


def test_validate_scenario_list_success():
    """Verify valid scenario lists return no schema validation errors to protect schema stability."""
    scenarios = [
        {"id": "s1", "density": "low", "flow": "uni", "obstacle": "open", "repeats": 1},
        {"id": "s2", "density": "med", "flow": "bi", "obstacle": "bottleneck", "repeats": 2},
    ]
    errs = validate_scenario_list(scenarios)
    assert errs == []


def test_release_v0_2_0_matrix_passes_benchmark_schema_validation() -> None:
    """The benchmark admits all 50 release cells with their authored speed overrides."""
    matrix = (
        Path(__file__).resolve().parents[1]
        / "configs/scenarios/classic_interactions_francis2023_release_v0_2_0.yaml"
    )
    scenarios = load_scenario_matrix(matrix)
    assert len(scenarios) == 50
    assert validate_scenario_list(scenarios) == []


def test_validate_scenario_list_errors():
    """Verify schema validation surfaces duplicate IDs and invalid repeats for contract safety."""
    scenarios = [
        {"id": "a", "density": "invalid", "flow": "uni", "obstacle": "open", "repeats": 1},
        {"id": "a", "density": "low", "flow": "bi", "obstacle": "maze", "repeats": 0},
        {"density": "low", "flow": "uni", "obstacle": "open", "repeats": 1},
    ]
    errs = validate_scenario_list(scenarios)
    assert len(errs) >= 3
    # Expect at least one duplicate id and one repeats-related error
    assert any(e.get("error") == "duplicate id" for e in errs)
    assert any("repeats" in e.get("path", "") for e in errs)


def test_cli_validate_config_with_schema(tmp_path: Path, capsys):
    """Ensure validate-config reports errors and summary counts so authors see actionable failures."""
    matrix_path = tmp_path / "matrix.yaml"
    scenarios = [
        {"id": "ok", "density": "low", "flow": "uni", "obstacle": "open", "repeats": 1},
        {"id": "dup", "density": "low", "flow": "uni", "obstacle": "open", "repeats": 1},
        {"id": "dup", "density": "med", "flow": "bi", "obstacle": "open", "repeats": 1},
    ]
    with matrix_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(scenarios, f)

    rc = cli_main(["validate-config", "--matrix", str(matrix_path)])
    out = capsys.readouterr().out
    report = json.loads(out)
    assert rc != 0
    assert report["num_scenarios"] == 3
    assert any(e.get("error") == "duplicate id" for e in report["errors"])
    assert report["source"]["format"] == "list"
    assert report["summary"]["missing"]["metadata"] == 3


def test_cli_validate_config_manifest_source(tmp_path: Path, capsys):
    """Ensure validate-config reports manifest includes to preserve provenance transparency."""
    include_path = tmp_path / "include.yaml"
    include_path.write_text(
        "---\nscenarios:\n  - name: sc_a\n    map_file: map.svg\n    simulation_config:\n      max_episode_steps: 50\n    metadata:\n      archetype: crossing\n      density: low\n",
        encoding="utf-8",
    )
    manifest_path = tmp_path / "manifest.yaml"
    manifest_path.write_text("includes:\n  - include.yaml\n", encoding="utf-8")

    rc = cli_main(["validate-config", "--matrix", str(manifest_path)])
    out = capsys.readouterr().out
    report = json.loads(out)

    assert rc == 0
    assert report["num_scenarios"] == 1
    assert report["source"]["format"] == "manifest"
    assert "include.yaml" in report["source"]["includes"]


def test_cli_validate_config_reports_manifest_schema_version(tmp_path: Path, capsys):
    """Ensure scenario manifests expose supported schema metadata in validation reports."""
    matrix_path = tmp_path / "matrix.yaml"
    matrix_path.write_text(
        "schema_version: robot_sf.scenario_matrix.v1\n"
        "scenarios:\n"
        "  - id: ok\n"
        "    density: low\n"
        "    flow: uni\n"
        "    obstacle: open\n"
        "    repeats: 1\n",
        encoding="utf-8",
    )

    rc = cli_main(["validate-config", "--matrix", str(matrix_path)])
    out = capsys.readouterr().out
    report = json.loads(out)

    assert rc == 0
    assert report["source"]["schema_version"] == "robot_sf.scenario_matrix.v1"
    assert report["errors"] == []


def test_cli_validate_config_rejects_unsupported_manifest_schema_version(tmp_path: Path, capsys):
    """Ensure unsupported scenario manifest versions fail with actionable JSON errors."""
    matrix_path = tmp_path / "matrix.yaml"
    matrix_path.write_text(
        "schema_version: robot_sf.scenario_matrix.v0\n"
        "scenarios:\n"
        "  - id: ok\n"
        "    density: low\n"
        "    flow: uni\n"
        "    obstacle: open\n"
        "    repeats: 1\n",
        encoding="utf-8",
    )

    rc = cli_main(["validate-config", "--matrix", str(matrix_path)])
    out = capsys.readouterr().out
    report = json.loads(out)

    assert rc == 2
    assert report["num_scenarios"] == 1
    assert report["errors"] == [
        {
            "index": None,
            "id": None,
            "error": (
                "unsupported scenario matrix schema_version "
                "'robot_sf.scenario_matrix.v0'; expected 'robot_sf.scenario_matrix.v1'"
            ),
            "path": "/schema_version",
        }
    ]


def test_cli_validate_config_task_bundle_source(capsys):
    """Ensure validate-config reports task-bundle provenance when using bundle:<name>."""
    rc = cli_main(["validate-config", "--matrix", "bundle:sanity-smoke-v1"])
    out = capsys.readouterr().out
    report = json.loads(out)

    assert rc == 0
    assert report["num_scenarios"] == 4
    assert report["source"]["format"] == "task_bundle"
    assert report["source"]["bundle_name"] == "sanity-smoke-v1"
    assert report["source"]["scenario_files"]


def test_cli_preview_scenarios_warn_only(tmp_path: Path, capsys):
    """Ensure preview-scenarios returns warn-only output so plausibility checks stay non-blocking."""
    map_path = tmp_path / "map.svg"
    map_path.write_text("<svg></svg>", encoding="utf-8")
    matrix_path = tmp_path / "matrix.yaml"
    scenarios = [
        {
            "name": "preview_ok",
            "map_file": "map.svg",
            "simulation_config": {"max_episode_steps": 25},
            "metadata": {"archetype": "crossing", "density": "low"},
            "seeds": [1, 2],
        }
    ]
    with matrix_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(scenarios, f)

    rc = cli_main(["preview-scenarios", "--matrix", str(matrix_path)])
    out = capsys.readouterr().out
    report = json.loads(out)

    assert rc == 0
    assert report["policy"] == "warn-only"
    assert report["num_scenarios"] == 1
    assert any(warning.get("path") == "/seeds" for warning in report["warnings"])
