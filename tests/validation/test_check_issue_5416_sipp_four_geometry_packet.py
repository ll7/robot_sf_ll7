"""Contract tests for the issue #5416 four-geometry SIPP packet."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.validation import check_issue_5416_sipp_four_geometry_packet as checker

REPO_ROOT = Path(__file__).resolve().parents[2]
PACKET = REPO_ROOT / "configs/benchmarks/issue_5416_sipp_four_geometry_preregistration.yaml"


def test_packet_accepts_certified_geometry_and_preserves_roster() -> None:
    """Static certification admits all four rows while execution stays disabled."""
    result = checker.validate_packet(checker.load_packet(PACKET))

    assert result["status"] == "ready", result["blocked_rows"]
    assert result["planner_count"] == 5
    assert result["scenario_count"] == 4
    assert result["blocked_rows"] == []
    assert result["campaign_execution_allowed"] is False
    assert [row["scenario_id"] for row in result["certification"]] == [
        "classic_head_on_corridor_low",
        "classic_doorway_low",
        "classic_station_platform_medium",
        "classic_merging_low",
    ]


def test_packet_retains_current_geometry_classifications() -> None:
    """The foundation footprint and continuous search admit the doorway and station."""
    result = checker.validate_packet(checker.load_packet(PACKET))
    doorway = next(
        row for row in result["certification"] if row["scenario_id"] == "classic_doorway_low"
    )

    assert doorway["classification"] == "hard_but_solvable"
    assert doorway["benchmark_eligibility"] == "eligible"
    assert doorway["gate"] == "pass"
    station = next(
        row
        for row in result["certification"]
        if row["scenario_id"] == "classic_station_platform_medium"
    )
    assert station["classification"] in {"valid", "hard_but_solvable", "knife_edge"}
    assert station["benchmark_eligibility"] in {"eligible", "stress_only"}
    assert station["gate"] == "pass"


def test_packet_rejects_transient_routing_state() -> None:
    """Tracked preregistration must not carry queue or host routing state."""
    packet = checker.load_packet(PACKET)
    packet["target_host"] = "imech156-u"

    with pytest.raises(checker.PacketError, match="transient routing state"):
        checker.validate_packet(packet)


def test_packet_rejects_non_mapping_scenario_row() -> None:
    """Malformed selected rows fail through the packet error contract."""
    packet = checker.load_packet(PACKET)
    packet["scenario_contract"]["selected_rows"][0] = None

    with pytest.raises(checker.PacketError, match=r"selected_rows\[0\] must be a mapping"):
        checker.validate_packet(packet)


def test_packet_requires_all_five_result_seeds() -> None:
    """The paired diagnostic seed budget cannot silently shrink."""
    packet = checker.load_packet(PACKET)
    packet["scenario_contract"]["result_producing_seeds"] = [111]

    with pytest.raises(checker.PacketError, match="seed set mismatch"):
        checker.validate_packet(packet)


def test_packet_rejects_outcome_name_drift() -> None:
    """The preregistration keeps the primary outcome order and names stable."""
    packet = checker.load_packet(PACKET)
    packet["outcomes"]["primary_in_order"][0] = "unregistered_outcome"

    with pytest.raises(checker.PacketError, match="primary outcome order mismatch"):
        checker.validate_packet(packet)


def test_packet_rejects_excluded_geometry(monkeypatch) -> None:
    """An excluded certificate blocks the campaign gate and remains machine-visible."""

    def fake_certify(path, *, scenario_id=None):
        return [object()]

    def fake_to_dict(_certificate):
        return {
            "benchmark_eligibility": "excluded",
            "classification": "geometrically_infeasible",
            "reasons": ["test_exclusion"],
            "route_certificates": [{}],
        }

    monkeypatch.setattr(checker, "certify_scenario_file", fake_certify)
    monkeypatch.setattr(checker, "certificate_to_dict", fake_to_dict)

    result = checker.validate_packet(checker.load_packet(PACKET))
    assert result["status"] == "blocked"
    assert result["blocked_rows"] == [
        "classic_head_on_corridor_low",
        "classic_doorway_low",
        "classic_station_platform_medium",
        "classic_merging_low",
    ]


def test_metadata_only_mode_skips_geometry_certification(monkeypatch) -> None:
    """Metadata-only validation must not invoke the geometry certifier."""

    def fail_certify(*_args, **_kwargs):
        raise AssertionError("geometry certification must not run in metadata-only mode")

    monkeypatch.setattr(checker, "certify_scenario_file", fail_certify)

    result = checker.validate_packet(checker.load_packet(PACKET), certify_geometry=False)

    assert result["status"] == "metadata_only"
    assert result["geometry_certified"] is False
    assert result["blocked_rows"] == []
    assert result["scenario_count"] == 4
    assert all(row["gate"] == "metadata_only" for row in result["certification"])
    assert all(row["benchmark_eligibility"] == "not_certified" for row in result["certification"])


def test_missing_source_preflights_before_certification(monkeypatch) -> None:
    """A missing scenario source fails closed before geometry certification runs."""

    def fail_certify(*_args, **_kwargs):
        raise AssertionError("preflight must fail before geometry certification runs")

    monkeypatch.setattr(checker, "certify_scenario_file", fail_certify)

    packet = checker.load_packet(PACKET)
    packet["scenario_contract"]["selected_rows"][0]["source_path"] = (
        "configs/scenarios/archetypes/does_not_exist.yaml"
    )

    with pytest.raises(checker.PacketError, match="source missing"):
        checker.validate_packet(packet)


def test_metadata_only_reports_missing_source(monkeypatch) -> None:
    """Metadata-only mode still fails closed on a missing source path."""

    def fail_certify(*_args, **_kwargs):
        raise AssertionError("geometry certification must not run in metadata-only mode")

    monkeypatch.setattr(checker, "certify_scenario_file", fail_certify)

    packet = checker.load_packet(PACKET)
    packet["scenario_contract"]["selected_rows"][0]["source_path"] = (
        "configs/scenarios/archetypes/does_not_exist.yaml"
    )

    with pytest.raises(checker.PacketError, match="source missing"):
        checker.validate_packet(packet, certify_geometry=False)


def test_cli_metadata_only_returns_success_without_geometry_logs(capsys) -> None:
    """The --metadata-only CLI path exits 0 and emits the metadata_only status."""
    exit_code = checker.main(["--metadata-only", "--json"])
    assert exit_code == 0
    payload = json.loads(capsys.readouterr().out.strip())
    assert payload["status"] == "metadata_only"
    assert payload["geometry_certified"] is False
