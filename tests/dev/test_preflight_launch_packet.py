"""Tests generic launch-packet preflight helper."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from robot_sf.benchmark.identity.hash_utils import sha256_file as _sha256
from scripts.dev.preflight_launch_packet import _queue_hint, main, preflight_launch_packet


def test_queue_hint_deepcopies_explicit_nested_metadata() -> None:
    """Explicit nested queue hints must not alias the launch-packet payload."""
    payload = {
        "queue_hint": {
            "metadata": {"priority": "low"},
        }
    }

    hint = _queue_hint(payload, issue=7, kind="benchmark")
    hint["metadata"]["priority"] = "high"

    assert payload["queue_hint"]["metadata"]["priority"] == "low"
    assert hint["public_issue"] == "ll7/robot_sf_ll7#7"


def test_preflight_launch_packet_accepts_checked_paths(tmp_path: Path) -> None:
    """A concrete packet with valid paths, SHA, seed, command, and gate is ready."""

    repo = tmp_path
    config = repo / "configs" / "benchmarks" / "example.yaml"
    script = repo / "scripts" / "tools" / "run_example.py"
    packet = repo / "configs" / "benchmarks" / "issue_999_launch_packet.yaml"
    config.parent.mkdir(parents=True)
    script.parent.mkdir(parents=True)
    config.write_text("ok: true\n", encoding="utf-8")
    script.write_text("print('ok')\n", encoding="utf-8")
    packet.write_text(
        yaml.safe_dump(
            {
                "schema_version": "example.v1",
                "issue": 999,
                "claim_gate": {"target_claim": "diagnostic only"},
                "seed_budget": {"primary": {"seed_set": "tiny"}},
                "campaign_config": "configs/benchmarks/example.yaml",
                "campaign_config_sha256": _sha256(config),
                "campaign_command": (
                    "uv run python scripts/tools/run_example.py "
                    "--config configs/benchmarks/example.yaml"
                ),
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    report = preflight_launch_packet(packet, repo_root=repo)

    assert report["ready"] is True
    assert report["issue"] == 999
    assert report["kind"] == "benchmark"
    assert report["queue_hint"]["public_issue"] == "ll7/robot_sf_ll7#999"
    assert report["queue_hint"]["job_class"] == "policy_search_sweep"
    assert report["queue_hint"]["submit_ready"] is False
    assert report["reasons"] == []
    assert any(item["sha256_matches"] is True for item in report["configs"])


@pytest.mark.parametrize(
    ("packet_name", "checksum_field"),
    [
        ("headline_ci_rank_stability_issue_3216_launch_packet.yaml", "runnable_config.seed_sets"),
        (
            "s20_s30_seed_budget_issue_1554_launch_packet.yaml",
            "seed_policy.checksums.configs/benchmarks/dev_seed_sets.yaml",
        ),
    ],
    ids=["issue-3216", "issue-1554"],
)
def test_development_launch_packet_binds_seed_inventory(
    packet_name: str, checksum_field: str
) -> None:
    """The active packets must pin the bytes of their development seed inventory."""
    repo = Path(__file__).resolve().parents[2]
    report = preflight_launch_packet(repo / "configs" / "benchmarks" / packet_name, repo_root=repo)

    checks = [
        (item["path"], item["sha256_matches"])
        for item in report["configs"]
        if item["field"] == checksum_field
    ]
    assert checks == [("configs/benchmarks/dev_seed_sets.yaml", True)], report["reasons"]


def test_preflight_launch_packet_fails_closed_on_placeholder_and_sha_drift(
    tmp_path: Path,
) -> None:
    """Placeholders and checksum drift should make readiness explicit false."""

    repo = tmp_path
    config = repo / "configs" / "training" / "example.yaml"
    packet = repo / "configs" / "training" / "issue_1000_launch_packet.yaml"
    config.parent.mkdir(parents=True)
    config.write_text("changed: true\n", encoding="utf-8")
    packet.write_text(
        yaml.safe_dump(
            {
                "schema_version": "example.v1",
                "issue": 1000,
                "execution_boundary": "launch-packet only",
                "seed_policy": {"seed_set": "<seed-set>"},
                "training_config": "configs/training/example.yaml",
                "training_config_sha256": "0" * 64,
                "validation_command": "uv run python <script>",
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    report = preflight_launch_packet(packet, repo_root=repo)

    assert report["ready"] is False
    assert any("sha256 mismatch" in reason for reason in report["reasons"])
    assert any("placeholder values remain" in reason for reason in report["reasons"])


def test_preflight_launch_packet_rejects_path_escape_with_sha(tmp_path: Path) -> None:
    """Checksum preflight must not hash paths outside the repository root."""

    repo = tmp_path / "repo"
    outside = tmp_path / "outside.txt"
    packet = repo / "configs" / "benchmarks" / "issue_1001_launch_packet.yaml"
    packet.parent.mkdir(parents=True)
    outside.write_text("secret-ish\n", encoding="utf-8")
    packet.write_text(
        yaml.safe_dump(
            {
                "schema_version": "example.v1",
                "issue": 1001,
                "claim_gate": {"target_claim": "none"},
                "campaign_command": "echo no-op",
                "checksums": {"../outside.txt": _sha256(outside)},
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    report = preflight_launch_packet(packet, repo_root=repo)
    checked = report["configs"][0]

    assert report["ready"] is False
    assert checked["sha256_observed"] is None
    assert any("escapes repository root" in reason for reason in report["reasons"])


def test_preflight_launch_packet_strips_command_path_punctuation(tmp_path: Path) -> None:
    """Command token paths may appear in prose with trailing punctuation."""

    repo = tmp_path
    config = repo / "configs" / "training" / "example.yaml"
    packet = repo / "configs" / "training" / "issue_1002_launch_packet.yaml"
    config.parent.mkdir(parents=True)
    config.write_text("ok: true\n", encoding="utf-8")
    packet.write_text(
        yaml.safe_dump(
            {
                "schema_version": "example.v1",
                "issue": 1002,
                "execution_boundary": "launch-packet only",
                "seed_policy": {"seed_set": "tiny"},
                "slurm_command_shape": (
                    "submit configs/training/example.yaml, then write output elsewhere."
                ),
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    report = preflight_launch_packet(packet, repo_root=repo)

    assert report["ready"] is True
    assert any(item["path"] == "configs/training/example.yaml" for item in report["configs"])


def test_preflight_launch_packet_cli_writes_json(tmp_path: Path, capsys) -> None:
    """CLI should emit and optionally write JSON preflight reports."""

    packet = tmp_path / "configs" / "benchmarks" / "issue_5_launch_packet.yaml"
    output = tmp_path / "preflight.json"
    packet.parent.mkdir(parents=True)
    packet.write_text(
        yaml.safe_dump(
            {
                "schema_version": "example.v1",
                "issue": 5,
                "claim_gate": {"target_claim": "none"},
                "campaign_command": "echo no-op",
            }
        ),
        encoding="utf-8",
    )

    rc = main(["--packet", str(packet), "--repo-root", str(tmp_path), "--output", str(output)])
    stdout = json.loads(capsys.readouterr().out)
    written = json.loads(output.read_text(encoding="utf-8"))

    assert rc == 0
    assert stdout["ready"] is True
    assert written["issue"] == 5
