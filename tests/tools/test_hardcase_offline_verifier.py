"""The retained verifier must ignore evidence-review companions."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
FOLLOWUP = ROOT / "docs/context/evidence/hardcase_positive_control/followup"


@pytest.mark.new_feature_no_base(reason="base has no retained raw-row reconstruction tool")
def test_raw_row_reconstruction_requires_private_prefix(tmp_path: Path) -> None:
    """The committed packet alone must not reconstruct private path bytes."""
    result = subprocess.run(
        [
            sys.executable,
            str(FOLLOWUP / "restore_raw_rows.py"),
            "--output",
            str(tmp_path),
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )

    assert result.returncode != 0, "raw rows reconstructed without private input"
    assert "--producer-root-file" in result.stderr
    assert not list(tmp_path.iterdir())


@pytest.mark.new_feature_no_base(reason="base has no hardcase packet verifier")
def test_offline_verifier_ignores_review_sidecar_first(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Filesystem enumeration may return the review before the actual receipt."""
    path = ROOT / "docs/context/evidence/hardcase_positive_control/followup/verify.py"
    spec = importlib.util.spec_from_file_location("hardcase_offline_verifier", path)
    assert spec is not None and spec.loader is not None
    verifier = importlib.util.module_from_spec(spec)
    packet_files_before = {
        item.relative_to(path.parent) for item in path.parent.rglob("*") if item.is_file()
    }
    previous_bytecode_setting = sys.dont_write_bytecode
    try:
        sys.dont_write_bytecode = True
        spec.loader.exec_module(verifier)
    finally:
        sys.dont_write_bytecode = previous_bytecode_setting
    packet_files_after = {
        item.relative_to(path.parent) for item in path.parent.rglob("*") if item.is_file()
    }
    assert packet_files_after == packet_files_before, (
        "verifier import changed immutable packet inventory"
    )
    original_glob = Path.glob

    def review_first(folder: Path, pattern: str):
        return iter(
            sorted(
                original_glob(folder, pattern), key=lambda p: not p.name.endswith(".review.json")
            )
        )

    monkeypatch.setattr(Path, "glob", review_first)
    verifier.main()
    assert "PASS: packet hashes" in capsys.readouterr().out
