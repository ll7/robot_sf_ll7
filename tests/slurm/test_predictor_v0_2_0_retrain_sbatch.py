"""Contract of the clean-clone Slurm entry point of the 0.2.0 predictor retrain."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

pytestmark = pytest.mark.new_feature_no_base(reason="The parent has no predictor retrain script.")

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "SLURM/predictor_v0_2_0_retrain.sbatch"
SHA = "0" * 40


def _run(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", str(SCRIPT), *args], capture_output=True, text=True, timeout=60, check=False
    )


def test_script_parses() -> None:
    assert shutil.which("bash")
    assert subprocess.run(["bash", "-n", str(SCRIPT)], check=False).returncode == 0


def test_refuses_a_short_commit(tmp_path: Path) -> None:
    result = _run("https://example.invalid/repo.git", "abc123", str(tmp_path / "run"))
    assert result.returncode == 2
    assert "40-hex" in result.stderr
    assert not (tmp_path / "run").exists()


def test_refuses_a_reused_run_directory(tmp_path: Path) -> None:
    run = tmp_path / "run"
    run.mkdir()
    (run / "keep.txt").write_text("earlier run", encoding="utf-8")
    result = _run("https://example.invalid/repo.git", SHA, str(run))
    assert result.returncode == 2
    assert "reuse" in result.stderr
    assert sorted(p.name for p in run.iterdir()) == ["keep.txt"]


def test_refuses_a_master_seed_outside_the_band(tmp_path: Path) -> None:
    result = subprocess.run(
        ["bash", str(SCRIPT), "https://example.invalid/repo.git", SHA, str(tmp_path / "run")],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
        env={"PATH": "/usr/bin:/bin", "MASTER_SEED": "1001"},
    )
    assert result.returncode == 2
    assert "100000-199999" in result.stderr


def test_pins_clones_and_refuses_dirty_trees() -> None:
    text = SCRIPT.read_text(encoding="utf-8")
    for needle in (
        'git clone --quiet --no-checkout -- "$REPO_URL" "$SRC"',
        'git -C "$SRC" checkout --quiet --detach "$PINNED_COMMIT"',
        "git status --porcelain --untracked-files=all",
        "sync --frozen",
        "run_record.json",
        "SHA256SUMS",
        "configs/training/predictive/predictor_v0_2_0_world_residual.yaml",
    ):
        assert needle in text, needle
    assert "git stash" not in text
    assert (ROOT / "configs/training/predictive/predictor_v0_2_0_world_residual.yaml").is_file()
    for step in ("draw-master", "split", "collect", "merge", "train", "evaluate"):
        assert f"{step} " in text or f"{step})" in text, step
