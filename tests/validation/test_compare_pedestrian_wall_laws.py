"""Verify manifest rejection at the wall-law comparison CLI boundary."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from robot_sf.benchmark.seed_bands import DEV_SEEDS
from scripts.validation import compare_pedestrian_wall_laws


@pytest.mark.parametrize(
    ("seed", "message"),
    [
        pytest.param(None, "must be integers", id="null"),
        pytest.param(True, "must be integers", id="boolean"),
        pytest.param([DEV_SEEDS[0]], "must be integers", id="nested-list"),
        pytest.param(str(DEV_SEEDS[0]), "must be integers", id="numeric-string"),
        pytest.param(float(DEV_SEEDS[0]), "must be integers", id="integral-float"),
        pytest.param(max(DEV_SEEDS) + 1, "reserved development band", id="outside-band"),
    ],
)
def test_invalid_development_seed_rejected_before_rng(
    seed: object,
    message: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Reject invalid JSON seed values and out-of-band integers before RNG use."""
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps([seed]))
    receipt = tmp_path / "receipt.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "compare_pedestrian_wall_laws.py",
            "--development-seed-file",
            str(manifest),
            "--output",
            str(receipt),
        ],
    )

    def fail_on_rng(_seed: int) -> None:
        pytest.fail("RNG use preceded manifest rejection")

    monkeypatch.setattr(np.random, "default_rng", fail_on_rng)

    with pytest.raises(SystemExit) as exc_info:
        compare_pedestrian_wall_laws.main()

    assert exc_info.value.code == 2
    assert message in capsys.readouterr().err
    assert not receipt.exists()
