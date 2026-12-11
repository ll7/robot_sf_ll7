"""The RQ3 bootstrap seed comes from the seed-set file, never from the command line.

RQ3 amendment 4 registers the first declared evaluation seed as the generator seed of the
seed-block bootstrap. The analyzer reads that seed itself from ``--seed-set-file`` (the YAML
format of the campaign analysis), so the value appears neither in a process list nor in the
public ``rq3_analysis.json``; the public file records a label and the seed list's SHA-256.
``--bootstrap-seed`` stays for development seeds. Fixtures are synthetic: the "sealed" set
below is made-up seeds in a temporary file.
"""

from __future__ import annotations

import json
import re
from typing import TYPE_CHECKING

import pytest
import yaml

from robot_sf.benchmark import rq3_v0_2_0_analysis as rq3
from robot_sf.benchmark.camera_ready._util import _sha256_payload
from tests.benchmark.test_rq3_v0_2_0_analysis import (
    C_STD,
    ROOT,
    _seed_noise,
    write_inputs,
)

if TYPE_CHECKING:
    from pathlib import Path

# Synthetic stand-in for a sealed evaluation set: deliberately unsorted, first value distinctive.
SECRET_SEEDS = (90417, 90003, 90211, 90088, 90350)
SET_NAME = rq3.EVALUATION_SEED_SET


def _seed_file(root: Path, seeds: tuple[int, ...] = SECRET_SEEDS, name: str = SET_NAME) -> Path:
    path = root / "seed_sets.yaml"
    path.write_text(yaml.safe_dump({name: list(seeds), "other": [1, 2]}), encoding="utf-8")
    return path


def _inputs(tmp_path: Path) -> tuple[Path, Path]:
    data = tmp_path / "data"
    data.mkdir()
    return write_inputs(data, _seed_noise, seeds=SECRET_SEEDS), _seed_file(tmp_path)


def _no_secret(text: str) -> bool:
    return not re.search(r"\b(" + "|".join(map(str, SECRET_SEEDS)) + r")\b", text)


def test_default_set_name_matches_the_rq3_campaign_config() -> None:
    """The default ``--seed-set`` is the named set the RQ3 campaign files run on."""
    config = yaml.safe_load(
        (
            ROOT / "configs/benchmarks/"
            "paper_experiment_matrix_v2_h600_s30_benchmark_data_v0_2_0_rq3_P1.yaml"
        ).read_text(encoding="utf-8")
    )
    assert config["seed_policy"]["seed_set"] == rq3.EVALUATION_SEED_SET


def test_seed_file_value_never_reaches_public_outputs(tmp_path: Path) -> None:
    """Public JSON and Markdown carry the label and digest, not the first seed's value."""
    manifest, seed_file = _inputs(tmp_path)
    out = tmp_path / "out"
    code = rq3.main(
        ["--arms-manifest", str(manifest), "--output-dir", str(out)]
        + ["--seed-set-file", str(seed_file)]
    )
    assert code == 0
    for name in ("rq3_analysis.json", "rq3_summary.md"):
        assert _no_secret((out / name).read_text(encoding="utf-8")), name
    stats = json.loads((out / "rq3_analysis.json").read_text())["statistics"]
    assert stats["bootstrap_seed"] == "first_declared_evaluation_seed"
    assert stats["seed_set"] == SET_NAME
    assert stats["seed_set_sha256"] == _sha256_payload(list(SECRET_SEEDS))
    assert "amendment 4" in stats["bootstrap_seed_source"]
    private = json.loads((tmp_path / "out_private" / rq3.PRIVATE_SELECTION_FILE).read_text())
    assert private["bootstrap_seed"] == SECRET_SEEDS[0]


def test_seed_file_gives_the_same_numbers_as_the_value(tmp_path: Path) -> None:
    """Reading the first declared seed equals passing it directly; only provenance differs."""
    manifest, seed_file = _inputs(tmp_path)
    by_file, private_file = rq3.analyze_with_private(
        manifest, repo_root=ROOT, seed_set_file=seed_file
    )
    by_value, private_value = rq3.analyze_with_private(
        manifest, repo_root=ROOT, bootstrap_seed=SECRET_SEEDS[0]
    )
    stat_keys = {"bootstrap_seed", "bootstrap_seed_source", "seed_set", "seed_set_sha256"}
    for result in (by_file, by_value):
        for key in stat_keys:
            result["statistics"].pop(key, None)
    assert by_file == by_value
    assert private_file == private_value
    assert by_file["controllers"][C_STD]  # a real analysis, not two empty payloads


def test_both_seed_sources_refused(tmp_path: Path) -> None:
    """Passing the value and the file together is ambiguous and refused (exit 2)."""
    manifest, seed_file = _inputs(tmp_path)
    out = tmp_path / "out"
    code = rq3.main(
        ["--arms-manifest", str(manifest), "--output-dir", str(out)]
        + ["--seed-set-file", str(seed_file), "--bootstrap-seed", "1001"]
    )
    assert code == 2
    refusal = (out / "refusal.json").read_text()
    assert json.loads(refusal)["blockers"][0]["code"] == "ambiguous_bootstrap_seed"
    assert not (out / "rq3_analysis.json").exists()
    with pytest.raises(rq3.RQ3AnalysisRefused):
        rq3.analyze(manifest, repo_root=ROOT, bootstrap_seed=1001, seed_set_file=seed_file)


def test_no_seed_source_refused(tmp_path: Path) -> None:
    """Without either source there is no registered generator seed: refused."""
    manifest, _ = _inputs(tmp_path)
    with pytest.raises(rq3.RQ3AnalysisRefused) as info:
        rq3.analyze(manifest, repo_root=ROOT)
    assert {b["code"] for b in info.value.blockers} == {"missing_bootstrap_seed"}


@pytest.mark.parametrize(
    ("content", "code"),
    [
        ({"other": [1, 2]}, "missing_seed_list"),
        ({SET_NAME: []}, "missing_seed_list"),
        ({SET_NAME: list(SECRET_SEEDS[:-1])}, "seed_set_mismatch"),
    ],
)
def test_bad_seed_file_refused_without_values(tmp_path: Path, content, code) -> None:
    """A missing, empty or foreign seed list refuses; the refusal names no seed value."""
    manifest, seed_file = _inputs(tmp_path)
    seed_file.write_text(yaml.safe_dump(content), encoding="utf-8")
    with pytest.raises(rq3.RQ3AnalysisRefused) as info:
        rq3.analyze(manifest, repo_root=ROOT, seed_set_file=seed_file)
    assert {b["code"] for b in info.value.blockers} == {code}
    assert _no_secret(json.dumps(info.value.blockers) + str(info.value))


def test_development_seed_value_still_recorded(tmp_path: Path) -> None:
    """``--bootstrap-seed`` keeps working for development seeds and records the value."""
    manifest, _ = _inputs(tmp_path)
    stats = rq3.analyze(manifest, repo_root=ROOT, bootstrap_seed=1001)["statistics"]
    assert stats["bootstrap_seed"] == 1001
    assert "development" in stats["bootstrap_seed_source"]
    assert "seed_set_sha256" not in stats
