"""Check the execution record written by the public campaign CLI."""

import json
import os

from scripts.tools.run_camera_ready_benchmark import main


def test_preflight_execution_record(tmp_path):
    cfg = "configs/benchmarks/camera_ready_baseline_safe.yaml"
    records = []
    for label, args in (("default", []), ("override", ["--workers", "3"])):
        root = tmp_path / label
        assert (
            main(["--mode", "preflight", "--config", str(cfg), "--output-root", str(root), *args])
            == 0
        )
        records.append(json.loads(next(root.rglob("validate_config.json")).read_text()))
    default, override = records
    assert default["config_sha256"] == override["config_sha256"]
    assert (default["workers"], default["workers_source"]) == (2, "config")
    assert (override["workers"], override["workers_source"]) == (3, "override")
    assert override["cpus_available"] == (
        len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    )


def test_invalid_worker_argument(capsys):
    import pytest

    with pytest.raises(SystemExit) as exc:
        main(["--config", "configs/benchmarks/camera_ready_baseline_safe.yaml", "--workers", "0"])
    assert exc.value.code == 2
    assert "positive integer" in capsys.readouterr().err
