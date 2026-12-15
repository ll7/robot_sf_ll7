"""Campaign identity follows scientific inputs across execution widths."""

from dataclasses import replace
from pathlib import Path

import pytest

from robot_sf.benchmark.camera_ready import _config
from robot_sf.benchmark.camera_ready._util import _config_hash_payload


@pytest.fixture
def campaign():
    return _config.load_campaign_config(Path("configs/benchmarks/camera_ready_baseline_safe.yaml"))


def test_execution_workers_preserve_both_hashes(campaign):
    changed = _config.with_execution_workers(campaign, 3)
    assert changed.workers == 3
    assert "workers" not in _config_hash_payload(changed)
    assert "workers_override" not in _config_hash_payload(changed)["planners"][0]
    assert changed.source_config_sha256 == campaign.source_config_sha256
    assert _config_hash_payload(changed) == _config_hash_payload(campaign)
    assert _config_hash_payload(replace(changed, horizon=987)) != _config_hash_payload(campaign)


def test_refuse_nonpositive_workers(campaign):
    with pytest.raises(ValueError, match="positive"):
        _config.with_execution_workers(campaign, 0)


def test_refuse_planner_override(campaign):
    planner = replace(campaign.planners[0], workers_override=2)
    with pytest.raises(ValueError, match="planner"):
        _config.with_execution_workers(replace(campaign, planners=[planner]), 3)


def test_manifest_records_pool_for_each_planner(campaign):
    from robot_sf.benchmark.camera_ready._preflight import _build_manifest_planner_entries

    changed = _config.with_execution_workers(campaign, 3)
    entries = _build_manifest_planner_entries(changed, {})
    assert {entry["workers"] for entry in entries} == {3}
