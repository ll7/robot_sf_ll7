"""Check historical schedules, row fields and episode identity against the main oracle."""

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from robot_sf.benchmark.camera_ready._config import _load_campaign_scenarios, load_campaign_config
from robot_sf.benchmark.map_runner.map_runner_episode import run_map_episode
from robot_sf.benchmark.map_runner.map_runner_identity import compute_map_episode_id
from robot_sf.benchmark.utils import _config_hash

ROOT = Path(__file__).resolve().parents[2]
ORACLE = json.loads(
    (ROOT / "tests/benchmark/fixtures/scheduled_campaign_main_93ba0d75.json").read_text()
)


def _historical_scenarios(protocol):
    cfg = load_campaign_config(ROOT / ORACLE["config"], repository_root=ROOT)
    cfg = replace(
        cfg,
        protocol_version=protocol,
        seed_policy=replace(cfg.seed_policy, mode="fixed-list", seeds=(1001,)),
    )
    return cfg, _load_campaign_scenarios(cfg, ROOT)


@pytest.mark.parametrize("protocol", [None, "0.0.7"])
def test_historical_schedule_preserves_all_main_scenario_bytes(protocol):
    """Preserve the main oracle while independently checking D-085 metadata changes."""
    _, scenarios = _historical_scenarios(protocol)
    overtaking = next(s for s in scenarios if s["name"] == "francis2023_pedestrian_overtaking")
    plausibility = overtaking["metadata"]["plausibility"]
    assert "D-085" in plausibility["notes"]
    assert plausibility["metrics"] is None
    assert plausibility["metrics_updated_on"] is None
    # D-085 intentionally replaces metadata; compare all other loaded bytes with
    # the immutable main oracle using its original source_revision metadata.
    plausibility.update(
        notes=None,
        metrics={
            "min_distance": 2.2223542321899186,
            "mean_distance": 8.737510755793421,
            "robot_ped_within_5m_frac": 0.28587024062018307,
            "ped_force_mean": 0.24676126309566468,
            "force_q95": 1.208259633473192,
        },
        metrics_updated_on="2026-01-30T14:19:28.225110+01:00",
    )
    assert len(scenarios) == ORACLE["scenario_count"] == 48
    scenario = next(s for s in scenarios if s["name"] == "francis2023_blind_corner")
    assert scenario["metadata"]["scenario_horizon"] == {
        "source": "configs/policy_search/scenario_horizons_h500.yaml",
        "recommended_horizon_steps": 316,
        "status": "recommended",
        "bucket": "long",
    }
    # The immutable oracle predates 0.1.0 group authoring.
    for row in scenarios:
        for ped in row.get("single_pedestrians", []):
            ped.pop("initial_group_id", None)
            ped.pop("join_radius_m", None)
    canonical = json.dumps(scenarios, sort_keys=True, separators=(",", ":")).encode()
    assert hashlib.sha256(canonical).hexdigest() == ORACLE["scenarios_sha256"]


@pytest.mark.slow
@pytest.mark.parametrize("protocol", [None, "0.0.7"])
@pytest.mark.parametrize("name", ["francis2023_blind_corner", "classic_cross_trap_low"])
def test_historical_scheduled_episode_matches_main_row_contract(protocol, name):
    """Retain the historical schedule and distinguish newly produced observation identities."""
    from robot_sf.benchmark.map_runner.map_runner import _build_policy

    cfg, scenarios = _historical_scenarios(protocol)
    scenario = next(s for s in scenarios if s["name"] == name)
    assert scenario["seeds"] == [1001]
    scenario = dict(
        scenario, robot_config={**scenario.get("robot_config", {}), "legacy_release_0_0_8": True}
    )

    def stationary(algo, config, **kwargs):
        return lambda obs: np.zeros(2), {"algorithm": algo, "config": config}

    row = run_map_episode(
        scenario,
        1001,
        horizon=None,
        dt=cfg.dt,
        algo="goal",
        record_forces=True,
        snqi_weights=None,
        snqi_baseline=None,
        scenario_path=ROOT / "scoped_scenarios.json",
        policy_builder=_build_policy if name == "francis2023_blind_corner" else stationary,
    )
    expected = ORACLE["rows"][name]
    # Check the real stop first so the timeout case exposes the label regression.
    assert row["steps"] == expected["steps"]
    assert row["termination_reason"] == expected["termination_reason"]
    # The current row adds reasons for distances that the old encoder represented as infinity.
    additive_fields = [
        "metric_schema_version",
        "effective_physics",
        "release_design_parameters",
        "nonfinite_values",
    ]
    assert row["metrics"]["min_separation_corrupted_m"] is None
    assert row["algorithm_metadata"]["tracking_precision"]["min_separation_corrupted_m"] is None
    assert row["nonfinite_values"] == {
        "/metrics/min_separation_corrupted_m": "tracking_disabled_no_samples",
        "/algorithm_metadata/tracking_precision/min_separation_corrupted_m": (
            "tracking_disabled_no_samples"
        ),
    }
    json.dumps(row, allow_nan=False)
    if "first_pedestrian_contact" in row:
        assert row["outcome"]["collision_event"] is True
        additive_fields.append("first_pedestrian_contact")
    assert sorted(row) == sorted([*expected["row_fields"], *additive_fields])
    from robot_sf.benchmark.effective_physics import validate_effective_physics

    validate_effective_physics(row["effective_physics"])
    assert row["release_design_parameters"] == row["effective_physics"]["release_design_parameters"]
    assert row["metric_schema_version"] == "robot-sf-metrics.v2"
    current_params = row["scenario_params"]
    assert row["config_hash"] == _config_hash(current_params)
    assert row["episode_id"] == compute_map_episode_id(current_params, 1001)
    assert row["episode_id"] != expected["episode_id"]
    legacy_params = dict(current_params)
    assert legacy_params.pop("effective_robot_plant")["radius"] == 1.0
    legacy_params["robot_config"] = dict(legacy_params["robot_config"])
    assert legacy_params["robot_config"].pop("legacy_release_0_0_8") is True
    visibility = legacy_params.pop("observation_visibility_effective")
    assert visibility == row["algorithm_metadata"]["observation_digest"]["visibility"]
    assert visibility["enabled"] is True
    assert "run_horizon" not in legacy_params
    assert json.dumps(legacy_params, sort_keys=True) == json.dumps(
        expected["scenario_params"], sort_keys=True
    )
    assert _config_hash(legacy_params) == expected["config_hash"]
    assert compute_map_episode_id(legacy_params, 1001) == expected["episode_id"]
