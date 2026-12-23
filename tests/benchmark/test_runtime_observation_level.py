"""The recorded observation level matches the perception the runtime applies (F-15).

A SocNav-state planner reads tracked agents. With the visibility model enabled
(occlusion, a range limit or a narrowed field of view) it sees only visible agents,
which is the ``occluded_partial_state`` level, not ``tracked_agents_no_noise``.
"""

from __future__ import annotations

import pytest

from robot_sf.benchmark.algorithm_metadata import enrich_algorithm_metadata
from robot_sf.benchmark.map_runner.map_runner_episode import (
    _finalize_adapter_impact_metadata,
    _finalize_planner_runtime_metadata,
)
from robot_sf.benchmark.observation_levels import (
    observation_level_for_mode,
    runtime_observation_level,
)
from robot_sf.gym_env.unified_config import ObservationVisibilitySettings


def test_default_visibility_model_records_occluded_partial_state():
    """Default settings occlude and limit range: the runtime level is occluded_partial_state."""
    settings = ObservationVisibilitySettings()
    assert runtime_observation_level(None, "socnav_state", settings) == "occluded_partial_state"
    assert (
        runtime_observation_level("tracked_agents_no_noise", "socnav_state", settings)
        == "occluded_partial_state"
    )


@pytest.mark.parametrize(
    "settings",
    [
        ObservationVisibilitySettings(enabled=False),
        ObservationVisibilitySettings(
            static_occlusion=False, dynamic_occlusion=False, max_range_m=None, fov_degrees=360.0
        ),
        None,
    ],
)
def test_full_visibility_keeps_tracked_agents_label(settings):
    """Without occlusion, range or field-of-view limits the label stays as before."""
    assert runtime_observation_level(None, "socnav_state", settings) is None
    assert (
        runtime_observation_level("tracked_agents_no_noise", "socnav_state", settings)
        == "tracked_agents_no_noise"
    )


def test_other_modes_and_levels_are_unchanged():
    """Only the SocNav tracked-agents label is corrected; other levels are kept."""
    settings = ObservationVisibilitySettings()
    assert runtime_observation_level(None, "headed_socnav_state", settings) is None
    assert runtime_observation_level("oracle_full_state", "socnav_state", settings) == (
        "oracle_full_state"
    )
    assert runtime_observation_level("lidar_2d", "sensor_fusion_state", settings) == "lidar_2d"


def test_static_mode_mapping_used_by_the_fairness_table_is_unchanged():
    """fairness_contract.py reads the mode-only mapping; it keeps its tier."""
    assert observation_level_for_mode("socnav_state").key == "tracked_agents_no_noise"


def test_batch_accepts_a_noncanonical_observation_level_spelling(tmp_path, monkeypatch):
    """An accepted upper-case level is canonicalized at preflight and still writes a row."""
    import json
    from pathlib import Path

    from robot_sf.benchmark.map_runner import map_runner
    from robot_sf.benchmark.map_runner.map_runner import run_map_batch

    job_levels = []
    original_build = map_runner._build_worker_fixed_params

    def record_job_level(*args, **kwargs):
        params = original_build(*args, **kwargs)
        job_levels.append(params["observation_level"])
        return params

    monkeypatch.setattr(map_runner, "_build_worker_fixed_params", record_job_level)

    scenario = {
        "name": "observation-level-spelling",
        "map_file": "maps/svg_maps/classic_crossing.svg",
        "simulation_config": {"time_per_step_in_secs": 0.1},
        "seeds": [1001],
    }
    rows = tmp_path / "episodes.jsonl"
    result = run_map_batch(
        [scenario],
        rows,
        "robot_sf/benchmark/schemas/episode.schema.v1.json",
        scenario_path=Path("."),
        horizon=6,
        algo="orca",
        observation_level="TRACKED_AGENTS_NO_NOISE",
        resume=False,
    )
    assert result["written"] == 1, result
    row = json.loads(rows.read_text())
    assert row["algorithm_metadata"]["observation_level"]["key"] == "tracked_agents_no_noise"
    # Preflight hands the canonical spelling on; no later stage sees the raw one.
    assert job_levels == ["tracked_agents_no_noise"]


@pytest.mark.parametrize("step", ["forecast", "adapter impact"])
def test_metadata_written_after_the_run_keep_the_runtime_level(step):
    """Planners with a learned forecast get their metadata twice; the second pass kept the old label."""
    common = {"algo": "prediction_planner", "robot_kinematics": "differential_drive"}
    after = {
        "active_observation_mode": "socnav_state",
        "active_observation_level": "tracked_agents_no_noise",
        "benchmark_track": None,
        "track_schema_version": None,
    }
    metadata = enrich_algorithm_metadata(
        **common,
        metadata={},
        observation_mode="socnav_state",
        observation_level="occluded_partial_state",
    )
    if step == "forecast":
        metadata = _finalize_planner_runtime_metadata(
            metadata, {"foresight_prediction": {"load_status": "loaded"}}, **common, **after
        )
    else:
        metadata["adapter_impact"] = {"requested": True, "native_steps": 1, "adapted_steps": 1}
        metadata = _finalize_adapter_impact_metadata(metadata, **common, **after)
    assert metadata["observation_level"]["key"] == "occluded_partial_state"
    contract = metadata["planner_contract"]["observation_contract"]
    assert contract["observation_level"] == "occluded_partial_state"
