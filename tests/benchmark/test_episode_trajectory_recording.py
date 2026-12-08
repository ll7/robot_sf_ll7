"""Integration coverage for full-episode benchmark recording."""

from __future__ import annotations

import gzip
import hashlib
import json
from typing import TYPE_CHECKING

import pytest

from robot_sf.benchmark.map_runner.map_runner import run_map_batch

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.parametrize("latency_steps", [0, 1])
def test_map_batch_writes_a_compressed_trajectory_and_predicate_columns(
    tmp_path: Path, latency_steps: int
) -> None:
    """The row binds a readable sidecar and distinguishes missing input from absence."""
    scenario = {
        "name": "recorded-crossing",
        "map_file": "maps/svg_maps/classic_crossing.svg",
        "simulation_config": {"max_episode_steps": 3, "action_latency_steps": latency_steps},
        "seeds": [1001],
    }
    rows = tmp_path / "episodes.jsonl"
    result = run_map_batch(
        [scenario],
        rows,
        "robot_sf/benchmark/schemas/episode.schema.v1.json",
        horizon=3,
        resume=False,
        telemetry={"analysis_trace": "gzip"},
    )

    assert result["written"] == 1, result
    row = json.loads(rows.read_text())
    reference = row["episode_trajectory"]
    data = (tmp_path / reference["path"]).read_bytes()
    assert reference["sha256"] == hashlib.sha256(data).hexdigest()
    assert reference["bytes"] == len(data)
    trace = json.loads(gzip.decompress(data))
    assert trace["episode_id"] == row["episode_id"]
    assert len(trace["robot_force_samples"]) == row["steps"]
    assert "robot_force_samples" not in row["algorithm_metadata"]
    assert [step["step"] for step in trace["steps"]] == [0, 1, 2, 3]
    for step in trace["steps"]:
        assert len(step["robot"]["position"]) == len(step["robot"]["velocity"]) == 2
        assert isinstance(step["robot"]["heading"], float)
        assert "pedestrian_groups" in step
        for pedestrian in step["pedestrians"]:
            assert len(pedestrian["position"]) == len(pedestrian["velocity"]) == 2
            assert "heading" in pedestrian
    assert row["trace_failure_oscillatory_local_control"] == "no_predicate_observed"
    assert row["trace_failure_bottleneck_deadlock"] == "not_available"
    assert row["planner_decision_timing"]["count"] == 3
    assert row["planner_decision_timing"]["mean_ms"] > 0
    durations = row["planner_decision_step_durations_ns"]
    assert len(durations) == row["steps"] == 3
    assert all(type(duration) is int and duration >= 0 for duration in durations)
    assert sum(durations) / len(durations) / 1e6 == pytest.approx(
        row["planner_decision_timing"]["mean_ms"]
    )
    assert row["action_latency"]["effective_steps"] == latency_steps
    assert row["action_latency"]["effective_ms"] == pytest.approx(100 * latency_steps)
    assert "analysis_trace" not in row["algorithm_metadata"]
    assert "simulation_step_trace" not in row["algorithm_metadata"]

    resumed = run_map_batch(
        [scenario],
        rows,
        "robot_sf/benchmark/schemas/episode.schema.v1.json",
        horizon=3,
        telemetry={"analysis_trace": "gzip"},
    )
    assert resumed["written"] == 0
    assert len(rows.read_text().splitlines()) == 1
    assert len(list(tmp_path.glob("*.trajectories/*.json.gz"))) == 1
