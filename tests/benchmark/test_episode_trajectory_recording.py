"""Integration coverage for full-episode benchmark recording."""

from __future__ import annotations

import gzip
import hashlib
import json
import math
from itertools import pairwise
from pathlib import Path

import pytest

from robot_sf.benchmark.analysis_trace import _action_control_values, canonical_json
from robot_sf.benchmark.map_runner import map_runner
from robot_sf.benchmark.map_runner.map_runner import run_map_batch
from robot_sf.benchmark.map_runner.map_runner_batch_plan import build_seed_jobs
from robot_sf.benchmark.map_runner.map_runner_episode import _make_collision_event_context
from robot_sf.benchmark.paired_effect_metric_contract import evaluate_paired_effect_metric_fields
from robot_sf.common.robot_defaults import DEFAULT_ROBOT_RADIUS
from robot_sf.robot.differential_drive import DifferentialDriveSettings
from robot_sf.training.scenario_loader import build_robot_config_from_scenario, load_scenarios


@pytest.mark.parametrize(
    "manifest_name",
    ["foundation_recording_dev_v1.yaml", "foundation_recording_latency_one_step_v1.yaml"],
)
def test_foundation_profiles_dispatch_default_development_seeds(manifest_name: str) -> None:
    """Both profiles schedule the shared development seeds with the runtime guard active."""
    manifest = Path("configs/scenarios/sets") / manifest_name
    jobs = build_seed_jobs(load_scenarios(manifest), suite_seeds={}, suite_key="francis2023")

    assert sorted((scenario["name"], seed) for scenario, seed in jobs) == [
        (name, seed)
        for name in (
            "classic_bottleneck_low",
            "classic_group_crossing_low",
            "classic_head_on_corridor_low",
        )
        for seed in range(1001, 1006)
    ]


@pytest.mark.parametrize(
    ("manifest_name", "latency_steps"),
    [
        ("foundation_recording_dev_v1.yaml", 0),
        ("foundation_recording_latency_one_step_v1.yaml", 1),
    ],
)
def test_foundation_profiles_bind_contact_mass_independently_of_envelope(
    manifest_name: str, latency_steps: int
) -> None:
    """The real Foundation manifests declare mass and resolve the existing collision radius."""
    manifest = Path("configs/scenarios/sets") / manifest_name
    scenarios = load_scenarios(manifest)
    assert len(scenarios) == 3
    for scenario in scenarios:
        assert scenario.get("robot_mass_kg") == 18.0
        config = build_robot_config_from_scenario(scenario, scenario_path=manifest)
        context = _make_collision_event_context(config, None, scenario)
        assert context.robot_mass_kg == 18.0
        assert context.robot_radius == DEFAULT_ROBOT_RADIUS
        assert config.sim_config.action_latency_steps == latency_steps


@pytest.mark.parametrize("record_simulation_step_trace", [False, True])
def test_gzip_recording_preserves_timeout_projection_and_metric_replay(
    tmp_path: Path, record_simulation_step_trace: bool
) -> None:
    """Gzip preserves the timeout projection in both native trace modes."""
    manifest = Path("configs/scenarios/sets/foundation_recording_dev_v1.yaml")
    scenarios = load_scenarios(manifest)
    by_mode = {}
    for mode in ("off", "gzip"):
        path = tmp_path / f"{mode}.jsonl"
        result = run_map_batch(
            [
                {**scenario, "seeds": [1001], "telemetry": {"analysis_trace": mode}}
                for scenario in scenarios
            ],
            path,
            "robot_sf/benchmark/schemas/episode.schema.v1.json",
            scenario_path=manifest,
            horizon=3,
            record_simulation_step_trace=record_simulation_step_trace,
            resume=False,
        )
        assert result["written"] == len(scenarios), result
        by_mode[mode] = [json.loads(line) for line in path.read_text().splitlines()]

    fields = ("outcome", "termination_reason", "metrics", "event_ledger")
    for baseline, recorded in zip(by_mode["off"], by_mode["gzip"], strict=True):
        assert baseline["scenario_id"] == recorded["scenario_id"]
        assert baseline["outcome"]["timeout_event"] is True
        assert "episode_trajectory" in recorded
        assert canonical_json({key: baseline[key] for key in fields}) == canonical_json(
            {key: recorded[key] for key in fields}
        )
        metric_values = recorded["metrics"]["metric_values"]
        if record_simulation_step_trace:
            replay = evaluate_paired_effect_metric_fields(recorded)
            assert replay["fields"]["progress_at_timeout"]["status"] == "available", replay
            assert (
                replay["metric_values"]["progress_at_timeout"]
                == metric_values["progress_at_timeout"]
            )
        else:
            assert "progress_at_timeout" not in metric_values


@pytest.mark.parametrize("latency_steps", [0, 1])
def test_recorded_controls_separate_plant_velocity_from_environment_action(
    tmp_path: Path, latency_steps: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The gzip sidecar distinguishes commanded speed, actual speed and acceleration."""
    scenario = {
        "name": "recorded-controls",
        "map_file": "maps/svg_maps/classic_crossing.svg",
        "simulation_config": {"time_per_step_in_secs": 0.1, "action_latency_steps": latency_steps},
        "robot_config": {"max_linear_speed": 0.25, "max_angular_speed": 1.0},
        "seeds": [1001],
    }
    drive = build_robot_config_from_scenario(scenario, scenario_path=Path(".")).robot_config
    assert isinstance(drive, DifferentialDriveSettings)
    command = (drive.max_linear_speed, drive.max_angular_speed)
    monkeypatch.setattr(map_runner, "_goal_policy", lambda obs, *, max_speed: command)
    rows = tmp_path / "episodes.jsonl"
    result = run_map_batch(
        [scenario],
        rows,
        "robot_sf/benchmark/schemas/episode.schema.v1.json",
        horizon=6,
        resume=False,
        telemetry={"analysis_trace": "gzip"},
    )

    assert result["written"] == 1, result
    row = json.loads(rows.read_text())
    with gzip.open(tmp_path / row["episode_trajectory"]["path"]) as sidecar:
        trace = json.load(sidecar)
    assert trace["schema_version"] == "episode-trajectory.v1"
    assert trace["steps"][0]["controls"] == {"requested": None, "applied": None}
    controls = [step["controls"] for step in trace["steps"][1:]]
    assert len(controls) == 6
    for frame in controls:
        assert abs(frame["applied"]["linear_m_s"]) <= drive.max_linear_speed
        assert abs(frame["applied"]["turn_rate_rad_s"]) <= drive.max_angular_speed
        assert frame["requested"] == {"linear_m_s": command[0], "turn_rate_rad_s": command[1]}

    first = controls[0]
    assert first["applied"] == pytest.approx(
        {
            "linear_m_s": 0.0 if latency_steps else drive.max_linear_accel * trace["dt"],
            "turn_rate_rad_s": 0.0 if latency_steps else drive.max_angular_accel * trace["dt"],
        }
    )
    assert first["environment_action"]["linear_velocity"] == pytest.approx(command[0] / trace["dt"])
    assert first["environment_action"]["angular_velocity"] == pytest.approx(
        command[1] / trace["dt"]
    )
    assert controls[-1]["applied"]["linear_m_s"] == pytest.approx(drive.max_linear_speed)
    assert controls[-1]["environment_action"]["linear_velocity"] == pytest.approx(0.0)


def test_requested_control_values_accept_v_and_omega() -> None:
    """The analysis trace reads both components of a v/omega request."""
    assert _action_control_values({"v": 0.25, "omega": -0.5}) == (0.25, -0.5)


@pytest.mark.parametrize("latency_steps", [0, 1])
def test_map_batch_writes_a_compressed_trajectory_and_predicate_columns(
    tmp_path: Path, latency_steps: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The row binds a readable sidecar and distinguishes missing input from absence."""
    scenario = {
        "name": "recorded-crossing",
        "map_file": "maps/svg_maps/classic_crossing.svg",
        "simulation_config": {"max_episode_steps": 3, "action_latency_steps": latency_steps},
        "robot_config": {"radius": 0.62},
        "seeds": [1001],
    }
    rows = tmp_path / "episodes.jsonl"
    original_writer = map_runner._write_validated_to_handle

    def verify_worker_sidecar(handle, schema, record):
        assert "_episode_trajectory_payload" not in record
        assert (tmp_path / record["episode_trajectory"]["path"]).is_file()
        original_writer(handle, schema, record)

    monkeypatch.setattr(map_runner, "_write_validated_to_handle", verify_worker_sidecar)
    result = run_map_batch(
        [scenario],
        rows,
        "robot_sf/benchmark/schemas/episode.schema.v1.json",
        horizon=3,
        workers=2,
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
    assert trace["actor_geometry"]["robot_radius_m"] == 0.62
    assert len(trace["robot_force_samples"]) == row["steps"]
    assert "robot_force_samples" not in row["algorithm_metadata"]
    assert [step["step"] for step in trace["steps"]] == [0, 1, 2, 3]
    for step in trace["steps"]:
        assert len(step["robot"]["position"]) == len(step["robot"]["velocity"]) == 2
        assert step["robot"]["radius_m"] == 0.62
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

    with rows.open("ab") as handle:
        handle.write(b'{"episode_id": "interrupted')
    resumed = run_map_batch(
        [scenario],
        rows,
        "robot_sf/benchmark/schemas/episode.schema.v1.json",
        horizon=3,
        telemetry={"analysis_trace": "gzip"},
    )
    assert resumed["written"] == 0
    assert json.loads(rows.read_text()) == row
    assert len(list(tmp_path.glob("*.trajectories/*.json.gz"))) == 1


def test_trajectory_counts_every_return_to_the_route_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A row that is set back to its route start is a new person, so its track must break there."""
    manifest = Path("configs/scenarios/classic_interactions_francis2023_release_v0_2_0.yaml")
    scenario = next(
        s for s in load_scenarios(manifest) if s["name"] == "classic_group_crossing_medium"
    )
    monkeypatch.setattr(map_runner, "_goal_policy", lambda obs, *, max_speed: (0.0, 0.0))
    rows = tmp_path / "episodes.jsonl"
    result = run_map_batch(
        [{**scenario, "seeds": [1001]}],
        rows,
        "robot_sf/benchmark/schemas/episode.schema.v1.json",
        scenario_path=manifest,
        horizon=60,
        resume=False,
        telemetry={"analysis_trace": "gzip"},
    )

    assert result["written"] == 1, result
    row = json.loads(rows.read_text())
    with gzip.open(tmp_path / row["episode_trajectory"]["path"]) as sidecar:
        steps = json.load(sidecar)["steps"]
    assert {person["route_restarts"] for person in steps[0]["pedestrians"]} == {0}
    jumps = set()
    restarts = set()
    for before, after in pairwise(steps):
        for old, new in zip(before["pedestrians"], after["pedestrians"], strict=True):
            assert old["id"] == new["id"]
            if math.dist(old["position"], new["position"]) > 1.0:
                jumps.add((after["step"], new["id"]))
            if new["route_restarts"] != old["route_restarts"]:
                assert new["route_restarts"] == old["route_restarts"] + 1
                restarts.add((after["step"], new["id"]))
    assert restarts
    assert jumps == restarts


@pytest.mark.parametrize(
    ("manifest_name", "latency_steps"),
    [
        ("foundation_recording_dev_v1.yaml", 0),
        ("foundation_recording_latency_one_step_v1.yaml", 1),
    ],
)
def test_environment_action_carries_acceleration_kind_and_units(
    tmp_path: Path, manifest_name: str, latency_steps: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A fixed request on classic_bottleneck_low is recorded as a labelled acceleration.

    With one-step latency the env queues the (v, omega) setpoint; the sidecar must
    still record the acceleration request and say so, never the setpoint itself.
    """
    manifest = Path("configs/scenarios/sets") / manifest_name
    scenario = next(
        item for item in load_scenarios(manifest) if item["name"] == "classic_bottleneck_low"
    )
    command = (0.25, 0.5)
    monkeypatch.setattr(map_runner, "_goal_policy", lambda obs, *, max_speed: command)
    rows = tmp_path / "episodes.jsonl"
    result = run_map_batch(
        [{**scenario, "seeds": [1001], "telemetry": {"analysis_trace": "gzip"}}],
        rows,
        "robot_sf/benchmark/schemas/episode.schema.v1.json",
        scenario_path=manifest,
        horizon=3,
        algo="goal",
        resume=False,
    )

    assert result["written"] == 1, result
    row = json.loads(rows.read_text())
    with gzip.open(tmp_path / row["episode_trajectory"]["path"]) as sidecar:
        trace = json.load(sidecar)
    assert trace["schema_version"] == "episode-trajectory.v1"
    first = trace["steps"][1]["controls"]["environment_action"]
    assert first["linear_velocity"] == pytest.approx(command[0] / trace["dt"]), latency_steps
    assert first["angular_velocity"] == pytest.approx(command[1] / trace["dt"]), latency_steps
    assert set(first) == {"linear_velocity", "angular_velocity", "kind", "units"}
    for step in trace["steps"][1:]:
        action = step["controls"]["environment_action"]
        assert action["kind"] == "acceleration"
        assert action["units"] == {"linear_velocity": "m/s^2", "angular_velocity": "rad/s^2"}


@pytest.mark.parametrize(
    ("row_reasons", "remaining"),
    [
        (
            {
                "/algorithm_metadata/robot_force_samples/1/fx": "positive_infinity",
                "/metrics/min_separation_corrupted_m": "tracking_disabled_no_samples",
            },
            {"/metrics/min_separation_corrupted_m": "tracking_disabled_no_samples"},
        ),
        ({"/algorithm_metadata/robot_force_samples/1/fx": "positive_infinity"}, None),
    ],
    ids=["row-keeps-other-reasons", "row-map-removed-when-empty"],
)
def test_force_sample_reasons_move_from_row_to_trajectory(
    tmp_path: Path, row_reasons: dict[str, str], remaining: dict[str, str] | None
) -> None:
    """Reasons for unavailable force samples travel with the samples into the sidecar."""
    from robot_sf.benchmark.analysis_trace import trace_artifact_sha256
    from robot_sf.benchmark.episode_trajectory import write_episode_trajectory

    record = {
        "algorithm_metadata": {"robot_force_samples": [{"fx": 0.5}, {"fx": None}]},
        "nonfinite_values": dict(row_reasons),
        "provenance": {},
        "_episode_trajectory_payload": {"schema_version": "test"},
    }
    output = tmp_path / "episodes.jsonl"

    write_episode_trajectory(record, output)

    sidecar = output.parent / record["episode_trajectory"]["path"]
    trace = json.loads(gzip.decompress(sidecar.read_bytes()))
    assert trace["robot_force_samples"] == [{"fx": 0.5}, {"fx": None}]
    assert trace["nonfinite_values"] == {"/robot_force_samples/1/fx": "positive_infinity"}
    assert trace["artifact_sha256"] == trace_artifact_sha256(trace)
    assert record["provenance"]["artifact_sha256"] == trace["artifact_sha256"]
    assert record.get("nonfinite_values") == remaining
    assert "robot_force_samples" not in record["algorithm_metadata"]
