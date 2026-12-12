"""Write-time episode-row mechanism/exposure instrumentation (issue #4242 AC #2).

These tests pin the native emission of the ``failure_mechanism_taxonomy.v1`` and
``interaction_exposure.v1`` schema blocks by the map-runner episode writer:

- the failure-mechanism block is always fail-closed ``unknown`` at write time
  (a single episode is not a paired-trace mechanism analysis, and geometry or
  scenario names must never be substituted for a real label);
- the interaction-exposure block is computed from the episode's own trajectory,
  or emitted as an explicit ``not_derivable`` block when trace support is absent
  (never fabricated zeros);
- the blocks are actually attached to the record returned by ``run_map_episode``.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from jsonschema import Draft202012Validator, ValidationError

from robot_sf.analysis_workbench.audit_detectors import detect
from robot_sf.benchmark.aggregate import compute_aggregates
from robot_sf.benchmark.failure_mechanism_taxonomy import (
    MECHANISM_SCHEMA_VERSION,
    validate_failure_mechanism_record,
)
from robot_sf.benchmark.interaction_exposure import INTERACTION_EXPOSURE_SCHEMA_VERSION
from robot_sf.benchmark.map_runner.map_runner import _run_map_episode
from robot_sf.benchmark.map_runner.map_runner_episode import (
    _INTERACTION_EXPOSURE_RADIUS_M,
    _build_obstacle_force_runtime_record,
    _episode_evidence_fields,
    _finite_pedestrian_frames,
)
from robot_sf.benchmark.schema_validator import load_schema, validate_episode
from robot_sf.training.scenario_loader import load_scenarios
from tests.benchmark.test_map_runner_utils import _minimal_map_def

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SCENARIO_PATH = _REPO_ROOT / "configs/scenarios/sanity_v1.yaml"


def test_dev_episode_is_strict_json() -> None:
    """Encode the entire record from a real development episode with no pedestrians."""
    matrix = _REPO_ROOT / "configs/scenarios/classic_interactions_francis2023_release_v0_2_0.yaml"
    scenario = next(
        row for row in load_scenarios(matrix) if row["name"] == "classic_bottleneck_low"
    )
    record = _run_map_episode(
        scenario,
        1001,
        horizon=2,
        dt=0.1,
        record_forces=True,
        snqi_weights=None,
        snqi_baseline=None,
        algo="goal",
        scenario_path=matrix,
    )
    row = json.loads(json.dumps(record, allow_nan=False))
    schema = load_schema(_REPO_ROOT / "robot_sf/benchmark/schemas/episode.schema.v1.json")
    validate_episode(row, schema)
    assert row["metrics"]["min_separation_corrupted_m"] is None
    assert row["algorithm_metadata"]["tracking_precision"]["min_separation_corrupted_m"] is None
    assert row["metric_values"]["min_predicted_separation_m"] is None
    assert row["metrics"]["metric_values"] == row["metric_values"]
    assert row["nonfinite_values"] == {
        "/metrics/min_separation_corrupted_m": "tracking_disabled_no_samples",
        "/algorithm_metadata/tracking_precision/min_separation_corrupted_m": (
            "tracking_disabled_no_samples"
        ),
        "/metric_values/min_predicted_separation_m": "no_finite_separation_sample",
        "/metrics/metric_values/min_predicted_separation_m": "no_finite_separation_sample",
    }

    grouped = compute_aggregates([row], group_by="scenario_id")
    metrics = grouped["classic_bottleneck_low"]
    assert metrics["collisions"]["mean"] == 0.0
    assert "min_separation_corrupted_m" not in metrics
    measurements = {
        "episode_id": row["episode_id"],
        "metrics": {
            name: row["metrics"][name] for name in ("collisions", "min_separation_corrupted_m")
        },
        "metric_values": row["metric_values"],
    }
    assert detect("extreme_measurements", measurements).status == "clear"


# --- unit tests on the write-time helper -----------------------------------


def test_mechanism_block_is_failclosed_unknown_and_valid() -> None:
    """The writer emits a schema-valid unknown mechanism record with a caveat."""
    fields = _episode_evidence_fields(
        robot_pos_arr=np.array([[0.0, 0.0], [1.0, 0.0]], dtype=float),
        ped_pos_arr=np.array([[[0.5, 0.0]], [[0.5, 0.0]]], dtype=float),
        dt=0.1,
        success=False,
    )
    mechanism = fields["failure_mechanism"]
    assert mechanism["mechanism_schema_version"] == MECHANISM_SCHEMA_VERSION
    assert mechanism["mechanism_label"] == "unknown"
    assert mechanism["mechanism_confidence"] == "unknown"
    assert mechanism["mechanism_caveat"]  # non-empty caveat required for unknown
    # A geometry/scenario name is never used as a label: the block validates.
    assert validate_failure_mechanism_record(mechanism)["mechanism_label"] == "unknown"


def test_exposure_computed_when_pedestrian_within_radius() -> None:
    """Pedestrians inside the radius yield a computed exposure share and clearance."""
    # Robot moves along x; a pedestrian sits at the origin so step 0 is exposed
    # (distance 0.5 < 2.0 m) and step 2 clears (distance 2.0 not < radius bound).
    robot = np.array([[0.0, 0.0], [1.0, 0.0], [5.0, 0.0]], dtype=float)
    peds = np.array([[[0.5, 0.0]], [[0.5, 0.0]], [[0.5, 0.0]]], dtype=float)
    fields = _episode_evidence_fields(robot_pos_arr=robot, ped_pos_arr=peds, dt=0.1, success=True)
    exposure = fields["interaction_exposure"]
    assert exposure["interaction_exposure_schema_version"] == INTERACTION_EXPOSURE_SCHEMA_VERSION
    assert exposure["interaction_exposure_status"] == "computed"
    assert exposure["interaction_exposure_denominator_steps"] == 3
    assert exposure["interaction_exposure_radius_m"] == _INTERACTION_EXPOSURE_RADIUS_M
    assert 0.0 <= exposure["interaction_exposure_share"] <= 1.0
    assert exposure["first_clearance_reason"] == "clearance_observed"


def test_low_exposure_success_requires_success_flag() -> None:
    """low_exposure_success is only true for a successful, low-exposure episode."""
    # Pedestrian far away every step -> exposure share 0, well below threshold.
    robot = np.array([[0.0, 0.0], [1.0, 0.0]], dtype=float)
    peds = np.array([[[50.0, 50.0]], [[50.0, 50.0]]], dtype=float)
    success = _episode_evidence_fields(robot_pos_arr=robot, ped_pos_arr=peds, dt=0.1, success=True)[
        "interaction_exposure"
    ]
    failure = _episode_evidence_fields(
        robot_pos_arr=robot, ped_pos_arr=peds, dt=0.1, success=False
    )["interaction_exposure"]
    assert success["low_exposure_success"] is True
    assert failure["low_exposure_success"] is False


def test_no_pedestrians_is_not_derivable_not_zero_imputed() -> None:
    """A trace with no pedestrians fails closed rather than emitting fabricated zeros."""
    fields = _episode_evidence_fields(
        robot_pos_arr=np.array([[0.0, 0.0], [1.0, 0.0]], dtype=float),
        ped_pos_arr=np.zeros((2, 0, 2), dtype=float),
        dt=0.1,
        success=True,
    )
    exposure = fields["interaction_exposure"]
    assert exposure["interaction_exposure_status"] == "not_derivable_no_pedestrians"
    assert exposure["first_clearance_reason"] == "no_pedestrians"


def test_empty_trajectory_is_not_derivable_missing_trace() -> None:
    """An empty robot trajectory yields a missing-trace exposure block."""
    fields = _episode_evidence_fields(
        robot_pos_arr=np.zeros((0, 2), dtype=float),
        ped_pos_arr=np.zeros((0, 0, 2), dtype=float),
        dt=0.1,
        success=False,
    )
    assert fields["interaction_exposure"]["interaction_exposure_status"] == (
        "not_derivable_missing_trace"
    )
    # Mechanism stays fail-closed unknown even for a degenerate episode.
    assert fields["failure_mechanism"]["mechanism_label"] == "unknown"


def test_finite_pedestrian_frames_drops_nan_padding() -> None:
    """NaN-padded pedestrian slots are dropped and frames align to the robot length."""
    padded = np.array(
        [
            [[1.0, 2.0], [np.nan, np.nan]],
            [[3.0, 4.0], [5.0, 6.0]],
        ],
        dtype=float,
    )
    frames = _finite_pedestrian_frames(padded, step_count=2)
    assert frames == [[(1.0, 2.0)], [(3.0, 4.0), (5.0, 6.0)]]


def test_nan_padded_pedestrians_do_not_break_exposure() -> None:
    """Padded pedestrian tensors compute an exposure block instead of raising."""
    robot = np.array([[0.0, 0.0], [1.0, 0.0]], dtype=float)
    peds = np.array(
        [
            [[0.2, 0.0], [np.nan, np.nan]],
            [[np.nan, np.nan], [np.nan, np.nan]],
        ],
        dtype=float,
    )
    exposure = _episode_evidence_fields(
        robot_pos_arr=robot, ped_pos_arr=peds, dt=0.1, success=False
    )["interaction_exposure"]
    assert exposure["interaction_exposure_status"] == "computed"


# --- integration: the writer attaches both blocks to the real record --------


class _PedSim:
    """Simulator stub exposing map/robot buffers the episode loop reads."""

    def __init__(self) -> None:
        self.robot_pos = [np.array([5.0, 5.0], dtype=float)]
        self.ped_pos = np.array([[5.5, 5.0], [9.0, 5.0]], dtype=float)
        self.goal_pos = [np.array([12.0, 5.0], dtype=float)]
        self.map_def = _minimal_map_def()
        self.last_ped_forces = np.zeros((2, 2), dtype=float)

    @staticmethod
    def obstacle_force_law_metadata() -> dict[str, object]:
        """Expose the fast-pysf site payload used by the record-path test."""
        return {
            "schema_version": "obstacle_force_law_metadata.v2",
            "law_version": "legacy_shifted_gradient_v1",
            "site": "fast_pysf",
            "geometry_convention": "map_line_endpoints_orthogonal_vector",
            "radius_convention": "threshold_plus_agent_radius_sigma",
            "compatibility_mode": "legacy_compatible",
            "enabled": True,
            "applied": True,
            "resolution_mode": "defaulted_missing",
        }


class _PedEnv:
    """Environment stub emitting a pedestrian-carrying observation for one step."""

    def __init__(self) -> None:
        self.simulator = _PedSim()

    @staticmethod
    def _observation() -> dict[str, Any]:
        return {
            "robot": {
                "position": np.array([5.0, 5.0], dtype=np.float32),
                "heading": np.array([0.0], dtype=np.float32),
                "speed": np.array([0.0], dtype=np.float32),
                "radius": np.array([0.4], dtype=np.float32),
            },
            "goal": {
                "current": np.array([12.0, 5.0], dtype=np.float32),
                "next": np.array([12.0, 5.0], dtype=np.float32),
            },
            "pedestrians": {
                "positions": np.array([[5.5, 5.0], [9.0, 5.0]], dtype=np.float32),
                "velocities": np.zeros((2, 2), dtype=np.float32),
                "count": np.array([2.0], dtype=np.float32),
                "radius": np.array([0.3], dtype=np.float32),
            },
        }

    def reset(self, seed: int | None = None):
        del seed
        return self._observation(), {}

    def step(self, action):
        del action
        return self._observation(), 0.0, True, False, {"success": False}

    def close(self) -> None:
        return None


@pytest.mark.parametrize("gated_learned_policy", [False, True])
def test_run_map_episode_record_carries_native_blocks(
    monkeypatch: pytest.MonkeyPatch, gated_learned_policy: bool
) -> None:
    """A real map-runner episode record natively carries both schema blocks."""
    from robot_sf.benchmark.map_runner.map_runner import _run_map_episode

    dummy_config = type(
        "Cfg",
        (),
        {
            "sim_config": type("SC", (), {"max_sim_steps": 600, "time_per_step_in_secs": 0.1})(),
            "robot_config": SimpleNamespace(radius=0.4),
            "map_id": "episode-schema-smoke",
        },
    )()

    def build_env_config(_scenario, scenario_path, *, runtime_input_records=None):
        del scenario_path
        if runtime_input_records is not None:
            runtime_input_records.append(
                {
                    "role": "map_file",
                    "scenario_id": "episode-schema-smoke",
                    "map_id": "episode-schema-smoke",
                    "sha256": "a" * 64,
                    "path": "/fixture/map.svg",
                    "parser": "svg",
                }
            )
        return dummy_config

    monkeypatch.setattr(
        "robot_sf.benchmark.map_runner.map_runner._build_env_config",
        build_env_config,
    )
    monkeypatch.setattr(
        "robot_sf.benchmark.map_runner.map_runner.make_robot_env",
        lambda config, seed, debug: _PedEnv(),
    )
    monkeypatch.setattr(
        "robot_sf.benchmark.map_runner.map_runner.sample_obstacle_points", lambda *args: None
    )
    monkeypatch.setattr(
        "robot_sf.benchmark.map_runner.map_runner.compute_shortest_path_length", lambda *args: 1.0
    )
    monkeypatch.setattr(
        "robot_sf.benchmark.map_runner.map_runner.compute_all_metrics",
        lambda *args, **kwargs: {"success": 0.0, "collisions": 0.0},
    )
    monkeypatch.setattr(
        "robot_sf.benchmark.map_runner.map_runner.post_process_metrics",
        lambda metrics, **kwargs: metrics,
    )

    planner_metadata = {
        "schema_version": "obstacle_force_law_metadata.v2",
        "law_version": "surface_distance_unit_normal_v2",
        "site": "socnav_social_force",
        "geometry_convention": "occupancy_cell_centers",
        "radius_convention": "cell_derived_radius_plus_robot_radius",
        "compatibility_mode": "corrected_opt_in",
        "enabled": True,
        "applied": True,
        "resolution_mode": "explicit",
    }

    def policy_builder(_algo, _algo_config, **_kwargs):
        """Provide a planner diagnostics hook for the durable-record assertion."""

        def policy(_obs):
            return 0.0, 0.0

        policy._planner_stats = lambda: {
            "planner_type": "SocialForcePlannerAdapter",
            "obstacle_force_law": planner_metadata,
        }
        return policy, {"status": "ok"}

    from robot_sf.benchmark.result_provenance import build_execution_context_provenance
    from robot_sf.benchmark.snqi.execution_context import episode_context_guard

    for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        monkeypatch.setenv(variable, "1")
    context = build_execution_context_provenance() if gated_learned_policy else None
    with episode_context_guard(context):
        record = _run_map_episode(
            {"name": "episode-schema-smoke", "simulation_config": {"max_episode_steps": 1}},
            seed=1004,
            horizon=1,
            dt=0.1,
            record_forces=False,
            snqi_weights=None,
            snqi_baseline=None,
            algo="ppo" if gated_learned_policy else "stream_gap",
            algo_config={},
            scenario_path=_SCENARIO_PATH,
            policy_builder=policy_builder,
        )
    recorded_context = record["algorithm_metadata"].get("execution_context")
    if gated_learned_policy:
        assert recorded_context == {k: v for k, v in context.items() if k != "hostname"}
    else:
        assert recorded_context is None
    Draft202012Validator(
        json.loads((_REPO_ROOT / "robot_sf/benchmark/schemas/episode.schema.v1.json").read_text())
    ).validate(record)
    runtime_identity_validator = Draft202012Validator(
        json.loads(
            (
                _REPO_ROOT / "robot_sf/benchmark/schemas/episode_runtime_input_identity.v1.json"
            ).read_text()
        )
    )
    runtime_identity_validator.validate(record)
    invalid_identity = dict(record)
    invalid_identity["selected_map_identity"] = {
        **record["selected_map_identity"],
        "sha256": "not-a-sha256",
    }
    with pytest.raises(ValidationError):
        runtime_identity_validator.validate(invalid_identity)

    assert record["failure_mechanism"]["mechanism_schema_version"] == MECHANISM_SCHEMA_VERSION
    assert record["failure_mechanism"]["mechanism_label"] == "unknown"
    assert record["runtime_input_records"] == [
        {
            "role": "map_file",
            "scenario_id": "episode-schema-smoke",
            "map_id": "episode-schema-smoke",
            "sha256": "a" * 64,
            "path": "/fixture/map.svg",
            "parser": "svg",
        }
    ]
    assert record["selected_map_identity"] == {
        "schema_version": "selected_map_identity.v1",
        "status": "available",
        "map_id": "episode-schema-smoke",
        "path": "/fixture/map.svg",
        "sha256": "a" * 64,
        "source_role": "map_file",
        "reason": None,
    }
    exposure = record["interaction_exposure"]
    assert exposure["interaction_exposure_schema_version"] == INTERACTION_EXPOSURE_SCHEMA_VERSION
    # Two pedestrians are present, so exposure is derivable (computed), not blank.
    assert exposure["interaction_exposure_status"] == "computed"
    runtime = record["algorithm_metadata"]["obstacle_force_law"]
    assert runtime["schema_version"] == "obstacle_force_law_runtime_record.v1"
    assert runtime["sites"]["fast_pysf"]["enabled"] is True
    assert runtime["sites"]["fast_pysf"]["applied"] is True
    assert runtime["sites"]["fast_pysf"]["config_hash"] == record["config_hash"]
    assert runtime["sites"]["fast_pysf"]["source_commit"] == record["git_hash"]
    assert runtime["sites"]["socnav_social_force"]["law_version"] == (
        "surface_distance_unit_normal_v2"
    )


def test_obstacle_force_sites_are_serialized_in_episode_metadata() -> None:
    """The durable runtime record keeps both site payloads and application state."""
    fast_pysf = _PedSim.obstacle_force_law_metadata()
    planner = {
        "schema_version": "obstacle_force_law_metadata.v2",
        "law_version": "surface_distance_unit_normal_v2",
        "site": "socnav_social_force",
        "geometry_convention": "occupancy_cell_centers",
        "radius_convention": "cell_derived_radius_plus_robot_radius",
        "compatibility_mode": "corrected_opt_in",
        "enabled": True,
        "applied": False,
        "resolution_mode": "explicit",
    }
    record = {
        "algorithm_metadata": {
            "obstacle_force_law": _build_obstacle_force_runtime_record(
                simulator_metadata=fast_pysf,
                planner_metadata=None,
                planner_runtime_snapshot={"obstacle_force_law": planner},
            )
        }
    }

    serialized = json.loads(json.dumps(record))
    runtime = serialized["algorithm_metadata"]["obstacle_force_law"]
    assert runtime["schema_version"] == "obstacle_force_law_runtime_record.v1"
    assert runtime["sites"]["fast_pysf"]["applied"] is True
    assert runtime["sites"]["socnav_social_force"]["applied"] is False


def test_obstacle_force_site_conflicts_fail_closed() -> None:
    """Conflicting same-site snapshots must not silently overwrite provenance."""
    fast_pysf = _PedSim.obstacle_force_law_metadata()
    conflicting = dict(fast_pysf, law_version="surface_distance_unit_normal_v2")

    with pytest.raises(ValueError, match="conflicting obstacle-force metadata"):
        _build_obstacle_force_runtime_record(
            simulator_metadata=fast_pysf,
            planner_metadata=conflicting,
            planner_runtime_snapshot=None,
        )
