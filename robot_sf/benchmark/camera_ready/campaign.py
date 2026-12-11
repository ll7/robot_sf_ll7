"""Camera-ready benchmark campaign orchestration (extracted ``run_campaign``).

The heavy ``run_campaign`` orchestrator was moved here from
``robot_sf.benchmark.camera_ready_campaign`` for the #3385 decomposition so the legacy
module can act as a thin compatibility facade.

``run_campaign`` accepts its filesystem-/subprocess-touching collaborators
(``prepare_campaign_preflight``, ``run_batch``, ``compute_aggregates_with_ci`` and
``export_publication_bundle``) as optional injected callables, mirroring the pattern
already used by ``camera_ready/_preflight.prepare_campaign_preflight``. The facade injects
its own module-level bindings so existing tests that monkeypatch
``robot_sf.benchmark.camera_ready_campaign.<name>`` keep working unchanged. When no override
is supplied the canonical implementations are imported lazily, keeping this module free of a
circular import back onto the facade.
"""

from __future__ import annotations

import gc
import json
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from loguru import logger

from robot_sf.benchmark.aggregate import read_jsonl
from robot_sf.benchmark.algorithm_readiness import get_algorithm_readiness
from robot_sf.benchmark.analysis_trace import scenario_telemetry_for_timing
from robot_sf.benchmark.assurance_fragment import (
    build_assurance_fragment,
    validate_assurance_fragment,
    write_assurance_fragment,
)
from robot_sf.benchmark.camera_ready._artifacts import (
    _write_actuation_envelope_artifacts,
    _write_json,
    _write_seed_episode_rows_artifact,
    _write_seed_variability_artifacts,
    _write_snqi_diagnostics_artifacts,
    _write_statistical_sufficiency_artifact,
    _write_table_artifacts,
)
from robot_sf.benchmark.camera_ready._config import (
    _apply_fixed_campaign_horizon,
    _sanitize_name,
    _scenario_with_kinematics,
)
from robot_sf.benchmark.camera_ready._crosswalk_producer import (
    write_crosswalk_sidecar,
)
from robot_sf.benchmark.camera_ready._reporting import (
    CONTACT_COUNT_COLUMNS,
    _build_breakdown_rows,
    _build_scenario_amv_lookup,
    _build_scenario_archetype_lookup,
    _planner_report_row,
    build_campaign_credibility_scorecard,
    write_campaign_report,
)
from robot_sf.benchmark.camera_ready._resume_plan import (
    ArmResumeVerdict,
    _expected_job_identities,
    _validate_resume_runtime_identities,
    build_resume_plan,
    emit_resume_plan_log,
    verify_resume_context,
    write_resume_plan,
)
from robot_sf.benchmark.camera_ready._run_state import (
    _build_arm_rollup,
    _campaign_success_counters,
    validate_campaign_integrity,
)
from robot_sf.benchmark.camera_ready._summaries import (
    _SEED_VARIABILITY_METRICS,
    _build_actuation_envelope_summary,
    _build_seed_variability_payload,
    _build_statistical_sufficiency_payload,
)
from robot_sf.benchmark.camera_ready._util import (
    _config_hash_payload,
    _kinematics_matrix_or_default,
    _latency_stress_metadata,
    _repo_relative,
    _seed_policy_metadata,
    _sha256_file,
    _sha256_payload,
    _synthetic_actuation_metadata,
    _utc_now,
)
from robot_sf.benchmark.camera_ready.episode_inventory import (
    INVENTORY_FILENAME,
    EpisodeKey,
    build_inventory,
    check_aggregated_arm,
    check_keys,
    retain_arm_identity,
    staged_weight_hashes,
    write_inventory,
)
from robot_sf.benchmark.effective_physics import campaign_physics, validate_campaign_physics
from robot_sf.benchmark.fairness_contract import build_fairness_report, emit_fairness_annotations
from robot_sf.benchmark.fallback_policy import (
    availability_payload,
    classify_planner_row_status,
    summarize_benchmark_availability,
    summarize_campaign_outcome,
    summarize_campaign_status_axes,
)
from robot_sf.benchmark.latency.latency_stress import not_available_latency_metrics
from robot_sf.benchmark.observation_noise import (
    normalize_observation_noise_spec,
    observation_noise_hash,
)
from robot_sf.benchmark.result_provenance import build_execution_context_provenance
from robot_sf.benchmark.runtime_seed_guard import check_simulation_seed
from robot_sf.benchmark.seed_variance import build_seed_episode_rows
from robot_sf.benchmark.snqi.campaign_contract import (
    SNQI_FAILED_WARN_RECOMMENDATION,
    SnqiContractThresholds,
    build_positioning_recommendation,
    calibrate_weights,
    collect_episodes_from_campaign_runs,
    compute_baseline_stats_from_episodes,
    compute_component_correlations,
    compute_component_dominance,
    compute_planner_snqi_ordering,
    compute_stored_snqi_ordering,
    compute_weight_sensitivity,
    evaluate_snqi_contract,
    resolve_weight_mapping,
    sanitize_baseline_stats,
    soft_contract_warning_active,
    validate_snqi_normalized_inputs,
)
from robot_sf.benchmark.snqi.v2_reports import enrich_campaign_v2
from robot_sf.benchmark.utils import load_optional_json

# get_artifact_category_path remains part of the legacy facade export contract.
from robot_sf.common.artifact_paths import get_artifact_category_path, get_repository_root  # noqa: F401

if TYPE_CHECKING:
    from collections.abc import Callable

    from robot_sf.benchmark.camera_ready._config_types import CampaignConfig, PlannerSpec


CAMPAIGN_SCHEMA_VERSION = "benchmark-camera-ready-campaign.v2"
_SNQI_FAILED_WARN_BOUNDARY = (
    "SNQI calibration failed under warn and remains advisory only; it is not a "
    "planner-ranking authority."
)
DEFAULT_EPISODE_SCHEMA_PATH = Path("robot_sf/benchmark/schemas/episode.schema.v1.json")

_CAMPAIGN_TABLE_HEADERS = (
    "planner_key",
    "algo",
    "human_model_variant",
    "human_model_source",
    "planner_group",
    "kinematics",
    "config_path",
    "model_id",
    "action_adapter",
    "policy_source",
    "execution_mode",
    "readiness_status",
    "availability_status",
    "benchmark_success",
    "most_likely_failure_reason",
    "availability_reason",
    "readiness_tier",
    "preflight_status",
    "learned_policy_contract_status",
    "socnav_prereq_policy",
    "status",
    "episodes",
    "episodes_total",
    "episodes_excluded",
    "commands_evaluated",
    "projection_rate",
    "infeasible_rate",
    "success_mean",
    "collisions_mean",
    "ped_collision_count_mean",
    "obstacle_collision_count_mean",
    "total_collision_count_mean",
    "near_misses_mean",
    "time_to_goal_norm_mean",
    "path_efficiency_mean",
    "comfort_exposure_mean",
    "jerk_mean",
    "snqi_mean",
    "fairness_mismatch_flags",
    "fairness_in_ranking_subset",
    *CONTACT_COUNT_COLUMNS,
)

_KINEMATICS_PARITY_TABLE_HEADERS = (
    "planner_key",
    "algo",
    "human_model_variant",
    "human_model_source",
    "planner_group",
    "kinematics",
    "execution_mode",
    "status",
    "episodes",
    "episodes_total",
    "episodes_excluded",
    "success_mean",
    "success_ci_low",
    "success_ci_high",
    "collisions_mean",
    "ped_collision_count_mean",
    "obstacle_collision_count_mean",
    "total_collision_count_mean",
    "collision_ci_low",
    "collision_ci_high",
    "near_misses_mean",
    "comfort_exposure_mean",
    "snqi_mean",
    "snqi_ci_low",
    "snqi_ci_high",
    "projection_rate",
    "infeasible_rate",
)

_CORE_EXPERIMENTAL_TABLE_HEADERS = (
    "planner_key",
    "algo",
    "human_model_variant",
    "human_model_source",
    "planner_group",
    "kinematics",
    "config_path",
    "model_id",
    "action_adapter",
    "policy_source",
    "readiness_tier",
    "status",
    "episodes",
    "episodes_total",
    "episodes_excluded",
    "success_mean",
    "collisions_mean",
    "ped_collision_count_mean",
    "obstacle_collision_count_mean",
    "total_collision_count_mean",
    "snqi_mean",
    *CONTACT_COUNT_COLUMNS,
)

_ARM_IDENTITY_HEADERS = (
    "planner_key",
    "algo",
    "planner_group",
    "kinematics",
    "config_path",
    "model_id",
    "action_adapter",
    "policy_source",
)

_SCENARIO_BREAKDOWN_HEADERS = (
    "planner_key",
    "algo",
    "scenario_family",
    "archetype",
    "scenario_id",
    "use_case",
    "context",
    "speed_regime",
    "maneuver_type",
    "episodes",
    "episodes_total",
    "episodes_excluded",
    "success_mean",
    "collisions_mean",
    "ped_collision_count_mean",
    "obstacle_collision_count_mean",
    "total_collision_count_mean",
    "near_misses_mean",
    "time_to_goal_norm_mean",
    "path_efficiency_mean",
    "comfort_exposure_mean",
    "jerk_mean",
    "snqi_mean",
)

_FAMILY_BREAKDOWN_HEADERS = (
    "planner_key",
    "algo",
    "scenario_family",
    "archetype",
    "use_case",
    "context",
    "speed_regime",
    "maneuver_type",
    "episodes",
    "episodes_total",
    "episodes_excluded",
    "success_mean",
    "collisions_mean",
    "ped_collision_count_mean",
    "obstacle_collision_count_mean",
    "total_collision_count_mean",
    "near_misses_mean",
    "time_to_goal_norm_mean",
    "path_efficiency_mean",
    "comfort_exposure_mean",
    "jerk_mean",
    "snqi_mean",
)


@dataclass(frozen=True)
class _CampaignRuntimeDependencies:
    """Injected campaign collaborators (preflight, batch runner, aggregates, publication bundle)."""

    prepare_campaign_preflight: Callable[..., dict[str, Any]]
    run_batch: Callable[..., dict[str, Any]]
    compute_aggregates_with_ci: Callable[..., dict[str, Any]]
    export_publication_bundle: Callable[..., Any]


def _resolve_campaign_runtime_dependencies(
    *,
    prepare_campaign_preflight: Callable[..., dict[str, Any]] | None = None,
    run_batch: Callable[..., dict[str, Any]] | None = None,
    compute_aggregates_with_ci: Callable[..., dict[str, Any]] | None = None,
    export_publication_bundle: Callable[..., Any] | None = None,
) -> _CampaignRuntimeDependencies:
    """Return the four campaign runtime collaborators.

    Lazily imports the canonical implementation for any collaborator that was not injected.
    """

    if prepare_campaign_preflight is None:
        from robot_sf.benchmark.camera_ready._preflight import (  # noqa: PLC0415
            prepare_campaign_preflight,
        )
    if run_batch is None:
        from robot_sf.benchmark.runner import run_batch  # noqa: PLC0415
    if compute_aggregates_with_ci is None:
        from robot_sf.benchmark.aggregate import compute_aggregates_with_ci  # noqa: PLC0415
    if export_publication_bundle is None:
        from robot_sf.benchmark.artifact_publication import (  # noqa: PLC0415
            export_publication_bundle,
        )
    return _CampaignRuntimeDependencies(
        prepare_campaign_preflight=prepare_campaign_preflight,
        run_batch=run_batch,
        compute_aggregates_with_ci=compute_aggregates_with_ci,
        export_publication_bundle=export_publication_bundle,
    )


def run_campaign(  # noqa: PLR0913
    cfg: CampaignConfig,
    *,
    output_root: Path | None = None,
    label: str | None = None,
    campaign_id: str | None = None,
    skip_publication_bundle: bool = False,
    invoked_command: str | None = None,
    prepare_campaign_preflight: Callable[..., dict[str, Any]] | None = None,
    run_batch: Callable[..., dict[str, Any]] | None = None,
    compute_aggregates_with_ci: Callable[..., dict[str, Any]] | None = None,
    export_publication_bundle: Callable[..., Any] | None = None,
    arm_isolation: str | None = None,
    allow_pending_snqi_v2: bool = False,
    pending_snqi_v2_identity: Path | None = None,
) -> dict[str, Any]:
    """Execute a camera-ready planner campaign and emit campaign artifacts.

    The ``prepare_campaign_preflight``, ``run_batch``, ``compute_aggregates_with_ci`` and
    ``export_publication_bundle`` collaborators are injected so the legacy
    ``camera_ready_campaign`` facade can pass its own monkeypatchable bindings; when omitted
    the canonical implementations are imported lazily.

    Args:
        cfg: Campaign configuration.
        output_root: Optional campaign base output directory.
        label: Optional label suffix embedded into campaign_id.
        campaign_id: Optional exact campaign directory id for resume.
        skip_publication_bundle: Skip publication bundle export even if enabled in config.
        invoked_command: Full command line that invoked this run.
        prepare_campaign_preflight: Optional preflight collaborator override.
        run_batch: Optional batch run collaborator override.
        compute_aggregates_with_ci: Optional aggregates collaborator override.
        export_publication_bundle: Optional publication bundle collaborator override.
        allow_pending_snqi_v2: Permit unscored, permanently diagnostic preparation smoke only.
        pending_snqi_v2_identity: Verified development identity binding that permission.
        arm_isolation: Optional override for arm isolation mode ("in_process" or "subprocess").
            If None, uses cfg.arm_isolation (issue #4826).

    Returns:
        Campaign execution summary with output paths and high-level counters.

    Raises:
        OrcaRvo2PreflightError: When enabled ORCA-dependent planners require ``rvo2`` but it is
            not importable.
        RouteClearanceError: When any scenario route centerline lies closer to a static obstacle
            than the robot radius, making the route geometrically impossible to follow without
            collision.
    """
    if cfg.snqi_v2_binding and cfg.snqi_v2_spec is None and not allow_pending_snqi_v2:
        raise ValueError("SNQI-v2 acquisition and anchors are required before campaign execution")
    from robot_sf.benchmark.camera_ready._config import (  # noqa: PLC0415
        _load_campaign_scenarios,
        _resolve_seed_override,
    )
    from robot_sf.benchmark.map_runner.map_runner_identity import (  # noqa: PLC0415
        _resolve_seed_list,
        _select_seeds,
        _suite_key,
    )
    from robot_sf.common.artifact_paths import get_repository_root  # noqa: PLC0415

    seed_override = _resolve_seed_override(cfg.seed_policy)
    if seed_override is not None:
        for seed in seed_override:
            check_simulation_seed(seed, boundary="direct campaign")
    else:
        suite_seeds = _resolve_seed_list(
            get_repository_root() / "configs/benchmarks/seed_list_v1.yaml"
        )
        for scenario in _load_campaign_scenarios(cfg):
            selected = _select_seeds(
                scenario, suite_seeds=suite_seeds, suite_key=_suite_key(cfg.scenario_matrix_path)
            )
            for seed in selected:
                check_simulation_seed(seed, boundary="direct campaign")
    if allow_pending_snqi_v2:
        from robot_sf.benchmark.release_protocol import (  # noqa: PLC0415
            is_development_rehearsal,
            load_release_campaign_config,
            verify_resolved_release_identity,
        )

        if pending_snqi_v2_identity is None:
            raise ValueError("pending SNQI-v2 execution requires a verified rehearsal identity")
        identity = verify_resolved_release_identity(pending_snqi_v2_identity)
        seeds = cfg.seed_policy.seeds
        if (
            not is_development_rehearsal(identity)
            or cfg.seed_policy.mode != "fixed-list"
            or not seeds
            or any(type(seed) is not int or not 1001 <= seed <= 1030 for seed in seeds)
            or tuple(seeds) != tuple(identity.resolved_seeds)
        ):
            raise ValueError(
                "pending SNQI-v2 execution requires matching identity development seeds"
            )
        if _config_hash_payload(cfg) != _config_hash_payload(
            load_release_campaign_config(identity)
        ):
            raise ValueError(
                "pending SNQI-v2 execution differs from the verified rehearsal identity config"
            )
    dependencies = _resolve_campaign_runtime_dependencies(
        prepare_campaign_preflight=prepare_campaign_preflight,
        run_batch=run_batch,
        compute_aggregates_with_ci=compute_aggregates_with_ci,
        export_publication_bundle=export_publication_bundle,
    )
    return _run_campaign_orchestrator(
        cfg,
        output_root=output_root,
        label=label,
        campaign_id=campaign_id,
        skip_publication_bundle=skip_publication_bundle,
        invoked_command=invoked_command,
        dependencies=dependencies,
        arm_isolation=arm_isolation,
    )


@dataclass(frozen=True)
class _CampaignPlannerRunResults:
    """Collected output for one planner: run entries, planner rows, warnings, seed-variability records."""

    run_entries: list[dict[str, Any]]
    planner_rows: list[dict[str, Any]]
    warnings: list[str]
    seed_variability_records: list[dict[str, Any]]


@dataclass(frozen=True)
class _CampaignPlannerMatrixContext:
    """Shared matrix context iterated across planner variants."""

    cfg: CampaignConfig
    scenarios: list[Any]
    snqi_weights: dict[str, Any] | None
    snqi_baseline: dict[str, Any] | None
    runs_dir: Path
    dependencies: _CampaignRuntimeDependencies
    inventory: dict[str, Any] | None = None
    weight_hashes: dict[str, str | None] = field(default_factory=dict)


@dataclass(frozen=True)
class _CampaignPlannerVariantResult:
    """Result of one planner variant, extending run results with a stop-requested flag."""

    run_entries: list[dict[str, Any]]
    planner_rows: list[dict[str, Any]]
    warnings: list[str]
    seed_variability_records: list[dict[str, Any]]
    stop_requested: bool


@dataclass(frozen=True)
class _CampaignPlannerVariantRun:
    """Resolved parameters for one planner/kinematics batch run."""

    kinematics: str
    active_observation_mode: str
    planner_dir: Path
    episodes_path: Path
    effective_workers: int
    effective_horizon: int | None
    effective_dt: float | None
    scoped_scenarios: list[Any]


@dataclass(frozen=True)
class _CampaignPlannerBatchResult:
    """Outcome of one batch execution: status string, runner summary, and warnings."""

    status: str
    summary: dict[str, Any]
    warnings: list[str]


def _checkpoint_fallback_detected(summary: dict[str, Any]) -> bool:
    """Return whether preflight or runtime metadata proves checkpoint fallback occurred."""
    preflight = summary.get("preflight")
    contract = summary.get("algorithm_metadata_contract")
    checkpoint = contract.get("checkpoint_provenance") if isinstance(contract, dict) else None
    preflight_fallback = isinstance(preflight, dict) and (
        preflight.get("status") == "fallback"
        or preflight.get("planner_metadata_status") == "fallback"
    )
    return preflight_fallback or (
        isinstance(checkpoint, dict) and checkpoint.get("fallback_triggered") is True
    )


def _cleanup_gpu_memory_between_arms(
    *,
    planner_key: str,
    kinematics: str,
) -> dict[str, Any]:
    """Clean up GPU memory between campaign arms to prevent VRAM leaks.

    Forces garbage collection and explicitly clears CUDA cache after each
    planner/kinematics variant completes. Logs high-water marks for
    diagnostics.

    Args:
        planner_key: Identifier for the planner that just completed.
        kinematics: Kinematics variant that just completed.

    Returns:
        Memory metrics dict with allocated/freed stats and high-water mark.
    """
    memory_metrics: dict[str, Any] = {
        "planner_key": planner_key,
        "kinematics": kinematics,
        "torch_available": False,
        "cuda_available": False,
        "allocated_mb": 0.0,
        "reserved_mb": 0.0,
        "high_water_mark_mb": 0.0,
        "allocated_freed_mb": 0.0,
        "reserved_freed_mb": 0.0,
    }

    if "torch" in sys.modules:
        import torch  # noqa: PLC0415

        memory_metrics["torch_available"] = True
        if torch.cuda.is_available():
            memory_metrics["cuda_available"] = True
            # Measure before empty_cache so diagnostics capture what cleanup freed.
            memory_metrics["high_water_mark_mb"] = torch.cuda.max_memory_allocated() / 1024 / 1024
            allocated_before = torch.cuda.memory_allocated() / 1024 / 1024
            reserved_before = torch.cuda.memory_reserved() / 1024 / 1024

            # Capture the allocated/reserved baseline before collecting Python
            # references so cleanup telemetry includes memory freed by gc.collect().
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.synchronize()

            allocated_after = torch.cuda.memory_allocated() / 1024 / 1024
            reserved_after = torch.cuda.memory_reserved() / 1024 / 1024
            torch.cuda.reset_peak_memory_stats()

            memory_metrics["allocated_mb"] = allocated_after
            memory_metrics["reserved_mb"] = reserved_after
            memory_metrics["allocated_freed_mb"] = max(0, allocated_before - allocated_after)
            memory_metrics["reserved_freed_mb"] = max(0, reserved_before - reserved_after)

            logger.info(
                "GPU cleanup after planner={} kinematics={}: "
                "allocated {:.2f}→{:.2f} MiB ({:.2f} freed), "
                "reserved {:.2f}→{:.2f} MiB ({:.2f} freed), "
                "high-water {:.2f} MiB",
                planner_key,
                kinematics,
                allocated_before,
                allocated_after,
                memory_metrics["allocated_freed_mb"],
                reserved_before,
                reserved_after,
                memory_metrics["reserved_freed_mb"],
                memory_metrics["high_water_mark_mb"],
            )
        else:
            # CPU-only nodes still need Python-level cleanup between arms.
            gc.collect()
    else:
        # Keep no-torch environments from accumulating completed-arm objects.
        gc.collect()
    return memory_metrics


def _resolve_arm_safety_wrapper(
    *, cfg: CampaignConfig, planner: PlannerSpec
) -> dict[str, Any] | None:
    """Resolve the effective safety-wrapper mapping for one campaign arm.

    The per-arm ``PlannerSpec.safety_wrapper`` overrides the campaign-level
    ``CampaignConfig.safety_wrapper`` default (issue #3501 / #4830). The factorial
    ``planner x {wrapper_off, wrapper_on}`` design is encoded as distinct arms whose
    per-arm value wins, while a campaign can still pin a default for arms that leave
    the wrapper unset. ``None`` (the default) keeps the wrapper off at runtime.

    Returns:
        The resolved safety-wrapper mapping, or ``None`` when neither arm nor campaign
        declares one (wrapper stays off).
    """
    if planner.safety_wrapper is not None:
        return dict(planner.safety_wrapper)
    if cfg.safety_wrapper is not None:
        return dict(cfg.safety_wrapper)
    return None


def _execute_campaign_planner_batch(
    context: _CampaignPlannerMatrixContext,
    planner: PlannerSpec,
    run: _CampaignPlannerVariantRun,
) -> _CampaignPlannerBatchResult:
    """Return the batch result of executing one planner/kinematics run via the injected runner.

    Classifies availability from the summary and fails closed on checkpoint
    fallback when ``error`` enforcement is configured.
    """

    cfg = context.cfg
    dependencies = context.dependencies
    status = "ok"
    warnings: list[str] = []
    retained_metric_contract_kwargs = (
        {"retained_metric_contract_path": cfg.retained_metric_contract_path}
        if cfg.retained_metric_contract_path is not None
        else {}
    )
    try:
        summary = dependencies.run_batch(
            run.scoped_scenarios,
            out_path=run.episodes_path,
            schema_path=get_repository_root() / DEFAULT_EPISODE_SCHEMA_PATH,
            scenario_path=get_repository_root() / "scoped_scenarios.json",
            provenance_scenario_path=cfg.scenario_matrix_path,
            horizon=run.effective_horizon if run.effective_horizon is not None else 0,
            dt=run.effective_dt if run.effective_dt is not None else 0.0,
            record_forces=cfg.record_forces,
            record_planner_decision_trace=cfg.record_planner_decision_trace,
            record_simulation_step_trace=cfg.record_simulation_step_trace,
            telemetry=cfg.telemetry,
            snqi_weights=context.snqi_weights,
            snqi_baseline=context.snqi_baseline,
            algo=planner.algo,
            algo_config_path=(
                str(planner.algo_config_path) if planner.algo_config_path is not None else None
            ),
            benchmark_profile=planner.benchmark_profile,
            socnav_missing_prereq_policy=(
                "fail-fast"
                if cfg.checkpoint_provenance_enforcement == "error"
                else planner.socnav_missing_prereq_policy
            ),
            adapter_impact_eval=planner.adapter_impact_eval,
            observation_mode=run.active_observation_mode,
            observation_noise=cfg.observation_noise,
            synthetic_actuation_profile=_synthetic_actuation_metadata(
                cfg.synthetic_actuation_profile
            ),
            latency_stress_profile=_latency_stress_metadata(
                cfg.latency_stress_profile,
                dt=run.effective_dt,
            ),
            workers=run.effective_workers,
            resume=cfg.resume,
            safety_wrapper=_resolve_arm_safety_wrapper(cfg=cfg, planner=planner),
            **retained_metric_contract_kwargs,
        )
        availability = summarize_benchmark_availability(summary)
        if availability.availability_status == "not_available":
            status = "not_available"
        elif availability.availability_status == "partial-failure":
            status = "partial-failure"
        elif availability.availability_status == "failed":
            status = "failed"
    except Exception as exc:  # noqa: BLE001 - campaign fault isolation: failed arm, not crash
        status = "failed"
        summary = {
            "status": "failed",
            "error": repr(exc),
            "total_jobs": 0,
            "written": 0,
            "failed_jobs": 0,
            "failures": [],
        }
        warnings.append(f"Planner '{planner.key}' failed for kinematics '{run.kinematics}': {exc}")
    if cfg.checkpoint_provenance_enforcement == "error":
        if _checkpoint_fallback_detected(summary):
            raise RuntimeError(
                "checkpoint_provenance_enforcement='error' blocked planner fallback for "
                f"arm '{planner.key}' ({run.kinematics})"
            )
    return _CampaignPlannerBatchResult(status=status, summary=summary, warnings=warnings)


def _prepare_campaign_planner_variant_run(
    context: _CampaignPlannerMatrixContext,
    *,
    planner: PlannerSpec,
    kinematics: str,
    active_observation_mode: str,
    log_run: bool = True,
) -> _CampaignPlannerVariantRun:
    """Return one planner/kinematics variant's resolved output paths and runtime settings.

    Applies per-planner overrides for workers, horizon, and dt, and scopes
    scenarios to the variant's kinematics.
    """

    cfg = context.cfg
    planner_run_key = f"{_sanitize_name(planner.key)}__{_sanitize_name(kinematics)}"
    planner_dir = context.runs_dir / planner_run_key
    planner_dir.mkdir(parents=True, exist_ok=True)
    episodes_path = planner_dir / "episodes.jsonl"
    effective_workers = (
        planner.workers_override if planner.workers_override is not None else cfg.workers
    )
    effective_horizon = (
        planner.horizon_override if planner.horizon_override is not None else cfg.horizon
    )
    effective_dt = planner.dt_override if planner.dt_override is not None else cfg.dt
    if log_run:
        logger.info(
            "Running campaign planner key={} algo={} kinematics={} profile={} workers={}",
            planner.key,
            planner.algo,
            kinematics,
            planner.benchmark_profile,
            effective_workers,
        )
    scoped_scenarios = []
    for scenario in context.scenarios:
        scoped = _scenario_with_kinematics(
            scenario,
            kinematics=kinematics,
            holonomic_command_mode=cfg.holonomic_command_mode,
        )
        if cfg.telemetry is not None:
            scoped["telemetry"] = scenario_telemetry_for_timing(scoped, cfg.telemetry) or dict(
                cfg.telemetry
            )
        scoped_scenarios.append(scoped)
    return _CampaignPlannerVariantRun(
        kinematics=kinematics,
        active_observation_mode=active_observation_mode,
        planner_dir=planner_dir,
        episodes_path=episodes_path,
        effective_workers=effective_workers,
        effective_horizon=effective_horizon,
        effective_dt=effective_dt,
        scoped_scenarios=_apply_fixed_campaign_horizon(
            scoped_scenarios,
            horizon=effective_horizon,
            horizon_policy=cfg.horizon_policy,
            protocol_version=cfg.protocol_version,
        ),
    )


def _dependency_gated_planner_summary(
    context: _CampaignPlannerMatrixContext,
    *,
    planner: PlannerSpec,
    run: _CampaignPlannerVariantRun,
) -> dict[str, Any]:
    """Return a ``not_available`` summary block for a dependency-gated planner.

    Records the skip reason and algorithm-readiness tier without executing the arm.
    """

    readiness = get_algorithm_readiness(planner.algo)
    reason = str(planner.fail_closed_reason or "").strip() or (
        f"{planner.key} blocked by availability_gate={planner.availability_gate!r}"
    )
    logger.info(
        "Skipping dependency-gated planner key={} algo={} kinematics={} reason={}",
        planner.key,
        planner.algo,
        run.kinematics,
        reason,
    )
    return {
        "status": "not_available",
        "total_jobs": 0,
        "written": 0,
        "successful_jobs": 0,
        "failed_jobs": 0,
        "skipped_jobs": len(run.scoped_scenarios),
        "failures": [],
        "out_path": str(run.episodes_path),
        "algorithm_readiness": {
            "name": readiness.canonical_name if readiness is not None else planner.algo,
            "tier": readiness.tier if readiness is not None else "unknown",
            "profile": planner.benchmark_profile,
        },
        "algorithm_metadata_contract": {"planner_kinematics": {"execution_mode": "unknown"}},
        "preflight": {
            "status": "skipped",
            "compatibility_status": "dependency_gated",
            "compatibility_reason": reason,
            "availability_gate": planner.availability_gate,
            "learned_policy_contract": {"status": "not_applicable"},
        },
        "latency_stress_profile": (
            _latency_stress_metadata(
                context.cfg.latency_stress_profile,
                dt=run.effective_dt,
            )
            if context.cfg.latency_stress_profile is not None
            else None
        ),
        "latency_stress_metrics": (
            not_available_latency_metrics()
            if context.cfg.latency_stress_profile is not None
            else None
        ),
    }


def _completed_resume_summary(
    context: _CampaignPlannerMatrixContext,
    planner: PlannerSpec,
    run: _CampaignPlannerVariantRun,
    verdict: ArmResumeVerdict,
) -> dict[str, Any]:
    """Reuse a finalized summary or close the complete journal without dispatching jobs.

    Returns:
        The reusable or reconstructed arm summary.
    """
    prior = verdict.prior_summary if isinstance(verdict.prior_summary, dict) else {}
    if (
        verdict.journal_in_job_order
        and prior.get("status", "ok") == "ok"
        and prior.get("episodes_total", prior.get("written")) == verdict.episodes_found
        and (prior.get("written") != 0 or prior.get("recovered_from_journal") is True)
    ):
        return dict(prior)

    from robot_sf.benchmark.map_runner.map_runner_jsonl import EpisodeJournal  # noqa: PLC0415
    from robot_sf.benchmark.map_runner.map_runner_metrics import (  # noqa: PLC0415
        summarize_collision_metrics,
    )

    records = read_jsonl(run.episodes_path)
    if not verdict.journal_in_job_order:
        identities = _expected_job_identities(
            run.scoped_scenarios, scenario_path=context.cfg.scenario_matrix_path
        )
        order = {identity: index for index, identity in enumerate(identities)}
        resume_order = {
            row["episode_id"]: order[(row["scenario_id"], row["seed"])] for row in records
        }
        EpisodeJournal(run.episodes_path, resume_order=resume_order).finish(
            run.episodes_path.stat().st_size
        )
        records.sort(key=lambda row: resume_order[row["episode_id"]])

    contract = _recover_journal_algorithm_contract(prior, records)
    prior_preflight = prior.get("preflight")
    preflight = dict(prior_preflight) if isinstance(prior_preflight, dict) else {}
    preflight.setdefault("status", "unrecovered")
    preflight.setdefault("learned_policy_contract", {"status": "unrecovered"})
    preflight["algorithm_metadata_contract"] = contract
    readiness = get_algorithm_readiness(planner.algo)
    prior_readiness = prior.get("algorithm_readiness")
    latency_profile = _latency_stress_metadata(
        context.cfg.latency_stress_profile, dt=run.effective_dt
    )
    summary = {
        "status": "ok",
        "total_jobs": verdict.expected_total,
        "written": 0,
        "episodes_total": len(records),
        "recovered_from_journal": True,
        "algorithm_readiness": (
            prior_readiness
            if isinstance(prior_readiness, dict)
            else {
                "name": readiness.canonical_name if readiness is not None else planner.algo,
                "tier": readiness.tier if readiness is not None else "unknown",
                "profile": planner.benchmark_profile,
            }
        ),
        "algorithm_metadata_contract": contract,
        "preflight": preflight,
        "latency_stress_profile": latency_profile,
        "latency_stress_metrics": not_available_latency_metrics() if latency_profile else None,
        "metrics": summarize_collision_metrics(records),
    }
    availability = summarize_benchmark_availability(summary)
    if not availability.benchmark_success:
        summary["status"] = availability.availability_status
    return summary


def _recover_journal_algorithm_contract(
    prior: dict[str, Any], records: list[dict[str, Any]]
) -> dict[str, Any]:
    """Rebuild worker metadata with the same aggregation used during batch execution.

    Returns:
        Preserved static metadata and the runtime contract from the complete journal.
    """
    from robot_sf.benchmark.map_runner.map_runner_batch_runner import (  # noqa: PLC0415
        _initial_feasibility_totals,
    )
    from robot_sf.benchmark.map_runner.map_runner_batch_summary import (  # noqa: PLC0415
        apply_worker_metadata_bridge,
        build_ammv_feasibility_summary,
        build_kinematics_feasibility_summary,
    )

    prior_contract = prior.get("algorithm_metadata_contract")
    contract = dict(prior_contract) if isinstance(prior_contract, dict) else {}
    runtime_contract: dict[str, Any] = {}
    feasibility_totals = _initial_feasibility_totals()
    for row in records:
        runtime_contract = apply_worker_metadata_bridge(
            row,
            feasibility_totals=feasibility_totals,
            runtime_algorithm_contract=runtime_contract,
        ).runtime_algorithm_contract
    contract.update(runtime_contract)
    contract["kinematics_feasibility"] = build_kinematics_feasibility_summary(feasibility_totals)
    contract["ammv_feasibility"] = build_ammv_feasibility_summary(feasibility_totals)
    return contract


def _resolve_campaign_planner_batch_result(
    context: _CampaignPlannerMatrixContext,
    *,
    planner: PlannerSpec,
    run: _CampaignPlannerVariantRun,
    resume_verdict: ArmResumeVerdict | None,
) -> _CampaignPlannerBatchResult:
    """Return an executed, gated, or completed-resume arm result."""
    if resume_verdict is not None:
        if resume_verdict.verdict != "skip-complete":
            raise ValueError(
                "resume_verdict must be skip-complete when bypassing arm execution, "
                f"got {resume_verdict.verdict!r}"
            )
        if resume_verdict.episodes_path != run.episodes_path:
            raise ValueError(
                "resume-plan episodes path does not match scheduler arm path: "
                f"{resume_verdict.episodes_path} != {run.episodes_path}"
            )
        _validate_resume_runtime_identities(
            run.episodes_path,
            {
                "key": planner.key,
                "algo": planner.algo,
                "algo_config_path": planner.algo_config_path,
            },
            run.scoped_scenarios,
        )
        logger.info(
            "Skipping completed campaign arm: planner={} kinematics={} episodes={}/{}",
            planner.key,
            run.kinematics,
            resume_verdict.episodes_found,
            resume_verdict.expected_total,
        )
        summary = _completed_resume_summary(context, planner, run, resume_verdict)
        summary.setdefault("total_jobs", resume_verdict.expected_total)
        summary.setdefault("written", resume_verdict.episodes_found)
        summary.setdefault("failed_jobs", 0)
        summary.setdefault("failures", [])
        summary.setdefault("out_path", str(run.episodes_path))
        return _CampaignPlannerBatchResult(
            status=str(summary.get("status", "ok")),
            summary=summary,
            warnings=[],
        )
    if planner.availability_gate == "dependency_gated":
        return _CampaignPlannerBatchResult(
            status="not_available",
            summary=_dependency_gated_planner_summary(context, planner=planner, run=run),
            warnings=[],
        )
    return _execute_campaign_planner_batch(context, planner, run)


def _run_campaign_planner_variant(
    context: _CampaignPlannerMatrixContext,
    *,
    planner: PlannerSpec,
    kinematics: str,
    active_observation_mode: str,
    resume_verdict: ArmResumeVerdict | None = None,
) -> _CampaignPlannerVariantResult:
    """Return one planner variant's end-to-end result.

    Prepares, executes or resumes, and aggregates one variant, returning its run
    entries, planner rows, warnings, and seed-variability records.
    """

    cfg = context.cfg
    run_entries: list[dict[str, Any]] = []
    planner_rows: list[dict[str, Any]] = []
    warnings: list[str] = []
    stop_requested = False
    run = _prepare_campaign_planner_variant_run(
        context,
        planner=planner,
        kinematics=kinematics,
        active_observation_mode=active_observation_mode,
        log_run=resume_verdict is None and planner.availability_gate != "dependency_gated",
    )

    planner_started_at_utc = _utc_now()
    planner_start = time.perf_counter()
    batch_result = _resolve_campaign_planner_batch_result(
        context,
        planner=planner,
        run=run,
        resume_verdict=resume_verdict,
    )
    status = batch_result.status
    summary = batch_result.summary
    warnings.extend(batch_result.warnings)
    if resume_verdict is None:
        planner_finished_at_utc = _utc_now()
        runtime_sec = float(max(1e-9, time.perf_counter() - planner_start))
        episodes_written = int(summary.get("written", 0))
    else:
        planner_started_at_utc = str(summary.get("started_at_utc") or planner_started_at_utc)
        planner_finished_at_utc = str(summary.get("finished_at_utc") or planner_started_at_utc)
        runtime_sec = float(summary.get("runtime_sec", 0.0))
        episodes_written = int(summary.get("written", 0))
    summary["status"] = status
    summary["started_at_utc"] = planner_started_at_utc
    summary["finished_at_utc"] = planner_finished_at_utc
    summary["runtime_sec"] = runtime_sec
    summary["episodes_per_second"] = (episodes_written / runtime_sec) if runtime_sec > 0 else 0.0
    summary["kinematics"] = kinematics
    summary["benchmark_availability"] = availability_payload(summary)

    records: list[dict[str, Any]] = []
    if run.episodes_path.exists() and run.episodes_path.stat().st_size > 0:
        records = read_jsonl(str(run.episodes_path))
        summary["episodes_total"] = len(records)
    _write_json(run.planner_dir / "summary.json", summary)
    if context.inventory is not None:
        aggregates = _aggregate_arm_records(
            context, run, planner, records, warnings, aggregate=status == "ok"
        )
        seed_variability_records = _arm_seed_variability_records(
            records, planner, kinematics, status
        )
    else:
        # Unregistered arms report aggregates for partial records and keep aggregation warnings.
        seed_variability_records = _arm_seed_variability_records(
            records, planner, kinematics, status
        )
        aggregates = _aggregate_arm_records(
            context, run, planner, records, warnings, aggregate=True
        )

    row = _planner_report_row(
        planner,
        summary,
        aggregates,
        kinematics=kinematics,
        synthetic_actuation_profile=cfg.synthetic_actuation_profile,
        records=records,
    )
    planner_rows.append(row)

    if status in {"failed", "partial-failure"}:
        reason = str(row.get("most_likely_failure_reason", "")).strip() or "unspecified"
        warnings.append(
            "Planner failure recorded: "
            f"planner='{planner.key}' kinematics='{kinematics}' status='{status}' "
            f"most_likely_reason='{reason}'"
        )
    elif classify_planner_row_status(status) == "accepted_unavailable":
        reason = str(row.get("availability_reason", "")).strip() or "unspecified"
        warnings.append(
            "Accepted unavailable planner row recorded: "
            f"planner='{planner.key}' kinematics='{kinematics}' status='{status}' "
            f"availability_reason='{reason}'"
        )

    run_entries.append(
        {
            "planner": {
                "key": planner.key,
                "algo": planner.algo,
                "human_model_variant": planner.human_model_variant,
                "human_model_source": planner.human_model_source,
                "planner_group": planner.planner_group,
                "benchmark_profile": planner.benchmark_profile,
                "kinematics": kinematics,
                "algo_config_path": (
                    _repo_relative(planner.algo_config_path)
                    if planner.algo_config_path is not None
                    else None
                ),
                "socnav_missing_prereq_policy": planner.socnav_missing_prereq_policy,
                "adapter_impact_eval": planner.adapter_impact_eval,
                "observation_mode": active_observation_mode,
                "workers": run.effective_workers,
                "horizon": run.effective_horizon,
                "dt": run.effective_dt,
            },
            "status": status,
            "started_at_utc": planner_started_at_utc,
            "finished_at_utc": planner_finished_at_utc,
            "runtime_sec": runtime_sec,
            "episodes_path": _repo_relative(run.episodes_path),
            "summary_path": _repo_relative(run.planner_dir / "summary.json"),
            "summary": summary,
            "aggregates": aggregates,
        },
    )

    if classify_planner_row_status(status) == "unexpected_failure" and cfg.stop_on_failure:
        logger.warning(
            "Campaign stop_on_failure triggered: planner key={} kinematics={} status={} "
            "(halting remaining planners).",
            planner.key,
            kinematics,
            status,
        )
        if status == "partial-failure":
            warnings.append(
                (
                    "Campaign halted early: planner "
                    f"'{planner.key}' ({kinematics}) had partial failures "
                    f"({int(summary.get('failed_jobs', 0))} failed jobs); "
                    "stop_on_failure=true"
                ),
            )
        stop_requested = True
    return _CampaignPlannerVariantResult(
        run_entries=run_entries,
        planner_rows=planner_rows,
        warnings=warnings,
        seed_variability_records=seed_variability_records,
        stop_requested=stop_requested,
    )


def _build_subprocess_arm_params(
    context: _CampaignPlannerMatrixContext,
    *,
    planner: PlannerSpec,
    kinematics: str,
    active_observation_mode: str,
    run: _CampaignPlannerVariantRun,
    scoped_scenarios_path: Path,
) -> str:
    """Build and serialize subprocess arm parameters for one planner variant.

    Returns:
        JSON string ready to pass as subprocess stdin.
    """
    from robot_sf.benchmark.camera_ready.resource_lifecycle import (  # noqa: PLC0415
        _serialize_subprocess_arm_params,
        _SubprocessArmParams,
    )

    cfg = context.cfg
    arm_params = _SubprocessArmParams(
        planner_key=planner.key,
        planner_algo=planner.algo,
        planner_human_model_variant=planner.human_model_variant,
        planner_human_model_source=planner.human_model_source,
        planner_group=planner.planner_group,
        benchmark_profile=planner.benchmark_profile,
        socnav_missing_prereq_policy=(
            "fail-fast"
            if cfg.checkpoint_provenance_enforcement == "error"
            else planner.socnav_missing_prereq_policy
        ),
        adapter_impact_eval=planner.adapter_impact_eval,
        kinematics=kinematics,
        observation_mode=active_observation_mode,
        workers=run.effective_workers,
        horizon=run.effective_horizon,
        dt=run.effective_dt,
        scenario_matrix_path=cfg.scenario_matrix_path,
        episodes_path=run.episodes_path,
        summary_path=run.planner_dir / "summary.json",
        record_forces=cfg.record_forces,
        record_planner_decision_trace=cfg.record_planner_decision_trace,
        record_simulation_step_trace=cfg.record_simulation_step_trace,
        observation_noise=cfg.observation_noise,
        synthetic_actuation_profile=cfg.synthetic_actuation_profile,
        latency_stress_profile=cfg.latency_stress_profile,
        snqi_weights=context.snqi_weights,
        snqi_baseline=context.snqi_baseline,
        algo_config_path=planner.algo_config_path,
        resume=cfg.resume,
        scoped_scenarios_path=scoped_scenarios_path,
        safety_wrapper=_resolve_arm_safety_wrapper(cfg=cfg, planner=planner),
        retained_metric_contract_path=cfg.retained_metric_contract_path,
    )
    # The Path-typed fields on _SubprocessArmParams must be str-converted before
    # json.dumps or the handoff crashes (issue #4957); _serialize_subprocess_arm_params
    # is the single serialization point and is covered by a regression test.
    return _serialize_subprocess_arm_params(arm_params)


def _parse_subprocess_output(
    proc: subprocess.CompletedProcess[str],
) -> tuple[dict[str, Any], dict[str, Any], list[str]]:
    """Parse subprocess stdout into structured result components.

    Returns:
        Tuple of (summary, cleanup_metrics, warnings).
    """
    warnings: list[str] = []
    try:
        subprocess_result = json.loads(proc.stdout.strip())
    except json.JSONDecodeError as exc:
        logger.error("Failed to parse subprocess output: {}", exc)
        summary = {
            "status": "failed",
            "error": f"Failed to parse subprocess output: {exc}",
            "total_jobs": 0,
            "written": 0,
            "failed_jobs": 0,
            "failures": [],
        }
        warnings = [f"Subprocess output parse failed: {exc}"]
        return summary, {}, warnings

    summary = subprocess_result.get("summary", {})
    cleanup_metrics = subprocess_result.get("cleanup_metrics", {})
    warnings.extend(subprocess_result.get("warnings", []))
    return summary, cleanup_metrics, warnings


def _preregistered_arm_rows(
    context: _CampaignPlannerMatrixContext,
    planner: PlannerSpec,
    kinematics: str,
    episodes_path: Path,
    records: list[dict[str, Any]],
) -> list[EpisodeKey] | None:
    """Check and annotate an opted-in arm before it reaches the aggregator.

    Returns:
        The arm's keys for the post-aggregation check, if preregistered.
    """
    if context.inventory is None:
        return None
    return retain_arm_identity(
        inventory=context.inventory,
        planner=planner.key,
        kinematics=kinematics,
        weight_sha256=context.weight_hashes[planner.key],
        rows=records,
        episodes_path=episodes_path,
    )


def _aggregate_arm_records(
    context: _CampaignPlannerMatrixContext,
    run: _CampaignPlannerVariantRun,
    planner: PlannerSpec,
    records: list[dict[str, Any]],
    warnings: list[str],
    *,
    aggregate: bool,
) -> dict[str, Any] | None:
    """Return arm aggregates after checking the keys on both sides of aggregation."""
    expected = _preregistered_arm_rows(context, planner, run.kinematics, run.episodes_path, records)
    result = None
    if aggregate and records:
        try:
            result = context.dependencies.compute_aggregates_with_ci(
                records,
                group_by="scenario_params.algo",
                bootstrap_samples=context.cfg.bootstrap_samples,
                bootstrap_confidence=context.cfg.bootstrap_confidence,
                bootstrap_seed=context.cfg.bootstrap_seed,
            )
        except (RuntimeError, ValueError, OSError, KeyError, TypeError) as exc:
            if expected is not None:
                raise
            warnings.append(
                f"Aggregation failed for planner '{planner.key}' ({run.kinematics}): {exc}",
            )
    if expected is not None:
        check_aggregated_arm(records, expected, planner.key, run.kinematics)
        if result is not None:
            eligibility = result.get("_meta", {}).get("evidence_eligibility", {})
            if eligibility.get("input_record_count") != len(expected):
                raise ValueError(
                    f"Aggregate input count differs from episode inventory for {planner.key}"
                )
    return result


def _collect_subprocess_episodes(
    run: _CampaignPlannerVariantRun,
    *,
    planner: PlannerSpec,
    kinematics: str,
    status: str,
    context: _CampaignPlannerMatrixContext,
    warnings: list[str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any] | None]:
    """Read episode records and compute aggregates for a subprocess arm.

    Returns:
        Tuple of (records, seed_variability_records, aggregates).
    """
    records = read_jsonl(str(run.episodes_path)) if run.episodes_path.is_file() else []
    aggregates = _aggregate_arm_records(
        context, run, planner, records, warnings, aggregate=status == "ok"
    )
    return records, _arm_seed_variability_records(records, planner, kinematics, status), aggregates


def _arm_seed_variability_records(
    records: list[dict[str, Any]], planner: PlannerSpec, kinematics: str, status: str
) -> list[dict[str, Any]]:
    """Prepare successful rows for campaign-wide integrity and reporting.

    Returns:
        Copies with arm metadata, or no rows for an unsuccessful arm.
    """
    if status != "ok":
        return []
    return [
        {
            **record,
            "planner_key": planner.key,
            "planner_group": planner.planner_group,
            "benchmark_profile": planner.benchmark_profile,
            "kinematics": kinematics,
        }
        for record in records
    ]


def _build_subprocess_run_entry(
    *,
    planner: PlannerSpec,
    kinematics: str,
    active_observation_mode: str,
    run: _CampaignPlannerVariantRun,
    status: str,
    summary: dict[str, Any],
    aggregates: dict[str, Any] | None,
    cleanup_metrics: dict[str, Any],
) -> dict[str, Any]:
    """Build the run-entry dict for a subprocess-isolated arm.

    Returns:
        Run entry dict with planner metadata, status, and subprocess isolation marker.
    """
    planner_started_at_utc = summary.get("started_at_utc", _utc_now())
    planner_finished_at_utc = summary.get("finished_at_utc", _utc_now())
    runtime_sec = summary.get("runtime_sec", 0.0)
    return {
        "planner": {
            "key": planner.key,
            "algo": planner.algo,
            "human_model_variant": planner.human_model_variant,
            "human_model_source": planner.human_model_source,
            "planner_group": planner.planner_group,
            "benchmark_profile": planner.benchmark_profile,
            "kinematics": kinematics,
            "algo_config_path": (
                _repo_relative(planner.algo_config_path)
                if planner.algo_config_path is not None
                else None
            ),
            "socnav_missing_prereq_policy": planner.socnav_missing_prereq_policy,
            "adapter_impact_eval": planner.adapter_impact_eval,
            "observation_mode": active_observation_mode,
            "workers": run.effective_workers,
            "horizon": run.effective_horizon,
            "dt": run.effective_dt,
        },
        "status": status,
        "started_at_utc": planner_started_at_utc,
        "finished_at_utc": planner_finished_at_utc,
        "runtime_sec": runtime_sec,
        "episodes_path": _repo_relative(run.episodes_path),
        "summary_path": _repo_relative(run.planner_dir / "summary.json"),
        "summary": summary,
        "aggregates": aggregates,
        "subprocess_isolation": True,
        "gpu_cleanup": cleanup_metrics,
    }


def _execute_subprocess_arm(
    context: _CampaignPlannerMatrixContext,
    *,
    planner: PlannerSpec,
    kinematics: str,
    active_observation_mode: str,
    run: _CampaignPlannerVariantRun,
) -> subprocess.CompletedProcess[str]:
    """Serialize scenarios, build arm params, and execute the subprocess worker.

    Returns:
        Completed subprocess result.
    """
    # Hand the worker the fully-prepared scenario list rather than letting it
    # re-load the matrix: the preparation above (campaign loader + kinematics
    # scoping) carries map_file normalization, seed overrides, candidate
    # filtering, AMV overrides, horizon schedules, and holonomic_command_mode,
    # and the worker must execute exactly the same episodes the in-process
    # path would (Slurm jobs 13372/13373 failed every episode without this).
    scoped_scenarios_path = run.planner_dir / "scoped_scenarios.json"
    scoped_scenarios_path.write_text(
        json.dumps(run.scoped_scenarios, default=str),
        encoding="utf-8",
    )
    arm_params_json = _build_subprocess_arm_params(
        context,
        planner=planner,
        kinematics=kinematics,
        active_observation_mode=active_observation_mode,
        run=run,
        scoped_scenarios_path=scoped_scenarios_path,
    )
    proc = subprocess.run(
        [sys.executable, "-m", "robot_sf.benchmark.camera_ready.resource_lifecycle"],
        input=arm_params_json,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        logger.error(
            "Subprocess arm exited non-zero: planner={} kinematics={} returncode={} stderr={}; "
            "attempting to parse its structured result",
            planner.key,
            kinematics,
            proc.returncode,
            proc.stderr,
        )
    return proc


def _check_subprocess_stop_on_failure(
    cfg: CampaignConfig,
    *,
    planner: PlannerSpec,
    kinematics: str,
    status: str,
    warnings: list[str],
) -> bool:
    """Check whether stop_on_failure should halt remaining planners.

    Returns:
        True if the campaign should stop.
    """
    if classify_planner_row_status(status) == "unexpected_failure" and cfg.stop_on_failure:
        logger.warning(
            "Campaign stop_on_failure triggered: planner key={} kinematics={} status={} "
            "(halting remaining planners).",
            planner.key,
            kinematics,
            status,
        )
        warnings.append(
            f"Campaign halted by subprocess arm failure: planner='{planner.key}' "
            f"kinematics='{kinematics}' status='{status}'"
        )
        return True
    return False


def _run_campaign_planner_variant_subprocess(
    context: _CampaignPlannerMatrixContext,
    *,
    planner: PlannerSpec,
    kinematics: str,
    active_observation_mode: str,
) -> _CampaignPlannerVariantResult:
    """Run a single planner/kinematics arm via subprocess isolation.

    This variant spawns a subprocess to execute one arm. When the subprocess
    exits, the OS reclaims all GPU memory regardless of planner implementation
    details. This is the robust fix for issue #4826.

    Args:
        context: Campaign matrix context with config and dependencies.
        planner: Planner specification.
        kinematics: Kinematics variant to run.
        active_observation_mode: Observation mode for this run.

    Returns:
        Campaign variant result with run_entries, planner_rows, etc.
    """
    cfg = context.cfg
    run = _prepare_campaign_planner_variant_run(
        context,
        planner=planner,
        kinematics=kinematics,
        active_observation_mode=active_observation_mode,
        log_run=True,
    )
    proc = _execute_subprocess_arm(
        context,
        planner=planner,
        kinematics=kinematics,
        active_observation_mode=active_observation_mode,
        run=run,
    )
    summary, cleanup_metrics, warnings = _parse_subprocess_output(proc)
    status = summary.get("status", "unknown")
    records, seed_variability_records, aggregates = _collect_subprocess_episodes(
        run,
        planner=planner,
        kinematics=kinematics,
        status=status,
        context=context,
        warnings=warnings,
    )
    row = _planner_report_row(
        planner,
        summary,
        aggregates,
        kinematics=kinematics,
        synthetic_actuation_profile=cfg.synthetic_actuation_profile,
        records=records,
    )
    run_entry = _build_subprocess_run_entry(
        planner=planner,
        kinematics=kinematics,
        active_observation_mode=active_observation_mode,
        run=run,
        status=status,
        summary=summary,
        aggregates=aggregates,
        cleanup_metrics=cleanup_metrics,
    )
    stop_requested = _check_subprocess_stop_on_failure(
        cfg, planner=planner, kinematics=kinematics, status=status, warnings=warnings
    )
    return _CampaignPlannerVariantResult(
        run_entries=[run_entry],
        planner_rows=[row],
        warnings=warnings,
        seed_variability_records=seed_variability_records,
        stop_requested=stop_requested,
    )


def _run_campaign_planner_matrix(  # noqa: PLR0913 - explicit runtime inputs
    *,
    cfg: CampaignConfig,
    scenarios: list[Any],
    snqi_weights: dict[str, Any] | None,
    snqi_baseline: dict[str, Any] | None,
    runs_dir: Path,
    dependencies: _CampaignRuntimeDependencies,
    arm_isolation: str | None = None,
    resume_verdicts: list[ArmResumeVerdict] | None = None,
    inventory: dict[str, Any] | None = None,
    weight_hashes: dict[str, str | None] | None = None,
) -> _CampaignPlannerRunResults:
    """Run the planner matrix with optional arm isolation override.

    Args:
        cfg: Campaign configuration.
        scenarios: Scenario list to run.
        snqi_weights: Optional SNQI weights dict.
        snqi_baseline: Optional SNQI baseline dict.
        runs_dir: Output directory for run results.
        dependencies: Runtime dependency collaborators.
        arm_isolation: Optional override for arm isolation mode ("in_process" or "subprocess").
            If None, uses cfg.arm_isolation (issue #4826).
        resume_verdicts: Per-arm resume plan used to bypass completed arms.
        inventory: Preregistered episode manifest for opted-in campaigns.
        weight_hashes: Local checkpoint digests keyed by planner arm.

    Returns:
        Campaign planner run results with run_entries, planner_rows, warnings, and
        seed_variability_records.
    """
    run_entries: list[dict[str, Any]] = []
    planner_rows: list[dict[str, Any]] = []
    warnings: list[str] = []
    seed_variability_records: list[dict[str, Any]] = []
    kinematics_matrix = _kinematics_matrix_or_default(cfg.kinematics_matrix)
    # Use arm_isolation override if provided, otherwise use cfg value
    effective_arm_isolation = arm_isolation if arm_isolation is not None else cfg.arm_isolation
    context = _CampaignPlannerMatrixContext(
        cfg=cfg,
        scenarios=scenarios,
        snqi_weights=snqi_weights,
        snqi_baseline=snqi_baseline,
        runs_dir=runs_dir,
        dependencies=dependencies,
        inventory=inventory,
        weight_hashes=weight_hashes or {},
    )
    resume_by_arm = {
        (verdict.planner_key, verdict.kinematics): verdict for verdict in (resume_verdicts or [])
    }
    stop_requested = False

    for planner in cfg.planners:
        if not planner.enabled:
            continue
        active_observation_mode = planner.observation_mode or cfg.observation_mode
        for kinematics in kinematics_matrix:
            resume_verdict = resume_by_arm.get((planner.key, kinematics))
            # Dispatch based on arm_isolation mode (issue #4826)
            use_subprocess = effective_arm_isolation == "subprocess"

            if resume_verdict is not None and resume_verdict.verdict == "skip-complete":
                variant_result = _run_campaign_planner_variant(
                    context,
                    planner=planner,
                    kinematics=kinematics,
                    active_observation_mode=active_observation_mode,
                    resume_verdict=resume_verdict,
                )
            elif use_subprocess:
                logger.info(
                    "Running arm with subprocess isolation: planner={} kinematics={}",
                    planner.key,
                    kinematics,
                )
                variant_result = _run_campaign_planner_variant_subprocess(
                    context,
                    planner=planner,
                    kinematics=kinematics,
                    active_observation_mode=active_observation_mode,
                )
            else:
                try:
                    variant_result = _run_campaign_planner_variant(
                        context,
                        planner=planner,
                        kinematics=kinematics,
                        active_observation_mode=active_observation_mode,
                    )
                finally:
                    # Clean up GPU memory and Python refs after each arm to prevent
                    # VRAM/RSS leaks across campaign iterations (issue #4826).
                    # Runs even if the arm raised — keeps the next arm from inheriting
                    # leaked CUDA allocations.
                    memory_metrics = _cleanup_gpu_memory_between_arms(
                        planner_key=planner.key,
                        kinematics=kinematics,
                    )
                # Attach diagnostics to the run entry created by this variant.
                if variant_result.run_entries:
                    variant_result.run_entries[-1]["gpu_cleanup"] = memory_metrics

            run_entries.extend(variant_result.run_entries)
            planner_rows.extend(variant_result.planner_rows)
            warnings.extend(variant_result.warnings)
            seed_variability_records.extend(variant_result.seed_variability_records)

            if variant_result.stop_requested:
                stop_requested = True
                break
        if stop_requested:
            break
    return _CampaignPlannerRunResults(
        run_entries=run_entries,
        planner_rows=planner_rows,
        warnings=warnings,
        seed_variability_records=seed_variability_records,
    )


def _build_skipped_combo_rows(run_entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return one row per run entry whose preflight was skipped.

    Records planner key, algo, kinematics, and the skip reason for reporting.
    """

    skipped_combo_rows: list[dict[str, Any]] = []
    for entry in run_entries:
        summary = entry.get("summary", {})
        if not isinstance(summary, dict):
            continue
        preflight = summary.get("preflight")
        if not isinstance(preflight, dict):
            continue
        if str(preflight.get("status", "")).lower() != "skipped":
            continue
        skipped_combo_rows.append(
            {
                "planner_key": str((entry.get("planner") or {}).get("key", "unknown")),
                "algo": str((entry.get("planner") or {}).get("algo", "unknown")),
                "kinematics": str((entry.get("planner") or {}).get("kinematics", "unknown")),
                "reason": str(
                    preflight.get("compatibility_reason")
                    or preflight.get("error")
                    or "unspecified skip reason"
                ),
            }
        )
    return skipped_combo_rows


def _runtime_checkpoint_record(
    entry: dict[str, Any], provenance: dict[str, Any]
) -> dict[str, Any] | None:
    """Return one kinematics-specific runtime checkpoint record when observable."""
    summary = entry.get("summary")
    planner_entry = entry.get("planner")
    if not isinstance(summary, dict) or not isinstance(planner_entry, dict):
        return None
    contract = summary.get("algorithm_metadata_contract")
    runtime = contract.get("checkpoint_provenance") if isinstance(contract, dict) else None
    planner_runtime = contract.get("planner_runtime") if isinstance(contract, dict) else None
    if not isinstance(runtime, dict) and isinstance(planner_runtime, dict):
        runtime = planner_runtime.get("checkpoint_provenance")
    if not isinstance(runtime, dict):
        foresight = contract.get("foresight_prediction") if isinstance(contract, dict) else None
        if not isinstance(foresight, dict) and isinstance(planner_runtime, dict):
            foresight = planner_runtime.get("foresight_prediction")
        if isinstance(foresight, dict):
            load_status = str(foresight.get("load_status", "")).strip().lower()
            fallback_used = foresight.get("fallback_used")
            observed_sha = foresight.get("observed_checkpoint_sha256")
            requested_sha = foresight.get("requested_checkpoint_sha256")
            # A configured constant-velocity predictor requests no checkpoint: there is no
            # load to succeed or fail, so the outcome stays unobserved, not failed.
            not_required = load_status == "not_required"
            runtime = {
                "model_id": foresight.get("requested_model_id"),
                "checkpoint_sha256": observed_sha or requested_sha,
                "hash_source": (
                    None
                    if not_required
                    else ("runtime_observed" if observed_sha else "registry_declared")
                ),
                "load_succeeded": (
                    None if not_required else load_status == "loaded" and fallback_used is False
                ),
                "fallback_triggered": fallback_used,
                "load_status": load_status or "unknown",
                "load_error": foresight.get("load_error"),
            }
    if not isinstance(runtime, dict):
        preflight = summary.get("preflight")
        if isinstance(preflight, dict) and preflight.get("status") == "fallback":
            runtime = {
                "model_id": provenance.get("model_id"),
                "checkpoint_sha256": provenance.get("checkpoint_sha256"),
                "load_succeeded": False,
                "fallback_triggered": True,
                "load_status": "fallback",
                "load_error": preflight.get("error"),
            }
        else:
            return None
    return {
        **runtime,
        "kinematics": planner_entry.get("kinematics"),
        "run_status": entry.get("status"),
    }


def _update_checkpoint_reference_runtime(
    provenance: dict[str, Any],
    runtime_records: list[dict[str, Any]],
    *,
    runtime_complete: bool,
) -> None:
    """Fold matching runtime outcomes into preflight checkpoint references."""
    references = provenance.get("references")
    if not isinstance(references, list):
        return
    for reference in references:
        if not isinstance(reference, dict):
            continue
        model_id = reference.get("model_id")
        matching = [
            item
            for item in runtime_records
            if isinstance(item, dict) and item.get("model_id") == model_id
        ]
        if not matching:
            continue
        if not runtime_complete:
            matching.append({})
        reference["load_succeeded"] = _aggregate_load_succeeded(matching)
        reference["fallback_triggered"] = _aggregate_fallback_triggered(matching)
        if reference["fallback_triggered"] is True:
            reference["load_status"] = "fallback"
        elif reference["load_succeeded"] is False:
            reference["load_status"] = "load_failed"
        elif reference["load_succeeded"] is True and reference["fallback_triggered"] is False:
            reference["load_status"] = "loaded"
        else:
            reference["load_status"] = "runtime_not_observed"


def _aggregate_load_succeeded(runtime_records: list[dict[str, Any]]) -> bool | None:
    """Aggregate load observations without discarding unknown or malformed values.

    Returns:
        True for all-loaded, False for an observed failure, or None when unresolved.
    """
    values = [item.get("load_succeeded") for item in runtime_records]
    if any(value is False for value in values):
        return False
    if values and all(value is True for value in values):
        return True
    return None


def _aggregate_fallback_triggered(runtime_records: list[dict[str, Any]]) -> bool | None:
    """Aggregate fallback observations without discarding unknown or malformed values.

    Returns:
        True for an observed fallback, False for all-clear, or None when unresolved.
    """
    values = [item.get("fallback_triggered") for item in runtime_records]
    if any(value is True for value in values):
        return True
    if values and all(value is False for value in values):
        return False
    return None


def _summarize_checkpoint_runtime(provenance: dict[str, Any]) -> None:
    """Summarize kinematics-specific load results on the planner-level block."""
    raw_runtime_records = provenance.get("runtime")
    if not isinstance(raw_runtime_records, list) or not raw_runtime_records:
        return
    runtime_records = [item for item in raw_runtime_records if isinstance(item, dict)]
    runtime_complete = len(runtime_records) == len(raw_runtime_records)
    aggregate_records = runtime_records if runtime_complete else [*runtime_records, {}]
    provenance["load_succeeded"] = _aggregate_load_succeeded(aggregate_records)
    provenance["fallback_triggered"] = _aggregate_fallback_triggered(aggregate_records)
    runtime_hashes = {
        str(item["checkpoint_sha256"])
        for item in runtime_records
        if item.get("checkpoint_sha256") is not None
    }
    if len(runtime_hashes) == 1:
        provenance["checkpoint_sha256"] = runtime_hashes.pop()
    if provenance["fallback_triggered"] is True:
        provenance["status"] = "fallback"
    elif provenance["load_succeeded"] is False:
        provenance["status"] = "load_failed"
    elif provenance["load_succeeded"] is True and provenance["fallback_triggered"] is False:
        provenance["status"] = "loaded"
    else:
        provenance["status"] = "runtime_not_observed"
    _update_checkpoint_reference_runtime(
        provenance,
        runtime_records,
        runtime_complete=runtime_complete,
    )


def _finalize_checkpoint_provenance(
    manifest_payload: dict[str, Any], run_entries: list[dict[str, Any]]
) -> None:
    """Fold runtime load/fallback diagnostics into each manifest planner arm in place."""
    planners = manifest_payload.get("planners")
    if not isinstance(planners, list):
        return
    by_key = {str(planner.get("key")): planner for planner in planners if isinstance(planner, dict)}
    for entry in run_entries:
        planner_entry = entry.get("planner")
        if not isinstance(planner_entry, dict):
            continue
        planner = by_key.get(str(planner_entry.get("key")))
        provenance = planner.get("checkpoint_provenance") if isinstance(planner, dict) else None
        if not isinstance(provenance, dict) or provenance.get("status") == "not_applicable":
            continue
        runtime = _runtime_checkpoint_record(entry, provenance)
        if not isinstance(runtime, dict):
            continue
        provenance.setdefault("runtime", []).append(runtime)
        planner_entry["checkpoint_provenance"] = runtime

    for planner in planners:
        provenance = planner.get("checkpoint_provenance") if isinstance(planner, dict) else None
        if isinstance(provenance, dict):
            _summarize_checkpoint_runtime(provenance)


def _emit_resume_plan_preflight(
    *,
    cfg: CampaignConfig,
    campaign_id: str,
    config_hash: str,
    campaign_root: Path,
    runs_dir: Path,
    scenarios: list[Any],
) -> list[ArmResumeVerdict]:
    """Emit a resume plan before a resumed campaign executes (issue #5392).

    When ``cfg.resume`` is enabled and any arm directory already exists, this
    verifies the campaign context matches and writes ``resume_plan.json`` so the
    operator can sanity-check projected walltime.

    Returns:
        Per-arm resume verdicts, or an empty list when no prior arms exist.

    Raises:
        ResumeMismatchError: If the campaign-id or config-hash on disk does not
            match the current invocation.
    """
    if not cfg.resume:
        return []

    has_prior_arms = any(r.is_dir() for r in runs_dir.iterdir()) if runs_dir.exists() else False
    if not has_prior_arms:
        return []

    # Fail-closed context check before any work begins.
    verify_resume_context(
        campaign_root,
        campaign_id=campaign_id,
        config_hash=config_hash,
    )

    # Build plan from existing arm directories.
    planners = [
        {
            "key": planner.key,
            "algo": planner.algo,
            "algo_config_path": planner.algo_config_path,
            "enabled": planner.enabled,
        }
        for planner in cfg.planners
    ]
    kinematics = list(cfg.kinematics_matrix) or ("differential_drive",)
    verdicts = build_resume_plan(
        runs_dir,
        planners=planners,
        kinematics_matrix=list(kinematics),
        scenarios=scenarios,
        scenario_path=getattr(cfg, "scenario_matrix_path", None),
    )

    emit_resume_plan_log(verdicts)
    write_resume_plan(
        campaign_root,
        config_hash=config_hash,
        campaign_id=campaign_id,
        verdicts=verdicts,
    )
    return verdicts


@dataclass(frozen=True)
class _CampaignPreflightPaths:
    """Unpacked filesystem paths and metadata from campaign preflight."""

    campaign_id: str
    campaign_root: Path
    reports_dir: Path
    validate_config_path: Path
    preview_scenarios_path: Path
    matrix_summary_json_path: Path
    matrix_summary_csv_path: Path
    amv_coverage_json_path: Path
    amv_coverage_md_path: Path
    comparability_json_path: Path | None
    comparability_md_path: Path | None
    tuning_ledger_path: Path
    manifest_payload: dict[str, Any]
    amv_summary: dict[str, Any]
    campaign_started_at_utc: str
    scenarios: list[Any]
    resolved_seeds: list[Any]
    scenario_hash: str
    git_meta: dict[str, Any]
    config_hash: str


@dataclass(frozen=True)
class _CampaignOutcomeState:
    """Computed campaign outcome, status, and success determination."""

    campaign_finished_at_utc: str
    runtime_sec: float
    total_episodes: int
    campaign_outcome: Any
    successful_runs: int
    campaign_status_axes: Any
    row_status_summary: dict[str, Any]
    success_counters: dict[str, Any]
    campaign_evidence_status: str
    campaign_status: str
    campaign_status_reason: str
    campaign_exit_code: int
    benchmark_success: bool


@dataclass(frozen=True)
class _CampaignReportArtifacts:
    """Intermediate results from the report-writing phase of the orchestrator."""

    outcome: _CampaignOutcomeState
    snqi: _SnqiSectionResult | None
    seed_variability_payload: dict[str, Any]
    summary_json_path: Path
    report_md_path: Path
    credibility_scorecard_json_path: Path
    csv_path: Path
    md_table_path: Path
    core_csv_path: Path
    core_md_path: Path
    experimental_csv_path: Path
    experimental_md_path: Path
    arm_identity_csv_path: Path
    arm_identity_md_path: Path
    scenario_csv_path: Path
    scenario_md_path: Path
    family_csv_path: Path
    family_md_path: Path
    parity_csv_path: Path
    parity_md_path: Path
    skipped_csv_path: Path
    skipped_md_path: Path
    seed_variability_json_path: Path
    seed_variability_csv_path: Path
    seed_episode_rows_csv_path: Path
    statistical_sufficiency_json_path: Path
    actuation_envelope_json_path: Path | None
    actuation_envelope_md_path: Path | None


@dataclass(frozen=True)
class _SnqiSectionResult:
    """Result of the SNQI diagnostics evaluation and artifact writing."""

    snqi_diagnostics_json_path: Path
    snqi_diagnostics_md_path: Path
    snqi_sensitivity_csv_path: Path
    contract_eval: Any
    positioning: dict[str, Any]
    snqi_hard_fail: bool
    soft_contract_warning: bool
    weights_sha256: str
    baseline_sha256: str
    baseline_for_eval: dict[str, Any]
    baseline_source: str
    baseline_adjustments: int


def _snqi_public_payload(payload: Any, snqi: _SnqiSectionResult | None) -> Any:
    """Omit legacy score fields throughout outputs when no legacy basis was declared.

    Returns:
        The legacy-bearing payload, or its recursively filtered acquisition form.
    """
    if snqi is not None:
        return payload
    if isinstance(payload, dict):
        return {
            key: _snqi_public_payload(value, None)
            for key, value in payload.items()
            if not (
                (key.startswith("snqi") and not key.startswith("snqi_v2")) or key == "mean_snqi"
            )
        }
    if isinstance(payload, list):
        return [_snqi_public_payload(value, None) for value in payload if value != "snqi"]
    return payload


def _unpack_campaign_preflight(prepared: dict[str, Any]) -> _CampaignPreflightPaths:
    """Unpack the preflight result dict into a typed paths container.

    Returns:
        Typed container with all preflight paths and metadata.
    """
    return _CampaignPreflightPaths(
        campaign_id=str(prepared["campaign_id"]),
        campaign_root=Path(prepared["campaign_root"]),
        reports_dir=Path(prepared["reports_dir"]),
        validate_config_path=Path(prepared["validate_config_path"]),
        preview_scenarios_path=Path(prepared["preview_scenarios_path"]),
        matrix_summary_json_path=Path(prepared["matrix_summary_json_path"]),
        matrix_summary_csv_path=Path(prepared["matrix_summary_csv_path"]),
        amv_coverage_json_path=Path(prepared["amv_coverage_json_path"]),
        amv_coverage_md_path=Path(prepared["amv_coverage_md_path"]),
        comparability_json_path=(
            Path(path) if (path := prepared.get("comparability_json_path")) else None
        ),
        comparability_md_path=(
            Path(path) if (path := prepared.get("comparability_md_path")) else None
        ),
        tuning_ledger_path=Path(prepared["tuning_ledger_path"]),
        manifest_payload=dict(prepared["manifest_payload"]),
        amv_summary=dict(prepared["amv_summary"]),
        campaign_started_at_utc=str(prepared["created_at_utc"]),
        scenarios=list(prepared["scenarios"]),
        resolved_seeds=list(prepared["resolved_seeds"]),
        scenario_hash=str(prepared["scenario_hash"]),
        git_meta=dict(prepared["git_meta"]),
        config_hash=str(prepared["config_hash"]),
    )


def _post_run_integrity_and_fairness(
    cfg: CampaignConfig,
    *,
    manifest_payload: dict[str, Any],
    run_entries: list[dict[str, Any]],
    planner_rows: list[dict[str, Any]],
    warnings: list[str],
    scenarios: list[Any],
    resolved_seeds: list[Any],
    campaign_root: Path,
) -> tuple[dict[str, Any], dict[str, Any], Any]:
    """Finalize checkpoint provenance, validate integrity, and emit fairness annotations.

    Returns:
        Tuple of (campaign_integrity, arm_rollup, fairness_report).
    """
    _finalize_checkpoint_provenance(manifest_payload, run_entries)
    arm_rollup = _build_arm_rollup(run_entries)
    campaign_integrity = validate_campaign_integrity(
        run_entries,
        scenarios=scenarios,
        resolved_seeds=resolved_seeds,
        campaign_root=campaign_root,
        campaign_manifest=manifest_payload,
    )
    for blocker in campaign_integrity["blockers"]:
        warnings.append(
            "Aggregate integrity blocker: "
            f"arm='{blocker['arm']}' invariant='{blocker['invariant']}'"
        )
    planner_rows.sort(
        key=lambda row: (row.get("snqi_mean", "nan") == "nan", row.get("planner_key"))
    )
    fairness_report = build_fairness_report(
        [
            {
                "algo": planner.algo,
                "observation_mode": planner.observation_mode or cfg.observation_mode,
                "tuning": asdict(planner.tuning) if planner.tuning is not None else {},
            }
            for planner in cfg.planners
            if planner.enabled
        ]
    )
    emit_fairness_annotations(fairness_report, planner_rows)
    return campaign_integrity, arm_rollup, fairness_report


def _split_planner_rows_by_group(
    cfg: CampaignConfig, planner_rows: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split planner rows into core and experimental groups.

    Returns:
        Tuple of (core_rows, experimental_rows).
    """
    if cfg.paper_facing:
        core_rows = [row for row in planner_rows if str(row.get("planner_group")) == "core"]
        experimental_rows = [row for row in planner_rows if str(row.get("planner_group")) != "core"]
    else:
        core_rows = [
            row for row in planner_rows if str(row.get("readiness_tier")) == "baseline-ready"
        ]
        experimental_rows = [
            row for row in planner_rows if str(row.get("readiness_tier")) != "baseline-ready"
        ]
    return core_rows, experimental_rows


def _score_table_headers(headers: tuple[str, ...], legacy_declared: bool) -> tuple[str, ...]:
    """Keep legacy score columns only with an explicitly declared legacy basis.

    Returns:
        Public report column names.
    """
    return tuple(key for key in headers if legacy_declared or not key.startswith("snqi"))


def _write_campaign_table_artifacts(
    cfg: CampaignConfig,
    reports_dir: Path,
    planner_rows: list[dict[str, Any]],
) -> tuple[Path, Path, Path, Path, Path, Path, Path, Path]:
    """Write main, core, experimental, and arm-identity campaign table artifacts.

    Returns:
        Tuple of (csv_path, md_table_path, core_csv_path, core_md_path,
        experimental_csv_path, experimental_md_path, arm_identity_csv_path,
        arm_identity_md_path).
    """
    # Ship the count contract beside CSV/MD/JSON through the publication payload.
    schema_path = Path(__file__).resolve().parents[1] / "schemas/campaign-table-row.v2.json"
    _write_json(reports_dir / "campaign_table.schema.json", json.loads(schema_path.read_text()))
    csv_path, md_table_path = _write_table_artifacts(
        reports_dir,
        "campaign_table",
        planner_rows,
        headers=_score_table_headers(_CAMPAIGN_TABLE_HEADERS, cfg.snqi_weights_path is not None),
    )
    core_rows, experimental_rows = _split_planner_rows_by_group(cfg, planner_rows)
    core_csv_path, core_md_path = _write_table_artifacts(
        reports_dir,
        "campaign_table_core",
        core_rows,
        headers=_score_table_headers(
            _CORE_EXPERIMENTAL_TABLE_HEADERS, cfg.snqi_weights_path is not None
        ),
    )
    experimental_csv_path, experimental_md_path = _write_table_artifacts(
        reports_dir,
        "campaign_table_experimental",
        experimental_rows,
        headers=_score_table_headers(
            _CORE_EXPERIMENTAL_TABLE_HEADERS, cfg.snqi_weights_path is not None
        ),
    )
    arm_identity_csv_path, arm_identity_md_path = _write_table_artifacts(
        reports_dir,
        "arm_identity",
        planner_rows,
        headers=_ARM_IDENTITY_HEADERS,
    )
    return (
        csv_path,
        md_table_path,
        core_csv_path,
        core_md_path,
        experimental_csv_path,
        experimental_md_path,
        arm_identity_csv_path,
        arm_identity_md_path,
    )


def _write_breakdown_and_parity_artifacts(
    reports_dir: Path,
    *,
    scenarios: list[Any],
    legacy_snqi_declared: bool = True,
    run_entries: list[dict[str, Any]],
    planner_rows: list[dict[str, Any]],
) -> tuple[Path, Path, Path, Path, Path, Path, Path, Path]:
    """Write scenario breakdown, family breakdown, parity, and skipped-combo tables.

    Returns:
        Tuple of (scenario_csv, scenario_md, family_csv, family_md,
        parity_csv, parity_md, skipped_csv, skipped_md).
    """
    scenario_amv_lookup = _build_scenario_amv_lookup(scenarios)
    scenario_archetype_lookup = _build_scenario_archetype_lookup(scenarios)
    scenario_rows, family_rows = _build_breakdown_rows(
        run_entries,
        scenario_amv_lookup=scenario_amv_lookup,
        scenario_archetype_lookup=scenario_archetype_lookup,
    )
    scenario_csv_path, scenario_md_path = _write_table_artifacts(
        reports_dir,
        "scenario_breakdown",
        scenario_rows,
        headers=_score_table_headers(_SCENARIO_BREAKDOWN_HEADERS, legacy_snqi_declared),
    )
    family_csv_path, family_md_path = _write_table_artifacts(
        reports_dir,
        "scenario_family_breakdown",
        family_rows,
        headers=_score_table_headers(_FAMILY_BREAKDOWN_HEADERS, legacy_snqi_declared),
    )
    parity_csv_path, parity_md_path = _write_parity_table(
        reports_dir, planner_rows, legacy_snqi_declared=legacy_snqi_declared
    )
    skipped_combo_rows = _build_skipped_combo_rows(run_entries)
    skipped_csv_path, skipped_md_path = _write_table_artifacts(
        reports_dir,
        "kinematics_skipped_combinations",
        skipped_combo_rows,
        headers=("planner_key", "algo", "kinematics", "reason"),
    )
    return (
        scenario_csv_path,
        scenario_md_path,
        family_csv_path,
        family_md_path,
        parity_csv_path,
        parity_md_path,
        skipped_csv_path,
        skipped_md_path,
    )


def _write_parity_table(
    reports_dir: Path, planner_rows: list[dict[str, Any]], *, legacy_snqi_declared: bool = True
) -> tuple[Path, Path]:
    """Write the kinematics parity table.

    Returns:
        Paths to the CSV and Markdown files.
    """
    parity_rows = sorted(
        [
            {
                "planner_key": str(row.get("planner_key", "")),
                "algo": str(row.get("algo", "")),
                "human_model_variant": str(row.get("human_model_variant", "")),
                "human_model_source": str(row.get("human_model_source", "")),
                "planner_group": str(row.get("planner_group", "experimental")),
                "kinematics": str(row.get("kinematics", "")),
                "execution_mode": str(row.get("execution_mode", "unknown")),
                "status": str(row.get("status", "unknown")),
                "episodes": int(row.get("episodes", 0)),
                "episodes_total": int(row.get("episodes_total", row.get("episodes", 0))),
                "episodes_excluded": int(row.get("episodes_excluded", 0)),
                "success_mean": str(row.get("success_mean", "nan")),
                "success_ci_low": str(row.get("success_ci_low", "nan")),
                "success_ci_high": str(row.get("success_ci_high", "nan")),
                "collisions_mean": str(row.get("collisions_mean", "nan")),
                "ped_collision_count_mean": str(row.get("ped_collision_count_mean", "nan")),
                "obstacle_collision_count_mean": str(
                    row.get("obstacle_collision_count_mean", "nan")
                ),
                "total_collision_count_mean": str(row.get("total_collision_count_mean", "nan")),
                "collision_ci_low": str(row.get("collision_ci_low", "nan")),
                "collision_ci_high": str(row.get("collision_ci_high", "nan")),
                "near_misses_mean": str(row.get("near_misses_mean", "nan")),
                "comfort_exposure_mean": str(row.get("comfort_exposure_mean", "nan")),
                "snqi_mean": str(row.get("snqi_mean", "nan")),
                "snqi_ci_low": str(row.get("snqi_ci_low", "nan")),
                "snqi_ci_high": str(row.get("snqi_ci_high", "nan")),
                "projection_rate": str(row.get("projection_rate", "0.0000")),
                "infeasible_rate": str(row.get("infeasible_rate", "0.0000")),
            }
            for row in planner_rows
        ],
        key=lambda row: (row["algo"], row["kinematics"], row["planner_key"]),
    )
    return _write_table_artifacts(
        reports_dir,
        "kinematics_parity_table",
        parity_rows,
        headers=_score_table_headers(
            _KINEMATICS_PARITY_TABLE_HEADERS,
            legacy_snqi_declared,
        ),
    )


def _compute_campaign_outcome_state(
    cfg: CampaignConfig,
    *,
    start: float,
    run_entries: list[dict[str, Any]],
    planner_rows: list[dict[str, Any]],
    campaign_integrity: dict[str, Any],
    kinematics_matrix: tuple[str, ...],
) -> _CampaignOutcomeState:
    """Compute campaign outcome, status axes, and benchmark success determination.

    Returns:
        Frozen outcome state with status, counters, and success determination.
    """
    campaign_finished_at_utc = _utc_now()
    runtime_sec = float(max(1e-9, time.perf_counter() - start))
    total_episodes = sum(
        int(
            entry.get("summary", {}).get(
                "episodes_total",
                entry.get("summary", {}).get("written", 0),
            )
        )
        for entry in run_entries
    )
    campaign_outcome = summarize_campaign_outcome(
        {"runs": run_entries, "planner_rows": planner_rows}
    )
    successful_runs = campaign_outcome.successful_runs
    expected_total_runs = len([planner for planner in cfg.planners if planner.enabled]) * len(
        kinematics_matrix
    )
    expected_core_runs = sum(
        1 for planner in cfg.planners if planner.enabled and planner.planner_group == "core"
    )
    campaign_status_axes = summarize_campaign_status_axes(
        {"runs": run_entries, "planner_rows": planner_rows},
        expected_total_runs=expected_total_runs,
    )
    row_status_summary = asdict(campaign_status_axes.row_status_summary)
    success_counters = _campaign_success_counters(
        run_entries, expected_core_runs=expected_core_runs * len(kinematics_matrix)
    )
    campaign_evidence_status = campaign_status_axes.evidence_status
    campaign_status = campaign_outcome.status
    campaign_status_reason = campaign_outcome.status_reason
    campaign_exit_code = campaign_outcome.exit_code
    if (
        not campaign_integrity["benchmark_success_allowed"]
        and success_counters["benchmark_success"]
        and campaign_status_axes.evidence_status == "valid"
    ):
        campaign_evidence_status = "invalid"
        campaign_status = "integrity_failed"
        campaign_status_reason = "aggregate integrity validation failed"
        campaign_exit_code = 1
    benchmark_success = bool(
        success_counters["benchmark_success"]
        and campaign_evidence_status == "valid"
        and campaign_integrity["benchmark_success_allowed"]
    )
    return _CampaignOutcomeState(
        campaign_finished_at_utc=campaign_finished_at_utc,
        runtime_sec=runtime_sec,
        total_episodes=total_episodes,
        campaign_outcome=campaign_outcome,
        successful_runs=successful_runs,
        campaign_status_axes=campaign_status_axes,
        row_status_summary=row_status_summary,
        success_counters=success_counters,
        campaign_evidence_status=campaign_evidence_status,
        campaign_status=campaign_status,
        campaign_status_reason=campaign_status_reason,
        campaign_exit_code=campaign_exit_code,
        benchmark_success=benchmark_success,
    )


def _resolve_snqi_baseline_and_weights(
    snqi_weights: dict[str, Any] | None,
    snqi_baseline: dict[str, Any] | None,
    episodes: list[dict[str, Any]],
    warnings: list[str],
) -> tuple[dict[str, Any], dict[str, Any], str, int]:
    """Resolve SNQI weights and baseline statistics.

    Returns:
        Tuple of (configured_weights, baseline_for_eval, baseline_source, baseline_adjustments).
    """
    configured_weights = resolve_weight_mapping(snqi_weights)
    if snqi_baseline is None:
        baseline_source = "derived_from_campaign_episodes"
        baseline_for_eval, baseline_warnings = compute_baseline_stats_from_episodes(episodes)
        baseline_adjustments = len(baseline_warnings)
        warnings.extend(baseline_warnings)
    else:
        baseline_source = "config_file"
        baseline_for_eval, baseline_warnings = sanitize_baseline_stats(snqi_baseline)
        baseline_adjustments = len(baseline_warnings)
        warnings.extend(baseline_warnings)
    return configured_weights, baseline_for_eval, baseline_source, baseline_adjustments


def _validate_snqi_inputs_if_paper_facing(
    cfg: CampaignConfig,
    episodes: list[dict[str, Any]],
    baseline_for_eval: dict[str, Any],
) -> None:
    """Validate SNQI normalized inputs when paper_facing mode is enabled."""
    if cfg.paper_facing and cfg.snqi_contract.enabled:
        normalized_input_issues = validate_snqi_normalized_inputs(
            episodes=episodes,
            baseline=baseline_for_eval,
        )
        if normalized_input_issues:
            raise RuntimeError(
                "SNQI sensitivity preflight failed: "
                + "; ".join(sorted(set(normalized_input_issues)))
            )


def _compute_snqi_hashes(
    cfg: CampaignConfig,
    configured_weights: dict[str, Any],
    baseline_for_eval: dict[str, Any],
) -> tuple[str, str]:
    """Compute SHA256 hashes for SNQI weights and baseline.

    Returns:
        Tuple of (weights_sha256, baseline_sha256).
    """
    weights_sha256 = (
        _sha256_file(cfg.snqi_weights_path)
        if cfg.snqi_weights_path is not None
        else _sha256_payload(configured_weights)
    )
    baseline_sha256 = (
        _sha256_file(cfg.snqi_baseline_path)
        if cfg.snqi_baseline_path is not None
        else _sha256_payload(baseline_for_eval)
    )
    return weights_sha256, baseline_sha256


def _determine_snqi_contract_warnings(
    cfg: CampaignConfig,
    contract_eval: Any,
    warnings: list[str],
) -> tuple[bool, bool]:
    """Determine SNQI hard fail and soft contract warning flags.

    Returns:
        Tuple of (snqi_hard_fail, soft_contract_warning).
    """
    snqi_hard_fail = (
        cfg.paper_facing
        and cfg.snqi_contract.enabled
        and cfg.snqi_contract.enforcement in {"error", "enforce"}
        and contract_eval.status == "fail"
    )
    # Issue #5240: a soft contract warning (enforcement=warn with status warn/fail) must NOT
    # change the exit code. It is surfaced in the summary as ``soft_contract_warning: true``
    # plus a ``warnings[]`` entry, and the campaign still counts as benchmark_success when all
    # planner rows succeeded. Only hard enforcement levels stay fatal (handled by snqi_hard_fail).
    soft_contract_warning = bool(
        cfg.paper_facing
        and cfg.snqi_contract.enabled
        and soft_contract_warning_active(cfg.snqi_contract.enforcement, contract_eval.status)
    )
    if snqi_hard_fail:
        warnings.append(
            "SNQI contract status=fail with "
            f"snqi_contract.enforcement={cfg.snqi_contract.enforcement}; "
            "campaign marked with hard contract warning."
        )
    elif soft_contract_warning:
        warnings.append(
            "SNQI contract status="
            f"{contract_eval.status} with snqi_contract.enforcement=warn; campaign marked with soft contract warning."
        )
    return snqi_hard_fail, soft_contract_warning


def _build_and_write_snqi_section(  # noqa: PLR0913
    cfg: CampaignConfig,
    *,
    campaign_id: str,
    campaign_finished_at_utc: str,
    reports_dir: Path,
    planner_rows: list[dict[str, Any]],
    run_entries: list[dict[str, Any]],
    snqi_weights: dict[str, Any] | None,
    snqi_baseline: dict[str, Any] | None,
    warnings: list[str],
) -> _SnqiSectionResult:
    """Evaluate the SNQI contract and write diagnostics artifacts.

    Returns:
        SNQI section result with paths, contract evaluation, and warning flags.
    """
    cohort_metadata: dict[str, Any] = {}
    episodes = collect_episodes_from_campaign_runs(
        run_entries, repo_root=get_repository_root(), cohort_metadata=cohort_metadata
    )
    configured_weights, baseline_for_eval, baseline_source, baseline_adjustments = (
        _resolve_snqi_baseline_and_weights(snqi_weights, snqi_baseline, episodes, warnings)
    )
    _validate_snqi_inputs_if_paper_facing(cfg, episodes, baseline_for_eval)
    thresholds = SnqiContractThresholds(
        rank_alignment_warn=cfg.snqi_contract.rank_alignment_warn_threshold,
        rank_alignment_fail=cfg.snqi_contract.rank_alignment_fail_threshold,
        outcome_separation_warn=cfg.snqi_contract.outcome_separation_warn_threshold,
        outcome_separation_fail=cfg.snqi_contract.outcome_separation_fail_threshold,
        max_component_dominance_warn=cfg.snqi_contract.max_component_dominance_warn_threshold,
        max_component_dominance_fail=cfg.snqi_contract.max_component_dominance_fail_threshold,
    )
    contract_eval = evaluate_snqi_contract(
        planner_rows,
        episodes,
        weights=configured_weights,
        baseline=baseline_for_eval,
        thresholds=thresholds,
    )
    positioning_results = _compute_snqi_positioning(
        planner_rows, episodes, baseline_for_eval, configured_weights, cfg
    )
    weights_sha256, baseline_sha256 = _compute_snqi_hashes(
        cfg, configured_weights, baseline_for_eval
    )
    snqi_diagnostics_payload = _build_snqi_diagnostics_payload(
        cfg,
        campaign_id=campaign_id,
        campaign_finished_at_utc=campaign_finished_at_utc,
        contract_eval=contract_eval,
        positioning_results=positioning_results,
        configured_weights=configured_weights,
        baseline_for_eval=baseline_for_eval,
        baseline_source=baseline_source,
        baseline_adjustments=baseline_adjustments,
        weights_sha256=weights_sha256,
        baseline_sha256=baseline_sha256,
    )
    snqi_diagnostics_payload["evidence_cohort"] = cohort_metadata
    snqi_diagnostics_json_path, snqi_diagnostics_md_path, snqi_sensitivity_csv_path = (
        _write_snqi_diagnostics_artifacts(reports_dir, snqi_diagnostics_payload)
    )
    snqi_hard_fail, soft_contract_warning = _determine_snqi_contract_warnings(
        cfg, contract_eval, warnings
    )
    return _SnqiSectionResult(
        snqi_diagnostics_json_path=snqi_diagnostics_json_path,
        snqi_diagnostics_md_path=snqi_diagnostics_md_path,
        snqi_sensitivity_csv_path=snqi_sensitivity_csv_path,
        contract_eval=contract_eval,
        positioning=dict(positioning_results["positioning"]),
        snqi_hard_fail=snqi_hard_fail,
        soft_contract_warning=soft_contract_warning,
        weights_sha256=weights_sha256,
        baseline_sha256=baseline_sha256,
        baseline_for_eval=baseline_for_eval,
        baseline_source=baseline_source,
        baseline_adjustments=baseline_adjustments,
    )


def _compute_snqi_positioning(
    planner_rows: list[dict[str, Any]],
    episodes: list[dict[str, Any]],
    baseline_for_eval: dict[str, Any],
    configured_weights: dict[str, Any],
    cfg: CampaignConfig,
) -> dict[str, Any]:
    """Compute SNQI calibration, dominance, correlations, ordering, and positioning.

    Returns:
        Dict with keys: calibration, component_dominance, component_correlations,
        planner_ordering, weight_sensitivity, positioning.
    """
    calibration = calibrate_weights(
        planner_rows,
        episodes,
        baseline=baseline_for_eval,
        seed=cfg.snqi_contract.calibration_seed,
        trials=cfg.snqi_contract.calibration_trials,
    )
    component_dominance = compute_component_dominance(
        episodes,
        weights=configured_weights,
        baseline=baseline_for_eval,
    )
    component_correlations = compute_component_correlations(
        episodes,
        weights=configured_weights,
        baseline=baseline_for_eval,
    )
    diagnostic_ordering = compute_planner_snqi_ordering(
        episodes,
        weights=configured_weights,
        baseline=baseline_for_eval,
    )
    stored_ordering = compute_stored_snqi_ordering(episodes)
    planner_ordering = stored_ordering or diagnostic_ordering
    planner_ordering_basis = (
        "stored_metrics.snqi" if stored_ordering is not None else "diagnostic_scalarizer"
    )
    weight_sensitivity = compute_weight_sensitivity(
        episodes,
        weights=configured_weights,
        baseline=baseline_for_eval,
    )
    positioning = build_positioning_recommendation(
        component_correlations,
        planner_ordering,
        weight_sensitivity,
    )
    return {
        "calibration": calibration,
        "component_dominance": component_dominance,
        "component_correlations": component_correlations,
        "planner_ordering": planner_ordering,
        "planner_ordering_basis": planner_ordering_basis,
        "weight_sensitivity": weight_sensitivity,
        "positioning": positioning,
    }


def _build_snqi_diagnostics_payload(  # noqa: PLR0913
    cfg: CampaignConfig,
    *,
    campaign_id: str,
    campaign_finished_at_utc: str,
    contract_eval: Any,
    positioning_results: dict[str, Any],
    configured_weights: dict[str, Any],
    baseline_for_eval: dict[str, Any],
    baseline_source: str,
    baseline_adjustments: int,
    weights_sha256: str,
    baseline_sha256: str,
) -> dict[str, Any]:
    """Assemble the SNQI diagnostics payload dict.

    Returns:
        Complete SNQI diagnostics payload for artifact writing.
    """
    positioning = dict(positioning_results["positioning"])
    weights_path = (
        _repo_relative(cfg.snqi_weights_path) if cfg.snqi_weights_path is not None else None
    )
    baseline_path = (
        _repo_relative(cfg.snqi_baseline_path) if cfg.snqi_baseline_path is not None else None
    )
    payload = {
        "schema_version": "benchmark-snqi-diagnostics.v1",
        "campaign_id": campaign_id,
        "generated_at_utc": campaign_finished_at_utc,
        "contract_enabled": bool(cfg.snqi_contract.enabled),
        "contract_enforcement": cfg.snqi_contract.enforcement,
        "contract_status": contract_eval.status,
        "rank_alignment_spearman": contract_eval.rank_alignment_spearman,
        "outcome_separation": contract_eval.outcome_separation,
        "objective_score": contract_eval.objective_score,
        "dominant_component": contract_eval.dominant_component,
        "dominant_component_mean_abs": contract_eval.dominant_component_mean_abs,
        "thresholds": {
            "rank_alignment_warn": cfg.snqi_contract.rank_alignment_warn_threshold,
            "rank_alignment_fail": cfg.snqi_contract.rank_alignment_fail_threshold,
            "outcome_separation_warn": cfg.snqi_contract.outcome_separation_warn_threshold,
            "outcome_separation_fail": cfg.snqi_contract.outcome_separation_fail_threshold,
            "max_component_dominance_warn": cfg.snqi_contract.max_component_dominance_warn_threshold,
            "max_component_dominance_fail": cfg.snqi_contract.max_component_dominance_fail_threshold,
        },
        "weights_path": weights_path,
        "weights_version": (
            cfg.snqi_weights_path.stem if cfg.snqi_weights_path is not None else "default"
        ),
        "weights_sha256": weights_sha256,
        "baseline_path": baseline_path,
        "baseline_version": (
            cfg.snqi_baseline_path.stem if cfg.snqi_baseline_path is not None else "derived"
        ),
        "baseline_sha256": baseline_sha256,
        "baseline_source": baseline_source,
        "baseline_adjustments": baseline_adjustments,
        "baseline_for_eval": baseline_for_eval,
        "configured_weights": configured_weights,
        "calibrated_weights": positioning_results["calibration"].get("weights"),
        "calibration": positioning_results["calibration"],
        "component_dominance": positioning_results["component_dominance"],
        "component_correlations": positioning_results["component_correlations"],
        "planner_ordering": positioning_results["planner_ordering"],
        "planner_ordering_basis": positioning_results["planner_ordering_basis"],
        "weight_sensitivity": positioning_results["weight_sensitivity"],
        "positioning": positioning,
    }
    return _apply_snqi_advisory_boundary(
        payload,
        positioning=positioning,
        contract_status=contract_eval.status,
        contract_enforcement=cfg.snqi_contract.enforcement,
    )


def _apply_snqi_advisory_boundary(
    payload: dict[str, Any],
    *,
    positioning: dict[str, Any],
    contract_status: str,
    contract_enforcement: str,
) -> dict[str, Any]:
    """Make failed-under-warn SNQI explicitly non-authoritative for ranking claims.

    Returns:
        The diagnostics payload with an advisory boundary when required.
    """
    if contract_status != "fail" or contract_enforcement != "warn":
        return payload
    caveats = positioning.get("caveats")
    caveats = list(caveats) if isinstance(caveats, list) else []
    if _SNQI_FAILED_WARN_BOUNDARY not in caveats:
        caveats.append(_SNQI_FAILED_WARN_BOUNDARY)
    positioning["caveats"] = caveats
    positioning["planner_ordering_informative"] = False
    positioning["recommendation"] = SNQI_FAILED_WARN_RECOMMENDATION
    payload["release_claim_boundary"] = {
        "status": "advisory_only",
        "ranking_authority": False,
        "ranking_claims_admitted": False,
        "calibration_status": "fail",
        "enforcement": "warn",
        "claim_boundary": _SNQI_FAILED_WARN_BOUNDARY,
    }
    return payload


def _write_seed_variability_section(  # noqa: PLR0913
    cfg: CampaignConfig,
    *,
    campaign_id: str,
    campaign_finished_at_utc: str,
    reports_dir: Path,
    campaign_root: Path,
    config_hash: str,
    git_meta: dict[str, Any],
    resolved_seeds: list[Any],
    run_entries: list[dict[str, Any]],
    seed_variability_records: list[dict[str, Any]],
) -> tuple[dict[str, Any], Path, Path, Path, Path]:
    """Build and write seed variability and statistical sufficiency artifacts.

    Returns:
        Tuple of (seed_variability_payload, seed_variability_json_path,
        seed_variability_csv_path, seed_episode_rows_csv_path,
        statistical_sufficiency_json_path).
    """
    confidence_settings = {
        "method": "bootstrap_mean_over_seed_means",
        "confidence": float(cfg.bootstrap_confidence),
        "bootstrap_samples": int(cfg.bootstrap_samples),
        "bootstrap_seed": int(cfg.bootstrap_seed),
    }
    successful_seed_run_entries = [
        entry
        for entry in run_entries
        if str(entry.get("status", "")) == "ok" and str(entry.get("episodes_path", "")).strip()
    ]
    seed_source_paths = {
        "campaign_manifest_path": _repo_relative(campaign_root / "campaign_manifest.json"),
        "run_meta_path": _repo_relative(campaign_root / "run_meta.json"),
        "episodes_paths": [
            _repo_relative(campaign_root / str(entry.get("episodes_path", "")))
            for entry in successful_seed_run_entries
        ],
    }
    seed_variability_payload = _build_seed_variability_payload(
        seed_variability_records,
        campaign_id=campaign_id,
        generated_at_utc=campaign_finished_at_utc,
        config_hash=config_hash,
        git_hash=git_meta.get("commit", "unknown"),
        seed_policy={
            "mode": cfg.seed_policy.mode,
            "seed_set": cfg.seed_policy.seed_set,
            "resolved_seeds": list(resolved_seeds),
        },
        confidence_settings=confidence_settings,
        source_paths=seed_source_paths,
    )
    if cfg.snqi_weights_path is None:
        seed_variability_payload = _snqi_public_payload(seed_variability_payload, None)
    seed_variability_json_path, seed_variability_csv_path = _write_seed_variability_artifacts(
        reports_dir,
        seed_variability_payload,
    )
    seed_episode_rows = build_seed_episode_rows(seed_variability_records)
    if cfg.snqi_weights_path is None:
        seed_episode_rows = _snqi_public_payload(seed_episode_rows, None)
    seed_episode_rows_csv_path = _write_seed_episode_rows_artifact(reports_dir, seed_episode_rows)
    statistical_sufficiency_payload = _build_statistical_sufficiency_payload(
        campaign_id=campaign_id,
        generated_at_utc=campaign_finished_at_utc,
        seed_variability_payload=seed_variability_payload,
    )
    statistical_sufficiency_json_path = _write_statistical_sufficiency_artifact(
        reports_dir,
        statistical_sufficiency_payload,
    )
    return (
        seed_variability_payload,
        seed_variability_json_path,
        seed_variability_csv_path,
        seed_episode_rows_csv_path,
        statistical_sufficiency_json_path,
    )


def _write_actuation_envelope_section(
    cfg: CampaignConfig,
    *,
    campaign_id: str,
    campaign_finished_at_utc: str,
    reports_dir: Path,
    planner_rows: list[dict[str, Any]],
    amv_summary: dict[str, Any],
) -> tuple[dict[str, Any] | None, Path | None, Path | None]:
    """Build and write actuation envelope artifacts when a synthetic profile is active.

    Returns:
        Tuple of (actuation_envelope_payload, json_path, md_path).
    """
    if cfg.synthetic_actuation_profile is None:
        return None, None, None
    actuation_envelope_payload = _build_actuation_envelope_summary(
        campaign_id=campaign_id,
        generated_at_utc=campaign_finished_at_utc,
        profile=cfg.synthetic_actuation_profile,
        planner_rows=planner_rows,
        amv_summary=amv_summary,
    )
    actuation_envelope_json_path, actuation_envelope_md_path = _write_actuation_envelope_artifacts(
        reports_dir, actuation_envelope_payload
    )
    return actuation_envelope_payload, actuation_envelope_json_path, actuation_envelope_md_path


def _build_campaign_execution_metadata(
    cfg: CampaignConfig,
    *,
    paths: _CampaignPreflightPaths,
    outcome: _CampaignOutcomeState,
    run_entries: list[dict[str, Any]],
    kinematics_matrix: tuple[str, ...],
    invoked_command: str | None,
) -> dict[str, Any]:
    """Build execution-related campaign metadata fields.

    Returns:
        Dict with execution status, counters, and config metadata.
    """
    campaign_outcome = outcome.campaign_outcome
    campaign_status_axes = outcome.campaign_status_axes
    return {
        "schema_version": CAMPAIGN_SCHEMA_VERSION,
        "campaign_id": paths.campaign_id,
        "name": cfg.name,
        "created_at_utc": paths.campaign_started_at_utc,
        "started_at_utc": paths.campaign_started_at_utc,
        "finished_at_utc": outcome.campaign_finished_at_utc,
        "scenario_matrix": _repo_relative(cfg.scenario_matrix_path),
        "scenario_matrix_hash": paths.scenario_hash,
        "git_hash": paths.git_meta.get("commit", "unknown"),
        "invoked_command": invoked_command,
        "runtime_sec": outcome.runtime_sec,
        "episodes_per_second": (
            (outcome.total_episodes / outcome.runtime_sec) if outcome.runtime_sec > 0 else 0.0
        ),
        "total_episodes": outcome.total_episodes,
        "successful_runs": outcome.successful_runs,
        "total_runs": len(run_entries),
        "seed_count": len(paths.resolved_seeds),
        "non_success_runs": campaign_outcome.non_success_runs,
        "accepted_unavailable_runs": campaign_outcome.accepted_unavailable_runs,
        "unexpected_failed_runs": campaign_outcome.unexpected_failed_runs,
        "campaign_execution_status": campaign_status_axes.campaign_execution_status,
        "evidence_status": outcome.campaign_evidence_status,
        "row_status_summary": outcome.row_status_summary,
        "benchmark_success": outcome.benchmark_success,
        "status": outcome.campaign_status,
        "status_reason": outcome.campaign_status_reason,
        "exit_code": outcome.campaign_exit_code,
        "benchmark_success_basis": outcome.success_counters["benchmark_success_basis"],
        "core_successful_runs": outcome.success_counters["core_successful_runs"],
        "core_total_runs": outcome.success_counters["core_total_runs"],
        "paper_interpretation_profile": cfg.paper_interpretation_profile,
        "kinematics_matrix": list(kinematics_matrix),
        "holonomic_command_mode": cfg.holonomic_command_mode,
        "paper_facing": bool(cfg.paper_facing),
        "paper_profile_version": cfg.paper_profile_version,
        "observation_noise": normalize_observation_noise_spec(cfg.observation_noise),
        "observation_noise_hash": observation_noise_hash(
            normalize_observation_noise_spec(cfg.observation_noise)
        ),
        "amv_profile_name": cfg.amv_profile.name,
        "amv_contract_version": cfg.amv_profile.contract_version,
        "amv_coverage_enforcement": cfg.amv_profile.coverage_enforcement,
        "amv_coverage_status": str(
            (paths.manifest_payload or {}).get("amv_coverage_status", "unknown")
        ),
        "scenario_amv_overrides": {
            scenario_name: dict(values)
            for scenario_name, values in sorted(cfg.scenario_amv_overrides.items())
        },
        "scenario_candidates": list(cfg.scenario_candidates.names),
        "scenario_candidates_selection_name": cfg.scenario_candidates.selection_name,
    }


def _legacy_snqi_metadata(cfg: CampaignConfig, snqi: _SnqiSectionResult | None) -> dict[str, Any]:
    """Return legacy score provenance only when its assets were explicitly declared."""
    if snqi is None:
        return {}
    return {
        "snqi_weights_version": (
            cfg.snqi_weights_path.stem if cfg.snqi_weights_path is not None else "default"
        ),
        "snqi_weights_sha256": (snqi.weights_sha256 if snqi is not None else None),
        "snqi_baseline_version": (
            cfg.snqi_baseline_path.stem if cfg.snqi_baseline_path is not None else "derived"
        ),
        "snqi_baseline_sha256": (snqi.baseline_sha256 if snqi is not None else None),
        "snqi_contract_status": (snqi.contract_eval.status if snqi is not None else None),
        "snqi_contract_rank_alignment_spearman": (
            snqi.contract_eval.rank_alignment_spearman if snqi is not None else None
        ),
        "snqi_contract_outcome_separation": (
            snqi.contract_eval.outcome_separation if snqi is not None else None
        ),
        "snqi_contract_dominant_component": (
            snqi.contract_eval.dominant_component if snqi is not None else None
        ),
        "snqi_contract_dominant_component_mean_abs": (
            snqi.contract_eval.dominant_component_mean_abs if snqi is not None else None
        ),
        "snqi_positioning_recommendation": (
            snqi.positioning.get("recommendation") if snqi is not None else None
        ),
        "snqi_positioning_claim_scope": (
            snqi.positioning.get("claim_scope") if snqi is not None else None
        ),
    }


def _build_campaign_metadata_section(
    cfg: CampaignConfig,
    *,
    paths: _CampaignPreflightPaths,
    outcome: _CampaignOutcomeState,
    snqi: _SnqiSectionResult | None,
    run_entries: list[dict[str, Any]],
    kinematics_matrix: tuple[str, ...],
    invoked_command: str | None,
) -> dict[str, Any]:
    """Build the 'campaign' metadata sub-dict for the summary.

    Returns:
        Campaign metadata dict.
    """
    release_tag_value = cfg.release_tag
    expected_archive_name = f"{paths.campaign_id}_publication_bundle.tar.gz"
    repository_url = cfg.repository_url.rstrip("/")
    release_url = f"{repository_url}/releases/tag/{release_tag_value}"
    release_asset_url = (
        f"{repository_url}/releases/download/{release_tag_value}/{expected_archive_name}"
    )
    doi_url = f"https://doi.org/{cfg.doi}"
    payload = {
        **_build_campaign_execution_metadata(
            cfg,
            paths=paths,
            outcome=outcome,
            run_entries=run_entries,
            kinematics_matrix=kinematics_matrix,
            invoked_command=invoked_command,
        ),
        "synthetic_actuation_profile": _synthetic_actuation_metadata(
            cfg.synthetic_actuation_profile
        ),
        "latency_stress_profile": _latency_stress_metadata(
            cfg.latency_stress_profile,
            dt=cfg.dt,
        ),
        "latency_stress_metrics": (
            not_available_latency_metrics() if cfg.latency_stress_profile is not None else None
        ),
        "comparability_mapping_path": paths.manifest_payload.get("comparability_mapping_path"),
        "comparability_mapping_version": paths.manifest_payload.get(
            "comparability_mapping_version"
        ),
        "comparability_mapping_hash": paths.manifest_payload.get("comparability_mapping_hash"),
        "repository_url": cfg.repository_url,
        "release_tag": release_tag_value,
        "doi": cfg.doi,
        "release_url": release_url,
        "release_asset_url": release_asset_url,
        "doi_url": doi_url,
        **(
            cfg.snqi_v2_spec.provenance()
            if getattr(cfg, "snqi_v2_spec", None)
            else {"snqi_v2": "pending_calibration"}
            if getattr(cfg, "snqi_v2_binding", None) is not None
            else {}
        ),
        **_legacy_snqi_metadata(cfg, snqi),
    }
    return _snqi_public_payload(payload, snqi)


def _build_campaign_summary_dict(  # noqa: PLR0913
    cfg: CampaignConfig,
    *,
    paths: _CampaignPreflightPaths,
    outcome: _CampaignOutcomeState,
    snqi: _SnqiSectionResult | None,
    fairness_report: Any,
    planner_rows: list[dict[str, Any]],
    arm_rollup: dict[str, Any],
    run_entries: list[dict[str, Any]],
    campaign_integrity: dict[str, Any],
    warnings: list[str],
    kinematics_matrix: tuple[str, ...],
    invoked_command: str | None,
    table_paths: dict[str, Any],
) -> dict[str, Any]:
    """Assemble the campaign summary dict written to campaign_summary.json.

    Returns:
        Complete campaign summary dict.
    """
    payload = {
        "fairness_contract": fairness_report.to_dict(),
        "campaign": _build_campaign_metadata_section(
            cfg,
            paths=paths,
            outcome=outcome,
            snqi=snqi,
            run_entries=run_entries,
            kinematics_matrix=kinematics_matrix,
            invoked_command=invoked_command,
        ),
        "planner_rows": planner_rows,
        "arm_rollup": arm_rollup,
        "runs": run_entries,
        "campaign_integrity": campaign_integrity,
        "warnings": warnings,
        "soft_contract_warning": (snqi.soft_contract_warning if snqi is not None else False),
        "artifacts": _build_campaign_artifacts_section(paths, snqi, table_paths),
    }
    return _snqi_public_payload(payload, snqi)


def _build_release_artifact_urls(
    paths: _CampaignPreflightPaths, table_paths: dict[str, Any]
) -> tuple[str, str, str, str]:
    """Build release-related URLs and archive name.

    Returns:
        Tuple of (expected_archive_name, release_url, release_asset_url, doi_url).
    """
    release_tag_value = table_paths.get("release_tag_value", "")
    repository_url = str(table_paths.get("repository_url", "")).rstrip("/")
    expected_archive_name = f"{paths.campaign_id}_publication_bundle.tar.gz"
    release_url = f"{repository_url}/releases/tag/{release_tag_value}"
    release_asset_url = (
        f"{repository_url}/releases/download/{release_tag_value}/{expected_archive_name}"
    )
    doi_url = f"https://doi.org/{table_paths.get('doi', '')}"
    return expected_archive_name, release_url, release_asset_url, doi_url


def _legacy_snqi_artifacts(snqi: _SnqiSectionResult | None) -> dict[str, str]:
    """Declare legacy artifact paths only when the legacy section exists.

    Returns:
        Relative legacy artifact paths, or an empty mapping for exclusion.
    """
    if snqi is None:
        return {}
    return {
        "snqi_diagnostics_json": _repo_relative(snqi.snqi_diagnostics_json_path),
        "snqi_diagnostics_md": _repo_relative(snqi.snqi_diagnostics_md_path),
        "snqi_sensitivity_csv": _repo_relative(snqi.snqi_sensitivity_csv_path),
    }


def _build_campaign_artifacts_section(
    paths: _CampaignPreflightPaths,
    snqi: _SnqiSectionResult | None,
    table_paths: dict[str, Any],
) -> dict[str, Any]:
    """Build the artifacts sub-dict for the campaign summary.

    Returns:
        Artifacts mapping with repo-relative paths for all campaign outputs.
    """
    reports_dir = paths.reports_dir
    campaign_root = paths.campaign_root
    expected_archive_name, release_url, release_asset_url, doi_url = _build_release_artifact_urls(
        paths, table_paths
    )
    payload = {
        "campaign_manifest": _repo_relative(campaign_root / "campaign_manifest.json"),
        "campaign_summary_json": _repo_relative(table_paths["summary_json_path"]),
        "campaign_credibility_scorecard_json": _repo_relative(
            table_paths["credibility_scorecard_json_path"]
        ),
        "campaign_table_csv": _repo_relative(table_paths["csv_path"]),
        "campaign_table_md": _repo_relative(table_paths["md_table_path"]),
        "campaign_table_core_csv": _repo_relative(table_paths["core_csv_path"]),
        "campaign_table_core_md": _repo_relative(table_paths["core_md_path"]),
        "campaign_table_experimental_csv": _repo_relative(table_paths["experimental_csv_path"]),
        "campaign_table_experimental_md": _repo_relative(table_paths["experimental_md_path"]),
        "arm_identity_csv": _repo_relative(table_paths["arm_identity_csv_path"]),
        "arm_identity_md": _repo_relative(table_paths["arm_identity_md_path"]),
        "kinematics_parity_csv": _repo_relative(table_paths["parity_csv_path"]),
        "kinematics_parity_md": _repo_relative(table_paths["parity_md_path"]),
        "kinematics_skipped_combinations_csv": _repo_relative(table_paths["skipped_csv_path"]),
        "kinematics_skipped_combinations_md": _repo_relative(table_paths["skipped_md_path"]),
        "matrix_summary_json": _repo_relative(paths.matrix_summary_json_path),
        "matrix_summary_csv": _repo_relative(paths.matrix_summary_csv_path),
        "amv_coverage_json": _repo_relative(paths.amv_coverage_json_path),
        "amv_coverage_md": _repo_relative(paths.amv_coverage_md_path),
        "comparability_json": (
            _repo_relative(paths.comparability_json_path) if paths.comparability_json_path else None
        ),
        "comparability_md": (
            _repo_relative(paths.comparability_md_path) if paths.comparability_md_path else None
        ),
        "seed_variability_json": _repo_relative(table_paths["seed_variability_json_path"]),
        "seed_variability_csv": _repo_relative(table_paths["seed_variability_csv_path"]),
        "seed_episode_rows_csv": _repo_relative(table_paths["seed_episode_rows_csv_path"]),
        "statistical_sufficiency_json": _repo_relative(
            table_paths["statistical_sufficiency_json_path"]
        ),
        "actuation_envelope_json": (
            _repo_relative(table_paths["actuation_envelope_json_path"])
            if table_paths.get("actuation_envelope_json_path") is not None
            else None
        ),
        "actuation_envelope_md": (
            _repo_relative(table_paths["actuation_envelope_md_path"])
            if table_paths.get("actuation_envelope_md_path") is not None
            else None
        ),
        "preflight_validate_config": _repo_relative(paths.validate_config_path),
        "preflight_preview_scenarios": _repo_relative(paths.preview_scenarios_path),
        "scenario_breakdown_csv": _repo_relative(table_paths["scenario_csv_path"]),
        "scenario_breakdown_md": _repo_relative(table_paths["scenario_md_path"]),
        "scenario_family_breakdown_csv": _repo_relative(table_paths["family_csv_path"]),
        "scenario_family_breakdown_md": _repo_relative(table_paths["family_md_path"]),
        "campaign_report_md": _repo_relative(table_paths["report_md_path"]),
        "campaign_integrity_json": _repo_relative(reports_dir / "campaign_integrity.json"),
        "expected_release_archive": expected_archive_name,
        "release_url": release_url,
        "release_asset_url": release_asset_url,
        "doi_url": doi_url,
        **_legacy_snqi_artifacts(snqi),
        "assurance_fragment_json": _repo_relative(reports_dir / "assurance_fragment.json"),
        "assurance_fragment_md": _repo_relative(reports_dir / "assurance_fragment.md"),
        "assurance_fragment_svg": _repo_relative(reports_dir / "assurance_fragment.svg"),
    }
    return _snqi_public_payload(payload, snqi)


def _build_run_meta_preflight_artifacts(
    paths: _CampaignPreflightPaths, table_paths: dict[str, Any]
) -> dict[str, Any]:
    """Build the preflight_artifacts section of run_meta.

    Returns:
        Preflight artifacts mapping with repo-relative paths.
    """
    return {
        "validate_config": _repo_relative(paths.validate_config_path),
        "preview_scenarios": _repo_relative(paths.preview_scenarios_path),
        "tuning_ledger": _repo_relative(paths.tuning_ledger_path),
        "amv_coverage_json": _repo_relative(paths.amv_coverage_json_path),
        "amv_coverage_md": _repo_relative(paths.amv_coverage_md_path),
        "comparability_json": (
            _repo_relative(paths.comparability_json_path) if paths.comparability_json_path else None
        ),
        "comparability_md": (
            _repo_relative(paths.comparability_md_path) if paths.comparability_md_path else None
        ),
        "seed_variability_json": _repo_relative(table_paths["seed_variability_json_path"]),
        "seed_variability_csv": _repo_relative(table_paths["seed_variability_csv_path"]),
        "seed_episode_rows_csv": _repo_relative(table_paths["seed_episode_rows_csv_path"]),
        "statistical_sufficiency_json": _repo_relative(
            table_paths["statistical_sufficiency_json_path"]
        ),
        "actuation_envelope_json": (
            _repo_relative(table_paths["actuation_envelope_json_path"])
            if table_paths.get("actuation_envelope_json_path") is not None
            else None
        ),
        "actuation_envelope_md": (
            _repo_relative(table_paths["actuation_envelope_md_path"])
            if table_paths.get("actuation_envelope_md_path") is not None
            else None
        ),
    }


def _build_run_meta_seed_variability_metrics(
    seed_variability_payload: dict[str, Any],
) -> dict[str, Any]:
    """Build the seed_variability metrics section of run_meta.

    Returns:
        Seed variability metrics mapping.
    """
    return {
        "metrics": list(_SEED_VARIABILITY_METRICS),
        "row_count": int(seed_variability_payload.get("row_count", 0)),
        "bootstrap_method": str(seed_variability_payload.get("confidence", {}).get("method", "")),
        "bootstrap_level": float(
            seed_variability_payload.get("confidence", {}).get("confidence", 0.0) or 0.0
        ),
        "bootstrap_samples": int(
            seed_variability_payload.get("confidence", {}).get("bootstrap_samples", 0) or 0
        ),
        "seed": int(seed_variability_payload.get("confidence", {}).get("bootstrap_seed", 0) or 0),
    }


def _build_run_meta(
    cfg: CampaignConfig,
    *,
    paths: _CampaignPreflightPaths,
    outcome: _CampaignOutcomeState,
    snqi: _SnqiSectionResult | None,
    seed_variability_payload: dict[str, Any],
    invoked_command: str | None,
    table_paths: dict[str, Any],
) -> dict[str, Any]:
    """Build the run_meta.json payload.

    Returns:
        Run metadata dict.
    """
    git_meta = paths.git_meta
    payload = {
        "repo": {
            "remote": git_meta.get("remote", "unknown"),
            "branch": git_meta.get("branch", "unknown"),
            "commit": git_meta.get("commit", "unknown"),
        },
        "execution_context": build_execution_context_provenance(),
        "matrix_path": _repo_relative(cfg.scenario_matrix_path),
        "scenario_matrix_hash": paths.scenario_hash,
        "latency_stress_profile": _latency_stress_metadata(
            cfg.latency_stress_profile,
            dt=cfg.dt,
        ),
        "seed_policy": _seed_policy_metadata(cfg.seed_policy, paths.resolved_seeds),
        "preflight_artifacts": _build_run_meta_preflight_artifacts(paths, table_paths),
        "synthetic_actuation_artifacts": {
            "json": (
                _repo_relative(table_paths["actuation_envelope_json_path"])
                if table_paths.get("actuation_envelope_json_path") is not None
                else None
            ),
            "md": (
                _repo_relative(table_paths["actuation_envelope_md_path"])
                if table_paths.get("actuation_envelope_md_path") is not None
                else None
            ),
        },
        "snqi_artifacts": {
            "diagnostics_json": (
                _repo_relative(snqi.snqi_diagnostics_json_path) if snqi is not None else None
            ),
            "diagnostics_md": (
                _repo_relative(snqi.snqi_diagnostics_md_path) if snqi is not None else None
            ),
            "sensitivity_csv": (
                _repo_relative(snqi.snqi_sensitivity_csv_path) if snqi is not None else None
            ),
        },
        "seed_variability_artifacts": {
            "json": _repo_relative(table_paths["seed_variability_json_path"]),
            "csv": _repo_relative(table_paths["seed_variability_csv_path"]),
            "seed_episode_rows_csv": _repo_relative(table_paths["seed_episode_rows_csv_path"]),
            "statistical_sufficiency_json": _repo_relative(
                table_paths["statistical_sufficiency_json_path"]
            ),
        },
        "seed_variability": _build_run_meta_seed_variability_metrics(seed_variability_payload),
        "campaign_id": paths.campaign_id,
        "started_at_utc": paths.campaign_started_at_utc,
        "finished_at_utc": outcome.campaign_finished_at_utc,
        "invoked_command": invoked_command,
        "runtime_sec": outcome.runtime_sec,
        "episodes_per_second": (
            (outcome.total_episodes / outcome.runtime_sec) if outcome.runtime_sec > 0 else 0.0
        ),
    }
    return _snqi_public_payload(payload, snqi)


def _build_campaign_manifest_payload(
    paths: _CampaignPreflightPaths,
    *,
    outcome: _CampaignOutcomeState,
    snqi: _SnqiSectionResult | None,
    run_meta: dict[str, Any],
    table_paths: dict[str, Any],
) -> dict[str, Any]:
    """Build the final campaign_manifest.json payload.

    Returns:
        Campaign manifest dict.
    """
    reports_dir = paths.reports_dir
    payload = {
        **paths.manifest_payload,
        "runtime_sec": outcome.runtime_sec,
        **(
            {"snqi_v2": "pending_calibration"}
            if paths.manifest_payload.get("snqi_v2") == "pending_calibration"
            else {}
        ),
        "finished_at_utc": outcome.campaign_finished_at_utc,
        "snqi_contract_status": (snqi.contract_eval.status if snqi is not None else None),
        "snqi_positioning_recommendation": (
            snqi.positioning.get("recommendation") if snqi is not None else None
        ),
        "snqi_positioning_claim_scope": (
            snqi.positioning.get("claim_scope") if snqi is not None else None
        ),
        "artifacts": {
            **dict(paths.manifest_payload.get("artifacts") or {}),
            "seed_variability_json": _repo_relative(table_paths["seed_variability_json_path"]),
            "seed_variability_csv": _repo_relative(table_paths["seed_variability_csv_path"]),
            "seed_episode_rows_csv": _repo_relative(table_paths["seed_episode_rows_csv_path"]),
            "statistical_sufficiency_json": _repo_relative(
                table_paths["statistical_sufficiency_json_path"]
            ),
            "actuation_envelope_json": (
                _repo_relative(table_paths["actuation_envelope_json_path"])
                if table_paths.get("actuation_envelope_json_path") is not None
                else None
            ),
            "actuation_envelope_md": (
                _repo_relative(table_paths["actuation_envelope_md_path"])
                if table_paths.get("actuation_envelope_md_path") is not None
                else None
            ),
            "snqi_diagnostics_json": (
                _repo_relative(snqi.snqi_diagnostics_json_path) if snqi is not None else None
            ),
            "snqi_diagnostics_md": (
                _repo_relative(snqi.snqi_diagnostics_md_path) if snqi is not None else None
            ),
            "snqi_sensitivity_csv": (
                _repo_relative(snqi.snqi_sensitivity_csv_path) if snqi is not None else None
            ),
            "assurance_fragment_json": _repo_relative(reports_dir / "assurance_fragment.json"),
            "assurance_fragment_md": _repo_relative(reports_dir / "assurance_fragment.md"),
            "assurance_fragment_svg": _repo_relative(reports_dir / "assurance_fragment.svg"),
        },
        "seed_variability": {
            **dict(run_meta.get("seed_variability") or {}),
        },
    }
    payload.update(campaign_physics(paths.campaign_root))
    validate_campaign_physics(payload)
    return _snqi_public_payload(payload, snqi)


def _write_run_level_files(
    cfg: CampaignConfig,
    *,
    paths: _CampaignPreflightPaths,
    outcome: _CampaignOutcomeState,
    snqi: _SnqiSectionResult | None,
    seed_variability_payload: dict[str, Any],
    invoked_command: str | None,
    table_paths: dict[str, Any],
) -> None:
    """Write run_meta.json, manifest.json, and campaign_manifest.json."""
    campaign_root = paths.campaign_root
    git_meta = paths.git_meta
    if cfg.numerical_mode is not None and outcome.benchmark_success:
        from robot_sf.benchmark.numerical_mode import (  # noqa: PLC0415
            validate_campaign_numerical_manifest,
        )

        validate_campaign_numerical_manifest(paths.manifest_payload, campaign_root)
    run_meta = _build_run_meta(
        cfg,
        paths=paths,
        outcome=outcome,
        snqi=snqi,
        seed_variability_payload=seed_variability_payload,
        invoked_command=invoked_command,
        table_paths=table_paths,
    )
    run_manifest = {
        "git_hash": git_meta.get("commit", "unknown"),
        "scenario_matrix_hash": paths.scenario_hash,
        "runtime_sec": outcome.runtime_sec,
        "episodes_per_second": (
            (outcome.total_episodes / outcome.runtime_sec) if outcome.runtime_sec > 0 else 0.0
        ),
    }
    if cfg.numerical_mode is not None and outcome.benchmark_success:
        run_manifest["numerical_mode"] = paths.manifest_payload["numerical_mode"]
        run_manifest["numerical_kernel_context"] = paths.manifest_payload[
            "numerical_kernel_context"
        ]
        run_meta["numerical_mode"] = run_manifest["numerical_mode"]
    campaign_manifest = _build_campaign_manifest_payload(
        paths,
        outcome=outcome,
        snqi=snqi,
        run_meta=run_meta,
        table_paths=table_paths,
    )
    if cfg.numerical_mode is not None and not outcome.benchmark_success:
        for payload in (run_meta, run_manifest, campaign_manifest):
            payload.pop("numerical_mode", None)
            payload.pop("numerical_kernel_context", None)
            payload["requested_numerical_mode"] = paths.manifest_payload["numerical_mode"]
            payload["numerical_mode_validation"] = "unvalidated"
    _write_json(campaign_root / "run_meta.json", run_meta)
    _write_json(campaign_root / "manifest.json", run_manifest)
    _write_json(campaign_root / "campaign_manifest.json", campaign_manifest)


def _export_publication_bundle_section(  # noqa: PLR0913
    cfg: CampaignConfig,
    *,
    campaign_id: str,
    campaign_root: Path,
    campaign_summary: dict[str, Any],
    warnings: list[str],
    skip_publication_bundle: bool,
    snqi_hard_fail: bool,
    benchmark_success: bool,
    dependencies: _CampaignRuntimeDependencies,
) -> dict[str, Any] | None:
    """Export the publication bundle when enabled and benchmark succeeded.

    Returns:
        Publication payload dict, or None when skipped/failed.
    """
    if (
        cfg.export_publication_bundle
        and not skip_publication_bundle
        and not snqi_hard_fail
        and benchmark_success
    ):
        publication_dir = campaign_root.parent / "publication"
        bundle_name = f"{campaign_id}_publication_bundle"
        try:
            bundle = dependencies.export_publication_bundle(
                campaign_root,
                publication_dir,
                bundle_name=bundle_name,
                include_videos=cfg.include_videos_in_publication,
                repository_url=cfg.repository_url,
                release_tag=cfg.release_tag,
                doi=cfg.doi,
                overwrite=cfg.overwrite_publication_bundle,
            )
            publication_payload = {
                "bundle_dir": _repo_relative(bundle.bundle_dir),
                "archive_path": _repo_relative(bundle.archive_path),
                "manifest_path": _repo_relative(bundle.manifest_path),
                "checksums_path": _repo_relative(bundle.checksums_path),
                "file_count": bundle.file_count,
                "total_bytes": bundle.total_bytes,
            }
            campaign_summary["publication_bundle"] = publication_payload
            return publication_payload
        except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
            warnings.append(f"Publication bundle export failed: {exc}")
    elif (
        cfg.export_publication_bundle
        and not skip_publication_bundle
        and not snqi_hard_fail
        and not benchmark_success
    ):
        warnings.append("Publication bundle export skipped because benchmark_success=false.")
    return None


def _write_final_campaign_artifacts(
    reports_dir: Path,
    *,
    campaign_summary: dict[str, Any],
    campaign_integrity: dict[str, Any],
    credibility_scorecard_json_path: Path,
    summary_json_path: Path,
    report_md_path: Path,
    warnings: list[str],
) -> None:
    """Write credibility scorecard, integrity, summary, report, and assurance fragment."""
    campaign_summary["credibility_scorecard"] = build_campaign_credibility_scorecard(
        campaign_summary
    )
    _write_json(credibility_scorecard_json_path, campaign_summary["credibility_scorecard"])
    integrity_json_path = reports_dir / "campaign_integrity.json"
    _write_json(integrity_json_path, campaign_integrity)
    _write_json(summary_json_path, campaign_summary)
    write_campaign_report(report_md_path, campaign_summary)
    try:
        release_gate_report = None
        for gate_report_path in reports_dir.glob("*release_gate*.json"):
            try:
                with gate_report_path.open("r", encoding="utf-8") as f:
                    release_gate_report = json.load(f)
                break
            except (OSError, json.JSONDecodeError):
                continue
        fragment = build_assurance_fragment(
            campaign_summary,
            repo_root=get_repository_root(),
            release_gate_report=release_gate_report,
        )
        validate_assurance_fragment(fragment)
        write_assurance_fragment(reports_dir, fragment, repo_root=get_repository_root())
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
        warnings.append(f"Assurance fragment export failed: {exc}")


def _write_table_and_breakdown_artifacts(
    cfg: CampaignConfig,
    paths: _CampaignPreflightPaths,
    planner_rows: list[dict[str, Any]],
    run_entries: list[dict[str, Any]],
) -> tuple[
    Path,
    Path,
    Path,
    Path,
    Path,
    Path,
    Path,
    Path,
    Path,
    Path,
    Path,
    Path,
    Path,
    Path,
    Path,
    Path,
]:
    """Write campaign table and breakdown artifacts.

    Returns:
        Tuple of all table and breakdown artifact paths.
    """
    reports_dir = paths.reports_dir
    (
        csv_path,
        md_table_path,
        core_csv_path,
        core_md_path,
        experimental_csv_path,
        experimental_md_path,
        arm_identity_csv_path,
        arm_identity_md_path,
    ) = _write_campaign_table_artifacts(cfg, reports_dir, planner_rows)
    (
        scenario_csv_path,
        scenario_md_path,
        family_csv_path,
        family_md_path,
        parity_csv_path,
        parity_md_path,
        skipped_csv_path,
        skipped_md_path,
    ) = _write_breakdown_and_parity_artifacts(
        reports_dir,
        scenarios=paths.scenarios,
        legacy_snqi_declared=cfg.snqi_weights_path is not None,
        run_entries=run_entries,
        planner_rows=planner_rows,
    )
    return (
        csv_path,
        md_table_path,
        core_csv_path,
        core_md_path,
        experimental_csv_path,
        experimental_md_path,
        arm_identity_csv_path,
        arm_identity_md_path,
        scenario_csv_path,
        scenario_md_path,
        family_csv_path,
        family_md_path,
        parity_csv_path,
        parity_md_path,
        skipped_csv_path,
        skipped_md_path,
    )


def _write_diagnostic_sections(  # noqa: PLR0913
    cfg: CampaignConfig,
    paths: _CampaignPreflightPaths,
    outcome: _CampaignOutcomeState,
    planner_rows: list[dict[str, Any]],
    run_entries: list[dict[str, Any]],
    seed_variability_records: list[dict[str, Any]],
    snqi_weights: dict[str, Any] | None,
    snqi_baseline: dict[str, Any] | None,
    warnings: list[str],
) -> tuple[
    _SnqiSectionResult | None, dict[str, Any], Path, Path, Path, Path, Path | None, Path | None
]:
    """Write seed variability, actuation envelope, and SNQI diagnostic sections.

    Returns:
        Tuple of (snqi, seed_variability_payload, seed_variability_json_path,
        seed_variability_csv_path, seed_episode_rows_csv_path,
        statistical_sufficiency_json_path, actuation_envelope_json_path,
        actuation_envelope_md_path).
    """
    reports_dir = paths.reports_dir
    (
        seed_variability_payload,
        seed_variability_json_path,
        seed_variability_csv_path,
        seed_episode_rows_csv_path,
        statistical_sufficiency_json_path,
    ) = _write_seed_variability_section(
        cfg,
        campaign_id=paths.campaign_id,
        campaign_finished_at_utc=outcome.campaign_finished_at_utc,
        reports_dir=reports_dir,
        campaign_root=paths.campaign_root,
        config_hash=paths.config_hash,
        git_meta=paths.git_meta,
        resolved_seeds=paths.resolved_seeds,
        run_entries=run_entries,
        seed_variability_records=seed_variability_records,
    )

    _, actuation_envelope_json_path, actuation_envelope_md_path = _write_actuation_envelope_section(
        cfg,
        campaign_id=paths.campaign_id,
        campaign_finished_at_utc=outcome.campaign_finished_at_utc,
        reports_dir=reports_dir,
        planner_rows=planner_rows,
        amv_summary=paths.amv_summary,
    )

    snqi = None
    if cfg.snqi_weights_path is not None:
        snqi = _build_and_write_snqi_section(
            cfg,
            campaign_id=paths.campaign_id,
            campaign_finished_at_utc=outcome.campaign_finished_at_utc,
            reports_dir=reports_dir,
            planner_rows=planner_rows,
            run_entries=run_entries,
            snqi_weights=snqi_weights,
            snqi_baseline=snqi_baseline,
            warnings=warnings,
        )

    return (
        snqi,
        seed_variability_payload,
        seed_variability_json_path,
        seed_variability_csv_path,
        seed_episode_rows_csv_path,
        statistical_sufficiency_json_path,
        actuation_envelope_json_path,
        actuation_envelope_md_path,
    )


def _assemble_report_artifacts(
    outcome: _CampaignOutcomeState,
    snqi: _SnqiSectionResult | None,
    seed_variability_payload: dict[str, Any],
    summary_json_path: Path,
    report_md_path: Path,
    credibility_scorecard_json_path: Path,
    table_paths: tuple[Path, ...],
    diagnostic_paths: tuple[Any, ...],
) -> _CampaignReportArtifacts:
    """Assemble the _CampaignReportArtifacts dataclass from computed results.

    Returns:
        Grouped report artifact paths and computed results.
    """
    (
        seed_variability_json_path,
        seed_variability_csv_path,
        seed_episode_rows_csv_path,
        statistical_sufficiency_json_path,
        actuation_envelope_json_path,
        actuation_envelope_md_path,
    ) = diagnostic_paths
    return _CampaignReportArtifacts(
        outcome=outcome,
        snqi=snqi,
        seed_variability_payload=seed_variability_payload,
        summary_json_path=summary_json_path,
        report_md_path=report_md_path,
        credibility_scorecard_json_path=credibility_scorecard_json_path,
        csv_path=table_paths[0],
        md_table_path=table_paths[1],
        core_csv_path=table_paths[2],
        core_md_path=table_paths[3],
        experimental_csv_path=table_paths[4],
        experimental_md_path=table_paths[5],
        arm_identity_csv_path=table_paths[6],
        arm_identity_md_path=table_paths[7],
        scenario_csv_path=table_paths[8],
        scenario_md_path=table_paths[9],
        family_csv_path=table_paths[10],
        family_md_path=table_paths[11],
        parity_csv_path=table_paths[12],
        parity_md_path=table_paths[13],
        skipped_csv_path=table_paths[14],
        skipped_md_path=table_paths[15],
        seed_variability_json_path=seed_variability_json_path,
        seed_variability_csv_path=seed_variability_csv_path,
        seed_episode_rows_csv_path=seed_episode_rows_csv_path,
        statistical_sufficiency_json_path=statistical_sufficiency_json_path,
        actuation_envelope_json_path=actuation_envelope_json_path,
        actuation_envelope_md_path=actuation_envelope_md_path,
    )


def _write_campaign_report_artifacts(  # noqa: PLR0913
    cfg: CampaignConfig,
    *,
    paths: _CampaignPreflightPaths,
    start: float,
    run_entries: list[dict[str, Any]],
    planner_rows: list[dict[str, Any]],
    campaign_integrity: dict[str, Any],
    kinematics_matrix: tuple[str, ...],
    seed_variability_records: list[dict[str, Any]],
    snqi_weights: dict[str, Any] | None,
    snqi_baseline: dict[str, Any] | None,
    warnings: list[str],
) -> _CampaignReportArtifacts:
    """Write all report-level artifacts and compute outcome state.

    Returns:
        Grouped intermediate results for downstream summary and finalization.
    """
    reports_dir = paths.reports_dir
    summary_json_path = reports_dir / "campaign_summary.json"
    report_md_path = reports_dir / "campaign_report.md"
    credibility_scorecard_json_path = reports_dir / "campaign_credibility_scorecard.json"

    table_paths = _write_table_and_breakdown_artifacts(cfg, paths, planner_rows, run_entries)

    outcome = _compute_campaign_outcome_state(
        cfg,
        start=start,
        run_entries=run_entries,
        planner_rows=planner_rows,
        campaign_integrity=campaign_integrity,
        kinematics_matrix=kinematics_matrix,
    )

    (
        snqi,
        seed_variability_payload,
        seed_variability_json_path,
        seed_variability_csv_path,
        seed_episode_rows_csv_path,
        statistical_sufficiency_json_path,
        actuation_envelope_json_path,
        actuation_envelope_md_path,
    ) = _write_diagnostic_sections(
        cfg,
        paths,
        outcome,
        planner_rows,
        run_entries,
        seed_variability_records,
        snqi_weights,
        snqi_baseline,
        warnings,
    )

    return _assemble_report_artifacts(
        outcome,
        snqi,
        seed_variability_payload,
        summary_json_path,
        report_md_path,
        credibility_scorecard_json_path,
        table_paths,
        (
            seed_variability_json_path,
            seed_variability_csv_path,
            seed_episode_rows_csv_path,
            statistical_sufficiency_json_path,
            actuation_envelope_json_path,
            actuation_envelope_md_path,
        ),
    )


def _build_summary_and_write_run_files(  # noqa: PLR0913
    cfg: CampaignConfig,
    paths: _CampaignPreflightPaths,
    artifacts: _CampaignReportArtifacts,
    run_entries: list[dict[str, Any]],
    planner_rows: list[dict[str, Any]],
    campaign_integrity: dict[str, Any],
    arm_rollup: dict[str, Any],
    fairness_report: Any,
    warnings: list[str],
    kinematics_matrix: tuple[str, ...],
    invoked_command: str | None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build campaign summary and write run-level files.

    Returns:
        Tuple of (campaign_summary, table_paths).
    """
    outcome = artifacts.outcome
    snqi = artifacts.snqi
    table_paths = _build_table_paths_dict(
        cfg,
        summary_json_path=artifacts.summary_json_path,
        credibility_scorecard_json_path=artifacts.credibility_scorecard_json_path,
        report_md_path=artifacts.report_md_path,
        csv_path=artifacts.csv_path,
        md_table_path=artifacts.md_table_path,
        core_csv_path=artifacts.core_csv_path,
        core_md_path=artifacts.core_md_path,
        experimental_csv_path=artifacts.experimental_csv_path,
        experimental_md_path=artifacts.experimental_md_path,
        arm_identity_csv_path=artifacts.arm_identity_csv_path,
        arm_identity_md_path=artifacts.arm_identity_md_path,
        scenario_csv_path=artifacts.scenario_csv_path,
        scenario_md_path=artifacts.scenario_md_path,
        family_csv_path=artifacts.family_csv_path,
        family_md_path=artifacts.family_md_path,
        parity_csv_path=artifacts.parity_csv_path,
        parity_md_path=artifacts.parity_md_path,
        skipped_csv_path=artifacts.skipped_csv_path,
        skipped_md_path=artifacts.skipped_md_path,
        seed_variability_json_path=artifacts.seed_variability_json_path,
        seed_variability_csv_path=artifacts.seed_variability_csv_path,
        seed_episode_rows_csv_path=artifacts.seed_episode_rows_csv_path,
        statistical_sufficiency_json_path=artifacts.statistical_sufficiency_json_path,
        actuation_envelope_json_path=artifacts.actuation_envelope_json_path,
        actuation_envelope_md_path=artifacts.actuation_envelope_md_path,
    )

    campaign_summary = _build_campaign_summary_dict(
        cfg,
        paths=paths,
        outcome=outcome,
        snqi=snqi,
        fairness_report=fairness_report,
        planner_rows=planner_rows,
        arm_rollup=arm_rollup,
        run_entries=run_entries,
        campaign_integrity=campaign_integrity,
        warnings=warnings,
        kinematics_matrix=kinematics_matrix,
        invoked_command=invoked_command,
        table_paths=table_paths,
    )

    # Write run-level files and the final campaign_manifest.json before the publication
    # bundle export so the bundle copies the fully-evaluated manifest (including
    # snqi_positioning_recommendation) rather than the placeholder written at campaign start.
    _write_run_level_files(
        cfg,
        paths=paths,
        outcome=outcome,
        snqi=snqi,
        seed_variability_payload=artifacts.seed_variability_payload,
        invoked_command=invoked_command,
        table_paths=table_paths,
    )

    return campaign_summary, table_paths


def _export_and_write_final_artifacts(
    cfg: CampaignConfig,
    paths: _CampaignPreflightPaths,
    artifacts: _CampaignReportArtifacts,
    campaign_summary: dict[str, Any],
    campaign_integrity: dict[str, Any],
    warnings: list[str],
    skip_publication_bundle: bool,
    dependencies: _CampaignRuntimeDependencies,
) -> dict[str, Any] | None:
    """Export publication bundle and write final campaign artifacts.

    Returns:
        Publication payload dict, or None when skipped/failed.
    """
    outcome = artifacts.outcome
    snqi = artifacts.snqi
    publication_payload = _export_publication_bundle_section(
        cfg,
        campaign_id=paths.campaign_id,
        campaign_root=paths.campaign_root,
        campaign_summary=campaign_summary,
        warnings=warnings,
        skip_publication_bundle=skip_publication_bundle,
        snqi_hard_fail=(snqi.snqi_hard_fail if snqi is not None else False),
        benchmark_success=outcome.benchmark_success,
        dependencies=dependencies,
    )

    _write_final_campaign_artifacts(
        paths.reports_dir,
        campaign_summary=campaign_summary,
        campaign_integrity=campaign_integrity,
        credibility_scorecard_json_path=artifacts.credibility_scorecard_json_path,
        summary_json_path=artifacts.summary_json_path,
        report_md_path=artifacts.report_md_path,
        warnings=warnings,
    )

    if snqi.snqi_hard_fail if snqi is not None else False:
        raise RuntimeError(
            f"SNQI contract failed with enforcement={cfg.snqi_contract.enforcement}; "
            f"rank_alignment={(snqi.contract_eval.rank_alignment_spearman if snqi is not None else None):.4f}, "
            f"outcome_separation={(snqi.contract_eval.outcome_separation if snqi is not None else None):.4f}. "
            f"See diagnostics: {(_repo_relative(snqi.snqi_diagnostics_json_path) if snqi is not None else None)}"
        )

    return publication_payload


def _finalize_campaign_outputs(  # noqa: PLR0913
    cfg: CampaignConfig,
    *,
    paths: _CampaignPreflightPaths,
    artifacts: _CampaignReportArtifacts,
    run_entries: list[dict[str, Any]],
    planner_rows: list[dict[str, Any]],
    campaign_integrity: dict[str, Any],
    arm_rollup: dict[str, Any],
    fairness_report: Any,
    warnings: list[str],
    kinematics_matrix: tuple[str, ...],
    invoked_command: str | None,
    skip_publication_bundle: bool,
    dependencies: _CampaignRuntimeDependencies,
) -> dict[str, Any] | None:
    """Build summary, write run-level files, export bundle, and write final artifacts.

    Returns:
        Publication payload dict, or None when skipped/failed.
    """
    campaign_summary, _ = _build_summary_and_write_run_files(
        cfg,
        paths,
        artifacts,
        run_entries,
        planner_rows,
        campaign_integrity,
        arm_rollup,
        fairness_report,
        warnings,
        kinematics_matrix,
        invoked_command,
    )

    crosswalk_sidecar_path = write_crosswalk_sidecar(
        paths.reports_dir,
        campaign_id=paths.campaign_id,
        run_entries=run_entries,
        repo_root=get_repository_root(),
    )
    if "artifacts" in campaign_summary:
        campaign_summary["artifacts"]["report_crosswalk_json"] = _repo_relative(
            crosswalk_sidecar_path
        )

    return _export_and_write_final_artifacts(
        cfg,
        paths,
        artifacts,
        campaign_summary,
        campaign_integrity,
        warnings,
        skip_publication_bundle,
        dependencies,
    )


def _build_table_paths_dict(  # noqa: PLR0913
    cfg: CampaignConfig,
    *,
    summary_json_path: Path,
    credibility_scorecard_json_path: Path,
    report_md_path: Path,
    csv_path: Path,
    md_table_path: Path,
    core_csv_path: Path,
    core_md_path: Path,
    experimental_csv_path: Path,
    experimental_md_path: Path,
    arm_identity_csv_path: Path,
    arm_identity_md_path: Path,
    scenario_csv_path: Path,
    scenario_md_path: Path,
    family_csv_path: Path,
    family_md_path: Path,
    parity_csv_path: Path,
    parity_md_path: Path,
    skipped_csv_path: Path,
    skipped_md_path: Path,
    seed_variability_json_path: Path,
    seed_variability_csv_path: Path,
    seed_episode_rows_csv_path: Path,
    statistical_sufficiency_json_path: Path,
    actuation_envelope_json_path: Path | None,
    actuation_envelope_md_path: Path | None,
) -> dict[str, Any]:
    """Build the table_paths dict for campaign artifact tracking.

    Returns:
        Dict mapping artifact names to their paths and metadata.
    """
    return {
        "summary_json_path": summary_json_path,
        "credibility_scorecard_json_path": credibility_scorecard_json_path,
        "report_md_path": report_md_path,
        "csv_path": csv_path,
        "md_table_path": md_table_path,
        "core_csv_path": core_csv_path,
        "core_md_path": core_md_path,
        "experimental_csv_path": experimental_csv_path,
        "experimental_md_path": experimental_md_path,
        "arm_identity_csv_path": arm_identity_csv_path,
        "arm_identity_md_path": arm_identity_md_path,
        "scenario_csv_path": scenario_csv_path,
        "scenario_md_path": scenario_md_path,
        "family_csv_path": family_csv_path,
        "family_md_path": family_md_path,
        "parity_csv_path": parity_csv_path,
        "parity_md_path": parity_md_path,
        "skipped_csv_path": skipped_csv_path,
        "skipped_md_path": skipped_md_path,
        "seed_variability_json_path": seed_variability_json_path,
        "seed_variability_csv_path": seed_variability_csv_path,
        "seed_episode_rows_csv_path": seed_episode_rows_csv_path,
        "statistical_sufficiency_json_path": statistical_sufficiency_json_path,
        "actuation_envelope_json_path": actuation_envelope_json_path,
        "actuation_envelope_md_path": actuation_envelope_md_path,
        "release_tag_value": cfg.release_tag,
        "repository_url": cfg.repository_url.rstrip("/"),
        "doi": cfg.doi,
    }


def _prepare_campaign_execution(
    cfg: CampaignConfig,
    dependencies: _CampaignRuntimeDependencies,
    output_root: Path | None,
    label: str | None,
    campaign_id: str | None,
    invoked_command: str | None,
) -> tuple[_CampaignPreflightPaths, dict[str, Any] | None, dict[str, Any] | None, float]:
    """Prepare campaign preflight and load SNQI configuration.

    Returns:
        Tuple of (paths, snqi_weights, snqi_baseline, start_time).
    """
    start = time.perf_counter()
    prepared = dependencies.prepare_campaign_preflight(
        cfg,
        output_root=output_root,
        label=label,
        campaign_id=campaign_id,
        invoked_command=invoked_command,
    )
    paths = _unpack_campaign_preflight(prepared)
    snqi_weights = load_optional_json(str(cfg.snqi_weights_path) if cfg.snqi_weights_path else None)
    snqi_baseline = load_optional_json(
        str(cfg.snqi_baseline_path) if cfg.snqi_baseline_path else None
    )
    return paths, snqi_weights, snqi_baseline, start


def _execute_planner_matrix_phase(
    cfg: CampaignConfig,
    paths: _CampaignPreflightPaths,
    snqi_weights: dict[str, Any] | None,
    snqi_baseline: dict[str, Any] | None,
    dependencies: _CampaignRuntimeDependencies,
    arm_isolation: str | None,
) -> tuple[
    list[dict[str, Any]], list[dict[str, Any]], list[str], list[dict[str, Any]], dict[str, Any]
]:
    """Execute the planner matrix and post-run integrity checks.

    Returns:
        Tuple of (run_entries, planner_rows, warnings, seed_variability_records, kinematics_matrix).
    """
    runs_dir = paths.campaign_root / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    resume_verdicts = _emit_resume_plan_preflight(
        cfg=cfg,
        campaign_id=paths.campaign_id,
        config_hash=str(paths.config_hash),
        campaign_root=paths.campaign_root,
        runs_dir=runs_dir,
        scenarios=paths.scenarios,
    )
    kinematics_matrix = _kinematics_matrix_or_default(cfg.kinematics_matrix)
    inventory = None
    inventory_options = {}
    if getattr(cfg, "episode_inventory", None) is not None:
        if (arm_isolation or cfg.arm_isolation) != "subprocess":
            raise ValueError("Preregistered campaigns require subprocess arm isolation")
        inventory = build_inventory(cfg, paths.scenarios)
        write_inventory(paths.campaign_root / INVENTORY_FILENAME, inventory)
        inventory_options = {
            "inventory": inventory,
            "weight_hashes": staged_weight_hashes(paths.manifest_payload["planners"]),
        }
    planner_run_results = _run_campaign_planner_matrix(
        cfg=cfg,
        scenarios=paths.scenarios,
        snqi_weights=snqi_weights,
        snqi_baseline=snqi_baseline,
        runs_dir=runs_dir,
        dependencies=dependencies,
        arm_isolation=arm_isolation,
        resume_verdicts=resume_verdicts,
        **inventory_options,
    )
    if inventory is not None:
        check_keys(
            ((key[0], key[1], key[2], key[3]) for key in inventory["episode_keys"]),
            (
                (row["planner_key"], row["kinematics"], row["scenario_id"], row["seed"])
                for row in planner_run_results.seed_variability_records
            ),
        )
    return (
        planner_run_results.run_entries,
        planner_run_results.planner_rows,
        planner_run_results.warnings,
        planner_run_results.seed_variability_records,
        kinematics_matrix,
    )


def _enrich_campaign_snqi_v2(
    cfg: CampaignConfig,
    paths: _CampaignPreflightPaths,
    run_entries: list[dict[str, Any]],
) -> None:
    """Enrich opt-in V2 rows and bind sidecars before campaign integrity checks."""
    if getattr(cfg, "snqi_v2_spec", None) is not None:
        enrich_campaign_v2(
            run_entries,
            cfg.snqi_v2_spec,
            paths.reports_dir,
            repo_root=get_repository_root(),
            bootstrap_samples=cfg.bootstrap_samples,
        )


def _run_campaign_orchestrator(
    cfg: CampaignConfig,
    *,
    output_root: Path | None = None,
    label: str | None = None,
    campaign_id: str | None = None,
    skip_publication_bundle: bool = False,
    invoked_command: str | None = None,
    dependencies: _CampaignRuntimeDependencies,
    arm_isolation: str | None = None,
) -> dict[str, Any]:
    """Execute the five campaign phases and return the campaign summary.

    Thin coordinator over ``_prepare_campaign_execution``,
    ``_execute_planner_matrix_phase``, ``_post_run_integrity_and_fairness``,
    ``_write_campaign_report_artifacts``, and ``_finalize_campaign_outputs``.

    Returns:
        Campaign execution summary with output paths and counters.
    """
    paths, snqi_weights, snqi_baseline, start = _prepare_campaign_execution(
        cfg, dependencies, output_root, label, campaign_id, invoked_command
    )

    run_entries, planner_rows, warnings, seed_variability_records, kinematics_matrix = (
        _execute_planner_matrix_phase(
            cfg, paths, snqi_weights, snqi_baseline, dependencies, arm_isolation
        )
    )

    _enrich_campaign_snqi_v2(cfg, paths, run_entries)
    campaign_integrity, arm_rollup, fairness_report = _post_run_integrity_and_fairness(
        cfg,
        manifest_payload=paths.manifest_payload,
        run_entries=run_entries,
        planner_rows=planner_rows,
        warnings=warnings,
        scenarios=paths.scenarios,
        resolved_seeds=paths.resolved_seeds,
        campaign_root=paths.campaign_root,
    )

    artifacts = _write_campaign_report_artifacts(
        cfg,
        paths=paths,
        start=start,
        run_entries=run_entries,
        planner_rows=planner_rows,
        campaign_integrity=campaign_integrity,
        kinematics_matrix=kinematics_matrix,
        seed_variability_records=seed_variability_records,
        snqi_weights=snqi_weights,
        snqi_baseline=snqi_baseline,
        warnings=warnings,
    )

    publication_payload = _finalize_campaign_outputs(
        cfg,
        paths=paths,
        artifacts=artifacts,
        run_entries=run_entries,
        planner_rows=planner_rows,
        campaign_integrity=campaign_integrity,
        arm_rollup=arm_rollup,
        fairness_report=fairness_report,
        warnings=warnings,
        kinematics_matrix=kinematics_matrix,
        invoked_command=invoked_command,
        skip_publication_bundle=skip_publication_bundle,
        dependencies=dependencies,
    )

    return _build_orchestrator_return(
        paths=paths,
        artifacts=artifacts,
        run_entries=run_entries,
        campaign_integrity=campaign_integrity,
        warnings=warnings,
        publication_payload=publication_payload,
    )


def _build_orchestrator_return(
    *,
    paths: _CampaignPreflightPaths,
    artifacts: _CampaignReportArtifacts,
    run_entries: list[dict[str, Any]],
    campaign_integrity: dict[str, Any],
    warnings: list[str],
    publication_payload: dict[str, Any] | None,
) -> dict[str, Any]:
    """Build the final orchestrator return dict.

    Returns:
        Campaign execution summary with output paths and counters.
    """
    reports_dir = paths.reports_dir
    outcome = artifacts.outcome
    snqi = artifacts.snqi
    campaign_outcome = outcome.campaign_outcome
    campaign_status_axes = outcome.campaign_status_axes
    logger.info(
        "Camera-ready campaign finished id={} runs={} episodes={} out={}",
        paths.campaign_id,
        len(run_entries),
        outcome.total_episodes,
        paths.campaign_root,
    )
    payload = {
        "campaign_id": paths.campaign_id,
        "campaign_root": str(paths.campaign_root),
        "summary_json": str(artifacts.summary_json_path),
        "table_csv": str(artifacts.csv_path),
        "table_md": str(artifacts.md_table_path),
        "report_md": str(artifacts.report_md_path),
        "snqi_diagnostics_json": (
            str(snqi.snqi_diagnostics_json_path) if snqi is not None else None
        ),
        "snqi_diagnostics_md": (str(snqi.snqi_diagnostics_md_path) if snqi is not None else None),
        "snqi_sensitivity_csv": (str(snqi.snqi_sensitivity_csv_path) if snqi is not None else None),
        "assurance_fragment_json": str(reports_dir / "assurance_fragment.json"),
        "assurance_fragment_md": str(reports_dir / "assurance_fragment.md"),
        "assurance_fragment_svg": str(reports_dir / "assurance_fragment.svg"),
        "matrix_summary_json": str(paths.matrix_summary_json_path),
        "matrix_summary_csv": str(paths.matrix_summary_csv_path),
        "seed_variability_json": str(artifacts.seed_variability_json_path),
        "seed_variability_csv": str(artifacts.seed_variability_csv_path),
        "seed_episode_rows_csv": str(artifacts.seed_episode_rows_csv_path),
        "statistical_sufficiency_json": str(artifacts.statistical_sufficiency_json_path),
        "actuation_envelope_json": (
            str(artifacts.actuation_envelope_json_path)
            if artifacts.actuation_envelope_json_path is not None
            else None
        ),
        "actuation_envelope_md": (
            str(artifacts.actuation_envelope_md_path)
            if artifacts.actuation_envelope_md_path is not None
            else None
        ),
        "total_runs": len(run_entries),
        "successful_runs": outcome.successful_runs,
        "non_success_runs": campaign_outcome.non_success_runs,
        "accepted_unavailable_runs": campaign_outcome.accepted_unavailable_runs,
        "unexpected_failed_runs": campaign_outcome.unexpected_failed_runs,
        "campaign_execution_status": campaign_status_axes.campaign_execution_status,
        "evidence_status": outcome.campaign_evidence_status,
        "row_status_summary": outcome.row_status_summary,
        "benchmark_success": outcome.benchmark_success,
        "status": outcome.campaign_status,
        "status_reason": outcome.campaign_status_reason,
        "exit_code": outcome.campaign_exit_code,
        "benchmark_success_basis": outcome.success_counters["benchmark_success_basis"],
        "core_successful_runs": outcome.success_counters["core_successful_runs"],
        "core_total_runs": outcome.success_counters["core_total_runs"],
        "total_episodes": outcome.total_episodes,
        "runtime_sec": outcome.runtime_sec,
        "publication_bundle": publication_payload,
        "campaign_integrity": campaign_integrity,
        "warnings": warnings,
        "soft_contract_warning": (snqi.soft_contract_warning if snqi is not None else False),
    }
    return _snqi_public_payload(payload, snqi)
