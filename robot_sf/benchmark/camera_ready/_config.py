"""Config and scenario-loading helpers for camera-ready campaigns.

Extracted from ``robot_sf.benchmark.camera_ready_campaign`` for #3385 slice 7.
The public behavior stays anchored in ``camera_ready_campaign``, which
re-exports these private helpers for compatibility.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import yaml

from robot_sf.benchmark.algorithm_readiness import has_predictive_alias_collision
from robot_sf.benchmark.analysis_trace import normalize_telemetry_profile
from robot_sf.benchmark.backward_driving import (
    parse_backward_driving,
    refuse_second_place,
    state_for,
)
from robot_sf.benchmark.camera_ready._config_types import (
    _AMV_DIMENSIONS,
    _CHECKPOINT_PROVENANCE_ENFORCEMENT,
    _RADIUS_BINDING_STATUSES,
    _TUNING_EFFORT_ENFORCEMENT,
    _TUNING_SOURCES,
    DEFAULT_SEED_SETS_PATH,
    RADIUS_BINDING_CONTRACT_VERSION,
    RADIUS_BINDING_STATUS_BOUND_RUNTIME,
    RADIUS_BINDING_STATUS_PENDING_GATE1,
    TUNING_SOURCE_DECLARED,
    AmvProfileConfig,
    CampaignConfig,
    EpisodeInventoryConfig,
    PlannerSpec,
    RadiusSweepConfig,
    ScenarioCandidateSelection,
    SeedPolicy,
    SnqiContractConfig,
    TuningSpec,
)
from robot_sf.benchmark.camera_ready._historical_horizons import HISTORICAL_CAMPAIGN_REGISTRY
from robot_sf.benchmark.camera_ready._util import _repo_relative
from robot_sf.benchmark.latency.latency_stress import (
    load_latency_stress_profile,
    validate_latency_stress_profile,
)
from robot_sf.benchmark.mirrored_side import MIRROR
from robot_sf.benchmark.paired_effect_metric_contract import (
    load_paired_effect_metric_contract,
)
from robot_sf.benchmark.snqi.v2_spec import SnqiV2Spec, load_snqi_v2_spec
from robot_sf.benchmark.synthetic_actuation import (
    SYNTHETIC_ACTUATION_CLAIM_SCOPE,
    SyntheticActuationProfile,
    validate_actuation_profile_claim_boundary,
    validate_synthetic_actuation_profile,
)
from robot_sf.benchmark.tuning_run_provenance import (
    TuningRunSpec,
    parse_tuning_run_spec,
    validate_tuning_run_spec,
)
from robot_sf.common.artifact_paths import get_repository_root
from robot_sf.training.scenario_loader import load_scenarios, scenario_manifest_sources_sha256

_PLANNER_GROUPS = {"core", "experimental"}
# Allowed arm-isolation modes (issue #4826). "in_process" is the legacy default; "subprocess"
# runs each arm in its own subprocess so GPU/VRAM is fully released between arms.
_ARM_ISOLATION_MODES = {"in_process", "subprocess"}
_PAPER_KINEMATICS_BY_PROFILE = {
    "paper-seed-variability-v1": ("differential_drive",),
    "paper-matrix-v1": ("differential_drive",),
    "paper-cross-kinematics-v1": ("differential_drive", "bicycle_drive", "holonomic"),
}
_AMV_COVERAGE_ENFORCEMENT = {"warn", "error"}
_SNQI_CONTRACT_ENFORCEMENT = {"warn", "error", "enforce"}


class RadiusSweepBindingPreflightError(RuntimeError):
    """Raised when a radius-sweep arm is not bound to runtime geometry."""


def _validate_radius_sweep_config(  # noqa: C901
    cfg: RadiusSweepConfig,
    *,
    source: str,
) -> None:
    """Validate the issue #6642 radius-binding contract."""
    if cfg.issue != 6642 or cfg.parent_issue != 6600:
        raise ValueError(
            f"{source} must identify issue 6642 with parent issue 6600; "
            f"got issue={cfg.issue!r}, parent_issue={cfg.parent_issue!r}"
        )
    if not re.fullmatch(r"r\d+p\d+", cfg.arm_key):
        raise ValueError(f"{source}.arm_key must match r<major>p<minor>, got {cfg.arm_key!r}")
    if not math.isfinite(cfg.radius_m) or cfg.radius_m <= 0.0:
        raise ValueError(f"{source}.radius_m must be a positive finite number")
    if not isinstance(cfg.baseline_arm, bool):
        raise TypeError(f"{source}.baseline_arm must be a boolean")
    if cfg.runtime_binding_status not in _RADIUS_BINDING_STATUSES:
        known = ", ".join(_RADIUS_BINDING_STATUSES)
        raise ValueError(
            f"Unsupported {source}.runtime_binding_status "
            f"{cfg.runtime_binding_status!r}; expected one of: {known}"
        )
    if cfg.runtime_binding_status != RADIUS_BINDING_STATUS_BOUND_RUNTIME:
        return
    if cfg.binding_contract_version != RADIUS_BINDING_CONTRACT_VERSION:
        raise ValueError(
            f"{source}.binding_contract_version must be "
            f"{RADIUS_BINDING_CONTRACT_VERSION!r} for bound_runtime arms"
        )
    if cfg.gate1_canary_issue != 6641:
        raise ValueError(f"{source}.gate1_canary_issue must be 6641 for bound_runtime arms")
    if not isinstance(cfg.gate1_receipt_sha256, str) or not re.fullmatch(
        r"[0-9a-f]{64}", cfg.gate1_receipt_sha256
    ):
        raise ValueError(
            f"{source}.gate1_receipt_sha256 must be a lowercase 64-character SHA-256 digest"
        )
    if not isinstance(cfg.gate1_source_commit, str) or not re.fullmatch(
        r"[0-9a-f]{40}", cfg.gate1_source_commit
    ):
        raise ValueError(
            f"{source}.gate1_source_commit must be a lowercase 40-character commit hash"
        )


def _radius_binding_metadata(
    radius_sweep: RadiusSweepConfig | None,
) -> dict[str, Any] | None:
    """Return the JSON-serializable radius-binding provenance block."""
    if radius_sweep is None:
        return None
    return {
        "issue": radius_sweep.issue,
        "parent_issue": radius_sweep.parent_issue,
        "arm_key": radius_sweep.arm_key,
        "radius_m": float(radius_sweep.radius_m),
        "baseline_arm": radius_sweep.baseline_arm,
        "status": radius_sweep.runtime_binding_status,
        "source": "radius_sweep.radius_m",
        "contract_version": radius_sweep.binding_contract_version,
        "runtime_binding_status": radius_sweep.runtime_binding_status,
        "binding_contract_version": radius_sweep.binding_contract_version,
        "gate1_canary_issue": radius_sweep.gate1_canary_issue,
        "gate1_receipt_sha256": radius_sweep.gate1_receipt_sha256,
        "gate1_source_commit": radius_sweep.gate1_source_commit,
        "runtime_binding_note": radius_sweep.runtime_binding_note,
    }


def _assert_radius_sweep_preflight_ready(
    radius_sweep: RadiusSweepConfig | None,
) -> None:
    """Reject radius arms that are not explicitly admitted for runtime use."""
    if radius_sweep is None:
        return
    _validate_radius_sweep_config(radius_sweep, source="radius_sweep")
    if radius_sweep.runtime_binding_status == RADIUS_BINDING_STATUS_PENDING_GATE1:
        raise RadiusSweepBindingPreflightError(
            "Radius-sweep arm "
            f"{radius_sweep.arm_key!r} remains "
            f"{RADIUS_BINDING_STATUS_PENDING_GATE1}; no episodes may execute. "
            "Run and admit the Gate 1 binding canary before using a production arm."
        )
    if radius_sweep.runtime_binding_status != RADIUS_BINDING_STATUS_BOUND_RUNTIME:
        raise RadiusSweepBindingPreflightError(
            "Radius-sweep arm has no admitted runtime binding: "
            f"{radius_sweep.runtime_binding_status!r}"
        )


def _normalize_observation_mode(raw: Any, *, label: str) -> str | None:
    """Return a normalized observation-mode override, rejecting blank strings."""
    if raw is None:
        return None
    normalized = str(raw).strip()
    if not normalized:
        raise ValueError(f"{label} cannot be empty when provided")
    return normalized


def _normalize_kinematics_matrix(raw: Any) -> tuple[str, ...]:
    """Return the campaign kinematics matrix while rejecting null entries."""
    if raw is None:
        return ("differential_drive",)
    if isinstance(raw, str):
        values = [raw]
    elif isinstance(raw, list | tuple):
        values = list(raw)
    else:
        raise TypeError("kinematics_matrix must be a string or list of strings")

    normalized: list[str] = []
    for value in values:
        if value is None:
            raise TypeError("kinematics_matrix entries must be strings")
        text = str(value).strip()
        if text:
            normalized.append(text)
    return tuple(normalized)


def _tuning_str_tuple(planner_key: str, field_name: str, value: Any) -> tuple[str, ...]:
    """Coerce a tuning string-list field into a tuple of non-empty strings.

    Returns:
        Tuple of non-empty stripped string entries; empty when ``value`` is ``None``.
    """
    if value is None:
        return ()
    if isinstance(value, str | int | float):
        text = str(value).strip()
        return (text,) if text else ()
    if not isinstance(value, list | tuple):
        raise TypeError(f"Planner '{planner_key}' tuning.{field_name} must be a list of strings")
    entries: list[str] = []
    for item in value:
        if item is None:
            raise TypeError(f"Planner '{planner_key}' tuning.{field_name} entries must be strings")
        text = str(item).strip()
        if text:
            entries.append(text)
    return tuple(entries)


def _tuning_eval_disjoint(planner_key: str, value: Any) -> bool | None:
    """Parse the eval-set disjointness flag, requiring a boolean when provided.

    Returns:
        The disjointness flag, or ``None`` when not provided.
    """
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    raise TypeError(
        f"Planner '{planner_key}' tuning.eval_set_disjoint must be a boolean when provided"
    )


def _tuning_budget_runs(planner_key: str, value: Any) -> int | None:
    """Parse the approximate run-count budget as a non-negative integer.

    Returns:
        The non-negative run-count budget, or ``None`` when not provided.
    """
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(
            f"Planner '{planner_key}' tuning.budget_runs must be an integer when provided"
        )
    if value < 0:
        raise ValueError(f"Planner '{planner_key}' tuning.budget_runs must be non-negative")
    return value


def _tuning_budget_hours(planner_key: str, value: Any) -> float | None:
    """Parse the approximate hours budget as a non-negative float.

    Returns:
        The non-negative hours budget, or ``None`` when not provided.
    """
    if value is None:
        return None
    if isinstance(value, bool | str):
        raise TypeError(
            f"Planner '{planner_key}' tuning.budget_hours must be a number when provided"
        )
    try:
        hours = float(value)
    except (TypeError, ValueError) as exc:
        raise TypeError(
            f"Planner '{planner_key}' tuning.budget_hours must be a number when provided"
        ) from exc
    if not math.isfinite(hours) or hours < 0:
        raise ValueError(f"Planner '{planner_key}' tuning.budget_hours must be non-negative")
    return hours


def _tuning_optional_str(value: Any) -> str | None:
    """Coerce an optional provenance string field, treating blank as None.

    Returns:
        The stripped string, or ``None`` when blank or not provided.
    """
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _parse_tuning_spec(raw: Any, *, planner_key: str) -> TuningSpec | None:
    """Parse an optional per-arm ``tuning`` block (issue #5143).

    Returns ``None`` when no block is declared so the manifest writer can synthesize a best-effort
    backfill-pending entry. Validates field types and the allowed ``source`` vocabulary.

    Returns:
        Parsed ``TuningSpec`` or ``None`` when no tuning block was declared.
    """
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ValueError(f"Planner '{planner_key}' tuning block must be a mapping when provided")

    source = str(raw.get("source", TUNING_SOURCE_DECLARED)).strip().lower()
    if source not in _TUNING_SOURCES:
        known = ", ".join(_TUNING_SOURCES)
        raise ValueError(f"Planner '{planner_key}' tuning.source '{source}' is not one of: {known}")

    return TuningSpec(
        parameters_touched=_tuning_str_tuple(
            planner_key, "parameters_touched", raw.get("parameters_touched")
        ),
        tuning_scenario_ids=_tuning_str_tuple(
            planner_key, "tuning_scenario_ids", raw.get("tuning_scenario_ids")
        ),
        eval_set_disjoint=_tuning_eval_disjoint(planner_key, raw.get("eval_set_disjoint")),
        budget_runs=_tuning_budget_runs(planner_key, raw.get("budget_runs")),
        budget_hours=_tuning_budget_hours(planner_key, raw.get("budget_hours")),
        tuned_by=_tuning_optional_str(raw.get("tuned_by")),
        tuned_at_utc=_tuning_optional_str(raw.get("tuned_at_utc")),
        source=source,
    )


def _normalize_arm_isolation(raw: Any) -> str:
    """Normalize and validate the arm-isolation mode (issue #4826).

    Returns:
        Lower-cased isolation mode ("in_process" or "subprocess").
    """
    mode = str(raw).strip().lower()
    if mode not in _ARM_ISOLATION_MODES:
        known = ", ".join(sorted(_ARM_ISOLATION_MODES))
        raise ValueError(f"Unsupported arm_isolation '{raw}'. Expected one of: {known}")
    return mode


def _parse_safety_wrapper(raw: Any, *, planner_key: str) -> dict[str, Any] | None:
    """Parse an optional ``safety_wrapper`` block (issue #3501 / #4830).

    The block is a raw mapping consumed downstream by
    ``robot_sf.benchmark.safety.safety_wrapper_runtime.runtime_config_from_mapping``. Returning ``None`` for
    an unset block keeps the wrapper off (the runtime default). When a block is provided it is
    validated against the runtime contract here so a misconfigured arm fails closed at config load
    time instead of mid-campaign.

    Returns:
        Parsed safety-wrapper mapping, or ``None`` when no block was declared.
    """
    if raw is None:
        return None
    if not isinstance(raw, Mapping):
        raise ValueError(
            f"Planner '{planner_key}' safety_wrapper block must be a mapping when provided"
        )
    mapping = dict(raw)
    # Validate against the runtime contract (arm_key / enabled / predeclared thresholds) so
    # the factorial off/on pairing fails closed at config load if a threshold drifts. The local
    # import avoids any module-load ordering dependency on ``safety_wrapper_runtime``.
    from robot_sf.benchmark.safety.safety_wrapper_runtime import (  # noqa: PLC0415
        runtime_config_from_mapping,
    )

    runtime_config_from_mapping(mapping)
    return mapping


def _optional_synthetic_actuation_profile_mapping(
    payload: Mapping[str, Any],
    key: str,
) -> Mapping[str, Any] | None:
    """Return optional synthetic-actuation profile metadata with fail-closed typing."""
    if key not in payload:
        return None
    value = payload[key]
    if not isinstance(value, Mapping):
        raise TypeError(f"synthetic_actuation_profile.{key} must be a mapping when provided")
    return value


def _sanitize_name(name: str) -> str:
    """Normalize names for stable directory identifiers.

    Returns:
        Lowercase identifier containing only letters, digits, underscores, and hyphens.
    """
    normalized = re.sub(r"[^a-zA-Z0-9_-]+", "_", name.strip().lower()).strip("_")
    return normalized or "campaign"


def _load_seed_sets(path: Path, *, require_integers: bool = False) -> dict[str, list[int]]:
    """Load seed sets file into a normalized mapping.

    Returns:
        Mapping from seed-set name to integer seed list.
    """
    if not path.exists():
        raise FileNotFoundError(f"Seed sets file not found: {path}")
    payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(payload, dict):
        raise ValueError(f"Seed sets file must be a mapping: {path}")
    out: dict[str, list[int]] = {}
    for key, value in payload.items():
        if isinstance(value, list) and value:
            if require_integers and any(type(seed) is not int or seed < 0 for seed in value):
                raise ValueError(f"Seed set '{key}' requires nonnegative integer seeds")
            out[str(key)] = [int(seed) for seed in value]
    return out


def _resolve_seed_override(policy: SeedPolicy) -> list[int] | None:
    """Resolve seed override list based on campaign seed policy.

    Returns:
        Seed list override, or ``None`` when scenario-defined seeds should be used.
    """
    mode = policy.mode.strip().lower()
    if mode == "scenario-default":
        return None
    if mode == "fixed-list":
        if not policy.seeds:
            raise ValueError("Seed policy mode 'fixed-list' requires a non-empty seeds list")
        return [int(seed) for seed in policy.seeds]
    if mode == "seed-set":
        if not policy.seed_set:
            raise ValueError("Seed policy mode 'seed-set' requires seed_set")
        seed_sets = _load_seed_sets(
            policy.seed_sets_path, require_integers=policy.expected_seed_set_size is not None
        )
        if policy.seed_set not in seed_sets:
            known = ", ".join(sorted(seed_sets))
            raise ValueError(
                f"Unknown seed set '{policy.seed_set}'. Available: {known}",
            )
        selected = seed_sets[policy.seed_set]
        if policy.expected_seed_set_size is not None:
            if len(selected) != policy.expected_seed_set_size or len(set(selected)) != len(
                selected
            ):
                raise ValueError(
                    f"Seed set '{policy.seed_set}' has the wrong size or duplicate seeds"
                )
            if any(
                1001 <= seed <= 1200 or 4001 <= seed <= 4600 or 100_000 <= seed <= 199_999
                for seed in selected
            ):
                raise ValueError("Evaluation seed set overlaps development or training seed bands")
        return selected[: policy.take]
    raise ValueError(f"Unsupported seed policy mode: {policy.mode}")


def _campaign_scenario_id(scenario: dict[str, Any]) -> str:
    """Return the stable identifier used to join scenario metadata to campaign sidecars."""
    for key in ("name", "scenario_id", "id"):
        value = scenario.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return "unknown"


def _scenario_with_kinematics(
    scenario: dict[str, Any],
    *,
    kinematics: str,
    holonomic_command_mode: str,
) -> dict[str, Any]:
    """Return a scenario copy patched for one robot kinematics mode.

    Returns:
        dict[str, Any]: Scenario payload with ``robot_config.type`` set.
    """
    patched = dict(scenario)
    robot_cfg = (
        dict(scenario.get("robot_config")) if isinstance(scenario.get("robot_config"), dict) else {}
    )
    robot_cfg["type"] = kinematics
    if kinematics == "holonomic":
        robot_cfg.setdefault("command_mode", holonomic_command_mode)
    patched["robot_config"] = robot_cfg
    return patched


def _load_scenario_horizon_schedule(path: Path) -> dict[str, dict[str, Any]]:
    """Load and validate a scenario-horizon schedule sidecar.

    Returns:
        Mapping from scenario id to normalized horizon metadata.
    """
    payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(payload, dict):
        raise ValueError(f"Scenario horizon schedule must be a mapping: {path}")
    raw_scenarios = payload.get("scenarios")
    if not isinstance(raw_scenarios, dict) or not raw_scenarios:
        raise ValueError(f"Scenario horizon schedule requires non-empty 'scenarios': {path}")

    schedule: dict[str, dict[str, Any]] = {}
    for scenario_id, raw_entry in raw_scenarios.items():
        sid = str(scenario_id).strip()
        if not sid:
            raise ValueError(f"Scenario horizon schedule contains an empty scenario id: {path}")
        if not isinstance(raw_entry, dict):
            raise ValueError(f"Scenario horizon entry for '{sid}' must be a mapping: {path}")
        try:
            horizon_steps = int(raw_entry["recommended_horizon_steps"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(
                f"Scenario horizon entry for '{sid}' requires integer recommended_horizon_steps"
            ) from exc
        if horizon_steps <= 0:
            raise ValueError(
                f"Scenario horizon entry for '{sid}' must use a positive horizon, got {horizon_steps}"
            )
        schedule[sid] = {
            "recommended_horizon_steps": horizon_steps,
            "status": str(raw_entry.get("status", "recommended")).strip() or "recommended",
            "bucket": str(raw_entry.get("bucket", "")).strip(),
        }
    return schedule


def _validate_horizon_policy(policy: str | None, protocol_version: str | None) -> None:
    """Fence historical runner caps to identified historical protocols."""
    if policy is None:
        return
    if policy != "legacy_runner_cap":
        raise ValueError(f"Unknown horizon_policy: {policy!r}")
    match = re.fullmatch(r"(?:0\.0\.[2-7]|0\.0\.3\.post1)", str(protocol_version))
    if match is None:
        raise ValueError(
            "legacy_runner_cap requires historical protocol_version 0.0.2–0.0.7; "
            "0.0.8+ and unidentified configs are refused"
        )


def _uses_authored_horizon_protocol(protocol_version: str | None) -> bool:
    """Return whether the config explicitly declares the 0.0.8+ budget contract."""
    version = re.fullmatch(r"(\d+)\.(\d+)\.(\d+)(?:\.post\d+)?", str(protocol_version))
    return version is not None and tuple(map(int, version.groups())) >= (0, 0, 8)


def _apply_fixed_campaign_horizon(
    scenarios: list[dict[str, Any]],
    *,
    horizon: int | None,
    horizon_policy: str | None = None,
    protocol_version: str | None = None,
) -> list[dict[str, Any]]:
    """Bind declared 0.0.8+ budgets; other fixed horizons retain main's runner-only cap.

    Returns:
        Copied scenarios for admitted bindings, otherwise the untouched scenario list.
    """
    _validate_horizon_policy(horizon_policy, protocol_version)
    legacy = horizon_policy == "legacy_runner_cap"
    if horizon is None or horizon <= 0:
        return scenarios
    current_protocol = _uses_authored_horizon_protocol(protocol_version)
    if not legacy and not current_protocol:
        # Older/unidentified campaigns never bound simulator budgets. Keep their
        # entire payload untouched so historical resume and dedupe IDs survive.
        return scenarios
    patched_scenarios = []
    for scenario in scenarios:
        patched = deepcopy(scenario)
        simulation_config = patched.setdefault("simulation_config", {})
        metadata = patched.setdefault("metadata", {})
        prior_binding = metadata.get("campaign_horizon", {})
        authored_limit = prior_binding.get(
            "authored_max_episode_steps", simulation_config.get("max_episode_steps")
        )
        prior_horizon = metadata.get("scenario_horizon")
        if prior_horizon is not None and not (
            legacy and prior_horizon.get("policy") == horizon_policy
        ):
            raise ValueError("scenario_horizons cannot be combined with fixed horizon")
        if not legacy and authored_limit is not None and int(authored_limit) < horizon:
            raise ValueError(
                f"Scenario '{_campaign_scenario_id(scenario)}' authored limit {authored_limit} "
                f"is below fixed horizon {horizon}; declare scenario_horizons explicitly"
            )
        if not legacy:
            simulation_config["max_episode_steps"] = int(horizon)
        metadata["campaign_horizon"] = {
            "mode": "fixed",
            "horizon_steps": int(horizon),
            "authored_max_episode_steps": authored_limit,
        }
        if legacy:
            metadata["scenario_horizon"] = {
                "policy": horizon_policy,
                "authored_max_episode_steps": authored_limit,
                "runner_horizon": int(horizon),
                "applied_max_episode_steps": min(int(authored_limit), int(horizon))
                if authored_limit is not None
                else int(horizon),
            }
        patched_scenarios.append(patched)
    return patched_scenarios


def _apply_scenario_horizon_schedule(
    scenarios: list[dict[str, Any]],
    *,
    schedule_path: Path | None,
    expected_sha256: str | None = None,
    protocol_version: str | None = None,
) -> list[dict[str, Any]]:
    """Apply a scenario-specific horizon schedule to scenario max-step limits.

    Returns:
        Scenario list with patched ``simulation_config.max_episode_steps`` and provenance metadata.
    """
    if schedule_path is None:
        return scenarios

    schedule_sha256 = hashlib.sha256(schedule_path.read_bytes()).hexdigest()
    if expected_sha256 is not None and schedule_sha256 != expected_sha256:
        raise ValueError("scenario_horizons_sha256 differs from schedule bytes")

    schedule = _load_scenario_horizon_schedule(schedule_path)
    missing = [
        scenario_id
        for scenario in scenarios
        if (scenario_id := _campaign_scenario_id(scenario)) not in schedule
    ]
    if missing:
        preview = ", ".join(sorted(missing)[:8])
        suffix = "" if len(missing) <= 8 else f", ... ({len(missing)} total)"
        raise ValueError(
            "Scenario horizon schedule is missing entries for campaign scenarios: "
            f"{preview}{suffix}"
        )

    patched_scenarios: list[dict[str, Any]] = []
    for scenario in scenarios:
        scenario_id = _campaign_scenario_id(scenario)
        entry = schedule[scenario_id]
        horizon_steps = int(entry["recommended_horizon_steps"])
        patched = deepcopy(scenario)
        simulation_config = patched.setdefault("simulation_config", {})
        if not isinstance(simulation_config, dict):
            raise ValueError(
                f"Scenario '{scenario_id}' simulation_config must be a mapping for horizon patching"
            )
        authored_limit = simulation_config.get("max_episode_steps")
        if (
            _uses_authored_horizon_protocol(protocol_version)
            and authored_limit is not None
            and horizon_steps < int(authored_limit)
        ):
            raise ValueError(
                f"Scenario '{scenario_id}' authored limit {authored_limit} "
                f"exceeds scheduled horizon {horizon_steps}"
            )
        simulation_config["max_episode_steps"] = horizon_steps

        metadata = patched.setdefault("metadata", {})
        if not isinstance(metadata, dict):
            raise ValueError(f"Scenario '{scenario_id}' metadata must be a mapping")
        metadata["scenario_horizon"] = {
            "source": _repo_relative(schedule_path),
            "recommended_horizon_steps": horizon_steps,
            "status": entry["status"],
            "bucket": entry["bucket"],
        }
        if _uses_authored_horizon_protocol(protocol_version):
            # These reserved provenance fields identify an admitted current-protocol
            # schedule to the runner. Historical schedule payloads stay byte-identical.
            metadata["scenario_horizon"].update(
                sha256=schedule_sha256, authored_max_episode_steps=authored_limit
            )
        patched_scenarios.append(patched)
    return patched_scenarios


def _scenario_horizon_summary(
    scenarios: list[dict[str, Any]],
    *,
    schedule_path: Path | None,
) -> dict[str, Any] | None:
    """Summarize applied scenario-horizon metadata for preflight and manifest artifacts.

    Returns:
        Summary payload when a schedule is configured, otherwise ``None``.
    """
    if schedule_path is None:
        return None

    status_counts: dict[str, int] = {}
    horizons: list[int] = []
    for scenario in scenarios:
        metadata = scenario.get("metadata")
        horizon_meta = metadata.get("scenario_horizon") if isinstance(metadata, dict) else None
        if not isinstance(horizon_meta, dict):
            continue
        status = str(horizon_meta.get("status", "unknown")).strip() or "unknown"
        status_counts[status] = status_counts.get(status, 0) + 1
        try:
            horizons.append(int(horizon_meta["recommended_horizon_steps"]))
        except (KeyError, TypeError, ValueError):
            continue

    return {
        "path": _repo_relative(schedule_path),
        "sha256": hashlib.sha256(schedule_path.read_bytes()).hexdigest(),
        "scenario_count": len(horizons),
        "min_horizon_steps": min(horizons) if horizons else None,
        "max_horizon_steps": max(horizons) if horizons else None,
        "status_counts": {key: status_counts[key] for key in sorted(status_counts)},
    }


def _filter_scenario_candidates(
    scenarios: list[dict[str, Any]],
    *,
    names: tuple[str, ...],
    matrix_path: Path,
) -> list[dict[str, Any]]:
    """Return the configured compact candidate subset.

    Returns:
        Candidate-filtered scenario list.
    """
    if not names:
        return scenarios
    requested_counts = dict.fromkeys(names, 0)
    filtered: list[dict[str, Any]] = []
    for scenario in scenarios:
        scenario_name = str(
            scenario.get("name") or scenario.get("scenario_id") or scenario.get("id") or ""
        ).strip()
        if scenario_name in requested_counts:
            requested_counts[scenario_name] += 1
            filtered.append(scenario)
    missing = [name for name, count in requested_counts.items() if count <= 0]
    if missing:
        raise ValueError(
            "scenario_candidates did not resolve in "
            f"{_repo_relative(matrix_path)}: {', '.join(missing)}"
        )
    return filtered


def _scenario_name_key(scenario: Mapping[str, Any]) -> str:
    """Return the normalized scenario name key used by campaign selectors."""
    return str(
        scenario.get("name") or scenario.get("scenario_id") or scenario.get("id") or ""
    ).strip()


def _validate_scenario_amv_override_keys(
    scenarios: Sequence[Mapping[str, Any]],
    *,
    overrides: Mapping[str, Mapping[str, str]],
    matrix_path: Path,
) -> None:
    """Fail closed when AMV overrides target scenarios outside the loaded slice."""
    if not overrides:
        return

    loaded_names = {_scenario_name_key(scenario) for scenario in scenarios}
    unmatched = sorted(name for name in overrides if name not in loaded_names)
    if unmatched:
        raise ValueError(
            "scenario_amv_overrides did not resolve in "
            f"{_repo_relative(matrix_path)}: {', '.join(unmatched)}"
        )


def _apply_scenario_amv_overrides(
    scenarios: list[dict[str, Any]],
    *,
    overrides: Mapping[str, Mapping[str, str]],
) -> list[dict[str, Any]]:
    """Apply slice-local AMV taxonomy overrides without mutating source scenarios.

    Returns:
        Scenario list with any configured AMV taxonomy overrides merged into
        both ``scenario["amv"]`` and ``scenario["metadata"]["amv"]``.
    """
    if not overrides:
        return scenarios

    patched_scenarios: list[dict[str, Any]] = []
    for scenario in scenarios:
        scenario_name = _scenario_name_key(scenario)
        taxonomy_override = overrides.get(scenario_name)
        if not isinstance(taxonomy_override, Mapping) or not taxonomy_override:
            patched_scenarios.append(scenario)
            continue

        patched = dict(scenario)
        amv = dict(scenario.get("amv")) if isinstance(scenario.get("amv"), dict) else {}
        amv.update({key: str(value) for key, value in taxonomy_override.items()})
        patched["amv"] = amv

        metadata = (
            dict(scenario.get("metadata")) if isinstance(scenario.get("metadata"), dict) else {}
        )
        metadata_amv = dict(metadata.get("amv")) if isinstance(metadata.get("amv"), dict) else {}
        metadata_amv.update(amv)
        metadata["amv"] = metadata_amv
        patched["metadata"] = metadata
        patched_scenarios.append(patched)
    return patched_scenarios


def _apply_radius_sweep_binding(
    scenarios: list[dict[str, Any]],
    radius_sweep: RadiusSweepConfig | None,
) -> list[dict[str, Any]]:
    """Bind an admitted radius treatment to every scenario's robot config.

    The pending preparation status raises before any scenario is returned. A
    bound arm receives a deep-copied ``robot_config.radius`` and an explicit
    metadata block; all unrelated scenario fields remain unchanged.

    Returns:
        Scenario copies with the admitted radius binding, or the original list
        when no radius block is configured.
    """
    if radius_sweep is None:
        return scenarios
    _assert_radius_sweep_preflight_ready(radius_sweep)

    binding_metadata = _radius_binding_metadata(radius_sweep)
    if binding_metadata is None:
        raise RadiusSweepBindingPreflightError(
            "radius-sweep binding metadata could not be constructed for admitted arm"
        )
    patched_scenarios: list[dict[str, Any]] = []
    for scenario in scenarios:
        patched = deepcopy(scenario)
        robot_config_raw = patched.get("robot_config")
        if robot_config_raw is None:
            robot_config: dict[str, Any] = {}
        elif isinstance(robot_config_raw, Mapping):
            robot_config = dict(robot_config_raw)
        else:
            raise RadiusSweepBindingPreflightError(
                "Cannot bind radius sweep: scenario robot_config is not a mapping"
            )
        robot_config["radius"] = float(radius_sweep.radius_m)
        patched["robot_config"] = robot_config

        metadata_raw = patched.get("metadata")
        metadata = dict(metadata_raw) if isinstance(metadata_raw, Mapping) else {}
        metadata["radius_binding"] = dict(binding_metadata)
        patched["metadata"] = metadata
        patched_scenarios.append(patched)
    return patched_scenarios


def _refuse_reserved_horizon_metadata(scenario: Mapping[str, Any]) -> None:
    """Input scenarios cannot supply trusted horizon admission provenance."""
    metadata = scenario.get("metadata", {})
    if isinstance(metadata, Mapping) and any(
        key in metadata for key in ("campaign_horizon", "scenario_horizon")
    ):
        raise ValueError(
            "Input scenario metadata.campaign_horizon and metadata.scenario_horizon are reserved admission keys"
        )


def _load_campaign_scenarios(
    cfg: CampaignConfig, repository_root: Path | None = None
) -> list[dict[str, Any]]:
    """Return the scenarios the campaign will run."""
    scenarios, _ = _load_campaign_scenarios_with_sources(cfg, repository_root)
    return scenarios


def _load_campaign_scenarios_with_sources(
    cfg: CampaignConfig, repository_root: Path | None = None
) -> tuple[list[dict[str, Any]], str | None]:
    """Load campaign scenarios, seed overrides, and radius treatment binding.

    Returns:
        Prepared scenarios and the content digest of the parsed scenario sources.
    """
    _validate_horizon_policy(cfg.horizon_policy, cfg.protocol_version)
    scenarios = load_scenarios(
        cfg.scenario_matrix_path,
        base_dir=cfg.scenario_matrix_path.parent,
    )
    source_digest = (
        scenario_manifest_sources_sha256(scenarios[0], cfg.scenario_matrix_path)
        if scenarios
        else None
    )
    matrix_root = cfg.scenario_matrix_path.parent
    normalized: list[dict[str, Any]] = []
    repo_root = (repository_root or get_repository_root()).resolve()
    for scenario in scenarios:
        _refuse_reserved_horizon_metadata(scenario)
        patched = dict(scenario)
        map_file = patched.get("map_file")
        if isinstance(map_file, str):
            map_path = Path(map_file)
            if map_path.is_absolute():
                try:
                    patched["map_file"] = map_path.resolve().relative_to(repo_root).as_posix()
                except ValueError:
                    patched["map_file"] = map_path.resolve().as_posix()
            else:
                candidate = (matrix_root / map_path).resolve()
                if candidate.exists():
                    try:
                        patched["map_file"] = candidate.relative_to(repo_root).as_posix()
                    except ValueError:
                        patched["map_file"] = candidate.as_posix()
        normalized.append(patched)

    scenario_dicts = _filter_scenario_candidates(
        normalized,
        names=cfg.scenario_candidates.names,
        matrix_path=cfg.scenario_matrix_path,
    )
    _validate_scenario_amv_override_keys(
        scenario_dicts,
        overrides=cfg.scenario_amv_overrides,
        matrix_path=cfg.scenario_matrix_path,
    )
    scenario_dicts = _apply_scenario_amv_overrides(
        scenario_dicts,
        overrides=cfg.scenario_amv_overrides,
    )
    scenario_dicts = _apply_scenario_horizon_schedule(
        scenario_dicts,
        schedule_path=cfg.scenario_horizons_path,
        expected_sha256=cfg.scenario_horizons_sha256,
        protocol_version=cfg.protocol_version,
    )
    scenario_dicts = _apply_fixed_campaign_horizon(
        scenario_dicts,
        horizon=cfg.horizon,
        horizon_policy=cfg.horizon_policy,
        protocol_version=cfg.protocol_version,
    )
    for planner in (p for p in cfg.planners if p.enabled and p.horizon_override is not None):
        _apply_fixed_campaign_horizon(
            scenario_dicts,
            horizon=planner.horizon_override,
            horizon_policy=cfg.horizon_policy,
            protocol_version=cfg.protocol_version,
        )
    scenario_dicts = _apply_campaign_scenario_options(
        scenario_dicts, cfg=cfg, seeds=_resolve_seed_override(cfg.seed_policy)
    )
    return _apply_radius_sweep_binding(scenario_dicts, cfg.radius_sweep), source_digest


def _apply_campaign_scenario_options(
    scenarios: list[dict[str, Any]], *, cfg: CampaignConfig, seeds: list[int] | None
) -> list[dict[str, Any]]:
    """Return the scenarios with campaign treatments and any supplied seed selection."""
    if seeds is None and not cfg.scenario_overrides and not cfg.scenario_defaults:
        return scenarios
    patched_scenarios = []
    for scenario in scenarios:
        patched = dict(scenario)
        for section, values in cfg.scenario_defaults.items():
            patched[section] = {**values, **(scenario.get(section) or {})}
        for section, values in cfg.scenario_overrides.items():
            if section == "planner_speed_profile":
                patched[section] = values
            else:
                patched[section] = {**(patched.get(section) or {}), **values}
        if seeds is not None:
            patched["seeds"] = list(seeds)
        patched_scenarios.append(patched)
    return patched_scenarios


def _resolved_seed_inventory(scenarios: list[dict[str, Any]]) -> list[int]:
    """Return sorted unique seed values actually present in campaign scenarios.

    Returns:
        Sorted list of unique integer seeds.
    """
    seeds: set[int] = set()
    for scenario in scenarios:
        scenario_seeds = scenario.get("seeds")
        if not isinstance(scenario_seeds, list):
            continue
        for value in scenario_seeds:
            try:
                seeds.add(int(value))
            except (TypeError, ValueError):
                continue
    return sorted(seeds)


def _require_backward_agreement(cfg: CampaignConfig) -> None:
    """Refuse a planner whose settings in any scene disagree with ``backward_driving``."""
    from robot_sf.benchmark.map_runner_policies.map_runner_policy_resolution import (  # noqa: PLC0415
        resolve_episode_policy_runtime,
    )

    # Only the scenes and their settings. The starts may be missing or closed on this computer.
    scenarios = _filter_scenario_candidates(
        load_scenarios(cfg.scenario_matrix_path, base_dir=cfg.scenario_matrix_path.parent),
        names=cfg.scenario_candidates.names,
        matrix_path=cfg.scenario_matrix_path,
    )
    scenarios = _apply_campaign_scenario_options(scenarios, cfg=cfg, seeds=None)
    for planner in cfg.planners:
        if not planner.enabled:
            continue
        allowed = state_for(cfg.backward_driving, planner.key)
        profile = planner.algo_config_path
        for scenario in scenarios:
            try:
                resolve_episode_policy_runtime(
                    default_algo=planner.algo,
                    algo_config_path=str(profile) if profile is not None else None,
                    scenario={**scenario, "backward_driving": allowed},
                    seed=0,
                )
            except ValueError as error:
                name = scenario.get("name") or scenario.get("scenario_id")
                raise ValueError(f"{planner.key}, {name}: {error}") from error


def _validate_campaign_config(cfg: CampaignConfig) -> None:  # noqa: C901, PLR0912, PLR0915
    """Validate campaign-level invariants after config parsing."""
    if (
        cfg.retained_metric_contract_path is not None
        and not cfg.retained_metric_contract_path.is_file()
    ):
        raise FileNotFoundError(
            f"Retained paired-effect metric contract not found: {cfg.retained_metric_contract_path}"
        )
    if cfg.retained_metric_contract_path is not None:
        load_paired_effect_metric_contract(cfg.retained_metric_contract_path)
    if cfg.backward_driving is not None:
        refuse_second_place(
            {
                "scenario_defaults": cfg.scenario_defaults,
                "scenario_overrides": cfg.scenario_overrides,
            }
        )
        _require_backward_agreement(cfg)
    if cfg.scenario_horizons_path is not None and not cfg.scenario_horizons_path.is_file():
        raise FileNotFoundError(
            f"Scenario horizon schedule not found: {cfg.scenario_horizons_path}"
        )
    if (
        cfg.route_clearance_certifications_path is not None
        and not cfg.route_clearance_certifications_path.is_file()
    ):
        raise FileNotFoundError(
            "Route-clearance certification file not found: "
            f"{cfg.route_clearance_certifications_path}"
        )
    _validate_horizon_policy(cfg.horizon_policy, cfg.protocol_version)
    if cfg.horizon_policy is not None and cfg.scenario_horizons_path is not None:
        raise ValueError("legacy_runner_cap cannot be combined with scenario_horizons")
    if cfg.scenario_horizons_path is not None:
        if cfg.scenario_horizons_sha256 is not None:
            observed = hashlib.sha256(cfg.scenario_horizons_path.read_bytes()).hexdigest()
            if cfg.scenario_horizons_sha256 != observed:
                raise ValueError("scenario_horizons_sha256 differs from schedule bytes")
        if cfg.horizon is not None:
            raise ValueError("scenario_horizons cannot be combined with fixed horizon")
        planners_with_horizon_override = [
            planner.key
            for planner in cfg.planners
            if planner.enabled and planner.horizon_override is not None
        ]
        if planners_with_horizon_override:
            names = ", ".join(sorted(planners_with_horizon_override))
            raise ValueError(
                f"scenario_horizons cannot be combined with per-planner horizon overrides: {names}"
            )
    elif cfg.scenario_horizons_sha256 is not None:
        raise ValueError("scenario_horizons_sha256 requires scenario_horizons")
    enforcement = cfg.amv_profile.coverage_enforcement
    if enforcement not in _AMV_COVERAGE_ENFORCEMENT:
        known = ", ".join(sorted(_AMV_COVERAGE_ENFORCEMENT))
        raise ValueError(f"Unsupported amv_profile.coverage_enforcement '{enforcement}'. {known}")
    for key, values in cfg.amv_profile.required_dimensions.items():
        for value in values:
            if not str(value).strip():
                raise ValueError(f"AMV required dimension '{key}' contains an empty value")
    if cfg.scenario_candidates.names and any(
        not str(name).strip() for name in cfg.scenario_candidates.names
    ):
        raise ValueError("scenario_candidates must not contain empty names")
    for scenario_name, amv_override in cfg.scenario_amv_overrides.items():
        if not str(scenario_name).strip():
            raise ValueError("scenario_amv_overrides keys must be non-empty scenario names")
        if not amv_override:
            raise ValueError(
                "scenario_amv_overrides entries must include at least one AMV taxonomy dimension"
            )
    if cfg.radius_sweep is not None:
        _validate_radius_sweep_config(cfg.radius_sweep, source="CampaignConfig.radius_sweep")
    if cfg.synthetic_actuation_profile is not None:
        if cfg.synthetic_actuation_profile.claim_scope == SYNTHETIC_ACTUATION_CLAIM_SCOPE:
            validate_synthetic_actuation_profile(cfg.synthetic_actuation_profile)
        if cfg.paper_facing:
            raise ValueError("synthetic_actuation_profile requires paper_facing=false")
        normalized_kinematics = tuple(str(value).strip().lower() for value in cfg.kinematics_matrix)
        if normalized_kinematics != ("differential_drive",):
            raise ValueError(
                "synthetic_actuation_profile requires kinematics_matrix=['differential_drive']"
            )
    if cfg.latency_stress_profile is not None:
        validate_latency_stress_profile(cfg.latency_stress_profile)
        if cfg.paper_facing:
            raise ValueError("latency_stress_profile requires paper_facing=false")
        if cfg.latency_stress_profile.action_delay_steps > 0:
            normalized_kinematics = tuple(
                str(value).strip().lower() for value in cfg.kinematics_matrix
            )
            if normalized_kinematics != ("differential_drive",):
                raise ValueError(
                    "latency_stress_profile.action_delay_steps requires "
                    "kinematics_matrix=['differential_drive']"
                )
    if cfg.snqi_contract.enforcement not in _SNQI_CONTRACT_ENFORCEMENT:
        known = ", ".join(sorted(_SNQI_CONTRACT_ENFORCEMENT))
        raise ValueError(
            f"Unsupported snqi_contract.enforcement '{cfg.snqi_contract.enforcement}'. {known}"
        )
    # Per-arm tuning-effort enforcement (issue #5143). Validate the vocabulary; the fail-closed
    # (error) gate below requires every enabled arm to have an author-declared tuning block,
    # mirroring #4970's checkpoint-provenance fail-closed spirit. A backfilled or unknown record
    # remains useful auditability metadata, but cannot satisfy this strict new-arm gate.
    if cfg.tuning_effort_enforcement not in _TUNING_EFFORT_ENFORCEMENT:
        known = ", ".join(_TUNING_EFFORT_ENFORCEMENT)
        raise ValueError(
            f"Unsupported tuning_effort_enforcement '{cfg.tuning_effort_enforcement}'. "
            f"Expected one of: {known}"
        )
    if cfg.tuning_effort_enforcement == "error":
        missing = [
            planner.key
            for planner in cfg.planners
            if planner.enabled
            and (planner.tuning is None or planner.tuning.source != TUNING_SOURCE_DECLARED)
        ]
        if missing:
            names = ", ".join(sorted(missing))
            raise ValueError(
                "tuning_effort_enforcement='error' requires an author-declared 'tuning' block "
                f"for every enabled arm; missing declared tuning block for: {names}"
            )
        validate_tuning_run_spec(
            cfg.tuning_run_provenance,
            strict=True,
            parameter_sources={
                planner.key: (
                    planner.tuning.parameters_touched if planner.tuning is not None else None
                )
                for planner in cfg.planners
                if planner.enabled
            },
        )
    if cfg.checkpoint_provenance_enforcement not in _CHECKPOINT_PROVENANCE_ENFORCEMENT:
        known = ", ".join(_CHECKPOINT_PROVENANCE_ENFORCEMENT)
        raise ValueError(
            "Unsupported checkpoint_provenance_enforcement "
            f"'{cfg.checkpoint_provenance_enforcement}'. Expected one of: {known}"
        )
    threshold_values = {
        "rank_alignment_warn_threshold": cfg.snqi_contract.rank_alignment_warn_threshold,
        "rank_alignment_fail_threshold": cfg.snqi_contract.rank_alignment_fail_threshold,
        "outcome_separation_warn_threshold": cfg.snqi_contract.outcome_separation_warn_threshold,
        "outcome_separation_fail_threshold": cfg.snqi_contract.outcome_separation_fail_threshold,
        "max_component_dominance_warn_threshold": (
            cfg.snqi_contract.max_component_dominance_warn_threshold
        ),
        "max_component_dominance_fail_threshold": (
            cfg.snqi_contract.max_component_dominance_fail_threshold
        ),
    }
    for field_name, value in threshold_values.items():
        if not math.isfinite(value):
            raise ValueError(f"snqi_contract.{field_name} must be a finite float")
    if (
        cfg.snqi_contract.rank_alignment_fail_threshold
        > cfg.snqi_contract.rank_alignment_warn_threshold
    ):
        raise ValueError(
            "snqi_contract.rank_alignment_fail_threshold must be <= rank_alignment_warn_threshold"
        )
    if (
        cfg.snqi_contract.outcome_separation_fail_threshold
        > cfg.snqi_contract.outcome_separation_warn_threshold
    ):
        raise ValueError(
            "snqi_contract.outcome_separation_fail_threshold must be <= outcome_separation_warn_threshold"
        )
    if (
        cfg.snqi_contract.max_component_dominance_fail_threshold
        < cfg.snqi_contract.max_component_dominance_warn_threshold
    ):
        raise ValueError(
            "snqi_contract.max_component_dominance_fail_threshold must be >= "
            "max_component_dominance_warn_threshold"
        )

    if cfg.paper_facing:
        if not cfg.paper_profile_version or not str(cfg.paper_profile_version).strip():
            raise ValueError("paper_facing=true requires non-empty paper_profile_version")
        paper_profile = str(cfg.paper_profile_version).strip()
        expected_kinematics = _PAPER_KINEMATICS_BY_PROFILE.get(paper_profile)
        if expected_kinematics is None:
            known_profiles = ", ".join(sorted(_PAPER_KINEMATICS_BY_PROFILE))
            raise ValueError(
                f"Unsupported paper_profile_version '{paper_profile}'. Expected one of: "
                f"{known_profiles}"
            )
        normalized_kinematics = tuple(str(value).strip().lower() for value in cfg.kinematics_matrix)
        if normalized_kinematics != expected_kinematics:
            raise ValueError(
                "paper_facing=true requires kinematics_matrix="
                f"{list(expected_kinematics)!r} for paper_profile_version='{paper_profile}'",
            )
        for planner in cfg.planners:
            if not planner.enabled:
                continue
            if not planner.planner_group_explicit:
                raise ValueError(
                    "paper_facing=true requires explicit planner_group for each enabled planner",
                )
        if cfg.comparability_mapping_path is None:
            raise ValueError("paper_facing=true requires comparability_mapping path")


def _resolve_scenario_matrix_path(
    payload: dict[str, Any], *, config_path: Path, repository_root: Path | None = None
) -> Path:
    """Resolve the campaign scenario-matrix path, failing closed when unset.

    Returns:
        Resolved scenario-matrix path.
    """
    # Imported lazily to avoid an import cycle: ``_run_state`` imports ``_sanitize_name``
    # from this module at import time, so a top-level import here would be circular.
    from robot_sf.benchmark.camera_ready._run_state import (  # noqa: PLC0415 - cycle break
        _resolve_path,
    )

    matrix_raw = payload.get("scenario_matrix")
    if not isinstance(matrix_raw, str) or not matrix_raw.strip():
        raise ValueError("Campaign config requires a non-empty 'scenario_matrix' string")
    scenario_matrix_path = _resolve_path(
        matrix_raw,
        base_dir=config_path.parent,
        repository_root=repository_root,
    )
    if scenario_matrix_path is None:
        raise FileNotFoundError(
            f"Could not resolve scenario_matrix '{matrix_raw}' from config '{config_path}'.",
        )
    return scenario_matrix_path


def _parse_planner_specs(
    planners_raw: Any, *, base_dir: Path, repository_root: Path | None = None
) -> list[PlannerSpec]:
    """Parse and validate the campaign ``planners`` list.

    Returns:
        Parsed planner specifications.
    """
    from robot_sf.benchmark.camera_ready._run_state import (  # noqa: PLC0415 - cycle break
        _resolve_path,
    )

    if not isinstance(planners_raw, list) or not planners_raw:
        raise ValueError("Campaign config requires a non-empty 'planners' list")

    planner_specs: list[PlannerSpec] = []
    for entry in planners_raw:
        if not isinstance(entry, dict):
            raise ValueError("Each planners entry must be a mapping")
        key = str(entry.get("key") or entry.get("algo") or "").strip()
        algo = str(entry.get("algo") or "").strip()
        if not key or not algo:
            raise ValueError("Planner entry requires non-empty key and algo")
        planner_group_explicit = "planner_group" in entry
        planner_group = str(entry.get("planner_group", "experimental")).strip().lower()
        if planner_group not in _PLANNER_GROUPS:
            raise ValueError(
                f"Unsupported planner_group '{planner_group}'. Expected one of: core|experimental."
            )
        planner_specs.append(
            PlannerSpec(
                key=key,
                algo=algo,
                human_model_variant=_normalize_observation_mode(
                    entry.get("human_model_variant"),
                    label="Planner entry 'human_model_variant'",
                ),
                human_model_source=_normalize_observation_mode(
                    entry.get("human_model_source"),
                    label="Planner entry 'human_model_source'",
                ),
                benchmark_profile=str(entry.get("benchmark_profile", "baseline-safe")),
                algo_config_path=_resolve_path(
                    entry.get("algo_config"),
                    base_dir=base_dir,
                    repository_root=repository_root,
                ),
                socnav_missing_prereq_policy=str(
                    entry.get("socnav_missing_prereq_policy", "fail-fast"),
                ),
                availability_gate=(
                    str(entry["availability_gate"]).strip()
                    if entry.get("availability_gate") is not None
                    else None
                ),
                fail_closed_reason=(
                    str(entry["fail_closed_reason"]).strip()
                    if entry.get("fail_closed_reason") is not None
                    else None
                ),
                adapter_impact_eval=bool(entry.get("adapter_impact_eval", False)),
                observation_mode=_normalize_observation_mode(
                    entry.get("observation_mode"),
                    label="Planner entry 'observation_mode'",
                ),
                workers_override=(
                    int(entry["workers"]) if entry.get("workers") is not None else None
                ),
                horizon_override=(
                    int(entry["horizon"]) if entry.get("horizon") is not None else None
                ),
                dt_override=(float(entry["dt"]) if entry.get("dt") is not None else None),
                enabled=bool(entry.get("enabled", True)),
                planner_group=planner_group,
                planner_group_explicit=planner_group_explicit,
                tuning=_parse_tuning_spec(entry.get("tuning"), planner_key=key),
                safety_wrapper=_parse_safety_wrapper(entry.get("safety_wrapper"), planner_key=key),
            ),
        )
    if has_predictive_alias_collision(p.key for p in planner_specs if p.enabled):
        raise ValueError("duplicate predictive_cem planner in campaign")
    return planner_specs


def _build_seed_policy(
    payload: dict[str, Any], *, base_dir: Path, repository_root: Path | None = None
) -> SeedPolicy:
    """Parse the campaign ``seed_policy`` block into a ``SeedPolicy``.

    Returns:
        Resolved seed policy with the default seed-sets path applied.
    """
    from robot_sf.benchmark.camera_ready._run_state import (  # noqa: PLC0415 - cycle break
        _resolve_path,
    )

    seed_policy_raw = payload.get("seed_policy")
    if not isinstance(seed_policy_raw, dict):
        seed_policy_raw = {}
    mode = str(seed_policy_raw.get("mode", "scenario-default"))
    seed_set = seed_policy_raw.get("seed_set")
    seed_values = seed_policy_raw.get("seeds")
    seeds = seed_values if isinstance(seed_values, list) else []
    seed_sets_path_raw = seed_policy_raw.get("seed_sets_path")
    seed_sets_path = (
        _resolve_path(
            str(seed_sets_path_raw),
            base_dir=base_dir,
            repository_root=repository_root,
        )
        if isinstance(seed_sets_path_raw, str) and seed_sets_path_raw.strip()
        else None
    )
    if seed_sets_path is None:
        root = (repository_root or get_repository_root()).resolve()
        seed_sets_path = (root / DEFAULT_SEED_SETS_PATH).resolve()
    expected_size = seed_policy_raw.get("expected_seed_set_size")
    take = seed_policy_raw.get("take")
    if expected_size is not None and (
        mode != "seed-set" or type(expected_size) is not int or expected_size < 1
    ):
        raise ValueError("expected_seed_set_size requires a positive integer and named seed set")
    if take is not None and (
        expected_size is None or type(take) is not int or not 1 <= take <= expected_size
    ):
        raise ValueError("take requires a valid prefix size of an expected seed set")
    return SeedPolicy(
        mode=mode,
        seed_set=str(seed_set) if seed_set is not None else None,
        seeds=tuple(int(seed) for seed in seeds),
        seed_sets_path=seed_sets_path,
        expected_seed_set_size=expected_size,
        take=take,
    )


def _resolve_campaign_paths(
    payload: dict[str, Any],
    *,
    base_dir: Path,
    repository_root: Path | None = None,
) -> tuple[
    Path | None,
    Path | None,
    Path | None,
    Path | None,
    Path | None,
    Path | None,
]:
    """Resolve optional campaign-level sidecar paths relative to the config directory.

    Returns:
        Tuple of ``(snqi_weights, snqi_baseline, scenario_horizons,
        route_clearance_certifications, comparability_mapping,
        retained_metric_contract)`` paths.
    """
    from robot_sf.benchmark.camera_ready._run_state import (  # noqa: PLC0415 - cycle break
        _resolve_path,
    )

    snqi_weights = _resolve_path(
        payload.get("snqi_weights"),
        base_dir=base_dir,
        repository_root=repository_root,
    )
    snqi_baseline = _resolve_path(
        payload.get("snqi_baseline"),
        base_dir=base_dir,
        repository_root=repository_root,
    )
    scenario_horizons = _resolve_path(
        payload.get("scenario_horizons"),
        base_dir=base_dir,
        repository_root=repository_root,
    )
    route_clearance_certifications_path = _resolve_path(
        payload.get("route_clearance_certifications"),
        base_dir=base_dir,
        repository_root=repository_root,
    )
    comparability_mapping_path = _resolve_path(
        payload.get("comparability_mapping"),
        base_dir=base_dir,
        repository_root=repository_root,
    )
    retained_metric_contract_path = _resolve_path(
        payload.get("retained_metric_contract"),
        base_dir=base_dir,
        repository_root=repository_root,
    )
    if comparability_mapping_path is None:
        root = (repository_root or get_repository_root()).resolve()
        default_mapping_path = (
            root / "configs/benchmarks/alyassi_comparability_map_v1.yaml"
        ).resolve()
        if default_mapping_path.exists():
            comparability_mapping_path = default_mapping_path
    return (
        snqi_weights,
        snqi_baseline,
        scenario_horizons,
        route_clearance_certifications_path,
        comparability_mapping_path,
        retained_metric_contract_path,
    )


def _resolve_campaign_observation_noise(
    payload: dict[str, Any],
    *,
    base_dir: Path,
    repository_root: Path | None = None,
) -> dict[str, Any] | None:
    """Resolve the campaign observation-noise profile relative to the config directory.

    Returns:
        Resolved observation-noise mapping, or ``None`` when unset.
    """
    from robot_sf.benchmark.camera_ready._run_state import (  # noqa: PLC0415 - cycle break
        _resolve_observation_noise,
    )

    return _resolve_observation_noise(
        payload.get("observation_noise"),
        base_dir=base_dir,
        repository_root=repository_root,
    )


def _parse_amv_required_dimensions(amv_raw: dict[str, Any]) -> dict[str, tuple[str, ...]]:
    """Parse and validate ``amv_profile.required_dimensions``.

    Returns:
        Mapping from each AMV dimension to its normalized required-value tuple.
    """
    required_raw = (
        amv_raw.get("required_dimensions")
        if isinstance(amv_raw.get("required_dimensions"), dict)
        else {}
    )
    for key in required_raw:
        if key not in _AMV_DIMENSIONS:
            known = ", ".join(_AMV_DIMENSIONS)
            raise ValueError(
                f"Unsupported amv_profile.required_dimensions key '{key}'. Expected: {known}"
            )
    required_dimensions: dict[str, tuple[str, ...]] = {}
    for dimension in _AMV_DIMENSIONS:
        values = required_raw.get(dimension, [])
        if isinstance(values, (str, int, float)):
            normalized = (str(values).strip(),) if str(values).strip() else ()
        elif isinstance(values, list):
            normalized = tuple(str(value).strip() for value in values if str(value).strip())
        else:
            normalized = ()
        required_dimensions[dimension] = normalized
    return required_dimensions


def _parse_scenario_candidates(payload: dict[str, Any]) -> tuple[str, ...]:
    """Parse the optional ``scenario_candidates`` selector.

    Returns:
        Tuple of requested scenario candidate names (empty when unset).
    """
    scenario_candidates_raw = payload.get("scenario_candidates", [])
    if isinstance(scenario_candidates_raw, (str, int, float)):
        scenario_candidates = (str(scenario_candidates_raw).strip(),)
    elif isinstance(scenario_candidates_raw, list):
        if any(not isinstance(value, (str, int, float)) for value in scenario_candidates_raw):
            raise TypeError("scenario_candidates entries must be scalar names")
        scenario_candidates = tuple(
            str(value).strip() for value in scenario_candidates_raw if str(value).strip()
        )
    elif "scenario_candidates" in payload:
        raise TypeError("scenario_candidates must be a scalar name or list of scalar names")
    else:
        scenario_candidates = ()
    return scenario_candidates


def _parse_scenario_amv_overrides(  # noqa: C901
    payload: dict[str, Any],
) -> dict[str, dict[str, str]]:
    """Parse and validate the optional ``scenario_amv_overrides`` mapping.

    Returns:
        Mapping from scenario name to AMV-dimension taxonomy overrides.
    """
    scenario_amv_overrides_raw = payload.get("scenario_amv_overrides")
    if scenario_amv_overrides_raw is None:
        return {}
    if not isinstance(scenario_amv_overrides_raw, dict):
        raise TypeError(
            "scenario_amv_overrides must be a mapping of scenario names to AMV mappings"
        )
    scenario_amv_overrides: dict[str, dict[str, str]] = {}
    for raw_scenario_name, raw_taxonomy in scenario_amv_overrides_raw.items():
        scenario_name = str(raw_scenario_name).strip()
        if not scenario_name:
            raise ValueError("scenario_amv_overrides keys must be non-empty scenario names")
        if not isinstance(raw_taxonomy, dict):
            raise TypeError(
                "scenario_amv_overrides entries must be mappings keyed by AMV dimension"
            )
        taxonomy: dict[str, str] = {}
        for raw_dimension, raw_value in raw_taxonomy.items():
            dimension = str(raw_dimension).strip()
            if dimension not in _AMV_DIMENSIONS:
                known = ", ".join(_AMV_DIMENSIONS)
                raise ValueError(
                    f"Unsupported scenario_amv_overrides dimension '{dimension}'. Expected: {known}"
                )
            if raw_value is None:
                raise ValueError(
                    "scenario_amv_overrides values must be non-empty strings when provided"
                )
            value = str(raw_value).strip()
            if not value:
                raise ValueError(
                    "scenario_amv_overrides values must be non-empty strings when provided"
                )
            taxonomy[dimension] = value
        if not taxonomy:
            raise ValueError(
                "scenario_amv_overrides entries must include at least one AMV taxonomy dimension"
            )
        scenario_amv_overrides[scenario_name] = taxonomy
    return scenario_amv_overrides


def _parse_radius_sweep(  # noqa: C901
    raw: Any,
    *,
    config_path: Path,
) -> RadiusSweepConfig | None:
    """Parse the optional issue #6642 radius-binding block.

    Returns:
        Typed radius-binding configuration, or ``None`` when the block is absent.
    """
    if raw is None:
        return None
    if not isinstance(raw, Mapping):
        raise TypeError(f"radius_sweep must be a mapping: {config_path}")

    def _required_int(key: str) -> int:
        value = raw.get(key)
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"radius_sweep.{key} must be an integer: {config_path}")
        return value

    def _optional_int(key: str) -> int | None:
        value = raw.get(key)
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"radius_sweep.{key} must be an integer when provided: {config_path}")
        return value

    arm_key = raw.get("arm_key")
    if not isinstance(arm_key, str) or not arm_key.strip():
        raise TypeError(f"radius_sweep.arm_key must be a non-empty string: {config_path}")
    radius_raw = raw.get("radius_m")
    try:
        radius_m = float(radius_raw)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"radius_sweep.radius_m must be numeric: {config_path}") from exc
    baseline_arm = raw.get("baseline_arm")
    if not isinstance(baseline_arm, bool):
        raise TypeError(f"radius_sweep.baseline_arm must be a boolean: {config_path}")
    status = raw.get("runtime_binding_status")
    if not isinstance(status, str) or not status.strip():
        raise TypeError(
            f"radius_sweep.runtime_binding_status must be a non-empty string: {config_path}"
        )
    contract_version = raw.get("binding_contract_version")
    if contract_version is not None and not isinstance(contract_version, str):
        raise TypeError(
            f"radius_sweep.binding_contract_version must be a string when provided: {config_path}"
        )
    receipt_sha = raw.get("gate1_receipt_sha256")
    if receipt_sha is not None and not isinstance(receipt_sha, str):
        raise TypeError(
            f"radius_sweep.gate1_receipt_sha256 must be a string when provided: {config_path}"
        )
    source_commit = raw.get("gate1_source_commit")
    if source_commit is not None and not isinstance(source_commit, str):
        raise TypeError(
            f"radius_sweep.gate1_source_commit must be a string when provided: {config_path}"
        )
    note = raw.get("runtime_binding_note")
    if note is not None and not isinstance(note, str):
        raise TypeError(
            f"radius_sweep.runtime_binding_note must be a string when provided: {config_path}"
        )

    parsed = RadiusSweepConfig(
        issue=_required_int("issue"),
        parent_issue=_required_int("parent_issue"),
        arm_key=arm_key.strip(),
        radius_m=radius_m,
        baseline_arm=baseline_arm,
        runtime_binding_status=status.strip(),
        binding_contract_version=(
            contract_version.strip() if isinstance(contract_version, str) else None
        ),
        gate1_canary_issue=_optional_int("gate1_canary_issue"),
        gate1_receipt_sha256=(receipt_sha.strip() if isinstance(receipt_sha, str) else None),
        gate1_source_commit=(source_commit.strip() if isinstance(source_commit, str) else None),
        runtime_binding_note=note.strip() if isinstance(note, str) else None,
    )
    _validate_radius_sweep_config(parsed, source=f"radius_sweep in {config_path}")
    return parsed


@dataclass(frozen=True)
class _ParsedCampaignConfig:
    """Parsed campaign components carried from parsing into final assembly.

    ``load_campaign_config`` populates these via focused helpers (preserving the
    historical validation order) and ``_assemble_campaign_config`` projects them,
    plus flat scalar defaults read from the raw payload, into ``CampaignConfig``.
    """

    name: str
    scenario_matrix_path: Path
    planner_specs: tuple[PlannerSpec, ...]
    seed_policy: SeedPolicy
    snqi_weights_path: Path | None
    snqi_baseline_path: Path | None
    scenario_horizons_path: Path | None
    route_clearance_certifications_path: Path | None
    comparability_mapping_path: Path | None
    retained_metric_contract_path: Path | None
    amv_raw: dict[str, Any]
    snqi_contract_raw: dict[str, Any]
    required_dimensions: dict[str, tuple[str, ...]]
    scenario_candidates: tuple[str, ...]
    scenario_amv_overrides: dict[str, dict[str, str]]
    radius_sweep: RadiusSweepConfig | None
    synthetic_actuation_raw: dict[str, Any] | None
    kinematics_matrix: tuple[str, ...]
    tuning_run_provenance: TuningRunSpec | None


def _build_amv_profile_config(
    amv_raw: dict[str, Any],
    required_dimensions: dict[str, tuple[str, ...]],
) -> AmvProfileConfig:
    """Build the ``AmvProfileConfig`` from the raw ``amv_profile`` block.

    Returns:
        Constructed AMV profile configuration.
    """
    return AmvProfileConfig(
        name=str(amv_raw.get("name", "amv-paper-v1")).strip() or "amv-paper-v1",
        contract_version=str(amv_raw.get("contract_version", "1")).strip() or "1",
        coverage_enforcement=(
            str(amv_raw.get("coverage_enforcement", "warn")).strip().lower() or "warn"
        ),
        required_dimensions=required_dimensions,
    )


def _build_synthetic_actuation_profile(
    synthetic_actuation_raw: dict[str, Any] | None,
) -> SyntheticActuationProfile | None:
    """Build the optional ``SyntheticActuationProfile`` from its raw block.

    Returns:
        Constructed synthetic-actuation profile, or ``None`` when unset.
    """
    if synthetic_actuation_raw is None:
        return None
    return SyntheticActuationProfile(
        name=str(synthetic_actuation_raw.get("name", "")).strip(),
        profile_version=(str(synthetic_actuation_raw.get("profile_version", "v0")).strip() or "v0"),
        claim_scope=(
            str(synthetic_actuation_raw.get("claim_scope", "synthetic-only")).strip()
            or "synthetic-only"
        ),
        claim_boundary=str(synthetic_actuation_raw.get("claim_boundary", "")).strip(),
        max_linear_accel_m_s2=float(synthetic_actuation_raw.get("max_linear_accel_m_s2", 0.0)),
        max_linear_decel_m_s2=float(synthetic_actuation_raw.get("max_linear_decel_m_s2", 0.0)),
        max_yaw_rate_rad_s=float(synthetic_actuation_raw.get("max_yaw_rate_rad_s", 0.0)),
        max_angular_accel_rad_s2=float(
            synthetic_actuation_raw.get("max_angular_accel_rad_s2", 0.0)
        ),
        latency_mode=(
            str(synthetic_actuation_raw.get("latency_mode", "zero-step-delay")).strip().lower()
        ),
        update_mode=(
            str(synthetic_actuation_raw.get("update_mode", "10hz-matched")).strip().lower()
        ),
        variability_distribution=_optional_synthetic_actuation_profile_mapping(
            synthetic_actuation_raw,
            "variability_distribution",
        ),
        variability_sample=_optional_synthetic_actuation_profile_mapping(
            synthetic_actuation_raw,
            "variability_sample",
        ),
        provenance=_optional_synthetic_actuation_profile_mapping(
            synthetic_actuation_raw,
            "provenance",
        ),
    )


def _build_snqi_contract_config(snqi_contract_raw: dict[str, Any]) -> SnqiContractConfig:
    """Build the ``SnqiContractConfig`` from the raw ``snqi_contract`` block.

    Returns:
        Constructed SNQI contract configuration.
    """
    return SnqiContractConfig(
        enabled=bool(snqi_contract_raw.get("enabled", True)),
        enforcement=(str(snqi_contract_raw.get("enforcement", "warn")).strip().lower() or "warn"),
        rank_alignment_warn_threshold=float(
            snqi_contract_raw.get("rank_alignment_warn_threshold", 0.5)
        ),
        rank_alignment_fail_threshold=float(
            snqi_contract_raw.get("rank_alignment_fail_threshold", 0.3)
        ),
        outcome_separation_warn_threshold=float(
            snqi_contract_raw.get("outcome_separation_warn_threshold", 0.05)
        ),
        outcome_separation_fail_threshold=float(
            snqi_contract_raw.get("outcome_separation_fail_threshold", 0.0)
        ),
        max_component_dominance_warn_threshold=float(
            snqi_contract_raw.get("max_component_dominance_warn_threshold", 0.24)
        ),
        max_component_dominance_fail_threshold=float(
            snqi_contract_raw.get("max_component_dominance_fail_threshold", 0.27)
        ),
        calibration_seed=int(snqi_contract_raw.get("calibration_seed", 123)),
        calibration_trials=int(snqi_contract_raw.get("calibration_trials", 3000)),
    )


def _load_snqi_acquisition_binding(raw: Any, config_path: Path) -> dict[str, Any] | None:
    """Retain the source acquisition contract independently of pending scoring.

    Returns:
        Validated acquisition assets, or None for an immediate/historical spec."""
    from robot_sf.benchmark.snqi.v2_binding import load_acquisition_binding  # noqa: PLC0415

    return load_acquisition_binding(raw, config_path)


def _load_snqi_v2_config(
    raw: Any, config_path: Path, *, evaluation_scenario_horizons: Mapping[str, int] | None = None
) -> SnqiV2Spec | None:
    """Resolve explicit versioned assets relative to the campaign config.

    Returns:
        Validated result described above.
    """
    if raw is None:
        return None
    from robot_sf.benchmark.snqi.v2_binding import load_acquisition_binding  # noqa: PLC0415

    if load_acquisition_binding(raw, config_path) is not None:
        return None
    if not isinstance(raw, dict) or set(raw) != {"weights_path", "anchors_path", "family_path"}:
        raise ValueError("snqi_v2_spec requires exactly weights_path, anchors_path, family_path")
    paths = []
    for key in ("weights_path", "anchors_path", "family_path"):
        path = Path(raw[key])
        if not path.is_absolute():
            local = config_path.parent / path
            path = local if local.exists() else get_repository_root() / path
        paths.append(path)
    from robot_sf.benchmark.metric_definitions import METRIC_SCHEMA_VERSION  # noqa: PLC0415

    return load_snqi_v2_spec(
        *paths,
        expected_metric_schema_version=METRIC_SCHEMA_VERSION,
        evaluation_scenario_horizons=evaluation_scenario_horizons,
    )


def _load_backward_driving(
    payload: dict[str, Any], *, config_path: Path, repository_root: Path | None
) -> dict[str, bool] | None:
    """Return which planners may drive backward, or None when the campaign does not say."""
    from robot_sf.benchmark.camera_ready._run_state import (  # noqa: PLC0415 - cycle break
        _resolve_path,
    )

    def read(name: str) -> str:
        path = _resolve_path(name, base_dir=config_path.parent, repository_root=repository_root)
        if path is None:
            raise ValueError("backward_driving names no file")
        return path.read_text(encoding="utf-8")

    return parse_backward_driving(payload.get("backward_driving"), read=read)


def _assemble_campaign_config(
    parsed: _ParsedCampaignConfig,
    *,
    payload: dict[str, Any],
    config_path: Path,
    source_config_sha256: str,
    repository_root: Path | None = None,
) -> CampaignConfig:
    """Assemble the final ``CampaignConfig`` from parsed components and scalar defaults.

    Returns:
        Fully constructed campaign configuration dataclass.
    """
    mode = payload.get("numerical_mode")
    if mode is not None:
        from robot_sf._numerical_mode import (  # noqa: PLC0415
            PINNED_LEARNED_ALGOS,
            PINNED_MODE,
            validate_pinned_campaign_arm,
        )

        if mode != PINNED_MODE:
            raise ValueError("Unsupported campaign numerical_mode")
        for planner in parsed.planner_specs:
            validate_pinned_campaign_arm(planner.algo)
            if planner.algo in PINNED_LEARNED_ALGOS:
                arm = yaml.safe_load(planner.algo_config_path.read_text())
                if arm.get("numerical_mode") != mode:
                    raise ValueError(
                        "Campaign numerical_mode does not match learned planner config"
                    )
    return CampaignConfig(
        name=parsed.name,
        scenario_matrix_path=parsed.scenario_matrix_path,
        planners=parsed.planner_specs,
        scenario_candidates=ScenarioCandidateSelection(names=parsed.scenario_candidates),
        scenario_amv_overrides=parsed.scenario_amv_overrides,
        radius_sweep=parsed.radius_sweep,
        scenario_horizons_path=parsed.scenario_horizons_path,
        scenario_horizons_sha256=payload.get("scenario_horizons_sha256"),
        backward_driving=_load_backward_driving(
            payload, config_path=config_path, repository_root=repository_root
        ),
        seed_policy=parsed.seed_policy,
        workers=int(payload.get("workers", 1)),
        horizon=(int(payload["horizon"]) if payload.get("horizon") is not None else None),
        horizon_policy=payload.get("horizon_policy"),
        numerical_mode=payload.get("numerical_mode"),
        protocol_version=payload.get("protocol_version"),
        dt=(float(payload["dt"]) if payload.get("dt") is not None else None),
        record_forces=bool(payload.get("record_forces", True)),
        record_planner_decision_trace=bool(payload.get("record_planner_decision_trace", False)),
        record_simulation_step_trace=bool(payload.get("record_simulation_step_trace", False)),
        telemetry=(
            normalize_telemetry_profile(payload.get("telemetry")).to_mapping()
            if payload.get("telemetry") is not None
            else None
        ),
        resume=bool(payload.get("resume", True)),
        bootstrap_samples=int(payload.get("bootstrap_samples", 400)),
        bootstrap_confidence=float(payload.get("bootstrap_confidence", 0.95)),
        bootstrap_seed=int(payload.get("bootstrap_seed", 123)),
        snqi_weights_path=parsed.snqi_weights_path,
        snqi_baseline_path=parsed.snqi_baseline_path,
        snqi_v2_spec=None,
        snqi_v2_binding=_load_snqi_acquisition_binding(payload.get("snqi_v2_spec"), config_path),
        stop_on_failure=bool(payload.get("stop_on_failure", False)),
        export_publication_bundle=bool(payload.get("export_publication_bundle", True)),
        include_videos_in_publication=bool(payload.get("include_videos_in_publication", False)),
        overwrite_publication_bundle=bool(payload.get("overwrite_publication_bundle", True)),
        repository_url=str(payload.get("repository_url", "https://github.com/ll7/robot_sf_ll7")),
        release_tag=str(payload.get("release_tag", "{release_tag}")),
        doi=str(payload.get("doi", "10.5281/zenodo.<record-id>")),
        paper_interpretation_profile=str(
            payload.get("paper_interpretation_profile", "baseline-ready-core")
        ),
        preview_scenario_limit=int(payload.get("preview_scenario_limit", 100)),
        kinematics_matrix=parsed.kinematics_matrix,
        holonomic_command_mode=str(payload.get("holonomic_command_mode", "vx_vy")).strip(),
        arm_isolation=_normalize_arm_isolation(payload.get("arm_isolation", "in_process")),
        observation_mode=_normalize_observation_mode(
            payload.get("observation_mode"),
            label="Campaign 'observation_mode'",
        ),
        paper_facing=bool(payload.get("paper_facing", False)),
        paper_profile_version=(
            str(payload.get("paper_profile_version")).strip()
            if payload.get("paper_profile_version") is not None
            else None
        ),
        amv_profile=_build_amv_profile_config(parsed.amv_raw, parsed.required_dimensions),
        synthetic_actuation_profile=_build_synthetic_actuation_profile(
            parsed.synthetic_actuation_raw
        ),
        latency_stress_profile=load_latency_stress_profile(payload.get("latency_stress_profile")),
        comparability_mapping_path=parsed.comparability_mapping_path,
        route_clearance_certifications_path=parsed.route_clearance_certifications_path,
        retained_metric_contract_path=parsed.retained_metric_contract_path,
        snqi_contract=_build_snqi_contract_config(parsed.snqi_contract_raw),
        observation_noise=_resolve_campaign_observation_noise(
            payload,
            base_dir=config_path.parent,
            repository_root=repository_root,
        ),
        tuning_effort_enforcement=(
            str(payload.get("tuning_effort_enforcement", "off")).strip().lower() or "off"
        ),
        tuning_run_provenance=parsed.tuning_run_provenance,
        checkpoint_provenance_enforcement=(
            str(payload.get("checkpoint_provenance_enforcement", "off")).strip().lower() or "off"
        ),
        safety_wrapper=_parse_safety_wrapper(
            payload.get("safety_wrapper"), planner_key="<campaign>"
        ),
        source_config_path=config_path,
        source_config_sha256=source_config_sha256,
    )


def _parse_episode_inventory_options(
    payload: dict[str, Any], *, config_path: Path, root: Path | None
) -> dict[str, Any]:
    """Parse optional campaign inventory, treatment and execution status.

    Returns:
        Parsed optional campaign fields.
    """
    from robot_sf.benchmark.camera_ready._run_state import _resolve_path  # noqa: PLC0415

    raw = payload.get("episode_inventory")
    inventory = None
    if raw is not None:
        if not isinstance(raw, dict) or set(raw) != {"register_path", "expected_count"}:
            raise ValueError("episode_inventory requires register_path and expected_count")
        count = raw["expected_count"]
        if type(count) is not int or count < 1:
            raise ValueError("episode_inventory.expected_count must be a positive integer")
        register = _resolve_path(
            raw["register_path"], base_dir=config_path.parent, repository_root=root
        )
        if register is None:
            raise ValueError("episode_inventory.register_path is required")
        inventory = EpisodeInventoryConfig(register, count)
    blocker = payload.get("execution_blocker")
    if blocker is not None and (not isinstance(blocker, str) or not blocker.strip()):
        raise ValueError("execution_blocker must be a non-empty reason")
    return {
        "episode_inventory": inventory,
        "execution_blocker": blocker,
        **_parse_scenario_options(payload),
    }


def _parse_scenario_options(payload: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Validate the campaign's scenario treatments.

    Returns:
        Scenario defaults and overrides with validated values.
    """
    scenario_options = {}
    allowed = {"robot_config", "simulation_config", "observation_visibility", "occupancy_grid"}
    for key in ("scenario_defaults", "scenario_overrides"):
        sections = payload.get(key, {})
        if not isinstance(sections, dict):
            raise ValueError(f"{key} requires supported scenario sections as mappings")
        for section, values in sections.items():
            if key == "scenario_overrides" and section == "planner_speed_profile":
                if values not in ("plant_bound", "legacy_planner_caps"):
                    raise ValueError("Invalid scenario_overrides.planner_speed_profile")
            elif key == "scenario_overrides" and section == "side_test":
                if values != MIRROR:
                    raise ValueError("Invalid scenario_overrides.side_test")
            elif section not in allowed or not isinstance(values, dict):
                raise ValueError(f"{key} requires supported scenario sections as mappings")
        scenario_options[key] = sections
    return scenario_options


def load_campaign_config(path: Path, *, repository_root: Path | None = None) -> CampaignConfig:
    """Load and validate a camera-ready benchmark campaign YAML config.

    Returns:
        Parsed campaign configuration dataclass.
    """
    config_path = path.resolve()
    source_config_bytes = config_path.read_bytes()
    payload = yaml.safe_load(source_config_bytes.decode("utf-8")) or {}
    if not isinstance(payload, dict):
        raise ValueError(f"Campaign config must be a mapping: {config_path}")

    historical = HISTORICAL_CAMPAIGN_REGISTRY.get(hashlib.sha256(source_config_bytes).hexdigest())
    if historical is not None:
        payload = {**payload, "protocol_version": historical[0], "horizon_policy": historical[1]}
    elif payload.get("horizon_policy") is not None:
        _validate_horizon_policy(payload["horizon_policy"], payload.get("protocol_version"))
        raise ValueError("legacy_runner_cap requires exact historical content registry admission")

    base_dir = config_path.parent
    name = str(payload.get("name") or config_path.stem)
    if payload.get("execution_blocker") and not payload.get("scenario_matrix"):
        raise ValueError(f"Campaign is not runnable: {payload['execution_blocker']}")
    scenario_matrix_path = _resolve_scenario_matrix_path(
        payload,
        config_path=config_path,
        repository_root=repository_root,
    )
    planner_specs = tuple(
        _parse_planner_specs(
            payload.get("planners"),
            base_dir=base_dir,
            repository_root=repository_root,
        )
    )
    seed_policy = _build_seed_policy(
        payload,
        base_dir=base_dir,
        repository_root=repository_root,
    )
    (
        snqi_weights_path,
        snqi_baseline_path,
        scenario_horizons_path,
        route_clearance_certifications_path,
        comparability_mapping_path,
        retained_metric_contract_path,
    ) = _resolve_campaign_paths(
        payload,
        base_dir=base_dir,
        repository_root=repository_root,
    )
    amv_raw = payload.get("amv_profile") if isinstance(payload.get("amv_profile"), dict) else {}
    snqi_contract_raw = (
        payload.get("snqi_contract") if isinstance(payload.get("snqi_contract"), dict) else {}
    )
    required_dimensions = _parse_amv_required_dimensions(amv_raw)
    scenario_candidates = _parse_scenario_candidates(payload)
    scenario_amv_overrides = _parse_scenario_amv_overrides(payload)
    radius_sweep = _parse_radius_sweep(payload.get("radius_sweep"), config_path=config_path)
    synthetic_actuation_raw = payload.get("synthetic_actuation_profile")
    if synthetic_actuation_raw is not None and not isinstance(synthetic_actuation_raw, dict):
        raise TypeError("synthetic_actuation_profile must be a mapping when provided")
    if synthetic_actuation_raw is not None:
        validate_actuation_profile_claim_boundary(synthetic_actuation_raw)
    kinematics_matrix = _normalize_kinematics_matrix(
        payload.get("kinematics_matrix", ["differential_drive"])
    )
    tuning_run_key = "tuning_run_provenance"
    tuning_run_raw = payload.get(tuning_run_key)
    if tuning_run_raw is None and "tuning_run" in payload:
        tuning_run_key = "tuning_run"
        tuning_run_raw = payload.get(tuning_run_key)
    tuning_run_provenance = parse_tuning_run_spec(tuning_run_raw, source=tuning_run_key)
    parsed = _ParsedCampaignConfig(
        name=name,
        scenario_matrix_path=scenario_matrix_path,
        planner_specs=planner_specs,
        seed_policy=seed_policy,
        snqi_weights_path=snqi_weights_path,
        snqi_baseline_path=snqi_baseline_path,
        scenario_horizons_path=scenario_horizons_path,
        route_clearance_certifications_path=route_clearance_certifications_path,
        comparability_mapping_path=comparability_mapping_path,
        retained_metric_contract_path=retained_metric_contract_path,
        amv_raw=amv_raw,
        snqi_contract_raw=snqi_contract_raw,
        required_dimensions=required_dimensions,
        scenario_candidates=scenario_candidates,
        scenario_amv_overrides=scenario_amv_overrides,
        radius_sweep=radius_sweep,
        synthetic_actuation_raw=synthetic_actuation_raw,
        kinematics_matrix=kinematics_matrix,
        tuning_run_provenance=tuning_run_provenance,
    )
    cfg = _assemble_campaign_config(
        parsed,
        payload=payload,
        config_path=config_path,
        source_config_sha256=hashlib.sha256(source_config_bytes).hexdigest(),
        repository_root=repository_root,
    )
    cfg = replace(
        cfg,
        **_parse_episode_inventory_options(payload, config_path=config_path, root=repository_root),
    )
    _validate_campaign_config(cfg)
    if payload.get("snqi_v2_spec") is not None and cfg.snqi_v2_binding is None:
        scenarios = _load_campaign_scenarios(cfg, repository_root)
        cfg = replace(
            cfg,
            snqi_v2_spec=_load_snqi_v2_config(
                payload["snqi_v2_spec"],
                config_path,
                evaluation_scenario_horizons={
                    scenario["name"]: scenario["simulation_config"]["max_episode_steps"]
                    for scenario in scenarios
                },
            ),
        )
        cfg.snqi_v2_spec.validate_evaluation_schedule(
            {
                scenario["name"]: scenario["simulation_config"]["max_episode_steps"]
                for scenario in scenarios
            }
        )
    return cfg


def with_execution_workers(cfg: CampaignConfig, workers: int) -> CampaignConfig:
    """Apply one pool size across the campaign while retaining source provenance.

    Returns:
        A copy with the requested pool size and its origin recorded.
    """
    if type(workers) is not int or workers < 1:
        raise ValueError("Execution workers must be a positive integer")
    if any(planner.workers_override is not None for planner in cfg.planners):
        raise ValueError("Execution workers conflict with planner worker overrides")
    return replace(cfg, workers=workers, workers_source="override")
