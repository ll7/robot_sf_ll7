"""Materialize an opt-in common-speed treatment for release planner campaigns.

The generated inputs are diagnostic artifacts, not new release configurations.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import subprocess
from pathlib import Path
from typing import Any, cast

import yaml

from robot_sf.benchmark.algorithm_readiness import predictive_planner_key
from robot_sf.benchmark.camera_ready._config import _load_campaign_scenarios, load_campaign_config
from robot_sf.benchmark.camera_ready._run_state import _resolve_path as _resolve_campaign_path
from robot_sf.benchmark.map_runner_policies.map_runner_policy_resolution import (
    _parse_algo_config,
    _resolve_config_path,
)
from robot_sf.benchmark.policy_search_manifest import deep_merge_config, is_candidate_manifest
from robot_sf.common.artifact_paths import get_repository_root
from robot_sf.training.scenario_loader import _resolve_includes, _resolve_route_overrides_path

_SUPPORTED = frozenset(
    {
        "goal",
        "social_force",
        "orca",
        "ppo",
        "prediction_planner",
        "socnav_sampling",
        "sacadrl",
        "hybrid_rule_local_planner",
        "guarded_ppo",
        "predictive_cem",
        "risk_dwa",
    }
)
_CANDIDATE_FIELDS = frozenset(
    {"name", "algo", "base_config_path", "params", "release_parameter_freeze"}
)
_ADDITIONAL_CANDIDATE_FIELDS = {
    "orca": frozenset({"family_overrides"}),
    "risk_dwa": frozenset(),
}


def _rescale_risk_dwa_grid(config: dict[str, Any], cap: float) -> list[float]:
    """Rescale absolute candidate speeds using their original effective ceiling.

    Returns:
        Candidate speeds at the requested ceiling.
    """
    values = config.get("linear_candidates")
    try:
        old_cap = float(config.get("max_linear_speed", 0))
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Invalid Risk-DWA candidate grid ceiling") from exc
    if not math.isfinite(old_cap) or old_cap <= 0 or not isinstance(values, list):
        raise ValueError("Invalid Risk-DWA candidate grid")
    if any(not isinstance(v, (int, float)) or not 0 <= v <= old_cap for v in values):
        raise ValueError("Risk-DWA candidates must lie within the original ceiling")
    return [(float(v) / old_cap) * cap for v in values]


def _limit_speed_overrides(config: dict[str, Any], section: str, cap: float) -> None:
    """Apply the ceiling to overrides that would otherwise replace the default cap."""
    entries = config.get(section, {})
    if not isinstance(entries, dict):
        raise ValueError(f"{section} must be a mapping")
    for entry in entries.values():
        if not isinstance(entry, dict):
            raise ValueError(f"{section} entry must be a mapping")
        if "max_linear_speed" in entry:
            entry["max_linear_speed"] = cap


def _limit_config(algo: str, original: dict[str, Any], cap: float) -> dict[str, Any]:  # noqa: C901, PLR0912
    """Return a treated copy of a flat or hybrid planner configuration."""
    if predictive_planner_key(algo) not in _SUPPORTED:
        raise ValueError(f"Common speed ceiling does not support planner {algo!r}")
    result = copy.deepcopy(original)
    if algo == "hybrid_rule_local_planner":
        # A modified candidate is no longer the frozen release candidate.
        result.pop("release_parameter_freeze", None)
        if not is_candidate_manifest(result):
            result["max_linear_speed"] = cap
            return result
        params = result.setdefault("params", {})
        if not isinstance(params, dict):
            raise ValueError("Hybrid candidate params must be a mapping")
        params["max_linear_speed"] = cap
        for section in ("family_overrides", "scenario_overrides"):
            _limit_speed_overrides(result, section, cap)
        switches = result.get("scenario_algo_overrides", {})
        if not isinstance(switches, dict):
            raise ValueError("scenario_algo_overrides must be a mapping")
        for entry in switches.values():
            if not isinstance(entry, dict) or entry.get("algo") != "orca":
                raise ValueError("Unsupported hybrid scenario algorithm override")
            nested = entry.setdefault("params", {})
            if not isinstance(nested, dict):
                raise ValueError("Hybrid scenario algorithm params must be a mapping")
            nested["max_linear_speed"] = cap
        return result
    if algo == "goal":
        result["max_speed"] = cap
    if algo in {"ppo", "guarded_ppo"}:
        result["v_max"] = cap
    result["max_linear_speed"] = cap
    if algo == "social_force":
        result["social_force_desired_speed"] = cap
    if algo == "sacadrl":
        result["sacadrl_pref_speed"] = cap
    if algo == "guarded_ppo":
        fallback = result.setdefault("fallback_risk_dwa", {})
        if not isinstance(fallback, dict):
            raise ValueError("fallback_risk_dwa must be a mapping")
        fallback["max_linear_speed"] = cap
    if algo == "risk_dwa" and "linear_candidates" in result:
        result["linear_candidates"] = _rescale_risk_dwa_grid(original, cap)
    return result


def _limit_non_hybrid_candidate(
    algo: str, manifest: dict[str, Any], cap: float, source: Path, root: Path
) -> dict[str, Any]:
    """Apply the ceiling to the supported ORCA and Risk-DWA manifest fields.

    Returns:
        Treated manifest with its base path anchored to the source file.
    """
    additional_fields = _ADDITIONAL_CANDIDATE_FIELDS.get(algo)
    if additional_fields is None or manifest.keys() - (_CANDIDATE_FIELDS | additional_fields):
        raise ValueError(f"Unsupported {algo} candidate manifest fields")

    result = copy.deepcopy(manifest)
    result.pop("release_parameter_freeze", None)
    params = result.setdefault("params", {})
    if not isinstance(params, dict):
        raise ValueError(f"Unsupported {algo} candidate manifest: params must be a mapping")

    base = {}
    if "base_config_path" in result:
        path = _resolve_config_path(source.parent, result["base_config_path"], config_root=root)
        if path is None:
            raise ValueError(f"Unsupported {algo} candidate manifest: invalid base_config_path")
        base = _parse_algo_config(str(path))
        if is_candidate_manifest(base):
            raise ValueError(f"Unsupported {algo} candidate manifest: base config must be flat")
        result["base_config_path"] = str(path)

    if algo == "risk_dwa":
        original = deep_merge_config(base, params)
        params["linear_candidates"] = _rescale_risk_dwa_grid(original, cap)
    else:
        _limit_speed_overrides(result, "family_overrides", cap)
    params["max_linear_speed"] = cap
    return result


def _bytes(payload: Any) -> bytes:
    return yaml.safe_dump(payload, sort_keys=False, allow_unicode=True).encode("utf-8")


def _treated_planner_config(
    algo: str, source: Path | None, cap: float, root: Path
) -> dict[str, Any]:
    """Apply the ceiling while keeping manifest base paths tied to the source file.

    Returns:
        Planner config ready to write to the generated campaign directory.
    """
    original = _parse_algo_config(str(source)) if source is not None else {}
    if (
        source is not None
        and algo != "hybrid_rule_local_planner"
        and is_candidate_manifest(original)
    ):
        return _limit_non_hybrid_candidate(algo, original, cap, source, root)
    treated = _limit_config(algo, original, cap)
    if algo == "hybrid_rule_local_planner" and source is not None:
        for entry in (treated, *treated.get("scenario_algo_overrides", {}).values()):
            path = _resolve_config_path(
                source.parent, entry.get("base_config_path"), config_root=root
            )
            if path is not None:
                entry["base_config_path"] = str(path)
    return treated


def _write_once(path: Path, data: bytes) -> None:
    """Refuse a changed input on resume; repair a missing file after interruption."""
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"Derived input changed; use a fresh directory: {path.name}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes(data)
    temporary.replace(path)


def _source_inventory(  # noqa: C901
    cfg: Any, source_path: Path, *, observation_noise_path: Path | None
) -> dict[str, str]:
    """Hash the campaign sidecars, scenario manifests and assets, and planner dependencies.

    Returns:
        Mapping of input paths to SHA-256 digests.
    """
    root = get_repository_root().resolve()
    paths = {
        source_path.resolve(),
        (root / "model/registry.yaml").resolve(),
        Path(__file__).resolve(),
    }
    pending = [cfg.scenario_matrix_path.resolve()]
    while pending:
        path = pending.pop()
        if path in paths:
            continue
        paths.add(path)
        payload = yaml.safe_load(path.read_bytes())
        if isinstance(payload, dict):
            pending.extend(_resolve_includes(payload, source=path))
    for scenario in _load_campaign_scenarios(cfg):
        map_file = scenario.get("map_file")
        if isinstance(map_file, str):
            path = Path(map_file)
            paths.add((path if path.is_absolute() else root / path).resolve())
        route_file = scenario.get("route_overrides_file")
        if isinstance(route_file, str) and route_file.strip():
            path = _resolve_route_overrides_path(
                route_file, scenario_path=root / "scoped_scenarios.json"
            )
            paths.add(path.resolve())
    for planner in cfg.planners:
        if planner.algo_config_path is None:
            continue
        path = planner.algo_config_path.resolve()
        paths.add(path)
        payload = yaml.safe_load(path.read_bytes())
        if isinstance(payload, dict):
            references = [payload.get("base_config_path")]
            for entry in payload.get("scenario_algo_overrides", {}).values():
                if isinstance(entry, dict):
                    references.append(entry.get("base_config_path"))
            for reference in references:
                candidate = _resolve_config_path(path.parent, reference, config_root=root)
                if candidate is not None:
                    paths.add(candidate)
    for path in (
        cfg.scenario_horizons_path,
        cfg.route_clearance_certifications_path,
        cfg.comparability_mapping_path,
        cfg.retained_metric_contract_path,
        cfg.snqi_weights_path,
        cfg.snqi_baseline_path,
        observation_noise_path,
        cfg.seed_policy.seed_sets_path if cfg.seed_policy.mode == "seed-set" else None,
    ):
        if path is not None:
            paths.add(path.resolve())
    return {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(paths)}


def materialize_common_speed_cap(config_path: Path, output_dir: Path, cap: float) -> Path:  # noqa: C901
    """Create stable, resumable campaign inputs with a common global ceiling.

    The source is not modified. Release/frozen claims and publication export are
    refused: generated treatments are separate development campaigns.

    Returns:
        Path to the derived campaign configuration.
    """
    if isinstance(cap, bool) or not math.isfinite(cap) or cap <= 0:
        raise ValueError("Common speed ceiling must be finite and positive")
    config_path = config_path.resolve()
    output_dir = output_dir.resolve()
    source = yaml.safe_load(config_path.read_bytes())
    if not isinstance(source, dict):
        raise ValueError("Campaign configuration must be a mapping")
    if source.get("paper_facing") or source.get("export_publication_bundle", True):
        raise ValueError("Common speed treatments must be non-paper and disable publication export")
    if source.get("snqi_v2_spec") is not None:
        raise ValueError("Common speed treatment does not admit a release SNQI-v2 binding")
    cfg = load_campaign_config(config_path)
    if cfg.kinematics_matrix != ("differential_drive",):
        raise ValueError("Common speed treatment requires differential-drive campaigns")
    if any(predictive_planner_key(p.algo) not in _SUPPORTED for p in cfg.planners if p.enabled):
        raise ValueError("Common speed treatment has an unsupported planner")
    raw_noise = source.get("observation_noise")
    observation_noise_path = (
        _resolve_campaign_path(raw_noise, base_dir=config_path.parent)
        if isinstance(raw_noise, str)
        else None
    )
    derived = copy.deepcopy(source)
    for key, path in (
        ("scenario_horizons", cfg.scenario_horizons_path),
        ("route_clearance_certifications", cfg.route_clearance_certifications_path),
        ("comparability_mapping", cfg.comparability_mapping_path),
        ("retained_metric_contract", cfg.retained_metric_contract_path),
        ("snqi_weights", cfg.snqi_weights_path),
        ("snqi_baseline", cfg.snqi_baseline_path),
        ("observation_noise", observation_noise_path),
    ):
        if key in source and path is not None:
            derived[key] = str(path.resolve())
    if cfg.seed_policy.mode == "seed-set" and "seed_sets_path" in source.get("seed_policy", {}):
        derived["seed_policy"]["seed_sets_path"] = str(cfg.seed_policy.seed_sets_path.resolve())
    matrix = {
        "schema_version": "robot_sf.scenario_matrix.v1",
        "includes": [str(cfg.scenario_matrix_path.resolve())],
        "scenario_overrides": {"robot_config": {"max_linear_speed": cap}},
    }
    matrix_path = output_dir / "scenarios.yaml"
    derived["scenario_matrix"] = str(matrix_path)
    root = get_repository_root().resolve()
    source_head = subprocess.check_output(
        ["git", "-C", str(root), "rev-parse", "HEAD"], text=True
    ).strip()
    tracked_diff = subprocess.check_output(["git", "-C", str(root), "diff", "--binary", "HEAD"])
    planners = derived.get("planners")
    if not isinstance(planners, list) or len(planners) != len(cfg.planners):
        raise ValueError("Campaign planner inventory could not be resolved")
    planned: dict[Path, bytes] = {}
    for ordinal, (entry, planner) in enumerate(zip(planners, cfg.planners, strict=True)):
        if not planner.enabled:
            continue
        treated = _treated_planner_config(planner.algo, planner.algo_config_path, float(cap), root)
        # A generated filename is derived from the ordinal, never an untrusted key.
        path = output_dir / "planners" / f"{ordinal:03d}-{planner.algo}.yaml"
        planned[path] = _bytes(treated)
        cast("dict[str, Any]", entry)["algo_config"] = str(path)
    planned[matrix_path] = _bytes(matrix)
    source_files = _source_inventory(
        cfg, config_path, observation_noise_path=observation_noise_path
    )
    identity = {
        "schema_version": "common-speed-cap-inputs.v1",
        "speed_cap_m_s": cap,
        "source_files_sha256": source_files,
        "source_head": source_head,
        "tracked_diff_sha256": hashlib.sha256(tracked_diff).hexdigest(),
        "repository_root": str(root),
    }
    planned[output_dir / "input_identity.json"] = (
        json.dumps(identity, indent=2, sort_keys=True) + "\n"
    ).encode()
    derived_path = output_dir / "campaign.yaml"
    planned[derived_path] = _bytes(derived)
    # Check every existing file before writing any missing file.
    for path, data in planned.items():
        if path.exists() and path.read_bytes() != data:
            raise ValueError(f"Derived input changed; use a fresh directory: {path.name}")
    for path, data in planned.items():
        _write_once(path, data)
    return derived_path
