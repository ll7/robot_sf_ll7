"""Policy runtime resolution helpers extracted from :mod:`map_runner`.

These helpers are used by the map benchmark runner when resolving policy-search
candidate manifests, selector-v2 runtime wiring, and prediction metadata overrides.
"""

from __future__ import annotations

import os
from copy import deepcopy
from dataclasses import fields
from math import isfinite
from pathlib import Path
from typing import Any

import yaml

from robot_sf.benchmark.local_model_artifacts import validate_no_local_model_artifacts
from robot_sf.benchmark.map_runner.map_runner_trace import _scenario_id
from robot_sf.benchmark.policy_search_manifest import (
    deep_merge_config as _deep_merge_config,
)
from robot_sf.benchmark.policy_search_manifest import (
    is_candidate_manifest,
    resolve_candidate_manifest_runtime,
)
from robot_sf.benchmark.policy_search_manifest import (
    scenario_family as _scenario_family,
)
from robot_sf.benchmark.release_parameter_freeze import assert_release_parameters_frozen
from robot_sf.planner.hybrid_rule_local_planner import (
    HybridRuleLocalPlannerAdapter,
    build_hybrid_rule_local_planner_config,
)
from robot_sf.planner.planner_selector_v2_diagnostic import (
    PlannerSelectorV2DiagnosticAdapter,
    build_planner_selector_v2_diagnostic_config,
)
from robot_sf.planner.socnav import ORCAPlannerAdapter, SocNavPlannerConfig
from robot_sf.planner.socnav_base import _SOCNAV_CONFIG_INIT_KEYS


def _parse_algo_config(algo_config_path: str | None) -> dict[str, Any]:
    """Load an optional planner YAML config.

    Returns:
        dict[str, Any]: Parsed config mapping, or an empty mapping when omitted.
    """
    if not algo_config_path:
        return {}
    path = Path(algo_config_path)
    if not path.exists():
        raise FileNotFoundError(f"Algorithm config file not found: {algo_config_path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise TypeError("Algorithm config must be a mapping (YAML dict).")
    validate_no_local_model_artifacts(data, config_path=path)
    assert_release_parameters_frozen(data, label=f"algorithm config {algo_config_path}")
    return data


_UNCERTAINTY_ENVELOPE_ALGOS = {
    "cv_prediction_mpc",
    "learned_prediction_mpc",
    "nmpc",
    "nmpc_social",
    "prediction_aware_mpc",
    "prediction_mpc",
}
_UNCERTAINTY_ENVELOPE_FIELDS = (
    "pedestrian_uncertainty_envelope_enabled",
    "pedestrian_uncertainty_alpha_mps",
)

_PLANNER_PEDESTRIAN_RADIUS_FIELDS = {
    "prediction_planner": "predictive_pedestrian_radius",
    "predictive_mppi": "predictive_pedestrian_radius",
    "risk_dwa": "pedestrian_radius_m",
    "guarded_ppo": "guard_pedestrian_radius_m",
    "social_force": "social_force_ped_v3_default_ped_radius",
    "sf": "social_force_ped_v3_default_ped_radius",
}


def _apply_world_pedestrian_radius(
    algo: str, algo_config: dict[str, Any], scenario: dict[str, Any]
) -> dict[str, Any]:
    """Use the authored world radius for a planner's config-based body geometry.

    Returns:
        Effective planner settings for this episode, preserving the input mapping.
    """
    simulation = scenario.get("simulation_config")
    if not isinstance(simulation, dict):
        return algo_config
    enabled = simulation.get("planner_pedestrian_radius_from_world", False)
    if not isinstance(enabled, bool):
        raise ValueError("simulation_config.planner_pedestrian_radius_from_world must be a boolean")
    if not enabled:
        return algo_config

    radius = simulation.get("ped_radius")
    if (
        isinstance(radius, bool)
        or not isinstance(radius, int | float)
        or not isfinite(radius)
        or radius <= 0.0
    ):
        raise ValueError(
            "World radius binding requires a positive, finite simulation_config.ped_radius"
        )

    algo = algo.strip().lower()
    field = _PLANNER_PEDESTRIAN_RADIUS_FIELDS.get(algo)
    # ORCA normally reads the observation. The 0.2.0 ORCA config can supply an
    # explicit override, which must also track the authored radius in a matched run.
    if algo == "orca" and "orca_pedestrian_radius_m" in algo_config:
        field = "orca_pedestrian_radius_m"
    if field is None:
        return algo_config

    resolved = {**algo_config, field: float(radius)}
    if algo == "guarded_ppo" and str(
        algo_config.get("fallback_policy", "risk_dwa")
    ).strip().lower() in {"", "risk_dwa", "dwa"}:
        nested = algo_config.get("fallback_risk_dwa")
        fallback_config = dict(nested) if isinstance(nested, dict) else {}
        fallback_config["pedestrian_radius_m"] = float(radius)
        resolved["fallback_risk_dwa"] = fallback_config
    return resolved


def _apply_scenario_uncertainty_envelope_config(
    algo: str,
    algo_config: dict[str, Any],
    scenario: dict[str, Any],
) -> dict[str, Any]:
    """Thread scenario-level pedestrian uncertainty-envelope fields into planner config.

    Returns:
        Planner config with scenario envelope fields merged for supported planners.
    """
    algo_key = str(algo).strip().lower()
    if algo_key not in _UNCERTAINTY_ENVELOPE_ALGOS:
        return algo_config
    sim_config = scenario.get("simulation_config")
    if not isinstance(sim_config, dict):
        return algo_config
    overrides = {
        field: sim_config[field] for field in _UNCERTAINTY_ENVELOPE_FIELDS if field in sim_config
    }
    if not overrides:
        return algo_config
    merged = deepcopy(algo_config)
    merged.update(overrides)
    return merged


def _resolve_config_path(
    anchor: Path | None, raw_path: Any, *, config_root: Path | None = None
) -> Path | None:
    """Resolve candidate-manifest config paths from manifest-local or repo-root form.

    Returns:
        Resolved path, or ``None`` when the raw path is empty or not a string.
    """
    if not isinstance(raw_path, str) or not raw_path.strip():
        return None
    path = Path(raw_path)
    if path.is_absolute():
        return path.resolve()
    if anchor is not None:
        anchored = (anchor / path).resolve()
        if anchored.exists():
            return anchored
    return ((config_root / path) if config_root is not None else path).resolve()


def _is_policy_search_candidate_manifest(config: dict[str, Any]) -> bool:
    """Return whether a config is a candidate manifest."""
    return is_candidate_manifest(config)


def _load_base_candidate_config(
    manifest: dict[str, Any],
    *,
    config_anchor: Path | None,
) -> dict[str, Any]:
    """Resolve only the candidate base and params.

    Returns:
        Effective candidate planner config.
    """

    def load_config(raw_path: object) -> dict[str, Any]:
        path = _resolve_config_path(config_anchor, raw_path)
        return _parse_algo_config(str(path)) if path is not None else {}

    _, effective = resolve_candidate_manifest_runtime(
        default_algo="",
        manifest={
            "base_config_path": manifest.get("base_config_path"),
            "params": manifest.get("params"),
        },
        scenario={},
        load_config=load_config,
    )
    return effective


def _scenario_algo_override_runtime(
    override: dict[str, Any],
    *,
    default_algo: str,
    scenario_key: str,
    config_anchor: Path | None,
) -> tuple[str, dict[str, Any]]:
    """Resolve one scenario-specific algorithm override.

    Returns:
        Effective algorithm key and flattened runtime config.
    """

    def load_config(raw_path: object) -> dict[str, Any]:
        path = _resolve_config_path(config_anchor, raw_path)
        return _parse_algo_config(str(path)) if path is not None else {}

    return resolve_candidate_manifest_runtime(
        default_algo=default_algo,
        manifest={"scenario_algo_overrides": {scenario_key: override}},
        scenario={"name": scenario_key},
        load_config=load_config,
    )


def _resolve_policy_search_candidate_runtime(
    *,
    default_algo: str,
    algo_config_path: str | None,
    scenario: dict[str, Any],
    algo_config: dict[str, Any] | None = None,
    config_root: Path | None = None,
) -> tuple[str, dict[str, Any]]:
    """Resolve a policy-search candidate manifest to the runtime algo/config for a scenario.

    Returns:
        Effective algorithm key and flattened runtime config for the scenario.
    """
    manifest = (
        dict(algo_config) if algo_config is not None else _parse_algo_config(algo_config_path)
    )
    config_anchor = Path(algo_config_path).resolve().parent if algo_config_path else None

    def load_config(config_path: object) -> dict[str, Any]:
        resolved_path = _resolve_config_path(config_anchor, config_path, config_root=config_root)
        if resolved_path is None:
            return {}
        return _parse_algo_config(str(resolved_path))

    return resolve_candidate_manifest_runtime(
        default_algo=default_algo,
        manifest=manifest,
        scenario=scenario,
        load_config=load_config,
    )


def _apply_planner_selector_v2_context(
    algo: str,
    policy_cfg: dict[str, Any],
    *,
    scenario: dict[str, Any],
    seed: int,
) -> dict[str, Any]:
    """Attach selector-v2 scenario context wherever effective runtime config is materialized.

    Returns:
        Runtime config with selector context for planner-selector v2, otherwise the original config.
    """
    if str(algo).strip().lower() != "planner_selector_v2_diagnostic":
        return policy_cfg
    return _deep_merge_config(
        policy_cfg,
        {
            "selector_context": {
                "scenario_id": _scenario_id(scenario),
                "scenario_family": _scenario_family(scenario),
                "seed": int(seed),
            }
        },
    )


def resolve_episode_policy_runtime(
    *,
    default_algo: str,
    algo_config_path: str | None,
    scenario: dict[str, Any],
    seed: int,
    algo_config: dict[str, Any] | None = None,
    config_root: Path | None = None,
) -> tuple[str, dict[str, Any]]:
    """Resolve the complete episode planner contract for execution and validation.

    Returns:
        Effective algorithm and config, including selector, geometry and uncertainty context.
    """
    root_kwargs = {"config_root": config_root} if config_root is not None else {}
    algo, config = _resolve_policy_search_candidate_runtime(
        default_algo=default_algo,
        algo_config_path=algo_config_path,
        scenario=scenario,
        algo_config=algo_config,
        **root_kwargs,
    )
    from robot_sf.benchmark.snqi.execution_context import (  # noqa: PLC0415
        CONTEXT_ENV,
        require_calibrated_algorithm,
    )

    if os.environ.get(CONTEXT_ENV) is not None:
        require_calibrated_algorithm(algo)
    config = _apply_planner_selector_v2_context(algo, config, scenario=scenario, seed=seed)
    config = _apply_world_pedestrian_radius(algo, config, scenario)
    return algo, _apply_scenario_uncertainty_envelope_config(algo, config, scenario)


def _build_socnav_config(cfg: dict[str, Any]) -> SocNavPlannerConfig:
    """Build a SocNav planner config from a loose mapping.

    Returns:
        SocNavPlannerConfig: Filtered planner configuration.
    """
    if not isinstance(cfg, dict):
        return SocNavPlannerConfig()
    allowed = {f.name for f in fields(SocNavPlannerConfig)} | _SOCNAV_CONFIG_INIT_KEYS
    filtered = {key: value for key, value in cfg.items() if key in allowed}
    return SocNavPlannerConfig(**filtered)


def _build_planner_selector_v2_child_adapter(
    *,
    candidate_name: str,
    candidate_config_path: str,
    scenario: dict[str, Any],
) -> Any:
    """Build one existing local candidate adapter for planner-selector v2.

    Returns:
        Adapter instance for a supported local child candidate.
    """
    path = Path(candidate_config_path)
    if not path.is_absolute():
        path = (Path.cwd() / path).resolve()
    manifest = _parse_algo_config(str(path))
    child_default_algo = str(manifest.get("algo", "")).strip().lower()
    if not child_default_algo:
        raise ValueError(f"Selector child candidate is missing algo: {candidate_name}")
    child_algo, child_config = _resolve_policy_search_candidate_runtime(
        default_algo=child_default_algo,
        algo_config_path=str(path),
        algo_config=manifest,
        scenario=scenario,
    )
    if child_algo == "hybrid_rule_local_planner":
        return HybridRuleLocalPlannerAdapter(
            config=build_hybrid_rule_local_planner_config(child_config)
        )
    if child_algo == "orca":
        return ORCAPlannerAdapter(
            config=_build_socnav_config(child_config),
            allow_fallback=bool(child_config.get("allow_fallback", False)),
        )
    raise ValueError(
        "planner_selector_v2_diagnostic only supports existing local hybrid-rule/ORCA "
        f"child candidates; {candidate_name!r} resolved to {child_algo!r}"
    )


def _build_planner_selector_v2_adapter(
    algo_config: dict[str, Any],
) -> PlannerSelectorV2DiagnosticAdapter:
    """Build the diagnostic selector and all configured local child candidates.

    Returns:
        Configured planner-selector v2 adapter.
    """
    build = build_planner_selector_v2_diagnostic_config(algo_config)
    scenario_stub = {
        "name": build.selector.scenario_id,
        "family": build.selector.scenario_family,
    }
    adapters = {
        name: _build_planner_selector_v2_child_adapter(
            candidate_name=name,
            candidate_config_path=path,
            scenario=scenario_stub,
        )
        for name, path in sorted(build.candidate_config_paths.items())
    }
    return PlannerSelectorV2DiagnosticAdapter(
        config=build.selector,
        candidate_adapters=adapters,
    )


def _prediction_planner_metadata_overrides(
    algo_config: dict[str, Any],
) -> dict[str, Any]:
    """Expose predictive-planner search and uncertainty modes as first-class metadata.

    Returns:
        dict[str, Any]: Explicit mode labels for audit-friendly benchmark metadata.
    """
    uncertainty_mode = str(algo_config.get("predictive_uncertainty_mode", "deterministic")).strip()
    search_mode = "mcts_lite"
    if not bool(algo_config.get("predictive_mcts_enabled", False)):
        search_mode = (
            "sequence_beam"
            if bool(algo_config.get("predictive_sequence_search_enabled", False))
            else "lattice"
        )
    sample_count = int(algo_config.get("predictive_risk_sample_count", 1))
    return {
        "prediction_mode": "probabilistic"
        if uncertainty_mode.lower() != "deterministic" or sample_count > 1
        else "deterministic",
        "predictive_uncertainty_mode": uncertainty_mode,
        "predictive_risk_objective": str(
            algo_config.get("predictive_risk_objective", "mean")
        ).strip(),
        "predictive_risk_sample_count": sample_count,
        "predictive_search_mode": search_mode,
    }
