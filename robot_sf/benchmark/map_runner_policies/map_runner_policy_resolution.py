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

from robot_sf.benchmark.algorithm_readiness import predictive_planner_key
from robot_sf.benchmark.backward_driving import require_agreement
from robot_sf.benchmark.local_model_artifacts import validate_no_local_model_artifacts
from robot_sf.benchmark.map_runner.map_runner_trace import _scenario_id
from robot_sf.benchmark.map_runner_policies.planner_speed_profile import LEGACY_PLANNER_CAPS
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
from robot_sf.common.artifact_paths import get_repository_root
from robot_sf.planner.clearance_geometry import SURFACE_CLEARANCE_V2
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
from robot_sf.sim.sim_config import SimulationSettings
from robot_sf.training.scenario_loader import has_verified_frozen_robot_plant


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

_FOUNDATION_ORCA_CONFIG = Path("configs/algos/orca_release_v0_2_0.yaml")
_RADIUS_OVERRIDE = "planner_pedestrian_radius_override_m"
_RISK_DWA_FALLBACK = "fallback_risk_dwa"

_PLANNER_PEDESTRIAN_RADIUS_FIELDS = {
    "prediction_planner": "predictive_pedestrian_radius",
    "predictive_cem": "predictive_pedestrian_radius",
    "risk_dwa": "pedestrian_radius_m",
    "guarded_ppo": "guard_pedestrian_radius_m",
    "orca": "orca_pedestrian_radius_m",
    "social_force": "social_force_ped_v3_default_ped_radius",
    "sf": "social_force_ped_v3_default_ped_radius",
}
# Config keys that select surface clearance, which needs the pedestrian radius above.
_SURFACE_CLEARANCE_SELECTORS = {
    "guarded_ppo": ("guard_clearance_model",),
    "risk_dwa": ("clearance_model",),
    "prediction_planner": ("predictive_clearance_model",),
    "predictive_cem": ("clearance_model", "predictive_clearance_model"),
}


def _uses_foundation_plant(scenario: dict[str, Any]) -> bool:
    """Identify the explicit current-plant selector used by the 0.2.0 world.

    Returns:
        Whether the scenario explicitly selects the foundation robot plant.
    """
    robot = scenario.get("robot_config")
    return isinstance(robot, dict) and robot.get("legacy_release_0_0_8") is False


def _uses_guarded_risk_dwa_fallback(algo: str, config: dict[str, Any]) -> bool:
    """Identify Guarded PPO runs that actually construct the Risk DWA fallback.

    Returns:
        Whether Guarded PPO will construct a Risk DWA fallback.
    """
    return algo == "guarded_ppo" and str(
        config.get("fallback_policy", "risk_dwa")
    ).strip().lower() in {"", "risk_dwa", "dwa"}


def _radius_override_fields(
    algo: str, config: dict[str, Any]
) -> list[tuple[str, str, dict[str, Any]]]:
    """Return each supplied radius override's target field, source and mapping.

    Returns:
        Target field, source and containing mapping for each supplied override.
    """
    algo = predictive_planner_key(algo.strip().lower())
    entries = []
    if _RADIUS_OVERRIDE in config:
        field = _PLANNER_PEDESTRIAN_RADIUS_FIELDS.get(algo)
        if field is None:
            raise ValueError(f"{_RADIUS_OVERRIDE} is unsupported for planner {algo!r}")
        entries.append((field, _RADIUS_OVERRIDE, config))
    fallback = config.get(_RISK_DWA_FALLBACK)
    if isinstance(fallback, dict) and _RADIUS_OVERRIDE in fallback:
        if not _uses_guarded_risk_dwa_fallback(algo, config):
            raise ValueError(f"{_RISK_DWA_FALLBACK}.{_RADIUS_OVERRIDE} requires active Risk DWA")
        entries.append(
            ("pedestrian_radius_m", f"{_RISK_DWA_FALLBACK}.{_RADIUS_OVERRIDE}", fallback)
        )
    return entries


def _apply_explicit_pedestrian_radius(
    algo: str, config: dict[str, Any], scenario: dict[str, Any]
) -> dict[str, Any]:
    """Apply a named diagnostic input before the planner is built.

    Returns:
        Planner settings with any allowed diagnostic radius override applied.
    """
    if not _radius_override_fields(algo, config):
        return config
    if _uses_foundation_plant(scenario) or has_verified_frozen_robot_plant(scenario):
        raise ValueError(
            "An explicit planner pedestrian radius override is forbidden on the release path"
        )
    resolved = deepcopy(config)
    for field, source, target in _radius_override_fields(algo, resolved):
        radius = target[_RADIUS_OVERRIDE]
        if (
            isinstance(radius, bool)
            or not isinstance(radius, int | float)
            or not isfinite(radius)
            or radius <= 0.0
        ):
            raise ValueError(f"{source} must be a positive, finite radius in metres")
        target[field] = float(radius)
    return resolved


def planner_pedestrian_radius_override_metadata(
    algo: str, config: dict[str, Any]
) -> dict[str, dict[str, float | str]]:
    """Report the explicit inputs and effective geometry from the resolved configuration.

    Returns:
        Audit records keyed by the planner setting that each override sets.
    """
    return {
        f"{_RISK_DWA_FALLBACK}.{field}" if target is not config else field: {
            "supplied_m": target[_RADIUS_OVERRIDE],
            "effective_m": target[field],
            "source": source,
        }
        for field, source, target in _radius_override_fields(algo, config)
    }


def _apply_foundation_orca_preset(
    algo: str, config: dict[str, Any], scenario: dict[str, Any]
) -> dict[str, Any]:
    """Apply the release ORCA preset after the scenario selects its planner.

    Returns:
        Planner settings with the release preset applied where applicable.
    """
    if algo.strip().lower() != "orca" or not _uses_foundation_plant(scenario):
        return config

    preset = _parse_algo_config(str(get_repository_root() / _FOUNDATION_ORCA_CONFIG))
    if scenario.get("planner_speed_profile") == LEGACY_PLANNER_CAPS:
        # Keep the cap comparison independent of the ORCA geometry and solver settings.
        preset.pop("max_linear_speed", None)
        preset.pop("max_angular_speed", None)
    # The release file supplies defaults. Explicit planner settings, including
    # zero margins, take precedence. The plant still binds its speed at reset.
    return {**preset, **config}


def _apply_world_pedestrian_radius(
    algo: str, algo_config: dict[str, Any], scenario: dict[str, Any]
) -> dict[str, Any]:
    """Use the authored world radius for a planner's config-based body geometry.

    Returns:
        Effective planner settings for this episode, preserving the input mapping.
    """
    if not _uses_foundation_plant(scenario):
        return algo_config

    simulation = scenario.get("simulation_config") or {}
    radius = simulation.get("ped_radius", SimulationSettings.ped_radius)
    if (
        isinstance(radius, bool)
        or not isinstance(radius, int | float)
        or not isfinite(radius)
        or radius <= 0.0
    ):
        raise ValueError(
            "World radius binding requires a positive, finite simulation_config.ped_radius"
        )

    algo = predictive_planner_key(algo.strip().lower())
    field = _PLANNER_PEDESTRIAN_RADIUS_FIELDS.get(algo)
    if field is None:
        return algo_config

    resolved = {**algo_config, field: float(radius)}
    if _uses_guarded_risk_dwa_fallback(algo, algo_config):
        nested = algo_config.get("fallback_risk_dwa")
        fallback_config = dict(nested) if isinstance(nested, dict) else {}
        fallback_config["pedestrian_radius_m"] = float(radius)
        resolved["fallback_risk_dwa"] = fallback_config
    return resolved


def require_bound_pedestrian_radius(algo: str, config: dict[str, Any]) -> None:
    """Refuse surface clearance when no pedestrian radius reached the planner config.

    The 0.2.0 release presets carry no pedestrian radius; the benchmark binds the world's
    ``simulation_config.ped_radius`` per scenario. Without that binding the builders fall
    back to a default radius (or 0.0 for the Guarded PPO guard).

    Raises:
        ValueError: When a surface-clearance slot of the planner lacks its radius field.
    """
    algo = predictive_planner_key(algo.strip().lower())
    field = _PLANNER_PEDESTRIAN_RADIUS_FIELDS.get(algo)
    slots: list[tuple[str, str, dict[str, Any]]] = []
    if field is not None and any(
        config.get(selector) == SURFACE_CLEARANCE_V2
        for selector in _SURFACE_CLEARANCE_SELECTORS.get(algo, ())
    ):
        slots.append((field, field, config))
    fallback = config.get(_RISK_DWA_FALLBACK)
    if (
        _uses_guarded_risk_dwa_fallback(algo, config)
        and isinstance(fallback, dict)
        and fallback.get("clearance_model") == SURFACE_CLEARANCE_V2
    ):
        slots.append((f"{_RISK_DWA_FALLBACK}.pedestrian_radius_m", "pedestrian_radius_m", fallback))
    missing = [label for label, key, section in slots if section.get(key) is None]
    if missing:
        raise ValueError(
            f"Planner {algo!r} selects surface_v2 clearance but has no pedestrian radius for "
            f"{', '.join(missing)}. The benchmark binds it from a 0.2.0 scenario's "
            "simulation_config.ped_radius; none was bound."
        )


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
    config = _apply_explicit_pedestrian_radius(algo, config, scenario)
    config = _apply_foundation_orca_preset(algo, config, scenario)
    if "backward_driving" in scenario:
        # The table speaks about the planner of the campaign's slot, not about a replacement.
        slot = predictive_planner_key(default_algo.strip().lower())
        if predictive_planner_key(algo.strip().lower()) != slot:
            raise ValueError(
                f"backward driving: the scene puts another planner, {algo}, into {slot}"
            )
        require_agreement(algo, config, scenario["backward_driving"])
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
