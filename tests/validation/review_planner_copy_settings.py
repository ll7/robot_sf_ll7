"""Report planner-local copies of run settings before publishing a benchmark."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml

from robot_sf.benchmark.algorithm_readiness import predictive_planner_key

if TYPE_CHECKING:
    from robot_sf.gym_env.unified_config import RobotSimulationConfig

_FIELD_GROUPS = {
    "max_linear_speed": ("max_linear_speed", "max_forward_speed_m_s", "v_max"),
    "min_linear_speed": ("min_linear_speed",),
    "max_angular_speed": ("max_angular_speed", "max_yaw_rate", "omega_max"),
    "max_linear_accel": ("max_linear_accel", "max_linear_acceleration", "max_forward_accel_m_s2"),
    "max_linear_decel": ("max_linear_decel", "max_braking_decel_m_s2"),
    "max_angular_accel": ("max_angular_accel", "max_angular_acceleration", "max_yaw_accel"),
    "ped_density": ("ped_density", "peds_per_area_m2"),
    "robot_radius": (
        "robot_radius",
        "robot_radius_m",
        "robot_radius_default",
        "predictive_robot_radius",
        "guard_robot_radius_m",
    ),
    "forecast_horizon_steps": (
        "forecast_horizon_steps",
        "predictive_horizon_steps",
        "predictive_foresight_horizon_steps",
    ),
    "forecast_horizon_s": ("forecast_horizon_s", "pedestrian_forecast_horizon_s"),
    "dt": (
        "dt",
        "sim_dt",
        "sim_timestep",
        "time_step",
        "rollout_dt",
        "prediction_dt",
        "control_dt",
        "predictive_rollout_dt",
        "predictive_foresight_rollout_dt",
        "dynamic_window_dt",
        "guard_rollout_dt",
    ),
}
_FIELDS = {alias: setting for setting, aliases in _FIELD_GROUPS.items() for alias in aliases}
_MAXIMUMS = {
    "max_linear_speed",
    "max_angular_speed",
    "max_linear_accel",
    "max_linear_decel",
    "max_angular_accel",
}


def _mapping(value: Any, label: str) -> dict[str, Any]:
    """Require a mapping with string keys."""
    if not isinstance(value, dict) or any(not isinstance(key, str) for key in value):
        raise ValueError(f"{label} must be a mapping with string keys")
    return value


def _number(value: Any, label: str) -> int | float:
    """Reject missing, boolean and nonfinite numeric settings."""
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"{label} must be a finite number")
    return value


def _planner_algorithms(campaign: dict[str, Any]) -> dict[str, str]:
    """Read enabled arm keys and algorithms from the campaign roster."""
    roster = campaign.get("planners")
    if not isinstance(roster, list) or not roster:
        raise ValueError("campaign.planners must be a nonempty list")
    seen = set()
    enabled = {}
    for value in roster:
        planner = _mapping(value, "campaign planner")
        key, algo = planner.get("key"), planner.get("algo")
        active = planner.get("enabled", True)
        if not isinstance(key, str) or not key or not isinstance(algo, str) or not algo:
            raise ValueError("each campaign planner needs a key and an algo")
        if key in seen or not isinstance(active, bool):
            raise ValueError(f"duplicate key or invalid enabled flag for planner: {key}")
        seen.add(key)
        if active:
            enabled[key] = algo
    if not enabled:
        raise ValueError("campaign has no enabled planners")
    return enabled


def _settings(value: Any, label: str) -> dict[str, int | float]:
    """Read canonical settings provided by the release operator."""
    result = {}
    for key, number in _mapping(value, label).items():
        if key not in _FIELD_GROUPS:
            raise ValueError(f"unknown run setting: {key}")
        result[key] = _number(number, f"{label}.{key}")
    return result


def _copies(node: Any, algo: str, prefix: str = ""):
    """Yield every named copy from the resolved configuration, including nested copies."""
    if isinstance(node, list):
        for index, item in enumerate(node):
            yield from _copies(item, algo, f"{prefix}[{index}]")
        return
    if not isinstance(node, dict):
        return
    for key, value in _mapping(node, "planner config").items():
        field = f"{prefix}.{key}" if prefix else key
        setting = _FIELDS.get(key)
        if (
            predictive_planner_key(algo) == "predictive_cem"
            and key == "horizon_steps"
            and not prefix
        ):
            setting = "forecast_horizon_steps"
        if setting:
            yield field, setting, _number(value, field)
        else:
            yield from _copies(value, algo, field)
    if node.get("predictive_adaptive_horizon_enabled") is True:
        horizon = _number(node.get("predictive_horizon_steps"), "predictive_horizon_steps")
        boost = _number(
            node.get("predictive_horizon_boost_steps"), "predictive_horizon_boost_steps"
        )
        name = "predictive_horizon_steps + predictive_horizon_boost_steps"
        yield f"{prefix}.({name})" if prefix else name, "forecast_horizon_steps", horizon + boost


def _disposition(
    field: str,
    setting: str,
    planner_value: int | float,
    run_value: int | float,
    algo: str,
    variant: dict[str, Any],
) -> str:
    """Explain a difference only where the input and planner semantics support it."""
    if setting in _MAXIMUMS and 0 <= planner_value < run_value:
        return "within_drive_limit"
    config = variant["config"]
    if (
        algo in {"ppo", "guarded_ppo"}
        and field in {"predictive_foresight_rollout_dt", "predictive_foresight_horizon_steps"}
        and config.get("predictive_foresight_enabled") is False
    ):
        return "inactive_foresight"
    if (
        algo == "hybrid_rule_local_planner"
        and config.get("planner_variant") == "hybrid_rule_v4_clearance_braking"
    ):
        if (
            field == "max_angular_speed"
            and planner_value > run_value
            and variant.get("drive_limits", {}).get(field) == run_value
        ):
            return "drive_clipped"
        if (
            field == "rollout_dt"
            and variant.get("state_sources", {}).get("dt") == "observation.sim_timestep"
        ):
            return "independent_rollout"
    return "review"


def _compare(
    planner: str,
    algo: str,
    name: str,
    variant: dict[str, Any],
    run_settings: dict[str, int | float],
) -> list[dict[str, Any]]:
    """Compare one resolved variant and keep raw differences visible."""
    config = _mapping(variant.get("config"), "config")
    for field in ("drive_limits", "state_sources"):
        if field in variant:
            _mapping(variant[field], field)
    drive_limits = variant.get("drive_limits", {})
    if "max_angular_speed" in drive_limits:
        _number(drive_limits["max_angular_speed"], "drive_limits.max_angular_speed")
    rows = []
    for field, setting, value in _copies(config, algo):
        reference = run_settings.get(setting)
        if reference is None:
            status, disposition = "NOT_DECLARED", "review"
        elif value == reference:
            status, disposition = "MATCH", None
        else:
            status = "MISMATCH"
            disposition = _disposition(field, setting, value, reference, algo, variant)
        rows.append(
            {
                "planner": planner,
                "variant": name,
                "field": field,
                "setting": setting,
                "planner_value": value,
                "run_value": reference,
                "status": status,
                "disposition": disposition,
            }
        )
    return rows


def review(campaign: dict[str, Any], resolved: dict[str, Any]) -> dict[str, Any]:
    """Audit the enabled campaign arms against the run settings for each supplied variant."""
    algorithms = _planner_algorithms(campaign)
    inputs = _mapping(resolved.get("planners"), "resolved.planners")
    for key in sorted(algorithms.keys() - inputs.keys()):
        raise ValueError(f"missing resolved planner: {key}")
    for key in sorted(inputs.keys() - algorithms.keys()):
        raise ValueError(f"unexpected resolved planner: {key}")

    common_settings = _settings(resolved.get("run_settings", {}), "run_settings")
    if "dt" in campaign:
        dt = _number(campaign["dt"], "campaign.dt")
        if common_settings.setdefault("dt", dt) != dt:
            raise ValueError("run_settings.dt conflicts with campaign.dt")

    rows = []
    counts = {}
    for planner, algo in sorted(algorithms.items()):
        variants = _mapping(inputs[planner], planner)
        if not variants:
            raise ValueError(f"missing resolved variants for planner: {planner}")
        counts[planner] = {}
        for name, value in sorted(variants.items()):
            variant = _mapping(value, f"{planner}.{name}")
            overrides = _settings(variant.get("run_settings", {}), f"{planner}.{name}.run_settings")
            comparisons = _compare(planner, algo, name, variant, common_settings | overrides)
            rows.extend(comparisons)
            counts[planner][name] = len(comparisons)

    return _report(rows, counts)


def _report(rows: list[dict[str, Any]], counts: dict[str, dict[str, int]]) -> dict[str, Any]:
    """Summarize comparisons, including arms with no declared copies."""
    return {
        "mode": "report-only",
        "summary": {
            "planners": len(counts),
            "copies": len(rows),
            "mismatches": sum(row["status"] == "MISMATCH" for row in rows),
            "needs_review": sum(row["disposition"] == "review" for row in rows),
        },
        "coverage": counts,
        "copies": sorted(rows, key=lambda row: (row["planner"], row["variant"], row["field"])),
    }


def _scenario_references(config: RobotSimulationConfig) -> dict[str, int | float]:
    """Project comparable settings from the runner's resolved environment config."""
    from robot_sf.robot.actuation_envelope import actuation_envelope_for_run_config
    from robot_sf.robot.holonomic_drive import HolonomicDriveSettings

    robot = config.robot_config
    settings: dict[str, int | float] = {
        "robot_radius": robot.radius,
        "ped_density": config.sim_config.peds_per_area_m2,
        "dt": config.sim_config.time_per_step_in_secs,
    }
    envelope = actuation_envelope_for_run_config(config) or {}
    for setting, field in (
        ("max_linear_speed", "peak_forward_speed_m_s"),
        ("max_linear_accel", "max_forward_accel_m_s2"),
        ("max_linear_decel", "max_braking_decel_m_s2"),
    ):
        if field in envelope:
            settings[setting] = envelope[field]
    for setting, attr in (
        ("min_linear_speed", "min_linear_speed"),
        ("min_linear_speed", "min_velocity"),
        ("max_angular_speed", "max_angular_speed"),
        ("max_angular_accel", "max_angular_accel"),
    ):
        value = getattr(robot, attr, None)
        if value is not None:
            settings[setting] = value
    if isinstance(robot, HolonomicDriveSettings):
        settings["max_linear_speed"] = robot.max_speed
        if robot.command_mode == "vx_vy":
            settings.pop("max_angular_speed", None)
    return settings


def review_scenarios(campaign_path: Path) -> dict[str, Any]:
    """Compare declared policy copies against the release runner's scenario settings."""
    from robot_sf.benchmark.camera_ready._config import (
        _campaign_scenario_id,
        _load_campaign_scenarios,
        _scenario_with_kinematics,
        load_campaign_config,
    )
    from robot_sf.benchmark.camera_ready._util import _kinematics_matrix_or_default
    from robot_sf.benchmark.map_runner.map_runner import _validate_behavior_sanity
    from robot_sf.benchmark.map_runner.map_runner_env import build_env_config
    from robot_sf.benchmark.map_runner_policies.map_runner_policy_resolution import (
        resolve_episode_policy_runtime,
    )
    from robot_sf.common.artifact_paths import get_repository_root

    cfg = load_campaign_config(campaign_path)
    planners = [planner for planner in cfg.planners if planner.enabled]
    counts: dict[str, dict[str, int]] = {planner.key: {} for planner in planners}
    settings = {planner.key: {} for planner in planners}
    skipped = {}
    rows = []
    root = get_repository_root()
    kinematics_matrix = _kinematics_matrix_or_default(cfg.kinematics_matrix)
    for scenario in _load_campaign_scenarios(cfg):
        name = _campaign_scenario_id(scenario)
        if (
            scenario.get("supported") is False
            or scenario.get("metadata", {}).get("supported") is False
        ):
            skipped[name] = ["scenario marked unsupported"]
            continue
        if reasons := _validate_behavior_sanity(scenario):
            skipped[name] = reasons
            continue
        for kinematics in kinematics_matrix:
            variant = f"{name}__{kinematics}"
            scoped = _scenario_with_kinematics(
                scenario, kinematics=kinematics, holonomic_command_mode=cfg.holonomic_command_mode
            )
            config = build_env_config(scoped, scenario_path=root / "scoped_scenarios.json")
            run_settings = _scenario_references(config)
            for planner in planners:
                dt = planner.dt_override if planner.dt_override is not None else cfg.dt
                reference = run_settings | ({"dt": dt} if dt is not None and dt > 0 else {})
                algo, policy_config = resolve_episode_policy_runtime(
                    default_algo=planner.algo,
                    algo_config_path=str(planner.algo_config_path)
                    if planner.algo_config_path
                    else None,
                    scenario=scoped,
                    # The policy resolver needs a selector context. No policy is run.
                    seed=1001,
                    config_root=root,
                )
                comparisons = _compare(
                    planner.key, algo, variant, {"config": policy_config}, reference
                )
                rows.extend(comparisons)
                counts[planner.key][variant] = len(comparisons)
                settings[planner.key][variant] = {"effective_algo": algo, "run_settings": reference}
    return {
        **_report(rows, counts),
        "scenario_settings": settings,
        "skipped_scenarios": skipped,
    }


def main() -> int:
    """Read campaign inputs and print the advisory JSON report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", required=True, type=Path)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--resolved", type=Path, help="compare supplied resolved planner records")
    source.add_argument("--scenarios", action="store_true", help="resolve the campaign's scenarios")
    args = parser.parse_args()
    try:
        if args.scenarios:
            report = review_scenarios(args.campaign)
        else:
            campaign = _mapping(
                yaml.safe_load(args.campaign.read_text(encoding="utf-8")), "campaign"
            )
            resolved = _mapping(json.loads(args.resolved.read_text(encoding="utf-8")), "resolved")
            report = review(campaign, resolved)
    except (OSError, TypeError, ValueError, yaml.YAMLError) as exc:
        parser.exit(2, f"invalid review input: {exc}\n")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
