"""Prepare, check and acquire the matched development campaign for issue 10540."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import shutil
import subprocess
import sys
import time
from copy import deepcopy
from functools import partial
from importlib.metadata import version
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml
from loguru import logger

from robot_sf.benchmark import runner
from robot_sf.benchmark.camera_ready._config import _load_campaign_scenarios, load_campaign_config
from robot_sf.benchmark.camera_ready._runtime_identity import (
    expected_runtime_identity,
    row_runtime_identity_errors,
)
from robot_sf.benchmark.camera_ready.campaign import run_campaign
from robot_sf.benchmark.checkpoint_staging_receipt import validate_checkpoint_staging_receipt
from robot_sf.benchmark.common_speed_cap import materialize_common_speed_cap
from robot_sf.benchmark.fallback_policy import (
    algorithm_metadata_runtime_marker,
    is_verified_guarded_ppo,
)
from robot_sf.benchmark.map_runner.map_runner import _run_map_episode
from robot_sf.benchmark.map_runner_policies.map_runner_policy_resolution import (
    resolve_episode_policy_runtime,
)
from robot_sf.models.registry import get_registry_entry, resolve_model_path
from robot_sf.planner.guarded_ppo import build_guarded_ppo_fallback
from robot_sf.planner.socnav_base import SocNavPlannerConfig
from robot_sf.robot.differential_drive import DifferentialDriveMotion, DifferentialDriveState
from robot_sf.training.scenario_loader import build_robot_config_from_scenario

if TYPE_CHECKING:
    from collections.abc import Mapping

ROOT = Path(__file__).resolve().parents[2]
SEEDS = list(range(1001, 1031))
ARMS = ("original", "common")
KINEMATICS = "differential_drive"
WITNESS_STEPS = 16
TOLERANCE = 1e-6


def sha256(path: Path) -> str:
    """Return the digest of a file without reading it all into memory."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _write_yaml(path: Path, payload: dict) -> Path:
    data = yaml.safe_dump(payload, sort_keys=False).encode()
    if path.exists() and path.read_bytes() != data:
        raise ValueError(f"generated inputs changed at {path.name}")
    path.write_bytes(data)
    return path


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n")


def _spec(config: Path) -> dict:
    spec = yaml.safe_load(config.read_bytes())
    seeds = spec["seeds"]
    if seeds != SEEDS or any(type(seed) is not int for seed in seeds):
        raise ValueError("expected the frozen development identities")
    if len(spec["cells"]) != 10 or len(set(spec["cells"])) != 10:
        raise ValueError("expected ten distinct cells")
    if spec["schema_version"] != "robot_sf.matched_effective_speed_caps.v1":
        raise ValueError("unsupported campaign schema")
    if spec["common_cap_m_s"] != 1.0:
        raise ValueError("expected the frozen 1.0 m/s ceiling")
    resources = spec["resources"]
    if resources != {
        "workers": 10,
        "cpus": 10,
        "memory_gib": 48,
        "wall_hours": 24,
        "reference_wall_seconds_per_episode": 5.6,
    }:
        raise ValueError("resources differ from the frozen duration model")
    release = ROOT / spec["release_config"]
    if sha256(release) != spec["release_config_sha256"]:
        raise ValueError("release binding template digest differs")
    return spec


def prepare(config: Path, scratch: Path, *, selector: str | None = None) -> Path:
    """Materialize the original arm or opt in to a drive-only common ceiling.

    Returns:
        The camera-ready config for the selected arm.
    """
    if selector not in {None, "original", "common"}:
        raise ValueError("unknown speed-cap arm")
    spec = _spec(config)
    release = yaml.safe_load((ROOT / spec["release_config"]).read_bytes())
    campaign = {
        key: release[key]
        for key in (
            "dt",
            "kinematics_matrix",
            "scenario_matrix",
            "scenario_horizons",
            "scenario_horizons_sha256",
            "protocol_version",
            "route_clearance_certifications",
            "comparability_mapping",
            "record_forces",
            "checkpoint_provenance_enforcement",
            "stop_on_failure",
            "planners",
        )
    }
    campaign.update(
        name="issue_10540_original",
        paper_facing=False,
        export_publication_bundle=False,
        seed_policy={"mode": "fixed-list", "seeds": spec["seeds"]},
        scenario_candidates=spec["cells"],
        workers=spec["resources"]["workers"],
        resume=False,
    )
    scratch.mkdir(parents=True, exist_ok=True)
    original = _write_yaml(scratch / "original.yaml", campaign)
    if selector != "common":
        return original
    derived = materialize_common_speed_cap(original, scratch / "helper", spec["common_cap_m_s"])
    # The reviewed helper also changes controller limits, action grids and some
    # learned-policy inputs. This estimand uses only its scenario treatment.
    campaign["scenario_matrix"] = yaml.safe_load(derived.read_bytes())["scenario_matrix"]
    campaign["name"] = "issue_10540_common"
    return _write_yaml(scratch / "common.yaml", campaign)


def _inner_caps(algo: str, config: dict) -> dict[str, float]:
    """Resolve the configured forward ceiling before conditional maneuver rules."""
    if algo == "goal":
        return {"primary": float(config.get("max_speed", 1.0))}
    if algo in {"ppo", "guarded_ppo"}:
        caps = {"primary": float(config["v_max"])}
        if algo == "guarded_ppo":
            caps["risk_dwa"] = float(config["fallback_risk_dwa"]["max_linear_speed"])
        return caps
    primary = float(config["max_linear_speed"])
    defaults = SocNavPlannerConfig()
    if algo == "social_force":
        primary = min(
            primary, config.get("social_force_desired_speed", defaults.social_force_desired_speed)
        )
    if algo == "sacadrl":
        primary = min(primary, config.get("sacadrl_pref_speed", defaults.sacadrl_pref_speed))
    if algo == "risk_dwa":
        primary = min(primary, max(config["linear_candidates"]))
    return {"primary": primary}


def _settings(scenario: dict):
    return build_robot_config_from_scenario(
        scenario, scenario_path=ROOT / "scoped_scenarios.json"
    ).robot_config


def _without_drive_cap(scenario: dict) -> dict:
    result = deepcopy(scenario)
    settings = result.get("robot_config", {})
    settings.pop("max_linear_speed", None)
    if not settings:
        result.pop("robot_config", None)
    return result


def _audit_cell(planner, control: dict, treatment: dict, target: float) -> dict:
    original = _settings(control)
    common = _settings(treatment)
    if _without_drive_cap(control) != _without_drive_cap(treatment):
        raise ValueError("paired scenario inputs differ beyond the drive ceiling")
    if original.max_linear_speed < target or common.max_linear_speed != target:
        raise ValueError("scenario drive ceiling would defeat or reverse the treatment")
    config_path = str(planner.algo_config_path) if planner.algo_config_path else None
    resolved, treated = (
        resolve_episode_policy_runtime(
            default_algo=planner.algo,
            algo_config_path=config_path,
            scenario=scenario,
            seed=SEEDS[0],
        )
        for scenario in (control, treatment)
    )
    if resolved != treated:
        raise ValueError("paired effective controller configs differ")
    algo, effective = resolved
    caps = _inner_caps(algo, effective)
    if any(not math.isfinite(cap) or cap <= 0 for cap in caps.values()):
        raise ValueError("invalid inner ceiling")
    original_limits = {branch: min(cap, original.max_linear_speed) for branch, cap in caps.items()}
    common_limits = {branch: min(cap, target) for branch, cap in caps.items()}
    return {
        "cell": control["name"],
        "binding": planner.key,
        "algorithm": algo,
        "seed_count": len(SEEDS),
        "horizon_steps": control["simulation_config"]["max_episode_steps"],
        "original_outer_m_s": original.max_linear_speed,
        "common_outer_m_s": target,
        "inner_m_s": caps,
        "original_effective_m_s": original_limits,
        "common_effective_m_s": common_limits,
        "reason": (
            "configured inner ceiling below target"
            if any(limit < target for limit in common_limits.values())
            else None
        ),
    }


def _config_and_cells(path: Path):
    cfg = load_campaign_config(path)
    return cfg, {cell["name"]: cell for cell in _load_campaign_scenarios(cfg)}


def build_plan(config: Path, scratch: Path) -> dict:
    """Build the manipulation ledger and determine the frozen row census.

    Returns:
        Source digests, resolved per-cell ceiling ledger and matched row expectations.
    """
    spec = _spec(config)
    control_cfg, controls = _config_and_cells(prepare(config, scratch))
    common_cfg, treatments = _config_and_cells(prepare(config, scratch, selector="common"))
    if controls.keys() != treatments.keys() or controls.keys() != set(spec["cells"]):
        raise ValueError("paired scenario inventory differs")
    if control_cfg.planners != common_cfg.planners or len(control_cfg.planners) != 14:
        raise ValueError("paired planner inventory differs")
    ledger = [
        _audit_cell(planner, controls[cell], treatments[cell], spec["common_cap_m_s"])
        for planner in control_cfg.planners
        for cell in spec["cells"]
    ]
    excluded = {entry["binding"] for entry in ledger if entry["reason"]}
    for entry in ledger:
        entry["matched"] = entry["binding"] not in excluded
    full = len(ledger) * len(SEEDS) * len(ARMS)
    matched = sum(entry["matched"] for entry in ledger) * len(SEEDS) * len(ARMS)
    resources = spec["resources"]
    identity = json.loads((scratch / "helper/input_identity.json").read_text())
    return {
        "schema_version": spec["schema_version"],
        "source_head": identity["source_head"],
        "input_sha256": {
            Path(path).relative_to(ROOT).as_posix(): digest
            for path, digest in identity["source_files_sha256"].items()
            if Path(path).is_relative_to(ROOT)
        },
        "study_config_sha256": sha256(config),
        "cells": spec["cells"],
        "seeds": SEEDS,
        "full_rows": full,
        "matched_rows": matched,
        "excluded_bindings": sorted(excluded),
        "duration": {
            "reference_wall_seconds_per_episode": resources["reference_wall_seconds_per_episode"],
            "estimated_wall_hours": matched
            * resources["reference_wall_seconds_per_episode"]
            / 3600,
            "estimated_core_hours": (
                matched * resources["reference_wall_seconds_per_episode"] * resources["cpus"] / 3600
            ),
            "allocated_core_hours": resources["cpus"] * resources["wall_hours"],
        },
        "ledger": ledger,
    }


def _validate_episode(row: Mapping[str, Any], algo: str) -> None:
    metadata = row["algorithm_metadata"]
    identity_matches = metadata.get("algorithm") == algo or is_verified_guarded_ppo(
        metadata, expected_algorithm=algo
    )
    if metadata.get("status") != "ok" or not identity_matches:
        raise ValueError(f"non-native episode for {algo}: planner status or identity mismatch")
    # Optional paired-wrapper metrics have a separate availability vocabulary.
    # Their producer does not describe the planner's execution status.
    runtime = {
        key: value for key, value in metadata.items() if key != "paired_effect_metric_producer"
    }
    marker = algorithm_metadata_runtime_marker(runtime, expected_algorithm=algo)
    if marker:
        raise ValueError(f"non-native episode for {algo}: {marker[0]}")


def validate_census(
    rows: list[dict],
    expected: dict[tuple[str, int], tuple[str, str]],
    *,
    arm: str,
    binding: str,
) -> None:
    """Require one native row per planned identity with the issued binding and config."""
    seen: set[tuple[str, int]] = set()
    for row in rows:
        identity = (row["scenario_id"], row["seed"])
        if type(row["seed"]) is not int or identity not in expected:
            raise ValueError("unplanned episode")
        if identity in seen:
            raise ValueError("duplicate episode")
        runtime = expected[identity]
        _validate_episode(row, runtime[0])
        if row_runtime_identity_errors(row, runtime) or row["scenario_params"].get(
            "metadata", {}
        ).get("speed_cap_acquisition") != {"arm": arm, "binding": binding}:
            raise ValueError("release binding or effective configuration mismatch")
        seen.add(identity)
    if seen != expected.keys():
        raise ValueError("missing planned episode")


def _plateau(settings, command_cap: float) -> float:
    drive, state = DifferentialDriveMotion(settings), DifferentialDriveState()
    for _ in range(120):
        acceleration = (command_cap - state.velocity[0]) / 0.1
        drive.move(state, (acceleration, 0.0), 0.1)
    return state.velocity[0]


def _runtime_witness(scratch: Path, plan: dict) -> list[dict]:
    """Stress the two cap stages, then sample the real episode path by runtime binding.

    Returns:
        Bounded diagnostic records with saturation and episode-trace observations.
    """
    samples: dict[tuple[str, str], dict] = {}
    for entry in plan["ledger"]:
        samples.setdefault((entry["binding"], entry["algorithm"]), entry)
    proof = []
    for arm in ARMS:
        cfg, cells = _config_and_cells(scratch / f"{arm}.yaml")
        planners = {planner.key: planner for planner in cfg.planners}
        for (binding, _algo), entry in samples.items():
            proof.append(
                _witness_sample(arm, planners[binding], cells[entry["cell"]], entry, cfg.dt)
            )
    return proof


def _witness_sample(arm: str, planner, cell: dict, entry: dict, dt: float) -> dict:
    settings = _settings(cell)
    plateau = {
        branch: _plateau(settings, ceiling) for branch, ceiling in entry["inner_m_s"].items()
    }
    if any(
        not math.isclose(value, entry[f"{arm}_effective_m_s"][branch], abs_tol=TOLERANCE)
        for branch, value in plateau.items()
    ):
        raise ValueError("effective ceiling stress check disagrees with ledger")
    # An independent over-limit request must hit the bound drive, including
    # cases where the original controller alone cannot reach that ceiling.
    if not math.isclose(_plateau(settings, 3.0), entry[f"{arm}_outer_m_s"], abs_tol=TOLERANCE):
        raise ValueError("outer ceiling stress check disagrees with ledger")
    config_path = str(planner.algo_config_path) if planner.algo_config_path else None
    branch_command = None
    if "risk_dwa" in plateau:
        _, effective = resolve_episode_policy_runtime(
            default_algo=planner.algo,
            algo_config_path=config_path,
            scenario=cell,
            seed=SEEDS[0],
        )
        fallback = build_guarded_ppo_fallback(effective)
        branch_command, _ = fallback.plan(
            {
                "robot": {"position": [0.0, 0.0], "heading": [0.0], "speed": [0.9]},
                "goal": {"current": [20.0, 0.0], "next": [20.0, 0.0]},
                "pedestrians": {"positions": [], "velocities": []},
            }
        )
        if not math.isclose(branch_command, plateau["risk_dwa"], abs_tol=TOLERANCE):
            raise ValueError("Guarded PPO Risk-DWA branch stress disagrees with ledger")
    # The witness owns its short budget. The acquisition retains
    # the source schedule and never uses this scenario copy.
    sample = deepcopy(cell)
    sample["metadata"].pop("scenario_horizon")
    sample["simulation_config"]["max_episode_steps"] = WITNESS_STEPS
    started = time.monotonic()
    episode = _run_map_episode(
        sample,
        SEEDS[0],
        horizon=WITNESS_STEPS,
        dt=dt,
        record_forces=False,
        snqi_weights=None,
        snqi_baseline=None,
        algo=planner.algo,
        algo_config_path=config_path,
        adapter_impact_eval=planner.adapter_impact_eval,
        scenario_path=ROOT / "scoped_scenarios.json",
        record_simulation_step_trace=True,
    )
    # Reset sampler telemetry can be unavailable independently of planner execution.
    trace = episode["algorithm_metadata"].pop("simulation_step_trace")
    _validate_episode(episode, entry["algorithm"])
    steps = trace["steps"]
    speeds = [math.hypot(*step["robot"]["velocity"]) for step in steps]
    if not speeds or not all(
        math.isfinite(speed) and speed <= max(plateau.values()) + TOLERANCE for speed in speeds
    ):
        raise ValueError("episode trace exceeds its effective ceiling")
    return {
        "arm": arm,
        "binding": planner.key,
        "algorithm": entry["algorithm"],
        "cell": cell["name"],
        "plateau_m_s": plateau,
        "trace_max_m_s": max(speeds),
        "risk_dwa_stress_command_m_s": branch_command,
        "steps": len(steps),
        "wall_seconds": time.monotonic() - started,
    }


def _run_bound_batch(
    binding_keys: Mapping[tuple[str, str | None], str],
    arm: str,
    scenarios: list[dict],
    **kwargs: Any,
) -> dict:
    # Bind the actual configured planner before dispatch, including when two
    # release bindings resolve to identical effective configs in a switched cell.
    binding = binding_keys[kwargs["algo"], kwargs["algo_config_path"]]
    tagged = [
        {
            **scenario,
            "metadata": {
                **scenario.get("metadata", {}),
                "speed_cap_acquisition": {"arm": arm, "binding": binding},
            },
        }
        for scenario in scenarios
    ]
    return runner.run_batch(tagged, **kwargs)


def _run_arm(scratch: Path, arm: str, plan: dict, bundle: Path) -> None:
    raw = yaml.safe_load((scratch / f"{arm}.yaml").read_bytes())
    matched = {entry["binding"] for entry in plan["ledger"] if entry["matched"]}
    raw["planners"] = [planner for planner in raw["planners"] if planner["key"] in matched]
    acquisition_path = _write_yaml(scratch / f"{arm}-acquisition.yaml", raw)
    cfg, cells = _config_and_cells(acquisition_path)
    binding_keys = {
        (
            planner.algo,
            str(planner.algo_config_path) if planner.algo_config_path else None,
        ): planner.key
        for planner in cfg.planners
    }
    if len(binding_keys) != len(cfg.planners):
        raise ValueError("release bindings must have distinct planner inputs")
    result = run_campaign(
        cfg,
        output_root=scratch / "runs",
        campaign_id=f"issue-10540-{arm}",
        skip_publication_bundle=True,
        run_batch=partial(_run_bound_batch, binding_keys, arm),
        arm_isolation="in_process",
    )
    if result["exit_code"] or result["total_episodes"] != plan["matched_rows"] // len(ARMS):
        raise ValueError("campaign did not complete the matched census")
    campaign_root = Path(result["campaign_root"])
    for planner in cfg.planners:
        expected = {
            (entry["cell"], seed): expected_runtime_identity(
                {"algo": planner.algo, "algo_config_path": planner.algo_config_path},
                cells[entry["cell"]],
                seed,
            )
            for entry in plan["ledger"]
            if entry["binding"] == planner.key and entry["matched"]
            for seed in plan["seeds"]
        }
        source = campaign_root / "runs" / f"{planner.key}__{KINEMATICS}" / "episodes.jsonl"
        raw_rows = source.read_bytes().splitlines()
        rows = [json.loads(line) for line in raw_rows]
        validate_census(rows, expected, arm=arm, binding=planner.key)
        path = bundle / f"{arm}-{planner.key}.jsonl"
        with path.open("w") as stream:
            for row, raw_row in zip(rows, raw_rows, strict=True):
                stream.write(
                    json.dumps(_portable_row(row, raw_row), sort_keys=True, allow_nan=False)
                )
                stream.write("\n")


def _portable_row(row: dict, raw_row: bytes) -> dict:
    """Preserve outcomes, metrics, and relative execution identity without host paths."""
    portable = {
        key: row[key]
        for key in (
            "scenario_id",
            "seed",
            "episode_id",
            "outcome",
            "termination_reason",
            "metric_schema_version",
            "result_provenance",
        )
    }
    portable["algorithm"] = row["algorithm_metadata"]["algorithm"]
    portable["algo_config_hash"] = row["algorithm_metadata"]["config_hash"]
    portable["effective_algo_config_hash"] = row["scenario_params"]["algo_config_hash"]
    portable["acquisition"] = row["scenario_params"]["metadata"]["speed_cap_acquisition"]
    portable["runtime_inputs"] = [
        {key: item[key] for key in ("role", "parser", "sha256")}
        for item in row["runtime_input_records"]
    ]
    nonfinite = {
        key: str(value)
        for key, value in row["metrics"].items()
        if isinstance(value, float) and not math.isfinite(value)
    }
    portable["metrics"] = {
        key: None if key in nonfinite else value for key, value in row["metrics"].items()
    }
    portable["nonfinite_metrics"] = nonfinite
    portable["source_row_sha256"] = hashlib.sha256(raw_row).hexdigest()
    return portable


def _publish(bundle: Path, output: Path) -> None:
    sums = {path.name: sha256(path) for path in sorted(bundle.iterdir())}
    _write_json(bundle / "sha256.json", sums)
    output.mkdir()
    for path in bundle.iterdir():
        shutil.copyfile(path, output / path.name)
    if json.loads((output / "sha256.json").read_text()) != sums or any(
        sha256(output / name) != digest for name, digest in sums.items()
    ):
        raise ValueError("durable evidence readback failed")
    marker = output / ".verified"
    marker.write_text(sha256(output / "sha256.json") + "\n")
    marker.replace(output / "COMPLETE")


def _checkpoints(config: Path, receipt: Path) -> list[dict]:
    release = ROOT / _spec(config)["release_config"]
    payload = validate_checkpoint_staging_receipt(
        load_campaign_config(release), receipt, campaign_config_path=release
    )
    verified = []
    for arm in payload["arms"]:
        model_id = arm["value"]
        runtime_path = resolve_model_path(model_id, allow_download=False)
        digest = arm["checkpoint_sha256"]
        if sha256(runtime_path) != digest:
            raise ValueError("runtime checkpoint bytes differ from the staged receipt")
        entry = get_registry_entry(model_id)
        files = entry.get("github_release", {}).get("per_file_sha256", {})
        if any(sha256(runtime_path.with_name(name)) != value for name, value in files.items()):
            raise ValueError("runtime checkpoint bundle differs from its registry")
        verified.append(
            {
                "planner_key": arm["planner_key"],
                "model_id": model_id,
                "sha256": digest,
                "bundle_members_sha256": files,
            }
        )
    return verified


def _check_source(head: str) -> None:
    actual = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    if actual != head or subprocess.check_output(
        ["git", "status", "--short", "--untracked-files=normal"], cwd=ROOT
    ):
        raise ValueError("execution needs the clean, pinned source checkout")


def main() -> int:
    """Run planning, a bounded witness, or admitted acquisition.

    Returns:
        Zero on verified completion.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("plan", "witness", "run"))
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source-head")
    parser.add_argument("--checkpoint-receipt", type=Path)
    args = parser.parse_args()
    logger.remove()
    if args.mode == "run":
        if not args.source_head or not args.checkpoint_receipt or args.output.exists():
            parser.error(
                "run needs a pinned head, a checkpoint receipt and an unused durable output"
            )
        _check_source(args.source_head)
        os.environ["ROBOT_SF_DISABLE_MODEL_DOWNLOADS"] = "1"
    plan = build_plan(args.config, args.scratch)
    if args.mode == "plan":
        _write_json(args.output, plan)
        return 0
    checkpoints = (
        _checkpoints(args.config, args.checkpoint_receipt)
        if args.checkpoint_receipt is not None
        else []
    )
    proof = _runtime_witness(args.scratch, plan)
    if args.mode == "witness":
        _write_json(args.output, proof)
        return 0
    bundle = args.scratch / "bundle"
    bundle.mkdir()
    _write_json(bundle / "cap_ledger.json", plan)
    _write_json(bundle / "manipulation.json", proof)
    arm_seconds = {}
    for arm in ARMS:
        started = time.monotonic()
        _run_arm(args.scratch, arm, plan, bundle)
        arm_seconds[arm] = time.monotonic() - started
    _check_source(args.source_head)
    _write_json(
        bundle / "execution.json",
        {
            "source_head": args.source_head,
            "job_id": os.environ["SLURM_JOB_ID"],
            "arm_order": ARMS,
            "arm_wall_seconds": arm_seconds,
            "architecture": platform.machine(),
            "affinity_cpu_count": len(os.sched_getaffinity(0)),
            "thread_caps": {
                key: int(os.environ[key])
                for key in (
                    "OMP_NUM_THREADS",
                    "MKL_NUM_THREADS",
                    "OPENBLAS_NUM_THREADS",
                    "TF_NUM_INTRAOP_THREADS",
                    "TF_NUM_INTEROP_THREADS",
                    "NUMBA_NUM_THREADS",
                )
            },
            "acquisition_config_sha256": {
                arm: sha256(args.scratch / f"{arm}-acquisition.yaml") for arm in ARMS
            },
            "python": platform.python_version(),
            "uv_lock_sha256": sha256(ROOT / "uv.lock"),
            "package_versions": {
                name: version(name) for name in ("numpy", "torch", "tensorflow", "pyrvo2")
            },
            "checkpoint_receipt_sha256": sha256(args.checkpoint_receipt),
            "checkpoints": checkpoints,
        },
    )
    _publish(bundle, args.output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
