#!/usr/bin/env python3
"""Run a config-driven camera-ready benchmark campaign.

Exit codes preserve fail-closed campaign semantics for non-success outcomes:
- 0: benchmark-success campaign
- 2: unexpected failure, malformed result, or mixed failed/partial-failure outcome
- 3: blocked checkpoint preflight or accepted-unavailable-only campaign outcome (non-success)
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

# Read only the numerical policy before importing any scientific library.
import yaml

from robot_sf._numerical_mode import bootstrap_numerical_mode

_early_parser = argparse.ArgumentParser(add_help=False)
_early_parser.add_argument("--config", type=Path)
_early_args, _ = _early_parser.parse_known_args()
if _early_args.config is not None:
    _early_payload = yaml.safe_load(_early_args.config.read_text())
    bootstrap_numerical_mode(_early_payload.get("numerical_mode"))

from robot_sf._numerical_thread_env import pin_thread_env_for_determinism  # noqa: E402

# Apply process-wide numerical thread caps before importing camera-ready modules,
# which transitively import NumPy and may initialize BLAS/OpenMP runtimes.
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
pin_thread_env_for_determinism()

from loguru import logger  # noqa: E402

from robot_sf.benchmark.camera_ready._config import (  # noqa: E402
    RadiusSweepBindingPreflightError,
)
from robot_sf.benchmark.camera_ready_campaign import (  # noqa: E402
    load_campaign_config,
    prepare_campaign_preflight,
    run_campaign,
)
from robot_sf.benchmark.campaign.campaign_checkpoint_preflight import (  # noqa: E402
    CampaignCheckpointPreflightError,
)
from robot_sf.benchmark.campaign.predictive_horizon_preflight import (  # noqa: E402
    PredictiveHorizonPreflightError,
)
from robot_sf.benchmark.fallback_policy import campaign_exit_code  # noqa: E402
from robot_sf.benchmark.orca_preflight import OrcaRvo2PreflightError  # noqa: E402
from scripts.tools.record_post_campaign_stage_status import build_stage_status  # noqa: E402

if TYPE_CHECKING:
    from collections.abc import Sequence


def _build_parser() -> argparse.ArgumentParser:
    """Create the CLI parser for camera-ready campaign execution."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Path to camera-ready campaign config YAML.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=None,
        help=(
            "Optional campaign base output directory. Defaults to output/benchmarks/camera_ready"
        ),
    )
    parser.add_argument(
        "--common-speed-cap",
        type=float,
        default=None,
        metavar="M_PER_S",
        help="Opt in to a common planner and differential-drive speed ceiling.",
    )
    parser.add_argument(
        "--common-cap-config-dir",
        type=Path,
        default=None,
        help="Persistent directory for the derived common-cap campaign inputs.",
    )
    parser.add_argument(
        "--label",
        type=str,
        default=None,
        help="Optional label suffix embedded into campaign_id.",
    )
    parser.add_argument(
        "--campaign-id",
        type=str,
        default=None,
        help=(
            "Optional exact campaign directory id. Use with resume-enabled configs to continue "
            "an interrupted campaign root."
        ),
    )
    parser.add_argument(
        "--skip-publication-bundle",
        action="store_true",
        help="Skip publication bundle export even if enabled in config.",
    )
    parser.add_argument(
        "--mode",
        choices=("run", "preflight"),
        default="run",
        help="Execution mode: full run or preflight-only artifact generation.",
    )
    parser.add_argument(
        "--checkpoint-preflight-mode",
        choices=("metadata_only", "enforced_staged"),
        default="metadata_only",
        help=(
            "Arm-checkpoint preflight mode (issue #4613/#4663). 'metadata_only' (default) is the "
            "cheap network-free guard and is NOT submit-safe when any arm is only "
            "stageable_remote. 'enforced_staged' actually downloads and checksum-verifies each "
            "registry checkpoint into the durable cache before continuing; the submit/sbatch "
            "wrapper must use this mode (or run the public "
            "scripts/benchmark/submit_camera_ready_checkpoint_gate.sh) before requeueing. Only "
            "accepted with --mode preflight; 'run' mode keeps the cheap guard and "
            "expects checkpoints to be already staged on the compute node."
        ),
    )
    parser.add_argument(
        "--checkpoint-cache-dir",
        type=Path,
        default=None,
        help="Optional cache directory override for staged downloads "
        "(used with --checkpoint-preflight-mode=enforced_staged).",
    )
    parser.add_argument(
        "--checkpoint-registry-path",
        type=Path,
        default=None,
        help="Optional model-registry path override for the arm-checkpoint preflight.",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=("TRACE", "DEBUG", "INFO", "SUCCESS", "WARNING", "ERROR", "CRITICAL"),
        help="Log level for campaign execution.",
    )
    parser.add_argument(
        "--arm-isolation",
        choices=("in_process", "subprocess"),
        default="in_process",
        help=(
            "Arm isolation mode for campaign execution. 'subprocess' runs each "
            "planner/kinematics variant in a subprocess to ensure full GPU memory "
            "release between arms (issue #4826). 'in_process' runs all arms in the "
            "same process with explicit cleanup."
        ),
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Execute camera-ready benchmark campaign from CLI arguments."""
    raw_argv = list(argv) if argv is not None else list(sys.argv[1:])
    parser = _build_parser()
    args = parser.parse_args(raw_argv)

    if args.mode == "run" and (
        args.checkpoint_preflight_mode != "metadata_only"
        or args.checkpoint_cache_dir is not None
        or args.checkpoint_registry_path is not None
    ):
        parser.error(
            "checkpoint staging configuration requires --mode preflight; stage and verify checkpoints with --mode preflight before --mode run"
        )

    logger.remove()
    logger.add(sys.stderr, level=args.log_level)

    config_path = args.config
    if args.common_speed_cap is not None:
        if args.common_cap_config_dir is None:
            parser.error("--common-speed-cap requires --common-cap-config-dir for resumable inputs")
        from robot_sf.benchmark.common_speed_cap import materialize_common_speed_cap

        config_path = materialize_common_speed_cap(
            config_path, args.common_cap_config_dir, args.common_speed_cap
        )
    elif args.common_cap_config_dir is not None:
        parser.error("--common-cap-config-dir requires --common-speed-cap")
    cfg = load_campaign_config(config_path)
    invoked_command = shlex.join([sys.executable, str(Path(__file__)), *raw_argv])
    try:
        if args.mode == "preflight":
            prepared = prepare_campaign_preflight(
                cfg,
                output_root=args.output_root,
                label=args.label,
                campaign_id=args.campaign_id,
                invoked_command=invoked_command,
                checkpoint_preflight_mode=args.checkpoint_preflight_mode,
                checkpoint_cache_dir=args.checkpoint_cache_dir,
                checkpoint_registry_path=args.checkpoint_registry_path,
            )
            result = {
                "campaign_id": prepared["campaign_id"],
                "campaign_root": str(prepared["campaign_root"]),
                "validate_config_path": str(prepared["validate_config_path"]),
                "preview_scenarios_path": str(prepared["preview_scenarios_path"]),
                "matrix_summary_json": str(prepared["matrix_summary_json_path"]),
                "matrix_summary_csv": str(prepared["matrix_summary_csv_path"]),
                "amv_coverage_json": str(prepared["amv_coverage_json_path"]),
                "amv_coverage_md": str(prepared["amv_coverage_md_path"]),
                "comparability_json": (
                    str(prepared["comparability_json_path"])
                    if prepared.get("comparability_json_path") is not None
                    else None
                ),
                "comparability_md": (
                    str(prepared["comparability_md_path"])
                    if prepared.get("comparability_md_path") is not None
                    else None
                ),
            }
        else:
            result = run_campaign(
                cfg,
                output_root=args.output_root,
                label=args.label,
                campaign_id=args.campaign_id,
                skip_publication_bundle=bool(args.skip_publication_bundle),
                invoked_command=invoked_command,
                arm_isolation=args.arm_isolation,
            )
    except CampaignCheckpointPreflightError as exc:
        result = {
            "mode": args.mode,
            "status": "blocked",
            "status_reason": str(exc),
            "checkpoint_preflight_mode": args.checkpoint_preflight_mode,
            "stage": args.checkpoint_preflight_mode == "enforced_staged",
            "arms": list(exc.arms),
            "benchmark_success": False,
            "evidence_status": "blocked",
            "exit_code": 3,
        }
        if isinstance(exc, PredictiveHorizonPreflightError):
            result["predictive_horizons"] = [exc.binding]
    except OrcaRvo2PreflightError as exc:
        result = {
            "mode": args.mode,
            "status": "orca_preflight_failed",
            "status_reason": str(exc),
            "benchmark_success": False,
            "exit_code": 2,
            "campaign_execution_status": "failed",
            "evidence_status": "blocked",
            "row_status_summary": {
                "successful_evidence_rows": 0,
                "accepted_unavailable_rows": 0,
                "unexpected_failed_rows": 0,
                "fallback_or_degraded_rows": 0,
            },
        }
    except RadiusSweepBindingPreflightError as exc:
        result = {
            "mode": args.mode,
            "status": "radius_binding_preflight_failed",
            "status_reason": str(exc),
            "benchmark_success": False,
            "exit_code": 2,
            "campaign_execution_status": "failed",
            "evidence_status": "blocked",
            "row_status_summary": {
                "successful_evidence_rows": 0,
                "accepted_unavailable_rows": 0,
                "unexpected_failed_rows": 0,
                "fallback_or_degraded_rows": 0,
            },
        }
    print(json.dumps(result, indent=2))
    if result.get("status") == "blocked":
        return 3
    if args.mode == "preflight" and result.get("status") not in {
        "orca_preflight_failed",
        "radius_binding_preflight_failed",
    }:
        return 0
    exit_code = campaign_exit_code(result)
    # Issue #5244: emit the post-campaign stage-status envelope so downstream
    # schedulers/ledgers can classify a completed campaign whose report/analysis
    # stage fails as a separate lane (job_exit_code follows the campaign lane and
    # must not be remapped by a nonzero reporting stage). The campaign exit code is
    # preserved regardless of whether the envelope was written.
    _record_stage_status(result, exit_code)
    return exit_code


def _record_stage_status(result: dict[str, Any], exit_code: int) -> None:
    """Best-effort emit of the post-campaign stage-status envelope.

    A completed campaign with a failed reporting stage must still exit 0 here; the
    envelope simply records the separate report lane. Any failure to write the
    envelope is logged but never changes the campaign exit code.
    """
    campaign_root = result.get("campaign_root") if isinstance(result, dict) else None
    summary_json = result.get("summary_json") if isinstance(result, dict) else None
    if not campaign_root or not summary_json:
        return
    stage_status_path = Path(campaign_root) / "reports" / "post_campaign_stage_status.json"
    try:
        payload = build_stage_status(
            campaign_summary_path=Path(summary_json),
            campaign_exit_code=exit_code,
            stage_name="camera_ready_campaign",
            stage_exit_code=exit_code,
        )
        stage_status_path.parent.mkdir(parents=True, exist_ok=True)
        stage_status_path.write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    except (OSError, ValueError, TypeError) as exc:
        logger.warning("post-campaign stage status not recorded: {}", exc)


if __name__ == "__main__":
    raise SystemExit(main())
