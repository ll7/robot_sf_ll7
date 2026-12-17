#!/usr/bin/env python3
"""Select one retrained 0.2.0 PPO checkpoint per training run on development seeds.

``select`` scores every step checkpoint of one training run on the recipe's periodic
development panel and applies the rule declared in ``configs/benchmarks/campaign_v0_2_0_analysis.md``
(most successes; within five successes, fewer collisions). It writes a selection record with the
chosen checkpoint and its SHA-256 and can stage the checkpoint at the registry's local path.

``replacement`` applies the same rule to all four selected policies to choose the weights
that replace the transfer weights, writes the label-keyed record digests to publish and can stage
the winner for the replacement run. ``verify-staged`` compares those digests and the selected
hashes with the addendum preflight; ``verify-replacement`` does the same for the replacement run.

Example (first declared master of the v3 arm)::

    uv run --extra training python scripts/training/select_ppo_retrain_checkpoint.py select \\
      --arm v3_a --config configs/training/ppo/expert_ppo_release_contract_b_v0_2_0.yaml \\
      --run-dir "$RUN_DIR" --output-dir "$SELECTION_DIR"
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from loguru import logger

from robot_sf.training.ppo_campaign_world import is_development_seed
from robot_sf.training.ppo_checkpoint_selection import (
    SELECTION_SCHEMA,
    SUCCESS_MARGIN,
    Candidate,
    CheckpointSelectionError,
    discover_run,
    score_candidates,
    select_candidate,
    sha256_file,
    stage_selected_checkpoint,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_CACHE = REPO_ROOT / "output" / "model_cache"
# Training masters, in declaration order in campaign_v0_2_0_analysis.md.
DECLARED_MASTERS = {"v3_a": 198788, "v3_b": 112686, "v4_a": 161496, "v4_b": 123267}
# Addendum planner key and registry model ID that runs each label's selected checkpoint.
ADDENDUM_ARMS = {
    "v3_a": ("ppo_retrained_v3_a", "ppo_release_contract_b_v0_2_0_selected_a"),
    "v3_b": ("ppo_retrained_v3_b", "ppo_release_contract_b_v0_2_0_selected_b"),
    "v4_a": ("ppo_retrained_v4_a", "ppo_release_contract_b_v0_2_0_impulse_selected_a"),
    "v4_b": ("ppo_retrained_v4_b", "ppo_release_contract_b_v0_2_0_impulse_selected_b"),
}
# Replacement-run planner keys (campaign_v0_2_0_analysis.md, inputs) and their shared model ID.
REPLACEMENT_ARMS = ("ppo_v0_2_0", "guarded_ppo_v0_2_0")
REPLACEMENT_MODEL_ID = "ppo_release_contract_b_v0_2_0_replacement"
DIGESTS_SCHEMA = "robot-sf-ppo-retrain-selection-digests.v1"
DIGESTS_NAME = "selection_record_digests.json"
RULE_TEXT = (
    "Most successes on the development panel; among candidates within five successes of the "
    "leader, fewest collisions; then more successes; then the earlier training step."
)


def _recipe_settings(config_path: Path) -> tuple[str, int, dict[str, Any]]:
    """Return the recipe's policy id, panel size and panel description."""
    from scripts.training.train_ppo import load_expert_training_config

    config = load_expert_training_config(config_path)
    evaluation = config.evaluation
    return (
        config.policy_id,
        int(evaluation.evaluation_episodes),
        {
            "evaluation_seeds": [int(seed) for seed in evaluation.evaluation_seeds],
            "scenario_config": str(config.scenario_config),
            "campaign_world": str(config.campaign_world) if config.campaign_world else None,
        },
    )


def _build_evaluator(config_path: Path, device: str) -> Callable[[Path, int], list[dict]]:
    """Rerun the trainer's periodic evaluation on a declared development panel.

    Returns:
        A function from checkpoint path and step to the evaluation episode rows.
    """
    from stable_baselines3 import PPO

    from scripts.training import train_ppo

    config = train_ppo.load_expert_training_config(config_path)
    evaluation = config.evaluation
    if (
        evaluation.randomize_seeds
        or not evaluation.evaluation_seeds
        or any(not is_development_seed(seed) for seed in evaluation.evaluation_seeds)
    ):
        raise CheckpointSelectionError(
            "checkpoint reevaluation requires explicit development seeds with randomization disabled"
        )
    scenarios = train_ppo._load_training_scenarios(config)
    evaluation_ctx = train_ppo._resolve_evaluation_context(
        config, training_scenario_definitions=scenarios
    )
    snqi_context = train_ppo.resolve_training_snqi_context(
        weights_path=config.snqi_weights_path, baseline_path=config.snqi_baseline_path
    )
    scenario_id = config.scenario_id or None

    def evaluate(checkpoint: Path, step: int) -> list[dict]:
        model = PPO.load(str(checkpoint), device=device)
        _metrics, rows = train_ppo._evaluate_policy(
            model,
            config,
            scenario_definitions=evaluation_ctx.scenario_definitions,
            scenario_path=evaluation_ctx.scenario_config,
            scenario_id=scenario_id,
            hold_out_scenarios=config.evaluation.hold_out_scenarios,
            snqi_context=snqi_context,
            eval_step=step,
        )
        return rows

    return evaluate


def _git_head() -> str | None:
    try:
        return subprocess.run(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _select(args: argparse.Namespace) -> int:
    if len(args.run_dir) != 1:
        raise CheckpointSelectionError("select requires exactly one --run-dir per training master")
    (run_dir,) = args.run_dir
    config_path = Path(args.config).resolve()
    policy_id, episodes, panel = _recipe_settings(config_path)
    run = discover_run(run_dir, policy_id=policy_id, label=args.arm)
    declared_master = DECLARED_MASTERS[args.arm]
    if run.master_seed != declared_master:
        raise CheckpointSelectionError(
            f"{args.arm} requires training master {declared_master}, found {run.master_seed}"
        )
    evaluator = None
    rerun_rows: list[dict[str, Any]] = []
    if args.source != "periodic":
        built: list[Callable[[Path, int], list[dict]]] = []

        def evaluator(checkpoint: Path, step: int) -> list[dict]:
            # Load the simulator stack only when a checkpoint needs a rerun.
            if not built:
                built.append(_build_evaluator(config_path, args.device))
            rows = built[0](checkpoint, step)
            rerun_rows.extend({**row, "checkpoint_path": str(checkpoint)} for row in rows)
            return rows

    candidates = score_candidates(
        [run], expected_episodes=episodes, source=args.source, evaluate=evaluator
    )
    selected, trace = select_candidate(candidates)
    digest = sha256_file(selected.checkpoint_path)
    record: dict[str, Any] = {
        "schema_version": SELECTION_SCHEMA,
        "arm": args.arm,
        "created_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "repository_commit": _git_head(),
        "recipe": {"path": str(config_path), "sha256": sha256_file(config_path)},
        "panel": {"episodes_per_candidate": episodes, **panel},
        "rule": {"text": RULE_TEXT, "success_margin": SUCCESS_MARGIN},
        "score_source_requested": args.source,
        "runs": [
            {
                "label": run.label,
                "run_dir": str(run.run_dir),
                "run_id": run.run_id,
                "master_seed": run.master_seed,
                "checkpoints": len(run.checkpoints),
            }
        ],
        "candidates": [candidate.as_record() for candidate in candidates],
        "trace": trace,
        "selected": {**selected.as_record(), "sha256": digest},
        "staged": None,
    }
    if args.stage_model_id:
        staged, staged_digest = stage_selected_checkpoint(
            selected.checkpoint_path,
            model_id=args.stage_model_id,
            cache_root=Path(args.model_cache_root).resolve(),
        )
        record["staged"] = {
            "model_id": args.stage_model_id,
            "path": str(staged),
            "sha256": staged_digest,
        }
    if rerun_rows:
        rows_path = Path(args.output_dir) / f"reevaluated_episodes_{args.arm}.jsonl"
        rows_path.parent.mkdir(parents=True, exist_ok=True)
        rows_path.write_text(
            "".join(json.dumps(row, sort_keys=True) + "\n" for row in rerun_rows),
            encoding="utf-8",
        )
        record["reevaluated_episodes"] = {"path": str(rows_path), "device": args.device}
    output = Path(args.output_dir) / f"selection_record_{args.arm}.json"
    _write_json(output, record)
    print(
        f"arm={args.arm} selected={selected.run_label} step={selected.eval_step} "
        f"successes={selected.successes}/{selected.episodes} collisions={selected.collisions} "
        f"sha256={digest} record={output}"
    )
    return 0


def _replacement(args: argparse.Namespace) -> int:
    if len(args.record) != len(DECLARED_MASTERS):
        raise CheckpointSelectionError("replacement requires exactly four selection records")
    candidates = []
    selections = {}
    recipes = {}
    record_digests = {}
    for path in args.record:
        record = json.loads(Path(path).read_text(encoding="utf-8"))
        arm = record.get("arm")
        if arm not in DECLARED_MASTERS:
            raise CheckpointSelectionError(f"unknown arm/master label: {arm!r}")
        if arm in selections:
            raise CheckpointSelectionError(f"duplicate selection record for {arm}")
        runs = record.get("runs", [])
        chosen = dict(record["selected"])
        master = DECLARED_MASTERS[arm]
        if (
            len(runs) != 1
            or runs[0].get("master_seed") != master
            or chosen.get("master_seed") != master
        ):
            raise CheckpointSelectionError(f"{arm} requires one run with training master {master}")
        candidates.append(
            Candidate(
                run_label=arm,
                eval_step=int(chosen["eval_step"]),
                checkpoint_path=Path(chosen["checkpoint_path"]),
                episodes=int(chosen["episodes"]),
                successes=int(chosen["successes"]),
                collisions=int(chosen["collisions"]),
                score_source=str(chosen["score_source"]),
            )
        )
        selections[arm] = chosen
        recipes[arm] = record.get("recipe")
        record_digests[arm] = sha256_file(Path(path))
    selected, trace = select_candidate(candidates)
    winner = selections[selected.run_label]
    staged_record = None
    if args.stage_model_id:
        staged, staged_digest = stage_selected_checkpoint(
            Path(winner["checkpoint_path"]),
            model_id=args.stage_model_id,
            cache_root=Path(args.model_cache_root).resolve(),
        )
        if staged_digest != winner.get("sha256"):
            raise CheckpointSelectionError(
                f"{staged}: staged bytes differ from the selected {selected.run_label} checkpoint"
            )
        staged_record = {
            "model_id": args.stage_model_id,
            "path": str(staged),
            "sha256": staged_digest,
        }
    output = Path(args.output)
    # Publish these label-keyed digests before unsealing; verify-staged compares against them.
    _write_json(
        output.parent / DIGESTS_NAME,
        {"schema_version": DIGESTS_SCHEMA, "record_sha256": dict(sorted(record_digests.items()))},
    )
    _write_json(
        output,
        {
            "schema_version": SELECTION_SCHEMA,
            "decision": "replacement_weights",
            "rule": {"text": RULE_TEXT, "success_margin": SUCCESS_MARGIN},
            "records": [str(Path(path).resolve()) for path in args.record],
            "record_sha256": dict(sorted(record_digests.items())),
            "trace": trace,
            "replacement_arm": selected.run_label,
            "recipe": recipes[selected.run_label],
            "selected": winner,
            "staged": staged_record,
        },
    )
    print(f"replacement_arm={selected.run_label} sha256={winner.get('sha256')}")
    return 0


def _published_records(digests_path: str, record_paths: Sequence[str]) -> dict[str, dict]:
    """Return the four selection records, each matching its published label-keyed digest."""
    digests = json.loads(Path(digests_path).read_text(encoding="utf-8"))
    published = digests.get("record_sha256")
    if digests.get("schema_version") != DIGESTS_SCHEMA or not isinstance(published, dict):
        raise CheckpointSelectionError(f"{digests_path} is not a {DIGESTS_SCHEMA} file")
    if set(published) != set(DECLARED_MASTERS):
        raise CheckpointSelectionError("published digests must name exactly the four labels")
    records: dict[str, dict[str, Any]] = {}
    for path in record_paths:
        record = json.loads(Path(path).read_text(encoding="utf-8"))
        label = record.get("arm")
        if label not in DECLARED_MASTERS or label in records:
            raise CheckpointSelectionError(f"unknown or duplicate selection record label {label!r}")
        if sha256_file(Path(path)) != published[label]:
            raise CheckpointSelectionError(f"{label}: record digest differs from the published one")
        records[label] = record
    if set(records) != set(DECLARED_MASTERS):
        raise CheckpointSelectionError("verify-staged requires exactly four selection records")
    return records


def _verify_staged(args: argparse.Namespace) -> int:
    """Compare the published record digests and selected hashes with a checkpoint preflight.

    Fails closed: every label needs a published digest, a record with that digest, and one
    addendum arm whose preflight ``checkpoint_sha256`` equals the record's selected hash.

    Returns:
        0 when all four staged checkpoints match their selection.
    """
    records = _published_records(args.digests, args.record)
    report = json.loads(Path(args.preflight_report).read_text(encoding="utf-8"))
    if report.get("status") != "ok":
        raise CheckpointSelectionError("checkpoint preflight report is not status ok")
    arms: dict[str, list[dict[str, Any]]] = {}
    for arm in report.get("arms", []):
        arms.setdefault(str(arm.get("planner_key")), []).append(arm)
    for label, record in sorted(records.items()):
        planner_key, model_id = ADDENDUM_ARMS[label]
        expected = (record.get("selected") or {}).get("sha256")
        staged = record.get("staged") or {}
        if not expected or (staged and staged.get("sha256") != expected):
            raise CheckpointSelectionError(f"{label}: record has no consistent selected sha256")
        matches = arms.get(planner_key, [])
        if len(matches) != 1 or matches[0].get("model_id") != model_id:
            raise CheckpointSelectionError(
                f"{label}: preflight needs one arm {planner_key} with model_id {model_id}"
            )
        if matches[0].get("checkpoint_sha256") != expected:
            raise CheckpointSelectionError(
                f"{label}: staged checkpoint hash differs from the selected checkpoint"
            )
        print(f"arm={label} planner={planner_key} sha256={expected} match=true")
    return 0


def _verify_replacement(args: argparse.Namespace) -> int:
    """Compare the replacement decision with the published digests and the run's preflight.

    Fails closed: the decision must cite exactly the published record digests, and each of
    ``ppo_v0_2_0`` and ``guarded_ppo_v0_2_0`` must resolve once, to the replacement model ID,
    with a ``checkpoint_sha256`` equal to the selected checkpoint hash.

    Returns:
        0 when both replacement arms run the selected replacement checkpoint.
    """
    digests = json.loads(Path(args.digests).read_text(encoding="utf-8"))
    decision = json.loads(Path(args.replacement).read_text(encoding="utf-8"))
    if digests.get("schema_version") != DIGESTS_SCHEMA:
        raise CheckpointSelectionError(f"{args.digests} is not a {DIGESTS_SCHEMA} file")
    if decision.get("decision") != "replacement_weights":
        raise CheckpointSelectionError(f"{args.replacement} is not a replacement decision")
    published = digests.get("record_sha256")
    if not published or decision.get("record_sha256") != published:
        raise CheckpointSelectionError("replacement cites other selection records than published")
    expected = (decision.get("selected") or {}).get("sha256")
    staged = decision.get("staged") or {}
    if not expected or (staged and staged.get("sha256") != expected):
        raise CheckpointSelectionError("replacement has no consistent selected sha256")
    report = json.loads(Path(args.preflight_report).read_text(encoding="utf-8"))
    if report.get("status") != "ok":
        raise CheckpointSelectionError("checkpoint preflight report is not status ok")
    for planner_key in REPLACEMENT_ARMS:
        matches = [arm for arm in report.get("arms", []) if arm.get("planner_key") == planner_key]
        if len(matches) != 1 or matches[0].get("model_id") != REPLACEMENT_MODEL_ID:
            raise CheckpointSelectionError(
                f"preflight needs one arm {planner_key} with model_id {REPLACEMENT_MODEL_ID}"
            )
        if matches[0].get("checkpoint_sha256") != expected:
            raise CheckpointSelectionError(
                f"{planner_key}: staged checkpoint hash differs from the replacement checkpoint"
            )
        print(
            f"planner={planner_key} replacement_arm={decision.get('replacement_arm')} "
            f"sha256={expected} match=true"
        )
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Return the command-line parser."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--log-level", default="INFO", help="Loguru level (default: INFO).")
    sub = parser.add_subparsers(dest="command", required=True)
    select = sub.add_parser(
        "select", help="Select one checkpoint for one declared training master."
    )
    select.add_argument(
        "--arm", required=True, choices=DECLARED_MASTERS, help="Arm and training-master label."
    )
    select.add_argument("--config", required=True, help="The arm's training recipe YAML.")
    select.add_argument(
        "--run-dir",
        action="append",
        type=Path,
        required=True,
        help="ROBOT_SF_ARTIFACT_ROOT of one finished training run.",
    )
    select.add_argument("--output-dir", required=True, help="Directory for the selection record.")
    select.add_argument(
        "--source",
        choices=("auto", "periodic", "reevaluate"),
        default="periodic",
        help=(
            "periodic (default, the declared score): use the evaluation rows written during "
            "training and refuse a checkpoint without rows; reevaluate: rerun the same panel for "
            "every checkpoint; auto: periodic rows where present, rerun otherwise. A rerun on "
            "another device can differ slightly from the training-time score, so prefer "
            "reevaluate with the training device over mixing sources."
        ),
    )
    select.add_argument(
        "--device", default="cpu", help="Torch device for reevaluation (use the training device)."
    )
    select.add_argument(
        "--stage-model-id",
        default=None,
        help="Copy the selected checkpoint to <model-cache-root>/<id>/<id>-model.zip.",
    )
    select.add_argument("--model-cache-root", default=str(DEFAULT_MODEL_CACHE))
    select.set_defaults(handler=_select)
    replace = sub.add_parser("replacement", help="Choose the replacement among all four policies.")
    replace.add_argument(
        "--record",
        action="append",
        required=True,
        help="Selection record (one per training master).",
    )
    replace.add_argument("--output", required=True, help="Path of the decision JSON.")
    replace.add_argument(
        "--stage-model-id",
        default=None,
        help=(
            "Copy the replacement checkpoint to <model-cache-root>/<id>/<id>-model.zip "
            f"(the replacement run uses {REPLACEMENT_MODEL_ID})."
        ),
    )
    replace.add_argument("--model-cache-root", default=str(DEFAULT_MODEL_CACHE))
    replace.set_defaults(handler=_replacement)
    verify = sub.add_parser(
        "verify-staged",
        help="Before the addendum run, compare staged checkpoint hashes with the selection.",
    )
    verify.add_argument(
        "--digests", required=True, help=f"The published {DIGESTS_NAME} (label-keyed)."
    )
    verify.add_argument(
        "--record", action="append", required=True, help="Selection record (one per label)."
    )
    verify.add_argument(
        "--preflight-report",
        required=True,
        help="JSON from preflight_campaign_checkpoints.py --report-path for the addendum.",
    )
    verify.set_defaults(handler=_verify_staged)
    verify_replacement = sub.add_parser(
        "verify-replacement",
        help="Before the replacement run, compare its staged checkpoint with the decision.",
    )
    verify_replacement.add_argument(
        "--digests", required=True, help=f"The published {DIGESTS_NAME} (label-keyed)."
    )
    verify_replacement.add_argument(
        "--replacement", required=True, help="Decision JSON written by the replacement command."
    )
    verify_replacement.add_argument(
        "--preflight-report",
        required=True,
        help="JSON from preflight_campaign_checkpoints.py --report-path for the replacement run.",
    )
    verify_replacement.set_defaults(handler=_verify_replacement)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI.

    Returns:
        0 on success, 2 when the inputs cannot support a selection.
    """
    args = build_parser().parse_args(argv)
    logger.remove()
    logger.add(sys.stderr, level=str(args.log_level).upper())
    try:
        return int(args.handler(args))
    except CheckpointSelectionError as exc:
        print(f"selection refused: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover - CLI entry point
    raise SystemExit(main())
