"""Acquire and verify reduced behaviour receipts with base-owned sweep bytes."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.ci import reduced_behaviour_receipt as receipt  # noqa: E402

CLOCK_FIELDS = (
    "timestamps.start",
    "timestamps.end",
    "wall_time_sec",
    "timing.steps_per_second",
)
SOURCE_FIELDS = (
    "git_hash",
    "provenance.git_hash",
    "result_provenance.repo_commit",
    "event_ledger.software_commit",
    "algorithm_metadata.analysis_trace.git_hash",
    "algorithm_metadata.paired_effect_native_trace.source_commit",
    "algorithm_metadata.paired_effect_metric_producer.source.source_commit",
    "algorithm_metadata.obstacle_force_law.sites.*.source_commit",
)
CHECKOUT_FIELDS = (
    "runtime_input_records.*.path",
    "selected_map_identity.path",
    "algorithm_metadata.planner_runtime.checkpoint_provenance.checkpoint_path",
    "algorithm_metadata.planner_runtime.foresight_prediction.requested_checkpoint_path",
)
# Boot the exact merge-base producer in a fresh interpreter, with runtime imports
# from the selected checkout. Its file stays outside both target worktrees.
BOOTSTRAP = """
import runpy
import sys
from pathlib import Path

checkout = Path.cwd()
sys.path[:0] = [str(checkout), str(checkout / "fast-pysf")]
producer, *args = sys.argv[1:]
main = runpy.run_path(producer)["main"]
main.__globals__["REPO_ROOT"] = checkout
raise SystemExit(main(args))
"""


def _field_locations(node: object, parts: Sequence[str]) -> Iterator[tuple[dict[str, object], str]]:
    """Yield the exact parent/key pairs for a JSON path with optional wildcards."""
    key, *tail = parts
    if key == "*":
        if isinstance(node, dict):
            children = cast("dict[str, object]", node).values()
        elif isinstance(node, list):
            children = node
        else:
            return
        for child in children:
            yield from _field_locations(child, tail)
    elif isinstance(node, dict):
        fields = cast("dict[str, object]", node)
        if key in fields:
            if tail:
                yield from _field_locations(fields[key], tail)
            else:
                yield fields, key


def episode_bytes(row: dict, source_sha: str, checkout: Path) -> bytes:
    """Return canonical episode bytes with only enumerated run metadata projected out."""
    normalized = copy.deepcopy(row)
    for field in CLOCK_FIELDS:
        for parent, key in _field_locations(normalized, field.split(".")):
            del parent[key]
    for field in SOURCE_FIELDS:
        for parent, key in _field_locations(normalized, field.split(".")):
            if parent[key] == source_sha:
                parent[key] = "<source-sha>"
    prefix = f"{checkout}/"
    for field in CHECKOUT_FIELDS:
        for parent, key in _field_locations(normalized, field.split(".")):
            value = parent[key]
            if isinstance(value, str) and value.startswith(prefix):
                parent[key] = "<checkout>/" + value.removeprefix(prefix)
    # The canonical map writer permits its existing NaN and Infinity tokens.
    return json.dumps(normalized, sort_keys=True, separators=(",", ":")).encode()


def _checkout(path: Path, sha: str) -> Path:
    path = path.resolve(strict=True)
    receipt.require(
        receipt.git(path, "rev-parse", "--show-toplevel").decode().strip() == str(path)
        and receipt.git(path, "rev-parse", "HEAD").decode().strip() == sha
        and not receipt.git(path, "status", "--porcelain", "--untracked-files=all"),
        "acquisition requires clean exact-source worktrees",
    )
    return path


def _task_environment(checkout: Path, scratch: Path) -> dict[str, str]:
    home = scratch / "home"
    home.mkdir()
    return {
        "PATH": os.pathsep.join((str(Path(sys.executable).parent), "/usr/bin", "/bin")),
        "HOME": str(home),
        "TMPDIR": str(scratch),
        "LANG": "C.UTF-8",
        "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONHASHSEED": "0",
        "PYTHONPATH": os.pathsep.join((str(checkout), str(checkout / "fast-pysf"))),
        "NUMBA_CACHE_DIR": str(scratch / "numba-cache"),
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "CUDA_VISIBLE_DEVICES": "",
    }


def _controller_audited(row: dict) -> bool:
    from scripts.ci.make_behaviour_receipt import _audit_status, _execution_evidence

    # v2 normally adds this transport field when joining to its summaries.
    # Here the producer completion and exact raw row checks establish it.
    return _audit_status([_execution_evidence({"execution_status": "written", **row})]) == "pass"


def _collect(directory: Path, task: receipt.Task, checkout: Path) -> dict[str, str]:
    completed = json.loads((directory / "execution_main.json").read_bytes())
    receipt.require(
        completed.get("complete") is True
        and completed.get("head_sha") == task.source_sha
        and completed.get("seeds") == list(task.seeds)
        and completed.get("workers") == task.workers
        and completed.get("written_rows") == len(task.slots)
        and completed.get("trace_requested") is True,
        "empty-world producer did not complete the exact task",
    )
    campaign = directory / "campaigns/empty_world_main"
    raw = campaign / "runs" / f"{task.arm}__{receipt.KINEMATICS}" / "episodes.jsonl"
    receipt.require(
        list(campaign.rglob("episodes.jsonl")) == [raw] and raw.resolve() == raw,
        "unexpected raw episode file inventory",
    )
    rows = {}
    with raw.open("rb") as stream:
        for line in stream:
            row = json.loads(line, object_pairs_hook=receipt.unique_object)
            key = receipt.slot_key(row["scenario_id"], row["seed"])
            receipt.require(
                (json.dumps(row, sort_keys=True) + "\n").encode() == line
                and row["git_hash"] == task.source_sha
                and row["algo"] == task.algorithm
                and type(row["seed"]) is int
                and key in task.slots
                and key not in rows
                and _controller_audited(row),
                "raw episode encoding, identity or controller evidence failed",
            )
            rows[key] = hashlib.sha256(episode_bytes(row, task.source_sha, checkout)).hexdigest()
    receipt.require(rows.keys() == task.slots, "raw episode coverage mismatch")
    return rows


def run_task(
    plan: receipt.Plan,
    task: receipt.Task,
    checkout: Path,
    output: Path,
    *,
    isolation_wrapper: Path | None = None,
) -> None:
    """Execute one task and atomically publish its observation after raw-row checks."""
    binding = {}
    if task.stage == "sweep":
        binding["preflight_sha256"] = receipt.verify_preflight(plan, output)
    checkout = _checkout(checkout, task.source_sha)
    observation = receipt.observation_path(output, task)
    receipt.require(not observation.exists(), "task observation already exists")
    scratch = Path(tempfile.mkdtemp(prefix=f"{task.name}-", dir=output))
    producer = scratch / "base_producer.py"
    source = receipt.git(ROOT, "show", f"{plan.base_sha}:{receipt.PRODUCER}")
    receipt.require(hashlib.sha256(source).hexdigest() == plan.producer_sha256, "producer changed")
    producer.write_bytes(source)
    raw = scratch / "raw"
    command = [
        sys.executable,
        "-s",
        "-B",
        "-P",
        "-c",
        BOOTSTRAP,
        str(producer),
        "--head-sha",
        task.source_sha,
        "--suite",
        "main",
        "--arms",
        task.arm,
        "--scenarios",
        *task.scenarios,
        "--seeds",
        *map(str, task.seeds),
        "--workers",
        str(task.workers),
        "--output-dir",
        str(raw),
    ]
    env = _task_environment(checkout, scratch)
    if isolation_wrapper is not None:
        command = [str(isolation_wrapper), str(checkout), str(scratch), *command]
        env["ROBOT_SF_DISABLE_MODEL_DOWNLOADS"] = "1"
    with (scratch / "sweep.log").open("wb") as log:
        subprocess.run(
            command,
            cwd=checkout,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
        )
    rows = _collect(raw, task, checkout)
    staged = scratch / "observation.json"
    staged.write_bytes(
        receipt.json_bytes(
            {
                "plan_sha256": plan.digest,
                "task": task.name,
                "source_sha": task.source_sha,
                "workers": task.workers,
                "rows": rows,
                **binding,
            }
        )
    )
    os.link(staged, observation)


def _submit(args: argparse.Namespace, plan: receipt.Plan, output: Path) -> None:
    """Submit two arrays with a successful determinism check between them."""
    base_checkout = _checkout(args.base_checkout, plan.base_sha)
    head_checkout = _checkout(args.head_checkout, plan.head_sha)
    wrapper = args.isolation_wrapper.resolve(strict=True)
    receipt.require(os.access(wrapper, os.X_OK), "isolation wrapper is not executable")
    receipt.require(args.parallel_tasks > 0, "parallel task limit must be positive")
    receipt.require(not any(output.iterdir()), "submission requires an empty output directory")
    common = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--head",
        plan.head_sha,
        "--base-ref",
        plan.base_sha,
        "--output-dir",
        str(output),
    ]
    resources = [
        "sbatch",
        "--parsable",
        "--export=NIL",
        "--mem-per-cpu=3G",
        "--time=01:00:00",
        f"--output={output}/slurm-%j.out",
    ]
    for flag in ("partition", "account"):
        if value := getattr(args, flag):
            resources.append(f"--{flag}={value}")

    submission_env = {key: value for key, value in os.environ.items() if key != "SBATCH_NICE"}

    def submit(stage: str, jobs: tuple[receipt.Task, ...], dependency: str | None) -> str:
        flags = [f"--job-name=reduced-receipt-{stage}"]
        if jobs:
            flags.extend(
                (
                    f"--array=0-{len(jobs) - 1}%{args.parallel_tasks}",
                    f"--cpus-per-task={receipt.WORKERS}",
                )
            )
        if dependency:
            flags.append(f"--dependency=afterok:{dependency}")
        if jobs:
            command = [
                *common,
                "run-task",
                "--stage",
                stage,
                "--base-checkout",
                str(base_checkout),
                "--head-checkout",
                str(head_checkout),
                "--isolation-wrapper",
                str(wrapper),
            ]
        else:
            command = [*common, "check-preflight"]
        response = subprocess.check_output(
            [*resources, *flags, "--wrap", shlex.join(command)], env=submission_env, text=True
        ).strip()
        job_id = response.partition(";")[0]
        receipt.require(job_id.isascii() and job_id.isdecimal(), "invalid scheduler job ID")
        print(f"{stage} job {job_id}", flush=True)
        return job_id

    preflight = submit("preflight", plan.preflight, None)
    comparison = submit("compare", (), preflight)
    submit("sweep", plan.sweep, comparison)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-ref", required=True)
    parser.add_argument("--head", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("plan")
    commands.add_parser("check-preflight")
    verify = commands.add_parser("verify")
    verify.add_argument("--body-file", type=Path)
    task = commands.add_parser("run-task")
    task.add_argument("--stage", choices=("preflight", "sweep"), required=True)
    task.add_argument("--index", type=int)
    submit = commands.add_parser("submit")
    submit.add_argument("--parallel-tasks", type=int, default=16)
    submit.add_argument("--partition")
    submit.add_argument("--account")
    for command in (task, submit):
        command.add_argument("--base-checkout", type=Path, required=True)
        command.add_argument("--head-checkout", type=Path, required=True)
        command.add_argument("--isolation-wrapper", type=Path, required=command is submit)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Plan, submit, execute, or verify a frozen reduced paired sweep."""
    args = _parser().parse_args(argv)
    try:
        plan = receipt.build_plan(ROOT, args.base_ref, args.head)
        output = args.output_dir.resolve()
        output.mkdir(parents=True, exist_ok=True)
        if args.command == "plan":
            print(
                json.dumps(
                    {
                        "base_sha": plan.base_sha,
                        "head_sha": plan.head_sha,
                        "plan_sha256": plan.digest,
                        "episodes_per_side": receipt.EPISODES,
                        "preflight_tasks": len(plan.preflight),
                        "sweep_tasks": len(plan.sweep),
                    },
                    sort_keys=True,
                )
            )
        elif args.command == "check-preflight":
            print(receipt.verify_preflight(plan, output))
        elif args.command == "run-task":
            tasks = getattr(plan, args.stage)
            index = args.index if args.index is not None else int(os.environ["SLURM_ARRAY_TASK_ID"])
            receipt.require(0 <= index < len(tasks), "task index out of range")
            task = tasks[index]
            run_task(
                plan,
                task,
                getattr(args, f"{task.side}_checkout"),
                output,
                isolation_wrapper=args.isolation_wrapper,
            )
        elif args.command == "submit":
            receipt.require(
                receipt.eligible_diff(ROOT, plan.base_sha, plan.head_sha),
                "diff is outside the reduced paired tier",
            )
            _submit(args, plan, output)
        else:
            claim = None
            if args.body_file:
                blocks = receipt.MARKER_RE.findall(args.body_file.read_text())
                receipt.require(len(blocks) == 1, "invalid reduced receipt marker")
                claim = json.loads(blocks[0], object_pairs_hook=receipt.unique_object)
                receipt.require(isinstance(claim, dict), "invalid reduced receipt claim")
            manifest = receipt.verify_acquisitions(plan, output, claim)
            print(json.dumps(manifest, sort_keys=True))
            print(
                f"<!-- {receipt.SCHEMA}\n{receipt.json_bytes(receipt.header(manifest)).decode()}\n-->"
            )
    except (OSError, KeyError, TypeError, ValueError, subprocess.SubprocessError) as exc:
        # Keep local paths and invoked arguments out of scheduler/PR summaries.
        reason = str(exc) if type(exc) is ValueError else type(exc).__name__
        print(f"Reduced receipt refused: {reason}; {receipt.REFUSED}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
