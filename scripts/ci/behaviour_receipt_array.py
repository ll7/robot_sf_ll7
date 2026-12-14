"""Acquire and verify one side of the full v2 behaviour receipt on Slurm."""

from __future__ import annotations

import argparse
import itertools
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from functools import partial
from math import ceil
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.ci import behaviour_receipt as gate  # noqa: E402
from scripts.ci import make_behaviour_receipt as producer  # noqa: E402

SUITES = ("main", "width")
WORKERS = 40
CONCURRENT_TASKS = 6
PLAN_VERSION = "behaviour-receipt-array.v1"
SECONDS_PER_EPISODE = {"predictive_mppi": 124, "prediction_planner": 15}
KINEMATICS = "differential_drive"
PREFLIGHT_WORKERS = (1, 2)
# The published 0.0.8 writer predates the episode reset. Its Guarded PPO
# preflight rows can only be verified from the increments in serial order.
LEGACY_GUARDED_PPO_COUNTER_SOURCE = "373dbfde4f39667cf9e8732dabe7df5118bdeab1"
THREAD_LIMITS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "TORCH_NUM_THREADS",
    "TORCH_NUM_INTEROP_THREADS",
    "NUMEXPR_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)


@dataclass(frozen=True)
class Shard:
    """One suite and arm with all gate repetitions for the selected scenarios."""

    suite: str
    arm: str
    scenarios: dict[str, str]

    @property
    def estimated_seconds(self) -> int:
        """Return the queue-free estimate in full worker waves."""
        return ceil(len(self.scenarios) * len(producer.DEFAULT_SEEDS) / WORKERS) * (
            SECONDS_PER_EPISODE.get(self.arm, 22)
        )


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, obj: Any) -> None:
    path.write_bytes(producer._json_bytes(obj))


def _read_scope() -> dict:
    return _read_json(gate.SCOPE_PATH)


def plan_shards(plan: dict, scope: dict) -> list[Shard]:
    """Expand the exact gate scope into a stable, longest-first array mapping."""
    if plan.get("schema_version") != PLAN_VERSION or not re.fullmatch(
        "[0-9a-f]{40}", plan.get("source_sha", "")
    ):
        raise ValueError("invalid receipt array plan identity")
    if plan.get("scope_sha256") != producer._canonical_digest(scope):
        raise ValueError("receipt array plan was generated for a different gate scope")
    suites = plan["scenarios"]
    if set(suites) != set(SUITES):
        raise ValueError("array plan must contain main and width")
    maps = [scenario for suite in SUITES for scenario in suites[suite]]
    if len(set(maps)) != len(maps) or set(maps) != set(scope["maps"]):
        raise ValueError("array plan scenarios differ from the v2 gate scope")
    if any(not names or len(set(names.values())) != len(names) for names in suites.values()):
        raise ValueError("array plan has an empty suite or ambiguous scenario names")
    if not scope["arms"] or len(set(scope["arms"])) != len(scope["arms"]):
        raise ValueError("duplicate or empty gate arm roster")

    shards = []
    for suite, arm in itertools.product(SUITES, scope["arms"]):
        cells = sorted(suites[suite].items())
        # Bound the slow arm in smaller groups and leave the other arms intact.
        chunk_size = 12 if arm == "predictive_mppi" else len(cells)
        shards.extend(
            Shard(suite, arm, dict(cells[start : start + chunk_size]))
            for start in range(0, len(cells), chunk_size)
        )
    return sorted(shards, key=lambda shard: -shard.estimated_seconds)


def _file_manifest(root: Path) -> dict[str, str]:
    files = {}
    for path in root.rglob("*"):
        if path.is_symlink() or not (path.is_dir() or path.is_file()):
            raise ValueError("shard contains a symlink or non-regular file")
        if path.is_file() and path != root / "complete.json":
            files[path.relative_to(root).as_posix()] = producer._sha256(path)
    return files


def _require_preflight(run: Path, plan_sha: str, job_id: str) -> dict:
    preflight = _read_json(run / "preflight.json")
    if (
        preflight.get("job_id") != job_id
        or preflight.get("plan_sha256") != plan_sha
        or not re.fullmatch("[0-9a-f]{64}", preflight.get("rows_sha256", ""))
    ):
        raise ValueError("preflight is missing its matching determinism proof")
    return preflight


def _check_accounting(submission: dict, count: int) -> dict:
    preflight = submission["preflight_job_id"]
    array = submission["array_job_id"]
    for job in (preflight, array):
        if not re.fullmatch("[1-9][0-9]*", job):
            raise ValueError("invalid Slurm job identity")
    if preflight == array:
        raise ValueError("Slurm preflight and array must have distinct job IDs")
    expected = {preflight, *(f"{array}_{index}" for index in range(count))}
    records = subprocess.check_output(
        [
            "sacct",
            "--noheader",
            "--parsable2",
            "--allocations",
            "--array",
            "--jobs",
            f"{preflight},{array}",
            "--format",
            "JobID,State,ExitCode",
        ],
        text=True,
    )
    observed = {}
    for line in records.splitlines():
        job, state, exit_code = line.split("|")
        job = job.strip()
        if (job not in expected and job != array) or job in observed:
            raise ValueError(f"unexpected or duplicate Slurm accounting record {job}")
        observed[job] = [state.strip(), exit_code.strip()]
    if not expected <= observed.keys():
        raise ValueError("missing Slurm accounting records for preflight or array tasks")
    if any(status != ["COMPLETED", "0:0"] for status in observed.values()):
        raise ValueError("failed Slurm preflight or array task")
    return observed


def _jsonl(path: Path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def _validate_raw(
    raw: dict,
    summary: dict,
    source_sha: str,
    algorithm: str,
    mode: str,
    *,
    composition: dict | None = None,
    manifest: dict | None = None,
    counter_start: tuple[int, int] = (0, 0),
) -> dict:
    if raw.get("git_hash") != source_sha:
        raise ValueError("raw episode source SHA differs from shard plan")
    if producer._row_success(raw) != producer._row_success(summary) or producer._row_collisions(
        raw
    ) != producer._row_collisions(summary):
        raise ValueError("raw episode outcome differs from summary")
    evidence = producer._execution_evidence(
        {**raw, "execution_status": summary["execution_status"]},
        composition=composition,
        manifest=manifest,
        counter_start=counter_start,
    )
    if producer._audit_status([evidence]) != "pass":
        raise ValueError("raw episode has fallback, degraded or missing controller evidence")
    if evidence["algorithm"] != algorithm:
        raise ValueError("raw episode algorithm differs from reviewed arm")
    if evidence["execution_mode"] != mode:
        raise ValueError("raw episode command mode differs from reviewed arm")
    return evidence


def _check_counter_cache_config(raw: dict, previous: str | None) -> str:
    """Require the reviewed serial shard to use one effective policy configuration."""
    config_hash = (raw.get("scenario_params") or {}).get("algo_config_hash")
    if not isinstance(config_hash, str) or not re.fullmatch(r"[0-9a-f]{16}", config_hash):
        raise ValueError("missing composite recording counter cache identity")
    if previous is not None and config_hash != previous:
        raise ValueError("composite recording counters changed cache identity within a shard")
    return config_hash


def _verified_rows(
    root: Path,
    source_sha: str,
    shard: Shard,
    seeds: tuple[int, ...],
    scope: dict,
    *,
    workers: int,
    fingerprints: dict | None = None,
) -> list[dict]:
    suite = shard.suite
    summary_file = root / f"episodes_{suite}.jsonl"
    if set(root.glob("episodes_*.jsonl")) != {summary_file}:
        raise ValueError("missing or unexpected shard episode suite")
    producer._verify_sweep_metadata(root, source_sha)
    meta = _read_json(root / f"execution_{suite}.json")
    if meta["seeds"] != list(seeds) or meta.get("workers") != workers:
        raise ValueError("shard seed set or worker count differs from plan")
    campaign = root / "campaigns" / f"empty_world_{suite}"
    raw_file = Path("runs", f"{shard.arm}__{KINEMATICS}", "episodes.jsonl")
    if set(campaign.rglob("episodes.jsonl")) != {campaign / raw_file}:
        raise ValueError("missing or extra raw episode files")
    summaries = _index_summaries(summary_file, shard, raw_file, seeds)
    seen = set()
    arms = gate._reviewed_campaign_arms(scope, suite)
    composition = gate._declared_composition(scope, shard.arm)
    manifest = _read_json(campaign / "campaign_manifest.json") if composition is not None else None
    commands = gate._reviewed_arm_commands(
        scope["arm_algorithms"][shard.arm],
        arms.get(shard.arm, {}),
        shard.scenarios,
        composition=composition,
    )
    cached_counters = (
        composition is not None and workers == 1 and source_sha == LEGACY_GUARDED_PPO_COUNTER_SOURCE
    )
    counter_start = (0, 0)
    cache_config = None
    for raw in _jsonl(campaign / raw_file):
        key = (raw["scenario_id"], raw["seed"])
        if key in seen or key not in summaries:
            raise ValueError("duplicate or unexpected raw episode in shard")
        seen.add(key)
        expected_algorithm, expected_mode = commands[key[0]]
        if cached_counters:
            cache_config = _check_counter_cache_config(raw, cache_config)
        evidence = _validate_raw(
            raw,
            summaries[key],
            source_sha,
            expected_algorithm,
            expected_mode,
            composition=composition,
            manifest=manifest,
            counter_start=counter_start,
        )
        if cached_counters:
            impact = raw["algorithm_metadata"]["adapter_impact"]
            counter_start = (impact["native_steps"], impact["adapted_steps"])
        if fingerprints is not None:
            fingerprints[(suite, shard.arm, *key)] = (
                _deterministic_digest(raw)
                if composition is None
                else _composite_deterministic_digest(raw, evidence)
            )
    if seen != summaries.keys():
        raise ValueError("missing raw episode in shard")
    return [summaries[key] for key in sorted(summaries)]


def _index_summaries(
    summary_file: Path, shard: Shard, raw_file: Path, seeds: tuple[int, ...]
) -> dict[tuple[str, int], dict]:
    expected = set(itertools.product(shard.scenarios, seeds))
    summaries = {}
    for row in _jsonl(summary_file):
        key = (row["scenario"], row["seed"])
        if key in summaries:
            raise ValueError("duplicate summary episode in shard")
        if (
            row["source_file"] != raw_file.as_posix()
            or row["arm"] != shard.arm
            or row.get("kinematics") != KINEMATICS
        ):
            raise ValueError("shard summary identity differs from plan")
        summaries[key] = row
    if summaries.keys() != expected:
        raise ValueError("shard scenario and seed coverage differs from plan")
    return summaries


def _deterministic_digest(raw: dict) -> str:
    # Exclude measured wall and CPU time. Keep simulation timestamps, actions,
    # controller diagnostics and outcomes in the comparison.
    payload = {
        key: value
        for key, value in raw.items()
        if key
        not in {
            "planner_decision_cpu_step_durations_ns",
            "planner_decision_step_durations_ns",
            "planner_decision_timing",
            "timestamps",
            "wall_time_sec",
            "timing",
        }
    }
    return producer._canonical_digest(payload)


def _composite_deterministic_digest(raw: dict, evidence: dict) -> str:
    """Keep the guard and controller diagnostics while excluding measured timing."""
    metadata = raw["algorithm_metadata"]
    trace = metadata["planner_decision_trace"]
    decisions = []
    for step in trace["steps"]:
        guard = {
            key: value
            for key, value in step["safety_guard"].items()
            if key not in {"finished_at_utc", "total_runtime"}
        }
        decisions.append({**step, "safety_guard": guard})
    return producer._canonical_digest(
        {
            "evidence": evidence,
            "simulation_trace": metadata["simulation_step_trace"],
            "planner_decision_trace": {**trace, "steps": decisions},
            "outcome": raw["outcome"],
            "termination_reason": raw.get("termination_reason"),
        }
    )


def _copy_shard(source: Path, target: Path, *, plan_sha: str, job: str, index: int) -> None:
    if source.is_symlink() or not (source / "complete.json").is_file():
        raise ValueError(f"missing completion record for shard {index}")
    shutil.copytree(source, target, symlinks=True)
    files = _file_manifest(target)
    seal = _read_json(target / "complete.json")
    if seal != {"plan_sha256": plan_sha, "array_job_id": job, "task": index, "files": files}:
        raise ValueError(f"shard {index} completion identity or file digest differs")


def _write_suite(stage: Path, suite: str, rows: list[dict], source_sha: str) -> None:
    rows.sort(key=lambda row: (row["arm"], row["scenario"], row["seed"]))
    with (stage / f"episodes_{suite}.jsonl").open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, sort_keys=True) + "\n")
    _write_json(
        stage / f"execution_{suite}.json",
        {
            "suite": suite,
            "head_sha": source_sha,
            "seeds": list(producer.DEFAULT_SEEDS),
            "workers": WORKERS,
            "complete": True,
            "trace_requested": True,
            "campaign_execution_status": "completed",
            "exit_code": 0,
            "unexpected_failed_runs": 0,
            "expected_slots": len(rows),
            "written_rows": len(rows),
            "total_episodes": len(rows),
            "episodes": len(rows),
            "failed_slots": [],
            "missing_slots": [],
            "duplicate_slots": [],
            "unexpected_slots": [],
            "incomplete_trace_slots": [],
        },
    )


def merge(run: Path, output: Path) -> None:
    """Verify all acquisition evidence and publish a producer-compatible sweep."""
    if output.exists() or output.is_symlink():
        raise ValueError("merge output already exists")
    if output.resolve().is_relative_to(run.resolve()):
        raise ValueError("merge output must be outside the acquisition run directory")
    scope = _read_scope()
    plan = _read_json(run / "plan.json")
    shards = plan_shards(plan, scope)
    plan_sha = producer._canonical_digest(plan)
    submission = _read_json(run / "submission.json")
    preflight = _require_preflight(run, plan_sha, submission["preflight_job_id"])
    accounting = _check_accounting(submission, len(shards))
    shard_root = run / "shards"
    if {entry.name for entry in shard_root.iterdir()} != {str(i) for i in range(len(shards))}:
        raise ValueError("missing, duplicate or unexpected shard directories")

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp) / "sweep"
        stage.mkdir()
        grouped: dict[str, list[dict]] = {suite: [] for suite in SUITES}
        for index, shard in enumerate(shards):
            prefix = Path("shards", str(index))
            suite = shard.suite
            target = stage / "campaigns" / f"empty_world_{suite}" / prefix
            _copy_shard(
                shard_root / str(index),
                target,
                plan_sha=plan_sha,
                job=submission["array_job_id"],
                index=index,
            )
            rows = _verified_rows(
                target,
                plan["source_sha"],
                shard,
                producer.DEFAULT_SEEDS,
                scope,
                workers=WORKERS,
            )
            for row in rows:
                row["source_file"] = (
                    prefix / "campaigns" / f"empty_world_{suite}" / row["source_file"]
                ).as_posix()
            grouped[suite].extend(rows)

        for suite, rows in grouped.items():
            _write_suite(stage, suite, rows, plan["source_sha"])
        _write_json(
            stage / "array.json",
            {
                "plan": plan,
                "submission": submission,
                "accounting": accounting,
                "preflight": preflight,
            },
        )
        producer._verify_sweep_metadata(stage, plan["source_sha"])
        stage.rename(output)


def _run_sweep(
    checkout: Path,
    source_sha: str,
    out: Path,
    seeds: tuple[int, ...],
    *,
    workers: int,
    shard: Shard | None = None,
) -> None:
    if producer._git(checkout, "rev-parse", "--verify", "HEAD") != source_sha:
        raise ValueError("source checkout HEAD differs from receipt array plan")
    if producer._git(checkout, "status", "--porcelain", "--untracked-files=no"):
        raise ValueError("source checkout has tracked modifications")
    interpreter = checkout / ".venv/bin/python"
    if not interpreter.is_file():
        raise ValueError("source checkout requires a prebuilt .venv")
    # Use the same diagnostic harness on both sides. The frozen release sweep
    # predates the omission of historical SNQI anchors from empty-world runs.
    command = [
        str(interpreter),
        str(ROOT / "scripts/validation/run_empty_world_sweep.py"),
        "--source-checkout",
        str(checkout),
        "--head-sha",
        source_sha,
        "--suite",
        shard.suite if shard else "both",
        "--seeds",
        *map(str, seeds),
        "--workers",
        str(workers),
        "--output-dir",
        str(out),
    ]
    if shard is None:
        command.append("--check-only")
    else:
        command.extend(["--arms", shard.arm, "--scenarios", *shard.scenarios.values()])
    with tempfile.TemporaryDirectory(prefix="receipt-cache-") as scratch:
        env = {
            **os.environ,
            **dict.fromkeys(THREAD_LIMITS, "1"),
            "PYTHONNOUSERSITE": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONPATH": os.pathsep.join(map(str, (checkout, checkout / "fast-pysf"))),
            "MPLCONFIGDIR": scratch,
        }
        subprocess.run(command, cwd=checkout, env=env, check=True, stdout=sys.stderr)


def _capture_composite(
    checkout: Path,
    source_sha: str,
    out: Path,
    suite: str,
    seeds: list[int],
    workers: int,
    names: list[str],
) -> None:
    """Run the pinned source with a derived config that records both traces."""
    import runpy

    import yaml

    if checkout != Path.cwd() or producer._git(checkout, "rev-parse", "HEAD") != source_sha:
        raise ValueError("composite capture differs from the planned source checkout")
    if producer._git(checkout, "status", "--porcelain", "--untracked-files=no"):
        raise ValueError("source checkout has tracked modifications")
    sys.path.insert(0, str(checkout))
    from robot_sf.benchmark.camera_ready._config import load_campaign_config
    from robot_sf.benchmark.camera_ready._preflight import prepare_campaign_preflight
    from robot_sf.benchmark.camera_ready.campaign import run_campaign

    # Execute the source's derivation functions from their real path, including
    # their release-specific scenario and horizon handling.
    source = runpy.run_path(str(checkout / "scripts/validation/run_empty_world_sweep.py"))
    seeds = source["assert_dev_seeds"](seeds)
    config, scenarios = source["build_derived_inputs"](
        suite,
        seeds=seeds,
        arms=["guarded_ppo"],
        scenarios_filter=names,
        workers=workers,
        out_dir=out,
        step_trace=True,
    )
    if {scenario["name"] for scenario in scenarios} != set(names):
        raise ValueError("composite scenario inventory differs from the shard")
    derived = yaml.safe_load(config.read_text())
    derived["record_planner_decision_trace"] = True
    derived["planners"][0]["adapter_impact_eval"] = True
    # As in the receipt sweep, the diagnostic runs without historical scoring anchors.
    derived.update(snqi_weights=None, snqi_baseline=None)
    config.write_text(yaml.safe_dump(derived, sort_keys=False), encoding="utf-8")
    cfg = load_campaign_config(config)
    result = run_campaign(
        cfg,
        output_root=out / "campaigns",
        campaign_id=f"empty_world_{suite}",
        skip_publication_bundle=True,
        arm_isolation="in_process",
        prepare_campaign_preflight=partial(
            prepare_campaign_preflight, checkpoint_preflight_mode="enforced_staged"
        ),
    )
    campaign = Path(result["campaign_root"])
    rows, axes = source["reconcile_execution"](
        cfg,
        scenarios,
        source["load_rows"](campaign),
        campaign,
        result,
        step_trace=True,
    )
    meta = {"suite": suite, "head_sha": source_sha, "seeds": seeds, "workers": workers, **axes}
    source["write_outputs"](out, rows, suite, meta)
    _write_json(out / f"execution_{suite}.json", meta)
    producer._verify_sweep_metadata(out, source_sha)


def _run_planned_shard(
    checkout: Path,
    source_sha: str,
    out: Path,
    seeds: tuple[int, ...],
    *,
    workers: int,
    shard: Shard,
    scope: dict,
) -> None:
    if gate._declared_composition(scope, shard.arm) is None:
        _run_sweep(checkout, source_sha, out, seeds, workers=workers, shard=shard)
        return
    interpreter = checkout / ".venv/bin/python"
    command = [
        str(interpreter),
        str(Path(__file__).resolve()),
        "record-composite",
        "--checkout",
        str(checkout),
        "--source-sha",
        source_sha,
        "--suite",
        shard.suite,
        "--output-dir",
        str(out),
        "--workers",
        str(workers),
        "--seeds",
        *map(str, seeds),
        "--scenarios",
        *shard.scenarios.values(),
    ]
    with tempfile.TemporaryDirectory(prefix="receipt-cache-") as scratch:
        env = {
            **os.environ,
            **dict.fromkeys(THREAD_LIMITS, "1"),
            "PYTHONNOUSERSITE": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONPATH": os.pathsep.join(map(str, (checkout, checkout / "fast-pysf"))),
            "MPLCONFIGDIR": scratch,
        }
        subprocess.run(command, cwd=checkout, env=env, check=True, stdout=sys.stderr)


def _discover_scenarios(checkout: Path, source_sha: str, out: Path, scope: dict) -> dict:
    import yaml

    _run_sweep(checkout, source_sha, out, producer.DEFAULT_SEEDS, workers=1)
    scenarios = {}
    for suite in SUITES:
        matrix = yaml.safe_load((out / f"scenarios_{suite}_empty_world.yaml").read_text())
        campaign = yaml.safe_load((out / f"campaign_{suite}_empty_world.yaml").read_text())
        if sorted(arm["key"] for arm in campaign["planners"]) != sorted(scope["arms"]):
            raise ValueError(f"{suite} campaign arm roster differs from the v2 gate")
        if campaign["kinematics_matrix"] != [KINEMATICS] or any(
            arm.get("workers") is not None for arm in campaign["planners"]
        ):
            raise ValueError(f"{suite} campaign overrides receipt kinematics or workers")
        names = {
            item.get("id") or item.get("scenario_id") or item["name"]: item["name"]
            for item in matrix["scenarios"]
        }
        if len(names) != len(matrix["scenarios"]):
            raise ValueError(f"{suite} campaign repeats a scenario identity")
        scenarios[suite] = names
    return scenarios


def _submit_job(command: list[str], options: list[str]) -> str:
    result = subprocess.check_output(
        [
            "sbatch",
            "--parsable",
            "--ntasks=1",
            "--no-requeue",
            "--time=04:00:00",
            *options,
            "--wrap",
            shlex.join(command),
        ],
        text=True,
    ).strip()
    job = result.split(";", 1)[0]
    if not re.fullmatch("[1-9][0-9]*", job):
        raise ValueError("sbatch did not return a Slurm job ID")
    return job


def submit(checkout: Path, source_sha: str, run: Path) -> dict:
    """Freeze a side's plan and submit preflight and its dependent array."""
    checkout, run = checkout.resolve(), run.resolve()
    run.mkdir(parents=True, exist_ok=False)
    (run / "logs").mkdir()
    (run / "shards").mkdir()
    scope = _read_scope()
    plan = {
        "schema_version": PLAN_VERSION,
        "source_sha": source_sha,
        "scope_sha256": producer._canonical_digest(scope),
        "scenarios": _discover_scenarios(checkout, source_sha, run / "inputs", scope),
    }
    shards = plan_shards(plan, scope)
    _write_json(run / "plan.json", plan)
    command = [sys.executable, str(Path(__file__).resolve())]
    shared = ["--run-dir", str(run), "--checkout", str(checkout)]
    preflight_id = _submit_job(
        [*command, "preflight", *shared],
        [
            "--job-name=behaviour-preflight",
            f"--output={run / 'logs' / 'preflight-%j.out'}",
            f"--cpus-per-task={max(PREFLIGHT_WORKERS)}",
        ],
    )
    submission = {"preflight_job_id": preflight_id}
    _write_json(run / "submission.json", submission)
    array_id = _submit_job(
        [*command, "task", *shared, "--preflight-job-id", preflight_id],
        [
            "--job-name=behaviour-shards",
            f"--output={run / 'logs' / '%A_%a.out'}",
            f"--cpus-per-task={WORKERS}",
            f"--array=0-{len(shards) - 1}%{CONCURRENT_TASKS}",
            f"--dependency=afterok:{preflight_id}",
            "--kill-on-invalid-dep=yes",
        ],
    )
    submission["array_job_id"] = array_id
    _write_json(run / "submission.json", submission)
    return submission


def _preflight_samples(plan: dict, scope: dict):
    for suite, arm in itertools.product(SUITES, scope["arms"]):
        names = plan["scenarios"][suite]
        selected = sorted(names)[:1] if suite == "main" else sorted(names)
        yield Shard(suite, arm, {scenario: names[scenario] for scenario in selected})


def _preflight(checkout: Path, run: Path) -> None:
    job_id = os.environ["SLURM_JOB_ID"]
    if int(os.environ["SLURM_CPUS_PER_TASK"]) < max(PREFLIGHT_WORKERS):
        raise ValueError("preflight requires the planned Slurm CPU allocation")
    plan, scope = _read_json(run / "plan.json"), _read_scope()
    plan_shards(plan, scope)
    out = run / "preflight"
    out.mkdir()
    seeds = producer.DEFAULT_SEEDS[:2]
    fingerprints: dict[tuple, str] = {}
    for workers in PREFLIGHT_WORKERS:
        current: dict[tuple, str] = {}
        for sample in _preflight_samples(plan, scope):
            part = out / str(workers) / sample.suite / sample.arm
            _run_planned_shard(
                checkout,
                plan["source_sha"],
                part,
                seeds,
                workers=workers,
                shard=sample,
                scope=scope,
            )
            _verified_rows(
                part,
                plan["source_sha"],
                sample,
                seeds,
                scope,
                workers=workers,
                fingerprints=current,
            )
        if fingerprints and current != fingerprints:
            changed = current.keys() | fingerprints.keys()
            first = next(
                key for key in sorted(changed) if current.get(key) != fingerprints.get(key)
            )
            raise ValueError(
                f"parallel determinism preflight differs for {first[0]}/{first[1]}/{first[2]}"
            )
        fingerprints = current
    _write_json(
        run / "preflight.json",
        {
            "job_id": job_id,
            "plan_sha256": producer._canonical_digest(plan),
            "rows_sha256": producer._canonical_digest(sorted(fingerprints.items())),
        },
    )


def _run_task(checkout: Path, run: Path, preflight_id: str) -> None:
    index = int(os.environ["SLURM_ARRAY_TASK_ID"])
    job = os.environ["SLURM_ARRAY_JOB_ID"]
    if int(os.environ["SLURM_CPUS_PER_TASK"]) != WORKERS:
        raise ValueError("array task requires the planned Slurm CPU allocation")
    plan, scope = _read_json(run / "plan.json"), _read_scope()
    shards = plan_shards(plan, scope)
    if not 0 <= index < len(shards):
        raise ValueError("Slurm task index is outside the shard plan")
    plan_sha = producer._canonical_digest(plan)
    _require_preflight(run, plan_sha, preflight_id)
    shard = shards[index]
    out = run / "shards" / str(index)
    out.mkdir()
    _run_planned_shard(
        checkout,
        plan["source_sha"],
        out,
        producer.DEFAULT_SEEDS,
        workers=WORKERS,
        shard=shard,
        scope=scope,
    )
    _write_json(
        out / "complete.json",
        {
            "plan_sha256": plan_sha,
            "array_job_id": job,
            "task": index,
            "files": _file_manifest(out),
        },
    )


def main(argv: list[str] | None = None) -> int:
    """Dispatch a receipt acquisition command."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    collector = commands.add_parser("merge", help="Verify and assemble one completed side")
    collector.add_argument("--run-dir", type=Path, required=True)
    collector.add_argument("--output-dir", type=Path, required=True)
    launch = commands.add_parser("submit", help="Submit the preflight and dependent array")
    preflight = commands.add_parser("preflight", help="Slurm preflight entry point")
    task = commands.add_parser("task", help="Slurm array task entry point")
    for command in (launch, preflight, task):
        command.add_argument("--run-dir", type=Path, required=True)
        command.add_argument("--checkout", type=Path, required=True)
    launch.add_argument("--source-sha", required=True)
    task.add_argument("--preflight-job-id", required=True)
    capture = commands.add_parser("record-composite", help="Record a Guarded PPO shard locally")
    capture.add_argument("--checkout", type=Path, required=True)
    capture.add_argument("--source-sha", required=True)
    capture.add_argument("--output-dir", type=Path, required=True)
    capture.add_argument("--suite", choices=SUITES, required=True)
    capture.add_argument("--workers", type=int, required=True)
    capture.add_argument("--seeds", type=int, nargs="+", required=True)
    capture.add_argument("--scenarios", nargs="+", required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "merge":
            merge(args.run_dir.resolve(), args.output_dir.absolute())
        elif args.command == "submit":
            print(json.dumps(submit(args.checkout, args.source_sha, args.run_dir)))
        elif args.command == "preflight":
            _preflight(args.checkout.resolve(), args.run_dir.resolve())
        elif args.command == "record-composite":
            _capture_composite(
                args.checkout.resolve(),
                args.source_sha,
                args.output_dir.resolve(),
                args.suite,
                args.seeds,
                args.workers,
                args.scenarios,
            )
        else:
            _run_task(args.checkout.resolve(), args.run_dir.resolve(), args.preflight_job_id)
    except (OSError, KeyError, TypeError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"{error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
