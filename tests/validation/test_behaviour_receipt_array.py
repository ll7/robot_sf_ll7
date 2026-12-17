"""Exercise receipt array collection through the CLI and the one-job producer."""

import gzip
import hashlib
import json
import os
import shutil
import sys
from inspect import signature
from pathlib import Path
from typing import Any

import pytest
import yaml

from scripts.ci import behaviour_receipt as gate
from scripts.ci import behaviour_receipt_array as array
from scripts.ci import make_behaviour_receipt as producer
from scripts.validation import run_empty_world_sweep as sweep
from tests.validation.test_make_behaviour_receipt import _git_repo, _raw_row, _sweep_rows


def _write_json(path, value):
    path.write_text(json.dumps(value) + "\n")


def test_composite_capture_requires_staged_checkpoint(tmp_path, monkeypatch):
    from robot_sf.benchmark.camera_ready import campaign
    from robot_sf.benchmark.camera_ready._preflight import prepare_campaign_preflight

    class PreflightSelected(Exception):
        pass

    def run_campaign(_config, *, prepare_campaign_preflight=prepare_campaign_preflight, **_kwargs):
        mode = signature(prepare_campaign_preflight).parameters["checkpoint_preflight_mode"]
        assert mode.default == "enforced_staged"
        raise PreflightSelected

    checkout = sweep.REPO_ROOT
    source_sha = "a" * 40
    monkeypatch.chdir(checkout)
    monkeypatch.setattr(sys, "path", sys.path.copy())
    monkeypatch.setattr(
        producer,
        "_git",
        lambda _checkout, command, *_args: source_sha if command == "rev-parse" else "",
    )
    monkeypatch.setattr(campaign, "run_campaign", run_campaign)

    with pytest.raises(PreflightSelected):
        array._capture_composite(
            checkout,
            source_sha,
            tmp_path,
            "width",
            [1001],
            1,
            ["francis2023_narrow_doorway_width_2p20"],
        )


def test_array_derives_width_without_historical_anchors_from_frozen_source(tmp_path):
    checkout = tmp_path / "source"
    git = _git_repo(checkout)
    shutil.copytree(sweep.REPO_ROOT / "configs", checkout / "configs")
    for directory in ("maps", "robot_sf", "fast-pysf"):
        (checkout / directory).symlink_to(sweep.REPO_ROOT / directory, target_is_directory=True)
    template = checkout / sweep.SUITES["width"]
    source_config = yaml.safe_load(template.read_text())
    source_config["name"] = "frozen_width"
    template.write_text(yaml.safe_dump(source_config))
    legacy = checkout / "scripts/validation/run_empty_world_sweep.py"
    legacy.parent.mkdir(parents=True)
    # Model the stock sweep's scoring failure using the real archived anchors and guard.
    legacy.write_text(
        "import json\n"
        "from pathlib import Path\n"
        "from robot_sf.benchmark.metric_definitions import require_anchor_compatibility\n"
        f"anchors = json.loads(Path({source_config['snqi_baseline']!r}).read_text())\n"
        "require_anchor_compatibility({'metric_schema_version': 'robot-sf-metrics.v2'}, anchors)\n"
    )
    git("add", "configs", "maps", "robot_sf", "fast-pysf", str(legacy.relative_to(checkout)))
    git("commit", "-m", "Frozen width fixture")
    source_sha = git("rev-parse", "HEAD")
    (checkout / ".venv").symlink_to(sys.prefix, target_is_directory=True)

    out = tmp_path / "inputs"
    array._run_sweep(checkout, source_sha, out, (1001,), workers=1)

    width = yaml.safe_load((out / "campaign_width_empty_world.yaml").read_text())
    assert width["name"] == "frozen_width_empty_world_sweep_9978"
    assert width["snqi_baseline"] is None
    assert width["snqi_weights"] is None
    assert git("status", "--porcelain", "--untracked-files=no") == ""


def _seal_shard(out, index, plan_sha):
    files = {
        file.relative_to(out).as_posix(): hashlib.sha256(file.read_bytes()).hexdigest()
        for file in out.rglob("*")
        if file.is_file() and file.name != "complete.json"
    }
    _write_json(
        out / "complete.json",
        {
            "plan_sha256": plan_sha,
            "array_job_id": "42",
            "task": index,
            "files": files,
        },
    )


def _array(tmp_path, monkeypatch, *, source_sha="a" * 40, scope=None):
    scope = scope or {
        "arms": ["goal"],
        "maps": ["open", "door"],
        "arm_algorithms": {"goal": "goal"},
        "vehicle_id": "differential_drive_r1m",
        "exceptions": [],
    }
    scope_path = tmp_path / "scope.json"
    _write_json(scope_path, scope)
    monkeypatch.setattr(gate, "SCOPE_PATH", scope_path)
    run = tmp_path / "run"
    shards = run / "shards"
    shards.mkdir(parents=True)
    plan = {
        "schema_version": "behaviour-receipt-array.v1",
        "source_sha": source_sha,
        "scope_sha256": producer._canonical_digest(scope),
        "scenarios": {"main": {"open": "open"}, "width": {"door": "door"}},
    }
    _write_json(run / "plan.json", plan)
    plan_sha = producer._canonical_digest(plan)
    _write_json(run / "submission.json", {"preflight_job_id": "41", "array_job_id": "42"})
    _write_json(
        run / "preflight.json", {"plan_sha256": plan_sha, "job_id": "41", "rows_sha256": "b" * 64}
    )
    accounting = tmp_path / "sacct"
    accounting.write_text(
        "#!/bin/sh\nprintf '%s\\n' '41|COMPLETED|0:0' '42_0|COMPLETED|0:0' '42_1|COMPLETED|0:0'\n"
    )
    accounting.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ["PATH"])
    return run, accounting, plan_sha


def _suite(
    out, label, suite, scenario, *, seeds=producer.DEFAULT_SEEDS, workers=40, source_sha="a" * 40
):
    part = _sweep_rows(out, label)
    raw = part / "campaigns/empty_world_main/runs/goal__differential_drive/episodes.jsonl"
    raw.write_text(
        "".join(
            json.dumps({**_raw_row(seed), "scenario_id": scenario, "git_hash": source_sha}) + "\n"
            for seed in seeds
        )
    )
    summary = part / "episodes_main.jsonl"
    rows = [json.loads(line) for line in summary.read_text().splitlines()]
    summary.write_text(
        "".join(
            json.dumps({**row, "scenario": scenario, "kinematics": "differential_drive"}) + "\n"
            for row in rows
            if row["seed"] in seeds
        )
    )
    meta = part / "execution_main.json"
    _write_json(
        meta,
        {
            **json.loads(meta.read_text()),
            "suite": suite,
            "workers": workers,
            "head_sha": source_sha,
            "seeds": list(seeds),
            **dict.fromkeys(("expected_slots", "written_rows", "total_episodes"), len(seeds)),
        },
    )
    for path in (summary, meta, raw.parents[2]):
        path.rename(path.with_name(path.name.replace("main", suite)))
    return part


def _sealed_array(tmp_path, monkeypatch, *, workers=40):
    run, _, plan_sha = _array(tmp_path, monkeypatch)
    first = _suite(run / "shards", "0", "main", "open", workers=workers)
    _seal_shard(first, 0, plan_sha)
    _seal_shard(_suite(run / "shards", "1", "width", "door"), 1, plan_sha)
    return run, first, plan_sha


def test_merge_has_the_same_v2_receipt_as_one_job(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    git = _git_repo(repo)
    git("commit", "--allow-empty", "-m", "Fixture source")
    source = git("rev-parse", "HEAD")
    run, _, plan_sha = _array(tmp_path, monkeypatch, source_sha=source)
    one_job = _suite(tmp_path, "one-job", "main", "open", source_sha=source)
    width = _suite(tmp_path, "width", "width", "door", source_sha=source)
    for path in (*width.glob("*.json*"), width / "campaigns/empty_world_width"):
        target = one_job / ("campaigns" if path.is_dir() else "") / path.name
        path.rename(target)
    _seal_shard(_suite(run / "shards", "0", "main", "open", source_sha=source), 0, plan_sha)
    _seal_shard(_suite(run / "shards", "1", "width", "door", source_sha=source), 1, plan_sha)
    merged = tmp_path / "merged"
    assert array.main(["merge", "--run-dir", str(run), "--output-dir", str(merged)]) == 0
    assert producer._load_sweep_rows(merged) == producer._load_sweep_rows(one_job)

    original_bytes, original_header = _produce_receipt(one_job, repo, source, projected=False)
    merged_bytes, header = _produce_receipt(merged, repo, source, projected=True)
    assert merged_bytes == original_bytes
    for field in ("rows_artifact", "classifications", "interaction_audit", "scope_sha256"):
        assert header[field] == original_header[field]
    assert header["artifact"]["sha256"] == _artifact_digest(merged)

    git("add", header["rows_artifact"]["path"])
    git("commit", "-m", "Fixture receipt")
    final_head = git("rev-parse", "HEAD")
    header.update(head_sha=final_head)
    header["refute_review"].update(head_sha=final_head, verdict="accepted")
    monkeypatch.setattr(gate, "ROOT", repo)
    scope = json.loads(gate.SCOPE_PATH.read_text())
    gate.validate_receipt(gate.load_receipt(header, final_head), scope, final_head, "0.0.8", source)


def _artifact_digest(directory):
    files = {
        path.relative_to(directory).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in directory.rglob("*")
        if path.is_file()
    }
    return hashlib.sha256(
        json.dumps(files, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _produce_receipt(sweep, repo, source, *, projected):
    uri = "https://example.org/evidence"
    scope = json.loads(gate.SCOPE_PATH.read_text())
    run = producer._existing_sweep(
        source, sweep, artifact_uri=uri, artifact_sha256=None, job_id="42"
    )
    inputs = producer._load_sweep_rows(
        sweep, project=producer._receipt_input if projected else None
    )
    if projected:
        assert all("algorithm_metadata" not in row for row in inputs.values())
    rows, classifications, totals = producer.build_rows_and_classifications(
        inputs,
        inputs,
        scope,
        classification_class="defect",
        evidence_base_uri=uri,
        projected=projected,
    )
    audit = producer.write_real_row_audit(
        repo.parent / (sweep.name + "-audit.json"),
        source_sha=source,
        rows=rows,
        classifications=classifications,
    )
    receipt, header = producer.write_receipt_and_header(
        repo_root=repo,
        receipt_id="123",
        head_sha=source,
        scheduler=run,
        baseline=run,
        baseline_release="0.0.8",
        baseline_body_id=scope["vehicle_id"],
        baseline_config_sha256="b" * 64,
        baseline_differences=["Synthetic fixture"],
        scope=scope,
        rows=rows,
        classifications=classifications,
        totals=totals,
        audit_uri=uri,
        audit_sha256=audit,
        audit_source_sha=source,
        refute_review_uri=uri,
        output_dir=repo / "receipts/behaviour",
    )
    return receipt.read_bytes(), header


@pytest.mark.parametrize(
    ("mutation", "reason"),
    [
        ("missing", "missing, duplicate or unexpected shard"),
        ("extra", "missing, duplicate or unexpected shard"),
        ("duplicate_shard", "completion identity"),
        ("missing_completion", "missing completion"),
        ("modified_bytes", "file digest differs"),
        ("failed_job", "failed Slurm"),
        ("missing_job", "missing Slurm accounting"),
        ("duplicate_job", "duplicate Slurm accounting"),
        ("failed_execution", "sweep execution is incomplete"),
        ("duplicate_summary", "duplicate summary episode"),
        ("wrong_scenario", "scenario and seed coverage"),
        ("duplicate_raw", "duplicate or unexpected raw"),
        ("wrong_source", "raw episode source SHA differs"),
        ("fallback", "fallback, degraded or missing controller"),
        ("degraded", "fallback, degraded or missing controller"),
    ],
)
def test_merge_refuses_mutated_evidence(tmp_path, monkeypatch, capsys, mutation, reason):
    run, accounting, plan_sha = _array(tmp_path, monkeypatch)
    first = _suite(run / "shards", "0", "main", "open")
    second = _suite(run / "shards", "1", "width", "door")
    _seal_shard(first, 0, plan_sha)
    _seal_shard(second, 1, plan_sha)
    if mutation == "missing":
        first.rename(run / "missing")
    elif mutation == "extra":
        (run / "shards/2").mkdir()
    elif mutation == "duplicate_shard":
        shutil.copyfile(first / "complete.json", second / "complete.json")
    elif mutation == "missing_completion":
        (first / "complete.json").unlink()
    elif mutation == "modified_bytes":
        (first / "README.md").write_text("different bytes")
    elif mutation.endswith("_job"):
        original = accounting.read_text()
        line = "'42_0|COMPLETED|0:0'"
        replacements = {
            "failed_job": "'42_0|TIMEOUT|0:0'",
            "missing_job": "",
            "duplicate_job": f"{line} {line}",
        }
        accounting.write_text(original.replace(line, replacements[mutation]))
    elif mutation == "failed_execution":
        meta = first / "execution_main.json"
        _write_json(meta, {**json.loads(meta.read_text()), "complete": False})
        _seal_shard(first, 0, plan_sha)
    else:
        _mutate_rows(first, mutation)
        _seal_shard(first, 0, plan_sha)
    _assert_merge_refused(run, tmp_path / "merged", capsys, reason)


def _assert_merge_refused(run, output, capsys, reason):
    with pytest.raises(SystemExit) as exc:
        array.main(["merge", "--run-dir", str(run), "--output-dir", str(output)])
    assert exc.value.code == 1
    assert reason in capsys.readouterr().err
    assert not output.exists()


@pytest.mark.parametrize(
    ("mutation", "reason"),
    [
        ("wrong_workers", "worker count differs"),
        ("wrong_preflight_plan", "determinism proof"),
        ("output_inside_run", "outside the acquisition run"),
        ("symlink", "symlink"),
    ],
)
def test_merge_refuses_unsafe_array(tmp_path, monkeypatch, capsys, mutation, reason):
    workers = 8 if mutation == "wrong_workers" else 40
    run, first, plan_sha = _sealed_array(tmp_path, monkeypatch, workers=workers)
    output = tmp_path / "merged"
    if mutation == "wrong_preflight_plan":
        proof = run / "preflight.json"
        _write_json(proof, {**json.loads(proof.read_text()), "plan_sha256": "c" * 64})
    elif mutation == "output_inside_run":
        output = run / "merged"
    elif mutation == "symlink":
        (first / "linked-readme.md").symlink_to("README.md")
        _seal_shard(first, 0, plan_sha)
    _assert_merge_refused(run, output, capsys, reason)


def test_merge_refuses_wrong_raw_controller_identity(tmp_path, monkeypatch, capsys):
    run, first, plan_sha = _sealed_array(tmp_path, monkeypatch)
    raw = next(first.rglob("episodes.jsonl"))
    original = raw.read_text().splitlines()
    for fields, metadata, reason in (
        ({"algo": "orca"}, {"algorithm": "orca"}, "algorithm differs"),
        ({}, {"planner_kinematics": {"execution_mode": "adapter"}}, "command mode differs"),
    ):
        row = json.loads(original[0])
        row.update(fields)
        row["algorithm_metadata"].update(metadata)
        raw.write_text("\n".join([json.dumps(row), *original[1:]]) + "\n")
        _seal_shard(first, 0, plan_sha)
        _assert_merge_refused(run, tmp_path / "merged", capsys, reason)


@pytest.mark.parametrize(
    ("scenario", "algorithm", "mode", "error"),
    [
        ("classic_bottleneck_low", "hybrid_rule_local_planner", "adapter", None),
        ("classic_bottleneck_low", "hybrid_rule_local_planner", "native", "command mode differs"),
        ("francis2023_leave_group", "orca", "adapter", None),
        ("francis2023_leave_group", "hybrid_rule_local_planner", "adapter", "algorithm differs"),
    ],
)
def test_adaptive_arm_checks_resolved_algorithm_and_mode(
    tmp_path, scenario, algorithm, mode, error
):
    """The reviewed bottleneck-yield arm keeps its adapter and switches to ORCA for leave-group."""
    arm = "scenario_adaptive_hybrid_orca_v2_bottleneck_yield_v4"
    source = "373dbfde4f39667cf9e8732dabe7df5118bdeab1"
    seeds = (1001,)
    part = _suite(tmp_path, "adaptive", "main", scenario, seeds=seeds, workers=1, source_sha=source)
    original = next(part.rglob("episodes.jsonl"))
    raw = original.parent.with_name(f"{arm}__differential_drive") / original.name
    original.parent.rename(raw.parent)
    summary = part / "episodes_main.jsonl"
    row = json.loads(summary.read_text())
    row.update(arm=arm, source_file=f"runs/{raw.parent.name}/{raw.name}")
    if scenario == "classic_bottleneck_low" and mode == "adapter":
        fixture = (
            Path(__file__).resolve().parents[1]
            / f"analysis/fixtures/behaviour_receipt_baseline_31302/{raw.parent.name}.jsonl"
        )
        raw.write_bytes(fixture.read_bytes())
        episode = json.loads(raw.read_text())
        row.update(
            success=producer._row_success(episode), collisions=producer._row_collisions(episode)
        )
    else:
        episode = json.loads(raw.read_text())
        episode["algo"] = algorithm
        episode["algorithm_metadata"]["planner_kinematics"]["execution_mode"] = mode
        _write_json(raw, episode)
    _write_json(summary, row)
    shard = array.Shard("main", arm, {scenario: scenario})
    scope = array._read_scope()
    if error is None:
        assert array._verified_rows(part, source, shard, seeds, scope, workers=1) == [row]
    else:
        with pytest.raises(ValueError, match=error):
            array._verified_rows(part, source, shard, seeds, scope, workers=1)


def test_existing_sweep_refuses_wrong_claimed_array_job(tmp_path, monkeypatch):
    run, _, _ = _sealed_array(tmp_path, monkeypatch)
    merged = tmp_path / "merged"
    assert array.main(["merge", "--run-dir", str(run), "--output-dir", str(merged)]) == 0
    before = set(tmp_path.rglob("*"))
    digest = _artifact_digest(merged)

    with pytest.raises(ValueError, match="claimed job ID differs"):
        producer._existing_sweep(
            "a" * 40,
            merged,
            artifact_uri=producer.PLACEHOLDER_EVIDENCE_URI,
            artifact_sha256=digest,
            job_id="999",
        )

    assert set(tmp_path.rglob("*")) == before
    assert _artifact_digest(merged) == digest


def test_submit_full_sweeps_refuses_partial_matrix(tmp_path, monkeypatch):
    source = "a" * 40
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    work_dir = tmp_path / "sweeps"

    def stub_submit(_checkout, _source, run):
        run.mkdir(parents=True)
        submission = {"array_job_id": "42"}
        _write_json(run / "submission.json", submission)
        return submission

    monkeypatch.setattr(array, "submit", stub_submit)
    args = producer._parse_args(
        [
            "--head-sha",
            source,
            "--receipt-id",
            "123",
            "--mode",
            "sbatch",
            "--submit-only",
            "--head-checkout",
            str(checkout),
            "--baseline-checkout",
            str(checkout),
            "--arms",
            "goal",
        ]
    )
    with pytest.raises(ValueError, match="full v2 gate matrix"):
        producer._submit_full_sweeps(args, work_dir, source)
    assert not work_dir.exists()


def _mutate_rows(shard, mutation):
    summary = shard / "episodes_main.jsonl"
    raw = next(shard.rglob("episodes.jsonl"))
    path = summary if mutation in {"duplicate_summary", "wrong_scenario"} else raw
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if mutation == "duplicate_summary":
        rows.append(rows[0])
        meta_path = shard / "execution_main.json"
        meta = json.loads(meta_path.read_text())
        for field in ("expected_slots", "written_rows", "total_episodes"):
            meta[field] = len(rows)
        _write_json(meta_path, meta)
    elif mutation == "duplicate_raw":
        rows[-1] = rows[0]
    elif mutation == "wrong_scenario":
        rows[0]["scenario"] = "a-different-map"
    elif mutation == "wrong_source":
        rows[0]["git_hash"] = "b" * 40
    else:
        rows[0][mutation] = True
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def test_submit_preflights_before_array(tmp_path, monkeypatch):
    run, _, _ = _array(tmp_path, monkeypatch)
    shutil.rmtree(run)
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    submissions = tmp_path / "submissions"
    sbatch = tmp_path / "sbatch"
    sbatch.write_text(
        "#!/bin/sh\n"
        f'printf "%s\\n" "$*" >> "{submissions}"\n'
        'case "$*" in *--array=*) printf "42\\n";; *) printf "41\\n";; esac\n'
    )
    sbatch.chmod(0o755)
    monkeypatch.setattr(
        array,
        "_discover_scenarios",
        lambda *args: {"main": {"open": "open"}, "width": {"door": "door"}},
    )
    submit = [
        "submit",
        "--run-dir",
        str(run),
        "--checkout",
        str(checkout),
        "--source-sha",
        "a" * 40,
    ]
    assert array.main(submit) == 0
    preflight, shards = submissions.read_text().splitlines()
    assert "--cpus-per-task=2" in preflight
    assert "--cpus-per-task=40" in shards
    assert "--time=04:00:00" in shards
    assert "--dependency=afterok:41" in shards
    assert "--array=0-1%6" in shards
    assert "--nice" not in preflight + shards
    assert json.loads((run / "submission.json").read_text()) == {
        "array_job_id": "42",
        "preflight_job_id": "41",
    }


def test_array_task_pins_native_threads_and_preserves_sweep_arguments(tmp_path, monkeypatch, capfd):
    """Run the tooling sweep against the source checkout with one native thread per worker."""
    checkout = tmp_path / "source checkout"
    git = _git_repo(checkout)
    git("commit", "--allow-empty", "-m", "Fixture source")
    source = git("rev-parse", "HEAD")
    run, _, _ = _array(tmp_path, monkeypatch, source_sha=source)
    monkeypatch.setattr(producer, "DEFAULT_SEEDS", (1001, 1002))
    monkeypatch.setenv("SLURM_ARRAY_TASK_ID", "0")
    monkeypatch.setenv("SLURM_ARRAY_JOB_ID", "42")
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "40")

    thread_settings = (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "TORCH_NUM_THREADS",
        "TORCH_NUM_INTEROP_THREADS",
        "NUMEXPR_NUM_THREADS",
        "BLIS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    )
    for name in thread_settings:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("MKL_NUM_THREADS", "2")

    launcher = checkout / ".venv/bin/python"
    launcher.parent.mkdir(parents=True)
    launcher.write_text(
        '#!/bin/sh\nprintf "%s\\n" "$@"\nprintf "%s\\n" '
        + " ".join(f'"${{{name}-}}"' for name in thread_settings)
        + "\n"
    )
    launcher.chmod(0o755)
    capfd.readouterr()

    task = [
        "task",
        "--run-dir",
        str(run),
        "--checkout",
        str(checkout),
        "--preflight-job-id",
        "41",
    ]
    assert array.main(task) == 0

    output = capfd.readouterr().err.splitlines()
    assert output[: -len(thread_settings)] == [
        str(sweep.REPO_ROOT / "scripts/validation/run_empty_world_sweep.py"),
        "--source-checkout",
        str(checkout),
        "--head-sha",
        source,
        "--suite",
        "main",
        "--seeds",
        "1001",
        "1002",
        "--workers",
        "40",
        "--output-dir",
        str(run / "shards/0"),
        "--arms",
        "goal",
        "--scenarios",
        "open",
    ]
    effective_threads = output[-len(thread_settings) :]
    assert dict(zip(thread_settings, effective_threads, strict=True)) == dict.fromkeys(
        thread_settings, "1"
    )


@pytest.mark.parametrize("change", ["clock", "command", "counter"])
def test_preflight_compares_controller_traces_at_two_worker_counts(
    tmp_path,
    monkeypatch,
    capsys,
    change,
):
    run, _, _ = _array(tmp_path, monkeypatch)
    (run / "preflight.json").unlink()
    seen = []

    def fixture_sweep(_checkout, _source, out, seeds, *, workers, shard):
        seen.append((workers, shard.suite, sorted(shard.scenarios), seeds))
        out.parent.mkdir(parents=True, exist_ok=True)
        _suite(
            out.parent,
            out.name,
            shard.suite,
            next(iter(shard.scenarios)),
            seeds=seeds,
            workers=workers,
        )
        raw = next(out.rglob("episodes.jsonl"))
        records = [json.loads(line) for line in raw.read_text().splitlines()]
        for row in records:
            row["wall_time_sec"] = workers / 3
            row["planner_decision_step_durations_ns"] = [workers * 1000]
            row["planner_decision_cpu_step_durations_ns"] = [workers * 800]
            row["planner_decision_timing"] = {"mean_ms": workers / 1000}
        if workers == 2 and change == "command":
            trace = records[0]["algorithm_metadata"]["simulation_step_trace"]
            trace["steps"][0]["planner"]["selected_action"]["linear_velocity"] = 2.0
        if workers == 2 and change == "counter":
            records[0]["algorithm_metadata"]["kinematics_feasibility"] = {"commands_evaluated": 2}
        raw.write_text("".join(json.dumps(row) + "\n" for row in records))

    monkeypatch.setattr(array, "_run_sweep", fixture_sweep)
    monkeypatch.setenv("SLURM_JOB_ID", "41")
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "2")
    command = ["preflight", "--run-dir", str(run), "--checkout", str(tmp_path)]
    if change != "clock":
        with pytest.raises(SystemExit) as exc:
            array.main(command)
        assert exc.value.code == 1
        assert "parallel determinism preflight differs" in capsys.readouterr().err
        assert not (run / "preflight.json").exists()
    else:
        assert array.main(command) == 0
        assert json.loads((run / "preflight.json").read_text())["job_id"] == "41"
    assert [entry[0] for entry in seen] == [1, 1, 2, 2]
    assert [entry[1:] for entry in seen[:2]] == [entry[1:] for entry in seen[2:]]


def test_task_requires_its_preflight_proof(tmp_path, monkeypatch, capsys):
    run, _, _ = _array(tmp_path, monkeypatch)
    (run / "preflight.json").unlink()
    monkeypatch.setenv("SLURM_ARRAY_JOB_ID", "42")
    monkeypatch.setenv("SLURM_ARRAY_TASK_ID", "0")
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "40")
    with pytest.raises(SystemExit) as exc:
        array.main(
            [
                "task",
                "--run-dir",
                str(run),
                "--checkout",
                str(tmp_path),
                "--preflight-job-id",
                "41",
            ]
        )
    assert exc.value.code == 1
    assert "preflight.json" in capsys.readouterr().err
    assert not list((run / "shards").iterdir())


def _retained_composite(*, with_trace_gaps=False):
    fixtures = Path(__file__).with_name("fixtures")
    if with_trace_gaps:
        retained = json.loads((fixtures / "guarded_ppo_composite.json").read_text())
    else:
        # A complete episode from the frozen writer, with local metadata removed.
        with gzip.open(
            fixtures / "guarded_ppo_composite_contiguous.json.gz", "rt", encoding="utf-8"
        ) as stream:
            retained = json.load(stream)
    declaration = {
        "schema_version": "guarded-ppo-composition.v1",
        "shield": "GuardedPPOAdapter",
        "fallback_controller": "RiskDWAPlannerAdapter",
        "model_id": "ppo_expert_br06_v3_15m_all_maps_randomized_20260304T075200",
        "checkpoint_sha256": "8367af109a27e8879ced0c8913f6eff26df7ec59c31ea88f9a297bb2c141eb09",
    }
    return retained["row"], retained["manifest"], declaration


def _composite_suite(out, label, suite, scenario, rows, manifest, *, workers):
    seeds = tuple(row["seed"] for row in rows)
    source_sha = rows[0]["git_hash"]
    part = _suite(out, label, suite, scenario, seeds=seeds, workers=workers, source_sha=source_sha)
    campaign = part / "campaigns" / f"empty_world_{suite}"
    old_raw = next(campaign.rglob("episodes.jsonl"))
    raw_path = old_raw.parent.with_name("guarded_ppo__differential_drive") / old_raw.name
    old_raw.parent.rename(raw_path.parent)
    raw_path.write_text(
        "".join(json.dumps({**row, "scenario_id": scenario}) + "\n" for row in rows)
    )
    summary_path = part / f"episodes_{suite}.jsonl"
    summaries = [json.loads(line) for line in summary_path.read_text().splitlines()]
    for summary in summaries:
        summary.update(arm="guarded_ppo", source_file=raw_path.relative_to(campaign).as_posix())
    summary_path.write_text("".join(json.dumps(row) + "\n" for row in summaries))
    _write_json(campaign / "campaign_manifest.json", manifest)
    return part


def _composite_scope(declaration):
    arm = "guarded_ppo"
    return {
        "arms": [arm],
        "maps": ["open", "door"],
        "arm_algorithms": {arm: arm},
        "composite_planners": {arm: declaration},
    }


def test_merge_reports_null_checkpoint_reference_as_validation_error(tmp_path, monkeypatch, capsys):
    """Malformed checkpoint reference entries must produce an ordinary CLI error."""
    raw, manifest, declaration = _retained_composite()
    manifest["planners"][0]["checkpoint_provenance"]["references"] = [None]
    seed = raw["seed"]
    source_sha = raw["git_hash"]
    monkeypatch.setattr(producer, "DEFAULT_SEEDS", (seed,))
    scope = _composite_scope(declaration)
    run, _, plan_sha = _array(tmp_path, monkeypatch, source_sha=source_sha, scope=scope)
    for index, (suite, scenario) in enumerate((("main", "open"), ("width", "door"))):
        part = _composite_suite(
            run / "shards", str(index), suite, scenario, [raw], manifest, workers=array.WORKERS
        )
        _seal_shard(part, index, plan_sha)

    _assert_merge_refused(
        run, tmp_path / "merged", capsys, "composite checkpoint hash is missing or contradictory"
    )


@pytest.mark.parametrize("clearance_change", [False, True], ids=["wall_time_only", "clearance"])
def test_composite_preflight_compares_shield_diagnostics(tmp_path, monkeypatch, clearance_change):
    retained, _, declaration = _retained_composite()
    scope = _composite_scope(declaration)
    monkeypatch.setattr(producer, "DEFAULT_SEEDS", (retained["seed"],))
    run, _, _ = _array(tmp_path, monkeypatch, source_sha=retained["git_hash"], scope=scope)
    (run / "preflight.json").unlink()

    def fixture_sweep(_checkout, _source, out, _seeds, *, workers, shard, scope):
        raw, manifest, _ = _retained_composite()
        raw["scenario_params"] = {"algo_config_hash": "a" * 16}
        guard = raw["algorithm_metadata"]["planner_decision_trace"]["steps"][_RISK_DWA_STEP][
            "safety_guard"
        ]
        if workers == 2:
            guard.update(total_runtime=0.25, finished_at_utc="2026-01-01T00:00:00Z")
            if clearance_change:
                guard["selected_evaluation"]["min_obs_clear"] += 0.1
        out.parent.mkdir(parents=True, exist_ok=True)
        _composite_suite(
            out.parent,
            out.name,
            shard.suite,
            next(iter(shard.scenarios)),
            [raw],
            manifest,
            workers=workers,
        )

    monkeypatch.setattr(array, "_run_planned_shard", fixture_sweep)
    monkeypatch.setenv("SLURM_JOB_ID", "41")
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "2")
    if clearance_change:
        with pytest.raises(ValueError, match="parallel determinism preflight differs"):
            array._preflight(tmp_path, run)
        assert not (run / "preflight.json").exists()
    else:
        array._preflight(tmp_path, run)
        assert (run / "preflight.json").is_file()


@pytest.mark.parametrize(
    ("workers", "legacy_source", "counter_multiplier", "accepted"),
    [
        pytest.param(1, True, 1, False, id="legacy_wrong_delta"),
        pytest.param(1, True, 2, True, id="legacy_serial_delta"),
        pytest.param(1, False, 2, False, id="serial_overcount"),
        pytest.param(1, False, 1, True, id="serial_local"),
        pytest.param(2, True, 2, False, id="parallel_overcount"),
        pytest.param(2, True, 1, True, id="parallel_local"),
    ],
)
def test_composite_requires_episode_recording_counts(
    tmp_path, workers, legacy_source, counter_multiplier, accepted
):
    first, manifest, declaration = _retained_composite()
    second, _, _ = _retained_composite()
    second["seed"] = first["seed"] + 1
    if not legacy_source:
        manifest["git"]["commit"] = "a" * 40
    for row in (first, second):
        row["git_hash"] = manifest["git"]["commit"]
        row["scenario_params"] = {"algo_config_hash": "a" * 16}
    impact = second["algorithm_metadata"]["adapter_impact"]
    for field in ("native_steps", "adapted_steps"):
        impact[field] *= counter_multiplier
    part = _composite_suite(
        tmp_path, "shard", "main", "open", [first, second], manifest, workers=workers
    )
    shard = array.Shard("main", "guarded_ppo", {"open": "open"})
    seeds = (first["seed"], second["seed"])
    scope = _composite_scope(declaration)

    if accepted:
        rows = array._verified_rows(part, first["git_hash"], shard, seeds, scope, workers=workers)
        assert [row["seed"] for row in rows] == list(seeds)
    else:
        with pytest.raises(ValueError, match="composite recording counters"):
            array._verified_rows(part, first["git_hash"], shard, seeds, scope, workers=workers)


_CHECKPOINT = "row.algorithm_metadata.planner_runtime.checkpoint_provenance"
_MANIFEST = "manifest.planners.0.checkpoint_provenance"
_META = "row.algorithm_metadata"
_DECISIONS = f"{_META}.planner_decision_trace.steps"
_SIM_STEPS = f"{_META}.simulation_step_trace.steps"
_RISK_DWA_STEP = 8
_STOP_STEP = 191
_GUARD = f"{_DECISIONS}.{_RISK_DWA_STEP}.safety_guard"
_DELETE = object()


@pytest.mark.parametrize(
    ("path", "replacement", "error"),
    [
        pytest.param("row.algo", "risk_dwa", "algorithm differs", id="substitute"),
        pytest.param(
            f"{_CHECKPOINT}.fallback_triggered",
            True,
            "checkpoint did not load cleanly",
            id="fallback",
        ),
        pytest.param(
            f"{_CHECKPOINT}.load_succeeded",
            False,
            "checkpoint did not load cleanly",
            id="load_failed",
        ),
        pytest.param(
            f"{_MANIFEST}.references", _DELETE, "checkpoint hash", id="missing_checkpoint"
        ),
        pytest.param(
            f"{_CHECKPOINT}.checkpoint_sha256",
            "0" * 64,
            "checkpoint hash",
            id="checkpoint_mismatch",
        ),
        pytest.param(
            f"{_META}.safety_shield_contract", _DELETE, "shield identity", id="missing_shield"
        ),
        pytest.param(
            f"{_GUARD}.fallback_controller_state.policy",
            "ORCAPlannerAdapter",
            "component identity",
            id="wrong_controller",
        ),
        pytest.param(
            f"{_GUARD}.override_applied", False, "composite override assertion", id="wrong_override"
        ),
        pytest.param(
            f"{_GUARD}.fallback_controller_state.action_adaptation.hard_guard_authoritative",
            False,
            "composite action adaptation",
            id="wrong_guard_authority",
        ),
        pytest.param(
            f"{_META}.simulation_step_trace.reset.robot.angular_velocity",
            _DELETE,
            "composite reset yaw rate",
            id="missing_reset_yaw_rate",
        ),
        pytest.param(f"{_META}.adapter_impact.requested", False, "recording", id="recording_off"),
        pytest.param(f"{_DECISIONS}.2", _DELETE, "incomplete composite trace", id="incomplete"),
        pytest.param(f"{_SIM_STEPS}.0.time_s", 0.0, "composite trace time", id="wrong_start"),
        pytest.param(f"{_SIM_STEPS}.1.time_s", _DELETE, "composite trace time", id="missing_time"),
        pytest.param(f"{_SIM_STEPS}.1.time_s", 999.0, "composite trace time", id="wrong_time"),
        pytest.param(
            f"{_SIM_STEPS}.1.time_s", float("nan"), "composite trace time", id="nonfinite_time"
        ),
        pytest.param(
            f"{_SIM_STEPS}.1.robot.velocity",
            _DELETE,
            "composite trace velocity",
            id="missing_velocity",
        ),
        pytest.param(
            f"{_META}.simulation_step_trace.steps.1.planner.applied_environment_action.linear_velocity",
            0.0,
            "applied command",
            id="contradictory_command",
        ),
        pytest.param(
            f"{_DECISIONS}.{_STOP_STEP}.safety_guard.hard_constraint_violation",
            True,
            "component decision",
            id="unsafe_stop",
        ),
        pytest.param(
            f"{_DECISIONS}.0.safety_guard.fallback_used", True, "runtime fault", id="step_fallback"
        ),
        pytest.param(
            f"{_META}.shield_stats.last_decision.fallback_controller_state.policy",
            "ORCAPlannerAdapter",
            "contradictory final",
            id="contradictory_snapshot",
        ),
    ],
)
def test_composite_raw_refusals(path, replacement, error):
    raw, manifest, declaration = _retained_composite()
    *parents, field = [int(key) if key.isdigit() else key for key in path.split(".")]
    target: Any = {"row": raw, "manifest": manifest}
    for key in parents:
        target = target[key]
    if replacement is _DELETE:
        del target[field]
    else:
        target[field] = replacement
    with pytest.raises(ValueError, match=error):
        _validate_retained_composite(raw, manifest, declaration)


def _validate_retained_composite(raw, manifest, declaration):
    return array._validate_raw(
        raw,
        {**raw, "execution_status": "written"},
        raw["git_hash"],
        "guarded_ppo",
        "composite",
        composition=declaration,
        manifest=manifest,
    )


def test_composite_rejects_recomputed_acceleration_from_wrong_reset_yaw_rate():
    raw, manifest, declaration = _retained_composite()
    trace = raw["algorithm_metadata"]["simulation_step_trace"]
    planner = trace["steps"][0]["planner"]
    # Keep the conversion arithmetic consistent while contradicting the reset record.
    yaw_rate = trace["reset"]["robot"]["angular_velocity"] + 0.25
    planner["action_conversion"]["pre_step_speed"]["angular_velocity"] = yaw_rate
    planner["applied_environment_action"]["angular_velocity"] = (
        planner["selected_action"]["angular_velocity"] - yaw_rate
    ) / trace["dt"]

    with pytest.raises(ValueError, match="composite reset yaw rate"):
        _validate_retained_composite(raw, manifest, declaration)


@pytest.mark.parametrize(
    ("index", "component", "forged_speed", "error"),
    [
        (0, "linear_velocity", 0.25, "composite reset linear speed"),
        (1, "angular_velocity", 0.35, "composite pre-step speed at step 1"),
    ],
    ids=["reset_linear", "later_yaw"],
)
def test_composite_rejects_speed_inconsistent_with_simulator(index, component, forged_speed, error):
    raw, manifest, declaration = _retained_composite()
    trace = raw["algorithm_metadata"]["simulation_step_trace"]
    planner = trace["steps"][index]["planner"]
    planner["action_conversion"]["pre_step_speed"][component] = forged_speed
    planner["applied_environment_action"][component] = (
        planner["selected_action"][component] - forged_speed
    ) / trace["dt"]

    with pytest.raises(ValueError, match=error):
        _validate_retained_composite(raw, manifest, declaration)


def test_composite_rejects_renumbered_trace_gaps():
    raw, manifest, declaration = _retained_composite(with_trace_gaps=True)
    with pytest.raises(ValueError, match="composite trace time"):
        _validate_retained_composite(raw, manifest, declaration)


def test_composite_rejects_sparse_positions_under_rewritten_clock():
    raw, manifest, declaration = _retained_composite(with_trace_gaps=True)
    trace = raw["algorithm_metadata"]["simulation_step_trace"]
    for index, step in enumerate(trace["steps"], start=1):
        step["time_s"] = index * trace["dt"]
    with pytest.raises(ValueError, match="composite trace velocity at step 1"):
        _validate_retained_composite(raw, manifest, declaration)


@pytest.mark.parametrize("repair_velocity", [False, True], ids=["retimed", "velocity_repaired"])
def test_composite_rejects_deleted_step_after_renumbering_and_retiming(repair_velocity):
    raw, manifest, declaration = _retained_composite()
    metadata = raw["algorithm_metadata"]
    decisions = metadata["planner_decision_trace"]["steps"]
    simulation = metadata["simulation_step_trace"]
    steps = simulation["steps"]
    assert decisions[_RISK_DWA_STEP]["selected_source"] == "fallback_safe"
    del decisions[_RISK_DWA_STEP], steps[_RISK_DWA_STEP]
    raw["steps"] -= 1
    for index, (decision, step) in enumerate(zip(decisions, steps, strict=True)):
        decision["step"] = step["step"] = index
        step["time_s"] = (index + 1) * simulation["dt"]

    error = f"composite trace velocity at step {_RISK_DWA_STEP}"
    if repair_velocity:
        previous = steps[_RISK_DWA_STEP - 1]["robot"]["position"]
        robot = steps[_RISK_DWA_STEP]["robot"]
        robot["velocity"] = [
            (current - before) / simulation["dt"]
            for current, before in zip(robot["position"], previous, strict=True)
        ]
        error = f"composite pre-step speed at step {_RISK_DWA_STEP}"

    with pytest.raises(ValueError, match=error):
        _validate_retained_composite(raw, manifest, declaration)


def test_retained_composite_accepts_policy_controller_and_stop():
    raw, manifest, declaration = _retained_composite()
    evidence = _validate_retained_composite(raw, manifest, declaration)
    assert evidence["execution_mode"] == "composite"
    assert evidence["composition"]["decisions"] == {
        "ppo_clear": 132,
        "ppo_safe": 0,
        "fallback_safe": 108,
        "stop": 1,
    }
    assert evidence["composition"]["trace_sha256"] == (
        "bce142b515a79ac9a7ae251732a3a96219eeaa20d11e5a8df9d1b08eaaeefc4e"
    )


def _set_final_guard_snapshots(metadata, guard):
    # Keep both final snapshots in agreement so the per-step check must catch
    # the contradiction, even when it is repeated in the snapshots.
    for snapshot in (metadata["planner_runtime"], metadata["shield_stats"]):
        snapshot["last_decision"] = guard


def _relabel_composite_step(raw, index, label, *, safe, violation):
    metadata = raw["algorithm_metadata"]
    decision = metadata["planner_decision_trace"]["steps"][index]
    guard = decision["safety_guard"]
    for counts in (metadata["guard_stats"], metadata["shield_stats"]["decision_counts"]):
        counts[decision["selected_source"]] -= 1
        counts[label] = counts.get(label, 0) + 1
    decision["selected_source"] = guard["decision_label"] = label
    guard["selected_evaluation"]["safe"] = safe
    guard["hard_constraint_violation"] = violation
    return guard


@pytest.mark.parametrize("violation", [True, False])
@pytest.mark.parametrize(
    ("index", "label"),
    [(_RISK_DWA_STEP, "fallback_best_effort"), (_STOP_STEP, "stop_best_effort")],
)
def test_composite_admits_and_counts_best_effort(index, label, violation):
    raw, manifest, declaration = _retained_composite()
    _relabel_composite_step(raw, index, label, safe=False, violation=violation)

    evidence = _validate_retained_composite(raw, manifest, declaration)

    counts = evidence["composition"]["decisions"]
    assert counts[label] == 1
    assert counts["fallback_safe"] == (107 if label == "fallback_best_effort" else 108)
    assert counts["stop"] == (0 if label == "stop_best_effort" else 1)
    assert sum(counts.values()) == raw["steps"]


@pytest.mark.parametrize(
    ("label", "safe"),
    [("fallback_safe", False), ("fallback_best_effort", True), ("unknown", True)],
)
def test_composite_rejects_invalid_decision_safety_or_label(label, safe):
    raw, manifest, declaration = _retained_composite()
    _relabel_composite_step(raw, _RISK_DWA_STEP, label, safe=safe, violation=False)

    with pytest.raises(ValueError, match="invalid composite component decision"):
        _validate_retained_composite(raw, manifest, declaration)


@pytest.mark.parametrize(
    ("index", "policy", "error"),
    [
        (_STOP_STEP, "RiskDWAPlannerAdapter", "component identity"),
        (_RISK_DWA_STEP, "stop", "component command"),
    ],
)
def test_composite_best_effort_stop_requires_stop_controller_and_command(index, policy, error):
    raw, manifest, declaration = _retained_composite()
    guard = _relabel_composite_step(raw, index, "stop_best_effort", safe=False, violation=True)
    guard["fallback_controller_state"]["policy"] = policy

    with pytest.raises(ValueError, match=error):
        _validate_retained_composite(raw, manifest, declaration)


def test_paired_receipt_reports_best_effort_per_run(tmp_path, monkeypatch, capsys):
    git = _git_repo(tmp_path)
    git("commit", "--allow-empty", "-m", "Fixture baseline")
    git("tag", "0.0.8")
    baseline_sha = git("rev-parse", "HEAD")
    git("commit", "--allow-empty", "-m", "Fixture candidate")
    candidate_sha = git("rev-parse", "HEAD")
    raw, _, declaration = _retained_composite()
    seeds = (raw["seed"], raw["seed"] + 1)
    monkeypatch.setattr(producer, "ROOT", tmp_path)
    monkeypatch.setattr(producer, "DEFAULT_SEEDS", seeds)
    scope_path = tmp_path / "scope.json"
    scope = {
        **_composite_scope(declaration),
        "maps": ["open"],
        "vehicle_id": "fixture",
        "exceptions": [],
    }
    _write_json(scope_path, scope)

    def sweep(side, source, decisions_by_episode):
        rows = []
        for seed, decisions in zip(seeds, decisions_by_episode, strict=True):
            row, manifest, _ = _retained_composite()
            row.update(seed=seed, git_hash=source)
            manifest["git"]["commit"] = source
            for index, label in decisions:
                _relabel_composite_step(row, index, label, safe=False, violation=True)
            rows.append(row)
        return _composite_suite(tmp_path, side, "main", "open", rows, manifest, workers=2)

    fallback = (_RISK_DWA_STEP, "fallback_best_effort")
    stop = (_STOP_STEP, "stop_best_effort")
    baseline = sweep("baseline", baseline_sha, [(fallback, stop), ()])
    candidate = sweep(
        "candidate", candidate_sha, [(fallback,), (fallback, (_RISK_DWA_STEP + 1, fallback[1]))]
    )

    assert (
        producer.main(
            [
                "--head-sha",
                candidate_sha,
                "--baseline",
                "0.0.8",
                "--receipt-id",
                "fixture",
                "--scope-path",
                str(scope_path),
                "--head-sweep-dir",
                str(candidate),
                "--baseline-sweep-dir",
                str(baseline),
            ]
        )
        == 0
    )
    output = capsys.readouterr().out
    assert (
        "| Run | Episodes with a best-effort decision | `fallback_best_effort` | `stop_best_effort` |"
        in output
    )
    assert "| Baseline | 1 | 1 | 1 |" in output
    assert "| Candidate | 2 | 3 | 0 |" in output
    header = json.loads(output.split("\n", 1)[1].split("-->", 1)[0])
    git("add", header["rows_artifact"]["path"])
    git("commit", "-m", "Fixture receipt")
    monkeypatch.setattr(gate, "ROOT", tmp_path)
    head = git("rev-parse", "HEAD")
    header.update(head_sha=head)
    header["refute_review"].update(head_sha=head, verdict="accepted")
    receipt = gate.load_receipt(header, head)
    first, second = receipt["rows"]
    assert first["baseline_composition"]["decisions"]["stop_best_effort"] == 1
    assert second["composition"]["decisions"]["fallback_best_effort"] == 2


def test_composite_rejects_success_after_removing_the_terminal_sample():
    raw, manifest, declaration = _retained_composite()
    metadata = raw["algorithm_metadata"]
    decisions = metadata["planner_decision_trace"]["steps"]
    steps = metadata["simulation_step_trace"]["steps"]
    assert raw["outcome"]["route_complete"] and steps[-1]["rl"]["terminated"]
    decisions.pop()
    steps.pop()
    raw["steps"] -= 1
    _set_final_guard_snapshots(metadata, decisions[-1]["safety_guard"])

    with pytest.raises(ValueError, match="composite episode completion"):
        _validate_retained_composite(raw, manifest, declaration)


def test_composite_rejects_samples_after_terminal_flag():
    raw, manifest, declaration = _retained_composite()
    steps = raw["algorithm_metadata"]["simulation_step_trace"]["steps"]
    steps[-2]["rl"]["terminated"] = True

    with pytest.raises(ValueError, match="composite episode completion"):
        _validate_retained_composite(raw, manifest, declaration)


def test_composite_accepts_runner_budget_without_simulator_terminal_flag():
    raw, manifest, declaration = _retained_composite()
    raw["termination_reason"] = "max_steps"
    raw["effective_budget_steps"] = raw["steps"]
    raw["outcome"].update(route_complete=False, timeout_event=True)
    steps = raw["algorithm_metadata"]["simulation_step_trace"]["steps"]
    steps[-1]["rl"]["terminated"] = False

    assert _validate_retained_composite(raw, manifest, declaration)["execution_mode"] == "composite"

    raw["effective_budget_steps"] += 1
    with pytest.raises(ValueError, match="composite episode completion"):
        _validate_retained_composite(raw, manifest, declaration)


@pytest.mark.parametrize(
    ("index", "label"),
    [
        (0, "ppo_clear"),
        (0, "ppo_safe"),
        (_RISK_DWA_STEP, "fallback_safe"),
        (_STOP_STEP, "stop_safe"),
        (-1, "ppo_clear"),
    ],
)
@pytest.mark.parametrize(
    ("field", "replacement"),
    [
        ("raw_policy_action", [0.0, 0.0]),
        ("adapted_action", [0.25, 0.125]),
        ("mode", "prior_residual"),
    ],
    ids=["raw-policy-action", "adapted-action", "adaptation-mode"],
)
def test_composite_rejects_contradictory_action_adaptation(index, label, field, replacement):
    raw, manifest, declaration = _retained_composite()
    metadata = raw["algorithm_metadata"]
    decisions = metadata["planner_decision_trace"]["steps"]
    decision = decisions[index]
    decision["selected_source"] = label
    guard = decision["safety_guard"]
    guard["decision_label"] = label
    guard["fallback_controller_state"]["action_adaptation"][field] = replacement
    if index == -1:
        _set_final_guard_snapshots(metadata, guard)

    with pytest.raises(ValueError, match="composite action adaptation"):
        _validate_retained_composite(raw, manifest, declaration)


def test_composite_accepts_direct_adaptation_for_near_equal_stop():
    raw, manifest, declaration = _retained_composite()
    metadata = raw["algorithm_metadata"]
    decision = metadata["planner_decision_trace"]["steps"][_STOP_STEP]
    guard = decision["safety_guard"]
    # The frozen writer keeps direct adaptation when the proposal is within
    # its comparison tolerance of the selected stop, even if they differ.
    decision["proposed_command"] = [1e-9, 0.0]
    guard["proposed_action"] = [1e-9, 0.0]
    guard["override_applied"] = False
    guard["fallback_controller_state"]["action_adaptation"].update(
        mode="direct_policy_command",
        raw_policy_action=[1e-9, 0.0],
        adapted_action=[1e-9, 0.0],
    )
    evidence = _validate_retained_composite(raw, manifest, declaration)
    assert evidence["composition"]["decisions"]["stop"] == 1


def test_paired_assembly_requires_baseline_component_evidence(monkeypatch):
    raw, manifest, declaration = _retained_composite()
    evidence = _validate_retained_composite(raw, manifest, declaration)
    key = ("guarded_ppo", raw["scenario_id"], raw["seed"])
    monkeypatch.setattr(producer, "DEFAULT_SEEDS", (key[2],))
    scope = {
        "arms": [key[0]],
        "maps": [key[1]],
        "composite_planners": {key[0]: declaration},
    }
    projected = {"success": True, "collisions": 0, "evidence": evidence}
    baseline_evidence = dict(evidence)
    head, baseline = {key: projected}, {key: {**projected, "evidence": baseline_evidence}}
    options = {
        "classification_class": "defect",
        "evidence_base_uri": "https://example.org/rows",
        "projected": True,
    }
    rows, classifications, totals = producer.build_rows_and_classifications(
        head, baseline, scope, **options
    )
    assert rows[0]["composition"] == rows[0]["baseline_composition"] == evidence["composition"]
    assert classifications == [] and totals["episodes"] == 1
    del baseline_evidence["composition"]
    with pytest.raises(ValueError, match="missing eligible paired composite evidence"):
        producer.build_rows_and_classifications(head, baseline, scope, **options)
