"""Exercise receipt array collection through the CLI and the one-job producer."""

import hashlib
import json
import os
import shutil
from pathlib import Path

import pytest

from scripts.ci import behaviour_receipt as gate
from scripts.ci import behaviour_receipt_array as array
from scripts.ci import make_behaviour_receipt as producer
from tests.validation.test_make_behaviour_receipt import _git_repo, _raw_row, _sweep_rows


def _write_json(path, value):
    path.write_text(json.dumps(value) + "\n")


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


def _array(tmp_path, monkeypatch, *, source_sha="a" * 40):
    scope = {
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

    def stub_submit(_checkout, _source, run, *, receipt_id=None):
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
    """Launch the planned shard with its exact sweep arguments and one native thread per worker."""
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
        "scripts/validation/run_empty_world_sweep.py",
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


@pytest.mark.parametrize("trace_change", [False, True])
def test_preflight_compares_controller_traces_at_two_worker_counts(
    tmp_path,
    monkeypatch,
    capsys,
    trace_change,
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
        if workers == 2 and trace_change:
            trace = records[0]["algorithm_metadata"]["simulation_step_trace"]
            trace["steps"][0]["planner"]["selected_action"]["linear_velocity"] = 2.0
        raw.write_text("".join(json.dumps(row) + "\n" for row in records))

    monkeypatch.setattr(array, "_run_sweep", fixture_sweep)
    monkeypatch.setenv("SLURM_JOB_ID", "41")
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "2")
    command = ["preflight", "--run-dir", str(run), "--checkout", str(tmp_path)]
    if trace_change:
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


@pytest.mark.parametrize(
    ("receipt_id", "mutation", "error"),
    [
        (10594, None, None),
        (None, None, "fallback, degraded or missing controller"),
        (123, None, "fallback, degraded or missing controller"),
        (10590, "source", "source SHA differs"),
        (10590, "trace", "missing controller"),
        (10590, "algorithm", "algorithm differs"),
        (10590, "outcome", "outcome differs"),
        (10590, "admitted_mixed", "fallback, degraded or missing controller"),
        (10590, "admitted_fallback", "fallback, degraded or missing controller"),
        (10590, "admitted_degraded", "fallback, degraded or missing controller"),
    ],
)
def test_array_exclusion_qualifies_diagnostics_only(tmp_path, receipt_id, mutation, error):
    scenario = "classic_bottleneck_low"
    source = "a" * 40
    seeds = (1001,)
    part = _suite(tmp_path, "part", "main", scenario, seeds=seeds, workers=1)
    summary = part / "episodes_main.jsonl"
    row = json.loads(summary.read_text())
    raw = part / "campaigns/empty_world_main" / row["source_file"]
    episode = json.loads(raw.read_text())
    arm = "social_force" if (mutation or "").startswith("admitted_") else "guarded_ppo"
    raw = raw.parent.rename(raw.parent.with_name(f"{arm}__differential_drive")) / raw.name
    row.update(arm=arm, source_file=f"runs/{arm}__differential_drive/episodes.jsonl")
    episode["algo"] = arm
    metadata = episode["algorithm_metadata"]
    metadata["planner_kinematics"]["execution_mode"] = "mixed"
    if mutation == "source":
        episode["git_hash"] = "b" * 40
    elif mutation == "trace":
        metadata["simulation_step_trace"]["steps"] = []
    elif mutation == "algorithm":
        episode["algo"] = "goal"
    elif mutation == "outcome":
        row["success"] = False
    elif mutation in {"admitted_fallback", "admitted_degraded"}:
        metadata["planner_kinematics"]["execution_mode"] = "native"
        episode[mutation.removeprefix("admitted_")] = True
    _write_json(raw, episode)
    _write_json(summary, row)
    shard = array.Shard("main", arm, {scenario: scenario})
    scope = array._read_scope()
    if error is None:
        assert array._verified_rows(
            part, source, shard, seeds, scope, workers=1, receipt_id=receipt_id
        ) == [row]
    else:
        with pytest.raises(ValueError, match=error):
            array._verified_rows(
                part, source, shard, seeds, scope, workers=1, receipt_id=receipt_id
            )
