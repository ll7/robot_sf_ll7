"""Guard CI shell wrappers against drift in shared script contracts.

Help-behaviour contract
-----------------------
Selected ``scripts/dev/*.sh`` helpers with --help / -h usage support must
handle both forms as cheap success paths: exit 0, print usage to stdout,
and return before sourcing common_setup.sh or invoking heavy dependencies
(uv, ruff, pytest, gh, etc.).

Covered scripts (13 total):
  pr_ready_check.sh, gh_comment.sh, gh_pr_merge.sh, run_worktree_shared_venv.sh,
  run_tests_parallel.sh, run_xdist_race_validation.sh, run_ci_local.sh, local_signoff.sh,
  ci_driver.sh, check_runtime_requirements.sh, check_carla_runtime.sh,
  bootstrap_worktree.sh

Also covered (in tests/dev/): ci_step_timer.sh

Excluded by policy (SLURM/training-oriented, not general-purpose helpers):
  auxme_partition_status.sh, sbatch_*.sh

Excluded (no usage/help support at all):
  ruff_fix_format.sh, check_changed_coverage.sh, check_docstring_todos_diff.sh,
  check_docstring_todos_ratchet.sh, check_docs_proof_consistency_diff.sh,
  common_setup.sh (sourced, not invoked directly)
"""

from __future__ import annotations

import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import tempfile
import time
import tomllib
from pathlib import Path

import pytest
import yaml

from scripts.dev import check_ci_needs as ci_manifest
from scripts.dev.check_ci_needs import (
    AGGREGATE_JOB,
    CI_PATHS_IGNORE_PATTERNS,
    REQUIRED_JOBS,
    required_check_identities,
)
from tests.support.environment_guards import configure_git_identity

pytestmark = pytest.mark.usefixtures("isolated_ci_wrapper_environment")

ROOT = Path(__file__).resolve().parents[1]
CI_DRIVER = ROOT / "scripts" / "dev" / "ci_driver.sh"
GH_COMMENT = ROOT / "scripts" / "dev" / "gh_comment.sh"
GH_PR_MERGE = ROOT / "scripts" / "dev" / "gh_pr_merge.sh"
PYPROJECT = ROOT / "pyproject.toml"
RUN_TESTS_PARALLEL = ROOT / "scripts" / "dev" / "run_tests_parallel.sh"
OPTIONAL_ALLOWLIST = ROOT / "tests" / "support" / "optional_test_allowlist.txt"
RUN_XDIST_RACE_VALIDATION = ROOT / "scripts" / "dev" / "run_xdist_race_validation.sh"
RUN_CI_LOCAL = ROOT / "scripts" / "dev" / "run_ci_local.sh"
LOCAL_SIGNOFF = ROOT / "scripts" / "dev" / "local_signoff.sh"
PR_READY_CHECK = ROOT / "scripts" / "dev" / "pr_ready_check.sh"
PR_BODY_CONTRACTS_WORKFLOW = ROOT / ".github" / "workflows" / "pr-contract-check.yml"
RUN_WORKTREE_SHARED_VENV = ROOT / "scripts" / "dev" / "run_worktree_shared_venv.sh"
COMMON_SETUP = ROOT / "scripts" / "dev" / "common_setup.sh"
RUFF_FIX_FORMAT = ROOT / "scripts" / "dev" / "ruff_fix_format.sh"
BOOTSTRAP_WORKTREE = ROOT / "scripts" / "dev" / "bootstrap_worktree.sh"
CHECK_RUNTIME_REQUIREMENTS = ROOT / "scripts" / "dev" / "check_runtime_requirements.sh"
CHECK_CARLA_RUNTIME = ROOT / "scripts" / "dev" / "check_carla_runtime.sh"
CI_INSTALL_HEADLESS_PACKAGES = ROOT / "scripts" / "dev" / "ci_install_headless_packages.sh"
EVIDENCE_REGISTRY_RATCHET = ROOT / "scripts" / "dev" / "evidence_registry_ratchet.py"
CI_UV_SYNC_DIAG = ROOT / "scripts" / "dev" / "ci_uv_sync_diag.sh"
COVERAGE_GUIDE = ROOT / "docs" / "coverage_guide.md"
DEV_GUIDE = ROOT / "docs" / "dev_guide.md"
CI_WORKFLOW = ROOT / ".github" / "workflows" / "ci.yml"


def test_ci_driver_smoke_uses_runtime_schema_and_output_matrix_path() -> None:
    """Keep smoke preflight aligned with the runtime benchmark invocation."""

    script_text = CI_DRIVER.read_text(encoding="utf-8")

    assert 'local schema_path="robot_sf/benchmark/schemas/episode.schema.v1.json"' in script_text
    assert '--schema "$schema_path"' in script_text
    assert 'local matrix_path="output/benchmarks/ci_smoke/matrix.yaml"' in script_text
    assert 'cat > "$matrix_path"' in script_text
    assert '--matrix "$matrix_path"' in script_text
    assert "cat > matrix.yaml" not in script_text


def test_ci_uv_sync_diag_preserves_bounded_sizing_contract() -> None:
    """Keep diagnostic sizing bounded and make advisory failures observable."""

    script_text = CI_UV_SYNC_DIAG.read_text(encoding="utf-8")

    assert 'diag_du_timeout" =~ ^[1-9][0-9]*$' in script_text
    assert 'timeout --version 2>/dev/null | grep -q "GNU coreutils"' in script_text
    assert "du_timeout_kill_after_secs=2" in script_text
    assert '"$du_timeout_bin" --kill-after="${du_timeout_kill_after_secs}s"' in script_text
    assert 'cache_du="$(bounded_du du -h -d 1 "$cache_dir" 2>/dev/null)"' in script_text
    assert 'venv_du="$(bounded_du du -sh .venv 2>/dev/null)"' in script_text
    assert "${prefix}_sizing_status=timed-out" in script_text
    assert "${prefix}_sizing_status=error" in script_text
    assert "${prefix}_sizing_exit_code=" in script_text
    assert "cache_total_size=unavailable-timed-out" in script_text
    assert "cache_total_size=unavailable-error" in script_text
    assert "venv_size=unavailable-timed-out" in script_text
    assert "venv_size=unavailable-error" in script_text
    assert "uv_cache_size=" not in script_text
    assert "uv cache size 2>/dev/null" not in script_text


def test_ci_driver_test_phase_uses_shared_parallel_test_wrapper() -> None:
    """Preserve the shared pytest wrapper and default testpaths in the CI driver."""

    script_text = CI_DRIVER.read_text(encoding="utf-8")
    pyproject = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))
    testpaths = pyproject["tool"]["pytest"]["ini_options"]["testpaths"]

    assert '"$SCRIPT_DIR/run_tests_parallel.sh"' in script_text
    assert '"$SCRIPT_DIR/run_tests_parallel.sh" tests' not in script_text
    assert "tests" in testpaths
    assert "fast-pysf/tests" in testpaths
    assert "uv run pytest -q -n auto --max-worker-restart=0" not in script_text


def test_run_tests_parallel_exposes_xdist_distribution_mode() -> None:
    """Keep test scheduling configurable without changing the collected test paths."""

    script_text = RUN_TESTS_PARALLEL.read_text(encoding="utf-8")

    assert 'dist_mode="${PYTEST_XDIST_DIST:-$default_dist_mode}"' in script_text
    assert "Invalid PYTEST_XDIST_DIST value" in script_text
    assert "cmd=(uv run pytest)" in script_text
    assert 'if [[ "$pytest_execution_mode" == "xdist" ]]; then' in script_text
    assert 'cmd+=(-n "$worker_spec" --dist "$dist_mode")' in script_text
    assert 'if [[ "$worker_spec" == "1" ]]; then' in script_text
    assert "PYTEST_XDIST_DIST=load|worksteal|loadscope|loadfile|loadgroup" in script_text
    assert "--lane core|optional|all" in script_text
    assert "ROBOT_SF_TEST_LANE=core|optional|all" in script_text
    assert "Resolved pytest lane:" in script_text
    assert 'dependency_profile="all-extras"' in script_text
    assert 'dependency_profile="core"' in script_text
    assert 'preflight_check_worktree_dependency_profile "$dependency_profile"' in script_text
    assert "Repair with: cd" in script_text
    assert "normalize_pytest_target_path()" in script_text
    assert "${path%%::*}" in script_text
    assert "core_test_paths=(" in script_text
    assert "tests/adversarial" in script_text
    assert "tests/analysis_workbench" in script_text
    assert "tests/ped_npc" in script_text
    assert "tests/scenario_certification" in script_text
    assert "explicit_test_targets=(" in script_text
    assert 'cmd+=("--ignore=$optional_test_path")' in script_text
    assert 'pytest_args+=("$optional_test_path")' in script_text
    assert 'append_unique_pytest_arg "$core_test_path"' in script_text
    assert "changed_top_level_core_test_paths=()" in script_text
    assert "-- tests fast-pysf/tests" in script_text
    assert 'append_unique_pytest_arg "$changed_test_path"' in script_text
    assert "Core pytest lane cannot run optional-extra path" in script_text


def test_run_tests_parallel_emits_duration_store_flags_for_sharded_runs() -> None:
    """Sharded runs must record pytest-split durations so CI can balance later shards."""

    script_text = RUN_TESTS_PARALLEL.read_text(encoding="utf-8")

    splits_line = 'cmd+=("--splits" "$shard_count" "--group" "$shard_index")'
    store_line = 'cmd+=("--store-durations" "--durations-path" ".test_durations")'
    assert splits_line in script_text
    assert store_line in script_text
    # Duration-store flags belong to the sharding block, not default unsharded runs.
    assert script_text.find(splits_line) < script_text.find(store_line)

    # ``--clean-durations`` keeps the CI cache fresh: each shard uploads only the
    # tests it ran so the workflow-level merge unions disjoint stores instead of
    # freezing on the restored aggregate's stale values. It must stay gated on
    # ``CI=true`` so local sharded runs keep pytest-split's retain-and-update
    # default behavior.
    ci_gate = 'if [[ "${CI:-}" == "true" ]]; then'
    clean_flag = 'cmd+=("--clean-durations")'
    assert ci_gate in script_text
    assert clean_flag in script_text
    assert script_text.find(store_line) < script_text.find(ci_gate)
    assert script_text.find(ci_gate) < script_text.find(clean_flag)


def test_run_tests_parallel_allows_only_empty_fast_only_shards() -> None:
    """A PR shard may contain only excluded slow tests, but real failures stay red."""

    script_text = RUN_TESTS_PARALLEL.read_text(encoding="utf-8")

    empty_shard_guard = (
        'if [[ "$pytest_exit" -eq 5 && "$sharding_active" == "1" && "$include_slow" == "0" ]]'
    )
    assert empty_shard_guard in script_text
    assert 'grep -Fq "no tests ran" "$pytest_log"' in script_text
    assert "fast-only shard collected no tests" in script_text


def test_run_tests_parallel_empty_shard_guard_executes_only_the_safe_case(
    tmp_path: Path,
) -> None:
    """Exercise the exit-5 guard and prove rejected cases clean up their logs."""

    repo = tmp_path / "repo"
    script_dir = repo / "scripts" / "dev"
    fake_bin = repo / "fake-bin"
    script_dir.mkdir(parents=True)
    fake_bin.mkdir()
    (repo / "tests" / "support").mkdir(parents=True)
    (repo / "tests" / "support" / "optional_test_allowlist.txt").write_text("", encoding="utf-8")
    venv_python = repo / ".venv" / "bin" / "python"
    venv_python.parent.mkdir(parents=True)
    venv_python.write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
    venv_python.chmod(0o755)
    for script_name in ("run_tests_parallel.sh", "common_setup.sh"):
        source = ROOT / "scripts" / "dev" / script_name
        target = script_dir / script_name
        target.write_text(source.read_text(encoding="utf-8"), encoding="utf-8")
        target.chmod(0o755)

    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    subprocess.run(
        [
            "git",
            "-c",
            "user.email=test@example.invalid",
            "-c",
            "user.name=Test",
            "-C",
            str(repo),
            "add",
            ".",
        ],
        check=True,
    )
    subprocess.run(
        [
            "git",
            "-c",
            "user.email=test@example.invalid",
            "-c",
            "user.name=Test",
            "-C",
            str(repo),
            "commit",
            "-qm",
            "fixture",
        ],
        check=True,
    )

    fake_uv = fake_bin / "uv"
    fake_uv.write_text(
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        'if [[ "$1" == run && "$2" == python ]]; then\n'
        '  case "$3" in\n'
        "    *resolve_pytest_workers.py) printf '%s\\n' \"$PYTEST_NUM_WORKERS\" ;;\n"
        "    *diagnose_xdist_crash.py) exit 0 ;;\n"
        '    *) echo "unexpected helper: $*" >&2; exit 99 ;;\n'
        "  esac\n"
        "  exit 0\n"
        "fi\n"
        'if [[ "$1" == run && "$2" == pytest ]]; then\n'
        '  printf \'%s\\n\' "$@" >"$FIXTURE_ARGS"\n'
        '  cat "$FIXTURE_OUTPUT"\n'
        '  exit "$FIXTURE_EXIT"\n'
        "fi\n"
        'echo "unexpected uv invocation: $*" >&2\n'
        "exit 99\n",
        encoding="utf-8",
    )
    fake_uv.chmod(0o755)
    temp_root = tmp_path / "tmp space"
    temp_root.mkdir()
    output = tmp_path / "pytest-output.txt"

    cases = (
        ("empty-fast-shard", 5, "no tests ran\n", 2, 1, 0),
        ("ordinary-exit-5", 5, "collected 1 item\n", 2, 1, 0),
        ("test-failure", 1, "no tests ran\n", 2, 1, 0),
        ("collection-error", 2, "ERROR collecting test_bad.py\n", 2, 1, 0),
        ("full-suite-empty", 5, "no tests ran\n", 2, 1, 1),
        ("unsharded-empty", 5, "no tests ran\n", 1, 1, 0),
    )
    for (
        name,
        pytest_exit,
        pytest_output,
        shard_count,
        shard_index,
        include_slow,
    ) in cases:
        output.write_text(pytest_output, encoding="utf-8")
        env = {
            **os.environ,
            "PATH": f"{fake_bin}{os.pathsep}{os.environ['PATH']}",
            "PYTEST_NUM_WORKERS": "4",
            "PYTEST_FAST_FAIL": "0",
            "FIXTURE_ARGS": str(tmp_path / "args.txt"),
            "PYTEST_ORDER_MODE": "none",
            "PYTEST_SHARD_COUNT": str(shard_count),
            "PYTEST_SHARD_INDEX": str(shard_index),
            "ROBOT_SF_SHARD_INCLUDE_SLOW": str(include_slow),
            "PR_READY_SKIP_PREFLIGHT": "1",
            "PYTEST_DEBUG_TEMPROOT": "fixture",
            "TMPDIR": str(temp_root),
            "COVERAGE_FILE": str(tmp_path / "coverage" / f"{name}.coverage"),
            "FIXTURE_OUTPUT": str(output),
            "FIXTURE_EXIT": str(pytest_exit),
        }
        env.pop("PYTEST_XDIST_DIST", None)
        result = subprocess.run(
            [str(script_dir / "run_tests_parallel.sh")],
            cwd=repo,
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        argv = (tmp_path / "args.txt").read_text().splitlines()
        assert argv[argv.index("--dist") + 1] == ("worksteal" if shard_count > 1 else "load")
        expected = 0 if name == "empty-fast-shard" else pytest_exit
        assert result.returncode == expected, (name, result.stdout, result.stderr)
        assert not list(temp_root.glob("pytest_run.*.log")), name
        assert not list(temp_root.glob("pytest_serial.*.log")), name

    override_env = {
        **env,
        "PYTEST_SHARD_COUNT": "2",
        "PYTEST_XDIST_DIST": "loadscope",
        "FIXTURE_EXIT": "0",
    }
    overridden = subprocess.run(
        [str(script_dir / "run_tests_parallel.sh")],
        cwd=repo,
        env=override_env,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert overridden.returncode == 0, overridden.stderr
    argv = (tmp_path / "args.txt").read_text().splitlines()
    assert argv[argv.index("--dist") + 1] == "loadscope"

    missing_coverage_env = {
        **os.environ,
        "PATH": f"{fake_bin}{os.pathsep}{os.environ['PATH']}",
        "PYTEST_NUM_WORKERS": "1",
        "PYTEST_FAST_FAIL": "0",
        "PYTEST_ORDER_MODE": "none",
        "PYTEST_SHARD_COUNT": "2",
        "PYTEST_SHARD_INDEX": "1",
        "ROBOT_SF_SHARD_INCLUDE_SLOW": "0",
        "ROBOT_SF_PYTEST_COVERAGE": "1",
        "PR_READY_SKIP_PREFLIGHT": "1",
        "PYTEST_DEBUG_TEMPROOT": "fixture",
        "TMPDIR": str(temp_root),
        "FIXTURE_OUTPUT": str(output),
        "FIXTURE_EXIT": "0",
    }
    missing_coverage_env.pop("COVERAGE_FILE", None)
    result = subprocess.run(
        [str(script_dir / "run_tests_parallel.sh")],
        cwd=repo,
        env=missing_coverage_env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 2
    assert "Sharded coverage requires a unique COVERAGE_FILE per shard." in result.stderr


def test_ci_fast_feedback_authenticates_gh_release_downloads() -> None:
    """Keep public release hydration on the authenticated Actions API path."""

    workflow = yaml.safe_load(CI_WORKFLOW.read_text(encoding="utf-8"))
    assert workflow["jobs"]["fast-feedback"]["env"]["GH_TOKEN"] == "${{ github.token }}"


def test_ci_workflow_persists_merged_pytest_duration_store() -> None:
    """Keep CI duration restore, per-shard upload, and aggregate-save wiring intact."""

    workflow = yaml.safe_load(CI_WORKFLOW.read_text(encoding="utf-8"))
    fast_feedback = workflow["jobs"]["fast-feedback"]
    fast_feedback_steps = fast_feedback["steps"]
    duration_restore = next(
        step
        for step in workflow["jobs"]["dispatch-ownership"]["steps"]
        if step.get("name") == "Restore test durations for pytest-split balancing"
    )
    duration_upload = next(
        step for step in fast_feedback_steps if step.get("name") == "Upload test durations"
    )

    assert duration_restore["uses"].startswith("actions/cache/restore@")
    assert duration_restore["continue-on-error"] is True
    assert duration_restore["with"]["path"].splitlines() == [
        ".test_durations",
        ".pytest_cache/test_durations_metadata.json",
    ]
    assert "${{ github.run_id }}" in duration_restore["with"]["key"]
    assert "${{ github.run_attempt }}" in duration_restore["with"]["key"]
    assert (
        "test-durations-v2-${{ runner.os }}-${{ runner.arch }}-"
        in duration_restore["with"]["restore-keys"]
    )
    assert duration_upload["if"] == "always()"
    assert duration_upload["continue-on-error"] is True
    assert duration_upload["with"] == {
        "name": "pytest-durations-${{ matrix.shard }}",
        "path": ".test_durations",
        "if-no-files-found": "ignore",
        "include-hidden-files": True,
    }

    aggregate = workflow["jobs"]["ci"]
    assert "fast-feedback" in aggregate["needs"]
    duration_checkout = next(
        step
        for step in aggregate["steps"]
        if step.get("name") == "Checkout source for aggregate CI checks and duration-cache update"
    )
    assert duration_checkout["id"] == "checkout_ci_source"
    assert "always()" in duration_checkout["if"]
    assert "dispatch-ownership.result != 'success'" in duration_checkout["if"]
    assert "run_full_ci == 'true'" in duration_checkout["if"]
    needs_check = next(
        step for step in aggregate["steps"] if step.get("name") == "Check split job results"
    )
    assert "steps.checkout_ci_source.outcome == 'success'" in needs_check["if"]
    duration_download = next(
        step for step in aggregate["steps"] if step.get("name") == "Download test-duration shards"
    )
    duration_merge = next(
        step for step in aggregate["steps"] if step.get("name") == "Merge test durations"
    )
    duration_save = next(
        step for step in aggregate["steps"] if step.get("name") == "Save merged test durations"
    )

    assert duration_download["with"] == {
        "pattern": "pytest-durations-*",
        "path": ".duration-artifacts",
    }
    assert "always()" in duration_download["if"]
    assert "steps.checkout_ci_source.outcome == 'success'" in duration_download["if"]
    assert duration_merge["id"] == "merge-test-durations"
    assert duration_merge["continue-on-error"] is True
    assert "always()" in duration_merge["if"]
    assert "steps.checkout_ci_source.outcome == 'success'" in duration_merge["if"]
    # The inline merge program is replaced by the tested helper.
    assert "merge_test_durations.py" in duration_merge["run"]
    assert "--artifact-dir .duration-artifacts" in duration_merge["run"]
    assert "--output .test_durations" in duration_merge["run"]
    assert "Expected exactly one pytest duration store" not in duration_merge["run"]
    assert "Overlapping pytest duration stores" not in duration_merge["run"]
    assert "merged.update(durations)" not in duration_merge["run"]
    assert duration_save["continue-on-error"] is True
    assert "always()" in duration_save["if"]
    assert "steps.checkout_ci_source.outcome == 'success'" in duration_save["if"]
    assert "steps.merge-test-durations.outcome == 'success'" in duration_save["if"]
    assert duration_save["with"]["path"] == duration_restore["with"]["path"]
    assert "${{ github.run_id }}" in duration_save["with"]["key"]
    assert "${{ github.run_attempt }}" in duration_save["with"]["key"]


def test_determinism_gate_reuses_the_model_preflight_cache() -> None:
    """The full determinism gate must not redownload models in a parallel job."""

    workflow = yaml.safe_load(CI_WORKFLOW.read_text(encoding="utf-8"))
    determinism_gate = workflow["jobs"]["determinism-gate"]
    assert determinism_gate["needs"] == "exact-repeat-model-preflight"
    assert (
        determinism_gate["env"]["PPO_ALGO_CONFIG"]
        == "configs/baselines/ppo_issue_791_eval_aligned_large_capacity_cpu.yaml"
    )
    key_step = next(
        step
        for step in determinism_gate["steps"]
        if step.get("name") == "Derive model-cache key from registry-pinned digests"
    )
    assert key_step["id"] == "model-cache-key"
    assert "model_cache_key.py" in key_step["run"]
    assert "--config" in key_step["run"]
    assert "${PPO_ALGO_CONFIG}" in key_step["run"]
    # The inline registry/preflight snippet is replaced by the tested helper.
    assert "required_model_ids_for_config" not in key_step["run"]
    assert "hashlib.sha256" not in key_step["run"]
    restore_step = next(
        step
        for step in determinism_gate["steps"]
        if step.get("name") == "Restore exact-repeat model cache"
    )
    assert restore_step["uses"].startswith("actions/cache/restore@")
    assert restore_step["with"] == {
        "path": "output/model_cache",
        "key": "model-cache-exact-repeat-ppo-${{ steps.model-cache-key.outputs.key }}",
    }


def test_required_check_identities_bind_to_aggregate_ci_contract() -> None:
    """The monitor's required identities must stay bound to the aggregate CI job."""
    workflow = yaml.safe_load(CI_WORKFLOW.read_text(encoding="utf-8"))
    aggregate = workflow["jobs"][AGGREGATE_JOB]
    assert set(REQUIRED_JOBS) <= set(aggregate["needs"])
    assert required_check_identities() == REQUIRED_JOBS


def test_draft_feedback_uses_a_distinct_aggregate_check_name() -> None:
    """Ready docs PRs report ci; draft feedback cannot masquerade as full admission."""
    workflow = yaml.safe_load(CI_WORKFLOW.read_text(encoding="utf-8"))
    assert workflow["jobs"][AGGREGATE_JOB]["name"] == (
        "${{ github.event_name == 'pull_request' && github.event.pull_request.draft "
        "&& 'ci-draft' || 'ci' }}"
    )
    assert workflow["jobs"][AGGREGATE_JOB]["if"] == "always()"
    decision = next(
        step
        for step in workflow["jobs"]["dispatch-ownership"]["steps"]
        if step.get("id") == "decision"
    )
    assert "github.event.pull_request.draft" in decision["run"]
    assert 'echo "run_full_ci=false"' in decision["run"]


def test_ci_paths_ignore_manifest_matches_workflow_triggers() -> None:
    """The former ignore manifest now controls internal skips, never event delivery."""
    workflow = yaml.safe_load(CI_WORKFLOW.read_text(encoding="utf-8"))
    triggers = workflow.get(True, workflow.get("on", {}))
    assert isinstance(triggers, dict)
    for event in ("push", "pull_request", "merge_group"):
        assert event in triggers
        assert "paths-ignore" not in (triggers[event] or {})
    assert ci_manifest.CI_DOCS_ONLY_PATTERNS == ("**/*.md", "docs/**")
    # Preserve imports and audit receipt identities for callers on older revisions.
    assert CI_PATHS_IGNORE_PATTERNS == ci_manifest.CI_DOCS_ONLY_PATTERNS
    dispatch = workflow["jobs"]["dispatch-ownership"]
    detector = next(step for step in dispatch["steps"] if step.get("id") == "docs")
    assert "from scripts.dev.check_ci_needs import docs_only_changed_files" in detector["run"]
    assert "docs_only_changed_files(paths, complete=True)" in detector["run"]
    assert dispatch["outputs"]["docs_only"] == "${{ steps.docs.outputs.docs_only }}"
    aggregate = workflow["jobs"][AGGREGATE_JOB]
    docs_result = next(
        step
        for step in aggregate["steps"]
        if step.get("name") == "Record documentation-only result"
    )
    assert "needs.dispatch-ownership.result == 'success'" in docs_result["if"]
    assert "needs.dispatch-ownership.outputs.docs_only == 'true'" in docs_result["if"]


@pytest.mark.parametrize("event", ["pull_request", "push", "merge_group"])
@pytest.mark.parametrize(
    ("change", "expected"),
    [
        ("docs", True),
        ("code", False),
        ("mixed", False),
        ("leading_space", False),
        ("rename_in", False),
        ("rename_out", False),
        ("delete_docs", True),
        ("test_input_doc", False),
        ("empty", False),
        ("missing_base", False),
    ],
)
def test_ci_docs_only_admission_executes_complete_git_diff(
    tmp_path: Path,
    event: str,
    change: str,
    expected: bool,
) -> None:
    """Execute the workflow: skip heavy work only for a proven docs-only diff."""
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    configure_git_identity(repo)

    def git(*args: str) -> str:
        return subprocess.check_output(["git", *args], cwd=repo, text=True).strip()

    # Built by concatenation: a literal doc path in a test makes it a test input.
    notes = "NOTES" + ".md"
    (repo / "docs").mkdir()
    (repo / "src").mkdir()
    (repo / notes).write_text("Baseline docs\n", encoding="utf-8")
    (repo / "src/code.py").write_text("print(1)\n", encoding="utf-8")
    git("add", ".")
    git("commit", "-qm", "base")
    base = git("rev-parse", "HEAD")
    if change == "leading_space":
        (repo / f" {notes}").write_text("Ambiguous normalized path\n", encoding="utf-8")
    elif change in {"docs", "test_input_doc"}:
        # The boot-router tests read AGENTS.md, so it is a test input (incident #10566).
        changed_doc = "docs/" + "notes.json" if change == "docs" else "AGENTS.md"
        (repo / changed_doc).write_text("{}\n", encoding="utf-8")
    elif change in {"code", "mixed"}:
        (repo / "src/code.py").write_text("print(2)\n", encoding="utf-8")
        if change == "mixed":
            (repo / notes).write_text("Updated docs\n", encoding="utf-8")
    elif change == "rename_in":
        git("mv", "src/code.py", "docs/code.py")
    elif change == "rename_out":
        git("mv", notes, "src/readme.txt")
    elif change == "delete_docs":
        git("rm", notes)
    git("add", ".")
    git("commit", "--allow-empty", "-qm", "changed")
    head = git("rev-parse", "HEAD")
    if change == "missing_base":
        base = "f" * 40
    workflow = yaml.safe_load(CI_WORKFLOW.read_text(encoding="utf-8"))
    detector = next(
        step for step in workflow["jobs"]["dispatch-ownership"]["steps"] if step.get("id") == "docs"
    )
    output = tmp_path / "output"
    env = dict(
        os.environ,
        PYTHONPATH=str(ROOT),
        GITHUB_EVENT_NAME=event,
        GITHUB_SHA=head,
        PR_BASE_SHA=base,
        PR_HEAD_SHA=head,
        PUSH_BASE_SHA=base,
        GROUP_BASE_SHA=base,
        GROUP_HEAD_SHA=head,
        GITHUB_OUTPUT=str(output),
    )
    subprocess.run(
        ["bash", "-e", "-c", detector["run"]],
        cwd=repo,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    assert output.read_text(encoding="utf-8") == f"docs_only={str(expected).lower()}\n"


def test_ci_aggregate_uses_declarative_needs_checker() -> None:
    """The ci aggregate job must route result checks through check_ci_needs.py."""
    workflow = yaml.safe_load(CI_WORKFLOW.read_text(encoding="utf-8"))
    aggregate = workflow["jobs"]["ci"]
    result_step = next(
        step for step in aggregate["steps"] if step.get("name") == "Check split job results"
    )
    assert "check_ci_needs.py" in result_step["run"]
    assert "--event-name" in result_step["run"]
    assert "${{ github.event_name }}" in result_step["run"]
    assert "--results" in result_step["run"]
    assert "python scripts/dev/check_ci_needs.py" in result_step["run"]
    assert "uv run python scripts/dev/check_ci_needs.py" not in result_step["run"]
    assert "--treat-cancelled-as-superseded" in result_step["run"]
    assert '--results "$CI_NEEDS_JSON"' in result_step["run"]
    assert result_step.get("env", {}).get("CI_NEEDS_JSON") == "${{ toJSON(needs) }}"
    checkout_index = next(
        index
        for index, step in enumerate(aggregate["steps"])
        if step.get("id") == "checkout_ci_source"
    )
    result_index = aggregate["steps"].index(result_step)
    assert checkout_index < result_index
    # The handwritten per-dependency if-blocks are gone.
    assert 'needs.fast-feedback.result"' not in result_step["run"]
    assert "needs.determinism-gate.result" not in result_step["run"]
    # Every required job stays in the aggregate needs set.
    for job in (
        "fast-feedback",
        "changed-coverage-gate",
        "coverage-gate",
        "compat-matrix",
        "fast-pysf-compat",
        "smoke-artifacts",
        "scenario-validation",
        "xdist-scratch-isolation",
        "wheel-smoke-install",
        "examples-smoke",
        "notebooks-smoke",
        "determinism-gate",
        "exact-repeat-model-preflight",
    ):
        assert job in aggregate["needs"]


def test_pytest_coverage_is_explicit_opt_in() -> None:
    """Default pytest runs should stay fast while the wrapper preserves coverage opt-in."""
    pyproject = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))
    addopts = pyproject["tool"]["pytest"]["ini_options"]["addopts"]
    script_text = RUN_TESTS_PARALLEL.read_text(encoding="utf-8")
    pr_ready_text = PR_READY_CHECK.read_text(encoding="utf-8")

    assert "--cov=robot_sf" not in addopts
    assert "--cov-report=html" not in addopts
    assert "--cov-report=json" not in addopts
    assert "ROBOT_SF_PYTEST_COVERAGE" in script_text
    assert "${coverage_requested,,}" not in script_text
    assert 'cmd+=("--cov=robot_sf" "--cov-report=html" "--cov-report=json")' in script_text
    assert "run_pr_ready_lane core env" in pr_ready_text
    assert "ROBOT_SF_PYTEST_COVERAGE=1" in pr_ready_text
    assert "ROBOT_SF_TEST_LANE=core" in pr_ready_text
    assert '"$SCRIPT_DIR/run_tests_parallel.sh" --lane core' in pr_ready_text
    assert 'optional_pytest_addopts="${PYTEST_ADDOPTS:-}"' in pr_ready_text
    assert "--cov-append" in pr_ready_text


def test_run_tests_parallel_validates_dist_mode_before_resolving_workers() -> None:
    """Invalid dist mode must fail before resolve_pytest_workers.py is invoked."""

    script_text = RUN_TESTS_PARALLEL.read_text(encoding="utf-8")

    dist_validation = "Invalid PYTEST_XDIST_DIST value"
    worker_resolution = 'uv run python "$SCRIPT_DIR/resolve_pytest_workers.py"'

    assert dist_validation in script_text
    assert worker_resolution in script_text
    assert script_text.find(dist_validation) < script_text.find(worker_resolution)


def test_run_tests_parallel_passes_lane_and_cuda_policy_to_worker_resolver() -> None:
    """Readiness worker resolution must receive the selected lane and CUDA status."""
    script_text = RUN_TESTS_PARALLEL.read_text(encoding="utf-8")

    assert 'cuda_runtime_override="${ROBOT_SF_CUDA_RUNTIME_STATUS:-}"' in script_text
    assert 'cuda_runtime_args=(--cuda-runtime "$cuda_runtime_override")' in script_text
    assert '--lane "$lane_mode"' in script_text
    assert "source=ROBOT_SF_CUDA_RUNTIME_STATUS" in script_text


@pytest.mark.parametrize("cuda_status", ("usable", "future_status"))
def test_cuda_preflight_dispatches_status_to_serial_optional_lane(
    tmp_path: Path,
    cuda_status: str,
) -> None:
    """Exercise preflight -> wrapper -> real resolver dispatch for CUDA statuses."""
    repo = tmp_path / "repo"
    script_dir = repo / "scripts" / "dev"
    fake_bin = repo / "fake-bin"
    optional_allowlist = repo / "tests" / "support" / "optional_test_allowlist.txt"
    script_dir.mkdir(parents=True)
    fake_bin.mkdir(parents=True)
    optional_allowlist.parent.mkdir(parents=True)
    optional_allowlist.write_text("tests/optional\n", encoding="utf-8")

    for script_name in (
        "common_setup.sh",
        "run_tests_parallel.sh",
        "resolve_pytest_workers.py",
    ):
        source = ROOT / "scripts" / "dev" / script_name
        target = script_dir / script_name
        target.write_text(source.read_text(encoding="utf-8"), encoding="utf-8")
        target.chmod(0o755)

    venv_python = repo / ".venv" / "bin" / "python"
    venv_python.parent.mkdir(parents=True)
    venv_python.write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
    venv_python.chmod(0o755)

    captured_args = repo / "captured-pytest-args.txt"
    fake_uv = fake_bin / "uv"
    fake_uv.write_text(
        "\n".join(
            [
                "#!/usr/bin/env bash",
                "set -euo pipefail",
                'if [[ "$1" == "run" && "$2" == "python" ]]; then',
                '  case "$3" in',
                "    *check_cuda_runtime.py)",
                f'      printf \'%s\\n\' \'{{"schema":"cuda_runtime_readiness.v1","status":"{cuda_status}","reason":"fixture {cuda_status}"}}\'',
                "      exit 0",
                "      ;;",
                "    *resolve_pytest_workers.py)",
                '      shift 2; exec python3 "$@"',
                "      ;;",
                '    *) echo "unexpected python helper: $*" >&2; exit 98 ;;',
                "  esac",
                "fi",
                'if [[ "$1" == "run" && "$2" == "pytest" ]]; then',
                '  printf "%s\\n" "$*" > "$UV_CAPTURED_ARGS"',
                "  exit 0",
                "fi",
                'echo "unexpected uv invocation: $*" >&2',
                "exit 99",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    fake_uv.chmod(0o755)

    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    configure_git_identity(repo, name="Agent", email="agent@example.invalid")
    subprocess.run(["git", "add", "."], cwd=repo, check=True, capture_output=True, text=True)
    subprocess.run(
        ["git", "commit", "-qm", "base fixture"],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    )

    driver = repo / "run-optional-lane.sh"
    driver.write_text(
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        "source scripts/dev/common_setup.sh\n"
        "preflight_check_cuda_runtime\n"
        "scripts/dev/run_tests_parallel.sh --lane optional tests/optional/test_cuda.py\n",
        encoding="utf-8",
    )
    driver.chmod(0o755)

    env = {**os.environ, "PATH": f"{fake_bin}{os.pathsep}{os.environ['PATH']}"}
    for key in ("PR_READY_SKIP_PREFLIGHT", "ROBOT_SF_CUDA_RUNTIME_STATUS", "PYTEST_NUM_WORKERS"):
        env.pop(key, None)
    env.update(
        {
            "PYTHONPATH": str(ROOT),
            "PYTEST_DEBUG_TEMPROOT": "fixture",
            "UV_CAPTURED_ARGS": str(captured_args),
        }
    )
    result = subprocess.run(
        [str(driver)],
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert f"CUDA runtime classification: {cuda_status}" in result.stderr
    assert f"Resolved CUDA runtime status: {cuda_status}" in result.stderr
    assert "in-process serial (pytest-xdist disabled)" in result.stderr
    if cuda_status == "future_status":
        assert "unrecognized CUDA runtime status 'future_status'" in result.stderr
    pytest_args = captured_args.read_text(encoding="utf-8")
    assert " -n " not in f" {pytest_args} "
    assert " --dist " not in f" {pytest_args} "
    assert "tests/optional/test_cuda.py" in pytest_args


def test_run_tests_parallel_invalid_dist_fails_before_worker_resolution() -> None:
    """Invalid dist mode should exit before validating or resolving worker count."""

    env = {
        **os.environ,
        "PYTEST_XDIST_DIST": "invalid-mode",
        "PYTEST_NUM_WORKERS": "definitely-not-a-worker-count",
    }
    result = subprocess.run(
        [str(RUN_TESTS_PARALLEL), "tests/test_ci_script_contract.py"],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )

    assert result.returncode == 2
    assert (
        "Invalid PYTEST_XDIST_DIST value 'invalid-mode' "
        "(expected load|worksteal|loadscope|loadfile|loadgroup)."
    ) in result.stderr
    assert "Resolved pytest workers" not in result.stderr
    assert "Resolved pytest-xdist workers" not in result.stderr
    assert "resolve_pytest_workers.py" not in result.stderr


def _run_parallel_lane(
    *,
    script_dir: Path,
    repo: Path,
    fake_bin: Path,
    captured_args: Path,
    lane: str,
) -> subprocess.CompletedProcess[str]:
    """Run a fixture lane with serial workers and capture its pytest command."""
    return subprocess.run(
        [str(script_dir / "run_tests_parallel.sh"), "--lane", lane, "--no-ordering"],
        cwd=repo,
        env={
            **os.environ,
            "BASE_REF": "HEAD~1",
            "PYTEST_NUM_WORKERS": "1",
            "PYTEST_FAST_FAIL": "0",
            "PATH": f"{fake_bin}{os.pathsep}{os.environ['PATH']}",
            "UV_CAPTURED_ARGS": str(captured_args),
        },
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )


def test_run_tests_parallel_fails_before_worker_resolution_on_incomplete_profile(
    tmp_path: Path,
) -> None:
    """A partial fresh-worktree venv is setup evidence, not a collection failure (#7726)."""
    repo = tmp_path / "repo"
    script_dir = repo / "scripts" / "dev"
    fake_bin = repo / "fake-bin"
    script_dir.mkdir(parents=True)
    fake_bin.mkdir()
    (repo / "tests" / "support").mkdir(parents=True)
    (repo / "tests" / "support" / "optional_test_allowlist.txt").write_text("", encoding="utf-8")
    for script_name in ("run_tests_parallel.sh", "common_setup.sh"):
        source = ROOT / "scripts" / "dev" / script_name
        target = script_dir / script_name
        target.write_text(source.read_text(encoding="utf-8"), encoding="utf-8")
        target.chmod(0o755)

    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    venv_python = repo / ".venv" / "bin" / "python"
    venv_python.parent.mkdir(parents=True)
    venv_python.write_text(
        "#!/usr/bin/env bash\n"
        "printf 'Worktree optional dependency preflight: missing_optional (all-extras)\\n'\n"
        "printf 'Missing optional imports: pandas\\n'\n"
        "exit 2\n",
        encoding="utf-8",
    )
    venv_python.chmod(0o755)
    uv_called = repo / "uv-called.txt"
    fake_uv = fake_bin / "uv"
    fake_uv.write_text(
        '#!/usr/bin/env bash\nprintf "%s\\n" "$*" > "$UV_CALLED"\nexit 99\n',
        encoding="utf-8",
    )
    fake_uv.chmod(0o755)

    result = subprocess.run(
        [str(script_dir / "run_tests_parallel.sh"), "--lane", "all"],
        cwd=repo,
        env={
            **os.environ,
            "PATH": f"{fake_bin}{os.pathsep}{os.environ['PATH']}",
            "UV_CALLED": str(uv_called),
        },
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )

    assert result.returncode == 2
    diagnostic = result.stdout + result.stderr
    assert "dependency profile 'all-extras' is incomplete" in diagnostic
    assert "Missing optional imports: pandas" in diagnostic
    assert "pytest was not started" in diagnostic
    assert "uv sync --all-extras" in diagnostic
    assert not uv_called.exists()


@pytest.mark.parametrize("stage_temproot_helper", [True, False], ids=["complete", "missing-helper"])
def test_run_tests_parallel_core_lane_includes_changed_top_level_core_tests(  # noqa: PLR0915
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stage_temproot_helper: bool
) -> None:
    """New top-level core tests must reach PR-readiness pytest collection (issue #5108)."""
    # Explicit --basetemp bypasses conftest's environment setup (issue #8672).
    monkeypatch.delenv("PYTEST_DEBUG_TEMPROOT", raising=False)
    repo = tmp_path / "repo"
    script_dir = repo / "scripts" / "dev"
    fake_bin = repo / "fake-bin"
    optional_allowlist = repo / "tests" / "support" / "optional_test_allowlist.txt"
    script_dir.mkdir(parents=True)
    fake_bin.mkdir()
    optional_allowlist.parent.mkdir(parents=True)

    if stage_temproot_helper:
        shutil.copyfile(
            ROOT / "tests/support/pytest_temproot.py",
            optional_allowlist.parent / "pytest_temproot.py",
        )

    for script_name in ("run_tests_parallel.sh", "common_setup.sh"):
        source = ROOT / "scripts" / "dev" / script_name
        target = script_dir / script_name
        target.write_text(source.read_text(encoding="utf-8"), encoding="utf-8")
        target.chmod(0o755)
    optional_allowlist.write_text(
        "tests/test_optional_top_level.py\ntests/dev/test_audit_config_families.py\n",
        encoding="utf-8",
    )
    venv_python = repo / ".venv" / "bin" / "python"
    venv_python.parent.mkdir(parents=True)
    venv_python.write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
    venv_python.chmod(0o755)

    captured_args = repo / "captured-pytest-args.txt"
    fake_uv = fake_bin / "uv"
    fake_uv.write_text(
        "\n".join(
            [
                "#!/usr/bin/env bash",
                'if [[ "$1" == "run" && "$2" == "python" ]]; then',
                '  echo "worker resolver must not rewrite explicit serial mode" >&2',
                "  exit 98",
                "fi",
                'printf "%s\\n" "$*" > "$UV_CAPTURED_ARGS"',
            ]
        ),
        encoding="utf-8",
    )
    fake_uv.chmod(0o755)

    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True, text=True)
    configure_git_identity(repo, name="Agent", email="agent@example.invalid")
    subprocess.run(["git", "add", "."], cwd=repo, check=True, capture_output=True, text=True)
    subprocess.run(
        ["git", "commit", "-m", "base fixture"],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    )
    (repo / "tests" / "test_new_top_level.py").write_text(
        "def test_new(): pass\n", encoding="utf-8"
    )
    (repo / "tests" / "test_optional_top_level.py").write_text(
        "def test_optional(): pass\n", encoding="utf-8"
    )
    audit_config_test = repo / "tests" / "dev" / "test_audit_config_families.py"
    audit_config_test.parent.mkdir(parents=True, exist_ok=True)
    audit_config_test.write_text("def test_audit_config_families(): pass\n", encoding="utf-8")
    ped_npc_test = repo / "tests" / "ped_npc" / "test_population.py"
    ped_npc_test.parent.mkdir(parents=True)
    ped_npc_test.write_text("def test_population(): pass\n", encoding="utf-8")
    nested_core_test = repo / "tests" / "new_nested" / "test_nested.py"
    nested_core_test.parent.mkdir(parents=True)
    nested_core_test.write_text("def test_nested(): pass\n", encoding="utf-8")
    fast_pysf_test = repo / "fast-pysf" / "tests" / "test_forces.py"
    fast_pysf_test.parent.mkdir(parents=True)
    fast_pysf_test.write_text("def test_fast(): pass\n", encoding="utf-8")
    subprocess.run(
        ["git", "add", "tests", "fast-pysf"], cwd=repo, check=True, capture_output=True, text=True
    )
    subprocess.run(
        ["git", "commit", "-m", "add top-level tests"],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    )

    result = subprocess.run(
        [str(script_dir / "run_tests_parallel.sh"), "--lane", "core", "--no-ordering"],
        cwd=repo,
        env={
            **os.environ,
            "BASE_REF": "HEAD~1",
            "PYTEST_NUM_WORKERS": "1",
            "PYTEST_FAST_FAIL": "0",
            "PATH": f"{fake_bin}{os.pathsep}{os.environ['PATH']}",
            "UV_CAPTURED_ARGS": str(captured_args),
        },
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )

    if not stage_temproot_helper:
        assert result.returncode == 2
        assert "can't open file" in result.stderr
        assert "tests/support/pytest_temproot.py" in result.stderr
        assert "No such file or directory" in result.stderr
        return

    assert result.returncode == 0, result.stderr
    pytest_args = captured_args.read_text(encoding="utf-8")
    padded_pytest_args = f" {pytest_args} "
    assert " -n " not in padded_pytest_args
    assert " --dist " not in padded_pytest_args
    assert "in-process serial (pytest-xdist disabled)" in result.stderr
    assert "tests/test_new_top_level.py" in pytest_args
    core_pytest_tokens = pytest_args.split()
    assert "tests/test_optional_top_level.py" not in core_pytest_tokens
    assert "--ignore=tests/test_optional_top_level.py" in core_pytest_tokens
    assert "tests/dev/test_audit_config_families.py" not in core_pytest_tokens
    assert "--ignore=tests/dev/test_audit_config_families.py" in core_pytest_tokens
    assert "tests/ped_npc" in pytest_args
    assert "tests/new_nested/test_nested.py" in pytest_args
    assert "fast-pysf/tests" in pytest_args

    optional_result = _run_parallel_lane(
        script_dir=script_dir,
        repo=repo,
        fake_bin=fake_bin,
        captured_args=captured_args,
        lane="optional",
    )

    assert optional_result.returncode == 0, optional_result.stderr
    optional_pytest_args = captured_args.read_text(encoding="utf-8")
    assert "tests/test_optional_top_level.py" in optional_pytest_args
    assert "tests/dev/test_audit_config_families.py" in optional_pytest_args
    assert "--ignore=tests/dev/test_audit_config_families.py" not in optional_pytest_args


def test_run_tests_parallel_keeps_ped_npc_in_core_lane() -> None:
    """The core lane must collect pedestrian-constructor tests (issue #5753)."""
    script_text = RUN_TESTS_PARALLEL.read_text(encoding="utf-8")
    core_paths = script_text.split("core_test_paths=(", maxsplit=1)[1].split(")", maxsplit=1)[0]

    assert "\n  tests/ped_npc\n" in core_paths
    assert "tests/ped_npc" not in OPTIONAL_ALLOWLIST.read_text(encoding="utf-8")


@pytest.mark.parametrize("shard_count", [1, 4])
@pytest.mark.parametrize("serial_exit", [0, 1])
def test_run_tests_parallel_serial_fallback_is_single_worker_and_fail_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, shard_count: int, serial_exit: int
) -> None:
    """Coverage-finalization fallback must be true no-xdist and fail closed (#6526)."""
    monkeypatch.delenv("PYTEST_DEBUG_TEMPROOT", raising=False)
    monkeypatch.delenv("PYTEST_XDIST_DIST", raising=False)
    repo = tmp_path / "repo"
    script_dir = repo / "scripts" / "dev"
    fake_bin = repo / "fake-bin"
    (repo / "tests" / "dev").mkdir(parents=True)
    script_dir.mkdir(parents=True)
    fake_bin.mkdir()
    (repo / "tests" / "support").mkdir(parents=True)
    shutil.copyfile(
        ROOT / "tests/support/pytest_temproot.py", repo / "tests/support/pytest_temproot.py"
    )
    (repo / "tests" / "support" / "optional_test_allowlist.txt").write_text(
        "tests/optional\n", encoding="utf-8"
    )

    for script_name in ("run_tests_parallel.sh", "common_setup.sh"):
        source = ROOT / "scripts" / "dev" / script_name
        target = script_dir / script_name
        target.write_text(source.read_text(encoding="utf-8"), encoding="utf-8")
        target.chmod(0o755)
    venv_python = repo / ".venv" / "bin" / "python"
    venv_python.parent.mkdir(parents=True)
    venv_python.write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
    venv_python.chmod(0o755)

    captured_args = repo / "captured-pytest-args.txt"
    captured_diagnostic_args = repo / "captured-diagnostic-args.txt"
    invocation_count = repo / "pytest-invocations.txt"
    fake_uv = fake_bin / "uv"
    fake_uv.write_text(
        "\n".join(
            [
                "#!/usr/bin/env bash",
                'if [[ "$1" == "run" && "$2" == "python" ]]; then',
                '  case "$3" in',
                '    *resolve_pytest_workers.py) printf "2\\n" ;;',
                "    *diagnose_xdist_crash.py)",
                '      printf "%s\\n" "$*" >> "$UV_DIAGNOSTIC_ARGS"',
                '      if [[ " $* " == *" --execution-mode no-xdist "* ]]; then',
                '        echo "serial diagnostic observed" >&2',
                "      else",
                '        echo "parallel diagnostic observed" >&2',
                "      fi",
                "      ;;",
                '    *) echo "unexpected python helper: $*" >&2; exit 99 ;;',
                "  esac",
                "  exit 0",
                "fi",
                'if [[ "$1" == "run" && "$2" == "pytest" ]]; then',
                "  count=0",
                '  [[ -f "$UV_COUNT_FILE" ]] && count=$(<"$UV_COUNT_FILE")',
                "  count=$((count + 1))",
                '  printf "%s\\n" "$count" > "$UV_COUNT_FILE"',
                '  printf "%s\\n" "$*" >> "$UV_CAPTURED_ARGS"',
                '  echo "sqlite3.OperationalError: unable to open database file" >&2',
                '  echo "Segmentation fault (core dumped)" >&2',
                '  if [[ "$count" -eq 1 ]]; then exit 1; fi',
                '  exit "$UV_SERIAL_EXIT"',
                "fi",
                'echo "unexpected uv invocation: $*" >&2',
                "exit 99",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    fake_uv.chmod(0o755)

    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True, text=True)
    result = subprocess.run(
        [str(script_dir / "run_tests_parallel.sh"), "--no-ordering", "tests/dev"],
        cwd=repo,
        env={
            **os.environ,
            "PATH": f"{fake_bin}{os.pathsep}{os.environ['PATH']}",
            "PR_READY_SERIAL_FALLBACK": "1",
            "PYTEST_NUM_WORKERS": "2",
            "PYTEST_FAST_FAIL": "0",
            "PYTEST_ORDER_MODE": "none",
            "PYTEST_SHARD_COUNT": str(shard_count),
            "PYTEST_SHARD_INDEX": "3" if shard_count > 1 else "1",
            "ROBOT_SF_PYTEST_COVERAGE": "0",
            "CI": "false",
            "UV_SERIAL_EXIT": str(serial_exit),
            "UV_CAPTURED_ARGS": str(captured_args),
            "UV_DIAGNOSTIC_ARGS": str(captured_diagnostic_args),
            "UV_COUNT_FILE": str(invocation_count),
        },
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )

    assert result.returncode == 1
    calls = captured_args.read_text(encoding="utf-8").splitlines()
    assert len(calls) == 2
    assert "-n 2" in calls[0]
    expected_dist = "worksteal" if shard_count > 1 else "load"
    assert f"--dist {expected_dist}" in calls[0]
    assert calls[1].split()[2].startswith("-")
    assert "-p timeout --timeout=300" in calls[1]
    assert "tests/dev" in calls[1]
    padded_serial_call = f" {calls[1]} "
    assert " -n " not in padded_serial_call
    assert " --dist " not in padded_serial_call
    assert "-n 2" not in calls[1]
    assert "pytest-xdist disabled" in result.stderr
    assert "parallel diagnostic observed" in result.stderr
    assert "serial diagnostic observed" in result.stderr
    diagnostic_calls = captured_diagnostic_args.read_text(encoding="utf-8").splitlines()
    assert len(diagnostic_calls) == 2
    assert "--pytest-exit-code 1" in diagnostic_calls[0]
    assert f"--pytest-exit-code {serial_exit}" in diagnostic_calls[1]
    assert "--requested-workers 2" in diagnostic_calls[0]
    assert "--requested-workers 1" in diagnostic_calls[1]
    assert "--execution-mode no-xdist" in diagnostic_calls[1]
    assert f"--serialized-ok {str(serial_exit == 0).lower()}" in diagnostic_calls[1]
    if shard_count > 1:
        assert "--splits 4 --group 3" in calls[0]
        assert "--splits 4 --group 3" in calls[1]


def test_xdist_race_validation_wraps_parallel_tests_and_artifact_scan() -> None:
    """The stress route should force high xdist concurrency and scan shared outputs."""

    script_text = RUN_XDIST_RACE_VALIDATION.read_text(encoding="utf-8")

    assert 'workers="${XDIST_RACE_WORKERS:-32}"' in script_text
    assert 'export PYTEST_NUM_WORKERS="$workers"' in script_text
    assert 'export PYTEST_XDIST_DIST="${PYTEST_XDIST_DIST:-worksteal}"' in script_text
    assert 'export PYTEST_FAST_FAIL="${PYTEST_FAST_FAIL:-0}"' in script_text
    assert 'export PYTEST_ORDER_MODE="${PYTEST_ORDER_MODE:-none}"' in script_text
    assert "run_compact_validation.py" in script_text
    assert "--json" in script_text
    assert '"$SCRIPT_DIR/run_tests_parallel.sh" "${pytest_args[@]}"' in script_text
    assert "diagnose_xdist_crash.py" in script_text
    assert "--pytest-exit-code" in script_text
    assert '--execution-mode "$execution_mode"' in script_text
    assert 'payload.get("timed_out") is True' in script_text
    assert "check_xdist_race_artifacts.py" in script_text
    assert "--baseline-json" in script_text


@pytest.mark.parametrize(
    ("compact_timed_out", "log_mode", "expected_execution_mode"),
    [
        (True, "serial", "no-xdist"),
        (True, "xdist", "xdist"),
        (True, "missing", None),
        (True, "missing-path", None),
        (True, "both", None),
        (True, "duplicate", None),
        (True, "spoofed", None),
        (True, "truncated-prefix", None),
        (True, "truncated-suffix", None),
        (True, "empty-dist", None),
        (True, "serial-then-truncated", None),
        (True, "truncated-then-serial", None),
        (True, "xdist-then-truncated", None),
        (True, "truncated-then-xdist", None),
        (True, "prefix-only", None),
        (True, "whitespace-dist", None),
        (True, "malformed-serial", None),
        (True, "duplicate-serial", None),
        (True, "both-reversed", None),
        (True, "serial-then-prefix", None),
        (True, "prefix-then-serial", None),
        (True, "xdist-then-prefix", None),
        (True, "prefix-then-xdist", None),
        (True, "serial-then-empty", None),
        (True, "empty-then-serial", None),
        (True, "xdist-then-empty", None),
        (True, "empty-then-xdist", None),
        (True, "serial-then-malformed", None),
        (True, "malformed-then-xdist", None),
        (True, "serial-with-noise", "no-xdist"),
        (True, "xdist-with-noise", "xdist"),
        (True, "serial-crlf", "no-xdist"),
        (True, "xdist-crlf", "xdist"),
        (True, "serial-no-final-newline", "no-xdist"),
        (True, "xdist-no-final-newline", "xdist"),
        (True, "custom-dist", "xdist"),
        (False, "serial", None),
    ],
)
def test_xdist_race_validation_uses_compact_timeout_and_execution_mode(
    tmp_path: Path,
    compact_timed_out: bool,
    log_mode: str,
    expected_execution_mode: str | None,
) -> None:
    """Outer diagnosis follows compact truth and unique recorded pytest mode."""

    fake_uv = tmp_path / "uv"
    diagnostic_args = tmp_path / "diagnostic-args.txt"
    artifact_dir = tmp_path / "artifacts"
    serial = "Resolved pytest execution mode: in-process serial (pytest-xdist disabled)."
    xdist = "Resolved pytest execution mode: pytest-xdist (dist=worksteal)."
    truncated = "Resolved pytest execution mode: pytest-xdist (dist="
    prefix = "Resolved pytest execution mode:"
    empty = "Resolved pytest execution mode: pytest-xdist (dist=)."
    malformed = f"{prefix} unrecognized mode"
    noise = f"unrelated output\ntest output: {xdist}\n {serial}\nResolved pytest execution mode"
    logs = {
        "serial": f"{serial}\n",
        "xdist": f"{xdist}\n",
        "both": f"{serial}\n{xdist}",
        "duplicate": f"{xdist}\n{xdist}",
        "spoofed": f"test output: {xdist}",
        "truncated-prefix": truncated,
        "truncated-suffix": xdist[:-1],
        "empty-dist": empty,
        "serial-then-truncated": f"{serial}\n{truncated}",
        "truncated-then-serial": f"{truncated}\n{serial}",
        "xdist-then-truncated": f"{xdist}\n{truncated}",
        "truncated-then-xdist": f"{truncated}\n{xdist}",
        "prefix-only": prefix,
        "whitespace-dist": "Resolved pytest execution mode: pytest-xdist (dist= \t ).",
        "malformed-serial": serial[:-1],
        "duplicate-serial": f"{serial}\n{serial}",
        "both-reversed": f"{xdist}\n{serial}",
        "serial-then-prefix": f"{serial}\n{prefix}",
        "prefix-then-serial": f"{prefix}\n{serial}",
        "xdist-then-prefix": f"{xdist}\n{prefix}",
        "prefix-then-xdist": f"{prefix}\n{xdist}",
        "serial-then-empty": f"{serial}\n{empty}",
        "empty-then-serial": f"{empty}\n{serial}",
        "xdist-then-empty": f"{xdist}\n{empty}",
        "empty-then-xdist": f"{empty}\n{xdist}",
        "serial-then-malformed": f"{serial}\n{malformed}",
        "malformed-then-xdist": f"{malformed}\n{xdist}",
        "serial-with-noise": f"{noise}\n{serial}\n{noise}\n",
        "xdist-with-noise": f"{noise}\n{xdist}\n{noise}\n",
        "serial-crlf": f"{serial}\r\n",
        "xdist-crlf": f"{xdist}\r\n",
        "serial-no-final-newline": serial,
        "xdist-no-final-newline": xdist,
        "custom-dist": "Resolved pytest execution mode: pytest-xdist (dist= custom-value ).",
    }
    if log_mode not in {"missing", "missing-path"}:
        artifact_dir.mkdir()
        (artifact_dir / "compact.log").write_bytes(logs[log_mode].encode("utf-8"))
    fake_uv.write_text(
        """#!/usr/bin/env bash
set -euo pipefail

case "$*" in
  *check_xdist_race_artifacts.py*)
    exit 0
    ;;
  *run_compact_validation.py*)
    mkdir -p "$UV_ARTIFACT_DIR"
    log_path="$UV_ARTIFACT_DIR/compact.log"
    summary_log_path="$log_path"
    if [[ "$UV_LOG_MODE" == "missing-path" ]]; then
      summary_log_path=""
    fi
    printf '{"schema":"compact_validation_summary.v2","exit_code":124,"timed_out":%s,"log_path":"%s"}\\n' "$UV_COMPACT_TIMED_OUT" "$summary_log_path"
    exit 124
    ;;
  *diagnose_xdist_crash.py*)
    printf '%s\\n' "$*" > "$UV_DIAGNOSTIC_ARGS"
    exit 0
    ;;
  *)
    echo "unexpected uv invocation: $*" >&2
    exit 99
    ;;
esac
""",
        encoding="utf-8",
    )
    fake_uv.chmod(0o755)

    result = subprocess.run(
        [
            str(RUN_XDIST_RACE_VALIDATION),
            "--workers",
            "auto",
            "--timeout-seconds",
            "1",
            "--artifact-dir",
            str(artifact_dir),
        ],
        cwd=ROOT,
        env={
            **os.environ,
            "PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}",
            "UV_ARTIFACT_DIR": str(artifact_dir),
            "UV_COMPACT_TIMED_OUT": json.dumps(compact_timed_out).lower(),
            "UV_DIAGNOSTIC_ARGS": str(diagnostic_args),
            "UV_LOG_MODE": log_mode,
        },
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )

    assert result.returncode == 124
    if expected_execution_mode is not None:
        diagnostic_call = diagnostic_args.read_text(encoding="utf-8")
        assert f"--execution-mode {expected_execution_mode}" in diagnostic_call
        assert "--requested-workers auto" in diagnostic_call
        assert "--dist-mode worksteal" in diagnostic_call
        assert "--pytest-exit-code 124" in diagnostic_call
    else:
        assert not diagnostic_args.exists()
        if compact_timed_out:
            assert "diagnostic unavailable" in result.stderr
            if log_mode not in {"missing", "missing-path"}:
                assert (
                    "xdist race timeout diagnostic unavailable: "
                    "pytest execution mode was not uniquely recorded."
                ) in result.stderr
        else:
            assert "did not report timed_out=true" in result.stderr


def test_xdist_race_validation_rejects_invalid_worker_value() -> None:
    """Invalid stress worker counts should fail before running uv or pytest."""

    result = subprocess.run(
        [str(RUN_XDIST_RACE_VALIDATION), "--workers", "12bad", "tests/dev"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )

    assert result.returncode == 2
    assert "--workers must be a positive integer or 'auto'." in result.stderr
    assert "uv run" not in result.stderr


def test_xdist_race_validation_rejects_missing_option_value() -> None:
    """Stress wrapper options should fail cleanly when the value is omitted."""

    result = subprocess.run(
        [str(RUN_XDIST_RACE_VALIDATION), "--workers"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )

    assert result.returncode == 2
    assert "--workers requires a non-empty value." in result.stderr
    assert "shift" not in result.stderr


def test_ci_driver_typecheck_phase_is_explicitly_advisory() -> None:
    """Typecheck phase should report findings without becoming a merge gate."""

    script_text = CI_DRIVER.read_text(encoding="utf-8")

    assert "Ty type check (advisory; reports findings but exits zero)" in script_text
    assert "Running ty in advisory mode (--exit-zero)" in script_text
    assert "findings are reported but do not fail this phase" in script_text
    assert "uvx ty@0.0.58 check . --exit-zero" in script_text


def test_ci_driver_test_phase_runs_benchmark_reconciliation_guard() -> None:
    """Fast-feedback must not silently skip frozen-trace reconciliation tests."""

    script_text = CI_DRIVER.read_text(encoding="utf-8")

    assert "run_fast_feedback_benchmark_reconciliation_guard()" in script_text
    assert "Running fast-feedback benchmark reconciliation guard" in script_text
    assert "tests/benchmark/test_frozen_trace_reconciliation.py" in script_text
    assert "tests/benchmark/test_safety_wrapper_ablation_manifest.py" in script_text
    assert '[[ "$shard_index" != "1" ]]' in script_text
    assert "$SCRIPT_DIR/check_event_ledger_reconciliation_guard.sh" in script_text
    assert "run_fast_feedback_benchmark_reconciliation_guard" in script_text
    assert (
        '"$SCRIPT_DIR/run_tests_parallel.sh" --ignore=tests/examples/test_examples_run.py'
        in script_text
    )


def test_run_ci_local_loads_default_phases_from_ci_driver() -> None:
    """Avoid duplicating the canonical CI phase list in the local wrapper."""

    script_text = RUN_CI_LOCAL.read_text(encoding="utf-8")

    assert "scripts/dev/ci_driver.sh --list-phases" in script_text
    assert 'mapfile -t default_phases < <("$SCRIPT_DIR/ci_driver.sh" --list-phases)' in script_text
    assert "mapfile -t phases < <(load_default_phases)" in script_text
    assert 'phases=("lint" "typecheck" "test" "smoke" "artifact-policy")' not in script_text


def test_run_ci_local_exposes_fast_repeat_mode_with_timed_setup() -> None:
    """Local CI repeats should be able to skip setup after dependencies are current."""

    script_text = RUN_CI_LOCAL.read_text(encoding="utf-8")
    normalized_script = " ".join(script_text.replace("\\\n", " ").split())

    assert "--no-setup" in script_text
    assert 'run_setup="1"' in script_text
    assert 'run_setup="0"' in script_text
    assert 'if [[ "$run_setup" == "1" ]]' in script_text
    assert (
        'bash "$SCRIPT_DIR/ci_step_timer.sh" "Sync dependencies (locked)" '
        "uv sync --all-extras --frozen"
    ) in normalized_script
    assert (
        'bash "$SCRIPT_DIR/ci_step_timer.sh" "Migrate legacy artifacts into canonical root" '
        "uv run python scripts/tools/migrate_artifacts.py"
    ) in normalized_script


def test_pr_ready_check_records_freshness_after_successful_gates() -> None:
    """The PR-ready wrapper should record the freshness stamp its consumers require.

    `gh-pr-opener` treats a matching readiness stamp as the handoff proof, so a
    successful `pr_ready_check.sh` run should write that stamp without requiring
    a separate manual command.
    """

    script_text = PR_READY_CHECK.read_text(encoding="utf-8")

    expected_gates = [
        'uv run python "$SCRIPT_DIR/check_pr_followups.py" "${followup_args[@]}"',
        '"$SCRIPT_DIR/ruff_fix_format.sh" "${format_changed_files[@]}"',
        '"$SCRIPT_DIR/run_tests_parallel.sh"',
        '"$SCRIPT_DIR/check_changed_coverage.sh"',
        '"$SCRIPT_DIR/check_docstring_todos_diff.sh"',
        '"$SCRIPT_DIR/check_docstring_todos_ratchet.sh"',
        'uv run python "$SCRIPT_DIR/check_optional_import_pr_freshness.py" --base-ref "$BASE_REF"',
    ]
    for gate in expected_gates:
        assert gate in script_text
    assert "run_pr_ready_lane core env" in script_text
    assert "ROBOT_SF_PYTEST_COVERAGE=1" in script_text
    assert "ROBOT_SF_TEST_LANE=core" in script_text
    assert '"$SCRIPT_DIR/run_tests_parallel.sh" --lane core' in script_text
    assert "run_pr_ready_lane optional env" in script_text
    assert '"PYTEST_ADDOPTS=$optional_pytest_addopts"' in script_text
    assert "ROBOT_SF_TEST_LANE=optional" in script_text
    assert '"$SCRIPT_DIR/run_tests_parallel.sh" --lane optional' in script_text
    assert "trap 'handle_pr_ready_signal SIGTERM 15' TERM" in script_text
    assert "pr_ready_termination.py" in script_text
    assert "Optional-extra changed files requiring the predictive lane" in script_text
    assert "No changed files require the optional-extra lane." in script_text
    assert 'git diff --name-only --diff-filter=ACDMRT "$BASE_REF...HEAD"' in script_text
    assert "format_changed_files=()" in script_text
    assert '[[ "$changed_file" == *.py && -f "$changed_file" ]]' in script_text
    freshness_call = 'uv run python "$SCRIPT_DIR/pr_ready_freshness.py" "${freshness_args[@]}"'
    assert 'freshness_args=(write --base-ref "$BASE_REF")' in script_text
    assert freshness_call in script_text
    assert script_text.rfind(freshness_call) > max(
        script_text.rfind(gate) for gate in expected_gates
    )
    assert "followup_args=()" in script_text
    assert "followup_args+=(--require-body)" in script_text
    assert script_text.find("followup_args+=(--require-body)") < script_text.find(
        'uv run python "$SCRIPT_DIR/check_pr_followups.py" "${followup_args[@]}"'
    )


def test_pr_ready_check_registration_and_count_contracts_are_explicit() -> None:
    """Readiness must serialize launcher registration and document reproducible count scopes."""
    script_text = PR_READY_CHECK.read_text(encoding="utf-8")
    local_ci_text = (ROOT / "docs" / "dev" / "local_ci.md").read_text(encoding="utf-8")
    scripts_readme_text = (ROOT / "scripts" / "dev" / "README.md").read_text(encoding="utf-8")

    for marker in (
        'pr_ready_child_registration_state="not_started"',
        'pr_ready_child_registration_state="registering"',
        'pr_ready_child_registration_state="registered"',
        'if [[ "$pr_ready_child_registration_state" == "registering" ]]',
        '--child-registration-state "$pr_ready_child_registration_state"',
    ):
        assert marker in script_text
    assert script_text.find('pr_ready_child_registration_state="registering"') < script_text.find(
        "python3 - \"$@\" <<'PY' &"
    )
    registration_start = script_text.index("start_pr_ready_child()")
    registration_text = script_text[registration_start:]
    assert registration_text.find(
        'pr_ready_child_registration_state="registered"'
    ) < registration_text.find(
        'handle_pr_ready_signal "$pr_ready_pending_signal_name" "$pr_ready_pending_signal_number"'
    )

    assert "## Readiness count selectors" in local_ci_text
    for selector in (
        "tests/test_ci_script_contract.py",
        "tests/dev/test_pr_ready_preflight.py",
        "tests/dev/test_pr_ready_termination.py",
    ):
        assert selector in local_ci_text
    assert "--collect-only -q" in local_ci_text
    assert "child_registration_state: registered" in local_ci_text
    assert "foreground-only hosts" in local_ci_text
    assert "does not claim descendant cleanup" in local_ci_text
    assert "readiness-count-selectors" in scripts_readme_text


def test_pr_ready_check_captures_validated_base_sha_for_drift_guard(tmp_path: Path) -> None:
    """Issue #5782: the readiness gate must capture the concrete base SHA it validates
    against and run a final base-drift recheck before recording the freshness stamp.

    The drift guard compares the captured base SHA against the (moving) base ref
    again before the stamp is written, so a readiness stamp cannot stay green
    through a silent origin/main advance during the long lanes.
    """
    script_text = PR_READY_CHECK.read_text(encoding="utf-8")

    # The gate resolves the concrete base commit before the expensive lanes.
    assert (
        'VALIDATED_BASE_SHA="$(git rev-parse --verify --quiet "${BASE_REF}^{commit}"' in script_text
    )
    assert "Validated base SHA for this run" in script_text

    # The freshness stamp now records the resolved base SHA.
    assert 'freshness_args+=(--base-sha "$VALIDATED_BASE_SHA")' in script_text

    # A final lightweight drift recheck runs before the stamp is written.
    assert 'uv run python "$SCRIPT_DIR/check_base_drift.py"' in script_text
    assert "--validated-base-sha" in script_text
    assert "--changed-files" in script_text
    assert "revalidate against" in script_text
    # The drift recheck must sit before the freshness stamp write.
    drift_index = script_text.find('uv run python "$SCRIPT_DIR/check_base_drift.py"')
    freshness_write_index = script_text.find('uv run python "$SCRIPT_DIR/pr_ready_freshness.py"')
    assert 0 < drift_index < freshness_write_index, (
        "base-drift recheck must precede the stamp write"
    )


def test_pr_ready_check_exposes_final_committed_head_mode() -> None:
    """Final PR proof should fail closed on dirty trees and mark clean-tree stamps."""
    script_text = PR_READY_CHECK.read_text(encoding="utf-8")

    assert "PR_READY_MODE" in script_text
    assert "PR_READY_FINAL" in script_text
    assert ",," not in script_text
    assert "tr '[:upper:]' '[:lower:]'" in script_text
    assert "final) pr_ready_final=1" in script_text
    assert "interim) pr_ready_final=0" in script_text
    assert "Final PR readiness requires a clean non-ignored worktree" in script_text
    assert "recording interim PR readiness from a dirty non-ignored worktree" in script_text
    assert "--require-clean-tree" in script_text
    assert "pr_ready_freshness.py" in script_text


def test_pr_ready_check_fails_with_explicit_format_signal_before_clean_tree_tests() -> None:
    """A scoped format fix must fail with an explicit signal before clean-tree tests (issue #8971)."""
    script_text = PR_READY_CHECK.read_text(encoding="utf-8")

    assert "Ruff formatting changed tracked files in the working tree" in script_text
    assert "Commit the formatting changes, then rerun this readiness command" in script_text

    format_signal_index = script_text.find(
        "Ruff formatting changed tracked files in the working tree"
    )
    test_lane_index = script_text.find('"$SCRIPT_DIR/run_tests_parallel.sh" --lane core')
    assert 0 < format_signal_index < test_lane_index


def test_pr_ready_check_final_mode_runs_evidence_hygiene_contract() -> None:
    """Final local readiness must invoke the hosted evidence-hygiene contract (issue #7812)."""
    script_text = PR_READY_CHECK.read_text(encoding="utf-8")

    assert "pr_contract_check.py" in script_text
    assert "--changed-files-file" in script_text
    assert "Issue #7812" in script_text
    # The gate is bound to final readiness only.
    assert 'if [[ "$pr_ready_final" == "1" ]]; then' in script_text
    # The evidence-hygiene invocation must appear after the followups gate.
    followups_index = script_text.find("check_pr_followups.py")
    contract_index = script_text.find("pr_contract_check.py")
    assert 0 < followups_index < contract_index


def test_pr_contract_workflow_runs_advisory_pr_body_checker() -> None:
    """The consolidated PR workflow retains advisory body and follow-up checks."""
    workflow_text = PR_BODY_CONTRACTS_WORKFLOW.read_text(encoding="utf-8")

    assert "pull_request:" in workflow_text
    assert "scripts/ci/collect_pr_files.py" in workflow_text
    assert "--out-changed-files" in workflow_text
    assert "gh api --paginate" not in workflow_text
    assert "pr_changed_files.txt" in workflow_text
    assert "scripts/dev/check_pr_followups.py" in workflow_text
    assert "--advisory" in workflow_text
    for flag in (
        "--github-event-path",
        "--changed-files-file",
        "--require-body",
        "--require-substantive-body",
        "--require-open-issues",
    ):
        assert flag in workflow_text


def test_pr_ready_check_final_mode_preflights_analytics_dependencies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Final PR proof should fail early when analytics extras are missing."""
    # A final-readiness parent may skip its own preflights; this child contract
    # must still exercise the analytics-preflight branch it is testing.
    monkeypatch.setenv("PR_READY_SKIP_PREFLIGHT", "1")
    repo = tmp_path / "repo"
    stale_repo = tmp_path / "stale-repo"
    script_dir = repo / "scripts" / "dev"
    fake_bin = repo / "fake-bin"
    script_dir.mkdir(parents=True)
    fake_bin.mkdir()

    for script_name in ("pr_ready_check.sh", "common_setup.sh"):
        source = ROOT / "scripts" / "dev" / script_name
        target = script_dir / script_name
        target.write_text(source.read_text(encoding="utf-8"), encoding="utf-8")
        target.chmod(0o755)

    fake_uv = fake_bin / "uv"
    fake_uv.write_text(
        "\n".join(
            [
                "#!/usr/bin/env bash",
                'if [[ "$1" == "run" && "$2" == "python" ]]; then',
                "  echo 'duckdb, pyarrow, pandas'",
                "  exit 1",
                "fi",
                "echo 'unexpected uv invocation' >&2",
                "exit 99",
            ]
        ),
        encoding="utf-8",
    )
    fake_uv.chmod(0o755)

    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True, text=True)
    configure_git_identity(repo, name="Agent", email="agent@example.invalid")
    subprocess.run(["git", "add", "."], cwd=repo, check=True, capture_output=True, text=True)
    subprocess.run(
        ["git", "commit", "-m", "test fixture"],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    )
    stale_repo.mkdir()
    subprocess.run(["git", "init"], cwd=stale_repo, check=True, capture_output=True, text=True)
    (stale_repo / "untracked-marker").write_text("stale outer checkout\n", encoding="utf-8")

    result = subprocess.run(
        [str(script_dir / "pr_ready_check.sh")],
        cwd=repo,
        env={
            **os.environ,
            "PATH": f"{fake_bin}{os.pathsep}{os.environ['PATH']}",
            "PR_READY_MODE": "final",
            "PR_READY_SKIP_PREFLIGHT": "0",
            "BASE_REF": "origin/main",
            "REPO_ROOT": str(stale_repo),
        },
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )

    assert result.returncode == 2
    assert "Final PR readiness requires analytics dependencies" in result.stderr
    assert "uv sync --all-extras" in result.stderr
    assert "duckdb, pyarrow, pandas" in result.stderr
    assert "ruff_fix_format" not in result.stderr


def test_pr_ready_check_rejects_process_substitution_body_paths(tmp_path: Path) -> None:
    """Process substitution fails at the wrapper boundary; regular files reach preflight."""
    repo = tmp_path / "repo"
    script_dir = repo / "scripts" / "dev"
    fake_bin = repo / "fake-bin"
    script_dir.mkdir(parents=True)
    fake_bin.mkdir()

    for script_name in ("pr_ready_check.sh", "common_setup.sh"):
        source = ROOT / "scripts" / "dev" / script_name
        target = script_dir / script_name
        target.write_text(source.read_text(encoding="utf-8"), encoding="utf-8")
        target.chmod(0o755)

    fake_uv = fake_bin / "uv"
    fake_uv.write_text(
        "#!/usr/bin/env bash\necho 'duckdb, pyarrow, pandas' >&2\nexit 1\n",
        encoding="utf-8",
    )
    fake_uv.chmod(0o755)

    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True, text=True)
    subprocess.run(["git", "add", "."], cwd=repo, check=True, capture_output=True, text=True)
    subprocess.run(
        [
            "git",
            "-c",
            "user.email=agent@example.invalid",
            "-c",
            "user.name=Agent",
            "commit",
            "-m",
            "fixture",
        ],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    )
    env = {
        **os.environ,
        "PATH": f"{fake_bin}{os.pathsep}{os.environ['PATH']}",
        "BASE_REF": "HEAD",
        "PR_READY_MODE": "final",
        "PR_READY_SKIP_PREFLIGHT": "0",
    }

    process_substitution = subprocess.run(
        [
            "bash",
            "-c",
            'body_source=<(printf "## Summary\\nbody\\n"); PR_READY_PR_BODY_FILE="$body_source" "$1"',
            "bash",
            str(script_dir / "pr_ready_check.sh"),
        ],
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )

    assert process_substitution.returncode == 2
    assert (
        "PR_READY_PR_BODY_FILE must name an existing readable regular file"
        in process_substitution.stderr
    )
    assert "Process-substitution paths are not supported" in process_substitution.stderr
    assert "mktemp" in process_substitution.stderr
    assert "Final PR readiness requires analytics dependencies" not in process_substitution.stderr

    body_file = tmp_path / "pr-body.md"
    body_file.write_text("## Summary\nbody\n", encoding="utf-8")
    regular_file = subprocess.run(
        [str(script_dir / "pr_ready_check.sh")],
        cwd=repo,
        env={**env, "PR_READY_PR_BODY_FILE": str(body_file)},
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )

    assert regular_file.returncode == 2
    assert "Final PR readiness requires analytics dependencies" in regular_file.stderr
    assert (
        "PR_READY_PR_BODY_FILE must name an existing readable regular file"
        not in regular_file.stderr
    )


def test_pr_ready_check_help_long() -> None:
    """pr_ready_check.sh --help prints usage and exits 0."""
    result = subprocess.run(
        [str(PR_READY_CHECK), "--help"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0
    assert "Usage:" in result.stdout
    assert "BASE_REF" in result.stdout
    assert "PR_READY_MODE" in result.stdout
    assert "PR_READY_FINAL" in result.stdout
    assert "PR_READY_PR_BODY_FILE" in result.stdout


def test_pr_ready_check_help_short() -> None:
    """pr_ready_check.sh -h prints usage and exits 0."""
    result = subprocess.run(
        [str(PR_READY_CHECK), "-h"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0
    assert "Usage:" in result.stdout
    assert "BASE_REF" in result.stdout


def test_pr_ready_check_help_does_not_invoke_gates(tmp_path: Path) -> None:
    """--help should exit 0 before reaching heavy gate commands (uv, ruff, pytest)."""
    repo = tmp_path / "repo"
    script_dir = repo / "scripts" / "dev"
    fake_bin = repo / "fake-bin"
    script_dir.mkdir(parents=True)
    fake_bin.mkdir()

    for script_name in ("pr_ready_check.sh", "common_setup.sh"):
        source = ROOT / "scripts" / "dev" / script_name
        target = script_dir / script_name
        target.write_text(source.read_text(encoding="utf-8"), encoding="utf-8")
        target.chmod(0o755)

    fake_uv = fake_bin / "uv"
    fake_uv.write_text(
        '#!/usr/bin/env bash\necho "uv should not be called for --help" >&2\nexit 99\n',
        encoding="utf-8",
    )
    fake_uv.chmod(0o755)

    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True, text=True)
    configure_git_identity(repo, name="Agent", email="agent@example.invalid")
    subprocess.run(["git", "add", "."], cwd=repo, check=True, capture_output=True, text=True)
    subprocess.run(
        ["git", "commit", "-m", "test fixture"],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    )

    result = subprocess.run(
        [str(script_dir / "pr_ready_check.sh"), "--help"],
        cwd=repo,
        env={
            **os.environ,
            "PATH": f"{fake_bin}{os.pathsep}{os.environ['PATH']}",
        },
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )

    assert result.returncode == 0
    assert "Usage:" in result.stdout
    assert "BASE_REF" in result.stdout
    assert "PR_READY_MODE" in result.stdout
    assert "PR_READY_FINAL" in result.stdout
    assert "PR_READY_PR_BODY_FILE" in result.stdout
    assert "uv should not be called" not in result.stderr


def test_worktree_shared_venv_helper_pins_current_checkout_imports() -> None:
    """Shared-venv validation must import from the active worktree, not the owning checkout."""
    script_text = RUN_WORKTREE_SHARED_VENV.read_text(encoding="utf-8")

    assert 'repo_root="$(git rev-parse --show-toplevel)"' in script_text
    assert 'main_repo_root="$(cd "$git_common_dir/.." && pwd)"' in script_text
    assert 'if [[ -n "$venv_override" ]]; then' in script_text
    assert 'elif [[ -x "$repo_root/.venv/bin/python" ]]; then' in script_text
    assert 'venv_path="$repo_root/.venv"' in script_text
    assert 'venv_path="$main_repo_root/.venv"' in script_text
    assert 'export UV_PROJECT_ENVIRONMENT="$venv_path"' in script_text
    assert "export UV_NO_SYNC=1" in script_text
    assert (
        'export PYTHONPATH="$repo_root:$repo_root/fast-pysf${PYTHONPATH:+:$PYTHONPATH}"'
        in script_text
    )
    assert 'exec uv run "${cmd[@]}"' in script_text


def test_worktree_shared_venv_helper_isolates_linked_worktree_coverage() -> None:
    """Linked worktrees should not share the default coverage database."""
    script_text = RUN_WORKTREE_SHARED_VENV.read_text(encoding="utf-8")

    assert 'if [[ -z "${COVERAGE_FILE:-}" && "$git_common_dir" != "$repo_root/.git" ]]' in (
        script_text
    )
    assert "git hash-object --stdin" in script_text
    assert "cut -c1-12" in script_text
    assert 'export COVERAGE_FILE="$repo_root/output/coverage/.coverage.${worktree_id}"' in (
        script_text
    )


def test_worktree_shared_venv_helper_has_valid_shell_and_help() -> None:
    """The shared-venv helper should be shell-valid and document its safety boundary."""
    syntax = subprocess.run(
        ["bash", "-n", str(RUN_WORKTREE_SHARED_VENV)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert syntax.returncode == 0, syntax.stderr

    help_result = subprocess.run(
        [str(RUN_WORKTREE_SHARED_VENV), "--help"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert help_result.returncode == 0
    assert "PYTHONPATH=$PWD:$PWD/fast-pysf" in help_result.stdout
    assert "UV_PROJECT_ENVIRONMENT" in help_result.stdout
    assert "UV_NO_SYNC=1" in help_result.stdout
    assert "Do not start a fresh linked-worktree command with bare `uv run`" in help_result.stdout
    assert "COVERAGE_FILE" in help_result.stdout
    assert "full local .venv" in help_result.stdout
    assert "--profile NAME" in help_result.stdout
    assert "all-extras" in help_result.stdout


def test_worktree_shared_venv_helper_fails_for_missing_shared_env(tmp_path: Path) -> None:
    """A missing shared env should fail before uv can fall back to an unintended checkout."""
    missing_venv = tmp_path / "missing-venv"

    result = subprocess.run(
        [str(RUN_WORKTREE_SHARED_VENV), "--venv", str(missing_venv), "--", "python", "-V"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )

    assert result.returncode == 2
    assert f"Shared virtualenv not found or incomplete: {missing_venv}" in result.stderr
    assert "Create it with 'uv sync --all-extras'" in result.stderr


def test_worktree_shared_venv_helper_reports_relative_missing_env() -> None:
    """Relative missing env paths should still use the helper's actionable error."""
    missing_venv = Path("does/not/exist")

    result = subprocess.run(
        [str(RUN_WORKTREE_SHARED_VENV), "--venv", str(missing_venv), "--", "python", "-V"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )

    assert result.returncode == 2
    assert f"Shared virtualenv not found or incomplete: {ROOT / missing_venv}" in result.stderr
    assert "cd:" not in result.stderr


def test_worktree_shared_venv_helper_has_freshness_check_wiring() -> None:
    """The shared-venv helper recognizes checkout-local source as authoritative (issue #6003)."""
    script_text = RUN_WORKTREE_SHARED_VENV.read_text(encoding="utf-8")

    # The freshness gate checks the installed package before making checkout source authoritative.
    assert "check_shared_venv_freshness()" in script_text
    assert 'local src_pkg="$repo_root/fast-pysf/pysocialforce"' in script_text
    assert "checkout source authoritative" in script_text
    assert "check_project_package_freshness()" in script_text
    assert "check_fast_pysf_runtime.py" in script_text
    assert "env -u PYTHONPATH" in script_text
    assert "uv sync --all-extras --reinstall-package robot-sf" in script_text
    # Standalone commands with a verified no-project-import boundary remain supported.
    assert "--standalone" in script_text
    assert 'if [[ -z "$standalone" ]]; then' in script_text
    # The gate is skippable for advanced users with a confirmed-matching env.
    assert "--no-freshness-check" in script_text
    assert "ROBOT_SF_VENV_FRESHNESS_CHECK:-" in script_text
    assert "ROBOT_SF_VENV_FRESHNESS_CHECK=skip" in script_text


def _make_freshness_fixture_repo(
    tmp_path: Path,
    *,
    installed_scene: str,
) -> tuple[Path, Path, dict[str, str]]:
    """Build a git repo + shared venv whose installed pysocialforce/scene.py is ``installed_scene``.

    The worktree source fast-pysf/pysocialforce/scene.py carries a newer API (normalize_integration_scheme)
    while the installed copy may or may not match it. The fixture also carries the canonical
    fast-pysf coherence checker and a small Python launcher so a fake ``uv`` proves whether the
    wrapper reached the underlying command or failed earlier in the freshness gate.
    """
    repo = tmp_path / "repo"
    fake_bin = repo / "fake-bin"
    venv = repo / ".venv"
    site_packages = venv / "lib" / "python3.12" / "site-packages"
    installed_pkg = site_packages / "pysocialforce"
    src_pkg = repo / "fast-pysf" / "pysocialforce"
    fake_bin.mkdir(parents=True)
    installed_pkg.mkdir(parents=True)
    src_pkg.mkdir(parents=True)
    (venv / "bin").mkdir(parents=True)
    checker = repo / "scripts" / "dev" / "check_fast_pysf_runtime.py"
    checker.parent.mkdir(parents=True)
    checker.write_text(
        (ROOT / "scripts" / "dev" / "check_fast_pysf_runtime.py").read_text(encoding="utf-8"),
        encoding="utf-8",
    )

    # Worktree source scene.py carries the newer API the helper must detect drift against.
    newer_scene = "def normalize_integration_scheme(value=None):\n    return value\n"
    runtime_api = "def social_force_gil_releasing_context():\n    return None\n"
    (src_pkg / "scene.py").write_text(newer_scene, encoding="utf-8")
    (src_pkg / "forces.py").write_text(runtime_api, encoding="utf-8")
    (src_pkg / "__init__.py").write_text("", encoding="utf-8")
    # Installed copy is whatever the caller passes (matching = fresh, divergent = stale).
    (installed_pkg / "scene.py").write_text(installed_scene, encoding="utf-8")
    (installed_pkg / "forces.py").write_text(runtime_api, encoding="utf-8")
    (installed_pkg / "__init__.py").write_text("", encoding="utf-8")
    (repo / ".gitignore").write_text(".venv/\n", encoding="utf-8")

    # Run the canonical checker with the fixture's installed package; other Python calls only
    # need a successful executable probe because fake uv owns the command outcome.
    py = venv / "bin" / "python"
    py.write_text(
        "#!/usr/bin/env bash\n"
        'if [[ "${1:-}" == *check_fast_pysf_runtime.py ]]; then\n'
        f"  export PYTHONPATH={shlex.quote(str(site_packages))}:${{PYTHONPATH:-}}\n"
        '  exec python3 "$@"\n'
        "fi\n"
        "exit 0\n",
        encoding="utf-8",
    )
    py.chmod(0o755)

    fake_uv = fake_bin / "uv"
    fake_uv.write_text(
        '#!/usr/bin/env bash\nprintf "uv-reached %s\\n" "$*" >&2\n'
        'printf "venv=%s\\n" "${UV_PROJECT_ENVIRONMENT-}" >&2\n'
        'printf "virtual_env=%s\\n" "${VIRTUAL_ENV-}" >&2\n'
        'printf "pythonpath=%s\\n" "${PYTHONPATH-}" >&2\nexit 7\n',
        encoding="utf-8",
    )
    fake_uv.chmod(0o755)

    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True, text=True)
    configure_git_identity(repo, name="Agent", email="agent@example.invalid")
    subprocess.run(["git", "add", "."], cwd=repo, check=True, capture_output=True, text=True)
    subprocess.run(
        ["git", "commit", "-m", "freshness fixture"],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    )

    env = {
        **os.environ,
        "PATH": f"{fake_bin}{os.pathsep}{os.environ['PATH']}",
    }
    env.pop("PYTHONPATH", None)
    return repo, venv, env


def _make_incomplete_profile_worktree(
    tmp_path: Path,
    *,
    recovery_heals: bool,
) -> tuple[Path, Path, Path, dict[str, str]]:
    """Build a linked worktree whose local .venv fails the core profile preflight.

    A stub recovery helper records every invocation and either repairs the local
    interpreter stub (``recovery_heals``) or leaves the profile incomplete while
    reporting success, so the wrapper's re-check decides the outcome.
    """
    matching_scene = "def normalize_integration_scheme(value=None):\n    return value\n"
    repo, _main_venv, env = _make_freshness_fixture_repo(tmp_path, installed_scene=matching_scene)
    recovery_log = tmp_path / "profile-completion.log"
    recovery_script = repo / "scripts" / "dev" / "recover_fast_pysf_worktree.sh"
    heal_step = ""
    if recovery_heals:
        heal_step = (
            "cat > .venv/bin/python <<'PY'\n"
            "#!/usr/bin/env bash\n"
            "exit 0\n"
            "PY\n"
            "chmod +x .venv/bin/python\n"
        )
    recovery_script.write_text(
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        f'printf "%s\\n" "$*" >> {shlex.quote(str(recovery_log))}\n'
        f"{heal_step}",
        encoding="utf-8",
    )
    recovery_script.chmod(0o755)
    subprocess.run(
        ["git", "add", str(recovery_script.relative_to(repo))],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    )
    subprocess.run(
        ["git", "commit", "-m", "fixture profile-completion helper"],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    )

    worktree = tmp_path / "worktree"
    subprocess.run(
        ["git", "worktree", "add", "--detach", str(worktree)],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    )
    local_python = worktree / ".venv" / "bin" / "python"
    local_python.parent.mkdir(parents=True)
    local_python.write_text(
        "#!/usr/bin/env bash\n"
        'if [[ "${1:-}" == *check_worktree_optional_deps.py ]]; then\n'
        '  printf "Missing optional imports: yaml\\n" >&2\n'
        "  exit 2\n"
        "fi\n"
        "exit 0\n",
        encoding="utf-8",
    )
    local_python.chmod(0o755)
    env = {**env, "ROBOT_SF_CI_MIN_FREE_BYTES": "0"}
    env.pop("ROBOT_SF_VENV_SELECTION_GATE_HELD", None)
    return worktree, recovery_log, local_python, env


@pytest.mark.parametrize("profile", ["core", "training"])
def test_worktree_shared_venv_self_heals_incomplete_profile_with_one_sync(
    tmp_path: Path, profile: str
) -> None:
    """Issue #8811: a profile-incomplete worktree env gets exactly one completion sync."""
    worktree, recovery_log, local_python, env = _make_incomplete_profile_worktree(
        tmp_path, recovery_heals=True
    )

    command = [str(RUN_WORKTREE_SHARED_VENV)]
    if profile != "core":
        command.extend(["--profile", profile])
    command.extend(["--", "python", "-V"])
    result = subprocess.run(
        command,
        cwd=worktree,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )

    assert result.returncode == 7, result.stderr
    assert "Attempting one bounded completion sync" in result.stderr
    assert f"Shared-venv dependency profile '{profile}' completed" in result.stderr
    assert "uv-reached" in result.stderr
    recovery_calls = recovery_log.read_text(encoding="utf-8").splitlines()
    assert len(recovery_calls) == 1
    assert f"--profile {profile}" in recovery_calls[0]
    assert local_python.read_text(encoding="utf-8") == "#!/usr/bin/env bash\nexit 0\n"


def test_worktree_shared_venv_fails_closed_when_completion_sync_cannot_repair(
    tmp_path: Path,
) -> None:
    """Issue #8811: a completion sync that leaves the profile incomplete stays fail-closed."""
    worktree, recovery_log, _local_python, env = _make_incomplete_profile_worktree(
        tmp_path, recovery_heals=False
    )

    result = subprocess.run(
        [str(RUN_WORKTREE_SHARED_VENV), "--", "python", "-V"],
        cwd=worktree,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )

    assert result.returncode == 2
    assert "shared-venv dependency profile 'core' is incomplete" in result.stderr
    assert "Missing optional imports: yaml" in result.stderr
    assert "bootstrap_worktree.sh" in result.stderr
    assert "uv-reached" not in result.stderr
    assert len(recovery_log.read_text(encoding="utf-8").splitlines()) == 1


def test_worktree_shared_venv_does_not_completion_sync_explicit_venv(
    tmp_path: Path,
) -> None:
    """Issue #8811: an explicit --venv stays authoritative and is never completion-synced."""
    worktree, recovery_log, _local_python, env = _make_incomplete_profile_worktree(
        tmp_path, recovery_heals=True
    )

    result = subprocess.run(
        [
            str(RUN_WORKTREE_SHARED_VENV),
            "--venv",
            str(worktree / ".venv"),
            "--",
            "python",
            "-V",
        ],
        cwd=worktree,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )

    assert result.returncode == 2
    assert "shared-venv dependency profile 'core' is incomplete" in result.stderr
    assert "bootstrap_worktree.sh" in result.stderr
    assert not recovery_log.exists()


def test_worktree_shared_venv_rejects_stale_installed_copy(
    tmp_path: Path,
) -> None:
    """Interpreter commands fail closed before stale installed code can run (issue #8337)."""
    repo, venv, env = _make_freshness_fixture_repo(
        tmp_path,
        installed_scene="# stale install without normalize_integration_scheme\n",
    )

    result = subprocess.run(
        [
            str(RUN_WORKTREE_SHARED_VENV),
            "--venv",
            str(venv),
            "--",
            "python",
            "-c",
            "from pysocialforce.scene import normalize_integration_scheme",
        ],
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )

    assert result.returncode == 2
    assert "ERROR: shared-venv project package freshness preflight failed" in result.stderr
    assert "installed pysocialforce package is stale" in result.stderr
    assert "uv sync --all-extras --reinstall-package robot-sf" in result.stderr
    assert "uv-reached" not in result.stderr


def test_worktree_shared_venv_rejects_stale_copy_for_nested_uv_python(
    tmp_path: Path,
) -> None:
    """Nested ``uv run python`` commands use the same interpreter freshness guard."""
    repo, venv, env = _make_freshness_fixture_repo(
        tmp_path,
        installed_scene="# stale install without normalize_integration_scheme\n",
    )

    result = subprocess.run(
        [str(RUN_WORKTREE_SHARED_VENV), "--venv", str(venv), "--", "uv", "run", "python", "-V"],
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )

    assert result.returncode == 2
    assert "installed pysocialforce package is stale" in result.stderr
    assert "uv-reached" not in result.stderr


def test_worktree_shared_venv_freshness_check_passes_on_fresh_env(
    tmp_path: Path,
) -> None:
    """A shared env whose installed pysocialforce matches the source must proceed to the command."""
    matching_scene = "def normalize_integration_scheme(value=None):\n    return value\n"
    repo, venv, env = _make_freshness_fixture_repo(tmp_path, installed_scene=matching_scene)

    result = subprocess.run(
        [
            str(RUN_WORKTREE_SHARED_VENV),
            "--venv",
            str(venv),
            "--",
            "python",
            "-V",
        ],
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )

    # The freshness gate passes, so the helper reaches the underlying command (fake uv exits 7).
    assert result.returncode == 7
    assert "uv-reached" in result.stderr
    assert "Shared-venv project package freshness preflight passed" in result.stderr
    assert "Shared virtualenv is stale" not in result.stderr


def test_worktree_shared_venv_prefers_initialized_local_env(tmp_path: Path) -> None:
    """A linked worktree selects its usable local env before a stale main env (issue #5984)."""
    matching_scene = "def normalize_integration_scheme(value=None):\n    return value\n"
    repo, main_venv, env = _make_freshness_fixture_repo(
        tmp_path,
        installed_scene="# stale main install\n",
    )
    worktree = tmp_path / "worktree"
    subprocess.run(
        ["git", "worktree", "add", "--detach", str(worktree)],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    )
    local_venv = worktree / ".venv"
    local_site_packages = local_venv / "lib" / "python3.12" / "site-packages" / "pysocialforce"
    local_site_packages.mkdir(parents=True)
    (local_venv / "bin").mkdir()
    local_python = local_venv / "bin" / "python"
    local_python.write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
    local_python.chmod(0o755)
    (local_site_packages / "scene.py").write_text(matching_scene, encoding="utf-8")
    (local_site_packages / "__init__.py").write_text("", encoding="utf-8")

    result = subprocess.run(
        [str(RUN_WORKTREE_SHARED_VENV), "--", "python", "-V"],
        cwd=worktree,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )

    assert result.returncode == 7
    assert f"venv={local_venv}" in result.stderr
    assert f"venv={main_venv}" not in result.stderr
    assert "Shared virtualenv is stale" not in result.stderr


def test_worktree_shared_venv_explicit_override_shadows_incomplete_local_env(
    tmp_path: Path,
) -> None:
    """Issue #7823: an explicit --venv stays authoritative over an incomplete local .venv."""
    matching_scene = "def normalize_integration_scheme(value=None):\n    return value\n"
    repo, main_venv, env = _make_freshness_fixture_repo(tmp_path, installed_scene=matching_scene)
    # Add a diagnostic only for this precedence assertion; other freshness fixtures stay unchanged.
    fake_uv = repo / "fake-bin" / "uv"
    fake_uv.write_text(
        fake_uv.read_text(encoding="utf-8").replace(
            "exit 7",
            'echo "virtual_env=${VIRTUAL_ENV-}" >&2; exit 7',
            1,
        ),
        encoding="utf-8",
    )
    worktree = tmp_path / "worktree"
    subprocess.run(
        ["git", "worktree", "add", "--detach", str(worktree)],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    )
    # An incomplete worktree-local .venv must not shadow the explicit shared override.
    incomplete_local_venv = worktree / ".venv"
    (incomplete_local_venv / "bin").mkdir(parents=True)
    (incomplete_local_venv / "bin" / "python").write_text("not executable\n", encoding="utf-8")

    result = subprocess.run(
        [str(RUN_WORKTREE_SHARED_VENV), "--venv", str(main_venv), "--", "python", "-V"],
        cwd=worktree,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )

    assert result.returncode == 7
    assert f"venv={main_venv}" in result.stderr
    assert f"virtual_env={main_venv}" in result.stderr
    assert f"pythonpath={worktree}:{worktree / 'fast-pysf'}" in result.stderr
    wrapper_text = RUN_WORKTREE_SHARED_VENV.read_text(encoding="utf-8")
    assert 'export VIRTUAL_ENV="$venv_path"' in wrapper_text
    assert (
        'export PYTHONPATH="$repo_root:$repo_root/fast-pysf${PYTHONPATH:+:$PYTHONPATH}"'
        in wrapper_text
    )
    assert "Virtualenv not found or incomplete" not in result.stderr
    # The explicit shared override is authoritative: the command ran with the
    # shared env (uv-reached exit 7) rather than failing on the incomplete local.
    assert "uv-reached" in result.stderr


def _make_common_setup_venv_fixture(tmp_path: Path) -> tuple[Path, dict[str, str]]:
    """Build a tiny Git repo whose public Ruff helper exposes selected virtualenv state."""
    repo = tmp_path / "repo"
    script_dir = repo / "scripts" / "dev"
    fake_bin = repo / "fake-bin"
    local_venv = repo / ".venv"
    script_dir.mkdir(parents=True)
    fake_bin.mkdir()
    (local_venv / "bin").mkdir(parents=True)

    (script_dir / "common_setup.sh").write_text(
        COMMON_SETUP.read_text(encoding="utf-8"), encoding="utf-8"
    )
    (script_dir / "ruff_fix_format.sh").write_text(
        RUFF_FIX_FORMAT.read_text(encoding="utf-8"), encoding="utf-8"
    )
    (local_venv / "bin" / "activate").write_text(
        'export VIRTUAL_ENV="$REPO_ROOT/.venv"\n', encoding="utf-8"
    )
    fake_uv = fake_bin / "uv"
    fake_uv.write_text(
        "#!/usr/bin/env bash\n"
        'if [[ -n "${VIRTUAL_ENV:-}" && -n "${UV_PROJECT_ENVIRONMENT:-}" '
        '&& "$VIRTUAL_ENV" != "$UV_PROJECT_ENVIRONMENT" ]]; then\n'
        '  printf "virtualenv mismatch warning\\n" >&2\n'
        "fi\n"
        'printf "virtual_env=%s uv_project_environment=%s\\n" '
        '"${VIRTUAL_ENV:-}" "${UV_PROJECT_ENVIRONMENT:-}"\n',
        encoding="utf-8",
    )
    fake_uv.chmod(0o755)
    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True, text=True)
    env = {**os.environ, "PATH": f"{fake_bin}{os.pathsep}{os.environ['PATH']}"}
    return repo, env


def test_common_setup_restores_local_env_for_unmarked_foreign_virtualenv(tmp_path: Path) -> None:
    """Issue #7830: an unrelated active env must not override repository-local setup."""
    repo, env = _make_common_setup_venv_fixture(tmp_path)
    env["VIRTUAL_ENV"] = "/tmp/unrelated-foreign-venv"
    env["UV_PROJECT_ENVIRONMENT"] = "/tmp/unrelated-foreign-venv"
    env.pop("ROBOT_SF_EXPLICIT_VENV_OVERRIDE", None)

    result = subprocess.run(
        ["bash", str(repo / "scripts" / "dev" / "ruff_fix_format.sh")],
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )

    assert result.returncode == 0
    assert f"virtual_env={repo / '.venv'} uv_project_environment=" in result.stdout
    assert "mismatch warning" not in result.stderr


def test_common_setup_preserves_marked_explicit_shared_override(tmp_path: Path) -> None:
    """Issue #7830: a marked explicit override survives a real nested helper without warnings."""
    repo, env = _make_common_setup_venv_fixture(tmp_path)
    shared_venv = tmp_path / "shared-venv"
    env["VIRTUAL_ENV"] = str(shared_venv)
    env["UV_PROJECT_ENVIRONMENT"] = str(shared_venv)
    env["ROBOT_SF_EXPLICIT_VENV_OVERRIDE"] = str(shared_venv)

    result = subprocess.run(
        ["bash", str(repo / "scripts" / "dev" / "ruff_fix_format.sh")],
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )

    assert result.returncode == 0
    assert f"virtual_env={shared_venv} uv_project_environment={shared_venv}" in result.stdout
    assert result.stderr == ""


def test_worktree_shared_venv_marks_explicit_override_for_nested_helpers() -> None:
    """The wrapper must bind the preservation marker to the exact selected environment."""
    script_text = RUN_WORKTREE_SHARED_VENV.read_text(encoding="utf-8")

    assert 'export ROBOT_SF_EXPLICIT_VENV_OVERRIDE="$venv_path"' in script_text
    assert 'export VIRTUAL_ENV="$venv_path"' in script_text


def test_worktree_shared_venv_updates_interpreter_after_automatic_recovery(
    tmp_path: Path,
) -> None:
    """Automatic stale-package recovery must replace an inherited owning env (issue #8772)."""
    stale_scene = "# stale install without normalize_integration_scheme\n"
    repo, main_venv, env = _make_freshness_fixture_repo(tmp_path, installed_scene=stale_scene)

    recovery_script = repo / "scripts" / "dev" / "recover_fast_pysf_worktree.sh"
    recovery_script.write_text(
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        "mkdir -p .venv/bin\n"
        "cat > .venv/bin/python <<'PY'\n"
        "#!/usr/bin/env bash\n"
        "exit 0\n"
        "PY\n"
        "chmod +x .venv/bin/python\n",
        encoding="utf-8",
    )
    recovery_script.chmod(0o755)
    subprocess.run(
        ["git", "add", str(recovery_script.relative_to(repo))],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    )
    subprocess.run(
        ["git", "commit", "-m", "fixture recovery helper"],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    )

    worktree = tmp_path / "worktree"
    subprocess.run(
        ["git", "worktree", "add", "--detach", str(worktree)],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    )
    env = {
        **env,
        "VIRTUAL_ENV": str(main_venv),
        "UV_PROJECT_ENVIRONMENT": str(main_venv),
    }
    # A nested wrapper run must not inherit an outer gate marker; the gate is
    # per-invocation selection state, not an environment capability.
    env.pop("ROBOT_SF_VENV_SELECTION_GATE_HELD", None)

    result = subprocess.run(
        [str(RUN_WORKTREE_SHARED_VENV), "--", "python", "-V"],
        cwd=worktree,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )

    local_venv = worktree / ".venv"
    assert result.returncode == 7
    assert f"Automatic fast-pysf recovery selected worktree environment: {local_venv}" in (
        result.stderr
    )
    assert f"venv={local_venv}" in result.stderr
    assert f"virtual_env={local_venv}" in result.stderr
    assert f"virtual_env={main_venv}" not in result.stderr


def test_worktree_shared_venv_falls_back_to_main_env_without_local_env(tmp_path: Path) -> None:
    """A linked worktree without an executable local env selects the fresh main env (issue #5984)."""
    matching_scene = "def normalize_integration_scheme(value=None):\n    return value\n"
    repo, main_venv, env = _make_freshness_fixture_repo(tmp_path, installed_scene=matching_scene)
    worktree = tmp_path / "worktree"
    subprocess.run(
        ["git", "worktree", "add", "--detach", str(worktree)],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    )
    incomplete_local_venv = worktree / ".venv" / "bin"
    incomplete_local_venv.mkdir(parents=True)
    (incomplete_local_venv / "python").write_text("not executable\n", encoding="utf-8")

    result = subprocess.run(
        [str(RUN_WORKTREE_SHARED_VENV), "--", "python", "-V"],
        cwd=worktree,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )

    assert result.returncode == 7
    assert f"venv={main_venv}" in result.stderr
    assert "Shared virtualenv is stale" not in result.stderr


def test_worktree_shared_venv_freshness_check_flag_bypasses_stale_env(
    tmp_path: Path,
) -> None:
    """--no-freshness-check lets a confirmed-matching env skip the drift gate."""
    repo, venv, env = _make_freshness_fixture_repo(
        tmp_path,
        installed_scene="# stale install without normalize_integration_scheme\n",
    )

    result = subprocess.run(
        [
            str(RUN_WORKTREE_SHARED_VENV),
            "--venv",
            str(venv),
            "--no-freshness-check",
            "--",
            "python",
            "-V",
        ],
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )

    assert result.returncode == 7
    assert "uv-reached" in result.stderr
    assert "Shared virtualenv is stale" not in result.stderr


def test_worktree_shared_venv_standalone_mode_bypasses_stale_project_env(
    tmp_path: Path,
) -> None:
    """--standalone reaches dependency-light tools without exposing project source."""
    repo, venv, env = _make_freshness_fixture_repo(
        tmp_path,
        installed_scene="# stale install without normalize_integration_scheme\n",
    )

    result = subprocess.run(
        [
            str(RUN_WORKTREE_SHARED_VENV),
            "--venv",
            str(venv),
            "--standalone",
            "--",
            "python",
            "scripts/dev/check_docs_evidence_integrity.py",
            "--help",
        ],
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )

    assert result.returncode == 7
    assert "uv-reached" in result.stderr
    assert "Shared virtualenv is stale" not in result.stderr
    # Standalone drops project injection; the session safety bootstrap still propagates.
    support = ROOT / "tests" / "support"
    guard_path = (
        os.pathsep.join((str(support / "seedguard_bootstrap"), str(support)))
        if os.environ.get("ROBOT_SF_PYTEST_SEED_GUARD") == "1"
        else ""
    )
    assert f"pythonpath={guard_path}\n" in result.stderr


def test_worktree_shared_venv_freshness_check_env_var_bypasses_stale_env(
    tmp_path: Path,
) -> None:
    """ROBOT_SF_VENV_FRESHNESS_CHECK=skip lets a confirmed-matching env skip the drift gate."""
    repo, venv, env = _make_freshness_fixture_repo(
        tmp_path,
        installed_scene="# stale install without normalize_integration_scheme\n",
    )
    env = {**env, "ROBOT_SF_VENV_FRESHNESS_CHECK": "skip"}

    result = subprocess.run(
        [
            str(RUN_WORKTREE_SHARED_VENV),
            "--venv",
            str(venv),
            "--",
            "python",
            "-V",
        ],
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )

    assert result.returncode == 7
    assert "uv-reached" in result.stderr
    assert "Shared virtualenv is stale" not in result.stderr


def _make_pinned_tool_fixture_repo(
    tmp_path: Path,
    *,
    pin: str = "ruff==0.16.5",
    tool: str = "ruff",
    resolved_version: str = "0.16.5",
    with_pyproject: bool = True,
    install_tool: bool = True,
) -> tuple[Path, Path, dict[str, str]]:
    """Build a git repo + fake venv for pinned-tool freshness tests (issue #8250).

    The fake venv provides ``bin/python`` (exit-0 stub, satisfying the
    dependency-profile probe) and optionally ``bin/<tool>`` printing
    ``"<tool> <resolved_version>"`` for ``--version``. A fake ``uv`` on PATH
    proves whether the helper reached the underlying command (exit 7) or
    failed closed in the freshness gate (exit 2).
    """
    repo = tmp_path / "repo"
    fake_bin = repo / "fake-bin"
    venv = repo / ".venv"
    fake_bin.mkdir(parents=True)
    (venv / "bin").mkdir(parents=True)

    if with_pyproject:
        (repo / "pyproject.toml").write_text(
            f'[dependency-groups]\ndev = [\n    "pytest>=9.1.1",\n    "{pin}",\n]\n',
            encoding="utf-8",
        )

    py = venv / "bin" / "python"
    py.write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
    py.chmod(0o755)
    if install_tool:
        tool_bin = venv / "bin" / tool
        tool_bin.write_text(
            f'#!/usr/bin/env bash\necho "{tool} {resolved_version}"\n',
            encoding="utf-8",
        )
        tool_bin.chmod(0o755)

    fake_uv = fake_bin / "uv"
    fake_uv.write_text(
        '#!/usr/bin/env bash\nprintf "uv-reached %s\\n" "$*" >&2\nexit 7\n',
        encoding="utf-8",
    )
    fake_uv.chmod(0o755)

    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True, text=True)
    configure_git_identity(repo, name="Agent", email="agent@example.invalid")
    subprocess.run(["git", "add", "."], cwd=repo, check=True, capture_output=True, text=True)
    subprocess.run(
        ["git", "commit", "-m", "pinned-tool fixture"],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    )

    env = {
        **os.environ,
        "PATH": f"{fake_bin}{os.pathsep}{os.environ['PATH']}",
    }
    env.pop("PYTHONPATH", None)
    env.pop("ROBOT_SF_VENV_FRESHNESS_CHECK", None)
    return repo, venv, env


@pytest.mark.parametrize("quote", ['"', "'"])
@pytest.mark.parametrize("multiline", [False, True])
@pytest.mark.parametrize("standalone", [False, True])
@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("resolved", ["0.16.4", "0.16.5"])
def test_worktree_shared_venv_pin_layout_equivalence(
    tmp_path: Path, quote: str, multiline: bool, standalone: bool, nested: bool, resolved: str
) -> None:
    """Valid TOML layout cannot bypass stale-tool refusal or reject a matching tool."""
    repo, venv, env = _make_pinned_tool_fixture_repo(tmp_path, resolved_version=resolved)
    entry = f"{quote}ruff==0.16.5{quote}"
    array = f"[\n    {entry}, # exact development pin\n]" if multiline else f"[{entry}]"
    manifest = repo / "pyproject.toml"
    manifest.write_text(f"[dependency-groups]\ndev = {array}\n", encoding="utf-8")
    before = {path: path.read_bytes() for path in venv.rglob("*") if path.is_file()}
    manifest_before = manifest.read_bytes()

    result = subprocess.run(
        [
            str(RUN_WORKTREE_SHARED_VENV),
            "--venv",
            str(venv),
            *(["--standalone"] if standalone else []),
            "--",
            *(["uv", "run"] if nested else []),
            "ruff",
            "check",
            "path with spaces.py",
        ],
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )

    if resolved == "0.16.4":
        assert result.returncode == 2, result.stderr
        assert "uv-reached" not in result.stderr
        assert "resolved to 0.16.4 but the active checkout pins ruff==0.16.5" in result.stderr
    else:
        assert result.returncode == 7, result.stderr
        assert "uv-reached" in result.stderr
        assert "preflight passed: tool=ruff resolved=0.16.5 pin==0.16.5" in result.stderr
    assert manifest.read_bytes() == manifest_before
    assert {path: path.read_bytes() for path in venv.rglob("*") if path.is_file()} == before


@pytest.mark.parametrize(
    ("manifest", "disposition"),
    [
        ('[dependency-groups]\ndev = ["ruff==0.16.5", "ruff==0.16.4"]', "error"),
        ('[dependency-groups]\ndev = ["ruff==0.16.5", "ruff==0.16.5"]', "passed"),
        ('[dependency-groups]\ndev = ["ruff==0.16.5", "ruff>=0.16"]', "error"),
        ('[dependency-groups]\ndev = ["ruff==0.16.5", "ruff==0.16.*"]', "error"),
        (
            '[dependency-groups]\ndev = ["ruff==0.16.5", "ruff==0.16.4; os_name == \'nt\'"]',
            "error",
        ),
        ('[dependency-groups]\ndev = ["ruff==0.16.5", "ruff @ https://invalid/ruff"]', "error"),
        ('[dependency-groups]\ndev = ["ruff==0.16.5", "ruff[extra]==0.16.5"]', "error"),
        ("[dependency-groups]\ndev = [\"ruff==0.16.5; os_name == 'nt'\"]", "error"),
        ('[dependency-groups]\ndev = ["ruff[extra]==0.16.5"]', "error"),
        ('[dependency-groups]\ndev = ["ruff == 0.16.5"]', "error"),
        ('[dependency-groups]\ndev = ["ruff=="]', "error"),
        ('[dependency-groups]\ndev = ["ruff===0.16.5"]', "error"),
        ('[dependency-groups]\ndev = ["ruff==0.16.5!"]', "error"),
        (
            '[dependency-groups]\ndev = ["ruff[extra]==0.16.5", "ruff[extra]==0.16.4"]',
            "error",
        ),
        ('[dependency-groups]\ndev = [{include-group = "other"}]', "error"),
        ("[dependency-groups]\ndev = [123]", "error"),
        ('[dependency-groups]\ndev = "ruff==0.16.5"', "error"),
        ("dependency-groups = []", "error"),
        ('[dependency-groups]\ndev = ["ruff==0.16.5"', "error"),
        ("", "unpinned"),
        ("[dependency-groups]\nother = ['ruff==0.16.4']", "unpinned"),
        ("[dependency-groups]\ndev = ['ruff>=0.16']", "unpinned"),
        ("[dependency-groups]\ndev = [\"ruff>=0.16; python_version == '3.13'\"]", "unpinned"),
        ('[dependency-groups]\ndev = ["ruff @ https://invalid/ruff?version==0.16.5"]', "unpinned"),
        ("[dependency-groups]\ndev = [\"ruff==0.16.*; python_version == '3.13'\"]", "unpinned"),
        ("[dependency-groups]\ndev = ['ruff==0.16.*']", "unpinned"),
        (
            '# "ruff==0.16.4"\n[project]\ndescription = """\n"ruff==0.16.4"\n"""\n'
            '[dependency-groups]\ndev = ["ruff-extra==0.16.4"]\nother = ["ruff==0.16.4"]',
            "unpinned",
        ),
        (
            '[project]\ndependencies = ["ruff==0.16.4"]\n'
            '[dependency-groups]\ndev = ["ruff==0.16.5"]\nother = ["ruff==0.16.4"]',
            "passed",
        ),
    ],
)
def test_worktree_shared_venv_pin_manifest_policy(
    tmp_path: Path, manifest: str, disposition: str
) -> None:
    """Only actual dev declarations select a pin; ambiguous or malformed input fails closed."""
    repo, venv, env = _make_pinned_tool_fixture_repo(tmp_path)
    (repo / "pyproject.toml").write_text(manifest, encoding="utf-8")

    def snapshot_repo_files() -> dict[Path, bytes]:
        # Git may create/remove this transient maintenance lock while the helper runs.
        # It is not durable repo state; continue checking every other file byte-for-byte.
        maintenance_lock = repo / ".git" / "objects" / "maintenance.lock"
        return {
            path: path.read_bytes()
            for path in repo.rglob("*")
            if path.is_file() and path != maintenance_lock
        }

    before = snapshot_repo_files()
    result = subprocess.run(
        [str(RUN_WORKTREE_SHARED_VENV), "--venv", str(venv), "--", "ruff", "check", "."],
        cwd=repo,
        env=env,
        text=True,
        capture_output=True,
        timeout=30,
        check=False,
    )
    if disposition == "error":
        assert result.returncode == 2, result.stderr
        assert "reason=pin-parser-error" in result.stderr
        assert "reason=unpinned" not in result.stderr
        assert "uv-reached" not in result.stderr
    else:
        assert result.returncode == 7, result.stderr
        assert "uv-reached" in result.stderr
        expected = "reason=unpinned" if disposition == "unpinned" else "pin==0.16.5"
        assert expected in result.stderr
    assert snapshot_repo_files() == before


@pytest.mark.parametrize("failure", ["encoding", "permission"])
def test_worktree_shared_venv_pin_manifest_read_error(tmp_path: Path, failure: str) -> None:
    """Unreadable/undecodable manifests are parser errors, not compatibility skips."""
    if failure == "permission" and os.geteuid() == 0:
        pytest.skip("root bypasses the fixture's file permissions")
    repo, venv, env = _make_pinned_tool_fixture_repo(tmp_path)
    manifest = repo / "pyproject.toml"
    if failure == "encoding":
        manifest.write_bytes(b"\xff")
    else:
        manifest.chmod(0)
    try:
        result = subprocess.run(
            [str(RUN_WORKTREE_SHARED_VENV), "--venv", str(venv), "--", "ruff", "check", "."],
            cwd=repo,
            env=env,
            text=True,
            capture_output=True,
            timeout=30,
            check=False,
        )
    finally:
        manifest.chmod(0o644)
    assert result.returncode == 2, result.stderr
    assert "Shared-venv pin parser failed:" in result.stderr
    assert "reason=pin-parser-error" in result.stderr
    assert "reason=unpinned" not in result.stderr
    assert "uv-reached" not in result.stderr


def test_worktree_shared_venv_pin_parser_ignores_hostile_imports(tmp_path: Path) -> None:
    """A generic dotted tool pin is parsed by host stdlib, never checkout/site or fake venv Python."""
    repo, venv, env = _make_pinned_tool_fixture_repo(
        tmp_path, tool="my.tool", pin="my.tool==1.2.3", resolved_version="1.2.3"
    )
    for module in ("tomllib.py", "sitecustomize.py", "usercustomize.py"):
        (repo / module).write_text('raise RuntimeError("untrusted import executed")\n')
    for executable in ("python", "python3"):
        path = repo / "fake-bin" / executable
        path.write_text("#!/bin/sh\necho untrusted-python >&2\nexit 99\n")
        path.chmod(0o755)
    env.update(PYTHONPATH=str(repo), PYTHONHOME=str(repo), PYTHONUSERBASE=str(repo))
    before = {path: path.read_bytes() for path in repo.rglob("*") if path.is_file()}
    result = subprocess.run(
        [str(RUN_WORKTREE_SHARED_VENV), "--venv", str(venv), "--", "my.tool", "check", "."],
        cwd=repo,
        env=env,
        text=True,
        capture_output=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 7, result.stderr
    assert "preflight passed: tool=my.tool resolved=1.2.3 pin==1.2.3" in result.stderr
    assert "untrusted" not in result.stderr
    assert {path: path.read_bytes() for path in repo.rglob("*") if path.is_file()} == before


@pytest.mark.parametrize("failure", ["unavailable", "runtime"])
@pytest.mark.parametrize("command", ["ruff", "python", "./ruff", "no-manifest"])
def test_worktree_shared_venv_pin_parser_runtime_failure_is_lazy_and_closed(
    tmp_path: Path, failure: str, command: str
) -> None:
    """Inject only host availability: required parsing fails closed, existing skips stay lazy."""
    repo, venv, env = _make_pinned_tool_fixture_repo(
        tmp_path, with_pyproject=command != "no-manifest"
    )
    checker = repo / "scripts" / "dev" / "check_fast_pysf_runtime.py"
    checker.parent.mkdir(parents=True)
    checker.write_text("# The fixture interpreter supplies the successful package probe.\n")
    host = tmp_path / "host-python"
    log = tmp_path / "host-called"
    host.write_text(
        f'#!/bin/sh\necho called >> "{log}"\n'
        + ('if [ "$4" = -c ]; then exit 0; fi\n' if failure == "runtime" else "")
        + "exit 17\n"
    )
    host.chmod(0o755)
    script = RUN_WORKTREE_SHARED_VENV.read_text(encoding="utf-8")
    prefix, default = script.split("read_default_dev_tool_pin() {", 1)
    selector = "for candidate in /usr/bin/python3 /usr/local/bin/python3; do"
    assert default.count(selector) == 1
    # Immutable in-memory wrapper probe; do not change system Python or add a product override.
    script = (
        prefix
        + "read_default_dev_tool_pin() {"
        + default.replace(selector, f'for candidate in "{host}"; do', 1)
    )
    result = subprocess.run(
        [
            "bash",
            "-c",
            script,
            "wrapper-probe",
            "--venv",
            str(venv),
            "--",
            "ruff" if command == "no-manifest" else command,
            "check",
            ".",
        ],
        cwd=repo,
        env=env,
        text=True,
        capture_output=True,
        timeout=30,
        check=False,
    )
    if command == "ruff":
        assert result.returncode == 2, result.stderr
        assert "reason=pin-parser-error" in result.stderr
        assert "reason=unpinned" not in result.stderr
        assert "uv-reached" not in result.stderr
        assert log.exists()
    else:
        assert result.returncode == 7, result.stderr
        assert "uv-reached" in result.stderr
        assert not log.exists()


def _make_isolated_ruff_worktree(tmp_path: Path) -> tuple[Path, Path, dict[str, str]]:
    """Model an older owning manifest/environment and a newer real linked checkout."""
    owner, _, env = _make_pinned_tool_fixture_repo(tmp_path)
    worktree = tmp_path / "new worker"
    subprocess.run(
        ["git", "worktree", "add", "--detach", str(worktree)],
        cwd=owner,
        check=True,
        capture_output=True,
    )
    shutil.rmtree(worktree / ".venv")
    (worktree / "pyproject.toml").write_text(
        '[dependency-groups]\ndev = [\n    "ruff==0.16.6",\n]\n'
        '[tool.ruff]\nrequired-version = "==0.16.6"\n',
        encoding="utf-8",
    )
    subprocess.run(
        ["git", "commit", "-am", "newer worktree pin"],
        cwd=worktree,
        check=True,
        capture_output=True,
    )
    log = tmp_path / "uv calls.jsonl"
    uv = owner / "fake-bin" / "uv"
    uv.write_text(
        "#!/usr/bin/python3\n"
        "import json, os, signal, subprocess, sys, time\n"
        "args = sys.argv[1:]\n"
        "assert args[:2] == ['tool', 'run'], args\n"
        "assert args[args.index('--from') + 1] == 'ruff==0.16.6', args\n"
        "with open(os.environ['FAKE_RUFF_LOG'], 'a') as stream:\n"
        "    stream.write(json.dumps({'argv': args, 'cwd': os.getcwd(), 'pid': os.getpid(), "
        "'cache': os.environ.get('UV_CACHE_DIR'), 'tmp': os.environ.get('TMPDIR'), "
        "'env': {k: v for k, v in os.environ.items() if k.startswith(('UV_', 'PYTHON', "
        "'RUFF_', 'VIRTUAL_ENV'))}}) + '\\n')\n"
        "if args[-1] == '--version':\n"
        "    print('ruff ' + os.environ.get('FAKE_RUFF_VERSION', '0.16.6'))\n"
        "    sys.exit(int(os.environ.get('FAKE_RUFF_PROVISION_STATUS', '0')))\n"
        "if os.environ.get('FAKE_RUFF_BLOCK'):\n"
        "    signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        "    subprocess.Popen(['/bin/sleep', '60'])\n"
        "    print('validation waiting', flush=True)\n"
        "    time.sleep(60)\n"
        "sys.exit(int(os.environ.get('FAKE_RUFF_STATUS', '0')))\n",
        encoding="utf-8",
    )
    uv.chmod(0o755)
    env = {**env, "FAKE_RUFF_LOG": str(log)}
    return owner, worktree, env


def test_worktree_isolated_ruff_uses_new_pin_without_changing_project_env(tmp_path: Path) -> None:
    """Explicit recovery validates the active pin without rewriting the older owner's env."""
    owner, worktree, env = _make_isolated_ruff_worktree(tmp_path)
    caller = worktree / "sub directory"
    caller.mkdir()
    before = {path: path.read_bytes() for path in (owner / ".venv").rglob("*") if path.is_file()}
    manifests = {root: (root / "pyproject.toml").read_bytes() for root in (owner, worktree)}
    result = subprocess.run(
        [
            str(RUN_WORKTREE_SHARED_VENV),
            "--isolated-ruff",
            "--",
            "ruff",
            "check",
            "--select",
            "F",
            "file with spaces.py",
            "--",
            "-leading.py",
        ],
        cwd=caller,
        env={**env, "FAKE_RUFF_STATUS": "1"},
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 1, result.stderr
    calls = [json.loads(line) for line in Path(env["FAKE_RUFF_LOG"]).read_text().splitlines()]
    assert len(calls) == 2
    assert calls[0]["argv"][-1] == "--version"
    assert calls[1]["argv"][-5:] == ["--select", "F", "file with spaces.py", "--", "-leading.py"]
    assert all(call["cwd"] == str(caller) for call in calls)
    assert all(not Path(call["tmp"]).exists() for call in calls)
    assert {
        path: path.read_bytes() for path in (owner / ".venv").rglob("*") if path.is_file()
    } == before
    assert not (worktree / ".venv").exists()
    assert all(
        (root / "pyproject.toml").read_bytes() == content for root, content in manifests.items()
    )


def test_worktree_shared_venv_fails_closed_on_stale_pinned_tool(
    tmp_path: Path,
) -> None:
    """A stale pinned tool binary must fail closed with the exact remedy (issue #8250)."""
    repo, venv, env = _make_pinned_tool_fixture_repo(tmp_path, resolved_version="0.16.4")

    result = subprocess.run(
        [str(RUN_WORKTREE_SHARED_VENV), "--venv", str(venv), "--", "ruff", "check", "x.py"],
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )

    assert result.returncode == 2
    assert "uv-reached" not in result.stderr
    assert "resolved to 0.16.4 but the active checkout pins ruff==0.16.5" in result.stderr
    assert "Remedy:" in result.stderr
    assert "--isolated-ruff" in result.stderr
    assert "selected installation is stale" in result.stderr


@pytest.mark.parametrize("prefix", [[], ["--standalone"]])
@pytest.mark.parametrize("command", [["ruff", "check", "."], ["uv", "run", "ruff", "check", "."]])
def test_worktree_isolated_ruff_default_explains_older_owner(
    tmp_path: Path, prefix: list[str], command: list[str]
) -> None:
    """An older owning manifest cannot recover a newer active pin through owner sync alone."""
    _owner, worktree, env = _make_isolated_ruff_worktree(tmp_path)
    result = subprocess.run(
        [str(RUN_WORKTREE_SHARED_VENV), *prefix, "--", *command],
        cwd=worktree,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 2
    assert "owner re-sync alone" in result.stderr
    assert "ruff==0.16.5" in result.stderr
    assert "ruff==0.16.6" in result.stderr
    assert "--isolated-ruff" in result.stderr
    assert "--no-freshness-check" not in result.stderr
    assert not Path(env["FAKE_RUFF_LOG"]).exists()


@pytest.mark.parametrize("signum", [signal.SIGTERM, signal.SIGINT, signal.SIGHUP])
def test_worktree_isolated_ruff_interruption_cleans_task_cache(tmp_path: Path, signum: int) -> None:
    """Termination must stop even a stubborn tool group before removing task-owned state."""
    _owner, worktree, env = _make_isolated_ruff_worktree(tmp_path)
    process = subprocess.Popen(
        [str(RUN_WORKTREE_SHARED_VENV), "--isolated-ruff", "--", "ruff", "check", "."],
        cwd=worktree,
        env={**env, "FAKE_RUFF_BLOCK": "1"},
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    calls = []
    timed_out = False
    try:
        assert process.stdout is not None
        assert process.stdout.readline().strip() == "validation waiting"
        calls = [json.loads(line) for line in Path(env["FAKE_RUFF_LOG"]).read_text().splitlines()]
        process.send_signal(signum)
        try:
            process.communicate(timeout=6)
        except subprocess.TimeoutExpired:
            timed_out = True
    finally:
        if process.poll() is None:
            for call in calls:
                try:
                    os.killpg(call["pid"], signal.SIGKILL)
                except ProcessLookupError:
                    pass
            process.communicate(timeout=5)
    assert not timed_out, "wrapper failed to bound interruption cleanup"
    assert process.returncode == 128 + signum
    assert calls and all(not Path(call["tmp"]).exists() for call in calls)


@pytest.mark.parametrize("phase", ["during-cleanup", "return-boundary"])
@pytest.mark.parametrize("signum", [signal.SIGTERM, signal.SIGINT, signal.SIGHUP])
def test_worktree_isolated_ruff_signal_during_successful_cleanup_preserves_status(
    tmp_path: Path, phase: str, signum: int
) -> None:
    """Inject signals at deterministic cleanup/return boundaries in the real embedded program."""
    _owner, worktree, env = _make_isolated_ruff_worktree(tmp_path)
    match = re.search(
        r"exec \"\$host_python\"[^\n]*<<'PY'\n(.*?)\nPY\nfi",
        RUN_WORKTREE_SHARED_VENV.read_text(encoding="utf-8"),
        re.DOTALL,
    )
    assert match is not None, "isolated runner must remain an inspectable host-Python program"
    if phase == "during-cleanup":
        probe = (
            "import os, shutil, signal\n"
            "original_rmtree = shutil.rmtree\n"
            "def interrupt_cleanup(path):\n"
            "    original_rmtree(path)\n"
            f"    os.kill(os.getpid(), {signum})\n"
            "shutil.rmtree = interrupt_cleanup\n"
        )
    else:
        probe = (
            "import os, signal, sys\n"
            "def interrupt_return(frame, event, arg):\n"
            "    if (event == 'return' and frame.f_code.co_name == 'run'\n"
            "            and frame.f_code.co_filename == '<stdin>'):\n"
            "        sys.settrace(None)\n"
            f"        os.kill(os.getpid(), {signum})\n"
            "    return interrupt_return\n"
            "sys.settrace(interrupt_return)\n"
        )
    result = subprocess.run(
        ["/usr/bin/python3", "-I", "-S", "-B", "-", str(worktree), "ruff", "check", "."],
        input=probe + match.group(1),
        cwd=worktree,
        env=env,
        text=True,
        capture_output=True,
        timeout=15,
        check=False,
    )
    assert result.returncode == 128 + signum, result.stderr
    calls = [json.loads(line) for line in Path(env["FAKE_RUFF_LOG"]).read_text().splitlines()]
    assert len(calls) == 2
    assert all(not Path(call["tmp"]).exists() for call in calls)


def _run_isolated_ruff(
    worktree: Path,
    env: dict[str, str],
    args: list[str] | None = None,
    prefix: list[str] | None = None,
) -> subprocess.CompletedProcess[str]:
    """Exercise the public opt-in subprocess boundary with deterministic fake provisioning."""
    return subprocess.run(
        [
            str(RUN_WORKTREE_SHARED_VENV),
            "--isolated-ruff",
            *(prefix or []),
            "--",
            *(args if args is not None else ["ruff", "check", "."]),
        ],
        cwd=worktree,
        env=env,
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )


@pytest.mark.parametrize(
    "dev",
    [
        [],
        ["ruff>=0.16.6"],
        ["ruff==0.16.6", "ruff==0.16.6"],
        ["ruff==0.16.6; python_version >= '3.11'"],
        ["ruff @ https://example.invalid/ruff.whl"],
        ["ruff==0.16.*"],
        ["ruff[extra]==0.16.6"],
        [{"include-group": "lint"}],
    ],
)
def test_worktree_isolated_ruff_rejects_ambiguous_pin(tmp_path: Path, dev: list) -> None:
    """Unsupported dependency forms fail closed before uv is invoked."""
    _owner, worktree, env = _make_isolated_ruff_worktree(tmp_path)
    # JSON scalars/arrays also form TOML values; the group-table case uses native inline TOML.
    value = '[{include-group = "lint"}]' if dev and isinstance(dev[0], dict) else json.dumps(dev)
    (worktree / "pyproject.toml").write_text(
        f'[dependency-groups]\ndev = {value}\n[tool.ruff]\nrequired-version = "==0.16.6"\n',
        encoding="utf-8",
    )
    result = _run_isolated_ruff(worktree, env)
    assert result.returncode == 2, result.stderr
    assert not Path(env["FAKE_RUFF_LOG"]).exists()


@pytest.mark.parametrize(
    "config",
    [
        "",
        'required-version = "==0.16.5"',
        'required-version = ">=0.16.6"',
        'required-version = "==0.16.6"\nfix = true',
        'required-version = "==0.16.6"\nfix-only = true',
        'required-version = "==0.16.6"\nextend = "other.toml"',
        'required-version = "==0.16.6"\ncache-dir = ".venv/cache"',
        'required-version = "==0.16.6"\noutput-file = ".venv/report"',
        'required-version = "==0.16.6"\nrequired-version = "==0.16.6"',
    ],
)
def test_worktree_isolated_ruff_rejects_unsafe_root_configuration(
    tmp_path: Path, config: str
) -> None:
    """Root configuration must match the pin and cannot fix files or redirect writes."""
    _owner, worktree, env = _make_isolated_ruff_worktree(tmp_path)
    (worktree / "pyproject.toml").write_text(
        '[dependency-groups]\ndev = ["ruff==0.16.6"]\n[tool.ruff]\n' + config,
        encoding="utf-8",
    )
    result = _run_isolated_ruff(worktree, env)
    assert result.returncode == 2, result.stderr
    assert not Path(env["FAKE_RUFF_LOG"]).exists()


@pytest.mark.parametrize(
    "args",
    [
        ["uv", "run", "ruff", "check", "."],
        ["/usr/bin/ruff", "check", "."],
        ["pytest", "tests"],
        ["ruff", "format", "."],
        ["ruff", "format", "--", "--check"],
        ["ruff", "check", "--fix"],
        ["ruff", "check", "--fix=true"],
        ["ruff", "check", "--fix-only"],
        ["ruff", "check", "--unsafe-fixes"],
        ["ruff", "check", "--add-noqa"],
        ["ruff", "check", "--watch"],
        ["ruff", "check", "--output-file", "report"],
        ["ruff", "check", "--output-file=report"],
        ["ruff", "check", "--cache-dir", "cache"],
        ["ruff", "check", "--cache-dir=cache"],
        ["ruff", "check", "--config", "fix=true"],
        ["ruff", "check", "--config=fix=true"],
        ["ruff", "check", "--isolated"],
        ["ruff", "check", "-"],
        ["ruff", "check", "--select"],
        ["ruff", "check", "--select="],
        ["ruff", "format", "--check", "--output-file=report"],
    ],
)
def test_worktree_isolated_ruff_rejects_unsupported_commands(
    tmp_path: Path, args: list[str]
) -> None:
    """Mutation and redirect options, including equals forms, never reach provisioning."""
    _owner, worktree, env = _make_isolated_ruff_worktree(tmp_path)
    result = _run_isolated_ruff(worktree, env, args)
    assert result.returncode == 2, result.stderr
    assert not Path(env["FAKE_RUFF_LOG"]).exists()


@pytest.mark.parametrize(
    "prefix",
    [
        ["--venv", "unused"],
        ["--profile", "core"],
        ["--scratch-dir", "unused"],
        ["--standalone"],
        ["--no-freshness-check"],
        ["--recover-stale-fast-pysf"],
    ],
)
def test_worktree_isolated_ruff_rejects_conflicting_wrapper_options(
    tmp_path: Path, prefix: list[str]
) -> None:
    """Explicit wrapper conflicts fail before cache creation or uv execution."""
    _owner, worktree, env = _make_isolated_ruff_worktree(tmp_path)
    result = _run_isolated_ruff(worktree, env, prefix=prefix)
    assert result.returncode == 2, result.stderr
    assert not Path(env["FAKE_RUFF_LOG"]).exists()


@pytest.mark.parametrize(
    "overrides",
    [
        {"FAKE_RUFF_VERSION": "0.16.5"},
        {"FAKE_RUFF_VERSION": "unknown"},
        {"FAKE_RUFF_PROVISION_STATUS": "1"},
    ],
)
def test_worktree_isolated_ruff_provision_failure_stops_validation(
    tmp_path: Path, overrides: dict[str, str]
) -> None:
    """Version/provisioning failure cannot fall back to another tool or leak task cache."""
    _owner, worktree, env = _make_isolated_ruff_worktree(tmp_path)
    result = _run_isolated_ruff(worktree, {**env, **overrides})
    assert result.returncode == 2, result.stderr
    calls = [json.loads(line) for line in Path(env["FAKE_RUFF_LOG"]).read_text().splitlines()]
    assert len(calls) == 1
    assert not Path(calls[0]["tmp"]).exists()


@pytest.mark.parametrize("mode", [["check"], ["format", "--check"]])
@pytest.mark.parametrize("status", [0, 1, 2])
def test_worktree_isolated_ruff_preserves_status_and_root_config(
    tmp_path: Path, mode: list[str], status: int
) -> None:
    """Both validation commands preserve Ruff's status and explicitly bind the root config."""
    _owner, worktree, env = _make_isolated_ruff_worktree(tmp_path)
    result = _run_isolated_ruff(
        worktree, {**env, "FAKE_RUFF_STATUS": str(status)}, ["ruff", *mode, "."]
    )
    assert result.returncode == status, result.stderr
    calls = [json.loads(line) for line in Path(env["FAKE_RUFF_LOG"]).read_text().splitlines()]
    args = calls[-1]["argv"]
    assert args[args.index("--config") + 1] == str(worktree / "pyproject.toml")
    assert "--no-cache" in args
    assert not Path(calls[-1]["tmp"]).exists()


def test_worktree_isolated_ruff_sanitizes_environment_and_host_imports(tmp_path: Path) -> None:
    """Host parsing and tool provisioning ignore inherited project/site/config redirection."""
    owner, worktree, env = _make_isolated_ruff_worktree(tmp_path)
    shared_cache = tmp_path / "user cache"
    shared_cache.mkdir()
    sentinel = shared_cache / "preserve"
    sentinel.write_text("user-managed", encoding="utf-8")
    for module in ("tomllib.py", "sitecustomize.py", "usercustomize.py"):
        (worktree / module).write_text(
            'raise RuntimeError("untrusted import executed")\n', encoding="utf-8"
        )
    redirected = owner / ".venv" / "must-not-create"
    overrides = dict.fromkeys(
        [
            "UV_PROJECT_ENVIRONMENT",
            "UV_PROJECT",
            "UV_WORKING_DIR",
            "UV_CONFIG_FILE",
            "UV_ENV_FILE",
            "UV_CONSTRAINT",
            "UV_OVERRIDE",
            "UV_PYTHON",
            "RUFF_OUTPUT_FILE",
            "VIRTUAL_ENV",
        ],
        str(redirected),
    )
    overrides.update(
        PYTHONPATH=str(worktree),
        PYTHONHOME=str(worktree),
        PYTHONUSERBASE=str(worktree),
        UV_CACHE_DIR=str(shared_cache),
        RUFF_CACHE_DIR=str(shared_cache),
        UV_TOOL_DIR=str(shared_cache),
        XDG_CACHE_HOME=str(shared_cache),
        UV_OFFLINE="1",
    )
    result = _run_isolated_ruff(worktree, {**env, **overrides})
    assert result.returncode == 0, result.stderr
    calls = [json.loads(line) for line in Path(env["FAKE_RUFF_LOG"]).read_text().splitlines()]
    for call in calls:
        assert set(call["env"]) == {"UV_CACHE_DIR", "UV_TOOL_DIR", "UV_OFFLINE"}
        assert call["env"]["UV_OFFLINE"] == "1"
        assert "--no-config" in call["argv"]
        assert "--no-env-file" in call["argv"]
        assert "--no-python-downloads" in call["argv"]
        assert not Path(call["tmp"]).exists()
    assert not redirected.exists()
    assert list(shared_cache.iterdir()) == [sentinel]
    assert not list(worktree.rglob("__pycache__"))


@pytest.mark.parametrize("variable", ["UV_CACHE_DIR", "UV_TOOL_DIR", "TMPDIR", "RUFF_CACHE_DIR"])
def test_worktree_isolated_ruff_rejects_symlinked_cache_overlap(
    tmp_path: Path, variable: str
) -> None:
    """A cache/temp alias into a project environment is rejected without changing it."""
    owner, worktree, env = _make_isolated_ruff_worktree(tmp_path)
    alias = tmp_path / "cache alias"
    alias.symlink_to(owner / ".venv", target_is_directory=True)
    result = _run_isolated_ruff(worktree, {**env, variable: str(alias)})
    assert result.returncode == 2, result.stderr
    assert "including symlinks" in result.stderr
    assert not Path(env["FAKE_RUFF_LOG"]).exists()


def test_worktree_isolated_ruff_missing_uv_fails_closed(tmp_path: Path) -> None:
    """No uv executable means no fallback or project bootstrap."""
    owner, worktree, env = _make_isolated_ruff_worktree(tmp_path)
    (owner / "fake-bin" / "uv").unlink()
    result = _run_isolated_ruff(worktree, {**env, "PATH": "/usr/bin:/bin"})
    assert result.returncode == 2, result.stderr
    assert "uv executable is unavailable" in result.stderr


@pytest.mark.parametrize(
    "manifest",
    [
        None,
        "not valid TOML!",
        "dependency-groups = []",
        "tool = []\n[dependency-groups]\ndev = ['ruff==0.16.6']",
        "[dependency-groups]\ndev = ['ruff==0.16.6']\n[tool]\nruff = []",
    ],
)
def test_worktree_isolated_ruff_rejects_malformed_manifest(
    tmp_path: Path, manifest: str | None
) -> None:
    """Missing manifests and malformed table shapes consistently refuse before provisioning."""
    _owner, worktree, env = _make_isolated_ruff_worktree(tmp_path)
    path = worktree / "pyproject.toml"
    if manifest is None:
        path.unlink()
    else:
        path.write_text(manifest, encoding="utf-8")
    result = _run_isolated_ruff(worktree, env)
    assert result.returncode == 2, result.stderr
    assert not Path(env["FAKE_RUFF_LOG"]).exists()


def test_worktree_shared_venv_standalone_fails_closed_on_stale_pinned_tool(
    tmp_path: Path,
) -> None:
    """Standalone mode still enforces the pinned-tool freshness boundary."""
    repo, venv, env = _make_pinned_tool_fixture_repo(tmp_path, resolved_version="0.16.4")

    result = subprocess.run(
        [
            str(RUN_WORKTREE_SHARED_VENV),
            "--venv",
            str(venv),
            "--standalone",
            "--",
            "ruff",
            "check",
            "x.py",
        ],
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )

    assert result.returncode == 2
    assert "uv-reached" not in result.stderr
    assert "resolved to 0.16.4 but the active checkout pins ruff==0.16.5" in result.stderr


def test_worktree_shared_venv_fails_closed_when_pinned_tool_is_absent(
    tmp_path: Path,
) -> None:
    """A pinned tool missing from the selected env must not fall through to PATH."""
    repo, venv, env = _make_pinned_tool_fixture_repo(tmp_path, install_tool=False)

    result = subprocess.run(
        [
            str(RUN_WORKTREE_SHARED_VENV),
            "--venv",
            str(venv),
            "--standalone",
            "--",
            "ruff",
            "--version",
        ],
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )

    assert result.returncode == 2
    assert "uv-reached" not in result.stderr
    assert "pinned tool is absent from the selected environment" in result.stderr
    assert f"{venv}/bin/ruff" in result.stderr


def test_worktree_shared_venv_skips_absent_unpinned_tool(
    tmp_path: Path,
) -> None:
    """An absent tool without an exact pin keeps the existing compatibility skip."""
    repo, venv, env = _make_pinned_tool_fixture_repo(
        tmp_path,
        tool="mytool",
        install_tool=False,
    )

    result = subprocess.run(
        [str(RUN_WORKTREE_SHARED_VENV), "--venv", str(venv), "--standalone", "--", "mytool"],
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )

    assert result.returncode == 7
    assert "uv-reached" in result.stderr
    assert "tool=mytool reason=unpinned" in result.stderr


def test_worktree_shared_venv_rejects_option_as_wrapped_command(
    tmp_path: Path,
) -> None:
    """An option after the wrapper separator cannot bypass freshness as the command name."""
    repo, venv, env = _make_pinned_tool_fixture_repo(tmp_path, resolved_version="0.16.4")

    result = subprocess.run(
        [
            str(RUN_WORKTREE_SHARED_VENV),
            "--venv",
            str(venv),
            "--standalone",
            "--",
            "--no-sync",
        ],
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )

    assert result.returncode == 2
    assert "must start with an executable, not an option: --no-sync" in result.stderr
    assert "uv-reached" not in result.stderr


def test_worktree_shared_venv_checks_tool_after_uv_run_prefix(tmp_path: Path) -> None:
    """The documented nested ``uv run`` form must not bypass the tool gate."""
    repo, venv, env = _make_pinned_tool_fixture_repo(tmp_path, resolved_version="0.16.4")

    result = subprocess.run(
        [
            str(RUN_WORKTREE_SHARED_VENV),
            "--venv",
            str(venv),
            "--",
            "uv",
            "run",
            "ruff",
            "check",
            "x.py",
        ],
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )

    assert result.returncode == 2
    assert "uv-reached" not in result.stderr
    assert "resolved to 0.16.4 but the active checkout pins ruff==0.16.5" in result.stderr


def test_worktree_shared_venv_checks_tool_after_explicit_uv_path(tmp_path: Path) -> None:
    """An explicit uv executable path must retain nested freshness parsing."""
    repo, venv, env = _make_pinned_tool_fixture_repo(tmp_path, resolved_version="0.16.4")
    explicit_uv = repo / "fake-bin" / "uv"

    result = subprocess.run(
        [
            str(RUN_WORKTREE_SHARED_VENV),
            "--venv",
            str(venv),
            "--standalone",
            "--",
            str(explicit_uv),
            "run",
            "--no-sync",
            "ruff",
            "--version",
        ],
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )

    assert result.returncode == 2
    assert "uv-reached" not in result.stderr
    assert "resolved to 0.16.4 but the active checkout pins ruff==0.16.5" in result.stderr


def test_worktree_shared_venv_rejects_overlay_after_explicit_uv_path(tmp_path: Path) -> None:
    """Explicit uv paths must reject unsupported nested environment changes."""
    repo, venv, env = _make_pinned_tool_fixture_repo(tmp_path)
    explicit_uv = repo / "fake-bin" / "uv"

    result = subprocess.run(
        [
            str(RUN_WORKTREE_SHARED_VENV),
            "--venv",
            str(venv),
            "--standalone",
            "--",
            str(explicit_uv),
            "run",
            "--with=tomli",
            "ruff",
            "--version",
        ],
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )

    assert result.returncode == 2
    assert "uv-reached" not in result.stderr
    assert "unsupported environment-changing uv run option '--with=tomli'" in result.stderr


def test_worktree_shared_venv_preserves_explicit_non_uv_path_skip(
    tmp_path: Path,
) -> None:
    """Explicit non-uv tool paths retain their compatibility skip boundary."""
    repo, venv, env = _make_pinned_tool_fixture_repo(tmp_path, resolved_version="0.16.4")
    explicit_tool = venv / "bin" / "ruff"

    result = subprocess.run(
        [
            str(RUN_WORKTREE_SHARED_VENV),
            "--venv",
            str(venv),
            "--standalone",
            "--",
            str(explicit_tool),
            "--version",
        ],
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )

    assert result.returncode == 7
    assert "uv-reached" in result.stderr
    assert "tool=" + str(explicit_tool) + " reason=explicit-path" in result.stderr


@pytest.mark.parametrize(
    "uv_options",
    [
        ("--no-sync",),
        ("--extra", "training"),
        ("--color", "never"),
        ("--refresh-package", "ruff"),
        ("--no-build-isolation-package", "robot-sf"),
    ],
)
def test_worktree_shared_venv_checks_tool_after_uv_run_options(
    tmp_path: Path,
    uv_options: tuple[str, ...],
) -> None:
    """Flags and option values cannot hide a stale nested ``uv run`` tool."""
    repo, venv, env = _make_pinned_tool_fixture_repo(tmp_path, resolved_version="0.16.4")

    result = subprocess.run(
        [
            str(RUN_WORKTREE_SHARED_VENV),
            "--venv",
            str(venv),
            "--",
            "uv",
            "run",
            *uv_options,
            "ruff",
            "check",
            "x.py",
        ],
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )

    assert result.returncode == 2
    assert "uv-reached" not in result.stderr
    assert "resolved to 0.16.4 but the active checkout pins ruff==0.16.5" in result.stderr


def test_worktree_shared_venv_rejects_unknown_uv_run_option(
    tmp_path: Path,
) -> None:
    """An unknown nested ``uv run`` form fails closed instead of guessing the tool."""
    repo, venv, env = _make_pinned_tool_fixture_repo(tmp_path, resolved_version="0.16.4")

    result = subprocess.run(
        [
            str(RUN_WORKTREE_SHARED_VENV),
            "--venv",
            str(venv),
            "--",
            "uv",
            "run",
            "--unknown-option",
            "ruff",
            "check",
            "x.py",
        ],
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )

    assert result.returncode == 2
    assert "uv-reached" not in result.stderr
    assert "could not identify the nested uv tool" in result.stderr


def test_worktree_shared_venv_rejects_unknown_uv_run_equals_option(
    tmp_path: Path,
) -> None:
    """An unknown equals-form option must not hide the actual nested tool."""
    repo, venv, env = _make_pinned_tool_fixture_repo(tmp_path, resolved_version="0.16.4")

    result = subprocess.run(
        [
            str(RUN_WORKTREE_SHARED_VENV),
            "--venv",
            str(venv),
            "--",
            "uv",
            "run",
            "--unknown-option=ruff",
            "check",
            "x.py",
        ],
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )

    assert result.returncode == 2
    assert "uv-reached" not in result.stderr
    assert "could not identify the nested uv tool" in result.stderr


@pytest.mark.parametrize(
    "uv_option",
    [
        ("--with", "tomli"),
        ("--with=tomli",),
        ("--with-editable", "."),
        ("--with-requirements", "missing.txt"),
        ("--isolated",),
        ("--isolated=true",),
        ("--python", "3.13"),
        ("--python=3.13",),
        ("-p", "3.13"),
        ("-p=3.13",),
    ],
)
def test_worktree_shared_venv_rejects_environment_changing_uv_run_options(
    tmp_path: Path,
    uv_option: tuple[str, ...],
) -> None:
    """Freshness must not inspect the selected venv for an overlay or isolated run."""
    repo, venv, env = _make_pinned_tool_fixture_repo(tmp_path, resolved_version="0.16.5")

    result = subprocess.run(
        [
            str(RUN_WORKTREE_SHARED_VENV),
            "--venv",
            str(venv),
            "--standalone",
            "--",
            "uv",
            "run",
            *uv_option,
            "ruff",
            "check",
            "x.py",
        ],
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )

    assert result.returncode == 2
    assert "unsupported environment-changing uv run option" in result.stderr
    assert "uv-reached" not in result.stderr


@pytest.mark.skipif(shutil.which("uv") is None, reason="real uv is not installed")
def test_worktree_shared_venv_rejects_overlay_before_real_uv_run(tmp_path: Path) -> None:
    """With real uv available, an unsupported overlay is rejected before uv can run it."""
    repo, venv, env = _make_pinned_tool_fixture_repo(tmp_path, resolved_version="0.16.5")
    real_uv = Path(shutil.which("uv") or "uv")
    env["PATH"] = f"{real_uv.parent}{os.pathsep}{os.defpath}"

    result = subprocess.run(
        [
            str(RUN_WORKTREE_SHARED_VENV),
            "--venv",
            str(venv),
            "--standalone",
            "--",
            "uv",
            "run",
            "--with=tomli",
            "ruff",
            "--version",
        ],
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )

    assert result.returncode == 2
    assert "unsupported environment-changing uv run option '--with=tomli'" in result.stderr


def test_worktree_shared_venv_passes_fresh_pinned_tool_with_preflight_line(
    tmp_path: Path,
) -> None:
    """A pinned tool matching the checkout pin proceeds with one observable log line."""
    repo, venv, env = _make_pinned_tool_fixture_repo(tmp_path, resolved_version="0.16.5")

    result = subprocess.run(
        [str(RUN_WORKTREE_SHARED_VENV), "--venv", str(venv), "--", "ruff", "check", "x.py"],
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )

    assert result.returncode == 7
    assert "uv-reached" in result.stderr
    assert "preflight passed: tool=ruff resolved=0.16.5 pin==0.16.5" in result.stderr
    assert "elapsed_ms=" in result.stderr


def test_worktree_shared_venv_skips_unpinned_tool_with_log_line(
    tmp_path: Path,
) -> None:
    """A tool without an exact pin proceeds while staying observable (issue #8250)."""
    repo, venv, env = _make_pinned_tool_fixture_repo(
        tmp_path, tool="mytool", resolved_version="1.0.0"
    )

    result = subprocess.run(
        [str(RUN_WORKTREE_SHARED_VENV), "--venv", str(venv), "--", "mytool", "--help"],
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )

    assert result.returncode == 7
    assert "uv-reached" in result.stderr
    assert "reason=unpinned" in result.stderr


@pytest.mark.parametrize("parent_bypasses_freshness", [False, True])
def test_worktree_shared_venv_skips_tool_gate_for_interpreters(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    parent_bypasses_freshness: bool,
) -> None:
    """Interpreter commands keep the #6003 contract even when a stale tool sits in the venv."""
    if parent_bypasses_freshness:
        monkeypatch.setenv("ROBOT_SF_VENV_FRESHNESS_CHECK", "skip")
    else:
        monkeypatch.delenv("ROBOT_SF_VENV_FRESHNESS_CHECK", raising=False)
    repo, venv, env = _make_pinned_tool_fixture_repo(tmp_path, resolved_version="0.16.4")
    checker = repo / "scripts" / "dev" / "check_fast_pysf_runtime.py"
    checker.parent.mkdir(parents=True)
    checker.write_text("#!/usr/bin/env python3\n", encoding="utf-8")

    result = subprocess.run(
        [str(RUN_WORKTREE_SHARED_VENV), "--venv", str(venv), "--", "python", "-V"],
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )

    assert result.returncode == 7
    assert "uv-reached" in result.stderr
    assert "reason=interpreter-or-shell" in result.stderr


def test_worktree_shared_venv_bypass_flag_skips_stale_pinned_tool(
    tmp_path: Path,
) -> None:
    """--no-freshness-check bypasses the pinned-tool gate after explicit confirmation."""
    repo, venv, env = _make_pinned_tool_fixture_repo(tmp_path, resolved_version="0.16.4")

    result = subprocess.run(
        [
            str(RUN_WORKTREE_SHARED_VENV),
            "--venv",
            str(venv),
            "--no-freshness-check",
            "--",
            "ruff",
            "check",
            "x.py",
        ],
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )

    assert result.returncode == 7
    assert "uv-reached" in result.stderr


def test_worktree_shared_venv_skips_tool_gate_without_pin_manifest(
    tmp_path: Path,
) -> None:
    """Checkouts without a pyproject pin manifest fail open with a log line, not a hard error."""
    repo, venv, env = _make_pinned_tool_fixture_repo(
        tmp_path, resolved_version="0.16.4", with_pyproject=False
    )

    result = subprocess.run(
        [str(RUN_WORKTREE_SHARED_VENV), "--venv", str(venv), "--", "ruff", "check", "x.py"],
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )

    assert result.returncode == 7
    assert "uv-reached" in result.stderr
    assert "reason=no-pin-manifest" in result.stderr


def test_gh_comment_has_valid_shell_syntax() -> None:
    """gh_comment.sh should pass bash -n syntax check."""
    syntax = subprocess.run(
        ["bash", "-n", str(GH_COMMENT)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert syntax.returncode == 0, syntax.stderr


def test_gh_comment_top_level_help_long() -> None:
    """gh_comment.sh --help prints usage and exits 0."""
    result = subprocess.run(
        [str(GH_COMMENT), "--help"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0
    assert "Usage:" in result.stdout
    assert "pr <number>" in result.stdout
    assert "issue <number>" in result.stdout


def test_gh_comment_top_level_help_short() -> None:
    """gh_comment.sh -h prints usage and exits 0."""
    result = subprocess.run(
        [str(GH_COMMENT), "-h"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0
    assert "Usage:" in result.stdout


def test_gh_comment_pr_help() -> None:
    """gh_comment.sh pr --help prints usage and exits 0."""
    result = subprocess.run(
        [str(GH_COMMENT), "pr", "--help"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0
    assert "Usage:" in result.stdout
    assert "pr <number>" in result.stdout


def test_gh_comment_issue_help() -> None:
    """gh_comment.sh issue --help prints usage and exits 0."""
    result = subprocess.run(
        [str(GH_COMMENT), "issue", "--help"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0
    assert "Usage:" in result.stdout
    assert "issue <number>" in result.stdout


def test_gh_comment_no_args_exits_2() -> None:
    """gh_comment.sh with no arguments prints usage to stdout and exits 2."""
    result = subprocess.run(
        [str(GH_COMMENT)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 2
    assert "Usage:" in result.stdout


def test_gh_comment_invalid_target_exits_2() -> None:
    """gh_comment.sh with invalid target prints error to stderr and exits 2."""
    result = subprocess.run(
        [str(GH_COMMENT), "invalid"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 2
    assert "target must be 'pr' or 'issue'" in result.stderr
    assert "Usage:" in result.stdout


def test_gh_comment_fails_closed_on_gh_timeout(tmp_path: Path) -> None:
    """A stalled GitHub CLI must produce a bounded, classified failure."""
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    fake_gh = fake_bin / "gh"
    # Replace the fake executable with the sleeper so the timeout test does not
    # leave a descendant behind when the pre-fix helper is interrupted.
    fake_gh.write_text(
        "#!/usr/bin/env bash\nexec sleep 10\n",
        encoding="utf-8",
    )
    fake_gh.chmod(0o755)
    body_file = tmp_path / "comment.md"
    body_file.write_text("timeout must fail closed\n", encoding="utf-8")
    env = os.environ.copy()
    env["PATH"] = f"{fake_bin}{os.pathsep}{env['PATH']}"
    env["GH_COMMENT_TIMEOUT_SECONDS"] = "0.1"

    result = subprocess.run(
        [
            str(GH_COMMENT),
            "issue",
            "8560",
            "--repo",
            "ll7/robot_sf_ll7",
            "--body-file",
            str(body_file),
        ],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=2,
        check=False,
    )

    assert result.returncode == 124
    assert "GitHub CLI command timed out after 0.1 seconds" in result.stderr


def test_gh_comment_rejects_invalid_timeout_before_gh_call(tmp_path: Path) -> None:
    """A non-positive timeout must not silently disable the transport bound."""
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    marker = tmp_path / "gh-called"
    fake_gh = fake_bin / "gh"
    fake_gh.write_text(
        f"#!/usr/bin/env bash\ntouch {shlex.quote(str(marker))}\nexit 0\n",
        encoding="utf-8",
    )
    fake_gh.chmod(0o755)
    body_file = tmp_path / "comment.md"
    body_file.write_text("invalid timeout must fail closed\n", encoding="utf-8")
    env = os.environ.copy()
    env["PATH"] = f"{fake_bin}{os.pathsep}{env['PATH']}"
    env["GH_COMMENT_TIMEOUT_SECONDS"] = "0"

    result = subprocess.run(
        [
            str(GH_COMMENT),
            "issue",
            "8560",
            "--repo",
            "ll7/robot_sf_ll7",
            "--body-file",
            str(body_file),
        ],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=2,
        check=False,
    )

    assert result.returncode == 125
    assert "GH_COMMENT_TIMEOUT_SECONDS must be a finite positive number" in result.stderr
    assert not marker.exists()


def test_gh_comment_pr_uses_rest_api(tmp_path: Path) -> None:
    """PR comment publication must use REST validation and issue comments, not ``gh pr comment``."""
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    calls = tmp_path / "gh-calls.txt"
    fake_gh = fake_bin / "gh"
    fake_gh.write_text(
        "#!/usr/bin/env bash\n"
        "set -eu\n"
        'printf \'%s\\n\' "$*" >> "$GH_COMMENT_CALLS"\n'
        "printf '%s\\n' '{\"id\": 1, \"number\": 6529}'\n",
        encoding="utf-8",
    )
    fake_gh.chmod(0o755)
    body_file = tmp_path / "comment.md"
    body_file.write_text("REST comment body\n", encoding="utf-8")
    env = os.environ.copy()
    env["PATH"] = f"{fake_bin}:{env['PATH']}"
    env["GH_COMMENT_CALLS"] = str(calls)

    result = subprocess.run(
        [
            str(GH_COMMENT),
            "pr",
            "6529",
            "--repo",
            "ll7/robot_sf_ll7",
            "--body-file",
            str(body_file),
        ],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    call_lines = calls.read_text(encoding="utf-8").splitlines()
    assert call_lines[0].startswith("api repos/ll7/robot_sf_ll7/pulls/6529")
    assert "api --method POST repos/ll7/robot_sf_ll7/issues/6529/comments" in call_lines[1]
    assert "-F body=@" in call_lines[1]
    assert all("pr comment" not in call for call in call_lines)


def test_gh_comment_current_resolves_pr_via_rest(tmp_path: Path) -> None:
    """``--current`` must find the branch PR through REST instead of ``gh pr view``."""
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    calls = tmp_path / "gh-calls.txt"
    fake_gh = fake_bin / "gh"
    fake_gh.write_text(
        "#!/usr/bin/env bash\n"
        "set -eu\n"
        'printf \'%s\\n\' "$*" >> "$GH_COMMENT_CALLS"\n'
        'if [[ "$*" == *state=open* ]]; then\n'
        "  printf '%s\\n' '6529'\n"
        "else\n"
        "  printf '%s\\n' '{\"id\": 1, \"number\": 6529}'\n"
        "fi\n",
        encoding="utf-8",
    )
    fake_gh.chmod(0o755)
    body_file = tmp_path / "comment.md"
    body_file.write_text("REST current comment\n", encoding="utf-8")
    env = os.environ.copy()
    env["PATH"] = f"{fake_bin}:{env['PATH']}"
    env["GH_COMMENT_CALLS"] = str(calls)
    env["GITHUB_HEAD_REF"] = "test-current-branch"

    result = subprocess.run(
        [
            str(GH_COMMENT),
            "pr",
            "--current",
            "--repo",
            "ll7/robot_sf_ll7",
            "--body-file",
            str(body_file),
        ],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    call_lines = calls.read_text(encoding="utf-8").splitlines()
    local_branch = subprocess.run(
        ["git", "branch", "--show-current"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    ).stdout.strip()
    upstream = subprocess.run(
        ["git", "rev-parse", "--abbrev-ref", "--symbolic-full-name", "@{upstream}"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    tracked_branch = local_branch
    if not tracked_branch:
        tracked_branch = env.get("GITHUB_HEAD_REF") or env.get("GITHUB_REF_NAME", "")
    if upstream.returncode == 0 and "/" in upstream.stdout.strip():
        tracked_branch = upstream.stdout.strip().split("/", maxsplit=1)[1]
    assert len(call_lines) == 3
    assert f"pulls?state=open&head=ll7:{tracked_branch}" in call_lines[0]
    assert "pulls/6529" in call_lines[1]
    assert "issues/6529/comments" in call_lines[2]
    assert all("gh pr" not in call for call in call_lines)


def test_gh_comment_current_uses_event_ref_for_detached_checkout(tmp_path: Path) -> None:
    """A detached CI checkout uses the event ref for REST lookup."""
    repo = tmp_path / "detached-repo"
    repo.mkdir()
    subprocess.run(
        ["git", "init", "--quiet", "--initial-branch", "main"],
        cwd=repo,
        check=True,
        timeout=30,
    )
    (repo / "README.md").write_text("fixture\n", encoding="utf-8")
    subprocess.run(["git", "add", "README.md"], cwd=repo, check=True, timeout=30)
    subprocess.run(
        [
            "git",
            "-c",
            "user.name=contract-test",
            "-c",
            "user.email=contract-test@example.invalid",
            "commit",
            "--quiet",
            "-m",
            "fixture",
        ],
        cwd=repo,
        check=True,
        timeout=30,
    )
    subprocess.run(["git", "checkout", "--quiet", "--detach", "HEAD"], cwd=repo, check=True)

    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    calls = tmp_path / "gh-calls.txt"
    fake_gh = fake_bin / "gh"
    fake_gh.write_text(
        "#!/usr/bin/env bash\n"
        "set -eu\n"
        'printf \'%s\\n\' "$*" >> "$GH_COMMENT_CALLS"\n'
        'if [[ "$*" == *state=open* ]]; then\n'
        "  printf '%s\\n' '6529'\n"
        "else\n"
        "  printf '%s\\n' '{\"id\": 1, \"number\": 6529}'\n"
        "fi\n",
        encoding="utf-8",
    )
    fake_gh.chmod(0o755)
    body_file = tmp_path / "comment.md"
    body_file.write_text("REST detached comment\n", encoding="utf-8")
    env = os.environ.copy()
    env["PATH"] = f"{fake_bin}:{env['PATH']}"
    env["GH_COMMENT_CALLS"] = str(calls)
    env.pop("GITHUB_HEAD_REF", None)
    env["GITHUB_REF_NAME"] = "main"

    result = subprocess.run(
        [
            str(GH_COMMENT),
            "pr",
            "--current",
            "--repo",
            "ll7/robot_sf_ll7",
            "--body-file",
            str(body_file),
        ],
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    call_lines = calls.read_text(encoding="utf-8").splitlines()
    assert len(call_lines) == 3
    assert "pulls?state=open&head=ll7:main" in call_lines[0]


def test_gh_comment_current_falls_back_to_local_branch_without_upstream(tmp_path: Path) -> None:
    """An unpublished linked worktree uses its local branch for REST lookup."""
    main_repo = tmp_path / "main-repo"
    main_repo.mkdir()
    subprocess.run(
        ["git", "init", "--quiet", "--initial-branch", "main"],
        cwd=main_repo,
        check=True,
        timeout=30,
    )
    (main_repo / "README.md").write_text("fixture\n", encoding="utf-8")
    subprocess.run(["git", "add", "README.md"], cwd=main_repo, check=True, timeout=30)
    subprocess.run(
        [
            "git",
            "-c",
            "user.name=contract-test",
            "-c",
            "user.email=contract-test@example.invalid",
            "commit",
            "--quiet",
            "-m",
            "fixture",
        ],
        cwd=main_repo,
        check=True,
        timeout=30,
    )
    repo = tmp_path / "unpublished-worktree"
    subprocess.run(
        ["git", "worktree", "add", "--quiet", "-b", "unpublished", str(repo), "HEAD"],
        cwd=main_repo,
        check=True,
        timeout=30,
    )
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    calls = tmp_path / "gh-calls.txt"
    fake_gh = fake_bin / "gh"
    fake_gh.write_text(
        "#!/usr/bin/env bash\n"
        "set -eu\n"
        'printf \'%s\\n\' "$*" >> "$GH_COMMENT_CALLS"\n'
        'if [[ "$*" == *state=open* ]]; then\n'
        "  printf '%s\\n' '6529'\n"
        "else\n"
        "  printf '%s\\n' '{\"id\": 1, \"number\": 6529}'\n"
        "fi\n",
        encoding="utf-8",
    )
    fake_gh.chmod(0o755)
    body_file = tmp_path / "comment.md"
    body_file.write_text("REST unpublished comment\n", encoding="utf-8")
    env = os.environ.copy()
    env["PATH"] = f"{fake_bin}:{env['PATH']}"
    env["GH_COMMENT_CALLS"] = str(calls)

    result = subprocess.run(
        [
            str(GH_COMMENT),
            "pr",
            "--current",
            "--repo",
            "ll7/robot_sf_ll7",
            "--body-file",
            str(body_file),
        ],
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    call_lines = calls.read_text(encoding="utf-8").splitlines()
    assert len(call_lines) == 3
    assert "pulls?state=open&head=ll7:unpublished" in call_lines[0]
    assert "pulls/6529" in call_lines[1]
    assert "issues/6529/comments" in call_lines[2]


def test_gh_comment_issue_uses_rest_api(tmp_path: Path) -> None:
    """Issue comment publication must use REST validation and issue comments, not ``gh issue comment``.

    Mirrors ``test_gh_comment_pr_uses_rest_api`` so the issue path is provably
    quota-independent: under a mocked environment where GraphQL is exhausted but
    REST remains available, it invokes only ``gh api`` REST calls (no
    ``gh issue comment``, no GraphQL) to validate the target and publish.
    """
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    calls = tmp_path / "gh-calls.txt"
    fake_gh = fake_bin / "gh"
    fake_gh.write_text(
        "#!/usr/bin/env bash\n"
        "set -eu\n"
        'printf \'%s\\n\' "$*" >> "$GH_COMMENT_CALLS"\n'
        "printf '%s\\n' '{\"id\": 1, \"number\": 6843}'\n",
        encoding="utf-8",
    )
    fake_gh.chmod(0o755)
    body_file = tmp_path / "comment.md"
    body_file.write_text("REST issue comment body\n", encoding="utf-8")
    env = os.environ.copy()
    env["PATH"] = f"{fake_bin}:{env['PATH']}"
    env["GH_COMMENT_CALLS"] = str(calls)

    result = subprocess.run(
        [
            str(GH_COMMENT),
            "issue",
            "6843",
            "--repo",
            "ll7/robot_sf_ll7",
            "--body-file",
            str(body_file),
        ],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    call_lines = calls.read_text(encoding="utf-8").splitlines()
    # REST validation lookup (GET repos/<owner>/<repo>/issues/<number>) precedes the POST.
    assert call_lines[0].startswith("api repos/ll7/robot_sf_ll7/issues/6843")
    assert "--method POST" not in call_lines[0]
    # Publication uses the REST issue-comments endpoint with the body file.
    assert "api --method POST repos/ll7/robot_sf_ll7/issues/6843/comments" in call_lines[1]
    assert "-F body=@" in call_lines[1]
    # The issue path must never fall back to ``gh issue comment`` (which routes
    # through GraphQL under quota exhaustion) nor issue any GraphQL call.
    assert all("issue comment" not in call for call in call_lines)
    assert all("graphql" not in call.lower() for call in call_lines)


def test_gh_comment_body_file_dev_stdin_materialized(tmp_path: Path) -> None:
    """Issue #9456: an explicit /dev/stdin body must be accepted and materialized.

    The stream is copied to a temporary file first so the downstream gates and
    the file upload keep working; the POST must reference the materialized
    file, never the stdio path itself.
    """
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    calls = tmp_path / "gh-calls.txt"
    fake_gh = fake_bin / "gh"
    fake_gh.write_text(
        "#!/usr/bin/env bash\n"
        "set -eu\n"
        'printf \'%s\\n\' "$*" >> "$GH_COMMENT_CALLS"\n'
        "printf '%s\\n' '{\"id\": 1, \"number\": 6843}'\n",
        encoding="utf-8",
    )
    fake_gh.chmod(0o755)
    env = os.environ.copy()
    env["PATH"] = f"{fake_bin}:{env['PATH']}"
    env["GH_COMMENT_CALLS"] = str(calls)

    result = subprocess.run(
        [
            str(GH_COMMENT),
            "issue",
            "6843",
            "--repo",
            "ll7/robot_sf_ll7",
            "--body-file",
            "/dev/stdin",
        ],
        cwd=ROOT,
        env=env,
        input="stdio comment body\n",
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    call_lines = calls.read_text(encoding="utf-8").splitlines()
    assert "api --method POST repos/ll7/robot_sf_ll7/issues/6843/comments" in call_lines[1]
    assert "-F body=@/dev/stdin" not in call_lines[1]
    body_match = re.search(r"-F body=@(\S+)", call_lines[1])
    assert body_match is not None, call_lines[1]
    body_arg = Path(body_match.group(1))
    materialized = Path(tempfile.gettempdir())
    assert body_arg != Path("/dev/stdin")
    assert body_arg == materialized or materialized in body_arg.parents
    assert body_arg.name


def test_gh_comment_body_file_dev_stdin_empty_rejected(tmp_path: Path) -> None:
    """An empty stdio stream must fail the emptiness gate without any API call."""
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    calls = tmp_path / "gh-calls.txt"
    fake_gh = fake_bin / "gh"
    fake_gh.write_text(
        '#!/usr/bin/env bash\nset -eu\nprintf \'%s\\n\' "$*" >> "$GH_COMMENT_CALLS"\n',
        encoding="utf-8",
    )
    fake_gh.chmod(0o755)
    env = os.environ.copy()
    env["PATH"] = f"{fake_bin}:{env['PATH']}"
    env["GH_COMMENT_CALLS"] = str(calls)

    result = subprocess.run(
        [
            str(GH_COMMENT),
            "issue",
            "6843",
            "--repo",
            "ll7/robot_sf_ll7",
            "--body-file",
            "/dev/stdin",
        ],
        cwd=ROOT,
        env=env,
        input="",
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )

    assert result.returncode == 2
    assert "comment body is empty" in result.stderr
    assert not calls.exists()


def test_gh_comment_body_file_closed_fd_rejected(tmp_path: Path) -> None:
    """An unreadable /dev/fd/N path must fail with a read error, not a traceback.

    A closed-fd fake ``gh`` guards the test itself: any code path that reaches
    the network fails loudly instead of publishing to a real issue.
    """
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    fake_gh = fake_bin / "gh"
    fake_gh.write_text("#!/usr/bin/env bash\nset -eu\nexit 1\n", encoding="utf-8")
    fake_gh.chmod(0o755)
    env = os.environ.copy()
    env["PATH"] = f"{fake_bin}:{env['PATH']}"
    result = subprocess.run(
        [
            str(GH_COMMENT),
            "issue",
            "6843",
            "--repo",
            "ll7/robot_sf_ll7",
            "--body-file",
            "/dev/fd/3",
        ],
        cwd=ROOT,
        env=env,
        input="unreadable",
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )

    assert result.returncode == 2
    assert "could not read comment body" in result.stderr


def test_gh_comment_issue_fail_closed_on_missing(tmp_path: Path) -> None:
    """Issue path must exit nonzero and skip the POST when the target is missing/unknown.

    When the REST issue lookup reports a missing or unknown target, the script
    fails closed (nonzero exit) and never publishes a comment, so a degraded
    GraphQL lookup cannot masquerade as a successful publication.
    """
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    calls = tmp_path / "gh-calls.txt"
    fake_gh = fake_bin / "gh"
    fake_gh.write_text(
        "#!/usr/bin/env bash\n"
        "set -eu\n"
        'printf \'%s\\n\' "$*" >> "$GH_COMMENT_CALLS"\n'
        # A publication POST must never be reached when validation fails; if it
        # somehow is, surface a distinct non-matching exit so the assertion fails.
        'case "$*" in\n'
        '  *"--method POST"*) echo "POST reached despite failed validation" >&2; exit 5 ;;\n'
        '  *) echo "HTTP 404: Not Found" >&2; exit 1 ;;\n'
        "esac\n",
        encoding="utf-8",
    )
    fake_gh.chmod(0o755)
    body_file = tmp_path / "comment.md"
    body_file.write_text("must not be posted\n", encoding="utf-8")
    env = os.environ.copy()
    env["PATH"] = f"{fake_bin}:{env['PATH']}"
    env["GH_COMMENT_CALLS"] = str(calls)

    result = subprocess.run(
        [
            str(GH_COMMENT),
            "issue",
            "9999999",
            "--repo",
            "ll7/robot_sf_ll7",
            "--body-file",
            str(body_file),
        ],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )

    assert result.returncode != 0
    assert "could not be resolved through the REST API" in result.stderr
    call_lines = calls.read_text(encoding="utf-8").splitlines()
    # Only the REST validation lookup is recorded; no POST and no ``gh issue comment``.
    assert any(call.startswith("api repos/ll7/robot_sf_ll7/issues/9999999") for call in call_lines)
    assert not any("--method POST" in call for call in call_lines)
    assert not any("issue comment" in call for call in call_lines)


def _run_headless_package_install_fixture(
    tmp_path: Path,
    *,
    update_output: str,
    update_rc: int,
    install_rc: int,
) -> tuple[subprocess.CompletedProcess[str], Path, Path]:
    """Run the headless package helper against deterministic fake APT commands."""
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    calls = tmp_path / "apt-calls.txt"
    install_marker = tmp_path / "install-called"

    fake_dpkg_query = fake_bin / "dpkg-query"
    fake_dpkg_query.write_text("#!/usr/bin/env bash\nexit 1\n", encoding="utf-8")
    fake_dpkg_query.chmod(0o755)

    fake_sudo = fake_bin / "sudo"
    fake_sudo.write_text(
        '#!/usr/bin/env bash\nset -eu\nprintf \'%s\\n\' "$*" >> "$APT_CALLS"\nexec "$@"\n',
        encoding="utf-8",
    )
    fake_sudo.chmod(0o755)

    fake_apt_get = fake_bin / "apt-get"
    fake_apt_get.write_text(
        "#!/usr/bin/env bash\n"
        "set -eu\n"
        'if [[ "$*" == *" update" ]]; then\n'
        "  printf '%s\\n' \"$APT_UPDATE_OUTPUT\" >&2\n"
        '  exit "$APT_UPDATE_RC"\n'
        "fi\n"
        'if [[ "$*" == *" install "* ]]; then\n'
        '  : > "$APT_INSTALL_MARKER"\n'
        '  exit "$APT_INSTALL_RC"\n'
        "fi\n"
        'echo "unexpected apt-get invocation: $*" >&2\n'
        "exit 99\n",
        encoding="utf-8",
    )
    fake_apt_get.chmod(0o755)

    env = os.environ.copy()
    env.update(
        {
            "PATH": f"{fake_bin}{os.pathsep}{env['PATH']}",
            "APT_CALLS": str(calls),
            "APT_INSTALL_MARKER": str(install_marker),
            "APT_INSTALL_RC": str(install_rc),
            "APT_UPDATE_OUTPUT": update_output,
            "APT_UPDATE_RC": str(update_rc),
        }
    )
    result = subprocess.run(
        ["bash", str(CI_INSTALL_HEADLESS_PACKAGES), "libglib2.0-0"],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    return result, install_marker, calls


def test_ci_install_headless_ignores_unrelated_third_party_403(tmp_path: Path) -> None:
    """A Microsoft-source 403 must not prevent a usable package install."""
    result, install_marker, calls = _run_headless_package_install_fixture(
        tmp_path,
        update_output=(
            "Err:1 https://packages.microsoft.com/repos/azure-cli noble InRelease\n"
            "  403 Forbidden [IP: 13.107.246.40 443]\n"
            "Hit:2 http://archive.ubuntu.com/ubuntu noble InRelease"
        ),
        update_rc=100,
        install_rc=0,
    )

    assert result.returncode == 0, result.stderr
    assert install_marker.exists()
    assert "warning=ignored_third_party_apt_403 hosts=packages.microsoft.com" in result.stdout
    assert len([line for line in result.stdout.splitlines() if "warning=" in line]) == 1
    call_lines = calls.read_text(encoding="utf-8").splitlines()
    assert any(line.endswith(" update") for line in call_lines)
    assert any(" install " in line for line in call_lines)


def test_ci_install_headless_preserves_requested_install_failure(tmp_path: Path) -> None:
    """Ignoring a third-party 403 must not hide a failed requested install."""
    result, install_marker, _ = _run_headless_package_install_fixture(
        tmp_path,
        update_output=(
            "Err:1 https://packages.microsoft.com/ubuntu/24.04/prod noble InRelease\n"
            "  403 Forbidden"
        ),
        update_rc=100,
        install_rc=42,
    )

    assert result.returncode == 42
    assert install_marker.exists()
    assert "warning=ignored_third_party_apt_403 hosts=packages.microsoft.com" in result.stdout


def test_ci_install_headless_fails_closed_on_non_ignorable_update_error(tmp_path: Path) -> None:
    """An official-source update failure must still stop before installation."""
    result, install_marker, _ = _run_headless_package_install_fixture(
        tmp_path,
        update_output=(
            "Err:1 http://archive.ubuntu.com/ubuntu noble InRelease\n  500  Internal Server Error"
        ),
        update_rc=100,
        install_rc=0,
    )

    assert result.returncode == 100
    assert not install_marker.exists()
    assert "error=apt_update_failed rc=100" in result.stderr


def test_ci_install_headless_fails_closed_on_mixed_update_errors(tmp_path: Path) -> None:
    """A tolerated third-party 403 must not mask another source failure."""
    result, install_marker, _ = _run_headless_package_install_fixture(
        tmp_path,
        update_output=(
            "Err:1 https://packages.microsoft.com/repos/azure-cli noble InRelease\n"
            "  403 Forbidden\n"
            "Err:2 http://archive.ubuntu.com/ubuntu noble InRelease\n"
            "  500  Internal Server Error"
        ),
        update_rc=100,
        install_rc=0,
    )

    assert result.returncode == 100
    assert not install_marker.exists()
    assert "error=apt_update_failed rc=100" in result.stderr
    assert "sources=" in result.stderr
    assert "unknown" not in result.stderr


def test_gh_comment_succeeds_with_empty_post_response(tmp_path: Path) -> None:
    """Successful REST POST with empty response body must exit 0 (issue #6891).

    ``gh api`` may fail to parse an empty or malformed response body even when
    the REST POST succeeded and the comment was created.  The helper must
    suppress response output and return the POST exit code deterministically,
    preventing a duplicate retry surface.
    """
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    calls = tmp_path / "gh-calls.txt"
    fake_gh = fake_bin / "gh"
    # Validation succeeds. Without --silent, emulate the CLI's parse failure
    # after a successful POST; --silent is the contract under test.
    fake_gh.write_text(
        "#!/usr/bin/env bash\n"
        "set -eu\n"
        'printf \'%s\\n\' "$*" >> "$GH_COMMENT_CALLS"\n'
        'case "$*" in\n'
        '  *"--method POST"*)\n'
        '    if [[ "$*" == *"--silent"* ]]; then exit 0; fi\n'
        '    echo "unexpected end of JSON input" >&2\n'
        "    exit 1\n"
        "    ;;\n"
        "  *) printf '%s\\n' '{\"id\":1}' ;;\n"
        "esac\n",
        encoding="utf-8",
    )
    fake_gh.chmod(0o755)
    body_file = tmp_path / "comment.md"
    body_file.write_text("posted despite empty response\n", encoding="utf-8")
    env = os.environ.copy()
    env["PATH"] = f"{fake_bin}:{os.pathsep}{env['PATH']}"
    env["GH_COMMENT_CALLS"] = str(calls)

    result = subprocess.run(
        [
            str(GH_COMMENT),
            "issue",
            "6877",
            "--repo",
            "ll7/robot_sf_ll7",
            "--body-file",
            str(body_file),
        ],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    call_lines = calls.read_text(encoding="utf-8").splitlines()
    assert any("--method POST" in call for call in call_lines)
    assert any("--silent" in call for call in call_lines)
    assert any("repos/ll7/robot_sf_ll7/issues/6877/comments" in call for call in call_lines)


def test_gh_comment_fails_on_nonzero_post_exit(tmp_path: Path) -> None:
    """A nonzero REST POST exit code must propagate (not be swallowed by empty-response handling).

    The helper must not hide a genuine POST failure behind the empty-response
    guard introduced for issue #6891.
    """
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    calls = tmp_path / "gh-calls.txt"
    fake_gh = fake_bin / "gh"
    fake_gh.write_text(
        "#!/usr/bin/env bash\n"
        "set -eu\n"
        'printf \'%s\\n\' "$*" >> "$GH_COMMENT_CALLS"\n'
        'case "$*" in\n'
        '  *"--method POST"*) echo "HTTP 500: Internal Server Error" >&2; exit 1 ;;\n'
        "  *) printf '%s\\n' '{\"id\":1}' ;;\n"
        "esac\n",
        encoding="utf-8",
    )
    fake_gh.chmod(0o755)
    body_file = tmp_path / "comment.md"
    body_file.write_text("should fail\n", encoding="utf-8")
    env = os.environ.copy()
    env["PATH"] = f"{fake_bin}:{os.pathsep}{env['PATH']}"
    env["GH_COMMENT_CALLS"] = str(calls)

    result = subprocess.run(
        [
            str(GH_COMMENT),
            "issue",
            "6877",
            "--repo",
            "ll7/robot_sf_ll7",
            "--body-file",
            str(body_file),
        ],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )

    assert result.returncode != 0
    call_lines = calls.read_text(encoding="utf-8").splitlines()
    assert any("--method POST" in call for call in call_lines)


# Help-behaviour contract tests.

HELP_COVERED_SCRIPTS = [
    PR_READY_CHECK,
    GH_COMMENT,
    RUN_WORKTREE_SHARED_VENV,
    RUN_TESTS_PARALLEL,
    RUN_XDIST_RACE_VALIDATION,
    RUN_CI_LOCAL,
    LOCAL_SIGNOFF,
    CI_DRIVER,
    CHECK_RUNTIME_REQUIREMENTS,
    CHECK_CARLA_RUNTIME,
]


def _script_name(path: Path) -> str:
    return path.name


def _make_help_fixture_repo(
    tmp_path: Path,
    script_names: tuple[str, ...],
) -> tuple[Path, Path, dict[str, str]]:
    """Create a tiny repo where help paths prove they do not invoke uv-backed setup."""

    repo = tmp_path / "repo"
    script_dir = repo / "scripts" / "dev"
    fake_bin = repo / "fake-bin"
    script_dir.mkdir(parents=True)
    fake_bin.mkdir()

    for script_name in script_names:
        source = ROOT / "scripts" / "dev" / script_name
        target = script_dir / script_name
        target.write_text(source.read_text(encoding="utf-8"), encoding="utf-8")
        target.chmod(0o755)

    fake_uv = fake_bin / "uv"
    fake_uv.write_text(
        '#!/usr/bin/env bash\necho "uv should not be called for --help" >&2\nexit 99\n',
        encoding="utf-8",
    )
    fake_uv.chmod(0o755)

    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True, text=True)
    configure_git_identity(repo, name="Agent", email="agent@example.invalid")
    subprocess.run(["git", "add", "."], cwd=repo, check=True, capture_output=True, text=True)
    subprocess.run(
        ["git", "commit", "-m", "test fixture"],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    )

    env = {
        **os.environ,
        "PATH": f"{fake_bin}{os.pathsep}{os.environ['PATH']}",
    }
    return repo, script_dir, env


@pytest.mark.parametrize("script", HELP_COVERED_SCRIPTS, ids=_script_name)
def test_help_long_usage(script: Path) -> None:
    """Every contract-covered script exits 0 with Usage: for --help."""
    result = subprocess.run(
        [str(script), "--help"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, f"{script.name} --help failed: {result.stderr}"
    assert "Usage:" in result.stdout


@pytest.mark.parametrize("script", HELP_COVERED_SCRIPTS, ids=_script_name)
def test_help_short_usage(script: Path) -> None:
    """Every contract-covered script exits 0 with Usage: for -h."""
    result = subprocess.run(
        [str(script), "-h"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, f"{script.name} -h failed: {result.stderr}"
    assert "Usage:" in result.stdout


# Cheap help: --help must not invoke heavy gates.


def test_ci_driver_help_does_not_invoke_phases(tmp_path: Path) -> None:
    """ci_driver.sh --help exits 0 before sourcing common_setup or running phases."""
    repo, script_dir, env = _make_help_fixture_repo(tmp_path, ("ci_driver.sh", "common_setup.sh"))
    result = subprocess.run(
        [str(script_dir / "ci_driver.sh"), "--help"],
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0
    assert "Usage:" in result.stdout
    assert "uv should not be called" not in result.stderr


def test_local_signoff_refuses_dirty_worktree_before_signing(tmp_path: Path) -> None:
    """local_signoff.sh refuses dirty commits before gh or validation can sign them."""
    repo, script_dir, env = _make_help_fixture_repo(
        tmp_path,
        ("local_signoff.sh", "common_setup.sh"),
    )
    (repo / "dirty.txt").write_text("not committed\n", encoding="utf-8")

    result = subprocess.run(
        [str(script_dir / "local_signoff.sh"), "--dry-run", "--no-setup", "artifact-policy"],
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )

    assert result.returncode == 1
    assert "refusing to sign HEAD" in result.stderr
    assert "uv should not be called" not in result.stderr


def test_run_tests_parallel_help_does_not_invoke_pytest(tmp_path: Path) -> None:
    """run_tests_parallel.sh --help exits 0 before sourcing common_setup."""
    repo, script_dir, env = _make_help_fixture_repo(
        tmp_path,
        ("run_tests_parallel.sh", "common_setup.sh"),
    )
    result = subprocess.run(
        [str(script_dir / "run_tests_parallel.sh"), "--help"],
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0
    assert "Usage:" in result.stdout
    assert "COVERAGE_FILE" in result.stdout
    assert "uv should not be called" not in result.stderr


def test_run_xdist_race_validation_help_does_not_invoke_pytest(tmp_path: Path) -> None:
    """run_xdist_race_validation.sh --help exits 0 before invoking uv."""
    repo, script_dir, env = _make_help_fixture_repo(
        tmp_path,
        ("run_xdist_race_validation.sh", "common_setup.sh"),
    )
    result = subprocess.run(
        [str(script_dir / "run_xdist_race_validation.sh"), "--help"],
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0
    assert "Usage:" in result.stdout
    assert "XDIST_RACE_WORKERS" in result.stdout
    assert "uv should not be called" not in result.stderr


def test_run_ci_local_help_does_not_invoke_setup(tmp_path: Path) -> None:
    """run_ci_local.sh --help exits 0 before sourcing common_setup or running phases."""
    repo, script_dir, env = _make_help_fixture_repo(
        tmp_path,
        ("run_ci_local.sh", "common_setup.sh", "ci_driver.sh"),
    )
    result = subprocess.run(
        [str(script_dir / "run_ci_local.sh"), "--help"],
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0
    assert "Usage:" in result.stdout
    assert "uv should not be called" not in result.stderr


# ---------------------------------------------------------------------------
# evidence_registry_ratchet.py contract tests (issue #5994)
# ---------------------------------------------------------------------------


def test_evidence_registry_ratchet_is_directly_executable() -> None:
    """Keep the canonical evidence-registry ratchet invocation executable."""
    assert EVIDENCE_REGISTRY_RATCHET.exists(), f"Missing: {EVIDENCE_REGISTRY_RATCHET}"
    assert EVIDENCE_REGISTRY_RATCHET.stat().st_mode & 0o111, (
        "evidence_registry_ratchet.py is not executable"
    )


# ---------------------------------------------------------------------------
# bootstrap_worktree.sh contract tests (issue #5091)
# ---------------------------------------------------------------------------


def test_bootstrap_worktree_script_exists() -> None:
    """bootstrap_worktree.sh must exist and be executable."""
    assert BOOTSTRAP_WORKTREE.exists(), f"Missing: {BOOTSTRAP_WORKTREE}"
    assert BOOTSTRAP_WORKTREE.stat().st_mode & 0o111, "bootstrap_worktree.sh is not executable"


def test_bootstrap_worktree_shell_syntax_is_valid() -> None:
    """bootstrap_worktree.sh must pass bash -n (no syntax errors)."""
    result = subprocess.run(
        ["bash", "-n", str(BOOTSTRAP_WORKTREE)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_bootstrap_worktree_help_long() -> None:
    """bootstrap_worktree.sh --help prints usage and exits 0."""
    result = subprocess.run(
        [str(BOOTSTRAP_WORKTREE), "--help"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0
    assert "Usage:" in result.stdout
    assert "uv venv .venv" in result.stdout  # must document the explicit venv-create step
    assert "uv sync --all-extras" in result.stdout  # must document the sync step
    assert "source .venv/bin/activate" in result.stdout
    assert "UV_NO_SYNC=1" in result.stdout
    assert "env -u UV_NO_SYNC" in result.stdout


def test_bootstrap_worktree_help_short() -> None:
    """bootstrap_worktree.sh -h prints usage and exits 0."""
    result = subprocess.run(
        [str(BOOTSTRAP_WORKTREE), "-h"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0
    assert "Usage:" in result.stdout


def test_bootstrap_worktree_rejects_unknown_flag() -> None:
    """bootstrap_worktree.sh rejects unknown flags with exit 2."""
    result = subprocess.run(
        [str(BOOTSTRAP_WORKTREE), "--not-a-real-flag"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 2
    assert "unknown argument" in result.stderr


def test_bootstrap_worktree_rejects_multiple_worktree_directories() -> None:
    """bootstrap_worktree.sh accepts at most one explicit worktree directory."""
    result = subprocess.run(
        [str(BOOTSTRAP_WORKTREE), "one", "two"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 2
    assert "expected at most one WORKTREE_DIR" in result.stderr


def test_bootstrap_worktree_rejects_extra_without_name() -> None:
    """bootstrap_worktree.sh should reject an incomplete --extra option before syncing."""
    result = subprocess.run(
        [str(BOOTSTRAP_WORKTREE), "--extra"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )

    assert result.returncode == 2
    assert "--extra requires a name" in result.stderr


def test_bootstrap_worktree_forwards_repeatable_extras_to_uv_sync(tmp_path: Path) -> None:
    """Named bootstrap extras must reach uv sync for training-specific worktrees."""
    repo = tmp_path / "repo"
    script_dir = repo / "scripts" / "dev"
    fake_bin = repo / "fake-bin"
    captured_args = repo / "uv-sync-args.txt"
    script_dir.mkdir(parents=True)
    fake_bin.mkdir()

    (script_dir / "bootstrap_worktree.sh").write_text(
        BOOTSTRAP_WORKTREE.read_text(encoding="utf-8"), encoding="utf-8"
    )
    (script_dir / "bootstrap_worktree.sh").chmod(0o755)

    fake_uv = fake_bin / "uv"
    fake_uv.write_text(
        "\n".join(
            [
                "#!/usr/bin/env bash",
                'if [[ "$1" == "venv" ]]; then',
                '  mkdir -p "$2/bin"',
                '  printf "#!/usr/bin/env bash\\nexit 0\\n" > "$2/bin/python"',
                '  chmod 0755 "$2/bin/python"',
                '  printf "# fake activation\\n" > "$2/bin/activate"',
                "  exit 0",
                "fi",
                'if [[ "$1" == "sync" ]]; then',
                '  if [[ -n "${UV_NO_SYNC:-}" ]]; then echo "UV_NO_SYNC was not cleared" >&2; exit 98; fi',
                '  printf "%s\\n" "$*" > "$UV_CAPTURED_ARGS"',
                "  exit 0",
                "fi",
                'echo "unexpected uv invocation: $*" >&2',
                "exit 99",
            ]
        ),
        encoding="utf-8",
    )
    fake_uv.chmod(0o755)

    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True, text=True)
    configure_git_identity(repo, name="Agent", email="agent@example.invalid")
    subprocess.run(["git", "add", "."], cwd=repo, check=True, capture_output=True, text=True)
    subprocess.run(
        ["git", "commit", "-m", "bootstrap extra fixture"],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    )

    result = subprocess.run(
        [
            str(script_dir / "bootstrap_worktree.sh"),
            "--no-symlink-machine",
            "--extra",
            "training",
            "--extra",
            "gpu",
        ],
        cwd=repo,
        env={
            **os.environ,
            "PATH": f"{fake_bin}{os.pathsep}{os.environ['PATH']}",
            "UV_CAPTURED_ARGS": str(captured_args),
        },
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert captured_args.read_text(encoding="utf-8") == "sync --extra training --extra gpu\n"


def test_bootstrap_worktree_targets_an_explicit_linked_worktree(tmp_path: Path) -> None:
    """An explicit target runs the bootstrap flow in that linked worktree."""
    main_repo = tmp_path / "main-repo"
    linked_worktree = tmp_path / "linked-worktree"
    script_dir = main_repo / "scripts" / "dev"
    fake_bin = main_repo / "fake-bin"
    captured_cwds = main_repo / "uv-cwds.txt"
    script_dir.mkdir(parents=True)
    fake_bin.mkdir()

    script = script_dir / "bootstrap_worktree.sh"
    script.write_text(BOOTSTRAP_WORKTREE.read_text(encoding="utf-8"), encoding="utf-8")
    script.chmod(0o755)

    fake_uv = fake_bin / "uv"
    fake_uv.write_text(
        "\n".join(
            [
                "#!/usr/bin/env bash",
                'printf "%s\\n" "$PWD" >> "$UV_CAPTURED_CWDS"',
                'if [[ "$1" == "venv" ]]; then',
                '  mkdir -p "$2/bin"',
                '  printf "#!/usr/bin/env bash\\nexit 0\\n" > "$2/bin/python"',
                '  chmod 0755 "$2/bin/python"',
                '  printf "# fake activation\\n" > "$2/bin/activate"',
                "  exit 0",
                "fi",
                'if [[ "$1" == "sync" ]]; then',
                "  exit 0",
                "fi",
                'echo "unexpected uv invocation: $*" >&2',
                "exit 99",
            ]
        ),
        encoding="utf-8",
    )
    fake_uv.chmod(0o755)

    subprocess.run(["git", "init"], cwd=main_repo, check=True, capture_output=True, text=True)
    configure_git_identity(main_repo, name="Agent", email="agent@example.invalid")
    subprocess.run(["git", "add", "."], cwd=main_repo, check=True, capture_output=True, text=True)
    subprocess.run(
        ["git", "commit", "-m", "bootstrap target fixture"],
        cwd=main_repo,
        check=True,
        capture_output=True,
        text=True,
    )
    env = {
        **os.environ,
        "PATH": f"{fake_bin}{os.pathsep}{os.environ['PATH']}",
        "UV_CAPTURED_CWDS": str(captured_cwds),
    }
    non_linked_result = subprocess.run(
        [str(script), "--no-symlink-machine", str(main_repo)],
        cwd=main_repo,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert non_linked_result.returncode == 2
    assert "must be a linked Git worktree" in non_linked_result.stderr
    assert not captured_cwds.exists()

    subprocess.run(
        ["git", "worktree", "add", "-b", "target-worktree", str(linked_worktree)],
        cwd=main_repo,
        check=True,
        capture_output=True,
        text=True,
    )

    result = subprocess.run(
        [str(script), "--no-symlink-machine", str(linked_worktree)],
        cwd=main_repo,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert (linked_worktree / ".venv" / "bin" / "python").is_file()
    assert captured_cwds.read_text(encoding="utf-8") == f"{linked_worktree}\n{linked_worktree}\n"


def test_bootstrap_worktree_creates_venv_before_sync() -> None:
    """bootstrap_worktree.sh must call `uv venv .venv` before `uv sync --all-extras` in code.

    Searches only the code body (after the show_help function definition) to avoid
    false positives from comment or help-text occurrences of these strings.
    """
    script_text = BOOTSTRAP_WORKTREE.read_text(encoding="utf-8")

    # Isolate the code body: everything after the show_help function definition ends.
    # The help function closes with `}` on its own line; the main code follows.
    help_end_marker = "\nshow_help"
    code_start = script_text.find(help_end_marker)
    assert code_start != -1, "Could not locate show_help function in bootstrap_worktree.sh"
    # Advance past the show_help block to the arg-parsing / main code body.
    body = script_text[code_start:]

    venv_create = "uv venv .venv"
    sync_cmd = "uv sync --all-extras"
    assert venv_create in body, "bootstrap_worktree.sh code body must contain 'uv venv .venv'"
    assert sync_cmd in body, "bootstrap_worktree.sh code body must contain 'uv sync --all-extras'"
    assert body.find(venv_create) < body.find(sync_cmd), (
        "In the code body, 'uv venv .venv' must appear before 'uv sync --all-extras'"
    )
    assert 'env -u UV_NO_SYNC UV_PROJECT_ENVIRONMENT="$local_venv" uv sync' in body
    assert 'activate_marker="# robot_sf bootstrap: preserve selected extras for uv run"' in body


def test_bootstrap_worktree_fails_closed_on_missing_python(tmp_path: Path) -> None:
    """bootstrap_worktree.sh must exit 1 with an actionable message when .venv/bin/python
    is absent after uv sync (the core fail-closed contract for issue #5091).

    Simulated with a fake `uv` that prints the expected sync output but does NOT
    create .venv/bin/python, reproducing the exact failure mode from the issue.
    """
    repo = tmp_path / "repo"
    script_dir = repo / "scripts" / "dev"
    fake_bin = repo / "fake-bin"
    script_dir.mkdir(parents=True)
    fake_bin.mkdir()

    (script_dir / "bootstrap_worktree.sh").write_text(
        BOOTSTRAP_WORKTREE.read_text(encoding="utf-8"), encoding="utf-8"
    )
    (script_dir / "bootstrap_worktree.sh").chmod(0o755)

    # Fake uv: prints plausible sync output but never creates .venv/bin/python.
    fake_uv = fake_bin / "uv"
    fake_uv.write_text(
        "\n".join(
            [
                "#!/usr/bin/env bash",
                'if [[ "$1" == "venv" ]]; then',
                '  mkdir -p "$2"',
                "  exit 0",
                "fi",
                'if [[ "$1" == "sync" ]]; then',
                '  echo "Resolved 302 packages in 1ms"',
                '  echo "Checked 256 packages in 12ms"',
                "  exit 0",
                "fi",
                'echo "unexpected uv invocation: $*" >&2',
                "exit 99",
            ]
        ),
        encoding="utf-8",
    )
    fake_uv.chmod(0o755)

    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True, text=True)
    configure_git_identity(repo, name="Agent", email="agent@example.invalid")
    subprocess.run(["git", "add", "."], cwd=repo, check=True, capture_output=True, text=True)
    subprocess.run(
        ["git", "commit", "-m", "bootstrap test fixture"],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    )

    result = subprocess.run(
        [str(script_dir / "bootstrap_worktree.sh"), "--no-symlink-machine"],
        cwd=repo,
        env={
            **os.environ,
            "PATH": f"{fake_bin}{os.pathsep}{os.environ['PATH']}",
        },
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )

    assert result.returncode == 1, (
        f"Expected exit 1 (fail-closed) but got {result.returncode}. "
        f"stdout={result.stdout!r} stderr={result.stderr!r}"
    )
    assert ".venv/bin/python" in result.stderr
    assert "uv venv .venv" in result.stderr
    assert "uv sync --all-extras" in result.stderr


def test_bootstrap_worktree_succeeds_when_python_present(tmp_path: Path) -> None:
    """bootstrap_worktree.sh exits 0 when .venv/bin/python exists after uv sync."""
    repo = tmp_path / "repo"
    script_dir = repo / "scripts" / "dev"
    fake_bin = repo / "fake-bin"
    script_dir.mkdir(parents=True)
    fake_bin.mkdir()

    (script_dir / "bootstrap_worktree.sh").write_text(
        BOOTSTRAP_WORKTREE.read_text(encoding="utf-8"), encoding="utf-8"
    )
    (script_dir / "bootstrap_worktree.sh").chmod(0o755)

    # Fake uv: creates .venv/bin/python on `uv venv .venv`, succeeds on sync.
    fake_uv = fake_bin / "uv"
    fake_uv.write_text(
        "\n".join(
            [
                "#!/usr/bin/env bash",
                'if [[ "$1" == "venv" ]]; then',
                '  venv_dir="$2"',
                '  mkdir -p "$venv_dir/bin"',
                "  # Create a working python stub so the -x check passes.",
                '  printf "#!/usr/bin/env bash\\nexit 0\\n" > "$venv_dir/bin/python"',
                '  chmod 0755 "$venv_dir/bin/python"',
                '  printf "# fake activation\\n" > "$venv_dir/bin/activate"',
                "  exit 0",
                "fi",
                'if [[ "$1" == "sync" ]]; then',
                '  if [[ -n "${UV_NO_SYNC:-}" ]]; then echo "UV_NO_SYNC was not cleared" >&2; exit 98; fi',
                '  echo "Resolved 302 packages in 1ms"',
                '  echo "Checked 256 packages in 12ms"',
                "  exit 0",
                "fi",
                'echo "unexpected uv invocation: $*" >&2',
                "exit 99",
            ]
        ),
        encoding="utf-8",
    )
    fake_uv.chmod(0o755)

    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True, text=True)
    configure_git_identity(repo, name="Agent", email="agent@example.invalid")
    subprocess.run(["git", "add", "."], cwd=repo, check=True, capture_output=True, text=True)
    subprocess.run(
        ["git", "commit", "-m", "bootstrap success fixture"],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    )

    result = subprocess.run(
        [str(script_dir / "bootstrap_worktree.sh"), "--no-symlink-machine"],
        cwd=repo,
        env={
            **os.environ,
            "PATH": f"{fake_bin}{os.pathsep}{os.environ['PATH']}",
        },
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )

    assert result.returncode == 0, (
        f"Expected success but got {result.returncode}. "
        f"stdout={result.stdout!r} stderr={result.stderr!r}"
    )
    assert ".venv/bin/python is ready" in result.stdout
    assert "source .venv/bin/activate" in result.stdout
    activation = repo / ".venv" / "bin" / "activate"
    activation_text = activation.read_text(encoding="utf-8")
    assert activation_text.count("export UV_NO_SYNC=1") == 1

    second_result = subprocess.run(
        [str(script_dir / "bootstrap_worktree.sh"), "--no-symlink-machine"],
        cwd=repo,
        env={
            **os.environ,
            "PATH": f"{fake_bin}{os.pathsep}{os.environ['PATH']}",
        },
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert second_result.returncode == 0, second_result.stderr
    assert activation.read_text(encoding="utf-8").count("export UV_NO_SYNC=1") == 1

    clean_env = {key: value for key, value in os.environ.items() if key != "UV_NO_SYNC"}
    activation_result = subprocess.run(
        ["bash", "-c", 'source "$1"; printf "%s\\n" "$UV_NO_SYNC"', "activate", str(activation)],
        cwd=repo,
        env=clean_env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert activation_result.returncode == 0, activation_result.stderr
    assert activation_result.stdout.strip() == "1"


def test_bootstrap_worktree_help_does_not_invoke_uv(tmp_path: Path) -> None:
    """bootstrap_worktree.sh --help exits 0 before invoking uv."""
    repo, script_dir, env = _make_help_fixture_repo(
        tmp_path,
        ("bootstrap_worktree.sh",),
    )
    result = subprocess.run(
        [str(script_dir / "bootstrap_worktree.sh"), "--help"],
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0
    assert "Usage:" in result.stdout
    assert "uv should not be called" not in result.stderr


def test_coverage_docs_match_effective_source_scope() -> None:
    """Docs must distinguish coverage.py defaults from pytest-cov's effective source."""
    pyproject = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))
    coverage_run = pyproject["tool"]["coverage"]["run"]

    cov_guide_text = COVERAGE_GUIDE.read_text(encoding="utf-8")
    dev_guide_text = DEV_GUIDE.read_text(encoding="utf-8")
    wrapper_text = RUN_TESTS_PARALLEL.read_text(encoding="utf-8")

    assert 'source = ["robot_sf", "fast-pysf/pysocialforce"]' in cov_guide_text
    assert "fast-pysf/pysocialforce" in coverage_run["source"]
    assert 'cmd+=("--cov=robot_sf" "--cov-report=html" "--cov-report=json")' in wrapper_text
    assert "--cov=robot_sf/gym_env" in cov_guide_text
    assert "--cov=robot_sf/benchmark" in cov_guide_text
    assert "--cov=robot_sf/analysis_workbench --cov-branch" in cov_guide_text
    assert "coverage report -m" in cov_guide_text
    assert "Coverage.py imports dotted source names" in cov_guide_text
    assert "Only the `robot_sf/` package" in cov_guide_text
    assert "not included in the local wrapper report" in cov_guide_text
    assert "measure only the `robot_sf/` package" in dev_guide_text
    assert "not included in wrapper reports" in dev_guide_text

    assert '"fast-pysf/tests/*"' in cov_guide_text
    assert '"fast-pysf/examples/*"' in cov_guide_text
    config_section = cov_guide_text.split("## Configuration")[1].split("### Customization")[0]
    assert '"fast-pysf/*"' not in config_section

    assert "branch = true" in config_section
    assert 'data_file = "output/coverage/.coverage"' in config_section
    assert "skip_covered = false" in config_section
    assert "skip_empty = false" in config_section
    assert '"raise NotImplementedError"' in config_section

    assert "fast-pysf/tests/*" in dev_guide_text


def test_coverage_docs_match_ci_workflow_contract() -> None:
    """Docs must accurately reflect CI workflow coverage gate semantics."""
    cov_guide_text = COVERAGE_GUIDE.read_text(encoding="utf-8")
    dev_guide_text = DEV_GUIDE.read_text(encoding="utf-8")
    ci_workflow_text = CI_WORKFLOW.read_text(encoding="utf-8")

    assert "COVERAGE_CORE:" in ci_workflow_text
    assert "ctrace" in ci_workflow_text
    assert "sysmon" in ci_workflow_text
    assert "--minimum-total 85.0" in ci_workflow_text
    assert "coverage combine output/coverage" in ci_workflow_text
    assert 'ROBOT_SF_PYTEST_COVERAGE: "1"' in ci_workflow_text
    assert "changed-coverage-gate:" in ci_workflow_text
    assert '--base-sha "$BASE_SHA"' in ci_workflow_text
    assert '--head-sha "$HEAD_SHA"' in ci_workflow_text
    assert "--json-output output/coverage/changed-coverage-result.json" in ci_workflow_text
    assert "github.event.pull_request.base.sha" in ci_workflow_text
    assert "github.event.pull_request.head.sha" in ci_workflow_text
    assert "github.event.merge_group.base_sha" in ci_workflow_text
    assert '"changed-coverage.v1"' in (
        ROOT / "scripts" / "coverage" / "check_changed_files_coverage.py"
    ).read_text(encoding="utf-8")

    assert "sysmon" in cov_guide_text
    assert "--minimum-total 85.0" in cov_guide_text
    assert "coverage combine" in cov_guide_text
    assert "pull request" in cov_guide_text.lower()
    assert "coverage-gate" in cov_guide_text

    assert "coverage-gate" in dev_guide_text
    assert "changed-coverage-gate" in dev_guide_text
    assert "changed-coverage.v1" in dev_guide_text
    assert "85.0%" in dev_guide_text or "85.0" in dev_guide_text


def test_gh_pr_merge_wrapper_has_valid_shell_syntax() -> None:
    """gh_pr_merge.sh should pass bash -n syntax check."""
    syntax = subprocess.run(
        ["bash", "-n", str(GH_PR_MERGE)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert syntax.returncode == 0, syntax.stderr


def test_gh_pr_merge_wrapper_help() -> None:
    """gh_pr_merge.sh --help and -h print usage and exit 0."""
    for flag in ("--help", "-h"):
        result = subprocess.run(
            [str(GH_PR_MERGE), flag],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        assert result.returncode == 0, result.stderr
        assert "Usage:" in result.stdout
        assert "--match-head-commit" in result.stdout


def test_gh_pr_merge_wrapper_refuses_without_exact_head_binding() -> None:
    """The REST fallback must never run without a full expected head SHA."""
    result = subprocess.run(
        [str(GH_PR_MERGE), "1234", "--match-head-commit", "short"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 2
    assert "requires a full 40-char SHA" in result.stderr


def test_pr_ready_check_optional_lane_defaults_to_worksteal_distribution() -> None:
    """The readiness optional lane must not strand a long test tail on one worker (issue #7842).

    ``--dist load`` assigns items to workers up front, so a heavily parametrized module such as
    ``tests/benchmark/test_case_dossier_figure.py`` can keep one worker busy for minutes after all
    others finish. ``worksteal`` redistributes unstarted items instead. Callers may still override
    the distribution mode explicitly via ``PYTEST_XDIST_DIST``.
    """

    script_text = PR_READY_CHECK.read_text(encoding="utf-8")

    assert '"PYTEST_XDIST_DIST=${PYTEST_XDIST_DIST:-worksteal}"' in script_text, (
        "optional readiness lane must default PYTEST_XDIST_DIST to worksteal with caller override"
    )
    # The pin belongs only on the optional lane invocation; the core lane keeps its default
    # scheduling so core-lane behavior is unchanged.
    core_invocation = script_text.split("run_pr_ready_lane core env", 1)[1].split(
        "if [[ ${#optional_changed_files[@]}", 1
    )[0]
    assert "PYTEST_XDIST_DIST" not in core_invocation, (
        "core lane must not change its distribution default"
    )


def test_pr_ready_check_isolates_audit_launch_smoke_from_optional_xdist() -> None:
    """Issue #9615: keep the latency-sensitive live launch smoke out of xdist contention."""

    script_text = PR_READY_CHECK.read_text(encoding="utf-8")
    node = (
        "tests/render/test_audit_workbench_launch.py::"
        "test_launch_opt_in_binds_fake_app_server_and_private_mcp"
    )

    assert script_text.count(f'optional_audit_launch_smoke="{node}"') == 1
    serial_lane = script_text.split("run_pr_ready_lane optional_launch_smoke env", 1)[1].split(
        "optional_parallel_pytest_addopts=", 1
    )[0]
    parallel_lane = script_text.split("run_pr_ready_lane optional env", 1)[1].split(
        "else\n  if [[ ${#optional_changed_files[@]}", 1
    )[0]
    assert "PYTEST_NUM_WORKERS=1" in serial_lane
    assert '--lane optional "$optional_audit_launch_smoke"' in serial_lane
    assert (
        'optional_parallel_pytest_addopts="${optional_pytest_addopts} --deselect=$optional_audit_launch_smoke"'
        in script_text
    )
    assert '"PYTEST_ADDOPTS=$optional_parallel_pytest_addopts"' in parallel_lane
    assert "PYTEST_NUM_WORKERS=1" not in parallel_lane


def test_worktree_shared_venv_selection_gate_contract() -> None:
    """Issue #8798: selection and freshness checks must run inside one serialized gate."""
    script_text = RUN_WORKTREE_SHARED_VENV.read_text(encoding="utf-8")

    assert 'worktree_selection_key="$(printf' in script_text, (
        "the gate must be keyed per linked worktree"
    )
    assert "robot-sf-venv-selection-${worktree_selection_key}.lockdir" in script_text
    assert script_text.index("acquire_venv_selection_gate") < script_text.index(
        'venv_path="$repo_root/.venv"'
    ), "the gate must be acquired before the environment is selected"
    assert script_text.index("release_venv_selection_gate") < script_text.index(
        'export UV_PROJECT_ENVIRONMENT="$venv_path"'
    ), "the gate must be released before the wrapped command starts"
    assert "trap release_venv_selection_gate EXIT" in script_text, (
        "early fail-closed exits must release the gate"
    )
    assert "timed out waiting for the shared-venv selection gate" in script_text, (
        "a hung gate holder must fail closed instead of waiting forever"
    )


def test_worktree_shared_venv_concurrent_recovery_serializes(
    tmp_path: Path,
) -> None:
    """Issue #8798: a concurrent invocation waits for recovery instead of racing it."""
    stale_scene = "# stale install without normalize_integration_scheme\n"
    repo, main_venv, env = _make_freshness_fixture_repo(tmp_path, installed_scene=stale_scene)
    recovery_log = tmp_path / "recovery-runs.log"
    recovery_script = repo / "scripts" / "dev" / "recover_fast_pysf_worktree.sh"
    recovery_script.write_text(
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        f'echo "start" >> "{recovery_log}"\n'
        "sleep 3\n"
        "mkdir -p .venv/bin\n"
        "cat > .venv/bin/python <<'PY'\n"
        "#!/usr/bin/env bash\n"
        "exit 0\n"
        "PY\n"
        "chmod +x .venv/bin/python\n"
        f'echo "done" >> "{recovery_log}"\n',
        encoding="utf-8",
    )
    recovery_script.chmod(0o755)
    subprocess.run(
        ["git", "add", str(recovery_script.relative_to(repo))],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    )
    subprocess.run(
        ["git", "commit", "-m", "fixture slow recovery helper"],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    )

    worktree = tmp_path / "worktree"
    subprocess.run(
        ["git", "worktree", "add", "--detach", str(worktree)],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    )
    env = {
        **env,
        "VIRTUAL_ENV": str(main_venv),
        "UV_PROJECT_ENVIRONMENT": str(main_venv),
    }

    first = subprocess.Popen(
        [str(RUN_WORKTREE_SHARED_VENV), "--", "python", "-V"],
        cwd=worktree,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    deadline = time.monotonic() + 20
    while not recovery_log.exists() and time.monotonic() < deadline:
        time.sleep(0.05)
    assert recovery_log.exists(), "fixture recovery never started"

    second = subprocess.Popen(
        [str(RUN_WORKTREE_SHARED_VENV), "--", "python", "-V"],
        cwd=worktree,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    _, second_stderr = second.communicate(timeout=60)
    _, first_stderr = first.communicate(timeout=60)

    local_venv = worktree / ".venv"
    assert first.returncode == 7, first_stderr
    assert second.returncode == 7, second_stderr
    assert f"venv={local_venv}" in first_stderr
    assert f"venv={local_venv}" in second_stderr
    assert "Shared-venv selection gate acquired" in second_stderr, (
        "the concurrent invocation must wait on the per-worktree selection gate"
    )
    assert "Recovering stale fast-pysf" not in second_stderr, (
        "the waiting invocation must reuse the recovered environment, not recover again"
    )
    assert recovery_log.read_text(encoding="utf-8").split().count("start") == 1, (
        "concurrent invocations must not race duplicate recovery runs"
    )
