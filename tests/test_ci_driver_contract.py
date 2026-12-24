"""Guard the shared CI phase contract across the shell driver and workflow."""

from __future__ import annotations

import os
import re
import shlex
import subprocess
import tomllib
from pathlib import Path
from typing import Any

import yaml
from packaging.requirements import Requirement

ROOT = Path(__file__).resolve().parents[1]
CI_DRIVER = ROOT / "scripts" / "dev" / "ci_driver.sh"
CI_WORKFLOW = ROOT / ".github" / "workflows" / "ci.yml"
CI_SETUP_ACTION = ROOT / ".github" / "actions" / "setup-ci-python" / "action.yml"
SECURITY_BASELINE_WORKFLOW = ROOT / ".github" / "workflows" / "security-baseline.yml"
CODEQL_WORKFLOW = ROOT / ".github" / "workflows" / "codeql.yml"
WHEEL_INSTALL_SMOKE = ROOT / "scripts" / "validation" / "wheel_install_smoke.sh"
ISSUE_1436_POLICY = ROOT / "docs" / "context" / "issue_1436_reproducibility_flaky_acceptance.md"
QA_TEST_STRATEGY = ROOT / "docs" / "qa_test_strategy.md"
PYPROJECT = ROOT / "pyproject.toml"
WORKFLOWS_DIR = ROOT / ".github" / "workflows"
CI_JOB_TIMEOUTS = {
    "self-hosted-admission": 5,
    "runner-availability": 2,
    "dispatch-ownership": 55,
    "fast-feedback": 45,
    "browser-witnesses": 30,
    "coverage-gate": 20,
    "changed-coverage-gate": 30,
    "compat-matrix": 30,
    "fast-pysf-compat": 10,
    "smoke-artifacts": 30,
    "scenario-validation": 15,
    "new-tests-fail-on-base": 30,
    "reproducibility-check": 20,
    "reproducibility-check-reconciliation": 5,
    "xdist-scratch-isolation": 30,
    "wheel-smoke-install": 30,
    "examples-smoke": 30,
    "notebooks-smoke": 30,
    "determinism-gate": 30,
    "exact-repeat-model-preflight": 30,
    "ci": 5,
}
PHASE_PATTERN = re.compile(
    r"(?:^|\s)(?:\./)?scripts/dev/ci_driver\.sh(?P<args>(?:\s+--?[a-z0-9_-]+|\s+[a-z0-9_-]+)*)",
    re.MULTILINE,
)
USES_PATTERN = re.compile(r"^\s*(?:-\s+)?uses:\s+(?P<value>\S+)(?:\s+#\s*(?P<comment>\S+))?\s*$")
PINNED_ACTION_SHA_PATTERN = re.compile(r"^[0-9a-f]{40}$")
READABLE_ACTION_TAG_PATTERN = re.compile(r"^v[0-9][A-Za-z0-9_.-]*$")


def _driver_phases() -> set[str]:
    """Return phases advertised by the shell CI driver."""
    result = subprocess.run(
        [str(CI_DRIVER), "--list-phases"],
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
        cwd=ROOT,
    )
    assert result.returncode == 0, result.stderr or result.stdout
    return {line.strip() for line in result.stdout.splitlines() if line.strip()}


def _extract_workflow_phases(run_text: str) -> set[str]:
    """Return all ci_driver phase arguments referenced in a workflow run block."""

    normalized = re.sub(r"\\\s*\n", " ", run_text)
    referenced_phases: set[str] = set()
    for match in PHASE_PATTERN.finditer(normalized):
        args = match.group("args")
        if not args or not args.strip():
            continue
        for token in shlex.split(args, comments=True, posix=True):
            if token and not token.startswith("-"):
                referenced_phases.add(token)
    return referenced_phases


def _workflow_phases() -> set[str]:
    """Return CI driver phases referenced by the GitHub Actions workflow."""
    workflow = yaml.safe_load(_workflow_text()) or {}

    referenced_phases: set[str] = set()
    for job in workflow.get("jobs", {}).values():
        for step in job.get("steps", []):
            run_text = step.get("run")
            if not run_text:
                continue
            referenced_phases.update(_extract_workflow_phases(run_text))

    return referenced_phases


def _workflow_job_phases(job_name: str) -> set[str]:
    """Return CI driver phases referenced by a specific workflow job."""
    workflow = yaml.safe_load(_workflow_text())
    steps = workflow["jobs"][job_name].get("steps", [])

    referenced_phases: set[str] = set()
    for step in steps:
        run_text = step.get("run")
        if not run_text:
            continue
        referenced_phases.update(_extract_workflow_phases(run_text))
    return referenced_phases


def _workflow_text() -> str:
    """Return the raw CI workflow text."""
    return CI_WORKFLOW.read_text(encoding="utf-8")


def test_workflows_preserve_push_supersession_and_gate_manual_dispatches() -> None:
    """Manual CI recovery runs cannot cancel or duplicate decisive same-head work (#9340).

    A bounded merge burst can push several main SHAs in quick succession.  The
    intermediate runs are superseded by the final aggregate SHA, which contains
    every earlier commit, so retaining them only adds queue latency without
    adding coverage. Pushes and pull-request updates retain this policy, while
    ``workflow_dispatch`` gets a unique pending identity, then the ownership
    gate admits only one expensive exact-head matrix for the selected branch.

    The non-dispatch branch of the group keeps each ref isolated, so a new
    pull-request push still cancels only its own superseded run.
    """

    workflow = yaml.safe_load(CI_WORKFLOW.read_text(encoding="utf-8")) or {}
    concurrency = workflow.get("concurrency", {})
    assert isinstance(concurrency, dict)
    assert concurrency.get("group") == (
        "${{ github.event_name == 'workflow_dispatch' && "
        "format('{0}-{1}-dispatch-{2}', github.workflow, github.ref, github.run_id) || "
        "format('{0}-{1}', github.workflow, github.ref) }}"
    )
    assert concurrency.get("cancel-in-progress") is True

    jobs = workflow["jobs"]
    gate = jobs["dispatch-ownership"]
    assert gate["concurrency"] == {
        "group": (
            "ci-dispatch-owner-${{ github.event_name == 'workflow_dispatch' && "
            "github.sha || github.run_id }}"
        ),
        "cancel-in-progress": False,
    }
    assert gate["outputs"]["run_full_ci"] == "${{ steps.decision.outputs.run_full_ci }}"
    dispatch_command = "\n".join(step.get("run", "") for step in gate["steps"])
    assert '--target-branch "${GITHUB_REF_NAME}"' in dispatch_command
    assert '--target-ref-type "${GITHUB_REF_TYPE}"' in dispatch_command
    assert "compat-matrix" in jobs
    for job_name in (
        "fast-feedback",
        "compat-matrix",
        "fast-pysf-compat",
        "smoke-artifacts",
        "scenario-validation",
        "reproducibility-check",
        "xdist-scratch-isolation",
        "wheel-smoke-install",
        "examples-smoke",
        "notebooks-smoke",
        "exact-repeat-model-preflight",
    ):
        needs = jobs[job_name]["needs"]
        # Provenance and bounded availability admission precede routed jobs.
        # Ruling: https://github.com/ll7/robot_sf_ll7/pull/10217#issuecomment-6057864254
        expected_needs = (
            ["dispatch-ownership", "self-hosted-admission", "runner-availability"]
            if job_name
            in (
                "fast-feedback",
                "smoke-artifacts",
                "wheel-smoke-install",
                "examples-smoke",
                "notebooks-smoke",
            )
            else "dispatch-ownership"
        )
        assert needs == expected_needs, job_name
        assert "needs.dispatch-ownership.outputs.run_full_ci == 'true'" in jobs[job_name]["if"]
    assert "dispatch-ownership" in jobs["ci"]["needs"]

    codeql = yaml.safe_load(CODEQL_WORKFLOW.read_text(encoding="utf-8")) or {}
    codeql_concurrency = codeql.get("concurrency", {})
    assert isinstance(codeql_concurrency, dict)
    # CodeQL is not the main-CI watcher path and retains its existing policy.
    assert codeql_concurrency.get("cancel-in-progress") is True


def test_aggregate_ci_checks_dispatch_failure_only_after_source_checkout() -> None:
    """The aggregate can report dispatch-gate failures without masking them (#9340)."""
    workflow = yaml.safe_load(_workflow_text()) or {}
    steps = workflow["jobs"]["ci"]["steps"]
    checkout = next(step for step in steps if step.get("id") == "checkout_ci_source")
    checker = next(step for step in steps if step.get("name") == "Check split job results")
    observed = next(
        step for step in steps if step.get("name") == "Record observed exact-head verdict"
    )

    checkout_if = " ".join(checkout["if"].split())
    checker_if = " ".join(checker["if"].split())
    assert checkout_if == (
        "${{ always() && (needs.dispatch-ownership.result != 'success' || "
        "needs.dispatch-ownership.outputs.run_full_ci == 'true') }}"
    )
    assert checkout.get("continue-on-error", False) is False
    assert checker_if == (
        "${{ always() && steps.checkout_ci_source.outcome == 'success' && "
        "(needs.dispatch-ownership.result != 'success' || "
        "needs.dispatch-ownership.outputs.run_full_ci == 'true') }}"
    )

    # Failure and normal full-matrix paths both need checked-out source before
    # invoking the aggregate checker. A successful observation with no matrix
    # keeps the lightweight, no-checkout path and records the observed verdict.
    def checkout_required(owner_result: str, run_full_ci: str) -> bool:
        return owner_result != "success" or run_full_ci == "true"

    def checker_required(owner_result: str, run_full_ci: str, checkout_outcome: str) -> bool:
        return checkout_outcome == "success" and checkout_required(owner_result, run_full_ci)

    assert checkout_required("failure", "false")
    assert checker_required("failure", "false", "success")
    assert not checker_required("failure", "false", "failure")
    assert checkout_required("success", "true")
    assert checker_required("success", "true", "success")
    assert not checkout_required("success", "false")
    assert not checker_required("success", "false", "skipped")

    observed_if = " ".join(observed["if"].split())
    assert "needs.dispatch-ownership.result == 'success'" in observed_if
    assert "needs.dispatch-ownership.outputs.run_full_ci == 'false'" in observed_if
    assert all("checkout_duration_cache" not in str(step.get("if", "")) for step in steps)


def _workflow_files() -> list[Path]:
    """Return tracked GitHub Actions workflow YAML files."""
    return sorted(WORKFLOWS_DIR.glob("*.yml"))


def _workflow_display_path(workflow_file: Path) -> Path:
    """Return a repository-relative workflow path when available."""
    try:
        return workflow_file.relative_to(ROOT)
    except ValueError:
        return workflow_file


def _action_ref_failures_for_line(workflow_file: Path, line_number: int, line: str) -> list[str]:
    """Return action-ref pinning failures for one workflow line."""
    display_path = _workflow_display_path(workflow_file)
    match = USES_PATTERN.match(line)
    if not match:
        return [f"{display_path}:{line_number}: malformed uses line"]

    value = match.group("value")
    if value.startswith("./"):
        return []

    failures: list[str] = []
    action, separator, ref = value.partition("@")
    if not separator:
        return [f"{display_path}:{line_number}: missing action ref"]
    if not PINNED_ACTION_SHA_PATTERN.fullmatch(ref):
        failures.append(f"{display_path}:{line_number}: {action}@{ref} is not pinned")

    comment = match.group("comment")
    if comment is None or not READABLE_ACTION_TAG_PATTERN.fullmatch(comment):
        failures.append(f"{display_path}:{line_number}: missing readable version comment")
    return failures


def _workflow_uses_line_numbers(workflow_file: Path) -> list[int]:
    """Return source lines for structural ``uses`` keys in one workflow."""
    root = yaml.compose(workflow_file.read_text(encoding="utf-8"))
    if root is None:
        return []

    line_numbers: list[int] = []

    def visit(node: yaml.Node) -> None:
        if isinstance(node, yaml.MappingNode):
            for key_node, value_node in node.value:
                if isinstance(key_node, yaml.ScalarNode) and key_node.value == "uses":
                    line_numbers.append(key_node.start_mark.line + 1)
                visit(value_node)
        elif isinstance(node, yaml.SequenceNode):
            for child_node in node.value:
                visit(child_node)

    visit(root)
    return line_numbers


def _workflow_action_ref_failures(workflow_file: Path) -> list[str]:
    """Return action-pin failures for structural ``uses`` keys in one workflow."""
    lines = workflow_file.read_text(encoding="utf-8").splitlines()
    failures: list[str] = []
    for line_number in _workflow_uses_line_numbers(workflow_file):
        failures.extend(
            _action_ref_failures_for_line(workflow_file, line_number, lines[line_number - 1])
        )
    return failures


def _workflow_jobs() -> dict[str, Any]:
    """Return the parsed CI workflow jobs mapping."""
    workflow = yaml.safe_load(_workflow_text()) or {}
    return workflow.get("jobs", {})


def _pyproject() -> dict[str, Any]:
    """Return parsed project metadata."""
    return tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))


def test_torch_213_constraint_is_shared_by_training_and_gpu_extras() -> None:
    """Keep both Torch installation paths on the tested 2.13 release line (issue #5556)."""
    project = _pyproject()["project"]
    optional_dependencies = project["optional-dependencies"]
    training_requirement = next(
        requirement
        for value in optional_dependencies["training"]
        if (requirement := Requirement(value)).name == "torch"
    )
    gpu_requirement = next(
        requirement
        for value in optional_dependencies["gpu"]
        if (requirement := Requirement(value)).name == "torch"
    )
    expected = Requirement("torch>=2.13.0,<2.14.0").specifier

    assert training_requirement.specifier == expected
    assert gpu_requirement.specifier == expected
    # Torch offers no extra for CUDA. A made-up one is ignored by installers, but Dependabot
    # then treats the entry as a second dependency and cannot update it.
    assert gpu_requirement.extras == set()

    lock_data = tomllib.loads((ROOT / "uv.lock").read_text(encoding="utf-8"))
    locked_project = next(item for item in lock_data["package"] if item["name"] == "robot-sf")
    locked_metadata = locked_project.get("metadata", {})
    assert isinstance(locked_metadata, dict)
    requires_dist = locked_metadata.get("requires-dist", [])
    assert isinstance(requires_dist, list)
    locked_torch = {
        (item.get("marker"), tuple(item.get("extras", []))): item
        for item in requires_dist
        if isinstance(item, dict) and item.get("name") == "torch"
    }

    training_lock = locked_torch.get(("extra == 'training'", ()))
    gpu_lock = locked_torch.get(("extra == 'gpu'", ()))
    assert training_lock is not None, "uv.lock is missing the training Torch entry"
    assert gpu_lock is not None, "uv.lock is missing the gpu Torch entry"
    assert training_lock.get("specifier") == ">=2.13.0,<2.14.0"
    assert gpu_lock.get("specifier") == ">=2.13.0,<2.14.0"


def test_extract_workflow_phases_handles_multiple_phase_args() -> None:
    """Capture all phase arguments from one workflow run stanza."""

    run_text = """
    scripts/dev/ci_driver.sh lint   test
    ./scripts/dev/ci_driver.sh   --verbose smoke artifact-policy
    """

    assert _extract_workflow_phases(run_text) == {
        "lint",
        "test",
        "smoke",
        "artifact-policy",
    }


def test_extract_workflow_phases_handles_line_continuations() -> None:
    """Capture phases when a workflow command uses shell line continuations."""

    run_text = """
    scripts/dev/ci_driver.sh \
      lint \
      typecheck
    """

    assert _extract_workflow_phases(run_text) == {"lint", "typecheck"}


def test_ci_workflow_only_references_known_driver_phases() -> None:
    """Fail if the workflow drifts to a non-existent shared CI phase.

    This matters because issue 533 makes the shell driver the canonical source
    for CI validation phase names, so the workflow must only reference phases
    the driver advertises.
    """

    driver_phases = _driver_phases()
    workflow_phases = _workflow_phases()

    assert workflow_phases, "workflow no longer references scripts/dev/ci_driver.sh"
    assert workflow_phases <= driver_phases, (
        f"unknown workflow phases: {sorted(workflow_phases - driver_phases)}"
    )


def test_ci_workflow_splits_fast_feedback_from_smoke_artifacts() -> None:
    """Keep fast PR feedback independent from the heavier smoke/artifact lane."""
    workflow = yaml.safe_load(_workflow_text())

    assert {"fast-feedback", "smoke-artifacts"} <= set(workflow["jobs"])
    assert _workflow_job_phases("fast-feedback") == {"lint", "typecheck", "test"}
    assert _workflow_job_phases("smoke-artifacts") == {"smoke", "artifact-policy"}
    assert workflow["jobs"]["fast-feedback"]["needs"] == [
        "dispatch-ownership",
        "self-hosted-admission",
        "runner-availability",
    ]


def test_ci_driver_perf_command_inherits_safe_path_for_cold_samples() -> None:
    """Cold Python children must not import benchmark/types.py as stdlib types."""
    driver = CI_DRIVER.read_text(encoding="utf-8")
    perf_array = driver.split("local perf_cmd=(", 1)[1].split(")", 1)[0]
    assert shlex.split(perf_array)[:7] == [
        "env",
        "PYTHONSAFEPATH=1",
        "uv",
        "run",
        "python",
        "-m",
        "robot_sf.benchmark.perf_cold_warm",
    ]
    assert '"${perf_cmd[@]}" --fail-on-regression' in driver
    assert '\n    "${perf_cmd[@]}"\n' in driver


def test_ci_workflow_combines_sharded_main_coverage_before_enforcing_floor() -> None:
    """Keep main fast by combining complete coverage from six full-suite shards."""
    workflow = yaml.safe_load(_workflow_text())
    fast_feedback = workflow["jobs"]["fast-feedback"]
    coverage_gate = workflow["jobs"]["coverage-gate"]
    changed_coverage_gate = workflow["jobs"]["changed-coverage-gate"]
    fast_feedback_steps = fast_feedback["steps"]
    coverage_steps = coverage_gate["steps"]
    checkout_step = next(step for step in fast_feedback_steps if step.get("name") == "Checkout")
    upload_step = next(
        step for step in fast_feedback_steps if step.get("name") == "Upload coverage shard"
    )
    floor_step = next(
        step for step in coverage_steps if step.get("name") == "Enforce absolute coverage floor"
    )
    baseline_step = next(
        step for step in coverage_steps if step.get("name") == "Compare coverage with baseline"
    )
    combine_step = next(
        step for step in coverage_steps if step.get("name") == "Combine coverage shards"
    )

    assert fast_feedback["strategy"]["matrix"]["shard"] == [1, 2, 3, 4, 5, 6]
    assert fast_feedback["env"]["PYTEST_SHARD_COUNT"] == 6
    # PRs admit affected slow witnesses; main and merge groups still collect
    # every slow test before the absolute coverage floor is applied.
    assert fast_feedback["env"]["ROBOT_SF_SHARD_INCLUDE_SLOW"] == (
        "${{ github.event_name == 'pull_request' && '0' || '1' }}"
    )
    assert fast_feedback["env"]["ROBOT_SF_PYTEST_COVERAGE"] == "1"
    assert "matrix.shard" in fast_feedback["env"]["COVERAGE_FILE"]
    coverage_core = workflow["env"]["COVERAGE_CORE"]
    assert "github.event_name == 'pull_request'" in coverage_core
    assert "github.event_name == 'merge_group'" in coverage_core
    assert "ctrace" in coverage_core
    assert "sysmon" in coverage_core
    assert "github.event.pull_request.head.sha" in checkout_step["with"]["ref"]
    assert "if" not in upload_step
    assert upload_step["with"]["include-hidden-files"] is True
    assert coverage_gate["needs"] == "fast-feedback"
    assert "github.event_name != 'pull_request'" in coverage_gate["if"]
    assert "coverage combine output/coverage" in combine_step["run"]
    assert "coverage json" in combine_step["run"]
    assert "coverage html" in combine_step["run"]
    assert "if" not in floor_step
    assert "continue-on-error" not in floor_step
    assert "--minimum-total 85.0" in floor_step["run"]
    assert "--absolute-only" in floor_step["run"]
    assert "--current output/coverage/coverage.json" in floor_step["run"]
    assert baseline_step["continue-on-error"] is True
    assert "--threshold 1.0" in baseline_step["run"]
    assert "--fail-on-decrease" not in baseline_step["run"]
    assert "coverage-gate" in workflow["jobs"]["ci"]["needs"]
    assert changed_coverage_gate["needs"] == "fast-feedback"
    assert "github.event_name == 'pull_request'" in changed_coverage_gate["if"]
    assert "github.event_name == 'merge_group'" in changed_coverage_gate["if"]
    changed_coverage_run = "\n".join(
        str(step.get("run", "")) for step in changed_coverage_gate["steps"]
    )
    assert "scripts/dev/check_fast_lane_routing.py" not in changed_coverage_run
    assert '--base-sha "$BASE_SHA"' in changed_coverage_run
    assert '--head-sha "$HEAD_SHA"' in changed_coverage_run
    assert "--json-output output/coverage/changed-coverage-result.json" in changed_coverage_run
    assert "changed-coverage-gate" in workflow["jobs"]["ci"]["needs"]


def test_parallel_test_driver_supports_full_sharded_coverage() -> None:
    """Require explicit slow-test and coverage controls for main's sharded pass."""
    script_text = (ROOT / "scripts" / "dev" / "run_tests_parallel.sh").read_text(encoding="utf-8")

    assert "ROBOT_SF_SHARD_INCLUDE_SLOW" in script_text
    assert '"$include_slow" != "1"' in script_text
    assert '[[ "$coverage_enabled" == "1" ]]' in script_text
    assert '[[ -z "${COVERAGE_FILE:-}" ]]' in script_text
    assert 'mkdir -p "$(dirname "$COVERAGE_FILE")"' in script_text
    assert 'cmd+=("--cov=robot_sf" "--cov-report=")' in script_text


def test_ci_workflow_requires_the_proven_core_compatibility_matrix() -> None:
    """Gate aggregate CI on the proven Linux/macOS and Python compatibility matrix."""
    workflow = yaml.safe_load(_workflow_text())
    compat_matrix = workflow["jobs"]["compat-matrix"]
    steps = compat_matrix.get("steps", [])
    setup_step = next(
        (step for step in steps if step.get("uses") == "./.github/actions/setup-ci-python"),
        None,
    )
    assert setup_step is not None, "setup-ci-python step not found in compat-matrix job"
    test_steps = [step.get("run", "") for step in steps]

    assert "continue-on-error" not in compat_matrix
    assert compat_matrix["strategy"]["fail-fast"] is False
    assert compat_matrix["strategy"]["matrix"] == {
        "os": "${{ fromJSON(needs.dispatch-ownership.outputs.compat_os) }}",
        "python": ["3.11", "3.13"],
    }
    path_step = next(
        step
        for step in workflow["jobs"]["dispatch-ownership"]["steps"]
        if step.get("id") == "paths"
    )
    assert 'compat_os=["ubuntu-latest","macos-latest"]' in path_step["run"]
    assert setup_step["with"] == {
        "node": "true",
        "python-version": "${{ matrix.python }}",
        "sync-args": "--extra viz --extra maps --frozen",
    }
    probe_index = next(
        index
        for index, step in enumerate(steps)
        if "check_compat_import_profile.py" in step.get("run", "")
    )
    test_index = next(
        index
        for index, step in enumerate(steps)
        if "pytest tests/common tests/contract tests/factories" in step.get("run", "")
    )
    assert probe_index < test_index
    assert any(
        "pytest tests/common tests/contract tests/factories tests/gym_env tests/maps" in step
        and "tests/nav tests/ped_npc tests/render tests/scenarios" in step
        and "tests/sensor tests/sim tests/unit" in step
        and '-q -m "not slow"' in step
        for step in test_steps
    )
    aggregate = workflow["jobs"]["ci"]
    assert "compat-matrix" in aggregate["needs"]


def test_ci_setup_action_supports_core_matrix_dependencies_on_macos() -> None:
    """Keep the shared setup action usable by the backend-light macOS matrix."""
    action = yaml.safe_load(CI_SETUP_ACTION.read_text(encoding="utf-8"))
    steps = action.get("runs", {}).get("steps", [])
    system_packages_step = next(
        (step for step in steps if step.get("name") == "System packages for headless"),
        None,
    )
    sync_step = next(
        (step for step in steps if step.get("name", "").startswith("Sync dependencies")),
        None,
    )

    assert system_packages_step is not None, "System packages step not found"
    assert sync_step is not None, "Sync dependencies step not found"
    assert action["inputs"]["sync-args"]["default"] == "--all-extras --frozen"
    assert "runner.os == 'Linux'" in system_packages_step["if"]
    assert "inputs.install-system-packages == 'true'" in system_packages_step["if"]
    assert sync_step["env"]["CI_STEP_TIMEOUT_SECONDS"] == "1200"
    assert "${{ inputs.sync-args }}" in sync_step["run"]


def test_examples_smoke_uses_narrow_lock_backed_dependency_group() -> None:
    """Keep examples setup bounded to dependencies exercised by its smoke lane."""
    workflow = yaml.safe_load(_workflow_text())
    setup_step = next(
        (
            step
            for step in workflow["jobs"]["examples-smoke"]["steps"]
            if step.get("uses") == "./.github/actions/setup-ci-python"
        ),
        None,
    )

    assert setup_step is not None, "examples-smoke setup step not found"
    assert setup_step["with"] == {
        "sync-args": "--group examples --frozen",
        "install-system-packages": "${{ runner.environment == 'github-hosted' && 'true' || 'false' }}",
    }

    dependency_groups = _pyproject()["dependency-groups"]
    assert dependency_groups["examples"] == [
        "robot_sf[viz,benchmark]",
        "scikit-learn>=1.9.0",
        "stable-baselines3>=2.9.0",
        "torch>=2.13.0,<2.14.0",
    ]
    optional_dependencies = _pyproject()["project"]["optional-dependencies"]
    all_extras = (
        "robot_sf[viz,maps,benchmark,training,gpu,recurrent,progress,"
        "analytics,browser,sacadrl,socnav,criticality]"
    )
    assert all_extras in optional_dependencies["all"]


def test_ci_setup_action_installs_rendered_page_qa_dependency() -> None:
    """Keep the shared Linux setup aligned with the evidence builder's PDF QA contract."""
    action = yaml.safe_load(CI_SETUP_ACTION.read_text(encoding="utf-8"))
    system_packages_step = next(
        (
            step
            for step in action["runs"]["steps"]
            if step.get("name") == "System packages for headless"
        ),
        None,
    )

    assert system_packages_step is not None, "System packages step not found"
    assert "poppler-utils" in system_packages_step["run"]


def test_security_advisory_skips_unneeded_linux_system_packages() -> None:
    """Keep the Ruff-only advisory independent of unrelated hosted apt repositories."""
    action = yaml.safe_load(CI_SETUP_ACTION.read_text(encoding="utf-8"))
    system_packages_step = next(
        (
            step
            for step in action["runs"]["steps"]
            if step.get("name") == "System packages for headless"
        ),
        None,
    )
    security_workflow = yaml.safe_load(SECURITY_BASELINE_WORKFLOW.read_text(encoding="utf-8"))
    setup_step = next(
        (
            step
            for step in security_workflow["jobs"]["ruff-security-advisory"]["steps"]
            if step.get("uses") == "./.github/actions/setup-ci-python"
        ),
        None,
    )

    assert action["inputs"]["install-system-packages"]["default"] == "true"
    assert system_packages_step is not None, "System packages step not found"
    assert (
        system_packages_step["if"]
        == "${{ runner.os == 'Linux' && inputs.install-system-packages == 'true' }}"
    )
    assert setup_step is not None, "security-baseline setup step not found"
    assert setup_step["with"] == {"install-system-packages": "false"}


def test_ci_workflow_examples_smoke_is_independent_and_required_by_aggregate() -> None:
    """Keep example smoke tests in a separately timed job required by aggregate CI."""
    workflow = yaml.safe_load(_workflow_text())

    assert "examples-smoke" in workflow["jobs"]
    assert _workflow_job_phases("examples-smoke") == {"examples-smoke"}
    assert workflow["jobs"]["examples-smoke"]["needs"] == [
        "dispatch-ownership",
        "self-hosted-admission",
        "runner-availability",
    ]
    assert "examples-smoke" in workflow["jobs"]["ci"]["needs"]


def test_ci_workflow_examples_smoke_has_bounded_checkout_retry_and_fail_closed_guard() -> None:
    """Bounded checkout retry with explicit fail-closed guard (issue #6946).

    When ``actions/checkout`` cannot verify GitHub's TLS certificate, the job
    must retry a small bounded number of times without disabling TLS
    verification. If every attempt fails, a dedicated guard step must fail the
    job, report that no example tests ran, and provide a bounded rerun command.
    This keeps checkout/infrastructure failure clearly separated from code-test
    evidence.
    """
    workflow = yaml.safe_load(_workflow_text())
    job = workflow["jobs"]["examples-smoke"]
    steps = job["steps"]

    attempt_1 = next(
        (step for step in steps if step.get("id") == "checkout_attempt_1"),
        None,
    )
    attempt_2 = next(
        (step for step in steps if step.get("id") == "checkout_attempt_2"),
        None,
    )
    attempt_3 = next(
        (step for step in steps if step.get("id") == "checkout_attempt_3"),
        None,
    )
    guard = next(
        (step for step in steps if step.get("name") == "Fail-closed guard when checkout fails"),
        None,
    )

    assert attempt_1 is not None, "checkout_attempt_1 step not found"
    assert attempt_2 is not None, "checkout_attempt_2 step not found"
    assert attempt_3 is not None, "checkout_attempt_3 step not found"
    assert guard is not None, "fail-closed guard step not found"

    pinned_checkout = "actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1"
    for attempt in (attempt_1, attempt_2, attempt_3):
        assert attempt["uses"] == pinned_checkout
        assert attempt.get("continue-on-error") is True
        # Preserve the existing checkout semantics: the only option is the
        # credential-hardening flag, and in particular no TLS-bypassing
        # configuration is injected.
        assert attempt.get("with") == {"persist-credentials": False}

    assert attempt_2["if"] == "steps.checkout_attempt_1.outcome == 'failure'"
    assert attempt_3["if"] == (
        "steps.checkout_attempt_1.outcome == 'failure' && "
        "steps.checkout_attempt_2.outcome == 'failure'"
    )

    assert guard["if"] == (
        "steps.checkout_attempt_1.outcome == 'failure' && "
        "steps.checkout_attempt_2.outcome == 'failure' && "
        "steps.checkout_attempt_3.outcome == 'failure'"
    )

    guard_run = guard.get("run", "")
    assert "$GITHUB_STEP_SUMMARY" in guard_run
    assert "No example smoke tests ran." in guard_run
    assert "not bypassed" in guard_run
    assert 'gh run rerun "$GITHUB_RUN_ID" --failed' in guard_run
    assert "::error::" in guard_run
    assert "exit 1" in guard_run

    # Structural check: no insecure TLS bypass anywhere in the examples-smoke job.
    job_text = yaml.dump(job)
    tls_bypass_signals = [
        "GIT_SSL_NO_VERIFY",
        "sslVerify=false",
        "NODE_TLS_REJECT_UNAUTHORIZED",
        "GIT_HTTP_SSL_VERIFY",
        "tls.skip_verify",
        "insecure-skip-verify",
    ]
    for signal in tls_bypass_signals:
        assert signal.lower() not in job_text.lower(), (
            f"examples-smoke must not disable TLS verification: found {signal!r}"
        )


def test_ci_workflow_notebooks_smoke_is_independent_and_required_by_aggregate() -> None:
    """Keep notebook execution in a separately timed job required by aggregate CI."""
    workflow = yaml.safe_load(_workflow_text())

    assert "notebooks-smoke" in workflow["jobs"]
    assert _workflow_job_phases("notebooks-smoke") == {"notebooks-smoke"}
    assert workflow["jobs"]["notebooks-smoke"]["needs"] == [
        "dispatch-ownership",
        "self-hosted-admission",
        "runner-availability",
    ]
    assert "notebooks-smoke" in workflow["jobs"]["ci"]["needs"]


def test_ci_workflow_wheel_smoke_is_independent_and_required_by_aggregate() -> None:
    """Keep wheel install smoke in a separately timed job required by aggregate CI."""
    workflow = yaml.safe_load(_workflow_text())
    wheel_smoke_steps = workflow["jobs"]["wheel-smoke-install"]["steps"]
    wheel_smoke_run_blocks = [step.get("run", "") for step in wheel_smoke_steps]

    assert "wheel-smoke-install" in workflow["jobs"]
    assert any("uv build" in run_block for run_block in wheel_smoke_run_blocks)
    assert any("wheel_install_smoke.sh" in run_block for run_block in wheel_smoke_run_blocks)
    assert workflow["jobs"]["wheel-smoke-install"]["needs"] == [
        "dispatch-ownership",
        "self-hosted-admission",
        "runner-availability",
    ]
    assert "wheel-smoke-install" in workflow["jobs"]["ci"]["needs"]


def test_ci_workflow_scenario_validation_is_exact_and_blocking() -> None:
    """Require both pinned scenario checks and their aggregate gate dependency."""

    workflow = yaml.safe_load(_workflow_text())
    job = workflow["jobs"]["scenario-validation"]
    run_blocks = [step.get("run", "") for step in job["steps"]]

    assert job["timeout-minutes"] == 15
    checkout = next(
        step for step in job["steps"] if step.get("name") == "Checkout exact evaluated head"
    )
    assert "github.event.pull_request.head.sha" in checkout["with"]["ref"]
    assert any(
        "check_scenario_archetype_geometry.py" in run
        and "--fail-on-violation" in run
        and "archetype_validation_waivers.yaml" in run
        for run in run_blocks
    )
    assert any(
        "check_scenario_archetype_parameters.py" in run
        and "--fail-on-violation" in run
        and "archetype_validation_waivers.yaml" in run
        for run in run_blocks
    )
    assert "scenario-validation" in workflow["jobs"]["ci"]["needs"]


def test_wheel_install_smoke_uses_dependency_resolution_and_runtime_env_step() -> None:
    """Wheel smoke should catch missing package metadata and core runtime dependencies."""
    smoke_text = WHEEL_INSTALL_SMOKE.read_text(encoding="utf-8")

    project_install = next(
        line for line in smoke_text.splitlines() if line.startswith('"${PIP_BIN}" install ')
    )
    assert "--no-deps" not in project_install
    assert '--no-cache-dir "${WHEEL_PATH}"' in project_install
    assert "wheel_with_dependency_resolution" in smoke_text
    assert "make_crowd_sim_env" in smoke_text
    assert "env.reset(seed=1001)" in smoke_text
    assert "env.step()" in smoke_text
    assert "PYTHONPATH= PYTHONNOUSERSITE=1" in smoke_text


def test_benchmark_reproducibility_smoke_uses_development_seed_defaults() -> None:
    """The hosted episode-generating smoke must never default to retired seeds."""
    import ast

    tree = ast.parse((ROOT / "scripts" / "benchmark_repro_check.py").read_text())
    pipeline = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "run_benchmark_pipeline"
    )
    assert ast.literal_eval(pipeline.args.defaults[-1]) == 1001
    episode_calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "run_benchmark_pipeline"
    ]
    assert len(episode_calls) == 2
    assert all(
        ast.literal_eval(next(kw.value for kw in call.keywords if kw.arg == "seed")) == 1001
        for call in episode_calls
    ), "hosted reproducibility smoke must resolve dev seeds 1001 and 1002"


def test_wheel_install_smoke_tests_optional_extras_independently() -> None:
    """Optional extras should be installable one at a time from the built wheel."""
    smoke_text = WHEEL_INSTALL_SMOKE.read_text(encoding="utf-8")

    assert "ROBOT_SF_WHEEL_INSTALL_SMOKE_EXTRAS" in smoke_text
    assert "progress analytics viz" in smoke_text
    assert '"${extra_pip}" install --no-cache-dir "${WHEEL_PATH}[${extra}]"' in smoke_text
    assert '"extras": json.loads(extras_status_json)' in smoke_text


def test_wheel_console_scripts_have_an_installed_package_boundary() -> None:
    """Every declared entry point must have an explicit wheel package boundary."""
    project = _pyproject()
    scripts = project["project"]["scripts"]
    force_include = project["tool"]["hatch"]["build"]["targets"]["wheel"]["force-include"]
    sdist_include = project["tool"]["hatch"]["build"]["targets"]["sdist"]["include"]
    smoke_text = WHEEL_INSTALL_SMOKE.read_text(encoding="utf-8")

    # Hatchling discovers ``robot_sf`` itself, but the other entry-point roots
    # are outside that package and therefore need an explicit force-include
    # boundary. Keep this assertion coupled to the advertised roster so a new
    # console script cannot silently regress to source-checkout-only behavior.
    # Keep the top-level ``scripts`` package a namespace in the wheel: a regular
    # package there can shadow the source checkout in developer environments.
    assert "scripts/__init__.py" not in force_include
    for target in scripts.values():
        module = target.split(":", 1)[0]
        root = module.split(".", 1)[0]
        if root == "robot_sf":
            continue
        module_path = module.replace(".", "/")
        assert (
            root in force_include
            or f"{module_path}.py" in force_include
            or f"{module_path}/__init__.py" in force_include
        ), f"entry point {module!r} has no wheel package boundary"
        assert any(
            path in sdist_include
            for path in (f"/{root}", f"/{module_path}.py", f"/{module_path}/__init__.py")
        ), f"entry point {module!r} has no source-distribution package boundary"

    assert "importlib.metadata" in smoke_text
    assert "subprocess.run" in smoke_text
    assert 'export SDL_VIDEODRIVER="dummy"' in smoke_text
    assert 'export MPLBACKEND="Agg"' in smoke_text
    assert 'export PYGAME_HIDE_SUPPORT_PROMPT="1"' in smoke_text
    assert '"console_script_probes": console_probes["entries"]' in smoke_text


def test_wheel_console_metadata_lookup_avoids_source_checkout_cwd() -> None:
    """The installed-wheel metadata probe must not be shadowed by checkout metadata."""
    smoke_text = WHEEL_INSTALL_SMOKE.read_text(encoding="utf-8")
    console_block = smoke_text.split('console_scripts_path="${WORK_DIR}/console-scripts.json"', 1)[
        1
    ]
    console_block = console_block.split('extras_status_json="[]"', 1)[0]

    assert console_block.count("cd /tmp") == 2
    assert 'PYTHONPATH= PYTHONNOUSERSITE=1 "${PYTHON_BIN}" - "${console_scripts_path}"' in (
        console_block
    )


def test_wheel_metadata_vendors_compatible_fast_pysf_package() -> None:
    """Clean wheel installs must not resolve the incompatible PyPI pysocialforce package."""
    project = _pyproject()
    dependency_names = {
        Requirement(dependency).name for dependency in project["project"]["dependencies"]
    }
    wheel_force_include = project["tool"]["hatch"]["build"]["targets"]["wheel"]["force-include"]
    sdist_includes = project["tool"]["hatch"]["build"]["targets"]["sdist"]["include"]

    assert "pysocialforce" not in dependency_names
    assert wheel_force_include["fast-pysf/pysocialforce"] == "pysocialforce"
    assert "/fast-pysf/pysocialforce" in sdist_includes


def test_wheel_target_uses_hatch_namespace_without_inert_hatchling_block() -> None:
    """The wheel target must live under tool.hatch and must not carry an inert tool.hatchling block."""
    project = _pyproject()
    wheel = project["tool"]["hatch"]["build"]["targets"]["wheel"]

    assert "force-include" in wheel

    hatchling_wheel = (
        project.get("tool", {})
        .get("hatchling", {})
        .get("build", {})
        .get("targets", {})
        .get("wheel", {})
    )
    assert not hatchling_wheel


def test_source_distribution_excludes_model_artifacts() -> None:
    """Keep model weights outside the source-distribution boundary (issue #7297)."""
    sdist = _pyproject()["tool"]["hatch"]["build"]["targets"]["sdist"]
    includes = sdist["include"]
    excludes = sdist["exclude"]

    assert "/model/**" in excludes
    assert not any(path == "/model" or path.startswith("/model/") for path in includes)


def test_ci_driver_test_phase_excludes_separately_timed_examples() -> None:
    """Keep example smoke timing out of the fast-feedback pytest phase."""
    driver_text = CI_DRIVER.read_text(encoding="utf-8")

    assert (
        '"$SCRIPT_DIR/run_tests_parallel.sh" --ignore=tests/examples/test_examples_run.py'
        in driver_text
    )
    assert "uv run python scripts/validation/run_examples_smoke.py --skip-perf-tests" in driver_text


def test_ci_workflow_does_not_download_apt_fast_at_runtime() -> None:
    """Avoid bespoke apt-fast bootstrap in hosted CI."""
    workflow_text = _workflow_text()

    assert "apt-fast" not in workflow_text
    assert "raw.githubusercontent.com/ilikenwf/apt-fast" not in workflow_text


def test_workflow_action_refs_are_pinned_with_readable_version_comments() -> None:
    """Reject mutable action refs while keeping the intended upstream version visible."""
    failures: list[str] = []

    for workflow_file in _workflow_files():
        failures.extend(_workflow_action_ref_failures(workflow_file))

    assert not failures, "\n".join(failures)


def test_action_ref_parser_handles_list_items_and_local_actions() -> None:
    """Parse workflow action refs without false failures for YAML lists or local actions."""
    workflow_file = WORKFLOWS_DIR / "ci.yml"
    pinned_sha = "34e114876b0b11c390a56381ad16ebd13914f8d5"

    assert (
        _action_ref_failures_for_line(
            workflow_file,
            1,
            f"      - uses: actions/checkout@{pinned_sha} # v4",
        )
        == []
    )
    assert (
        _action_ref_failures_for_line(workflow_file, 2, "      - uses: ./.github/actions/cache")
        == []
    )
    assert _action_ref_failures_for_line(workflow_file, 3, "      - uses:") == [
        ".github/workflows/ci.yml:3: malformed uses line"
    ]


def test_workflow_uses_scan_ignores_block_scalar_text(tmp_path: Path) -> None:
    """Select structural action directives without matching block-scalar text."""
    workflow_file = tmp_path / "workflow.yml"
    workflow_file.write_text(
        "jobs:\n"
        "  verify:\n"
        "    steps:\n"
        "      - run: |\n"
        "          printf 'uses: actions/checkout@mutable'\n"
        "      - uses: actions/checkout@34e114876b0b11c390a56381ad16ebd13914f8d5 # v4\n"
        "      - uses:\n",
        encoding="utf-8",
    )

    assert _workflow_action_ref_failures(workflow_file) == [
        f"{workflow_file}:7: malformed uses line"
    ]


def test_ci_workflow_jobs_have_explicit_timeout_bounds() -> None:
    """Keep every CI job bounded against hung GitHub Actions runs."""
    jobs = _workflow_jobs()

    assert set(CI_JOB_TIMEOUTS) == set(jobs)
    for job_name, expected_timeout in CI_JOB_TIMEOUTS.items():
        assert jobs[job_name].get("timeout-minutes") == expected_timeout


def test_ci_driver_passes_shell_syntax() -> None:
    """The shared CI driver must be parseable by bash."""
    result = subprocess.run(
        ["bash", "-n", str(CI_DRIVER)],
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
        cwd=ROOT,
    )
    assert result.returncode == 0, result.stderr or result.stdout


def test_ci_driver_artifact_policy_uses_no_sync() -> None:
    """artifact-policy must not re-enter dependency sync after an earlier sync failure.

    If the initial ``uv sync`` step hangs or fails, the always-run artifact-policy
    cleanup step would otherwise trigger another sync and hang the job.  Using
    ``uv run --no-sync`` keeps the guard bounded.
    """
    driver_text = CI_DRIVER.read_text(encoding="utf-8")
    assert "uv run --no-sync python scripts/tools/check_artifact_root.py" in driver_text


def test_ci_driver_lint_reports_all_failures_without_short_circuiting(tmp_path: Path) -> None:
    """The lint phase must enumerate every failure, not stop at the first (issue #5960).

    Reproduces the exact bug class from the issue: a branch with BOTH a format
    violation (ruff format) and a new broad exception must report BOTH in one run.
    We stub ``uv``/``python`` so the real ``run_lint_phase`` logic in ci_driver.sh
    executes without a Python environment, then assert that all failing checks ran
    and the phase still exits non-zero.
    """

    # Stub `uv` so `uv run <tool> <args>` proxies to the local interpreter (or a
    # failing stub). We map each known lint check to a deterministic pass/fail so we
    # can force BOTH ruff format AND broad-exception failures simultaneously.
    stub_dir = tmp_path / "ci_driver_lint_stub"
    stub_dir.mkdir(parents=True, exist_ok=True)
    uv_stub = stub_dir / "uv"
    python_stub = stub_dir / "python"

    # `uv run` forwards to our python stub. We detect which check is running via the
    # args so we can make the broad-exception check fail.
    uv_stub.write_text(
        '#!/usr/bin/env bash\nset -- "${@:3}"\nexec "' + str(python_stub) + '" "$@"\n',
        encoding="utf-8",
    )
    python_stub.write_text(
        "#!/usr/bin/env python3\n"
        "import sys\n"
        "# ruff format --check -> fail (format violation)\n"
        "if 'format' in sys.argv and '--check' in sys.argv:\n"
        "    sys.stderr.write('would reformat file.py\\n')\n"
        "    sys.exit(1)\n"
        "# check_broad_exceptions -> fail (new broad exception)\n"
        "if 'check_broad_exceptions' in sys.argv[0] or sys.argv[-1].endswith('check_broad_exceptions.py'):\n"
        "    sys.stderr.write('broad exception ratchet increased\\n')\n"
        "    sys.exit(1)\n"
        "# ruff check -> pass; version alignment -> pass\n"
        "sys.exit(0)\n",
        encoding="utf-8",
    )
    uv_stub.chmod(0o755)
    python_stub.chmod(0o755)

    env = dict(os.environ)
    env["PATH"] = f"{stub_dir}:{env.get('PATH', '')}"
    env["CI_DRIVER_GITHUB_REF"] = "refs/heads/feature"
    env["CI_DRIVER_EVENT_NAME"] = "pull_request"

    result = subprocess.run(
        [str(CI_DRIVER), "lint"],
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
        cwd=ROOT,
        env=env,
    )

    combined = result.stdout + result.stderr
    # Both independent failures must appear in a single run.
    assert "would reformat" in combined, f"format failure not surfaced:\n{combined}"
    assert "broad exception ratchet increased" in combined, (
        f"broad-exception failure not surfaced:\n{combined}"
    )
    # The phase must still fail overall.
    assert result.returncode != 0, f"lint phase exited zero despite failures:\n{combined}"


def test_ci_driver_lint_passes_when_all_checks_pass(tmp_path: Path) -> None:
    """The lint phase must exit zero when every check passes (issue #5960)."""

    stub_dir = tmp_path / "ci_driver_lint_stub_pass"
    stub_dir.mkdir(parents=True, exist_ok=True)
    uv_stub = stub_dir / "uv"
    python_stub = stub_dir / "python"

    uv_stub.write_text(
        '#!/usr/bin/env bash\nset -- "${@:3}"\nexec "' + str(python_stub) + '" "$@"\n',
        encoding="utf-8",
    )
    python_stub.write_text("#!/usr/bin/env python3\nimport sys\nsys.exit(0)\n", encoding="utf-8")
    uv_stub.chmod(0o755)
    python_stub.chmod(0o755)

    env = dict(os.environ)
    env["PATH"] = f"{stub_dir}:{env.get('PATH', '')}"
    env["CI_DRIVER_GITHUB_REF"] = "refs/heads/main"
    env["CI_DRIVER_EVENT_NAME"] = "push"

    result = subprocess.run(
        [str(CI_DRIVER), "lint"],
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
        cwd=ROOT,
        env=env,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_reproducibility_check_job_contract() -> None:
    """Verify reproducibility-check trigger, fail-closed, and ci-aggregate exclusion.

    The reproducibility-check job runs on pull_request and workflow_dispatch,
    has no continue-on-error, and is intentionally excluded from the ci
    aggregate's needs list so it provides visible diagnostic evidence without
    blocking PR merges.
    """
    workflow = yaml.safe_load(_workflow_text())
    repro_job = workflow["jobs"]["reproducibility-check"]
    ci_job = workflow["jobs"]["ci"]

    # Trigger is exclusively pull_request OR workflow_dispatch. Equality is
    # intentional: containment would allow an undocumented third event.
    assert repro_job["if"] == (
        "needs.dispatch-ownership.outputs.run_full_ci == 'true' && "
        "(github.event_name == 'pull_request' || github.event_name == 'workflow_dispatch')"
    )

    # No continue-on-error on the job or any step
    assert "continue-on-error" not in repro_job
    for step in repro_job.get("steps", []):
        assert "continue-on-error" not in step

    # Excluded from ci aggregate needs
    assert "reproducibility-check" not in ci_job["needs"]
    reconciliation_job = workflow["jobs"]["reproducibility-check-reconciliation"]
    assert reconciliation_job["needs"] == ["reproducibility-check"]
    assert "always()" in reconciliation_job["if"]
    assert reconciliation_job["continue-on-error"] is True
    assert reconciliation_job["permissions"] == {
        "actions": "read",
        "checks": "write",
        "contents": "read",
    }
    assert "reproducibility-check-reconciliation" not in ci_job["needs"]
    reconcile_step = next(
        step
        for step in reconciliation_job["steps"]
        if step.get("name") == "Reconcile exact successful check-run"
    )
    assert "REPRODUCIBILITY_HEAD_SHA" in reconcile_step["env"]
    assert "REPRODUCIBILITY_JOB_RESULT" in reconcile_step["env"]

    policy_text = ISSUE_1436_POLICY.read_text(encoding="utf-8")
    assert "cannot make that aggregate job fail" in policy_text
    assert "no GitHub branch-protection required-status-check configuration" in policy_text
    assert "reproducibility-check` is not presently merge-blocking" in policy_text
    assert "If branch protection\nis added or changed" in policy_text

    strategy_text = QA_TEST_STRATEGY.read_text(encoding="utf-8")
    assert "no\nGitHub branch-protection required-status-check configuration" in strategy_text
    assert "future branch-protection\nchange must explicitly decide" in strategy_text


def test_lightweight_workflows_skip_system_packages_and_full_sync() -> None:
    """Issue #7648: policy and metadata workflows must use lightweight setup-ci-python."""
    lightweight_workflows = [
        "pr-contract-check.yml",
        "scripts-catalog.yml",
        "evidence-registry-ratchet.yml",
    ]
    for filename in lightweight_workflows:
        wf_path = WORKFLOWS_DIR / filename
        assert wf_path.is_file(), f"Workflow {filename} missing"
        wf_data = yaml.safe_load(wf_path.read_text(encoding="utf-8"))
        for job_name, job_def in wf_data.get("jobs", {}).items():
            setup_steps = [
                step
                for step in job_def.get("steps", [])
                if step.get("uses") == "./.github/actions/setup-ci-python"
            ]
            for step in setup_steps:
                with_block = step.get("with", {})
                assert with_block.get("install-system-packages") == "false", (
                    f"{filename} job {job_name} must set install-system-packages: 'false'"
                )
                assert with_block.get("migrate-artifacts") == "false", (
                    f"{filename} job {job_name} must set migrate-artifacts: 'false'"
                )
                assert with_block.get("sync-args") == "--frozen", (
                    f"{filename} job {job_name} must set sync-args: '--frozen'"
                )


def test_ty_ratchet_uses_fast_feedback_dependency_profile() -> None:
    """The live type scan needs the same pinned full environment as its baseline."""
    workflow = yaml.safe_load(
        (WORKFLOWS_DIR / "ty-advisory-ratchet.yml").read_text(encoding="utf-8")
    )
    setup_steps = [
        step
        for step in workflow["jobs"]["ty-advisory-ratchet"]["steps"]
        if step.get("uses") == "./.github/actions/setup-ci-python"
    ]
    assert len(setup_steps) == 1
    with_block = setup_steps[0]["with"]
    assert with_block["install-system-packages"] == "false"
    assert with_block["migrate-artifacts"] == "false"
    assert with_block["sync-args"] == "--all-extras --frozen"
    setup_action = yaml.safe_load(CI_SETUP_ACTION.read_text(encoding="utf-8"))
    assert with_block.get(
        "python-version", setup_action["inputs"]["python-version"]["default"]
    ) == ("3.12")


def test_packaging_extras_metadata_and_readme_trigger_contract() -> None:
    """Issue #8040: packaging-extras workflow must trigger on README.md and strictly validate metadata."""
    wf_path = WORKFLOWS_DIR / "packaging-extras.yml"
    assert wf_path.is_file(), "packaging-extras.yml workflow missing"
    wf_data = yaml.safe_load(wf_path.read_text(encoding="utf-8"))

    # Assert README.md is in pull_request paths
    on_section = wf_data.get("on") or wf_data.get(True, {})
    pr_paths = on_section.get("pull_request", {}).get("paths", [])
    assert "README.md" in pr_paths, (
        "README.md must be included in packaging-extras pull_request paths"
    )

    job = wf_data.get("jobs", {}).get("clean-wheel-extra", {})
    steps = job.get("steps", [])

    build_idx = -1
    twine_idx = -1
    probe_idx = -1
    upload_idx = -1
    twine_step: dict[str, Any] = {}

    for i, step in enumerate(steps):
        name = step.get("name", "")
        run_cmd = step.get("run", "")
        uses = step.get("uses", "")
        if "Build Robot SF wheel" in name:
            build_idx = i
        if "Validate distribution metadata" in name or "twine check" in run_cmd:
            twine_idx = i
            twine_step = step
        if "Install and probe" in name or "wheel_install_smoke.sh" in run_cmd:
            probe_idx = i
        if "upload-artifact" in uses or "Upload" in name:
            if upload_idx == -1:
                upload_idx = i

    assert build_idx != -1, "Build step missing"
    assert twine_idx != -1, "Twine metadata validation step missing"
    assert probe_idx != -1, "Wheel install smoke probe step missing"
    assert upload_idx != -1, "Artifact upload step missing"

    # Sequence assertion: build < twine < probe < upload
    assert build_idx < twine_idx < probe_idx < upload_idx, (
        f"Step ordering must be build ({build_idx}) < twine ({twine_idx}) < probe ({probe_idx}) < upload ({upload_idx})"
    )

    # Check exact twine command properties
    run_cmd = twine_step.get("run", "")
    assert "twine==7.0.0" in run_cmd, "Twine version must be pinned to twine==7.0.0"
    assert "--strict" in run_cmd, "Twine check must use --strict"
    assert "dist/*.whl" in run_cmd, "Twine check must validate wheels (dist/*.whl)"
    assert "dist/*.tar.gz" in run_cmd, "Twine check must validate sdists (dist/*.tar.gz)"
    assert "--no-project" in run_cmd, "Twine invocation must be ephemeral (--no-project)"


def test_failed_matrix_publishes_nonempty_duration_bootstrap() -> None:
    """Cache preparation must execute after a failed matrix or preceding verdict step."""
    workflow = yaml.safe_load(_workflow_text())
    steps = {step["name"]: step for step in workflow["jobs"]["ci"]["steps"]}
    for name in (
        "Download test-duration shards",
        "Merge test durations",
        "Save merged test durations",
    ):
        condition = steps[name]["if"]
        assert "always()" in condition
        assert "needs.fast-feedback.result == 'success'" not in condition
        assert "steps.checkout_ci_source.outcome == 'success'" in condition
    merge = steps["Merge test durations"]
    assert "--allow-partial" in merge["run"]
    assert "--metadata-output .pytest_cache/test_durations_metadata.json" in merge["run"]
    assert merge["env"]["FAST_FEEDBACK_RESULT"] == "${{ needs.fast-feedback.result }}"
    save = steps["Save merged test durations"]
    assert "steps.merge-test-durations.outcome == 'success'" in save["if"]
    assert ".pytest_cache/test_durations_metadata.json" in save["with"]["path"]
    assert merge["env"]["DURATION_CACHE_KEY"] == save["with"]["key"]
    checkout = next(
        step for step in workflow["jobs"]["fast-feedback"]["steps"] if step["name"] == "Checkout"
    )
    assert merge["env"]["DURATION_SOURCE_SHA"] == checkout["with"]["ref"]


def test_duration_dependency_key_miss_has_platform_scoped_fallback() -> None:
    """A lock change reuses scheduling hints without crossing OS/architecture/schema."""
    workflow = yaml.safe_load(_workflow_text())
    steps = workflow["jobs"]["dispatch-ownership"]["steps"]
    restore = next(
        step
        for step in steps
        if step["name"] == "Restore test durations for pytest-split balancing"
    )
    prefixes = restore["with"]["restore-keys"].splitlines()
    assert prefixes[-1] == "test-durations-v2-${{ runner.os }}-${{ runner.arch }}-"
    assert "hashFiles('pyproject.toml', 'uv.lock')" in prefixes[0]
    save = next(
        step
        for step in workflow["jobs"]["ci"]["steps"]
        if step["name"] == "Save merged test durations"
    )
    assert restore["with"]["key"] == save["with"]["key"]
    assert restore["with"]["path"] == save["with"]["path"]


def test_fast_feedback_redistributes_heavy_tail_without_reducing_coverage() -> None:
    """CI must steal queued release checks from a busy worker while keeping all shards."""
    workflow = yaml.safe_load(_workflow_text())
    fast = workflow["jobs"]["fast-feedback"]
    assert fast["env"]["PYTEST_XDIST_DIST"] == "worksteal"
    assert fast["strategy"]["matrix"]["shard"] == [1, 2, 3, 4, 5, 6]
    assert fast["env"]["PYTEST_SHARD_COUNT"] == 6
    assert "PYTEST_NUM_WORKERS" not in fast["env"]
    merge = next(
        step for step in workflow["jobs"]["ci"]["steps"] if step["name"] == "Merge test durations"
    )
    assert f"--shard-count {fast['env']['PYTEST_SHARD_COUNT']}" in merge["run"]
    assert fast["timeout-minutes"] == 45
    assert fast["env"]["ROBOT_SF_PYTEST_COVERAGE"] == "1"
    assert (
        next(step for step in fast["steps"] if step["name"] == "Unit tests")["run"]
        == "scripts/dev/ci_driver.sh test"
    )


def test_ci_uv_cache_keeps_downloaded_wheels_and_keys_only_locked_environment() -> None:
    """An exact uv cache hit must carry dependencies rather than metadata alone."""
    action = yaml.safe_load(CI_SETUP_ACTION.read_text())
    install = next(step for step in action["runs"]["steps"] if step.get("id") == "setup-uv")
    assert install["with"]["enable-cache"] == "true"
    assert install["with"]["prune-cache"] == "false"
    assert install["with"]["cache-dependency-glob"].splitlines() == [
        "pyproject.toml",
        "uv.lock",
    ]
    sync = next(
        step for step in action["runs"]["steps"] if "Sync dependencies" in step.get("name", "")
    )
    assert "uv_sync_retry.sh" in sync["run"]
    assert "inputs.sync-args" in sync["run"]
    assert action["inputs"]["sync-args"]["default"] == "--all-extras --frozen"


def test_matrix_shares_one_duration_snapshot_including_failed_job_retries() -> None:
    """All-job reruns replace the snapshot; failed-job retries reuse it."""
    workflow = yaml.safe_load(_workflow_text())
    dispatch = workflow["jobs"]["dispatch-ownership"]
    freeze = next(s for s in dispatch["steps"] if s.get("id") == "freeze-durations")
    assert "--snapshot-input .test_durations --output .test_durations" in freeze["run"]
    assert freeze["if"] == "steps.decision.outputs.run_full_ci == 'true'"
    upload = next(s for s in dispatch["steps"] if s["name"] == "Upload frozen test durations")
    assert upload["uses"] == "actions/upload-artifact@cf430e030ddbb5b0abf93d22962f4752f3646cd9"
    assert upload["if"] == freeze["if"]
    assert upload["with"] == {
        "name": "test-duration-snapshot",
        "path": ".test_durations",
        "overwrite": True,
        "include-hidden-files": True,
        "if-no-files-found": "error",
    }
    fast = workflow["jobs"]["fast-feedback"]
    assert fast["needs"] == ["dispatch-ownership", "self-hosted-admission", "runner-availability"]
    assert fast["permissions"] == {"contents": "read", "actions": "read"}
    download = next(s for s in fast["steps"] if s["name"] == "Download frozen test durations")
    assert download["uses"] == "actions/download-artifact@9000827ccba6bdab643e8b6fd33ac0654aef8333"
    # An explicit token selects the run-scoped REST lookup, which sees the
    # successful owner's original artifact during a failed-jobs-only rerun.
    assert download["with"] == {
        "name": upload["with"]["name"],
        "path": ".",
        "run-id": "${{ github.run_id }}",
        "github-token": "${{ github.token }}",
    }
    assert "continue-on-error" not in upload
    assert "continue-on-error" not in download
    assert "if" not in download
    assert "duration_snapshot" not in dispatch["outputs"]
    for job in (dispatch, fast):
        snapshot_steps = [
            s for s in job["steps"] if "frozen test durations" in s.get("name", "").lower()
        ]
        assert len(snapshot_steps) == 1
        assert "cache@" not in snapshot_steps[0]["uses"]
        assert "cache/" not in snapshot_steps[0]["uses"]
        assert "run_attempt" not in str(snapshot_steps[0])
        assert "GITHUB_RUN_ATTEMPT" not in str(snapshot_steps[0])
