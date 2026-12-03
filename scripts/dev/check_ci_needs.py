#!/usr/bin/env python3
"""Evaluate the CI aggregate job's required-needs results.

The final ``ci`` job in ``.github/workflows/ci.yml`` aggregates every required
job's result. This helper replaces the former handwritten ``if``-per-dependency
block with a declarative manifest: it receives a JSON job-result map and the
GitHub event name, applies the event-specific coverage rules, and exits 1 when
any required job did not finish successfully.

Event-specific rules preserved from the workflow:

- ``coverage-gate`` is required only for non-pull_request events;
- ``changed-coverage-gate`` is required only for pull_request / merge_group;
- three expensive PR jobs may be skipped only with a complete-file-list path
  selection output explicitly marking each one irrelevant; every other job
  remains required.
"""

from __future__ import annotations

import argparse
import ast
import fnmatch
import functools
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

REQUIRED_JOBS = (
    "fast-feedback",
    "compat-matrix",
    "fast-pysf-compat",
    "wheel-smoke-install",
    "smoke-artifacts",
    "scenario-validation",
    "xdist-scratch-isolation",
    "examples-smoke",
    "notebooks-smoke",
    "determinism-gate",
    "exact-repeat-model-preflight",
)
CHANGED_COVERAGE_EVENTS = ("pull_request", "merge_group")
# GitHub reports each workflow job as a check identity named after the job key.  The aggregate
# ``ci`` job is the workflow's own enforcement point for ``REQUIRED_JOBS`` and the event-specific
# coverage gates, so a green aggregate check proves every required need passed.
AGGREGATE_JOB = "ci"
# The workflow always reports a check. This manifest selects documentation-only
# internal admission, where heavy jobs and changed coverage are unnecessary.
# The workflow, CI monitor and merge-queue gate share the same path contract.
# A matching path that a test reads (``docs_read_by_tests``) is a test input and
# still requires full CI; see ``docs_only_changed_files``.
CI_DOCS_ONLY_PATTERNS = ("**/*.md", "docs/**")
# Compatibility alias for existing imports and persisted audit source identities;
# these patterns no longer suppress workflow triggers.
CI_PATHS_IGNORE_PATTERNS = CI_DOCS_ONLY_PATTERNS


def is_ci_path_ignored(path: str) -> bool:
    """Return whether *path* qualifies for internal docs-only CI admission.

    The legacy function name is retained for CI monitor and merge-gate callers;
    no workflow trigger is ignored by this policy.

    GitHub's ``**/*.md`` filter includes root-level Markdown.  The small
    normalization layer below keeps that behavior explicit while rejecting
    malformed or path-traversal-like file names before matching.
    """
    normalized = path.strip()
    if (
        not normalized
        or normalized != path
        or normalized.startswith(("/", "./", "../"))
        or "\\" in normalized
        or any(part in {"", ".", ".."} for part in normalized.split("/"))
    ):
        return False
    for pattern in CI_DOCS_ONLY_PATTERNS:
        if pattern == "**/*.md":
            if normalized.endswith(".md"):
                return True
        elif pattern == "docs/**":
            if normalized == "docs" or normalized.startswith("docs/"):
                return True
        elif fnmatch.fnmatchcase(normalized, pattern):
            return True
    return False


REPO_ROOT = Path(__file__).resolve().parents[2]
# Tests whose input is a changed document must run even when no code changed.
TEST_SOURCE_ROOTS = ("tests", "fast-pysf/tests")
_GLOB_METHODS = frozenset({"glob", "rglob"})


def _constant_path(node: ast.AST, names: dict[str, str]) -> str | None:
    """Return the constant suffix of a ``Path`` join, e.g. ``ROOT / "a" / "b.md"``.

    A non-constant root (``REPO_ROOT``, ``tmp_path``) contributes nothing, so
    ``tmp_path / "AGENTS.md"`` also yields ``AGENTS.md``. That over-approximation
    only sends more changes through full CI, never fewer.
    """
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value.strip("/")
    if isinstance(node, ast.Name):
        return names.get(node.id)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
        left = _constant_path(node.left, names)
        right = _constant_path(node.right, names)
        if right is None:
            return None
        return f"{left}/{right}" if left else right
    if isinstance(node, ast.Call) and node.args:
        func = node.func
        if isinstance(func, ast.Name) and func.id in {"Path", "PurePath", "PurePosixPath"}:
            return _constant_path(node.args[0], names)
        if isinstance(func, ast.Attribute) and func.attr == "joinpath":
            parts = [_constant_path(func.value, names)] + [
                _constant_path(arg, names) for arg in node.args
            ]
            if parts[-1] is None:
                return None
            return "/".join(part for part in parts if part)
    return None


def scan_test_source(text: str) -> tuple[set[str], set[str]]:
    """Return (path literals, glob patterns) a test source can read.

    Literals are string constants and constant ``Path`` join suffixes. Globs are
    ``base.glob(pattern)`` / ``base.rglob(pattern)`` calls whose base is a join or
    a module-level name bound to one.
    """
    tree = ast.parse(text)
    names: dict[str, str] = {}
    for statement in tree.body:
        if (
            isinstance(statement, ast.Assign)
            and len(statement.targets) == 1
            and isinstance(statement.targets[0], ast.Name)
        ):
            value = _constant_path(statement.value, names)
            if value:
                names[statement.targets[0].id] = value
    literals: set[str] = set()
    globs: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Constant, ast.BinOp, ast.Call)):
            value = _constant_path(node, names)
            if value:
                literals.add(value)
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr in _GLOB_METHODS
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and isinstance(node.args[0].value, str)
        ):
            base = _constant_path(node.func.value, names)
            if base:
                prefix = f"{base}/" if node.func.attr == "glob" else f"{base}/**/"
                globs.add(prefix + node.args[0].value)
                if node.func.attr == "rglob":
                    globs.add(f"{base}/{node.args[0].value}")
    return literals, globs


@functools.lru_cache(maxsize=4)
def docs_read_by_tests(root: Path = REPO_ROOT) -> frozenset[str]:
    """Return tracked docs-only paths that a tracked test source reads.

    A change to any of these paths is a test input change: it must run the full
    test lanes instead of the documentation-only fast path.
    """
    tracked = subprocess.check_output(["git", "ls-files", "-z"], cwd=root, text=True).split("\0")
    docs = {path for path in tracked if path and is_ci_path_ignored(path)}
    sources = [
        path
        for path in tracked
        if path.endswith(".py") and path.startswith(tuple(f"{r}/" for r in TEST_SOURCE_ROOTS))
    ]
    literals: set[str] = set()
    globs: set[str] = set()
    for source in sources:
        target = root / source
        if not target.is_file():
            continue
        found_literals, found_globs = scan_test_source(target.read_text(encoding="utf-8"))
        literals |= found_literals
        globs |= found_globs
    inputs = docs & literals
    for pattern in globs:
        inputs.update(fnmatch.filter(docs - inputs, pattern))
    return frozenset(inputs)


def docs_only_changed_files(changed_files: Any, *, complete: bool) -> bool:
    """Prove that a complete, non-empty changed-file set needs only docs CI.

    A document that a test reads (see :func:`docs_read_by_tests`) is a test input,
    so changing it keeps full CI. Scanner failure keeps full CI (fail closed).
    """
    if not complete or not isinstance(changed_files, list) or not changed_files:
        return False
    if any(not isinstance(path, str) or not path.strip() for path in changed_files):
        return False
    if not all(is_ci_path_ignored(path) for path in changed_files):
        return False
    try:
        inputs = docs_read_by_tests()
    except (OSError, SyntaxError, UnicodeError, ValueError, subprocess.CalledProcessError):
        return False
    return not any(path in inputs for path in changed_files)


def required_check_identities() -> tuple[str, ...]:
    """Return the declared required CI job identities monitors must see green.

    The identities come from ``REQUIRED_JOBS``, the same manifest the aggregate
    ``ci`` job evaluates through :func:`evaluate_needs`.  An empty manifest means
    the repository declares no required CI contract, which monitors report as
    ``no_required_checks_configured`` rather than success.
    """
    return tuple(REQUIRED_JOBS)


def normalize_needs(raw_results: dict[str, Any]) -> dict[str, Any]:
    """Normalize GitHub's ``toJSON(needs)`` object to a job-result mapping.

    GitHub serializes each dependency as an object containing ``result`` and
    ``outputs``. Accept the already-flat mapping too so the helper remains easy
    to call and test outside Actions.
    """
    return {
        job: payload.get("result") if isinstance(payload, dict) else payload
        for job, payload in raw_results.items()
    }


def evaluate_needs(
    results: dict[str, Any],
    event_name: str,
    *,
    treat_cancelled_as_superseded: bool = False,
    lane_outputs: dict[str, str] | None = None,
) -> list[str]:
    """Return the failing job names for *results* under *event_name*.

    A job fails when it is required for this event and its result is not
    ``success``. Missing keys are reported as failures.

    ``treat_cancelled_as_superseded`` exempts ``cancelled`` results from the
    failure set. A dependency becomes ``cancelled`` only when the workflow run
    itself was cancelled (latest-main-wins supersession or manual cancel), never
    from an ordinary job failure, so the aggregate ``ci`` job must not turn a
    superseded run red.
    """
    failures: list[str] = []
    optional_pr_jobs = {
        "examples-smoke": "examples_smoke",
        "notebooks-smoke": "notebooks_smoke",
        "xdist-scratch-isolation": "xdist_scratch_isolation",
    }
    for job in REQUIRED_JOBS:
        result = results.get(job)
        if (
            event_name == "pull_request"
            and result == "skipped"
            and lane_outputs is not None
            and job in optional_pr_jobs
            and lane_outputs.get(optional_pr_jobs[job]) == "false"
        ):
            continue
        if result == "cancelled" and treat_cancelled_as_superseded:
            continue
        if result != "success":
            failures.append(job)
    # Preserve the former workflow's fail-closed expression exactly:
    # coverage-gate applies to every event except pull_request, including
    # merge_group and any future/unknown event name.
    coverage_gate = results.get("coverage-gate")
    if (
        event_name != "pull_request"
        and not (coverage_gate == "cancelled" and treat_cancelled_as_superseded)
        and coverage_gate != "success"
    ):
        failures.append("coverage-gate")
    changed_coverage = results.get("changed-coverage-gate")
    if event_name in CHANGED_COVERAGE_EVENTS and (
        not (changed_coverage == "cancelled" and treat_cancelled_as_superseded)
        and changed_coverage != "success"
    ):
        failures.append("changed-coverage-gate")
    return failures


def main(argv: list[str] | None = None) -> int:
    """Read the job-result map and exit 1 with the failing jobs on stderr."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results",
        required=True,
        help='JSON object mapping job names to results, e.g. {"fast-feedback": "success"}',
    )
    parser.add_argument("--event-name", required=True, help="GitHub event name (e.g. pull_request)")
    parser.add_argument(
        "--lane-outputs", default="{}", help="JSON outputs from heavy PR path selection"
    )
    parser.add_argument(
        "--treat-cancelled-as-superseded",
        action="store_true",
        help=(
            "Treat cancelled dependencies as a superseded run instead of a "
            "failure (latest-main-wins cancels in-progress runs)."
        ),
    )
    args = parser.parse_args(argv)

    try:
        results = json.loads(args.results)
        lane_outputs = json.loads(args.lane_outputs)
    except json.JSONDecodeError as exc:
        print(f"ERROR: --results is not valid JSON: {exc}", file=sys.stderr)
        return 2
    if not isinstance(results, dict):
        print("ERROR: --results must be a JSON object", file=sys.stderr)
        return 2
    if not isinstance(lane_outputs, dict):
        print("ERROR: --lane-outputs must be a JSON object", file=sys.stderr)
        return 2

    results = normalize_needs(results)
    failures = evaluate_needs(
        results,
        args.event_name,
        treat_cancelled_as_superseded=args.treat_cancelled_as_superseded,
        lane_outputs=lane_outputs,
    )
    for job in failures:
        print(f"{job} finished with {results.get(job, 'missing')}", file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
