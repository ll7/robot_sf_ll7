"""Tests for the PR CI status checker (deterministic, no live GitHub)."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from scripts.dev import check_ci_needs
from scripts.dev import check_pr_ci_status as ci_status
from scripts.dev.check_pr_ci_status import (
    _fetch_ci_status,
    _format_human,
    _queue_state,
    _rollup_conclusion,
    _rollup_name,
    _rollup_status,
    _summarize_check_runs,
    _validate_expected_head_sha,
    main,
)

# Built by concatenation: a literal path in a test makes that doc a test input
# (scripts/dev/check_ci_needs.py::is_test_input), which would void docs-only scope.
UNREAD_DOC = "docs/context/" + "unread_fixture_note.md"
UNREAD_DOC_2 = "docs/" + "unread_fixture_guide.md"

# Full 40-hex SHA used wherever --expected-head-sha must pass startup validation.
FULL_SHA = "a6640d7141e8f7c3b2a5d9049f1c6e3a8b7d5f2e"


def _check_pr_ci_status_script() -> Path:
    """Return the repository script path under test."""
    return (
        Path(__file__).resolve().parent.parent.parent / "scripts" / "dev" / "check_pr_ci_status.py"
    )


def test_format_human_success() -> None:
    """Human-readable output should include PR number, state, and check summaries."""
    data = {
        "status": "ok",
        "pr": 42,
        "title": "Fix the thing",
        "state": "OPEN",
        "mergeable": "MERGEABLE",
        "branch": "fix-thing",
        "head_sha": "abc123",
        "checks": {
            "total": 3,
            "overall": "failure",
            "by_conclusion": {"success": 2, "failure": 1},
            "by_status": {"completed": 3},
            "names": ["lint", "test", "build"],
        },
        "reviews": {"APPROVED": 2},
    }
    output = _format_human(data)
    assert "PR #42" in output
    assert "Fix the thing" in output
    assert "OPEN" in output
    assert "MERGEABLE" in output
    assert "abc123" in output
    assert "checks: failure" in output
    assert "success=2" in output
    assert "failure=1" in output
    assert "APPROVED=2" in output


def test_format_human_error() -> None:
    """Error status should produce an error message."""
    data = {"status": "error", "error": "HTTP 404: not found"}
    output = _format_human(data)
    assert "ERROR" in output
    assert "HTTP 404" in output


def test_format_human_no_reviews() -> None:
    """When no reviews are present, that section should be omitted."""
    data = {
        "status": "ok",
        "pr": 1,
        "title": "no reviews",
        "state": "OPEN",
        "mergeable": "UNKNOWN",
        "branch": "no-reviews",
        "checks": {
            "total": 1,
            "overall": "success",
            "by_conclusion": {"success": 1},
            "by_status": {"completed": 1},
            "names": ["ci"],
        },
        "reviews": {},
    }
    output = _format_human(data)
    assert "reviews:" not in output


def test_main_with_explicit_pr_and_failure_exit(
    capsys: pytest.CaptureFixture,
) -> None:
    """main() should exit non-zero when CI has failures."""
    mock_data = json.dumps(
        {
            "number": 42,
            "title": "broken PR",
            "state": "OPEN",
            "mergeable": "MERGEABLE",
            "headRefName": "broken",
            "headRefOid": "abc123",
            "statusCheckRollup": [
                {"conclusion": "success", "status": "completed", "name": "lint"},
                {"conclusion": "failure", "status": "completed", "name": "test"},
            ],
            "reviews": [],
        }
    )

    with patch("scripts.dev.check_pr_ci_status.subprocess.run") as mock_run:
        mock_run.return_value = MagicMock(
            returncode=0,
            stdout=mock_data,
            stderr="",
        )
        rc = main(["42"])

    assert rc == 1
    captured = capsys.readouterr()
    assert "PR #42" in captured.out
    assert "failure=1" in captured.out
    assert "checks: failure" in captured.out
    assert "abc123" in captured.out


def test_main_ignores_superseded_failed_check_run_after_successful_pr_body_edit(
    capsys: pytest.CaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A refreshed workflow job should replace its earlier failed run in the CI summary."""
    # Scope the required-check gate to the job under test; required-identity
    # enforcement itself is covered by the dedicated issue #9174 fixtures.
    monkeypatch.setattr(ci_status, "required_check_identities", lambda: ("pr-body-contracts",))
    monkeypatch.setattr(ci_status, "AGGREGATE_JOB", "pr-body-contracts")
    mock_data = json.dumps(
        {
            "number": 5136,
            "title": "corrected PR body",
            "state": "OPEN",
            "mergeable": "MERGEABLE",
            "headRefName": "corrected-pr-body",
            "statusCheckRollup": [
                {
                    "__typename": "CheckRun",
                    "name": "pr-body-contracts",
                    "workflowName": "PR body contracts",
                    "startedAt": "2026-07-10T16:58:58Z",
                    "status": "completed",
                    "conclusion": "failure",
                },
                {
                    "__typename": "CheckRun",
                    "name": "pr-body-contracts",
                    "workflowName": "PR body contracts",
                    "startedAt": "2026-07-10T17:29:04Z",
                    "status": "completed",
                    "conclusion": "success",
                },
            ],
            "reviews": [],
        }
    )

    with patch("scripts.dev.check_pr_ci_status.subprocess.run") as mock_run:
        mock_run.return_value = MagicMock(returncode=0, stdout=mock_data, stderr="")
        rc = main(["5136", "--json"])

    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["checks"]["overall"] == "success"
    assert payload["checks"]["total"] == 1
    assert payload["checks"]["superseded"] == 1


def test_main_keeps_same_named_runs_from_different_workflows(
    capsys: pytest.CaptureFixture,
) -> None:
    """Matching job names alone must not hide a failure from another workflow."""
    mock_data = json.dumps(
        {
            "number": 5137,
            "title": "same job name",
            "state": "OPEN",
            "mergeable": "MERGEABLE",
            "headRefName": "same-job-name",
            "statusCheckRollup": [
                {
                    "__typename": "CheckRun",
                    "name": "validate",
                    "workflowName": "PR body contracts",
                    "startedAt": "2026-07-10T17:00:00Z",
                    "status": "completed",
                    "conclusion": "success",
                },
                {
                    "__typename": "CheckRun",
                    "name": "validate",
                    "workflowName": "Security Baseline",
                    "startedAt": "2026-07-10T17:01:00Z",
                    "status": "completed",
                    "conclusion": "failure",
                },
            ],
            "reviews": [],
        }
    )

    with patch("scripts.dev.check_pr_ci_status.subprocess.run") as mock_run:
        mock_run.return_value = MagicMock(returncode=0, stdout=mock_data, stderr="")
        rc = main(["5137", "--json"])

    assert rc == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["checks"]["overall"] == "failure"
    assert payload["checks"]["superseded"] == 0


@pytest.mark.parametrize("source", ["graphql", "rest"])
@pytest.mark.parametrize(
    ("mutation", "expected", "superseded_count"),
    [
        ("green", "success", 2),
        ("failure", "failure", 1),
        ("no-expansion", "failure", 0),
        ("in-progress", "pending", 0),
        ("other-workflow", "failure", 0),
        ("other-head", "failure", 0),
        ("skipped-and-neutral", "success", 2),
    ],
)
def test_fetch_ci_status_supersedes_cancelled_matrix_placeholders(
    monkeypatch: pytest.MonkeyPatch,
    isolated_workflow_id_cache: None,
    source: str,
    mutation: str,
    expected: str,
    superseded_count: int,
) -> None:
    """Use the retained CI job names from two runs on the head of PR #10661."""
    head = "c32ac9bbf018d63b0c919a3a7eb8ad49e2f178c1"
    older, newer = 47942931839, 47942945360
    jobs = [
        (older, "fast-feedback", "cancelled"),
        (older, "compat-matrix", "cancelled"),
        (newer, "fast-feedback (1)", "success"),
        (newer, "fast-feedback (2)", "success"),
        (newer, "compat-matrix (ubuntu-latest, 3.11)", "success"),
        (newer, "ci", "success"),
    ]
    if mutation == "failure":
        jobs[3] = (newer, "fast-feedback (2)", "failure")
    elif mutation == "no-expansion":
        jobs = [job for job in jobs if " (" not in job[1]]
    elif mutation == "in-progress":
        jobs.pop()  # The aggregate job has not appeared in the rollup yet.
        monkeypatch.setattr(
            ci_status, "_fetch_pr_changed_files", lambda *args, **kwargs: ([UNREAD_DOC], None)
        )
    elif mutation == "skipped-and-neutral":
        jobs[3] = (newer, "fast-feedback (2)", "skipped")
        jobs[4] = (newer, "compat-matrix (ubuntu-latest, 3.11)", "neutral")
    rollup = [
        {
            "__typename": "CheckRun",
            "name": name,
            "workflowName": "CI",
            "status": "completed",
            "conclusion": conclusion,
            "startedAt": "2026-12-07T23:17:49Z" if run_id == older else "2026-12-08T00:23:22Z",
            "detailsUrl": f"/actions/runs/{run_id}/job/{job_id}",
        }
        for job_id, (run_id, name, conclusion) in enumerate(jobs, start=1)
    ]
    rest_payloads = {
        f"actions/runs/{older}": {
            "id": older,
            "head_sha": head,
            "status": "completed",
            "workflow_id": 85849363,
        },
        f"actions/runs/{newer}": {
            "id": newer,
            "head_sha": FULL_SHA if mutation == "other-head" else head,
            "status": "in_progress" if mutation == "in-progress" else "completed",
            "workflow_id": 123 if mutation == "other-workflow" else 85849363,
        },
        "pulls/10661": {"number": 10661, "head": {"sha": head}},
        f"commits/{head}/check-runs?per_page=100": {
            "total_count": len(rollup),
            "check_runs": [
                {**job, "id": check_id, "details_url": job["detailsUrl"]}
                for check_id, job in enumerate(rollup, start=1)
            ],
        },
    }
    monkeypatch.setattr(ci_status, "_rest_api_get", rest_payloads.get)
    payload = {"number": 10661, "headRefOid": head, "statusCheckRollup": rollup}
    monkeypatch.setattr(
        ci_status,
        "_gh",
        MagicMock(return_value=MagicMock(returncode=0, stdout=json.dumps(payload))),
    )

    fetch = _fetch_ci_status if source == "graphql" else ci_status._fetch_ci_status_rest
    result = fetch("10661")
    assert result["status"] == "ok", result
    checks = result["checks"]

    assert checks["overall"] == expected
    assert checks["superseded"] == superseded_count
    assert checks["by_conclusion"].get("cancelled", 0) == 2 - superseded_count
    assert "docs_only" not in checks
    for superseded in checks.get("superseded_runs", []):
        assert superseded["run_id"] == older
        assert superseded["replacement"]["run_id"] == newer
        assert superseded["reason"] == "newer_same_workflow_matrix_jobs"


def test_queue_starvation_is_explicit_but_remains_pending() -> None:
    """A long current queue is an external blocker, never a green or failed CI result."""
    now = datetime(2026, 8, 17, 10, 0, tzinfo=UTC)
    checks, superseded = _summarize_check_runs(
        [
            {
                "__typename": "CheckRun",
                "name": "ci",
                "workflowName": "CI",
                "status": "completed",
                "conclusion": "cancelled",
                "startedAt": "2026-08-17T09:00:00Z",
                "detailsUrl": "https://example.test/old",
            },
            {
                "__typename": "CheckRun",
                "name": "ci",
                "workflowName": "CI",
                "status": "queued",
                "conclusion": "",
                "startedAt": "2026-08-17T09:05:00Z",
                "detailsUrl": "https://example.test/current",
            },
        ],
        now=now,
        starvation_seconds=300,
    )

    assert checks["overall"] == "pending"
    assert checks["pending_reason"] == "runner_queue_starvation"
    assert checks["diagnostic"] == "runner_queue_starvation"
    assert checks["queue_state"] == {
        "state": "starved",
        "queued_count": 1,
        "queued_names": ["ci"],
        "queued_checks": [{"name": "ci", "details_url": "https://example.test/current"}],
        "timestamp_available": True,
        "starvation_threshold_seconds": 300,
        "oldest_queued_at": "2026-08-17T09:05:00Z",
        "oldest_queued_seconds": 3300,
    }
    assert superseded == 1


def test_queue_without_timestamp_does_not_claim_starvation() -> None:
    """Unknown queue age stays queued instead of inventing an external-blocker diagnosis."""
    state = _queue_state(
        [{"name": "ci", "status": "queued", "detailsUrl": "https://example.test/ci"}],
        now=datetime(2026, 8, 17, 10, 0, tzinfo=UTC),
        starvation_seconds=0,
    )

    assert state["state"] == "queued"
    assert state["timestamp_available"] is False
    assert "oldest_queued_seconds" not in state


def test_current_cancellation_remains_a_failure() -> None:
    """A cancellation without a newer same-workflow replacement remains a real failure."""
    checks, superseded = _summarize_check_runs(
        [
            {
                "__typename": "CheckRun",
                "name": "ci",
                "workflowName": "CI",
                "status": "completed",
                "conclusion": "cancelled",
                "startedAt": "2026-08-17T09:00:00Z",
            }
        ]
    )

    assert checks["overall"] == "failure"
    assert checks["superseded"] == 0
    assert checks["queue_state"]["state"] == "none"
    assert superseded == 0


def test_main_accepts_pr_flag_alias(
    capsys: pytest.CaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """--pr should work as a named alias for the positional PR number."""
    mock_data = json.dumps(
        {
            "number": 42,
            "title": "flag PR",
            "state": "OPEN",
            "mergeable": "MERGEABLE",
            "headRefName": "flag-pr",
            "headRefOid": "abc123",
            "statusCheckRollup": [
                {"conclusion": "success", "status": "completed", "name": "lint"},
            ],
            "reviews": [],
        }
    )

    monkeypatch.setattr(
        ci_status,
        "_fetch_pr_changed_files",
        lambda *args, **kwargs: (None, "changed-file proof not exercised"),
    )
    with patch("scripts.dev.check_pr_ci_status.subprocess.run") as mock_run:
        mock_run.return_value = MagicMock(returncode=0, stdout=mock_data, stderr="")
        rc = main(["--pr", "42"])

    assert rc == 0
    mock_run.assert_called_once()
    gh_args = mock_run.call_args.args[0]
    assert gh_args[:3] == ["gh", "pr", "view"]
    assert gh_args[3] == "42"
    assert "PR #42" in capsys.readouterr().out


def test_main_passes_explicit_repo_to_normal_monitor(
    capsys: pytest.CaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An explicit repository must route the normal PR read away from the local remote."""
    mock_data = json.dumps(
        {
            "number": 42,
            "title": "explicit repository",
            "state": "OPEN",
            "mergeable": "MERGEABLE",
            "headRefName": "explicit-repository",
            "headRefOid": "abc123",
            "statusCheckRollup": [],
            "reviews": [],
        }
    )

    monkeypatch.setattr(
        ci_status,
        "_fetch_pr_changed_files",
        lambda *args, **kwargs: (None, "changed-file proof not exercised"),
    )
    with patch("scripts.dev.check_pr_ci_status.subprocess.run") as mock_run:
        mock_run.return_value = MagicMock(returncode=0, stdout=mock_data, stderr="")
        rc = main(["42", "--repo", "ll7/robot_sf_ll7"])

    assert rc == 0
    gh_args = mock_run.call_args.args[0]
    assert gh_args[-2:] == ["--repo", "ll7/robot_sf_ll7"]
    assert "PR #42" in capsys.readouterr().out


def test_main_passes_explicit_repo_when_resolving_pr_from_branch(
    capsys: pytest.CaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Branch-based PR resolution and the subsequent CI read share the explicit repository."""
    pr_data = json.dumps(
        {
            "number": 42,
            "title": "resolved repository",
            "state": "OPEN",
            "mergeable": "MERGEABLE",
            "headRefName": "resolved-repository",
            "headRefOid": "abc123",
            "statusCheckRollup": [],
            "reviews": [],
        }
    )

    monkeypatch.setattr(
        ci_status,
        "_fetch_pr_changed_files",
        lambda *args, **kwargs: (None, "changed-file proof not exercised"),
    )
    with patch("scripts.dev.check_pr_ci_status.subprocess.run") as mock_run:
        mock_run.side_effect = [
            MagicMock(returncode=0, stdout="42\n", stderr=""),
            MagicMock(returncode=0, stdout=pr_data, stderr=""),
        ]
        rc = main(["--repo", "ll7/robot_sf_ll7"])

    assert rc == 0
    assert mock_run.call_count == 2
    for call in mock_run.call_args_list:
        assert call.args[0][-2:] == ["--repo", "ll7/robot_sf_ll7"]
    assert "PR #42" in capsys.readouterr().out


def test_main_rejects_conflicting_positional_and_pr_flag(
    capsys: pytest.CaptureFixture,
) -> None:
    """Conflicting PR inputs should fail before invoking gh."""
    with patch("scripts.dev.check_pr_ci_status.subprocess.run") as mock_run:
        with pytest.raises(SystemExit) as excinfo:
            main(["41", "--pr", "42"])

    assert excinfo.value.code == 2
    mock_run.assert_not_called()
    assert "conflicting PR numbers" in capsys.readouterr().err


def test_main_with_startup_failure_exit(capsys: pytest.CaptureFixture) -> None:
    """GitHub startup_failure conclusions should be treated as failed CI."""
    mock_data = json.dumps(
        {
            "number": 43,
            "title": "workflow issue",
            "state": "OPEN",
            "mergeable": "MERGEABLE",
            "headRefName": "workflow-issue",
            "statusCheckRollup": [
                {"conclusion": "startup_failure", "status": "completed", "name": "ci"},
            ],
            "reviews": [],
        }
    )

    with patch("scripts.dev.check_pr_ci_status.subprocess.run") as mock_run:
        mock_run.return_value = MagicMock(returncode=0, stdout=mock_data, stderr="")
        rc = main(["43"])

    assert rc == 1
    captured = capsys.readouterr()
    assert "startup_failure=1" in captured.out


def test_main_with_explicit_pr_and_success(
    capsys: pytest.CaptureFixture,
) -> None:
    """main() should exit zero when all CI checks pass."""
    mock_data = json.dumps(
        {
            "number": 1,
            "title": "working PR",
            "state": "OPEN",
            "mergeable": "MERGEABLE",
            "headRefName": "working",
            "statusCheckRollup": [
                {"conclusion": "success", "status": "completed", "name": "ci"},
            ],
            "reviews": [{"state": "APPROVED"}],
        }
    )

    with patch("scripts.dev.check_pr_ci_status.subprocess.run") as mock_run:
        mock_run.return_value = MagicMock(
            returncode=0,
            stdout=mock_data,
            stderr="",
        )
        rc = main(["1"])

    assert rc == 0
    captured = capsys.readouterr()
    assert "PR #1" in captured.out
    assert "checks: success" in captured.out


def test_main_treats_successful_legacy_status_as_success(
    capsys: pytest.CaptureFixture,
) -> None:
    """Legacy commit statuses expose state without conclusion/status fields."""
    mock_data = json.dumps(
        {
            "number": 2537,
            "title": "legacy status",
            "state": "OPEN",
            "mergeable": "MERGEABLE",
            "headRefName": "legacy-status",
            "statusCheckRollup": [
                {"conclusion": "success", "status": "completed", "name": "ci"},
                {"state": "success", "name": "CodeRabbit"},
            ],
            "reviews": [{"state": "COMMENTED"}],
        }
    )

    with patch("scripts.dev.check_pr_ci_status.subprocess.run") as mock_run:
        mock_run.return_value = MagicMock(returncode=0, stdout=mock_data, stderr="")
        rc = main(["2537", "--json"])

    assert rc == 0
    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert payload["checks"]["overall"] == "success"
    assert payload["checks"]["by_conclusion"] == {"success": 2}
    assert payload["checks"]["by_status"] == {"completed": 2}
    assert payload["checks"]["names"] == ["CodeRabbit", "ci"]


def test_main_preserves_pending_legacy_status(
    capsys: pytest.CaptureFixture,
) -> None:
    """Pending legacy commit statuses should still block success."""
    mock_data = json.dumps(
        {
            "number": 2,
            "title": "pending legacy",
            "state": "OPEN",
            "mergeable": "MERGEABLE",
            "headRefName": "pending-legacy",
            "statusCheckRollup": [
                {"conclusion": "success", "status": "completed", "name": "ci"},
                {"state": "pending", "name": "external-status"},
            ],
            "reviews": [],
        }
    )

    with patch("scripts.dev.check_pr_ci_status.subprocess.run") as mock_run:
        mock_run.return_value = MagicMock(returncode=0, stdout=mock_data, stderr="")
        rc = main(["2", "--json"])

    assert rc == 0
    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert payload["checks"]["overall"] == "pending"
    assert payload["checks"]["by_conclusion"] == {"success": 1, "pending": 1}
    assert payload["checks"]["by_status"] == {"completed": 1, "pending": 1}
    assert payload["checks"]["details"][1]["name"] == "external-status"
    assert payload["checks"]["details"][1]["status"] == "pending"


def test_main_treats_error_legacy_status_as_failure(
    capsys: pytest.CaptureFixture,
) -> None:
    """Legacy error states should fail CI preflight."""
    mock_data = json.dumps(
        {
            "number": 3,
            "title": "error legacy",
            "state": "OPEN",
            "mergeable": "MERGEABLE",
            "headRefName": "error-legacy",
            "statusCheckRollup": [
                {"state": "error", "name": "external-status"},
            ],
            "reviews": [],
        }
    )

    with patch("scripts.dev.check_pr_ci_status.subprocess.run") as mock_run:
        mock_run.return_value = MagicMock(returncode=0, stdout=mock_data, stderr="")
        rc = main(["3"])

    assert rc == 1
    captured = capsys.readouterr()
    assert "checks: failure" in captured.out
    assert "error=1" in captured.out


# --- Required-check identity gate (issue #9174) --------------------------------------------

BOT_ONLY_ROLLUP: list[dict[str, object]] = [
    {"name": "CodeRabbit", "status": "completed", "conclusion": "success"},
    {"name": "route-coderabbit", "status": "completed", "conclusion": "success"},
]


def _required_job_checks() -> list[dict[str, object]]:
    """Return one green check per required identity, using real matrix display names."""
    matrix_names = {
        "fast-feedback": "fast-feedback (1)",
        "compat-matrix": "compat-matrix (ubuntu-latest, 3.11)",
    }
    return [
        {
            "name": matrix_names.get(job, job),
            "status": "completed",
            "conclusion": "success",
        }
        for job in check_ci_needs.REQUIRED_JOBS
    ]


def _fetch_with_rollup(
    monkeypatch: pytest.MonkeyPatch, rollup: list[dict[str, object]]
) -> dict[str, Any]:
    """Run the GraphQL fetch path over one fixture rollup."""
    payload = {
        "number": 9174,
        "title": "required identity gate",
        "state": "OPEN",
        "mergeable": "MERGEABLE",
        "headRefName": "required-identity",
        "headRefOid": FULL_SHA,
        "statusCheckRollup": rollup,
        "reviews": [],
    }
    monkeypatch.setattr(
        "scripts.dev.check_pr_ci_status._gh",
        MagicMock(return_value=MagicMock(returncode=0, stdout=json.dumps(payload), stderr="")),
    )
    return _fetch_ci_status("9174")


def test_partial_bot_only_rollup_is_pending_and_names_missing_required_checks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Issue #9174: non-CI bot checks must never read as a green required rollup."""
    data = _fetch_with_rollup(monkeypatch, list(BOT_ONLY_ROLLUP))

    checks = data["checks"]
    assert checks["overall"] == "pending"
    required = checks["required_checks"]
    assert required["reason"] == "required_checks_absent"
    assert required["present"] == []
    assert required["missing"] == ["ci", *check_ci_needs.REQUIRED_JOBS]
    assert checks["pending_reason"] == "required_checks_absent"


def test_queued_dispatched_run_with_no_attached_check_runs_is_pending(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Issue #9174: a queued run with no attached check runs is absent, not green."""
    data = _fetch_with_rollup(monkeypatch, [])

    checks = data["checks"]
    assert "ci" not in checks["names"]
    assert checks["overall"] == "pending"
    assert checks["required_checks"]["reason"] == "required_checks_absent"
    assert checks["required_checks"]["missing"]


def test_complete_green_jobs_without_full_aggregate_remain_pending(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Individual jobs do not replace the exact-head full-run aggregate."""
    data = _fetch_with_rollup(monkeypatch, _required_job_checks())

    checks = data["checks"]
    assert checks["overall"] == "pending"
    assert checks["required_checks"]["missing"] == ["ci"]
    assert checks["required_checks"]["not_green"] == []
    assert checks["required_checks"]["reason"] == "required_checks_absent"


def test_green_draft_aggregate_does_not_prove_full_ci(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A draft-only success on this head cannot satisfy ready-PR CI."""
    rollup = [{"name": "ci-draft", "status": "completed", "conclusion": "success"}]
    data = _fetch_with_rollup(monkeypatch, rollup)

    assert data["checks"]["overall"] == "pending"
    assert data["checks"]["required_checks"]["missing"][0] == "ci"


def test_green_aggregate_ci_check_proves_required_identities(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A green aggregate ``ci`` check is the workflow's proof that required needs passed."""
    rollup = [{"name": "ci", "status": "completed", "conclusion": "success"}, *BOT_ONLY_ROLLUP]
    data = _fetch_with_rollup(monkeypatch, rollup)

    checks = data["checks"]
    assert checks["overall"] == "success"
    assert checks["required_checks"]["missing"] == []
    assert checks["required_checks"]["reason"] is None


def test_complete_docs_only_scope_converts_absent_required_checks_to_success(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A fully ignored changed-file set is the only absent-check success exception."""
    monkeypatch.setattr(
        ci_status,
        "_fetch_pr_changed_files",
        lambda *args, **kwargs: ([UNREAD_DOC, UNREAD_DOC_2], None),
    )
    data = _fetch_with_rollup(monkeypatch, list(BOT_ONLY_ROLLUP))

    checks = data["checks"]
    assert checks["overall"] == "success"
    assert checks["success_reason"] == "ci_not_required_docs_only"
    assert "pending_reason" not in checks
    assert checks["docs_only"] == {
        "source": "check_ci_needs.CI_PATHS_IGNORE_PATTERNS",
        "patterns": ["**/*.md", "docs/**"],
        "changed_file_count": 2,
        "status": "proven",
        "reason": "ci_not_required_docs_only",
    }
    assert checks["required_checks"]["reason"] == "required_checks_absent"
    assert "disposition: ci_not_required_docs_only" in _format_human(data)


@pytest.mark.parametrize("conclusion", ["skipped", "cancelled", "failure"])
def test_non_green_required_identity_blocks_docs_only_exception(
    monkeypatch: pytest.MonkeyPatch,
    conclusion: str,
) -> None:
    """A non-green required identity cannot be hidden by docs-only scope."""
    rollup = [
        *BOT_ONLY_ROLLUP,
        {"name": "fast-feedback (1)", "status": "completed", "conclusion": conclusion},
    ]
    data = _fetch_with_rollup(monkeypatch, rollup)

    checks = data["checks"]
    assert checks["required_checks"]["not_green"] == ["fast-feedback"]
    assert checks["overall"] in {"pending", "failure"}
    assert checks.get("success_reason") != "ci_not_required_docs_only"


def test_docs_only_exception_requires_expected_head_sha(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A missing PR head cannot authorize a changed-file scope exception."""
    monkeypatch.setattr(
        ci_status,
        "_fetch_pr_changed_files",
        lambda *args, **kwargs: (["README.md"], None),
    )
    checks: dict[str, Any] = {
        "overall": "pending",
        "required_checks": {"missing": ["fast-feedback"], "not_green": []},
    }

    result = ci_status._apply_docs_only_exception(
        checks,
        list(BOT_ONLY_ROLLUP),
        "9198",
        repo="ll7/robot_sf_ll7",
        head_sha="",
    )

    assert result is checks
    assert checks["overall"] == "pending"
    assert "docs_only" not in checks
    assert "success_reason" not in checks


def test_docs_only_success_is_exposed_in_monitor_metadata(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture,
) -> None:
    """The one-shot monitor carries the docs-only reason in its JSON output."""
    # Exercise the file scan even if a previous test warmed its cache.
    check_ci_needs._test_reads.cache_clear()
    payload = {
        "number": 9174,
        "title": "docs-only monitor",
        "state": "OPEN",
        "mergeable": "UNKNOWN",
        "headRefName": "docs-only",
        "headRefOid": FULL_SHA,
        "statusCheckRollup": list(BOT_ONLY_ROLLUP),
        "reviews": [],
    }
    monkeypatch.setattr(
        ci_status,
        "_fetch_pr_changed_files",
        lambda *args, **kwargs: ([UNREAD_DOC], None),
    )
    with patch.object(ci_status, "_gh") as mock_gh:
        mock_gh.return_value = MagicMock(returncode=0, stdout=json.dumps(payload), stderr="")
        rc = main(["9174", "--json"])

    assert rc == 0
    result = json.loads(capsys.readouterr().out)
    assert result["checks"]["success_reason"] == "ci_not_required_docs_only"
    assert result["monitor"]["success_reason"] == "ci_not_required_docs_only"
    assert result["monitor"]["docs_only"]["status"] == "proven"


def test_mixed_scope_keeps_absent_required_checks_pending(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One code-bearing file prevents the docs-only exception."""
    monkeypatch.setattr(
        ci_status,
        "_fetch_pr_changed_files",
        lambda *args, **kwargs: (["docs/monitoring.md", "scripts/dev/check.py"], None),
    )
    data = _fetch_with_rollup(monkeypatch, list(BOT_ONLY_ROLLUP))

    checks = data["checks"]
    assert checks["overall"] == "pending"
    assert checks["required_checks"]["reason"] == "required_checks_absent"
    assert checks["pending_reason"] == "required_checks_absent"
    assert checks["docs_only"]["status"] == "not_applicable"
    assert "success_reason" not in checks


@pytest.mark.parametrize(
    "inventory",
    [
        (None, "changed-file response is unavailable"),
        ([{"filename": "README.md"}], "changed-file response is malformed"),
    ],
)
def test_incomplete_docs_only_inventory_remains_fail_closed(
    monkeypatch: pytest.MonkeyPatch,
    inventory: tuple[object, str],
) -> None:
    """Unavailable or malformed scope evidence cannot authorize docs-only success."""
    changed_files, error = inventory
    monkeypatch.setattr(
        ci_status,
        "_fetch_pr_changed_files",
        lambda *args, **kwargs: (changed_files, error),
    )
    data = _fetch_with_rollup(monkeypatch, list(BOT_ONLY_ROLLUP))

    checks = data["checks"]
    assert checks["overall"] == "pending"
    assert checks["required_checks"]["reason"] == "required_checks_absent"
    assert checks["docs_only"]["status"] == "unavailable"
    assert "success_reason" not in checks


def test_changed_file_inventory_is_cached_for_one_monitor_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Repeated polls reuse one immutable changed-file read and its result."""
    payload = {
        "number": 9174,
        "title": "cached docs-only monitor",
        "state": "OPEN",
        "mergeable": "UNKNOWN",
        "headRefName": "cached-docs-only",
        "headRefOid": FULL_SHA,
        "statusCheckRollup": list(BOT_ONLY_ROLLUP),
        "reviews": [],
    }
    monkeypatch.setattr(
        ci_status,
        "_gh",
        MagicMock(return_value=MagicMock(returncode=0, stdout=json.dumps(payload), stderr="")),
    )
    calls: list[str] = []

    def fetch_changed_file_page(*args: object, **kwargs: object) -> tuple[list[str], None]:
        calls.append("read")
        return ["README.md"], None

    monkeypatch.setattr(ci_status, "_fetch_pr_changed_file_page", fetch_changed_file_page)
    cache: dict[tuple[str, str], tuple[list[str] | None, str | None]] = {}
    ci_status._fetch_ci_status("9174", changed_files_cache=cache)
    ci_status._fetch_ci_status("9174", changed_files_cache=cache)

    assert calls == ["read"]


def test_changed_file_inventory_requires_a_short_terminal_page(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A full page at the pagination boundary cannot be treated as complete proof."""
    monkeypatch.setattr(ci_status, "_MAX_CHANGED_FILES_PAGES", 1)
    monkeypatch.setattr(
        ci_status,
        "_fetch_pr_changed_file_page",
        lambda *args, **kwargs: (["README.md"] * ci_status._CHANGED_FILES_PAGE_SIZE, None),
    )

    changed_files, error = ci_status._fetch_pr_changed_files(
        "9198",
        repo="ll7/robot_sf_ll7",
    )

    assert changed_files is None
    assert error == "changed-file response exceeded the bounded pagination limit"


def test_changed_file_inventory_fails_closed_when_pr_head_moves_during_fetch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A changed PR head invalidates the inventory used for docs-only evidence."""
    monkeypatch.setattr(
        ci_status,
        "_fetch_pr_changed_file_page",
        lambda *args, **kwargs: (["README.md"], None),
    )
    observed_paths: list[str] = []

    def read_pr(path: str, repo: str) -> dict[str, object]:
        observed_paths.append(path)
        return {"head": {"sha": "b" * 40}}

    monkeypatch.setattr(ci_status, "_rest_api_get_for_repo", read_pr)

    changed_files, error = ci_status._fetch_pr_changed_files(
        "9198",
        repo="ll7/robot_sf_ll7",
        head_sha=FULL_SHA,
    )

    assert changed_files is None
    assert error == "PR head changed during changed-file inventory"
    assert observed_paths == ["pulls/9198"]


def test_changed_file_inventory_requires_expected_head_sha(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A complete inventory without a requested head is unavailable evidence."""
    monkeypatch.setattr(
        ci_status,
        "_fetch_pr_changed_file_page",
        lambda *args, **kwargs: (["README.md"], None),
    )

    changed_files, error = ci_status._fetch_pr_changed_files(
        "9198",
        repo="ll7/robot_sf_ll7",
    )

    assert changed_files is None
    assert error == "changed-file inventory head verification is unavailable"


def test_changed_file_inventory_rejects_malformed_entries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A malformed changed-file record is not valid docs-only evidence."""
    monkeypatch.setattr(
        ci_status,
        "_rest_api_get",
        lambda *args, **kwargs: [{"filename": "README.md"}, {"filename": ""}],
    )

    changed_files, error = ci_status._fetch_pr_changed_files(
        "9198",
        repo="ll7/robot_sf_ll7",
    )

    assert changed_files is None
    assert error == "changed-file response contains an invalid filename"


def test_partial_rollup_monitor_metadata_names_missing_required_checks(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture,
) -> None:
    """Issue #9174: the JSON monitor metadata carries the reason and missing identities."""
    mock_data = json.dumps(
        {
            "number": 9174,
            "title": "partial monitor",
            "state": "OPEN",
            "mergeable": "UNKNOWN",
            "headRefName": "partial-monitor",
            "headRefOid": FULL_SHA,
            "statusCheckRollup": list(BOT_ONLY_ROLLUP),
            "reviews": [],
        }
    )

    with patch("scripts.dev.check_pr_ci_status.subprocess.run") as mock_run:
        mock_run.return_value = MagicMock(returncode=0, stdout=mock_data, stderr="")
        rc = main(["9174", "--json", "--poll-attempts", "2", "--poll-interval", "0"])

    assert rc == 2
    payloads = [json.loads(line) for line in capsys.readouterr().out.strip().splitlines()]
    first = payloads[0]
    assert first["checks"]["overall"] == "pending"
    assert first["monitor"]["pending_reason"] == "required_checks_absent"
    assert first["monitor"]["required_checks"]["reason"] == "required_checks_absent"
    assert "fast-feedback" in first["monitor"]["required_checks"]["missing"]


def test_no_required_checks_configured_is_unknown_with_stable_reason(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture,
) -> None:
    """Issue #9174: an empty identity set is named and can never report success."""
    monkeypatch.setattr(ci_status, "required_check_identities", lambda: ())
    mock_data = json.dumps(
        {
            "number": 9174,
            "title": "no required contract",
            "state": "OPEN",
            "mergeable": "MERGEABLE",
            "headRefName": "no-required-contract",
            "headRefOid": FULL_SHA,
            "statusCheckRollup": [
                {"name": "ci", "status": "completed", "conclusion": "success"},
            ],
            "reviews": [],
        }
    )

    with patch("scripts.dev.check_pr_ci_status.subprocess.run") as mock_run:
        mock_run.return_value = MagicMock(returncode=0, stdout=mock_data, stderr="")
        main(["9174", "--json"])

    payload = json.loads(capsys.readouterr().out)
    assert payload["checks"]["overall"] == "unknown"
    assert payload["checks"]["required_checks"]["reason"] == "no_required_checks_configured"
    assert payload["monitor"]["required_checks"]["reason"] == "no_required_checks_configured"


@pytest.mark.parametrize(
    ("check", "expected"),
    [
        ({"conclusion": "SUCCESS", "state": "failure"}, "success"),
        ({"conclusion": None, "state": "SUCCESS"}, "success"),
        ({"state": ""}, "pending"),
        ({}, "pending"),
    ],
)
def test_rollup_conclusion_prefers_conclusion_then_state(
    check: dict[str, object],
    expected: str,
) -> None:
    """Conclusion normalization should handle check-run and legacy-status entries."""
    assert _rollup_conclusion(check) == expected


@pytest.mark.parametrize(
    ("check", "expected"),
    [
        ({"status": "IN_PROGRESS", "state": "success"}, "in_progress"),
        ({"status": "", "state": "SUCCESS"}, "completed"),
        ({"state": "FAILURE"}, "completed"),
        ({"state": "ERROR"}, "completed"),
        ({"state": "PENDING"}, "pending"),
        ({}, "completed"),
    ],
)
def test_rollup_status_prefers_status_then_legacy_state(
    check: dict[str, object],
    expected: str,
) -> None:
    """Lifecycle status normalization should avoid double-counting legacy pending checks."""
    assert _rollup_status(check) == expected


def test_rollup_name_prefers_check_name_then_legacy_context() -> None:
    """Legacy status contexts should not render as unknown checks."""
    assert _rollup_name({"name": "ci", "context": "legacy"}) == "ci"
    assert _rollup_name({"context": "CodeRabbit"}) == "CodeRabbit"
    assert _rollup_name({}) == "unknown"


def test_main_json_output(capsys: pytest.CaptureFixture) -> None:
    """main() with --json should emit a JSON blob."""
    mock_data = json.dumps(
        {
            "number": 7,
            "title": "json test",
            "state": "OPEN",
            "mergeable": "UNKNOWN",
            "headRefName": "json-test",
            "statusCheckRollup": [],
            "reviews": [],
        }
    )

    with patch("scripts.dev.check_pr_ci_status.subprocess.run") as mock_run:
        mock_run.return_value = MagicMock(
            returncode=0,
            stdout=mock_data,
            stderr="",
        )
        rc = main(["7", "--json"])

    assert rc == 0
    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert payload["status"] == "ok"
    assert payload["pr"] == 7
    assert payload["head_sha"] == ""
    assert payload["checks"]["overall"] == "pending"


def test_main_gh_error(capsys: pytest.CaptureFixture) -> None:
    """main() should report gh errors and exit non-zero."""
    with patch("scripts.dev.check_pr_ci_status.subprocess.run") as mock_run:
        mock_run.return_value = MagicMock(
            returncode=1,
            stdout="",
            stderr="HTTP 404: Not Found (PR not found)",
        )
        rc = main(["999999"])

    assert rc == 1
    captured = capsys.readouterr()
    assert "ERROR" in captured.out


def test_fetch_ci_status_malformed_json() -> None:
    """Malformed successful gh output should return an error payload."""
    with patch("scripts.dev.check_pr_ci_status.subprocess.run") as mock_run:
        mock_run.return_value = MagicMock(returncode=0, stdout="{oops", stderr="")
        data = _fetch_ci_status("42")

    assert data["status"] == "error"
    assert "Failed to parse gh output as JSON" in data["error"]


def test_fetch_ci_status_non_object_json() -> None:
    """Non-object successful gh output should return an error payload."""
    with patch("scripts.dev.check_pr_ci_status.subprocess.run") as mock_run:
        mock_run.return_value = MagicMock(returncode=0, stdout="[]", stderr="")
        data = _fetch_ci_status("42")

    assert data["status"] == "error"
    assert data["error"] == "gh output is not a JSON object"


def test_main_with_backoff(capsys: pytest.CaptureFixture) -> None:
    """main() should pass --backoff to _fetch_ci_status."""
    mock_data = json.dumps(
        {
            "number": 3,
            "title": "backoff test",
            "state": "OPEN",
            "mergeable": "MERGEABLE",
            "headRefName": "backoff",
            "statusCheckRollup": [],
            "reviews": [],
        }
    )

    with patch("scripts.dev.check_pr_ci_status.subprocess.run") as mock_run:
        mock_run.return_value = MagicMock(
            returncode=0,
            stdout=mock_data,
            stderr="",
        )
        rc = main(["3", "--backoff", "0.0"])

    assert rc == 0


def test_format_human_lists_non_success_details() -> None:
    """Human output should distinguish queued/in-progress/failing checks."""
    data = {
        "status": "ok",
        "pr": 5,
        "title": "details",
        "state": "OPEN",
        "mergeable": "UNKNOWN",
        "branch": "details",
        "head_sha": "abc123",
        "checks": {
            "total": 3,
            "overall": "pending",
            "by_conclusion": {"success": 1, "pending": 2},
            "by_status": {"completed": 1, "queued": 1, "in_progress": 1},
            "names": ["done", "queued", "running"],
            "details": [
                {
                    "name": "done",
                    "status": "completed",
                    "conclusion": "success",
                    "details_url": "https://example.test/done",
                },
                {
                    "name": "queued",
                    "status": "queued",
                    "conclusion": "pending",
                    "details_url": "https://example.test/queued",
                },
                {
                    "name": "running",
                    "status": "in_progress",
                    "conclusion": "pending",
                    "details_url": "https://example.test/running",
                },
            ],
        },
        "reviews": {},
    }

    output = _format_human(data)

    assert "done:" not in output
    assert "queued: queued/pending" in output
    assert "running: in_progress/pending" in output
    assert "https://example.test/running" in output


def test_main_bounded_polling_times_out_pending(
    capsys: pytest.CaptureFixture,
) -> None:
    """Bounded polling should return a distinct code when checks never settle."""
    mock_data = json.dumps(
        {
            "number": 7,
            "title": "pending poll",
            "state": "OPEN",
            "mergeable": "UNKNOWN",
            "headRefName": "pending-poll",
            "statusCheckRollup": [
                {
                    "name": "ci",
                    "status": "queued",
                    "conclusion": "",
                    "detailsUrl": "https://example.test/ci",
                }
            ],
            "reviews": [],
        }
    )

    with (
        patch("scripts.dev.check_pr_ci_status.subprocess.run") as mock_run,
        patch("scripts.dev.check_pr_ci_status.time.sleep") as mock_sleep,
    ):
        mock_run.return_value = MagicMock(returncode=0, stdout=mock_data, stderr="")
        rc = main(["7", "--poll-attempts", "2", "--poll-interval", "0.1"])

    assert rc == 2
    assert mock_run.call_count == 2
    mock_sleep.assert_called_once_with(0.1)
    captured = capsys.readouterr()
    assert "poll attempt 1/2" in captured.out
    assert "poll attempt 2/2" in captured.out
    assert "ci: queued/pending" in captured.out


def test_main_bounded_polling_stops_on_success(
    capsys: pytest.CaptureFixture,
) -> None:
    """Bounded polling should stop once pending checks pass."""
    pending_data = json.dumps(
        {
            "number": 8,
            "title": "eventual pass",
            "state": "OPEN",
            "mergeable": "UNKNOWN",
            "headRefName": "eventual-pass",
            "statusCheckRollup": [{"name": "ci", "status": "queued", "conclusion": ""}],
            "reviews": [],
        }
    )
    success_data = json.dumps(
        {
            "number": 8,
            "title": "eventual pass",
            "state": "OPEN",
            "mergeable": "MERGEABLE",
            "headRefName": "eventual-pass",
            "statusCheckRollup": [{"name": "ci", "status": "completed", "conclusion": "success"}],
            "reviews": [],
        }
    )

    with (
        patch("scripts.dev.check_pr_ci_status.subprocess.run") as mock_run,
        patch("scripts.dev.check_pr_ci_status.time.sleep") as mock_sleep,
    ):
        mock_run.side_effect = [
            MagicMock(returncode=0, stdout=pending_data, stderr=""),
            MagicMock(returncode=0, stdout=success_data, stderr=""),
        ]
        rc = main(["8", "--poll-attempts", "5", "--poll-interval", "0.1"])

    assert rc == 0
    assert mock_run.call_count == 2
    mock_sleep.assert_called_once_with(0.1)
    captured = capsys.readouterr()
    assert "poll attempt 2/5" in captured.out
    assert "checks: success" in captured.out


def test_main_bounded_polling_json_includes_monitor_metadata(
    capsys: pytest.CaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """JSON polling should emit compact monitor metadata suitable for a delegation ledger."""
    # The fixture drives one aggregate ``ci`` check; required-identity enforcement
    # itself is covered by the dedicated issue #9174 fixtures.
    monkeypatch.setattr(ci_status, "required_check_identities", lambda: ("ci",))
    pending_data = json.dumps(
        {
            "number": 9,
            "title": "metadata poll",
            "state": "OPEN",
            "mergeable": "UNKNOWN",
            "headRefName": "metadata-poll",
            "headRefOid": FULL_SHA,
            "statusCheckRollup": [{"name": "ci", "status": "queued", "conclusion": ""}],
            "reviews": [],
        }
    )
    success_data = json.dumps(
        {
            "number": 9,
            "title": "metadata poll",
            "state": "OPEN",
            "mergeable": "MERGEABLE",
            "headRefName": "metadata-poll",
            "headRefOid": FULL_SHA,
            "statusCheckRollup": [{"name": "ci", "status": "completed", "conclusion": "success"}],
            "reviews": [],
        }
    )

    with (
        patch("scripts.dev.check_pr_ci_status.subprocess.run") as mock_run,
        patch("scripts.dev.check_pr_ci_status.time.sleep") as mock_sleep,
        patch("scripts.dev.check_pr_ci_status.time.time", return_value=1000.0),
    ):
        mock_run.side_effect = [
            MagicMock(returncode=0, stdout=pending_data, stderr=""),
            MagicMock(returncode=0, stdout=success_data, stderr=""),
        ]
        rc = main(
            [
                "9",
                "--json",
                "--expected-head-sha",
                FULL_SHA,
                "--poll-attempts",
                "5",
                "--poll-interval",
                "2.0",
            ]
        )

    assert rc == 0
    assert mock_run.call_count == 2
    mock_sleep.assert_called_once_with(2.0)
    payloads = [json.loads(line) for line in capsys.readouterr().out.strip().splitlines()]
    assert len(payloads) == 2
    assert payloads[0]["monitor"] == {
        "route": "ci_wait_monitor",
        "expected_head_sha": FULL_SHA,
        "head_sha_matches_expected": True,
        "poll_attempt": 1,
        "poll_attempts": 5,
        "poll_interval_seconds": 2.0,
        "wait_budget_seconds": 8.0,
        "max_wall_seconds": None,
        "deadline_epoch_seconds": 1008,
        "route_evidence_only": True,
    }
    assert payloads[1]["monitor"]["poll_attempt"] == 2
    assert payloads[1]["checks"]["overall"] == "success"


def test_main_expected_head_sha_mismatch_returns_json_error(
    capsys: pytest.CaptureFixture,
) -> None:
    """A stale PR head should fail closed before monitor output is trusted."""
    mock_data = json.dumps(
        {
            "number": 10,
            "title": "stale monitor",
            "state": "OPEN",
            "mergeable": "MERGEABLE",
            "headRefName": "stale-monitor",
            "headRefOid": "actual",
            "statusCheckRollup": [{"name": "ci", "status": "completed", "conclusion": "success"}],
            "reviews": [],
        }
    )

    with patch("scripts.dev.check_pr_ci_status.subprocess.run") as mock_run:
        mock_run.return_value = MagicMock(returncode=0, stdout=mock_data, stderr="")
        rc = main(["10", "--json", "--expected-head-sha", FULL_SHA])

    assert rc == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "error"
    assert payload["error"] == "PR head SHA changed while monitoring CI"
    assert payload["head_sha"] == "actual"
    assert payload["monitor"]["expected_head_sha"] == FULL_SHA
    assert payload["monitor"]["head_sha_matches_expected"] is False
    assert payload["monitor"]["route_evidence_only"] is True


def test_validate_expected_head_sha_rejects_short_and_non_hex() -> None:
    """A full 40-hex SHA passes; short prefixes and malformed values fail with a clear reason."""
    assert _validate_expected_head_sha("") is None
    assert _validate_expected_head_sha(FULL_SHA) is None
    assert _validate_expected_head_sha(FULL_SHA.upper()) is None

    short = _validate_expected_head_sha("a6640d714")
    assert short is not None
    assert "40-hex" in short
    assert "short prefixes" in short

    assert _validate_expected_head_sha("not-a-sha") is not None
    assert _validate_expected_head_sha("z" * 40) is not None


def test_main_rejects_short_expected_head_sha_before_polling(
    capsys: pytest.CaptureFixture,
) -> None:
    """A short --expected-head-sha should fail fast with a clear error, without invoking gh."""
    with patch("scripts.dev.check_pr_ci_status.subprocess.run") as mock_run:
        rc = main(["10", "--json", "--expected-head-sha", "a6640d714"])

    assert rc == 1
    mock_run.assert_not_called()
    captured = capsys.readouterr()
    assert "40-hex" in captured.err
    assert "short prefixes" in captured.err
    assert captured.out == ""


def test_main_bounded_polling_json_respects_max_wall_seconds(
    capsys: pytest.CaptureFixture,
) -> None:
    """A local wall cap should stop pending monitors without cancelling remote checks."""
    pending_data = json.dumps(
        {
            "number": 11,
            "title": "wall cap",
            "state": "OPEN",
            "mergeable": "UNKNOWN",
            "headRefName": "wall-cap",
            "headRefOid": FULL_SHA,
            "statusCheckRollup": [{"name": "ci", "status": "queued", "conclusion": ""}],
            "reviews": [],
        }
    )

    with (
        patch("scripts.dev.check_pr_ci_status._gh") as mock_gh,
        patch("scripts.dev.check_pr_ci_status.time.sleep") as mock_sleep,
        patch("scripts.dev.check_pr_ci_status.time.time", return_value=1000.0),
        patch("scripts.dev.check_pr_ci_status.time.monotonic", side_effect=[0.0, 0.0, 0.0, 1.0]),
    ):
        mock_gh.side_effect = [
            MagicMock(returncode=0, stdout=pending_data, stderr=""),
            MagicMock(returncode=0, stdout=pending_data, stderr=""),
        ]
        rc = main(
            [
                "11",
                "--json",
                "--expected-head-sha",
                FULL_SHA,
                "--poll-attempts",
                "40",
                "--poll-interval",
                "30",
                "--max-wall-seconds",
                "1",
            ]
        )

    assert rc == 2
    assert mock_gh.call_count == 2
    mock_sleep.assert_called_once_with(1.0)
    payloads = [json.loads(line) for line in capsys.readouterr().out.strip().splitlines()]
    assert len(payloads) == 2
    assert payloads[-1]["checks"]["overall"] == "pending"
    assert payloads[-1]["monitor"]["max_wall_seconds"] == 1.0
    assert payloads[-1]["monitor"]["deadline_epoch_seconds"] == 1001
    assert payloads[-1]["monitor"]["local_stop_reason"] == "max_wall_seconds"


def test_main_bounded_polling_emits_json_when_nested_read_expires(
    capsys: pytest.CaptureFixture,
) -> None:
    """A nested local timeout should become one machine-readable fail-closed result."""
    with patch(
        "scripts.dev.check_pr_ci_status._gh",
        side_effect=subprocess.TimeoutExpired(["gh"], timeout=0.1),
    ):
        rc = main(
            [
                "12",
                "--json",
                "--expected-head-sha",
                FULL_SHA,
                "--poll-attempts",
                "40",
                "--poll-interval",
                "30",
                "--max-wall-seconds",
                "1",
            ]
        )

    assert rc == 1
    payload = json.loads(capsys.readouterr().out.strip())
    assert payload["status"] == "error"
    assert payload["error_kind"] == "max_wall_seconds"
    assert payload["checks"]["overall"] == "pending"
    assert payload["monitor"]["local_stop_reason"] == "max_wall_seconds"
    assert payload["monitor"]["terminal_reason"] == "max_wall_seconds"
    assert payload["monitor"]["route_evidence_only"] is True


@pytest.mark.skipif(os.name != "posix", reason="POSIX process groups provide descendant cleanup")
def test_bounded_gh_terminates_local_process_group_on_timeout() -> None:
    """A timed-out bounded gh read must terminate the local process group."""
    process = MagicMock()
    process.pid = 4321
    process.communicate.side_effect = [
        subprocess.TimeoutExpired(["gh", "api"], timeout=0.1),
        subprocess.TimeoutExpired(["gh", "api"], timeout=0.25),
        ("", ""),
    ]

    with (
        patch(
            "scripts.dev.check_pr_ci_status.subprocess.Popen", return_value=process
        ) as mock_popen,
        patch("scripts.dev.check_pr_ci_status.os.killpg") as mock_killpg,
    ):
        with pytest.raises(subprocess.TimeoutExpired):
            ci_status._gh_with_process_group(["api"], 0.1)

    mock_popen.assert_called_once_with(
        ["gh", "api"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    assert mock_killpg.call_args_list == [
        ((4321, ci_status.signal.SIGTERM),),
        ((4321, ci_status.signal.SIGKILL),),
    ]


def test_main_gh_not_installed() -> None:
    """main() should exit non-zero when gh is not on PATH."""
    with patch(
        "scripts.dev.check_pr_ci_status.subprocess.run",
        side_effect=FileNotFoundError("gh not found"),
    ):
        rc = main(["42"])
    assert rc == 1


def test_main_gh_timeout() -> None:
    """main() should exit non-zero when gh times out."""
    with patch(
        "scripts.dev.check_pr_ci_status.subprocess.run",
        side_effect=subprocess.TimeoutExpired(["gh"], timeout=30),
    ):
        rc = main(["42"])
    assert rc == 1


def test_help_includes_worktree_safe_invocation(
    capsys: pytest.CaptureFixture,
) -> None:
    """--help should document the wrapper invocation used by agent workflows."""
    with pytest.raises(SystemExit):
        main(["--help"])

    captured = capsys.readouterr()
    assert "run_worktree_shared_venv.sh" in captured.out
    assert "python scripts/dev/check_pr_ci_status.py" in captured.out
    assert "--expected-head-sha" in captured.out
    assert "--max-wall-seconds" in captured.out
    assert "--queue-starvation-seconds" in captured.out
    assert "no local .venv" in captured.out
    assert "UV_NO_SYNC" in captured.out


def test_negative_max_wall_seconds_is_rejected(
    capsys: pytest.CaptureFixture,
) -> None:
    """--max-wall-seconds should reject negative local duration caps."""
    with pytest.raises(SystemExit) as excinfo:
        main(["42", "--max-wall-seconds", "-1"])

    assert excinfo.value.code == 2
    assert "value must be non-negative" in capsys.readouterr().err


def _fake_gh_bin(tmp_path: Path) -> Path:
    """Write an executable fake ``gh`` binary that serves scripted PR view responses."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    fake_gh = bin_dir / "gh"
    fake_gh.write_text(
        "#!/usr/bin/env python3\n"
        "import json, os, sys\n"
        "state_path = os.environ['FAKE_GH_STATE']\n"
        "with open(state_path, encoding='utf-8') as f:\n"
        "    state = json.load(f)\n"
        "idx = state['calls']\n"
        "if idx >= len(state['responses']):\n"
        "    print(f'No response for call {idx}', file=sys.stderr)\n"
        "    sys.exit(1)\n"
        "resp = state['responses'][idx]\n"
        "state['calls'] = idx + 1\n"
        "with open(state_path, 'w', encoding='utf-8') as f:\n"
        "    json.dump(state, f)\n"
        "print(json.dumps(resp))\n"
        "sys.exit(0)\n",
        encoding="utf-8",
    )
    fake_gh.chmod(0o755)
    fake_gh_bat = bin_dir / "gh.bat"
    fake_gh_bat.write_text(
        '@echo off\r\npython "%~dp0gh" %*\r\n',
        encoding="utf-8",
    )
    return bin_dir


def _run_script(
    tmp_path: Path,
    args: list[str],
    responses: list[dict[str, object]],
) -> subprocess.CompletedProcess[str]:
    """Invoke the CI watcher via subprocess with a fake ``gh`` on PATH."""
    script = str(_check_pr_ci_status_script())
    state_path = tmp_path / "fake_gh_state.json"
    state_path.write_text(
        json.dumps({"calls": 0, "responses": responses}),
        encoding="utf-8",
    )
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env["FAKE_GH_STATE"] = str(state_path)
    env["PATH"] = str(_fake_gh_bin(tmp_path)) + os.pathsep + env.get("PATH", "")
    return subprocess.run(
        [sys.executable, script, *args],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
        env=env,
    )


@pytest.mark.parametrize(
    ("invocation", "expected_help_text"),
    [
        ("python", "python scripts/dev/check_pr_ci_status.py"),
        ("direct", "scripts/dev/check_pr_ci_status.py"),
    ],
)
def test_help_subprocess_invocation_succeeds_without_pythonpath(
    invocation: str,
    expected_help_text: str,
) -> None:
    """Both documented help entrypoints should work without PYTHONPATH."""
    script = _check_pr_ci_status_script()
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    command = (
        [sys.executable, str(script), "--help"]
        if invocation == "python"
        else [str(script), "--help"]
    )

    result = subprocess.run(
        command,
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
        env=env,
    )
    assert result.returncode == 0, f"stdout: {result.stdout}\nstderr: {result.stderr}"
    assert expected_help_text in result.stdout
    assert "run_worktree_shared_venv.sh" in result.stdout
    assert "--pr" in result.stdout
    assert "--expected-head-sha" in result.stdout
    assert "--max-wall-seconds" in result.stdout
    assert "--queue-starvation-seconds" in result.stdout


def test_smoke_completed_ci_exits_cleanly_with_monitor_metadata(
    tmp_path: Path,
) -> None:
    """A completed CI status should exit 0 and include explicit monitor metadata."""
    response: dict[str, object] = {
        "number": 21,
        "title": "smoke success",
        "state": "OPEN",
        "mergeable": "MERGEABLE",
        "headRefName": "smoke-success",
        "headRefOid": FULL_SHA,
        "statusCheckRollup": [{"name": "ci", "status": "completed", "conclusion": "success"}],
        "reviews": [],
    }

    result = _run_script(
        tmp_path,
        [
            "21",
            "--json",
            "--expected-head-sha",
            FULL_SHA,
            "--poll-attempts",
            "3",
            "--poll-interval",
            "0.0",
        ],
        [response],
    )

    assert result.returncode == 0, f"stdout: {result.stdout}\nstderr: {result.stderr}"
    payload = json.loads(result.stdout.strip().splitlines()[-1])
    assert payload["status"] == "ok"
    assert payload["checks"]["overall"] == "success"
    assert payload["monitor"]["expected_head_sha"] == FULL_SHA
    assert payload["monitor"]["head_sha_matches_expected"] is True
    assert payload["monitor"]["route_evidence_only"] is True
    assert payload["monitor"]["terminal_reason"] == "success"


def test_smoke_attempt_exhaustion_reports_bounded_pending_reason(
    tmp_path: Path,
) -> None:
    """Exhausting bounded poll attempts while pending should report a terminal reason."""
    response: dict[str, object] = {
        "number": 22,
        "title": "smoke pending",
        "state": "OPEN",
        "mergeable": "UNKNOWN",
        "headRefName": "smoke-pending",
        "headRefOid": FULL_SHA,
        "statusCheckRollup": [{"name": "ci", "status": "queued", "conclusion": ""}],
        "reviews": [],
    }

    result = _run_script(
        tmp_path,
        [
            "22",
            "--json",
            "--expected-head-sha",
            FULL_SHA,
            "--poll-attempts",
            "3",
            "--poll-interval",
            "0.0",
        ],
        [response, response, response],
    )

    assert result.returncode == 2, f"stdout: {result.stdout}\nstderr: {result.stderr}"
    lines = result.stdout.strip().splitlines()
    assert len(lines) == 3
    final = json.loads(lines[-1])
    assert final["status"] == "ok"
    assert final["checks"]["overall"] == "pending"
    assert final["monitor"]["expected_head_sha"] == FULL_SHA
    assert final["monitor"]["head_sha_matches_expected"] is True
    assert final["monitor"]["route_evidence_only"] is True
    assert final["monitor"]["terminal_reason"] == "attempt_exhausted"
    assert final["monitor"]["poll_attempt"] == 3
    assert final["monitor"]["poll_attempts"] == 3


# Issue #6564: GraphQL quota exhaustion REST fallback tests.
from scripts.dev.check_pr_ci_status import (  # noqa: E402
    _git_remote_owner_name,
    _is_graphql_quota_error,
)

QUOTA_STDERR = "GraphQL: API rate limit already exceeded."


@pytest.fixture
def isolated_workflow_id_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    """Isolate process-level workflow identity state so fixtures can safely reuse run IDs."""
    monkeypatch.setattr(ci_status, "_WORKFLOW_ID_BY_RUN_ID", {})


def _rest_check_run(
    *, run_id: int, job_id: int, status: str, conclusion: str | None, started_at: str
) -> dict[str, object]:
    """Build one production-shaped REST check run for workflow-identity regressions."""
    return {
        "name": "pr-body-contracts",
        "status": status,
        "conclusion": conclusion,
        "started_at": started_at,
        "details_url": f"https://github.com/ll7/robot_sf_ll7/actions/runs/{run_id}/job/{job_id}",
    }


def _enrich_rest_runs(
    monkeypatch: pytest.MonkeyPatch,
    runs: list[dict[str, object]],
    workflow_ids: dict[int, int],
) -> list[dict[str, Any]]:
    """Enrich fixture runs through the same authoritative Actions-run path as production."""

    def _fake_rest(path: str) -> dict[str, object] | None:
        match = re.fullmatch(r"actions/runs/([0-9]+)", path)
        if match is None:
            return None
        run_id = int(match.group(1))
        workflow_id = workflow_ids.get(run_id)
        return {"id": run_id, "workflow_id": workflow_id} if workflow_id is not None else None

    monkeypatch.setattr("scripts.dev.check_pr_ci_status._rest_api_get", _fake_rest)
    return ci_status._enrich_rest_check_runs(runs)


@pytest.mark.parametrize(
    (
        "replacement",
        "workflow_ids",
        "expected_overall",
        "expected_total",
        "expected_superseded",
    ),
    [
        pytest.param(
            ("in_progress", None),
            {101: 300804702, 102: 300804702},
            "pending",
            1,
            1,
            id="newer-pending-same-workflow",
        ),
        pytest.param(
            ("completed", "success"),
            {101: 300804702, 102: 300804702},
            "success",
            1,
            1,
            id="newer-success-same-workflow",
        ),
        pytest.param(
            ("completed", "success"),
            {101: 300804702, 102: 308507840},
            "failure",
            2,
            0,
            id="same-job-name-distinct-workflows",
        ),
        pytest.param(
            None,
            {101: 300804702},
            "failure",
            1,
            0,
            id="current-cancellation",
        ),
        pytest.param(
            ("completed", "success"),
            {},
            "failure",
            2,
            0,
            id="workflow-enrichment-unavailable",
        ),
    ],
)
def test_rest_workflow_identity_preserves_supersession_and_fail_closed_cases(
    monkeypatch: pytest.MonkeyPatch,
    isolated_workflow_id_cache: None,
    replacement: tuple[str, str | None] | None,
    workflow_ids: dict[int, int],
    expected_overall: str,
    expected_total: int,
    expected_superseded: int,
) -> None:
    """REST workflow IDs must suppress only proven reruns and preserve every failure boundary."""
    # Scope required-identity enforcement to the job under test (issue #9174 has
    # dedicated fixtures for the required-check gate itself).
    monkeypatch.setattr(ci_status, "required_check_identities", lambda: ("pr-body-contracts",))
    monkeypatch.setattr(ci_status, "AGGREGATE_JOB", "pr-body-contracts")
    runs = [
        _rest_check_run(
            run_id=101,
            job_id=1001,
            status="completed",
            conclusion="cancelled",
            started_at="2026-08-13T06:23:14Z",
        )
    ]
    if replacement is not None:
        status, conclusion = replacement
        runs.append(
            _rest_check_run(
                run_id=102,
                job_id=1002,
                status=status,
                conclusion=conclusion,
                started_at="2026-08-13T06:54:24Z",
            )
        )

    enriched = _enrich_rest_runs(monkeypatch, runs, workflow_ids)
    monkeypatch.setattr(ci_status, "_status_propagation_lag_evidence", lambda _url: None)
    checks, superseded = _summarize_check_runs(enriched)

    assert checks["overall"] == expected_overall
    assert checks["total"] == expected_total
    assert checks["superseded"] == expected_superseded
    assert superseded == expected_superseded


def test_rest_workflow_identity_cache_reuses_success_and_retries_failures(
    monkeypatch: pytest.MonkeyPatch,
    isolated_workflow_id_cache: None,
) -> None:
    """Successful IDs persist across polls while a transient lookup failure is retried."""
    calls: list[str] = []
    transient_attempts = 0

    def _fake_rest(path: str) -> dict[str, int] | None:
        nonlocal transient_attempts
        calls.append(path)
        if path == "actions/runs/201":
            return {"workflow_id": 9001}
        if path == "actions/runs/202":
            transient_attempts += 1
            return {"workflow_id": 9002} if transient_attempts > 1 else None
        return None

    monkeypatch.setattr(ci_status, "_rest_api_get", _fake_rest)
    runs = [
        _rest_check_run(
            run_id=201,
            job_id=2001,
            status="completed",
            conclusion="success",
            started_at="2026-08-13T06:23:14Z",
        ),
        _rest_check_run(
            run_id=202,
            job_id=2002,
            status="in_progress",
            conclusion=None,
            started_at="2026-08-13T06:54:24Z",
        ),
    ]

    first = ci_status._enrich_rest_check_runs(runs)
    second = ci_status._enrich_rest_check_runs(runs)

    assert first[0]["workflow_id"] == "9001"
    assert "workflow_id" not in first[1]
    assert second[0]["workflow_id"] == "9001"
    assert second[1]["workflow_id"] == "9002"
    assert calls == ["actions/runs/201", "actions/runs/202", "actions/runs/202"]


def test_bounded_polling_continues_until_replacement_success(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture,
) -> None:
    """Pending representative REST input keeps polling until replacement CI succeeds."""
    pending = {
        "status": "ok",
        "pr": 6995,
        "title": "metadata refresh",
        "state": "open",
        "mergeable": "CLEAN",
        "branch": "evidence",
        "head_sha": FULL_SHA,
        "checks": {"overall": "pending", "superseded": 1},
        "reviews": {},
        "data_source": "rest_fallback_graphql_quota",
    }
    success = {
        **pending,
        "checks": {"overall": "success", "superseded": 1},
    }
    fetch = MagicMock(side_effect=[pending, success])
    monkeypatch.setattr(ci_status, "_fetch_ci_status", fetch)

    rc = main(
        [
            "6995",
            "--json",
            "--expected-head-sha",
            FULL_SHA,
            "--poll-attempts",
            "2",
            "--poll-interval",
            "0",
        ]
    )

    assert rc == 0
    assert fetch.call_count == 2
    payloads = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [payload["checks"]["overall"] for payload in payloads] == ["pending", "success"]


def test_is_graphql_quota_error_detection() -> None:
    assert _is_graphql_quota_error(QUOTA_STDERR)
    assert _is_graphql_quota_error("API rate limit exceeded for GraphQL")
    assert not _is_graphql_quota_error("merge conflict")


def test_git_remote_owner_name_parses_ssh_and_https(monkeypatch: pytest.MonkeyPatch) -> None:
    def _fake(url: str):
        return MagicMock(returncode=0, stdout=url, stderr="")

    monkeypatch.setattr(
        "scripts.dev.check_pr_ci_status.subprocess.run",
        lambda *a, **k: _fake("git@github.com:ll7/robot_sf_ll7.git"),
    )
    assert _git_remote_owner_name() == ("ll7", "robot_sf_ll7")

    monkeypatch.setattr(
        "scripts.dev.check_pr_ci_status.subprocess.run",
        lambda *a, **k: _fake("https://github.com/ll7/robot_sf_ll7.git"),
    )
    assert _git_remote_owner_name() == ("ll7", "robot_sf_ll7")

    monkeypatch.setattr(
        "scripts.dev.check_pr_ci_status.subprocess.run",
        lambda *a, **k: MagicMock(returncode=1, stdout="", stderr="no remote"),
    )
    assert _git_remote_owner_name() == ("", "")


def test_rest_api_get_prefers_explicit_repository(monkeypatch: pytest.MonkeyPatch) -> None:
    """REST fallback reads must not derive a different repository from the local remote."""
    gh = MagicMock(return_value=MagicMock(returncode=0, stdout="{}", stderr=""))
    monkeypatch.setattr(ci_status, "_gh", gh)
    monkeypatch.setattr(ci_status, "_git_remote_owner_name", lambda: ("local", "remote"))

    assert ci_status._rest_api_get("pulls/42", repo="target/repository") == {}

    gh.assert_called_once_with(["api", "repos/target/repository/pulls/42"], timeout=45)


@pytest.mark.parametrize("second_page_count", [30, 29])
def test_fetch_ci_status_rest_fallback_requires_all_pages_from_explicit_repository(
    monkeypatch: pytest.MonkeyPatch,
    isolated_workflow_id_cache: None,
    second_page_count: int,
) -> None:
    """The REST fallback summarizes only a complete inventory from the selected repository."""
    pull = {
        "number": 42,
        "title": "explicit fallback repository",
        "state": "OPEN",
        "head": {"ref": "fix", "sha": "abc"},
        "mergeable_state": "clean",
    }
    passing_runs = [
        {"id": index, "name": f"check-{index}", "status": "completed", "conclusion": "success"}
        for index in range(129)
    ]
    last_run = {
        "id": 129,
        "name": "ci",
        "status": "in_progress",
        "conclusion": None,
        "details_url": "https://github.com/target/repository/actions/runs/123/job/456",
    }
    rest_calls: list[tuple[str, str | None]] = []

    def _fake_rest(path: str, *, repo: str = "") -> object:
        rest_calls.append((path, repo or None))
        if path == "pulls/42":
            return pull
        if path in {"commits/abc/check-runs", "commits/abc/check-runs?per_page=100"}:
            return {"total_count": 130, "check_runs": passing_runs[:100]}
        if path == "commits/abc/check-runs?per_page=100&page=2":
            return {
                "total_count": 130,
                "check_runs": [last_run, *passing_runs[100:]][:second_page_count],
            }
        if path == "actions/runs/123":
            return {
                "id": 123,
                "workflow_id": 987654,
                "status": "completed",
                "conclusion": "success",
            }
        if path == "actions/jobs/456":
            return {"status": "in_progress", "conclusion": None}
        if path == "pulls/42/reviews":
            return []
        return None

    monkeypatch.setattr(
        ci_status,
        "_gh",
        MagicMock(return_value=MagicMock(returncode=1, stderr=QUOTA_STDERR, stdout="")),
    )
    monkeypatch.setattr(ci_status, "_rest_api_get", _fake_rest)

    data = ci_status._fetch_ci_status("42", repo="target/repository")

    if second_page_count == 30:
        assert data["status"] == "ok"
        assert data["data_source"] == "rest_fallback_graphql_quota"
        assert data["checks"]["total"] == 130
        assert data["checks"]["overall"] == "pending"
    else:
        assert data["status"] == "error"
        assert "exact-head check-run response is incomplete" in data["error"]
    assert all(repo == "target/repository" for _, repo in rest_calls)


@pytest.mark.parametrize("returncode", [0, 1])
def test_fetch_ci_status_falls_back_to_rest_on_graphql_quota(
    monkeypatch: pytest.MonkeyPatch,
    returncode: int,
    isolated_workflow_id_cache: None,
) -> None:
    """A GraphQL quota failure switches the watcher to REST and marks the source."""
    pull = {
        "number": 42,
        "title": "demo",
        "state": "OPEN",
        "head": {"ref": "fix", "sha": "abc"},
        "mergeable_state": "clean",
    }
    check_runs = {
        "total_count": 1,
        "check_runs": [
            {
                "id": 1,
                "name": "ci",
                "status": "in_progress",
                "conclusion": None,
                "details_url": "https://github.com/example/repo/actions/runs/123/job/456",
            },
        ],
    }
    reviews = [{"state": "APPROVED"}]
    monkeypatch.setattr(
        "scripts.dev.check_pr_ci_status._gh",
        MagicMock(
            return_value=MagicMock(
                returncode=returncode,
                stderr=QUOTA_STDERR if returncode else "",
                stdout=QUOTA_STDERR if not returncode else "",
            )
        ),
    )
    monkeypatch.setattr(
        "scripts.dev.check_pr_ci_status._rest_api_get",
        MagicMock(
            side_effect=[
                pull,
                check_runs,
                {"id": 123, "workflow_id": 987654},
                {"status": "completed", "conclusion": "success"},
                {
                    "status": "in_progress",
                    "conclusion": None,
                    "steps": [
                        {"name": "Unit tests", "status": "completed", "conclusion": "success"},
                        {"name": "Complete job", "status": "completed", "conclusion": "success"},
                    ],
                },
                reviews,
            ]
        ),
    )
    data = _fetch_ci_status("42")
    assert data["status"] == "ok"
    assert data["data_source"] == "rest_fallback_graphql_quota"
    assert data["head_sha"] == "abc"
    assert data["checks"]["overall"] == "pending"
    assert data["checks"]["pending_reason"] == "status_propagation_lag"
    assert data["checks"]["diagnostic"] == "check_run_stale_job_success"
    assert data["checks"]["status_propagation_lag"][0]["run_id"] == 123
    assert data["reviews"] == {"APPROVED": 1}
    assert data["route_evidence_only"] is True


def test_fetch_ci_status_retries_transient_graphql_then_uses_rest(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exhausted 503 retries preserve REST provenance without hiding the route boundary."""
    pull = {
        "number": 42,
        "title": "transient demo",
        "state": "OPEN",
        "head": {"ref": "fix", "sha": "abc"},
        "mergeable_state": "clean",
    }
    monkeypatch.setattr(
        "scripts.dev.check_pr_ci_status._gh",
        MagicMock(
            side_effect=[MagicMock(returncode=1, stderr="HTTP 503 Service Unavailable", stdout="")]
            * 3
            + [
                MagicMock(returncode=0, stdout=json.dumps(pull), stderr=""),
                MagicMock(
                    returncode=0,
                    stdout=json.dumps(
                        {
                            "total_count": 1,
                            "check_runs": [
                                {
                                    "id": 1,
                                    "name": "ci",
                                    "status": "completed",
                                    "conclusion": "success",
                                }
                            ],
                        }
                    ),
                    stderr="",
                ),
                MagicMock(returncode=0, stdout="[]", stderr=""),
            ]
        ),
    )
    monkeypatch.setattr("scripts.dev.github_graphql_retry.time.sleep", lambda _seconds: None)

    data = _fetch_ci_status("42")

    assert data["status"] == "ok"
    assert data["data_source"] == "rest_fallback_graphql_transient"
    assert data["graphql_fallback_diagnostic"]
    assert data["checks"]["overall"] == "success"
    assert data["route_evidence_only"] is True


def test_fetch_ci_status_non_quota_error_is_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    """Non-quota gh failures are unchanged (no REST attempt)."""
    monkeypatch.setattr(
        "scripts.dev.check_pr_ci_status._gh",
        MagicMock(return_value=MagicMock(returncode=1, stderr="not found", stdout="")),
    )
    data = _fetch_ci_status("9")
    assert data["status"] == "error"
    assert "not found" in data["error"]
    assert "data_source" not in data


def test_fetch_ci_status_rest_failure_is_labeled(monkeypatch: pytest.MonkeyPatch) -> None:
    """If REST also fails under quota, the watcher reports a labeled error."""
    monkeypatch.setattr(
        "scripts.dev.check_pr_ci_status._gh",
        MagicMock(return_value=MagicMock(returncode=1, stderr=QUOTA_STDERR, stdout="")),
    )
    monkeypatch.setattr(
        "scripts.dev.check_pr_ci_status._rest_api_get",
        MagicMock(return_value=None),
    )
    data = _fetch_ci_status("5")
    assert data["status"] == "error"
    assert data["error_kind"] == "graphql_quota_exhausted"


def test_summarize_check_runs_excludes_genuine_in_progress_job_from_lag(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A workflow and job that are still running remain ordinary pending work."""
    # Scope required-identity enforcement to the observed aggregate check; the
    # required-check gate has dedicated issue #9174 fixtures.
    monkeypatch.setattr(ci_status, "required_check_identities", lambda: ("ci",))
    monkeypatch.setattr(
        "scripts.dev.check_pr_ci_status._rest_api_get",
        lambda path: (
            {"status": "in_progress", "conclusion": None}
            if path == "actions/runs/123"
            else {
                "status": "in_progress",
                "conclusion": None,
                "steps": [{"name": "Unit tests", "status": "in_progress", "conclusion": None}],
            }
            if path == "actions/jobs/456"
            else None
        ),
    )

    checks, superseded = _summarize_check_runs(
        [
            {
                "name": "ci",
                "status": "in_progress",
                "conclusion": None,
                "details_url": "https://github.com/example/repo/actions/runs/123/job/456",
            }
        ]
    )

    assert superseded == 0
    assert checks["overall"] == "pending"
    assert "status_propagation_lag" not in checks
    assert "diagnostic" not in checks
    assert "pending_reason" not in checks


def test_fetch_ci_status_marks_completed_run_with_stale_job_status_as_lag(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Completed-success workflow steps are diagnostic lag, not a green CI rollup."""
    payload = {
        "number": 6885,
        "title": "stale job status",
        "state": "OPEN",
        "mergeable": "MERGEABLE",
        "headRefName": "friction",
        "headRefOid": FULL_SHA,
        "statusCheckRollup": [
            {
                "__typename": "CheckRun",
                "name": "fast-feedback (1)",
                "workflowName": "CI",
                "startedAt": "2026-08-11T14:23:36Z",
                "status": "in_progress",
                "conclusion": "",
                "detailsUrl": "https://github.com/example/repo/actions/runs/123/job/456",
            }
        ],
        "reviews": [],
    }
    monkeypatch.setattr(
        "scripts.dev.check_pr_ci_status._gh",
        MagicMock(return_value=MagicMock(returncode=0, stdout=json.dumps(payload), stderr="")),
    )
    api_payloads = {
        "actions/runs/123": {"status": "completed", "conclusion": "success"},
        "actions/jobs/456": {
            "status": "in_progress",
            "conclusion": None,
            "steps": [
                {"name": "Unit tests", "status": "completed", "conclusion": "success"},
                {"name": "Complete job", "status": "completed", "conclusion": "success"},
            ],
        },
    }
    monkeypatch.setattr(
        "scripts.dev.check_pr_ci_status._rest_api_get",
        api_payloads.get,
    )

    data = _fetch_ci_status("6885")

    assert data["checks"]["overall"] == "pending"
    assert data["checks"]["pending_reason"] == "status_propagation_lag"
    assert data["checks"]["diagnostic"] == "check_run_stale_job_success"
    assert data["checks"]["status_propagation_lag"] == [
        {
            "name": "fast-feedback (1)",
            "details_url": "https://github.com/example/repo/actions/runs/123/job/456",
            "run_id": 123,
            "job_id": 456,
            "parent_run_status": "completed",
            "parent_run_conclusion": "success",
            "job_status": "in_progress",
            "final_step": "Complete job",
            "final_step_conclusion": "success",
        }
    ]
    assert "pending_reason: status_propagation_lag" in _format_human(data)
    assert "diagnostic: check_run_stale_job_success" in _format_human(data)


def test_fetch_ci_status_marks_completed_job_with_stale_check_run_as_diagnostic(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A stale pending check-run over a completed-success job stays fail-closed and explicit."""
    payload = {
        "number": 6884,
        "title": "stale check-run",
        "state": "OPEN",
        "mergeable": "MERGEABLE",
        "headRefName": "friction",
        "headRefOid": "abc123",
        "statusCheckRollup": [
            {
                "__typename": "CheckRun",
                "name": "ci",
                "workflowName": "CI",
                "startedAt": "2026-08-11T14:23:36Z",
                "status": "in_progress",
                "conclusion": "",
                "detailsUrl": "https://github.com/example/repo/actions/runs/123/job/456",
            }
        ],
        "reviews": [],
    }
    monkeypatch.setattr(
        "scripts.dev.check_pr_ci_status._gh",
        MagicMock(return_value=MagicMock(returncode=0, stdout=json.dumps(payload), stderr="")),
    )
    monkeypatch.setattr(
        "scripts.dev.check_pr_ci_status._rest_api_get",
        lambda path: (
            {"status": "completed", "conclusion": "success"}
            if path == "actions/runs/123"
            else {
                "status": "completed",
                "conclusion": "success",
                "steps": [
                    {"name": "Unit tests", "status": "completed", "conclusion": "success"},
                    {"name": "Complete job", "status": "completed", "conclusion": "success"},
                ],
            }
            if path == "actions/jobs/456"
            else None
        ),
    )

    data = _fetch_ci_status("6884")

    assert data["checks"]["overall"] == "pending"
    assert data["checks"]["pending_reason"] == "status_propagation_lag"
    assert data["checks"]["diagnostic"] == "check_run_stale_job_success"
    assert data["checks"]["status_propagation_lag"][0]["job_status"] == "completed"
    assert "fail-closed: true" in _format_human(data)


def test_main_keeps_status_propagation_lag_fail_closed(
    capsys: pytest.CaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The distinct lag state still returns the pending exit code for bounded polling."""
    payload = {
        "number": 6885,
        "title": "stale job status",
        "state": "OPEN",
        "mergeable": "MERGEABLE",
        "headRefName": "friction",
        "headRefOid": FULL_SHA,
        "statusCheckRollup": [
            {
                "__typename": "CheckRun",
                "name": "ci",
                "workflowName": "CI",
                "startedAt": "2026-08-11T14:23:36Z",
                "status": "in_progress",
                "conclusion": "",
                "detailsUrl": "https://github.com/example/repo/actions/runs/123/job/456",
            }
        ],
        "reviews": [],
    }
    monkeypatch.setattr(
        "scripts.dev.check_pr_ci_status._gh",
        MagicMock(return_value=MagicMock(returncode=0, stdout=json.dumps(payload), stderr="")),
    )
    monkeypatch.setattr(
        "scripts.dev.check_pr_ci_status._rest_api_get",
        lambda path: (
            {"status": "completed", "conclusion": "success"}
            if path == "actions/runs/123"
            else {
                "status": "in_progress",
                "conclusion": None,
                "steps": [
                    {"name": "Unit tests", "status": "completed", "conclusion": "success"},
                    {"name": "Complete job", "status": "completed", "conclusion": "success"},
                ],
            }
            if path == "actions/jobs/456"
            else None
        ),
    )
    monkeypatch.setattr("scripts.dev.check_pr_ci_status.time.sleep", lambda _: None)

    rc = main(
        [
            "6885",
            "--json",
            "--expected-head-sha",
            FULL_SHA,
            "--poll-attempts",
            "2",
            "--poll-interval",
            "0",
        ]
    )

    assert rc == 2
    payloads = [json.loads(line) for line in capsys.readouterr().out.strip().splitlines()]
    assert payloads[-1]["checks"]["overall"] == "pending"
    assert payloads[-1]["checks"]["diagnostic"] == "check_run_stale_job_success"
    assert payloads[-1]["monitor"]["pending_reason"] == "status_propagation_lag"
    assert payloads[-1]["monitor"]["diagnostic"] == "check_run_stale_job_success"
    assert payloads[-1]["monitor"]["terminal_reason"] == "status_propagation_lag"


def test_fetch_ci_status_reports_actions_queue_age_and_manual_recovery(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A stale setup gate reports age and exact-head-safe, non-executed recovery commands."""
    payload = {
        "number": 7000,
        "title": "queued gate",
        "state": "OPEN",
        "mergeable": "UNKNOWN",
        "headRefName": "queued-gate",
        "headRefOid": FULL_SHA,
        "statusCheckRollup": [
            {
                "__typename": "CheckRun",
                "name": "fast-feedback (1)",
                "workflowName": "CI",
                "status": "in_progress",
                "conclusion": "",
                "detailsUrl": "https://github.com/example/repo/actions/runs/123/job/456",
            }
        ],
        "reviews": [],
    }
    monkeypatch.setattr(
        "scripts.dev.check_pr_ci_status._gh",
        MagicMock(return_value=MagicMock(returncode=0, stdout=json.dumps(payload), stderr="")),
    )
    api_payloads = {
        "actions/runs/123": {
            "status": "in_progress",
            "conclusion": None,
            "created_at": "1970-01-01T00:00:00Z",
            "run_started_at": "1970-01-01T00:00:10Z",
            "head_sha": FULL_SHA,
        },
        "actions/jobs/456": {
            "status": "queued",
            "conclusion": None,
            "started_at": None,
        },
    }
    monkeypatch.setattr("scripts.dev.check_pr_ci_status._rest_api_get", api_payloads.get)
    monkeypatch.setattr("scripts.dev.check_pr_ci_status.time.time", lambda: 1000.0)

    data = _fetch_ci_status("7000", actions_stale_after_seconds=900)

    lifecycle = data["checks"]["actions_lifecycle"]
    assert lifecycle["by_phase"] == {"setup": 1}
    assert lifecycle["stale_count"] == 1
    warning = data["checks"]["age_warnings"][0]
    assert warning["age_seconds"] == 990
    assert warning["age_source"] == "workflow_started_at"
    assert warning["exact_head_sha_matches"] is True
    assert data["checks"]["pending_reason"] == "actions_gate_age"
    assert data["checks"]["diagnostic"] == "actions_gate_queue_age"
    recovery = data["checks"]["recovery"]
    assert recovery["action"] == "inspect_then_cancel_or_replace"
    assert recovery["mutation_authorized"] is False
    stale_run = recovery["stale_runs"][0]
    assert stale_run["cancel_command"] == "gh run cancel 123"
    assert stale_run["replacement_command"] == "gh run rerun 123"


def test_fetch_ci_status_prefers_queued_job_creation_over_workflow_age(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A newer queued job timestamp prevents an old workflow from creating a false stale gate."""
    # Scope required-identity enforcement to the observed aggregate check; the
    # required-check gate has dedicated issue #9174 fixtures.
    monkeypatch.setattr(ci_status, "required_check_identities", lambda: ("ci",))
    payload = {
        "number": 7003,
        "title": "newly queued job",
        "state": "OPEN",
        "mergeable": "UNKNOWN",
        "headRefName": "newly-queued-job",
        "headRefOid": FULL_SHA,
        "statusCheckRollup": [
            {
                "__typename": "CheckRun",
                "name": "ci",
                "workflowName": "CI",
                "status": "queued",
                "conclusion": "",
                "detailsUrl": "https://github.com/example/repo/actions/runs/127/job/460",
            }
        ],
        "reviews": [],
    }
    monkeypatch.setattr(
        "scripts.dev.check_pr_ci_status._gh",
        MagicMock(return_value=MagicMock(returncode=0, stdout=json.dumps(payload), stderr="")),
    )
    api_payloads = {
        "actions/runs/127": {
            "status": "queued",
            "created_at": "1970-01-01T00:00:00Z",
            "head_sha": FULL_SHA,
        },
        "actions/jobs/460": {
            "status": "queued",
            "created_at": "1970-01-01T00:13:20Z",
            "conclusion": None,
        },
    }
    monkeypatch.setattr("scripts.dev.check_pr_ci_status._rest_api_get", api_payloads.get)
    monkeypatch.setattr("scripts.dev.check_pr_ci_status.time.time", lambda: 1000.0)

    data = _fetch_ci_status("7003", actions_stale_after_seconds=900)

    lifecycle = data["checks"]["actions_lifecycle"]
    assert lifecycle["by_phase"] == {"queued": 1}
    item = lifecycle["items"][0]
    assert item["age_source"] == "job_created_at"
    assert item["age_seconds"] == 200
    assert item["stale"] is False
    assert lifecycle["stale_count"] == 0
    assert "pending_reason" not in data["checks"]


def test_format_human_actions_gate_age_counts_age_warnings() -> None:
    """Human diagnostics should count and name stale lifecycle entries, not propagation entries."""
    output = _format_human(
        {
            "status": "ok",
            "pr": 7004,
            "title": "stale queued gate",
            "state": "OPEN",
            "mergeable": "MERGEABLE",
            "branch": "stale-queued-gate",
            "head_sha": FULL_SHA,
            "checks": {
                "total": 1,
                "overall": "pending",
                "by_conclusion": {"": 1},
                "by_status": {"queued": 1},
                "pending_reason": "actions_gate_age",
                "age_warnings": [
                    {
                        "name": "ci",
                        "phase": "queued",
                        "age_seconds": 901,
                        "run_id": 128,
                        "job_id": 461,
                    }
                ],
            },
        }
    )

    assert "pending_reason: actions_gate_age  |  affected checks: 1" in output
    assert "ci: queued age=901s | run 128 job 461" in output


def test_actions_recovery_blocks_mutation_when_run_head_is_not_proven(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A stale run with an unmatching head must not receive cancel/rerun commands."""
    payload = {
        "number": 7001,
        "title": "wrong head gate",
        "state": "OPEN",
        "mergeable": "UNKNOWN",
        "headRefName": "wrong-head-gate",
        "headRefOid": FULL_SHA,
        "statusCheckRollup": [
            {
                "__typename": "CheckRun",
                "name": "ci",
                "workflowName": "CI",
                "status": "queued",
                "conclusion": "",
                "detailsUrl": "https://github.com/example/repo/actions/runs/124/job/457",
            }
        ],
        "reviews": [],
    }
    monkeypatch.setattr(
        "scripts.dev.check_pr_ci_status._gh",
        MagicMock(return_value=MagicMock(returncode=0, stdout=json.dumps(payload), stderr="")),
    )
    monkeypatch.setattr(
        "scripts.dev.check_pr_ci_status._rest_api_get",
        lambda path: (
            {
                "status": "queued",
                "created_at": "1970-01-01T00:00:00Z",
                "head_sha": "not-the-pr-head",
            }
            if path == "actions/runs/124"
            else {"status": "queued", "conclusion": None}
        ),
    )
    monkeypatch.setattr("scripts.dev.check_pr_ci_status.time.time", lambda: 1000.0)

    data = _fetch_ci_status("7001", actions_stale_after_seconds=900)

    stale_run = data["checks"]["recovery"]["stale_runs"][0]
    assert stale_run["exact_head_sha_matches"] is False
    assert stale_run["cancel_command"] is None
    assert stale_run["replacement_command"] is None


def test_fetch_ci_status_identifies_superseded_exact_head_replacement(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Superseded runs expose their replacement without changing fail-closed CI semantics."""
    payload = {
        "number": 7002,
        "title": "replacement gate",
        "state": "OPEN",
        "mergeable": "UNKNOWN",
        "headRefName": "replacement-gate",
        "headRefOid": FULL_SHA,
        "statusCheckRollup": [
            {
                "__typename": "CheckRun",
                "name": "ci",
                "workflowName": "CI",
                "startedAt": "1970-01-01T00:00:01Z",
                "status": "completed",
                "conclusion": "cancelled",
                "detailsUrl": "https://github.com/example/repo/actions/runs/125/job/458",
            },
            {
                "__typename": "CheckRun",
                "name": "ci",
                "workflowName": "CI",
                "startedAt": "1970-01-01T00:00:02Z",
                "status": "queued",
                "conclusion": "",
                "detailsUrl": "https://github.com/example/repo/actions/runs/126/job/459",
            },
        ],
        "reviews": [],
    }
    monkeypatch.setattr(
        "scripts.dev.check_pr_ci_status._gh",
        MagicMock(return_value=MagicMock(returncode=0, stdout=json.dumps(payload), stderr="")),
    )
    monkeypatch.setattr(
        "scripts.dev.check_pr_ci_status._rest_api_get",
        lambda path: (
            {
                "status": "queued",
                "created_at": "1970-01-01T00:00:02Z",
                "head_sha": FULL_SHA,
            }
            if path == "actions/runs/126"
            else {"status": "queued", "conclusion": None}
        ),
    )
    monkeypatch.setattr("scripts.dev.check_pr_ci_status.time.time", lambda: 1000.0)

    data = _fetch_ci_status("7002", actions_stale_after_seconds=10_000)

    assert data["checks"]["overall"] == "pending"
    assert data["checks"]["superseded"] == 1
    superseded = data["checks"]["superseded_runs"][0]
    assert superseded["run_id"] == 125
    assert superseded["replacement"]["run_id"] == 126
    assert superseded["reason"] == "newer_same_workflow_job"
    assert data["checks"]["recovery"]["action"] == "wait_for_replacement"


def test_main_bounded_polling_stops_early_when_pr_closed(
    capsys: pytest.CaptureFixture,
) -> None:
    """Bounded polling should terminate immediately on closed PR state without exhausting attempts."""
    open_pending_data = json.dumps(
        {
            "number": 7498,
            "title": "sample pr",
            "state": "OPEN",
            "mergeable": "MERGEABLE",
            "headRefName": "sample-branch",
            "headRefOid": FULL_SHA,
            "statusCheckRollup": [{"name": "ci", "status": "queued", "conclusion": ""}],
            "reviews": [],
        }
    )
    closed_data = json.dumps(
        {
            "number": 7498,
            "title": "sample pr",
            "state": "CLOSED",
            "mergeable": "UNKNOWN",
            "headRefName": "sample-branch",
            "headRefOid": FULL_SHA,
            "statusCheckRollup": [{"name": "ci", "status": "queued", "conclusion": ""}],
            "reviews": [],
        }
    )

    with (
        patch("scripts.dev.check_pr_ci_status.subprocess.run") as mock_run,
        patch("scripts.dev.check_pr_ci_status.time.sleep") as mock_sleep,
    ):
        mock_run.side_effect = [
            MagicMock(returncode=0, stdout=open_pending_data, stderr=""),
            MagicMock(returncode=0, stdout=closed_data, stderr=""),
        ]
        rc = main(
            [
                "7498",
                "--poll-attempts",
                "10",
                "--poll-interval",
                "0.1",
                "--json",
                "--expected-head-sha",
                FULL_SHA,
            ]
        )

    assert rc == 0
    assert mock_run.call_count == 2
    mock_sleep.assert_called_once_with(0.1)
    captured = capsys.readouterr()
    payloads = [json.loads(line) for line in captured.out.splitlines() if line.strip()]
    assert len(payloads) == 2
    assert payloads[0]["monitor"]["poll_attempt"] == 1
    assert "terminal_reason" not in payloads[0]["monitor"]
    assert payloads[1]["monitor"]["poll_attempt"] == 2
    assert payloads[1]["monitor"]["terminal_reason"] == "pr_closed"
    assert payloads[1]["state"] == "CLOSED"


def test_main_bounded_polling_stops_early_when_pr_merged(
    capsys: pytest.CaptureFixture,
) -> None:
    """Bounded polling should terminate immediately on merged PR state without exhausting attempts."""
    merged_data = json.dumps(
        {
            "number": 7499,
            "title": "merged pr",
            "state": "MERGED",
            "mergeable": "MERGEABLE",
            "headRefName": "merged-branch",
            "headRefOid": FULL_SHA,
            "statusCheckRollup": [{"name": "ci", "status": "queued", "conclusion": ""}],
            "reviews": [],
        }
    )

    with (
        patch("scripts.dev.check_pr_ci_status.subprocess.run") as mock_run,
        patch("scripts.dev.check_pr_ci_status.time.sleep") as mock_sleep,
    ):
        mock_run.return_value = MagicMock(returncode=0, stdout=merged_data, stderr="")
        rc = main(
            [
                "7499",
                "--poll-attempts",
                "10",
                "--poll-interval",
                "0.1",
                "--json",
                "--expected-head-sha",
                FULL_SHA,
            ]
        )

    assert rc == 0
    assert mock_run.call_count == 1
    mock_sleep.assert_not_called()
    captured = capsys.readouterr()
    payload = json.loads(captured.out.strip())
    assert payload["monitor"]["poll_attempt"] == 1
    assert payload["monitor"]["terminal_reason"] == "pr_merged"
    assert payload["state"] == "MERGED"


def test_fetch_ci_status_detects_setup_starvation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A job stuck in environment setup >15m triggers setup_starvation."""
    payload = {
        "number": 8415,
        "title": "setup starvation gate",
        "state": "OPEN",
        "mergeable": "MERGEABLE",
        "headRefName": "fix/setup-starvation",
        "headRefOid": FULL_SHA,
        "statusCheckRollup": [
            {
                "__typename": "CheckRun",
                "name": "fast-feedback (2)",
                "workflowName": "CI",
                "status": "in_progress",
                "conclusion": "",
                "detailsUrl": "https://github.com/example/repo/actions/runs/841501/job/841502",
            }
        ],
        "reviews": [],
    }
    monkeypatch.setattr(
        "scripts.dev.check_pr_ci_status._gh",
        MagicMock(return_value=MagicMock(returncode=0, stdout=json.dumps(payload), stderr="")),
    )
    api_payloads = {
        "actions/runs/841501": {
            "status": "in_progress",
            "run_started_at": "1970-01-01T00:00:00Z",
            "head_sha": FULL_SHA,
        },
        "actions/jobs/841502": {
            "status": "in_progress",
            "started_at": "1970-01-01T00:00:30Z",
            "conclusion": None,
            "steps": [
                {
                    "name": "Set up job",
                    "status": "completed",
                    "conclusion": "success",
                },
                {
                    "name": "Set up CI Python environment",
                    "status": "in_progress",
                    "conclusion": None,
                    "started_at": "1970-01-01T00:01:00Z",
                },
            ],
        },
    }
    monkeypatch.setattr("scripts.dev.check_pr_ci_status._rest_api_get", api_payloads.get)
    monkeypatch.setattr("scripts.dev.check_pr_ci_status.time.time", lambda: 1000.0)

    data = _fetch_ci_status("8415", actions_stale_after_seconds=900)

    checks = data["checks"]
    assert checks["overall"] == "pending"
    assert checks["setup_starvation"] is True
    assert checks["pending_reason"] == "setup_starvation"
    assert checks["diagnostic"] == "actions_gate_setup_starvation"
    assert len(checks["setup_starvation_items"]) == 1
    starved_item = checks["setup_starvation_items"][0]
    assert starved_item["name"] == "fast-feedback (2)"
    assert starved_item["phase"] == "setup"
    assert starved_item["step_name"] == "Set up CI Python environment"
    assert starved_item["age_seconds"] == 940
    assert starved_item["age_source"] == "step_started_at"
    assert starved_item["setup_starvation"] is True

    recovery = checks["recovery"]
    assert recovery["action"] == "inspect_stalled_setup_then_cancel_or_replace"
    assert recovery["setup_starvation"] is True
    assert recovery["authorized"] is False
    assert recovery["mutation_authorized"] is False
    assert "Cancellation or rerun requires explicit authorization" in recovery["note"]
    assert len(recovery["stale_runs"]) == 1
    stale_cmd = recovery["stale_runs"][0]
    assert stale_cmd["run_id"] == 841501
    assert stale_cmd["job_id"] == 841502
    assert stale_cmd["step_name"] == "Set up CI Python environment"
    assert stale_cmd["cancel_command"] == "gh run cancel 841501"
    assert stale_cmd["replacement_command"] == "gh run rerun 841501"


def test_fetch_ci_status_normal_in_progress_not_setup_starvation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An active test job is classified as in_progress, not setup starvation."""
    payload = {
        "number": 8415,
        "title": "normal test run",
        "state": "OPEN",
        "mergeable": "MERGEABLE",
        "headRefName": "fix/test-run",
        "headRefOid": FULL_SHA,
        "statusCheckRollup": [
            {
                "__typename": "CheckRun",
                "name": "fast-feedback (1)",
                "workflowName": "CI",
                "status": "in_progress",
                "conclusion": "",
                "detailsUrl": "https://github.com/example/repo/actions/runs/841503/job/841504",
            }
        ],
        "reviews": [],
    }
    monkeypatch.setattr(
        "scripts.dev.check_pr_ci_status._gh",
        MagicMock(return_value=MagicMock(returncode=0, stdout=json.dumps(payload), stderr="")),
    )
    api_payloads = {
        "actions/runs/841503": {
            "status": "in_progress",
            "run_started_at": "1970-01-01T00:00:00Z",
            "head_sha": FULL_SHA,
        },
        "actions/jobs/841504": {
            "status": "in_progress",
            "started_at": "1970-01-01T00:01:00Z",
            "conclusion": None,
            "steps": [
                {
                    "name": "Set up CI Python environment",
                    "status": "completed",
                    "conclusion": "success",
                },
                {
                    "name": "Run pytest suite",
                    "status": "in_progress",
                    "conclusion": None,
                    "started_at": "1970-01-01T00:05:00Z",
                },
            ],
        },
    }
    monkeypatch.setattr("scripts.dev.check_pr_ci_status._rest_api_get", api_payloads.get)
    monkeypatch.setattr("scripts.dev.check_pr_ci_status.time.time", lambda: 1000.0)

    data = _fetch_ci_status("8415", actions_stale_after_seconds=900)

    checks = data["checks"]
    assert checks["overall"] == "pending"
    assert "setup_starvation" not in checks
    assert checks.get("pending_reason") != "setup_starvation"
    lifecycle = checks["actions_lifecycle"]
    assert lifecycle["by_phase"] == {"in_progress": 1}
    assert lifecycle["setup_starvation_count"] == 0


def test_format_human_setup_starvation() -> None:
    """Human diagnostic should output step details and setup starvation diagnosis."""
    output = _format_human(
        {
            "status": "ok",
            "pr": 8415,
            "title": "setup starvation gate",
            "state": "OPEN",
            "mergeable": "MERGEABLE",
            "branch": "fix/setup-starvation",
            "head_sha": FULL_SHA,
            "checks": {
                "total": 1,
                "overall": "pending",
                "by_conclusion": {"": 1},
                "by_status": {"in_progress": 1},
                "pending_reason": "setup_starvation",
                "diagnostic": "actions_gate_setup_starvation",
                "setup_starvation": True,
                "setup_starvation_items": [
                    {
                        "name": "fast-feedback (2)",
                        "phase": "setup",
                        "step_name": "Set up CI Python environment",
                        "age_seconds": 999,
                        "run_id": 841501,
                        "job_id": 841502,
                    }
                ],
                "recovery": {
                    "action": "inspect_stalled_setup_then_cancel_or_replace",
                    "setup_starvation": True,
                },
            },
        }
    )

    assert "pending_reason: setup_starvation  |  affected checks: 1" in output
    assert (
        "fast-feedback (2): setup step=Set up CI Python environment age=999s | run 841501 job 841502"
        in output
    )
    assert "diagnostic: actions_gate_setup_starvation  |  fail-closed: true" in output
    assert (
        "recovery: inspect_stalled_setup_then_cancel_or_replace | mutation-authorized: false"
        in output
    )
