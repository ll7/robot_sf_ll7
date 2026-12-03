"""Tests for drift-aware PR CI waiting."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from scripts.dev import check_pr_ci_status as ci_status
from scripts.dev import watch_pr_ci_status as ci_watcher
from scripts.dev.check_pr_ci_status import _latest_check_runs_with_evidence
from scripts.dev.watch_pr_ci_status import (
    DEFAULT_BASELINE_SECONDS,
    DEFAULT_MULTIPLIER,
    _duration_seconds,
    _parse_timestamp,
    fetch_exact_commit_ci_status,
    fetch_recent_successful_ci_durations,
    format_human,
    main,
    wait_budget_seconds,
    watch_pr_ci_status,
)

# Built by concatenation: a literal path in a test makes that doc a test input
# (scripts/dev/check_ci_needs.py::is_test_input), which would void docs-only scope.
UNREAD_DOC = "docs/context/" + "unread_fixture_note.md"
UNREAD_DOC_2 = "docs/" + "unread_fixture_guide.md"


def _status(overall: str, *, head_sha: str = "abc123") -> dict[str, object]:
    """Return a compact check status payload."""
    return {
        "status": "ok",
        "pr": 42,
        "head_sha": head_sha,
        "checks": {
            "overall": overall,
            "total": 1,
            "by_conclusion": {overall: 1},
            "by_status": {"completed": 1} if overall != "pending" else {"in_progress": 1},
            "names": ["ci"],
        },
    }


def _merged_pr_metadata(
    *, merge_sha: str = "merge123", head_sha: str = "prhead456", merged: bool = True
) -> dict[str, object]:
    """Return a compact merged-PR identity for exact-commit status tests."""
    return {
        "merged": merged,
        "merge_commit_sha": merge_sha,
        "head": {"sha": head_sha},
    }


def test_fetch_exact_commit_check_runs_paginates_to_reported_total(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exact-commit status must include every page before summarizing checks."""
    first_page = [{"id": index} for index in range(100)]
    second_page = [{"id": 100}]
    rest_api_get = MagicMock(
        side_effect=[
            {"total_count": 101, "check_runs": first_page},
            {"total_count": 101, "check_runs": second_page},
        ]
    )
    monkeypatch.setattr(ci_watcher, "_rest_api_get", rest_api_get)

    result = ci_watcher._fetch_exact_commit_check_runs("merge123")

    assert result == {"total_count": 101, "check_runs": first_page + second_page}
    assert [call.args[0] for call in rest_api_get.call_args_list] == [
        "commits/merge123/check-runs?per_page=100&page=1",
        "commits/merge123/check-runs?per_page=100&page=2",
    ]


def test_fetch_exact_commit_ci_status_rejects_incomplete_check_run_pages(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An incomplete exact-SHA check inventory cannot authorize docs-only success."""
    first_page = [{"id": index} for index in range(100)]
    rest_api_get = MagicMock(
        side_effect=[
            {"total_count": 101, "check_runs": first_page},
            {"total_count": 101, "check_runs": []},
        ]
    )
    monkeypatch.setattr(ci_watcher, "_rest_api_get", rest_api_get)
    changed_files = MagicMock(return_value=(["docs/dev/local_ci.md"], None))
    monkeypatch.setattr(ci_status, "_fetch_pr_changed_files", changed_files)

    result = fetch_exact_commit_ci_status(
        "merge123",
        pr_number="42",
        fetch_check_runs=ci_watcher._fetch_exact_commit_check_runs,
        fetch_pr_metadata=MagicMock(return_value=_merged_pr_metadata()),
    )

    assert result["status"] == "error"
    assert "could not fetch check runs" in result["error"]
    assert rest_api_get.call_count == 2
    changed_files.assert_not_called()


def test_fetch_exact_commit_ci_status_summarizes_matching_check_runs() -> None:
    """The exact-commit helper should bind the result to the requested SHA."""
    fetch_check_runs = MagicMock(
        return_value={
            "check_runs": [
                {
                    "name": "ci",
                    "status": "completed",
                    "conclusion": "success",
                    "head_sha": "merge123",
                }
            ]
        }
    )

    result = fetch_exact_commit_ci_status(
        "merge123",
        pr_number="42",
        fetch_check_runs=fetch_check_runs,
        fetch_pr_metadata=MagicMock(return_value=_merged_pr_metadata()),
    )

    assert result["status"] == "ok"
    assert result["head_sha"] == "merge123"
    assert result["commit_sha"] == "merge123"
    assert result["target_kind"] == "merge_commit"
    assert result["checks"]["overall"] == "success"  # type: ignore[index]
    fetch_check_runs.assert_called_once_with("merge123")


@pytest.mark.parametrize(
    ("metadata", "expected_error"),
    [
        (None, "could not fetch metadata"),
        (_merged_pr_metadata(merged=False), "not confirmed merged"),
        (_merged_pr_metadata(merge_sha="other456"), "merge commit SHA did not match"),
        ({"merged": True, "merge_commit_sha": "merge123"}, "no head SHA"),
    ],
    ids=["metadata-api-error", "not-merged", "different-merge-sha", "missing-head-sha"],
)
def test_fetch_exact_commit_ci_status_requires_matching_merged_pr(
    metadata: object, expected_error: str
) -> None:
    """Exact-commit polling must be tied to merged metadata for the supplied PR."""
    fetch_check_runs = MagicMock(return_value={"check_runs": []})

    result = fetch_exact_commit_ci_status(
        "merge123",
        pr_number="42",
        fetch_check_runs=fetch_check_runs,
        fetch_pr_metadata=MagicMock(return_value=metadata),
    )

    assert result["status"] == "error"
    assert expected_error in result["error"]
    fetch_check_runs.assert_not_called()


def test_fetch_exact_commit_ci_status_requires_pr_number() -> None:
    """An exact SHA without its PR cannot establish merge ownership."""
    fetch_pr_metadata = MagicMock(return_value=_merged_pr_metadata())

    result = fetch_exact_commit_ci_status(
        "merge123",
        fetch_pr_metadata=fetch_pr_metadata,
    )

    assert result["status"] == "error"
    assert result["error"] == "post-merge PR number is required to verify the merge commit"
    fetch_pr_metadata.assert_not_called()


def test_fetch_exact_commit_ci_status_applies_docs_only_to_verified_pr_head(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Missing required jobs may pass only with green exact checks and complete docs scope."""
    inventory = MagicMock(return_value=([UNREAD_DOC], None))
    monkeypatch.setattr(ci_status, "_fetch_pr_changed_files", inventory)

    result = fetch_exact_commit_ci_status(
        "merge123",
        pr_number="42",
        fetch_check_runs=MagicMock(
            return_value={
                "check_runs": [
                    {
                        "name": "CodeRabbit",
                        "status": "completed",
                        "conclusion": "success",
                        "head_sha": "merge123",
                    }
                ]
            }
        ),
        fetch_pr_metadata=MagicMock(return_value=_merged_pr_metadata(head_sha="source-head-789")),
    )

    assert result["checks"]["overall"] == "success"  # type: ignore[index]
    assert result["checks"]["success_reason"] == "ci_not_required_docs_only"  # type: ignore[index]
    assert result["checks"]["docs_only"]["status"] == "proven"  # type: ignore[index]
    inventory.assert_called_once_with(
        "42",
        repo="",
        head_sha="source-head-789",
        cache=None,
    )


def test_fetch_exact_commit_ci_status_keeps_code_changes_pending(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A complete inventory containing code cannot skip missing runtime checks."""
    monkeypatch.setattr(
        ci_status,
        "_fetch_pr_changed_files",
        MagicMock(return_value=(["docs/dev/local_ci.md", "robot_sf/nav/planner.py"], None)),
    )

    result = fetch_exact_commit_ci_status(
        "merge123",
        pr_number="42",
        fetch_check_runs=MagicMock(return_value={"check_runs": []}),
        fetch_pr_metadata=MagicMock(return_value=_merged_pr_metadata()),
    )

    assert result["checks"]["overall"] == "pending"  # type: ignore[index]
    assert result["checks"]["docs_only"]["status"] == "not_applicable"  # type: ignore[index]


def test_fetch_exact_commit_ci_status_incomplete_inventory_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An unavailable or truncated file inventory cannot authorize docs-only success."""
    monkeypatch.setattr(
        ci_status,
        "_fetch_pr_changed_files",
        MagicMock(return_value=(None, "changed-file inventory reached GitHub's 3000-file cap")),
    )

    result = fetch_exact_commit_ci_status(
        "merge123",
        pr_number="42",
        fetch_check_runs=MagicMock(return_value={"check_runs": []}),
        fetch_pr_metadata=MagicMock(return_value=_merged_pr_metadata()),
    )

    assert result["checks"]["overall"] == "pending"  # type: ignore[index]
    assert result["checks"]["docs_only"]["status"] == "unavailable"  # type: ignore[index]


@pytest.mark.parametrize(
    ("run_status", "run_conclusion", "expected_overall"),
    [("in_progress", None, "pending"), ("completed", "failure", "failure")],
    ids=["pending-check", "failed-check"],
)
def test_fetch_exact_commit_ci_status_does_not_skip_applicable_non_green_checks(
    monkeypatch: pytest.MonkeyPatch,
    run_status: str,
    run_conclusion: str | None,
    expected_overall: str,
) -> None:
    """Pending or failed exact-SHA checks cannot be overridden by docs-only scope."""
    inventory = MagicMock(return_value=(["README.md"], None))
    monkeypatch.setattr(ci_status, "_fetch_pr_changed_files", inventory)

    result = fetch_exact_commit_ci_status(
        "merge123",
        pr_number="42",
        fetch_check_runs=MagicMock(
            return_value={
                "check_runs": [
                    {
                        "name": "CodeRabbit",
                        "status": run_status,
                        "conclusion": run_conclusion,
                        "head_sha": "merge123",
                    }
                ]
            }
        ),
        fetch_pr_metadata=MagicMock(return_value=_merged_pr_metadata()),
    )

    assert result["checks"]["overall"] == expected_overall  # type: ignore[index]
    assert result["checks"].get("success_reason") != "ci_not_required_docs_only"  # type: ignore[index]
    inventory.assert_not_called()


def test_fetch_exact_commit_ci_status_suppresses_cancelled_replacement() -> None:
    """An older cancelled REST run must not override a newer exact-commit replacement."""
    fetch_check_runs = MagicMock(
        return_value={
            "check_runs": [
                {
                    "name": "ci",
                    "status": "completed",
                    "conclusion": "cancelled",
                    "head_sha": "merge123",
                    "started_at": "2026-09-02T05:15:41Z",
                    "completed_at": "2026-09-02T05:16:00Z",
                    "details_url": "https://github.com/ll7/robot_sf_ll7/actions/runs/91001/job/92001",
                },
                {
                    "name": "ci",
                    "status": "in_progress",
                    "conclusion": None,
                    "head_sha": "merge123",
                    "started_at": "2026-09-02T05:17:41Z",
                    "completed_at": None,
                    "details_url": "https://github.com/ll7/robot_sf_ll7/actions/runs/91002/job/92002",
                },
            ]
        }
    )

    def fake_rest_api_get(path: str) -> dict[str, int] | None:
        if path in {"actions/runs/91001", "actions/runs/91002"}:
            return {"workflow_id": 93001}
        return None

    with patch("scripts.dev.check_pr_ci_status._rest_api_get", side_effect=fake_rest_api_get):
        result = fetch_exact_commit_ci_status(
            "merge123",
            pr_number="42",
            fetch_check_runs=fetch_check_runs,
            fetch_pr_metadata=MagicMock(return_value=_merged_pr_metadata()),
        )

    assert result["checks"]["overall"] == "pending"  # type: ignore[index]
    assert result["checks"]["superseded"] == 1  # type: ignore[index]
    assert result["checks"]["by_conclusion"] == {"pending": 1}  # type: ignore[index]


@pytest.mark.parametrize(
    ("run_status", "run_conclusion"),
    [("in_progress", None), ("completed", "success")],
    ids=["running", "workflow-terminal-but-check-missing"],
)
def test_fetch_exact_commit_ci_status_waits_for_unmaterialized_replacement(
    run_status: str, run_conclusion: str | None
) -> None:
    """A newer exact-SHA workflow run keeps a missing replacement check pending."""
    fetch_check_runs = MagicMock(
        return_value={
            "check_runs": [
                {
                    "name": "coverage-gate",
                    "status": "completed",
                    "conclusion": "cancelled",
                    "head_sha": "merge123",
                    "started_at": "2026-09-02T05:57:24Z",
                    "completed_at": "2026-09-02T06:05:23Z",
                    "details_url": (
                        "https://github.com/ll7/robot_sf_ll7/actions/runs/91001/job/92001"
                    ),
                }
            ]
        }
    )
    fetch_workflow_runs = MagicMock(
        return_value={
            "total_count": 2,
            "workflow_runs": [
                {
                    "id": 91002,
                    "workflow_id": 93001,
                    "status": run_status,
                    "conclusion": run_conclusion,
                    "head_sha": "merge123",
                    "created_at": "2026-09-02T06:05:03Z",
                    "run_started_at": "2026-09-02T06:05:03Z",
                    "html_url": "https://github.com/ll7/robot_sf_ll7/actions/runs/91002",
                },
            ],
        }
    )

    with patch(
        "scripts.dev.check_pr_ci_status._rest_api_get",
        return_value={"workflow_id": 93001},
    ):
        result = fetch_exact_commit_ci_status(
            "merge123",
            pr_number="42",
            fetch_check_runs=fetch_check_runs,
            fetch_workflow_runs=fetch_workflow_runs,
            fetch_pr_metadata=MagicMock(return_value=_merged_pr_metadata()),
        )

    assert result["checks"]["overall"] == "pending"  # type: ignore[index]
    assert result["checks"]["total"] == 1  # type: ignore[index]
    assert result["checks"]["superseded"] == 1  # type: ignore[index]
    assert result["checks"]["by_conclusion"] == {"pending": 1}  # type: ignore[index]
    assert result["checks"]["pending_reason"] == "replacement_check_materialization"  # type: ignore[index]
    assert result["checks"]["replacement_materialization"][0]["replacement_run_id"] == 91002  # type: ignore[index]
    assert (
        result["checks"]["superseded_runs"][0]["reason"]
        == "newer_same_workflow_run_materialization"
    )  # type: ignore[index]
    fetch_workflow_runs.assert_called_once_with("merge123")


def test_fetch_exact_commit_ci_status_orders_materialization_by_run_id_when_timestamps_skew() -> (
    None
):
    """A newer replacement run must win when workflow and job timestamps are incomparable."""
    fetch_check_runs = MagicMock(
        return_value={
            "check_runs": [
                {
                    "name": "coverage-gate",
                    "status": "completed",
                    "conclusion": "cancelled",
                    "head_sha": "merge123",
                    "started_at": "2026-09-02T05:57:24Z",
                    "completed_at": "2026-09-02T06:05:23Z",
                    "details_url": (
                        "https://github.com/ll7/robot_sf_ll7/actions/runs/91001/job/92001"
                    ),
                }
            ]
        }
    )
    fetch_workflow_runs = MagicMock(
        return_value={
            "total_count": 2,
            "workflow_runs": [
                {
                    "id": 91002,
                    "workflow_id": 93001,
                    "status": "in_progress",
                    "conclusion": None,
                    "head_sha": "merge123",
                    "created_at": "2026-09-02T05:57:16Z",
                    "run_started_at": "2026-09-02T05:57:16Z",
                    "html_url": "https://github.com/ll7/robot_sf_ll7/actions/runs/91002",
                },
            ],
        }
    )

    with patch(
        "scripts.dev.check_pr_ci_status._rest_api_get",
        return_value={"workflow_id": 93001},
    ):
        result = fetch_exact_commit_ci_status(
            "merge123",
            pr_number="42",
            fetch_check_runs=fetch_check_runs,
            fetch_workflow_runs=fetch_workflow_runs,
            fetch_pr_metadata=MagicMock(return_value=_merged_pr_metadata()),
        )

    assert result["checks"]["overall"] == "pending"  # type: ignore[index]
    assert result["checks"]["total"] == 1  # type: ignore[index]
    assert result["checks"]["superseded"] == 1  # type: ignore[index]
    assert result["checks"]["by_conclusion"] == {"pending": 1}  # type: ignore[index]
    assert result["checks"]["replacement_materialization"][0]["replacement_run_id"] == 91002  # type: ignore[index]


@pytest.mark.parametrize(
    ("check_status", "check_conclusion", "expected_overall"),
    [
        ("in_progress", None, "pending"),
        ("completed", "success", "success"),
        ("completed", "failure", "failure"),
    ],
    ids=["pending", "success", "failure"],
)
def test_fetch_exact_commit_ci_status_preserves_materialized_replacement_authority(
    check_status: str,
    check_conclusion: str | None,
    expected_overall: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A visible replacement keeps run-ID authority and its own terminal outcome."""
    # Scope required-identity enforcement to the replacement job; the
    # required-check gate itself is covered by dedicated issue #9174 fixtures.
    monkeypatch.setattr(
        "scripts.dev.check_pr_ci_status.required_check_identities",
        lambda: ("coverage-gate",),
    )
    monkeypatch.setattr(ci_status, "AGGREGATE_JOB", "coverage-gate")
    replacement_job_url = "https://github.com/ll7/robot_sf_ll7/actions/runs/91002/job/92002"
    fetch_check_runs = MagicMock(
        return_value={
            "check_runs": [
                {
                    "name": "coverage-gate",
                    "status": "completed",
                    "conclusion": "cancelled",
                    "head_sha": "merge123",
                    "started_at": "2026-09-02T05:57:24Z",
                    "completed_at": "2026-09-02T06:05:23Z",
                    "details_url": (
                        "https://github.com/ll7/robot_sf_ll7/actions/runs/91001/job/92001"
                    ),
                },
                {
                    "name": "coverage-gate",
                    "status": check_status,
                    "conclusion": check_conclusion,
                    "head_sha": "merge123",
                    "started_at": "2026-09-02T05:57:16Z",
                    "completed_at": (
                        "2026-09-02T06:06:00Z" if check_status == "completed" else None
                    ),
                    "details_url": replacement_job_url,
                },
            ]
        }
    )
    fetch_workflow_runs = MagicMock(
        return_value={
            "total_count": 2,
            "workflow_runs": [
                {
                    "id": 91002,
                    "workflow_id": 93001,
                    "status": check_status,
                    "conclusion": check_conclusion,
                    "head_sha": "merge123",
                    "created_at": "2026-09-02T05:57:16Z",
                    "run_started_at": "2026-09-02T05:57:16Z",
                    "html_url": "https://github.com/ll7/robot_sf_ll7/actions/runs/91002",
                },
            ],
        }
    )

    with patch(
        "scripts.dev.check_pr_ci_status._rest_api_get",
        return_value={"workflow_id": 93001},
    ):
        result = fetch_exact_commit_ci_status(
            "merge123",
            pr_number="42",
            fetch_check_runs=fetch_check_runs,
            fetch_workflow_runs=fetch_workflow_runs,
            fetch_pr_metadata=MagicMock(return_value=_merged_pr_metadata()),
        )

    checks = result["checks"]
    assert checks["overall"] == expected_overall  # type: ignore[index]
    assert checks["total"] == 1  # type: ignore[index]
    assert checks["superseded"] == 1  # type: ignore[index]
    assert checks["details"] == [  # type: ignore[index]
        {
            "name": "coverage-gate",
            "status": check_status,
            "conclusion": expected_overall,
            "details_url": replacement_job_url,
        }
    ]
    assert "replacement_materialization" not in checks  # type: ignore[operator]
    assert "pending_reason" not in checks  # type: ignore[operator]
    replacement_evidence = checks["superseded_runs"][0]["replacement"]  # type: ignore[index]
    assert replacement_evidence["details_url"] == replacement_job_url
    assert replacement_evidence["materialization"] == {
        "source": "actions_workflow_run_metadata",
        "replacement_run_id": 91002,
        "replacement_run_url": "https://github.com/ll7/robot_sf_ll7/actions/runs/91002",
        "workflow_id": "93001",
        "run_status": check_status,
        "run_conclusion": check_conclusion,
        "check_status": check_status,
        "check_conclusion": check_conclusion,
    }
    fetch_workflow_runs.assert_called_once_with("merge123")


def test_invalid_materialization_identity_cannot_supersede_cancelled_check() -> None:
    """Malformed synthetic evidence must leave the cancellation fail-closed."""
    rollup = [
        {
            "__typename": "CheckRun",
            "name": "coverage-gate",
            "status": "completed",
            "conclusion": "cancelled",
            "workflowId": "93001",
            "startedAt": "2026-09-02T05:57:24Z",
        },
        {
            "__typename": "CheckRun",
            "name": "coverage-gate",
            "status": "in_progress",
            "conclusion": "",
            "workflowId": "93001",
            "startedAt": "2026-09-02T06:05:16Z",
            "__replacement_materialization": {
                "replacement_run_id": "not-a-run-id",
                "workflow_id": "93001",
            },
        },
    ]

    effective, superseded, _ = _latest_check_runs_with_evidence(rollup)

    assert len(effective) == 2
    assert superseded == 0
    assert [check["conclusion"] for check in effective] == ["cancelled", ""]


@pytest.mark.parametrize(
    ("details_url", "replacement_run_url"),
    [
        (
            "https://github.com/ll7/robot_sf_ll7/actions/runs/91001/job/92002",
            "https://github.com/ll7/robot_sf_ll7/actions/runs/91002",
        ),
        (
            "https://github.com/ll7/robot_sf_ll7/actions/runs/91002/job/92002",
            "https://github.com/ll7/robot_sf_ll7/actions/runs/91001",
        ),
    ],
    ids=["check-url-mismatch", "marker-url-mismatch"],
)
def test_materialization_marker_requires_matching_actions_run_identity(
    details_url: str, replacement_run_url: str
) -> None:
    """A marker cannot use a run ID when either bound Actions URL disagrees."""
    rollup = [
        {
            "__typename": "CheckRun",
            "name": "coverage-gate",
            "status": "completed",
            "conclusion": "cancelled",
            "workflowId": "93001",
            "startedAt": "2026-09-02T05:57:24Z",
            "detailsUrl": "https://github.com/ll7/robot_sf_ll7/actions/runs/91001/job/92001",
        },
        {
            "__typename": "CheckRun",
            "name": "coverage-gate",
            "status": "completed",
            "conclusion": "success",
            "workflowId": "93001",
            "startedAt": "2026-09-02T05:57:16Z",
            "detailsUrl": details_url,
            "__replacement_materialization": {
                "replacement_run_id": 91002,
                "replacement_run_url": replacement_run_url,
                "workflow_id": "93001",
                "check_status": "completed",
                "check_conclusion": "success",
            },
        },
    ]

    effective, superseded, _ = _latest_check_runs_with_evidence(rollup)

    assert len(effective) == 2
    assert superseded == 0
    assert [check["conclusion"] for check in effective] == ["cancelled", "success"]


def test_fetch_exact_commit_ci_status_keeps_lone_cancellation_as_failure() -> None:
    """Workflow metadata must not hide a cancellation without a newer exact-SHA run."""
    fetch_check_runs = MagicMock(
        return_value={
            "check_runs": [
                {
                    "name": "coverage-gate",
                    "status": "completed",
                    "conclusion": "cancelled",
                    "head_sha": "merge123",
                    "started_at": "2026-09-02T05:57:24Z",
                    "completed_at": "2026-09-02T06:05:23Z",
                    "details_url": (
                        "https://github.com/ll7/robot_sf_ll7/actions/runs/91001/job/92001"
                    ),
                }
            ]
        }
    )
    fetch_workflow_runs = MagicMock(
        return_value={
            "total_count": 1,
            "workflow_runs": [
                {
                    "id": 91001,
                    "workflow_id": 93001,
                    "status": "completed",
                    "conclusion": "cancelled",
                    "head_sha": "merge123",
                    "created_at": "2026-09-02T05:57:16Z",
                    "run_started_at": "2026-09-02T05:57:16Z",
                },
            ],
        }
    )

    with patch(
        "scripts.dev.check_pr_ci_status._rest_api_get",
        return_value={"workflow_id": 93001},
    ):
        result = fetch_exact_commit_ci_status(
            "merge123",
            pr_number="42",
            fetch_check_runs=fetch_check_runs,
            fetch_workflow_runs=fetch_workflow_runs,
            fetch_pr_metadata=MagicMock(return_value=_merged_pr_metadata()),
        )

    assert result["checks"]["overall"] == "failure"  # type: ignore[index]
    assert result["checks"]["superseded"] == 0  # type: ignore[index]
    assert "replacement_materialization" not in result["checks"]  # type: ignore[index]
    fetch_workflow_runs.assert_called_once_with("merge123")


def test_fetch_exact_commit_ci_status_rejects_mismatched_check_run_sha() -> None:
    """A response containing another commit must never be treated as exact evidence."""
    result = fetch_exact_commit_ci_status(
        "merge123",
        pr_number="42",
        fetch_check_runs=MagicMock(
            return_value={
                "check_runs": [
                    {
                        "name": "ci",
                        "status": "completed",
                        "conclusion": "success",
                        "head_sha": "other456",
                    }
                ]
            }
        ),
        fetch_pr_metadata=MagicMock(return_value=_merged_pr_metadata()),
    )

    assert result["status"] == "error"
    assert "SHA mismatch" in result["error"]


def test_post_merge_success_ignores_terminal_pr_state() -> None:
    """Opt-in post-merge mode should poll the exact commit instead of the PR rollup."""
    fetch_status = MagicMock()
    fetch_commit_status = MagicMock(
        return_value={
            **_status("success", head_sha="merge123"),
            "state": "MERGED",
        }
    )

    result = watch_pr_ci_status(
        pr_number="42",
        post_merge_commit_sha="merge123",
        fetch_status=fetch_status,
        fetch_commit_status=fetch_commit_status,
    )

    assert result.final_status == "success"
    assert result.target_kind == "merge_commit"
    assert result.target_sha == "merge123"
    assert result.expected_head_sha == "merge123"
    fetch_status.assert_not_called()
    fetch_commit_status.assert_called_once_with("merge123", pr_number="42", changed_files_cache={})


def test_post_merge_mismatched_sha_fails_closed() -> None:
    """A post-merge response for another SHA must be an error, even if checks are pending."""
    result = watch_pr_ci_status(
        pr_number="42",
        post_merge_commit_sha="merge123",
        fetch_commit_status=MagicMock(
            return_value={
                **_status("pending", head_sha="other456"),
                "state": "MERGED",
            }
        ),
    )

    assert result.final_status == "error"
    assert "merge commit SHA" in result.error


def test_post_merge_missing_observed_sha_fails_closed() -> None:
    """A post-merge status without an observed SHA cannot establish exact identity."""
    result = watch_pr_ci_status(
        pr_number="42",
        post_merge_commit_sha="merge123",
        fetch_commit_status=MagicMock(
            return_value={
                "status": "ok",
                "state": "MERGED",
                "checks": {"overall": "success"},
            }
        ),
    )

    assert result.final_status == "error"
    assert "merge commit SHA" in result.error


def test_post_merge_pending_times_out_without_success() -> None:
    """An exact commit with no completed checks remains pending and fail-closed."""
    result = watch_pr_ci_status(
        pr_number="42",
        post_merge_commit_sha="merge123",
        budget_override_seconds=0,
        fetch_commit_status=MagicMock(
            return_value={
                **_status("pending", head_sha="merge123"),
                "state": "MERGED",
            }
        ),
        fetch_durations=MagicMock(return_value=[]),
    )

    assert result.final_status == "timeout"
    assert result.target_kind == "merge_commit"
    assert result.checks["overall"] == "pending"


def test_default_wait_budget_uses_stable_baseline() -> None:
    """The default budget should match the documented 920s baseline with 30% headroom."""
    assert wait_budget_seconds(DEFAULT_BASELINE_SECONDS, DEFAULT_MULTIPLIER) == 1196


def test_success_does_not_fetch_recent_runtime_samples() -> None:
    """Normal successful waits should avoid refreshing CI timing evidence."""
    fetch_durations = MagicMock(return_value=[1000])

    result = watch_pr_ci_status(
        pr_number="42",
        expected_head_sha="abc123",
        fetch_status=MagicMock(return_value=_status("success")),
        fetch_durations=fetch_durations,
    )

    assert result.final_status == "success"
    assert result.drift_sample is None
    fetch_durations.assert_not_called()


def test_failure_returns_without_drift_sampling() -> None:
    """Failed CI is a terminal state, not runtime drift evidence."""
    fetch_durations = MagicMock(return_value=[1000])

    result = watch_pr_ci_status(
        pr_number="42",
        fetch_status=MagicMock(return_value=_status("failure")),
        fetch_durations=fetch_durations,
    )

    assert result.final_status == "failure"
    fetch_durations.assert_not_called()


def test_stale_head_sha_returns_error() -> None:
    """A branch update while waiting should invalidate the monitor result."""
    result = watch_pr_ci_status(
        pr_number="42",
        expected_head_sha="expected",
        fetch_status=MagicMock(return_value=_status("pending", head_sha="new-head")),
        fetch_durations=MagicMock(return_value=[1000]),
    )

    assert result.final_status == "error"
    assert "head SHA changed" in result.error


def test_pending_after_budget_collects_drift_sample() -> None:
    """Runtime sampling should happen only after the stable wait budget is exhausted."""
    fetch_durations = MagicMock(return_value=[800, 1000, 1200])

    result = watch_pr_ci_status(
        pr_number="42",
        baseline_seconds=0,
        poll_interval_seconds=1,
        fetch_status=MagicMock(return_value=_status("pending")),
        fetch_durations=fetch_durations,
    )

    assert result.final_status == "timeout"
    assert result.drift_sample is not None
    assert result.drift_sample.sample_count == 3
    assert result.drift_sample.median_seconds == 1000
    assert result.drift_sample.recommended_budget_seconds == 1300
    fetch_durations.assert_called_once()


def test_pending_after_budget_detects_setup_starvation() -> None:
    """Timeout with setup starvation emits an explicit runner starvation error."""
    status = _status("pending")
    status["checks"]["setup_starvation"] = True  # type: ignore[index]
    status["checks"]["pending_reason"] = "setup_starvation"  # type: ignore[index]

    result = watch_pr_ci_status(
        pr_number="42",
        baseline_seconds=0,
        poll_interval_seconds=1,
        fetch_status=MagicMock(return_value=status),
        fetch_durations=MagicMock(return_value=[1000]),
    )

    assert result.final_status == "timeout"
    assert "CI setup starvation detected on hosted runner" in result.error
    human = format_human(result)
    assert "pending_reason: setup_starvation" in human
    assert "setup_starvation: detected on hosted runner" in human


def test_once_returns_pending_without_sleep_or_drift_sampling() -> None:
    """One-shot mode should snapshot current status without waiting silently."""
    fetch_durations = MagicMock(return_value=[1000])
    sleep = MagicMock()

    result = watch_pr_ci_status(
        pr_number="42",
        fetch_status=MagicMock(return_value=_status("pending")),
        fetch_durations=fetch_durations,
        sleep=sleep,
        once=True,
    )

    assert result.final_status == "pending"
    assert result.drift_sample is None
    fetch_durations.assert_not_called()
    sleep.assert_not_called()


def test_once_on_partial_bot_only_rollup_is_pending(monkeypatch: pytest.MonkeyPatch) -> None:
    """Issue #9174: watch --once must not report success on a bot-only rollup."""
    payload = {
        "number": 9174,
        "title": "partial rollup",
        "state": "OPEN",
        "mergeable": "UNKNOWN",
        "headRefName": "partial-rollup",
        "headRefOid": "a6640d7141e8f7c3b2a5d9049f1c6e3a8b7d5f2e",
        "statusCheckRollup": [
            {"name": "CodeRabbit", "status": "completed", "conclusion": "success"},
            {"name": "route-coderabbit", "status": "completed", "conclusion": "success"},
        ],
        "reviews": [],
    }
    monkeypatch.setattr(
        "scripts.dev.check_pr_ci_status._gh",
        MagicMock(return_value=MagicMock(returncode=0, stdout=json.dumps(payload), stderr="")),
    )

    result = watch_pr_ci_status(
        pr_number="9174",
        once=True,
        fetch_status=ci_status._fetch_ci_status,
    )

    assert result.final_status == "pending"
    assert result.checks["required_checks"]["reason"] == "required_checks_absent"
    assert "fast-feedback" in result.checks["required_checks"]["missing"]


def test_once_on_complete_docs_only_scope_reports_success(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The long-running watcher shares the docs-only success disposition with the checker."""
    payload = {
        "number": 9198,
        "title": "docs-only monitor",
        "state": "OPEN",
        "mergeable": "UNKNOWN",
        "headRefName": "docs-only",
        "headRefOid": "a6640d7141e8f7c3b2a5d9049f1c6e3a8b7d5f2e",
        "statusCheckRollup": [
            {"name": "CodeRabbit", "status": "completed", "conclusion": "success"},
        ],
        "reviews": [],
    }
    monkeypatch.setattr(
        ci_status,
        "_gh",
        MagicMock(return_value=MagicMock(returncode=0, stdout=json.dumps(payload), stderr="")),
    )
    monkeypatch.setattr(
        ci_status,
        "_fetch_pr_changed_files",
        lambda *args, **kwargs: ([UNREAD_DOC, UNREAD_DOC_2], None),
    )

    result = watch_pr_ci_status(
        pr_number="9198",
        once=True,
        fetch_status=ci_status._fetch_ci_status,
    )

    assert result.final_status == "success"
    assert result.checks["success_reason"] == "ci_not_required_docs_only"
    assert result.checks["docs_only"]["reason"] == "ci_not_required_docs_only"
    assert "disposition: ci_not_required_docs_only" in format_human(result)


def test_progress_json_is_emitted_to_stream() -> None:
    """Long waits can emit compact progress evidence without poll-only silence."""
    now = iter([0.0, 0.0, 1.0, 1.0])
    stream = MagicMock()

    result = watch_pr_ci_status(
        pr_number="42",
        baseline_seconds=0,
        fetch_status=MagicMock(return_value=_status("pending")),
        fetch_durations=MagicMock(return_value=[]),
        monotonic=lambda: next(now),
        sleep=MagicMock(),
        emit_progress_json_every=1,
        progress_stream=stream,
    )

    assert result.final_status == "timeout"
    assert stream.write.call_count > 0
    written = "".join(str(call.args[0]) for call in stream.write.call_args_list)
    assert "pr_ci_watch_progress.v1" in written
    assert '"status": "pending"' in written


def test_fetch_recent_successful_ci_durations_parses_gh_run_list() -> None:
    """The drift sampler should use run-list timestamps without inspecting every run."""
    payload = json.dumps(
        [
            {
                "databaseId": 1,
                "displayTitle": "ok",
                "status": "completed",
                "conclusion": "success",
                "createdAt": "2026-06-01T00:00:00Z",
                "updatedAt": "2026-06-01T00:10:00Z",
            },
            {
                "databaseId": 2,
                "displayTitle": "failed",
                "status": "completed",
                "conclusion": "failure",
                "createdAt": "2026-06-01T00:00:00Z",
                "updatedAt": "2026-06-01T00:20:00Z",
            },
        ]
    )
    with patch("scripts.dev.watch_pr_ci_status._gh") as mock_gh:
        mock_gh.return_value = MagicMock(returncode=0, stdout=payload, stderr="")

        durations = fetch_recent_successful_ci_durations(workflow="CI", limit=2)

    assert durations == [600]


def test_main_returns_timeout_exit_code(capsys: pytest.CaptureFixture[str]) -> None:
    """CLI should map pending-over-budget to exit 2."""
    with patch("scripts.dev.watch_pr_ci_status._fetch_ci_status") as fetch_status:
        fetch_status.return_value = _status("pending")
        with patch(
            "scripts.dev.watch_pr_ci_status.fetch_recent_successful_ci_durations"
        ) as samples:
            samples.return_value = [1000]
            rc = main(["42", "--baseline-seconds", "0", "--json"])

    assert rc == 2
    payload = json.loads(capsys.readouterr().out)
    assert payload["final_status"] == "timeout"


def test_main_once_pending_returns_timeout_exit_code(capsys: pytest.CaptureFixture[str]) -> None:
    """CLI one-shot pending status should return exit 2 with parseable JSON."""
    with patch("scripts.dev.watch_pr_ci_status._fetch_ci_status") as fetch_status:
        fetch_status.return_value = _status("pending")
        rc = main(["42", "--once", "--json"])

    assert rc == 2
    payload = json.loads(capsys.readouterr().out)
    assert payload["final_status"] == "pending"


def test_main_post_merge_success_returns_exact_target(capsys: pytest.CaptureFixture[str]) -> None:
    """The CLI should expose the exact merge target in machine-readable output."""
    with patch("scripts.dev.watch_pr_ci_status.fetch_exact_commit_ci_status") as fetch_status:
        fetch_status.return_value = {
            **_status("success", head_sha="merge123"),
            "state": "MERGED",
        }
        rc = main(["42", "--post-merge-commit-sha", "merge123", "--json"])

    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["final_status"] == "success"
    assert payload["target_kind"] == "merge_commit"
    assert payload["target_sha"] == "merge123"


def test_parse_timestamp_accepts_any_and_returns_none_for_invalid() -> None:
    """_parse_timestamp should handle Any input gracefully."""
    assert _parse_timestamp(None) is None
    assert _parse_timestamp("") is None
    assert _parse_timestamp(42) is None
    assert _parse_timestamp("not-a-timestamp") is None
    assert _parse_timestamp("2026-06-01T00:00:00Z") is not None


def test_duration_seconds_handles_timezone_mismatch() -> None:
    """_duration_seconds should return None on tz-aware/naive TypeError."""
    result = _duration_seconds("2026-06-01T00:00:00+00:00", "2026-06-01T00:10:00")
    assert result is None


def test_terminal_state_returns_immediate_error() -> None:
    """CLOSED/MERGED PR state should return error without polling."""
    fetch_status = MagicMock(
        return_value={
            "status": "ok",
            "state": "CLOSED",
            "pr": 42,
            "head_sha": "abc123",
            "checks": {},
        }
    )
    result = watch_pr_ci_status(
        pr_number="42",
        fetch_status=fetch_status,
        fetch_durations=MagicMock(),
    )
    assert result.final_status == "error"
    assert "CLOSED" in result.error or "closed" in result.error


def test_main_valueerror_on_invalid_args(capsys: pytest.CaptureFixture[str]) -> None:
    """main should catch ValueError for invalid --multiplier."""
    rc = main(["42", "--multiplier", "-1"])
    assert rc == 1
    captured = capsys.readouterr()
    assert "ERROR" in captured.err
    assert "multiplier" in captured.err


def test_poll_interval_alias_sets_same_dest() -> None:
    """--poll-interval should write to poll_interval_seconds like --poll-interval-seconds."""
    from scripts.dev.watch_pr_ci_status import _parse_args

    args_alias = _parse_args(["42", "--poll-interval", "45"])
    args_long = _parse_args(["42", "--poll-interval-seconds", "45"])
    assert args_alias.poll_interval_seconds == 45
    assert args_long.poll_interval_seconds == 45
    assert args_alias.poll_interval_seconds == args_long.poll_interval_seconds


def test_budget_seconds_override_sets_budget_overridden() -> None:
    """--budget-seconds should bypass the baseline*multiplier computation."""
    result = watch_pr_ci_status(
        pr_number="42",
        budget_override_seconds=300,
        baseline_seconds=920,
        multiplier=1.3,
        fetch_status=MagicMock(return_value=_status("success")),
        fetch_durations=MagicMock(return_value=[1000]),
    )
    assert result.budget_seconds == 300
    assert result.budget_overridden is True
    assert result.baseline_seconds == 920
    assert result.multiplier == 1.3


def test_budget_seconds_zero_causes_immediate_timeout() -> None:
    """--budget-seconds 0 should exhaust budget on first poll and return timeout."""
    result = watch_pr_ci_status(
        pr_number="42",
        budget_override_seconds=0,
        baseline_seconds=920,
        multiplier=1.3,
        fetch_status=MagicMock(return_value=_status("pending")),
        fetch_durations=MagicMock(return_value=[800]),
    )
    assert result.final_status == "timeout"
    assert result.budget_seconds == 0
    assert result.budget_overridden is True


def test_budget_overridden_false_by_default() -> None:
    """When --budget-seconds is not set, budget_overridden should be False."""
    result = watch_pr_ci_status(
        pr_number="42",
        baseline_seconds=920,
        multiplier=1.3,
        fetch_status=MagicMock(return_value=_status("success")),
        fetch_durations=MagicMock(return_value=[1000]),
    )
    assert result.budget_overridden is False
    assert result.budget_seconds == 1196


def test_main_budget_seconds_cli_flag(capsys: pytest.CaptureFixture[str]) -> None:
    """CLI --budget-seconds should pass through to watch result."""
    with patch("scripts.dev.watch_pr_ci_status._fetch_ci_status") as fetch_status:
        fetch_status.return_value = _status("success")
        rc = main(["42", "--budget-seconds", "500", "--json"])

    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["budget_seconds"] == 500
    assert payload["budget_overridden"] is True


def test_main_poll_interval_alias_cli_flag(capsys: pytest.CaptureFixture[str]) -> None:
    """CLI --poll-interval should be accepted alongside --poll-interval-seconds."""
    with patch("scripts.dev.watch_pr_ci_status._fetch_ci_status") as fetch_status:
        fetch_status.return_value = _status("success")
        rc = main(["42", "--poll-interval", "90", "--json"])

    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["poll_interval_seconds"] == 90


def test_help_includes_expected_head_sha_example(capsys: pytest.CaptureFixture[str]) -> None:
    """--help should contain the SHA-guarded long-poll example."""
    from scripts.dev.watch_pr_ci_status import _parse_args

    with pytest.raises(SystemExit):
        _parse_args(["--help"])

    captured = capsys.readouterr()
    assert "--expected-head-sha" in captured.out
    assert "uv run python scripts/dev/watch_pr_ci_status.py" in captured.out
    assert "--json" in captured.out
    assert "long-poll" in captured.out.lower() or "long poll" in captured.out.lower()
    assert "--post-merge-commit-sha" in captured.out


def test_repo_root_on_sys_path() -> None:
    """The script should insert the repo root into sys.path before importing check_pr_ci_status."""
    from pathlib import Path

    from scripts.dev.watch_pr_ci_status import _REPO_ROOT

    repo_root = str(Path(__file__).resolve().parent.parent.parent)
    assert _REPO_ROOT == repo_root
    assert _REPO_ROOT in sys.path


def test_direct_invocation_help_succeeds() -> None:
    """python scripts/dev/watch_pr_ci_status.py --help should succeed without PYTHONPATH."""
    import os
    import subprocess
    import sys as _sys

    script = str(
        Path(__file__).resolve().parent.parent.parent / "scripts" / "dev" / "watch_pr_ci_status.py"
    )
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    result = subprocess.run(
        [_sys.executable, script, "--help"],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
        env=env,
    )
    assert result.returncode == 0, f"stdout: {result.stdout}\nstderr: {result.stderr}"
    assert "--expected-head-sha" in result.stdout


def test_direct_invocation_import_without_pythonpath() -> None:
    """The module should be importable when the repo root is not explicitly on PYTHONPATH."""
    import importlib
    import sys as _sys

    repo_root = str(Path(__file__).resolve().parent.parent.parent)
    paths_to_remove = [p for p in _sys.path if p == repo_root]
    for p in paths_to_remove:
        _sys.path.remove(p)

    package = importlib.import_module("scripts.dev")
    saved_modules = {}
    saved_package_attrs = {}
    for name in ("scripts.dev.watch_pr_ci_status", "scripts.dev.check_pr_ci_status"):
        short_name = name.rsplit(".", maxsplit=1)[-1]
        if hasattr(package, short_name):
            saved_package_attrs[short_name] = getattr(package, short_name)
        if name in _sys.modules:
            saved_modules[name] = _sys.modules.pop(name)

    try:
        mod = importlib.import_module("scripts.dev.watch_pr_ci_status")
        assert hasattr(mod, "_REPO_ROOT")
        assert mod._REPO_ROOT == repo_root
    finally:
        _sys.modules.update(saved_modules)
        for name, module in saved_package_attrs.items():
            setattr(package, name, module)
        for p in paths_to_remove:
            if p not in _sys.path:
                _sys.path.insert(0, p)
