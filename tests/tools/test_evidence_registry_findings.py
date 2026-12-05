"""Report-only finding mode exercised through the evidence registry entry point."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest
import yaml

from scripts.tools.lint_evidence_registry import main

RECORD_DIR = Path("docs/context/findings")
SOURCE = "https://github.com/ll7/robot_sf_ll7/issues/123"
PREREGISTRATION = {
    "state": "prospective",
    "recorded_at": "2026-01-01T10:00:00Z",
    "predicted_outcome": "The treatment increases the measurement.",
    "decisive_test": "Compare the paired measurements.",
    "planned_n": 12,
    "interval": "Paired 95% interval.",
}


def _git(repo: Path, *args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=repo, text=True).strip()


def _commit(repo: Path, message: str) -> str:
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", message)
    return _git(repo, "rev-parse", "HEAD")


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """Create a small repository with one bound path and one probe."""
    _git(tmp_path, "init", "-q", "--initial-branch=main")
    _git(tmp_path, "config", "user.email", "test@example.invalid")
    _git(tmp_path, "config", "user.name", "Registry fixture")
    (tmp_path / "plant.py").write_text("value = 1\n", encoding="utf-8")
    (tmp_path / "probe.py").write_text("from plant import value\nprint(value)\n", encoding="utf-8")
    _commit(tmp_path, "plant")
    (tmp_path / RECORD_DIR).mkdir(parents=True)
    return tmp_path


def _write(repo: Path, name: str, *events: dict, **overrides) -> Path:
    record = {
        "schema_version": "evidence_registry_finding.v1",
        "id": name,
        "statement": "The fixture produces a measurable effect.",
        "created": "2026-01-01",
        "code": {
            "commit": _git(repo, "rev-list", "--max-parents=0", "HEAD"),
            "paths": ["plant.py"],
        },
        "sources": [SOURCE],
        "evidence_tier": "development",
        "experiment": "paired-fixture",
        "what_would_change_our_mind": "A matched fixture produces a different result.",
        "preregistration": {"state": "historical"},
        **overrides,
    }
    path = repo / RECORD_DIR / f"{name}.yaml"
    path.write_text(yaml.safe_dump_all([record, *events], sort_keys=False), encoding="utf-8")
    return path


def _result() -> dict:
    return {
        "event": "result",
        "date": "2026-01-02",
        "started": None,
        "summary": "All matched rows agreed.",
        "data": {"pointer": SOURCE, "sha256": "a" * 64},
        "analysis": {"script": None, "pr": None},
        "n": 12,
        "interval": None,
        "uncertainty": "Descriptive exact match.",
    }


def _transition(before: str, after: str, **fields) -> dict:
    return {
        "event": "transition",
        "date": "2026-01-03",
        "from": before,
        "to": after,
        "evidence": SOURCE,
        "reviewer": "independent-reviewer",
        **fields,
    }


def _prospective_result() -> dict:
    return {
        **_result(),
        "started": "2026-01-01T11:00:00Z",
        "analysis": {"script": "probe.py", "pr": "https://github.com/ll7/robot_sf_ll7/pull/42"},
        "interval": "Inapplicable because the result is a deterministic comparison.",
    }


def _report(repo: Path, capsys: pytest.CaptureFixture[str], *args: str) -> dict:
    assert (
        main(
            [
                "--repo-root",
                str(repo),
                "--list-findings",
                "--as-of",
                "2026-02-01",
                *args,
            ]
        )
        == 0
    )
    return json.loads(capsys.readouterr().out)


def test_reports_bound_history_on_main_even_after_revert(
    repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A reverted change stays visible and a working branch edit is ignored."""
    _write(repo, "active")
    _write(
        repo, "untouched", code={"commit": _git(repo, "rev-parse", "HEAD"), "paths": ["probe.py"]}
    )
    _commit(repo, "register claims")
    (repo / "plant.py").write_text("value = 2\n", encoding="utf-8")
    change = _commit(repo, "change plant")
    _git(repo, "revert", "--no-edit", change)
    revert = _git(repo, "rev-parse", "HEAD")
    (repo / "unrelated.txt").touch()
    _commit(repo, "unrelated main change")
    _git(repo, "update-ref", "refs/remotes/origin/main", "HEAD")
    (repo / "probe.py").write_text("print('branch only')\n", encoding="utf-8")
    report = _report(repo, capsys, "--staleness", "possibly-stale")
    assert [row["id"] for row in report["findings"]] == ["active"]
    assert report["findings"][0]["changing_commits"] == [revert, change]
    assert report["burden"]["path_records_examined"] == 2


def test_reports_review_deadline_and_supersession(
    repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The current review status comes from the append-only transition history."""
    _write(
        repo,
        "supported",
        _result(),
        _transition("hypothesis", "supported", recheck_due="2026-01-31"),
    )
    _write(repo, "old", _transition("hypothesis", "superseded-by:supported"))
    _git(repo, "update-ref", "refs/remotes/origin/main", _commit(repo, "register claims"))
    report = _report(repo, capsys)
    rows = {row["id"]: row for row in report["findings"]}
    assert rows["old"]["staleness"] == "superseded"
    assert rows["supported"]["staleness"] == "possibly-stale"
    assert rows["supported"]["reasons"] == ["review-overdue"]
    assert _report(repo, capsys, "--status", "supported")["findings"] == [rows["supported"]]


def test_reports_rewritten_or_removed_records_and_invalid_transitions(
    repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Only new documents may extend a published finding."""
    removed = _write(repo, "removed")
    _write(repo, "rewritten")
    _write(repo, "appended")
    _git(repo, "update-ref", "refs/remotes/origin/main", _commit(repo, "register claims"))
    removed.unlink()
    _write(repo, "rewritten", statement="A different claim.")
    _write(repo, "appended", _result())
    _write(repo, "invalid", _transition("hypothesis", "supported", recheck_due="2026-03-01"))
    report = _report(repo, capsys)
    assert {(item["id"], item["code"]) for item in report["diagnostics"]} == {
        ("removed", "record-removed"),
        ("rewritten", "history-rewritten"),
        ("invalid", "invalid-record"),
    }
    assert [row["id"] for row in report["findings"]] == ["appended"]


def test_reports_rewrites_and_deletions_already_published_on_main(
    repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The scheduled command audits past main snapshots after the file has disappeared."""
    record = _write(repo, "published")
    _write(repo, "valid")
    _commit(repo, "register claims")
    _write(repo, "published", _result())
    _write(repo, "valid", _result())
    _commit(repo, "append valid results")
    _write(repo, "published")
    rewrite = _commit(repo, "rewrite published history by dropping a result")
    record.unlink()
    deletion = _commit(repo, "delete a published finding")
    _git(repo, "update-ref", "refs/remotes/origin/main", deletion)

    report = _report(repo, capsys)
    assert report["report_only"] is True
    assert [row["id"] for row in report["findings"]] == ["valid"]
    diagnostics = {(item["id"], item["code"]): item["message"] for item in report["diagnostics"]}
    assert rewrite in diagnostics["published", "history-rewritten"]
    assert deletion in diagnostics["published", "record-removed"]
    assert len(report["diagnostics"]) == 2


def test_probe_runs_only_on_request_at_the_main_snapshot(
    repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A matching probe overrides path churn and a changed result raises staleness."""
    _write(repo, "probed", probe={"script": "probe.py", "expected": "1"})
    _commit(repo, "register claim")
    (repo / "plant.py").write_text("value = 1  # refactor\n", encoding="utf-8")
    _git(repo, "update-ref", "refs/remotes/origin/main", _commit(repo, "same behavior"))
    assert _report(repo, capsys)["findings"][0]["staleness"] == "possibly-stale"
    matching = _report(repo, capsys, "--run-probes")["findings"][0]
    assert (matching["staleness"], matching["probe"]) == ("fresh", "matched")
    (repo / "plant.py").write_text("value = 2\n", encoding="utf-8")
    dirty = _report(repo, capsys, "--run-probes")["findings"][0]
    assert dirty["probe"] == "unavailable"
    _git(repo, "update-ref", "refs/remotes/origin/main", _commit(repo, "different behavior"))
    changed = _report(repo, capsys, "--run-probes")["findings"][0]
    assert (changed["staleness"], changed["reasons"]) == ("possibly-stale", ["probe-changed"])


def test_informational_probe_cannot_clear_a_campaign_path_change(
    repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A matching runtime probe leaves a change to the unmeasured campaign visible."""
    campaign = repo / "campaign.py"
    campaign.write_text("outcome = 1\n", encoding="utf-8")
    pilot = _commit(repo, "record the pilot campaign code")
    _write(
        repo,
        "pilot",
        code={"commit": pilot, "paths": ["plant.py", "campaign.py"]},
        probe={"script": "probe.py", "expected": "1", "informational": True},
    )
    _commit(repo, "register the pilot")
    campaign.write_text("outcome = 2\n", encoding="utf-8")
    change = _commit(repo, "change only the campaign outcome")
    _git(repo, "update-ref", "refs/remotes/origin/main", change)

    row = _report(repo, capsys, "--run-probes")["findings"][0]
    assert row["probe"] == "matched"
    assert row["changing_commits"] == [change]
    assert row["staleness"] == "possibly-stale"
    assert row["reasons"] == ["bound-paths-changed"]


def test_reports_only_first_parent_commit_ids_for_a_path_changing_merge(
    repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A merge that takes a topic's path change contributes one full commit ID."""
    _git(repo, "checkout", "-b", "topic")
    (repo / "plant.py").write_text("value = 2\n", encoding="utf-8")
    _commit(repo, "change bound path on topic")
    _git(repo, "checkout", "main")
    _git(repo, "merge", "--no-ff", "-m", "merge topic", "topic")
    merge = _git(repo, "rev-parse", "HEAD")
    (repo / "plant.py").write_text("value = 3\n", encoding="utf-8")
    change = _commit(repo, "change bound path on main")
    _git(repo, "update-ref", "refs/remotes/origin/main", change)
    _write(repo, "active")

    row = _report(repo, capsys)["findings"][0]
    assert row["changing_commits"] == [change, merge]


def test_reports_changes_since_the_release_fork(
    repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """An off-main producer uses the shared fork and reports main-side commits."""
    fork = _git(repo, "rev-parse", "HEAD")
    (repo / "plant.py").write_text("value = 7\n", encoding="utf-8")
    release = _commit(repo, "release-only edit")
    _git(repo, "checkout", "--detach", fork)
    (repo / "plant.py").write_text("value = 2\n", encoding="utf-8")
    main_change = _commit(repo, "main-only edit")
    _git(repo, "update-ref", "refs/remotes/origin/main", main_change)
    _write(repo, "release", code={"commit": release, "paths": ["plant.py"]})
    row = _report(repo, capsys)["findings"][0]
    assert row["comparison_base"] == fork
    assert row["changing_commits"] == [main_change]
    assert row["staleness"] == "possibly-stale"
    assert "bound-paths-diverged" in row["reasons"]


def test_reports_divergence_from_a_bound_commit_merged_as_second_parent(
    repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Main keeps its own bound file even though the study commit becomes an ancestor."""
    _git(repo, "checkout", "-b", "study")
    (repo / "plant.py").write_text("value = 2\n", encoding="utf-8")
    study = _commit(repo, "study uses a different plant")
    _git(repo, "checkout", "main")
    _git(repo, "merge", "--no-ff", "-s", "ours", "-m", "keep main plant", "study")
    _git(repo, "update-ref", "refs/remotes/origin/main", "HEAD")
    _write(repo, "studied", code={"commit": study, "paths": ["plant.py"]})

    row = _report(repo, capsys)["findings"][0]
    assert row["comparison_base"] == study
    assert row["changing_commits"] == []
    assert row["staleness"] == "possibly-stale"
    assert row["reasons"] == ["bound-paths-diverged"]


def test_rejects_late_preregistration(repo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """A result begun before the declaration cannot support a prospective finding."""
    _git(repo, "update-ref", "refs/remotes/origin/main", "HEAD")
    result = _prospective_result()
    _write(
        repo, "late", {**result, "started": "2026-01-01T09:00:00Z"}, preregistration=PREREGISTRATION
    )
    _write(repo, "timely", result, preregistration=PREREGISTRATION)
    report = _report(repo, capsys)
    assert [row["id"] for row in report["findings"]] == ["timely"]
    assert report["diagnostics"][0]["id"] == "late"
    assert "must start after" in report["diagnostics"][0]["message"]


def test_rejects_prospective_result_without_interval_or_reason(
    repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Prerecorded interval plans cannot substitute for interval text in the result."""
    _git(repo, "update-ref", "refs/remotes/origin/main", "HEAD")
    result = _prospective_result()
    review = _transition("hypothesis", "supported", recheck_due="2026-03-01")
    _write(repo, "historical", _result(), review)
    _write(repo, "explained", result, review, preregistration=PREREGISTRATION)
    _write(repo, "missing", {**result, "interval": None}, review, preregistration=PREREGISTRATION)

    report = _report(repo, capsys)
    assert [(row["id"], row["status"]) for row in report["findings"]] == [
        ("explained", "supported"),
        ("historical", "supported"),
    ]
    (diagnostic,) = report["diagnostics"]
    assert (diagnostic["id"], diagnostic["code"]) == ("missing", "invalid-record")
    assert "interval or a reason" in diagnostic["message"]
