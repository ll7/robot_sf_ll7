"""Report lifecycle and freshness of research findings in the evidence registry."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from collections import Counter
from datetime import UTC, date, datetime
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING, Any

import yaml
from jsonschema import Draft202012Validator

if TYPE_CHECKING:
    from argparse import ArgumentParser, Namespace

    from jsonschema.protocols import Validator

RECORDS = Path("docs/context/findings")
SCHEMA = Path(__file__).resolve().parents[2] / RECORDS / "finding.schema.json"
MAIN = "refs/remotes/origin/main"
PROBE_TIMEOUT_SECONDS = 10
PROBE_TOKEN = re.compile(r"[A-Za-z0-9_.-]{1,80}")


def _git(repo: Path, *args: str) -> str:
    """Read Git with literal pathspecs and suppress raw Git errors."""
    return subprocess.check_output(
        ["git", "--literal-pathspecs", *args], cwd=repo, stderr=subprocess.DEVNULL, text=True
    )


def _read_record(path: Path, text: str, validator: Validator) -> list[dict]:
    """Check individual documents and bind the filename to the immutable ID."""
    documents = list(yaml.safe_load_all(text))
    if not documents or not isinstance(documents[0], dict) or documents[0].get("id") != path.stem:
        raise ValueError("the first document must have an ID matching the filename")
    for number, document in enumerate(documents, start=1):
        kind = document.get("event") if isinstance(document, dict) else None
        if number == 1:
            kind = "finding"
        if kind not in ("finding", "result", "transition", "recheck") or (
            number > 1 and kind == "finding"
        ):
            raise ValueError(f"document {number} requires a result, transition or recheck event")
        error = next(
            iter(validator.evolve(schema={"$ref": f"#/$defs/{kind}"}).iter_errors(document)), None
        )
        if error is not None:
            field = ".".join(map(str, error.absolute_path)) or "document"
            raise ValueError(f"document {number}, {field}: {error.validator} constraint failed")
    return documents


def _validate_result(record: dict, result: dict) -> None:
    """Require a prospective run to follow registration and identify its data."""
    data = result["data"]
    if (
        data["pointer"].startswith("nas-manifest:")
        and data["pointer"].split(":")[1] != data["sha256"]
    ):
        raise ValueError("the NAS manifest pointer and SHA-256 must agree")
    prereg = record["preregistration"]
    if prereg["state"] == "historical":
        return
    if not result["started"] or (
        datetime.fromisoformat(prereg["recorded_at"]) >= datetime.fromisoformat(result["started"])
    ):
        raise ValueError("the experiment must start after its preregistration timestamp")
    if (
        datetime.fromisoformat(result["started"]).astimezone(UTC).date().isoformat()
        > result["date"]
    ):
        raise ValueError("the result date must be on or after the experiment start date (UTC)")
    if data["sha256"] is None or result["n"] is None or None in result["analysis"].values():
        raise ValueError(
            "a prospective result requires a digest, sample count, analysis script and PR"
        )
    if result["interval"] is None:
        raise ValueError("a prospective result requires an interval or a reason it is inapplicable")


def _lifecycle(documents: list[dict]) -> tuple[str, str | None]:
    """Replay the dated events and return the effective status and review deadline."""
    record, *events = documents
    status, due = "hypothesis", None
    previous_date = record["created"]
    has_result = False
    for event in events:
        event_date = event["date"]
        if event_date < previous_date or status.startswith("superseded-by:"):
            raise ValueError("history must be chronological and end at supersession")
        previous_date = event_date
        if event.get("recheck_due", event_date) < event_date:
            raise ValueError("the recheck date precedes its review")
        match event["event"]:
            case "result":
                _validate_result(record, event)
                has_result = True
            case "transition":
                if event["from"] != status or event["to"] == status:
                    raise ValueError("the transition must change the current status")
                status, due = event["to"], event.get("recheck_due")
                if status in {"supported", "refuted"} and not has_result:
                    raise ValueError("the review requires a preceding result")
            case "recheck":
                if status != "supported":
                    raise ValueError("only a supported finding can append a recheck")
                due = event["recheck_due"]
    return status, due


def _report_diagnostic(diagnostics: list[dict], record_id: str, code: str, message: str) -> None:
    """Record an advisory without echoing raw input or Git diagnostics."""
    diagnostics.append({"id": record_id, "code": code, "message": message})


def _report_worktree_history_issue(
    diagnostics: list[dict], path: Path, code: str, message: str
) -> None:
    """Report a local violation when the published audit has no matching diagnostic."""
    if not any(item["id"] == path.stem and item["code"] == code for item in diagnostics):
        _report_diagnostic(diagnostics, path.stem, code, message)


def _published_findings(
    repo: Path, main: str, validator: Validator, diagnostics: list[dict]
) -> dict[Path, list[dict]]:
    """Audit the published first-parent timeline and retain each valid document prefix."""
    revisions = _git(
        repo,
        "log",
        "--first-parent",
        "--diff-merges=first-parent",
        "--no-patch",
        "--reverse",
        "--format=%H",
        main,
        "--",
        str(RECORDS),
    ).splitlines()
    accepted: dict[Path, list[dict]] = {}
    previous: dict[Path, str] = {}
    for revision in revisions:
        entries = _git(
            repo,
            "ls-tree",
            "-r",
            "-z",
            "--format=%(objectname)%x09%(path)",
            revision,
            "--",
            str(RECORDS),
        ).split("\0")
        snapshot = {}
        for entry in filter(None, entries):
            blob, filename = entry.split("\t", 1)
            path = Path(filename)
            if path.parent == RECORDS and path.suffix == ".yaml":
                snapshot[path] = blob
        for path in sorted(previous.keys() - snapshot.keys()):
            _report_diagnostic(
                diagnostics, path.stem, "record-removed", f"record removed in {revision}"
            )
        for path, blob in snapshot.items():
            if previous.get(path) == blob:
                continue
            try:
                documents = _read_record(path, _git(repo, "cat-file", "blob", blob), validator)
                _lifecycle(documents)
            except (ValueError, yaml.YAMLError, subprocess.CalledProcessError):
                _report_diagnostic(
                    diagnostics, path.stem, "invalid-record", f"invalid record in {revision}"
                )
                continue
            original = accepted.get(path, [])
            if documents[: len(original)] != original:
                _report_diagnostic(
                    diagnostics, path.stem, "history-rewritten", f"history rewritten in {revision}"
                )
                continue
            accepted[path] = documents
        previous = snapshot
    return accepted


def _load_findings(
    repo: Path, main: str | None, diagnostics: list[dict]
) -> dict[str, tuple[dict, str, str | None]]:
    """Read working-tree records and check the published history prefix."""
    schema = json.loads(SCHEMA.read_text(encoding="utf-8"))
    validator = Draft202012Validator(schema, format_checker=Draft202012Validator.FORMAT_CHECKER)
    try:
        published = _published_findings(repo, main, validator, diagnostics) if main else {}
    except (UnicodeError, subprocess.CalledProcessError):
        _report_diagnostic(
            diagnostics, "", "published-history-unavailable", "could not read published findings"
        )
        published = {}
    paths = {path.relative_to(repo) for path in (repo / RECORDS).glob("*.yaml")}
    findings = {}
    for path in sorted(published.keys() | paths):
        if path not in paths:
            _report_worktree_history_issue(
                diagnostics, path, "record-removed", "restore the published record"
            )
            continue
        try:
            if (repo / path).resolve() != repo / path:
                raise ValueError("finding files must be regular files")
            documents = _read_record(path, (repo / path).read_text(encoding="utf-8"), validator)
            status, due = _lifecycle(documents)
            original = published.get(path, [])
            if documents[: len(original)] != original:
                _report_worktree_history_issue(
                    diagnostics, path, "history-rewritten", "restore the published documents"
                )
                continue
        except ValueError as exc:
            _report_diagnostic(diagnostics, path.stem, "invalid-record", str(exc))
            continue
        except (OSError, yaml.YAMLError):
            _report_diagnostic(
                diagnostics, path.stem, "invalid-record", "could not read finding YAML"
            )
            continue
        if any(event.get("data", {}).get("sha256", True) is None for event in documents[1:]):
            _report_diagnostic(
                diagnostics,
                path.stem,
                "historical-digest-missing",
                "link the producer checksum when recovered",
            )
        findings[path.stem] = documents[0], status, due
    return findings


def _has_replacement(record_id: str, findings: dict[str, tuple[dict, str, str | None]]) -> bool:
    """Follow replacement IDs to a valid record, rejecting broken links and cycles."""
    seen: set[str] = set()
    while record_id in findings and record_id not in seen:
        seen.add(record_id)
        status = findings[record_id][1]
        if not status.startswith("superseded-by:"):
            return True
        record_id = status.split(":", 1)[1]
    return False


def _path_history(
    repo: Path,
    code: dict,
    main: str | None,
) -> tuple[str | None, list[str], str | None]:
    """Compare literal paths on main, retaining reverted changes and release forks."""
    if main is None:
        return None, [], "main-history-unavailable"
    bound, paths = code["commit"], code["paths"]
    try:
        if _git(repo, "rev-parse", "--verify", f"{bound}^{{commit}}").strip() != bound:
            return None, [], "bound-commit-unavailable"
    except subprocess.CalledProcessError:
        return None, [], "bound-commit-unavailable"
    try:
        bases = _git(repo, "merge-base", "--all", bound, main).splitlines()
        if len(bases) != 1:
            return None, [], "main-comparison-base-ambiguous"
        base = bases[0]
        existing = set(
            _git(repo, "ls-tree", "-r", "-t", "--name-only", "-z", bound, "--", *paths).split("\0")
        )
        if any(path not in existing for path in paths):
            return base, [], "bound-path-missing-at-commit"
        changes = _git(
            repo,
            "log",
            "--first-parent",
            "--diff-merges=first-parent",
            "--format=%H",
            "--no-patch",
            f"{base}..{main}",
            "--",
            *paths,
        ).splitlines()
        # A merge may keep main's version of the paths while making the study an ancestor.
        compare_endpoints = base != bound or (bound != main and not changes)
        if compare_endpoints and _git(repo, "diff", "--name-only", bound, main, "--", *paths):
            return base, changes, "bound-paths-diverged"
    except subprocess.CalledProcessError:
        return None, [], "bound-path-history-unavailable"
    return base, changes, None


def _trusted_probe_checkout(repo: Path, main: str | None) -> bool:
    """Limit opted-in code execution to a clean checkout at the reported main SHA."""
    try:
        return (
            main is not None
            and _git(repo, "rev-parse", "HEAD").strip() == main
            and not _git(repo, "status", "--porcelain", "--untracked-files=normal")
        )
    except subprocess.CalledProcessError:
        return False


def _run_probe(repo: Path, probe: dict, can_run: bool) -> str:
    """Compare a bounded deterministic probe token without treating failed execution as refutation."""
    script = repo / probe["script"]
    if not can_run or not script.is_file() or script.resolve() != script:
        return "unavailable"
    try:
        _git(repo, "ls-files", "--error-unmatch", "--", probe["script"])
        result = subprocess.run(
            [sys.executable, str(script)],
            cwd=repo,
            capture_output=True,
            text=True,
            check=False,
            timeout=PROBE_TIMEOUT_SECONDS,
        )
    except (OSError, UnicodeError, subprocess.SubprocessError):
        return "unavailable"
    token = result.stdout.strip()
    if result.returncode or not PROBE_TOKEN.fullmatch(token):
        return "unavailable"
    return "matched" if token == probe["expected"] else "changed"


def _freshness(
    repo: Path,
    record: dict,
    status: str,
    due: str | None,
    main: str | None,
    today: date,
    run_probes: bool,
    can_run_probes: bool,
) -> dict:
    """Combine the independent review clock with the probe or fallback Git signal."""
    row: dict[str, Any] = {
        "id": record["id"],
        "statement": record["statement"],
        "status": status,
        "evidence_tier": record["evidence_tier"],
        "bound_commit": record["code"]["commit"],
        "recheck_due": due,
        "staleness": "superseded",
        "comparison_base": None,
        "changing_commits": [],
        "reasons": [],
        "probe": "not-configured",
    }
    if status.startswith("superseded-by:"):
        return row
    base, changes, history_issue = _path_history(repo, record["code"], main)
    row["comparison_base"] = base
    row["changing_commits"] = changes
    reasons = row["reasons"]
    if due and date.fromisoformat(due) < today:
        reasons.append("review-overdue")
    if probe := record.get("probe"):
        row["probe"] = _run_probe(repo, probe, can_run_probes) if run_probes else "not-run"
    probe_signal = row["probe"] if probe and not probe.get("informational", False) else None
    if history_issue and (history_issue != "bound-paths-diverged" or probe_signal != "matched"):
        reasons.append(history_issue)
    if probe_signal == "changed":
        reasons.append("probe-changed")
    elif changes and probe_signal != "matched":
        reasons.append("bound-paths-changed")
    row["staleness"] = "possibly-stale" if reasons else "fresh"
    return row


def add_arguments(parser: ArgumentParser) -> None:
    """Expose the report-only filters in the evidence-registry CLI."""
    parser.add_argument("--status", help="Filter findings by status, including superseded-by:<id>.")
    parser.add_argument("--staleness", choices=("fresh", "possibly-stale", "superseded"))
    parser.add_argument(
        "--as-of", type=date.fromisoformat, help="Review date (default: today UTC)."
    )
    parser.add_argument(
        "--run-probes", action="store_true", help="Run trusted probes on clean origin/main."
    )


def report_findings(repo: Path, args: Namespace) -> dict:
    """Build the advisory report against one resolved main SHA."""
    started = perf_counter()
    diagnostics: list[dict] = []
    try:
        main = _git(repo, "rev-parse", "--verify", f"{MAIN}^{{commit}}").strip()
        full_history = _git(repo, "rev-parse", "--is-shallow-repository").strip() == "false"
    except subprocess.CalledProcessError:
        main, full_history = None, False
    if not full_history:
        _report_diagnostic(
            diagnostics,
            "",
            "main-history-unavailable",
            "fetch origin/main in a full-history checkout",
        )
    findings = _load_findings(repo, main, diagnostics)
    can_run_probes = args.run_probes and full_history and _trusted_probe_checkout(repo, main)
    today = args.as_of or datetime.now(UTC).date()
    rows = []
    for record_id, (record, status, due) in sorted(findings.items()):
        if not _has_replacement(record_id, findings):
            _report_diagnostic(
                diagnostics,
                record_id,
                "invalid-supersession",
                "the chain needs a valid replacement",
            )
            continue
        rows.append(
            _freshness(
                repo,
                record,
                status,
                due,
                main if full_history else None,
                today,
                args.run_probes,
                can_run_probes,
            )
        )
    return {
        "schema_version": "evidence_registry_findings_report.v1",
        "main_commit": main,
        "as_of": today.isoformat(),
        "report_only": True,
        "findings": [
            row
            for row in rows
            if (not args.status or row["status"] == args.status)
            and (not args.staleness or row["staleness"] == args.staleness)
        ],
        "diagnostics": diagnostics,
        "burden": {
            "records": len(findings),
            "path_records_examined": sum(row["staleness"] != "superseded" for row in rows)
            if full_history
            else 0,
            "probe_timeout_seconds_each": PROBE_TIMEOUT_SECONDS,
            "elapsed_seconds": round(perf_counter() - started, 3),
        },
        "counts": dict(sorted(Counter(row["staleness"] for row in rows).items())),
    }
