"""Docs-only CI admission must not skip tests whose input is a changed document.

Regression for the incident tracked in the linked issue: a PR that changed only
``AGENTS.md`` and a release decision log was classified documentation-only, the
whole ``fast-feedback`` test lane was skipped, and the merge broke
``tests/dev/test_compact_boot_router.py`` (which reads ``AGENTS.md``) for every
later PR.
"""

from __future__ import annotations

import ast
import subprocess
from pathlib import Path

import pytest

from scripts.dev import check_ci_needs

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_changed_agents_md_is_not_docs_only() -> None:
    """The incident diff must run full CI: the boot-router tests read AGENTS.md."""
    assert "AGENTS.md" in check_ci_needs.docs_read_by_tests()
    assert not check_ci_needs.docs_only_changed_files(
        ["AGENTS.md", "docs/release/0.1.0/decisions.md"], complete=True
    )
    assert not check_ci_needs.docs_only_changed_files(["AGENTS.md"], complete=True)


@pytest.mark.parametrize(
    "path",
    [
        # Exact literal read: tests/dev/test_compact_boot_router.py joins these constants.
        "docs/ai/agent_workflow_entrypoints.md",
        "docs/dev/agents/relocated-agents-guidance.md",
        # Glob read: tests/docs/test_release_decision_ledgers.py globs */decisions.md.
        "docs/release/0.1.0/decisions.md",
    ],
)
def test_test_read_docs_leave_docs_only_admission(path: str) -> None:
    """Literal and glob-read documents are test inputs, so they require full CI."""
    assert path in check_ci_needs.docs_read_by_tests()
    assert not check_ci_needs.docs_only_changed_files([path], complete=True)


def test_unread_docs_keep_docs_only_admission() -> None:
    """A document no test reads keeps the fast documentation-only lane."""
    unread = "docs/context/no_test_reads_this_note_docsci.md"
    assert unread not in check_ci_needs.docs_read_by_tests()
    assert check_ci_needs.is_ci_path_ignored(unread)
    assert check_ci_needs.docs_only_changed_files([unread], complete=True)


def test_scanner_resolves_joins_and_module_level_glob_roots(tmp_path: Path) -> None:
    """The scanner sees Path joins, plain literals and globs on named roots."""
    source = tmp_path / "tests" / "test_sample.py"
    source.parent.mkdir()
    source.write_text(
        "from pathlib import Path\n"
        "ROOT = Path(__file__).resolve().parents[1]\n"
        "LEDGERS = ROOT / 'docs' / 'release'\n"
        "GUIDE = ROOT / 'docs' / 'ai' / 'guide.md'\n"
        "def test_x():\n"
        "    (ROOT / 'AGENTS.md').read_text()\n"
        "    Path('docs/dev/plain.md').read_text()\n"
        "    for p in LEDGERS.glob('*/decisions.md'):\n"
        "        p.read_text()\n",
        encoding="utf-8",
    )
    literals, globs = check_ci_needs.scan_test_source(source.read_text(encoding="utf-8"))
    assert {"AGENTS.md", "docs/ai/guide.md", "docs/dev/plain.md"} <= literals
    assert "docs/release/*/decisions.md" in globs


def _independent_literal_doc_reads() -> set[str]:
    """Independent oracle: tracked docs named by a string constant in any test file."""
    tracked = subprocess.check_output(
        ["git", "ls-files", "-z", "--", "tests", "fast-pysf/tests"], cwd=REPO_ROOT, text=True
    ).split("\0")
    docs = {
        path
        for path in subprocess.check_output(
            ["git", "ls-files", "-z"], cwd=REPO_ROOT, text=True
        ).split("\0")
        if path and check_ci_needs.is_ci_path_ignored(path)
    }
    found: set[str] = set()
    for test_file in tracked:
        if not test_file.endswith(".py"):
            continue
        tree = ast.parse((REPO_ROOT / test_file).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                if node.value.strip("/") in docs:
                    found.add(node.value.strip("/"))
    return found


def test_every_literally_read_doc_is_a_test_input() -> None:
    """Completeness guard: the admission scanner covers every literal doc path in tests."""
    missing = _independent_literal_doc_reads() - check_ci_needs.docs_read_by_tests()
    assert not missing, sorted(missing)


def test_scanner_failure_keeps_full_ci(monkeypatch: pytest.MonkeyPatch) -> None:
    """An unreadable test tree cannot prove docs-only scope (fail closed)."""

    def _broken() -> frozenset[str]:
        raise SyntaxError("unparseable test source")

    monkeypatch.setattr(check_ci_needs, "docs_read_by_tests", _broken)
    assert not check_ci_needs.docs_only_changed_files(
        ["docs/context/no_test_reads_this_note_docsci.md"], complete=True
    )
