"""Docs-only CI admission must not skip tests whose input is a changed document.

Regression for the incident tracked in the linked issue: a PR that changed only
``AGENTS.md`` and a release decision log was classified documentation-only, the
whole ``fast-feedback`` test lane was skipped, and the merge broke
``tests/dev/test_compact_boot_router.py`` (which reads ``AGENTS.md``) for every
later PR.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from scripts.dev import affected_test_selection, check_ci_needs

REPO_ROOT = Path(__file__).resolve().parents[2]


def _doc(spec: str) -> str:
    """Build a path from ``|``-separated parts.

    Any path literal in a test makes that path a test input (this file is scanned
    too), so probes are spelled without ``/`` to keep the assertions non-circular.
    """
    return spec.replace("|", "/")


UNREAD_NOTE = _doc("docs|context|no_test_reads_this_note_docsci.md")
AGENTS = "AGENTS" + ".md"
DECISION_LOG = _doc("docs|release|0.1.0|decisions.md")


def test_changed_agents_md_is_not_docs_only() -> None:
    """The incident diff must run full CI: the boot-router tests read AGENTS.md."""
    assert AGENTS in check_ci_needs.docs_read_by_tests()
    assert not check_ci_needs.docs_only_changed_files([AGENTS, DECISION_LOG], complete=True)
    assert not check_ci_needs.docs_only_changed_files([AGENTS], complete=True)


@pytest.mark.parametrize(
    "spec",
    [
        # Exact literal read: tests/dev/test_compact_boot_router.py joins these constants.
        "docs|ai|agent_workflow_entrypoints.md",
        "docs|dev|agents|relocated-agents-guidance.md",
        # Glob read only: tests/docs/test_release_decision_ledgers.py globs */decisions.md.
        "docs|release|0.1.0|decisions.md",
    ],
)
def test_test_read_docs_leave_docs_only_admission(spec: str) -> None:
    """Literal and glob-read documents are test inputs, so they require full CI."""
    path = _doc(spec)
    assert path in check_ci_needs.docs_read_by_tests()
    assert not check_ci_needs.docs_only_changed_files([path], complete=True)


def test_unread_docs_keep_docs_only_admission() -> None:
    """A document no test reads keeps the fast documentation-only lane."""
    assert UNREAD_NOTE not in check_ci_needs.docs_read_by_tests()
    assert check_ci_needs.is_ci_path_ignored(UNREAD_NOTE)
    assert check_ci_needs.docs_only_changed_files([UNREAD_NOTE], complete=True)


def test_deleted_read_doc_is_a_test_input(tmp_path: Path) -> None:
    """A read document that no longer exists (deleted or renamed away) still counts."""
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_reader.py").write_text(
        "from pathlib import Path\n"
        "ROOT = Path(__file__).parents[1]\n"
        "def test_reads():\n"
        "    (ROOT / 'docs' / 'gone.md').read_text()\n"
        "    sorted((ROOT / 'docs' / 'ledgers').glob('*/log.md'))\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "add", "tests"], cwd=tmp_path, check=True)
    assert check_ci_needs.is_test_input(_doc("docs|gone.md"), tmp_path)
    assert check_ci_needs.is_test_input(_doc("docs|ledgers|v1|log.md"), tmp_path)
    assert not check_ci_needs.is_test_input(_doc("docs|kept.md"), tmp_path)


def test_python_under_docs_is_code() -> None:
    """docs/conf.py runs inside the Sphinx tests; Python is never docs-only."""
    helper = _doc("docs|tooling|unread_helper_docsci.py")
    assert check_ci_needs.is_ci_path_ignored(helper)
    assert not check_ci_needs.is_test_input(helper)
    assert not check_ci_needs.docs_only_changed_files([helper], complete=True)


def test_scanner_resolves_joins_and_glob_roots() -> None:
    """The scanner sees path joins, plain literals and globs on named roots."""
    source = (
        "import glob, os\n"
        "from pathlib import Path\n"
        "ROOT = Path(__file__).resolve().parents[1]\n"
        "LEDGERS = ROOT / 'docs' / 'release'\n"
        "GUIDE = ROOT / 'docs' / 'ai' / 'guide.md'\n"
        "def test_x():\n"
        "    (ROOT / 'AGENTS.md').read_text()\n"
        "    Path('docs/dev/plain.md').read_text()\n"
        "    Path(ROOT, 'docs', 'multi.md').read_text()\n"
        "    open(os.path.join('docs', 'joined.md'))\n"
        "    local = ROOT / 'docs' / 'local'\n"
        "    local.rglob('*.yaml')\n"
        "    glob.glob('docs/flat/*.md')\n"
        "    for p in LEDGERS.glob('*/decisions.md'):\n"
        "        p.read_text()\n"
    )
    literals, globs = check_ci_needs.scan_test_source(source)
    assert {
        "AGENTS.md",
        "docs/ai/guide.md",
        "docs/dev/plain.md",
        "docs/multi.md",
        "docs/joined.md",
    } <= literals
    assert {"docs/release/*/decisions.md", "docs/local/**/*.yaml", "docs/flat/*.md"} <= globs


def _independent_path_reads() -> set[str]:
    """Independent oracle: the affected-test selector's own path-literal resolver."""
    tracked = subprocess.check_output(["git", "ls-files", "-z"], cwd=REPO_ROOT, text=True).split(
        "\0"
    )
    docs = {path for path in tracked if path and check_ci_needs.is_ci_path_ignored(path)}
    found: set[str] = set()
    for test_file in tracked:
        if not (test_file.endswith(".py") and test_file.startswith(("tests/", "fast-pysf/tests/"))):
            continue
        _, literals = affected_test_selection._references(REPO_ROOT / test_file, test_file)
        found |= literals & docs
    return found


def test_every_selector_resolved_doc_is_a_test_input() -> None:
    """Completeness guard against the second, independently written path resolver."""
    oracle = _independent_path_reads()
    assert "AGENTS.md" in oracle
    missing = oracle - check_ci_needs.docs_read_by_tests()
    assert not missing, sorted(missing)


def test_scanner_failure_keeps_full_ci(monkeypatch: pytest.MonkeyPatch) -> None:
    """An unreadable test tree cannot prove docs-only scope (fail closed)."""

    def _broken(path: str, root: Path = REPO_ROOT) -> bool:
        raise RecursionError("deeply nested path expression")

    monkeypatch.setattr(check_ci_needs, "is_test_input", _broken)
    assert not check_ci_needs.docs_only_changed_files([UNREAD_NOTE], complete=True)


def test_empty_test_inventory_fails_closed_and_is_not_cached(tmp_path: Path) -> None:
    """A repository view without test sources (e.g. a mocked git) proves nothing."""
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    with pytest.raises(ValueError, match="no tracked test sources"):
        check_ci_needs.is_test_input(UNREAD_NOTE, tmp_path)
    with pytest.raises(ValueError, match="no tracked test sources"):
        check_ci_needs.is_test_input(UNREAD_NOTE, tmp_path)


def test_mocked_git_cannot_poison_the_scan(monkeypatch: pytest.MonkeyPatch) -> None:
    """A stubbed git inventory must neither admit a read doc nor poison later calls."""
    check_ci_needs._test_reads.cache_clear()
    monkeypatch.setattr(check_ci_needs.subprocess, "check_output", lambda *a, **k: "")
    assert not check_ci_needs.docs_only_changed_files([AGENTS], complete=True)
    monkeypatch.undo()
    assert AGENTS in check_ci_needs.docs_read_by_tests()
