"""Guard against silent truncation in GitHub list and check-run responses.

GitHub CLI list commands such as `gh pr list` and `gh issue list` accept a numeric
`--limit N` and return at most ``N`` rows. When exactly ``N`` rows come back, the
caller cannot tell whether the page was complete or silently capped. This module
makes that ambiguity loud instead of silent.

Two complementary entry points:

- :func:`assert_not_truncated` raises :class:`GhListTruncated` for callers that
  want to fail closed.
- :func:`is_likely_truncated` returns a boolean for callers that prefer to record
  a ``truncated: true`` marker in their structured snapshot JSON.

The motivation and contract are tracked in issue #4991.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable, Sized
    from typing import Any

_CHECK_RUN_PAGE_SIZE = 100
INCOMPLETE_CHECK_RUNS = "exact-head check-run response is incomplete"


def record_check_run_ids(page_runs: list[dict[str, Any]], seen_run_ids: set[int]) -> str | None:
    """Record each ID once and report any row that prevents proving completeness."""
    for run in page_runs:
        run_id = run.get("id")
        if type(run_id) is not int:
            return "contains an invalid check-run ID"
        if run_id in seen_run_ids:
            return "contains a duplicate check-run ID"
        seen_run_ids.add(run_id)
    return None


def read_check_run_pages(
    path: str, fetch_page: Callable[[str], tuple[Any, str | None]]
) -> tuple[list[dict[str, Any]], str | None]:
    """Collect check-run pages up to a stable total and refuse partial results."""
    endpoint = f"{path}?per_page={_CHECK_RUN_PAGE_SIZE}"
    runs: list[dict[str, Any]] = []
    seen_run_ids: set[int] = set()
    total_count: int | None = None
    page = 1
    while True:
        page_path = endpoint if page == 1 else f"{endpoint}&page={page}"
        payload, error = fetch_page(page_path)
        if error or not isinstance(payload, dict):
            return [], error or "exact-head check-run response is not a JSON object"
        page_runs = payload.get("check_runs")
        if not isinstance(page_runs, list) or any(not isinstance(run, dict) for run in page_runs):
            return [], "exact-head check-run response is missing a valid check_runs list"
        page_total = payload.get("total_count")
        if type(page_total) is not int or page_total < len(runs) + len(page_runs):
            return [], "exact-head check-run response has an invalid or incomplete total_count"
        if total_count is not None and page_total != total_count:
            return [], "exact-head check-run response has an inconsistent total_count"
        if identity_error := record_check_run_ids(page_runs, seen_run_ids):
            return [], f"exact-head check-run response {identity_error}"
        total_count = page_total
        runs.extend(page_runs)
        if len(runs) == total_count:
            return runs, None
        if len(page_runs) < _CHECK_RUN_PAGE_SIZE:
            return [], INCOMPLETE_CHECK_RUNS
        page += 1


class GhListTruncated(RuntimeError):
    """Raised when a bounded ``gh ... list --limit N`` result may be truncated.

    A result containing exactly ``limit`` rows is treated as potentially
    truncated because a full page and a capped page are indistinguishable.
    """


def is_likely_truncated(row_count: int, *, limit: int | None) -> bool:
    """Return ``True`` when a bounded gh list result may be truncated.

    A non-positive or ``None`` ``limit`` never reports truncation: there is no cap to hit
    when pagination is effectively unbounded.
    """
    return limit is not None and limit > 0 and row_count >= limit


def assert_not_truncated(
    rows: Sized,
    *,
    limit: int | None,
    context: str = "",
) -> None:
    """Raise :class:`GhListTruncated` when ``rows`` may be truncated by the cap.

    Parameters
    ----------
    rows:
        The sized container of rows returned by ``gh ... list --limit``.
    limit:
        The numeric ``--limit`` value passed to ``gh``, or ``None`` for an
        unbounded query.
    context:
        Optional short label (for example, the gh subcommand and search) that is
        included in the error message to aid diagnosis.

    Raises
    ------
    GhListTruncated
        If ``len(rows) >= limit`` and ``limit > 0``.
    """
    count = len(rows)
    if is_likely_truncated(count, limit=limit):
        detail = (
            f"gh list may be truncated: got {count} rows at --limit {limit}; "
            "raise --limit or paginate"
        )
        if context:
            detail = f"{detail} ({context})"
        raise GhListTruncated(detail)
