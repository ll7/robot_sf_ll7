"""Rebuild the main campaign table from a publication archive's episode rows."""

from __future__ import annotations

import csv
import json
import math
import tarfile
from collections import defaultdict
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any

from robot_sf.benchmark.aggregate import read_jsonl
from robot_sf.benchmark.camera_ready._config import _sanitize_name
from robot_sf.benchmark.camera_ready._reporting import (
    CONTACT_COUNT_COLUMNS,
    _planner_result_counts,
    _planner_result_metrics,
)
from robot_sf.benchmark.camera_ready._util import _sanitize_csv_cell
from robot_sf.benchmark.camera_ready.campaign import _CAMPAIGN_TABLE_HEADERS, _score_table_headers

if TYPE_CHECKING:
    from collections.abc import Iterable

# The campaign writes floats to four decimal places. Allow roundoff below one
# displayed unit, with zero relative tolerance so magnitude cannot mask a change.
FLOAT_ABS_TOL = 1e-8
ArmKey = tuple[str, str]
EpisodeKey = tuple[str, str, str]


def _unpack(archive: Path, directory: Path) -> Path:
    """Extract the single publication payload using only regular files and directories.

    Returns:
        The extracted payload directory.
    """
    seen_files: set[PurePosixPath] = set()

    def checked_member(member: tarfile.TarInfo, destination: str) -> tarfile.TarInfo | None:
        path = PurePosixPath(member.name)
        if path.is_absolute() or ".." in path.parts or not (member.isfile() or member.isdir()):
            raise ValueError(f"Unsupported archive member {member.name!r}")
        if member.isfile():
            if path in seen_files:
                raise ValueError(f"Duplicate archive file {member.name!r}")
            seen_files.add(path)
        return tarfile.data_filter(member, destination)

    with tarfile.open(archive, "r:gz") as handle:
        handle.extractall(directory, filter=checked_member)

    roots = list(directory.iterdir())
    if len(roots) != 1 or not (roots[0] / "payload").is_dir():
        raise ValueError("Expected one publication archive directory with a payload/")
    return roots[0] / "payload"


def _read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    """Read the whole CSV and reject duplicate columns and malformed rows.

    Returns:
        The column names and data rows.
    """
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        columns = list(reader.fieldnames or ())
        if len(set(columns)) != len(columns) or "" in columns:
            raise ValueError(f"Invalid columns in {path.name}")
        rows = list(reader)
    if any(None in row or None in row.values() for row in rows):
        raise ValueError(f"Invalid row width in {path.name}")
    return columns, rows


def _csv_text(value: Any) -> str:
    """Apply the campaign CSV writer's conversion.

    Returns:
        The serialized cell text before CSV quoting.
    """
    return "" if value is None else str(_sanitize_csv_cell(value))


def _by_arm(rows: Iterable[dict[str, Any]], source: str) -> dict[ArmKey, dict[str, Any]]:
    """Index table or run rows by their planner and kinematics.

    Returns:
        Rows keyed by planner and kinematics.
    """
    indexed = {}
    for row in rows:
        planner, kinematics = row["planner_key"], row["kinematics"]
        if not all(isinstance(part, str) and part for part in (planner, kinematics)):
            raise ValueError(f"Empty or invalid arm key in {source}: {(planner, kinematics)!r}")
        key = (_csv_text(planner), _csv_text(kinematics))
        if key in indexed:
            raise ValueError(f"Duplicate arm row in {source}: {key!r}")
        indexed[key] = row
    return indexed


def _require_same_keys(expected: set, actual: set, source: str) -> None:
    """Reject missing and unexpected identities and show the first few of each."""
    missing, unexpected = expected - actual, actual - expected
    if missing or unexpected:
        raise ValueError(
            f"{source}: {len(missing)} missing {sorted(missing)[:3]!r}, "
            f"{len(unexpected)} unexpected {sorted(unexpected)[:3]!r}"
        )


def _episode_keys(rows: Iterable[dict[str, Any]], source: str) -> set[EpisodeKey]:
    """Collect episode identities and reject repeated or empty episode IDs.

    Returns:
        The set of episode ID, scenario, and seed triples.
    """
    ids: set[str] = set()
    keys: set[EpisodeKey] = set()
    for row in rows:
        episode_id = row["episode_id"]
        if not isinstance(episode_id, str) or not episode_id.strip():
            raise ValueError(f"Missing episode ID in {source}")
        episode_id = _csv_text(episode_id)
        if episode_id in ids:
            raise ValueError(f"Duplicate episode ID in {source}: {episode_id!r}")
        ids.add(episode_id)
        keys.add((episode_id, _csv_text(row["scenario_id"]), _csv_text(row["seed"])))
    return keys


def _matches(expected: object, archived: str, *, is_float: bool) -> bool:
    """Compare cells after the campaign's CSV conversion.

    Returns:
        Whether the cells agree exactly or within the finite float tolerance.
    """
    formatted = _csv_text(expected)
    if formatted == archived:
        return True
    if not is_float:
        return False
    try:
        left, right = float(formatted.removeprefix("'")), float(archived.removeprefix("'"))
    except ValueError:
        return False
    return (
        math.isfinite(left)
        and math.isfinite(right)
        and math.isclose(left, right, rel_tol=0.0, abs_tol=FLOAT_ABS_TOL)
    )


def _verify_table_columns(
    archived_columns: list[str], planner_rows: Iterable[dict[str, Any]], *, legacy_snqi: bool
) -> tuple[str, ...]:
    """Accept historical columns or require the full set of contact columns.

    Returns:
        Validated column names for the row comparison.
    """
    columns = _score_table_headers(_CAMPAIGN_TABLE_HEADERS, legacy_snqi)
    declared = set(archived_columns).union(*(row.keys() for row in planner_rows))
    if declared.isdisjoint(CONTACT_COUNT_COLUMNS):
        columns = tuple(column for column in columns if column not in CONTACT_COUNT_COLUMNS)
    _require_same_keys(set(columns), set(archived_columns), "Campaign table columns")
    return columns


def _verify_table(payload: Path) -> tuple[int, int]:
    """Verify arm identities, episode inputs, and every cell of the main table.

    Returns:
        The verified table and episode row counts.
    """
    reports = payload / "reports"
    try:
        summary = json.loads((reports / "campaign_summary.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise ValueError(
            "Missing reports/campaign_summary.json. "
            "After the campaign finishes, run benchmark_publication_bundle.py export "
            "--run-dir RUN_DIR and re-read that archive."
        ) from None

    manifest = json.loads((payload / "campaign_manifest.json").read_text(encoding="utf-8"))
    archived_columns, archived_rows = _read_csv(reports / "campaign_table.csv")
    archived = _by_arm(archived_rows, "campaign_table.csv")

    runs = _by_arm(
        (
            {
                **run,
                "planner_key": run["planner"]["key"],
                "kinematics": run["planner"]["kinematics"],
            }
            for run in summary["runs"]
        ),
        "campaign summary runs",
    )
    if not runs:
        raise ValueError("Campaign summary contains no run rows")
    metadata = _by_arm(summary["planner_rows"], "campaign summary planner rows")
    columns = _verify_table_columns(
        archived_columns, metadata.values(), legacy_snqi=bool(manifest.get("snqi_weights_path"))
    )
    _require_same_keys(set(runs), set(metadata), "Campaign summary planner rows")
    _require_same_keys(set(runs), set(archived), "Campaign table arm rows")

    ledgers = {}
    for key, run in runs.items():
        planner = run["planner"]
        directory = f"{_sanitize_name(planner['key'])}__{_sanitize_name(planner['kinematics'])}"
        ledgers[key] = Path("runs", directory, "episodes.jsonl")
    if len(set(ledgers.values())) != len(runs):
        raise ValueError("More than one campaign arm maps to the same episode ledger")
    found = {path.relative_to(payload) for path in (payload / "runs").rglob("episodes.jsonl")}
    required = {path for key, path in ledgers.items() if metadata[key]["episodes_total"] > 0}
    # An unavailable arm can have an empty ledger or no ledger at all.
    _require_same_keys(required, found & required, "Episode ledgers")
    _require_same_keys(found & set(ledgers.values()), found, "Episode ledgers")

    _, seed_rows = _read_csv(reports / "seed_episode_rows.csv")
    seed_rows_by_arm: dict[ArmKey, list[dict[str, str]]] = defaultdict(list)
    for row in seed_rows:
        key = (_csv_text(row["planner_key"]), _csv_text(row["kinematics"]))
        seed_rows_by_arm[key].append(row)
    successful = {key for key, run in runs.items() if run["status"] == "ok"}
    _require_same_keys(successful, set(seed_rows_by_arm), "Seed episode arms")

    episode_count = 0
    for key, path in ledgers.items():
        records = read_jsonl(payload / path) if path in found else []
        episode_keys = _episode_keys(records, str(path))
        if key in successful:
            _require_same_keys(
                _episode_keys(seed_rows_by_arm[key], f"seed_episode_rows.csv {key!r}"),
                episode_keys,
                f"Episode rows for {key!r}",
            )
        episode_count += len(records)
        # Metrics in the main table come directly from eligible records. The
        # aggregate fallback only supplies unavailable values when there are none.
        metrics = _planner_result_metrics(None, records)
        rebuilt = {**metadata[key], **metrics, **_planner_result_counts(records)}
        float_columns = metrics.keys() | {"projection_rate", "infeasible_rate"}
        for column in columns:
            value, stored = rebuilt.get(column, ""), archived[key][column]
            if not _matches(value, stored, is_float=column in float_columns):
                raise ValueError(
                    f"Campaign table row {key!r}, column {column}: "
                    f"archived {stored!r}, recomputed {value!r}"
                )
    return len(runs), episode_count


def reread_campaign_archive(archive: Path) -> tuple[int, int]:
    """Verify an exported campaign archive without simulation or access to the original run.

    Returns:
        The number of verified table rows and source episode rows.
    """
    with TemporaryDirectory(prefix="campaign-reread-") as directory:
        return _verify_table(_unpack(archive, Path(directory)))
