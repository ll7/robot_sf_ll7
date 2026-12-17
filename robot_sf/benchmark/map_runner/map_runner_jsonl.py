"""JSONL record writing helpers for map-based benchmark runs."""

from __future__ import annotations

import json
import os
import stat
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import TYPE_CHECKING, Any

from robot_sf.benchmark.episode_trajectory import write_episode_trajectory
from robot_sf.benchmark.event_ledger import validate_record_event_ledger
from robot_sf.benchmark.schema_validator import validate_episode
from robot_sf.benchmark.utils import validate_episode_success_integrity

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from typing import TextIO


def write_validated_to_handle(
    handle: TextIO,
    schema: dict[str, Any],
    record: dict[str, Any],
) -> None:
    """Validate one episode record and append it to an open JSONL handle."""
    violations = validate_episode_success_integrity(record)
    violations.extend(validate_record_event_ledger(record))
    if violations:
        raise ValueError("Episode integrity contradictions detected: " + "; ".join(violations))
    if "_episode_trajectory_payload" in record:
        write_episode_trajectory(record, Path(handle.name))
    validate_episode(record, schema)
    handle.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")


def repair_jsonl_tail(path: Path) -> None:
    """Remove a torn last row, or terminate a complete row missing its newline."""
    if not path.exists():
        return
    with path.open("r+b") as handle:
        end = handle.seek(0, os.SEEK_END)
        if not end:
            return
        handle.seek(end - 1)
        if handle.read(1) == b"\n":
            return

        # A trace row may be larger than one block. Search backwards before reading it.
        start = end
        while start:
            block_start = max(0, start - 64 * 1024)
            handle.seek(block_start)
            newline = handle.read(start - block_start).rfind(b"\n")
            if newline >= 0:
                start = block_start + newline + 1
                break
            start = block_start
        handle.seek(start)
        try:
            row = json.loads(handle.read())
        except (UnicodeDecodeError, json.JSONDecodeError):
            row = None
        if isinstance(row, dict):
            handle.write(b"\n")
        else:
            handle.truncate(start)


@dataclass
class EpisodeRows:
    """A repeatable, disk-backed view of the rows written by this invocation."""

    path: Path
    positions: list[tuple[int, int]] = field(default_factory=list)  # line number, byte offset

    def __iter__(self) -> Iterator[dict[str, Any]]:
        """Read one written episode at a time in final file order."""
        if self.positions:
            with self.path.open("rb") as handle:
                for _, offset in self.positions:
                    handle.seek(offset)
                    yield json.loads(handle.readline())

    def __len__(self) -> int:
        """Return the number of written episodes."""
        return len(self.positions)


@dataclass
class EpisodeJournal:
    """Index flushed episode rows by their original job order using only file offsets."""

    path: Path
    resume_order: dict[str, int] | None = None
    offsets: list[tuple[int, int]] = field(default_factory=list)  # job order, byte offset

    def append(
        self,
        handle: TextIO,
        schema: dict[str, Any],
        record: dict[str, Any],
        job_index: int,
        write_record: Callable[[TextIO, dict[str, Any], dict[str, Any]], None],
    ) -> None:
        """Publish a validated row before collecting another worker result."""
        offset = handle.tell()
        write_record(handle, schema, record)
        handle.flush()
        if handle.tell() != offset:
            order = job_index
            if self.resume_order:
                order = self.resume_order.get(record["episode_id"], job_index)
            self.offsets.append((order, offset))

    def finish(self, initial_size: int) -> EpisodeRows:
        """Atomically restore job order once the recovery log has been synced.

        Returns:
            Disk-backed rows with their final JSONL line numbers.
        """
        rows = EpisodeRows(self.path)
        if not self.offsets and not self.resume_order:
            return rows

        # The existing prefix can contain rows from other runs. Preserve their order and
        # only merge previously saved rows whose IDs belong to the current job schedule.
        existing: list[tuple[int | None, int, bool]] = []
        with self.path.open("rb") as source:
            while source.tell() < initial_size:
                offset = source.tell()
                line = source.readline()
                order = None
                if self.resume_order:
                    try:
                        record = json.loads(line)
                    except (UnicodeDecodeError, json.JSONDecodeError):
                        record = None
                    if isinstance(record, dict) and isinstance(record.get("episode_id"), str):
                        order = self.resume_order.get(record["episode_id"])
                existing.append((order, offset, False))
        entries = existing + [(order, offset, True) for order, offset in self.offsets]
        scheduled = iter(sorted(row for row in entries if row[0] is not None))
        ordered = [next(scheduled) if row[0] is not None else row for row in entries]
        if ordered == entries:
            rows.positions = [
                (index, offset) for index, (_, offset, new) in enumerate(ordered) if new
            ]
        else:
            self._rewrite(ordered, rows)
        return rows

    def _rewrite(self, ordered: list[tuple[int | None, int, bool]], rows: EpisodeRows) -> None:
        """Copy the buffered row bytes by offset without reconstructing the payloads."""
        target = NamedTemporaryFile(
            dir=self.path.parent, prefix=f".{self.path.name}.", delete=False
        )
        temporary = Path(target.name)
        try:
            with target, self.path.open("rb") as source:
                for index, (_, offset, new) in enumerate(ordered):
                    if new:
                        rows.positions.append((index, target.tell()))
                    source.seek(offset)
                    target.write(source.readline())
                os.chmod(temporary, stat.S_IMODE(self.path.stat().st_mode))
                target.flush()
                os.fsync(target.fileno())
            temporary.replace(self.path)
        finally:
            temporary.unlink(missing_ok=True)
