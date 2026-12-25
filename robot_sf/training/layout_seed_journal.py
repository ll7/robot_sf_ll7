"""Allocate and receipt PPO training layout seeds across workers and restarts."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
from loguru import logger

if TYPE_CHECKING:
    from pathlib import Path

TRAINING_LAYOUT_RANGE = (100000, 199999)
_PASS_SIZE = TRAINING_LAYOUT_RANGE[1] - TRAINING_LAYOUT_RANGE[0] + 1
_SCHEMA_VERSION = 2
_LOCK_TIMEOUT_S = 30.0
_STREAM_KEYS = {"learner": 0, "scenario": 1, "layout": 2, "worker": 3}


def require_training_layout_seed(seed: object) -> int:
    """Check a layout seed before it can enter the simulator.

    Returns:
        The validated seed as a Python integer.
    """
    lower, upper = TRAINING_LAYOUT_RANGE
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise ValueError(f"training layout seed must be an integer in {lower}..{upper}")
    if not lower <= seed <= upper:
        raise ValueError(f"training layout seed must be in {lower}..{upper}")
    return int(seed)


def refuse_explicit_layout_seed(seed: int | None) -> None:
    """Give the journal exclusive ownership of layout seeds."""
    if seed is not None:
        require_training_layout_seed(seed)
        raise ValueError("the training layout journal supplies the seed for every reset")


def training_child_seed(master: int, stream: str, *index: int) -> np.random.SeedSequence:
    """Derive a named child stream without depending on initialization order.

    Returns:
        A seed sequence for the named stream and its indices.
    """
    return np.random.SeedSequence(master, spawn_key=(_STREAM_KEYS[stream], *index))


def training_stream_notes(stride: int) -> list[str]:
    """Describe the actual training streams, including an automatically resolved stride.

    Returns:
        Manifest notes using the same stream keys and inventory as the journal.
    """
    lower, upper = TRAINING_LAYOUT_RANGE
    order = "global reset order"
    if stride > 1:
        order = f"stream_start + worker + episode * stride, worker_rng=({_STREAM_KEYS['worker']},worker)"
    return [
        f"training_layout_stride={stride}",
        "training_seed_derivation=SeedSequence(master, spawn_key) "
        f"learner=({_STREAM_KEYS['learner']},), scenario=({_STREAM_KEYS['scenario']},worker), "
        f"layout=({_STREAM_KEYS['layout']},pass), ordinal={order}, "
        f"pass,offset=divmod(ordinal,{_PASS_SIZE}), "
        f"seed=PCG64 permutation of {lower}..{upper} at offset",
    ]


def _connect(path: Path) -> sqlite3.Connection:
    """Open the original journal without implicitly creating a missing file.

    Returns:
        A connection with durable commits in SQLite's rollback journal mode.
    """
    conn = sqlite3.connect(f"{path.as_uri()}?mode=rw", uri=True, timeout=_LOCK_TIMEOUT_S)
    try:
        conn.execute("PRAGMA synchronous = EXTRA")
    except sqlite3.Error:
        conn.close()
        raise
    return conn


def _bind_layout_streams(conn: sqlite3.Connection, stride: int) -> None:
    """Start independent streams after all existing version-one reservations."""
    conn.execute("ALTER TABLE run ADD COLUMN layout_stride INTEGER")
    conn.execute("ALTER TABLE run ADD COLUMN stream_start INTEGER")
    conn.execute(
        "UPDATE run SET layout_stride = ?, "
        "stream_start = (SELECT COALESCE(MAX(ordinal) + 1, 0) FROM draws)",
        (stride,),
    )
    conn.execute("CREATE INDEX worker_draws ON draws(worker, ordinal)")
    conn.execute(f"PRAGMA user_version = {_SCHEMA_VERSION}")


def prepare_layout_journal(
    path: Path, *, master: int, run_id: str, resume: bool, stride: int = 1
) -> int:
    """Create the journal or verify and reopen it.

    Returns:
        The attempt number to include in worker receipts.
    """
    if stride < 1:
        raise ValueError("training layout stride must be positive")
    if resume:
        if not path.is_file():
            raise FileNotFoundError("resuming PPO requires the original training layout journal")
        with closing(_connect(path)) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            (version,) = conn.execute("PRAGMA user_version").fetchone()
            if version not in (1, _SCHEMA_VERSION):
                raise ValueError("unsupported training layout journal version")
            row = conn.execute("SELECT run_id, master_seed, attempt FROM run").fetchone()
            if row is None or row[:2] != (run_id, master):
                raise ValueError("training layout journal run ID or master seed does not match")
            if version == 1:
                _bind_layout_streams(conn, stride)
            elif conn.execute("SELECT layout_stride FROM run").fetchone() != (stride,):
                raise ValueError(
                    "training layout journal requires the original worker count and mode"
                )
            attempt = row[2] + 1
            conn.execute("UPDATE run SET attempt = ?", (attempt,))
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch(exist_ok=False)
        with closing(_connect(path)) as conn, conn:
            conn.executescript(
                """
                BEGIN IMMEDIATE;
                CREATE TABLE run (
                    run_id TEXT NOT NULL, master_seed INTEGER NOT NULL,
                    attempt INTEGER NOT NULL
                );
                CREATE TABLE passes (
                    pass_index INTEGER PRIMARY KEY, name TEXT NOT NULL, inventory BLOB NOT NULL
                );
                CREATE TABLE draws (
                    ordinal INTEGER PRIMARY KEY, pass_index INTEGER NOT NULL,
                    worker INTEGER NOT NULL, seed INTEGER NOT NULL,
                    scenario TEXT NOT NULL, reset_ok INTEGER NOT NULL DEFAULT 0,
                    attempt INTEGER NOT NULL DEFAULT 0,
                    UNIQUE (pass_index, seed)
                );
                """,
            )
            conn.execute("INSERT INTO run VALUES (?, ?, 0)", (run_id, master))
            _bind_layout_streams(conn, stride)
        attempt = 0
    logger.info(
        "Training layout journal run_id={} master_seed={} attempt={} stride={}",
        run_id,
        master,
        attempt,
        stride,
    )
    return attempt


@dataclass(frozen=True)
class LayoutDraw:
    """One durable reservation, before the worker hands its seed to the simulator."""

    ordinal: int
    seed: int


@dataclass
class WorkerLayoutJournal:
    """Reserve a worker's positions in the shuffled inventory and record its resets."""

    path: Path
    master: int
    worker: int
    attempt: int
    stride: int = 1
    _pass_index: int = field(default=-1, init=False)
    _inventory: np.ndarray | None = field(default=None, init=False, repr=False)

    def _next_ordinal(self, conn: sqlite3.Connection) -> int:
        """Return this worker's next position, counting even unconfirmed draws."""
        (start, stride) = conn.execute("SELECT stream_start, layout_stride FROM run").fetchone()
        if self.stride != stride or (stride > 1 and not 0 <= self.worker < stride):
            raise ValueError("worker does not match the journal's layout stream")
        if stride == 1:
            # In-process environments already reset in a fixed order.
            return conn.execute("SELECT COALESCE(MAX(ordinal) + 1, 0) FROM draws").fetchone()[0]
        (last,) = conn.execute(
            "SELECT MAX(ordinal) FROM draws WHERE worker = ? AND ordinal >= ?",
            (self.worker, start),
        ).fetchone()
        return start + self.worker if last is None else last + stride

    def reserve(self, scenario: str) -> LayoutDraw:
        """Commit a reservation before it can be used, even if a reset later fails.

        Returns:
            The committed reservation.
        """
        with closing(_connect(self.path)) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            ordinal = self._next_ordinal(conn)
            pass_index, offset = divmod(ordinal, _PASS_SIZE)
            inventory = self._inventory if pass_index == self._pass_index else None
            if inventory is None:
                inventory = self._load_pass(conn, pass_index)
            seed = require_training_layout_seed(inventory[offset])
            conn.execute(
                "INSERT INTO draws (ordinal, pass_index, worker, seed, scenario, attempt)"
                " VALUES (?, ?, ?, ?, ?, ?)",
                (ordinal, pass_index, self.worker, seed, scenario, self.attempt),
            )
        self._pass_index = pass_index
        self._inventory = inventory
        return LayoutDraw(ordinal, seed)

    def _load_pass(self, conn: sqlite3.Connection, pass_index: int) -> np.ndarray:
        """Load the stored permutation, creating and naming it when a pass starts.

        Returns:
            The seed order for this pass.
        """
        row = conn.execute(
            "SELECT inventory FROM passes WHERE pass_index = ?",
            (pass_index,),
        ).fetchone()
        if row is not None:
            return np.frombuffer(row[0], dtype="<u4")
        rng = np.random.Generator(
            np.random.PCG64(training_child_seed(self.master, "layout", pass_index)),
        )
        lower, upper = TRAINING_LAYOUT_RANGE
        inventory = rng.permutation(np.arange(lower, upper + 1, dtype="<u4"))
        conn.execute(
            "INSERT INTO passes VALUES (?, ?, ?)",
            (pass_index, f"layout/pass-{pass_index + 1}", inventory.tobytes()),
        )
        logger.info(
            "Started training layout/pass-{} for master_seed={}", pass_index + 1, self.master
        )
        return inventory

    def record_reset(self, draw: LayoutDraw) -> None:
        """Mark that the worker reset the simulator successfully with this draw."""
        with closing(_connect(self.path)) as conn, conn:
            cursor = conn.execute(
                "UPDATE draws SET reset_ok = 1 WHERE ordinal = ? AND worker = ? AND attempt = ?",
                (draw.ordinal, self.worker, self.attempt),
            )
            if cursor.rowcount != 1:
                raise RuntimeError("no matching training layout reservation for reset receipt")
