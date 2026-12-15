"""Write-ahead reservations for the opt-in PPO layout seed policy."""

from __future__ import annotations

import hashlib
import json
import os
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from robot_sf.common.atomic_io import atomic_write_json
from robot_sf.training.seed_policy import permute_training_seeds

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from typing import BinaryIO


TRAINING_LAYOUT_RANGE = (100000, 199999)
# Stable SeedSequence spawn keys. These are part of the v1 run identity.
LEARNER_ROLE = 0
SCENARIO_ROLE = 1
LAYOUT_ROLE = 2
DOMAIN_RANDOMIZATION_ROLE = 3
_MANIFEST_SCHEMA = "robot-sf-layout-seed-manifest.v1"
_WATERMARK_SCHEMA = "robot-sf-layout-seed-watermark.v1"
_PHASES = {"construction", "reset"}


def _encode(value: Any) -> bytes:
    """Encode the canonical UTF-8 bytes used for journal records and digests.

    Returns:
        Canonical UTF-8 bytes.
    """
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()


def _digest(value: Any) -> str:
    """Hash a canonical JSON value.

    Returns:
        The hexadecimal SHA-256 digest.
    """
    return hashlib.sha256(_encode(value)).hexdigest()


def _read_json(path: Path) -> Any:
    """Read an existing journal sidecar.

    Returns:
        The decoded sidecar payload.
    """
    return json.loads(path.read_bytes())


def _sync_directory(path: Path) -> None:
    """Make directory entries durable on the journal's POSIX filesystem."""
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _sync_directory_chain(path: Path) -> None:
    """Persist each directory entry on the run's filesystem up to its mount root."""
    path = path.resolve(strict=True)
    for ancestor in (path, *path.parents):
        _sync_directory(ancestor)
        if ancestor.is_mount():
            break


def _lock(handle: BinaryIO) -> None:
    """Refuse a competing writer without waiting for it."""
    import fcntl  # noqa: PLC0415 - only the opt-in journal requires POSIX locks

    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        raise ValueError("layout seed journal still has a live writer") from exc


def _published_attempt(path: Path) -> int:
    """Read the durably published attempt number.

    Returns:
        The attempt against which worker leases are fenced.
    """
    state = _read_json(path)
    if (
        not isinstance(state, dict)
        or set(state) != {"attempt"}
        or not _nonnegative_int(state["attempt"])
    ):
        raise ValueError("invalid layout seed journal attempt marker")
    return state["attempt"]


def _checkpoint_digest(path: Path, *, sync: bool = False) -> str:
    """Bind the saved cursor prefixes to the checkpoint bytes.

    Returns:
        The SHA-256 of the checkpoint bytes.
    """
    with path.open("rb") as handle:
        if sync:
            os.fsync(handle.fileno())
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _nonnegative_int(value: Any) -> bool:
    """Accept an exact non-negative integer, excluding booleans.

    Returns:
        Whether the value is a non-negative integer.
    """
    return type(value) is int and value >= 0


def learner_seed(master: int) -> int:
    """Derive the learner's RNG seed without involving a layout or worker.

    Returns:
        The named learner seed.
    """
    return int(np.random.SeedSequence(master, spawn_key=(LEARNER_ROLE,)).generate_state(1)[0])


def validate_journal_config(raw: Any) -> dict[str, Any]:
    """Validate the journal block before touching the filesystem.

    Returns:
        Validated journal settings.
    """
    if not isinstance(raw, dict) or set(raw) - {"directory", "attempt", "resume_watermark"}:
        raise ValueError("invalid training_seed_journal block")
    if not isinstance(raw.get("directory"), (str, Path)) or not str(raw["directory"]).strip():
        raise ValueError("training_seed_journal requires a directory")
    if not _nonnegative_int(raw.get("attempt")):
        raise ValueError("training_seed_journal requires a non-negative integer attempt")
    watermark = raw.get("resume_watermark")
    if watermark is not None and (
        not isinstance(watermark, (str, Path)) or not str(watermark).strip()
    ):
        raise ValueError("training_seed_journal resume_watermark must be a path")
    if (raw["attempt"] == 0) != (watermark is None):
        raise ValueError("layout seed resume requires a new attempt and checkpoint watermark")
    return dict(raw)


@dataclass(frozen=True)
class WorkerLayoutPlan:
    """Picklable worker-owned slice and exact preflight journal cursor."""

    directory: Path
    worker: int
    master: int
    attempt: int
    manifest_sha256: str
    seeds: tuple[int, ...]
    next_ordinal: int = 0
    construction_count: int = 0
    prefix_sha256: str = ""

    @property
    def path(self) -> Path:
        """Return the worker's append-only journal path.

        Returns:
            The worker journal file path.
        """
        return self.directory / f"worker-{self.worker}.jsonl"

    def open(self) -> LayoutSeedJournal:
        """Lock this worker's file and verify its cursor before any draw.

        Returns:
            The active exclusive journal writer.
        """
        handle = self.path.open("r+b")
        try:
            _lock(handle)
            manifest = _verify_manifest(self.directory, self.manifest_sha256)
            if (
                manifest["master_seed"] != self.master
                or not 0 <= self.worker < manifest["worker_count"]
                or manifest["worker_slice_sha256"][self.worker] != _digest(self.seeds)
            ):
                raise ValueError("layout seed worker slice mismatch")
            if _published_attempt(self.directory / "attempt.json") != self.attempt:
                raise ValueError("stale layout seed journal attempt")
            count, constructions, digest = _scan(
                handle, self, self.next_ordinal, self.prefix_sha256
            )
            if count != self.next_ordinal or constructions != self.construction_count:
                raise ValueError("stale layout seed journal cursor")
        except BaseException:
            handle.close()
            raise
        return LayoutSeedJournal(self, handle, digest)


class LayoutSeedJournal:
    """One worker's exclusive durable layout allocator."""

    def __init__(self, plan: WorkerLayoutPlan, handle: BinaryIO, digest: Any) -> None:
        """Retain the locked writer and the verified prefix state."""
        self._plan = plan
        self._handle = handle
        self._digest = digest
        self.next_ordinal = plan.next_ordinal
        self.construction_count = plan.construction_count
        self._failed = False

    def scenario_rng(self, *, domain_randomization: bool = False) -> np.random.Generator:
        """Derive a scenario-side RNG keyed by the next layout ordinal.

        Returns:
            The generator for the selected scenario-side role.
        """
        role = DOMAIN_RANDOMIZATION_ROLE if domain_randomization else SCENARIO_ROLE
        key = (role, self._plan.worker, self.next_ordinal)
        return np.random.default_rng(np.random.SeedSequence(self._plan.master, spawn_key=key))

    def cursor(self) -> dict[str, Any]:
        """Return the checkpointable manifest and journal prefix identity.

        Returns:
            The worker identity and verified prefix position.
        """
        return {
            "manifest_sha256": self._plan.manifest_sha256,
            "attempt": self._plan.attempt,
            "worker": self._plan.worker,
            "next_ordinal": self.next_ordinal,
            "prefix_sha256": self._digest.hexdigest(),
        }

    def reserve(self, scenario: str, phase: str) -> int:
        """Append and fsync a fresh layout reservation before returning the seed.

        Returns:
            The reserved layout identity.
        """
        if self._failed:
            raise OSError("layout seed journal writer failed")
        if self.next_ordinal >= len(self._plan.seeds):
            raise ValueError("training episode seed range exhausted; seed reuse refused")
        if not isinstance(scenario, str) or not scenario or phase not in _PHASES:
            raise ValueError("invalid layout seed reservation phase or scenario")
        seed = self._plan.seeds[self.next_ordinal]
        record = (
            _encode(
                {
                    "role": "layout",
                    "worker": self._plan.worker,
                    "ordinal": self.next_ordinal,
                    "scenario": scenario,
                    "layout_seed": seed,
                    "attempt": self._plan.attempt,
                    "phase": phase,
                }
            )
            + b"\n"
        )
        self._failed = True
        self._handle.seek(0, os.SEEK_END)
        self._handle.write(record)
        self._handle.flush()
        os.fsync(self._handle.fileno())
        self._digest.update(record)
        self.next_ordinal += 1
        if phase == "construction":
            self.construction_count += 1
        self._failed = False
        return seed

    def close(self) -> None:
        """Release the worker lease."""
        self._handle.close()


def _verify_manifest(directory: Path, expected: str) -> dict[str, Any]:
    """Verify the manifest identity without opening any seed source.

    Returns:
        The matching run manifest.
    """
    manifest = _read_json(directory / "manifest.json")
    if _digest(manifest) != expected:
        raise ValueError("layout seed manifest mismatch")
    return manifest


def _valid_reservation(row: Any, plan: WorkerLayoutPlan, ordinal: int, last_attempt: int) -> bool:
    """Check that a persisted row describes the exact expected worker draw.

    Returns:
        Whether this row matches the expected role and ordinal.
    """
    return (
        isinstance(row, dict)
        and set(row) == {"role", "worker", "ordinal", "scenario", "layout_seed", "attempt", "phase"}
        and row["role"] == "layout"
        and type(row["worker"]) is int
        and row["worker"] == plan.worker
        and type(row["ordinal"]) is int
        and row["ordinal"] == ordinal
        and ordinal < len(plan.seeds)
        and type(row["layout_seed"]) is int
        and row["layout_seed"] == plan.seeds[ordinal]
        and _nonnegative_int(row["attempt"])
        and last_attempt <= row["attempt"] <= plan.attempt
        and isinstance(row["scenario"], str)
        and bool(row["scenario"])
        and isinstance(row["phase"], str)
        and row["phase"] in _PHASES
    )


def _scan(
    handle: BinaryIO,
    plan: WorkerLayoutPlan,
    prefix_ordinal: int,
    prefix_sha256: str,
    *,
    last_published_attempt: int | None = None,
) -> tuple[int, int, Any]:
    """Verify all reservations and prove the requested prefix is still present.

    Returns:
        Reservation count, construction count and incremental prefix hash.
    """
    handle.seek(0)
    digest = hashlib.sha256()
    prefix_matches = prefix_ordinal == 0 and digest.hexdigest() == prefix_sha256
    count, constructions, last_attempt = 0, 0, 0
    for line in handle:
        try:
            row = json.loads(line)
        except (ValueError, UnicodeError) as exc:
            raise ValueError("invalid layout seed journal record") from exc
        if not line.endswith(b"\n") or not _valid_reservation(row, plan, count, last_attempt):
            raise ValueError("invalid layout seed journal reservation")
        last_attempt = row["attempt"]
        if last_published_attempt is not None and last_attempt > last_published_attempt:
            raise ValueError("unpublished attempt in layout seed journal")
        if row["phase"] == "construction":
            constructions += 1
        digest.update(line)
        count += 1
        if count == prefix_ordinal:
            prefix_matches = digest.hexdigest() == prefix_sha256
    if not prefix_matches:
        raise ValueError("layout seed journal checkpoint prefix mismatch")
    return count, constructions, digest


def _manifest_and_slices(
    master: int, worker_count: int, run_id: str, seed_range: tuple[int, int]
) -> tuple[dict[str, Any], list[tuple[int, ...]]]:
    """Shuffle once and bind the full permutation and each stride slice.

    Returns:
        The run manifest and partitioned seed permutation.
    """
    low, high = seed_range
    if not _nonnegative_int(master) or master >= 2**31:
        raise ValueError("invalid layout seed master")
    if type(worker_count) is not int or not 0 < worker_count <= high - low + 1:
        raise ValueError("invalid layout seed worker partition")
    rng = np.random.default_rng(np.random.SeedSequence(master, spawn_key=(LAYOUT_ROLE,)))
    permutation = permute_training_seeds(seed_range, rng).tolist()
    slices = [tuple(permutation[index::worker_count]) for index in range(worker_count)]
    manifest = {
        "schema": _MANIFEST_SCHEMA,
        "run_id": run_id,
        "master_seed": master,
        "seed_range_inclusive": [low, high],
        "worker_count": worker_count,
        "roles": {
            "learner": LEARNER_ROLE,
            "scenario": SCENARIO_ROLE,
            "layout": LAYOUT_ROLE,
            "domain_randomization": DOMAIN_RANDOMIZATION_ROLE,
        },
        "learner_seed": learner_seed(master),
        "layout_rng": "numpy-pcg64-permutation-worker-stride",
        "constructor_rng_initialization": "scoped-python-numpy",
        "permutation_sha256": _digest(permutation),
        "worker_slice_sha256": [_digest(worker_slice) for worker_slice in slices],
    }
    return manifest, slices


def _resume_cursors(
    watermark_path: Path, checkpoint: Path, manifest_sha256: str, attempt: int, count: int
) -> list[dict[str, Any]]:
    """Check that the checkpoint file and all cursor identities are bound together.

    Returns:
        The checkpoint cursor for each worker.
    """
    watermark = _read_json(watermark_path)
    if (
        not isinstance(watermark, dict)
        or watermark.get("schema") != _WATERMARK_SCHEMA
        or watermark.get("checkpoint_sha256") != _checkpoint_digest(checkpoint)
        or watermark.get("manifest_sha256") != manifest_sha256
        or not _nonnegative_int(watermark.get("attempt"))
        or watermark["attempt"] >= attempt
    ):
        raise ValueError("layout seed checkpoint watermark mismatch")
    cursors = watermark.get("workers")
    if (
        not isinstance(cursors, list)
        or len(cursors) != count
        or any(
            not isinstance(cursor, dict)
            or type(cursor.get("worker")) is not int
            or cursor.get("worker") != worker
            or not _nonnegative_int(cursor.get("next_ordinal"))
            or not isinstance(cursor.get("prefix_sha256"), str)
            for worker, cursor in enumerate(cursors)
        )
    ):
        raise ValueError("invalid layout seed checkpoint cursors")
    return cursors


def prepare_layout_workers(
    raw: Mapping[str, Any],
    *,
    master: int,
    worker_count: int,
    run_id: str,
    checkpoint: Path | None,
) -> list[WorkerLayoutPlan]:
    """Durably prepare a run attempt before allowing workers to open slices.

    Returns:
        Picklable worker plans for the admitted attempt.
    """
    return _prepare_workers(
        raw, master, worker_count, run_id, checkpoint, seed_range=TRAINING_LAYOUT_RANGE
    )


def _prepare_workers(
    raw: Mapping[str, Any],
    master: int,
    worker_count: int,
    run_id: str,
    checkpoint: Path | None,
    *,
    seed_range: tuple[int, int],
) -> list[WorkerLayoutPlan]:
    """Bind a fresh run or recover beyond every reservation of a previous attempt.

    Returns:
        The admitted plans with current durable journal positions.
    """
    config = validate_journal_config(raw)
    directory = Path(config["directory"]).resolve()
    attempt = config["attempt"]
    if (checkpoint is None) != (attempt == 0):
        raise ValueError("layout seed journal attempt does not match checkpoint resume")
    manifest, slices = _manifest_and_slices(master, worker_count, run_id, seed_range)
    manifest_sha256 = _digest(manifest)
    directory.mkdir(exist_ok=True, parents=True)
    attempt_path = directory / "attempt.json"
    manifest_path = directory / "manifest.json"
    with (directory / ".attempt.lock").open("a+b") as lock, ExitStack() as stack:
        _lock(lock)
        if checkpoint is None:
            if manifest_path.exists() or attempt_path.exists():
                raise ValueError("layout seed journal already exists; resume is required")
            cursors = [
                {"next_ordinal": 0, "prefix_sha256": hashlib.sha256().hexdigest()} for _ in slices
            ]
        else:
            _verify_manifest(directory, manifest_sha256)
            if _published_attempt(attempt_path) != attempt - 1:
                raise ValueError("stale or skipped layout seed journal attempt")
            cursors = _resume_cursors(
                Path(config["resume_watermark"]), checkpoint, manifest_sha256, attempt, worker_count
            )
        plans = _lock_and_resolve_workers(
            stack, directory, master, attempt, manifest_sha256, slices, cursors
        )
        if checkpoint is None:
            atomic_write_json(manifest_path, manifest)
        atomic_write_json(attempt_path, {"attempt": attempt})
        # Existence alone does not prove durability if another launcher created the path.
        _sync_directory_chain(directory)
    return plans


def _lock_and_resolve_workers(
    stack: ExitStack,
    directory: Path,
    master: int,
    attempt: int,
    manifest_sha256: str,
    slices: Sequence[tuple[int, ...]],
    cursors: Sequence[dict[str, Any]],
) -> list[WorkerLayoutPlan]:
    """Verify every worker slice before making a new attempt visible.

    Returns:
        Plans pinned to the current worker prefixes.
    """
    plans = []
    for worker, (seeds, cursor) in enumerate(zip(slices, cursors, strict=True)):
        plan = WorkerLayoutPlan(directory, worker, master, attempt, manifest_sha256, seeds)
        handle = stack.enter_context(plan.path.open("x+b" if attempt == 0 else "r+b"))
        _lock(handle)
        count, constructions, digest = _scan(
            handle,
            plan,
            cursor["next_ordinal"],
            cursor["prefix_sha256"],
            last_published_attempt=attempt - 1,
        )
        if count >= len(seeds):
            raise ValueError("training episode seed range exhausted; seed reuse refused")
        plans.append(
            WorkerLayoutPlan(
                directory,
                worker,
                master,
                attempt,
                manifest_sha256,
                seeds,
                count,
                constructions,
                digest.hexdigest(),
            )
        )
    return plans


def write_layout_checkpoint_watermark(checkpoint: Path, cursors: Sequence[dict[str, Any]]) -> Path:
    """Bind exact worker prefixes to a saved checkpoint and publish its sidecar.

    Returns:
        Path to the published sidecar.
    """
    identity = {(cursor["manifest_sha256"], cursor["attempt"]) for cursor in cursors}
    if len(identity) != 1 or [cursor["worker"] for cursor in cursors] != list(range(len(cursors))):
        raise ValueError("inconsistent layout seed watermark workers")
    manifest_sha256, attempt = identity.pop()
    path = checkpoint.with_suffix(".layout-seeds.json")
    checkpoint_sha256 = _checkpoint_digest(checkpoint, sync=True)
    _sync_directory_chain(checkpoint.parent)
    atomic_write_json(
        path,
        {
            "schema": _WATERMARK_SCHEMA,
            "checkpoint_sha256": checkpoint_sha256,
            "manifest_sha256": manifest_sha256,
            "attempt": attempt,
            "workers": [
                {key: cursor[key] for key in ("worker", "next_ordinal", "prefix_sha256")}
                for cursor in cursors
            ],
        },
    )
    _sync_directory(path.parent)
    return path
