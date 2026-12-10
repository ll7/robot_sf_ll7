"""Choose a retrained PPO checkpoint by the rule declared before training.

The rule is declared in ``configs/benchmarks/campaign_v0_2_0_analysis.md`` ("Retrained learned
planners"): score every checkpoint saved at a periodic evaluation on the recipe's development
panel, take the most successes, and among candidates within five successes of the leader take the
fewest collisions. A remaining tie goes to more successes, then to the earlier training step.

A run directory is the ``ROBOT_SF_ARTIFACT_ROOT`` of one ``scripts/training/train_ppo.py`` run:

* ``benchmarks/expert_policies/checkpoints/<policy_id>/<policy_id>_step<N>.zip``: candidates,
* ``benchmarks/ppo_imitation/runs/<run_id>.json``: the run manifest, written when training ends,
* ``benchmarks/ppo_imitation/episodes/<run_id>.jsonl``: the periodic evaluation episodes.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any

from robot_sf.training.ppo_campaign_world import is_development_seed

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping, Sequence
    from pathlib import Path

SUCCESS_MARGIN = 5
SELECTION_SCHEMA = "robot-sf-ppo-checkpoint-selection.v1"
_STEP_PATTERN = re.compile(r"_step(\d+)\.zip$")
_MASTER_NOTE = re.compile(r"^training_master_seed=(\d+)$")

EpisodeRows = list[dict[str, Any]]


class CheckpointSelectionError(ValueError):
    """Raised when the inputs cannot support the declared selection."""


@dataclass(frozen=True)
class Candidate:
    """One checkpoint with its development-panel score."""

    run_label: str
    eval_step: int
    checkpoint_path: Path
    episodes: int
    successes: int
    collisions: int
    score_source: str
    run_id: str | None = None
    master_seed: int | None = None

    def key(self) -> list[object]:
        """Return the short identity used in selection traces."""
        return [self.run_label, self.eval_step]

    def as_record(self) -> dict[str, Any]:
        """Return a JSON-ready mapping."""
        payload = asdict(self)
        payload["checkpoint_path"] = str(self.checkpoint_path)
        return payload


@dataclass(frozen=True)
class DiscoveredRun:
    """Checkpoints and periodic evaluation rows of one finished training run."""

    label: str
    run_dir: Path
    run_id: str
    master_seed: int | None
    checkpoints: dict[int, Path]
    periodic_rows: dict[int, EpisodeRows]


def sha256_file(path: Path) -> str:
    """Return the SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_manifest(run_dir: Path) -> tuple[str, int | None]:
    manifests = sorted((run_dir / "benchmarks/ppo_imitation/runs").glob("*.json"))
    if len(manifests) != 1:
        raise CheckpointSelectionError(
            f"{run_dir}: expected one training run manifest, found {len(manifests)}; "
            "a run writes it when training ends, and each run needs its own artifact directory"
        )
    payload = json.loads(manifests[0].read_text(encoding="utf-8"))
    if payload.get("status") != "completed":
        raise CheckpointSelectionError(f"{manifests[0]}: training run is not completed")
    master = None
    for note in payload.get("notes", ()):
        match = _MASTER_NOTE.match(str(note))
        if match:
            master = int(match.group(1))
    return str(payload.get("run_id") or manifests[0].stem), master


def _read_periodic_rows(path: Path) -> dict[int, EpisodeRows]:
    rows: dict[int, EpisodeRows] = {}
    if not path.is_file():
        return rows
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        if record.get("split", "evaluation") != "evaluation" or record.get("eval_step") is None:
            continue
        rows.setdefault(int(record["eval_step"]), []).append(record)
    return rows


def discover_run(run_dir: Path, *, policy_id: str, label: str) -> DiscoveredRun:
    """Find the candidates and periodic evaluation rows of one finished run.

    Returns:
        The run's step checkpoints (best and final copies excluded) and its evaluation rows.
    """
    run_dir = run_dir.resolve()
    run_id, master = _read_manifest(run_dir)
    checkpoint_dir = run_dir / "benchmarks/expert_policies/checkpoints" / policy_id
    checkpoints = {}
    for path in sorted(checkpoint_dir.glob(f"{policy_id}_step*.zip")):
        match = _STEP_PATTERN.search(path.name)
        if match and path.name == f"{policy_id}_step{match.group(1)}.zip":
            checkpoints[int(match.group(1))] = path
    if not checkpoints:
        raise CheckpointSelectionError(f"{checkpoint_dir}: no step checkpoints for {policy_id}")
    episode_log = run_dir / "benchmarks/ppo_imitation/episodes" / f"{run_id}.jsonl"
    return DiscoveredRun(
        label=label,
        run_dir=run_dir,
        run_id=run_id,
        master_seed=master,
        checkpoints=checkpoints,
        periodic_rows=_read_periodic_rows(episode_log),
    )


def _count(rows: Iterable[Mapping[str, Any]], *, where: str) -> tuple[int, int, int]:
    episodes = successes = collisions = 0
    for row in rows:
        if not is_development_seed(row.get("seed")):
            raise CheckpointSelectionError(f"{where}: episode seed is not a development seed")
        metrics = row.get("metrics", {})
        episodes += 1
        successes += int(float(metrics.get("success_rate", 0.0)) >= 0.5)
        collisions += int(float(metrics.get("collision_rate", 0.0)) >= 0.5)
    return episodes, successes, collisions


def score_candidates(
    runs: Sequence[DiscoveredRun],
    *,
    expected_episodes: int,
    source: str,
    evaluate: Callable[[Path, int], EpisodeRows] | None = None,
) -> list[Candidate]:
    """Score every candidate on the development panel.

    ``source`` is ``periodic`` (use only the rows written during training), ``reevaluate`` (rerun
    the panel for every checkpoint) or ``auto`` (periodic rows where present, rerun otherwise).

    Returns:
        Candidates in run order, then step order.
    """
    if source not in {"periodic", "reevaluate", "auto"}:
        raise CheckpointSelectionError(f"unknown score source {source!r}")
    candidates = []
    for run in runs:
        for step, path in sorted(run.checkpoints.items()):
            rows = None if source == "reevaluate" else run.periodic_rows.get(step)
            score_source = "periodic"
            if rows is None:
                if source == "periodic" or evaluate is None:
                    raise CheckpointSelectionError(
                        f"{run.label}: no periodic evaluation rows for step {step}; "
                        "rerun with --source auto or --source reevaluate"
                    )
                rows = evaluate(path, step)
                score_source = "reevaluated"
            where = f"{run.label} step {step}"
            episodes, successes, collisions = _count(rows, where=where)
            if episodes != expected_episodes:
                raise CheckpointSelectionError(
                    f"{where}: {episodes} episodes, expected {expected_episodes}"
                )
            candidates.append(
                Candidate(
                    run_label=run.label,
                    eval_step=step,
                    checkpoint_path=path,
                    episodes=episodes,
                    successes=successes,
                    collisions=collisions,
                    score_source=score_source,
                    run_id=run.run_id,
                    master_seed=run.master_seed,
                )
            )
    return candidates


def select_candidate(
    candidates: Sequence[Candidate], *, margin: int = SUCCESS_MARGIN
) -> tuple[Candidate, dict[str, Any]]:
    """Apply the declared rule.

    Candidates with at least ``max_successes - margin`` successes form the band. The band member
    with the fewest collisions wins; a remaining tie goes to more successes, then to the earlier
    step. A tie that survives all three keys is resolved by input order and reported.

    Returns:
        The selected candidate and a trace of the decision.
    """
    if not candidates:
        raise CheckpointSelectionError("no candidates to select from")
    if len({candidate.episodes for candidate in candidates}) != 1:
        raise CheckpointSelectionError("candidates must be scored on the same number of episodes")
    leader = max(candidate.successes for candidate in candidates)
    floor = leader - margin
    band = [candidate for candidate in candidates if candidate.successes >= floor]

    def order(candidate: Candidate) -> tuple[int, int, int]:
        return (candidate.collisions, -candidate.successes, candidate.eval_step)

    ranked = sorted(band, key=order)  # stable: input order breaks full ties
    selected = ranked[0]
    tied = [candidate.key() for candidate in ranked if order(candidate) == order(selected)]
    return selected, {
        "max_successes": leader,
        "band_floor": floor,
        "band": [candidate.key() for candidate in band],
        "unresolved_tie": tied if len(tied) > 1 else [],
    }


def stage_selected_checkpoint(source: Path, *, model_id: str, cache_root: Path) -> tuple[Path, str]:
    """Copy the selected checkpoint to the registry's local path and write its checksum.

    The target follows the registry convention ``<cache_root>/<model_id>/<model_id>-model.zip``.
    An existing target with other bytes is never overwritten.

    Returns:
        The staged path and its SHA-256 digest.
    """
    digest = sha256_file(source)
    target = cache_root / model_id / f"{model_id}-model.zip"
    if target.exists():
        if sha256_file(target) != digest:
            raise CheckpointSelectionError(
                f"{target} already holds a different checkpoint; move it away first"
            )
    else:
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    target.with_name(target.name + ".sha256").write_text(
        f"{digest}  {target.name}\n", encoding="utf-8"
    )
    return target, digest


__all__ = [
    "SELECTION_SCHEMA",
    "SUCCESS_MARGIN",
    "Candidate",
    "CheckpointSelectionError",
    "DiscoveredRun",
    "discover_run",
    "score_candidates",
    "select_candidate",
    "sha256_file",
    "stage_selected_checkpoint",
]
