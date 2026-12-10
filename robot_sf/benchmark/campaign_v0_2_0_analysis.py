"""Compute the pre-declared 0.2.0 campaign analysis from a camera-ready run directory.

The plan lives in ``configs/benchmarks/campaign_v0_2_0_analysis.md``; every choice here
cites it. The module reads the runner's own files (``campaign_manifest.json``,
``preflight/preview_scenarios.json``, ``reports/campaign_summary.json``,
``reports/campaign_integrity.json``, ``runs/<planner>__<kinematics>/{episodes.jsonl,
summary.json}`` and, when present, ``episode_inventory.json``). It refuses to compute
anything when the inventory, the commit or the arm availability is wrong, and never prints
seed values in a refusal.

Outputs: ``analysis.json`` (every number), ``tables.md`` and two or three figures.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import warnings
from collections import Counter
from dataclasses import dataclass, field
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from loguru import logger

from robot_sf.benchmark.aggregate import filter_evidence_eligible_records
from robot_sf.benchmark.camera_ready._util import _sha256_payload
from robot_sf.benchmark.fallback_policy import summarize_benchmark_availability
from robot_sf.benchmark.infeasible_probe_safe_failure import (
    PROBE_SCENARIO_IDS,
    SAFE_FAILURE,
    classify_probe_row,
)
from robot_sf.benchmark.map_runner.contact_attribution import REST_SPEED_M_S
from robot_sf.common.comfort import COMFORT_FORCE_THRESHOLD
from robot_sf.ped_npc.ped_robot_force import TTC_MAX_ACCELERATION_M_S2

SCHEMA_VERSION = "campaign-v0.2.0-analysis.v2"
PLAN_PATH = Path("configs/benchmarks/campaign_v0_2_0_analysis.md")
_REPO_ROOT = Path(__file__).resolve().parents[2]

# Plan, "Comparisons and reading": 300 draws, paired 95% percentile intervals.
BOOTSTRAP_DRAWS = 300
BOOTSTRAP_CONFIDENCE = 0.95
# Plan: flag completion/timeout shifts of >= 2 points and collision shifts of >= 1 point.
COMPLETION_TIMEOUT_THRESHOLD = 0.02
COLLISION_THRESHOLD = 0.01
# A recorded peak above the 2.9 m/s^2 cap (beyond 1e-9) is an evidence failure: the heading
# weight is at most 1, so no recorded force can exceed the cap. The plan no longer reports the
# share of peaks at the cap; the records lack the pre-weight state that decides whether the cap
# binds (plan, force section).
FORCE_CAP_M_S2 = TTC_MAX_ACCELERATION_M_S2
FORCE_CAP_TOLERANCE = 1e-9
# Plan, force section: split force by robot motion at the contact-attribution rest speed, so
# "at rest" means the same in both places (robot_sf/benchmark/map_runner/contact_attribution.py).
ROBOT_REST_SPEED_M_S = REST_SPEED_M_S
MOTION_PARTS = ("robot_moving", "robot_at_rest", "total")
# Recorded totals and the per-step sums must agree to this relative tolerance.
STEP_SUM_RTOL = 1e-6
# Ruling R45 (docs/release/0.2.0/interaction_comfort.md): robot-only force above 2.0 m/s^2.
COMFORT_DEFINITION = "recorded_robot_pedestrian_force_magnitude"
# Plan, "Constrained passage": the seven width-scaled cells (#10722).
PASSAGE_CELLS = (
    "classic_doorway_low_scaled_v1",
    "classic_doorway_medium_scaled_v1",
    "classic_doorway_high_scaled_v1",
    "classic_bottleneck_low_scaled_v1",
    "classic_bottleneck_medium_scaled_v1",
    "classic_bottleneck_high_scaled_v1",
    "francis2023_narrow_hallway_scaled_v1",
)
COMPARISONS = ("speed_spread", "legacy_plant", "legacy_planner_caps")
ALLOWED_READINESS = frozenset({"native", "adapter"})
TIMEOUT_TERMINATIONS = frozenset({"max_steps", "truncated"})
RATES = ("completion", "collision", "pedestrian_collision", "wall_collision", "timeout")
CONTACT_CLASSES = ("active", "passive", "passive_friendly")


class AnalysisRefused(RuntimeError):
    """Raised when the inputs fail a completeness or integrity check."""

    def __init__(self, blockers: list[dict[str, Any]]) -> None:
        """Keep the machine-readable blockers next to a short message."""
        self.blockers = blockers
        codes = sorted({blocker["code"] for blocker in blockers})
        super().__init__(f"analysis refused: {', '.join(codes)}")


def _blocker(code: str, **detail: Any) -> dict[str, Any]:
    return {"code": code, **detail}


@dataclass
class Campaign:
    """One campaign directory with its rows indexed by planner."""

    root: Path
    manifest: dict[str, Any]
    planners: list[str]
    kinematics: str
    scenarios: list[str]
    seeds: list[int]
    rows: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    summaries: dict[str, dict[str, Any]] = field(default_factory=dict)
    inventory_keys: list[tuple[str, str, str, int]] | None = None
    seed_source: str = "manifest"


# ---------------------------------------------------------------- loading


def _read_json(path: Path, blockers: list[dict[str, Any]]) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        blockers.append(_blocker("unreadable_input", file=path.name, error=type(exc).__name__))
        return None


def _seed_set_from_file(path: Path, name: Any, blockers: list[dict[str, Any]]) -> list[int]:
    try:
        payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError) as exc:
        blockers.append(_blocker("unreadable_input", file=path.name, error=type(exc).__name__))
        return []
    listed = payload.get(name) if isinstance(payload, dict) else None
    if not isinstance(listed, list):
        blockers.append(_blocker("missing_seed_list", source="seed_set_file"))
        return []
    return [int(seed) for seed in listed]


def resolve_seeds(
    manifest: dict[str, Any],
    inventory_keys: list[tuple[str, str, str, int]] | None,
    seed_set_file: Path | None = None,
) -> tuple[list[int], str]:
    """Return the campaign's ordered seed list and where it came from.

    A strict named seed set (``expected_seed_set_size``) makes the runner record only
    ``resolved_seeds_sha256`` (``camera_ready/_util.py``). The seeds then come from the
    episode inventory keys (sorted), or in their recorded order from ``seed_set_file``, and
    must hash to the recorded digest. The seed set must equal the inventory's seed set.

    Raises:
        AnalysisRefused: ``missing_seed_list`` when no source gives seeds, ``seed_list_mismatch``
            when the list differs from the digest or from the inventory (no seed values).
    """
    policy = manifest.get("seed_policy") or {}
    blockers: list[dict[str, Any]] = []
    inventory_seeds = (
        sorted({int(key[3]) for key in inventory_keys}) if inventory_keys is not None else None
    )
    listed = policy.get("resolved_seeds")
    digest = policy.get("resolved_seeds_sha256")
    if listed is not None:  # an explicitly empty list is refused below, never replaced
        seeds, source = [int(seed) for seed in listed], "manifest"
    elif seed_set_file is not None:
        seeds = _seed_set_from_file(seed_set_file, policy.get("seed_set"), blockers)
        source = "seed_set_file"
    else:
        seeds, source = list(inventory_seeds or []), "episode_inventory"
    if not seeds:
        blockers.append(_blocker("missing_seed_list", source=source))
    elif listed is None:
        if digest is None:
            blockers.append(_blocker("missing_seed_list", detail="no seeds and no seed digest"))
        elif _sha256_payload(seeds) != digest:
            blockers.append(
                _blocker(
                    "seed_list_mismatch",
                    source=source,
                    detail="sha256 differs from resolved_seeds_sha256; pass --seed-set-file "
                    "when the seed set is not in ascending order",
                )
            )
    if seeds and inventory_seeds is not None and set(seeds) != set(inventory_seeds):
        blockers.append(
            _blocker("seed_list_mismatch", source=source, detail="differs from inventory seeds")
        )
    if blockers:
        raise AnalysisRefused(blockers)
    return seeds, source


def load_campaign(root: Path, *, seed_set_file: Path | None = None) -> Campaign:
    """Read a campaign directory; refuse when a required file, arm or seed list is missing.

    Returns:
        The loaded campaign.
    """
    blockers: list[dict[str, Any]] = []
    manifest = _read_json(root / "campaign_manifest.json", blockers)
    preview = _read_json(root / "preflight" / "preview_scenarios.json", blockers)
    if blockers:
        raise AnalysisRefused(blockers)
    if preview.get("truncated"):
        raise AnalysisRefused([_blocker("truncated_scenario_preview")])
    kinematics_matrix = manifest.get("kinematics_matrix") or ["differential_drive"]
    if len(kinematics_matrix) != 1:
        raise AnalysisRefused([_blocker("unsupported_kinematics_matrix")])
    planners = [
        str(p["key"]) for p in manifest.get("planners", []) if p.get("enabled", True) is not False
    ]
    campaign = Campaign(
        root=root,
        manifest=manifest,
        planners=planners,
        kinematics=str(kinematics_matrix[0]),
        scenarios=[str(s["name"]) for s in preview.get("scenarios", [])],
        seeds=[],
    )
    inventory_path = root / "episode_inventory.json"
    if inventory_path.exists():
        inventory = _read_json(inventory_path, blockers)
        if inventory is None:
            raise AnalysisRefused(blockers)
        campaign.inventory_keys = [
            (str(k[0]), str(k[1]), str(k[2]), int(k[3])) for k in inventory["episode_keys"]
        ]
    campaign.seeds, campaign.seed_source = resolve_seeds(
        manifest, campaign.inventory_keys, seed_set_file
    )
    for planner in planners:
        arm_dir = root / "runs" / f"{planner}__{campaign.kinematics}"
        episodes, summary = arm_dir / "episodes.jsonl", arm_dir / "summary.json"
        if not episodes.is_file() or not summary.is_file():
            blockers.append(_blocker("missing_arm", arm=planner))
            continue
        try:
            campaign.rows[planner] = [
                json.loads(line)
                for line in episodes.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
        except json.JSONDecodeError:
            blockers.append(_blocker("unreadable_input", arm=planner, file="episodes.jsonl"))
        campaign.summaries[planner] = _read_json(summary, blockers) or {}
    if blockers:
        raise AnalysisRefused(blockers)
    return campaign


# ---------------------------------------------------------------- integrity


def _manifest_commit(manifest: dict[str, Any]) -> str:
    git = manifest.get("git")
    return str(git.get("commit") if isinstance(git, dict) else manifest.get("git_hash", ""))


def _expected_keys(campaign: Campaign) -> set[tuple[str, str, str, int]]:
    if campaign.inventory_keys is not None:
        return set(campaign.inventory_keys)
    return {
        (planner, campaign.kinematics, scenario, seed)
        for planner in campaign.planners
        for scenario in campaign.scenarios
        for seed in campaign.seeds
    }


def _row_problems(row: dict[str, Any], expected_commit: str) -> list[str]:
    problems = []
    if str(row.get("git_hash", "")) != expected_commit:
        problems.append("wrong_head")
    termination = str(row.get("termination_reason", ""))
    ledger = (row.get("event_ledger") or {}).get("exact_events") or {}
    if termination == "error" or ledger.get("invalid_run") is True:
        problems.append("invalid_episode")
    integrity = row.get("integrity") or {}
    if integrity.get("contradictions"):
        problems.append("contradictory_outcome")
    if (integrity.get("effective_view") or {}).get("degraded") is True:
        problems.append("degraded_episode")
    profile = (row.get("metric_parameters") or {}).get("threshold_profile") or {}
    if (
        profile.get("comfort_force_definition") != COMFORT_DEFINITION
        or profile.get("comfort_force_threshold") != COMFORT_FORCE_THRESHOLD
    ):
        problems.append("comfort_definition_mismatch")
    identity = row.get("campaign_episode_identity")
    if isinstance(identity, dict) and identity.get("episode_key") is not None:
        key = identity["episode_key"]
        if [str(key[2]), int(key[3])] != [str(row.get("scenario_id")), row.get("seed")]:
            problems.append("retained_identity_mismatch")
    return problems


def _summary_exclusions(campaign: Campaign) -> list[dict[str, Any]]:
    """Refuse when the runner's own campaign summary reports excluded episodes.

    Returns:
        One ``episodes_excluded`` blocker per planner row with a nonzero count.
    """
    path = campaign.root / "reports" / "campaign_summary.json"
    if not path.is_file():
        return []
    blockers: list[dict[str, Any]] = []
    payload = _read_json(path, blockers) or {}
    rows = payload.get("planner_rows") if isinstance(payload, dict) else None
    for entry in rows if isinstance(rows, list) else []:
        excluded = _finite(entry.get("episodes_excluded")) if isinstance(entry, dict) else None
        if excluded:
            blockers.append(
                _blocker(
                    "episodes_excluded",
                    arm=str(entry.get("planner_key") or entry.get("planner") or "unknown"),
                    episodes=int(excluded),
                    source="campaign_summary.json",
                )
            )
    return blockers


def _seed_blockers(
    seeds: list[int], observed: Counter[tuple[str, str, str, int]]
) -> list[dict[str, Any]]:
    if not seeds:
        return [_blocker("missing_seed_list")]
    registered_seeds = set(seeds)
    observed_seeds = {key[3] for key in observed}
    if registered_seeds == observed_seeds:
        return []
    return [
        _blocker(
            "seed_list_mismatch",
            missing=len(registered_seeds - observed_seeds),
            unexpected=len(observed_seeds - registered_seeds),
        )
    ]


def check_integrity(  # noqa: C901, PLR0912
    campaign: Campaign, *, expected_commit: str, expected_episodes: int | None = None
) -> dict[str, Any]:
    """Check keys, commit, arm availability and row validity before any aggregation.

    Returns:
        A summary of the checks that passed.

    Raises:
        AnalysisRefused: listing every failed check (counts and names, never seed values).
    """
    blockers: list[dict[str, Any]] = []
    if _manifest_commit(campaign.manifest) != expected_commit:
        blockers.append(_blocker("wrong_head", source="campaign_manifest"))
    # The runner records whether every row witnessed its effective plant and observation.
    if campaign.manifest.get("effective_physics_status") != "complete":
        blockers.append(
            _blocker(
                "effective_physics_incomplete",
                status=campaign.manifest.get("effective_physics_status"),
            )
        )
    integrity_report = campaign.root / "reports" / "campaign_integrity.json"
    if integrity_report.exists():
        status = (_read_json(integrity_report, blockers) or {}).get("status")
        if status != "valid":
            blockers.append(_blocker("runner_integrity_invalid", status=status))
    else:
        blockers.append(_blocker("missing_runner_integrity_report"))
    expected = _expected_keys(campaign)
    if campaign.inventory_keys is None and expected_episodes is None:
        blockers.append(_blocker("missing_episode_registration"))
    if expected_episodes is not None and len(expected) != expected_episodes:
        blockers.append(
            _blocker("episode_count_mismatch", expected=expected_episodes, registered=len(expected))
        )
    observed: Counter[tuple[str, str, str, int]] = Counter()
    readiness: dict[str, str] = {}
    row_commits: set[str] = set()
    for planner, rows in campaign.rows.items():
        row_commits.update(str(row.get("git_hash", "")) for row in rows)
        # aggregate.py drops invalid spawns from table denominators without a trace; any such
        # row would shrink a denominator here too, so the analysis refuses instead.
        _, excluded = filter_evidence_eligible_records(rows)
        if excluded:
            blockers.append(_blocker("episodes_excluded", arm=planner, episodes=excluded))
        availability = summarize_benchmark_availability(campaign.summaries.get(planner))
        readiness[planner] = availability.readiness_status
        if (
            availability.availability_status != "available"
            or availability.readiness_status not in ALLOWED_READINESS
        ):
            blockers.append(
                _blocker(
                    "arm_not_available",
                    arm=planner,
                    readiness=availability.readiness_status,
                    availability=availability.availability_status,
                )
            )
        problem_counts: Counter[str] = Counter()
        for row in rows:
            seed = row.get("seed")
            observed[(planner, campaign.kinematics, str(row.get("scenario_id")), seed)] += 1
            problem_counts.update(_row_problems(row, expected_commit))
        for code, count in sorted(problem_counts.items()):
            blockers.append(_blocker(code, arm=planner, episodes=count))
    if len(row_commits) > 1:
        blockers.append(_blocker("mixed_git_hash", commits=len(row_commits)))
    blockers.extend(_summary_exclusions(campaign))
    blockers.extend(_seed_blockers(campaign.seeds, observed))
    missing = expected - observed.keys()
    unexpected = observed.keys() - expected
    duplicates = {key: n for key, n in observed.items() if n > 1}
    for code, keys in (("missing_episodes", missing), ("unexpected_episodes", unexpected)):
        if keys:
            by_cell = Counter((key[0], key[2]) for key in keys)
            blockers.append(
                _blocker(
                    code,
                    episodes=len(keys),
                    cells=[
                        {"arm": a, "scenario": s, "episodes": n} for (a, s), n in by_cell.items()
                    ],
                )
            )
    if duplicates:
        blockers.append(
            _blocker("duplicate_episodes", episodes=sum(n - 1 for n in duplicates.values()))
        )
    if blockers:
        raise AnalysisRefused(blockers)
    return {
        "commit": expected_commit,
        "registered_episodes": len(expected),
        "observed_episodes": sum(observed.values()),
        "key_source": "episode_inventory.json" if campaign.inventory_keys else "manifest",
        "seed_source": campaign.seed_source,
        "row_commits": len(row_commits),
        "episodes_excluded": 0,
        "rate_source": "runs/<arm>/episodes.jsonl (summary.json only for arm availability)",
        "arm_readiness": readiness,
        "runner_integrity": "valid",
    }


# ---------------------------------------------------------------- per-episode values


def _finite(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def episode_values(row: dict[str, Any]) -> dict[str, Any]:
    """Return the outcome, travel-time, force and contact values of one episode row."""
    outcome = row.get("outcome") or {}
    metrics = row.get("metrics") or {}
    collision = outcome.get("collision_event") is True
    pedestrian = (_finite(metrics.get("ped_collision_count")) or 0) > 0
    wall = (_finite(metrics.get("wall_collisions")) or 0) > 0 or (
        _finite(metrics.get("obstacle_collision_count")) or 0
    ) > 0
    completion = outcome.get("route_complete") is True
    dt = (((row.get("effective_physics") or {}).get("integration")) or {}).get("dt_s")
    steps = _finite(row.get("steps"))
    contact = row.get("first_pedestrian_contact")
    if isinstance(contact, dict) and contact:
        contact_class = contact.get("classification") or "unclassified"
    else:
        contact_class = "no_contact"
    return {
        "completion": float(completion),
        "collision": float(collision),
        "pedestrian_collision": float(collision and pedestrian),
        "wall_collision": float(collision and wall),
        "timeout": float(str(row.get("termination_reason")) in TIMEOUT_TERMINATIONS),
        "travel_time_s": steps * float(dt) if completion and steps is not None and dt else None,
        "impulse": _finite(metrics.get("robot_force_impulse_total")),
        "peak": _finite(metrics.get("robot_force_peak")),
        "comfort_events": _finite(metrics.get("force_exceed_events")),
        "comfort_exposure": _finite(metrics.get("comfort_exposure")),
        "contact_class": contact_class,
    }


# ---------------------------------------------------------------- per-step force split


def _step_robot_speed(frame: dict[str, Any]) -> float | None:
    """Robot speed of one post-step frame, read as contact attribution reads it.

    The signed plant speed comes first (its magnitude); the velocity norm is the fallback.

    Returns:
        The speed in m/s, or None when the frame records neither.
    """
    robot = frame.get("robot") if isinstance(frame, dict) else None
    if not isinstance(robot, dict):
        return None
    forward = _finite(robot.get("forward_speed_m_s"))
    if forward is not None:
        return abs(forward)
    velocity = robot.get("velocity")
    if isinstance(velocity, list) and len(velocity) == 2:
        speed = _finite(math.hypot(*(float(v) for v in velocity)))
        return speed
    return None


def step_split(trace: dict[str, Any], dt: float) -> dict[str, dict[str, float]] | None:
    """Split one episode's robot force into steps with the robot moving and at rest.

    ``trace["robot_force_samples"]`` holds one sample per step; ``trace["steps"]`` holds the
    reset frame and then one post-step frame per step. Sample ``t`` pairs with post-step
    frame ``t`` (``steps[t + 1]``), the same alignment the episode metrics use. A step is at
    rest when the robot speed is below ``ROBOT_REST_SPEED_M_S``.

    Returns:
        Impulse (m/s), comfort events and comfort exposure per part, or None when the trace
        has no force samples or a step without a robot speed.

    Raises:
        ValueError: when samples and frames are not aligned.
    """
    samples = trace.get("robot_force_samples")
    frames = trace.get("steps")
    if not isinstance(samples, list) or not samples or not isinstance(frames, list):
        return None
    if len(frames) != len(samples) + 1:
        raise ValueError("force samples and post-step frames are not aligned")
    speeds = [_step_robot_speed(frame) for frame in frames[1:]]
    if any(speed is None for speed in speeds):
        return None
    slots = max(len(sample.get("forces") or []) for sample in samples)
    cells = slots * len(samples)
    parts = {name: {"impulse": 0.0, "events": 0.0} for name in MOTION_PARTS}
    for sample, speed in zip(samples, speeds, strict=True):
        forces = np.asarray(sample.get("forces") or [], dtype=float).reshape(-1, 2)
        magnitude = np.linalg.norm(forces, axis=-1)
        if not np.isfinite(magnitude).all():
            return None
        part = "robot_moving" if speed >= ROBOT_REST_SPEED_M_S else "robot_at_rest"
        impulse = float(magnitude.sum() * dt)
        events = float(np.count_nonzero(magnitude > COMFORT_FORCE_THRESHOLD))
        for name in (part, "total"):
            parts[name]["impulse"] += impulse
            parts[name]["events"] += events
    for values in parts.values():
        values["exposure"] = values["events"] / cells if cells else 0.0
    return parts


def _load_trajectory(
    arm_dir: Path, row: dict[str, Any]
) -> tuple[dict[str, Any] | None, str | None]:
    """Read the gzip trajectory sidecar a row references and check its digest.

    Returns:
        The trace and None, or None and a blocker code.
    """
    reference = row.get("episode_trajectory")
    if not isinstance(reference, dict) or not reference.get("path"):
        return None, None
    path = arm_dir / str(reference["path"])
    try:
        compressed = path.read_bytes()
    except OSError:
        return None, "missing_step_record"
    if hashlib.sha256(compressed).hexdigest() != reference.get("sha256"):
        return None, "step_record_digest_mismatch"
    try:
        return json.loads(gzip.decompress(compressed)), None
    except (OSError, ValueError):
        return None, "unreadable_step_record"


def _agrees(recorded: float | None, summed: float) -> bool:
    return recorded is None or math.isclose(recorded, summed, rel_tol=STEP_SUM_RTOL, abs_tol=1e-9)


def attach_step_splits(campaign: Campaign, grid: dict) -> None:
    """Attach the moving/at-rest force split to each episode in ``grid``.

    Raises:
        AnalysisRefused: when a referenced sidecar is missing, altered or misaligned, or its
            per-step sums disagree with the recorded impulse or comfort-event count.
    """
    blockers: Counter[tuple[str, str]] = Counter()
    for planner, by_scenario in grid.items():
        arm_dir = campaign.root / "runs" / f"{planner}__{campaign.kinematics}"
        for by_seed in by_scenario.values():
            for values in by_seed.values():
                row = values["row"]
                values["split"] = None
                trace, problem = _load_trajectory(arm_dir, row)
                if problem:
                    blockers[(problem, planner)] += 1
                    continue
                if trace is None:
                    continue
                dt = _finite(
                    (((row.get("effective_physics") or {}).get("integration")) or {}).get("dt_s")
                )
                dt = dt or _finite(trace.get("dt"))
                try:
                    split = step_split(trace, float(dt)) if dt else None
                except ValueError:
                    blockers[("step_record_misaligned", planner)] += 1
                    continue
                if split is not None and not (
                    _agrees(values["impulse"], split["total"]["impulse"])
                    and _agrees(values["comfort_events"], split["total"]["events"])
                ):
                    blockers[("step_record_mismatch", planner)] += 1
                    continue
                values["split"] = split
    if blockers:
        raise AnalysisRefused(
            [_blocker(code, arm=arm, episodes=n) for (code, arm), n in sorted(blockers.items())]
        )


# ---------------------------------------------------------------- statistics


def equal_weight_mean(values_by_scenario: dict[str, list[float]]) -> float | None:
    """Mean over seeds within each scenario, then the unweighted mean of scenario means.

    Returns:
        The equal-weighted mean, or None when no scenario has a value.
    """
    means = [float(np.mean(v)) for v in values_by_scenario.values() if len(v)]
    return float(np.mean(means)) if means else None


def cube_estimate(cube: np.ndarray) -> np.ndarray:
    """Return the equal-weighted mean per planner of a (planner, scenario, seed) array.

    NaN entries (for example missing force traces) are left out of their scenario mean; a
    scenario without values is left out of the planner mean.
    """
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        scenario_means = np.nanmean(cube, axis=-1)
        return np.nanmean(scenario_means, axis=-1)


def seed_bootstrap(
    cube: np.ndarray, *, draws: int, seed: int, confidence: float
) -> list[tuple[float, float]]:
    """Percentile interval per planner from resampling seeds jointly.

    One draw picks seed positions with replacement and applies them to every planner and
    scenario, as the plan prescribes for paired comparisons.

    Returns:
        ``(low, high)`` per planner.
    """
    n_seeds = cube.shape[-1]
    rng = np.random.default_rng(seed)
    index = rng.integers(0, n_seeds, size=(draws, n_seeds))
    stats = np.stack([cube_estimate(cube[..., idx]) for idx in index])
    alpha = (1.0 - confidence) / 2.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        low = np.nanquantile(stats, alpha, axis=0)
        high = np.nanquantile(stats, 1.0 - alpha, axis=0)
    return [(float(lo), float(hi)) for lo, hi in zip(low, high, strict=True)]


def _cube(
    grid: dict[str, dict[str, dict[int, dict[str, Any]]]],
    planners: list[str],
    scenarios: list[str],
    seeds: list[int],
    key: str,
) -> np.ndarray:
    cube = np.full((len(planners), len(scenarios), len(seeds)), np.nan)
    for i, planner in enumerate(planners):
        for j, scenario in enumerate(scenarios):
            for k, seed in enumerate(seeds):
                value = grid[planner][scenario][seed][key]
                if value is not None:
                    cube[i, j, k] = value
    return cube


def _interval(estimate: float, ci: tuple[float, float]) -> dict[str, Any]:
    return {"value": _clean(estimate), "ci95": [_clean(ci[0]), _clean(ci[1])]}


def _clean(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, (np.floating, np.integer)):
        return _clean(value.item())
    return value


def _excludes_zero(ci: tuple[float, float]) -> bool:
    return ci[0] > 0 or ci[1] < 0


# ---------------------------------------------------------------- sections


def _grid(campaign: Campaign) -> dict[str, dict[str, dict[int, dict[str, Any]]]]:
    grid: dict[str, dict[str, dict[int, dict[str, Any]]]] = {}
    for planner, rows in campaign.rows.items():
        for row in rows:
            values = episode_values(row)
            values["row"] = row
            grid.setdefault(planner, {}).setdefault(str(row["scenario_id"]), {})[
                int(row["seed"])
            ] = values
    return grid


def _ranking(values: dict[str, float]) -> list[dict[str, Any]]:
    ordered = sorted(values.items(), key=lambda item: (-item[1], item[0]))
    ranking, rank = [], 0
    previous = None
    for position, (planner, value) in enumerate(ordered, start=1):
        if previous is None or not math.isclose(value, previous, abs_tol=1e-12):
            rank = position
        previous = value
        ranking.append(
            {"planner": planner, "rank": rank, "completion_excluding_probe": _clean(value)}
        )
    return ranking


def main_section(campaign: Campaign, grid: dict, *, seed: int) -> dict[str, Any]:
    """Equal-weighted outcome rates per planner with seed-bootstrap intervals.

    Returns:
        Rates, the completion ranking without the probe, and episode counts.
    """
    planners, scenarios, seeds = campaign.planners, campaign.scenarios, campaign.seeds
    ranked = [s for s in scenarios if s not in PROBE_SCENARIO_IDS]
    out: dict[str, Any] = {p: {"episodes": len(campaign.rows[p])} for p in planners}
    for rate in RATES:
        cube = _cube(grid, planners, scenarios, seeds, rate)
        estimates = cube_estimate(cube)
        cis = seed_bootstrap(
            cube, draws=BOOTSTRAP_DRAWS, seed=seed, confidence=BOOTSTRAP_CONFIDENCE
        )
        for i, planner in enumerate(planners):
            out[planner][rate] = _interval(float(estimates[i]), cis[i])
    basis = {}
    if ranked:
        cube = _cube(grid, planners, ranked, seeds, "completion")
        estimates = cube_estimate(cube)
        cis = seed_bootstrap(
            cube, draws=BOOTSTRAP_DRAWS, seed=seed, confidence=BOOTSTRAP_CONFIDENCE
        )
        for i, planner in enumerate(planners):
            out[planner]["completion_ranking_basis"] = _interval(float(estimates[i]), cis[i])
            basis[planner] = float(estimates[i])
    return {
        "scenarios": len(scenarios),
        "seeds": len(seeds),
        "probe_scenarios_excluded_from_ranking": sorted(set(scenarios) & PROBE_SCENARIO_IDS),
        "planners": out,
        "completion_ranking": _ranking(basis),
    }


def probe_section(campaign: Campaign, grid: dict) -> dict[str, Any]:
    """Classify probe episodes; a zero-contact stop is the intended safe outcome.

    Returns:
        Class counts and the zero-contact stop share per planner.
    """
    probes = [s for s in campaign.scenarios if s in PROBE_SCENARIO_IDS]
    out = {}
    for planner in campaign.planners:
        classes: Counter[str] = Counter()
        for scenario in probes:
            for values in grid[planner][scenario].values():
                classes[classify_probe_row(values["row"])] += 1
        total = sum(classes.values())
        out[planner] = {
            "episodes": total,
            "classes": dict(sorted(classes.items())),
            "zero_contact_stop": classes[SAFE_FAILURE],
            "zero_contact_stop_share": classes[SAFE_FAILURE] / total if total else None,
        }
    return {"scenarios": probes, "planners": out}


def passage_section(campaign: Campaign, grid: dict) -> dict[str, Any]:
    """Per-cell completion and collision for the width-scaled passage cells, then pooled.

    Returns:
        Per-cell rates, the equal-weighted pooled rates and any absent cells.
    """
    present = [c for c in PASSAGE_CELLS if c in campaign.scenarios]
    cells: dict[str, Any] = {}
    pooled: dict[str, Any] = {}
    for planner in campaign.planners:
        per_rate: dict[str, dict[str, list[float]]] = {"completion": {}, "collision": {}}
        for cell in present:
            episodes = list(grid[planner][cell].values())
            cell_rates = {}
            for rate in per_rate:
                values = [e[rate] for e in episodes]
                per_rate[rate][cell] = values
                cell_rates[rate] = float(np.mean(values))
            cells.setdefault(cell, {})[planner] = {**cell_rates, "episodes": len(episodes)}
        pooled[planner] = {rate: equal_weight_mean(per_rate[rate]) for rate in per_rate}
    return {
        "cells": cells,
        "pooled": pooled,
        "absent_cells": [c for c in PASSAGE_CELLS if c not in present],
    }


def _distribution(values: list[float], by_scenario: dict[str, list[float]]) -> dict[str, Any]:
    if not values:
        return {"scenario_mean": None, "median": None, "p90": None}
    return {
        "scenario_mean": equal_weight_mean(by_scenario),
        "median": float(np.median(values)),
        "p90": float(np.percentile(values, 90)),
    }


def _motion_parts(campaign: Campaign, grid: dict, planner: str) -> dict[str, Any]:
    """Summarize impulse, comfort events and exposure with the robot moving and at rest.

    Returns:
        Per-part summaries, the missing step-record count and the at-rest impulse share.
    """
    collected = {
        part: {key: {} for key in ("impulse", "events", "exposure")} for part in MOTION_PARTS
    }
    missing = 0
    for scenario in campaign.scenarios:
        for values in grid[planner][scenario].values():
            split = values.get("split")
            if split is None:
                missing += 1
                continue
            for part in MOTION_PARTS:
                for key in ("impulse", "events", "exposure"):
                    collected[part][key].setdefault(scenario, []).append(split[part][key])
    out: dict[str, Any] = {"missing_step_record": missing}
    for part in MOTION_PARTS:
        impulse = collected[part]["impulse"]
        events = collected[part]["events"]
        out[part] = {
            "impulse": _distribution([v for vs in impulse.values() for v in vs], impulse),
            "comfort_events": {
                "total": float(sum(v for vs in events.values() for v in vs)),
                "scenario_mean_per_episode": equal_weight_mean(events),
                "scenario_mean_exposure": equal_weight_mean(collected[part]["exposure"]),
            },
        }
    total = out["total"]["impulse"]["scenario_mean"]
    rest = out["robot_at_rest"]["impulse"]["scenario_mean"]
    out["at_rest_share_of_impulse"] = rest / total if total else None
    return out


def force_section(campaign: Campaign, grid: dict) -> tuple[dict[str, Any], int]:
    """Robot-to-pedestrian force: impulse with the robot moving (primary), then the rest.

    The primary reading is the impulse while the robot moves; the total and at-rest parts
    stand beside it, and the same three parts are given for comfort events and exposure.
    Peak is secondary. A peak above the cap is an evidence failure.

    Returns:
        The force section and the number of peaks above the cap tolerance.
    """
    out = {}
    above_total = 0
    for planner in campaign.planners:
        impulse: dict[str, list[float]] = {}
        peak: dict[str, list[float]] = {}
        missing = above = 0
        for scenario in campaign.scenarios:
            for values in grid[planner][scenario].values():
                if values["impulse"] is None or values["peak"] is None:
                    missing += 1
                    continue
                impulse.setdefault(scenario, []).append(values["impulse"])
                peak.setdefault(scenario, []).append(values["peak"])
                if values["peak"] > FORCE_CAP_M_S2 + FORCE_CAP_TOLERANCE:
                    above += 1
        above_total += above
        out[planner] = {
            "episodes_with_trace": sum(len(v) for v in impulse.values()),
            "missing_force_trace": missing,
            "recorded_impulse": _distribution([v for vs in impulse.values() for v in vs], impulse),
            "peak": _distribution([v for vs in peak.values() for v in vs], peak),
            "peak_above_cap": above,
            **_motion_parts(campaign, grid, planner),
        }
    return {
        "units": {"impulse": "m/s", "peak": "m/s^2", "comfort_exposure": "events per ped-step"},
        "primary": "robot_moving.impulse",
        "rest_speed_m_s": ROBOT_REST_SPEED_M_S,
        "rest_speed_source": "robot_sf/benchmark/map_runner/contact_attribution.py REST_SPEED_M_S",
        "cap_m_s2": FORCE_CAP_M_S2,
        "cap_tolerance_m_s2": FORCE_CAP_TOLERANCE,
        "comfort_threshold_m_s2": COMFORT_FORCE_THRESHOLD,
        "comfort_definition": COMFORT_DEFINITION,
        "planners": out,
    }, above_total


def contact_section(campaign: Campaign, grid: dict) -> dict[str, Any]:
    """Count first pedestrian contacts by attribution class.

    Returns:
        Counts per planner for active, passive, passive_friendly, unclassified, no contact.
    """
    out = {}
    for planner in campaign.planners:
        counts = Counter(
            values["contact_class"]
            for scenario in campaign.scenarios
            for values in grid[planner][scenario].values()
        )
        out[planner] = {
            name: counts.get(name, 0) for name in (*CONTACT_CLASSES, "unclassified", "no_contact")
        }
    return {
        "note": (
            "Diagnostic; the analysis plan does not pre-declare a reading for these classes. "
            "Classes come from robot_sf/benchmark/map_runner/contact_attribution.py."
        ),
        "planners": out,
    }


# ---------------------------------------------------------------- paired comparisons


def _load_task_groups(path: Path | None) -> dict[str, list[str]]:
    if path is None:
        raise AnalysisRefused([_blocker("missing_task_groups")])
    payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    groups = {
        name: [str(s) for s in payload.get(name) or []]
        for name in ("unchanged", "time_budget_only", "changed")
    }
    if not groups["unchanged"]:
        raise AnalysisRefused([_blocker("missing_task_groups", detail="unchanged group empty")])
    return groups


def _paired_rates(
    main_grid: dict,
    other_grid: dict,
    planners: list[str],
    scenarios: list[str],
    seeds: list[int],
    *,
    seed: int,
) -> dict[str, Any]:
    out: dict[str, Any] = {p: {"paired_episodes": len(scenarios) * len(seeds)} for p in planners}
    for rate in RATES:
        diff = _cube(other_grid, planners, scenarios, seeds, rate) - _cube(
            main_grid, planners, scenarios, seeds, rate
        )
        estimates = cube_estimate(diff)
        cis = seed_bootstrap(
            diff, draws=BOOTSTRAP_DRAWS, seed=seed, confidence=BOOTSTRAP_CONFIDENCE
        )
        threshold = COLLISION_THRESHOLD if "collision" in rate else COMPLETION_TIMEOUT_THRESHOLD
        for i, planner in enumerate(planners):
            delta = float(estimates[i])
            entry = {
                "delta": _clean(delta),
                "ci95": [_clean(cis[i][0]), _clean(cis[i][1])],
                "threshold": threshold,
                "flag": abs(delta) >= threshold - 1e-12 and _excludes_zero(cis[i]),
            }
            if "collision" in rate:
                entry["increase_reported"] = delta > 0
            out[planner][rate] = entry
    for planner in planners:
        pairs = [
            (main_grid[planner][s][k]["travel_time_s"], other_grid[planner][s][k]["travel_time_s"])
            for s in scenarios
            for k in seeds
        ]
        joint = [(a, b) for a, b in pairs if a is not None and b is not None]
        out[planner]["travel_time"] = {
            "joint_successes": len(joint),
            "denominator": len(pairs),
            "median_main_s": float(np.median([a for a, _ in joint])) if joint else None,
            "median_other_s": float(np.median([b for _, b in joint])) if joint else None,
            "median_paired_difference_s": (
                float(np.median([b - a for a, b in joint])) if joint else None
            ),
        }
    return out


def _gap(grid: dict, pair: list[str], scenarios: list[str], seeds: list[int], *, seed: int):
    cube = _cube(grid, pair, scenarios, seeds, "completion")
    diff = cube[:1] - cube[1:]
    estimate = float(cube_estimate(diff)[0])
    ci = seed_bootstrap(diff, draws=BOOTSTRAP_DRAWS, seed=seed, confidence=BOOTSTRAP_CONFIDENCE)[0]
    return estimate, ci


def ranking_reversals(
    main_grid: dict,
    other_grid: dict,
    planners: list[str],
    scenarios: list[str],
    seeds: list[int],
    *,
    seed: int,
) -> list[dict[str, Any]]:
    """Check adjacent planner pairs in the main completion order for a ranking reversal.

    Adjacent means neighbours in the main-condition completion order on the paired seeds
    without the probe. A reversal needs a sign switch, a gap of at least two points in both
    conditions and both paired gap intervals excluding zero.

    Returns:
        One entry per adjacent pair.
    """
    ranked = [s for s in scenarios if s not in PROBE_SCENARIO_IDS]
    completion = cube_estimate(_cube(main_grid, planners, ranked, seeds, "completion"))
    order = [p for _, p in sorted(zip(-completion, planners, strict=True))]
    out = []
    for first, second in pairwise(order):
        pair = [first, second]
        gap_main, ci_main = _gap(main_grid, pair, ranked, seeds, seed=seed)
        gap_other, ci_other = _gap(other_grid, pair, ranked, seeds, seed=seed)
        reversal = (
            np.sign(gap_main) * np.sign(gap_other) < 0
            and min(abs(gap_main), abs(gap_other)) >= COMPLETION_TIMEOUT_THRESHOLD - 1e-12
            and _excludes_zero(ci_main)
            and _excludes_zero(ci_other)
        )
        out.append(
            {
                "pair": pair,
                "gap_main": _clean(gap_main),
                "gap_main_ci95": list(ci_main),
                "gap_other": _clean(gap_other),
                "gap_other_ci95": list(ci_other),
                "reversal": bool(reversal),
            }
        )
    return out


def comparison_section(
    main: Campaign,
    main_grid: dict,
    other: Campaign,
    other_grid: dict,
    *,
    kind: str,
    seed: int,
    task_groups: Path | None,
) -> dict[str, Any]:
    """Paired within-scenario seed comparison of a condition run against main.

    Returns:
        Per-planner shifts with intervals, flags and joint-success travel time.
    """
    blockers = []
    if kind not in COMPARISONS:
        raise AnalysisRefused([_blocker("unknown_comparison", comparison=kind)])
    planners = [p for p in main.planners if p in other.planners]
    if set(other.planners) - set(main.planners) or not planners:
        blockers.append(_blocker("unpaired_comparison", detail="planners outside main"))
    if set(other.seeds) - set(main.seeds) or not other.seeds:
        blockers.append(_blocker("unpaired_comparison", detail="seeds outside main"))
    seeds = [s for s in main.seeds if s in other.seeds]
    if blockers:
        raise AnalysisRefused(blockers)
    result: dict[str, Any] = {
        "kind": kind,
        "paired_planners": planners,
        "paired_seeds": len(seeds),
        "reading": "delta = comparison run minus main on identical scenario and seed keys",
    }
    if kind == "legacy_plant":
        groups = _load_task_groups(task_groups)
        listed = {s for g in groups.values() for s in g}
        unknown = sorted(set(other.scenarios) - listed)
        not_paired = sorted(listed - (set(other.scenarios) & set(main.scenarios)))
        if unknown or not_paired:
            raise AnalysisRefused(
                [_blocker("task_group_mismatch", unlisted=unknown, not_in_both_runs=not_paired)]
            )
        group_sets = {
            "unchanged": sorted(groups["unchanged"]),
            "common": sorted(groups["unchanged"] + groups["time_budget_only"]),
        }
        result["groups"] = {
            name: {
                "scenarios": scen,
                "planners": _paired_rates(main_grid, other_grid, planners, scen, seeds, seed=seed),
            }
            for name, scen in group_sets.items()
        }
        result["changed_tasks"] = {
            scenario: {
                planner: {
                    "completion_delta": float(
                        np.mean([other_grid[planner][scenario][k]["completion"] for k in seeds])
                        - np.mean([main_grid[planner][scenario][k]["completion"] for k in seeds])
                    ),
                    "collision_delta": float(
                        np.mean([other_grid[planner][scenario][k]["collision"] for k in seeds])
                        - np.mean([main_grid[planner][scenario][k]["collision"] for k in seeds])
                    ),
                }
                for planner in planners
            }
            for scenario in sorted(groups["changed"])
        }
        result["new_in_0_2_0"] = sorted(set(main.scenarios) - set(other.scenarios))
        return result
    if set(other.scenarios) - set(main.scenarios):
        raise AnalysisRefused([_blocker("unpaired_comparison", detail="scenarios outside main")])
    scenarios = [s for s in main.scenarios if s in other.scenarios]
    result["paired_scenarios"] = len(scenarios)
    result["planners"] = _paired_rates(main_grid, other_grid, planners, scenarios, seeds, seed=seed)
    if kind == "speed_spread":
        result["ranking_reversals"] = ranking_reversals(
            main_grid, other_grid, planners, scenarios, seeds, seed=seed
        )
    return result


# ---------------------------------------------------------------- top level


def _sha256(path: Path) -> str | None:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


def _bootstrap_seed(campaign: Campaign, override: int | None) -> int:
    if override is not None:
        return override
    seed = (campaign.manifest.get("seed_variability") or {}).get("seed")
    if seed is None:
        raise AnalysisRefused([_blocker("missing_analysis_seed")])
    return int(seed)


def analyze(  # noqa: PLR0913 - one keyword per CLI option
    campaign_root: Path,
    *,
    expected_commit: str,
    expected_episodes: int | None = None,
    compare_root: Path | None = None,
    comparison: str | None = None,
    task_groups: Path | None = None,
    bootstrap_seed: int | None = None,
    compare_expected_episodes: int | None = None,
    seed_set_file: Path | None = None,
) -> dict[str, Any]:
    """Run every integrity check and compute all plan numbers.

    Supply the registered episode count for each input that lacks an episode inventory.

    Returns:
        The analysis payload written as ``analysis.json``.
    """
    main = load_campaign(Path(campaign_root), seed_set_file=seed_set_file)
    main_integrity = check_integrity(
        main, expected_commit=expected_commit, expected_episodes=expected_episodes
    )
    seed = _bootstrap_seed(main, bootstrap_seed)
    grid = _grid(main)
    attach_step_splits(main, grid)
    force, above_cap = force_section(main, grid)
    result: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "plan": {"path": str(PLAN_PATH), "sha256": _sha256(_REPO_ROOT / PLAN_PATH)},
        "inputs": {
            "main": {
                **main_integrity,
                "episodes": sum(len(r) for r in main.rows.values()),
                "planners": main.planners,
                "scenarios": len(main.scenarios),
                "seeds": len(main.seeds),
            }
        },
        "bootstrap": {
            "unit": "seed, drawn jointly across planners and scenarios",
            "draws": BOOTSTRAP_DRAWS,
            "confidence": BOOTSTRAP_CONFIDENCE,
            "method": "percentile",
            "analysis_seed": seed,
        },
        "multiplicity": {
            "correction": "none",
            "basis": (
                "The plan fixes the comparisons and states that the shift thresholds guide "
                "interpretation only; it declares no family-wise correction."
            ),
        },
        "main": main_section(main, grid, seed=seed),
        "probe": probe_section(main, grid),
        "constrained_passage": passage_section(main, grid),
        "force": force,
        "contact_attribution": contact_section(main, grid),
        "evidence_failures": {"peak_above_cap": above_cap},
        "comparison": None,
    }
    if (compare_root is None) != (comparison is None):
        raise AnalysisRefused([_blocker("incomplete_comparison_arguments")])
    if compare_root is not None:
        other = load_campaign(Path(compare_root), seed_set_file=seed_set_file)
        other_integrity = check_integrity(
            other, expected_commit=expected_commit, expected_episodes=compare_expected_episodes
        )
        result["inputs"]["comparison"] = {
            **other_integrity,
            "episodes": sum(len(r) for r in other.rows.values()),
        }
        result["comparison"] = comparison_section(
            main,
            grid,
            other,
            _grid(other),
            kind=str(comparison),
            seed=seed,
            task_groups=task_groups,
        )
    # Post-aggregation recheck: the rows that entered aggregation equal the registered count.
    entered = sum(len(v) for p in grid.values() for v in p.values())
    if entered != main_integrity["registered_episodes"]:
        raise AnalysisRefused([_blocker("aggregation_count_mismatch", entered=entered)])
    result["inputs"]["main"]["aggregated_episodes"] = entered
    return result


# ---------------------------------------------------------------- outputs


def _fmt(value: Any, digits: int = 3) -> str:
    if value is None:
        return "–"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _fmt_ci(entry: dict[str, Any]) -> str:
    lo, hi = entry["ci95"]
    return f"{_fmt(entry.get('value', entry.get('delta')))} [{_fmt(lo)}, {_fmt(hi)}]"


def render_markdown(result: dict[str, Any]) -> str:  # noqa: C901
    """Render the plan's tables as Markdown.

    Returns:
        Markdown text.
    """
    inputs = result["inputs"]["main"]
    lines = [
        "# 0.2.0 campaign analysis",
        "",
        f"Plan: `{result['plan']['path']}` (sha256 `{result['plan']['sha256']}`).",
        f"Commit `{inputs['commit']}`; {inputs['episodes']} episodes, "
        f"{len(inputs['planners'])} planners, {inputs['scenarios']} scenarios, "
        f"{inputs['seeds']} seeds. Intervals: {result['bootstrap']['draws']} seed-bootstrap draws, "
        f"95% percentile. Rates are equal-weighted scenario means.",
        "",
        "## Outcomes",
        "",
        "| Planner | Completion (ranking basis, without probe) | Completion (all) | Collision | "
        "Pedestrian collision | Wall collision | Timeout | Episodes |",
        "| --- | --- | --- | --- | --- | --- | --- | ---: |",
    ]
    planners = result["main"]["planners"]
    for entry in result["main"]["completion_ranking"] or [
        {"planner": p, "rank": "–"} for p in planners
    ]:
        p = entry["planner"]
        row = planners[p]
        basis = row.get("completion_ranking_basis")
        lines.append(
            f"| {entry['rank']}. {p} | {_fmt_ci(basis) if basis else '–'} | "
            + " | ".join(_fmt_ci(row[r]) for r in RATES)
            + f" | {row['episodes']} |"
        )
    lines += ["", "## Safety probe (excluded from the completion ranking)", ""]
    lines += ["| Planner | Zero-contact stops | Share | Classes |", "| --- | ---: | ---: | --- |"]
    for p, entry in result["probe"]["planners"].items():
        lines.append(
            f"| {p} | {entry['zero_contact_stop']} / {entry['episodes']} | "
            f"{_fmt(entry['zero_contact_stop_share'])} | {entry['classes']} |"
        )
    passage = result["constrained_passage"]
    lines += ["", "## Constrained passage (width-scaled cells)", ""]
    lines += [
        "| Cell | Planner | Completion | Collision | Episodes |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for cell, by_planner in passage["cells"].items():
        for p, entry in by_planner.items():
            lines.append(
                f"| {cell} | {p} | {_fmt(entry['completion'])} | {_fmt(entry['collision'])} | "
                f"{entry['episodes']} |"
            )
    for p, entry in passage["pooled"].items():
        lines.append(
            f"| pooled | {p} | {_fmt(entry['completion'])} | {_fmt(entry['collision'])} | |"
        )
    if passage["absent_cells"]:
        lines += ["", f"Cells absent from this run: {', '.join(passage['absent_cells'])}."]
    force = result["force"]
    lines += [
        "",
        "## Force from the robot to pedestrians",
        "",
        "Primary: impulse (m/s) while the robot moves (speed at or above "
        f"{force['rest_speed_m_s']} m/s, the contact-attribution rest speed). Total and at-rest "
        "parts stand beside it. Comfort events: pedestrian-steps with robot force above "
        f"{force['comfort_threshold_m_s2']} m/s²; exposure divides them by pedestrian-steps.",
        "",
        "| Planner | Impulse moving mean | median | P90 | Impulse at rest mean | Impulse total mean "
        "| At-rest share | Events moving / at rest / total | Exposure moving / at rest / total "
        "| Missing step record |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for p, entry in force["planners"].items():
        moving, rest, total = (entry[part] for part in MOTION_PARTS)
        events = " / ".join(
            _fmt(entry[part]["comfort_events"]["total"], 0) for part in MOTION_PARTS
        )
        exposure = " / ".join(
            _fmt(entry[part]["comfort_events"]["scenario_mean_exposure"], 4)
            for part in MOTION_PARTS
        )
        lines.append(
            f"| {p} | {_fmt(moving['impulse']['scenario_mean'])} | "
            f"{_fmt(moving['impulse']['median'])} | {_fmt(moving['impulse']['p90'])} | "
            f"{_fmt(rest['impulse']['scenario_mean'])} | {_fmt(total['impulse']['scenario_mean'])} "
            f"| {_fmt(entry['at_rest_share_of_impulse'])} | {events} | {exposure} | "
            f"{entry['missing_step_record']} |"
        )
    lines += [
        "",
        f"Secondary: recorded peak (m/s²). A peak above the {force['cap_m_s2']} m/s² cap is an "
        "evidence failure.",
        "",
        "| Planner | Peak mean | Peak median | Peak P90 | Above cap | Missing trace |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for p, entry in force["planners"].items():
        peak = entry["peak"]
        lines.append(
            f"| {p} | {_fmt(peak['scenario_mean'])} | {_fmt(peak['median'])} | "
            f"{_fmt(peak['p90'])} | {entry['peak_above_cap']} | {entry['missing_force_trace']} |"
        )
    lines += ["", "## First pedestrian contact (diagnostic)", ""]
    lines += [
        "| Planner | Active | Passive | Passive friendly | Unclassified | No contact |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for p, c in result["contact_attribution"]["planners"].items():
        lines.append(
            f"| {p} | {c['active']} | {c['passive']} | {c['passive_friendly']} | "
            f"{c['unclassified']} | {c['no_contact']} |"
        )
    comparison = result["comparison"]
    if comparison:
        lines += ["", f"## Paired comparison: {comparison['kind']}", "", comparison["reading"], ""]
        blocks = (
            {name: g["planners"] for name, g in comparison["groups"].items()}
            if "groups" in comparison
            else {"all paired scenarios": comparison["planners"]}
        )
        for name, by_planner in blocks.items():
            lines += [
                f"### {name}",
                "",
                "| Planner | Δ completion | Δ collision | Δ pedestrian | Δ wall | Δ timeout | "
                "Flags | Median travel time main / other (joint successes) |",
                "| --- | --- | --- | --- | --- | --- | --- | --- |",
            ]
            for p, entry in by_planner.items():
                flags = [r for r in RATES if entry[r]["flag"]]
                tt = entry["travel_time"]
                lines.append(
                    f"| {p} | "
                    + " | ".join(_fmt_ci(entry[r]) for r in RATES)
                    + f" | {', '.join(flags) or '–'} | {_fmt(tt['median_main_s'], 1)} / "
                    f"{_fmt(tt['median_other_s'], 1)} s ({tt['joint_successes']} of "
                    f"{tt['denominator']}) |"
                )
            lines.append("")
        for entry in comparison.get("ranking_reversals", []):
            lines.append(
                f"- {entry['pair'][0]} vs {entry['pair'][1]}: gap main {_fmt(entry['gap_main'])}, "
                f"other {_fmt(entry['gap_other'])}, reversal: {entry['reversal']}"
            )
        for scenario, by_planner in comparison.get("changed_tasks", {}).items():
            lines.append(f"- changed task {scenario}: {by_planner}")
        if comparison.get("new_in_0_2_0"):
            lines.append(f"- 0.2.0-only scenarios: {', '.join(comparison['new_in_0_2_0'])}")
    lines += ["", f"Multiplicity: {result['multiplicity']['basis']}", ""]
    return "\n".join(lines)


_BLUE, _ORANGE, _INK, _MUTED = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e"


def _style(ax: Any) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(_MUTED)
    ax.tick_params(colors=_MUTED, labelcolor=_INK)
    ax.grid(axis="x", color="#e4e3df", linewidth=0.8)
    ax.set_axisbelow(True)


def write_figures(result: dict[str, Any], out_dir: Path) -> list[Path]:
    """Write the outcome, impulse and (with a comparison) paired-shift figures.

    Returns:
        Paths of the written figures.
    """
    import matplotlib  # noqa: PLC0415 - plotting stays optional for the JSON path

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415

    paths = []
    planners = result["main"]["planners"]
    order = [e["planner"] for e in result["main"]["completion_ranking"]] or list(planners)
    y = np.arange(len(order))[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(9, 0.4 * len(order) + 1.6), sharey=True)
    for ax, key, title in (
        (axes[0], "completion_ranking_basis", "Completion (without probe)"),
        (axes[1], "collision", "Collision"),
    ):
        for yi, p in zip(y, order, strict=True):
            entry = planners[p].get(key) or planners[p]["completion"]
            value, (lo, hi) = entry["value"], entry["ci95"]
            if value is None:
                continue
            ax.plot([lo, hi], [yi, yi], color=_BLUE, linewidth=2)
            ax.plot(value, yi, "o", color=_BLUE, markersize=7, markeredgecolor="white")
        ax.set_xlim(-0.02, 1.02)
        ax.set_title(title, color=_INK, loc="left", fontsize=10)
        _style(ax)
    axes[0].set_yticks(y, order)
    axes[0].set_xlabel("equal-weighted scenario rate, 95% seed-bootstrap interval", color=_MUTED)
    fig.tight_layout()
    paths.append(out_dir / "outcomes.png")
    fig.savefig(paths[-1], dpi=150)
    plt.close(fig)

    force = result["force"]["planners"]
    fig, ax = plt.subplots(figsize=(7, 0.4 * len(order) + 1.6))
    for yi, p in zip(y, order, strict=True):
        entry = force[p]["robot_moving"]["impulse"]
        if entry["median"] is None:
            continue
        ax.plot([entry["median"], entry["p90"]], [yi, yi], color=_BLUE, linewidth=2)
        ax.plot(entry["median"], yi, "|", color=_BLUE, markersize=12, markeredgewidth=2)
        ax.plot(entry["scenario_mean"], yi, "o", color=_INK, markersize=6)
    ax.set_yticks(y, order)
    ax.set_xlabel("robot-to-pedestrian impulse with the robot moving (m/s)", color=_MUTED)
    ax.set_title(
        "Impulse while moving: dot = equal-weighted scenario mean, bar = median to P90",
        color=_INK,
        loc="left",
        fontsize=10,
    )
    _style(ax)
    fig.tight_layout()
    paths.append(out_dir / "force_impulse.png")
    fig.savefig(paths[-1], dpi=150)
    plt.close(fig)

    comparison = result.get("comparison")
    if comparison:
        by_planner = (
            comparison["planners"]
            if "planners" in comparison
            else comparison["groups"]["unchanged"]["planners"]
        )
        names = list(by_planner)
        yy = np.arange(len(names))[::-1]
        fig, axes = plt.subplots(1, 2, figsize=(9, 0.4 * len(names) + 1.6), sharey=True)
        for ax, rate, color in ((axes[0], "completion", _BLUE), (axes[1], "collision", _ORANGE)):
            threshold = by_planner[names[0]][rate]["threshold"]
            for edge in (-threshold, threshold):
                ax.axvline(edge, color=_MUTED, linestyle=":", linewidth=1)
            ax.axvline(0, color=_MUTED, linewidth=1)
            for yi, p in zip(yy, names, strict=True):
                entry = by_planner[p][rate]
                ax.plot(entry["ci95"], [yi, yi], color=color, linewidth=2)
                ax.plot(entry["delta"], yi, "o", color=color, markersize=7, markeredgecolor="white")
            ax.set_title(
                f"Δ {rate} ({comparison['kind']} − main)", color=_INK, loc="left", fontsize=10
            )
            _style(ax)
        axes[0].set_yticks(yy, names)
        fig.tight_layout()
        paths.append(out_dir / "paired_shifts.png")
        fig.savefig(paths[-1], dpi=150)
        plt.close(fig)
    return paths


def write_outputs(result: dict[str, Any], out_dir: Path) -> list[Path]:
    """Write ``analysis.json``, ``tables.md`` and the figures.

    Returns:
        Every written path.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    figures = write_figures(result, out_dir)
    result["figures"] = [path.name for path in figures]
    json_path = out_dir / "analysis.json"
    json_path.write_text(json.dumps(result, indent=2, sort_keys=True, default=_clean) + "\n")
    md_path = out_dir / "tables.md"
    md_path.write_text(render_markdown(result), encoding="utf-8")
    return [json_path, md_path, *figures]


def build_parser() -> argparse.ArgumentParser:
    """Return the command-line parser."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--campaign-root", type=Path, required=True)
    parser.add_argument("--expected-commit", required=True, help="Frozen campaign commit SHA.")
    parser.add_argument(
        "--expected-episodes",
        type=int,
        default=None,
        help="Registered main episode count (required without an episode inventory).",
    )
    parser.add_argument("--compare-root", type=Path, default=None)
    parser.add_argument("--comparison", choices=COMPARISONS, default=None)
    parser.add_argument(
        "--compare-expected-episodes",
        type=int,
        default=None,
        help="Registered comparison episode count (required without an episode inventory).",
    )
    parser.add_argument(
        "--task-groups",
        type=Path,
        default=None,
        help="YAML with unchanged, time_budget_only and changed scenario lists (legacy_plant).",
    )
    parser.add_argument(
        "--bootstrap-seed",
        type=int,
        default=None,
        help="Analysis seed; defaults to the seed the runner recorded in the manifest.",
    )
    parser.add_argument(
        "--seed-set-file",
        type=Path,
        default=None,
        help="Seed-set YAML; needed only when a strict named seed set is not in ascending "
        "order, so the recorded resolved_seeds_sha256 can be checked.",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the analysis; exit 2 and write ``refusal.json`` when a check fails.

    Returns:
        Process exit code.
    """
    args = build_parser().parse_args(argv)
    try:
        result = analyze(
            args.campaign_root,
            expected_commit=args.expected_commit,
            expected_episodes=args.expected_episodes,
            compare_root=args.compare_root,
            comparison=args.comparison,
            task_groups=args.task_groups,
            bootstrap_seed=args.bootstrap_seed,
            compare_expected_episodes=args.compare_expected_episodes,
            seed_set_file=args.seed_set_file,
        )
    except AnalysisRefused as exc:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        payload = {"schema_version": SCHEMA_VERSION, "status": "refused", "blockers": exc.blockers}
        (args.output_dir / "refusal.json").write_text(json.dumps(payload, indent=2) + "\n")
        logger.error("{}", exc)
        return 2
    for path in write_outputs(result, args.output_dir):
        logger.info("wrote {}", path)
    return 0
