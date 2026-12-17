"""Compute the pre-declared 0.2.0 campaign analysis from a camera-ready run directory.

The plan lives in ``configs/benchmarks/campaign_v0_2_0_analysis.md``; every choice here
cites it. The module reads the runner's own files (``campaign_manifest.json``,
``preflight/preview_scenarios.json``, ``reports/campaign_summary.json``,
``reports/campaign_integrity.json``, ``runs/<planner>__<kinematics>/{episodes.jsonl,
summary.json}`` and, when present, ``episode_inventory.json``). It refuses to compute
anything when the inventory, the commit or the arm availability is wrong, and never prints
seed values in a refusal.

Outputs: ``analysis.json`` (every number), ``tables.md`` and the figures: outcomes and impulse
for each arm from its own rows, plus the paired shifts when a comparison arm is given.

With ``--replacement-root`` the reported main sections take PPO and guarded PPO from the
replacement run (plan, inputs section): its ``ppo_v0_2_0`` and ``guarded_ppo_v0_2_0`` rows stand
under the keys ``ppo`` and ``guarded_ppo``, and the old-weight rows of ``_main`` get their own
labelled sections. Since the plan amendment of 2026-12-14 the 0.2.0 waves run no old-weight PPO;
for such a ``_main`` the replacement rows are added under those keys and no old-weight section
exists.
"""

from __future__ import annotations

import argparse
import dataclasses
import gzip
import hashlib
import json
import math
import warnings
from collections import Counter
from dataclasses import dataclass, field
from itertools import pairwise
from pathlib import Path
from typing import Any, cast

import numpy as np
import yaml
from loguru import logger

from robot_sf.benchmark.aggregate import filter_evidence_eligible_records
from robot_sf.benchmark.algorithm_readiness import (
    has_predictive_alias_collision,
    predictive_planner_key,
)
from robot_sf.benchmark.camera_ready._config import _sanitize_name
from robot_sf.benchmark.camera_ready._util import _sha256_payload
from robot_sf.benchmark.checkpoint_staging_receipt import _registry_checkpoint_sha256
from robot_sf.benchmark.fallback_policy import summarize_benchmark_availability
from robot_sf.benchmark.identity.foundation_register import (
    FOUNDATION_REGISTER_SOURCE,
    compare_episode,
    load_register,
)
from robot_sf.benchmark.infeasible_probe_safe_failure import (
    PROBE_SCENARIO_IDS,
    safe_failure_summary,
)
from robot_sf.benchmark.json_artifacts import json_artifact
from robot_sf.benchmark.map_runner.contact_attribution import REST_SPEED_M_S
from robot_sf.benchmark.spawn_validity import record_has_invalid_spawn
from robot_sf.benchmark.step_zero_provenance import reset_assets_sha256
from robot_sf.common.comfort import COMFORT_FORCE_THRESHOLD
from robot_sf.models.registry import load_registry
from robot_sf.ped_npc.ped_robot_force import (
    POSITION_ONLY_ROBOT_FORCE,
    TTC_MAX_ACCELERATION_M_S2,
    TTC_ROBOT_FORCE,
)

SCHEMA_VERSION = "campaign-v0.2.0-analysis.v6"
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
# The cap belongs to the force law that produced the row, read from the row's effective physics.
# Only the TTC law has one; the legacy position-only law (the legacy_plant arm) has none, so the
# check is "not applicable" there. A row that records no law is checked against the plan cap, so
# a missing record can add an evidence failure but never hide one.
FORCE_LAW_CAPS_M_S2: dict[str, float | None] = {
    TTC_ROBOT_FORCE: TTC_MAX_ACCELERATION_M_S2,
    POSITION_ONLY_ROBOT_FORCE: None,
}
FORCE_LAW_UNRECORDED = "unrecorded"
NOT_APPLICABLE = "not applicable"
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
RADIUS_COMPARISONS = ("radius_030", "radius_040", "radius_045", "ped_radius_025", "ped_radius_030")
PERCEPTION_COMPARISONS = ("obs_noise_010", "perfect_perception")
COMPARISONS = (
    *RADIUS_COMPARISONS,
    "obs_noise_010",
    "latency_200ms",
    "speed_spread",
    "legacy_plant",
    "legacy_planner_caps",
    "ppo_retrained",
    "perfect_perception",
    "ped_inattentive",
    "ped_late_reaction",
    "density_high",
    "main_cvref",
)
# Plan, amendment "constant-velocity reference addenda": _main_cvref is _main restricted to these
# planners, each with the constant-velocity predictor instead of the retrained one.
CV_REFERENCE_PLANNERS = ("prediction_planner", "predictive_cem")
# Readings of comparisons whose delta is not "comparison run minus main" in plain words.
_COMPARISON_READINGS = {
    "perfect_perception": (
        "delta = perfect perception minus implemented perception (main) on identical "
        "scenario and seed keys"
    ),
    "main_cvref": (
        "delta = constant-velocity predictor minus retrained predictor (main) on identical "
        "scenario and seed keys"
    ),
}
# Each paired input runs from its own campaign file. The analysis binds both inputs to their
# campaign-file digests and to the values the foundation register declares for the treatment.
COMPARISON_CONFIG_PATTERN = (
    "configs/benchmarks/paper_experiment_matrix_v2_h600_s30_benchmark_data_v0_2_0_{}.yaml"
)
# Plan, amendment "pedestrians that do not give way": readings of the two yielding arms.
YIELDING_READINGS = {
    "ped_inattentive": {
        "reading": (
            "delta = pedestrians that ignore the robot minus main on identical scenario and "
            "seed keys"
        )
    },
    "ped_late_reaction": {
        "reading": (
            "delta = pedestrians reacting 0.5 s late minus main on identical scenario and seed keys"
        )
    },
}
# Plan, "Retrained learned planners": two arms with one policy per master seed, compared with
# PPO on its existing weights in _main when _main still has it (not since the 2026-12-14
# amendment, which leaves old-weight PPO out of the 0.2.0 waves). Keys follow the addendum campaign
# (paper_experiment_matrix_v2_h600_s30_benchmark_data_v0_2_0_ppo_retrained.yaml, #10747).
PPO_TRANSFER_KEY = "ppo"
PPO_RETRAINED_ARMS = {
    "v3": ("ppo_retrained_v3_a", "ppo_retrained_v3_b"),
    "v4": ("ppo_retrained_v4_a", "ppo_retrained_v4_b"),
}
PPO_V4_V3_MEASURES = ("completion", "collision", "impulse_moving")
# Plan, inputs section: the replacement run (campaign ..._ppo_replacement, #10767) reruns only
# PPO and guarded PPO with the replacement weights; its rows replace these _main keys in the
# reported results. Keys are run keys; both arms share the row field ``algo``.
REPLACEMENT_KEYS = {"ppo": "ppo_v0_2_0", "guarded_ppo": "guarded_ppo_v0_2_0"}
REPLACEMENT_MODEL_ID = "ppo_release_contract_b_v0_2_0_replacement"
DEFAULT_MODEL_REGISTRY = _REPO_ROOT / "model" / "registry.yaml"
# Plan, "0.0.8 plant": a seed pair is state-matched when the step-zero robot pose, active and
# final goal, pedestrian positions and group membership agree. Speeds may differ by design.
STATE_MATCH_FIELDS = {
    "robot_start_or_goal": ("robot_pose", "goal"),
    "pedestrian_starts_or_groups": ("pedestrian_positions_xy_m", "groups"),
}
PAIRING_ARM = "legacy_plant"
# Plan, speed-spread section: the frozen treated-scenario list between these markers.
TREATED_MARKERS = (
    "<!-- speed-spread-treated-scenarios:start -->",
    "<!-- speed-spread-treated-scenarios:end -->",
)
# A masked bootstrap redraws at most this many times per kept draw before refusing.
MAX_REDRAWS_PER_DRAW = 100
ALLOWED_READINESS = frozenset({"native", "adapter"})
TIMEOUT_TERMINATIONS = frozenset({"max_steps", "truncated"})
RATES = ("completion", "collision", "pedestrian_collision", "wall_collision", "timeout")
CONTACT_CLASSES = ("active", "passive", "passive_friendly")
# Plan, "First pedestrian contact": a pedestrian-collision episode without a contact record is
# counted apart from an episode without pedestrian contact.
CONTACT_COUNTS = (*CONTACT_CLASSES, "unclassified", "missing_contact_record", "no_contact")
CONTACT_SPEED_BINS = ("<0.5", "[0.5, 1.0)", "[1.0, 1.5]", ">1.5", "unknown_speed")
# Plan, task-group section: "A missing row, invalid run or model fallback remains visible as an
# evidence failure with its own count." Row problems that make an episode an invalid run or a
# model fallback; each episode counts once per kind.
INVALID_RUN_PROBLEMS = frozenset({"invalid_episode", "invalid_spawn"})
FALLBACK_PROBLEMS = frozenset({"model_fallback"})


class AnalysisRefused(RuntimeError):
    """Raised when the inputs fail a completeness or integrity check."""

    def __init__(
        self,
        blockers: list[dict[str, Any]],
        *,
        evidence_failures: dict[str, int] | None = None,
    ) -> None:
        """Keep the machine-readable blockers and evidence-failure counts with a message."""
        self.blockers = blockers
        self.evidence_failures = evidence_failures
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
    # Campaign-file digest the episode inventory records (the manifest keeps its own copy).
    inventory_config_sha256: str | None = None
    seed_source: str = "manifest"
    # Run directory per planner key when rows come from another campaign (replacement run).
    arm_dirs: dict[str, Path] = field(default_factory=dict)

    def arm_dir(self, planner: str) -> Path:
        """Return the run directory that holds this planner key's rows and step records."""
        directory = f"{_sanitize_name(planner)}__{_sanitize_name(self.kinematics)}"
        return self.arm_dirs.get(planner) or self.root / "runs" / directory


# ---------------------------------------------------------------- loading


def _read_json(path: Path, blockers: list[dict[str, Any]]) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        blockers.append(_blocker("unreadable_input", file=path.name, error=type(exc).__name__))
        return None


def load_named_seed_set(path: Path, name: Any, blockers: list[dict[str, Any]]) -> list[int]:
    """Read the seed list ``name`` from a seed-set YAML file, in file order.

    The file maps set names to integer lists (``seed_sets_v0_2_0.yaml`` format). A problem
    appends an ``unreadable_input`` or ``missing_seed_list`` blocker, which names no seed value,
    and returns an empty list. The RQ3 analysis reads its bootstrap seed through this loader.

    Returns:
        The named seeds as integers, or an empty list when the file or list is unusable.
    """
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
        seeds = load_named_seed_set(seed_set_file, policy.get("seed_set"), blockers)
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


def _planner_alias_blockers(planners: list[str]) -> list[dict[str, Any]]:
    """Return a blocker when one sampling planner appears under both names."""
    if has_predictive_alias_collision(planners):
        return [_blocker("duplicate_planner", planner="predictive_cem")]
    return []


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
    blockers.extend(_planner_alias_blockers(planners))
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
        campaign.inventory_config_sha256 = inventory.get("campaign_config_sha256")
    campaign.seeds, campaign.seed_source = resolve_seeds(
        manifest, campaign.inventory_keys, seed_set_file
    )
    for planner in planners:
        arm_dir = campaign.arm_dir(planner)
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
        # Check multiplicity before conversion to a set. A matching omission from
        # the inventory and the raw rows must not shrink the probe denominator.
        registered = Counter(k for k in campaign.inventory_keys if k[2] in PROBE_SCENARIO_IDS)
        required = Counter(
            (planner, campaign.kinematics, scenario, seed)
            for planner in campaign.planners
            for scenario in campaign.scenarios
            if scenario in PROBE_SCENARIO_IDS
            for seed in campaign.seeds
        )
        if registered != required:
            raise AnalysisRefused([_blocker("invalid_probe_inventory")])
        return set(campaign.inventory_keys)
    return {
        (planner, campaign.kinematics, scenario, seed)
        for planner in campaign.planners
        for scenario in campaign.scenarios
        for seed in campaign.seeds
    }


def _row_problems(
    row: dict[str, Any], expected_commit: str, *, planner: str, kinematics: str
) -> list[str]:
    """Name every problem of one row; planners are keyed by run key, never by ``algo``.

    Returns:
        Problem codes (empty for a valid row).
    """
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
        # Hybrid variants share the row field ``algo``; the retained key's planner and
        # kinematics must name this run's own planner key.
        retained = [str(key[0]), str(key[1]), str(key[2]), int(key[3])]
        if retained != [planner, kinematics, str(row.get("scenario_id")), row.get("seed")]:
            problems.append("retained_identity_mismatch")
    if record_has_invalid_spawn(row):
        problems.append("invalid_spawn")
    foresight = (row.get("algorithm_metadata") or {}).get("foresight_prediction")
    if isinstance(foresight, dict) and foresight.get("evidence_eligible") is False:
        problems.append("model_fallback")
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
    seeds: list[int], observed: Counter[tuple[str, str, str, Any]]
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
    observed: Counter[tuple[str, str, str, Any]] = Counter()
    failures = {"missing_rows": 0, "invalid_runs": 0, "fallbacks": 0}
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
        fallback_arm = availability.readiness_status == "fallback"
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
            problems = set(
                _row_problems(row, expected_commit, planner=planner, kinematics=campaign.kinematics)
            )
            problem_counts.update(problems)
            failures["invalid_runs"] += bool(problems & INVALID_RUN_PROBLEMS)
            failures["fallbacks"] += fallback_arm or bool(problems & FALLBACK_PROBLEMS)
        for code, count in sorted(problem_counts.items()):
            blockers.append(_blocker(code, arm=planner, episodes=count))
    if len(row_commits) > 1:
        blockers.append(_blocker("mixed_git_hash", commits=len(row_commits)))
    blockers.extend(_summary_exclusions(campaign))
    blockers.extend(_seed_blockers(campaign.seeds, observed))
    missing = expected - observed.keys()
    failures["missing_rows"] = len(missing)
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
        raise AnalysisRefused(blockers, evidence_failures=failures)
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
        "evidence_failures": failures,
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
    ped_count = _finite(metrics.get("ped_collision_count"))
    if isinstance(contact, dict) and contact:
        classification = contact.get("classification")
        contact_class = classification if classification in CONTACT_CLASSES else "unclassified"
    elif ped_count is not None and ped_count <= 0:
        contact_class = "no_contact"
    else:
        # A pedestrian contact (or an unreadable count) without the runner's contact record.
        contact_class = "missing_contact_record"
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
        **_force_law_cap(row),
    }


def _force_law_cap(row: dict[str, Any]) -> dict[str, Any]:
    """Return the row's pedestrian-robot force law and the peak cap that law sets (or None)."""
    physics = row.get("effective_physics") or {}
    law = ((physics.get("release_design_parameters") or {}).get("pedestrian_robot_force_law")) or {}
    identity = law.get("identity")
    if not identity:
        return {"force_law": FORCE_LAW_UNRECORDED, "force_cap": FORCE_CAP_M_S2}
    recorded = _finite((law.get("ttc_register") or {}).get("max_acceleration_m_s2"))
    cap = recorded if recorded is not None else FORCE_LAW_CAPS_M_S2.get(str(identity))
    return {"force_law": str(identity), "force_cap": cap}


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
    samples: Any = trace.get("robot_force_samples")
    frames = trace.get("steps")
    if not isinstance(samples, list) or not samples or not isinstance(frames, list):
        return None
    if len(frames) != len(samples) + 1:
        raise ValueError("force samples and post-step frames are not aligned")
    speeds = [_step_robot_speed(frame) for frame in frames[1:]]
    if any(speed is None for speed in speeds):
        return None
    speeds = cast("list[float]", speeds)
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
        arm_dir = campaign.arm_dir(planner)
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


def masked_seed_bootstrap(
    cube: np.ndarray, mask: np.ndarray, *, draws: int, seed: int, confidence: float
) -> tuple[list[tuple[float, float]], int]:
    """Seed bootstrap under a frozen (scenario, seed) pair mask.

    Every draw resamples seed positions jointly for all planners and scenarios, as
    :func:`seed_bootstrap` does. A draw that leaves a scenario with at least one masked-in pair
    without any of them is replaced, so each kept draw weighs the same scenarios.

    Returns:
        ``(low, high)`` per planner and the number of replaced draws.

    Raises:
        AnalysisRefused: ``bootstrap_mask_unsatisfiable`` when replacements do not converge.
    """
    if mask.all():  # nothing to replace: identical to the unmasked bootstrap
        return seed_bootstrap(cube, draws=draws, seed=seed, confidence=confidence), 0
    n_seeds = cube.shape[-1]
    rng = np.random.default_rng(seed)
    needed = mask.any(axis=1)
    stats, replaced = [], 0
    while len(stats) < draws:
        idx = rng.integers(0, n_seeds, size=n_seeds)
        if not np.all(mask[:, idx].any(axis=1) | ~needed):
            replaced += 1
            if replaced > MAX_REDRAWS_PER_DRAW * draws:
                raise AnalysisRefused([_blocker("bootstrap_mask_unsatisfiable")])
            continue
        stats.append(cube_estimate(cube[..., idx]))
    alpha = (1.0 - confidence) / 2.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        low = np.nanquantile(np.stack(stats), alpha, axis=0)
        high = np.nanquantile(np.stack(stats), 1.0 - alpha, axis=0)
    return [(float(lo), float(hi)) for lo, hi in zip(low, high, strict=True)], replaced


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
    registered = Counter(
        key[0]
        for key in _expected_keys(campaign)
        if key[0] in campaign.planners and key[2] in PROBE_SCENARIO_IDS
    )
    out = {}
    for planner in campaign.planners:
        total = registered[planner]
        rows = (v["row"] for s in probes for v in grid[planner][s].values())
        summary = safe_failure_summary(rows, expected_rows=total)
        if total and summary["status"] == "fail_admission":
            raise AnalysisRefused([_blocker("unresolved_probe", arm=planner)])
        out[planner] = {
            "episodes": total,
            "classes": summary["class_counts"],
            "zero_contact_stop": summary["safe_failure_episodes"],
            "zero_contact_stop_share": summary["safe_failure_rate"],
        }
    return {"scenarios": probes, "registered_episodes": sum(registered.values()), "planners": out}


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


def force_section(campaign: Campaign, grid: dict) -> tuple[dict[str, Any], int | str]:
    """Robot-to-pedestrian force: impulse with the robot moving (primary), then the rest.

    The primary reading is the impulse while the robot moves; the total and at-rest parts
    stand beside it, and the same three parts are given for comfort events and exposure.
    Peak is secondary. A peak above the cap of the force law that produced the row is an
    evidence failure; for a law without a cap the check is "not applicable", and the number of
    peaks it left unchecked stays in ``cap_check``.

    Returns:
        The force section and the number of peaks above their law's cap, or "not applicable"
        when no row was produced by a law with a cap.
    """
    out = {}
    laws: dict[str, dict[str, Any]] = {}
    for planner in campaign.planners:
        impulse: dict[str, list[float]] = {}
        peak: dict[str, list[float]] = {}
        missing = above = checked = 0
        for scenario in campaign.scenarios:
            for values in grid[planner][scenario].values():
                if values["impulse"] is None or values["peak"] is None:
                    missing += 1
                    continue
                impulse.setdefault(scenario, []).append(values["impulse"])
                peak.setdefault(scenario, []).append(values["peak"])
                cap = values["force_cap"]
                law = laws.setdefault(
                    values["force_law"], {"cap_m_s2": cap, "peaks": 0, "peaks_above_cap": 0}
                )
                law["peaks"] += 1
                if cap is None:
                    continue
                checked += 1
                if values["peak"] > cap + FORCE_CAP_TOLERANCE:
                    above += 1
                    law["peaks_above_cap"] += 1
        out[planner] = {
            "episodes_with_trace": sum(len(v) for v in impulse.values()),
            "missing_force_trace": missing,
            "recorded_impulse": _distribution([v for vs in impulse.values() for v in vs], impulse),
            "peak": _distribution([v for vs in peak.values() for v in vs], peak),
            "peak_above_cap": above if checked or not peak else NOT_APPLICABLE,
            **_motion_parts(campaign, grid, planner),
        }
    for law in laws.values():
        if law["cap_m_s2"] is None:
            law["peaks_above_cap"] = NOT_APPLICABLE
    counted = [law["peaks_above_cap"] for law in laws.values() if law["cap_m_s2"] is not None]
    above_total: int | str = sum(counted) if counted or not laws else NOT_APPLICABLE
    return {
        "units": {"impulse": "m/s", "peak": "m/s^2", "comfort_exposure": "events per ped-step"},
        "primary": "robot_moving.impulse",
        "rest_speed_m_s": ROBOT_REST_SPEED_M_S,
        "rest_speed_source": "robot_sf/benchmark/map_runner/contact_attribution.py REST_SPEED_M_S",
        "cap_m_s2": FORCE_CAP_M_S2,
        "cap_tolerance_m_s2": FORCE_CAP_TOLERANCE,
        "cap_check": {
            "rule": "per force law, read from effective_physics; a law without a cap is not "
            "applicable; a row without a recorded law is checked against the plan cap",
            "laws": laws,
        },
        "comfort_threshold_m_s2": COMFORT_FORCE_THRESHOLD,
        "comfort_definition": COMFORT_DEFINITION,
        "planners": out,
    }, above_total


def contact_section(campaign: Campaign, grid: dict) -> dict[str, Any]:
    """Count first pedestrian contacts by attribution class with two denominators.

    Plan, "First pedestrian contact": counts per planner, shares over all registered episodes
    and over pedestrian-collision episodes, and a pedestrian-collision episode without a
    contact record kept apart from an episode without pedestrian contact. Diagnostic only.

    Returns:
        Counts, denominators and both shares per planner.
    """
    out = {}
    for planner in campaign.planners:
        counts = Counter(
            values["contact_class"]
            for scenario in campaign.scenarios
            for values in grid[planner][scenario].values()
        )
        all_episodes = sum(counts.values())
        with_contact = all_episodes - counts.get("no_contact", 0)
        contact_names = [name for name in CONTACT_COUNTS if name != "no_contact"]
        out[planner] = {
            "counts": {name: counts.get(name, 0) for name in CONTACT_COUNTS},
            "denominators": {
                "all_episodes": all_episodes,
                "pedestrian_collision_episodes": with_contact,
            },
            "share_of_all_episodes": {
                name: counts.get(name, 0) / all_episodes if all_episodes else None
                for name in CONTACT_COUNTS
            },
            "share_of_pedestrian_collision_episodes": {
                name: counts.get(name, 0) / with_contact if with_contact else None
                for name in contact_names
            },
        }
    return {
        "note": (
            "Diagnostic without a ranking claim (plan, first pedestrian contact). The official "
            "collision rate keeps every recorded contact. Classes come from "
            "robot_sf/benchmark/map_runner/contact_attribution.py; missing_contact_record is a "
            "pedestrian-collision episode without the runner's first-contact record."
        ),
        "planners": out,
    }


def _first_pedestrian_contact_speed_bin(row: dict[str, Any]) -> str | None:
    """Classify the earliest pedestrian event in the time-ordered collision ledger.

    Returns:
        A speed bin, including unknown speed for a known contact with missing evidence,
        or None when the row has no evidence of pedestrian contact.
    """
    events = (row.get("event_ledger") or {}).get("collision_events")
    if not isinstance(events, list):
        events = []
    first = next(
        (
            event
            for event in events
            if isinstance(event, dict) and event.get("collision_partner_type") == "pedestrian"
        ),
        None,
    )
    if first is None:
        ped_count = _finite((row.get("metrics") or {}).get("ped_collision_count"))
        has_contact = bool(row.get("first_pedestrian_contact")) or (ped_count or 0) > 0
        return "unknown_speed" if has_contact else None

    speed = _finite(first.get("relative_speed_at_first_contact_m_s"))
    if speed is None or speed < 0:
        return "unknown_speed"
    if speed < 0.5:
        return "<0.5"
    if speed < 1.0:
        return "[0.5, 1.0)"
    if speed <= 1.5:
        return "[1.0, 1.5]"
    return ">1.5"


def _contact_severity_section(campaign: Campaign) -> dict[str, Any]:
    """Count first pedestrian contacts per planner in this campaign arm.

    Returns:
        Descriptive speed counts and shares, including unavailable speeds.
    """
    planners = {}
    for planner in campaign.planners:
        counts = Counter(_first_pedestrian_contact_speed_bin(row) for row in campaign.rows[planner])
        counts.pop(None, None)
        total = sum(counts.values())
        planners[planner] = {
            "first_pedestrian_contacts": total,
            "counts": {name: counts[name] for name in CONTACT_SPEED_BINS},
            "share_of_first_pedestrian_contacts": {
                name: counts[name] / total if total else None for name in CONTACT_SPEED_BINS
            },
        }
    return {"speed_unit": "m/s", "planners": planners}


# ---------------------------------------------------------------- perfect perception

EXPOSURE_DEFINITION = (
    "share of decision steps (post-step frames except the last; the reset frame carries no "
    "label) with at least one "
    "pedestrian absent from the planner observation (visibility_state 'occluded') within "
    "max_range_m of the robot centre; absent pedestrians beyond that range count as range only"
)


def _frame_hidden(frame: dict[str, Any], max_range: float | None) -> tuple[bool, bool] | None:
    """Return (hidden within range, hidden beyond range only) for one trace frame.

    Returns:
        The two flags, or None when the frame carries no visibility label.
    """
    peds = frame.get("pedestrians") if isinstance(frame, dict) else None
    robot = frame.get("robot") if isinstance(frame, dict) else None
    if not isinstance(peds, list):
        return None
    states = [p.get("visibility_state") for p in peds if isinstance(p, dict)]
    if peds and not any(state in {"visible", "occluded"} for state in states):
        return None
    position = robot.get("position") if isinstance(robot, dict) else None
    in_range = beyond = False
    for ped in peds:
        if not isinstance(ped, dict) or ped.get("visibility_state") != "occluded":
            continue
        xy = ped.get("position")
        if max_range is None or not position or not xy or None in position or None in xy:
            in_range = True
            continue
        distance = math.hypot(float(xy[0]) - float(position[0]), float(xy[1]) - float(position[1]))
        if distance <= max_range:
            in_range = True
        else:
            beyond = True
    return in_range, beyond and not in_range


def occlusion_exposure(campaign: Campaign, grid: dict, planner: str) -> dict[str, Any]:
    """Mechanism statistic for the perfect-perception reading, from the implemented arm.

    Reads the per-pedestrian ``visibility_state`` the runner writes into each trajectory
    sidecar; no replay is needed.

    Returns:
        Pooled and equal-weighted shares of decision steps with a hidden pedestrian.
    """
    arm_dir = campaign.arm_dir(planner)
    hidden = beyond = steps = 0
    without = 0
    shares: dict[str, list[float]] = {}
    for scenario, by_seed in grid.get(planner, {}).items():
        for values in by_seed.values():
            row = values["row"]
            visibility = (row.get("algorithm_metadata") or {}).get("observation_visibility") or {}
            max_range = _finite(visibility.get("max_range_m"))
            trace, _problem = _load_trajectory(arm_dir, row)
            frames = trace.get("steps") if isinstance(trace, dict) else None
            flags = (
                [_frame_hidden(frame, max_range) for frame in frames[1:-1]]
                if isinstance(frames, list) and len(frames) > 2
                else []
            )
            if not flags or any(flag is None for flag in flags):
                without += 1
                continue
            episode_hidden = sum(1 for in_range, _ in flags if in_range)
            hidden += episode_hidden
            beyond += sum(1 for _, only in flags if only)
            steps += len(flags)
            shares.setdefault(scenario, []).append(episode_hidden / len(flags))
    labelled = sum(len(v) for v in shares.values())
    return {
        "definition": EXPOSURE_DEFINITION,
        "episodes_with_labels": labelled,
        "episodes_without_labels": without,
        "decision_steps": steps,
        "occlusion_hidden_share": hidden / steps if steps else None,
        "range_hidden_share": beyond / steps if steps else None,
        "occlusion_hidden_share_equal_weight": equal_weight_mean(shares) if shares else None,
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
    mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """Paired shifts per planner; ``mask`` (scenario, seed) keeps only state-matched pairs.

    Returns:
        Per-planner deltas with intervals, flags, both absolute values and travel time.
    """
    if mask is None:
        mask = np.ones((len(scenarios), len(seeds)), dtype=bool)
    out: dict[str, Any] = {p: {"paired_episodes": int(mask.sum())} for p in planners}
    replaced = 0
    for rate in RATES:
        main_cube = _cube(main_grid, planners, scenarios, seeds, rate)
        other_cube = _cube(other_grid, planners, scenarios, seeds, rate)
        main_cube[:, ~mask] = np.nan
        other_cube[:, ~mask] = np.nan
        diff = other_cube - main_cube
        estimates = cube_estimate(diff)
        main_values, other_values = cube_estimate(main_cube), cube_estimate(other_cube)
        cis, replaced = masked_seed_bootstrap(
            diff, mask, draws=BOOTSTRAP_DRAWS, seed=seed, confidence=BOOTSTRAP_CONFIDENCE
        )
        threshold = COLLISION_THRESHOLD if "collision" in rate else COMPLETION_TIMEOUT_THRESHOLD
        for i, planner in enumerate(planners):
            delta = float(estimates[i])
            entry = {
                "delta": _clean(delta),
                "main": _clean(float(main_values[i])),
                "other": _clean(float(other_values[i])),
                "ci95": [_clean(cis[i][0]), _clean(cis[i][1])],
                "threshold": threshold,
                "flag": abs(delta) >= threshold - 1e-12 and _excludes_zero(cis[i]),
            }
            if "collision" in rate:
                entry["increase_reported"] = delta > 0
            out[planner][rate] = entry
    for planner in planners:
        out[planner]["bootstrap_draws_replaced"] = replaced
        pairs = [
            (main_grid[planner][s][k]["travel_time_s"], other_grid[planner][s][k]["travel_time_s"])
            for j, s in enumerate(scenarios)
            for n, k in enumerate(seeds)
            if mask[j, n]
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


GAP_BOOTSTRAP = {
    "draws": BOOTSTRAP_DRAWS,
    "confidence": BOOTSTRAP_CONFIDENCE,
    "method": "percentile",
    "unit": "seed pairs drawn jointly for both conditions, planners and scenarios",
}


def _paired_gaps(
    grids: tuple[dict, dict], pair: list[str], scenarios: list[str], seeds: list[int], *, seed: int
) -> list[tuple[float, tuple[float, float]]]:
    """Completion gap ``pair[0] - pair[1]`` in each condition with paired 95% intervals.

    Plan, speed-spread row: "both paired gap intervals exclude zero". One draw picks seed
    positions with replacement and applies them to both planners, every scenario and both
    conditions, so the two gap intervals come from the same seed-pair draws.

    Returns:
        ``(gap, (low, high))`` for the main condition, then for the other condition.
    """
    diff = np.stack(
        [
            cube[0] - cube[1]
            for cube in (_cube(grid, pair, scenarios, seeds, "completion") for grid in grids)
        ]
    )
    estimates = cube_estimate(diff)
    cis = seed_bootstrap(diff, draws=BOOTSTRAP_DRAWS, seed=seed, confidence=BOOTSTRAP_CONFIDENCE)
    return [(float(estimates[i]), cis[i]) for i in range(len(grids))]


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
        (gap_main, ci_main), (gap_other, ci_other) = _paired_gaps(
            (main_grid, other_grid), pair, ranked, seeds, seed=seed
        )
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
                "gap_bootstrap": GAP_BOOTSTRAP,
                "reversal": bool(reversal),
            }
        )
    return out


def treated_scenarios() -> list[str]:
    """Return the treated-scenario list frozen in the plan (speed-spread section).

    ``scripts/validation/list_speed_spread_treated_scenarios.py`` derives the list from both
    campaign files; ``tests/benchmark/test_episode_inventory_v0_2_0.py`` keeps the plan block
    equal to the derivation.

    Returns:
        Scenario names in plan order.
    """
    text = (_REPO_ROOT / PLAN_PATH).read_text(encoding="utf-8")
    block = text.split(TREATED_MARKERS[0], 1)[1].split(TREATED_MARKERS[1], 1)[0]
    return [
        line.strip()[3:-1]
        for line in block.splitlines()
        if line.strip().startswith("- `") and line.strip().endswith("`")
    ]


def _state_key(value: Any) -> str:
    return json.dumps(value, sort_keys=True)


def _index_pairing_arm(
    report_arm: Any,
    campaign: Campaign,
    cases: set[tuple[str, int]],
    *,
    arm: str,
) -> dict[tuple[str, int], dict[str, Any]]:
    """Verify each arm's provenance before indexing its reset states.

    Returns:
        Reset states by case and planner, with None for unavailable resets.
    """
    expected = campaign.manifest.get("step_zero_inputs")
    if (
        not expected
        or not isinstance(report_arm, dict)
        or report_arm.get("step_zero_inputs") != expected
    ):
        raise AnalysisRefused(
            [
                _blocker(
                    "pairing_report_mismatch",
                    arm=arm,
                    detail="missing or different campaign reset inputs",
                )
            ]
        )
    episodes = {
        (str(row["scenario_id"]), int(row["seed"]), planner): row
        for planner, rows in campaign.rows.items()
        for row in rows
    }
    index: dict[tuple[str, int], dict[str, Any]] = {}
    for entry in report_arm.get("rows") or []:
        if not isinstance(entry, dict) or type(entry.get("seed")) is not int:
            continue
        case = (str(entry.get("cell")), entry["seed"])
        if case not in cases:
            continue
        planner = str(entry.get("planner"))
        state = entry.get("state") if "error" not in entry else None
        if state:
            episode = episodes.get((*case, planner), {})
            digest = reset_assets_sha256(episode.get("runtime_input_records"))
            if digest is None or entry.get("reset_assets_sha256") != digest:
                raise AnalysisRefused(
                    [
                        _blocker(
                            "pairing_report_mismatch",
                            arm=arm,
                            detail="missing or different reset map or route inputs",
                        )
                    ]
                )
        index.setdefault(case, {})[planner] = state
    return index


def load_pairing_report(
    path: Path | None, scenarios: list[str], seeds: list[int], main: Campaign, plant: Campaign
) -> dict[tuple[str, int], tuple[str, list[str]]]:
    """Classify each scenario-seed case of the step-zero report as state-matched or not.

    The report is the JSON that ``scripts/validation/check_step_zero_seed_pairing.py`` writes
    with the main campaign and ``--arm legacy_plant=<yaml>`` on the campaign's seeds. A case
    is state-matched when every plant reset agrees with its main reference (same planner key,
    else the first main planner) on the fields in ``STATE_MATCH_FIELDS``; speeds are not
    compared. A case without a captured reset in either arm is ``unverified``.
    Each arm must match the campaign inputs and each captured reset must match the map and
    route inputs retained in the corresponding episode.

    Returns:
        ``(status, reasons)`` per ``(scenario, seed)``.

    Raises:
        AnalysisRefused: ``missing_pairing_report`` or ``pairing_report_mismatch`` (no seeds).
    """
    if path is None:
        raise AnalysisRefused([_blocker("missing_pairing_report")])
    blockers: list[dict[str, Any]] = []
    payload = _read_json(Path(path), blockers)
    if blockers:
        raise AnalysisRefused(blockers)
    arms = payload.get("arms") if isinstance(payload, dict) else None
    if not isinstance(arms, dict) or "main" not in arms or PAIRING_ARM not in arms:
        raise AnalysisRefused([_blocker("pairing_report_mismatch", detail="arm missing")])
    if {int(k) for k in payload.get("seeds") or []} != set(seeds):
        blockers.append(
            _blocker("pairing_report_mismatch", detail="seed set differs from the campaign")
        )
    missing_cells = sorted(set(scenarios) - {str(c) for c in payload.get("cells") or []})
    if missing_cells:
        blockers.append(_blocker("pairing_report_mismatch", cells_missing=missing_cells))
    if blockers:
        raise AnalysisRefused(blockers)
    cases = {(scenario, seed) for scenario in scenarios for seed in seeds}
    main_index = _index_pairing_arm(arms["main"], main, cases, arm="main")
    plant_index = _index_pairing_arm(arms[PAIRING_ARM], plant, cases, arm=PAIRING_ARM)
    status: dict[tuple[str, int], tuple[str, list[str]]] = {}
    for scenario in scenarios:
        for seed in seeds:
            main_states = main_index.get((scenario, seed)) or {}
            plant_states = plant_index.get((scenario, seed)) or {}
            states = [*main_states.values(), *plant_states.values()]
            if not main_states or not plant_states or any(not s for s in states):
                status[scenario, seed] = ("unverified", ["reset_unavailable"])
                continue
            default = next(iter(main_states.values()))
            reasons = sorted(
                {
                    reason
                    for planner, state in plant_states.items()
                    for reason, fields in STATE_MATCH_FIELDS.items()
                    if any(
                        _state_key(state.get(f))
                        != _state_key(main_states.get(planner, default).get(f))
                        for f in fields
                    )
                }
            )
            status[scenario, seed] = ("not_matched", reasons) if reasons else ("matched", [])
    return status


def _masked_ranking(
    grid: dict, planners: list[str], scenarios: list[str], seeds: list[int], mask: np.ndarray
) -> list[dict[str, Any]]:
    """Completion ranking without the probe on the masked-in pairs only.

    Returns:
        The ranking entries as in the main section.
    """
    keep = [j for j, s in enumerate(scenarios) if s not in PROBE_SCENARIO_IDS]
    if not keep:
        return []
    cube = _cube(grid, planners, [scenarios[j] for j in keep], seeds, "completion")
    cube[:, ~mask[keep]] = np.nan
    estimates = cube_estimate(cube)
    return _ranking(
        {p: float(estimates[i]) for i, p in enumerate(planners) if math.isfinite(estimates[i])}
    )


def _cell_means(grid: dict, planner: str, scenario: str, seeds: list[int], key: str) -> float:
    return float(np.mean([grid[planner][scenario][k][key] for k in seeds]))


def _changed_entry(
    main_grid: dict,
    other_grid: dict,
    planners: list[str],
    scenario: str,
    seeds: list[int],
    *,
    source: str,
    reasons: Counter[str],
) -> dict[str, Any]:
    planner_rates = {}
    for planner in planners:
        entry: dict[str, Any] = {}
        for rate in ("completion", "collision"):
            main_value = _cell_means(main_grid, planner, scenario, seeds, rate)
            other_value = _cell_means(other_grid, planner, scenario, seeds, rate)
            entry[f"{rate}_main"] = main_value
            entry[f"{rate}_other"] = other_value
            entry[f"{rate}_delta"] = other_value - main_value
        planner_rates[planner] = entry
    return {
        "source": source,
        "pairs": len(seeds),
        "reasons": dict(sorted(reasons.items())),
        "planners": planner_rates,
    }


def _legacy_plant_section(  # noqa: PLR0913 - one keyword per pairing input
    main: Campaign,
    main_grid: dict,
    other: Campaign,
    other_grid: dict,
    planners: list[str],
    seeds: list[int],
    *,
    seed: int,
    task_groups: Path | None,
    pairing_report: Path | None,
) -> dict[str, Any]:
    """Task groups with per-start regrouping from the step-zero pairing report.

    Returns:
        The unchanged and common groups on state-matched pairs (shifts, both absolute rates,
        both completion rankings), the regrouping counts and the changed-task entries.
    """
    groups = _load_task_groups(task_groups)
    listed = {s for g in groups.values() for s in g}
    unknown = sorted(set(other.scenarios) - listed)
    not_paired = sorted(listed - (set(other.scenarios) & set(main.scenarios)))
    if unknown or not_paired:
        raise AnalysisRefused(
            [_blocker("task_group_mismatch", unlisted=unknown, not_in_both_runs=not_paired)]
        )
    shared = sorted(groups["unchanged"] + groups["time_budget_only"])
    status = load_pairing_report(pairing_report, shared, seeds, main, other)

    def mask_for(scenarios: list[str]) -> np.ndarray:
        return np.array(
            [[status[s, k][0] == "matched" for k in seeds] for s in scenarios], dtype=bool
        ).reshape(len(scenarios), len(seeds))

    group_sets = {
        "unchanged": sorted(groups["unchanged"]),
        "common": shared,
    }
    result: dict[str, Any] = {"groups": {}}
    for name, scenarios in group_sets.items():
        mask = mask_for(scenarios)
        result["groups"][name] = {
            "scenarios": scenarios,
            "pairs_checked": int(mask.size),
            "state_matched_pairs": int(mask.sum()),
            "state_matched_pairs_per_scenario": {
                s: int(mask[j].sum()) for j, s in enumerate(scenarios)
            },
            "planners": _paired_rates(
                main_grid, other_grid, planners, scenarios, seeds, seed=seed, mask=mask
            ),
            "rankings": {
                "main": _masked_ranking(main_grid, planners, scenarios, seeds, mask),
                PAIRING_ARM: _masked_ranking(other_grid, planners, scenarios, seeds, mask),
            },
        }
    by_reason: Counter[str] = Counter()
    counts: Counter[str] = Counter()
    changed: dict[str, Any] = {}
    for scenario in sorted(groups["changed"]):
        changed[scenario] = _changed_entry(
            main_grid,
            other_grid,
            planners,
            scenario,
            seeds,
            source="changed_scenario",
            reasons=Counter(),
        )
    for scenario in shared:
        moved = [k for k in seeds if status[scenario, k][0] != "matched"]
        reasons: Counter[str] = Counter()
        for k in seeds:
            state, why = status[scenario, k]
            counts[state] += 1
            reasons.update(why)
        by_reason.update(reasons)
        if moved:
            changed[scenario] = _changed_entry(
                main_grid,
                other_grid,
                planners,
                scenario,
                moved,
                source="regrouped_starts",
                reasons=reasons,
            )
    result["regrouping"] = {
        "rule": (
            "plan: a shared scenario-seed case whose step-zero robot start or goal, pedestrian "
            "start positions or groups differ, or whose reset is unavailable, moves to the "
            "changed-task group; speeds may differ"
        ),
        "cases_checked": sum(counts.values()),
        "state_matched": counts["matched"],
        "not_state_matched": counts["not_matched"],
        "unverified": counts["unverified"],
        "by_reason": dict(sorted(by_reason.items())),
    }
    result["changed_tasks"] = dict(sorted(changed.items()))
    result["new_in_0_2_0"] = sorted(set(main.scenarios) - set(other.scenarios))
    return result


def _attach_moving_impulse(grid: dict) -> None:
    for by_scenario in grid.values():
        for by_seed in by_scenario.values():
            for values in by_seed.values():
                split = values.get("split")
                values["impulse_moving"] = split["robot_moving"]["impulse"] if split else None


def _transfer_reading(entry: dict[str, Any]) -> str:
    """Default reading of one retrained policy against transfer PPO (plan, addendum table).

    Returns:
        ``not_an_improvement`` for a flagged completion gain with a flagged collision increase,
        else ``completion_gain``, ``completion_loss``, ``collision_increase`` or
        ``inconclusive``.
    """
    completion, collision = entry["completion"], entry["collision"]
    gain = completion["flag"] and (completion["delta"] or 0.0) > 0
    loss = completion["flag"] and (completion["delta"] or 0.0) < 0
    more_collisions = collision["flag"] and (collision["delta"] or 0.0) > 0
    if gain:
        return "not_an_improvement" if more_collisions else "completion_gain"
    if loss:
        return "completion_loss"
    return "collision_increase" if more_collisions else "inconclusive"


def _ppo_retrained_section(
    main: Campaign, main_grid: dict, other: Campaign, other_grid: dict, *, seed: int
) -> dict[str, Any]:
    """Retrained PPO addendum: each policy against transfer PPO, then v4 - v3 arm means.

    Plan, "Retrained learned planners": an arm's value is the mean of its two policies, its
    master-seed spread the absolute difference between them. A v4 - v3 difference reads as a
    reward effect only when it exceeds the larger spread and, for completion and collision,
    also meets the threshold with an interval that excludes zero.

    Returns:
        The two comparison blocks.
    """
    expected = [key for keys in PPO_RETRAINED_ARMS.values() for key in keys]
    blockers = []
    if sorted(other.planners) != sorted(expected):
        blockers.append(
            _blocker("unpaired_comparison", detail="planners differ from the four policies")
        )
    if set(other.scenarios) != set(main.scenarios) or set(other.seeds) != set(main.seeds):
        blockers.append(_blocker("unpaired_comparison", detail="scenarios or seeds differ"))
    if blockers:
        raise AnalysisRefused(blockers)
    scenarios, seeds = main.scenarios, main.seeds
    attach_step_splits(other, other_grid)
    _attach_moving_impulse(main_grid)
    _attach_moving_impulse(other_grid)
    retrained_vs_transfer: dict[str, Any] = {
        "reference_planner": PPO_TRANSFER_KEY,
        "reference_weights": "existing (old) weights of ppo in _main, also under replacement",
        "reading_rule": (
            "read collision alongside completion; a completion gain with a flagged collision "
            "increase is not an improvement"
        ),
    }
    if PPO_TRANSFER_KEY in main.planners:
        view = dict.fromkeys(expected, main_grid[PPO_TRANSFER_KEY])
        transfer = _paired_rates(view, other_grid, expected, scenarios, seeds, seed=seed)
        for entry in transfer.values():
            entry["reading"] = _transfer_reading(entry)
        retrained_vs_transfer["planners"] = transfer
        reading = "delta = retrained policy minus PPO with its existing weights in main"
    else:
        # Plan amendment 2026-12-14: the 0.2.0 waves run no old-weight PPO.
        retrained_vs_transfer["status"] = "not_available"
        retrained_vs_transfer["reason"] = (
            "main has no old-weight PPO (plan amendment 2026-12-14), so no transfer reference"
        )
        reading = "delta = v4 arm mean minus v3 arm mean; main has no old-weight PPO"
    result: dict[str, Any] = {
        "kind": "ppo_retrained",
        "paired_planners": expected,
        "paired_seeds": len(seeds),
        "paired_scenarios": len(scenarios),
        "reading": reading,
        "arms": {arm: list(keys) for arm, keys in PPO_RETRAINED_ARMS.items()},
        "retrained_vs_transfer": retrained_vs_transfer,
    }
    position = {key: i for i, key in enumerate(expected)}
    arm_index = {arm: [position[k] for k in keys] for arm, keys in PPO_RETRAINED_ARMS.items()}
    rng_index = np.random.default_rng(seed).integers(
        0, len(seeds), size=(BOOTSTRAP_DRAWS, len(seeds))
    )
    alpha = (1.0 - BOOTSTRAP_CONFIDENCE) / 2.0
    v4v3: dict[str, Any] = {}
    for measure in PPO_V4_V3_MEASURES:
        cube = _cube(other_grid, expected, scenarios, seeds, measure)
        values = cube_estimate(cube)
        arm_value = {arm: float(np.mean(values[idx])) for arm, idx in arm_index.items()}
        spread = {
            arm: float(abs(values[idx[0]] - values[idx[1]])) for arm, idx in arm_index.items()
        }
        delta = arm_value["v4"] - arm_value["v3"]
        draws = []
        for idx in rng_index:
            est = cube_estimate(cube[..., idx])
            draws.append(np.mean(est[arm_index["v4"]]) - np.mean(est[arm_index["v3"]]))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            ci = (float(np.nanquantile(draws, alpha)), float(np.nanquantile(draws, 1 - alpha)))
        larger = max(spread.values())
        exceeds = bool(math.isfinite(delta) and abs(delta) > larger)
        entry: dict[str, Any] = {
            "arm_value": {k: _clean(v) for k, v in arm_value.items()},
            "master_seed_spread": {k: _clean(v) for k, v in spread.items()},
            "delta": _clean(delta),
            "ci95": [_clean(ci[0]), _clean(ci[1])],
            "exceeds_larger_spread": exceeds,
        }
        if not math.isfinite(delta):
            entry["reading"] = "not_available"
        elif measure in ("completion", "collision"):
            threshold = (
                COLLISION_THRESHOLD if measure == "collision" else COMPLETION_TIMEOUT_THRESHOLD
            )
            flag = bool(abs(delta) >= threshold - 1e-12 and _excludes_zero(ci))
            entry.update(threshold=threshold, flag=flag)
            entry["reading"] = "reward_effect" if exceeds and flag else "no_evidence"
        else:
            entry["reading"] = "reward_effect" if exceeds else "no_evidence"
        v4v3[measure] = entry
    result["v4_vs_v3"] = v4v3
    return result


def _paired_axes(main: Campaign, other: Campaign) -> tuple[list[str], list[int]]:
    """Return shared planners and seeds in reference order, rejecting new keys."""
    blockers = []
    planners = [p for p in main.planners if p in other.planners]
    if set(other.planners) - set(main.planners) or not planners:
        blockers.append(_blocker("unpaired_comparison", detail="planners outside main"))
    if set(other.seeds) - set(main.seeds) or not other.seeds:
        blockers.append(_blocker("unpaired_comparison", detail="seeds outside main"))
    seeds = [s for s in main.seeds if s in other.seeds]
    if blockers:
        raise AnalysisRefused(blockers)
    return planners, seeds


def _check_sensitivity_pairs(
    main: Campaign, other: Campaign, main_grid: dict, other_grid: dict, kind: str
) -> None:
    """Require the full reference grid and verify Goal before averaging any pairs."""
    if set(main.planners) != set(other.planners) or _expected_keys(main) != _expected_keys(other):
        raise AnalysisRefused([_blocker("unpaired_comparison", detail="sensitivity grid differs")])
    if kind not in PERCEPTION_COMPARISONS or "goal" not in main.planners:
        return

    def outcome(grid: dict, scenario: str, seed: int) -> tuple:
        values = grid["goal"][scenario][seed]
        row = values["row"]
        return (
            row["outcome"],
            row["termination_reason"],
            row.get("steps"),
            *(values[r] for r in RATES),
        )

    differences = sum(
        outcome(main_grid, scenario, seed) != outcome(other_grid, scenario, seed)
        for scenario in main.scenarios
        for seed in main.seeds
    )
    if differences:
        raise AnalysisRefused([_blocker("goal_pair_mismatch", episodes=differences)])


def _check_predictor_pairs(main: Campaign, other: Campaign) -> None:
    """Require main's full grid for exactly the two predictive planners of ``_main_cvref``."""
    reference = {
        key
        for key in _expected_keys(main)
        if predictive_planner_key(key[0]) in CV_REFERENCE_PLANNERS
    }
    if (
        set(map(predictive_planner_key, other.planners)) != set(CV_REFERENCE_PLANNERS)
        or not set(CV_REFERENCE_PLANNERS) <= set(map(predictive_planner_key, main.planners))
        or _expected_keys(other) != reference
    ):
        raise AnalysisRefused([_blocker("unpaired_comparison", detail="predictor grid differs")])


def _check_comparison_inputs(
    main: Campaign, main_grid: dict, other: Campaign, other_grid: dict, kind: str
) -> None:
    """Refuse an unknown comparison and paired inputs that do not cover the required grid."""
    if kind not in COMPARISONS:
        raise AnalysisRefused([_blocker("unknown_comparison", comparison=kind)])
    if kind in (
        *RADIUS_COMPARISONS,
        *PERCEPTION_COMPARISONS,
        "latency_200ms",
        *YIELDING_READINGS,
        "density_high",
    ):
        _check_sensitivity_pairs(main, other, main_grid, other_grid, kind)
    if kind == "main_cvref":
        _check_predictor_pairs(main, other)


def comparison_section(
    main: Campaign,
    main_grid: dict,
    other: Campaign,
    other_grid: dict,
    *,
    kind: str,
    seed: int,
    task_groups: Path | None,
    pairing_report: Path | None = None,
) -> dict[str, Any]:
    """Paired within-scenario seed comparison of a condition run against main.

    Returns:
        Per-planner shifts with intervals, flags and joint-success travel time.
    """
    _check_comparison_inputs(main, main_grid, other, other_grid, kind)
    if kind == "ppo_retrained":
        return _ppo_retrained_section(main, main_grid, other, other_grid, seed=seed)
    planners, seeds = _paired_axes(main, other)
    result: dict[str, Any] = {
        "kind": kind,
        "paired_planners": planners,
        "paired_seeds": len(seeds),
        "reading": "delta = comparison run minus main on identical scenario and seed keys",
    }
    if kind == "legacy_plant":
        result.update(
            _legacy_plant_section(
                main,
                main_grid,
                other,
                other_grid,
                planners,
                seeds,
                seed=seed,
                task_groups=task_groups,
                pairing_report=pairing_report,
            )
        )
        return result
    if set(other.scenarios) - set(main.scenarios):
        raise AnalysisRefused([_blocker("unpaired_comparison", detail="scenarios outside main")])
    scenarios = [s for s in main.scenarios if s in other.scenarios]
    if kind == "density_high":
        result.update(
            _density_high_section(main_grid, other_grid, planners, scenarios, seeds, seed=seed)
        )
        return result
    result["paired_scenarios"] = len(scenarios)
    result["planners"] = _paired_rates(main_grid, other_grid, planners, scenarios, seeds, seed=seed)
    result["reading"] = _COMPARISON_READINGS.get(kind, result["reading"])
    result.update(YIELDING_READINGS.get(kind, {}))
    if kind == "perfect_perception":
        result["occlusion_exposure"] = {
            planner: occlusion_exposure(main, main_grid, planner) for planner in planners
        }
    if kind in (*RADIUS_COMPARISONS, "speed_spread"):
        result["ranking_reversals"] = ranking_reversals(
            main_grid, other_grid, planners, scenarios, seeds, seed=seed
        )
    if kind == "speed_spread":
        listed = treated_scenarios()
        treated = [s for s in scenarios if s in set(listed)]
        result["treated_scenarios"] = {
            "source": f"{PLAN_PATH} (list_speed_spread_treated_scenarios.py)",
            "reading": "secondary; the primary speed-spread reading stays over all scenarios",
            "listed": len(listed),
            "scenarios": treated,
            "listed_absent_from_run": sorted(set(listed) - set(scenarios)),
            "planners": (
                _paired_rates(main_grid, other_grid, planners, treated, seeds, seed=seed)
                if treated
                else None
            ),
            "ranking_reversals": (
                ranking_reversals(main_grid, other_grid, planners, treated, seeds, seed=seed)
                if treated
                else []
            ),
        }
    return result


def density_treated_scenarios() -> list[str]:
    """Return the scenarios whose background density the dense arm raises.

    Plan, amendment "denser pedestrian traffic": the dense scenario matrix overrides exactly
    the 25 scenarios with a background crowd; the others keep zero density as controls.

    Returns:
        Scenario names in matrix order.
    """
    campaign = yaml.safe_load(comparison_config_path("density_high").read_text(encoding="utf-8"))
    matrix = yaml.safe_load((_REPO_ROOT / campaign["scenario_matrix"]).read_text(encoding="utf-8"))
    return list(matrix["scenario_overrides_by_name"])


def _density_high_section(
    main_grid: dict,
    other_grid: dict,
    planners: list[str],
    scenarios: list[str],
    seeds: list[int],
    *,
    seed: int,
) -> dict[str, Any]:
    """Pair the crowd scenarios for the primary reading; report the zero-density controls.

    Returns:
        Primary shifts and ranking reversals over the crowd scenarios and control shifts.

    Raises:
        AnalysisRefused: The paired run holds no scenario with a background crowd.
    """
    listed = set(density_treated_scenarios())
    treated = [s for s in scenarios if s in listed]
    controls = [s for s in scenarios if s not in listed]
    if not treated:
        raise AnalysisRefused(
            [_blocker("unpaired_comparison", detail="no scenario with a background crowd")]
        )
    return {
        "reading": (
            "delta = denser background crowds minus main on identical scenario and seed keys, "
            "over the scenarios with a background crowd; starting crowds differ by design"
        ),
        "scenario_scope": "scenarios with a background crowd",
        "paired_scenarios": len(treated),
        "planners": _paired_rates(main_grid, other_grid, planners, treated, seeds, seed=seed),
        "ranking_reversals": ranking_reversals(
            main_grid, other_grid, planners, treated, seeds, seed=seed
        ),
        "controls": {
            "reading": "zero background density in both runs; no shift is expected",
            "scenarios": controls,
            "planners": (
                _paired_rates(main_grid, other_grid, planners, controls, seeds, seed=seed)
                if controls
                else None
            ),
        },
    }


# ---------------------------------------------------------------- comparison arm binding


def comparison_config_path(kind: str) -> Path:
    """Return the campaign file that defines comparison arm ``kind`` in this checkout."""
    return _REPO_ROOT / COMPARISON_CONFIG_PATTERN.format(kind)


def comparison_treatment(kind: str, *, reference: bool = False) -> list[dict[str, Any]]:
    """Return the register values for the fields that change in comparison ``kind``.

    Returns:
        Each arm's treatment values or, for ``reference``, main's values for the same fields.
        Empty when no treatment is registered.
    """
    entries = load_register(_REPO_ROOT / FOUNDATION_REGISTER_SOURCE)
    treatment = []
    for entry in entries:
        changes = entry.get("comparisons", {}).get(kind)
        if changes:
            values = {field: entry["value"][field] for field in changes} if reference else changes
            treatment.append({**entry, "value": values})
    return treatment


def bind_comparison_arm(
    campaign: Campaign, kind: str, *, reference: bool = False
) -> dict[str, Any]:
    """Bind a paired input to its declared campaign and recorded treatment values.

    The manifest and, when present, the episode inventory must record the SHA-256 of the
    campaign file or its worker variant in this checkout. Every row must record the registered
    values for the fields varied by ``kind``. With ``reference``, bind to main and its values.

    Returns:
        The bound campaign-file digest and the fields checked in every row.

    Raises:
        AnalysisRefused: The input sources that disagree with the arm or reference.
    """
    arm = "main" if reference else kind
    mismatch = "comparison_reference_mismatch" if reference else "comparison_arm_mismatch"
    path = comparison_config_path(arm)
    expected = _sha256(path)
    if expected is None:
        raise AnalysisRefused([_blocker("unknown_comparison", comparison=kind)])
    recorded = {
        "manifest": (campaign.manifest.get("step_zero_inputs") or {}).get("campaign_config_sha256")
    }
    twin = path.with_stem(f"{path.stem}_w28")
    twin_digest = _sha256(twin)
    if twin_digest is not None and recorded["manifest"] == twin_digest:
        # Keep the manifest and inventory bound to one exact file.
        arm, expected = f"{arm}_w28", twin_digest
    if campaign.inventory_keys is not None:
        recorded["episode_inventory"] = campaign.inventory_config_sha256
    blockers = [
        _blocker(
            mismatch,
            comparison=kind,
            source=source,
            detail="no campaign_config_sha256 recorded"
            if digest is None
            else "campaign_config_sha256 differs from the expected campaign file",
        )
        for source, digest in recorded.items()
        if digest != expected
    ]
    treatment = comparison_treatment(kind, reference=reference)
    mismatched, first = 0, None
    for planner in campaign.planners if treatment else ():
        for record in campaign.rows.get(planner, []):
            try:
                compare_episode(treatment, record)
            except ValueError as exc:
                mismatched += 1
                first = first or str(exc)
    if mismatched:
        blockers.append(
            _blocker(
                mismatch,
                comparison=kind,
                source="episode_rows",
                episodes=mismatched,
                detail=first,
            )
        )
    if blockers:
        raise AnalysisRefused(blockers)
    return {
        "config_path": COMPARISON_CONFIG_PATTERN.format(arm),
        "config_sha256": expected,
        "treatment_fields": sorted(field for entry in treatment for field in entry["value"]),
    }


# ---------------------------------------------------------------- PPO replacement run


def _registry_hash(registry_path: Path) -> str | None:
    """Return the checkpoint hash the model registry pins for the replacement weights."""
    try:
        entry = load_registry(registry_path).get(REPLACEMENT_MODEL_ID)
    except (OSError, ValueError, yaml.YAMLError):
        return None
    if not isinstance(entry, dict):
        return None
    return _registry_checkpoint_sha256(entry, Path(str(entry.get("local_path") or "")))


def _row_weight_hashes(rows: list[dict[str, Any]]) -> set[str | None]:
    hashes: set[str | None] = set()
    for row in rows:
        identity = row.get("campaign_episode_identity")
        hashes.add(identity.get("weight_sha256") if isinstance(identity, dict) else None)
    return hashes


def check_replacement(
    main: Campaign, replacement: Campaign, *, registry_path: Path
) -> dict[str, dict[str, Any]]:
    """Check that the replacement run can stand in for the old-weight PPO arms of main.

    Plan, inputs section: the replacement rows replace ``ppo`` and ``guarded_ppo`` in the
    reported results. Pairing is by scenario and seed position, so the replacement run must
    hold main's scenarios and its seed list in the same order. Every row must name the
    checkpoint hash the registry pins for the replacement weights. Row validity, fallback and
    degraded rows are refused before this by :func:`check_integrity` on the replacement run.

    Returns:
        Per reported key: the replacement key, the checkpoint hash its rows name, the registry
        hash and the episode count.

    Raises:
        AnalysisRefused: listing every failed check (counts and keys, never seed values).
    """
    blockers: list[dict[str, Any]] = []
    expected_keys = list(REPLACEMENT_KEYS.values())
    if sorted(replacement.planners) != sorted(expected_keys):
        blockers.append(
            _blocker(
                "replacement_planners_differ",
                expected=expected_keys,
                observed=sorted(replacement.planners),
            )
        )
    # Main holds both old-weight arms (replaced) or, since the plan amendment of 2026-12-14,
    # neither (added).
    absent = [key for key in REPLACEMENT_KEYS if key not in main.planners]
    if absent and len(absent) != len(REPLACEMENT_KEYS):
        blockers.append(_blocker("replacement_planners_differ", main_lacks=absent))
    if replacement.scenarios != main.scenarios or replacement.seeds != main.seeds:
        blockers.append(
            _blocker(
                "replacement_cells_differ",
                missing_scenarios=len(set(main.scenarios) - set(replacement.scenarios)),
                extra_scenarios=len(set(replacement.scenarios) - set(main.scenarios)),
                missing_seeds=len(set(main.seeds) - set(replacement.seeds)),
                extra_seeds=len(set(replacement.seeds) - set(main.seeds)),
                same_order=replacement.scenarios == main.scenarios
                and replacement.seeds == main.seeds,
            )
        )
    pinned = _registry_hash(registry_path)
    if pinned is None:
        blockers.append(_blocker("replacement_registry_unpinned", model_id=REPLACEMENT_MODEL_ID))
    arms: dict[str, dict[str, Any]] = {}
    for reported, key in REPLACEMENT_KEYS.items():
        hashes = _row_weight_hashes(replacement.rows.get(key, []))
        if pinned is not None and hashes != {pinned}:
            blockers.append(
                _blocker(
                    "replacement_checkpoint_mismatch",
                    arm=key,
                    registry_sha256=pinned,
                    row_sha256=sorted(str(h) for h in hashes),
                )
            )
        arms[reported] = {
            "rows_from": key,
            "registry_model_id": REPLACEMENT_MODEL_ID,
            "checkpoint_sha256": next(iter(hashes)) if len(hashes) == 1 else None,
            "registry_sha256": pinned,
            "episodes": len(replacement.rows.get(key, [])),
        }
    if blockers:
        raise AnalysisRefused(blockers)
    return arms


def substitute_replacement(main: Campaign, replacement: Campaign) -> Campaign:
    """Return main with the replacement rows under the reported keys ``ppo`` and ``guarded_ppo``.

    Rows stay as recorded; only the planner key they are reported under changes. Step records
    are read from the replacement run directory.

    Returns:
        The campaign view for the reported main sections.
    """
    rows, summaries = dict(main.rows), dict(main.summaries)
    arm_dirs = dict(main.arm_dirs)
    planners = list(main.planners)
    inventory_keys = list(main.inventory_keys) if main.inventory_keys is not None else None
    for reported, key in REPLACEMENT_KEYS.items():
        rows[reported] = replacement.rows[key]
        summaries[reported] = replacement.summaries[key]
        arm_dirs[reported] = replacement.arm_dir(key)
        if reported not in planners:
            # Added arm (main without old-weight rows): register its keys under the reported key.
            planners.append(reported)
            if inventory_keys is not None:
                inventory_keys += [
                    (reported, main.kinematics, scenario, seed)
                    for scenario in main.scenarios
                    for seed in main.seeds
                ]
    return dataclasses.replace(
        main,
        planners=planners,
        inventory_keys=inventory_keys,
        rows=rows,
        summaries=summaries,
        arm_dirs=arm_dirs,
    )


def _old_weight_view(main: Campaign) -> Campaign:
    planners = [p for p in main.planners if p in REPLACEMENT_KEYS]
    return dataclasses.replace(
        main,
        planners=planners,
        inventory_keys=[key for key in main.inventory_keys if key[0] in planners]
        if main.inventory_keys is not None
        else None,
        rows={p: main.rows[p] for p in planners},
        summaries={p: main.summaries[p] for p in planners},
    )


def _sum_failures(*integrities: dict[str, Any]) -> dict[str, Any]:
    failures: Counter[str] = Counter()
    for integrity in integrities:
        failures.update(integrity["evidence_failures"])
    return {"evidence_failures": dict(failures)}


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


WAVE_2_CONFIG_NAME = "paper_experiment_matrix_v2_h600_s30_benchmark_data_v0_2_0_wave_2.yaml"
WAVE_2_W28_CONFIG_NAME = f"{Path(WAVE_2_CONFIG_NAME).stem}_w28.yaml"


def _refuse_wave_2(root: Path) -> None:
    """Send a wave 2 run to its paired reading (``robot_sf.benchmark.wave_2_analysis``).

    Raises:
        AnalysisRefused: ``wave_2_needs_paired_analysis`` for a wave 2 campaign directory.
    """
    blockers: list[dict[str, Any]] = []
    preview = _read_json(root / "preflight" / "preview_scenarios.json", blockers) or {}
    if Path(str(preview.get("config_path") or "")).name in {
        WAVE_2_CONFIG_NAME,
        WAVE_2_W28_CONFIG_NAME,
    }:
        raise AnalysisRefused([_blocker("wave_2_needs_paired_analysis")])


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
    pairing_report: Path | None = None,
    replacement_root: Path | None = None,
    replacement_expected_commit: str | None = None,
    replacement_expected_episodes: int | None = None,
    model_registry: Path | None = None,
) -> dict[str, Any]:
    """Run every integrity check and compute all plan numbers.

    Supply the registered episode count for each input that lacks an episode inventory. With
    ``replacement_root`` the reported main sections use the replacement PPO rows (plan, inputs
    section); the replacement run is checked against its own frozen commit, which defaults to
    ``expected_commit``.

    Returns:
        The analysis payload written as ``analysis.json``.
    """
    if (compare_root is None) != (comparison is None):
        raise AnalysisRefused([_blocker("incomplete_comparison_arguments")])
    _refuse_wave_2(Path(campaign_root))
    main = load_campaign(Path(campaign_root), seed_set_file=seed_set_file)
    main_integrity = check_integrity(
        main, expected_commit=expected_commit, expected_episodes=expected_episodes
    )
    if comparison is not None:
        main_integrity["arm_binding"] = bind_comparison_arm(main, comparison, reference=True)
    seed = _bootstrap_seed(main, bootstrap_seed)
    grid = _grid(main)
    reported, reported_grid, reported_integrity = main, grid, main_integrity
    replacement_inputs = substitution = old_weight = None
    if replacement_root is not None:
        replacement = load_campaign(Path(replacement_root), seed_set_file=seed_set_file)
        replacement_integrity = check_integrity(
            replacement,
            expected_commit=replacement_expected_commit or expected_commit,
            expected_episodes=replacement_expected_episodes,
        )
        registry_path = Path(model_registry) if model_registry else DEFAULT_MODEL_REGISTRY
        arms = check_replacement(main, replacement, registry_path=registry_path)
        replacement_grid = _grid(replacement)
        reported = substitute_replacement(main, replacement)
        reported_grid = {
            **grid,
            **{rep: replacement_grid[key] for rep, key in REPLACEMENT_KEYS.items()},
        }
        reported_integrity = _sum_failures(main_integrity, replacement_integrity)
        replacement_inputs = {
            **replacement_integrity,
            "episodes": sum(len(r) for r in replacement.rows.values()),
            "planners": replacement.planners,
            "scenarios": len(replacement.scenarios),
            "seeds": len(replacement.seeds),
            "model_registry_sha256": _sha256(registry_path),
        }
        _recheck_aggregated(replacement_grid, replacement_integrity, replacement_inputs)
        old = _old_weight_view(main)
        statement: dict[str, Any]
        if old.planners:
            statement = {
                "statement": (
                    "The reported main sections use the replacement-run rows under the reported "
                    "keys; the old-weight rows of _main stand in their own sections."
                ),
                "paired_comparisons": (
                    "Paired comparisons pair each condition run with _main's own rows, so their "
                    "ppo and guarded_ppo rows keep the old weights; the ppo_retrained addendum "
                    "compares with ppo on its existing weights, as the plan declares."
                ),
            }
            old_weight = {
                "planners": old.planners,
                **arm_sections(
                    old, {p: grid[p] for p in old.planners}, seed=seed, integrity=main_integrity
                ),
            }
        else:
            # Plan amendment 2026-12-14: the 0.2.0 waves run no old-weight PPO.
            statement = {
                "statement": (
                    "The reported main sections add the replacement-run rows under the reported "
                    "keys; _main has no rows under these keys (plan amendment 2026-12-14)."
                ),
                "paired_comparisons": (
                    "Paired comparisons pair each condition run with _main's own rows, which "
                    "hold no ppo or guarded_ppo arm."
                ),
            }
        substitution = {
            **statement,
            "arms": arms,
            "pairing": "scenario and seed position; main and replacement share both lists",
        }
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
        **arm_sections(reported, reported_grid, seed=seed, integrity=reported_integrity),
        "substitution": substitution,
        "old_weight": old_weight,
        "comparison": None,
        "comparison_arm": None,
    }
    if replacement_inputs is not None:
        result["inputs"]["replacement"] = replacement_inputs
    if compare_root is not None:
        other = load_campaign(Path(compare_root), seed_set_file=seed_set_file)
        other_integrity = check_integrity(
            other, expected_commit=expected_commit, expected_episodes=compare_expected_episodes
        )
        arm_binding = bind_comparison_arm(other, str(comparison))
        other_grid = _grid(other)
        result["inputs"]["comparison"] = {
            **other_integrity,
            "arm_binding": arm_binding,
            "episodes": sum(len(r) for r in other.rows.values()),
            "planners": other.planners,
            "scenarios": len(other.scenarios),
            "seeds": len(other.seeds),
        }
        # The comparison arm's own tables come from its own rows (review: they repeated main).
        result["comparison_arm"] = {
            "kind": str(comparison),
            **arm_sections(other, other_grid, seed=seed, integrity=other_integrity),
        }
        result["comparison"] = comparison_section(
            main,
            grid,
            other,
            other_grid,
            kind=str(comparison),
            seed=seed,
            task_groups=task_groups,
            pairing_report=pairing_report,
        )
        _recheck_aggregated(other_grid, other_integrity, result["inputs"]["comparison"])
    _recheck_aggregated(grid, main_integrity, result["inputs"]["main"])
    return result


def _recheck_aggregated(grid: dict, integrity: dict[str, Any], inputs: dict[str, Any]) -> None:
    """Post-aggregation recheck: the rows that entered aggregation equal the registered count.

    Raises:
        AnalysisRefused: ``aggregation_count_mismatch`` when the counts differ.
    """
    entered = sum(len(v) for p in grid.values() for v in p.values())
    if entered != integrity["registered_episodes"]:
        raise AnalysisRefused([_blocker("aggregation_count_mismatch", entered=entered)])
    inputs["aggregated_episodes"] = entered


def arm_sections(
    campaign: Campaign, grid: dict, *, seed: int, integrity: dict[str, Any]
) -> dict[str, Any]:
    """Compute the per-arm sections (outcomes through first contact) from one arm's rows.

    Returns:
        The outcome, probe, passage, force and contact sections and the evidence failures.
    """
    attach_step_splits(campaign, grid)
    force, above_cap = force_section(campaign, grid)
    return {
        "main": main_section(campaign, grid, seed=seed),
        "probe": probe_section(campaign, grid),
        "constrained_passage": passage_section(campaign, grid),
        "force": force,
        "contact_attribution": contact_section(campaign, grid),
        "contact_severity": _contact_severity_section(campaign),
        "evidence_failures": {**integrity["evidence_failures"], "peak_above_cap": above_cap},
    }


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


def _shift_table(
    title: str, by_planner: dict[str, Any], *, all_absolute_rates: bool = False
) -> list[str]:
    absolute_rates = {"completion": "Completion"}
    if all_absolute_rates:
        absolute_rates.update(
            collision="Collision",
            pedestrian_collision="Pedestrian collision",
            wall_collision="Wall collision",
            timeout="Timeout",
        )
    columns = [
        "Planner",
        "Δ completion",
        "Δ collision",
        "Δ pedestrian",
        "Δ wall",
        "Δ timeout",
        *(f"{label} main / other" for label in absolute_rates.values()),
        "Flags",
        "Median travel time main / other (joint successes)",
    ]
    lines = [
        f"### {title}",
        "",
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(["---"] * len(columns)) + " |",
    ]
    for p, entry in by_planner.items():
        flags = [r for r in RATES if entry[r]["flag"]]
        tt = entry["travel_time"]
        values = [
            p,
            *(_fmt_ci(entry[r]) for r in RATES),
            *(
                f"{_fmt(entry[rate].get('main'))} / {_fmt(entry[rate].get('other'))}"
                for rate in absolute_rates
            ),
            ", ".join(flags) or "–",
            f"{_fmt(tt['median_main_s'], 1)} / {_fmt(tt['median_other_s'], 1)} s "
            f"({tt['joint_successes']} of {tt['denominator']})",
        ]
        lines.append("| " + " | ".join(values) + " |")
    return [*lines, ""]


def _render_reversals(entries: list[dict[str, Any]]) -> list[str]:
    if not entries:
        return []
    lines = [
        "Completion gaps of adjacent planners in the main order (first minus second), each with "
        f"its paired 95% interval ({BOOTSTRAP_DRAWS} seed-pair draws shared by both conditions):",
        "",
    ]
    return lines + [
        f"- {e['pair'][0]} vs {e['pair'][1]}: gap main {_fmt(e['gap_main'])} "
        f"[{_fmt(e['gap_main_ci95'][0])}, {_fmt(e['gap_main_ci95'][1])}], other "
        f"{_fmt(e['gap_other'])} [{_fmt(e['gap_other_ci95'][0])}, "
        f"{_fmt(e['gap_other_ci95'][1])}], reversal: {e['reversal']}"
        for e in entries
    ]


def _render_comparison(comparison: dict[str, Any]) -> list[str]:  # noqa: C901
    """Render one paired comparison (plant groups, PPO addendum or a whole-matrix arm).

    Returns:
        Markdown lines.
    """
    lines = ["", f"## Paired comparison: {comparison['kind']}", "", comparison["reading"], ""]
    if comparison["kind"] == "ppo_retrained":
        transfer = comparison["retrained_vs_transfer"]
        if "planners" in transfer:
            lines += _shift_table(
                "Retrained vs transfer (each policy minus PPO with existing weights)",
                transfer["planners"],
            )
            lines += [f"Default reading ({transfer['reading_rule']}):", ""]
            lines += [f"- {p}: {entry['reading']}" for p, entry in transfer["planners"].items()]
        else:
            lines += [f"Retrained vs transfer: not available; {transfer['reason']}.", ""]
        lines += [
            "",
            "### v4 vs v3 (arm means; spread = |policy a − policy b| within an arm)",
            "",
            "| Measure | v3 | v4 | Δ v4 − v3 [95%] | Spread v3 / v4 | Exceeds spread | Reading |",
            "| --- | ---: | ---: | --- | --- | --- | --- |",
        ]
        for measure, e in comparison["v4_vs_v3"].items():
            lines.append(
                f"| {measure} | {_fmt(e['arm_value']['v3'])} | {_fmt(e['arm_value']['v4'])} | "
                f"{_fmt_ci(e)} | {_fmt(e['master_seed_spread']['v3'])} / "
                f"{_fmt(e['master_seed_spread']['v4'])} | {e['exceeds_larger_spread']} | "
                f"{e['reading']} |"
            )
        return [*lines, ""]
    if "groups" in comparison:
        regrouping = comparison["regrouping"]
        lines += [
            f"Step-zero regrouping: {regrouping['cases_checked']} shared cases, "
            f"{regrouping['state_matched']} state-matched, {regrouping['not_state_matched']} "
            f"not state-matched, {regrouping['unverified']} unverified; by reason "
            f"{regrouping['by_reason']}.",
            "",
        ]
        for name, group in comparison["groups"].items():
            lines += _shift_table(
                f"{name} ({group['state_matched_pairs']} of {group['pairs_checked']} pairs "
                "state-matched)",
                group["planners"],
                all_absolute_rates=True,
            )
            for arm, ranking in group["rankings"].items():
                order = ", ".join(
                    f"{e['rank']}. {e['planner']} ({_fmt(e['completion_excluding_probe'])})"
                    for e in ranking
                )
                lines.append(f"- completion ranking {arm}: {order or '–'}")
            lines.append("")
        lines += [
            "### Changed tasks",
            "",
            "| Scenario | Source | Pairs | Reasons | Planner | Completion main / other | "
            "Collision main / other |",
            "| --- | --- | ---: | --- | --- | --- | --- |",
        ]
        for scenario, entry in comparison["changed_tasks"].items():
            for p, rates in entry["planners"].items():
                lines.append(
                    f"| {scenario} | {entry['source']} | {entry['pairs']} | "
                    f"{entry['reasons'] or '–'} | {p} | {_fmt(rates['completion_main'])} / "
                    f"{_fmt(rates['completion_other'])} | {_fmt(rates['collision_main'])} / "
                    f"{_fmt(rates['collision_other'])} |"
                )
        if comparison.get("new_in_0_2_0"):
            lines.append(f"- 0.2.0-only scenarios: {', '.join(comparison['new_in_0_2_0'])}")
        return lines
    lines += _shift_table(
        comparison.get("scenario_scope", "all paired scenarios"), comparison["planners"]
    )
    lines += _render_reversals(comparison.get("ranking_reversals", []))
    controls = comparison.get("controls")
    if controls and controls["planners"]:
        lines += _shift_table(
            f"{len(controls['scenarios'])} control scenarios without a background crowd",
            controls["planners"],
        )
    exposure = comparison.get("occlusion_exposure")
    if exposure:
        lines += [
            "",
            "### Occlusion exposure (implemented perception, main rows)",
            "",
            next(iter(exposure.values()))["definition"],
            "",
            "| Planner | Hidden by occlusion (pooled) | Equal-weight scenarios | Beyond range only "
            "| Decision steps | Episodes with / without labels |",
            "| --- | ---: | ---: | ---: | ---: | --- |",
        ]
        for planner, entry in exposure.items():
            lines.append(
                f"| {planner} | {_fmt(entry['occlusion_hidden_share'])} | "
                f"{_fmt(entry['occlusion_hidden_share_equal_weight'])} | "
                f"{_fmt(entry['range_hidden_share'])} | {entry['decision_steps']} | "
                f"{entry['episodes_with_labels']} / {entry['episodes_without_labels']} |"
            )
    treated = comparison.get("treated_scenarios")
    if treated:
        lines += [
            "",
            f"### Treated scenarios (secondary; {len(treated['scenarios'])} of "
            f"{treated['listed']} listed in the plan present)",
            "",
        ]
        if treated["planners"]:
            lines += _shift_table("treated scenarios", treated["planners"])
            lines += _render_reversals(treated["ranking_reversals"])
    return lines


def _ranking_basis_line(main: dict[str, Any]) -> str:
    """State the plan's completion-ranking basis next to the all-scenario mean.

    Returns:
        One Markdown sentence.
    """
    probes = main["probe_scenarios_excluded_from_ranking"]
    if not probes:
        return (
            f"Completion ranking basis: equal-weighted mean over all {main['scenarios']} "
            "scenarios; this run has no safety probe to exclude."
        )
    return (
        f"Completion ranking basis: equal-weighted mean over {main['scenarios'] - len(probes)} "
        f"of {main['scenarios']} scenarios without the safety probe ({', '.join(probes)}); "
        "the all-scenario completion column includes the probe."
    )


def _cap_check_lines(force: dict[str, Any]) -> list[str]:
    lines = []
    for name, law in force["cap_check"]["laws"].items():
        if law["cap_m_s2"] is None:
            lines.append(
                f"- Force law {name}: no cap, so the cap check is {NOT_APPLICABLE} "
                f"({law['peaks']} peaks)."
            )
        else:
            lines.append(
                f"- Force law {name}: cap {law['cap_m_s2']} m/s², {law['peaks_above_cap']} of "
                f"{law['peaks']} peaks above it."
            )
    return lines


def _evidence_failure_line(failures: dict[str, Any]) -> str:
    return (
        f"Evidence failures: missing rows {failures['missing_rows']}, invalid runs "
        f"{failures['invalid_runs']}, fallbacks {failures['fallbacks']}, peaks above cap "
        f"{failures['peak_above_cap']}."
    )


def _arm_headline(label: str, inputs: dict[str, Any], sections: dict[str, Any]) -> list[str]:
    return [
        f"{label}: {inputs['episodes']} episodes, {len(inputs['planners'])} planners, "
        f"{inputs['scenarios']} scenarios, {inputs['seeds']} seeds. "
        f"{_ranking_basis_line(sections['main'])} "
        f"{_evidence_failure_line(sections['evidence_failures'])}",
        "",
    ]


OLD_WEIGHT_LABEL = "Old-weight PPO arms (transfer, not in the reported results)"


def _substitution_lines(result: dict[str, Any]) -> list[str]:
    """State which reported keys carry replacement-run rows and their checkpoint hashes.

    Returns:
        Markdown lines, empty without a replacement run.
    """
    substitution = result.get("substitution")
    if not substitution:
        return []
    replacement = result["inputs"]["replacement"]
    arms = "; ".join(
        f"`{reported}` = rows of `{entry['rows_from']}` ({entry['episodes']} episodes, "
        f"checkpoint sha256 `{entry['checkpoint_sha256']}`)"
        for reported, entry in substitution["arms"].items()
    )
    return [
        f"Substitution: {substitution['statement']} {arms}. The registry entry "
        f"`{REPLACEMENT_MODEL_ID}` pins this hash. Replacement run: commit "
        f"`{replacement['commit']}`, {replacement['episodes']} episodes, paired with main by "
        f"{substitution['pairing']}. {substitution['paired_comparisons']}",
        "",
    ]


def render_markdown(result: dict[str, Any]) -> str:
    """Render the plan's tables as Markdown, each arm's sections from its own rows.

    Returns:
        Markdown text.
    """
    inputs = result["inputs"]["main"]
    arm = result.get("comparison_arm")
    lines = [
        "# 0.2.0 campaign analysis",
        "",
        f"Plan: `{result['plan']['path']}` (sha256 `{result['plan']['sha256']}`).",
        f"Commit `{inputs['commit']}`. Intervals: {result['bootstrap']['draws']} seed-bootstrap "
        "draws, 95% percentile. Rates are equal-weighted scenario means.",
        "",
        *_arm_headline("Main arm", inputs, result),
    ]
    lines += _substitution_lines(result)
    if arm:
        lines += _arm_headline(f"{arm['kind']} arm", result["inputs"]["comparison"], arm)
    lines += _render_arm("Main arm", result)
    if result.get("old_weight"):
        lines += _render_arm(OLD_WEIGHT_LABEL, result["old_weight"])
    if arm:
        lines += _render_arm(f"{arm['kind']} arm", arm)
    comparison = result["comparison"]
    if comparison:
        lines += _render_comparison(comparison)
    lines += ["", f"Multiplicity: {result['multiplicity']['basis']}", ""]
    return "\n".join(lines)


def _render_arm(label: str, sections: dict[str, Any]) -> list[str]:  # noqa: C901
    """Render one arm's sections from outcomes through first pedestrian contact.

    Returns:
        Markdown lines.
    """
    lines = [
        f"## {label}: Outcomes",
        "",
        "| Planner | Completion (ranking basis, without probe) | Completion (all scenarios) | Collision | "
        "Pedestrian collision | Wall collision | Timeout | Episodes |",
        "| --- | --- | --- | --- | --- | --- | --- | ---: |",
    ]
    planners = sections["main"]["planners"]
    for entry in sections["main"]["completion_ranking"] or [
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
    lines += ["", f"## {label}: Safety probe (excluded from the completion ranking)", ""]
    lines += ["| Planner | Zero-contact stops | Share | Classes |", "| --- | ---: | ---: | --- |"]
    for p, entry in sections["probe"]["planners"].items():
        lines.append(
            f"| {p} | {entry['zero_contact_stop']} / {entry['episodes']} | "
            f"{_fmt(entry['zero_contact_stop_share'])} | {entry['classes']} |"
        )
    passage = sections["constrained_passage"]
    lines += ["", f"## {label}: Constrained passage (width-scaled cells)", ""]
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
    force = sections["force"]
    lines += [
        "",
        f"## {label}: Force from the robot to pedestrians",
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
        "Secondary: recorded peak (m/s²). A peak above the cap of the force law that produced "
        "it is an evidence failure.",
        "",
        *_cap_check_lines(force),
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
    lines += ["", f"## {label}: First pedestrian contact (diagnostic, no ranking claim)", ""]
    lines += [
        "Counts, then the share of all episodes / of pedestrian-collision episodes. Missing "
        "record: a pedestrian collision without the first-contact record.",
        "",
        "| Planner | Active | Passive | Passive friendly | Unclassified | Missing record | "
        "No contact | Episodes / with pedestrian collision |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for p, c in sections["contact_attribution"]["planners"].items():
        cells = []
        for name in CONTACT_COUNTS:
            share_all = _fmt(c["share_of_all_episodes"][name])
            share_ped = c["share_of_pedestrian_collision_episodes"].get(name)
            shares = share_all if name == "no_contact" else f"{share_all} / {_fmt(share_ped)}"
            cells.append(f"{c['counts'][name]} ({shares})")
        denominators = c["denominators"]
        lines.append(
            f"| {p} | " + " | ".join(cells) + f" | {denominators['all_episodes']} / "
            f"{denominators['pedestrian_collision_episodes']} |"
        )
    if (severity := sections.get("contact_severity")) is not None:
        lines += _render_contact_severity(label, severity)
    return [*lines, ""]


def _render_contact_severity(label: str, section: dict[str, Any]) -> list[str]:
    """Render the arm's descriptive speed counts as a Markdown table.

    Returns:
        Markdown lines for the first-contact impact speed section.
    """
    bins = " | ".join(CONTACT_SPEED_BINS[:-1])
    lines = [
        "",
        f"## {label}: First-contact impact speed",
        "",
        "First pedestrian contacts by relative speed (m/s). The bins describe speed alone.",
        "",
        f"| Planner | {bins} | Unknown speed | Total contacts |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for planner, entry in section["planners"].items():
        counts = " | ".join(str(entry["counts"][name]) for name in CONTACT_SPEED_BINS)
        lines.append(f"| {planner} | {counts} | {entry['first_pedestrian_contacts']} |")
    return lines


_BLUE, _ORANGE, _INK, _MUTED = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e"


def _style(ax: Any) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(_MUTED)
    ax.tick_params(colors=_MUTED, labelcolor=_INK)
    ax.grid(axis="x", color="#e4e3df", linewidth=0.8)
    ax.set_axisbelow(True)


def _figure_shifts(comparison: dict[str, Any]) -> dict[str, Any]:
    """Return the per-planner shifts the paired-shift figure draws.

    Returns:
        Shifts by planner: the four retrained policies against transfer PPO, the unchanged
        plant group, or all paired scenarios. Empty when main has no old-weight PPO, so the
        PPO addendum has no transfer shifts to draw.
    """
    if "retrained_vs_transfer" in comparison:
        return comparison["retrained_vs_transfer"].get("planners", {})
    if "groups" in comparison:
        return comparison["groups"]["unchanged"]["planners"]
    return comparison["planners"]


def write_figures(result: dict[str, Any], out_dir: Path) -> list[Path]:
    """Write each arm's outcome and impulse figures and, with a comparison, the shift figure.

    Returns:
        Paths of the written figures.
    """
    import matplotlib  # noqa: PLC0415 - plotting stays optional for the JSON path

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415

    paths = _arm_figures(plt, result, out_dir, suffix="")
    arm = result.get("comparison_arm")
    if arm:
        paths += _arm_figures(plt, arm, out_dir, suffix=f"_{arm['kind']}")
    return paths + _shift_figure(plt, result.get("comparison"), out_dir)


def _arm_figures(plt: Any, sections: dict[str, Any], out_dir: Path, *, suffix: str) -> list[Path]:
    """Draw one arm's outcome and impulse figures from that arm's own sections.

    Returns:
        Paths of the two figures.
    """
    paths: list[Path] = []
    planners = sections["main"]["planners"]
    order = [e["planner"] for e in sections["main"]["completion_ranking"]] or list(planners)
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
    paths.append(out_dir / f"outcomes{suffix}.png")
    fig.savefig(paths[-1], dpi=150)
    plt.close(fig)

    force = sections["force"]["planners"]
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
    paths.append(out_dir / f"force_impulse{suffix}.png")
    fig.savefig(paths[-1], dpi=150)
    plt.close(fig)
    return paths


def _shift_figure(plt: Any, comparison: dict[str, Any] | None, out_dir: Path) -> list[Path]:
    """Draw the paired completion and collision shifts of a comparison.

    Returns:
        The figure path, or nothing without a comparison or without shifts to draw.
    """
    paths: list[Path] = []
    by_planner = _figure_shifts(comparison) if comparison else {}
    if comparison and by_planner:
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
    encoded = json_artifact(result)
    json_path.write_text(json.dumps(encoded, indent=2, sort_keys=True, allow_nan=False) + "\n")
    md_path = out_dir / "tables.md"
    md_path.write_text(render_markdown(encoded), encoding="utf-8")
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
    parser.add_argument(
        "--pairing-report",
        type=Path,
        default=None,
        help="Step-zero JSON from scripts/validation/check_step_zero_seed_pairing.py with a "
        "legacy_plant arm on the campaign seeds (legacy_plant).",
    )
    parser.add_argument(
        "--replacement-root",
        type=Path,
        default=None,
        help="Replacement-run campaign (ppo_v0_2_0, guarded_ppo_v0_2_0); its rows replace "
        "ppo and guarded_ppo of main in the reported results, or are added under those keys "
        "when main has none.",
    )
    parser.add_argument(
        "--replacement-expected-commit",
        default=None,
        help="Frozen commit of the replacement run (defaults to --expected-commit).",
    )
    parser.add_argument(
        "--replacement-expected-episodes",
        type=int,
        default=None,
        help="Registered replacement episode count (required without an episode inventory).",
    )
    parser.add_argument(
        "--model-registry",
        type=Path,
        default=None,
        help="Model registry that pins the replacement checkpoint hash (default: "
        "model/registry.yaml).",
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
            pairing_report=args.pairing_report,
            replacement_root=args.replacement_root,
            replacement_expected_commit=args.replacement_expected_commit,
            replacement_expected_episodes=args.replacement_expected_episodes,
            model_registry=args.model_registry,
        )
    except AnalysisRefused as exc:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "status": "refused",
            "blockers": exc.blockers,
        }
        if exc.evidence_failures is not None:
            payload["evidence_failures"] = exc.evidence_failures
        (args.output_dir / "refusal.json").write_text(
            json.dumps(json_artifact(payload), indent=2, allow_nan=False) + "\n"
        )
        logger.error("{}", exc)
        return 2
    for path in write_outputs(result, args.output_dir):
        logger.info("wrote {}", path)
    return 0
