"""Plan and verify the report-only reduced paired behaviour receipt."""

from __future__ import annotations

import hashlib
import itertools
import json
import re
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path

from scripts.ci import behaviour_receipt as gate
from scripts.ci import frozen_candidate
from scripts.validation.run_empty_world_sweep import DEV_SEED_MIN, SUITES

ENFORCING = False
SCHEMA = "behaviour-reduced-paired:v1"
MARKER_RE = re.compile(r"<!--\s*" + SCHEMA + r"\s*\n(.*?)-->", re.DOTALL)
PRODUCER = "scripts/validation/run_empty_world_sweep.py"
# Owner provisioning and enforcement require a separately reviewed adoption.
ACQUISITION_OWNER_IDS: frozenset[int] = frozenset()
WORKERS = 6
SEED_COUNT = 3
ARMS = 14
CELLS = 48
KINEMATICS = "differential_drive"
PREFLIGHT_ARMS = ("goal", "prediction_planner", "predictive_mppi")
EPISODES = ARMS * CELLS * SEED_COUNT
REFUSED = "full v2 receipt required"


def require(condition: bool, reason: str) -> None:
    """Refuse an incomplete, stale or contradictory receipt."""
    if not condition:
        raise ValueError(reason)


def json_bytes(value: object) -> bytes:
    """Encode the one canonical JSON byte representation used by the tier."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def digest(value: object) -> str:
    """Hash canonical JSON."""
    return hashlib.sha256(json_bytes(value)).hexdigest()


def git(root: Path, *args: str) -> bytes:
    """Read Git objects without importing any PR code."""
    return subprocess.check_output(["git", "-C", str(root), *args])


def slot_key(scenario: str, seed: int) -> str:
    """Return a shard-local episode key."""
    return f"{scenario}/{seed}"


@dataclass(frozen=True)
class Task:
    """One exact-source invocation of the base-owned producer."""

    stage: str
    index: int
    side: str
    source_sha: str
    arm: str
    algorithm: str
    scenarios: tuple[str, ...]
    seeds: tuple[int, ...]
    workers: int

    @property
    def name(self) -> str:
        """Name the observation independently of any runner output."""
        return f"{self.stage}-{self.index:03d}"

    @property
    def slots(self) -> frozenset[str]:
        """Enumerate the complete expected shard inventory."""
        return frozenset(
            slot_key(cell, seed) for cell, seed in itertools.product(self.scenarios, self.seeds)
        )


@dataclass(frozen=True)
class Plan:
    """Frozen scope and all paired shard and preflight invocations."""

    base_sha: str
    head_sha: str
    producer_sha256: str
    policy_sha256: str
    preflight: tuple[Task, ...]
    sweep: tuple[Task, ...]

    @property
    def digest(self) -> str:
        """Bind the plan, including worker counts and partitioning."""
        return digest({"schema": SCHEMA, **asdict(self)})


def build_plan(root: Path, base_ref: str, head_ref: str) -> Plan:
    """Resolve the merge base and plan only the base's frozen main-suite cells."""
    import yaml

    head = git(root, "rev-parse", "--verify", f"{head_ref}^{{commit}}").decode().strip()
    bases = git(root, "merge-base", "--all", base_ref, head).decode().splitlines()
    require(len(bases) == 1, "expected one merge base")
    base = bases[0]
    scope = json.loads(git(root, "show", f"{base}:{gate.SCOPE_FILE}"))
    try:
        main = yaml.safe_load(git(root, "show", f"{base}:{SUITES['main']}"))
        width = yaml.safe_load(git(root, "show", f"{base}:{scope['sources']['width']['matrix']}"))
    except yaml.YAMLError as exc:
        raise ValueError("base scope YAML is invalid") from exc
    width_names = {row["name"] for row in width["scenarios"]}
    scenarios = tuple(cell for cell in scope["maps"] if cell not in width_names)
    arms = tuple(scope["arms"])
    algorithms = scope["arm_algorithms"]
    require(
        len(arms) == len(set(arms)) == ARMS
        and len(scenarios) == len(set(scenarios)) == CELLS
        and len(width_names) == 3
        and width_names <= set(scope["maps"])
        and set(arms) == set(algorithms)
        and algorithms == {row["key"]: row["algo"] for row in main["planners"]}
        and main["kinematics_matrix"] == [KINEMATICS],
        "base scope is not the frozen paper matrix",
    )
    seeds = tuple(range(DEV_SEED_MIN, DEV_SEED_MIN + SEED_COUNT))
    preflight, sweep = [], []
    for side, source in (("base", base), ("head", head)):
        for arm in PREFLIGHT_ARMS:
            for workers in (1, WORKERS):
                preflight.append(
                    Task(
                        "preflight",
                        len(preflight),
                        side,
                        source,
                        arm,
                        algorithms[arm],
                        scenarios[:1],
                        seeds,
                        workers,
                    )
                )
        for arm in arms:
            batch = 2 if arm in PREFLIGHT_ARMS[1:] else 6
            for offset in range(0, CELLS, batch):
                sweep.append(
                    Task(
                        "sweep",
                        len(sweep),
                        side,
                        source,
                        arm,
                        algorithms[arm],
                        scenarios[offset : offset + batch],
                        seeds,
                        WORKERS,
                    )
                )
    policy_files = (Path(__file__), Path(__file__).with_name("run_reduced_behaviour_receipt.py"))
    policy_sha256 = digest(
        {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in policy_files}
    )
    return Plan(
        base,
        head,
        hashlib.sha256(git(root, "show", f"{base}:{PRODUCER}")).hexdigest(),
        policy_sha256,
        tuple(preflight),
        tuple(sweep),
    )


def observation_path(directory: Path, task: Task) -> Path:
    """Locate a single expected observation under independent acquisition custody."""
    return directory / f"{task.name}.json"


def _read_observation(
    directory: Path, plan_sha256: str, task: Task, preflight: str | None = None
) -> dict[str, str]:
    path = observation_path(directory, task)
    require(path.is_file() and not path.is_symlink(), f"missing {task.stage} observation")
    data = json.loads(path.read_bytes(), object_pairs_hook=unique_object)
    rows = data.get("rows")
    binding = {"preflight_sha256": preflight} if preflight is not None else {}
    require(
        data
        == {
            "plan_sha256": plan_sha256,
            "task": task.name,
            "source_sha": task.source_sha,
            "workers": task.workers,
            "rows": rows,
            **binding,
        },
        f"{task.stage} observation source, worker count or plan mismatch",
    )
    require(
        isinstance(rows, dict)
        and rows.keys() == task.slots
        and all(gate._digest(value) for value in rows.values()),
        f"{task.stage} episode coverage mismatch",
    )
    return rows


def unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    """Decode JSON objects without silently accepting duplicate properties."""
    result = dict(pairs)
    require(len(result) == len(pairs), "duplicate JSON property")
    return result


def verify_preflight(plan: Plan, directory: Path) -> str:
    """Require matching rows at both worker counts on both revisions."""
    observed = {}
    plan_sha256 = plan.digest
    for low, high in zip(plan.preflight[::2], plan.preflight[1::2], strict=True):
        left = _read_observation(directory, plan_sha256, low)
        right = _read_observation(directory, plan_sha256, high)
        require(left == right, f"worker-count determinism failed for {low.side} {low.arm}")
        observed[low.name] = observed[high.name] = left
    return digest(observed)


def verify_acquisitions(plan: Plan, directory: Path, claim: dict | None = None) -> dict:
    """Reconstruct the manifest from independently acquired episode observations."""
    if claim is not None:
        require(
            claim.get("head_sha") == plan.head_sha and claim.get("base_sha") == plan.base_sha,
            "claim source identity mismatch",
        )
    preflight = verify_preflight(plan, directory)
    rows: dict[str, dict[str, str]] = {"base": {}, "head": {}}
    plan_sha256 = plan.digest
    for task in plan.sweep:
        observed = _read_observation(directory, plan_sha256, task, preflight)
        rows[task.side].update({f"{task.arm}/{key}": value for key, value in observed.items()})
    require(all(len(side) == EPISODES for side in rows.values()), "incomplete paper matrix")
    require(rows["base"] == rows["head"], "paired episode bytes differ")
    manifest = {
        "schema": SCHEMA,
        "base_sha": plan.base_sha,
        "head_sha": plan.head_sha,
        "producer_sha256": plan.producer_sha256,
        "policy_sha256": plan.policy_sha256,
        "plan_sha256": plan_sha256,
        "preflight_sha256": preflight,
        "episodes_per_side": EPISODES,
        "base_rows_sha256": digest(rows["base"]),
        "head_rows_sha256": digest(rows["head"]),
    }
    if claim is not None:
        require(claim == header(manifest), "claim differs from independently measured manifest")
    return manifest


def header(manifest: dict) -> dict:
    """Return the public claim, without raw episode data or seed values."""
    return {
        "base_sha": manifest["base_sha"],
        "head_sha": manifest["head_sha"],
        "manifest_sha256": digest(manifest),
    }


def eligible_diff(root: Path, base: str, head: str) -> bool:
    """Select existing runtime Python edits and ordinary test/docs companions."""
    from scripts.ci.default_path_equivalence import (
        REGULAR_MODES,
        _code_name_reason,
        _reserved_module_names,
    )

    raw = git(root, "diff", "--raw", "-z", "--no-renames", base, head).decode()
    fields = raw.removesuffix("\0").split("\0") if raw else []
    runtime_edit = False
    reserved = None
    for meta, path in zip(fields[::2], fields[1::2], strict=True):
        old_mode, new_mode, _, _, status = meta[1:].split()
        if new_mode not in REGULAR_MODES or (status == "M" and old_mode != new_mode):
            return False
        if status in {"A", "M"} and path.startswith("docs/") and path.endswith(".md"):
            continue
        if status in {"A", "M"} and path.startswith("tests/") and path.endswith(".py"):
            if reserved is None:
                reserved = _reserved_module_names(root, base)
            if _code_name_reason(root, base, path, reserved) is None:
                continue
        if (
            status == "M"
            and path.startswith("robot_sf/")
            and path.endswith(".py")
            and gate.is_trigger_path(path)
        ):
            runtime_edit = True
            continue
        return False
    return runtime_edit


def _validate_owner_record(record: dict, plan: Plan, claim: dict) -> None:
    manifest = record.get("manifest")
    if not isinstance(manifest, dict):
        raise ValueError("independent acquisition manifest missing")
    require(
        record == {"schema": SCHEMA, "manifest": manifest, "opt_in_reviewed": True}
        and record["opt_in_reviewed"] is True,
        "independent opt-in review or acquisition record missing",
    )
    row_digest = manifest.get("base_rows_sha256")
    preflight = manifest.get("preflight_sha256")
    require(
        gate._digest(row_digest)
        and gate._digest(preflight)
        and manifest
        == {
            "schema": SCHEMA,
            "base_sha": plan.base_sha,
            "head_sha": plan.head_sha,
            "producer_sha256": plan.producer_sha256,
            "policy_sha256": plan.policy_sha256,
            "plan_sha256": plan.digest,
            "preflight_sha256": preflight,
            "episodes_per_side": EPISODES,
            "base_rows_sha256": row_digest,
            "head_rows_sha256": row_digest,
        }
        and header(manifest) == claim,
        "claim differs from independently measured manifest",
    )


def evaluate(body: str, root: Path, base_ref: str, head: str) -> dict:
    """Report candidates and verify claims only against an immutable owner record."""
    report = {
        "mode": "enforcing" if ENFORCING else "report-only",
        "state": "not_applicable",
        "merge_authorized": False,
    }
    try:
        base = git(root, "merge-base", base_ref, head).decode().strip()
        require(eligible_diff(root, base, head), "diff is outside the reduced paired tier")
        matches = MARKER_RE.findall(body)
        if SCHEMA not in body:
            return dict(report, state="candidate")
        require(len(body) <= 65536 and len(matches) == 1, "invalid reduced receipt marker")
        claim = json.loads(matches[0], object_pairs_hook=unique_object)
        require(
            isinstance(claim, dict)
            and claim.keys() == {"base_sha", "head_sha", "manifest_sha256"}
            and claim["base_sha"] == base
            and claim["head_sha"] == head
            and gate._digest(claim["manifest_sha256"]),
            "claim source identity or digest mismatch",
        )
        plan = build_plan(root, base_ref, head)
        record, _ = frozen_candidate.load_owner_record(
            f"artifact/behaviour-reduced-{claim['manifest_sha256']}", ACQUISITION_OWNER_IDS
        )
        _validate_owner_record(record, plan, claim)
    except (
        AttributeError,
        ImportError,
        KeyError,
        OSError,
        RecursionError,
        TypeError,
        ValueError,
        subprocess.SubprocessError,
    ) as exc:
        # Avoid echoing raw Git/CLI errors, paths, or any supplied claim content.
        reason = str(exc) if type(exc) is ValueError else "independent acquisition unavailable"
        if isinstance(exc, (json.JSONDecodeError, UnicodeError)):
            reason = "invalid reduced receipt format"
        return dict(report, state="refused" if SCHEMA in body else "not_applicable", reason=reason)
    return dict(report, state="eligible")
