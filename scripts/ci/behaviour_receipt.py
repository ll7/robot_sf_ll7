"""Validate behaviour-change receipts without admitting scientific conclusions.

The release integration owner supplies the independent scope inventory. Missing
scope, job identity or classifications block admission; there is no success-rate
threshold. Independent review must verify the linked job and durable evidence.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
import re
import subprocess
import sys
import zipfile
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from urllib.parse import urlsplit

POLICY_ROOT = Path(__file__).resolve().parents[2]
ROOT = POLICY_ROOT
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if __name__ == "__main__":
    sys.modules["scripts.ci.behaviour_receipt"] = sys.modules[__name__]
SCOPE_FILE = "configs/benchmarks/releases/behaviour_gate_0_1_0.json"
SCOPE_PATH = POLICY_ROOT / SCOPE_FILE
RECEIPT_PHASE = "postmerge"
RECEIPT_GATE_MODE = "report-only"
RECEIPT_GATE_EXPIRY = datetime(2027, 1, 1, tzinfo=UTC)
GATE_PATHS = (
    SCOPE_FILE,
    ".github/workflows/pr-contract-check.yml",
    ".github/workflows/merge-queue-gate.yml",
    "robot_sf/benchmark/artifact_publication.py",
    # These modules derive the planner, command mode, and scenario rows the validator expects.
    "robot_sf/benchmark/algorithm_contract.py",
    "robot_sf/benchmark/algorithm_metadata.py",
    "robot_sf/benchmark/local_model_artifacts.py",
    "robot_sf/benchmark/map_runner_policies/map_runner_policy_resolution.py",
    "robot_sf/benchmark/policy_search_manifest.py",
    "robot_sf/benchmark/release_parameter_freeze.py",
    "robot_sf/training/scenario_loader.py",
    "robot_sf/training/task_bundles.py",
    "scripts/ci/behaviour_receipt",
    "scripts/ci/make_behaviour_receipt.py",
    "scripts/ci/default_path_equivalence.py",
    "scripts/ci/frozen_candidate.py",
    "scripts/ci/pr_contract_check.py",
    "scripts/ci/reduced_behaviour_receipt.py",
    "scripts/ci/run_reduced_behaviour_receipt.py",
    "scripts/dev/check_base_sensitive_gates.py",
    "scripts/dev/check_dependabot_update_policy.py",
    "scripts/dev/check_merge_queue_protection.py",
    "scripts/dev/gh_pr_merge.sh",
    "scripts/dev/merge_queue_gate.py",
    "scripts/dev/pr_carrier_gate.py",
    "scripts/dev/release_evidence_gate.py",
    "scripts/dev/promote_merge_if_ci_green.py",
)
FROZEN_VERSION = re.compile(r"(?<!\d)0[._]0[._]\d+(?!\d)")
# Unversioned inputs named by the 0.0.8 doorway manifests, campaigns, and scenario matrix.
FROZEN_DOORWAY_INPUTS = {
    "configs/algos/guarded_ppo_camera_ready_cpu.yaml",
    "configs/algos/prediction_planner_camera_ready.yaml",
    "configs/algos/predictive_mppi_camera_ready.yaml",
    "configs/algos/risk_dwa_camera_ready.yaml",
    "configs/algos/social_force_resolution_independent_v2_kernel_wrapped_v2.yaml",
    "configs/algos/socnav_sampling_bounded_v2.yaml",
    "configs/benchmarks/alyassi_comparability_map_v2.yaml",
    "configs/benchmarks/issue_9348_three_width_doorway_v1.yaml",
    "configs/benchmarks/paper_experiment_matrix_v2_h600_s30_three_width_doorway_v1.yaml",
    "configs/benchmarks/paper_experiment_matrix_v2_h600_s30_three_width_doorway_v2.yaml",
    "configs/benchmarks/releases/paper_experiment_matrix_v1_release_v0_1_suite_policy.yaml",
    "configs/benchmarks/route_clearance_certifications_v1.yaml",
    "configs/benchmarks/snqi_baseline_camera_ready_v3.json",
    "configs/benchmarks/snqi_weights_camera_ready_v3.json",
    "configs/benchmarks/snqi_v2/anchors.v2.0.json",
    "configs/benchmarks/snqi_v2/calibration.dev1001_1002_scheduled_acquisition.yaml",
    "configs/benchmarks/snqi_v2/family.v2.0.yaml",
    "configs/benchmarks/snqi_v2/weights.v2.0.json",
    "maps/successor_svg_maps/issue_9348_francis2023_narrow_doorway_2p20_v1.svg",
    "maps/successor_svg_maps/issue_9348_francis2023_narrow_doorway_2p80_v1.svg",
    "maps/successor_svg_maps/issue_9728_francis2023_narrow_doorway_feasible_3p60_v1.svg",
}
COMPOSITION_VERSION = "guarded-ppo-composition.v1"
SOFTWARE_VERSION_RE = re.compile(r"(?<![\w.])v?(\d+\.\d+\.\d+(?:\.post\d+)?)(?![\w.])")
TRIGGERS = (
    "robot_sf/planner/",
    "robot_sf/baselines/",
    "robot_sf/sim/",
    "robot_sf/robot/",
    "robot_sf/nav/",
    "robot_sf/gym_env/",
    "fast-pysf/",
    "configs/algos/",
    "configs/baselines/",
    "configs/planners/",
    "configs/robots/",
    "model/",
    "robot_sf/models/",
    "robot_sf/sensor/",
    "robot_sf/ped_npc/",
    "robot_sf/ped_ego/",
    "robot_sf/common/",
    "robot_sf/training/",
    "robot_sf/prediction/",
    "robot_sf/feature_extractors/",
    "robot_sf/feature_extractor.py",
    "scripts/benchmark",
    "scripts/classic_benchmark",
    "scripts/run_social_navigation_benchmark",
    "scripts/tools/run_camera_ready_benchmark",
    "scripts/tools/run_split_camera_ready_campaign",
    "scripts/tools/run_benchmark",
    "scripts/tools/benchmark",
    "scripts/tools/evaluate_",
    "scripts/evaluate.py",
    "scripts/training/",
    "scripts/validation/run_empty_world_sweep.py",
    "maps/",
    "configs/scenarios/",
    "configs/benchmarks/",
    # Covers both physical row producers, their compatibility wrappers, episode
    # schemas/types and campaign accounting. None may bypass receipt admission.
    "robot_sf/benchmark/",
)
BEHAVIOUR_FILES = {
    "robot_sf/benchmark/metrics.py",
    "robot_sf/benchmark/metric_definitions.py",
    "robot_sf/benchmark/path_utils.py",
    "robot_sf/benchmark/exact_repeat_campaign.py",
    "robot_sf/benchmark/event_ledger.py",
    "robot_sf/benchmark/termination_reason.py",
}


def is_trigger_path(path: str) -> bool:
    """Return whether a changed path is in the behaviour gate's production scope."""
    return (
        path != SCOPE_FILE
        and path not in DEPENDENCY_FILES
        and PurePosixPath(path).suffix.lower() != ".md"
        and (path in BEHAVIOUR_FILES or path.startswith(TRIGGERS))
    )


def current_head() -> str:
    """Bind the event source even when CI checks out a synthetic merge."""
    source = os.environ.get("BEHAVIOUR_PR_HEAD_SHA")
    if source is not None:
        _require(_digest(source, 40), "invalid PR source SHA")
        return source
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()


def _release_version_key(release: dict) -> tuple[int, ...] | None:
    """Return the software semver advertised by a GitHub release, if any."""
    tag = str(release.get("tag_name") or "")
    name = str(release.get("name") or "")
    if tag.startswith("artifact/") or tag.startswith("models-"):
        return None
    versions = set(SOFTWARE_VERSION_RE.findall(tag) + SOFTWARE_VERSION_RE.findall(name))
    if len(versions) > 1:
        raise ValueError(f"conflicting software versions for release {tag!r}: {sorted(versions)}")
    if not versions:
        return None
    version = versions.pop()
    parts: list[int] = []
    for chunk in version.replace(".post", ".").split("."):
        parts.append(int(chunk))
    return tuple(parts)


def latest_release(repo: str) -> str:  # noqa: C901 - Keep release ambiguity guards together.
    """Use the latest uniquely identified publication, excluding artifact releases."""
    rows = json.loads(
        subprocess.check_output(
            ["gh", "api", f"repos/{repo}/releases", "--paginate", "--slurp"],
            text=True,
        )
    )
    releases = []
    for page in rows:
        for release in page:
            if release["draft"] or release["prerelease"]:
                continue
            tag = release.get("tag_name")
            if not isinstance(tag, str) or not tag:
                raise ValueError("published release is missing its tag identity")
            if tag.startswith(("artifact/", "models-")):
                continue
            if not release.get("published_at"):
                raise ValueError(f"published release {tag!r} is missing its publication time")
            version_key = _release_version_key(release)
            releases.append((version_key, release["published_at"], tag))
    if not releases:
        raise ValueError("published software release inventory is empty")
    latest_time = max(row[1] for row in releases)
    latest = [row for row in releases if row[1] == latest_time]
    if len(latest) != 1:
        raise ValueError("ambiguous latest software publication")
    if latest[0][0] is None:
        raise ValueError("latest software publication is missing version metadata")
    highest_version = max(row[0] for row in releases if row[0] is not None)
    if sum(row[0] == highest_version for row in releases) != 1:
        raise ValueError("duplicate highest-version software publications")
    return latest[0][2]


def release_source(release: str) -> str:
    """Resolve the immutable published software tag, never a moving branch."""
    return subprocess.check_output(
        ["git", "rev-parse", f"refs/tags/{release}^{{commit}}"], cwd=ROOT, text=True
    ).strip()


def _require(condition: bool, reason: str) -> None:
    if not condition:
        raise ValueError(reason)


def _digest(value: object, length: int = 64) -> bool:
    return isinstance(value, str) and re.fullmatch(rf"[0-9a-f]{{{length}}}", value) is not None


def _uri(value: object) -> bool:
    if not isinstance(value, str):
        return False
    parsed = urlsplit(value)
    host = parsed.hostname or ""
    return (
        parsed.scheme == "https"
        and bool(host)
        and "." in host
        and not parsed.username
        and not parsed.password
        and host not in {"localhost", "127.0.0.1"}
        and not host.endswith(".local")
    )


def _key(row: dict) -> tuple:
    return row["arm"], row["map"], row["seed"]


def require_receipt_only_ancestor(source: str, head: str, label: str) -> None:
    """Preserve execution bytes when evidence is committed after a run or audit."""
    if source == head:
        return
    ancestry = subprocess.run(
        ["git", "merge-base", "--is-ancestor", source, head],
        cwd=ROOT,
        capture_output=True,
        check=False,
    )
    _require(ancestry.returncode == 0, f"{label} source is not an ancestor of PR head")
    changed = (
        subprocess.check_output(
            ["git", "diff", "--name-only", "-z", "--no-renames", source, head], cwd=ROOT
        )
        .decode()
        .split("\0")
    )
    _require(
        all(path.startswith("receipts/behaviour/") for path in changed if path),
        f"non-receipt changes after {label} source invalidate execution identity",
    )


def _reviewed_source(provenance: dict, key: str) -> Path:
    path = POLICY_ROOT / provenance[key]
    _require(
        hashlib.sha256(path.read_bytes()).hexdigest() == provenance[f"{key}_sha256"],
        f"reviewed {key} digest differs from scope inventory",
    )
    return path


def _reviewed_campaign_arms(scope: dict, suite: str | None) -> dict[str, dict]:
    import yaml

    if "sources" not in scope:
        return {}
    campaign = _reviewed_source(scope["sources"][suite], "campaign")
    arms = yaml.safe_load(campaign.read_text(encoding="utf-8"))["planners"]
    _require(
        len(arms) == len(scope["arms"])
        and {arm["key"]: arm["algo"] for arm in arms} == scope["arm_algorithms"],
        "reviewed campaign arms differ from scope inventory",
    )
    return {arm["key"]: arm for arm in arms}


def _declared_composition(scope: dict, arm: str) -> dict | None:
    declarations = scope.get("composite_planners", {})
    _require(
        isinstance(declarations, dict) and declarations.keys() <= set(scope["arms"]),
        "composite declaration must name a reviewed arm",
    )
    declaration = declarations.get(arm)
    if arm not in declarations:
        return None
    _require(
        arm == "guarded_ppo"
        and isinstance(declaration, dict)
        and declaration.get("schema_version") == COMPOSITION_VERSION
        and declaration.get("shield") == "GuardedPPOAdapter"
        and declaration.get("fallback_controller") == "RiskDWAPlannerAdapter"
        and bool(declaration.get("model_id"))
        and _digest(declaration.get("checkpoint_sha256")),
        "invalid Guarded PPO composite declaration",
    )
    return declaration


def _reviewed_arm_commands(
    algorithm: str, arm_config: dict, scenarios: dict[str, str], *, composition: dict | None = None
) -> dict[str, tuple[str, str]]:
    from robot_sf.benchmark.algorithm_metadata import (
        canonical_algorithm_name,
        enrich_algorithm_metadata,
    )
    from robot_sf.benchmark.map_runner_policies.map_runner_policy_resolution import (
        _parse_algo_config,
        _resolve_policy_search_candidate_runtime,
    )

    config_path = arm_config.get("algo_config")
    config_path = str(POLICY_ROOT / config_path) if config_path else None
    config = _parse_algo_config(config_path)
    commands = {}
    for scenario_id, name in scenarios.items():
        effective, effective_config = _resolve_policy_search_candidate_runtime(
            default_algo=algorithm,
            algo_config_path=config_path,
            algo_config=config,
            scenario={"name": name},
            config_root=POLICY_ROOT,
        )
        effective = canonical_algorithm_name(effective)
        profile = enrich_algorithm_metadata(algo=effective)["planner_kinematics"]
        mode = profile["execution_mode"]
        if composition is not None:
            _require(effective == "guarded_ppo", "composite algorithm differs from reviewed arm")
            commands[scenario_id] = (effective, "composite")
            continue
        # The reviewed plain PPO config explicitly asks the policy for (v, omega).
        if effective == "ppo" and effective_config.get("action_space") == "unicycle":
            mode = "native"
        _require(
            mode in {"native", "adapter"} and profile[f"supports_{mode}_commands"],
            "reviewed arm has no supported command mode",
        )
        commands[scenario_id] = (effective, mode)
    return commands


def _reviewed_receipt_commands(scope: dict) -> dict[tuple[str, str], tuple[str, str]]:
    from robot_sf.training.scenario_loader import load_scenarios

    scenarios = {}
    if "sources" in scope:
        for suite, provenance in scope["sources"].items():
            matrix = _reviewed_source(provenance, "matrix")
            scenarios[suite] = [
                row["name"] for row in load_scenarios(matrix, base_dir=matrix.parent)
            ]
    else:
        scenarios[None] = scope["maps"]

    names = [name for suite_names in scenarios.values() for name in suite_names]
    _require(
        len(names) == len(scope["maps"]) and set(names) == set(scope["maps"]),
        "reviewed scenarios differ from scope inventory",
    )
    commands = {}
    for suite, suite_names in scenarios.items():
        arms = _reviewed_campaign_arms(scope, suite)
        for arm in scope["arms"]:
            algorithm = scope.get("arm_algorithms", {}).get(arm, arm)
            for name, contract in _reviewed_arm_commands(
                algorithm,
                arms.get(arm, {}),
                {name: name for name in suite_names},
                composition=_declared_composition(scope, arm),
            ).items():
                commands[(arm, name)] = contract
    return commands


def _receipt_schema(*, pending_review: bool) -> dict:
    schema = json.loads(Path(__file__).with_name("behaviour_receipt.schema.json").read_text())
    if pending_review:
        # Relax only the verdict in the header and the assembled receipt for this call.
        for definition in (schema, schema["$defs"]["header"]):
            definition["properties"]["refute_review"]["properties"]["verdict"]["const"] = (
                "pending_independent_review"
            )
    return schema


def validate_receipt(
    receipt: dict,
    scope: dict,
    head: str,
    release: str,
    baseline_source: str,
    *,
    pending_review: bool = False,
) -> None:
    """Check exact coverage, provenance, exceptions and exhaustive classifications."""
    import jsonschema

    schema = _receipt_schema(pending_review=pending_review)
    jsonschema.Draft202012Validator(schema).validate(receipt)
    scope_digest = hashlib.sha256(
        json.dumps(scope, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    _require(receipt["scope_sha256"] == scope_digest, "scope inventory identity is stale")
    _require(
        receipt["baseline"]["source_sha"] == baseline_source,
        "baseline source does not match the published tag",
    )
    _require(receipt["head_sha"] == head, "receipt head is stale")
    require_receipt_only_ancestor(receipt["scheduler"]["source_sha"], head, "job")
    require_receipt_only_ancestor(
        receipt["interaction_audit"]["source_sha"], head, "real-row audit"
    )
    _require(
        bool(re.fullmatch(r"[1-9]\d*(?:_\d+)?", receipt["scheduler"]["job_id"])),
        "missing scheduler job identity",
    )
    _require(
        receipt["baseline"]["release"] == release,
        "baseline is not the latest published software release",
    )
    _require(
        receipt["baseline"]["comparison"] in {"archived_rows", "development_reconstruction"},
        "invalid baseline comparison",
    )
    _require(
        receipt["baseline"]["differences"],
        "baseline body/config/source differences must be declared",
    )
    _require(
        receipt["vehicle"]["id"] == scope["vehicle_id"], "vehicle does not match the reviewed scope"
    )
    for field in ("arms", "maps"):
        _require(
            isinstance(scope[field], list)
            and bool(scope[field])
            and len(set(scope[field])) == len(scope[field]),
            "required scope inventory is empty or duplicated",
        )
    expected = set(itertools.product(scope["arms"], scope["maps"], range(1001, 1031)))
    rows = receipt["rows"]
    keys = [_key(row) for row in rows]
    _require(
        len(keys) == len(set(keys)) and set(keys) == expected,
        "omitted or duplicate arm/map/development-seed coverage",
    )
    commands = _reviewed_receipt_commands(scope)
    new = {}
    for row in rows:
        expected_algo, required_mode = commands[(row["arm"], row["map"])]
        _require(row["algorithm"] == expected_algo, "row algorithm differs from reviewed arm")
        _require(
            row["execution_mode"] == required_mode,
            "command execution mode does not satisfy the algorithm registry",
        )
        composition = _declared_composition(scope, row["arm"])
        for field in ("composition", "baseline_composition"):
            proof = row.get(field)
            if composition is None:
                _require(proof is None, "undeclared composite evidence")
            else:
                _require(
                    isinstance(proof, dict)
                    and proof["checkpoint_sha256"] == composition["checkpoint_sha256"]
                    and sum(proof["decisions"].values()) > 0,
                    "missing or contradictory paired composite evidence",
                )
        _require(row["controller_executed"], "intended solver/controller did not execute")
        _require(
            not row["fallback"] and not row["degraded"],
            "fallback or degraded execution cannot satisfy the receipt",
        )
        key = _key(row)
        if row["baseline_success"] and not row["success"]:
            new[(*key, "success_to_failure")] = 1
        if row["collisions"] > row["baseline_collisions"]:
            new[(*key, "new_collision")] = row["collisions"] - row["baseline_collisions"]
    classified = [(*_key(row), row["kind"]) for row in receipt["classifications"]]
    _require(
        len(classified) == len(set(classified)) and set(classified) == set(new),
        "every new failure and collision needs exactly one classification",
    )
    _require(
        all(row["count"] == new[(*_key(row), row["kind"])] for row in receipt["classifications"]),
        "classification event counts contradict rows",
    )
    _require(
        all(_uri(row["evidence"]) for row in receipt["classifications"]),
        "classification evidence must be durable",
    )
    _require(
        receipt["exceptions"] == scope["exceptions"],
        "undeclared or omitted vehicle-specific exception",
    )
    declared = {(exception["map"], exception["vehicle"]) for exception in scope["exceptions"]}
    _require(
        all(
            row["class"] != "vehicle_specific_infeasible"
            or (row["map"], scope["vehicle_id"]) in declared
            for row in receipt["classifications"]
        ),
        "infeasible classification requires a reviewed vehicle exception",
    )
    for exception in scope["exceptions"]:
        _require(
            exception["map"] in scope["maps"]
            and exception["vehicle"] == scope["vehicle_id"]
            and _uri(exception["evidence"]),
            "invalid reviewed exception inventory",
        )
    totals = receipt["totals"]
    _require(
        totals
        == {
            "episodes": len(rows),
            "new_failures": sum(k[-1] == "success_to_failure" for k in new),
            "new_collisions": sum(count for k, count in new.items() if k[-1] == "new_collision"),
        },
        "contradictory totals",
    )
    for value, length in (
        (head, 40),
        (receipt["baseline"]["source_sha"], 40),
        (receipt["artifact"]["sha256"], 64),
        (receipt["baseline"]["artifact_sha256"], 64),
        (receipt["baseline"]["config_sha256"], 64),
        (receipt["vehicle"]["body_sha256"], 64),
        (receipt["interaction_audit"]["sha256"], 64),
    ):
        _require(_digest(value, length), "invalid source or artifact identity")
    for uri in (
        receipt["artifact"]["uri"],
        receipt["baseline"]["artifact_uri"],
        receipt["interaction_audit"]["uri"],
        receipt["refute_review"]["uri"],
    ):
        _require(_uri(uri), "missing external evidence identity")
    _require(
        receipt["refute_review"]["head_sha"] == head
        and (pending_review or receipt["refute_review"]["verdict"] == "accepted"),
        "exact-head refute verdict is missing",
    )


# Deliberately separate, base-owned policy switch. An author ruling may disable
# only this dependency rule without weakening production path triggers.
DEPENDENCY_RECEIPTS_ENABLED = True
DEPENDENCY_FILES = {"uv.lock", "pyproject.toml", "fast-pysf/uv.lock", "fast-pysf/pyproject.toml"}
SENSITIVE_DEPENDENCIES = {"torch", "stable-baselines3", "numpy", "gymnasium"}
MAX_ROWS_BYTES = 32 * 1024 * 1024


def dependency_change_requires_receipt(changed_files: list[str], base_ref: str) -> bool:
    """Use the Dependabot parser on exact source changes, excluding base drift."""
    files = set(changed_files) & DEPENDENCY_FILES
    if not DEPENDENCY_RECEIPTS_ENABLED or not files:
        return False
    from scripts.dev.check_dependabot_update_policy import (
        _dependency_group_requirements_from_text,
        _dependency_groups_from_text,
        _project_dependency_rows_from_text,
        changed_lock_package_names,
        git_file_at_ref,
        requirement_package_name,
    )

    head = current_head()
    merge_base = subprocess.check_output(
        ["git", "merge-base", base_ref, head], cwd=ROOT, text=True
    ).strip()
    changed = set()
    for file in sorted(files):
        if not file.endswith("uv.lock"):
            continue
        changed.update(
            changed_lock_package_names(
                git_file_at_ref(ROOT, merge_base, file) or "",
                git_file_at_ref(ROOT, head, file) or "",
            )
        )
    for file in sorted(files):
        if not file.endswith("pyproject.toml"):
            continue

        def sensitive_rows(text: str) -> dict:
            rows = _project_dependency_rows_from_text(text)
            for group in _dependency_groups_from_text(text):
                for requirement in _dependency_group_requirements_from_text(text, group) or []:
                    name = requirement_package_name(requirement)
                    # Unnamed requirements are discarded by the sensitive-name projection below.
                    rows[name] = (*rows.get(name, ()), f"{group}:{requirement}")  # ty: ignore[invalid-assignment]
            return {name: tuple(sorted(rows.get(name, ()))) for name in SENSITIVE_DEPENDENCIES}

        before = sensitive_rows(git_file_at_ref(ROOT, merge_base, file) or "")
        after = sensitive_rows(git_file_at_ref(ROOT, head, file) or "")
        changed.update(name for name in SENSITIVE_DEPENDENCIES if before[name] != after[name])
    return bool(changed & SENSITIVE_DEPENDENCIES)


def load_receipt(header: dict, head: str, *, pending_review: bool = False) -> dict:
    """Load committed rows/classifications at the source SHA and verify their bytes."""
    import jsonschema

    schema = _receipt_schema(pending_review=pending_review)
    jsonschema.Draft202012Validator(schema["$defs"]["header"]).validate(header)
    path = header["rows_artifact"]["path"]
    relative = PurePosixPath(path)
    _require(
        not relative.is_absolute()
        and ".." not in relative.parts
        and path.startswith("receipts/behaviour/")
        and path.endswith(".json")
        and relative.as_posix() == path
        and not any(ord(c) < 32 for c in path),
        "receipt path must be a repository-relative receipts/behaviour JSON file",
    )
    entry = subprocess.check_output(
        ["git", "ls-tree", head, "--", path], cwd=ROOT, text=True
    ).split()
    _require(
        bool(entry) and entry[0] in {"100644", "100755"}, "receipt must be a committed regular file"
    )
    blob = f"{head}:{path}"
    size = int(subprocess.check_output(["git", "cat-file", "-s", blob], cwd=ROOT, text=True))
    _require(size <= MAX_ROWS_BYTES, "receipt payload exceeds the 32 MiB limit")
    raw = subprocess.check_output(["git", "cat-file", "blob", blob], cwd=ROOT)
    if raw.startswith(b"version https://git-lfs.github.com/spec/v1\n"):
        pointer = re.fullmatch(
            rb"version https://git-lfs.github.com/spec/v1\noid sha256:([0-9a-f]{64})\nsize ([0-9]+)\n",
            raw,
        )
        _require(pointer is not None, "invalid receipt LFS pointer")
        # _require raises on None; ty cannot narrow through this validation helper.
        oid, object_size = pointer.groups()  # ty: ignore[unresolved-attribute]
        _require(int(object_size) <= MAX_ROWS_BYTES, "receipt LFS payload exceeds the 32 MiB limit")
        _require(
            oid.decode() == header["rows_artifact"]["sha256"], "receipt LFS pointer digest mismatch"
        )
        # Smudge the exact source pointer, never potentially dirty checkout bytes.
        # Missing downloads must fail, rather than returning the pointer as data.
        raw = subprocess.run(
            ["git", "-c", "lfs.skipdownloaderrors=false", "lfs", "smudge", "--", path],
            input=raw,
            cwd=ROOT,
            capture_output=True,
            check=True,
            env={**os.environ, "GIT_LFS_SKIP_SMUDGE": "0"},
        ).stdout
        _require(len(raw) == int(object_size), "receipt LFS payload size mismatch")
    _require(
        hashlib.sha256(raw).hexdigest() == header["rows_artifact"]["sha256"],
        "receipt payload digest mismatch",
    )
    payload = json.loads(raw)
    jsonschema.Draft202012Validator(
        {"$defs": schema["$defs"], "$ref": "#/$defs/rows_artifact"}
    ).validate(payload)
    classifications = payload["classifications"]
    _require(
        header["classifications"]
        == {
            "count": len(classifications),
            "sha256": hashlib.sha256(
                json.dumps(classifications, sort_keys=True, separators=(",", ":")).encode()
            ).hexdigest(),
        },
        "classification summary differs from the committed payload",
    )
    receipt = {key: value for key, value in header.items() if key != "rows_artifact"}
    receipt.update(
        schema_version="behaviour-change-receipt.v1",
        rows=payload["rows"],
        classifications=classifications,
    )
    return receipt


class TrainEvidenceError(ValueError):
    """A bounded, public-safe refusal from frozen candidate validation."""


def _reduced_policy_installed() -> bool:
    return Path(__file__).with_name("reduced_behaviour_receipt.py").is_file()


def _report_receipt_not_required() -> None:
    print(
        "behaviour receipt not required (0.2.0 foundation phase, report-only until re-armed; "
        "backfill tracked in #10629)"
    )


def _missing_v2_receipt(body: str, base_ref: str, *, report_only: bool) -> list[str]:
    if "behaviour-default-path-equivalence:v1" in body:
        from scripts.ci import default_path_equivalence as equivalence

        if equivalence.ENFORCING and equivalence.MARKER_RE.search(body):
            head = current_head()
            base = subprocess.check_output(
                ["git", "merge-base", base_ref, head], cwd=ROOT, text=True
            ).strip()
            report = equivalence.evaluate(body, ROOT, base, head, is_trigger_path)
            if report["state"] == "eligible":
                return []
            return [
                "BLOCKER: default-path equivalence receipt rejected; a full v2 receipt is required: "
                + report.get("reason", "unknown")
            ]
    if "behaviour-reduced-paired:v1" in body and _reduced_policy_installed():
        from scripts.ci import reduced_behaviour_receipt as reduced

        if reduced.ENFORCING:
            report = reduced.evaluate(body, ROOT, base_ref, current_head())
            if report["state"] == "eligible":
                return []
            return ["BLOCKER: reduced paired receipt rejected; a full v2 receipt is required"]
    if report_only:
        _report_receipt_not_required()
        return []
    return [
        "BLOCKER: behaviour receipt missing or duplicated for a behaviour-changing PR; WAITING_FOR_TRAIN: awaiting exact-head evidence"
    ]


def _reviewed_scenario_inputs(provenance: dict) -> set[str]:
    """Return repository paths for all manifests read by the trusted release matrix."""
    from robot_sf.training.scenario_loader import load_scenarios_for_validation

    matrix = _reviewed_source(provenance, "matrix")
    report = load_scenarios_for_validation(matrix, base_dir=matrix.parent)
    _require(
        bool(report.manifest_sources)
        and not (report.load_error or report.load_issues or report.entry_issues),
        "cannot resolve reviewed matrix scenario inputs",
    )
    return {source.path.relative_to(POLICY_ROOT).as_posix() for source in report.manifest_sources}


def _changes_pinned_main_inputs(scope: dict, changed_files: list[str]) -> bool:
    main_suite = scope["sources"]["main"]
    map_files = scope["map_files"]
    _require(isinstance(map_files, dict) and bool(map_files), "missing scope map inventory")
    pinned_inputs = {main_suite["campaign"], main_suite["matrix"], *map_files.values()}
    return not pinned_inputs.isdisjoint(changed_files) or not _reviewed_scenario_inputs(
        main_suite
    ).isdisjoint(changed_files)


def _utc_now() -> datetime:
    return datetime.now(UTC)


def check_receipt(
    body: str,
    changed_files: list[str],
    repo: str,
    base_ref: str = "origin/main",
    *,
    base_branch: str | None = None,
) -> list[str]:
    """Fail closed for production changes, loading a compact header and source file."""
    protected = base_branch is not None and (
        base_branch.startswith(("release/", "releases/", "frozen/", "artifact/"))
        or bool(FROZEN_VERSION.search(base_branch))
        or any(
            path.startswith(GATE_PATHS)
            or path in FROZEN_DOORWAY_INPUTS
            or (
                path.startswith(("configs/", "maps/", "model/", "receipts/"))
                and (FROZEN_VERSION.search(path) or "benchmark_data_release_s30_h600" in path)
            )
            for path in changed_files
        )
    )
    defer_ordinary_main = RECEIPT_PHASE == "postmerge" and base_branch == "main" and not protected
    report_only_main = (
        base_branch == "main"
        and RECEIPT_GATE_MODE == "report-only"
        and _utc_now() < RECEIPT_GATE_EXPIRY
    )
    v2_markers = (
        re.findall(r"<!--\s*behaviour-change-receipt:v2\b", body) if report_only_main else []
    )
    import jsonschema

    try:
        path_trigger = (
            defer_ordinary_main
            or protected
            or bool(v2_markers)
            or any(is_trigger_path(path) for path in changed_files)
        )
        if not path_trigger and not dependency_change_requires_receipt(changed_files, base_ref):
            return []
        if not SCOPE_PATH.is_file():
            return [
                "BLOCKER: reviewed scope inventory is not installed; merge the release integration owner's inventory before enabling this gate"
            ]
        scope = None
        if defer_ordinary_main:
            # SCOPE_PATH belongs to the event base even when ROOT is the PR checkout.
            scope = json.loads(SCOPE_PATH.read_text())
            if not v2_markers and not _changes_pinned_main_inputs(scope, changed_files):
                return []
        # External v3 reports never replace or veto the existing v2 merge
        # receipt during shadow rollout. The report is evaluated separately.
        matches = re.findall(r"<!--\s*behaviour-change-receipt:v2\s*\n(.*?)-->", body, re.DOTALL)
        if len(matches) > 1:
            return [
                "BLOCKER: blocked: behaviour receipt missing or duplicated for a behaviour-changing PR"
            ]
        _require(not v2_markers or len(v2_markers) == len(matches), "malformed v2 marker")
        if not matches:
            report_only = (
                report_only_main
                and not defer_ordinary_main
                and not (
                    _changes_pinned_main_inputs(json.loads(SCOPE_PATH.read_text()), changed_files)
                )
            )
            return _missing_v2_receipt(body, base_ref, report_only=report_only)
        _require(len(body) <= 65536, "PR body exceeds GitHub's 65,536 character limit")
        header = json.loads(matches[0])
        head = current_head()
        review = header.get("refute_review") if isinstance(header, dict) else None
        pending_review = (
            report_only_main
            and isinstance(review, dict)
            and review.get("verdict") == "pending_independent_review"
            and not _changes_pinned_main_inputs(
                scope or json.loads(SCOPE_PATH.read_text()), changed_files
            )
        )
        receipt = load_receipt(header, head, pending_review=pending_review)
        scope = scope or json.loads(SCOPE_PATH.read_text())
        release = latest_release(repo)
        validate_receipt(
            receipt, scope, head, release, release_source(release), pending_review=pending_review
        )
        if pending_review:
            _report_receipt_not_required()
    except TrainEvidenceError as exc:
        return [f"BLOCKER: blocked: external behaviour receipt rejected: {exc}"]
    except (
        OSError,
        ImportError,
        ValueError,
        KeyError,
        TypeError,
        subprocess.SubprocessError,
        jsonschema.ValidationError,
        zipfile.BadZipFile,
    ) as exc:
        return [
            f"BLOCKER: behaviour receipt rejected ({type(exc).__name__}); verify scope, exact head, baseline, job, payload digest and classification inventory"
        ]
    return []


def report_external(body: str, repo: str, base_ref: str) -> dict:
    """Evaluate v3 evidence in shadow mode without changing merge admission."""
    result = {"mode": "shadow", "state": "blocked", "merge_authorized": False}
    try:
        from scripts.ci import frozen_candidate

        external = re.findall(r"<!--\s*behaviour-change-receipt:v3\s*\n(.*?)-->", body, re.DOTALL)
        frozen_candidate.require(len(external) == 1, "external reference missing or duplicated")
        frozen_candidate.require(len(body) <= 65536, "PR body exceeds GitHub limit")
        head = current_head()
        reference = json.loads(external[0])
        envelope = frozen_candidate.load_external(reference, repo, head)
        release = latest_release(repo)
        frozen_candidate.validate_evidence(
            envelope,
            reference,
            head,
            subprocess.check_output(["git", "rev-parse", base_ref], cwd=ROOT, text=True).strip(),
            json.loads(SCOPE_PATH.read_text()),
            release,
            release_source(release),
        )
    except Exception as exc:  # noqa: BLE001 - No report-only failure may veto v2 admission.
        # Includes RecursionError from deeply nested JSON or validation; process
        # control signals (KeyboardInterrupt/SystemExit) remain uncaught.
        result["reason"] = str(exc)
        return result
    result["state"] = "ready"
    return result


def report_equivalence(body: str, base_ref: str, head: str) -> dict:
    """Report default-path equivalence; report-only output never vetoes or admits."""
    try:
        from scripts.ci import default_path_equivalence as equivalence

        base = subprocess.check_output(
            ["git", "merge-base", base_ref, head], cwd=ROOT, text=True
        ).strip()
        return equivalence.evaluate(body, ROOT, base, head, is_trigger_path)
    except Exception as exc:  # noqa: BLE001 - report-only output must never change admission
        # A report failure must not change admission.
        return {
            "mode": "report-only",
            "state": "refused",
            "merge_authorized": False,
            "reason": str(exc)[:500],
        }


def report_reduced(body: str, base_ref: str, head: str) -> dict | None:
    """Evaluate the advisory tier without affecting the v2 result."""
    if not _reduced_policy_installed():
        return None
    try:
        from scripts.ci import reduced_behaviour_receipt as reduced

        return reduced.evaluate(body, ROOT, base_ref, head)
    except ImportError:
        return {
            "mode": "report-only",
            "state": "refused",
            "merge_authorized": False,
            "reason": "reduced policy unavailable",
        }


def main(argv: list[str] | None = None) -> int:
    """Run the base-owned validator against event metadata and source Git objects."""
    arguments = list(sys.argv[1:] if argv is None else argv)
    if arguments and arguments[0] in {"promotion", "freeze", "assemble"}:
        from scripts.ci import frozen_candidate

        commands = {
            "promotion": frozen_candidate.main,
            "freeze": frozen_candidate.freeze_main,
            "assemble": frozen_candidate.assemble_main,
        }
        return commands[arguments[0]](arguments[1:])
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--github-event-path", type=Path, required=True)
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--base-ref", required=True)
    parser.add_argument(
        "--train-state",
        default="admitted",
        choices=("admitted", "WAITING_FOR_TRAIN", "candidate", "executing", "blocked", "ready"),
    )
    args = parser.parse_args(argv)
    global ROOT
    ROOT = args.repo_root.resolve()
    event = json.loads(args.github_event_path.read_text())
    pr = event["pull_request"]
    _require(
        os.environ.get("BEHAVIOUR_PR_HEAD_SHA") == pr["head"]["sha"],
        "event source SHA is missing or contradictory",
    )
    head = current_head()
    changed_files = (
        subprocess.check_output(
            ["git", "diff", "--name-only", "-z", "--no-renames", f"{args.base_ref}...{head}"],
            cwd=ROOT,
        )
        .decode()
        .split("\0")
    )
    blockers = check_receipt(
        pr.get("body") or "",
        [p for p in changed_files if p],
        event["repository"]["full_name"],
        args.base_ref,
        base_branch=pr.get("base", {}).get("ref"),
    )
    waiting = blockers and all("WAITING_FOR_TRAIN:" in item for item in blockers)
    state = args.train_state
    if blockers:
        state = (
            (state if state in {"candidate", "executing", "blocked"} else "WAITING_FOR_TRAIN")
            if waiting
            else "blocked"
        )
    elif state == "WAITING_FOR_TRAIN":
        state = "admitted"
    print(
        json.dumps(
            {
                "mode": "shadow",
                "train_state": state,
                "merge_blocked": bool(blockers),
                "merge_authorized": False,
            },
            sort_keys=True,
        )
    )
    if "behaviour-default-path-equivalence:v1" in (pr.get("body") or ""):
        print(
            json.dumps(
                {"default_path_equivalence": report_equivalence(pr["body"], args.base_ref, head)},
                sort_keys=True,
            )
        )
    if "behaviour-reduced-paired:v1" in (pr.get("body") or "") or any(
        is_trigger_path(p) for p in changed_files
    ):
        report = report_reduced(pr.get("body") or "", args.base_ref, head)
        if report and report["state"] != "not_applicable":
            print(json.dumps({"reduced_paired_receipt": report}, sort_keys=True))
    if "behaviour-change-receipt:v3" in (pr.get("body") or ""):
        print(
            json.dumps(
                {
                    "preflight": report_external(
                        pr["body"], event["repository"]["full_name"], args.base_ref
                    )
                },
                sort_keys=True,
            )
        )
    for blocker in blockers:
        print(blocker)
    if not blockers:
        print("Behaviour receipt gate: accepted or out of scope")
    return 1 if blockers else 0


if __name__ == "__main__":
    raise SystemExit(main())
