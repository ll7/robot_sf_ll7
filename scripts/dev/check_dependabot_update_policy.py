#!/usr/bin/env python3
"""Validate dependency update lanes and route them to existing CI evidence.

This checker owns the repository's dependency-risk classification. It does not
run a second dependency test suite. Instead, it proves that the Dependabot
groups and the existing CI aggregate still provide the focused compatibility
surfaces required by the policy manifest.

When a pull request changes a lockfile or project dependency declaration, the
checker compares the exact base and head lock rows through the canonical
profile-aware coherence contract, retains deterministic resolution evidence,
classifies direct packages from the canonical policy, and rejects mixed
material direct-risk lanes. It also checks changed workflow action pins for
stale exact references elsewhere in the tracked HEAD tree. Unknown direct
packages are rejected until the policy is deliberately extended.

An opt-in sync mode rewrites those coupled stale pins without hand-editing
fixtures: ``--sync-action-pins`` previews the per-file diffs, and adding
``--apply`` writes them after the same fail-closed checks. The default stays
report-only and the guard keeps rejecting stale references.
"""

from __future__ import annotations

import argparse
import difflib
import fnmatch
import json
import re
import subprocess
import sys
import tomllib
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml
from packaging.specifiers import SpecifierSet
from packaging.version import Version

from scripts.dev.check_dependency_coherence import (
    CoherenceError,
    canonical_lock_value,
    compare_lock_resolution,
    load_manifest,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_POLICY = REPO_ROOT / "scripts/validation/dependabot_update_policy.v1.json"
DEFAULT_DEPENDABOT_CONFIG = REPO_ROOT / ".github/dependabot.yml"
DEFAULT_CI_WORKFLOW = REPO_ROOT / ".github/workflows/ci.yml"
DEFAULT_COHERENCE_MANIFEST = REPO_ROOT / "scripts/validation/dependency_coherence.v1.json"

DEPENDENCY_FILES = (
    "pyproject.toml",
    "uv.lock",
    "fast-pysf/pyproject.toml",
    "fast-pysf/uv.lock",
)
PROJECT_FILES = ("pyproject.toml", "fast-pysf/pyproject.toml")
LOCK_FILES = ("uv.lock", "fast-pysf/uv.lock")
PACKAGE_TOKEN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
WORKFLOW_ACTION_VALUE = re.compile(
    r"^(?P<action>(?!\.)[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)+)@(?P<sha>[0-9a-fA-F]{40})$"
)
CI_SETUP_ACTION = "./.github/actions/setup-ci-python"
WORKFLOW_PATH_PREFIX = ".github/workflows/"
WORKFLOW_SUFFIXES = {".yml", ".yaml"}


class PolicyError(ValueError):
    """Raised when dependency-policy evidence is incomplete or inconsistent."""


class WorkflowActionPinError(PolicyError):
    """Raised when a changed workflow leaves an old action pin in the HEAD tree."""

    def __init__(self, message: str, report: Mapping[str, Any]) -> None:
        """Keep the structured guard report alongside the actionable error."""
        super().__init__(message)
        self.report = dict(report)


def normalize_package_name(name: str) -> str:
    """Return the PEP 503 comparison form for a package name."""
    return re.sub(r"[-_.]+", "-", name.strip().lower())


def requirement_package_name(value: Any) -> str | None:
    """Extract a package name from a PEP 508 requirement string."""
    if not isinstance(value, str):
        return None
    match = PACKAGE_TOKEN.match(value.strip())
    return normalize_package_name(match.group(0)) if match else None


def _as_mapping(value: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise PolicyError(f"{label} must be an object")
    return value


def _as_string_list(value: Any, label: str) -> list[str]:
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise PolicyError(f"{label} must be a list of strings")
    return list(value)


def _requirement_name_and_extras(value: Any) -> tuple[str | None, tuple[str, ...]]:
    """Return a requirement's normalized project name and extras."""
    if not isinstance(value, str):
        return None, ()
    match = re.match(
        r"^\s*(?P<name>[A-Za-z0-9][A-Za-z0-9._-]*)(?:\[(?P<extras>[^\]]*)\])?",
        value,
    )
    if match is None:
        return None, ()
    extras = tuple(
        sorted(
            normalize_package_name(extra)
            for extra in (part.strip() for part in (match.group("extras") or "").split(","))
            if extra
        )
    )
    return normalize_package_name(match.group("name")), extras


def _validated_ci_only_group(group_name: str, value: Any) -> dict[str, Any]:  # noqa: C901, PLR0912
    """Validate and normalize one explicitly supported CI-only profile."""
    profile = _as_mapping(value, f"ci_only_dependency_groups.{group_name}")
    required = {
        "declaration",
        "lockfile",
        "root_project",
        "root_requirement",
        "allowed_packages",
        "requirements",
        "required_jobs",
    }
    missing = sorted(required - set(profile))
    if missing:
        raise PolicyError(
            f"ci_only_dependency_groups.{group_name} is missing: {', '.join(missing)}"
        )
    if profile["declaration"] != "pyproject.toml":
        raise PolicyError(
            f"ci_only_dependency_groups.{group_name}.declaration must be pyproject.toml"
        )
    if profile["lockfile"] != "uv.lock":
        raise PolicyError(f"ci_only_dependency_groups.{group_name}.lockfile must be uv.lock")

    root_project = profile["root_project"]
    if not isinstance(root_project, str) or not root_project:
        raise PolicyError(f"ci_only_dependency_groups.{group_name}.root_project must be a package")
    normalized_root = normalize_package_name(root_project)
    root_requirement = profile["root_requirement"]
    requirement_root, root_extras = _requirement_name_and_extras(root_requirement)
    if requirement_root != normalized_root:
        raise PolicyError(
            f"ci_only_dependency_groups.{group_name}.root_requirement must name {root_project!r}"
        )

    allowed_packages = _as_string_list(
        profile["allowed_packages"],
        f"ci_only_dependency_groups.{group_name}.allowed_packages",
    )
    normalized_packages = [normalize_package_name(package) for package in allowed_packages]
    if not normalized_packages or any(not package for package in normalized_packages):
        raise PolicyError(
            f"ci_only_dependency_groups.{group_name}.allowed_packages must be non-empty"
        )
    if len(set(normalized_packages)) != len(normalized_packages):
        raise PolicyError(
            f"ci_only_dependency_groups.{group_name}.allowed_packages contains duplicates"
        )
    if normalized_root in normalized_packages:
        raise PolicyError(
            f"ci_only_dependency_groups.{group_name}.allowed_packages must exclude the root project"
        )

    requirements = _as_mapping(
        profile["requirements"], f"ci_only_dependency_groups.{group_name}.requirements"
    )
    normalized_requirements: dict[str, str] = {}
    for package, requirement in requirements.items():
        if not isinstance(package, str) or not package:
            raise PolicyError(
                f"ci_only_dependency_groups.{group_name}.requirements keys must be packages"
            )
        normalized_package = normalize_package_name(package)
        if normalized_package in normalized_requirements:
            raise PolicyError(
                f"ci_only_dependency_groups.{group_name}.requirements contains duplicates"
            )
        if not isinstance(requirement, str) or not requirement:
            raise PolicyError(
                f"ci_only_dependency_groups.{group_name}.requirements.{package} must be a requirement"
            )
        if requirement_package_name(requirement) != normalized_package:
            raise PolicyError(
                f"ci_only_dependency_groups.{group_name}.requirements.{package} names another package"
            )
        normalized_requirements[normalized_package] = requirement
    if set(normalized_requirements) != set(normalized_packages):
        raise PolicyError(
            f"ci_only_dependency_groups.{group_name}.requirements must match allowed_packages"
        )

    required_jobs = _as_string_list(
        profile["required_jobs"], f"ci_only_dependency_groups.{group_name}.required_jobs"
    )
    if not required_jobs or any(not job for job in required_jobs):
        raise PolicyError(f"ci_only_dependency_groups.{group_name} requires a CI job")
    if len(set(required_jobs)) != len(required_jobs):
        raise PolicyError(
            f"ci_only_dependency_groups.{group_name}.required_jobs contains duplicates"
        )
    return {
        "declaration": "pyproject.toml",
        "lockfile": "uv.lock",
        "root_project": normalized_root,
        "root_requirement": root_requirement,
        "root_extras": root_extras,
        "allowed_packages": tuple(sorted(normalized_packages)),
        "requirements": normalized_requirements,
        "required_jobs": required_jobs,
    }


def load_policy(path: Path = DEFAULT_POLICY) -> dict[str, Any]:
    """Load the JSON policy and perform the executable shape checks."""
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise PolicyError(f"unable to load policy {path}: {exc}") from exc
    if not isinstance(payload, Mapping):
        raise PolicyError("policy root must be an object")
    validate_policy(payload)
    return dict(payload)


def validate_policy(policy: Mapping[str, Any]) -> None:  # noqa: C901, PLR0912
    """Validate policy invariants that affect classification and CI routing."""
    required = {
        "schema_version",
        "policy_name",
        "dependabot_config",
        "ci_workflow",
        "aggregate_job",
        "ci_only_dependency_groups",
        "classes",
        "transitive_fallback",
        "blocked_versions",
        "security_updates",
        "rollback",
    }
    missing = sorted(required - set(policy))
    if missing:
        raise PolicyError(f"policy is missing required keys: {', '.join(missing)}")
    if policy["schema_version"] != "robot-sf.dependabot-update-policy.v1":
        raise PolicyError(f"unsupported policy schema: {policy['schema_version']!r}")
    if policy["dependabot_config"] != ".github/dependabot.yml":
        raise PolicyError("policy must own .github/dependabot.yml")
    if policy["ci_workflow"] != ".github/workflows/ci.yml":
        raise PolicyError("policy must route through .github/workflows/ci.yml")

    classes = policy["classes"]
    if not isinstance(classes, list) or not classes:
        raise PolicyError("policy classes must be a non-empty list")
    class_ids: set[str] = set()
    package_owners: dict[str, str] = {}
    for index, raw_class in enumerate(classes):
        item = _as_mapping(raw_class, f"classes[{index}]")
        for key in ("id", "risk", "update_lane", "packages", "required_jobs", "focused_test_paths"):
            if key not in item:
                raise PolicyError(f"classes[{index}] is missing {key!r}")
        class_id = item["id"]
        if not isinstance(class_id, str) or not class_id:
            raise PolicyError(f"classes[{index}].id must be a non-empty string")
        if class_id in class_ids:
            raise PolicyError(f"duplicate dependency class id: {class_id}")
        class_ids.add(class_id)
        packages = _as_string_list(item["packages"], f"classes[{index}].packages")
        if len(set(packages)) != len(packages):
            raise PolicyError(f"classes[{index}].packages contains duplicates")
        if not _as_string_list(item["required_jobs"], f"classes[{index}].required_jobs"):
            raise PolicyError(f"classes[{index}] requires at least one CI job")
        if not _as_string_list(item["focused_test_paths"], f"classes[{index}].focused_test_paths"):
            raise PolicyError(f"classes[{index}] requires at least one focused test path")
        for package in packages:
            normalized = normalize_package_name(package)
            previous = package_owners.get(normalized)
            if previous is not None:
                raise PolicyError(
                    f"package {normalized!r} appears in both {previous!r} and {class_id!r}"
                )
            package_owners[normalized] = class_id

    fallback = _as_mapping(policy["transitive_fallback"], "transitive_fallback")
    for key in ("id", "risk", "update_lane", "required_jobs", "focused_test_paths"):
        if key not in fallback:
            raise PolicyError(f"transitive_fallback is missing {key!r}")
    if fallback["risk"] != "unknown":
        raise PolicyError("transitive_fallback.risk must remain 'unknown'")
    _as_string_list(fallback["required_jobs"], "transitive_fallback.required_jobs")
    _as_string_list(fallback["focused_test_paths"], "transitive_fallback.focused_test_paths")

    security = _as_mapping(policy["security_updates"], "security_updates")
    if security.get("independent") is not True:
        raise PolicyError("security updates must remain independently actionable")
    _as_string_list(security.get("required_jobs"), "security_updates.required_jobs")

    profile_groups = _as_mapping(policy["ci_only_dependency_groups"], "ci_only_dependency_groups")
    if not profile_groups:
        raise PolicyError("ci_only_dependency_groups must define at least one group")
    for group_name, raw_profile in profile_groups.items():
        if not isinstance(group_name, str) or not group_name:
            raise PolicyError("ci_only_dependency_groups keys must be non-empty strings")
        _validated_ci_only_group(group_name, raw_profile)


def _workflow_strings(value: Any) -> Iterable[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, Mapping):
        for child in value.values():
            yield from _workflow_strings(child)
    elif isinstance(value, list):
        for child in value:
            yield from _workflow_strings(child)


def _setup_action_sync_args(job_name: str, job: Mapping[str, Any]) -> list[Any]:
    """Return sync arguments from every shared CI setup action in one job."""
    steps = job.get("steps", [])
    if not isinstance(steps, list):
        raise PolicyError(f"CI jobs.{job_name}.steps must be a list")
    sync_args: list[Any] = []
    for index, raw_step in enumerate(steps):
        step = _as_mapping(raw_step, f"CI jobs.{job_name}.steps[{index}]")
        if step.get("uses") != CI_SETUP_ACTION:
            continue
        with_block = step.get("with", {})
        if not isinstance(with_block, Mapping):
            raise PolicyError(f"CI jobs.{job_name}.steps[{index}].with must be an object")
        sync_args.append(with_block.get("sync-args"))
    return sync_args


def _validate_ci_only_profile_jobs(
    jobs: Mapping[str, Any], profile_groups: Mapping[str, Any]
) -> None:
    """Require each CI-only profile job to materialize its exact dependency group."""
    for group_name, raw_profile in profile_groups.items():
        profile = _validated_ci_only_group(str(group_name), raw_profile)
        expected_sync_args = f"--group {group_name} --frozen"
        for job_name in profile["required_jobs"]:
            job = _as_mapping(jobs.get(job_name), f"CI jobs.{job_name}")
            observed_sync_args = _setup_action_sync_args(job_name, job)
            if observed_sync_args != [expected_sync_args]:
                raise PolicyError(
                    f"CI-only dependency group {group_name!r} job {job_name!r} must contain "
                    f"exactly one {CI_SETUP_ACTION!r} step with sync-args "
                    f"{expected_sync_args!r}; observed {observed_sync_args!r}"
                )


def _root_uv_update(document: Mapping[str, Any]) -> Mapping[str, Any]:
    updates = document.get("updates")
    if not isinstance(updates, list):
        raise PolicyError("Dependabot configuration must define an updates list")
    for update in updates:
        if (
            isinstance(update, Mapping)
            and update.get("package-ecosystem") == "uv"
            and update.get("directory") == "/"
        ):
            return update
    raise PolicyError("Dependabot configuration has no root uv update entry")


def _patterns_for_group(group: Any, label: str) -> list[str]:
    mapping = _as_mapping(group, label)
    return _as_string_list(mapping.get("patterns"), f"{label}.patterns")


def _matches_group(package: str, group: Any, label: str) -> bool:
    return any(
        fnmatch.fnmatchcase(package, pattern.lower())
        for pattern in _patterns_for_group(group, label)
    )


def validate_dependabot_config(path: Path = DEFAULT_DEPENDABOT_CONFIG) -> None:  # noqa: C901
    """Ensure the root groups express risk lanes without a catch-all."""
    try:
        document = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise PolicyError(f"unable to load Dependabot configuration {path}: {exc}") from exc
    document = _as_mapping(document, "Dependabot configuration")
    root_update = _root_uv_update(document)
    groups = _as_mapping(root_update.get("groups"), "root uv groups")
    if "python-minor-patch" in groups:
        raise PolicyError("the mixed-risk python-minor-patch group must be removed")
    required_groups = {"developer-tooling", "serialization-data", "experiment-integrations"}
    missing = sorted(required_groups - set(groups))
    if missing:
        raise PolicyError(f"root uv groups are missing: {', '.join(missing)}")
    for group_name, group in groups.items():
        if not isinstance(group, Mapping):
            continue
        applies_to = group.get("applies-to")
        if applies_to == "security-updates":
            raise PolicyError("security updates must not be attached to a normal group")
        if applies_to not in (None, "version-updates"):
            raise PolicyError(
                f"root uv group {group_name!r} has unsupported applies-to value {applies_to!r}"
            )

    developer = groups["developer-tooling"]
    for package in ("ruff", "mypy", "pylint", "pre-commit", "pytest"):
        if not _matches_group(package, developer, "developer-tooling"):
            raise PolicyError(f"developer-tooling group does not cover {package}")

    serialization = groups["serialization-data"]
    experiment = groups["experiment-integrations"]
    if not _matches_group("orjson", serialization, "serialization-data"):
        raise PolicyError("serialization-data group must cover orjson")
    if not _matches_group("wandb", experiment, "experiment-integrations"):
        raise PolicyError("experiment-integrations group must cover wandb")

    high_impact = {"numba", "orjson", "wandb", "pyarrow"}
    for package in high_impact:
        matching_groups = [
            group_name
            for group_name, group in groups.items()
            if _matches_group(package, group, f"root uv groups.{group_name}")
        ]
        if package in {"numba", "pyarrow"} and matching_groups:
            raise PolicyError(
                f"{package} must remain an individual update, but matches {matching_groups}"
            )
        if package == "orjson" and matching_groups != ["serialization-data"]:
            raise PolicyError(f"orjson must only match serialization-data, got {matching_groups}")
        if package == "wandb" and matching_groups != ["experiment-integrations"]:
            raise PolicyError(
                f"wandb must only match experiment-integrations, got {matching_groups}"
            )


def _versions_around(*ranges: SpecifierSet) -> list[Version]:
    """Return the bounds of the ranges with their next lower and higher neighbors."""
    versions = set()
    for bound in [Version(item.version) for item_set in ranges for item in item_set]:
        major, minor, patch = (*bound.release, 0, 0)[:3]
        if patch:
            versions.add((major, minor, patch - 1))
        elif minor:
            versions.add((major, minor - 1, 999))
        elif major:
            versions.add((major - 1, 999, 999))
        versions |= {
            (major, minor, patch),
            (major, minor, patch + 1),
            (major, minor + 1, 0),
            (major + 1, 0, 0),
        }
    return [Version(".".join(map(str, version))) for version in sorted(versions)]


def validate_blocked_versions(
    repo_root: Path, policy: Mapping[str, Any], dependabot_path: Path = DEFAULT_DEPENDABOT_CONFIG
) -> None:
    """Allow Dependabot to skip only versions that a recorded, current limit rules out.

    Raises:
        PolicyError: If an exclusion has no limit, reaches into the open versions, or rests on a
            requirement or locked version that has changed.
    """
    document = yaml.safe_load(dependabot_path.read_text(encoding="utf-8"))
    ignored = _root_uv_update(document).get("ignore") or []
    limits = _as_mapping(policy["blocked_versions"], "blocked_versions")
    names = [str(entry.get("dependency-name")) for entry in ignored]
    if sorted(names) != sorted(limits):
        raise PolicyError(
            f"ignored dependencies {sorted(names)} differ from the recorded limits {sorted(limits)}"
        )
    project = tomllib.loads((repo_root / "pyproject.toml").read_text(encoding="utf-8"))
    declared = {
        requirement
        for group in (
            project["project"]["dependencies"],
            *project["project"]["optional-dependencies"].values(),
            *project["dependency-groups"].values(),
        )
        for requirement in group
        if isinstance(requirement, str)
    }
    lock = tomllib.loads((repo_root / "uv.lock").read_text(encoding="utf-8"))
    locked = {f"{row['name']}=={row['version']}" for row in lock["package"] if "version" in row}
    for name, entry in zip(names, ignored, strict=True):
        limit = limits[name]
        if "[" in name:
            raise PolicyError(f"the exclusion of {name} also hides {name.partition('[')[0]}")
        if not entry.get("versions") or set(entry) != {"dependency-name", "versions"}:
            raise PolicyError(f"the exclusion of {name} must list versions and nothing else")
        if limit["set_by"] not in declared | locked:
            raise PolicyError(
                f"the limit behind the exclusion of {name} has changed: {limit['set_by']} is "
                "neither declared nor locked. Check whether newer versions can be installed now."
            )
        still_open = SpecifierSet(limit["open"])
        for excluded in map(SpecifierSet, _as_string_list(entry["versions"], f"ignore.{name}")):
            hidden = [
                version
                for version in _versions_around(still_open, excluded)
                if version in still_open and version in excluded
            ]
            if hidden:
                raise PolicyError(
                    f"the exclusion {excluded} of {name} is too wide. It hides {hidden[0]}, which "
                    f"{limit['open']!r} leaves open"
                )


def validate_ci_workflow(policy: Mapping[str, Any], path: Path = DEFAULT_CI_WORKFLOW) -> None:  # noqa: C901
    """Ensure policy evidence points at jobs and exact setup invocations."""
    try:
        document = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise PolicyError(f"unable to load CI workflow {path}: {exc}") from exc
    if not isinstance(document, Mapping):
        raise PolicyError("CI workflow must be an object")
    jobs = _as_mapping(document.get("jobs"), "CI jobs")
    aggregate_name = str(policy["aggregate_job"])
    aggregate = _as_mapping(jobs.get(aggregate_name), f"CI jobs.{aggregate_name}")
    aggregate_needs = aggregate.get("needs", [])
    if isinstance(aggregate_needs, str):
        aggregate_needs = [aggregate_needs]
    aggregate_needs = set(_as_string_list(aggregate_needs, f"CI jobs.{aggregate_name}.needs"))

    profile_groups = _as_mapping(policy["ci_only_dependency_groups"], "ci_only_dependency_groups")
    required_jobs: set[str] = set()
    policy_items = list(policy["classes"]) + [
        _as_mapping(policy["transitive_fallback"], "transitive_fallback"),
        _as_mapping(policy["security_updates"], "security_updates"),
    ]
    policy_items.extend(
        _as_mapping(profile, "ci-only dependency group")
        for profile in _as_mapping(
            policy["ci_only_dependency_groups"], "ci_only_dependency_groups"
        ).values()
    )
    for item in policy_items:
        required_jobs.update(_as_string_list(item["required_jobs"], "required_jobs"))
    missing_jobs = sorted(required_jobs - set(jobs))
    if missing_jobs:
        raise PolicyError(f"policy references missing CI jobs: {', '.join(missing_jobs)}")
    missing_needs = sorted(required_jobs - aggregate_needs)
    if missing_needs:
        raise PolicyError(
            f"CI aggregate {aggregate_name!r} does not require policy jobs: {', '.join(missing_needs)}"
        )
    _validate_ci_only_profile_jobs(jobs, profile_groups)

    compatibility_text = "\n".join(_workflow_strings(jobs["compat-matrix"]))
    for raw_class in policy["classes"]:
        item = _as_mapping(raw_class, "dependency class")
        if "compat-matrix" not in item["required_jobs"]:
            continue
        for path_value in _as_string_list(item["focused_test_paths"], "focused_test_paths"):
            if path_value not in compatibility_text:
                raise PolicyError(
                    f"compat-matrix no longer exposes focused path {path_value!r} "
                    f"for class {item['id']!r}"
                )


def _toml_document(text: str, label: str) -> Mapping[str, Any]:
    """Parse one TOML document for policy comparisons."""
    if not text:
        return {}
    try:
        document = tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        raise PolicyError(f"invalid {label}: {exc}") from exc
    if not isinstance(document, Mapping):
        raise PolicyError(f"{label} must be an object")
    return document


def _dependency_groups_from_text(text: str) -> Mapping[str, Any]:
    """Return the PEP 735 dependency-group table from a project document."""
    groups = _toml_document(text, "pyproject.toml").get("dependency-groups", {})
    if groups is None:
        return {}
    if not isinstance(groups, Mapping):
        raise PolicyError("pyproject.toml dependency-groups must be an object")
    return groups


def _dependency_group_requirements_from_text(text: str, group_name: str) -> list[str] | None:
    """Return one group's literal requirements, rejecting unresolved includes."""
    groups = _dependency_groups_from_text(text)
    if group_name not in groups:
        return None
    source = groups[group_name]
    if not isinstance(source, list) or not all(isinstance(item, str) for item in source):
        raise PolicyError(f"dependency-groups.{group_name} must contain requirement strings")
    return list(source)


def _project_document_without_groups(text: str) -> Any:
    """Return project TOML identity after removing only PEP 735 groups."""
    document = dict(_toml_document(text, "pyproject.toml"))
    document.pop("dependency-groups", None)
    return canonical_lock_value(document)


def _project_dependency_names(document: Mapping[str, Any]) -> set[str]:
    """Return direct package names from project declarations and optional groups."""
    project = document.get("project", {})
    if not isinstance(project, Mapping):
        return set()
    project_name = normalize_package_name(str(project.get("name", "")))
    names: set[str] = set()
    sources: list[Any] = [project.get("dependencies", [])]
    optional = project.get("optional-dependencies", {})
    if isinstance(optional, Mapping):
        sources.extend(optional.values())
    groups = document.get("dependency-groups", {})
    if isinstance(groups, Mapping):
        sources.extend(groups.values())
    for source in sources:
        if not isinstance(source, list):
            continue
        for requirement in source:
            name = requirement_package_name(requirement)
            if name and name != project_name:
                names.add(name)
    return names


def dependency_names_from_text(text: str) -> set[str]:
    """Return direct dependency names from one pyproject.toml payload."""
    if not text:
        return set()
    try:
        document = tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        raise PolicyError(f"invalid pyproject.toml while classifying dependencies: {exc}") from exc
    return _project_dependency_names(document)


def _project_dependency_rows_from_text(text: str) -> dict[str, tuple[str, ...]]:
    """Return published project dependency requirements grouped by package name."""
    if not text:
        return {}
    try:
        document = tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        raise PolicyError(f"invalid pyproject.toml while comparing dependencies: {exc}") from exc
    project = document.get("project", {})
    if not isinstance(project, Mapping):
        return {}
    sources: list[Any] = [project.get("dependencies", [])]
    optional = project.get("optional-dependencies", {})
    if isinstance(optional, Mapping):
        sources.extend(optional.values())
    rows: dict[str, list[str]] = {}
    for source in sources:
        if not isinstance(source, list):
            continue
        for requirement in source:
            name = requirement_package_name(requirement)
            if name is not None and isinstance(requirement, str):
                rows.setdefault(name, []).append(requirement)
    return {name: tuple(sorted(values)) for name, values in rows.items()}


def dependency_group_names_from_text(text: str, group_names: Iterable[str]) -> set[str]:
    """Return package names declared in the selected PEP 735 dependency groups."""
    if not text:
        return set()
    document = _toml_document(text, "pyproject.toml while classifying dependency groups")
    project = document.get("project", {})
    project_name = (
        normalize_package_name(str(project.get("name", ""))) if isinstance(project, Mapping) else ""
    )
    names: set[str] = set()
    for group_name in sorted(set(group_names)):
        requirements = _dependency_group_requirements_from_text(text, group_name)
        if requirements is None:
            continue
        for requirement in requirements:
            name = requirement_package_name(requirement)
            if name and name != project_name:
                names.add(name)
    return names


def _raw_lock_rows(text: str) -> dict[str, list[Mapping[str, Any]]]:
    """Return parsed lock rows grouped by normalized package name."""
    if not text:
        return {}
    try:
        document = tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        raise PolicyError("invalid uv.lock while checking CI-only profile") from exc
    rows = document.get("package", [])
    if not isinstance(rows, list):
        raise PolicyError("uv.lock package table must be a list")
    grouped: dict[str, list[Mapping[str, Any]]] = {}
    for row in rows:
        if not isinstance(row, Mapping) or not isinstance(row.get("name"), str):
            raise PolicyError("uv.lock contains a package row without a name")
        grouped.setdefault(normalize_package_name(row["name"]), []).append(row)
    return grouped


def _lock_requirement_entry(requirement: str) -> dict[str, Any] | None:
    """Translate a plain profile requirement to uv's lock metadata shape."""
    match = re.match(r"^\s*[A-Za-z0-9][A-Za-z0-9._-]*(?:\[[^\]]*\])?(?P<rest>.*)$", requirement)
    if match is None:
        return None
    name, extras = _requirement_name_and_extras(requirement)
    if name is None or ";" in match.group("rest"):
        return None
    entry: dict[str, Any] = {"name": name}
    if extras:
        entry["extras"] = list(extras)
    specifier = match.group("rest").strip()
    if specifier:
        entry["specifier"] = specifier
    return entry


def _profile_lock_change_is_declaration_only(  # noqa: C901, PLR0912
    profile: Mapping[str, Any],
    group_name: str,
    base_lock_text: str,
    head_lock_text: str,
    resolution_evidence: Mapping[str, Any],
) -> bool:
    """Prove a profile lock change only adds its declared root dev edge."""
    lock_report = _as_mapping(
        _as_mapping(resolution_evidence.get("locks"), "resolution_evidence.locks").get(
            str(profile["lockfile"])
        ),
        f"resolution_evidence.locks.{profile['lockfile']}",
    )
    root_name = str(profile["root_project"])
    root_changed = normalize_package_name(root_name)
    changed_packages = {
        normalize_package_name(str(name)) for name in lock_report.get("changed_packages", [])
    }
    material_packages = {
        normalize_package_name(str(name)) for name in lock_report.get("material_packages", [])
    }
    if lock_report.get("material_fields"):
        return False
    if changed_packages - {root_changed} or material_packages - {root_changed}:
        return False

    base_rows = _raw_lock_rows(base_lock_text).get(root_changed, [])
    head_rows = _raw_lock_rows(head_lock_text).get(root_changed, [])
    if len(base_rows) != 1 or len(head_rows) != 1:
        return False
    base_root = base_rows[0]
    head_root = head_rows[0]

    def without_profile_edges(row: Mapping[str, Any]) -> dict[str, Any] | None:
        """Remove only the profile's expected root edges before identity comparison."""
        result = dict(row)
        result.pop("dev-dependencies", None)
        metadata = result.get("metadata")
        if metadata is None:
            return result
        if not isinstance(metadata, Mapping):
            return None
        metadata_without_profile = dict(metadata)
        requires_dev = metadata_without_profile.get("requires-dev")
        if requires_dev is not None:
            if not isinstance(requires_dev, Mapping):
                return None
            requires_dev_without_profile = {
                key: value for key, value in requires_dev.items() if key != group_name
            }
            if requires_dev_without_profile:
                metadata_without_profile["requires-dev"] = requires_dev_without_profile
            else:
                metadata_without_profile.pop("requires-dev", None)
        result["metadata"] = metadata_without_profile
        return result

    base_without_profile = without_profile_edges(base_root)
    head_without_profile = without_profile_edges(head_root)
    if base_without_profile is None or head_without_profile is None:
        return False
    if canonical_lock_value(base_without_profile) != canonical_lock_value(head_without_profile):
        return False

    base_dev = base_root.get("dev-dependencies", {})
    head_dev = head_root.get("dev-dependencies", {})
    if not isinstance(base_dev, Mapping) or not isinstance(head_dev, Mapping):
        return False
    if group_name in base_dev or set(head_dev) != set(base_dev) | {group_name}:
        return False
    for existing_group, entries in base_dev.items():
        if canonical_lock_value(entries) != canonical_lock_value(head_dev[existing_group]):
            return False

    def requires_dev(row: Mapping[str, Any]) -> Mapping[str, Any] | None:
        """Return the lock metadata's development groups, if present and valid."""
        metadata = row.get("metadata", {})
        if not isinstance(metadata, Mapping):
            return None
        value = metadata.get("requires-dev", {})
        return value if isinstance(value, Mapping) else None

    base_requires_dev = requires_dev(base_root)
    head_requires_dev = requires_dev(head_root)
    if base_requires_dev is None or head_requires_dev is None:
        return False
    if group_name in base_requires_dev or set(head_requires_dev) != (
        set(base_requires_dev) | {group_name}
    ):
        return False
    for existing_group, entries in base_requires_dev.items():
        if canonical_lock_value(entries) != canonical_lock_value(head_requires_dev[existing_group]):
            return False
    expected_metadata_entries = []
    root_entry: dict[str, Any] = {"name": root_name}
    if profile["root_extras"]:
        root_entry["extras"] = list(profile["root_extras"])
    expected_metadata_entries.append(root_entry)
    for requirement in profile["requirements"].values():
        entry = _lock_requirement_entry(str(requirement))
        if entry is None:
            return False
        expected_metadata_entries.append(entry)
    if canonical_lock_value(head_requires_dev[group_name]) != canonical_lock_value(
        expected_metadata_entries
    ):
        return False

    expected_entries: list[dict[str, Any]] = [
        {
            "name": root_name,
            **({"extra": list(profile["root_extras"])} if profile["root_extras"] else {}),
        }
    ]
    expected_entries.extend({"name": name} for name in profile["allowed_packages"])
    return canonical_lock_value(head_dev[group_name]) == canonical_lock_value(expected_entries)


def changed_dependency_group_names(  # noqa: C901
    repo_root: Path,
    base_ref: str,
    files: Iterable[str],
    *,
    profile_groups: Mapping[str, Any],
    resolution_evidence: Mapping[str, Any],
) -> set[str]:
    """Identify exact, allow-listed CI-profile additions without hiding updates."""
    file_set = set(files)
    if not {"pyproject.toml", "uv.lock"} <= file_set:
        return set()
    base_text = git_file_at_ref(repo_root, base_ref, "pyproject.toml") or ""
    head_path = repo_root / "pyproject.toml"
    head_text = head_path.read_text(encoding="utf-8") if head_path.is_file() else ""
    if not profile_groups:
        return set()
    profiles = {
        group_name: _validated_ci_only_group(group_name, raw_profile)
        for group_name, raw_profile in profile_groups.items()
    }
    base_groups = _dependency_groups_from_text(base_text)
    head_groups = _dependency_groups_from_text(head_text)
    if _project_document_without_groups(base_text) != _project_document_without_groups(head_text):
        return set()
    changed_groups = {
        group_name
        for group_name in set(base_groups) | set(head_groups)
        if canonical_lock_value(base_groups.get(group_name))
        != canonical_lock_value(head_groups.get(group_name))
    }
    if not changed_groups or not changed_groups <= set(profiles):
        return set()

    if _project_dependency_rows_from_text(base_text) != _project_dependency_rows_from_text(
        head_text
    ):
        return set()

    profile_only_names: set[str] = set()
    for group_name in sorted(changed_groups):
        if group_name in base_groups or group_name not in head_groups:
            return set()
        profile = profiles[group_name]
        requirements = _dependency_group_requirements_from_text(head_text, group_name)
        if requirements is None:
            return set()
        expected_requirements = {
            str(profile["root_requirement"]),
            *(str(requirement) for requirement in profile["requirements"].values()),
        }
        if (
            len(requirements) != len(expected_requirements)
            or set(requirements) != expected_requirements
        ):
            return set()
        if dependency_group_names_from_text(head_text, [group_name]) != set(
            profile["allowed_packages"]
        ):
            return set()
        if not _profile_lock_change_is_declaration_only(
            profile,
            group_name,
            git_file_at_ref(repo_root, base_ref, str(profile["lockfile"])) or "",
            (repo_root / str(profile["lockfile"])).read_text(encoding="utf-8"),
            resolution_evidence,
        ):
            return set()
        profile_only_names.update(profile["allowed_packages"])
    return profile_only_names


def direct_dependency_names(repo_root: Path = REPO_ROOT) -> set[str]:
    """Return direct names from the root and standalone fast-pysf projects."""
    names: set[str] = set()
    for relative_path in PROJECT_FILES:
        path = repo_root / relative_path
        if path.is_file():
            names.update(dependency_names_from_text(path.read_text(encoding="utf-8")))
    return names


def validate_ci_only_dependency_groups(repo_root: Path, policy: Mapping[str, Any]) -> None:
    """Ensure configured CI-only profiles still match the live project declaration."""
    project_path = repo_root / "pyproject.toml"
    if not project_path.is_file():
        raise PolicyError("configured CI-only dependency groups require pyproject.toml")
    text = project_path.read_text(encoding="utf-8")
    profile_groups = _as_mapping(policy["ci_only_dependency_groups"], "ci_only_dependency_groups")
    for group_name, raw_profile in profile_groups.items():
        profile = _validated_ci_only_group(str(group_name), raw_profile)
        requirements = _dependency_group_requirements_from_text(text, str(group_name))
        if requirements is None:
            raise PolicyError(
                f"configured CI-only dependency group {group_name!r} is absent from pyproject.toml"
            )
        expected_requirements = {
            str(profile["root_requirement"]),
            *(str(requirement) for requirement in profile["requirements"].values()),
        }
        if (
            len(requirements) != len(expected_requirements)
            or set(requirements) != expected_requirements
        ):
            raise PolicyError(
                f"configured CI-only dependency group {group_name!r} does not match its policy metadata"
            )
        if dependency_group_names_from_text(text, [str(group_name)]) != set(
            profile["allowed_packages"]
        ):
            raise PolicyError(
                f"configured CI-only dependency group {group_name!r} has an unapproved package"
            )


def lock_package_rows(text: str) -> dict[str, list[str]]:
    """Return canonicalized uv lock rows grouped by normalized package name."""
    if not text:
        return {}
    try:
        document = tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        raise PolicyError(f"invalid uv.lock while classifying dependencies: {exc}") from exc
    rows = document.get("package", [])
    if not isinstance(rows, list):
        raise PolicyError("uv.lock package table must be a list")
    grouped: dict[str, list[str]] = {}
    for row in rows:
        if not isinstance(row, Mapping) or not isinstance(row.get("name"), str):
            raise PolicyError("uv.lock contains a package row without a name")
        name = normalize_package_name(row["name"])
        canonical = json.dumps(canonical_lock_value(row), sort_keys=True, separators=(",", ":"))
        grouped.setdefault(name, []).append(canonical)
    for values in grouped.values():
        values.sort()
    return grouped


def changed_lock_package_names(base_text: str, head_text: str) -> set[str]:
    """Return package names whose complete uv lock row set changed."""
    base_rows = lock_package_rows(base_text)
    head_rows = lock_package_rows(head_text)
    return {
        name
        for name in set(base_rows) | set(head_rows)
        if base_rows.get(name, []) != head_rows.get(name, [])
    }


def classify_package_names(
    package_names: Iterable[str],
    direct_names: set[str],
    policy: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Classify changed packages and fail closed for unknown direct names.

    Packages newly introduced by a PEP 735 dependency group remain direct and
    retain their package risk class. The guarded profile exception is applied
    only by ``evaluate_update`` after the complete group and lock proof passes.
    """
    package_owners = {
        normalize_package_name(package): item["id"]
        for item in policy["classes"]
        for package in item["packages"]
    }
    classes = {item["id"]: item for item in policy["classes"]}
    fallback = _as_mapping(policy["transitive_fallback"], "transitive_fallback")
    classifications: list[dict[str, Any]] = []
    for raw_name in sorted(set(package_names)):
        name = normalize_package_name(raw_name)
        direct = name in direct_names
        class_id = package_owners.get(name)
        if class_id is None:
            if direct:
                raise PolicyError(
                    f"direct dependency {name!r} is not classified in the canonical policy"
                )
            item = fallback
        else:
            item = classes[class_id]
        row = {
            "name": name,
            "direct": direct,
            "class": item["id"],
            "risk": item["risk"],
            "update_lane": item["update_lane"],
            "required_jobs": list(item["required_jobs"]),
        }
        classifications.append(row)
    return classifications


def validate_direct_dependency_coverage(direct_names: set[str], policy: Mapping[str, Any]) -> None:
    """Reject a new direct dependency until its validation class is reviewed."""
    known = {
        normalize_package_name(package)
        for item in policy["classes"]
        for package in item["packages"]
    }
    missing = sorted(direct_names - known)
    if missing:
        raise PolicyError(
            "direct dependencies missing from the canonical policy: " + ", ".join(missing)
        )


def validate_direct_update_lanes(classifications: Iterable[Mapping[str, Any]]) -> list[str]:
    """Reject one version update that combines multiple direct risk classes."""
    direct_class_ids = {
        str(item["class"])
        for item in classifications
        if item.get("direct") and not item.get("profile_only") and item.get("class")
    }
    if len(direct_class_ids) > 1:
        raise PolicyError(
            "one dependency update mixes direct risk classes: "
            + ", ".join(sorted(direct_class_ids))
        )
    return sorted(direct_class_ids)


def _git_text(repo_root: Path, args: list[str]) -> str | None:
    result = subprocess.run(
        ["git", *args],
        cwd=repo_root,
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        return None
    return result.stdout


def git_file_at_ref(repo_root: Path, ref: str, relative_path: str) -> str | None:
    """Read one exact file from a git ref, returning None when it is absent."""
    return _git_text(repo_root, ["show", f"{ref}:{relative_path}"])


def _diff_vs_head(
    repo_root: Path,
    base_ref: str,
    options: list[str],
    pathspec: str | None = None,
) -> str | None:
    """Return a base-vs-HEAD diff, tolerating shallow checkouts.

    The three-dot form ``<base>...HEAD`` requires a merge base, which is absent
    on GitHub's shallow ``pull_request`` checkout (issue #7524). When it fails,
    fall back to the two-dot form ``<base> HEAD`` which compares the two trees
    directly and works without a merge base.
    """
    suffix = [f"{base_ref}...HEAD"] if pathspec is None else [f"{base_ref}...HEAD", "--", pathspec]
    output = _git_text(repo_root, ["diff", *options, *suffix])
    if output is not None:
        return output
    suffix = [base_ref, "HEAD"] if pathspec is None else [base_ref, "HEAD", "--", pathspec]
    return _git_text(repo_root, ["diff", *options, *suffix])


def changed_files(
    repo_root: Path, base_ref: str, changed_files_path: Path | None = None
) -> list[str]:
    """Return exact changed paths, falling back to the API list when needed.

    The GitHub files API can retain a pull request's original base while the
    workflow has already fetched the current base branch. Prefer the exact
    local comparison whenever that base is available so unrelated dependency
    updates from the stale API base do not enter this policy lane. The API list
    remains the fallback for shallow or otherwise incomplete checkouts.
    """
    if changed_files_path is not None:
        try:
            reported = [
                line.strip()
                for line in changed_files_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
        except OSError as exc:
            raise PolicyError(
                f"unable to read authoritative changed-files list {changed_files_path}: {exc}"
            ) from exc
        exact_output = _diff_vs_head(repo_root, base_ref, ["--name-only"])
        if exact_output is not None:
            return [line.strip() for line in exact_output.splitlines() if line.strip()]
        return reported
    output = _diff_vs_head(repo_root, base_ref, ["--name-only"])
    if output is None:
        raise PolicyError(f"unable to compare HEAD with base ref {base_ref!r}")
    return [line.strip() for line in output.splitlines() if line.strip()]


def _git_ref_exists(repo_root: Path, ref: str) -> bool:
    result = subprocess.run(
        ["git", "rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}"],
        cwd=repo_root,
        check=False,
        capture_output=True,
        text=True,
    )
    return result.returncode == 0


def _workflow_action_refs(text: str) -> dict[str, set[str]]:
    try:
        root = yaml.compose(text)
    except yaml.YAMLError as exc:
        raise PolicyError(f"unable to parse workflow YAML for action-pin guard: {exc}") from exc

    refs: dict[str, set[str]] = {}

    def visit(node: yaml.Node) -> None:
        if isinstance(node, yaml.MappingNode):
            for key_node, value_node in node.value:
                if (
                    isinstance(key_node, yaml.ScalarNode)
                    and key_node.value == "uses"
                    and isinstance(value_node, yaml.ScalarNode)
                ):
                    match = WORKFLOW_ACTION_VALUE.fullmatch(value_node.value.strip())
                    if match is not None:
                        action = match.group("action")
                        refs.setdefault(action, set()).add(f"{action}@{match.group('sha')}")
                visit(value_node)
        elif isinstance(node, yaml.SequenceNode):
            for child_node in node.value:
                visit(child_node)

    if root is not None:
        visit(root)
    return refs


def _is_workflow_yaml(relative_path: str) -> bool:
    path = relative_path.replace("\\", "/")
    return path.startswith(WORKFLOW_PATH_PREFIX) and Path(path).suffix.lower() in WORKFLOW_SUFFIXES


def _head_ref_matches(repo_root: Path, action_ref: str) -> list[str]:
    result = subprocess.run(
        ["git", "grep", "--text", "-n", "-F", action_ref, "HEAD", "--"],
        cwd=repo_root,
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode == 1:
        return []
    if result.returncode != 0:
        detail = result.stderr.strip() or "git grep failed without a diagnostic"
        raise PolicyError(f"unable to search the HEAD tree for {action_ref}: {detail}")

    exact_ref = re.compile(r"(?<![A-Za-z0-9_./-])" + re.escape(action_ref) + r"(?![0-9a-fA-F])")
    paths = {
        line.removeprefix("HEAD:").split(":", 1)[0]
        for line in result.stdout.splitlines()
        if exact_ref.search(line)
    }
    return sorted(paths)


def _workflow_pin_replacements(
    base_text: str, head_text: str, relative_path: str
) -> set[tuple[str, str, str]]:
    base_refs = _workflow_action_refs(base_text)
    head_refs = _workflow_action_refs(head_text)
    replacements: set[tuple[str, str, str]] = set()
    for action, old_refs in base_refs.items():
        new_refs = head_refs.get(action, set())
        for old_ref in old_refs - new_refs:
            for new_ref in new_refs - old_refs:
                replacements.add((relative_path, old_ref, new_ref))
    return replacements


def check_workflow_action_pin_guard(
    repo_root: Path = REPO_ROOT,
    base_ref: str = "origin/main",
    changed_files: Iterable[str] = (),
) -> dict[str, Any]:
    """Reject stale exact action pins after a changed workflow pin replacement."""
    workflow_files = sorted({path for path in changed_files if _is_workflow_yaml(path)})
    report: dict[str, Any] = {
        "schema_version": "robot-sf.workflow-action-pin-guard.v1",
        "base_ref": base_ref,
        "status": "not_applicable",
        "changed_workflow_files": workflow_files,
        "replacements": [],
        "stale_references": [],
    }
    if not workflow_files:
        report["message"] = "no workflow YAML changed"
        return report
    if not _git_ref_exists(repo_root, base_ref):
        raise PolicyError(f"unable to resolve workflow action-pin base ref {base_ref!r}")

    replacements: set[tuple[str, str, str]] = set()
    for relative_path in workflow_files:
        base_text = git_file_at_ref(repo_root, base_ref, relative_path) or ""
        head_text = git_file_at_ref(repo_root, "HEAD", relative_path) or ""
        replacements.update(_workflow_pin_replacements(base_text, head_text, relative_path))

    replacement_rows = [
        {"workflow_file": path, "old_ref": old_ref, "new_ref": new_ref}
        for path, old_ref, new_ref in sorted(replacements)
    ]
    report["replacements"] = replacement_rows
    if not replacement_rows:
        report["message"] = "no full-SHA workflow action pin replacement detected"
        return report

    report["status"] = "pass"
    stale_rows: list[dict[str, Any]] = []
    for replacement in replacement_rows:
        matching_paths = _head_ref_matches(repo_root, replacement["old_ref"])
        if matching_paths:
            stale_rows.append(
                {
                    **replacement,
                    "matching_paths": matching_paths,
                }
            )
    report["stale_references"] = stale_rows
    if stale_rows:
        report["status"] = "blocked"
        details = "; ".join(
            f"{row['old_ref']} -> {row['new_ref']} in {row['workflow_file']}; "
            f"still present at {', '.join(row['matching_paths'])}"
            for row in stale_rows
        )
        raise WorkflowActionPinError(
            "workflow action pin guard found stale exact references: "
            f"{details}. Update the coupled workflow/test references and rerun "
            "check_dependabot_update_policy.py.",
            report,
        )
    return report


class WorkflowActionPinSyncError(PolicyError):
    """Raised when a coupled action-pin sync cannot proceed fail-closed."""

    def __init__(self, message: str, report: Mapping[str, Any]) -> None:
        """Keep the structured sync report alongside the actionable error."""
        super().__init__(message)
        self.report = dict(report)


def _exact_pin_pattern(action_ref: str) -> re.Pattern[str]:
    """Match an exact tracked action pin, mirroring the guard search."""
    return re.compile(r"(?<![A-Za-z0-9_./-])" + re.escape(action_ref) + r"(?![0-9a-fA-F])")


def _rewrite_pin_file(
    repo_root: Path,
    relative_path: str,
    rows: list[dict[str, Any]],
    report: dict[str, Any],
) -> tuple[dict[str, Any], str]:
    """Rewrite exact pins in one working-tree file; return (file_row, new_text)."""
    target = repo_root / relative_path
    if not target.is_file():
        raise WorkflowActionPinSyncError(
            f"cannot sync action pins: target file missing: {relative_path}",
            report,
        )
    original = target.read_text(encoding="utf-8")
    updated = original
    replacements: list[dict[str, Any]] = []
    for row in rows:
        pattern = _exact_pin_pattern(row["old_ref"])
        occurrences = len(pattern.findall(updated))
        if occurrences == 0:
            if row["old_ref"] in updated:
                raise WorkflowActionPinSyncError(
                    f"cannot sync {row['old_ref']} -> {row['new_ref']}: "
                    f"{relative_path} contains the pin only as a non-exact "
                    "substring; manual review required",
                    report,
                )
            raise WorkflowActionPinSyncError(
                f"cannot sync {row['old_ref']} -> {row['new_ref']}: "
                f"pin occurs zero times in {relative_path}",
                report,
            )
        updated = pattern.sub(row["new_ref"], updated)
        replacements.append(
            {
                "old_ref": row["old_ref"],
                "new_ref": row["new_ref"],
                "occurrences": occurrences,
            }
        )
    diff = "".join(
        difflib.unified_diff(
            original.splitlines(keepends=True),
            updated.splitlines(keepends=True),
            fromfile=f"a/{relative_path}",
            tofile=f"b/{relative_path}",
        )
    )
    return {"path": relative_path, "replacements": replacements, "diff": diff}, updated


def _verify_sync_applied(
    repo_root: Path, stale_rows: list[dict[str, Any]], report: dict[str, Any]
) -> None:
    """Fail closed when an old pin survives the applied sync."""
    for row in stale_rows:
        leftover_pattern = _exact_pin_pattern(row["old_ref"])
        for relative_path in row["matching_paths"]:
            current = (repo_root / relative_path).read_text(encoding="utf-8")
            if leftover_pattern.search(current):
                raise WorkflowActionPinSyncError(
                    f"sync incomplete: {row['old_ref']} still present in {relative_path}",
                    report,
                )


def sync_workflow_action_pins(
    repo_root: Path = REPO_ROOT,
    base_ref: str = "origin/main",
    changed_files: Iterable[str] = (),
    apply: bool = False,
) -> dict[str, Any]:
    """Dry-run (or apply) the coupled action-pin sync the pin guard reports.

    Derives old_ref -> new_ref pairs through check_workflow_action_pin_guard
    so the sync can never disagree with the guard, then rewrites only those
    exact pins inside the reported matching_paths files. Without apply=True
    nothing is written and the per-file diffs are returned for review.
    Fail-closed: missing target files, zero exact occurrences, non-exact
    substring occurrences, and leftover pins after apply all raise
    WorkflowActionPinSyncError.
    """
    try:
        check_workflow_action_pin_guard(
            repo_root=repo_root,
            base_ref=base_ref,
            changed_files=tuple(changed_files),
        )
    except WorkflowActionPinError as exc:
        stale_rows = exc.report.get("stale_references", [])
    else:
        stale_rows = []
    report: dict[str, Any] = {
        "schema_version": "robot-sf.workflow-action-pin-sync.v1",
        "base_ref": base_ref,
        "status": "in_sync",
        "applied": False,
        "files": [],
    }
    if not stale_rows:
        report["message"] = "no stale workflow action pins to sync"
        return report

    rows_by_file: dict[str, dict[str, dict[str, Any]]] = {}
    for row in stale_rows:
        for relative_path in row["matching_paths"]:
            file_replacements = rows_by_file.setdefault(relative_path, {})
            previous = file_replacements.get(row["old_ref"])
            if previous is not None and previous["new_ref"] != row["new_ref"]:
                raise WorkflowActionPinSyncError(
                    f"cannot sync {row['old_ref']} in {relative_path}: conflicting destinations "
                    f"{previous['new_ref']} and {row['new_ref']}; manual review required",
                    report,
                )
            file_replacements[row["old_ref"]] = row
    file_rows: list[dict[str, Any]] = []
    new_texts: dict[str, str] = {}
    for relative_path in sorted(rows_by_file):
        file_row, updated = _rewrite_pin_file(
            repo_root, relative_path, list(rows_by_file[relative_path].values()), report
        )
        file_rows.append(file_row)
        new_texts[relative_path] = updated
    report["files"] = file_rows
    if not apply:
        report["status"] = "dry_run"
        report["message"] = "sync preview only; rerun with --apply to write"
        return report
    for relative_path, updated in new_texts.items():
        (repo_root / relative_path).write_text(updated, encoding="utf-8")
    _verify_sync_applied(repo_root, stale_rows, report)
    report["status"] = "applied"
    report["applied"] = True
    report["message"] = "coupled action pins synced"
    return report


def _changed_project_names(
    repo_root: Path,
    base_ref: str,
    relative_path: str,
    direct_names: set[str],
) -> set[str]:
    diff = _diff_vs_head(repo_root, base_ref, ["--unified=0"], pathspec=relative_path)
    if diff is None:
        raise PolicyError(f"unable to inspect dependency declaration diff {relative_path}")
    changed: set[str] = set()
    for line in diff.splitlines():
        if not line.startswith(("+", "-")) or line.startswith(("+++", "---")):
            continue
        for token in PACKAGE_TOKEN.findall(line[1:]):
            normalized = normalize_package_name(token)
            if normalized in direct_names:
                changed.add(normalized)
    return changed


def changed_dependency_packages(
    repo_root: Path,
    base_ref: str,
    files: Iterable[str],
    direct_names: set[str],
) -> set[str]:
    """Derive changed direct and transitive package names from exact git rows."""
    changed: set[str] = set()
    file_set = set(files)
    for relative_path in LOCK_FILES:
        if relative_path not in file_set:
            continue
        base_text = git_file_at_ref(repo_root, base_ref, relative_path) or ""
        head_path = repo_root / relative_path
        head_text = head_path.read_text(encoding="utf-8") if head_path.is_file() else ""
        changed.update(changed_lock_package_names(base_text, head_text))
    for relative_path in PROJECT_FILES:
        if relative_path in file_set:
            changed.update(_changed_project_names(repo_root, base_ref, relative_path, direct_names))
    return changed


def changed_project_dependency_names(
    repo_root: Path,
    base_ref: str,
    files: Iterable[str],
    direct_names: set[str],
) -> set[str]:
    """Return direct names whose declaration rows changed in the exact diff."""
    file_set = set(files)
    return {
        name
        for relative_path in PROJECT_FILES
        if relative_path in file_set
        for name in _changed_project_names(repo_root, base_ref, relative_path, direct_names)
    }


def supported_python_profiles(
    manifest_path: Path = DEFAULT_COHERENCE_MANIFEST,
) -> list[dict[str, Any]]:
    """Load the validated Python/profile matrix owned by the coherence contract."""
    _manifest, profiles = _load_coherence_contract(manifest_path)
    return profiles


def _load_coherence_contract(
    manifest_path: Path = DEFAULT_COHERENCE_MANIFEST,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Load the coherence manifest and its required Python profile records."""
    try:
        manifest = load_manifest(manifest_path)
    except CoherenceError as exc:
        raise PolicyError(f"dependency coherence manifest is unavailable: {exc}") from exc
    profiles = manifest.get("python_profiles")
    if not isinstance(profiles, list) or not profiles:
        raise PolicyError("dependency coherence manifest has no supported Python profiles")
    owners = manifest.get("owners")
    if not isinstance(owners, list) or not owners:
        raise PolicyError("dependency coherence manifest has no lock/profile owners")
    return dict(manifest), [dict(profile) for profile in profiles]


def build_resolution_evidence(
    repo_root: Path,
    base_ref: str,
    files: Iterable[str],
    *,
    manifest_path: Path = DEFAULT_COHERENCE_MANIFEST,
) -> dict[str, Any]:
    """Compare changed locks through the canonical profile-aware coherence helper."""
    file_set = set(files)
    manifest, profiles = _load_coherence_contract(manifest_path)
    owners = [dict(owner) for owner in manifest["owners"]]
    locks: dict[str, dict[str, Any]] = {}
    try:
        for relative_path in LOCK_FILES:
            if relative_path not in file_set:
                continue
            base_text = git_file_at_ref(repo_root, base_ref, relative_path) or ""
            head_path = repo_root / relative_path
            head_text = head_path.read_text(encoding="utf-8") if head_path.is_file() else ""
            resolution = compare_lock_resolution(base_text, head_text, profiles)
            resolution["owners"] = [
                owner for owner in owners if owner.get("lockfile") == relative_path
            ]
            resolution["profile_ids"] = sorted(
                {
                    str(profile_id)
                    for owner in resolution["owners"]
                    for profile_id in owner.get("profile_ids", [])
                }
            )
            locks[relative_path] = resolution
    except (CoherenceError, OSError) as exc:
        raise PolicyError(f"supported-profile resolution comparison unavailable: {exc}") from exc

    changed_packages = sorted(
        {name for report in locks.values() for name in report["changed_packages"]}
    )
    material_packages = sorted(
        {name for report in locks.values() for name in report["material_packages"]}
    )
    material_fields = sorted(
        {name for report in locks.values() for name in report["material_fields"]}
    )
    normalization_only_packages = sorted(
        set(changed_packages) - set(material_packages) if locks else set()
    )
    return {
        "schema_version": "robot-sf.dependency-resolution-evidence.v1",
        "base_ref": base_ref,
        "profiles": profiles,
        "owners": owners,
        "locks": locks,
        "changed_packages": changed_packages,
        "material_packages": material_packages,
        "material_fields": material_fields,
        "normalization_only_packages": normalization_only_packages,
        "material_resolution": bool(material_packages or material_fields),
    }


def filter_normalization_only_classifications(
    classifications: Iterable[Mapping[str, Any]],
    resolution_evidence: Mapping[str, Any],
    *,
    changed_direct_names: set[str],
) -> tuple[list[dict[str, Any]], list[str]]:
    """Keep normalization rows visible while excluding them from direct-risk lanes."""
    raw = [dict(item) for item in classifications]
    normalized = {
        str(name)
        for name in resolution_evidence.get("normalization_only_packages", [])
        if str(name) not in changed_direct_names
    }
    effective = [item for item in raw if str(item.get("name")) not in normalized]
    return effective, sorted(normalized)


def annotate_resolution_evidence(
    evidence: dict[str, Any],
    classifications: Sequence[Mapping[str, Any]],
    *,
    changed_direct_names: set[str],
) -> dict[str, Any]:
    """Attach direct rows and configured risk classes to every profile record."""
    by_name = {str(item["name"]): dict(item) for item in classifications}
    evidence["changed_package_classifications"] = [by_name[name] for name in sorted(by_name)]
    evidence["changed_direct_declarations"] = [
        by_name[name] for name in sorted(changed_direct_names) if name in by_name
    ]
    for lock_report in evidence.get("locks", {}).values():
        for profile in lock_report.get("profiles", []):
            names = set(profile.get("textual_changed_packages", []))
            profile["changed_package_classifications"] = [
                by_name[name] for name in sorted(names) if name in by_name
            ]
            profile["direct_risk_classes"] = sorted(
                {
                    str(item["class"])
                    for item in profile["changed_package_classifications"]
                    if item.get("direct") is True and not item.get("profile_only")
                }
            )
    return evidence


def validate_repository_structure(
    repo_root: Path = REPO_ROOT,
    policy_path: Path = DEFAULT_POLICY,
    dependabot_path: Path = DEFAULT_DEPENDABOT_CONFIG,
    ci_workflow_path: Path = DEFAULT_CI_WORKFLOW,
) -> dict[str, Any]:
    """Validate policy, Dependabot grouping, CI ownership, and direct coverage."""
    policy = load_policy(policy_path)
    validate_dependabot_config(dependabot_path)
    validate_blocked_versions(repo_root, policy, dependabot_path)
    validate_ci_workflow(policy, ci_workflow_path)
    direct_names = direct_dependency_names(repo_root)
    validate_direct_dependency_coverage(direct_names, policy)
    validate_ci_only_dependency_groups(repo_root, policy)
    return policy


def evaluate_update(
    repo_root: Path = REPO_ROOT,
    base_ref: str = "origin/main",
    policy: Mapping[str, Any] | None = None,
    changed_files_path: Path | None = None,
) -> dict[str, Any]:
    """Return a fail-closed report for changed dependency files."""
    policy = policy or load_policy()
    files = changed_files(repo_root, base_ref, changed_files_path)
    workflow_action_pin_guard = check_workflow_action_pin_guard(
        repo_root=repo_root,
        base_ref=base_ref,
        changed_files=files,
    )
    dependency_files = sorted(set(files) & set(DEPENDENCY_FILES))
    report: dict[str, Any] = {
        "schema_version": "robot-sf.dependabot-update-report.v1",
        "base_ref": base_ref,
        "dependency_files": dependency_files,
        "workflow_action_pin_guard": workflow_action_pin_guard,
        "status": "not_applicable",
    }
    if not dependency_files:
        report["message"] = "no project dependency declaration or lockfile changed"
        return report

    current_direct = direct_dependency_names(repo_root)
    base_direct: set[str] = set()
    for relative_path in PROJECT_FILES:
        base_text = git_file_at_ref(repo_root, base_ref, relative_path)
        base_direct.update(dependency_names_from_text(base_text or ""))
    all_direct = current_direct | base_direct
    changed_names = changed_dependency_packages(repo_root, base_ref, dependency_files, all_direct)
    changed_direct_names = changed_project_dependency_names(
        repo_root, base_ref, dependency_files, all_direct
    )
    resolution_evidence = build_resolution_evidence(repo_root, base_ref, dependency_files)
    profile_groups = _as_mapping(policy["ci_only_dependency_groups"], "ci_only_dependency_groups")
    profile_only_names = changed_dependency_group_names(
        repo_root,
        base_ref,
        dependency_files,
        profile_groups=profile_groups,
        resolution_evidence=resolution_evidence,
    )
    changed_names.update(resolution_evidence["changed_packages"])
    if not changed_names and not resolution_evidence["material_fields"]:
        if not (set(dependency_files) & set(LOCK_FILES)):
            report["message"] = (
                "project files changed without modifying dependency declarations or package requirements"
            )
            return report
        raise PolicyError(
            "dependency files changed but no package rows or direct declarations could be identified"
        )
    classifications = classify_package_names(
        changed_names,
        all_direct,
        policy,
    )
    for item in classifications:
        if item["name"] in profile_only_names:
            item["profile_only"] = True
    resolution_evidence = annotate_resolution_evidence(
        resolution_evidence,
        classifications,
        changed_direct_names=changed_direct_names,
    )
    effective_classifications, normalization_only_packages = (
        filter_normalization_only_classifications(
            classifications,
            resolution_evidence,
            changed_direct_names=changed_direct_names,
        )
    )
    direct_class_ids = validate_direct_update_lanes(effective_classifications)
    material_fields = resolution_evidence["material_fields"]
    if material_fields:
        raise PolicyError(
            "top-level uv.lock metadata changes are not approved by the dependency policy: "
            + ", ".join(str(field) for field in material_fields)
        )
    required_jobs = sorted(
        {job for item in effective_classifications for job in item["required_jobs"]}
    )
    report.update(
        {
            "status": "pass",
            "changed_packages": classifications,
            "effective_changed_packages": effective_classifications,
            "normalization_only_packages": normalization_only_packages,
            "profile_only_packages": sorted(
                name for name in profile_only_names if name in changed_names
            ),
            "resolution_evidence": resolution_evidence,
            "required_jobs": required_jobs,
            "direct_risk_classes": sorted(direct_class_ids),
        }
    )
    return report


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-ref", default="origin/main")
    parser.add_argument("--policy", type=Path, default=DEFAULT_POLICY)
    parser.add_argument("--dependabot-config", type=Path, default=DEFAULT_DEPENDABOT_CONFIG)
    parser.add_argument("--ci-workflow", type=Path, default=DEFAULT_CI_WORKFLOW)
    parser.add_argument("--changed-files-file", type=Path)
    parser.add_argument("--sync-action-pins", action="store_true")
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Write sync results (only meaningful with --sync-action-pins).",
    )
    parser.add_argument("--json", action="store_true", dest="as_json")
    return parser


def _report_sync_result(report: dict[str, Any], as_json: bool) -> int:
    """Print a sync report and map its status to a process exit code."""
    if as_json:
        print(json.dumps(report, indent=2, sort_keys=True))
    elif report["status"] == "in_sync":
        print("DEPENDABOT POLICY SYNC: IN SYNC")
    else:
        print(f"DEPENDABOT POLICY SYNC: {report['status'].upper()}")
        for file_row in report["files"]:
            print(f"--- {file_row['path']}")
            print(file_row["diff"], end="")
    return 0


def main(argv: list[str] | None = None) -> int:
    """Run structural and exact-base dependency update validation."""
    args = _build_parser().parse_args(argv)
    if args.apply and not args.sync_action_pins:
        _build_parser().error("--apply requires --sync-action-pins")
    try:
        if args.sync_action_pins:
            files = changed_files(REPO_ROOT, args.base_ref, args.changed_files_file)
            report = sync_workflow_action_pins(
                base_ref=args.base_ref,
                changed_files=files,
                apply=args.apply,
            )
            return _report_sync_result(report, args.as_json)
        policy = validate_repository_structure(
            policy_path=args.policy,
            dependabot_path=args.dependabot_config,
            ci_workflow_path=args.ci_workflow,
        )
        report = evaluate_update(
            base_ref=args.base_ref,
            policy=policy,
            changed_files_path=args.changed_files_file,
        )
    except PolicyError as exc:
        if args.as_json:
            report = {"status": "blocked", "error": str(exc)}
            if isinstance(exc, WorkflowActionPinError):
                report["workflow_action_pin_guard"] = exc.report
            if isinstance(exc, WorkflowActionPinSyncError):
                report["workflow_action_pin_sync"] = exc.report
            print(json.dumps(report, indent=2, sort_keys=True))
        else:
            print(f"DEPENDABOT POLICY: BLOCKED: {exc}", file=sys.stderr)
        return 1

    if args.as_json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print(f"DEPENDABOT POLICY: {report['status'].upper()}")
        print(f"Base: {report['base_ref']}")
        if report["status"] == "pass":
            packages = ", ".join(item["name"] for item in report["changed_packages"])
            print(f"Changed packages: {packages}")
            print(f"Required existing CI jobs: {', '.join(report['required_jobs'])}")
        else:
            print(report["message"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
