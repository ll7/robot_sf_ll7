"""Tests for the canonical Dependabot risk-lane policy."""

from __future__ import annotations

import fnmatch
import json
import re
import subprocess
import tomllib
from pathlib import Path
from typing import Any

import jsonschema
import pytest
import yaml

from scripts.dev.check_dependabot_update_policy import (
    PolicyError,
    WorkflowActionPinSyncError,
    _diff_vs_head,
    changed_files,
    changed_lock_package_names,
    check_workflow_action_pin_guard,
    classify_package_names,
    evaluate_update,
    filter_normalization_only_classifications,
    load_policy,
    main,
    sync_workflow_action_pins,
    validate_blocked_versions,
    validate_ci_workflow,
    validate_dependabot_config,
    validate_direct_dependency_coverage,
    validate_direct_update_lanes,
    validate_repository_structure,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
POLICY_PATH = REPO_ROOT / "scripts/validation/dependabot_update_policy.v1.json"
SCHEMA_PATH = REPO_ROOT / "scripts/validation/dependabot_update_policy.v1.schema.json"
ACTION_REF = "example/demo-action"
OLD_ACTION_REF = f"{ACTION_REF}@{'a' * 40}"
NEW_ACTION_REF = f"{ACTION_REF}@{'b' * 40}"


def _run_git(repo_root: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", *args],
        cwd=repo_root,
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def _make_workflow_pin_repo(
    tmp_path: Path,
    *,
    head_workflow: str,
    base_workflow: str | None = None,
    base_contract: str = OLD_ACTION_REF,
    head_contract: str | None = None,
) -> str:
    workflow_path = tmp_path / ".github/workflows/ci.yml"
    contract_path = tmp_path / "tests/dev/contract.py"
    workflow_path.parent.mkdir(parents=True)
    contract_path.parent.mkdir(parents=True)
    base_workflow = base_workflow or f"jobs:\n  test:\n    steps:\n      - uses: {OLD_ACTION_REF}\n"
    workflow_path.write_text(base_workflow, encoding="utf-8")
    contract_path.write_text(base_contract + "\n", encoding="utf-8")

    _run_git(tmp_path, "init", "--quiet")
    _run_git(tmp_path, "config", "user.name", "Dependabot policy test")
    _run_git(tmp_path, "config", "user.email", "dependabot-policy-test@example.invalid")
    _run_git(tmp_path, "add", ".")
    _run_git(tmp_path, "-c", "commit.gpgSign=false", "commit", "--quiet", "-m", "base")
    base_sha = _run_git(tmp_path, "rev-parse", "HEAD")

    workflow_path.write_text(head_workflow, encoding="utf-8")
    contract_path.write_text(
        (head_contract if head_contract is not None else base_contract) + "\n", encoding="utf-8"
    )
    _run_git(tmp_path, "add", ".")
    _run_git(tmp_path, "-c", "commit.gpgSign=false", "commit", "--quiet", "-m", "head")
    return base_sha


def _profile_project(group_name: str | None, *, published_update: bool = False) -> str:
    """Build a small root project for profile-only policy cases."""
    scikit_learn = "scikit-learn>=1.10.0" if published_update else "scikit-learn>=1.9.0"
    stable_baselines = (
        "stable-baselines3>=2.10.0" if published_update else "stable-baselines3>=2.9.0"
    )
    group_block = ""
    if group_name is not None:
        group_block = f"""
[dependency-groups]
{group_name} = [
    "robot_sf[viz,benchmark]",
    "scikit-learn>=1.9.0",
    "stable-baselines3>=2.9.0",
    "torch>=2.13.0,<2.14.0",
]
"""
    return f"""[project]
name = "robot-sf"
dependencies = []

[project.optional-dependencies]
training = [
    "{scikit_learn}",
    "{stable_baselines}",
    "torch>=2.13.0,<2.14.0",
]
{group_block}"""


def _profile_lock(
    *,
    group_name: str | None,
    changed_package: str | None = None,
    top_level_change: str | None = None,
) -> str:
    """Build a minimal uv lock with an optional root profile edge."""
    versions = {
        "scikit-learn": "1.10.0" if changed_package == "scikit-learn" else "1.9.0",
        "stable-baselines3": "2.9.0",
        "torch": "2.13.0",
    }
    header = "version = 1\nrevision = 3\n"
    if top_level_change == "version":
        header = "version = 2\nrevision = 3\n"
    elif top_level_change == "revision":
        header = "version = 1\nrevision = 4\n"
    elif top_level_change == "conflicts":
        header += 'conflicts = [[{ package = "robot-sf", group = "examples" }]]\n'
    elif top_level_change == "unknown":
        header += 'unrecognized-metadata = "base-only"\n'
    elif top_level_change is not None:
        raise ValueError(f"unsupported top-level change: {top_level_change}")

    root_group = ""
    if group_name is not None:
        root_group = f"""
[package.dev-dependencies]
{group_name} = [
    {{ name = "robot-sf", extra = ["benchmark", "viz"] }},
    {{ name = "scikit-learn" }},
    {{ name = "stable-baselines3" }},
    {{ name = "torch" }},
]
"""
    package_rows = "\n".join(
        f'''[[package]]
name = "{name}"
version = "{version}"
source = {{ registry = "https://pypi.org/simple" }}
'''
        for name, version in versions.items()
    )
    metadata = (
        f'metadata = {{ requires-dev = {{ {group_name} = [{{ name = "robot-sf", '
        'extras = ["viz", "benchmark"] }, { name = "scikit-learn", '
        'specifier = ">=1.9.0" }, { name = "stable-baselines3", '
        'specifier = ">=2.9.0" }, { name = "torch", '
        'specifier = ">=2.13.0,<2.14.0" }] } }'
        if group_name is not None
        else "metadata = { requires-dev = {} }"
    )
    return f"""{header}

[[package]]
name = "robot-sf"
source = {{ editable = "." }}
dependencies = []
{metadata}
{root_group}
{package_rows}"""


def _run_profile_policy_case(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    group_name: str = "examples",
    changed_package: str | None = None,
    published_update: bool = False,
    top_level_change: str | None = None,
) -> dict[str, Any]:
    """Evaluate one guarded-group case against exact synthetic base/head files."""
    base_project = _profile_project(None)
    head_project = _profile_project(group_name, published_update=published_update)
    base_lock = _profile_lock(group_name=None)
    head_lock = _profile_lock(
        group_name=group_name,
        changed_package=changed_package,
        top_level_change=top_level_change,
    )
    (tmp_path / "pyproject.toml").write_text(head_project, encoding="utf-8")
    (tmp_path / "uv.lock").write_text(head_lock, encoding="utf-8")

    changed_requirements = [
        "robot_sf[viz,benchmark]",
        "scikit-learn>=1.9.0",
        "stable-baselines3>=2.9.0",
        "torch>=2.13.0,<2.14.0",
    ]
    if published_update:
        changed_requirements.extend(["scikit-learn>=1.10.0", "stable-baselines3>=2.10.0"])
    diff_text = "\n".join(f'+    "{requirement}",' for requirement in changed_requirements)

    def base_file(_repo_root: Path, _base_ref: str, relative_path: str) -> str:
        return {"pyproject.toml": base_project, "uv.lock": base_lock}.get(relative_path, "")

    monkeypatch.setattr(
        "scripts.dev.check_dependabot_update_policy.changed_files",
        lambda *_args, **_kwargs: ["pyproject.toml", "uv.lock"],
    )
    monkeypatch.setattr("scripts.dev.check_dependabot_update_policy.git_file_at_ref", base_file)
    monkeypatch.setattr(
        "scripts.dev.check_dependabot_update_policy._diff_vs_head",
        lambda *_args, **_kwargs: diff_text,
    )
    return evaluate_update(repo_root=tmp_path, base_ref="base", policy=load_policy())


def _run_metadata_only_policy_case(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    top_level_change: str,
) -> dict[str, Any]:
    """Evaluate a lock-only metadata mutation without package or declaration changes."""
    project = _profile_project(None)
    base_lock = _profile_lock(group_name=None, top_level_change=top_level_change)
    head_lock = _profile_lock(group_name=None)
    (tmp_path / "pyproject.toml").write_text(project, encoding="utf-8")
    (tmp_path / "uv.lock").write_text(head_lock, encoding="utf-8")

    def base_file(_repo_root: Path, _base_ref: str, relative_path: str) -> str:
        return {"pyproject.toml": project, "uv.lock": base_lock}.get(relative_path, "")

    monkeypatch.setattr(
        "scripts.dev.check_dependabot_update_policy.changed_files",
        lambda *_args, **_kwargs: ["uv.lock"],
    )
    monkeypatch.setattr("scripts.dev.check_dependabot_update_policy.git_file_at_ref", base_file)
    monkeypatch.setattr(
        "scripts.dev.check_dependabot_update_policy._diff_vs_head",
        lambda *_args, **_kwargs: "",
    )
    return evaluate_update(repo_root=tmp_path, base_ref="base", policy=load_policy())


def test_policy_matches_its_schema() -> None:
    """The executable policy must satisfy its tracked schema."""
    policy = json.loads(POLICY_PATH.read_text(encoding="utf-8"))
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    jsonschema.Draft202012Validator(schema).validate(policy)


def test_live_policy_covers_direct_dependencies_and_ci_surfaces() -> None:
    """The current repository must be covered before new updates are admitted."""
    policy = validate_repository_structure(repo_root=REPO_ROOT)
    validate_ci_workflow(policy)
    validate_dependabot_config()


def _blocked_versions_case(tmp_path: Path, **changes: Any) -> tuple[dict[str, Any], Path]:
    """Return the live policy and a copy of the live configuration with one entry changed."""
    policy = json.loads(POLICY_PATH.read_text(encoding="utf-8"))
    config = yaml.safe_load((REPO_ROOT / ".github/dependabot.yml").read_text(encoding="utf-8"))
    entries = next(item for item in config["updates"] if item["directory"] == "/")["ignore"]
    for name, entry in changes.get("entries", {}).items():
        current = next(item for item in entries if item["dependency-name"] == name)
        current.clear()
        current.update({"dependency-name": name} | entry)
    for name, limit in changes.get("limits", {}).items():
        policy["blocked_versions"][name] |= limit
    path = tmp_path / "dependabot.yml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return policy, path


@pytest.mark.parametrize(
    ("name", "entry", "hidden"),
    [
        # A later release may lift the conflict of 1.0.1, so it must be proposed.
        ("imitation", {"versions": [">=1.0.1"]}, "1.0.2"),
        ("pillow", {"versions": [">=11.4"]}, "11.4.0"),
        ("gymnasium", {"versions": [">=0.29.2"]}, "0.29.2"),
        ("pillow", {"versions": [">=12", "<12"]}, "11.999.999"),
    ],
)
def test_exclusion_may_not_hide_an_installable_version(
    tmp_path: Path, name: str, entry: dict[str, Any], hidden: str
) -> None:
    """An exclusion that is wider than the recorded conflict suppresses a usable update."""
    policy, path = _blocked_versions_case(tmp_path, entries={name: entry})
    with pytest.raises(PolicyError, match=f"too wide. It hides {re.escape(hidden)},"):
        validate_blocked_versions(REPO_ROOT, policy, path)


@pytest.mark.parametrize(
    "entry", [{}, {"update-types": ["version-update:semver-major"]}, {"versions": []}]
)
def test_exclusion_without_versions_is_rejected(tmp_path: Path, entry: dict[str, Any]) -> None:
    """A bare name hides every version. Update types hide versions that nobody has checked."""
    policy, path = _blocked_versions_case(tmp_path, entries={"pillow": entry})
    with pytest.raises(PolicyError, match="must list versions and nothing else"):
        validate_blocked_versions(REPO_ROOT, policy, path)


@pytest.mark.parametrize(
    ("name", "set_by"),
    [("pillow", "moviepy==2.1.2"), ("imitation", "stable-baselines3>=2.2.0")],
)
def test_exclusion_expires_with_its_limit(tmp_path: Path, name: str, set_by: str) -> None:
    """A changed limit needs a new look, because the excluded versions may work now."""
    policy, path = _blocked_versions_case(tmp_path, limits={name: {"set_by": set_by}})
    with pytest.raises(PolicyError, match="has changed"):
        validate_blocked_versions(REPO_ROOT, policy, path)


def test_exclusion_needs_a_recorded_limit(tmp_path: Path) -> None:
    """Nobody can judge an exclusion without its reason."""
    policy, path = _blocked_versions_case(tmp_path)
    del policy["blocked_versions"]["pillow"]
    with pytest.raises(PolicyError, match="differ from the recorded limits"):
        validate_blocked_versions(REPO_ROOT, policy, path)


def test_dependabot_can_find_and_exclude_each_dependency_by_name(tmp_path: Path) -> None:
    """Dependabot misses mixed-case names and drops extras from the names of exclusions."""
    project = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    requirements = [
        requirement
        for group in (
            project["project"]["dependencies"],
            *project["project"]["optional-dependencies"].values(),
            *project["dependency-groups"].values(),
        )
        for requirement in group
        if isinstance(requirement, str)
    ]
    names = [re.split(r"[^A-Za-z0-9._-]", requirement)[0] for requirement in requirements]
    assert [name for name in names if name != name.lower()] == []
    assert [item for item in requirements if item.startswith("torch[")] == []

    policy, path = _blocked_versions_case(tmp_path)
    policy["blocked_versions"]["torch[cuda]"] = policy["blocked_versions"].pop("pillow")
    path.write_text(path.read_text(encoding="utf-8").replace("pillow", "torch[cuda]"))
    with pytest.raises(PolicyError, match="also hides torch"):
        validate_blocked_versions(REPO_ROOT, policy, path)


@pytest.mark.parametrize(
    "sync_args",
    ["--group examples", "--group other --frozen", "--all-extras --frozen"],
)
def test_ci_only_profile_requires_exact_group_sync_arguments(
    tmp_path: Path, sync_args: str
) -> None:
    """A profile exemption requires its exact group and frozen setup invocation."""
    workflow_text = (REPO_ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
    workflow_path = tmp_path / "ci.yml"
    workflow_path.write_text(
        workflow_text.replace(
            'sync-args: "--group examples --frozen"', f'sync-args: "{sync_args}"'
        ),
        encoding="utf-8",
    )

    with pytest.raises(
        PolicyError,
        match=r"CI-only dependency group 'examples'.*job 'examples-smoke'.*--group examples --frozen",
    ):
        validate_ci_workflow(load_policy(), workflow_path)


def test_ci_only_profile_required_job_must_materialize_the_group() -> None:
    """An unrelated aggregate job cannot carry the examples profile exception."""
    policy = load_policy()
    policy["ci_only_dependency_groups"]["examples"]["required_jobs"] = ["notebooks-smoke"]

    with pytest.raises(
        PolicyError,
        match=r"CI-only dependency group 'examples'.*job 'notebooks-smoke'.*--group examples --frozen",
    ):
        validate_ci_workflow(policy)


def test_issue_7480_package_set_is_split_into_distinct_risk_classes() -> None:
    """The historical mixed update cannot pass as one direct-risk lane."""
    policy = load_policy()
    names = {
        "numba",
        "orjson",
        "wandb",
        "pyarrow",
        "ruff",
        "pre-commit",
        "pylint",
        "mypy",
    }
    classified = classify_package_names(names, names, policy)
    assert {item["class"] for item in classified} == {
        "developer-tooling",
        "experiment-integrations",
        "high-impact-runtime",
        "serialization-data",
    }
    with pytest.raises(PolicyError, match="mixes direct risk classes"):
        validate_direct_update_lanes(classified)


def test_developer_tooling_lane_can_remain_grouped() -> None:
    """A bounded tooling-only group remains one review and rollback surface."""
    policy = load_policy()
    names = {"ruff", "pre-commit", "pylint", "mypy", "pytest", "hypothesis"}
    classified = classify_package_names(names, names, policy)
    assert validate_direct_update_lanes(classified) == ["developer-tooling"]


def test_hypothesis_is_development_only_and_grouped_with_transitive_guards() -> None:
    """Property-test tooling stays bounded while its unclassified closure keeps CI coverage."""
    project = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text())
    assert any(
        requirement.startswith("hypothesis>=")
        for requirement in project["dependency-groups"]["dev"]
    )
    assert not any(
        requirement.startswith("hypothesis") for requirement in project["project"]["dependencies"]
    )
    updates = yaml.safe_load((REPO_ROOT / ".github/dependabot.yml").read_text())["updates"]
    root = next(
        row for row in updates if row["package-ecosystem"] == "uv" and row["directory"] == "/"
    )
    group = root["groups"]["developer-tooling"]
    assert any(fnmatch.fnmatchcase("hypothesis", pattern) for pattern in group["patterns"])
    assert group["applies-to"] == "version-updates"
    rows = classify_package_names({"hypothesis", "sortedcontainers"}, {"hypothesis"}, load_policy())
    assert validate_direct_update_lanes(rows) == ["developer-tooling"]
    transitive = next(row for row in rows if row["name"] == "sortedcontainers")
    assert transitive["class"] == "transitive-lock-package"
    assert transitive["required_jobs"] == ["fast-feedback", "compat-matrix"]


def test_allowed_examples_profile_is_the_only_profile_only_exception(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The canonical examples profile may compose its approved risk classes."""
    report = _run_profile_policy_case(tmp_path, monkeypatch)

    assert report["status"] == "pass"
    assert report["profile_only_packages"] == [
        "scikit-learn",
        "stable-baselines3",
        "torch",
    ]
    assert report["direct_risk_classes"] == []
    assert report["resolution_evidence"]["material_packages"] == ["robot-sf"]


def test_unconfigured_dependency_group_cannot_get_the_profile_exception(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A private group without canonical metadata remains a mixed direct update."""
    with pytest.raises(PolicyError, match="mixes direct risk classes"):
        _run_profile_policy_case(tmp_path, monkeypatch, group_name="unconfigured")


def test_examples_group_with_material_lock_change_cannot_get_the_profile_exception(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A changed external lock row remains subject to direct-risk separation."""
    with pytest.raises(PolicyError, match="mixes direct risk classes"):
        _run_profile_policy_case(tmp_path, monkeypatch, changed_package="scikit-learn")


def test_mixed_published_update_remains_rejected_with_examples_group(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Published requirement changes cannot hide behind the CI-only group."""
    with pytest.raises(PolicyError, match="mixes direct risk classes"):
        _run_profile_policy_case(tmp_path, monkeypatch, published_update=True)


@pytest.mark.parametrize("top_level_change", ["version", "revision", "conflicts"])
def test_examples_group_with_top_level_lock_change_cannot_get_profile_exception(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    top_level_change: str,
) -> None:
    """Any top-level lock metadata change remains outside the profile exception."""
    with pytest.raises(PolicyError, match="mixes direct risk classes"):
        _run_profile_policy_case(
            tmp_path,
            monkeypatch,
            top_level_change=top_level_change,
        )


@pytest.mark.parametrize(
    ("top_level_change", "expected_field"),
    [
        ("version", "version"),
        ("revision", "revision"),
        ("conflicts", "conflicts"),
        ("unknown", "unrecognized-metadata"),
    ],
)
def test_metadata_only_lock_change_fails_closed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    top_level_change: str,
    expected_field: str,
) -> None:
    """Any unapproved top-level lock metadata mutation must not pass silently."""
    with pytest.raises(
        PolicyError,
        match=rf"top-level uv\.lock metadata.*{expected_field}",
    ):
        _run_metadata_only_policy_case(
            tmp_path,
            monkeypatch,
            top_level_change=top_level_change,
        )


def test_unknown_direct_package_fails_closed() -> None:
    """A new direct package must receive an explicit policy classification."""
    policy = load_policy()
    with pytest.raises(PolicyError, match="not classified"):
        classify_package_names({"new-runtime-package"}, {"new-runtime-package"}, policy)


def test_unlisted_transitive_package_uses_conservative_fallback() -> None:
    """An unlisted lock-only row remains visible and keeps compatibility evidence."""
    policy = load_policy()
    classified = classify_package_names({"transitive-helper"}, set(), policy)
    assert classified == [
        {
            "name": "transitive-helper",
            "direct": False,
            "class": "transitive-lock-package",
            "risk": "unknown",
            "update_lane": "individual",
            "required_jobs": ["fast-feedback", "compat-matrix"],
        }
    ]


def test_lock_row_changes_preserve_marker_variants() -> None:
    """A changed version or marker-specific row is treated as dependency evidence."""
    base = """
version = 1

[[package]]
name = "numba"
version = "0.66.0"
marker = "python_version >= '3.11'"
"""
    head = base.replace('version = "0.66.0"', 'version = "0.67.0"')
    assert changed_lock_package_names(base, head) == {"numba"}


def test_lock_row_list_order_only_changes_are_ignored() -> None:
    """uv list reordering does not create a second dependency-risk lane."""
    base = """
version = 1

[[package]]
name = "gymnasium"
version = "1.0.0"
resolution-markers = ["python_version >= '3.11'", "python_version < '3.15'"]
"""
    head = base.replace(
        "resolution-markers = [\"python_version >= '3.11'\", \"python_version < '3.15'\"]",
        "resolution-markers = [\"python_version < '3.15'\", \"python_version >= '3.11'\"]",
    )

    assert changed_lock_package_names(base, head) == set()


def test_lock_row_semantic_marker_changes_remain_visible() -> None:
    """Marker value changes remain dependency evidence after order normalization."""
    base = """
version = 1

[[package]]
name = "gymnasium"
version = "1.0.0"
resolution-markers = ["python_version >= '3.11'"]
"""
    head = base.replace("python_version >= '3.11'", "python_version >= '3.12'")

    assert changed_lock_package_names(base, head) == {"gymnasium"}


def test_authoritative_changed_file_list_avoids_unneeded_base_lookup(tmp_path: Path) -> None:
    """Non-dependency PRs can use the collector output when base fetch is unavailable."""
    changed_file_list = tmp_path / "changed-files.txt"
    changed_file_list.write_text("README.md\n\n docs/dev/example.md \n", encoding="utf-8")
    assert changed_files(tmp_path, "missing-base", changed_file_list) == [
        "README.md",
        "docs/dev/example.md",
    ]


def test_exact_diff_replaces_stale_authoritative_base_list(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A current base must exclude unrelated files from an older PR base."""
    changed_file_list = tmp_path / "changed-files.txt"
    changed_file_list.write_text("pyproject.toml\nuv.lock\nREADME.md\n", encoding="utf-8")

    monkeypatch.setattr(
        "scripts.dev.check_dependabot_update_policy._diff_vs_head",
        lambda *args, **kwargs: "docs/research.md\n",
    )

    assert changed_files(tmp_path, "origin/main", changed_file_list) == ["docs/research.md"]


def test_diff_vs_head_falls_back_to_two_dot_when_three_dot_lacks_merge_base(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Shallow CI checkouts lack a merge base; the diff must fall back to two-dot."""

    def fake_git_text(repo_root, args):
        if args[:2] == ["diff", "--name-only"] and args[-1].endswith("...HEAD"):
            return None
        return "pyproject.toml\nuv.lock\n"

    monkeypatch.setattr("scripts.dev.check_dependabot_update_policy._git_text", fake_git_text)
    assert _diff_vs_head(tmp_path, "origin/main", ["--name-only"]) == "pyproject.toml\nuv.lock\n"


def test_diff_vs_head_three_dot_preferred_when_available(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A full clone keeps the three-dot diff as the primary path."""
    calls: list[list[str]] = []

    def fake_git_text(repo_root, args):
        calls.append(args)
        if args[:2] == ["diff", "--name-only"]:
            return "README.md\n"
        return None

    monkeypatch.setattr("scripts.dev.check_dependabot_update_policy._git_text", fake_git_text)
    assert _diff_vs_head(tmp_path, "origin/main", ["--name-only"]) == "README.md\n"
    assert len(calls) == 1
    assert calls[0][-1] == "origin/main...HEAD"


def test_workflow_action_pin_guard_rejects_stale_head_reference(tmp_path: Path) -> None:
    """A replaced workflow pin cannot remain in a tracked contract surface."""
    head_workflow = f"jobs:\n  test:\n    steps:\n      - uses: {NEW_ACTION_REF}\n"
    base_sha = _make_workflow_pin_repo(tmp_path, head_workflow=head_workflow)

    with pytest.raises(
        PolicyError, match=f"{OLD_ACTION_REF}.*{NEW_ACTION_REF}.*tests/dev/contract.py"
    ):
        check_workflow_action_pin_guard(
            repo_root=tmp_path,
            base_ref=base_sha,
            changed_files=[".github/workflows/ci.yml"],
        )


def test_workflow_action_pin_guard_allows_clean_replacement(tmp_path: Path) -> None:
    """A replaced workflow pin passes after coupled references move to the new pin."""
    head_workflow = f"jobs:\n  test:\n    steps:\n      - uses: {NEW_ACTION_REF}\n"
    base_sha = _make_workflow_pin_repo(
        tmp_path,
        head_workflow=head_workflow,
        head_contract=NEW_ACTION_REF,
    )

    report = check_workflow_action_pin_guard(
        repo_root=tmp_path,
        base_ref=base_sha,
        changed_files=[".github/workflows/ci.yml"],
    )

    assert report["status"] == "pass"
    assert report["replacements"] == [
        {
            "workflow_file": ".github/workflows/ci.yml",
            "old_ref": OLD_ACTION_REF,
            "new_ref": NEW_ACTION_REF,
        }
    ]
    assert report["stale_references"] == []


def test_workflow_action_pin_guard_ignores_non_pin_workflow_changes(tmp_path: Path) -> None:
    """Unchanged pins do not force unrelated tracked references to move."""
    base_workflow = f"jobs:\n  test:\n    steps:\n      - uses: {OLD_ACTION_REF}\n"
    base_sha = _make_workflow_pin_repo(
        tmp_path,
        head_workflow=base_workflow + "# unrelated workflow comment\n",
    )

    report = check_workflow_action_pin_guard(
        repo_root=tmp_path,
        base_ref=base_sha,
        changed_files=[".github/workflows/ci.yml"],
    )

    assert report["status"] == "not_applicable"
    assert report["replacements"] == []


def test_workflow_action_pin_guard_ignores_block_scalar_text(tmp_path: Path) -> None:
    """Text that resembles ``uses`` inside a shell block is not an action declaration."""
    base_workflow = (
        f"jobs:\n  test:\n    steps:\n      - run: |\n          uses: {OLD_ACTION_REF}\n"
    )
    head_workflow = base_workflow.replace(OLD_ACTION_REF, NEW_ACTION_REF)
    base_sha = _make_workflow_pin_repo(
        tmp_path,
        base_workflow=base_workflow,
        head_workflow=head_workflow,
    )

    report = check_workflow_action_pin_guard(
        repo_root=tmp_path,
        base_ref=base_sha,
        changed_files=[".github/workflows/ci.yml"],
    )

    assert report["status"] == "not_applicable"
    assert report["replacements"] == []


def test_workflow_action_pin_guard_fails_closed_without_base_ref(tmp_path: Path) -> None:
    """A changed workflow cannot bypass the guard when the exact base is unavailable."""
    head_workflow = f"jobs:\n  test:\n    steps:\n      - uses: {NEW_ACTION_REF}\n"
    _make_workflow_pin_repo(tmp_path, head_workflow=head_workflow)

    with pytest.raises(PolicyError, match="unable to resolve workflow action-pin base ref"):
        check_workflow_action_pin_guard(
            repo_root=tmp_path,
            base_ref="missing-base",
            changed_files=[".github/workflows/ci.yml"],
        )


def test_workflow_step_uses_the_policy_checker() -> None:
    """The existing PR contract workflow must execute the policy checker."""
    workflow = (REPO_ROOT / ".github/workflows/pr-contract-check.yml").read_text(encoding="utf-8")
    assert "Validate dependency update policy" in workflow
    assert "scripts/dev/check_dependabot_update_policy.py" in workflow


def test_direct_dependency_coverage_rejects_unreviewed_name() -> None:
    """Coverage cannot be silently weakened by adding an unreviewed direct name."""
    policy = load_policy()
    with pytest.raises(PolicyError, match="missing from the canonical policy"):
        validate_direct_dependency_coverage({"unreviewed-package"}, policy)


def test_marker_only_direct_row_does_not_add_a_second_risk_class() -> None:
    policy = load_policy()
    classifications = classify_package_names({"numpy", "pylint"}, {"numpy", "pylint"}, policy)

    effective, normalized = filter_normalization_only_classifications(
        classifications,
        {"normalization_only_packages": ["numpy"]},
        changed_direct_names=set(),
    )

    assert normalized == ["numpy"]
    assert [item["name"] for item in effective] == ["pylint"]
    assert validate_direct_update_lanes(effective) == ["developer-tooling"]


def test_evaluate_update_exposes_resolution_evidence_and_filters_normalization(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    base_lock = """
version = 1

[[package]]
name = "numpy"
version = "2.0.0"

[[package]]
name = "pylint"
version = "3.3.7"
"""
    head_lock = base_lock.replace(
        'name = "numpy"\nversion = "2.0.0"',
        'name = "numpy"\nversion = "2.0.0"\nresolution-markers = ["python_version >= \'3.11\'"]',
    ).replace('name = "pylint"\nversion = "3.3.7"', 'name = "pylint"\nversion = "4.0.7"')
    (tmp_path / "uv.lock").write_text(head_lock, encoding="utf-8")
    policy = load_policy()

    monkeypatch.setattr(
        "scripts.dev.check_dependabot_update_policy.direct_dependency_names",
        lambda _repo_root: {"numpy", "pylint"},
    )
    monkeypatch.setattr(
        "scripts.dev.check_dependabot_update_policy.changed_files",
        lambda *_args, **_kwargs: ["uv.lock"],
    )
    monkeypatch.setattr(
        "scripts.dev.check_dependabot_update_policy.git_file_at_ref",
        lambda _repo_root, _base_ref, relative_path: (
            base_lock if relative_path == "uv.lock" else ""
        ),
    )

    report = evaluate_update(repo_root=tmp_path, base_ref="origin/main", policy=policy)

    assert report["status"] == "pass"
    assert report["workflow_action_pin_guard"]["status"] == "not_applicable"
    assert report["normalization_only_packages"] == ["numpy"]
    assert [item["name"] for item in report["effective_changed_packages"]] == ["pylint"]
    assert report["direct_risk_classes"] == ["developer-tooling"]
    evidence = report["resolution_evidence"]
    assert evidence["schema_version"] == "robot-sf.dependency-resolution-evidence.v1"
    assert evidence["material_packages"] == ["pylint"]
    assert evidence["locks"]["uv.lock"]["profiles"]
    assert evidence["locks"]["uv.lock"]["profile_ids"]
    assert evidence["locks"]["uv.lock"]["owners"][0]["id"] == "root"
    assert evidence["changed_package_classifications"][0]["name"] == "numpy"


def test_evaluate_update_non_dependency_project_file_change_is_not_applicable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Non-dependency edits to pyproject.toml (e.g. tool configs) are not_applicable."""
    base_pyproject = """[project]
name = "robot-sf"
version = "0.1.0"
dependencies = [
    "numpy>=2.0.0",
]
"""
    head_pyproject = """[project]
name = "robot-sf"
version = "0.1.0"
dependencies = [
    "numpy>=2.0.0",
]

[tool.ruff]
exclude = [".worktrees", "mutants"]
"""
    (tmp_path / "pyproject.toml").write_text(head_pyproject, encoding="utf-8")
    policy = load_policy()

    monkeypatch.setattr(
        "scripts.dev.check_dependabot_update_policy.direct_dependency_names",
        lambda _repo_root: {"numpy"},
    )
    monkeypatch.setattr(
        "scripts.dev.check_dependabot_update_policy.changed_files",
        lambda *_args, **_kwargs: ["pyproject.toml"],
    )
    monkeypatch.setattr(
        "scripts.dev.check_dependabot_update_policy.git_file_at_ref",
        lambda _repo_root, _base_ref, relative_path: (
            base_pyproject if relative_path == "pyproject.toml" else ""
        ),
    )
    monkeypatch.setattr(
        "scripts.dev.check_dependabot_update_policy._diff_vs_head",
        lambda _repo_root, _base_ref, _options=None, pathspec=None: (
            '+[tool.ruff]\n+exclude = [".worktrees", "mutants"]\n'
        ),
    )

    report = evaluate_update(repo_root=tmp_path, base_ref="origin/main", policy=policy)

    assert report["status"] == "not_applicable"
    assert "without modifying dependency declarations" in report["message"]


def _stale_pin_repo(tmp_path: Path) -> str:
    """Build the standard stale-pin repo: workflow moved, contract did not."""
    head_workflow = f"jobs:\n  test:\n    steps:\n      - uses: {NEW_ACTION_REF}\n"
    return _make_workflow_pin_repo(tmp_path, head_workflow=head_workflow)


def test_sync_action_pins_dry_run_reports_diff_without_writing(tmp_path: Path) -> None:
    """Dry-run sync previews the coupled rewrite and leaves the tree alone."""
    base_sha = _stale_pin_repo(tmp_path)

    report = sync_workflow_action_pins(
        repo_root=tmp_path,
        base_ref=base_sha,
        changed_files=[".github/workflows/ci.yml"],
    )

    assert report["status"] == "dry_run"
    assert report["applied"] is False
    assert [row["path"] for row in report["files"]] == ["tests/dev/contract.py"]
    diff = report["files"][0]["diff"]
    assert f"-{OLD_ACTION_REF}" in diff
    assert f"+{NEW_ACTION_REF}" in diff
    contract = tmp_path / "tests/dev/contract.py"
    assert contract.read_text(encoding="utf-8") == OLD_ACTION_REF + "\n"


def test_sync_action_pins_apply_rewrites_and_guard_passes(tmp_path: Path) -> None:
    """Applied sync moves the coupled reference so the guard passes after commit."""
    base_sha = _stale_pin_repo(tmp_path)

    report = sync_workflow_action_pins(
        repo_root=tmp_path,
        base_ref=base_sha,
        changed_files=[".github/workflows/ci.yml"],
        apply=True,
    )

    assert report["status"] == "applied"
    assert report["applied"] is True
    contract = tmp_path / "tests/dev/contract.py"
    assert contract.read_text(encoding="utf-8") == NEW_ACTION_REF + "\n"
    _run_git(tmp_path, "add", ".")
    _run_git(tmp_path, "-c", "commit.gpgSign=false", "commit", "--quiet", "-m", "sync")
    guard = check_workflow_action_pin_guard(
        repo_root=tmp_path,
        base_ref=base_sha,
        changed_files=[".github/workflows/ci.yml"],
    )
    assert guard["status"] == "pass"


def test_sync_action_pins_reports_in_sync_without_stale_pins(tmp_path: Path) -> None:
    """A clean tree reports in_sync with no file rows."""
    head_workflow = f"jobs:\n  test:\n    steps:\n      - uses: {NEW_ACTION_REF}\n"
    base_sha = _make_workflow_pin_repo(
        tmp_path,
        head_workflow=head_workflow,
        head_contract=NEW_ACTION_REF,
    )

    report = sync_workflow_action_pins(
        repo_root=tmp_path,
        base_ref=base_sha,
        changed_files=[".github/workflows/ci.yml"],
    )

    assert report["status"] == "in_sync"
    assert report["files"] == []


def test_sync_action_pins_fails_closed_on_zero_occurrences(tmp_path: Path) -> None:
    """A pin the guard sees in HEAD but not in the working tree stops the sync."""
    base_sha = _stale_pin_repo(tmp_path)
    contract = tmp_path / "tests/dev/contract.py"
    contract.write_text("# pin moved elsewhere\n", encoding="utf-8")

    with pytest.raises(WorkflowActionPinSyncError, match="zero times"):
        sync_workflow_action_pins(
            repo_root=tmp_path,
            base_ref=base_sha,
            changed_files=[".github/workflows/ci.yml"],
            apply=True,
        )


def test_sync_action_pins_fails_closed_on_missing_file(tmp_path: Path) -> None:
    """A deleted working-tree target stops the sync instead of being skipped."""
    base_sha = _stale_pin_repo(tmp_path)
    (tmp_path / "tests/dev/contract.py").unlink()

    with pytest.raises(WorkflowActionPinSyncError, match="target file missing"):
        sync_workflow_action_pins(
            repo_root=tmp_path,
            base_ref=base_sha,
            changed_files=[".github/workflows/ci.yml"],
            apply=True,
        )


def test_sync_action_pins_fails_closed_on_non_exact_substring(tmp_path: Path) -> None:
    """A pin embedded in a longer token needs human review, not a rewrite."""
    base_sha = _stale_pin_repo(tmp_path)
    contract = tmp_path / "tests/dev/contract.py"
    contract.write_text(f"prefix-{OLD_ACTION_REF}-suffix\n", encoding="utf-8")

    with pytest.raises(WorkflowActionPinSyncError, match="non-exact substring"):
        sync_workflow_action_pins(
            repo_root=tmp_path,
            base_ref=base_sha,
            changed_files=[".github/workflows/ci.yml"],
            apply=True,
        )


def test_sync_apply_flag_requires_sync_action_pins_flag() -> None:
    """--apply alone fails closed instead of silently doing nothing."""
    with pytest.raises(SystemExit):
        main(["--apply"])


@pytest.mark.parametrize("apply", [False, True])
@pytest.mark.parametrize("conflicting", [False, True])
def test_sync_action_pins_shared_contract_across_workflows(
    tmp_path: Path, apply: bool, conflicting: bool
) -> None:
    """Shared pins sync once; disagreeing workflow destinations never write."""
    old_workflow = f"jobs:\n  test:\n    steps:\n      - uses: {OLD_ACTION_REF}\n"
    _make_workflow_pin_repo(tmp_path, head_workflow=old_workflow + "\n")
    other = tmp_path / ".github/workflows/other.yml"
    other.write_text(old_workflow, encoding="utf-8")
    _run_git(tmp_path, "add", ".")
    _run_git(tmp_path, "-c", "commit.gpgSign=false", "commit", "--quiet", "-m", "two workflows")
    base_sha = _run_git(tmp_path, "rev-parse", "HEAD")
    (tmp_path / ".github/workflows/ci.yml").write_text(
        old_workflow.replace(OLD_ACTION_REF, NEW_ACTION_REF), encoding="utf-8"
    )
    other_ref = "example/demo-action@" + "c" * 40 if conflicting else NEW_ACTION_REF
    other.write_text(old_workflow.replace(OLD_ACTION_REF, other_ref), encoding="utf-8")
    _run_git(tmp_path, "add", ".")
    _run_git(tmp_path, "-c", "commit.gpgSign=false", "commit", "--quiet", "-m", "update both")
    contract = tmp_path / "tests/dev/contract.py"
    before = contract.read_bytes()
    kwargs = {
        "repo_root": tmp_path,
        "base_ref": base_sha,
        "changed_files": [".github/workflows/ci.yml", ".github/workflows/other.yml"],
        "apply": apply,
    }
    if conflicting:
        with pytest.raises(WorkflowActionPinSyncError, match="conflicting destinations"):
            sync_workflow_action_pins(**kwargs)
        assert contract.read_bytes() == before
        assert not _run_git(tmp_path, "status", "--porcelain")
        return

    report = sync_workflow_action_pins(**kwargs)

    assert report["status"] == ("applied" if apply else "dry_run")
    assert report["applied"] is apply
    assert len(report["files"]) == 1
    assert report["files"][0]["replacements"] == [
        {"old_ref": OLD_ACTION_REF, "new_ref": NEW_ACTION_REF, "occurrences": 1}
    ]
    assert f"-{OLD_ACTION_REF}" in report["files"][0]["diff"]
    assert f"+{NEW_ACTION_REF}" in report["files"][0]["diff"]
    assert contract.read_text(encoding="utf-8") == (
        NEW_ACTION_REF + "\n" if apply else OLD_ACTION_REF + "\n"
    )
