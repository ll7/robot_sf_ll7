"""Tests for the dependency-review workflow's license policy coverage."""

from __future__ import annotations

from pathlib import Path

import yaml


def test_dependency_review_covers_vendored_build_and_license_surfaces() -> None:
    """Dependency-review changes must include the vendored package manifests."""
    root = Path(__file__).resolve().parents[2]
    workflow = yaml.safe_load(
        (root / ".github" / "workflows" / "dependency-review.yml").read_text(encoding="utf-8")
    )
    trigger = workflow.get("on") or workflow[True]
    assert "workflow_dispatch" in trigger
    assert "pull_request" in trigger
    paths = set(trigger["pull_request"]["paths"])
    expected_paths = {
        "third_party/python-rvo2/pyproject.toml",
        "third_party/python-rvo2/setup.py",
        "third_party/python-rvo2/requirements.txt",
        "third_party/socnavbench/LICENSING.yaml",
    }
    assert expected_paths <= paths

    review_steps = workflow["jobs"]["review"]["steps"]
    dependency_review_steps = [
        step
        for step in review_steps
        if step.get("uses", "").startswith("actions/dependency-review-action@")
    ]
    license_steps = [step for step in dependency_review_steps if "allow-licenses" in step["with"]]
    assert len(license_steps) == 1
    dependency_review_step = license_steps[0]
    dependency_review_index = review_steps.index(dependency_review_step)
    later_steps = review_steps[dependency_review_index + 1 :]
    assert later_steps, "evidence steps must remain covered by this regression"
    assert any(
        step.get("uses", "").startswith("actions/upload-artifact@") for step in later_steps
    ), "the test must exercise a workflow with later artifact steps"

    allow_licenses = dependency_review_step["with"]["allow-licenses"]
    allowed = {item.strip() for item in allow_licenses.split(",")}
    assert allowed == {
        "Apache-2.0",
        "Apache-2.0 WITH LLVM-exception",
        "BSD-2-Clause",
        "BSD-3-Clause",
        "ISC",
        "LGPL-2.1-only",
        "LGPL-2.1-or-later",
        "LGPL-3.0-only",
        "LGPL-3.0-or-later",
        "MIT",
        "MPL-2.0",
        "PSF-2.0",
        "GPL-3.0-only",
        "GPL-3.0-or-later",
    }


def test_dependency_review_enforces_exact_dispositions_from_hosted_results() -> None:
    """Keep the original policy and require the version-aware license gate to pass."""
    root = Path(__file__).resolve().parents[2]
    workflow = yaml.safe_load(
        (root / ".github" / "workflows" / "dependency-review.yml").read_text(encoding="utf-8")
    )
    steps = workflow["jobs"]["review"]["steps"]
    gate = next(
        (
            step
            for step in steps
            if "scripts.tools.check_hosted_dependency_review" in step.get("run", "")
        ),
        None,
    )
    assert gate is not None, "Dependency Review only applies the general allowlist to Pillow"
    assert gate.get("continue-on-error", False) is False
    assert "if" not in gate
    assert gate["env"]["DEPENDENCY_CHANGES"] == "${{ steps.licenses.outputs.dependency-changes }}"
    assert (
        gate["env"]["INVALID_LICENSE_CHANGES"]
        == "${{ steps.licenses.outputs.invalid-license-changes }}"
    )
    license_step = next(step for step in steps if step.get("id") == "licenses")
    assert steps.index(license_step) < steps.index(gate)
    assert "allow-dependencies-licenses" not in license_step["with"]
    vulnerability_step = next(
        step
        for step in steps
        if step.get("uses", "").startswith("actions/dependency-review-action@")
        and step["with"].get("license-check") is False
    )
    assert vulnerability_step["with"]["fail-on-severity"] == "critical"
    assert not vulnerability_step["with"].get("warn-only")
    assert not vulnerability_step.get("continue-on-error")
    assert (
        gate["env"]["VULNERABILITY_DEPENDENCY_CHANGES"]
        == "${{ steps.vulnerabilities.outputs.dependency-changes }}"
    )
    assert steps.index(vulnerability_step) < steps.index(gate)
    assert any("test_exact_dependency_review.py" in step.get("run", "") for step in steps)
    trigger = workflow.get("on") or workflow[True]
    assert {
        "scripts/tools/check_hosted_dependency_review.py",
        "tests/ci/test_exact_dependency_review.py",
    } <= set(trigger["pull_request"]["paths"])
