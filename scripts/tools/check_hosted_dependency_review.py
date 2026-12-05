"""Enforce the repository's exact exception to GitHub's dependency license review."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from scripts.tools.check_dependency_license_inventory import (
    CANONICAL_POLICY,
    CANONICAL_PROFILE_MANIFEST,
    _canonicalize_name,
    _lock_packages,
    _match_package_disposition,
    _read_json,
    _resolve_profile,
    _sha256_value,
)

LOCK = "fast-pysf/uv.lock"
PROFILE = "fast-pysf"
PACKAGE = "pillow"
VERSION = "13.0.0"
DISPOSITION_ID = "pillow-13-0-0-external-install"
# Canonical JSON digest of the exact approved row in #10499, including the
# reviewed archives, pinned notices and distribution limits.
DISPOSITION_SHA256 = "ac0a15bf001a0816e22700a921add45d5f67321f28b3cfc757f85b19ef631d11"
EXPECTED_CHANGE = {
    "change_type": "added",
    "ecosystem": "pip",
    "manifest": LOCK,
    "name": PACKAGE,
    "package_url": f"pkg:pypi/{PACKAGE}@{VERSION}",
    "version": VERSION,
    "license": "MIT-CMU",
}


def _records(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, list) or not all(isinstance(item, dict) for item in value):
        raise ValueError("Dependency Review output must contain a list of change objects")
    return value


def _approved_disposition(repo: Path) -> dict[str, Any]:
    rows = _records(_read_json(repo / CANONICAL_POLICY).get("package_dispositions"))
    candidates = [
        row
        for row in rows
        if row.get("version") == VERSION
        and isinstance(name := row.get("package"), str)
        and _canonicalize_name(name) == PACKAGE
    ]
    if len(candidates) != 1:
        raise ValueError("Pillow requires one matching package disposition")
    row = candidates[0]
    if _sha256_value(row) != DISPOSITION_SHA256:
        raise ValueError("Pillow policy differs from the approved disposition")
    if not all((repo / evidence).is_file() for evidence in row["evidence_paths"]):
        raise ValueError("Pillow disposition evidence is missing")
    return row


def _verify_profile(
    repo: Path,
    row: dict[str, Any],
    packages: list[dict[str, Any]],
    package: dict[str, Any],
    change: dict[str, Any],
) -> None:
    manifest = _read_json(repo / CANONICAL_PROFILE_MANIFEST)
    profiles = _records(manifest.get("profiles"))
    standalone = [profile for profile in profiles if profile.get("lockfile") == LOCK]
    if len(standalone) != 1 or standalone[0].get("id") != PROFILE:
        raise ValueError("Pillow requires one frozen fast-pysf profile for the standalone lock")
    profile = standalone[0]
    target = manifest["target"]
    if (
        target["resolver"]["lock_mode"] != "frozen"
        or target["source_policy"]["indexes"] != [row["source"]["registry"]]
        or target["python"]["requires"] != row["python_requires"]
    ):
        raise ValueError("Pillow fast-pysf target differs from the frozen source policy")
    if (
        profile.get("pyproject") != "fast-pysf/pyproject.toml"
        or profile.get("kind") != "standalone"
    ):
        raise ValueError("Pillow fast-pysf manifest does not describe the standalone project")
    resolved = _resolve_profile(profile, packages, manifest, repo)
    if resolved["status"] != "complete" or package["package_id"] not in resolved["package_ids"]:
        raise ValueError("Pillow is not resolved in the frozen fast-pysf profile")
    mode = profile.get("distribution_mode")
    if not isinstance(mode, str):
        raise ValueError("Pillow requires an explicit string distribution mode")
    match, failures = _match_package_disposition(
        package,
        {"license_expression": change["license"]},
        mode,
        {PROFILE},
        target,
        {PACKAGE: [row]},
    )
    if match is None or failures:
        raise ValueError("Pillow lock does not match the disposition: " + ", ".join(failures))
    for artifact in row["artifacts"]:
        sources = [
            urlsplit(item["url"])
            for item in package["artifacts"]
            if item["filename"] == artifact["filename"]
        ]
        if len(sources) != 1 or (sources[0].scheme, sources[0].netloc) != (
            "https",
            "files.pythonhosted.org",
        ):
            raise ValueError("Pillow requires exactly one PyPI origin for each reviewed archive")


def enforce(repo: Path, base_lock: Path, changes: Any, license_changes: Any) -> str | None:
    """Return the applied disposition ID, or raise when license review must block."""
    graph = _records(changes)
    if not isinstance(license_changes, dict) or set(license_changes) != {
        "forbidden",
        "unlicensed",
        "unresolved",
    }:
        raise ValueError("Dependency Review did not return its license classifications")
    forbidden = _records(license_changes["forbidden"])
    _records(license_changes["unlicensed"])
    if _records(license_changes["unresolved"]):
        raise ValueError("Dependency Review found unresolved licenses")

    packages = _lock_packages(repo / LOCK, LOCK)
    pillow = [package for package in packages if package["normalized_name"] == PACKAGE]
    previous = [
        package
        for package in _lock_packages(base_lock, LOCK)
        if package["normalized_name"] == PACKAGE
    ]
    additions = [
        change
        for change in graph
        if change.get("manifest") == LOCK
        and str(change.get("name")).lower() == PACKAGE
        and change.get("change_type") == "added"
    ]
    # Check the lock as well as the graph so an absent or stale graph cannot
    # turn a Pillow upgrade into an ordinary review with no license findings.
    if not additions and (not pillow or pillow == previous):
        if forbidden:
            raise ValueError("Dependency Review found forbidden licenses")
        return None
    if len(additions) != 1 or len(pillow) != 1:
        raise ValueError("Pillow requires one matching GitHub dependency addition and lock entry")
    change = additions[0]
    if any(change.get(key) != value for key, value in EXPECTED_CHANGE.items()):
        raise ValueError(
            "GitHub dependency addition does not match the reviewed Pillow 13.0.0 identity"
        )
    if forbidden != [change]:
        raise ValueError(
            "Dependency Review found other forbidden licenses or lacks the exact Pillow finding"
        )

    row = _approved_disposition(repo)
    _verify_profile(repo, row, packages, pillow[0], change)
    return DISPOSITION_ID


def main() -> int:
    """Enforce the upstream action outputs passed through the workflow environment."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-lock", type=Path, required=True)
    args = parser.parse_args()
    try:
        changes = json.loads(os.environ["DEPENDENCY_CHANGES"])
        if changes != json.loads(os.environ["VULNERABILITY_DEPENDENCY_CHANGES"]):
            raise ValueError("The vulnerability and license reviews used different dependency data")
        result = enforce(
            Path.cwd(),
            args.base_lock,
            changes,
            json.loads(os.environ["INVALID_LICENSE_CHANGES"]),
        )
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"Dependency license review blocked: {exc}", file=sys.stderr)
        return 1
    if result:
        print(f"Dependency license review accepted exact disposition {result}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
