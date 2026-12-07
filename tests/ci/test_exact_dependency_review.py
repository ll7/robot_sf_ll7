"""Controls for the hosted dependency review's exact license disposition."""

from __future__ import annotations

import json
import shutil
import tempfile
import unittest
from pathlib import Path

from scripts.tools.check_hosted_dependency_review import enforce

ROOT = Path(__file__).resolve().parents[2]
LOCK = Path("fast-pysf/uv.lock")
POLICY = Path("scripts/validation/dependency_license_policy.v1.json")
PROFILES = Path("scripts/validation/dependency_license_profiles.v1.json")
EVIDENCE = Path("docs/context/evidence/pillow_13.0.0_surface_disposition_2026-12-04.md")
ADDITION = {
    "change_type": "added",
    "ecosystem": "pip",
    "manifest": "fast-pysf/uv.lock",
    "name": "pillow",
    "package_url": "pkg:pypi/pillow@13.0.0",
    "version": "13.0.0",
    "license": "MIT-CMU",
}


class ExactDependencyReviewTests(unittest.TestCase):
    """Use the checked-in disposition, profile and lock with action-shaped results."""

    def setUp(self) -> None:
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.repo = Path(scratch.name)
        for path in (LOCK, POLICY, PROFILES, EVIDENCE, Path("fast-pysf/pyproject.toml")):
            target = self.repo / path
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / path, target)
        self.lock = (self.repo / LOCK).read_text(encoding="utf-8")
        self.base = self.repo / "base.lock"
        self.base.write_text(
            self.lock.replace(
                'name = "pillow"\nversion = "13.0.0"', 'name = "pillow"\nversion = "11.2.1"'
            ),
            encoding="utf-8",
        )

    def check(
        self,
        changes: list[dict[str, str]],
        forbidden: list[dict[str, str]],
    ) -> str | None:
        return enforce(
            self.repo,
            self.base,
            changes,
            {"forbidden": forbidden, "unresolved": [], "unlicensed": []},
        )

    def test_accepts_the_exact_reviewed_release(self) -> None:
        self.assertEqual(self.check([ADDITION], [ADDITION]), "pillow-13-0-0-external-install")

    def test_rejects_a_different_pillow_version(self) -> None:
        other = ADDITION | {"version": "12.3.0", "package_url": "pkg:pypi/pillow@12.3.0"}
        (self.repo / LOCK).write_text(
            self.lock.replace(
                'name = "pillow"\nversion = "13.0.0"', 'name = "pillow"\nversion = "12.3.0"'
            ),
            encoding="utf-8",
        )
        with self.assertRaisesRegex(
            ValueError, "does not match the reviewed Pillow 13.0.0 identity"
        ):
            self.check([other], [other])

    def test_rejects_absent_or_ambiguous_graph_evidence(self) -> None:
        for changes in ([], [ADDITION, ADDITION]):
            with (
                self.subTest(changes=len(changes)),
                self.assertRaisesRegex(
                    ValueError, "requires one matching GitHub dependency addition"
                ),
            ):
                self.check(changes, changes)

    def test_rejects_missing_ambiguous_or_modified_disposition(self) -> None:
        path = self.repo / POLICY
        policy = json.loads(path.read_text(encoding="utf-8"))
        row = next(
            item
            for item in policy["package_dispositions"]
            if item["id"] == "pillow-13-0-0-external-install"
        )
        remainder = [item for item in policy["package_dispositions"] if item != row]
        mixed_case_duplicate = row | {
            "id": "pillow-13-0-0-mixed-case-duplicate",
            "package": "Pillow",
            "source": row["source"] | {"metadata_url": "https://pypi.org/pypi/Pillow/13.0.0/json"},
        }
        for rows, reason in (
            ([], "requires one matching package disposition"),
            ([row, row], "requires one matching package disposition"),
            ([row, mixed_case_duplicate], "requires one matching package disposition"),
            (
                [row | {"allowed_distribution_modes": ["bundled_source"]}],
                "differs from the approved disposition",
            ),
        ):
            with (
                self.subTest(packages=[item["package"] for item in rows], reason=reason),
                self.assertRaisesRegex(ValueError, reason),
            ):
                path.write_text(
                    json.dumps(policy | {"package_dispositions": remainder + rows}),
                    encoding="utf-8",
                )
                self.check([ADDITION], [ADDITION])

    def test_rejects_changed_archive_hash(self) -> None:
        approved = "cdcd1ba258178f7356d74170c9a81ba4eab6a5d55748bc402a5a2a6fe6be3510"
        (self.repo / LOCK).write_text(self.lock.replace(approved, "f" * 64), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "missing exact artifact"):
            self.check([ADDITION], [ADDITION])

    def test_rejects_a_different_distribution_surface(self) -> None:
        path = self.repo / PROFILES
        profiles = json.loads(path.read_text(encoding="utf-8"))
        next(profile for profile in profiles["profiles"] if profile["id"] == "fast-pysf")[
            "distribution_mode"
        ] = "bundled_source"
        path.write_text(json.dumps(profiles), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "distribution mode bundled_source is not allowed"):
            self.check([ADDITION], [ADDITION])

    def test_blocks_other_forbidden_licenses_even_with_the_approved_release(self) -> None:
        other = ADDITION | {"manifest": "uv.lock"}
        with self.assertRaisesRegex(ValueError, "Dependency Review found other forbidden licenses"):
            self.check([ADDITION, other], [ADDITION, other])

    def test_preserves_an_unrelated_passing_review(self) -> None:
        self.base.write_text(self.lock, encoding="utf-8")
        self.assertIsNone(self.check([], []))
