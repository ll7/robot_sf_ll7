"""Default-path equivalence receipts for additive opt-in PRs (report-only).

A PR that only *adds* opt-in files under behaviour-gate trigger paths cannot
change what the gate's default path executes unless one of two things happens:
an existing default-path file changes, or the default path discovers the new
file. This module checks both, narrowly:

(i)   ``additive_violations``: the merge-base..head diff may add new regular
      files under trigger paths and may append lines to base-registered
      opt-in registry files. Any other change under a trigger path, the scope
      inventory or a dependency file refuses the mode.
(ii)  The canonical default-path smoke is ``run_empty_world_sweep.py
      --check-only --suite both`` over every arm, every scenario and the gate
      seeds 1001..1030. It derives the exact campaign configs and scenario
      matrices the full gate sweep executes, without simulating. Its outputs
      and every repository file they reference must be byte-identical at merge
      base and head, after replacing the checkout and output roots with fixed
      placeholders.
(iii) The receipt binds the merge-base SHA, the head SHA and both output
      manifests with their canonical aggregate digests.

The mode is report-only (``ENFORCING = False``): it never changes merge
admission. Adoption is a separate, independently reviewed base change.
See docs/dev/behaviour_receipt_gate.md.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    from collections.abc import Callable

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SCHEMA_VERSION = "behaviour-default-path-equivalence.v1"
MARKER = "behaviour-default-path-equivalence:v1"
MARKER_RE = re.compile(r"<!--\s*behaviour-default-path-equivalence:v1\s*\n(.*?)-->", re.DOTALL)

# Base-owned adoption switch. While False, reports never change merge admission.
ENFORCING = False

# Base-owned registry files that may gain lines (never lose or change them).
# Empty: today only new files qualify. Adding a path is a gate-policy change.
OPT_IN_REGISTRY_FILES: frozenset[str] = frozenset()

ALLOWED_NEW_SUFFIXES = frozenset({".py", ".yaml", ".yml", ".json", ".svg", ".csv", ".txt"})
REGULAR_MODES = frozenset({"100644", "100755"})
SMOKE_SCRIPT = "scripts/validation/run_empty_world_sweep.py"
SMOKE_SEEDS = tuple(range(1001, 1031))
SMOKE_IDENTITY = {
    "script": SMOKE_SCRIPT,
    "mode": "check-only",
    "suite": "both",
    "arms": "all",
    "scenarios": "all",
    "seeds": list(SMOKE_SEEDS),
    "normalization": "default-path-smoke-digest.v1",
}
REQUIRED_OUTPUTS = (
    "out:campaign_main_empty_world.yaml",
    "out:scenarios_main_empty_world.yaml",
    "out:campaign_width_empty_world.yaml",
    "out:scenarios_width_empty_world.yaml",
)
HEADER_KEYS = frozenset(
    {
        "schema_version",
        "base_sha",
        "head_sha",
        "smoke",
        "base_outputs",
        "base_outputs_sha256",
        "head_outputs",
        "head_outputs_sha256",
    }
)
MAX_MANIFEST_ENTRIES = 2048
REPO_PLACEHOLDER = "<repo>"
OUT_PLACEHOLDER = "<smoke-out>"


def _require(condition: bool, reason: str) -> None:
    if not condition:
        raise ValueError(reason)


def _hex(value: object, length: int) -> bool:
    return isinstance(value, str) and re.fullmatch(rf"[0-9a-f]{{{length}}}", value) is not None


def _git(root: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=root, capture_output=True, check=True, text=True
    ).stdout


def manifest_digest(manifest: dict) -> str:
    """Return SHA-256 of the canonical JSON manifest (sorted keys, compact)."""
    return hashlib.sha256(
        json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _exists_at(root: Path, sha: str, path: str) -> bool:
    return (
        subprocess.run(
            ["git", "cat-file", "-e", f"{sha}:{path}"], cwd=root, capture_output=True, check=False
        ).returncode
        == 0
    )


def _shadow_reason(root: Path, base: str, path: str) -> str | None:
    """Refuse new Python files that could take precedence over existing imports."""
    parts = PurePosixPath(path).parts
    for depth in range(1, len(parts)):
        if _exists_at(root, base, "/".join(parts[:depth]) + ".py"):
            return f"new package shadows existing module: {path}"
    if parts[-1] == "__init__.py" and _exists_at(root, base, "/".join(parts[:-1])):
        return f"new __init__.py converts an existing directory: {path}"
    return None


def _pure_addition(root: Path, base: str, head: str, path: str) -> bool:
    numstat = _git(root, "diff", "--numstat", "--no-renames", base, head, "--", path).split()
    return len(numstat) >= 3 and numstat[1] == "0" and numstat[0] not in {"-", "0"}


def additive_violations(
    root: Path, base: str, head: str, is_trigger: Callable[[str], bool]
) -> list[str]:
    """List every reason the merge-base..head diff is not purely additive."""
    from scripts.ci.behaviour_receipt import DEPENDENCY_FILES, SCOPE_FILE

    raw = _git(root, "diff", "--raw", "-z", "--no-renames", "--no-abbrev", base, head)
    fields = raw.split("\0")
    violations: list[str] = []
    for meta, path in zip(fields[0::2], fields[1::2], strict=False):
        if not meta:
            continue
        old_mode, new_mode, _old, _new, status = meta.lstrip(":").split()
        if path == SCOPE_FILE or path in DEPENDENCY_FILES:
            violations.append(f"scope inventory or dependency file changed: {path}")
            continue
        if not is_trigger(path):
            continue
        if status == "A":
            if new_mode not in REGULAR_MODES:
                violations.append(f"new non-regular file under a trigger path: {path}")
            elif PurePosixPath(path).suffix.lower() not in ALLOWED_NEW_SUFFIXES:
                violations.append(f"new file type not admitted: {path}")
            elif path.endswith(".py") and (reason := _shadow_reason(root, base, path)):
                violations.append(reason)
        elif (
            status == "M"
            and path in OPT_IN_REGISTRY_FILES
            and old_mode == new_mode
            and _pure_addition(root, base, head, path)
        ):
            continue
        else:
            violations.append(f"existing trigger file changed ({status}): {path}")
    return violations


def _check_manifest(manifest: object, label: str) -> dict:
    _require(isinstance(manifest, dict) and bool(manifest), f"{label} manifest is empty")
    assert isinstance(manifest, dict)
    _require(len(manifest) <= MAX_MANIFEST_ENTRIES, f"{label} manifest is too large")
    _require(
        all(
            isinstance(key, str) and key.startswith(("out:", "ref:")) and _hex(value, 64)
            for key, value in manifest.items()
        ),
        f"{label} manifest has malformed entries",
    )
    _require(set(REQUIRED_OUTPUTS) <= set(manifest), f"{label} manifest omits smoke outputs")
    return manifest


def validate_header(
    header: object, root: Path, base: str, head: str, is_trigger: Callable[[str], bool]
) -> None:
    """Raise ValueError unless the receipt proves additive default-path equivalence."""
    _require(isinstance(header, dict), "equivalence receipt must be a JSON object")
    fields = cast("dict[str, object]", header)
    _require(set(fields) == HEADER_KEYS, "equivalence receipt fields are not exact")
    _require(fields["schema_version"] == SCHEMA_VERSION, "unknown equivalence schema")
    _require(_hex(fields["base_sha"], 40) and _hex(fields["head_sha"], 40), "invalid SHA")
    _require(fields["head_sha"] == head, "equivalence receipt head is stale")
    _require(fields["base_sha"] == base, "equivalence receipt is not bound to the merge base")
    _require(fields["smoke"] == SMOKE_IDENTITY, "smoke is not the gate's default path")
    base_outputs = _check_manifest(fields["base_outputs"], "base")
    head_outputs = _check_manifest(fields["head_outputs"], "head")
    _require(
        fields["base_outputs_sha256"] == manifest_digest(base_outputs),
        "base output digest contradicts its manifest",
    )
    _require(
        fields["head_outputs_sha256"] == manifest_digest(head_outputs),
        "head output digest contradicts its manifest",
    )
    _require(base_outputs == head_outputs, "default-path smoke outputs differ at base and head")
    violations = additive_violations(root, base, head, is_trigger)
    _require(not violations, "PR is not additive: " + "; ".join(violations[:5]))


def evaluate(
    body: str, root: Path, base: str, head: str, is_trigger: Callable[[str], bool]
) -> dict:
    """Report eligibility without ever authorizing a merge."""
    report = {
        "mode": "enforcing" if ENFORCING else "report-only",
        "state": "absent",
        "merge_authorized": False,
    }
    matches = MARKER_RE.findall(body or "")
    if not matches:
        return report
    try:
        _require(len(matches) == 1, "equivalence receipt duplicated")
        validate_header(json.loads(matches[0]), root, base, head, is_trigger)
    except (ValueError, TypeError, KeyError, subprocess.SubprocessError, OSError) as exc:
        report.update(state="refused", reason=str(exc)[:500])
        return report
    report["state"] = "eligible"
    return report


# --- producer -----------------------------------------------------------------


def smoke_command(sha: str, out_dir: Path) -> list[str]:
    """Return the canonical default-path smoke invocation (run inside the checkout)."""
    return [
        "python",
        SMOKE_SCRIPT,
        "--check-only",
        "--head-sha",
        sha,
        "--suite",
        "both",
        "--seeds",
        *(str(seed) for seed in SMOKE_SEEDS),
        "--output-dir",
        str(out_dir),
    ]


def _normalize(raw: bytes, out_dir: Path, repo_root: Path) -> bytes:
    text = raw.decode("utf-8")
    pairs = sorted(
        ((str(out_dir.resolve()), OUT_PLACEHOLDER), (str(repo_root.resolve()), REPO_PLACEHOLDER)),
        key=lambda pair: -len(pair[0]),
    )
    for old, new in pairs:
        text = text.replace(old, new)
    return text.encode("utf-8")


def _strings(value: object):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for key, item in value.items():
            yield from _strings(key)
            yield from _strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from _strings(item)


def _repo_reference(value: str, repo_root: Path, anchor: Path) -> str | None:
    if not value or len(value) > 512 or "\n" in value or "\0" in value:
        return None
    if value.startswith(REPO_PLACEHOLDER + "/"):
        candidates = [repo_root / value[len(REPO_PLACEHOLDER) + 1 :]]
    elif value.startswith("/") or value.startswith(OUT_PLACEHOLDER):
        return None
    else:
        candidates = [repo_root / value, anchor / value]
    root = repo_root.resolve()
    for candidate in candidates:
        try:
            resolved = candidate.resolve()
            if resolved.is_file() and resolved.is_relative_to(root):
                return resolved.relative_to(root).as_posix()
        except (OSError, ValueError):
            continue
    return None


def digest_smoke_outputs(out_dir: Path, repo_root: Path) -> dict[str, str]:
    """Digest normalized smoke outputs plus the closure of repository files they name."""
    import yaml

    manifest: dict[str, str] = {}
    pending: list[tuple[object, Path]] = []
    for file in sorted(p for p in out_dir.rglob("*") if p.is_file()):
        data = _normalize(file.read_bytes(), out_dir, repo_root)
        manifest[f"out:{file.relative_to(out_dir).as_posix()}"] = hashlib.sha256(data).hexdigest()
        pending.append((yaml.safe_load(data), repo_root))
    seen: set[str] = set()
    while pending:
        document, anchor = pending.pop()
        for value in _strings(document):
            rel = _repo_reference(value, repo_root, anchor)
            if rel is None or rel in seen:
                continue
            seen.add(rel)
            raw = (repo_root / rel).read_bytes()
            manifest[f"ref:{rel}"] = hashlib.sha256(raw).hexdigest()
            if rel.endswith((".yaml", ".yml", ".json")):
                try:
                    pending.append((yaml.safe_load(raw), (repo_root / rel).parent))
                except yaml.YAMLError:
                    continue
    return manifest


def run_smoke(checkout: Path, sha: str, out_dir: Path, log: Path) -> dict[str, str]:
    """Run the default-path smoke in ``checkout`` (at ``sha``) and digest its outputs."""
    with log.open("wb") as handle:
        subprocess.run(
            ["uv", "run", "--frozen", *smoke_command(sha, out_dir)],
            cwd=checkout,
            stdout=handle,
            stderr=subprocess.STDOUT,
            check=True,
        )
    return digest_smoke_outputs(out_dir, checkout)


def produce(root: Path, base_ref: str, head: str, scratch: Path) -> dict:
    """Build an equivalence header from fresh detached checkouts of base and head."""
    head = _git(root, "rev-parse", f"{head}^{{commit}}").strip()
    base = _git(root, "merge-base", base_ref, head).strip()
    manifests = {}
    for label, sha in (("base", base), ("head", head)):
        checkout = scratch / label
        _git(root, "worktree", "add", "--detach", str(checkout), sha)
        try:
            manifests[label] = run_smoke(
                checkout, sha, scratch / f"{label}-out", scratch / f"{label}.log"
            )
        finally:
            _git(root, "worktree", "remove", "--force", str(checkout))
    return {
        "schema_version": SCHEMA_VERSION,
        "base_sha": base,
        "head_sha": head,
        "smoke": SMOKE_IDENTITY,
        "base_outputs": manifests["base"],
        "base_outputs_sha256": manifest_digest(manifests["base"]),
        "head_outputs": manifests["head"],
        "head_outputs_sha256": manifest_digest(manifests["head"]),
    }


def main(argv: list[str] | None = None) -> int:
    """Produce a receipt (``produce``) or recompute and compare one (``verify``)."""
    from scripts.ci.behaviour_receipt import is_trigger_path

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("produce", "verify"))
    parser.add_argument("--base-ref", default="origin/main")
    parser.add_argument("--head", default="HEAD")
    parser.add_argument("--body-file", type=Path, help="PR body holding the receipt (verify)")
    parser.add_argument("--scratch", type=Path, help="Empty scratch directory (default: temp)")
    args = parser.parse_args(argv)
    with tempfile.TemporaryDirectory(prefix="default-path-smoke-") as temp:
        scratch = args.scratch or Path(temp)
        try:
            header = produce(ROOT, args.base_ref, args.head, scratch)
        except subprocess.CalledProcessError as exc:
            # A smoke that cannot derive the default path at either SHA is a refusal.
            reason = f"default-path smoke failed (exit {exc.returncode}); rerun with --scratch to keep logs"
            print(json.dumps({"state": "refused", "reason": reason}, sort_keys=True))
            return 1
    if args.command == "verify":
        body = args.body_file.read_text() if args.body_file else ""
        matches = MARKER_RE.findall(body)
        claimed = json.loads(matches[0]) if len(matches) == 1 else None
        same = claimed == header
        print(json.dumps({"recomputed_matches_receipt": same}, sort_keys=True))
        if not same:
            return 1
    report = evaluate(
        f"<!-- {MARKER}\n{json.dumps(header, indent=1, sort_keys=True)}\n-->",
        ROOT,
        header["base_sha"],
        header["head_sha"],
        is_trigger_path,
    )
    print(json.dumps(report, sort_keys=True), file=sys.stderr)
    if args.command == "produce":
        print(f"<!-- {MARKER}\n{json.dumps(header, indent=1, sort_keys=True)}\n-->")
    return 0 if report["state"] == "eligible" else 1


if __name__ == "__main__":
    raise SystemExit(main())
