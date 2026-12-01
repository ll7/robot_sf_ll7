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
(iv)  The receipt is never trusted. The base-owned validator reruns the smoke
      at the merge base and at the head in clean temporary checkouts and
      requires the claimed manifests to equal its own recomputation.

The mode is report-only (``ENFORCING = False``): it never changes merge
admission. Adoption is a separate, independently reviewed base change.
See docs/dev/behaviour_receipt_gate.md.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.machinery
import importlib.metadata
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    from collections.abc import Callable

    Recompute = Callable[[Path, str, str], tuple[dict[str, str], dict[str, str]]]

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
# One deadline for both smokes (measured: about 12-33 s together). It stays well
# below the pr-contract job limit (20 min), so the report path can never time the job out.
SMOKE_BUDGET_SECONDS = 480
# Suffixes under which a file imports as a module without source: bytecode and
# extension modules, for every platform (ABI-tagged names end in one of these too).
COMPILED_MODULE_SUFFIXES = frozenset(
    {".pyc", ".pyo", ".pyd", ".so"}
    | {suffix.lower() for suffix in importlib.machinery.all_suffixes()}
) - {".py", ".pyw"}
SOURCE_MODULE_SUFFIXES = (".py", ".pyw")
# Matches a top-level name in ``import a, b`` and ``from a import b`` statements.
IMPORT_STATEMENT_RE = re.compile(r"^\s*(?:from\s+([A-Za-z_]\w*)|import\s+([^#;\n]+))", re.M)
TEST_ROOT = "tests/"
# Directories that are on sys.path for default-path code regardless of the script run.
IMPORT_ROOTS = frozenset({"", "fast-pysf"})
# The smoke subprocess runs head code; it gets no credentials from the gate's environment.
SMOKE_ENV_KEYS = ("PATH", "HOME", "LANG", "LC_ALL", "TMPDIR", "UV_CACHE_DIR")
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


def _top_level_names() -> frozenset[str]:
    """Return stdlib, builtin and installed top-level module names."""
    names = set(sys.stdlib_module_names) | set(sys.builtin_module_names)
    names.update(importlib.metadata.packages_distributions())
    return frozenset(name.lower() for name in names)


def _main_script_dirs(root: Path, base: str) -> frozenset[str]:
    """Return base directories holding a Python file that can run as ``__main__``."""
    listing = subprocess.run(
        ["git", "grep", "-l", "-z", "-F", "__main__", base, "--", "*.py"],
        cwd=root,
        capture_output=True,
        check=False,
        text=True,
    )
    _require(listing.returncode in (0, 1), "cannot list base __main__ scripts")
    # The smoke script itself runs as __main__ whether or not it has a guard.
    dirs = set(IMPORT_ROOTS) | {_parent(SMOKE_SCRIPT)}
    for entry in filter(None, listing.stdout.split("\0")):
        dirs.add(_parent(entry.split(":", 1)[1]))
    return frozenset(dirs)


def _parent(path: str) -> str:
    parent = PurePosixPath(path).parent.as_posix()
    return "" if parent == "." else parent


def _shadow_reason(
    root: Path, base: str, path: str, main_dirs: frozenset[str], top_level: frozenset[str]
) -> str | None:
    """Refuse new Python files that could take precedence over existing imports."""
    parts = PurePosixPath(path).parts
    # Test modules never load on the default path; they keep the name check below.
    if _parent(path) in main_dirs and not path.startswith(TEST_ROOT):
        return f"new module may shadow imports of a __main__ script beside it: {path}"
    names = [PurePosixPath(path).stem] if parts[-1] != "__init__.py" else []
    names += [
        part
        for depth, part in enumerate(parts[:-1], 1)
        if not _exists_at(root, base, "/".join(parts[:depth]))
    ]
    for name in names:
        if name.lower() in top_level:
            return f"new module name shadows a stdlib or installed module ({name}): {path}"
    for depth in range(1, len(parts)):
        if _exists_at(root, base, "/".join(parts[:depth]) + ".py"):
            return f"new package shadows existing module: {path}"
    if parts[-1] == "__init__.py" and _exists_at(root, base, "/".join(parts[:-1])):
        return f"new __init__.py converts an existing directory: {path}"
    return None


def _pure_addition(root: Path, base: str, head: str, path: str) -> bool:
    numstat = _git(root, "diff", "--numstat", "--no-renames", base, head, "--", path).split()
    return len(numstat) >= 3 and numstat[1] == "0" and numstat[0] not in {"-", "0"}


def _compiled_module(path: str) -> bool:
    name = PurePosixPath(path).name.lower()
    return any(name.endswith(suffix) for suffix in COMPILED_MODULE_SUFFIXES)


def _base_imported_names(root: Path, base: str) -> frozenset[str]:
    """Return top-level module names some base Python file imports, optional ones included."""
    listing = subprocess.run(
        ["git", "grep", "-h", "-E", r"^\s*(from|import)\s+[A-Za-z_]", base, "--", "*.py"],
        cwd=root,
        capture_output=True,
        check=False,
        text=True,
    )
    _require(listing.returncode in (0, 1), "cannot list base imports")
    names: set[str] = set()
    for source, imported in IMPORT_STATEMENT_RE.findall(listing.stdout):
        if source:
            names.add(source)
        for item in imported.split(","):
            head = item.strip().split(" ")[0].split(".")[0]
            if head.isidentifier():
                names.add(head)
    return frozenset(name.lower() for name in names)


def _new_directory_reasons(
    root: Path,
    base: str,
    added: list[str],
    main_dirs: frozenset[str],
    top_level: frozenset[str],
) -> list[str]:
    """Refuse new directories that can import as a (namespace) package over a real name.

    A data-only directory still imports as a namespace package. That can satisfy an
    optional ``import name`` the base guards with ``except ImportError``, so names the
    base imports also count. Only directories whose parent is on ``sys.path`` (the repo
    root, ``fast-pysf/`` or beside a ``__main__`` script) can import by a bare name.
    """
    imported: frozenset[str] | None = None
    reasons = {}
    seen: set[str] = set()
    for path in added:
        parts = PurePosixPath(path).parts
        for depth in range(1, len(parts)):
            directory = "/".join(parts[:depth])
            if directory in seen:
                continue
            seen.add(directory)
            # A directory under a parent off sys.path imports only by a qualified name.
            if _parent(directory) not in main_dirs or _exists_at(root, base, directory):
                continue
            if imported is None:
                imported = _base_imported_names(root, base)
            name = parts[depth - 1].lower()
            if name in top_level or name in imported:
                reasons[directory] = (
                    f"new directory shadows an imported module name ({name}): {path}"
                )
    return list(reasons.values())


def _shadow_violations(
    root: Path, base: str, added_python: list[str], added: list[str]
) -> list[str]:
    """Check every new module and directory: shadowing acts through sys.path, not trigger scope."""
    if not added:
        return []
    main_dirs = _main_script_dirs(root, base)
    top_level = _top_level_names()
    reasons = (_shadow_reason(root, base, path, main_dirs, top_level) for path in added_python)
    module_reasons = [reason for reason in reasons if reason]
    return module_reasons + _new_directory_reasons(root, base, added, main_dirs, top_level)


def _new_file_type_reason(path: str, mode: str) -> str | None:
    """Refuse new files that import as modules without being reviewable source."""
    if mode not in REGULAR_MODES:
        # A symlink or gitlink can alias any module or package directory.
        return f"new non-regular file (symlink or gitlink): {path}"
    if _compiled_module(path):
        return f"new bytecode or extension module may shadow imports: {path}"
    return None


def _trigger_reason(
    root: Path, base: str, head: str, path: str, status: str, same_mode: bool
) -> str | None:
    """Admit only new files of admitted types, or pure additions to a registry file."""
    if status == "A":
        if PurePosixPath(path).suffix.lower() not in ALLOWED_NEW_SUFFIXES:
            return f"new file type not admitted: {path}"
        return None
    if (
        status == "M"
        and path in OPT_IN_REGISTRY_FILES
        and same_mode
        and _pure_addition(root, base, head, path)
    ):
        return None
    return f"existing trigger file changed ({status}): {path}"


def additive_violations(
    root: Path, base: str, head: str, is_trigger: Callable[[str], bool]
) -> list[str]:
    """List every reason the merge-base..head diff is not purely additive."""
    from scripts.ci.behaviour_receipt import DEPENDENCY_FILES, SCOPE_FILE

    raw = _git(root, "diff", "--raw", "-z", "--no-renames", "--no-abbrev", base, head)
    fields = raw.split("\0")
    violations: list[str] = []
    added_python: list[str] = []
    added: list[str] = []
    for meta, path in zip(fields[0::2], fields[1::2], strict=False):
        if not meta:
            continue
        old_mode, new_mode, _old, _new, status = meta.lstrip(":").split()
        if path == SCOPE_FILE or path in DEPENDENCY_FILES:
            violations.append(f"scope inventory or dependency file changed: {path}")
            continue
        if status == "A":
            # Import shadowing acts through sys.path, so these rules ignore trigger scope.
            added.append(path)
            reason = _new_file_type_reason(path, new_mode)
            if reason:
                violations.append(reason)
                continue
            if path.lower().endswith(SOURCE_MODULE_SUFFIXES):
                added_python.append(path)
        if is_trigger(path):
            reason = _trigger_reason(root, base, head, path, status, old_mode == new_mode)
            violations.extend([reason] if reason else [])
    return violations + _shadow_violations(root, base, added_python, added)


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
    header: object,
    root: Path,
    base: str,
    head: str,
    is_trigger: Callable[[str], bool],
    recompute: Recompute | None,
) -> None:
    """Raise ValueError unless the receipt proves additive default-path equivalence.

    The receipt's manifests are claims. They must equal ``recompute(root, base,
    head)``, a base-owned rerun of the smoke; without one the receipt is refused.
    """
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
    # Only an additive head reaches the smoke, so no edited default-path code runs here.
    _require(recompute is not None, "no base-owned recomputation; a receipt is never trusted")
    assert recompute is not None
    base_actual, head_actual = recompute(root, base, head)
    _require(base_outputs == base_actual, "base manifest contradicts the base-owned recomputation")
    _require(head_outputs == head_actual, "head manifest contradicts the base-owned recomputation")


def evaluate(
    body: str,
    root: Path,
    base: str,
    head: str,
    is_trigger: Callable[[str], bool],
    recompute: Recompute | None = None,
) -> dict:
    """Report eligibility without ever authorizing a merge.

    ``recompute`` defaults to :func:`recompute_smokes`; tests may substitute it.
    """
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
        validate_header(
            json.loads(matches[0]), root, base, head, is_trigger, recompute or recompute_smokes
        )
    except Exception as exc:  # noqa: BLE001 - any failure to prove equivalence is a refusal
        report.update(state="refused", reason=f"{type(exc).__name__}: {exc}"[:500])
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


def smoke_environment(checkout: Path) -> dict[str, str]:
    """Return a credential-free environment importing only ``checkout``'s code."""
    env = {key: os.environ[key] for key in SMOKE_ENV_KEYS if key in os.environ}
    env["PYTHONPATH"] = os.pathsep.join((str(checkout), str(checkout / "fast-pysf")))
    env["PYTHONNOUSERSITE"] = "1"
    return env


def run_smoke(checkout: Path, sha: str, out_dir: Path, log: Path, timeout: float) -> dict[str, str]:
    """Run the default-path smoke in ``checkout`` (at ``sha``) and digest its outputs.

    The smoke runs under the gate's own interpreter and locked environment;
    ``PYTHONPATH`` puts the checkout's code ahead of any installed copy.
    """
    command = smoke_command(sha, out_dir)
    with log.open("wb") as handle:
        subprocess.run(
            [sys.executable, *command[1:]],
            cwd=checkout,
            env=smoke_environment(checkout),
            stdout=handle,
            stderr=subprocess.STDOUT,
            check=True,
            timeout=timeout,
        )
    return digest_smoke_outputs(out_dir, checkout)


def recompute_smokes(
    root: Path, base: str, head: str, scratch: Path | None = None
) -> tuple[dict[str, str], dict[str, str]]:
    """Rerun the smoke at ``base`` and ``head`` in clean detached checkouts.

    This is the base-owned recomputation a receipt is compared against. It reads
    committed trees only, so neither the receipt nor the working tree can move it.
    """
    with tempfile.TemporaryDirectory(prefix="default-path-smoke-") as temp:
        scratch = (scratch or Path(temp)).resolve()
        scratch.mkdir(parents=True, exist_ok=True)
        manifests = []
        deadline = time.monotonic() + SMOKE_BUDGET_SECONDS
        for label, sha in (("base", base), ("head", head)):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise subprocess.TimeoutExpired(smoke_command(sha, scratch), SMOKE_BUDGET_SECONDS)
            checkout = scratch / label
            _git(root, "worktree", "add", "--detach", str(checkout), sha)
            try:
                manifests.append(
                    run_smoke(
                        checkout,
                        sha,
                        scratch / f"{label}-out",
                        scratch / f"{label}.log",
                        remaining,
                    )
                )
            finally:
                _git(root, "worktree", "remove", "--force", str(checkout))
    return manifests[0], manifests[1]


def produce(root: Path, base_ref: str, head: str, scratch: Path | None = None) -> dict:
    """Build an equivalence header from fresh detached checkouts of base and head."""
    head = _git(root, "rev-parse", f"{head}^{{commit}}").strip()
    base = _git(root, "merge-base", base_ref, head).strip()
    base_outputs, head_outputs = recompute_smokes(root, base, head, scratch)
    manifests = {"base": base_outputs, "head": head_outputs}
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
    scratch = args.scratch.resolve() if args.scratch else None
    try:
        header = produce(ROOT, args.base_ref, args.head, scratch)
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
        # A smoke that cannot derive the default path at either SHA is a refusal.
        reason = f"default-path smoke failed ({exc}); rerun with --scratch to keep logs"
        print(json.dumps({"state": "refused", "reason": reason[:500]}, sort_keys=True))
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
        lambda _root, _base, _head: (header["base_outputs"], header["head_outputs"]),
    )
    print(json.dumps(report, sort_keys=True), file=sys.stderr)
    if args.command == "produce":
        print(f"<!-- {MARKER}\n{json.dumps(header, indent=1, sort_keys=True)}\n-->")
    return 0 if report["state"] == "eligible" else 1


if __name__ == "__main__":
    raise SystemExit(main())
