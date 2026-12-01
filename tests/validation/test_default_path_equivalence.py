"""Default-path equivalence receipts for additive opt-in PRs (#10000, #10524).

The first test pins today's behaviour: a PR that only adds new opt-in files under
trigger paths still needs a full v2 receipt. The remaining tests specify the
narrow, report-only equivalence mode and its mutation refusals.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from scripts.ci import behaviour_receipt as gate
from scripts.ci import default_path_equivalence as equivalence

NEW_SCENARIO = "configs/scenarios/single/issue_10520_passable_doorway_dev_v1.yaml"
NEW_PROOF = "configs/benchmarks/issue_10520_passable_doorway_proof_v1.yaml"
EXISTING_SCENARIO = "configs/scenarios/single/existing_v1.yaml"
EXISTING_PLANNER = "robot_sf/planner/existing.py"


def _git(root: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=root, text=True, capture_output=True, check=True
    ).stdout.strip()


def _write(root: Path, path: str, text: str) -> None:
    target = root / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text)


@pytest.fixture
def repo(tmp_path):
    """A merge base carrying existing trigger files; returns (root, base_sha)."""
    root = tmp_path / "repo"
    root.mkdir()
    _git(root, "init", "-b", "main")
    _git(root, "config", "user.name", "Test")
    _git(root, "config", "user.email", "test@example.invalid")
    _write(root, EXISTING_SCENARIO, "name: existing\nmap_file: maps/a.svg\n")
    _write(root, EXISTING_PLANNER, "VALUE = 1\n")
    _write(root, "robot_sf/planner/shadowed.py", "VALUE = 2\n")
    _write(root, "uv.lock", "version = 1\n")
    _write(root, "docs/notes.md", "notes\n")
    _git(root, "add", "-A")
    _git(root, "commit", "-m", "base")
    return root, _git(root, "rev-parse", "HEAD")


def _commit(root: Path, message: str = "head") -> str:
    _git(root, "add", "-A")
    _git(root, "commit", "-m", message)
    return _git(root, "rev-parse", "HEAD")


def _additive_head(root: Path) -> str:
    _write(root, NEW_SCENARIO, "name: passable_doorway\n")
    _write(root, NEW_PROOF, "scenario: passable_doorway\n")
    _write(root, "scripts/validation/run_issue_10520_passable_doorway.py", "print(1)\n")
    _write(root, "docs/notes.md", "notes, edited outside trigger paths\n")
    return _commit(root)


OUTPUTS = {name: f"{index:064x}" for index, name in enumerate(equivalence.REQUIRED_OUTPUTS, 1)}


def _header(base: str, head: str, base_outputs=None, head_outputs=None) -> dict:
    base_outputs = dict(OUTPUTS if base_outputs is None else base_outputs)
    head_outputs = dict(OUTPUTS if head_outputs is None else head_outputs)
    return {
        "schema_version": equivalence.SCHEMA_VERSION,
        "base_sha": base,
        "head_sha": head,
        "smoke": equivalence.SMOKE_IDENTITY,
        "base_outputs": base_outputs,
        "base_outputs_sha256": equivalence.manifest_digest(base_outputs),
        "head_outputs": head_outputs,
        "head_outputs_sha256": equivalence.manifest_digest(head_outputs),
    }


def _body(header: dict) -> str:
    return f"<!-- {equivalence.MARKER}\n{json.dumps(header)}\n-->"


def _validate(root: Path, header: dict, base: str, head: str) -> None:
    equivalence.validate_header(header, root, base, head, gate.is_trigger_path)


# --- today's gate --------------------------------------------------------------


def test_todays_gate_rejects_a_pure_addition_pr():
    """Only new opt-in files under trigger paths, yet the full v2 receipt is demanded."""
    blockers = gate.check_receipt("", [NEW_SCENARIO, NEW_PROOF], "ll7/robot_sf_ll7")
    assert blockers and "behaviour receipt missing" in blockers[0]


def test_report_only_equivalence_never_changes_admission(monkeypatch, repo):
    """While report-only, a valid equivalence receipt does not satisfy the gate."""
    root, base = repo
    head = _additive_head(root)
    monkeypatch.setattr(gate, "ROOT", root)
    monkeypatch.setenv("BEHAVIOUR_PR_HEAD_SHA", head)
    assert equivalence.ENFORCING is False
    body = _body(_header(base, head))
    report = equivalence.evaluate(body, root, base, head, gate.is_trigger_path)
    assert report["state"] == "eligible" and report["merge_authorized"] is False
    assert gate.check_receipt(body, [NEW_SCENARIO, NEW_PROOF], "ll7/robot_sf_ll7", base)


# --- eligibility (i): additive diff only ----------------------------------------


def test_pure_addition_is_eligible(repo):
    root, base = repo
    head = _additive_head(root)
    assert equivalence.additive_violations(root, base, head, gate.is_trigger_path) == []
    _validate(root, _header(base, head), base, head)


@pytest.mark.parametrize(
    "mutation",
    [
        "edit_existing_trigger_file",
        "append_to_existing_trigger_file",
        "delete_existing_trigger_file",
        "rename_existing_trigger_file",
        "dependency_file",
        "scope_inventory",
        "new_symlink",
        "new_extension_module",
        "shadow_existing_module",
    ],
)
def test_mutations_of_existing_default_path_are_refused(repo, mutation):
    root, base = repo
    _write(root, NEW_SCENARIO, "name: passable_doorway\n")
    if mutation == "edit_existing_trigger_file":
        _write(root, EXISTING_SCENARIO, "name: existing\nmap_file: maps/b.svg\n")
    elif mutation == "append_to_existing_trigger_file":
        # Pure line additions are still edits unless the base registers the file.
        _write(root, EXISTING_PLANNER, "VALUE = 1\nVALUE = 3\n")
    elif mutation == "delete_existing_trigger_file":
        (root / EXISTING_SCENARIO).unlink()
    elif mutation == "rename_existing_trigger_file":
        (root / EXISTING_SCENARIO).rename(root / "configs/scenarios/single/renamed_v1.yaml")
    elif mutation == "dependency_file":
        _write(root, "uv.lock", "version = 2\n")
    elif mutation == "scope_inventory":
        _write(root, gate.SCOPE_FILE, "{}\n")
    elif mutation == "new_symlink":
        (root / "configs/scenarios/single/link_v1.yaml").symlink_to("existing_v1.yaml")
    elif mutation == "new_extension_module":
        _write(root, "robot_sf/planner/existing.cpython-312-x86_64-linux-gnu.so", "elf\n")
    elif mutation == "shadow_existing_module":
        _write(root, "robot_sf/planner/shadowed/__init__.py", "VALUE = 9\n")
    head = _commit(root)
    violations = equivalence.additive_violations(root, base, head, gate.is_trigger_path)
    assert violations, mutation
    with pytest.raises(ValueError, match="additive"):
        _validate(root, _header(base, head), base, head)


def test_registered_opt_in_file_may_only_gain_lines(monkeypatch, repo):
    """The base-owned registry allowlist admits pure additions, never edits."""
    root, base = repo
    monkeypatch.setattr(equivalence, "OPT_IN_REGISTRY_FILES", frozenset({EXISTING_SCENARIO}))
    _write(root, EXISTING_SCENARIO, "name: existing\nmap_file: maps/a.svg\nextra: 1\n")
    head = _commit(root, "register")
    assert equivalence.additive_violations(root, base, head, gate.is_trigger_path) == []
    _write(root, EXISTING_SCENARIO, "name: changed\nmap_file: maps/a.svg\nextra: 1\n")
    edited = _commit(root, "edit registry")
    assert equivalence.additive_violations(root, base, edited, gate.is_trigger_path)


# --- receipt binding (ii) and (iii) ----------------------------------------------


@pytest.mark.parametrize(
    "fault",
    [
        "head_output_differs",
        "missing_required_output",
        "base_aggregate_mismatch",
        "head_aggregate_mismatch",
        "stale_head",
        "wrong_base",
        "smoke_identity",
        "malformed_digest",
        "extra_field",
    ],
)
def test_mismatched_or_unbound_digests_are_refused(repo, fault):
    root, base = repo
    head = _additive_head(root)
    header = _header(base, head)
    if fault == "head_output_differs":
        changed = dict(OUTPUTS)
        changed[equivalence.REQUIRED_OUTPUTS[0]] = "f" * 64
        header = _header(base, head, head_outputs=changed)
    elif fault == "missing_required_output":
        partial = dict(OUTPUTS)
        partial.pop(equivalence.REQUIRED_OUTPUTS[-1])
        header = _header(base, head, base_outputs=partial, head_outputs=partial)
    elif fault == "base_aggregate_mismatch":
        header["base_outputs_sha256"] = "e" * 64
    elif fault == "head_aggregate_mismatch":
        header["head_outputs_sha256"] = "e" * 64
    elif fault == "stale_head":
        header["head_sha"] = base
    elif fault == "wrong_base":
        header["base_sha"] = "d" * 40
    elif fault == "smoke_identity":
        header["smoke"] = {**header["smoke"], "seeds": [1001, 1002]}
    elif fault == "malformed_digest":
        header["base_outputs"][equivalence.REQUIRED_OUTPUTS[0]] = "XYZ"
        header["head_outputs"][equivalence.REQUIRED_OUTPUTS[0]] = "XYZ"
        header["base_outputs_sha256"] = equivalence.manifest_digest(header["base_outputs"])
        header["head_outputs_sha256"] = equivalence.manifest_digest(header["head_outputs"])
    elif fault == "extra_field":
        header["verdict"] = "accepted"
    with pytest.raises(ValueError):
        _validate(root, header, base, head)


def test_evaluate_reports_absent_duplicate_and_refused(repo):
    root, base = repo
    head = _additive_head(root)
    absent = equivalence.evaluate("", root, base, head, gate.is_trigger_path)
    assert absent["state"] == "absent"
    good = _body(_header(base, head))
    duplicate = equivalence.evaluate(good + good, root, base, head, gate.is_trigger_path)
    assert duplicate["state"] == "refused"
    bad = _body({**_header(base, head), "head_sha": base})
    refused = equivalence.evaluate(bad, root, base, head, gate.is_trigger_path)
    assert refused["state"] == "refused" and refused["reason"]
    for report in (absent, duplicate, refused):
        assert report["mode"] == "report-only" and report["merge_authorized"] is False


# --- enforcing mode (disabled until separately adopted) ---------------------------


def test_enforcing_mode_admits_only_equivalent_additive_prs(monkeypatch, repo):
    root, base = repo
    head = _additive_head(root)
    monkeypatch.setattr(equivalence, "ENFORCING", True)
    monkeypatch.setattr(gate, "ROOT", root)
    monkeypatch.setenv("BEHAVIOUR_PR_HEAD_SHA", head)
    changed = [NEW_SCENARIO, NEW_PROOF]
    assert gate.check_receipt(_body(_header(base, head)), changed, "ll7/robot_sf_ll7", base) == []
    differs = dict(OUTPUTS)
    differs[equivalence.REQUIRED_OUTPUTS[1]] = "f" * 64
    body = _body(_header(base, head, head_outputs=differs))
    assert gate.check_receipt(body, changed, "ll7/robot_sf_ll7", base)
    _write(root, EXISTING_SCENARIO, "name: edited\n")
    edited = _commit(root, "edit")
    monkeypatch.setenv("BEHAVIOUR_PR_HEAD_SHA", edited)
    body = _body(_header(base, edited))
    assert gate.check_receipt(body, [*changed, EXISTING_SCENARIO], "ll7/robot_sf_ll7", base)


# --- the smoke and its normalization ----------------------------------------------


def test_smoke_digests_are_path_independent_and_bind_referenced_files(tmp_path, repo):
    root, _ = repo
    _write(root, "maps/a.svg", "<svg/>\n")
    _write(root, "configs/algos/goal.yaml", "speed: 1.0\n")
    manifests = []
    for out in (tmp_path / "out_one", tmp_path / "out_two"):
        out.mkdir()
        for name in equivalence.REQUIRED_OUTPUTS:
            (out / name).write_text(
                f"scenario_matrix: {out}/scenarios.yaml\n"
                f"map_file: {root}/maps/a.svg\n"
                "algo_config: configs/algos/goal.yaml\n"
            )
        manifests.append(equivalence.digest_smoke_outputs(out, root))
    assert manifests[0] == manifests[1]
    assert "ref:maps/a.svg" in manifests[0] and "ref:configs/algos/goal.yaml" in manifests[0]
    _write(root, "maps/a.svg", "<svg>changed</svg>\n")
    assert equivalence.digest_smoke_outputs(tmp_path / "out_one", root) != manifests[0]


def test_smoke_command_is_the_gate_default_path():
    command = equivalence.smoke_command("a" * 40, Path("/scratch/out"))
    assert command[:2] == ["python", "scripts/validation/run_empty_world_sweep.py"]
    assert "--check-only" in command and "--arms" not in command and "--scenarios" not in command
    suite = command[command.index("--suite") + 1]
    seeds = command[command.index("--seeds") + 1 : command.index("--output-dir")]
    assert suite == "both" and [int(s) for s in seeds] == list(range(1001, 1031))


def test_report_failure_never_raises_into_the_gate(monkeypatch, repo):
    """An unresolvable base ref is reported, not raised, so admission is unchanged."""
    root, _ = repo
    head = _additive_head(root)
    monkeypatch.setattr(gate, "ROOT", root)
    report = gate.report_equivalence(_body(_header("d" * 40, head)), "no-such-ref", head)
    assert report["state"] == "refused" and report["merge_authorized"] is False
