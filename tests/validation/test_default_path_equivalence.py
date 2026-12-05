"""Default-path equivalence receipt admission and refusal for additive opt-in PRs."""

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
TRAINING_SCRIPT = "scripts/training/train_existing.py"
# PR #10524's exact layout: two configs, a script beside the smoke and a test module.
# J1: a runner in scripts/validation/ is refused; the same runner under tests/ is admitted.
NEW_SCRIPT = "scripts/validation/run_issue_10520_passable_doorway.py"
NEW_TEST_RUNNER = "tests/validation/run_issue_10520_passable_doorway.py"
NEW_TEST = "tests/validation/test_issue_10520_passable_doorway.py"
PR_10524_FILES = (NEW_SCENARIO, NEW_PROOF, NEW_SCRIPT, NEW_TEST)

# A stand-in for the canonical smoke: it writes the four required outputs. They
# name a map and every config in a discovery directory, so a discovered new file changes them.
TOY_SMOKE = """import pathlib
import sys

DISCOVERED_DIR = "configs/scenarios/default"
out = pathlib.Path(sys.argv[sys.argv.index("--output-dir") + 1])
out.mkdir(parents=True, exist_ok=True)
found = sorted(p.as_posix() for p in pathlib.Path(DISCOVERED_DIR).glob("*.yaml"))
for name in (
    "campaign_main_empty_world.yaml",
    "scenarios_main_empty_world.yaml",
    "campaign_width_empty_world.yaml",
    "scenarios_width_empty_world.yaml",
):
    (out / name).write_text("map_file: maps/a.svg\\nscenarios: " + repr(found) + "\\n")
"""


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
    _write(root, "maps/a.svg", "<svg/>\n")
    _write(root, equivalence.SMOKE_SCRIPT, TOY_SMOKE)
    _write(root, TRAINING_SCRIPT, 'import yaml\n\nif __name__ == "__main__":\n    pass\n')
    _git(root, "add", "-A")
    _git(root, "commit", "-m", "base")
    return root, _git(root, "rev-parse", "HEAD")


def _commit(root: Path, message: str = "head") -> str:
    _git(root, "add", "-A")
    _git(root, "commit", "-m", message)
    return _git(root, "rev-parse", "HEAD")


def _additive_head(root: Path, runner: str = NEW_TEST_RUNNER) -> str:
    _write(root, NEW_SCENARIO, "name: passable_doorway\n")
    _write(root, NEW_PROOF, "scenario: passable_doorway\n")
    _write(root, runner, 'if __name__ == "__main__":\n    print(1)\n')
    _write(root, NEW_TEST, "def test_doorway():\n    assert True\n")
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


def _trusted(base_outputs=None, head_outputs=None):
    """Stand-in for the base-owned recomputation (the smoke itself is tested below)."""
    result = (dict(base_outputs or OUTPUTS), dict(head_outputs or OUTPUTS))
    return lambda _root, _base, _head: result


def _validate(root: Path, header: dict, base: str, head: str, recompute=None) -> None:
    equivalence.validate_header(
        header, root, base, head, gate.is_trigger_path, recompute or _trusted()
    )


# --- missing receipt and report-only compatibility -----------------------------


def test_additive_pr_without_a_receipt_is_refused():
    """A trigger-path addition must carry a receipt."""
    blockers = gate.check_receipt("", [NEW_SCENARIO, NEW_PROOF], "ll7/robot_sf_ll7")
    assert blockers and "behaviour receipt missing" in blockers[0]


def test_report_only_equivalence_never_changes_admission(monkeypatch, repo, tmp_path):
    """While report-only, a valid equivalence receipt does not satisfy the gate."""
    root, base = repo
    head = _additive_head(root)
    monkeypatch.setattr(gate, "ROOT", root)
    monkeypatch.setenv("BEHAVIOUR_PR_HEAD_SHA", head)
    monkeypatch.setattr(equivalence, "ENFORCING", False)
    body = _body(equivalence.produce(root, base, head, tmp_path / "scratch"))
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


def test_evaluate_reports_absent_duplicate_and_refused(monkeypatch, repo):
    root, base = repo
    head = _additive_head(root)
    monkeypatch.setattr(equivalence, "ENFORCING", False)

    def evaluate(body):
        return equivalence.evaluate(body, root, base, head, gate.is_trigger_path, _trusted())

    absent = evaluate("")
    assert absent["state"] == "absent"
    good = _body(_header(base, head))
    duplicate = evaluate(good + good)
    assert duplicate["state"] == "refused"
    bad = _body({**_header(base, head), "head_sha": base})
    refused = evaluate(bad)
    assert refused["state"] == "refused" and refused["reason"]
    for report in (absent, duplicate, refused):
        assert report["mode"] == "report-only" and report["merge_authorized"] is False


# --- enforcing mode ------------------------------------------------------------


def test_enforcing_mode_admits_only_equivalent_additive_prs(monkeypatch, repo, tmp_path):
    """Exercise the shipped switch and refuse a mutation of an existing trigger file."""
    root, base = repo
    head = _additive_head(root)
    monkeypatch.setattr(gate, "ROOT", root)
    monkeypatch.setenv("BEHAVIOUR_PR_HEAD_SHA", head)
    changed = [NEW_SCENARIO, NEW_PROOF]
    honest = equivalence.produce(root, base, head, tmp_path / "scratch")
    assert gate.check_receipt(_body(honest), changed, "ll7/robot_sf_ll7", base) == []
    # F1: a fabricated but self-consistent manifest is refused by recomputation.
    assert gate.check_receipt(_body(_header(base, head)), changed, "ll7/robot_sf_ll7", base)
    differs = dict(honest["head_outputs"])
    differs[equivalence.REQUIRED_OUTPUTS[1]] = "f" * 64
    body = _body(_header(base, head, honest["base_outputs"], differs))
    assert gate.check_receipt(body, changed, "ll7/robot_sf_ll7", base)
    _write(root, EXISTING_SCENARIO, "name: edited\n")
    edited = _commit(root, "edit")
    monkeypatch.setenv("BEHAVIOUR_PR_HEAD_SHA", edited)
    mutated = equivalence.produce(root, base, edited, tmp_path / "mutated-scratch")
    assert mutated["base_outputs"] == mutated["head_outputs"]
    blockers = gate.check_receipt(
        _body(mutated), [*changed, EXISTING_SCENARIO], "ll7/robot_sf_ll7", base
    )
    assert len(blockers) == 1
    assert f"existing trigger file changed (M): {EXISTING_SCENARIO}" in blockers[0]


# --- F1: the gate recomputes; it never trusts the receipt --------------------------


def _forged(base: str, head: str) -> dict:
    """Reviewer mutation R1: invented digests with consistent aggregates."""
    manifest = dict.fromkeys(equivalence.REQUIRED_OUTPUTS, "a" * 64)
    return _header(base, head, manifest, manifest)


def test_forged_self_consistent_receipt_is_refused(repo):
    """The pre-fix validator accepted this receipt; the base-owned recomputation refuses it."""
    root, base = repo
    head = _additive_head(root)
    report = equivalence.evaluate(
        _body(_forged(base, head)), root, base, head, gate.is_trigger_path
    )
    assert report["state"] == "refused"
    assert "recomputation" in report["reason"]


def test_validation_without_recomputation_fails_closed(repo):
    root, base = repo
    head = _additive_head(root)
    with pytest.raises(ValueError, match="recomputation"):
        equivalence.validate_header(
            _forged(base, head), root, base, head, gate.is_trigger_path, None
        )


def test_recomputation_is_bound_to_committed_trees(repo, tmp_path):
    """Recomputation uses clean checkouts, so uncommitted edits cannot move it."""
    root, base = repo
    head = _additive_head(root)
    honest = equivalence.produce(root, base, head, tmp_path / "scratch")
    assert honest["base_outputs"] == honest["head_outputs"]
    assert "ref:maps/a.svg" in honest["head_outputs"]
    (root / "maps/a.svg").write_text("<svg>dirty working tree</svg>\n")
    assert equivalence.recompute_smokes(root, base, head) == (
        honest["base_outputs"],
        honest["head_outputs"],
    )
    body = _body(honest)
    assert equivalence.evaluate(body, root, base, head, gate.is_trigger_path)["state"] == "eligible"


def test_head_that_the_default_path_discovers_is_refused_despite_claimed_equality(repo):
    """An additive file the smoke discovers changes the recomputed head outputs."""
    root, base = repo
    _write(root, "configs/scenarios/default/discovered_v1.yaml", "name: discovered\n")
    head = _commit(root, "discovered")
    assert equivalence.additive_violations(root, base, head, gate.is_trigger_path) == []
    base_outputs, head_outputs = equivalence.recompute_smokes(root, base, head)
    assert base_outputs != head_outputs  # the toy smoke lists the discovery directory
    claimed = _header(base, head, base_outputs, base_outputs)
    report = equivalence.evaluate(_body(claimed), root, base, head, gate.is_trigger_path)
    assert report["state"] == "refused" and "head" in report["reason"]


def test_smoke_environment_carries_no_tokens(monkeypatch, tmp_path):
    monkeypatch.setenv("GH_TOKEN", "secret-value")
    monkeypatch.setenv("GITHUB_TOKEN", "secret-value")
    env = equivalence.smoke_environment(tmp_path)
    assert "GH_TOKEN" not in env and "GITHUB_TOKEN" not in env
    assert env["PYTHONPATH"].split(":")[0] == str(tmp_path)


# --- F2: import shadowing -----------------------------------------------------------


@pytest.mark.parametrize(
    "path",
    [
        "scripts/training/yaml.py",  # reviewer mutation R2: shadows PyYAML for __main__ scripts
        "scripts/training/helper_v1.py",  # any new module beside a __main__ script
        "scripts/validation/json.py",  # outside trigger scope, beside the smoke itself
        "robot_sf/planner/json.py",  # stdlib name
        "robot_sf/planner/numpy/__init__.py",  # installed top-level package name
        "tests/validation/yaml.py",  # test modules keep the name check
    ],
)
def test_additions_that_can_shadow_imports_are_refused(repo, path):
    root, base = repo
    _write(root, path, "VALUE = 1\n")
    head = _commit(root)
    violations = equivalence.additive_violations(root, base, head, gate.is_trigger_path)
    assert any(path in reason for reason in violations), violations


def test_new_python_in_a_new_directory_or_beside_tests_is_not_a_shadow(repo):
    root, base = repo
    _write(root, "tests/validation/test_existing.py", 'if __name__ == "__main__":\n    pass\n')
    base = _commit(root, "base with a test module")
    _write(root, "tests/validation/test_issue_10520_passable_doorway.py", "VALUE = 1\n")
    head = _additive_head(root)
    assert equivalence.additive_violations(root, base, head, gate.is_trigger_path) == []


# --- F3: relative scratch ----------------------------------------------------------------


def test_relative_scratch_is_resolved(monkeypatch, repo, tmp_path, capsys):
    root, base = repo
    _git(root, "branch", "merge-base-ref", base)
    _additive_head(root)
    work = tmp_path / "caller"
    work.mkdir()
    monkeypatch.chdir(work)
    monkeypatch.setattr(equivalence, "ROOT", root)
    code = equivalence.main(
        ["produce", "--base-ref", "merge-base-ref", "--head", "HEAD", "--scratch", "rel"]
    )
    captured = capsys.readouterr()
    assert code == 0, captured.err
    assert '"state": "eligible"' in captured.err
    assert (work / "rel" / "base.log").is_file() and (work / "rel" / "head.log").is_file()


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


# --- G1: every new-file type that can shadow an import --------------------------


def _add_bytes(root: Path, path: str, data: bytes = b"\x00binary\n") -> str:
    target = root / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    _git(root, "add", "-f", "--", path)  # force: .gitignore may list compiled files
    return _commit(root)


@pytest.mark.parametrize(
    "path",
    [
        "scripts/validation/yaml.pyc",  # reviewer mutation G1: sourceless module beside the smoke
        "scripts/validation/yaml.pyo",
        "scripts/validation/yaml.so",
        "scripts/validation/yaml.abi3.so",
        "scripts/validation/yaml.cpython-312-x86_64-linux-gnu.so",
        "scripts/validation/yaml.pyd",
        "scripts/validation/yaml.cp312-win_amd64.pyd",
        "scripts/validation/yaml/__init__.pyc",  # sourceless package directory
        "scripts/validation/yaml/__init__.so",  # extension package directory
        "scripts/training/helper.pyc",  # non-shadowing name, still a binary module
        "robot_sf/planner/shadowed/__init__.pyc",  # package over an existing module
        "tests/validation/yaml.pyc",
        "docs/yaml.PYC",  # suffix case does not matter
    ],
)
def test_new_sourceless_or_extension_modules_are_refused_anywhere(repo, path):
    root, base = repo
    head = _add_bytes(root, path)
    violations = equivalence.additive_violations(root, base, head, gate.is_trigger_path)
    assert any(path in reason for reason in violations), violations


def test_g1_sourceless_shadow_is_refused_by_evaluate(repo):
    """End to end: the reviewer's probe is refused even with matching manifests."""
    root, base = repo
    head = _add_bytes(root, "scripts/validation/yaml.pyc")
    report = equivalence.evaluate(
        _body(_header(base, head)), root, base, head, gate.is_trigger_path, _trusted()
    )
    assert report["state"] == "refused" and "yaml.pyc" in report["reason"]


@pytest.mark.parametrize(
    ("path", "target"),
    [
        ("scripts/validation/yaml", "../../robot_sf/planner"),  # symlinked package directory
        ("scripts/validation/helper.py", "../../robot_sf/planner/existing.py"),
        ("docs/linked", "../robot_sf"),  # outside trigger scope
    ],
)
def test_new_symlinks_are_refused_anywhere(repo, path, target):
    root, base = repo
    link = root / path
    link.parent.mkdir(parents=True, exist_ok=True)
    link.symlink_to(target)
    head = _commit(root)
    violations = equivalence.additive_violations(root, base, head, gate.is_trigger_path)
    assert any(path in reason for reason in violations), violations


def test_new_gitlink_is_refused(repo):
    root, base = repo
    commit = _git(root, "rev-parse", "HEAD")
    _git(root, "update-index", "--add", "--cacheinfo", f"160000,{commit},scripts/validation/yaml")
    _git(root, "commit", "-m", "gitlink")
    head = _git(root, "rev-parse", "HEAD")
    violations = equivalence.additive_violations(root, base, head, gate.is_trigger_path)
    assert any("scripts/validation/yaml" in reason for reason in violations), violations


@pytest.mark.parametrize(
    "path",
    [
        "scripts/validation/yaml/notes.txt",  # namespace dir named like an installed module
        "scripts/training/numpy/data.json",
        "json/data.yaml",  # stdlib name at the repo root (on sys.path)
        "fast-pysf/yaml/data.yaml",
        "scripts/training/optional_dep/data.json",  # name the base imports optionally
    ],
)
def test_new_namespace_directories_that_can_shadow_are_refused(repo, path):
    root, base = repo
    _write(
        root,
        "scripts/training/uses_optional.py",
        "try:\n    import optional_dep\nexcept ImportError:\n    optional_dep = None\n",
    )
    base = _commit(root, "base with an optional import")
    _write(root, path, "{}\n")
    head = _commit(root)
    violations = equivalence.additive_violations(root, base, head, gate.is_trigger_path)
    assert any(path in reason for reason in violations), violations


def test_new_data_directory_with_a_fresh_name_is_not_a_shadow(repo):
    root, base = repo
    _write(root, "configs/scenarios/issue_10520_assets/notes.txt", "x\n")
    head = _additive_head(root)
    assert equivalence.additive_violations(root, base, head, gate.is_trigger_path) == []


# --- N1: report-only never raises -------------------------------------------------


def test_unexpected_report_exception_never_raises_into_the_gate(monkeypatch, repo):
    import yaml

    root, base = repo
    head = _additive_head(root)
    monkeypatch.setattr(gate, "ROOT", root)

    def broken(*_args, **_kwargs):
        raise yaml.YAMLError("smoke output does not parse")

    monkeypatch.setattr(equivalence, "recompute_smokes", broken)
    report = gate.report_equivalence(_body(_header(base, head)), base, head)
    assert report["state"] == "refused" and report["merge_authorized"] is False


def test_evaluate_fails_closed_on_unexpected_exception(repo):
    import yaml

    root, base = repo
    head = _additive_head(root)

    def broken(*_args):
        raise yaml.YAMLError("smoke output does not parse")

    report = equivalence.evaluate(
        _body(_header(base, head)), root, base, head, gate.is_trigger_path, broken
    )
    assert report["state"] == "refused" and "does not parse" in report["reason"]


# --- N2: one deadline for both smokes, below the job limit ---------------------------


def test_both_smokes_share_one_deadline_below_the_job_limit(monkeypatch, repo):
    root, base = repo
    head = _additive_head(root)
    clock = [1000.0]
    timeouts = []

    def fake_run(_checkout, _sha, _out, _log, timeout):
        timeouts.append(timeout)
        clock[0] += 100.0  # each smoke takes 100 s of the shared budget
        return dict(OUTPUTS)

    monkeypatch.setattr(equivalence.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(equivalence, "run_smoke", fake_run)
    equivalence.recompute_smokes(root, base, head)
    budget = equivalence.SMOKE_BUDGET_SECONDS
    assert timeouts == [budget, budget - 100.0]
    workflow = Path(__file__).resolve().parents[2] / ".github/workflows/pr-contract-check.yml"
    job_minutes = int(workflow.read_text().split("timeout-minutes:", 1)[1].split()[0])
    assert budget <= job_minutes * 60 / 2


def test_exhausted_budget_refuses_before_the_head_smoke(monkeypatch, repo):
    root, base = repo
    head = _additive_head(root)
    monkeypatch.setattr(equivalence, "SMOKE_BUDGET_SECONDS", 0)
    with pytest.raises(subprocess.TimeoutExpired):
        equivalence.recompute_smokes(root, base, head)


# --- fr10532c: allow-list of added files (replaces the shadowing deny-list) -------


def test_pr_10524_layout_is_refused_for_its_validation_runner(repo):
    """J1: #10524's exact layout, runner in scripts/validation/, is refused."""
    root, base = repo
    head = _additive_head(root, runner=NEW_SCRIPT)
    added = _git(root, "diff", "--name-only", "--diff-filter=A", base, head).split()
    assert sorted(added) == sorted(PR_10524_FILES)
    violations = equivalence.additive_violations(root, base, head, gate.is_trigger_path)
    assert violations == [f"added file is not on the allow-list: {NEW_SCRIPT}"], violations
    report = equivalence.evaluate(
        _body(_header(base, head)), root, base, head, gate.is_trigger_path, _trusted()
    )
    assert report["state"] == "refused" and NEW_SCRIPT in report["reason"]


def test_pr_10524_layout_with_runner_under_tests_is_eligible(repo):
    """The same additions with the runner moved under tests/ stay eligible."""
    root, base = repo
    head = _additive_head(root, runner=NEW_TEST_RUNNER)
    added = _git(root, "diff", "--name-only", "--diff-filter=A", base, head).split()
    assert sorted(added) == sorted((NEW_SCENARIO, NEW_PROOF, NEW_TEST_RUNNER, NEW_TEST))
    assert equivalence.additive_violations(root, base, head, gate.is_trigger_path) == []
    report = equivalence.evaluate(
        _body(_header(base, head)), root, base, head, gate.is_trigger_path, _trusted()
    )
    assert report["state"] == "eligible"


@pytest.mark.parametrize(
    "path",
    [
        # J1: a name third-party code try-imports (numba imports colorama optionally).
        "scripts/validation/colorama.py",
        "scripts/validation/xxhash.py",
        # Any fresh name outside tests/ is refused too: no name enumeration is trusted.
        "scripts/validation/run_fresh_name_v1.py",
        "scripts/validation/existing_subdir/run_fresh_name_v1.py",
        "scripts/training/run_fresh_name_v1.py",
        "scripts/run_fresh_name_v1.py",
        "fast-pysf/run_fresh_name_v1.py",
        "robot_sf/planner/run_fresh_name_v1.py",
        "examples/run_fresh_name_v1.py",
    ],
)
def test_j1_new_python_outside_tests_is_refused(repo, path):
    root, base = repo
    _write(root, "scripts/validation/existing_subdir/keep.md", "keep\n")
    base = _commit(root, "base with a validation subdirectory")
    _write(root, path, "raise ImportError('pretend to be absent')\n")
    head = _commit(root)
    violations = equivalence.additive_violations(root, base, head, gate.is_trigger_path)
    assert violations == [f"added file is not on the allow-list: {path}"], violations


def test_j1_try_imported_name_is_refused_end_to_end(monkeypatch, repo, tmp_path):
    """J1: the reviewer's colorama probe is refused although the smoke cannot see it."""
    root, base = repo
    path = "scripts/validation/colorama.py"
    _write(root, path, "raise ImportError('pretend to be absent')\n")
    head = _commit(root)
    report = equivalence.evaluate(
        _body(_header(base, head)), root, base, head, gate.is_trigger_path, _trusted()
    )
    assert report["state"] == "refused" and path in report["reason"], report
    monkeypatch.setattr(equivalence, "ENFORCING", True)
    monkeypatch.setattr(gate, "ROOT", root)
    monkeypatch.setenv("BEHAVIOUR_PR_HEAD_SHA", head)
    honest = equivalence.produce(root, base, head, tmp_path / "scratch")
    assert honest["base_outputs"] == honest["head_outputs"]  # the smoke cannot see it
    blockers = gate.check_receipt(_body(honest), [NEW_SCENARIO], "ll7/robot_sf_ll7", base)
    assert blockers and path in blockers[0], blockers


@pytest.mark.parametrize(
    "path",
    [
        # H1 and its siblings: names the interpreter or pytest imports implicitly.
        "sitecustomize/__init__.py",  # reviewer mutation H1
        "fast-pysf/sitecustomize/__init__.py",
        "usercustomize.py",
        "scripts/validation/sitecustomize.py",
        "scripts/validation/usercustomize.py",
        "tests/sitecustomize.py",
        "tests/validation/conftest.py",
        "scripts/validation/conftest.py",
        "tests/validation/__main__.py",
        "scripts/validation/__init__.py",  # turns the smoke's directory into a package
        # Path configuration files execute import lines at every interpreter start.
        "editable_hook.pth",
        "configs/scenarios/hook.pth",
        "tests/validation/hook.pth",
        # Root-level files and new packages outside tests/.
        "new_root_module.py",
        "notes.txt",
        "README_extra.md",
        "robot_sf/new_feature.py",
        "robot_sf/new_pkg/__init__.py",
        "robot_sf/new_pkg/data.yaml",
        "scripts/validation/issue_10520/run_passable_doorway.py",  # new package directory
        "scripts/tools/new_helper.py",
        # Data outside the listed data directories, or with an unlisted suffix.
        "configs/algos/new_algo.yaml",
        "configs/policy_search/new.json",
        "maps/new_dir/map.svg",
        "configs/scenarios/single/new_v1.YAML",
        "configs/scenarios/single/new_v1.toml",
        "configs/scenarios/single/new_v1.py",
        # Names already importable on the default path.
        "tests/validation/pytest.py",
        "tests/validation/robot_sf.py",
        "tests/validation/scripts.py",
        "tests/yaml/test_x.py",  # a new test directory named like an installed module
        "scripts/validation/optional_dep.py",  # a name the base imports optionally
    ],
)
def test_allow_list_refuses_every_other_added_file(repo, path):
    root, base = repo
    _write(
        root,
        "scripts/training/uses_optional.py",
        "try:\n    import optional_dep\nexcept ImportError:\n    optional_dep = None\n",
    )
    base = _commit(root, "base with an optional import")
    _write(root, path, "VALUE = 1\n")
    head = _commit(root)
    violations = equivalence.additive_violations(root, base, head, gate.is_trigger_path)
    assert any(path in reason for reason in violations), violations


def test_h1_sitecustomize_is_refused_end_to_end(monkeypatch, repo, tmp_path):
    """H1: refused by evaluate with matching manifests, and by the enforcing gate."""
    root, base = repo
    _write(root, "sitecustomize/__init__.py", "import sys\n")
    head = _commit(root)
    report = equivalence.evaluate(
        _body(_header(base, head)), root, base, head, gate.is_trigger_path, _trusted()
    )
    assert report["state"] == "refused" and "sitecustomize" in report["reason"]
    monkeypatch.setattr(equivalence, "ENFORCING", True)
    monkeypatch.setattr(gate, "ROOT", root)
    monkeypatch.setenv("BEHAVIOUR_PR_HEAD_SHA", head)
    honest = equivalence.produce(root, base, head, tmp_path / "scratch")
    assert honest["base_outputs"] == honest["head_outputs"]  # the smoke cannot see it
    blockers = gate.check_receipt(_body(honest), [NEW_SCENARIO], "ll7/robot_sf_ll7", base)
    assert blockers and "sitecustomize" in blockers[0]


@pytest.mark.parametrize(
    "change",
    [
        "edit_package_init_outside_triggers",
        "delete_python_outside_triggers",
        "edit_policy_search_config",
        "edit_root_conftest",
    ],
)
def test_changes_to_existing_non_markdown_files_are_refused(repo, change):
    """Only Markdown may change: existing code outside trigger paths still runs."""
    root, base = repo
    _write(root, "robot_sf/__init__.py", "VALUE = 0\n")
    _write(root, "scripts/validation/helper.py", "VALUE = 0\n")
    _write(root, "configs/policy_search/space.yaml", "a: 1\n")
    _write(root, "conftest.py", "VALUE = 0\n")
    base = _commit(root, "base with files outside trigger paths")
    target = {
        "edit_package_init_outside_triggers": "robot_sf/__init__.py",
        "delete_python_outside_triggers": "scripts/validation/helper.py",
        "edit_policy_search_config": "configs/policy_search/space.yaml",
        "edit_root_conftest": "conftest.py",
    }[change]
    if change.startswith("delete"):
        (root / target).unlink()
    else:
        _write(root, target, "VALUE = 9\n")
    head = _commit(root)
    violations = equivalence.additive_violations(root, base, head, gate.is_trigger_path)
    assert any(target in reason for reason in violations), violations


def test_markdown_edits_outside_triggers_stay_eligible(repo):
    root, base = repo
    _write(root, "docs/notes.md", "edited\n")
    head = _commit(root)
    assert equivalence.additive_violations(root, base, head, gate.is_trigger_path) == []


# --- H2: the base == head equality is pinned ------------------------------------


def test_h2_unequal_recomputed_outputs_are_refused(repo):
    """An honest producer whose base and head outputs differ: every claim matches its
    own recomputation, so only the base == head equality can refuse it."""
    root, base = repo
    head = _additive_head(root)
    differs = dict(OUTPUTS)
    differs[equivalence.REQUIRED_OUTPUTS[0]] = "f" * 64
    header = _header(base, head, OUTPUTS, differs)
    with pytest.raises(ValueError, match="differ at base and head"):
        _validate(root, header, base, head, _trusted(OUTPUTS, differs))
    report = equivalence.evaluate(
        _body(header), root, base, head, gate.is_trigger_path, _trusted(OUTPUTS, differs)
    )
    assert report["state"] == "refused" and "differ at base and head" in report["reason"]


# --- K1: the base-manifest equality is pinned ------------------------------------


def test_k1_base_manifest_forged_as_head_recomputation_is_refused(repo):
    """Reviewer mutation RM5: a receipt that claims the head's recomputation for both
    sides. Base == head holds and the head claim matches its recomputation, so only the
    base-manifest equality can refuse a head that changes the default path."""
    root, base = repo
    _write(root, "configs/scenarios/default/discovered_v1.yaml", "name: discovered\n")
    head = _commit(root, "discovered")
    assert equivalence.additive_violations(root, base, head, gate.is_trigger_path) == []
    base_actual, head_actual = equivalence.recompute_smokes(root, base, head)
    assert base_actual != head_actual
    forged = _header(base, head, head_actual, head_actual)
    reason = "base manifest contradicts the base-owned recomputation"
    with pytest.raises(ValueError, match=reason):
        _validate(root, forged, base, head, _trusted(base_actual, head_actual))
    report = equivalence.evaluate(_body(forged), root, base, head, gate.is_trigger_path)
    assert report["state"] == "refused" and reason in report["reason"]
