"""Contract tests for the reduced paired receipt and its independently acquired observations."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
# Pin the reviewed policy and scope so these tests do not follow a moving main.
REVIEW_BASE = "3db9299afadd314b732a23fb126080bd91455f24"
RUNTIME_FILE = "robot_sf/sim/simulator.py"
DOC_FILE = "docs/dev/behaviour_receipt_gate.md"


@pytest.mark.parametrize(
    ("changes", "expected"),
    [
        pytest.param({RUNTIME_FILE: "edit"}, True, id="runtime-edit"),
        pytest.param(
            {
                RUNTIME_FILE: "edit",
                DOC_FILE: "edit",
                "tests/validation/test_reduced_diff_companion.py": "add",
            },
            True,
            id="inert-companions",
        ),
        pytest.param({"robot_sf/sim/reduced_diff_new.py": "add"}, False, id="runtime-add"),
        pytest.param(
            {RUNTIME_FILE: "delete", "robot_sf/planner/goal_target.py": "edit"},
            False,
            id="runtime-delete",
        ),
        pytest.param({RUNTIME_FILE: "chmod"}, False, id="mode-change"),
        pytest.param({RUNTIME_FILE: "edit", "uv.lock": "edit"}, False, id="dependency-edit"),
        pytest.param(
            {RUNTIME_FILE: "edit", "configs/benchmarks/camera_ready_baseline_safe.yaml": "edit"},
            False,
            id="config-edit",
        ),
        pytest.param(
            {RUNTIME_FILE: "edit", "scripts/validation/run_empty_world_sweep.py": "edit"},
            False,
            id="producer-edit",
        ),
        pytest.param(
            {RUNTIME_FILE: "edit", "scripts/ci/behaviour_receipt.py": "edit"},
            False,
            id="gate-edit",
        ),
        pytest.param({DOC_FILE: "edit"}, False, id="docs-only"),
    ],
)
def test_reduced_diff_scope(tmp_path, changes, expected):
    """Classify real Git changes on top of the reviewed merge base."""
    from scripts.ci.reduced_behaviour_receipt import eligible_diff, git

    git(tmp_path, "init", "--quiet", "--template=")
    objects = git(ROOT, "rev-parse", "--path-format=absolute", "--git-path", "objects")
    (tmp_path / ".git/objects/info/alternates").write_bytes(objects)
    # Load the base index without copying the source tree or updating any branch.
    git(tmp_path, "read-tree", REVIEW_BASE)
    for path, action in changes.items():
        if action == "delete":
            git(tmp_path, "update-index", "--force-remove", "--", path)
            continue
        target = tmp_path / path
        if action == "add":
            target.parent.mkdir(parents=True, exist_ok=True)
        else:
            git(tmp_path, "checkout-index", "--", path)
        if action == "chmod":
            git(tmp_path, "update-index", "--chmod=+x", "--", path)
        else:
            with target.open("a", encoding="utf-8") as source:
                source.write("\n# Synthetic diff-scope test change.\n")
            git(tmp_path, "add", "--", path)
    tree = git(tmp_path, "write-tree").decode().strip()
    head = (
        git(
            tmp_path,
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.invalid",
            "commit-tree",
            tree,
            "-p",
            REVIEW_BASE,
            "-m",
            "Synthetic scope test",
        )
        .decode()
        .strip()
    )
    assert eligible_diff(tmp_path, REVIEW_BASE, head) is expected


@pytest.fixture
def acquisition(tmp_path):
    """Write complete paired observations with distinct digests for every episode."""
    from scripts.ci import reduced_behaviour_receipt as receipt

    plan = receipt.build_plan(ROOT, REVIEW_BASE, REVIEW_BASE)
    for task in (*plan.preflight, *plan.sweep):
        rows = {slot: hashlib.sha256(slot.encode()).hexdigest() for slot in task.slots}
        binding = (
            {"preflight_sha256": receipt.verify_preflight(plan, tmp_path)}
            if task.stage == "sweep"
            else {}
        )
        receipt.observation_path(tmp_path, task).write_text(
            json.dumps(
                {
                    "plan_sha256": plan.digest,
                    "task": task.name,
                    "source_sha": task.source_sha,
                    "workers": task.workers,
                    "rows": rows,
                    **binding,
                }
            )
        )
    return plan, tmp_path


def test_identical_reduced_sweep_is_eligible(acquisition):
    """Require the full paper matrix and report exact paired equality."""
    from scripts.ci import reduced_behaviour_receipt as receipt

    plan, output = acquisition
    manifest = receipt.verify_acquisitions(plan, output)
    assert manifest["episodes_per_side"] == 2016
    assert manifest["base_rows_sha256"] == manifest["head_rows_sha256"]
    assert manifest["base_sha"] == plan.base_sha
    assert manifest["head_sha"] == plan.head_sha


def test_one_different_episode_is_refused(acquisition):
    """Refuse a change even when every other pair still matches."""
    from scripts.ci import reduced_behaviour_receipt as receipt

    plan, output = acquisition
    path = receipt.observation_path(output, plan.sweep[-1])
    observation = json.loads(path.read_text())
    observation["rows"][next(iter(observation["rows"]))] = "a" * 64
    path.write_text(json.dumps(observation))
    with pytest.raises(ValueError, match="paired episode bytes differ"):
        receipt.verify_acquisitions(plan, output)


@pytest.mark.parametrize("missing", ["arm", "cell"])
def test_symmetric_missing_coverage_is_refused(acquisition, missing):
    """Refuse a common omission on both sides, even though the remaining rows match."""
    from scripts.ci import reduced_behaviour_receipt as receipt

    plan, output = acquisition
    arm, cell = plan.sweep[0].arm, plan.sweep[0].scenarios[0]
    for task in plan.sweep:
        path = receipt.observation_path(output, task)
        if missing == "arm" and task.arm == arm:
            path.unlink()
        if missing == "cell" and task.arm == arm and cell in task.scenarios:
            observation = json.loads(path.read_text())
            observation["rows"] = {
                k: v for k, v in observation["rows"].items() if not k.startswith(cell + "/")
            }
            path.write_text(json.dumps(observation))
    with pytest.raises(ValueError, match="missing sweep observation|sweep episode coverage"):
        receipt.verify_acquisitions(plan, output)


def test_head_move_is_refused(acquisition):
    """Refuse reuse of a claim after the source head changes."""
    from scripts.ci import reduced_behaviour_receipt as receipt

    plan, output = acquisition
    claim = receipt.header(receipt.verify_acquisitions(plan, output))
    with pytest.raises(ValueError, match="claim source identity"):
        receipt.verify_acquisitions(replace(plan, head_sha="a" * 40), output, claim)


def test_self_consistent_forged_manifest_is_refused(acquisition):
    """Reject matching, rehashed digests that did not come from independent acquisition."""
    from scripts.ci import reduced_behaviour_receipt as receipt

    plan, output = acquisition
    manifest = receipt.verify_acquisitions(plan, output)
    forged = dict(manifest, base_rows_sha256="b" * 64, head_rows_sha256="b" * 64)
    with pytest.raises(ValueError, match="independently measured manifest"):
        receipt.verify_acquisitions(plan, output, receipt.header(forged))


@pytest.mark.parametrize("fault", ["absent", "differing", "unbound"])
def test_preflight_is_required(acquisition, fault):
    """Require identical preflight runs and a preflight binding on every sweep shard."""
    from scripts.ci import reduced_behaviour_receipt as receipt

    plan, output = acquisition
    task = plan.sweep[0] if fault == "unbound" else plan.preflight[0]
    path = receipt.observation_path(output, task)
    if fault == "absent":
        path.unlink()
        expected = "missing preflight observation"
    else:
        observation = json.loads(path.read_text())
        if fault == "unbound":
            del observation["preflight_sha256"]
            expected = "sweep observation.*mismatch"
        else:
            observation["rows"][next(iter(observation["rows"]))] = "c" * 64
            expected = "worker-count determinism failed"
        path.write_text(json.dumps(observation))
    with pytest.raises(ValueError, match=expected):
        receipt.verify_acquisitions(plan, output)


def test_row_bytes_exclude_only_documented_run_metadata(tmp_path):
    """Compare nested telemetry and preserve numeric distinctions down to the bytes."""
    from scripts.ci.run_reduced_behaviour_receipt import episode_bytes

    base, head = "a" * 40, "b" * 40
    base_checkout, head_checkout = tmp_path / "base", tmp_path / "head"
    row = {
        "git_hash": base,
        "runtime_input_records": [{"path": str(base_checkout / "maps/route.svg")}],
        "timestamps": {"start": "morning", "end": "evening", "simulated": 1},
        "wall_time_sec": 12,
        "timing": {"steps_per_second": 2, "simulation_time_s": 0.1},
        "metrics": {"success": 1, "wall_time_sec": 10},
    }
    paired = json.loads(json.dumps(row))
    paired["git_hash"] = head
    paired["runtime_input_records"][0]["path"] = str(head_checkout / "maps/route.svg")
    paired["timestamps"].update(start="earlier", end="later")
    paired["wall_time_sec"] = 120
    paired["timing"]["steps_per_second"] = 0.2
    expected = episode_bytes(row, base, base_checkout)
    assert episode_bytes(paired, head, head_checkout) == expected
    for value in (1.0, False):
        paired["metrics"]["success"] = value
        assert episode_bytes(paired, head, head_checkout) != expected
    paired["metrics"]["success"] = 1
    paired["metrics"]["wall_time_sec"] = 11
    assert episode_bytes(paired, head, head_checkout) != expected


@pytest.fixture
def owner_claim(acquisition, monkeypatch):
    """Supply a valid claim and stub the independent owner publication lookup."""
    from scripts.ci import reduced_behaviour_receipt as receipt

    plan, output = acquisition
    manifest = receipt.verify_acquisitions(plan, output)
    claim = receipt.header(manifest)
    body = f"<!-- {receipt.SCHEMA}\n{json.dumps(claim)}\n-->"
    record = {"schema": receipt.SCHEMA, "manifest": manifest, "opt_in_reviewed": True}
    monkeypatch.setattr(receipt, "eligible_diff", lambda *_: True)
    monkeypatch.setattr(
        receipt.frozen_candidate,
        "load_owner_record",
        lambda *_: (record, {}),
    )
    monkeypatch.setenv("BEHAVIOUR_PR_HEAD_SHA", plan.head_sha)
    return plan, claim, body, record


@pytest.mark.parametrize(
    "owner_fields",
    [
        pytest.param({"opt_in_reviewed": False}, id="unreviewed"),
        pytest.param({}, id="missing-review"),
        pytest.param({"opt_in_reviewed": True, "unexpected": True}, id="extra-key"),
    ],
)
def test_invalid_owner_record_is_refused(owner_claim, owner_fields):
    """Require explicit independent opt-in review and an exact owner record shape."""
    from scripts.ci import reduced_behaviour_receipt as receipt

    plan, _, body, record = owner_claim
    del record["opt_in_reviewed"]
    record.update(owner_fields)
    report = receipt.evaluate(body, ROOT, plan.base_sha, plan.head_sha)
    assert report["state"] == "refused"
    assert report["reason"] == "independent opt-in review or acquisition record missing"


def test_report_only_keeps_v2_admission_even_with_owner_record(owner_claim, monkeypatch):
    """Report a trusted reduced result without admitting a PR that still needs v2."""
    from scripts.ci import behaviour_receipt as gate
    from scripts.ci import reduced_behaviour_receipt as receipt

    plan, claim, body, _ = owner_claim
    report = receipt.evaluate(body, ROOT, plan.base_sha, plan.head_sha)
    assert report == {"mode": "report-only", "state": "eligible", "merge_authorized": False}
    changed = ["robot_sf/sim/simulator.py"]
    assert (
        "WAITING_FOR_TRAIN" in gate.check_receipt(body, changed, "example/repo", plan.base_sha)[0]
    )

    forged = dict(claim, manifest_sha256="b" * 64)
    forged_body = f"<!-- {receipt.SCHEMA}\n{json.dumps(forged)}\n-->"
    report = receipt.evaluate(forged_body, ROOT, plan.base_sha, plan.head_sha)
    assert report["state"] == "refused"
    assert "independently measured manifest" in report["reason"]

    # Exercise the future route without activating it in repository policy.
    monkeypatch.setattr(receipt, "ENFORCING", True)
    assert not gate.check_receipt(body, changed, "example/repo", plan.base_sha)
    assert (
        "full v2 receipt is required"
        in gate.check_receipt(forged_body, changed, "example/repo", plan.base_sha)[0]
    )
