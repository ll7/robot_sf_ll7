"""Exercise the advisory receipt without running a simulation."""

import json
from dataclasses import replace
from pathlib import Path

import pytest

from robot_sf.benchmark.camera_ready.resource_lifecycle import _serialize_subprocess_arm_params
from robot_sf.benchmark.seed_bands import DEV_SEEDS
from tests.benchmark.test_camera_ready_subprocess_isolation import _make_arm_params


def _prepare_arm(tmp_path, case):
    arm = tmp_path / "runs" / "goal"
    arm.mkdir(parents=True)
    cohort = list(DEV_SEEDS[:2])
    if case == "evaluation":
        # Model an evaluation input outside the development bands without
        # reading a protected inventory, even in a simulated run.
        cohort[-1] = 0
    if case == "empty-cohort":
        cohort.clear()
    scene = {"name": "crossing", "seeds": cohort, "world": {"radius": 0.4}}
    (arm / "scoped_scenarios.json").write_text(json.dumps([scene, {"name": "other"}]))
    params = replace(_make_arm_params(), workers=2 if case == "same-width" else 16, resume=True)
    (arm / "arm_params.json").write_text(_serialize_subprocess_arm_params(params))
    rows = [{"scenario_id": "crossing", "seed": s, "trace": [1]} for s in cohort]
    original = "".join(json.dumps(row) + "\n" for row in rows)
    (arm / "episodes.jsonl").write_text(original)
    if case == "empty":
        (arm / "arm_params.json").unlink()
    if case == "no-scene":
        (arm / "scoped_scenarios.json").unlink()
    return arm, scene, rows, original


@pytest.mark.parametrize(
    "case",
    [
        "match",
        "trace",
        "evaluation",
        "duplicate",
        "missing",
        "same-width",
        "runner-error",
        "empty",
        "no-scene",
        "empty-cohort",
        "extra",
    ],
)
def test_advisory_replay(tmp_path, monkeypatch, case):
    from scripts.validation import check_arm_worker_invariance as check

    arm, scene, rows, original = _prepare_arm(tmp_path, case)
    calls = []

    def replay(payload):
        calls.append(payload)

        assert json.loads(Path(payload["scoped_scenarios_path"]).read_text()) == [scene]
        assert payload["workers"] == 2 and not payload["resume"]
        if case == "runner-error":
            raise RuntimeError
        if case == "trace":
            rows[0]["trace"] = [2]
        if case == "duplicate":
            rows.append(rows[0])
        if case == "extra":
            rows.append({**rows[0], "seed": DEV_SEEDS[2]})
        if case == "missing":
            rows.pop()
        Path(payload["episodes_path"]).write_text(
            "".join(json.dumps({**row, "wall_time_sec": 1}) + "\n" for row in reversed(rows))
        )

    monkeypatch.setattr(check, "_run", replay)
    assert check.main([str(tmp_path)]) == 0
    receipt = json.loads((tmp_path / "worker_invariance.json").read_text())
    assert receipt["worker_invariance"] == {"match": "pass", "trace": "fail"}.get(case, "error")
    if case == "trace":
        assert receipt["arms"]["goal"]["fields"] == ["trace"]
    if case in {"missing", "extra", "duplicate"}:
        assert receipt["arms"]["goal"]["reason"] == "ValueError"
    if case in {"empty", "no-scene"}:
        assert receipt["arms"]["goal"]["reason"] == "FileNotFoundError"
    assert bool(calls) == (
        case not in {"evaluation", "same-width", "empty", "empty-cohort", "no-scene"}
    )
    assert (arm / "episodes.jsonl").read_text() == original


def test_incomplete_worker_result(monkeypatch):
    from subprocess import CompletedProcess

    from scripts.validation import check_arm_worker_invariance as check

    result = CompletedProcess([], 0, stdout=json.dumps({"summary": {"status": "failed"}}))
    monkeypatch.setattr(check.subprocess, "run", lambda *args, **kwargs: result)
    with pytest.raises(RuntimeError, match="did not complete"):
        check._run({})


def test_missing_arms_are_inconclusive(tmp_path):
    from scripts.validation import check_arm_worker_invariance as check

    assert check.main([str(tmp_path)]) == 0
    assert (
        json.loads((tmp_path / "worker_invariance.json").read_text())["worker_invariance"]
        == "error"
    )


def test_replay_preserves_launcher_thread_limits(monkeypatch):
    from subprocess import CompletedProcess

    from robot_sf._numerical_thread_env import THREAD_ENV_VARS
    from scripts.validation import check_arm_worker_invariance as check

    def worker(*args, **kwargs):
        assert all(kwargs["env"][key] == "1" for key in THREAD_ENV_VARS)
        return CompletedProcess([], 0, stdout=json.dumps({"summary": {"status": "ok"}}))

    monkeypatch.setattr(check.subprocess, "run", worker)
    check._run({})


def test_subprocess_failure_keeps_receipt_advisory(tmp_path, monkeypatch):
    from subprocess import CalledProcessError

    from scripts.validation import check_arm_worker_invariance as check

    _prepare_arm(tmp_path, "match")

    def fail(*args, **kwargs):
        raise CalledProcessError(1, "command")

    monkeypatch.setattr(check.subprocess, "run", fail)
    assert check.main([str(tmp_path)]) == 0
    receipt = json.loads((tmp_path / "worker_invariance.json").read_text())
    assert receipt["arms"]["goal"] == {"status": "error", "reason": "CalledProcessError"}
