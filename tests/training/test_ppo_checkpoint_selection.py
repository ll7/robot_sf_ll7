"""Checkpoint selection for the retrained 0.2.0 PPO arms on development seeds only."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from robot_sf.models import load_registry
from robot_sf.training.ppo_checkpoint_selection import (
    Candidate,
    CheckpointSelectionError,
    discover_run,
    score_candidates,
    select_candidate,
    stage_selected_checkpoint,
)
from scripts.training import select_ppo_retrain_checkpoint as cli

pytestmark = pytest.mark.new_feature_no_base(
    reason="The parent has no checkpoint selection for the retrained 0.2.0 PPO arms."
)

POLICY = "ppo_fixture_policy"
EPISODES = 10


def _candidate(run: str, step: int, successes: int, collisions: int) -> Candidate:
    return Candidate(
        run_label=run,
        eval_step=step,
        checkpoint_path=Path(f"/fixture/{run}/{step}.zip"),
        episodes=EPISODES,
        successes=successes,
        collisions=collisions,
        score_source="periodic",
    )


def test_most_successes_wins_when_no_rival_is_within_five():
    best = _candidate("a", 2, successes=60, collisions=30)
    rival = _candidate("b", 1, successes=54, collisions=0)
    selected, trace = select_candidate([rival, best])
    assert selected is best
    assert trace["band_floor"] == 55
    assert trace["band"] == [["a", 2]]


def test_fewer_collisions_wins_inside_the_five_success_band():
    leader = _candidate("a", 3, successes=60, collisions=20)
    edge = _candidate("b", 1, successes=55, collisions=4)
    selected, trace = select_candidate([leader, edge])
    assert selected is edge
    assert trace["band"] == [["a", 3], ["b", 1]]


def test_remaining_tie_goes_to_more_successes_then_earlier_step():
    first = _candidate("a", 4, successes=58, collisions=5)
    more = _candidate("b", 6, successes=59, collisions=5)
    assert select_candidate([first, more])[0] is more
    early = _candidate("b", 2, successes=59, collisions=5)
    assert select_candidate([first, more, early])[0] is early


def test_full_tie_is_reported_and_resolved_by_run_order():
    a = _candidate("a", 2, successes=50, collisions=1)
    b = _candidate("b", 2, successes=50, collisions=1)
    selected, trace = select_candidate([a, b])
    assert selected is a
    assert trace["unresolved_tie"] == [["a", 2], ["b", 2]]


def test_selection_requires_candidates_with_equal_panels():
    with pytest.raises(CheckpointSelectionError, match="no candidates"):
        select_candidate([])
    short = Candidate(**{**_candidate("a", 1, 3, 0).__dict__, "episodes": EPISODES - 1})
    with pytest.raises(CheckpointSelectionError, match="same number of episodes"):
        select_candidate([_candidate("b", 1, 3, 0), short])


def _write_run(
    root: Path,
    *,
    run_id: str,
    master: int,
    steps: tuple[int, ...],
    outcomes: dict[int, list[tuple[float, float]]],
    seed: int = 1003,
) -> Path:
    """Create the artifact layout written by train_ppo.py under ROBOT_SF_ARTIFACT_ROOT."""
    checkpoints = root / "benchmarks/expert_policies/checkpoints" / POLICY
    checkpoints.mkdir(parents=True)
    for step in steps:
        (checkpoints / f"{POLICY}_step{step}.zip").write_bytes(f"{run_id}-{step}".encode())
    (checkpoints / f"{POLICY}_best.zip").write_bytes(b"best copy")
    reports = root / "benchmarks/ppo_imitation"
    (reports / "runs").mkdir(parents=True)
    episode_log = reports / "episodes" / f"{run_id}.jsonl"
    episode_log.parent.mkdir(parents=True)
    (reports / "runs" / f"{run_id}.json").write_text(
        json.dumps(
            {
                "run_id": run_id,
                "status": "completed",
                "episode_log_path": "/elsewhere/moved.jsonl",
                "notes": [f"training_master_seed={master}", "training_seed_journal=x.sqlite3"],
            }
        )
    )
    lines = []
    for step, rows in outcomes.items():
        for episode, (success, collision) in enumerate(rows):
            lines.append(
                json.dumps(
                    {
                        "episode": episode,
                        "eval_step": step,
                        "seed": seed,
                        "scenario_id": f"scene_{episode % 3}",
                        "split": "evaluation",
                        "metrics": {"success_rate": success, "collision_rate": collision},
                    }
                )
            )
    episode_log.write_text("\n".join(lines) + "\n")
    return root


def _rows(successes: int, collisions: int) -> list[tuple[float, float]]:
    rows = [(1.0, 0.0)] * successes + [(0.0, 1.0)] * collisions
    return rows + [(0.0, 0.0)] * (EPISODES - len(rows))


def test_discover_run_reads_checkpoints_periodic_scores_and_master(tmp_path):
    run = _write_run(
        tmp_path / "run_a",
        run_id="run_a",
        master=1001,
        steps=(100, 200),
        outcomes={100: _rows(3, 2), 200: _rows(7, 1)},
    )
    discovered = discover_run(run, policy_id=POLICY, label="a")
    assert discovered.run_id == "run_a"
    assert discovered.master_seed == 1001
    assert sorted(discovered.checkpoints) == [100, 200]
    candidates = score_candidates([discovered], expected_episodes=EPISODES, source="periodic")
    assert [(c.eval_step, c.successes, c.collisions) for c in candidates] == [
        (100, 3, 2),
        (200, 7, 1),
    ]
    assert {c.score_source for c in candidates} == {"periodic"}


def test_scores_refuse_a_non_development_seed(tmp_path):
    run = _write_run(
        tmp_path / "run_a",
        run_id="run_a",
        master=1001,
        steps=(100,),
        outcomes={100: _rows(3, 2)},
        seed=90001,
    )
    discovered = discover_run(run, policy_id=POLICY, label="a")
    with pytest.raises(CheckpointSelectionError, match="development"):
        score_candidates([discovered], expected_episodes=EPISODES, source="periodic")


def test_scores_refuse_a_partial_panel(tmp_path):
    run = _write_run(
        tmp_path / "run_a",
        run_id="run_a",
        master=1001,
        steps=(100,),
        outcomes={100: _rows(3, 2)[:-1]},
    )
    discovered = discover_run(run, policy_id=POLICY, label="a")
    with pytest.raises(CheckpointSelectionError, match="expected 10"):
        score_candidates([discovered], expected_episodes=EPISODES, source="periodic")


def test_missing_periodic_scores_need_reevaluation(tmp_path):
    run = _write_run(
        tmp_path / "run_a",
        run_id="run_a",
        master=1001,
        steps=(100, 200),
        outcomes={200: _rows(7, 1)},
    )
    discovered = discover_run(run, policy_id=POLICY, label="a")
    with pytest.raises(CheckpointSelectionError, match="step 100"):
        score_candidates([discovered], expected_episodes=EPISODES, source="periodic")

    calls = []

    def fake_evaluate(path: Path, step: int) -> list[dict[str, object]]:
        calls.append((path.name, step))
        return [
            {"seed": 1003, "metrics": {"success_rate": s, "collision_rate": c}}
            for s, c in _rows(5, 0)
        ]

    candidates = score_candidates(
        [discovered], expected_episodes=EPISODES, source="auto", evaluate=fake_evaluate
    )
    assert calls == [(f"{POLICY}_step100.zip", 100)]
    assert [(c.eval_step, c.score_source, c.successes) for c in candidates] == [
        (100, "reevaluated", 5),
        (200, "periodic", 7),
    ]


def test_discover_run_refuses_an_unfinished_run(tmp_path):
    run = _write_run(
        tmp_path / "run_a", run_id="run_a", master=1001, steps=(100,), outcomes={100: _rows(1, 0)}
    )
    (run / "benchmarks/ppo_imitation/runs/run_a.json").unlink()
    with pytest.raises(CheckpointSelectionError, match="training run manifest"):
        discover_run(run, policy_id=POLICY, label="a")


def test_stage_selected_checkpoint_copies_bytes_and_writes_checksum(tmp_path):
    source = tmp_path / "chosen.zip"
    source.write_bytes(b"weights")
    staged, digest = stage_selected_checkpoint(
        source, model_id="fixture_model", cache_root=tmp_path
    )
    assert staged == tmp_path / "fixture_model" / "fixture_model-model.zip"
    assert staged.read_bytes() == b"weights"
    assert digest == hashlib.sha256(b"weights").hexdigest()
    assert staged.with_name(staged.name + ".sha256").read_text() == (
        f"{digest}  fixture_model-model.zip\n"
    )
    other = tmp_path / "other.zip"
    other.write_bytes(b"different")
    with pytest.raises(CheckpointSelectionError, match="already holds"):
        stage_selected_checkpoint(other, model_id="fixture_model", cache_root=tmp_path)


def _recipe(tmp_path: Path) -> Path:
    recipe = tmp_path / "recipe.yaml"
    recipe.write_text(f"policy_id: {POLICY}\n")
    return recipe


def test_cli_select_writes_record_and_stages_the_choice(tmp_path, monkeypatch):
    run = _write_run(
        tmp_path / "run_a",
        run_id="run_a",
        master=198788,
        steps=(100, 200),
        outcomes={100: _rows(6, 4), 200: _rows(8, 2)},
    )
    monkeypatch.setattr(
        cli, "_recipe_settings", lambda path: (POLICY, EPISODES, {"evaluation_seeds": [1003]})
    )
    out = tmp_path / "selection"
    code = cli.main(
        [
            "select",
            "--arm",
            "v3_a",
            "--config",
            str(_recipe(tmp_path)),
            "--run-dir",
            str(run),
            "--output-dir",
            str(out),
            "--stage-model-id",
            "fixture_model",
            "--model-cache-root",
            str(tmp_path / "cache"),
        ]
    )
    assert code == 0
    record = json.loads((out / "selection_record_v3_a.json").read_text())
    chosen = run / "benchmarks/expert_policies/checkpoints" / POLICY / f"{POLICY}_step200.zip"
    assert record["selected"]["checkpoint_path"] == str(chosen)
    assert record["selected"]["sha256"] == hashlib.sha256(chosen.read_bytes()).hexdigest()
    assert record["selected"]["master_seed"] == 198788
    assert [run["master_seed"] for run in record["runs"]] == [198788]
    assert record["rule"]["success_margin"] == 5
    assert len(record["candidates"]) == 2
    assert record["staged"]["model_id"] == "fixture_model"
    staged = Path(record["staged"]["path"])
    assert staged.read_bytes() == chosen.read_bytes()


@pytest.mark.parametrize(
    ("master", "repeat_run_dir", "error"),
    [(112686, False, "training master"), (198788, True, "exactly one --run-dir")],
)
def test_cli_select_refuses_inputs_outside_one_declared_run(
    tmp_path, monkeypatch, capsys, master, repeat_run_dir, error
):
    run = _write_run(
        tmp_path / "run_a", run_id="run_a", master=master, steps=(100,), outcomes={100: _rows(3, 0)}
    )
    monkeypatch.setattr(cli, "_recipe_settings", lambda path: (POLICY, EPISODES, {}))
    out = tmp_path / "selection"
    args = [
        "select",
        "--arm",
        "v3_a",
        "--config",
        str(_recipe(tmp_path)),
        "--run-dir",
        str(run),
        "--output-dir",
        str(out),
    ]
    if repeat_run_dir:
        other = _write_run(
            tmp_path / "run_b",
            run_id="run_b",
            master=112686,
            steps=(100,),
            outcomes={100: _rows(5, 0)},
        )
        args += ["--run-dir", str(other)]
    assert cli.main(args) == 2
    assert error in capsys.readouterr().err
    assert not out.exists()


@pytest.fixture
def replacement_records(tmp_path):
    records = {}
    for arm, master, successes, collisions in (
        ("v3_a", 198788, 9, 4),
        ("v3_b", 112686, 8, 2),
        ("v4_a", 161496, 7, 3),
        ("v4_b", 123267, 6, 1),
    ):
        path = tmp_path / f"selection_record_{arm}.json"
        path.write_text(
            json.dumps(
                {
                    "arm": arm,
                    "runs": [{"master_seed": master}],
                    "selected": {
                        "run_label": arm,
                        "master_seed": master,
                        "eval_step": 100,
                        "checkpoint_path": f"/x/{arm}.zip",
                        "episodes": EPISODES,
                        "successes": successes,
                        "collisions": collisions,
                        "score_source": "periodic",
                        "sha256": hashlib.sha256(arm.encode()).hexdigest(),
                    },
                }
            )
        )
        records[arm] = path
    return records


def _replace(paths, out):
    args = ["replacement", "--output", str(out)]
    for path in paths:
        args.extend(["--record", str(path)])
    return cli.main(args)


def test_cli_replacement_applies_the_rule_to_all_four_selections(tmp_path, replacement_records):
    out = tmp_path / "replacement.json"
    assert _replace(replacement_records.values(), out) == 0
    decision = json.loads(out.read_text())
    assert decision["replacement_arm"] == "v4_b"
    assert decision["selected"]["sha256"] == hashlib.sha256(b"v4_b").hexdigest()


@pytest.mark.parametrize(
    ("invalid", "error"),
    [("missing", "exactly four"), ("duplicate", "duplicate"), ("wrong_master", "training master")],
)
def test_cli_replacement_requires_one_record_per_declared_master(
    tmp_path, replacement_records, capsys, invalid, error
):
    paths = list(replacement_records.values())
    if invalid == "missing":
        paths.pop()
    elif invalid == "duplicate":
        paths[-1] = paths[0]
    else:
        record = json.loads(paths[-1].read_text())
        record["runs"][0]["master_seed"] = 1001
        paths[-1].write_text(json.dumps(record))
    out = tmp_path / "replacement.json"
    assert _replace(paths, out) == 2
    assert error in capsys.readouterr().err
    assert not out.exists()


def test_cli_reevaluation_keeps_its_episode_rows(tmp_path, monkeypatch):
    run = _write_run(
        tmp_path / "run_a",
        run_id="run_a",
        master=161496,
        steps=(100,),
        outcomes={},
    )
    monkeypatch.setattr(
        cli, "_recipe_settings", lambda path: (POLICY, EPISODES, {"evaluation_seeds": [1003]})
    )

    def fake_builder(config_path: Path, device: str):
        assert device == "cuda"
        return lambda checkpoint, step: [
            {"seed": 1003, "eval_step": step, "metrics": {"success_rate": s, "collision_rate": c}}
            for s, c in _rows(2, 1)
        ]

    monkeypatch.setattr(cli, "_build_evaluator", fake_builder)
    out = tmp_path / "selection"
    args = ["select", "--arm", "v4_a", "--config", str(_recipe(tmp_path)), "--run-dir", str(run)]
    assert cli.main([*args, "--output-dir", str(out)]) == 2  # periodic is the default
    assert cli.main([*args, "--output-dir", str(out), "--source", "auto", "--device", "cuda"]) == 0
    record = json.loads((out / "selection_record_v4_a.json").read_text())
    assert record["selected"]["score_source"] == "reevaluated"
    assert record["reevaluated_episodes"]["device"] == "cuda"
    rows = (out / "reevaluated_episodes_v4_a.jsonl").read_text().splitlines()
    assert len(rows) == EPISODES
    assert json.loads(rows[0])["checkpoint_path"].endswith(f"{POLICY}_step100.zip")


@pytest.mark.parametrize("source", ["reevaluate", "auto"])
@pytest.mark.parametrize("panel", ["non_development", "undeclared", "randomized"])
def test_cli_refuses_unsafe_rerun_panels_before_environment(
    tmp_path, monkeypatch, capsys, source, panel
):
    from scripts.training import train_ppo

    base_recipe = cli.REPO_ROOT / "configs/training/ppo/expert_ppo_release_contract_b_v0_2_0.yaml"
    base = train_ppo.load_expert_training_config(base_recipe)
    manifest = tmp_path / "eval_seeds.yaml"
    manifest.write_text(
        json.dumps(
            {
                "schema_version": "robot-sf-evaluation-seed-manifest.v1",
                "evaluation_seeds": [1003, 999999] if panel == "non_development" else [1003],
            }
        )
    )
    recipe = _recipe(tmp_path)
    recipe.write_text(
        json.dumps(
            {
                "base_config": str(base_recipe),
                "scenario_config": str(base.scenario_config),
                "campaign_world": str(base.campaign_world),
                "policy_id": POLICY,
                "evaluation": {
                    "evaluation_episodes": EPISODES,
                    "evaluation_seed_manifest": None if panel == "undeclared" else manifest.name,
                    "randomize_seeds": panel == "randomized",
                },
            }
        )
    )
    run = _write_run(
        tmp_path / "run_a",
        run_id="run_a",
        master=198788,
        steps=(100,),
        outcomes={} if source == "auto" else {100: _rows(3, 0)},
    )

    def unexpected_environment(**_kwargs):
        pytest.fail("Unsafe evaluation panel reached make_robot_env")

    monkeypatch.setattr(train_ppo.PPO, "load", lambda *_args, **_kwargs: object())
    monkeypatch.setattr(train_ppo, "make_robot_env", unexpected_environment)
    out = tmp_path / "selection"
    assert (
        cli.main(
            [
                "select",
                "--arm",
                "v3_a",
                "--config",
                str(recipe),
                "--run-dir",
                str(run),
                "--output-dir",
                str(out),
                "--source",
                source,
            ]
        )
        == 2
    )
    assert "development seeds" in capsys.readouterr().err
    assert not out.exists()


def _staged_selection(tmp_path, monkeypatch, replacement_records):
    """Stage four fixture checkpoints and write records whose selected hash matches them."""
    monkeypatch.chdir(tmp_path)
    for arm, path in replacement_records.items():
        _planner, model_id = cli.ADDENDUM_ARMS[arm]
        source = tmp_path / f"{arm}.zip"
        source.write_bytes(arm.encode())
        staged, digest = stage_selected_checkpoint(
            source, model_id=model_id, cache_root=Path("output/model_cache")
        )
        record = json.loads(path.read_text())
        record["staged"] = {"model_id": model_id, "path": str(staged), "sha256": digest}
        path.write_text(json.dumps(record))
    out = tmp_path / "selection" / "replacement.json"
    assert _replace(replacement_records.values(), out) == 0
    return out.parent / cli.DIGESTS_NAME


def _preflight_report(tmp_path) -> Path:
    from scripts.benchmark import preflight_campaign_checkpoints as preflight

    report = tmp_path / "preflight.json"
    entries = load_registry(cli.REPO_ROOT / "model/registry.yaml")
    models = []
    for arm, (_planner, model_id) in cli.ADDENDUM_ARMS.items():
        weights = arm.encode()
        models.append(
            {
                **entries[model_id],
                "sha256": hashlib.sha256(weights).hexdigest(),
                "size_bytes": len(weights),
            }
        )
    registry_path = tmp_path / "registry.yaml"
    registry_path.write_text(json.dumps({"models": models}), encoding="utf-8")
    addendum = (
        cli.REPO_ROOT / "configs/benchmarks/"
        "paper_experiment_matrix_v2_h600_s30_benchmark_data_v0_2_0_ppo_retrained.yaml"
    )
    assert (
        preflight.main(
            [
                "--config",
                str(addendum),
                "--registry-path",
                str(registry_path),
                "--report-path",
                str(report),
            ]
        )
        == 0
    )
    return report


def _verify(digests, records, report):
    args = ["verify-staged", "--digests", str(digests), "--preflight-report", str(report)]
    for path in records:
        args.extend(["--record", str(path)])
    return cli.main(args)


def test_replacement_publishes_label_keyed_record_digests(tmp_path, replacement_records):
    out = tmp_path / "replacement.json"
    assert _replace(replacement_records.values(), out) == 0
    digests = json.loads((tmp_path / cli.DIGESTS_NAME).read_text())
    expected = {
        arm: hashlib.sha256(path.read_bytes()).hexdigest()
        for arm, path in replacement_records.items()
    }
    assert digests == {"schema_version": cli.DIGESTS_SCHEMA, "record_sha256": expected}
    assert json.loads(out.read_text())["record_sha256"] == expected


def test_verify_staged_accepts_matching_preflight(
    tmp_path, monkeypatch, replacement_records, capsys
):
    digests = _staged_selection(tmp_path, monkeypatch, replacement_records)
    report = _preflight_report(tmp_path)
    assert _verify(digests, replacement_records.values(), report) == 0
    assert capsys.readouterr().out.count("match=true") == 4


@pytest.mark.parametrize(
    ("tamper", "error"),
    [
        ("checkpoint", "staged checkpoint hash differs"),
        ("record", "record digest differs"),
        ("missing_record", "exactly four selection records"),
        ("missing_digest", "exactly the four labels"),
        ("missing_arm", "preflight needs one arm"),
    ],
)
def test_verify_staged_fails_closed_on_mismatch(
    tmp_path, monkeypatch, replacement_records, capsys, tamper, error
):
    digests = _staged_selection(tmp_path, monkeypatch, replacement_records)
    paths = list(replacement_records.values())
    report = _preflight_report(tmp_path)
    if tamper == "checkpoint":
        payload = json.loads(report.read_text())
        planner, _model_id = cli.ADDENDUM_ARMS["v4_b"]
        row = next(arm for arm in payload["arms"] if arm["planner_key"] == planner)
        row["checkpoint_sha256"] = hashlib.sha256(b"other").hexdigest()
        report.write_text(json.dumps(payload))
    elif tamper == "record":
        record = json.loads(paths[0].read_text())
        record["selected"]["eval_step"] = 200
        paths[0].write_text(json.dumps(record))
    elif tamper == "missing_record":
        paths.pop()
    elif tamper == "missing_digest":
        payload = json.loads(digests.read_text())
        payload["record_sha256"].pop("v3_a")
        digests.write_text(json.dumps(payload))
    elif tamper == "missing_arm":
        payload = json.loads(report.read_text())
        payload["arms"] = [a for a in payload["arms"] if a["planner_key"] != "ppo_retrained_v3_b"]
        report.write_text(json.dumps(payload))
    assert _verify(digests, paths, report) == 2
    assert error in capsys.readouterr().err
