"""Check the full-length budget, resumable checkpoints and their evaluation contract."""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from robot_sf.training import ppo_comparison_evaluation as evaluation
from robot_sf.training.ppo_comparison import (
    _BUDGET,
    _UPDATE,
    ComparisonProgress,
    _prepare_output,
    latest_checkpoint,
    load_comparison_recipe,
)

_CONFIG = Path("configs/training/ppo/comparison")
_FULL = 15_007_744


@pytest.mark.parametrize("task", range(8))
def test_full_length_recipes_only_add_the_budget(task):
    """Each long recipe keeps its short run's factors and master and adds whole updates."""
    short = yaml.safe_load((_CONFIG / f"run_{task}.yaml").read_text(encoding="utf-8"))
    full = yaml.safe_load((_CONFIG / "full_15m" / f"run_{task}.yaml").read_text(encoding="utf-8"))
    assert full == {**short, "transitions": _FULL}
    recipe = load_comparison_recipe(_CONFIG / "full_15m" / f"run_{task}.yaml")
    assert recipe.budget == _FULL == 458 * _UPDATE
    assert recipe.record() == {**short, "transitions": _FULL}
    assert load_comparison_recipe(_CONFIG / f"run_{task}.yaml").record() == short
    assert load_comparison_recipe(_CONFIG / f"run_{task}.yaml").budget == _BUDGET


@pytest.mark.parametrize(
    "extra",
    [{"transitions": 15_000_000}, {"transitions": True}, {"transitions": 0}, {"gamma": 0.99}],
)
def test_recipe_rejects_partial_updates_and_unknown_fields(tmp_path, extra):
    """A budget must be whole PPO updates, and no other training field may enter a recipe."""
    path = tmp_path / "run.yaml"
    path.write_text(
        yaml.safe_dump({"walls": True, "reachable": True, "master": 192996, **extra}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="transitions|recipe requires"):
        load_comparison_recipe(path)


def test_latest_checkpoint_requires_published_coverage(tmp_path):
    """A checkpoint counts only after its coverage file; partial saves never count."""
    with pytest.raises(FileNotFoundError, match="fresh directory"):
        latest_checkpoint(tmp_path)
    for name in ("step_983040.zip", "coverage_983040.json", "step_1966080.zip"):
        (tmp_path / name).write_text("x", encoding="utf-8")
    (tmp_path / "step_2949120.partial.zip").write_text("x", encoding="utf-8")
    assert latest_checkpoint(tmp_path) == 983040


def test_progress_restores_coverage_and_skips_the_resumed_checkpoint(tmp_path):
    """Resumed counts continue, and the step the run resumed from is not written again."""
    saved = []
    model = SimpleNamespace(save=lambda path: (saved.append(path.name), path.write_text("m")))
    coverage = {"transitions": {"a": 3}, "end_reasons": {"a": {"episodes": 1, "timeout": 1}}}
    progress = ComparisonProgress(
        tmp_path, interval=2 * _UPDATE, coverage=coverage, start=4 * _UPDATE
    )
    progress.model = model
    progress.num_timesteps = 4 * _UPDATE
    progress._on_rollout_start()
    assert saved == []
    progress.num_timesteps = 6 * _UPDATE
    progress.transitions["a"] += 1
    progress._on_rollout_start()
    assert saved == [f"step_{6 * _UPDATE}.partial.zip"]
    assert (tmp_path / f"step_{6 * _UPDATE}.zip").is_file()
    assert not (tmp_path / f"step_{6 * _UPDATE}.partial.zip").exists()
    written = json.loads((tmp_path / f"coverage_{6 * _UPDATE}.json").read_text(encoding="utf-8"))
    assert written == {"transitions": {"a": 4}, "end_reasons": {"a": {"episodes": 1, "timeout": 1}}}


def test_resume_verifies_the_stopped_run_and_draws_new_streams(tmp_path):
    """Resume refuses a changed contract or a finished run and keeps the first attempt's files."""
    recipe = load_comparison_recipe(_CONFIG / "full_15m" / "run_6.yaml")
    output = tmp_path / "run"
    receipt = {"recipe": recipe.record(), "learner_seed": 7, "device": "cuda"}
    assert _prepare_output(output, recipe, "run_6", receipt, resume=False) == (0, 0, None, 7)
    with pytest.raises(FileNotFoundError):
        _prepare_output(output, recipe, "run_6", receipt, resume=True)
    step = 30 * _UPDATE
    coverage = {"transitions": {"a": step}, "end_reasons": {}}
    (output / f"step_{step}.zip").write_text("m", encoding="utf-8")
    (output / f"coverage_{step}.json").write_text(json.dumps(coverage), encoding="utf-8")
    changed = {**receipt, "recipe": {**receipt["recipe"], "transitions": 2 * _FULL}}
    with pytest.raises(ValueError, match="original recipe"):
        _prepare_output(output, recipe, "run_6", changed, resume=True)
    moved = {**receipt, "device": "cpu"}
    attempt, start, restored, learner = _prepare_output(output, recipe, "run_6", moved, resume=True)
    assert (attempt, start, restored) == (1, step, coverage)
    assert learner != 7
    resume = json.loads((output / "resume_1.json").read_text(encoding="utf-8"))
    assert resume == {
        "attempt": 1,
        "from_transitions": step,
        "device": "cpu",
        "learner_seed": learner,
    }
    assert (
        json.loads((output / "resolved_run.json").read_text(encoding="utf-8"))["device"] == "cuda"
    )
    (output / "complete.json").write_text("{}", encoding="utf-8")
    with pytest.raises(RuntimeError, match="already complete"):
        _prepare_output(output, recipe, "run_6", receipt, resume=True)


@pytest.mark.parametrize(("timesteps", "accepted"), [(_FULL, True), (_BUDGET, False)])
def test_evaluator_accepts_the_budget_its_recipe_records(
    tmp_path, monkeypatch, timesteps, accepted
):
    """A full-length final checkpoint is eligible only at its own recorded budget."""
    recipe = {"walls": True, "reachable": True, "master": 192996, "transitions": _FULL}
    final = tmp_path / "final.zip"
    final.write_bytes(b"checkpoint")
    digest = hashlib.sha256(b"checkpoint").hexdigest()
    (tmp_path / "complete.json").write_text(
        json.dumps({"recipe": recipe, "checkpoint_sha256": digest}), encoding="utf-8"
    )
    model = SimpleNamespace(
        num_timesteps=timesteps,
        comparison_recipe=recipe,
        comparison_observation_schema=evaluation.OBSERVATION_VERSION,
        campaign_action_schema=evaluation.ACTION_SCHEMAS[True],
    )
    monkeypatch.setattr(evaluation.ComparisonPPO, "load", lambda *_args, **_kwargs: model)
    if accepted:
        assert evaluation._load_candidate(final) == (model, digest)
    else:
        with pytest.raises(ValueError, match="different training"):
            evaluation._load_candidate(final)
