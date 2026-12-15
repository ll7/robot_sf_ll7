"""Regression cases for the #9668 evaluation seed diff gate."""

# seed-holdout: synthetic-fixture begin

import ast
import difflib
import json
import subprocess
from pathlib import Path

import pytest
import yaml

from robot_sf.adversarial.config import SearchSpaceConfig
from robot_sf.benchmark import seed_bands
from scripts.validation.check_seed_holdout_diff import check_diff


def _diff(path: str, added: str, *, context: str = "") -> str:
    rows = [f"diff --git a/{path} b/{path}", f"+++ b/{path}", "@@ -0,0 +1,9 @@"]
    rows.extend(f" {line}" for line in context.splitlines())
    rows.extend(f"+{line}" for line in added.splitlines())
    return "\n".join(rows) + "\n"


@pytest.mark.parametrize(
    ("path", "added"),
    [
        ("configs/adversarial/issue_9645_pilot_space.v1.yaml", "seeds: [111, 112]"),
        ("tests/benchmark/test_pilot.py", "@pytest.mark.parametrize('seed', [113, 114])"),
        ("scripts/benchmark/run_diagnostic.py", "command = 'uv run benchmark --seed 115'"),
        ("docs/plan/diagnostic.md", "uv run benchmark --seeds 116 117"),
        ("docs/context/evidence/diagnostic/README.md", "uv run benchmark --seed 117"),
        ("tests/benchmark/test_pilot.py", "env = make_robot_env(seed=118)"),
    ],
)
def test_planner_seed_patterns_fail(tmp_path: Path, path: str, added: str) -> None:
    findings = check_diff(_diff(path, added), tmp_path)
    assert len(findings) == 1
    assert findings[0].path == path


def test_yaml_seed_list_continuation_fails(tmp_path: Path) -> None:
    diff = _diff("configs/adversarial/pilot.yaml", "  - 119", context="seeds:")
    assert len(check_diff(diff, tmp_path)) == 1


def test_issue_9918_exact_pilot_space_diff_flags_seed_range(tmp_path: Path) -> None:
    path = "configs/adversarial/issue_9645_pilot_space.v1.yaml"
    diff = f"""diff --git a/{path} b/{path}
new file mode 100644
index 000000000..09ed512ad
--- /dev/null
+++ b/{path}
@@ -0,0 +1,29 @@
+schema_version: adversarial-search-space.v1
+description: >-
+  Issue #9645 paired Random/TPE pilot derived from the crossing/TTC source bounds.
+  Only candidate-effective dimensions vary; pedestrian timing controls are omitted
+  because the crossing template has no bound pedestrian ID. The lower start/goal
+  bounds are clipped to 2.5 m after the original 1.0/2.0 m search bounds produced
+  an obstacle-inflated start. The simulator scenario seed is fixed to 123 so sampler
+  proposal seeds do not change the environment.
+variables:
+  start_x:
+    min: 2.5
+    max: 3.0
+  start_y:
+    min: 2.5
+    max: 4.0
+  goal_x:
+    min: 7.0
+    max: 9.0
+  goal_y:
+    min: 2.5
+    max: 4.0
+  pedestrian_speed_mps:
+    min: 0.8
+    max: 1.4
+  scenario_seed:
+    min: 123
+    max: 123
+constraints:
+  min_start_goal_distance_m: 2.0
"""
    findings = check_diff(diff, tmp_path)
    assert [(finding.path, finding.line) for finding in findings] == [(path, 26), (path, 27)]


@pytest.mark.parametrize(
    "added",
    [
        "scenario_seed: {min: 123, max: 123}",
        "episode_seed: {low: 123, high: 123}",
        "  low: 123",
        "  high: 123",
    ],
)
def test_yaml_seed_range_forms_fail(tmp_path: Path, added: str) -> None:
    context = "scenario_seed:" if added.lstrip().startswith(("low:", "high:")) else ""
    assert (
        len(check_diff(_diff("configs/adversarial/pilot.yaml", added, context=context), tmp_path))
        == 1
    )


def test_unrelated_yaml_range_below_seed_sibling_passes(tmp_path: Path) -> None:
    path = "configs/adversarial/pilot.yaml"
    bound = min(seed_bands.HELD_OUT_SEEDS)
    source = f"scenario_seed:\n  min: 1001\nstart_x:\n  min: {bound}\n"
    _write(tmp_path, path, source)
    diff = f"diff --git a/{path} b/{path}\n+++ b/{path}\n@@ -3,0 +4 @@\n+  min: {bound}\n"
    assert check_diff(diff, tmp_path) == []


def test_named_seed_list_fails(tmp_path: Path) -> None:
    diff = _diff("configs/benchmarks/seed_list_v1.yaml", "  - 121", context="classic_interactions:")
    assert len(check_diff(diff, tmp_path)) == 1


def test_long_yaml_seed_list_continuation_fails(tmp_path: Path) -> None:
    path = "configs/adversarial/pilot.yaml"
    file = tmp_path / path
    file.parent.mkdir(parents=True)
    file.write_text("seeds:\n" + "".join(f"  - {seed}\n" for seed in range(111, 140)) + "  - 140\n")
    diff = f"diff --git a/{path} b/{path}\n+++ b/{path}\n@@ -30,0 +31 @@\n+  - 140\n"
    assert {f.line for f in check_diff(diff, tmp_path)} == set(range(2, 32))


def test_multiline_parametrize_fails(tmp_path: Path) -> None:
    diff = _diff(
        "tests/benchmark/test_pilot.py",
        "[111, 112],",
        context='@pytest.mark.parametrize(\n    "seed",',
    )
    assert len(check_diff(diff, tmp_path)) == 1


@pytest.mark.parametrize(
    ("context", "added"),
    [
        ('@pytest.mark.parametrize(\n    "seed",', "    list(range(111, 141)),"),
        ('@pytest.mark.parametrize(\n    "seed",', "    list(range(100, 150)),"),
        ("seeds = [", "    *range(100, 150),"),
        ("seeds = list(", "    range(120, 130)"),
    ],
)
def test_multiline_seed_range_overlapping_holdout_fails(
    tmp_path: Path, context: str, added: str
) -> None:
    path = "tests/benchmark/test_pilot.py"
    findings = check_diff(_diff(path, added, context=context), tmp_path)
    assert len(findings) == 1


@pytest.mark.parametrize(
    ("path", "added"),
    [
        ("scripts/benchmark/run_pilot.py", "for seed in range(142): run_episode(seed=seed)"),
        (
            "scripts/benchmark/run_pilot.py",
            "for seed in range(110, 121, 5): run_episode(seed=seed)",
        ),
        (
            "scripts/benchmark/run_pilot.py",
            "for seed in range(140, 110, -1): run_episode(seed=seed)",
        ),
        ("tests/benchmark/test_pilot.py", "seeds = list(range(142))"),
        ("tests/benchmark/test_pilot.py", "seeds = list(range(140, 110, -1))"),
    ],
)
def test_one_and_three_argument_seed_ranges_fail(tmp_path: Path, path: str, added: str) -> None:
    assert len(check_diff(_diff(path, added), tmp_path)) == 1


@pytest.mark.parametrize(
    "added",
    [
        "for seed in range(0, 141, +1): run_episode(seed=seed)",
        "for seed in range(142,): run_episode(seed=seed)",
        "for seed in range(0, 141,): run_episode(seed=seed)",
        "for seed in range(1_00, 1_42): run_episode(seed=seed)",
        "for seed in range(0, 0x8e): run_episode(seed=seed)",
        "for seed in list(range(111, 141)): run_episode(seed=seed)",
        "for seed in tuple(range(111, 141)): run_episode(seed=seed)",
        "def run_episode(seed): pass\nlist(map(run_episode, range(111, 141)))",
    ],
)
def test_literal_range_spellings_and_wrappers_fail(tmp_path: Path, added: str) -> None:
    assert len(check_diff(_diff("scripts/benchmark/run_pilot.py", added), tmp_path)) == 1


def test_multiline_episode_range_fails(tmp_path: Path) -> None:
    added = "for seed in range(111, 141):\n    run_episode(seed=seed)"
    findings = check_diff(_diff("scripts/benchmark/run_pilot.py", added), tmp_path)
    assert [(finding.line, finding.text) for finding in findings] == [(2, "run_episode(seed=seed)")]


@pytest.mark.parametrize(
    "added",
    [
        "for seed in range(111): run_episode(seed=seed)",
        "for seed in range(100, 111): run_episode(seed=seed)",
        "for seed in range(141, 110, -50): run_episode(seed=seed)",
    ],
)
def test_seed_ranges_outside_holdout_pass(tmp_path: Path, added: str) -> None:
    assert check_diff(_diff("scripts/benchmark/run_pilot.py", added), tmp_path) == []


@pytest.mark.parametrize("bounds", ["range(100, 111)", "range(141, 150)"])
def test_multiline_seed_range_outside_holdout_passes(tmp_path: Path, bounds: str) -> None:
    diff = _diff("tests/benchmark/test_pilot.py", bounds, context="seeds = [")
    assert check_diff(diff, tmp_path) == []


def test_unrelated_range_overlap_passes(tmp_path: Path) -> None:
    diff = _diff("tests/benchmark/test_pilot.py", "    list(range(100, 150)),")
    assert check_diff(diff, tmp_path) == []


@pytest.mark.parametrize(
    ("path", "added"),
    [
        ("configs/benchmarks/releases/benchmark_data_release_s30_h600.yaml", "seeds: [111, 140]"),
        ("configs/benchmarks/releases/benchmark_data_release_s30_h600.template.yaml", "  - 111"),
        ("tests/benchmark/test_setup.py", "seed = 111  # seed-holdout: setup-only"),
        ("tests/benchmark/test_fixture.py", "seed = 112  # seed-holdout: synthetic-fixture"),
        ("docs/plan/figure.md", "Image width: 120 px"),
        ("docs/context/evidence/diagnostic/summary.json", '"seed": 111, "metric": 0.5'),
        ("configs/adversarial/pilot.yaml", "max_steps: 120"),
        ("tests/benchmark/test_setup.py", "seed = 1001"),
        ("tests/benchmark/test_setup.py", "seed = 1110"),
    ],
)
def test_allowed_or_unrelated_values_pass(tmp_path: Path, path: str, added: str) -> None:
    assert check_diff(_diff(path, added), tmp_path) == []


def test_bounded_setup_marker_passes(tmp_path: Path) -> None:
    path = "tests/benchmark/test_setup.py"
    file = tmp_path / path
    file.parent.mkdir(parents=True)
    file.write_text(
        "# seed-holdout: setup-only begin\nseed = 111\n# seed-holdout: setup-only end\n"
    )
    diff = f"diff --git a/{path} b/{path}\n+++ b/{path}\n@@ -1,0 +2 @@\n+seed = 111\n"
    assert check_diff(diff, tmp_path) == []


@pytest.mark.parametrize("kind", ["setup-only", "synthetic-fixture"])
def test_marker_block_does_not_exempt_later_episode(tmp_path: Path, kind: str) -> None:
    path = "tests/benchmark/test_mixed.py"
    file = tmp_path / path
    file.parent.mkdir(parents=True)
    file.write_text(
        f"# seed-holdout: {kind} begin\n"
        "seed = 111\n"
        f"# seed-holdout: {kind} end\n"
        "run_episode(seed=112)\n"
    )
    diff = f"diff --git a/{path} b/{path}\n+++ b/{path}\n@@ -3,0 +4 @@\n+run_episode(seed=112)\n"
    assert [(finding.line, finding.text) for finding in check_diff(diff, tmp_path)] == [
        (4, "run_episode(seed=112)")
    ]


@pytest.mark.parametrize("header", ["setup-only", "synthetic-fixture"])
def test_undelimited_header_does_not_exempt_later_line(tmp_path: Path, header: str) -> None:
    path = "tests/benchmark/test_mixed.py"
    file = tmp_path / path
    file.parent.mkdir(parents=True)
    file.write_text(f"# seed-holdout: {header}\nrun_episode(seed=112)\n")
    diff = f"diff --git a/{path} b/{path}\n+++ b/{path}\n@@ -1,0 +2 @@\n+run_episode(seed=112)\n"
    assert len(check_diff(diff, tmp_path)) == 1


def test_unclosed_marker_does_not_exempt_later_line(tmp_path: Path) -> None:
    path = "tests/benchmark/test_mixed.py"
    file = tmp_path / path
    file.parent.mkdir(parents=True)
    file.write_text("# seed-holdout: setup-only begin\nrun_episode(seed=112)\n")
    diff = f"diff --git a/{path} b/{path}\n+++ b/{path}\n@@ -1,0 +2 @@\n+run_episode(seed=112)\n"
    assert len(check_diff(diff, tmp_path)) == 1


def test_inline_marker_does_not_exempt_whole_file(tmp_path: Path) -> None:
    path = "tests/benchmark/test_mixed.py"
    file = tmp_path / path
    file.parent.mkdir(parents=True)
    file.write_text("seed = 111  # seed-holdout: setup-only\nenv = make_robot_env(seed=112)\n")
    assert len(check_diff(_diff(path, "env = make_robot_env(seed=112)"), tmp_path)) == 1


def test_release_allowlist_is_exact(tmp_path: Path) -> None:
    neighbor = "configs/benchmarks/releases/benchmark_data_release_s30_h600_pilot.yaml"
    assert len(check_diff(_diff(neighbor, "seeds: [111]"), tmp_path)) == 1


def test_removed_and_unchanged_lines_are_ignored(tmp_path: Path) -> None:
    path = "configs/adversarial/pilot.yaml"
    diff = f"diff --git a/{path} b/{path}\n+++ b/{path}\n@@ -1,2 +1,2 @@\n-seeds: [111]\n seeds: [112]\n+seeds: [1001]\n"
    assert check_diff(diff, tmp_path) == []


def test_release_candidate_setup_manifest_is_not_episode_execution(tmp_path: Path) -> None:
    path = "tests/benchmark/test_release_candidate.py"
    diff = (
        f"diff --git a/{path} b/{path}\n+++ b/{path}\n@@ -0,0 +1,5 @@\n"
        "+@pytest.fixture\n"
        "+def candidate_repo(tmp_path: Path) -> tuple[Path, Path, dict]:\n"
        '+    """Build a small committed checkout with a real 48-scenario source closure."""\n'
        "+    seed_policy = {\n"
        '+        "resolved_seeds": list(range(111, 141)),\n'
    )
    assert check_diff(diff, tmp_path) == []


def test_moved_sampler_defaults_are_not_new_seeds(tmp_path: Path) -> None:
    path = "scripts/tools/compare_adversarial_samplers.py"
    diff = (
        f"diff --git a/{path} b/{path}\n+++ b/{path}\n"
        "@@ -1216,0 +1480,2 @@\n"
        "+        config = SearchConfig.from_files(\n"
        "+            seed=(args.seed or [123])[0],\n"
        "@@ -1223,0 +1489 @@\n"
        "+    seeds = args.seed or [123]\n"
        "@@ -1302,52 +1577,12 @@\n"
        "-            seed=(args.seed or [123])[0],\n"
        "-        seeds = args.seed or [123]\n"
    )
    assert check_diff(diff, tmp_path) == []


@pytest.mark.parametrize(
    "added",
    [
        "run_episode(seed=(args.seed or [123])[0])",
        "run_episode(\n            seed=(args.seed or [123])[0],\n        )",
    ],
)
def test_sampler_file_episode_call_is_flagged(tmp_path: Path, added: str) -> None:
    path = "scripts/tools/compare_adversarial_samplers.py"
    assert len(check_diff(_diff(path, added), tmp_path)) == 1


def test_sampler_exception_requires_exact_default(tmp_path: Path) -> None:
    path = "scripts/tools/compare_adversarial_samplers.py"
    diff = _diff(
        path,
        "            seed=(args.seed or [124])[0],",
        context="        config = SearchConfig.from_files(",
    )
    assert len(check_diff(diff, tmp_path)) == 1


def test_sampler_default_in_later_environment_call_is_flagged(tmp_path: Path) -> None:
    path = "scripts/tools/compare_adversarial_samplers.py"
    diff = _diff(
        path,
        "            seed=(args.seed or [123])[0],",
        context=(
            "        config = SearchConfig.from_files(\n"
            "            seed=seeds[0],\n"
            "        )\n"
            "        env = make_robot_env("
        ),
    )
    assert [(finding.path, finding.text) for finding in check_diff(diff, tmp_path)] == [
        (path, "seed=(args.seed or [123])[0],")
    ]


def test_moved_episode_seed_line_is_flagged(tmp_path: Path) -> None:
    path = "scripts/benchmark/run_pilot.py"
    diff = (
        f"diff --git a/{path} b/{path}\n+++ b/{path}\n"
        "@@ -20 +20,0 @@\n-    scenario_seed = 111\n"
        "@@ -90,0 +90 @@\n+scenario_seed = 111\n"
    )
    assert len(check_diff(diff, tmp_path)) == 1


def test_moved_seed_argument_into_episode_call_is_flagged(tmp_path: Path) -> None:
    path = "scripts/benchmark/run_pilot.py"
    diff = (
        f"diff --git a/{path} b/{path}\n+++ b/{path}\n"
        "@@ -10 +10,0 @@\n-    seed=123,\n"
        "@@ -40,0 +40,2 @@\n+    run_episode(\n+        seed=123,\n"
    )
    assert len(check_diff(diff, tmp_path)) == 1


def test_deletion_in_another_file_does_not_hide_new_episode_seed(tmp_path: Path) -> None:
    removed_path = "scripts/benchmark/old_pilot.py"
    added_path = "scripts/benchmark/new_pilot.py"
    diff = (
        f"diff --git a/{removed_path} b/{removed_path}\n"
        "--- a/scripts/benchmark/old_pilot.py\n+++ /dev/null\n"
        "@@ -1 +0,0 @@\n-scenario_seed = 111\n"
        f"diff --git a/{added_path} b/{added_path}\n"
        f"+++ b/{added_path}\n@@ -0,0 +1 @@\n+scenario_seed = 111\n"
    )
    assert len(check_diff(diff, tmp_path)) == 1


@pytest.mark.parametrize(
    "added",
    [
        "scenario_seed = 111",
        "simulator_seed: 123",
        "environment_seed = 124",
        "world_seed = 125",
        'scenario["seeds"] = [111]',
        "for seed in range(111, 141): run_episode(seed=seed)",
    ],
)
def test_direct_episode_seed_forms_fail(tmp_path: Path, added: str) -> None:
    findings = check_diff(_diff("scripts/benchmark/run_pilot.py", added), tmp_path)
    assert len(findings) == 1


@pytest.mark.parametrize("added", ["sampler_seed = 111", "rng_seed = 111"])
def test_sampler_rng_seeds_pass(tmp_path: Path, added: str) -> None:
    assert check_diff(_diff("scripts/tools/compare_adversarial_samplers.py", added), tmp_path) == []


def test_analysis_jsonl_episode_rows_are_stored_fixture_data(tmp_path: Path) -> None:
    path = "tests/analysis/fixtures/issue_9668_0_0_7_goal_sample.jsonl"
    row = '{"episode_id":"classic_bottleneck_low--111--example","seed":111}'
    assert check_diff(_diff(path, row), tmp_path) == []


def test_parametrized_rejection_seeds_do_not_run_episodes(tmp_path: Path) -> None:
    path = "tests/benchmark/test_issue_9748_v4_tuning_runner.py"
    file = tmp_path / path
    file.parent.mkdir(parents=True)
    decorator = '@pytest.mark.parametrize("seed", [101, 111, 140, 1031])'
    file.write_text(
        decorator
        + "\ndef test_release_and_non_dev_seeds_are_rejected(seed: int) -> None:\n"
        + "    with pytest.raises(ValueError):\n"
        + '        runner._choose([seed], list(range(1001, 1031)), label="seed")\n'
    )
    assert check_diff(_diff(path, decorator), tmp_path) == []


def test_parametrized_rejection_seed_that_steps_episode_fails(tmp_path: Path) -> None:
    path = "tests/benchmark/test_rejection.py"
    file = tmp_path / path
    file.parent.mkdir(parents=True)
    decorator = '@pytest.mark.parametrize("seed", [111])'
    file.write_text(
        decorator
        + "\ndef test_rejects_bad_seed(seed: int) -> None:\n"
        + "    run_episode(seed=seed)\n"
        + "    with pytest.raises(ValueError):\n"
        + "        reject(seed)\n"
    )
    assert len(check_diff(_diff(path, decorator), tmp_path)) == 1


def test_seed_alias_rejection_payload_does_not_run_episodes(tmp_path: Path) -> None:
    path = "tests/validation/test_issue_9748_dev_split.py"
    file = tmp_path / path
    file.parent.mkdir(parents=True)
    assignment = '    payload["entries"][0]["metadata"] = {"trial": {"episode_seed": 111}}'
    file.write_text(
        "def test_tuning_log_rejects_seed_aliases_outside_entry_seeds() -> None:\n"
        "    payload = _valid_log_payload()\n"
        + assignment
        + "\n    with pytest.raises(CHECKER.ValidationError):\n"
        "        CHECKER._validate_tuning_log(path)\n"
    )
    diff = f"diff --git a/{path} b/{path}\n+++ b/{path}\n@@ -2,0 +3 @@\n+{assignment}\n"
    assert check_diff(diff, tmp_path) == []


# The marker text is assembled so that this file never carries the marker literally.
RELEASE_KIND = "release-evaluation"
RELEASE_PATHS = [
    "configs/benchmarks/releases/example_release.yaml",
    "configs/benchmarks/paper_experiment_matrix_example.yaml",
]


def _release_manifest(kind: str = RELEASE_KIND, *, closing: bool = True) -> str:
    lines = [f"# seed-holdout: {kind} begin", "seeds:", "  - 111", "  - 112"]
    if closing:
        lines.append(f"# seed-holdout: {kind} end")
    return "\n".join(lines) + "\n"


def _file_diff(path: str, content: str) -> str:
    added = content.splitlines()
    rows = [f"diff --git a/{path} b/{path}", f"+++ b/{path}", f"@@ -0,0 +1,{len(added)} @@"]
    rows.extend(f"+{line}" for line in added)
    return "\n".join(rows) + "\n"


@pytest.mark.parametrize(
    "setting",
    [
        "max_steps: {dimension}",
        "evaluation: {{horizon: {dimension}, batch_size: 128}}",
        "model: {{seed: 1001, hidden_dim: {dimension}}}",
        "model: {{hidden_dims: [64, {dimension}]}}",
        "variables: {{start_x: {{min: 0, max: 256}}}}",
        "command: 'run-sweep --seed 1001 --max-steps {dimension}'",
    ],
)
def test_complete_yaml_ignores_ordinary_dimensions(tmp_path, setting):
    path = "configs/benchmarks/pilot.yaml"
    source = setting.format(dimension=min(seed_bands.HELD_OUT_SEEDS)) + "\n"
    _write(tmp_path, path, source)
    assert check_diff(_file_diff(path, source), tmp_path) == []


@pytest.mark.parametrize(
    "layout", ["run: {base_seed: 1101, repeats: 30}", "run:\n  base_seed: 1101\n  repeats: 30"]
)
def test_complete_yaml_does_not_treat_base_seed_and_repeat_as_bounds(tmp_path, layout):
    path = "configs/benchmarks/classic_benchmark_freeze.example.yaml"
    source = layout + "\n"
    _write(tmp_path, path, source)
    assert check_diff(_file_diff(path, source), tmp_path) == []


@pytest.mark.parametrize(
    "setting",
    [
        "variables: {{scenario_seed: {{min: {low}, max: {high}}}}}",
        "base_seed: {seed:#x}",
        "seeds_by_split: {{train: [1001, {seed}]}}",
        "command: 'run-sweep --seeds={seed},1001 --max-steps 256'",
    ],
)
def test_complete_yaml_still_checks_seed_transports(tmp_path, setting):
    path = "configs/benchmarks/pilot.yaml"
    seeds = seed_bands.HELD_OUT_SEEDS
    source = setting.format(seed=min(seeds), low=min(seeds) - 1, high=min(seeds) + 1) + "\n"
    _write(tmp_path, path, source)
    assert check_diff(_file_diff(path, source), tmp_path)


@pytest.mark.parametrize(
    ("path", "config"),
    [
        (
            "configs/training/ppo/dev_delta_recovery_15m.yaml",
            "scenario_sampling:\n  episode_seed_pool: [{seed}, 1001]\n",
        ),
        (
            "configs/policy_search/candidates/planner_selector_v2_diagnostic.yaml",
            "params:\n  selector:\n    hard_seed_values: [{seed}, 1001]\n",
        ),
        (
            "configs/training/predictive/dev_predictive_same_seed_issue_1427_base_seed_manifest.yaml",
            "classic_bottleneck_low: [{seed}, 100100]\n",
        ),
        (
            "configs/training/predictive/training_predictive_hard_seeds_v1.yaml",
            "classic_bottleneck_low: [{seed}, 100100]\n",
        ),
        (
            "configs/policy_search/nominal_sanity_seeds.yaml",
            "classic_bottleneck_low: [{seed}, 1031]\n",
        ),
    ],
)
def test_complete_yaml_checks_seed_lists_used_by_active_launchers(tmp_path, path, config):
    source = config.format(seed=min(seed_bands.HELD_OUT_SEEDS))
    _write(tmp_path, path, source)
    assert [finding.line for finding in check_diff(_file_diff(path, source), tmp_path)] == [
        len(source.splitlines())
    ]


def _write(root: Path, path: str, content: str) -> None:
    file = root / path
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(content)


@pytest.mark.parametrize("path", RELEASE_PATHS)
def test_release_evaluation_block_passes_in_release_manifest(tmp_path: Path, path: str) -> None:
    content = _release_manifest()
    _write(tmp_path, path, content)
    assert check_diff(_file_diff(path, content), tmp_path) == []


@pytest.mark.parametrize("path", RELEASE_PATHS)
def test_release_evaluation_line_marker_passes_in_release_manifest(
    tmp_path: Path, path: str
) -> None:
    content = f"seeds: [111, 112]  # seed-holdout: {RELEASE_KIND}\n"
    _write(tmp_path, path, content)
    assert check_diff(_file_diff(path, content), tmp_path) == []


@pytest.mark.parametrize(
    "path",
    [
        "configs/adversarial/pilot.yaml",
        "configs/benchmarks/other_matrix.yaml",
        "tests/benchmark/test_pilot.yaml",
        "scripts/benchmark/run_pilot.yaml",
    ],
)
def test_release_evaluation_block_rejected_outside_release_manifest(
    tmp_path: Path, path: str
) -> None:
    content = _release_manifest()
    _write(tmp_path, path, content)
    findings = check_diff(_file_diff(path, content), tmp_path)
    assert findings
    assert {finding.path for finding in findings} == {path}
    assert any("outside release manifests" in finding.text for finding in findings)
    assert any(finding.text.startswith("- 111") for finding in findings)


def test_release_evaluation_line_marker_rejected_outside_release_manifest(
    tmp_path: Path,
) -> None:
    path = "tests/benchmark/test_pilot.py"
    added = f"seeds = [111, 112]  # seed-holdout: {RELEASE_KIND}"
    findings = check_diff(_diff(path, added), tmp_path)
    assert len(findings) == 1
    assert "outside release manifests" in findings[0].text


def test_release_evaluation_marker_rejected_even_without_seed(tmp_path: Path) -> None:
    path = "scripts/benchmark/run_pilot.py"
    findings = check_diff(_diff(path, f"# seed-holdout: {RELEASE_KIND} begin"), tmp_path)
    assert len(findings) == 1


def test_release_evaluation_marker_in_release_prefix_lookalike_rejected(tmp_path: Path) -> None:
    path = "configs/benchmarks/releases_extra/example.yaml"
    content = _release_manifest()
    _write(tmp_path, path, content)
    assert check_diff(_file_diff(path, content), tmp_path)


def test_unpaired_release_evaluation_block_rejected(tmp_path: Path) -> None:
    path = RELEASE_PATHS[0]
    content = _release_manifest(closing=False)
    _write(tmp_path, path, content)
    findings = check_diff(_file_diff(path, content), tmp_path)
    assert [finding.text for finding in findings] == ["- 111", "- 112"]


def test_mismatched_release_evaluation_block_rejected(tmp_path: Path) -> None:
    path = RELEASE_PATHS[0]
    content = (
        f"# seed-holdout: {RELEASE_KIND} begin\nseeds:\n  - 111\n# seed-holdout: setup-only end\n"
    )
    _write(tmp_path, path, content)
    assert [finding.text for finding in check_diff(_file_diff(path, content), tmp_path)] == [
        "- 111"
    ]


def test_release_evaluation_block_does_not_exempt_later_seed(tmp_path: Path) -> None:
    path = RELEASE_PATHS[0]
    content = _release_manifest() + "pilot_seeds: [113]\n"
    _write(tmp_path, path, content)
    findings = check_diff(_file_diff(path, content), tmp_path)
    assert [finding.text for finding in findings] == ["pilot_seeds: [113]"]


@pytest.mark.parametrize("kind", ["setup-only", "synthetic-fixture"])
def test_existing_markers_still_work_outside_release_manifests(tmp_path: Path, kind: str) -> None:
    path = "tests/benchmark/test_setup.py"
    content = f"# seed-holdout: {kind} begin\nseed = 111\n# seed-holdout: {kind} end\n"
    _write(tmp_path, path, content)
    diff = f"diff --git a/{path} b/{path}\n+++ b/{path}\n@@ -1,0 +2 @@\n+seed = 111\n"
    assert check_diff(diff, tmp_path) == []
    assert check_diff(_diff(path, f"seed = 111  # seed-holdout: {kind}"), tmp_path) == []


# seed-holdout: synthetic-fixture end

# seed-holdout: synthetic-fixture begin


@pytest.mark.parametrize(
    "reference",
    [
        "seed_set: release_eval_0_0_8",
        "seed_sets_path: configs/benchmarks/seed_sets_0_0_8.yaml",
        "from robot_sf.benchmark.seed_bands import EVAL_SEEDS_0_0_8",
    ],
)
@pytest.mark.parametrize(
    "path",
    [
        "configs/adversarial/new_pilot.yaml",
        "scripts/benchmark/new_pilot.py",
        "robot_sf/new_pilot.py",
    ],
)
def test_new_sealed_names_require_explicit_allowlist(tmp_path, reference, path):
    assert len(check_diff(_diff(path, reference), tmp_path)) == 1


@pytest.mark.parametrize(
    "added",
    [
        "seeds: [50_036]",
        "seeds:\n  - 50_036",
        "seeds:\n  - 0xC374",
        "scenario_seed: {min: 50030, max: 50040}",
        "scenario_seed:\n  min: 50030\n  max: 50040",
        "scenario_seed:\n  low: 0xC36E\n  high: 50_040",
    ],
)
def test_literal_spellings_and_enclosing_yaml_bounds_fail(tmp_path, added):
    path = "configs/adversarial/new_pilot.yaml"
    target = tmp_path / path
    target.parent.mkdir(parents=True)
    target.write_text(added + "\n")
    assert check_diff(_diff(path, added), tmp_path)


def test_added_yaml_bound_uses_unchanged_sibling(tmp_path):
    path = "configs/adversarial/new_pilot.yaml"
    low, high = min(seed_bands.HELD_OUT_SEEDS) - 1, max(seed_bands.HELD_OUT_SEEDS) + 1
    _write(tmp_path, path, f"scenario_seed:\n  min: {low}\n  max: {high}\n")
    diff = f"+++ b/{path}\n@@ -3 +3 @@\n-  max: {low}\n+  max: {high}\n"
    assert [finding.line for finding in check_diff(diff, tmp_path)] == [2]


@pytest.mark.parametrize(
    "path",
    [
        "robot_sf/benchmark/seed_bands.py",
        "robot_sf/benchmark/release_protocol.py",
        "docs/release/0.0.8/decisions.md",
        "configs/benchmarks/seed_sets_0_0_8.yaml",
        "configs/benchmarks/releases/three_width_doorway_release_0_0_8_v1.template.yaml",
        "configs/benchmarks/paper_experiment_matrix_v2_h600_s30_three_width_doorway_v2.yaml",
        "tests/benchmark/test_sealed_source_pins.py",
        "tests/validation/test_seed_hardening.py",
    ],
)
def test_legitimate_sealed_names_are_allowlisted(tmp_path, path):
    assert check_diff(_diff(path, "EVAL_SEEDS_0_0_8"), tmp_path) == []


def test_yaml_bounds_do_not_cross_sibling_keys(tmp_path):
    added = "scenario_seed:\n  min: 50030\nstart_x:\n  max: 50040"
    path = "configs/adversarial/new_pilot.yaml"
    target = tmp_path / path
    target.parent.mkdir(parents=True)
    target.write_text(added + "\n")
    assert check_diff(_diff(path, added), tmp_path) == []


# seed-holdout: synthetic-fixture end


@pytest.mark.parametrize(
    ("path", "added", "context"),
    [
        ("configs/benchmarks/seed_sets_v1.yaml", "my_pilot: [50036, 116]", ""),
        ("configs/benchmarks/seed_sets_v1.yaml", "  - 50036", "dev:\n  - 1001"),
        ("configs/benchmarks/seed_sets_pilot.yaml", "my_pilot:\n  - 50036\n  - 116", ""),
        ("configs/benchmarks/seed_list_pilot.yaml", "my_pilot: [116]", ""),
    ],
)
def test_every_seed_file_value_is_seed_context(tmp_path, path, added, context):
    assert check_diff(_diff(path, added, context=context), tmp_path)


@pytest.mark.parametrize(
    "name", ["EVAL_SEED_SET_0_0_8", "HELD_OUT_SEEDS", "RETIRED_EVAL_SEEDS_0_0_7", "paper_eval_s30"]
)
def test_all_holdout_names_need_allowlist(tmp_path, name):
    assert check_diff(_diff("scripts/benchmark/pilot.py", f"seeds = {name}"), tmp_path)
    assert not check_diff(_diff("tests/benchmark/test_newseeds.py", f"seeds = {name}"), tmp_path)


# seed-holdout: synthetic-fixture begin


@pytest.mark.parametrize(
    ("path", "context", "added"),
    [
        ("configs/adversarial/pilot.json", '"seeds": [', '    "111",'),
        ("configs/adversarial/pilot.json", '"seeds": [\n    "1001",', '    "112"'),
        ("scripts/benchmark/pilot.py", "", 'os.environ["SEEDS"] = "111,112"'),
        ("scripts/benchmark/pilot.py", "", 'os.environ["ROBOT_SF_SEED"] = "113"'),
    ],
)
def test_string_seed_escape_forms_are_reported(
    tmp_path: Path, path: str, context: str, added: str
) -> None:
    """Quoted continuation values and literal environment seeds cannot bypass review."""
    findings = check_diff(_diff(path, added, context=context), tmp_path)
    assert len(findings) == 1
    assert findings[0].path == path
    assert findings[0].text == added.strip()


@pytest.mark.parametrize(
    ("context", "added"),
    [
        ('"counts": [', '    "111",'),
        ('"seeds": [', '    "1001",'),
        ('"seeds": [\n    "1001"\n],\n"counts": [', '    "111",'),
        ("", 'os.environ["COUNTS"] = "111,112"'),
        ("", 'os.environ["SEEDS"] = "1001,1002"'),
    ],
)
def test_string_seed_detection_keeps_unrelated_values_clear(
    tmp_path: Path, context: str, added: str
) -> None:
    """Numeric strings in unrelated lists and development seeds remain admissible."""
    path = "configs/adversarial/pilot.json" if context else "scripts/benchmark/pilot.py"
    assert check_diff(_diff(path, added, context=context), tmp_path) == []


@pytest.mark.parametrize(
    "consumer",
    ["run_map_episode(seed=s)", "execute_episode(seed=s)", "env.reset(\n        seed=s,\n    )"],
)
@pytest.mark.parametrize("complete_file", [False, True])
def test_review_round1_episode_loop_forms(
    tmp_path: Path, consumer: str, complete_file: bool
) -> None:
    """Each accepted episode consumer must reject its own held-out loop variable."""
    path = "scripts/benchmark/pilot.py"
    content = f"for s in range(111, 141):\n    {consumer}\n"
    if complete_file:
        _write(tmp_path, path, content)
    findings = check_diff(_file_diff(path, content), tmp_path)
    assert findings
    assert any(
        "run_map_episode" in f.text or "execute_episode" in f.text or "seed=s" in f.text
        for f in findings
    )


@pytest.mark.parametrize(
    "consumer",
    ["run_map_episode(seed=s)", "execute_episode(seed=s)", "env.reset(\n        seed=s,\n    )"],
)
def test_review_round1_episode_loop_dev_control(tmp_path: Path, consumer: str) -> None:
    """The same consumer forms stay clear on development ranges."""
    path = "scripts/benchmark/pilot.py"
    content = f"for s in range(1001, 1031):\n    {consumer}\n"
    _write(tmp_path, path, content)
    assert check_diff(_file_diff(path, content), tmp_path) == []


@pytest.mark.parametrize(
    "content",
    [
        "for s in range(111, 141):\n    record_count(s)\nrun_map_episode(1001)\n",
        "for count in range(111, 141):\n    execute_episode(dev_seed)\n",
        "for count in range(111, 141):\n    env.reset(seed=dev_seed)\n",
        "for s in range(111, 141):\n    record_count(s)\nfor s in range(1001, 1031):\n    execute_episode(s)\n",
    ],
)
def test_review_round1_loop_binding_control(tmp_path: Path, content: str) -> None:
    """A nearby call or another loop must not consume an unrelated held-out range."""
    path = "scripts/benchmark/pilot.py"
    _write(tmp_path, path, content)
    assert check_diff(_file_diff(path, content), tmp_path) == []


@pytest.mark.parametrize("complete_file", [False, True])
def test_review_round1_multiline_environment_literal(tmp_path: Path, complete_file: bool) -> None:
    """A parenthesized literal seed value must be rejected across line breaks."""
    path = "scripts/benchmark/pilot.py"
    content = 'os.environ["SEEDS"] = (\n    "111,112"\n)\n'
    if complete_file:
        _write(tmp_path, path, content)
    findings = check_diff(_file_diff(path, content), tmp_path)
    assert findings
    assert any('"111,112"' in f.text for f in findings)


@pytest.mark.parametrize(("key", "value"), [("SEEDS", "1001,1002"), ("COUNTS", "111,112")])
def test_review_round1_multiline_environment_control(tmp_path: Path, key: str, value: str) -> None:
    """Development seeds and unrelated literal environment keys remain clear."""
    path = "scripts/benchmark/pilot.py"
    content = f'os.environ["{key}"] = (\n    "{value}"\n)\n'
    _write(tmp_path, path, content)
    assert check_diff(_file_diff(path, content), tmp_path) == []


@pytest.mark.parametrize(
    "consumer",
    ["run_map_episode(s)", "execute_episode(s)", "env.reset(\n            seed=s,\n        )"],
)
def test_review_round2_added_heldout_loop_after_indented_existing_block(tmp_path, consumer):
    path = "scripts/benchmark/pilot.py"
    prefix = (
        "def run_map_episode(seed): pass\ndef execute_episode(seed): pass\ndef pilot(env):\n    if env is not None:\n"
        + "        prepare_env(env)\n" * 21
    )
    added = "    for s in range(111, 141):\n        " + consumer + "\n"
    source = prefix + added
    ast.parse(source)  # entire changed file is ordinary valid Python
    file = tmp_path / path
    file.parent.mkdir(parents=True)
    file.write_text(source)
    start = len(prefix.splitlines()) - 2
    lines = added.splitlines()
    diff = f"diff --git a/{path} b/{path}\n--- a/{path}\n+++ b/{path}\n@@ -{start},3 +{start},{3 + len(lines)} @@\n"
    diff += "".join(" " + line + "\n" for line in prefix.splitlines()[-3:])
    diff += "".join("+" + line + "\n" for line in lines)
    findings = check_diff(diff, tmp_path)
    assert findings, (
        "literal held-out range feeds an accepted episode consumer but was missed with full file context"
    )


def test_review_round2_indented_environment_literal_diff_only(tmp_path):
    path = "scripts/benchmark/pilot.py"
    source = 'def setup():\n    os.environ["SEEDS"] = (\n        "111,112"\n    )\n'
    ast.parse(source)
    diff = (
        f"diff --git a/{path} b/{path}\n--- /dev/null\n+++ b/{path}\n@@ -0,0 +1,4 @@\n"
        + "".join("+" + line + "\n" for line in source.splitlines())
    )
    findings = check_diff(diff, tmp_path)
    assert findings, (
        "indented literal environment seed assignment missed in documented diff-only mode"
    )


@pytest.mark.parametrize(
    "consumer",
    ["run_map_episode(s)", "execute_episode(s)", "env.reset(\n            seed=s,\n        )"],
)
def test_review_round2_same_indented_loop_context_with_dev_seeds(tmp_path, consumer):
    path = "scripts/benchmark/pilot.py"
    prefix = (
        "def run_map_episode(seed): pass\ndef execute_episode(seed): pass\ndef pilot(env):\n    if env is not None:\n"
        + "        prepare_env(env)\n" * 21
    )
    added = "    for s in range(1001, 1031):\n        " + consumer + "\n"
    file = tmp_path / path
    file.parent.mkdir(parents=True)
    file.write_text(prefix + added)
    lines = added.splitlines()
    start = len(prefix.splitlines()) - 2
    diff = (
        f"diff --git a/{path} b/{path}\n+++ b/{path}\n@@ -{start},3 +{start},{3 + len(lines)} @@\n"
    )
    diff += "".join(" " + line + "\n" for line in prefix.splitlines()[-3:])
    diff += "".join("+" + line + "\n" for line in lines)
    assert check_diff(diff, tmp_path) == []


@pytest.mark.parametrize("key,value", [("SEEDS", "1001,1002"), ("COUNTS", "111,112")])
def test_review_round2_same_indented_environment_with_safe_values(tmp_path, key, value):
    path = "scripts/benchmark/pilot.py"
    source = f'def setup():\n    os.environ["{key}"] = (\n        "{value}"\n    )\n'
    diff = f"diff --git a/{path} b/{path}\n+++ b/{path}\n@@ -0,0 +1,4 @@\n" + "".join(
        "+" + line + "\n" for line in source.splitlines()
    )
    assert check_diff(diff, tmp_path) == []


@pytest.mark.parametrize("seed_range", ["111, 141", "50036, 50038"])
def test_review_round2_real_runner_positional_seed_argument(tmp_path, seed_range):
    # Verify the actual committed API: scenario_params first, seed second.
    tree = ast.parse((Path(__file__).parents[2] / "robot_sf/benchmark/runner.py").read_text())
    signature = next(
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "run_episode"
    )
    assert [a.arg for a in signature.args.args[:2]] == ["scenario_params", "seed"]
    path = "scripts/benchmark/pilot.py"
    _write(
        tmp_path,
        "robot_sf/benchmark/runner.py",
        (Path(__file__).parents[2] / "robot_sf/benchmark/runner.py").read_text(),
    )
    source = (
        "from robot_sf.benchmark.runner import run_episode\n"
        + f"for s in range({seed_range}):\n    run_episode({{}}, s)\n"
    )
    file = tmp_path / path
    file.parent.mkdir(parents=True)
    file.write_text(source)
    diff = f"diff --git a/{path} b/{path}\n+++ b/{path}\n@@ -0,0 +1,3 @@\n" + "".join(
        "+" + line + "\n" for line in source.splitlines()
    )
    assert check_diff(diff, tmp_path), (
        "real runner consumes sealed/retired seed as its second positional argument"
    )


def test_review_round2_real_runner_positional_dev_seed_argument(tmp_path):
    path = "scripts/benchmark/pilot.py"
    source = "from robot_sf.benchmark.runner import run_episode\nfor s in range(1001, 1031):\n    run_episode({}, s)\n"
    file = tmp_path / path
    file.parent.mkdir(parents=True)
    file.write_text(source)
    diff = f"diff --git a/{path} b/{path}\n+++ b/{path}\n@@ -0,0 +1,3 @@\n" + "".join(
        "+" + line + "\n" for line in source.splitlines()
    )
    assert check_diff(diff, tmp_path) == []


@pytest.mark.parametrize(
    ("definition", "consumer", "reject"),
    [
        ("def run_episode(scenario_params, seed): pass", "run_episode({}, s)", True),
        ("def run_episode(scenario_params, seed): pass", "run_episode(s, 1001)", False),
        ("def execute_episode(data, *, seed): pass", "execute_episode({}, seed=s)", True),
        ("def execute_episode(data, *, seed): pass", "execute_episode(s, seed=1001)", False),
        ("def run_map_episode(data, seed, /): pass", "run_map_episode({}, s)", True),
        ("", "execute_episode(s)", False),
        ("", "run_map_episode(s)", False),
        ("", "run_episode(s)", False),
        ("", "execute_episode(seed=s)", True),
        ("", "run_map_episode(seed=s)", True),
        ("", "run_episode(seed=s)", True),
        ("def run_episode(data, seed): pass", "run_episode(*data, s)", False),
        ("def run_episode(seed): pass\nrun_episode = other", "run_episode(s)", False),
        ("def record_count(seed): pass", "record_count(s)", False),
    ],
)
@pytest.mark.parametrize("complete_file", [False, True])
def test_signature_binding_contract(tmp_path, definition, consumer, reject, complete_file):
    """Only the named seed parameter may bind a positional loop variable."""
    path = "scripts/benchmark/pilot.py"
    source = definition + "\nfor s in range(111, 141):\n    " + consumer + "\n"
    if complete_file:
        _write(tmp_path, path, source)
    assert bool(check_diff(_file_diff(path, source), tmp_path)) == reject


@pytest.mark.parametrize(
    ("import_line", "consumer"),
    [
        ("from robot_sf.benchmark.runner import run_episode as play", "play({}, s)"),
        ("import robot_sf.benchmark.runner as runner", "runner.run_episode({}, s)"),
        ("import robot_sf.benchmark.runner", "robot_sf.benchmark.runner.run_episode({}, s)"),
    ],
)
def test_imported_runner_alias_binding(tmp_path, import_line, consumer):
    """Imported aliases use the actual second seed parameter, without importing code."""
    path = "scripts/benchmark/pilot.py"
    _write(
        tmp_path,
        "robot_sf/benchmark/runner.py",
        (Path(__file__).parents[2] / "robot_sf/benchmark/runner.py").read_text(),
    )
    source = import_line + "\nfor s in range(111, 141):\n    " + consumer + "\n"
    _write(tmp_path, path, source)
    assert check_diff(_file_diff(path, source), tmp_path)


# seed-holdout: synthetic-fixture end


# seed-holdout: synthetic-fixture begin


def _preservation_inventory(tmp_path, entry):
    path = "tests/fixtures/active_config_seed_exclusions.json"
    payload = {"configs/benchmarks/seed_sets_0_0_8.yaml": entry}
    text = json.dumps(payload, indent=2)
    target = tmp_path / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text)
    return path, text


def test_preservation_hash_inventory_path_is_metadata(tmp_path):
    """A fingerprint key names a recorded file, not an executable seed transport."""
    path, text = _preservation_inventory(
        tmp_path, {"sha256": "a" * 64, "reason": "immutable historical source"}
    )
    assert not check_diff(_diff(path, text), tmp_path)


@pytest.mark.parametrize("extra", [{"seed": 123}, {"command": "run --seed 123"}])
def test_preservation_inventory_rejects_executable_fields(tmp_path, extra):
    """A path-key exception cannot hide seed/command payloads in the registry."""
    path, text = _preservation_inventory(
        tmp_path, {"sha256": "a" * 64, "reason": "immutable source", **extra}
    )
    assert check_diff(_diff(path, text), tmp_path)


def test_preservation_inventory_reason_rejects_executable_seed(tmp_path):
    """Only path keys are metadata; embedded seed commands remain guarded."""
    path, text = _preservation_inventory(tmp_path, {"sha256": "a" * 64, "reason": "run --seed 123"})
    assert check_diff(_diff(path, text), tmp_path)


def test_preservation_inventory_invalid_fingerprint_is_not_exempt(tmp_path):
    """Malformed fingerprints cannot provide a release-reference exception."""
    path, text = _preservation_inventory(
        tmp_path, {"sha256": "not-a-hash", "reason": "immutable source"}
    )
    assert check_diff(_diff(path, text), tmp_path)


def test_other_inventory_path_does_not_gain_exception(tmp_path):
    """The exception is specific to the source-preservation inventory's schema."""
    _, text = _preservation_inventory(tmp_path, {"sha256": "a" * 64, "reason": "immutable source"})
    assert check_diff(_diff("tests/fixtures/other_registry.json", text), tmp_path)


# seed-holdout: synthetic-fixture end


def test_real_preservation_inventory_path_is_metadata():
    """CI's real inventory, including its legacy annotation, remains inert metadata."""
    root = Path(__file__).resolve().parents[2]
    path = "tests/fixtures/active_config_seed_exclusions.json"
    lines = (root / path).read_text().splitlines()
    number = next(
        i for i, line in enumerate(lines, 1) if '"configs/benchmarks/seed_sets_0_0_8.yaml"' in line
    )
    diff = (
        f"diff --git a/{path} b/{path}\n+++ b/{path}\n"
        f"@@ -0,0 +{number},1 @@\n+{lines[number - 1]}\n"
    )
    assert not check_diff(diff, root)


def test_preservation_inventory_structured_annotation_is_not_exempt(tmp_path):
    """An optional text annotation cannot become an executable nested payload."""
    path, text = _preservation_inventory(
        tmp_path,
        {"sha256": "a" * 64, "reason": "immutable source", "annotation": {"command": "run"}},
    )
    assert check_diff(_diff(path, text), tmp_path)


def versions(mode, lo, hi):
    bounds = f"b: &b {{min: {lo}, max: {hi}}}\n"
    dev = "d: &d {min: 1001, max: 1003}\n"
    if mode == "range_alias_continuation":
        before = bounds + "variables:\n  scenario_seed:\n    {min: 1001, max: 1003}\n"
        after = bounds + "variables:\n  scenario_seed:\n    *b\n"
    elif mode == "flow_merge_sequence_continuation":
        before = bounds + dev + "variables:\n  scenario_seed:\n    <<: [\n      *d\n    ]\n"
        after = before.replace("      *d", "      *b,\n      *d")
    elif mode == "block_merge_sequence_continuation":
        before = bounds + dev + "variables:\n  scenario_seed:\n    <<:\n      - *d\n"
        after = before.replace("      - *d", "      - *b\n      - *d")
    elif mode == "bound_alias":
        before = (
            f"l: &l {lo}\nh: &h {hi}\nvariables:\n  scenario_seed:\n    min: {hi}\n    max: *h\n"
        )
        after = before.replace(f"    min: {hi}", "    min: *l")
    else:
        before = bounds + "variables:\n  scenario_seed:\n    min: 1001\n    max: 1003\n"
        after = bounds + "variables:\n  scenario_seed:\n    ? <<\n    : *b\n"
    return before, after


def parse(source):
    values = {name: {"min": 0, "max": 1} for name in ("start_x", "start_y", "goal_x", "goal_y")}
    values.update(yaml.safe_load(source)["variables"])
    return SearchSpaceConfig.from_mapping(values).scenario_seed


def overlaps(bounds):
    return any(bounds.min <= s <= bounds.max for s in seed_bands.HELD_OUT_SEEDS)


@pytest.mark.parametrize("band", ["RETIRED_EVAL_SEEDS_0_0_7", "EVAL_SEEDS_0_0_8"])
@pytest.mark.parametrize(
    "mode",
    [
        "range_alias_continuation",
        "flow_merge_sequence_continuation",
        "block_merge_sequence_continuation",
        "bound_alias",
        "explicit_merge_key",
    ],
)
def test_inherited_range_alias_requires_refusal(tmp_path, band, mode):
    seeds = getattr(seed_bands, band)
    before, after = versions(mode, min(seeds) - 1, max(seeds) + 1)
    assert not overlaps(parse(before)), "baseline must not activate held-out ranges"
    assert overlaps(parse(after)), "consumer must actually resolve a held-out range"
    path = "configs/probe.yaml"
    (tmp_path / "configs").mkdir()
    target = tmp_path / path
    diff = "".join(
        difflib.unified_diff(
            before.splitlines(True),
            after.splitlines(True),
            fromfile="a/" + path,
            tofile="b/" + path,
        )
    )
    _, dev_after = versions(mode, 1001, 1003)
    target.write_text(dev_after)
    assert not overlaps(parse(dev_after))
    target.write_text(after)
    assert check_diff(diff, tmp_path), "valid inherited held-out range passed the diff guard"


@pytest.mark.parametrize(
    "source",
    [
        "value: &v 1001\n",
        "value: &v [1001, 1003]\n",
        "value: &v {x: 1001}\n",
        "value: &v\n  - 1001\ncopy: *v\n",
        "value: &v {x: 1001}\nother: {<<: *v}\n",
        "value: &v {x: 1001}\nother:\n  ? <<\n  : *v\n",
    ],
)
def test_new_yaml_indirection_is_refused_even_with_dev_values(tmp_path, source):
    path = "configs/probe.yaml"
    _write(tmp_path, path, source)
    findings = check_diff(_file_diff(path, source), tmp_path)
    assert findings
    assert all(f.path == path and f.line > 0 for f in findings)
    assert any("indirection is not allowed in seed-bearing configs" in f.text for f in findings)


@pytest.mark.parametrize(
    "source",
    [
        "value: '&v *v <<'\n",
        'value: "*v"\n',
        "# &v *v <<\nvalue: 1001\n",
        "value: |\n  &v *v <<\n",
    ],
)
def test_yaml_indirection_lookalikes_are_plain_text(tmp_path, source):
    path = "configs/probe.yaml"
    _write(tmp_path, path, source)
    assert check_diff(_file_diff(path, source), tmp_path) == []


@pytest.mark.parametrize("band", ["RETIRED_EVAL_SEEDS_0_0_7", "EVAL_SEEDS_0_0_8"])
@pytest.mark.parametrize(
    "shape",
    [
        "scenario_seed: '{seed}'",
        "scenario_seed: '{seed}.0'",
        "scenario_seed: {seed}.0",
        "scenario_seed:\n  - '{seed}'",
        "scenario_seed: ['{low}', '{high}']",
        "scenario_seed: {{start: '{low}', stop: '{high}'}}",
        "scenario_seed: {{min: '{low}', max: '{high}'}}",
        "scenario_seed: {{low: '{low}', high: '{high}'}}",
        "scenario_seed: {{start: '{low}', end: '{high}'}}",
        "scenario_seed: {{lower: '{low}', upper: '{high}'}}",
        "scenario_seed: {{first: '{low}', last: '{high}'}}",
        "scenario_seed: ['{low}.5', '{high}.5']",
        "scenario_seed: {{min: {low}.5, max: {high}.5}}",
    ],
)
def test_yaml_resolved_seed_values_refuse_holdout(tmp_path, band, shape):
    seeds = getattr(seed_bands, band)
    source = shape.format(seed=min(seeds), low=min(seeds) - 1, high=max(seeds) + 1) + "\n"
    path = "configs/probe.yaml"
    _write(tmp_path, path, source)
    assert check_diff(_file_diff(path, source), tmp_path)


def test_yaml_semantics_inspect_unchanged_values_in_changed_file(tmp_path):
    path = "configs/probe.yaml"
    seed = min(seed_bands.HELD_OUT_SEEDS)
    before = f"scenario_seed: '{seed}'\nlabel: old\n"
    after = before.replace("old", "new")
    _write(tmp_path, path, after)
    diff = "".join(
        difflib.unified_diff(
            before.splitlines(True),
            after.splitlines(True),
            fromfile="a/" + path,
            tofile="b/" + path,
        )
    )
    assert check_diff(diff, tmp_path)


@pytest.mark.parametrize("source", ["value: [\n", "value: !unknown 1001\n"])
def test_yaml_unparseable_document_fails_closed(tmp_path, source):
    path = "configs/probe.yaml"
    _write(tmp_path, path, source)
    assert check_diff(_file_diff(path, source), tmp_path)


@pytest.mark.parametrize("change", ["unrelated", "anchor", "alias", "merge", "heldout", "range"])
def test_yaml_base_indirection_must_remain_byte_identical(tmp_path, change, monkeypatch):
    path = "configs/probe.yaml"
    before = "value: &v {min: 1001, max: 1003}\ncopy: *v\nmerged: {<<: *v}\nlabel: old\n"
    _write(tmp_path, path, before)
    for args in (
        ["init", "-q"],
        ["add", path],
        ["-c", "user.name=Test", "-c", "user.email=test@example.invalid", "commit", "-qm", "base"],
    ):
        subprocess.run(["git", "-C", str(tmp_path), *args], check=True, capture_output=True)
    after = before.replace("old", "new")
    if change == "anchor":
        after = after.replace("&v", "&v ")
    elif change == "alias":
        after = after.replace("copy: *v", "copy:  *v")
    elif change == "merge":
        after = after.replace("<<:", "<< :")
    elif change == "heldout":
        seed = min(seed_bands.HELD_OUT_SEEDS)
        after += f"scenario_seed: '{seed}'\n"
    elif change == "range":
        after = after.replace("1001", "110").replace("1003", "142")
    _write(tmp_path, path, after)
    subprocess.run(["git", "-C", str(tmp_path), "add", path], check=True, capture_output=True)
    subprocess.run(
        [
            "git",
            "-C",
            str(tmp_path),
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.invalid",
            "commit",
            "-qm",
            "change",
        ],
        check=True,
        capture_output=True,
    )
    from scripts.validation import check_seed_holdout_diff as guard

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("sys.argv", ["guard", "--base-ref", "HEAD^", "--head-ref", "HEAD"])
    assert guard.main() == (0 if change == "unrelated" else 1)


# seed-holdout: synthetic-fixture end
