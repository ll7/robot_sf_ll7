"""Tests for the issue #3079 Package B manifest-driven comparison pipeline."""

from __future__ import annotations

import copy
import hashlib
import json
import shutil
from dataclasses import replace
from pathlib import Path

import pytest
import yaml

from robot_sf.adversarial.config import SearchConfig
from robot_sf.benchmark.adversarial.adversarial_package_b_confirmation import (
    build_package_b_confirmation_sidecar,
    validate_package_b_confirmation,
)
from robot_sf.benchmark.adversarial.adversarial_package_b_preflight import (
    preflight_package_b_manifest,
)
from robot_sf.benchmark.adversarial.adversarial_package_b_report import validate_package_b_report
from robot_sf.evidence.writers import write_text
from scripts.tools.compare_adversarial_samplers import (
    SamplerComparisonRow,
    build_comparison_payload,
    load_package_b_manifest,
    render_durable_comparison_table,
    run_sampler_comparison,
)
from scripts.tools.run_adversarial_package_b import main as run_package_b_main

REPO_ROOT = Path(__file__).resolve().parents[2]
SHIPPED_MANIFEST = REPO_ROOT / "configs/adversarial/issue_3079_package_b_budget_matched.yaml"
ISSUE_5326_MANIFEST = REPO_ROOT / "configs/adversarial/issue_5326_objective_comparison.yaml"


def _development_search_space(source: Path, destination: Path) -> Path:
    """Keep candidate geometry bounds while constraining real episodes to development seeds."""
    payload = yaml.safe_load(source.read_text(encoding="utf-8"))
    payload["variables"]["scenario_seed"] = {"min": 1001, "max": 1030}
    write_text(destination, "# AI-GENERATED NEEDS-REVIEW\n" + yaml.safe_dump(payload))
    return destination


def _empirical_scenario_template(source: Path, destination: Path) -> Path:
    """Keep the established failure witness on its 0.45 m test plant."""
    payload = yaml.safe_load(source.read_text(encoding="utf-8"))
    payload["scenarios"][0]["robot_config"]["radius"] = 0.45
    destination.write_text(yaml.safe_dump(payload), encoding="utf-8")
    return destination


EMPIRICAL_ROOT_SEED = 1003
# TODO: import the canonical bands from robot_sf.benchmark.seed_bands when it
# lands on main. These are the retired and sealed 0.0.8 evaluation seeds.
_HELD_OUT_RETIRED = frozenset(range(111, 141))
_HELD_OUT_0_0_8 = frozenset(
    {
        50036,
        50140,
        50331,
        50403,
        50813,
        51339,
        51709,
        51767,
        52094,
        52175,
        52257,
        52671,
        52850,
        52971,
        53020,
        53198,
        53239,
        53636,
        53671,
        53779,
        55022,
        55379,
        55568,
        56170,
        56966,
        57077,
        57113,
        57494,
        57943,
        59019,
    }
)


def _assert_empirical_candidate_seeds_safe(
    config: SearchConfig, objectives: tuple[str, ...], root_seed: int
) -> None:
    """Check actual sampler draws without stepping before empirical evaluation."""
    rows = run_sampler_comparison(
        config=replace(config, output_dir=config.output_dir / "seed-preview"),
        sampler_names=("random",),
        objective_names=objectives,
        synthetic=True,
        budgets=(16,),
        seeds=(root_seed,),
    )
    for row in rows:
        candidates = json.loads(Path(row.manifest_path).read_text(encoding="utf-8"))["candidates"]
        assert len(candidates) == 16
        candidate_seeds = [item["candidate"]["scenario_seed"] for item in candidates]
        forbidden = sorted(set(candidate_seeds) & (_HELD_OUT_RETIRED | _HELD_OUT_0_0_8))
        assert not forbidden, f"held-out scenario seeds drawn before empirical run: {forbidden}"


def _copy_pipeline_fixture(tmp_path: Path) -> Path:
    """Build a minimal repository-shaped fixture for the end-to-end pipeline test."""
    relative_paths = (
        "configs/adversarial/issue_3079_package_b_budget_matched.yaml",
        "configs/adversarial/crossing_ttc_space.yaml",
        "configs/research/research_package_registry_issue_3057.yaml",
        "configs/scenarios/templates/crossing_ttc.yaml",
        "scripts/tools/compare_adversarial_samplers.py",
    )
    for relative_path in relative_paths:
        source = REPO_ROOT / relative_path
        target = tmp_path / relative_path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    return tmp_path / relative_paths[0]


def test_manifest_drives_27_cell_budget_matched_run(tmp_path: Path) -> None:
    """The committed manifest produces exactly the 27-cell Package-B matrix."""
    config, objectives, samplers, budgets, seeds = load_package_b_manifest(SHIPPED_MANIFEST)
    config = replace(config, output_dir=tmp_path / "comparison")
    report_json = tmp_path / "report.json"
    rows = run_sampler_comparison(
        config=config,
        sampler_names=samplers,
        objective_names=objectives,
        synthetic=True,
        budgets=budgets,
        seeds=seeds,
    )

    payload = build_comparison_payload(
        rows=rows,
        objectives=objectives,
        budgets=budgets,
        seeds=seeds,
    )
    report_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    gate = validate_package_b_report(report_json)
    assert gate.ready is True
    assert gate.matrix["observed_row_count"] == 27
    assert gate.status == "ready_for_empirical_review"


def test_package_b_pipeline_produces_artifacts_and_passes_gates(tmp_path: Path) -> None:
    """The orchestrator emits the durable report + confirmation and both gates pass."""
    manifest = _copy_pipeline_fixture(tmp_path)
    summary_path = tmp_path / "pipeline-summary.json"
    assert (
        run_package_b_main(
            [
                "--manifest",
                str(manifest),
                "--repo-root",
                str(tmp_path),
                "--output",
                str(summary_path),
                "--fail-closed",
            ]
        )
        == 0
    )
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["stage"] == "complete"
    assert summary["preflight_ready"] is True
    assert summary["report_gate"]["ready"] is True
    assert summary["confirmation_gate"]["ready"] is True

    report_path = tmp_path / summary["report_json"]
    confirmation_path = tmp_path / summary["confirmation_json"]
    assert report_path.exists()
    assert confirmation_path.exists()


def test_confirmation_sidecar_is_censored_and_artifact_bound(tmp_path: Path) -> None:
    """The confirmation sidecar marks every cell censored and binds to the report sha."""
    config, objectives, samplers, budgets, seeds = load_package_b_manifest(SHIPPED_MANIFEST)
    config = replace(config, output_dir=tmp_path / "comparison")
    report_json = tmp_path / "report.json"
    rows = run_sampler_comparison(
        config=config,
        sampler_names=samplers,
        objective_names=objectives,
        synthetic=True,
        budgets=budgets,
        seeds=seeds,
    )
    report_json.write_text(
        json.dumps(
            build_comparison_payload(
                rows=rows,
                objectives=objectives,
                budgets=budgets,
                seeds=seeds,
            ),
            indent=2,
        ),
        encoding="utf-8",
    )

    confirmation_path = tmp_path / "confirmation.json"
    sidecar = build_package_b_confirmation_sidecar(report_json, confirmation_path=confirmation_path)
    sidecar.write()
    assert confirmation_path.exists()

    gate = validate_package_b_confirmation(report_json, confirmation_path)
    assert gate.ready is True
    assert gate.status == "ready_for_confirmed_failure_review"
    assert gate.matrix["confirmed_failure_count"] == 0
    assert gate.matrix["censored_row_count"] == 27
    assert gate.matrix["observed_row_count"] == 27
    sidecar_payload = json.loads(confirmation_path.read_text(encoding="utf-8"))
    assert all(not key.startswith("_") for row in sidecar_payload["rows"] for key in row)


def test_manifest_paths_resolve_against_explicit_repo_root(tmp_path: Path, monkeypatch) -> None:
    """Manifest paths stay valid when the caller's working directory differs."""
    monkeypatch.chdir(tmp_path)
    config, _objectives, _samplers, _budgets, _seeds = load_package_b_manifest(
        SHIPPED_MANIFEST,
        repo_root=REPO_ROOT,
    )

    assert config.scenario_template == REPO_ROOT / "configs/scenarios/templates/crossing_ttc.yaml"
    assert config.search_space_path == REPO_ROOT / "configs/adversarial/crossing_ttc_space.yaml"
    assert config.output_dir == REPO_ROOT / "output/adversarial/issue_3079_package_b"


def test_synthetic_run_preserves_adversarial_candidate_state_fixture(tmp_path: Path) -> None:
    """Synthetic artifacts retain the candidate state used by the adversarial search."""
    config, objectives, _samplers, _budgets, _seeds = load_package_b_manifest(SHIPPED_MANIFEST)
    config = replace(config, output_dir=tmp_path / "comparison")
    rows = run_sampler_comparison(
        config=config,
        sampler_names=("random",),
        objective_names=objectives,
        synthetic=True,
        budgets=(16,),
        seeds=(1101,),
    )

    manifest = json.loads(Path(rows[0].manifest_path).read_text(encoding="utf-8"))
    candidate = manifest["candidates"][0]
    scenario_path = Path(candidate["scenario_yaml_path"])
    scenario_payload = yaml.safe_load(scenario_path.read_text(encoding="utf-8"))
    stored_candidate = scenario_payload["scenarios"][0]["metadata"]["adversarial_candidate"]
    assert stored_candidate["start"] == candidate["candidate"]["start"]
    assert stored_candidate["goal"] == candidate["candidate"]["goal"]
    episode_path = Path(candidate["episode_record_path"])
    episode = json.loads(episode_path.read_text(encoding="utf-8").splitlines()[0])
    assert episode["seed"] == candidate["candidate"]["scenario_seed"]


def test_committed_manifest_preflights_before_run() -> None:
    """The shipped manifest passes the fail-closed preflight used by the pipeline."""
    result = preflight_package_b_manifest(SHIPPED_MANIFEST, repo_root=REPO_ROOT)
    assert result.ready is True


def test_issue_5326_manifest_loads_both_objectives() -> None:
    """Issue #5326 manifest honors its top-level objectives list (temporal_robustness + baseline).

    The committed config declares a two-objective comparison; the loader must surface both
    objectives so the signed robustness objective is actually compared against the baseline
    ``worst_case_snqi``. A single-objective manifest must still load for backward compatibility.
    """
    config, objectives, samplers, budgets, seeds = load_package_b_manifest(
        ISSUE_5326_MANIFEST, repo_root=REPO_ROOT
    )
    assert set(objectives) == {"worst_case_snqi", "temporal_robustness"}
    assert "temporal_robustness" in config.objective or config.objective in objectives
    assert samplers == ("random", "coordinate", "optuna", "cmaes")
    assert budgets == (16, 32, 64)
    assert seeds == (1101, 2202, 3303)


def test_issue_5326_manifest_drives_multi_objective_synthetic_run(tmp_path: Path) -> None:
    """The issue #5326 manifest produces rows for both objectives under matched budgets."""
    config, objectives, samplers, budgets, seeds = load_package_b_manifest(
        ISSUE_5326_MANIFEST, repo_root=REPO_ROOT
    )
    config = replace(config, output_dir=tmp_path / "comparison")
    rows = run_sampler_comparison(
        config=config,
        sampler_names=samplers,
        objective_names=objectives,
        synthetic=True,
        budgets=budgets,
        seeds=seeds,
    )
    observed = {row.objective for row in rows}
    assert observed == set(objectives)
    # 2 objectives x 4 samplers x 3 budgets x 3 seeds == 72 diagnostic cells.
    assert len(rows) == 72
    for row in rows:
        assert Path(row.manifest_path).exists()
        assert row.best_valid_objective is not None


def test_issue_5326_canonical_example_command_emits_durable_table(tmp_path: Path) -> None:
    """The canonical issue #5326 example_command emits the durable comparison table artifact.

    The issue Definition of Done requires a durable table that records exclusions, failures,
    and the stop-rule decision. This exercises the exact command the committed config declares
    (``--manifest ... --repo-root . --out-json ... --out-md ...``) on a temporary repo-shaped
    copy and asserts both the JSON report and the markdown table are written with both
    objectives, the stop-rule decision, and signed-property annotations.
    """
    # 5326 manifest references scenario-template / search-space assets relative to
    # --repo-root; stage a repo-shaped fixture so the canonical command runs CPU-synthetic.
    for relative_path in (
        "configs/adversarial/issue_5326_objective_comparison.yaml",
        "configs/adversarial/crossing_ttc_space.yaml",
        "configs/scenarios/templates/crossing_ttc.yaml",
    ):
        source = REPO_ROOT / relative_path
        target = tmp_path / relative_path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    report_json = tmp_path / "out/report.json"
    table_md = tmp_path / "out/comparison_table.md"

    from scripts.tools.compare_adversarial_samplers import main as compare_main

    argv = [
        "--manifest",
        "configs/adversarial/issue_5326_objective_comparison.yaml",
        "--repo-root",
        str(tmp_path),
        "--synthetic",
        "--out-json",
        str(report_json),
        "--out-md",
        str(table_md),
    ]
    assert compare_main(argv) == 0
    assert report_json.is_file()
    assert table_md.is_file()

    report = json.loads(report_json.read_text(encoding="utf-8"))
    assert set(report["objectives"]) == {"worst_case_snqi", "temporal_robustness"}
    assert len(report["rows"]) == 72

    table = table_md.read_text(encoding="utf-8")
    assert "## Adversarial sampler comparison (diagnostic tier)" in table
    assert "Stop-rule decision" in table
    assert "not paper-facing benchmark evidence" in table
    assert "Execution mode: `CPU-synthetic`" in table
    assert "matched CPU-synthetic budgets" in table
    assert "| temporal_robustness |" in table
    assert "| worst_case_snqi |" in table
    # Baseline objective shows no signed sidecar; signed objective is annotated.
    assert "| - |" in table


def test_durable_table_labels_empirical_mode_without_claiming_synthetic() -> None:
    """Persisted empirical comparisons must not inherit a synthetic-only label."""
    row = SamplerComparisonRow(
        objective="constraints_first_lexicographic_v1",
        sampler="random",
        budget=16,
        seed=1101,
        manifest_path="",
        best_bundle_path=None,
        best_objective_value=0.0,
        best_valid_objective=0.0,
        num_candidates=16,
        num_valid_candidates=16,
        num_invalid_candidates=0,
        num_failed_evaluations=0,
        invalid_candidate_rate=0.0,
        first_failure_iteration=None,
        certified_valid_failure_count=0,
        replayable_valid_failure_count=0,
        replay_success_rate=None,
        fallback_candidate_count=0,
        degraded_candidate_count=0,
        held_out_family_yield=None,
        held_out_family_status="not_evaluated_narrow_archive",
        caveats=(),
    )
    table = render_durable_comparison_table(
        report_path=None,
        rows=[row],
        objectives=[row.objective],
        budget_grid=[16],
        seeds=[1101],
        execution_mode="empirical",
    )

    assert "Execution mode: `CPU-empirical`" in table
    assert "matched CPU-empirical budgets" in table
    assert "CPU-synthetic" not in table
    assert "Issue #5326" not in table


def test_render_stored_comparison_reuses_json_without_running_search(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The render-only mode must reproduce a report without new evaluations."""
    from scripts.tools import compare_adversarial_samplers as compare_module

    row = SamplerComparisonRow(
        objective="constraints_first_lexicographic_v1",
        sampler="random",
        budget=16,
        seed=1101,
        manifest_path="",
        best_bundle_path=None,
        best_objective_value=0.0,
        best_valid_objective=0.0,
        num_candidates=16,
        num_valid_candidates=16,
        num_invalid_candidates=0,
        num_failed_evaluations=0,
        invalid_candidate_rate=0.0,
        first_failure_iteration=None,
        certified_valid_failure_count=0,
        replayable_valid_failure_count=0,
        replay_success_rate=None,
        fallback_candidate_count=0,
        degraded_candidate_count=0,
        held_out_family_yield=None,
        held_out_family_status="not_evaluated_narrow_archive",
        caveats=("finite-budget diagnostic only",),
    )
    source_json = tmp_path / "comparison.json"
    source_json.write_text(
        json.dumps(
            build_comparison_payload(
                rows=[row],
                objectives=[row.objective],
                budgets=[row.budget],
                seeds=[row.seed],
            )
        ),
        encoding="utf-8",
    )

    def unexpected_search(**_kwargs: object) -> list[SamplerComparisonRow]:
        pytest.fail("render-only mode must not execute search")

    monkeypatch.setattr(compare_module, "run_sampler_comparison", unexpected_search)
    output_md = tmp_path / "comparison.md"
    provenance_json = tmp_path / "render_provenance.json"
    assert (
        compare_module.main(
            [
                "--repo-root",
                str(tmp_path),
                "--render-existing-json",
                str(source_json),
                "--render-execution-mode",
                "empirical",
                "--out-md",
                str(output_md),
                "--render-provenance-json",
                str(provenance_json),
            ]
        )
        == 0
    )

    report = output_md.read_text(encoding="utf-8")
    provenance = json.loads(provenance_json.read_text(encoding="utf-8"))
    assert "Execution mode: `CPU-empirical`" in report
    assert "CPU-synthetic" not in report
    assert provenance["search_or_simulation_rerun"] is False
    assert provenance["row_count"] == 1
    assert provenance["comparison_sha256"] == hashlib.sha256(source_json.read_bytes()).hexdigest()


@pytest.mark.parametrize("collision", ["input_markdown", "input_provenance", "markdown_provenance"])
def test_render_stored_comparison_rejects_aliased_paths_before_writing(
    tmp_path: Path, collision: str
) -> None:
    """Input and generated artifacts must have distinct file identities."""
    from scripts.tools import compare_adversarial_samplers as compare_module

    source = tmp_path / "comparison.json"
    source.write_text(
        json.dumps(
            build_comparison_payload(
                rows=[], objectives=["worst_case_snqi"], budgets=[16], seeds=[1101]
            )
        ),
        encoding="utf-8",
    )
    original = source.read_bytes()
    output = tmp_path / "comparison.md"
    provenance = tmp_path / "render_provenance.json"
    if collision == "input_markdown":
        output = source
    elif collision == "input_provenance":
        provenance = source
    else:
        provenance = output

    with pytest.raises(ValueError, match="paths must be distinct"):
        compare_module.render_stored_comparison(
            comparison_path=source,
            output_path=output,
            provenance_path=provenance,
            repo_root=tmp_path,
            execution_mode="synthetic",
        )

    assert source.read_bytes() == original
    if output != source:
        assert not output.exists()
    if provenance not in {source, output}:
        assert not provenance.exists()


def test_render_stored_comparison_rejects_hardlink_alias_before_writing(tmp_path: Path) -> None:
    """Distinct path spellings that share an inode cannot overwrite the input."""
    from scripts.tools import compare_adversarial_samplers as compare_module

    source = tmp_path / "comparison.json"
    source.write_text(
        json.dumps(
            build_comparison_payload(
                rows=[], objectives=["worst_case_snqi"], budgets=[16], seeds=[1101]
            )
        ),
        encoding="utf-8",
    )
    original = source.read_bytes()
    output_alias = tmp_path / "comparison-alias.md"
    output_alias.hardlink_to(source)

    with pytest.raises(ValueError, match="paths must be distinct"):
        compare_module.render_stored_comparison(
            comparison_path=source,
            output_path=output_alias,
            provenance_path=None,
            repo_root=tmp_path,
            execution_mode="synthetic",
        )

    assert source.read_bytes() == original


def test_render_stored_comparison_rejects_symlink_alias_before_writing(tmp_path: Path) -> None:
    """A symlinked destination cannot turn the stored input into Markdown."""
    from scripts.tools import compare_adversarial_samplers as compare_module

    source = tmp_path / "comparison.json"
    source.write_text(
        json.dumps(
            build_comparison_payload(
                rows=[], objectives=["worst_case_snqi"], budgets=[16], seeds=[1101]
            )
        ),
        encoding="utf-8",
    )
    original = source.read_bytes()
    output_alias = tmp_path / "comparison-alias.md"
    output_alias.symlink_to(source)

    with pytest.raises(ValueError, match="paths must be distinct"):
        compare_module.render_stored_comparison(
            comparison_path=source,
            output_path=output_alias,
            provenance_path=None,
            repo_root=tmp_path,
            execution_mode="synthetic",
        )

    assert source.read_bytes() == original


def test_issue_5326_orchestrator_writes_durable_table_when_declared(tmp_path: Path) -> None:
    """The Package-B orchestrator emits the durable markdown table when the manifest declares it.

    Closes the last CPU-achievable DoD item: the canonical durable report artifact must include
    the comparison table, not only the JSON report. The 3079 manifest now declares
    ``durable_table_md``; the orchestrator must pass ``--out-md`` through and surface the path.
    """
    from scripts.tools.run_adversarial_package_b import main as run_package_b_main

    manifest = _copy_pipeline_fixture(tmp_path)
    summary_path = tmp_path / "pipeline-summary.json"
    assert (
        run_package_b_main(
            [
                "--manifest",
                str(manifest),
                "--repo-root",
                str(tmp_path),
                "--output",
                str(summary_path),
                "--fail-closed",
            ]
        )
        == 0
    )
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["stage"] == "complete"
    table_md = tmp_path / summary["durable_table_md"]
    assert table_md.is_file()
    assert "## Adversarial sampler comparison (diagnostic tier)" in table_md.read_text(
        encoding="utf-8"
    )


def test_3079_manifest_still_single_objective_backward_compatible() -> None:
    """The issue #3079 manifest (base_config.objective only) still loads one objective."""
    config, objectives, _samplers, _budgets, _seeds = load_package_b_manifest(
        SHIPPED_MANIFEST, repo_root=REPO_ROOT
    )
    assert objectives == ("worst_case_snqi",)
    assert config.objective == "worst_case_snqi"


def test_manifest_with_duplicate_objectives_is_rejected(tmp_path: Path) -> None:
    """A manifest declaring duplicate objectives must fail closed, not collapse a cell."""
    source = yaml.safe_load(ISSUE_5326_MANIFEST.read_text(encoding="utf-8"))
    duped = copy.deepcopy(source)
    duped["objectives"] = ["worst_case_snqi", "worst_case_snqi"]
    manifest_path = tmp_path / "dup_objectives.yaml"
    manifest_path.write_text(yaml.safe_dump(duped), encoding="utf-8")
    with pytest.raises(ValueError, match="must not contain duplicates"):
        load_package_b_manifest(manifest_path, repo_root=REPO_ROOT)


def test_empirical_cpu_run_produces_certified_replayable_failures(tmp_path: Path) -> None:
    """The real CPU benchmark evaluator yields certified, replayable failures without Slurm/GPU.

    This exercises the ``synthetic=False`` evaluation path (CPU ``pysocialforce`` runner) on a
    reduced matrix (one sampler, one budget, one seed) and asserts the acceptance-criteria metrics
    populate and at least one candidate reaches a certified, replayable valid failure. It proves
    the issue #3079 campaign is CPU-achievable; the full 27-cell empirical run is the same path
    scaled up. Prior cheap-lane workers BLOCKED on a false "requires Slurm/GPU" premise; the
    executor here verifies that premise against the actual code path.

    Private pedestrian streams change the old global-RNG realization. Episodes
    stay restricted to development seeds 1001..1030, and synthetic preview checks
    both held-out bands before empirical evaluation.
    """
    config, objectives, _samplers, _budgets, _seeds = load_package_b_manifest(SHIPPED_MANIFEST)
    development_space = _development_search_space(
        config.search_space_path, tmp_path / "development_space.yaml"
    )
    config = replace(
        config,
        output_dir=tmp_path / "comparison",
        search_space_path=development_space,
        search_space=type(config.search_space).from_file(development_space),
        scenario_template=_empirical_scenario_template(
            config.scenario_template, tmp_path / "crossing_ttc.yaml"
        ),
    )
    _assert_empirical_candidate_seeds_safe(config, objectives, EMPIRICAL_ROOT_SEED)
    rows = run_sampler_comparison(
        config=config,
        sampler_names=("random",),
        objective_names=objectives,
        synthetic=False,
        budgets=(16,),
        seeds=(EMPIRICAL_ROOT_SEED,),
    )
    assert len(rows) == 1
    row = rows[0]
    assert row.num_candidates == 16
    # The real evaluator certifies candidates and emits behavioral attributions (collision etc.).
    assert row.certified_valid_failure_count >= 1
    # Replay paths exist because the empirical evaluator writes scenario/episode/trajectory bundles.
    assert row.replayable_valid_failure_count >= 1
    assert row.replay_success_rate == pytest.approx(1.0)
    assert row.first_failure_iteration is not None
    assert Path(row.manifest_path).is_file()


def test_empirical_and_synthetic_flags_are_mutually_exclusive() -> None:
    """The CLI must reject requesting both the empirical and synthetic evaluators."""
    from scripts.tools.compare_adversarial_samplers import main as compare_main

    with pytest.raises(SystemExit):
        compare_main(
            [
                "--manifest",
                str(SHIPPED_MANIFEST),
                "--repo-root",
                str(REPO_ROOT),
                "--empirical",
                "--synthetic",
                "--out-json",
                "/tmp/opencode/pb_cli_r.json",
            ]
        )


def test_package_b_orchestrator_empirical_flag_runs_real_evaluator(tmp_path: Path) -> None:
    """The ``--empirical`` CLI flag drives the real CPU evaluator end to end.

    Runs the comparison CLI on a temporary repo-shaped copy with a reduced manifest (one
    sampler, one budget, one seed) in empirical mode and asserts it completes, writes the
    report artifact, and the report records at least one certified, replayable valid failure.
    This locks in the CPU-achievable path that prior cheap-lane workers wrongly BLOCKED as
    Slurm/GPU-only; the full 27-cell empirical campaign is the same driver scaled up.
    """
    manifest = _copy_pipeline_fixture(tmp_path)
    space = tmp_path / "configs/adversarial/crossing_ttc_space.yaml"
    _development_search_space(space, space)
    template = tmp_path / "configs/scenarios/templates/crossing_ttc.yaml"
    _empirical_scenario_template(template, template)
    # Shrink the matrix so the CPU empirical run stays fast under test. The compare CLI does
    # not enforce the preflight's fixed 27-cell contract, so a reduced manifest runs here.
    payload = yaml.safe_load(manifest.read_text(encoding="utf-8"))
    payload["budget_grid"] = [16]
    # Use the same synthetic-checked dev root as the direct evaluator test.
    payload["repeated_seeds"] = [EMPIRICAL_ROOT_SEED]
    payload["samplers"] = ["random"]
    manifest.write_text(yaml.safe_dump(payload), encoding="utf-8")
    config, objectives, *_ = load_package_b_manifest(manifest, repo_root=tmp_path)
    _assert_empirical_candidate_seeds_safe(config, objectives, EMPIRICAL_ROOT_SEED)

    report_json = tmp_path / "report.json"
    table_md = tmp_path / "comparison_table.md"
    from scripts.tools.compare_adversarial_samplers import main as compare_main

    assert (
        compare_main(
            [
                "--manifest",
                str(manifest),
                "--repo-root",
                str(tmp_path),
                "--empirical",
                "--out-json",
                str(report_json),
                "--out-md",
                str(table_md),
            ]
        )
        == 0
    )
    assert report_json.is_file()
    report = json.loads(report_json.read_text(encoding="utf-8"))
    assert len(report["rows"]) == 1
    row = report["rows"][0]
    assert row["certified_valid_failure_count"] >= 1
    assert row["replayable_valid_failure_count"] >= 1
