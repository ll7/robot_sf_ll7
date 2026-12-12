"""Minimal pytest configuration: headless graphics + slow test timing.

Rewritten to purge legacy pytest_sessionfinish hook with invalid signature.
"""

from __future__ import annotations

import importlib
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Callable

try:
    import triton  # noqa: F401
except ImportError:
    pass

import pytest

from robot_sf.common.artifact_paths import ensure_canonical_tree
from robot_sf.common.seed import _set_torch_deterministic_algorithms
from robot_sf.nav.global_route import GlobalRoute
from robot_sf.nav.map_config import MapDefinition
from robot_sf.planner import ClassicGlobalPlanner, ClassicPlannerConfig
from tests.support.process_teardown import reap_matching_descendants
from tests.support.pytest_temproot import (
    clean_stale_process_roots,
    is_pid_running,
)
from tests.support.pytest_temproot import pytest_process_root as _pytest_process_root

try:
    from tests.perf_utils.policy import PerformanceBudgetPolicy
    from tests.perf_utils.reporting import SlowTestSample, format_report, generate_report
except Exception:  # pragma: no cover - perf utils optional in some contexts
    PerformanceBudgetPolicy = None  # type: ignore[assignment]
    SlowTestSample = None  # type: ignore[assignment]
    format_report = None  # type: ignore[assignment]
    generate_report = None  # type: ignore[assignment]

if TYPE_CHECKING:
    from collections.abc import Generator

PROJECT_ROOT = Path(__file__).resolve().parent.parent
root_str = str(PROJECT_ROOT)
if root_str not in sys.path:
    sys.path.insert(0, root_str)


_is_pid_running = is_pid_running


def _clean_stale_proc_dirs(wt_dir: Path) -> None:
    """Clean up process temproot directories whose PID is no longer running."""
    clean_stale_process_roots(wt_dir)


def _setup_isolated_pytest_temproot() -> None:
    """Isolate pytest temporary directory root per worktree and process.

    Prevents cross-session temporary directory cleanup collisions and PytestWarning (rm_rf)
    cleanup warnings when multiple pytest sessions run concurrently.
    """
    configured_temproot = os.environ.get("PYTEST_DEBUG_TEMPROOT")
    if configured_temproot:
        _clean_stale_proc_dirs(Path(configured_temproot).parent)
        return
    for arg in sys.argv:
        if arg.startswith("--basetemp"):
            return

    temproot = _pytest_process_root(PROJECT_ROOT, os.getpid())
    _clean_stale_proc_dirs(temproot.parent)
    temproot.mkdir(parents=True, exist_ok=True)
    os.environ["PYTEST_DEBUG_TEMPROOT"] = str(temproot)


_setup_isolated_pytest_temproot()


def _drop_host_bash_startup_hook() -> None:
    """Keep a host Bash startup hook out of the shell scripts that tests run.

    Bash sources the file named by ``BASH_ENV`` before every non-interactive script, so
    a host hook that edits PATH or sources files under HOME would undo the PATH and HOME
    a test chose for its child (for example a PATH without ``uv``). Tests that exercise a
    hook set ``BASH_ENV`` explicitly in the child environment.
    """
    os.environ.pop("BASH_ENV", None)


_drop_host_bash_startup_hook()


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    """Reap leaked nested pytest children and clean up process temproot."""
    del session, exitstatus
    enabled = (
        os.environ.get("ROBOT_SF_TEST_ENV") == "licca"
        or os.environ.get("ROBOT_SF_REAP_LEAKED_PYTEST_CHILDREN") == "1"
    )
    if enabled:
        reaped = reap_matching_descendants(command_substrings=("pytest",), grace_seconds=2.0)
        if reaped:
            print(
                "robot_sf pytest teardown reaped leaked child processes: "
                + ", ".join(str(pid) for pid in reaped),
                file=sys.stderr,
            )

    temproot_env = os.environ.get("PYTEST_DEBUG_TEMPROOT")
    if temproot_env and Path(temproot_env) == _pytest_process_root(PROJECT_ROOT, os.getpid()):
        temproot_path = Path(temproot_env)
        if temproot_path.exists():
            shutil.rmtree(temproot_path, ignore_errors=True)


def _import_torch_optional():
    """Import torch if available in the environment, returning None on failure."""
    try:
        return importlib.import_module("torch")  # type: ignore
    except Exception:  # pragma: no cover - torch optional in some envs
        return None


def _import_matplotlib_optional():
    """Import matplotlib if available in the environment, returning None on failure."""
    try:
        return importlib.import_module("matplotlib")  # type: ignore
    except Exception:  # pragma: no cover - matplotlib optional in some envs
        return None


def _snapshot_torch_determinism(torch_module):
    """Snapshot determinism-related flags for PyTorch and cuDNN backends.

    Args:
        torch_module: Loaded PyTorch module from which to capture deterministic settings.

    Returns:
        Dictionary mapping determinism flag names to their pre-test captured values.
    """
    state: dict[str, object | None] = {
        "algos": None,
        "cudnn_backend": None,
        "cudnn_det": None,
        "cudnn_bench": None,
    }
    if hasattr(torch_module, "are_deterministic_algorithms_enabled"):
        try:
            state["algos"] = bool(torch_module.are_deterministic_algorithms_enabled())
        except Exception:  # pragma: no cover - defensive capture
            state["algos"] = None
    cudnn_backend = getattr(getattr(torch_module, "backends", None), "cudnn", None)
    state["cudnn_backend"] = cudnn_backend
    if cudnn_backend is not None:
        state["cudnn_det"] = getattr(cudnn_backend, "deterministic", None)
        state["cudnn_bench"] = getattr(cudnn_backend, "benchmark", None)
    return state


def _apply_nondeterministic(torch_module, cudnn_backend):
    """Apply non-deterministic settings to PyTorch and cuDNN for stress testing.

    Args:
        torch_module: Loaded PyTorch module to configure.
        cudnn_backend: PyTorch cuDNN backend object to configure, or None.
    """
    try:
        _set_torch_deterministic_algorithms(torch_module, False)
        if cudnn_backend is not None:
            cudnn_backend.deterministic = False  # type: ignore[attr-defined]
            cudnn_backend.benchmark = True  # type: ignore[attr-defined]
    except Exception:  # pragma: no cover - best effort guard
        pass


def _restore_torch_determinism(torch_module, state):
    """Restore previously captured PyTorch and cuDNN determinism flags.

    Args:
        torch_module: Loaded PyTorch module whose settings should be restored.
        state: State dictionary captured by ``_snapshot_torch_determinism``.
    """
    try:
        prev_algos = state.get("algos")
        cudnn_backend = state.get("cudnn_backend")
        if prev_algos is not None:
            _set_torch_deterministic_algorithms(torch_module, bool(prev_algos))
        if cudnn_backend is not None:
            prev_det = state.get("cudnn_det")
            prev_bench = state.get("cudnn_bench")
            if prev_det is not None:
                cudnn_backend.deterministic = prev_det  # type: ignore[attr-defined]
            if prev_bench is not None:
                cudnn_backend.benchmark = prev_bench  # type: ignore[attr-defined]
    except Exception:  # pragma: no cover - best effort restore
        pass


@pytest.fixture(scope="session", autouse=True)
def headless_pygame_environment() -> Generator[None, None, None]:
    """Force pygame/matplotlib to run headlessly for the duration of the test session."""
    originals: dict[str, str | None] = {
        "DISPLAY": os.environ.get("DISPLAY"),
        "SDL_VIDEODRIVER": os.environ.get("SDL_VIDEODRIVER"),
        "MPLBACKEND": os.environ.get("MPLBACKEND"),
        "SDL_AUDIODRIVER": os.environ.get("SDL_AUDIODRIVER"),
        "PYGAME_HIDE_SUPPORT_PROMPT": os.environ.get("PYGAME_HIDE_SUPPORT_PROMPT"),
    }
    os.environ.update(
        {
            "DISPLAY": "",
            "SDL_VIDEODRIVER": "dummy",
            "MPLBACKEND": "Agg",
            "SDL_AUDIODRIVER": "dummy",
            "PYGAME_HIDE_SUPPORT_PROMPT": "hide",
        },
    )
    yield
    for k, v in originals.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v


@pytest.fixture(scope="session", autouse=True)
def reroute_artifact_root(tmp_path_factory: pytest.TempPathFactory) -> Generator[None, None, None]:
    """Override ROBOT_SF_ARTIFACT_ROOT so tests keep the repo tree clean.

    Args:
        tmp_path_factory: Pytest factory used to create a persistent temp directory.
    """
    original = os.environ.get("ROBOT_SF_ARTIFACT_ROOT")
    if original:
        ensure_canonical_tree(original)
        yield
        return

    override_dir = tmp_path_factory.mktemp("robot_sf_artifacts")
    os.environ["ROBOT_SF_ARTIFACT_ROOT"] = str(override_dir)
    ensure_canonical_tree(override_dir)
    try:
        yield
    finally:
        os.environ.pop("ROBOT_SF_ARTIFACT_ROOT", None)


@pytest.fixture(scope="session", autouse=True)
def writable_headless_caches(
    tmp_path_factory: pytest.TempPathFactory,
) -> Generator[None, None, None]:
    """Provide writable cache directories for matplotlib/fontconfig-backed imports."""
    cache_root = tmp_path_factory.mktemp("robot_sf_test_cache")
    mpl_dir = cache_root / "mplconfig"
    xdg_dir = cache_root / "xdg_cache"
    mpl_dir.mkdir(parents=True, exist_ok=True)
    xdg_dir.mkdir(parents=True, exist_ok=True)

    originals: dict[str, str | None] = {
        "MPLCONFIGDIR": os.environ.get("MPLCONFIGDIR"),
        "XDG_CACHE_HOME": os.environ.get("XDG_CACHE_HOME"),
    }
    os.environ["MPLCONFIGDIR"] = str(mpl_dir)
    os.environ["XDG_CACHE_HOME"] = str(xdg_dir)
    try:
        yield
    finally:
        for key, value in originals.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


@pytest.fixture
def isolated_ci_wrapper_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Let shell-contract fixtures own wrapper inputs instead of the hosting job.

    Keep CI/runner identity intact so hosted-only behavior remains exercised.
    Each test can set the environment, worker, shard, CUDA and selection inputs it needs.
    """
    for key in (
        "VIRTUAL_ENV",
        "UV_PROJECT_ENVIRONMENT",
        "ROBOT_SF_EXPLICIT_VENV_OVERRIDE",
        "PYTEST_ADDOPTS",
        "PYTEST_NUM_WORKERS",
        "PYTEST_XDIST_DIST",
        "PYTEST_FAST_FAIL",
        "PYTEST_ORDER_MODE",
        "PYTEST_SHARD_COUNT",
        "PYTEST_SHARD_INDEX",
        "ROBOT_SF_SHARD_INCLUDE_SLOW",
        "ROBOT_SF_TEST_LANE",
        "ROBOT_SF_CUDA_RUNTIME_STATUS",
        "ROBOT_SF_AFFECTED_BASE_REF",
        "ROBOT_SF_AFFECTED_SELECTION_FILE",
        "ROBOT_SF_AFFECTED_TEST_PATHS",
        "ROBOT_SF_PYTEST_COVERAGE",
        "PR_READY_SERIAL_FALLBACK",
    ):
        monkeypatch.delenv(key, raising=False)


@pytest.fixture(autouse=True)
def torch_nondeterministic_guard():  # type: ignore[missing-return-type-doc]
    """Ensure torch deterministic algorithms aren't forced across the suite."""

    torch_module = _import_torch_optional()
    if torch_module is None:
        yield
        return

    state = _snapshot_torch_determinism(torch_module)
    _apply_nondeterministic(torch_module, state.get("cudnn_backend"))

    try:
        yield
    finally:
        _restore_torch_determinism(torch_module, state)


@pytest.fixture(autouse=True)
def matplotlib_rcparams_isolation():  # type: ignore[missing-return-type-doc]
    """Restore matplotlib rcParams after each test.

    Production render paths mutate global rcParams (notably savefig.bbox via
    the latex style helper); without isolation, fixed-canvas assertions in
    unrelated suites flip depending on xdist worker execution order
    (issue #9411).
    """

    matplotlib_module = _import_matplotlib_optional()
    if matplotlib_module is None:
        yield
        return

    # Some production modules configure style at import time (for example
    # ``robot_sf.research.extractor_report`` sets ``savefig.bbox``). Taking a
    # context snapshot here would preserve that already-polluted value and
    # make the fixture order-dependent. Normalize to Matplotlib's canonical
    # defaults at both boundaries instead.
    defaults = matplotlib_module.rcParamsDefault.copy()
    matplotlib_module.rcParams.update(defaults)
    try:
        yield
    finally:
        matplotlib_module.rcParams.update(defaults)


@pytest.fixture(scope="session")
def perf_policy():  # type: ignore[missing-return-type-doc]
    """Provide session-scoped performance budget policy or fallback envelope."""
    if PerformanceBudgetPolicy is not None:
        try:
            return PerformanceBudgetPolicy()
        except Exception:  # pragma: no cover
            pass

    class _Fallback:  # pragma: no cover - only used when perf utils missing
        """Fallback performance policy used only when ``tests.perf_utils`` is unavailable.

        Mirrors the public ``PerformanceBudgetPolicy`` contract (soft/hard envelopes,
        CI vs local thresholds, and xdist contention handling) so the slow-test report
        still works in minimal environments.
        """

        soft_threshold_seconds = 20.0
        hard_timeout_seconds = 60.0
        report_count = 10
        relax_env_var = "ROBOT_SF_PERF_RELAX"
        xdist_contention_multiplier = 3.0

        def is_under_xdist(self) -> bool:
            """Return whether the suite runs under pytest-xdist parallel workers.

            Returns:
                True when ``PYTEST_XDIST_WORKER`` is set to a non-empty worker id.
            """
            worker = os.environ.get("PYTEST_XDIST_WORKER")
            return bool(worker) and worker.strip() != ""

        def effective_soft_threshold(self, *, ci: bool = False) -> float:
            """Compute the soft performance threshold, widened under xdist contention.

            In CI the base soft threshold is used as-is; locally it is halved so the
            minimal off-CI runs stay fast. When running under pytest-xdist the soft
            threshold is multiplied by ``xdist_contention_multiplier`` (capped at 90
            percent of the hard timeout) to absorb parallel-worker scheduling jitter.

            Args:
                ci: When True, use the full ``soft_threshold_seconds`` instead of the
                    halved local soft threshold.

            Returns:
                The effective soft threshold in seconds.
            """
            base = self.soft_threshold_seconds if ci else (self.soft_threshold_seconds / 2.0)
            if self.is_under_xdist():
                return min(base * self.xdist_contention_multiplier, self.hard_timeout_seconds * 0.9)
            return base

        def classify(self, duration_seconds: float):
            """Classify a measured test duration against the soft/hard envelopes.

            Args:
                duration_seconds: Measured wall-clock duration of a single test in
                    seconds.

            Returns:
                ``"hard"`` when the duration reaches or exceeds the hard timeout,
                ``"soft"`` when it reaches or exceeds the soft threshold, otherwise
                ``"none"``.
            """
            if duration_seconds >= self.hard_timeout_seconds:
                return "hard"
            if duration_seconds >= self.soft_threshold_seconds:
                return "soft"
            return "none"

    return _Fallback()


_SLOW_SAMPLES: list[tuple[str, float]] = []


# Retain main's registrations as historical data; explicit markers now own slow admission.
_LEGACY_FAST_PATH_FRAGMENTS = (
    "tests/common/",
    "tests/contract/",
    "tests/factories/",
    "tests/guard/",
    "tests/scenario_certification/",
    "tests/sensor/",
    "tests/sim/",
    "tests/training/",
    "tests/unit/",
)
_LEGACY_FAST_FILE_PREFIXES = (
    "test_action_adapters",
    "test_campaign_arm_admission",
    "test_config_validation",
    "test_environment_factory_signatures",
    "test_error_policy",
    "test_map_runner",
    "test_planner",
    "test_range_sensor",
    "test_seed_utils",
    "test_types",
)
_LEGACY_FAST_FILES = {
    "tests/dev/test_common_setup_venv_profile.py",
    # Force validity reduction checks use small fixed NumPy arrays.
    "test_robot_force_presence.py",
    # Seed inventories and campaign resume planning use deterministic fixtures.
    "test_camera_ready_resume_jobs.py",
    "test_seed_hardening.py",
    # Runtime refusal, source-pin and static caller contracts do not simulate episodes.
    "test_camera_ready_campaign.py",
    "test_refresh_packet_working_tree_pins.py",
    "test_reference_guard_exemptions.py",
    "test_reference_guarded_imports.py",
    "test_runtime_seed_guard.py",
    "test_run_camera_ready_benchmark.py",
    "test_scenario_thumbnails.py",
    "test_ecosystem_contract.py",
    "test_snqi_context_reference_policy_fields.py",
    "test_snqi_execution_context.py",
    "test_snqi_context_fix_round.py",
    # Provenance/version observation uses retained bytes and fake packages; no episodes.
    "test_benchmark_result_provenance.py",
    # Retained-row acquisition/determinism proof; no environment reset or step.
    "test_snqi_v2_acquisition_evidence.py",
    # CI setup contracts use fake transports and must run on PRs (#10116).
    "test_ci_uv_install_retry.py",
    "test_ci_uv_sync_diag.py",
    "test_ci_uv_sync_retry.py",
    # Static CI bootstrap contracts: <4 s combined, no environment episodes (#10116).
    "test_ci_helpers.py",
    "test_ci_driver_contract.py",
    # Real shard-collection and SDL isolation checks: ~8 s, no simulation.
    "test_ci_shard_balance.py",
    "test_release_notes_gate.py",
    "test_release_notes_mint.py",
    "test_bicycle_planner_physics.py",
    "test_bicycle_creep_safety.py",
    "test_limited_reverse.py",
    "test_check_docs_evidence_integrity.py",
    # D-083 source-bound release admission records workers without reset or step.
    "test_release_campaign_authority.py",
    # Exact-repeat resolution verifies retained data and identities without simulation.
    "test_exact_repeat_campaign.py",
    # Historical schedule bytes are static; its native episodes are explicitly slow.
    "test_scheduled_campaign_compatibility.py",
    # Authored-budget and historical-identity contracts resolve inputs without stepping.
    "test_campaign_horizon_contracts.py",
    "test_release_decision_ledgers.py",
    # Main CI repair guards: filesystem/Sphinx and stubbed diagnostic contracts.
    # The full real-site build keeps its explicit slow marker.
    "test_sphinx_strict_build.py",
    "test_check_broad_exceptions.py",
    "test_doorway_release_acceptance.py",
    # Train coverage repair: deterministic SA-CADRL checkpoint capacity (#10008).
    "test_socnav_sacadrl_module.py",
    # Train coverage repair: deterministic physical PPO drive contracts (#9995).
    "test_runner_ppo_drive_observation.py",
    # Train coverage repair: deterministic explicit bootstrap defaults (#10019).
    "test_unit_edge_cases.py",
    # Train coverage repair: deterministic resume job identity contracts (#10029).
    "test_resume_plan.py",
    # Campaign integrity/resume contracts use static rows and mocked runner seams.
    "test_cmpfix_integrity.py",
    "test_campaign_resume_scheduler.py",
    "test_camera_ready_campaign_characterization.py",
    # Train coverage repair: deterministic PPO action contracts (#9995).
    "test_ppo_action_semantics.py",
    # author decision of 2026-10-01 (0.0.8 ledger: plain PPO arm replaced by the release-robot retrain): registry and release-resolver checks with stub inference and no episodes.
    "test_ppo_release_robot_binding.py",
    # TRAIN1 deterministic benchmark contracts from PR #10019.
    "test_multi_amv.py",
    "test_rank_metrics.py",
    "test_scenario_difficulty.py",
    # Optional encoder import contracts execute isolated modules without episodes.
    "test_optional_moviepy_imports.py",
    # Runner isolation and resource contracts must run before a PR changes CI.
    "test_self_hosted_routing.py",
    # Constructor-state, optimized-guard, and inventory drift checks must run on
    # PR shards when planner code or shared provenance inputs change.
    "test_diagnostics_conformance.py",
    "test_optimized_assert_guards.py",
    "test_issue_5303_search_promotion_contract_v2.py",
    "test_issue_7330_assert_inventory.py",
    "test_issue_7331_benchmark_namespace_inventory.py",
    "test_coverage_paths_remap.py",
    # Static runtime-copy admission: small Git fixtures, no environment or episode.
    "test_sealed_runtime_sources.py",
    "test_mintorder_contract.py",
    "test_mintorder_binding.py",
    "test_heldout_seed_guard.py",
    "test_emergent_wall_geometry.py",
    # Generator contracts construct scenes without stepping an environment.
    "test_scenario_generator.py",
    # Rehearsal pipeline and release audit regressions use dev-seed row fixtures
    # and offline files; keep their real campaign branches covered in PR CI.
    "test_pipefix_pipeline.py",
    "test_scan_release_audit.py",
    # #10063 static full-rectangle audit; no planner/environment steps.
    "test_release_spawn_goal_overlap.py",
    "test_check_scenario_archetype_geometry.py",
    "test_scenario_validation_waivers.py",
    # Scenario/map sampling and reserved-polygon regressions use dev seeds and
    # authored geometry without environment steps; include them in PR coverage.
    "test_scenario_map_review_fixes.py",
    "test_reserved_zone_polygons.py",
    # Clearance and LiDAR tracking contracts use fixed arrays without environment steps.
    "test_clearance_geometry.py",
    "test_lidar_tracked_agents.py",
    # FX3 uses real release checkpoints and static SVG pose checks without episodes.
    "test_fx3_static_recovery.py",
    "test_release_horizons.py",
    # Step-trace invariant contracts inspect synthetic rows without simulation steps.
    "test_step_trace_invariants.py",
    # Doorway safe-failure contracts classify synthetic rows without planner steps.
    "test_infeasible_probe_safe_failure.py",
    # Scenario-admissibility tests exercise deterministic candidate, manifest,
    # materialization, and provenance contracts used by the adversarial search.
    "test_scenario_admissibility.py",
    # Issue #9651 search-consumer contracts use a fake sampler/certifier and do
    # not construct a simulator; keep the changed search adapter in PR coverage.
    "test_search.py",
    # MAP-Elites QD unit tests inject candidate evaluations and are CPU-only.
    "test_issue_5308_qd.py",
    # Map migration/source-capture tests use local SVG fixtures only.
    "test_map_migration.py",
    # Scenario-cache profiler tests use synthetic data and patched loaders; keep
    # the changed cache instrumentation covered in the fast lane.
    "test_perf_scenario_cache.py",
    # Social-force v2 planner contracts (issue #9724) are deterministic adapter
    # checks on synthetic grids; the four episode tests stay marked slow.
    "test_issue_9724_social_force_resolution_independent.py",
    # FXB regressions replay captured dev observation bytes; no map episodes.
    "test_issue_10007_fxb.py",
    # The #9645 constraints-first objective is a pure episode projection/scoring
    # contract; run it in PR shards so changed objective branches receive coverage.
    "test_constraints_first_lexicographic_objective.py",
    # VV-3 bounded metamorphic tests, including the release-arm episodes, run in
    # the default lane; none is marked slow, so PR shards execute all of them.
    "test_grid_resolution_invariance.py",
    "test_mirror_symmetry.py",
    "test_pedestrian_removal.py",
    "test_planner_unit_consistency.py",
    "test_replay_determinism.py",
    # Issue #9759 map-reflection and route-waypoint checks use in-memory maps and
    # synthetic grids; keep their changed transform/planner branches in fast shards.
    "test_release_map_mirror.py",
    "test_grid_route.py",
    # Adversarial evidence packet and gallery tests are deterministic fixture
    # contracts for replay provenance, materialization, and report schemas.
    "test_replay_gallery.py",
    "test_search_evidence_packet.py",
    # Recorded episode figure tests use pinned fixture traces and deterministic
    # render inputs; keep changed replay materialization coverage in PR shards.
    "test_episode_replay_figure.py",
    # Telemetry replay alignment and export checks use synthetic samples and
    # arrays, so they provide deterministic coverage for replay consumers.
    "test_replay.py",
    # socnav_sampling bounded_v2 contracts (issues #9727, #9746) are deterministic
    # planner checks on synthetic grids; the two episode replays stay marked slow.
    "test_issue_9727_socnav_sampling.py",
    # Bounded robot-force contracts cover capture, post-hoc reconstruction, and
    # legacy compatibility; include them in PR changed-line coverage shards.
    "test_robot_attributable_force.py",
    # Grid-time trajectory-mode risk tests are deterministic estimator/schema
    # contracts and provide exact-head changed-line coverage for #9813.
    "test_trajectory_mode_risk.py",
    # The changed-test routing audit is itself fast, deterministic CI policy coverage.
    "test_check_fast_lane_routing.py",
    # Force-residual predictor tests are deterministic synthetic contracts and
    # must cover the changed planner-visible prediction module in PR shards.
    "test_force_residual_intent_predictor.py",
    # Guarded-PPO and Risk-DWA planner tests use synthetic observations and
    # adapters; keep their planner contracts and frame checks in PR shards.
    "test_guarded_ppo.py",
    "test_risk_dwa.py",
    "test_no_admissible_recovery.py",
    "test_no_admissible_recovery_trace.py",
    # Surface-distance pedestrian-term contracts include deterministic rollout
    # and construction-validation checks; keep changed lines in PR shards.
    "test_socnav_ped_surface_v3.py",
    # ScenarioBelief projection tests are deterministic identity and data-contract
    # checks; keep them in PR shards so changed-line coverage sees the adapter.
    "test_identity_safe_scenario_belief.py",
    # Benchmark Auditor record and journal tests are deterministic schema,
    # provenance, and persistence contracts for BA-03 (issue #9484).
    # Benchmark Auditor release-bound coverage tests are deterministic
    # denominator, protocol, and receipt contracts for BA-04 (issue #9487).
    "test_audit_coverage.py",
    "test_audit_codex.py",
    "test_audit_codex_app_server.py",
    "test_audit_contracts.py",
    "test_audit_findings_similarity.py",
    "test_audit_github.py",
    # BA-05 immutable-issue publication tests are deterministic append-only
    # reconciliation contracts; keep them in the exact-head fast lane so the
    # changed GitHub sync implementation receives hosted coverage.
    "test_audit_github_append_only.py",
    # Bounded GitHub REST provider contracts are deterministic pagination,
    # accounting, and redaction checks; keep changed coverage in fast shards.
    "test_audit_github_rest.py",
    # Benchmark Auditor queue tests are deterministic policy, control-stream,
    # provenance, and save/resume contracts for BA-02 (issue #9486).
    "test_audit_queue.py",
    "test_audit_mcp.py",
    "test_audit_mcp_stdio.py",
    "test_audit_service.py",
    "test_audit_service_adapters.py",
    # BA-06 fixture workbench tests exercise deterministic UI/facade contracts.
    # They do not claim the native BA-05 service or simulator-backed evidence.
    "test_audit_workbench.py",
    "test_audit_workbench_server.py",
    # BA-06 local launch and service/queue HTTP wiring are deterministic
    # contracts; retained native-trace execution remains outside this lane.
    "test_audit_workbench_launch.py",
    "test_audit_workbench_live_integration.py",
    # Durable BA-05 Next integration tests exercise the queue/authority
    # transaction and replay boundary entirely with local fixtures.
    "test_audit_service_next.py",
    "test_audit_store.py",
    "test_audit_store_cli.py",
    # BA-05 source-first lazy materialization contracts stay in the exact-head
    # fast lane (issue #9488).
    "test_audit_materialize.py",
    # The BA-05 native/provider seams below are deterministic offline admission,
    # replay, and diagnostic contracts.  Keep them in the exact-head fast lane
    # so changed coverage does not depend on live providers or benchmark runs.
    "test_audit_codex_durable.py",
    "test_audit_github_service.py",
    "test_audit_materialize_native.py",
    "test_audit_native_diagnostic.py",
    "test_audit_native_service.py",
    # BA-01 campaign accounting and detector-family tests are deterministic
    # offline contracts; keep changed coverage in the exact-head fast lane.
    "test_audit_scan.py",
    "test_audit_detectors.py",
    "test_audit_release_regressions.py",
    # VV-4 release-row bundle and anomaly checks are deterministic offline
    # contracts; include them in fast shards for changed-line coverage.
    "test_release_row_bundle.py",
    "test_release_row_anomalies.py",
    # Borrowed-ledger identity faults use compact rows, without simulator steps.
    "test_release_row_ledger_binding.py",
    "test_grid_socnav_extractor.py",
    "map_test.py",
    "navigation_test.py",
    "ped_grouping_test.py",
    # Differential-drive kinematics tests are deterministic unit coverage for
    # the changed robot motion module; keep them in the exact-head fast lane.
    "differential_drive_test.py",
    "test_bicycle_drive.py",
    # Shared-world contract tests are deterministic simulator-backed coverage
    # for the changed multi-robot modules (issue #9344).
    "test_shared_world.py",
    # SREV-28 review-session preview, lifecycle, and offline-browser contracts
    # are deterministic and provide exact-head changed coverage (issue #9299).
    "test_review_sessions.py",
    # Native replay adapter and engine tests are deterministic fixture contracts
    # for the exact-head changed-coverage gate (issue #5442).
    "test_simulator_counterfactual_adapter_issue_5442.py",
    "test_last_avoidable_replay_issue_5442.py",
    "test_collision_causal_report.py",
    "test_collision_causal_report_join_5442.py",
    # Deterministic examples metadata, CLI, and tutorial contracts belong in
    # the fast coverage shards; only the subprocess-heavy example runner stays
    # in the dedicated examples-smoke phase.
    "test_examples_manifest.py",
    "test_examples_cli.py",
    # Fixture-based check-only prerequisite contracts are deterministic and
    # provide the exact-head changed-line coverage for the shared example
    # prerequisite checker (issue #8735).
    "test_example_prerequisites.py",
    # Deterministic resolved-config drift contracts for the compute-sunset
    # configuration example (issue #8904).
    # Read-only distribution oracles; all 15 calls together are below 2 seconds.
    "test_compare_release_distributions.py",
    # Real matrix projection without environment construction (under 5 seconds).
    "test_development_pinned_runtime.py",
    # One public-identity smoke admission witness; recording runtime only.
    "test_development_rehearsal_smoke_admission.py",
    # Shared real-byte release refusals and export marker; one source fixture, no steps.
    "test_development_rehearsal_release_boundaries.py",
    "test_compare_resolved_configs.py",
    "test_custom_scenario_authoring.py",
    "test_compare_coverage_cli.py",
    "test_global_route.py",
    "test_open_coverage_report.py",
    "test_route_geometry.py",
    "test_pytest_config_contract.py",
    # Deterministic CMA-ES sampler contract tests provide exact-head coverage
    # for the adversarial sampler implementation.
    "test_samplers.py",
    # Canonical logging helper tests provide changed-line coverage when the
    # deprecated research logging shim is retired (issue #8378).
    "test_logging_config.py",
    # Algorithm metadata facade tests are deterministic contract coverage for
    # the changed benchmark producer; keep them in the exact-head fast lane.
    "test_algorithm_metadata.py",
    # The declarative algorithm-contract and readiness tests are deterministic
    # schema/compatibility coverage for changed benchmark producers.
    "test_algorithm_contract_registry.py",
    "test_algorithm_readiness_contract.py",
    # Deterministic Slurm closeout receipt schema and provenance tests provide
    # exact-head changed-line coverage for the packaged release validator.
    "test_slurm_closeout_receipt.py",
    # Paired-effect metric-contract tests are deterministic schema, provenance,
    # and materialization coverage for the native counterfactual producer.
    "test_paired_effect_metric_contract.py",
    # Offline synchronized review-panel contract and runtime-model tests are
    # deterministic coverage for the SREV-16 renderer component.
    "test_review_panels.py",
    # Offline recorded planner/pedestrian diagnostic contracts are deterministic
    # SREV-18 coverage for the diagnostics renderer component (issue #9288).
    "test_review_diagnostics.py",
    # Offline review-editor annotation, source-binding, and persistence tests
    # are deterministic coverage for SREV-17 (issue #9287).
    "test_review_editor.py",
    # Operational-quantities tests are deterministic synthetic arithmetic
    # coverage for the changed benchmark producer (issue #9350).
    "test_operational_quantities.py",
    # Native wrapper trace tests exercise the map-runner producer paths that
    # are otherwise excluded with the benchmark slow-test default.
    "test_safety_wrapper_runtime.py",
    # CUDA/NVML runtime classification tests are deterministic unit contracts
    # (importlib stubs, no real GPU) that cover the changed telemetry producer
    # in the exact-head changed-coverage gate.
    "test_check_cuda_runtime.py",
    "test_gpu_telemetry.py",
    # The published scenario archetype column is deterministic metadata coverage
    # for the changed camera-ready reporting lines; keep it in the exact-head fast
    # lane (issue #9107).
    "test_camera_ready_archetype_column.py",
    # The merge-receipt blocked-verification remedy is deterministic diagnostics
    # coverage for the changed receipt verifier; keep it in the exact-head fast
    # lane (issue #9218).
    "test_merge_receipt_verify_remedy.py",
    # Review-package path, provenance, and output-contract tests are deterministic
    # fixture checks for the SREV-04 component; keep changed coverage in fast shards.
    "test_review_package.py",
    # The helper-consolidation contracts are deterministic no-duplicate-def
    # coverage for the delegated helper families; keep them in the exact-head
    # fast lane (issue #9250).
    "test_helper_consolidation_issue_9250.py",
    # The lane-marker round-trips are deterministic format/parse coverage for
    # the canonical coordination markers; keep them in the exact-head fast
    # lane (issue #9254).
    "test_lane_markers_issue_9254.py",
    # Deterministic report-schema, comparison, and provenance tests cover the
    # recorded experiment outcome comparator in the exact-head fast lane.
    "test_review_experiment_report.py",
    # The environment-manifest owner is deterministic schema, redaction, and
    # digest coverage for the changed capture/check command (issue #8894).
    "test_environment_manifest.py",
    # TODO-docstring baseline guards must run in pull-request fast shards.
    # PR shards exclude slow tests, so without this registration a cleanup PR
    # can skip the guard and turn main red only after merge (issue #9000).
    "test_check_docstring_todos.py",
    # Routed-worker path/hash contract tests are deterministic and provide
    # exact-head changed-line coverage for the manifest producer (issue #8925).
    "test_routed_worker_manifest.py",
    # Pedestrian-speed protocol and activation-preflight guards are deterministic
    # check-only contracts; keep them in PR fast shards (issue #8888).
    "test_check_issue_6561_pedestrian_speed_protocol.py",
    "test_check_issue_6561_activation_preflight.py",
    # Expiring-compute inventory tests are deterministic check-only contracts;
    # keep their changed-line coverage in PR fast shards (issue #8822).
    "test_build_expiring_compute_inventory.py",
    # Checkpoint preservation custody tests are deterministic check-only
    # contracts; keep their changed-line coverage in PR fast shards (#8831).
    "test_check_checkpoint_preservation.py",
    # Shared-ops-guide heading contract is deterministic docs coverage for the
    # no-renumber fix; keep it in PR fast shards (issue #9132).
    "test_artifact_retention_heading_contract.py",
    # Collision-pressure report tests are deterministic schema and materialization
    # contracts for the changed benchmark producer.
    "test_collision_pressure_report.py",
    # Generic ranking tests provide deterministic evidence-admission and finite-
    # metric coverage for the changed benchmark ranking helper.
    "test_ranking.py",
    # Research tracker-manifest tests cover the fail-closed reproducibility
    # metadata parser in exact-head fast shards.
    "test_metadata.py",
    # Distribution plotting tests use Agg and deterministic fixtures; keep their
    # changed-line coverage in the exact-head fast lane.
    "test_distributions.py",
    # Pareto plotting tests use Agg and deterministic fixtures; keep the
    # save_pareto_png SVG output branch in the exact-head fast lane.
    "test_plots_pareto.py",
    # Digest-helper reuse (#8948) touches these deterministic owner modules;
    # keep their owner tests in the exact-head fast lane.
    "test_held_out_preflight.py",
    "test_artifact_catalog.py",
    "test_sha256_file_reuse_issue_8948.py",
    # CLI distribution-control regressions are deterministic input-boundary
    # contracts and exercise the benchmark error path in PR fast shards.
    "test_cli_plot_distributions_ci.py",
    # Planner discovery tests are deterministic catalog and import-boundary
    # contracts; keep their changed-line coverage in exact-head fast shards.
    "test_cli_planners.py",
    # Goal-marker pixels require the optional pygame extra, but the focused
    # regression is deterministic and covers the renderer in PR fast shards.
    "test_sim_view_goal_marker.py",
    # Spawn-footprint validation tests are deterministic pure-function contracts
    # for the changed ped_population helper; keep them in fast shards for
    # changed-line coverage (issue #9403).
    "test_spawn_footprint_validation.py",
    # Presentation-style preset contracts are deterministic spec/coverage for
    # the changed presentation renderer module (issue #9367).
    "test_presentation_style.py",
    # Three.js viewer payload contracts are deterministic schema/fidelity
    # coverage for the changed viewer exporter (issue #9368).
    "test_threejs_viewer.py",
    # Presentation-scene view contracts are deterministic coverage for the
    # changed presentation view adapter (issue #9369).
    "test_presentation_scene.py",
    # Video-sync mapping tests are deterministic source/provenance contracts
    # for the SREV-03 component (issue #9272).
    "test_video_sync.py",
    # SVG geometry contract tests provide changed-line coverage for the
    # parser's explicit legacy/corrected transform paths (issue #8314).
    "test_svg_transform_contract.py",
    # The real-manifest contract tests use mocked candidate evaluation only;
    # keep their coverage available to pull-request shards without promoting
    # the broader adversarial-search suite into the fast lane.
    "test_feasibility_first_real.py",
    # The feasibility-first predicates and planner-free contract are
    # deterministic schema/provenance surfaces; keep their proof in fast PR
    # shards.
    "test_feasibility_first.py",
    # The versioned scenario-feasibility facade is deterministic contract
    # coverage for the changed feasibility module; keep it in fast shards too.
    "test_scenario_feasibility_contract.py",
    # The preparation-only adversarial search harness uses deterministic data
    # fixtures only; keep its contract coverage in pull-request fast shards.
    "test_search_harness.py",
    # The bounded falsification report covers deterministic schema, candidate
    # accounting, and provenance contracts; keep changed lines in fast shards.
    "test_falsification_report.py",
    # The search-to-trace eligibility fixtures are deterministic gate and
    # round-trip coverage for the changed search loop; keep them in the
    # exact-head fast lane (issue #9304).
    "test_search_trace_eligibility_issue_9304.py",
    # The issue #8891 packet tests are deterministic diagnostic-only contract
    # checks; keep them in pull-request fast shards so the repaired producer
    # participates in the exact-head changed-coverage gate.
    "test_issue_8891_temporal_robustness_packet.py",
    # Temporal-robustness objective and provenance tests are deterministic
    # metric contracts; keep their changed-line coverage in PR fast shards.
    "test_adversarial_robustness.py",
    # The bounded answerability packet uses deterministic schema, digest, and
    # provenance fixtures; keep its changed-module coverage in fast shards.
    "test_research_answerability.py",
    # Matched-compute runtime and canary tests use injected seams and deterministic
    # receipt fixtures; keep their accounting coverage in pull-request fast shards.
    "test_matched_compute_runtime.py",
    "test_matched_compute_production_canary.py",
    # Occupancy-grid rasterization helpers are pure unit contracts with
    # numpy fixtures; keep their coverage in fast pull-request shards for the
    # exact-head changed-coverage gate (see #7282).
    "test_occupancy_grid.py",
    "test_occupancy_grid_helpers.py",
    # Published-release audit tests are deterministic pure-contract coverage
    # for the changed release audit module; keep them in fast shards for the
    # exact-head changed-coverage gate (issue #7936).
    "test_published_release_audit.py",
    # Effective algorithm-branch tests are deterministic pure-contract coverage
    # for the changed release branch module; keep them in fast shards for the
    # exact-head changed-coverage gate (issue #7937).
    "test_effective_algorithm_branches.py",
    # Release tag/SHA identity tests are deterministic pure-contract coverage
    # for the changed release identity module; keep them in fast shards for the
    # exact-head changed-coverage gate (issue #7938).
    "test_release_tag_identity.py",
    # Finite-float helper migration touches these deterministic benchmark
    # producers; their focused contract suites provide exact-head coverage.
    "test_collision_scenario_similarity.py",
    # Three-width doorway application tests are deterministic manifest/matrix/
    # preflight contracts for the #9348 application module; keep them in fast
    # shards for the exact-head changed-coverage gate (issue #9348).
    "test_issue_9348_three_width_doorway.py",
    "test_issue_9533_guarded_ppo_trace.py",
    "test_event_ledger.py",
    # DOI-free release candidate tests use deterministic fixture repositories;
    # keep changed candidate contracts in pull-request fast shards (issue #9863).
    "test_release_candidate.py",
    # Contact-attribution fixtures cover the opt-in ledger and map-runner paths
    # in pull-request fast shards (issue #9729).
    "test_contact_attribution_issue_9729.py",
    "test_spawn_overlap_rate_paths_issue_9725.py",
    "test_spawn_clearance_issue_9725.py",
    # Goal-clearance runtime contracts are deterministic and provide exact-head
    # coverage for the opt-in sampler in pull-request fast shards (issue #9859).
    "test_goal_clearance_issue_9859.py",
    "test_spawn_preflight_issue_9725.py",
    # Release-matrix preflight contracts use synthetic fixtures and monkeypatched
    # environments; keep changed preflight logic covered in PR fast shards.
    "test_spawn_preflight.py",
    "test_hierarchical_paired_release_analysis.py",
    "test_parquet_export.py",
    "test_seed_variance.py",
    "test_map_inventory.py",
    "test_scenario_coverage.py",
    "test_seed_distribution_report.py",
    # ORCA preflight tests are deterministic contract coverage for the changed
    # benchmark preflight module; keep them in fast PR shards (issue #8021).
    "test_orca_preflight.py",
    # Predictive multimodal forecast types tests are deterministic pure-contract
    # coverage for the changed predictive types module (issue #8049).
    "test_predictive_types.py",
    # Forecast calibration and transferability reports are deterministic
    # evidence-boundary contracts; keep their changed-line coverage in fast PR
    # shards for the exact-head changed-coverage gate.
    "test_forecast_calibration_report.py",
    "test_forecast_transferability_stress_matrix.py",
    # Research metric aggregation tests are deterministic finite-value and
    # bootstrap-boundary contracts; keep changed-line coverage in fast shards.
    "test_aggregation.py",
    # Statistical report helpers use deterministic finite-value admission
    # contracts; keep their changed-line coverage in fast shards as well.
    "test_statistics.py",
    # Imitation-report provenance validation is a deterministic materialization
    # contract; keep its changed-line coverage in fast shards as well.
    "test_imitation_report.py",
    # Lane-formation parameter-screen validation is a deterministic metric
    # admission contract; keep its changed-line coverage in fast shards as well.
    "test_lane_formation_parameter_screen.py",
    # Lane-formation sensitivity validation is a deterministic metric admission
    # contract; keep its changed-line coverage in fast shards as well.
    "test_lane_formation_sensitivity.py",
    # Goal-belief contract tests are deterministic schema/lineage coverage for
    # the changed actor-observation producer; keep them in fast PR shards
    # (issue #8063).
    "test_goal_belief_contract.py",
    "test_oracle_transition_trace_contract.py",
    # Tracker-to-goal-belief adapter tests are deterministic observation-contract
    # coverage; keep them in fast PR shards for the exact-head changed-coverage gate.
    "test_tracker_goal_belief_adapter.py",
    # One-frame heading posterior and actor/oracle boundary tests are deterministic
    # contract coverage for the observation-only research baseline (issue #8068).
    "test_goal_intention.py",
    "test_goal_posterior_actor_oracle_boundary.py",
    "test_goal_posterior_planner_input.py",
    "test_goal_posterior_actor_smoke_issue_8068.py",
    "test_goal_posterior_planner_input_smoke_issue_4164.py",
    # Public goal-candidate generation and candidate-coverage tests are
    # deterministic schema/lineage contracts for the research provider;
    # keep them in fast PR shards for the exact-head changed-coverage gate
    # (issue #8073).
    "test_goal_candidate_provider.py",
    "test_goal_candidate_coverage.py",
    "test_math_utils.py",
    # Inverse goal-force estimator tests are deterministic actor/oracle-boundary
    # contracts; keep their implementation-integrity coverage in PR fast shards.
    "test_goal_force_inverse_dynamics.py",
    # Core simulation-state contract tests are deterministic alias, schema, and
    # import-boundary coverage for the additive core package (issue #8243).
    "test_contract_v1.py",
    # The pre-submit launch-manifest tests cover deterministic release-input
    # binding and the public Slurm preflight consumer contract.
    "test_generate_slurm_launch_manifest.py",
    # Topology-guided local-policy tests are deterministic planner-contract
    # coverage for the changed adapter; keep them in fast PR shards for the
    # exact-head changed-coverage gate.
    "test_topology_guided_local_policy.py",
    # Route-side/homotopy observability tests are deterministic pure-metric
    # contracts with numpy fixtures; keep them in fast pull-request shards for
    # the exact-head changed-coverage gate (issue #7890).
    "test_route_choice_observability.py",
    # Anisotropic Gaussian cost tests are deterministic planner-contract
    # coverage; keep them in PR fast shards for the changed-coverage gate (issue #7603).
    "test_anisotropic_gaussian_cost.py",
    # Biased route generator tests are deterministic navigation contracts with
    # geometric fixtures; keep them in PR fast shards (issue #8033).
    "test_biased_route_generator.py",
    # Force-coupled potential-field comparator tests are deterministic
    # benchmark-diagnostic contracts; keep them in PR fast shards (issue #8015).
    "test_force_coupled_comparator.py",
    # The trace-dossier contract tests exercise lightweight, diagnostic-only
    # export/render paths required by the exact-head changed-coverage gate.
    "test_export_trace_dossier.py",
    # Release admission, staging, doctor, and publisher suites are deterministic
    # provenance/schema contracts for the benchmark-data release lane.
    # The direct source/test pairs are required by the changed-coverage router
    # when the release lane is evaluated against current main.
    "test_artifact_publication.py",
    # Static SNQI exclusion guards run in coverage shards; episode probes stay explicitly slow.
    "test_snqi_legacy_exclusion.py",
    "test_camera_ready_checkpoint_submit_preflight.py",
    "test_camera_ready_subprocess_isolation.py",
    # Stale remote branch prune tests are fast deterministic tooling contracts;
    # keep them in PR fast shards (issue #9168).
    "test_prune_stale_remote_branches.py",
    # Doctor JSON and top-level CLI tests are deterministic readiness contracts;
    # keep both source-adjacent owners in the exact-head changed-coverage lane.
    "test_doctor.py",
    "test_cli_doctor.py",
    "test_post_execution_release_doctor.py",
    # Checkpoint provenance and Predictive MPPI adapter tests are deterministic
    # contract coverage for release-smoke producer changes; keep them in the
    # exact-head changed-coverage shards.
    "test_checkpoint_provenance_issue_4970.py",
    "test_checkpoint_staging_receipt.py",
    "test_fallback_policy.py",
    # The hybrid stress suites are deterministic filesystem/schema contracts
    # and carry the direct fail-closed branch coverage for release acceptance
    # and release-protocol changes; keep them in hosted pull-request shards.
    "test_hybrid_stress_acceptance_hardening.py",
    "test_hybrid_stress_smoke_contract.py",
    "test_hybrid_rule_local_planner.py",
    "test_hybrid_feasibility_diagnostics.py",
    "test_release_stress_smoke_acceptance.py",
    "test_release_acceptance.py",
    "test_release_admission_edge_cases.py",
    "test_release_assurance_case.py",
    "test_release_cli_edge_cases.py",
    "test_release_doctor.py",
    "test_release_doctor_edge_cases.py",
    # Erratum tests are deterministic publication/provenance contracts for the
    # derived-only successor path. The revalidation suite exercises the real
    # build/export/cold-audit orchestration with only external seams mocked.
    "test_release_erratum.py",
    "test_release_008_erratum.py",
    "test_release_008_metadata_descriptions.py",
    "test_revalidate_benchmark_release.py",
    "test_release_protocol.py",
    "test_release_rehearsal_hardening.py",
    "test_release_protocol_edge_cases.py",
    # Resolved release-identity tests are deterministic contract coverage for
    # the source-freeze implementation; keep them in the changed-coverage lane.
    "test_release_resolved_identity.py",
    "test_release_resume_admission.py",
    "test_runtime_smoke_admission.py",
    "test_predictive_mppi_planner.py",
    "test_s30_h600_runtime_smoke_contract.py",
    "test_submit_release_single_node_contract.py",
    "test_trace_dossier_package.py",
    "test_trace_dossier_renderer.py",
    # Dossier-figure, reexport, preregistration, and denominator contract tests
    # are deterministic schema/manifest coverage for modules touched by the
    # helper consolidation; keep them in the exact-head fast lane (issue #9250).
    "test_case_dossier_figure.py",
    "test_issue_6412_real_reexport.py",
    "test_issue_6971_safety_wrapper_preregistration.py",
    "test_scenario_denominator_manifest.py",
    "test_trace_exemplar_interest.py",
    "test_trace_exemplar_interest_angle_delta.py",
    # Step-trace reset-provenance tests are deterministic contract coverage for the
    # map-runner trace writer; keep them in the exact-head fast lane (issue #9262).
    "test_step_trace_reset_provenance.py",
    "test_wrapped_angle_delta.py",
    # Rare-event estimator tests are deterministic analytic contracts for the
    # estimator honesty metadata; keep them in the exact-head fast lane (issue #9303).
    "test_rare_event_sampling.py",
    # Pedestrian-population tests are deterministic sampler contracts for the
    # spawn-capture owners; keep them in the exact-head fast lane (issue #9312).
    "test_ped_population.py",
    # Pedestrian tracker reset-epoch tests are deterministic producer-contract
    # coverage required by the exact-head changed-line gate (issue #9598).
    "test_pedestrian_tracking.py",
    "test_spawn_sampler_capture.py",
    "test_run_benchmark_release.py",
    "test_zenodo_manifest_binding.py",
    "test_zenodo_draft_metadata.py",
    "test_zenodo_publisher.py",
    "test_zenodo_publisher_edge_cases.py",
    # SocNav runtime-adapter tests cover the changed fallback diagnostics in
    # the planner modules without requiring an external benchmark dependency.
    "test_socnav_observation.py",
    "test_socnav.py",
    "test_socnav_prediction_module.py",
    # Termination reason tests are deterministic unit contracts for canonical outcome flags.
    "test_termination_reason.py",
    # Benchmark metric characterization tests are deterministic pure-metric
    # contracts; keep them in fast shards for changed metrics coverage.
    "test_aggregate.py",
    "test_aggregate_provenance.py",
    "test_metric_layers.py",
    "test_metrics.py",
    "test_aggregated_time_cooperative.py",
    # Offline metric/schema and shortest-path contracts measured below 3s per file;
    # they never step an environment or simulator (PR #10014 routing audit).
    "test_critical_intervals.py",
    "test_cross_benchmark_metrics.py",
    "test_control_action_latency_snqi.py",
    "test_path_utils.py",
    "test_snqi_scalarization_sensitivity.py",
    # Maintainer-approved fast-lane exceptions for PR #10014: two 8-step
    # episodes on dev seeds 1001/1002, and offline trace packaging (~14s).
    "test_baseline_stats.py",
    "test_trace_reexport_packaging.py",
    # Offline v2 baseline, distillation, and trace-binding contracts.
    "test_snqi_cli_method_aliases.py",
    "test_pipeline_persistence_gate_wiring.py",
    "test_issue_6411_real_trace_reexport.py",
    # Classic planner adapter tests are deterministic planner-contract tests for
    # the changed classic_planner_adapter.py producer; keep in fast shards for
    # the exact-head changed-coverage gate.
    "test_classic_planner_adapter.py",
    # RecurrentPPO learned adapter tests are deterministic planner-contract coverage
    # for the changed recurrent_ppo_learned_adapter.py producer in PR fast shards.
    "test_recurrent_ppo_learned_adapter.py",
    # Both CLI test owners exercise deterministic release command contracts.
    "test_cli.py",
    "test_cli_scenarios.py",
    # The release-publication contract is deterministic schema/CLI coverage for
    # the changed release_publication_contract.py producer.
    "test_release_publication_contract.py",
    # Radius sweep summary and rank-stability schema tests exercise the changed
    # benchmark producers; keep their deterministic contract coverage in
    # pull-request fast shards.
    "test_radius_sweep_summary.py",
    "test_radius_rank_stability.py",
    # The mechanism-boundary atlas tests are deterministic schema/lineage checks;
    # keep coverage for the changed producer in pull-request fast shards.
    "test_mechanism_boundary_atlas.py",
    # The anisotropic human-cost adapter is covered by deterministic planner
    # contract tests; keep that focused file in the fast lane for exact-head
    # changed-coverage admission.
    "test_predictive_human_cost.py",
    # Forecast-preparation packet tests are deterministic schema/provenance
    # contracts; keep their changed producer covered by the fast lane.
    "test_forecast_preparation.py",
    # Evidence-registry tests include deterministic historical-binding resolver
    # boundaries; keep the shared resolver covered in exact-head fast shards.
    "test_lint_evidence_registry.py",
    # Figure-interpretation replay tests are provider-free deterministic contracts;
    # keep their exact-head mutation and provenance coverage in fast shards.
    "test_agent_figure_interpretation_eval.py",
    # Result-interpretation packet tests are deterministic schema, digest, and
    # CLI contracts for the changed benchmark producer.
    "test_result_interpretation_packet.py",
    # The shared DWA diagnostic harness tests are deterministic contract tests;
    # keep their changed-module coverage in pull-request fast shards.
    "test_dwa_diagnostic_harness.py",
    # Diagnostic-report tests are deterministic fail-closed domain-error
    # contracts for malformed cost inputs (issue #9587); keep their
    # changed-module coverage in pull-request fast shards.
    "test_diagnostic_report.py",
    # Research orchestration tests are deterministic manifest/report contracts;
    # keep coverage for the benchmark orchestrator basename match in fast shards.
    "test_orchestrator.py",
    # Full Classic phase-boundary tests are deterministic scheduler/context/finalizer
    # contracts; keep extracted orchestration coverage in exact-head fast shards.
    "test_orchestration_boundaries.py",
    # These smoke/fixture scenario tests run short deterministic simulation
    # episodes through the map-runner trace recorder; they are the only
    # fast-lane coverage for changed trace paths in the exact-head
    # changed-coverage gate (see #7578). Each file runs in ~30s locally.
    "test_issue_2526_cyclist_vru_smoke.py",
    "test_issue_2527_waiting_crossing_fixture.py",
    "test_issue_2727_fast_bicycle_actor.py",
    "test_issue_3977_public_requirement_smoke.py",
    "sim_config_test.py",
    "unicycle_drive_test.py",
    "zone_sampling_test.py",
    # Incident-to-scenario provenance contract tests are deterministic schema
    # coverage for the changed benchmark producer; keep them in the exact-head
    # fast lane for changed-coverage admission.
    "test_incident_scenario_provenance.py",
    # SNQI inventory CLI tests use deterministic monkeypatched data and are
    # required to cover the machine-readable diagnostic contract in PR shards.
    "test_snqi_weight_inventory_cli.py",
    # Force-coupled potential-field planner tests are deterministic contract
    # coverage for the changed planner producer; keep them in the exact-head
    # fast lane for changed-coverage admission.
    "test_force_coupled_potential_field.py",
    # Maneuver-candidate portfolio and adversarial boundary tests are
    # deterministic planner-contract coverage for the changed producer; keep
    # both focused files in the exact-head fast lane.
    "test_maneuver_candidates.py",
    "test_maneuver_candidates_counterexamples.py",
    # Multimodal arbitration tests are deterministic planner/risk contracts and
    # cover the issue #8062 selector in exact-head changed-line shards.
    "test_multimodal_trajectory_arbitration.py",
    # Versioned obstacle-force dispatch tests are deterministic contract
    # coverage for the planner, simulator, and wrapper seams; keep their
    # top-level modules in PR shards so changed coverage cannot exclude them as
    # auto-marked slow tests.
    "test_socnav_planner_adapter.py",
    "test_fast_pysf_wrapper.py",
    "test_simulator_init_factory.py",
    # Reset metadata and JSONL recording tests provide deterministic contract
    # coverage for persisted obstacle-force runtime metadata.
    "test_reset_metadata.py",
    "test_jsonl_recording.py",
    # Pedestrian reset compatibility covers the simulator metadata forwarding
    # branch in the changed environment reset path.
    "test_pedestrian_env_compat.py",
    # Delayed single-pedestrian production and reset tests must contribute to
    # exact-head PR coverage for the changed behavior and population modules.
    "test_single_pedestrian.py",
    # The evaluator-only oracle channel test is a one-step deterministic contract
    # for changed environment plumbing; keep it in PR fast shards so changed
    # coverage proves the info-only branch.
    "test_oracle_force_trace_channel.py",
    # Release preflight and camera-ready checkpoint tests are deterministic
    # admission-contract coverage for changed release producers.
    "test__legacy_campaign_facade.py",
    "test_campaign_checkpoint_preflight.py",
    # Interaction-conditioned realism validation and its contract tests are
    # deterministic schema/segmenter contracts for the changed benchmark
    # producer; keep them in fast shards for the exact-head changed-coverage
    # gate (issue #8246).
    "test_pedestrian_realism_validation.py",
    "test_realism_validation_contract.py",
    "test_realism_segmenter.py",
    # Public API facade tests must run in PR fast shards so their coverage
    # proves the changed lazy exports, facade, and episode record round-trip.
    "test_public_api.py",
    # Planner-worker exception classification is a deterministic benchmark
    # control-plane contract; keep it in PR fast shards so changed runner lines
    # are covered without admitting any benchmark result.
    "test_runner_exception_logging.py",
    # Recording-save policy tests are deterministic branch contracts (uninitialized
    # shells, no environments) for the changed recording-save path; keep them in
    # PR fast shards for the exact-head changed-coverage gate (issue #8422).
    "test_recording_save_policy.py",
    # Typed simulator snapshots are deterministic serialization and compatibility
    # contracts for the preparation-only continuation prototype (issue #8620).
    "test_typed_snapshot.py",
    # The nominated-case replay/no-op fidelity proof is deterministic snapshot,
    # restore, and continuation-comparison coverage for the #8568 diagnostic
    # slice; keep it in the exact-head fast lane (issue #8568).
    "test_replay_noop_fidelity_issue_8568.py",
    # Continuation-plan tests are deterministic admission and cost-table
    # contracts for the preparation-only research scaffold (issue #8622).
    "test_continuation_experiment_plan.py",
    # Relevance-window tests are deterministic selector, manifest, and missing
    # signal contracts for the preparation-only research scaffold (issue #8622).
    "test_relevance_windows.py",
    # Source-bound fixture and provenance contracts are deterministic analysis
    # coverage for the issue #8566 diagnostic packet.
    "test_issue_8566_source_bound_component_contrasts.py",
    # Canonical artifact-path helper tests (tests/research and tests/test_guard)
    # are deterministic path and override contracts for the changed reusable
    # helper module; keep their producer coverage in the exact-head fast lane
    # (issue #8910).
    "test_artifact_paths.py",
    "test_build_compute_staging_bundle.py",
    # The terminal-job harvest helper (issue #8824) is deterministic fixture and
    # fail-closed receipt coverage for the changed operational tooling module.
    "test_harvest_terminal_job.py",
    # The artifact transfer verifier (issue #8825) is deterministic fixture and
    # fail-closed custody coverage for the changed operational tooling module.
    "test_verify_artifact_transfer.py",
    # SREV-01 review-contract tests are deterministic schema/semantic coverage
    # for the shared-contract leaf; keep them in the exact-head fast lane
    # (issue #9270).
    "test_review_contracts.py",
    # SREV-21 recipe tests protect deterministic contract and provenance
    # behavior for the new analysis-workbench component (issue #9292).
    "test_review_hypotheses.py",
    # SREV-08 alignment tests protect deterministic compatibility checks and
    # visible inadmissibility for the new review-alignment component
    # (issue #9277).
    "test_review_alignment.py",
    # SREV-26 explanation tests protect deterministic draft citations and
    # fail-closed evidence handling for the new review-ai component
    # (issue #9297).
    "test_review_ai.py",
    # SREV-15 workbench tests are deterministic offline rendering and provenance
    # contracts for the review component; keep changed coverage in fast shards
    # (issue #9284).
    "test_review_workbench.py",
    # SREV-19 rerun tests protect deterministic offline timelines and the
    # optional-SDK recording path for the new render component (issue #9289).
    "test_review_rerun.py",
    # SREV-22 review-execute tests are deterministic fixture and fail-closed
    # execution coverage for the bounded experiment leaf; keep changed coverage
    # in fast shards (issue #9293).
    "test_review_execute.py",
    # SREV-24 loop tests are deterministic journal, budget, and recovery
    # contracts; keep their changed coverage in fast shards (issue #9296).
    "test_review_experiment_loop.py",
    # SREV-02 review-import tests are deterministic fixture and CLI contracts;
    # keep their changed coverage in fast shards (issue #9271).
    "test_review_import.py",
    # SREV-07 review-storyboard tests are deterministic fixture and CLI contracts;
    # keep their changed coverage in fast shards (issue #9276).
    "test_review_storyboard.py",
    # SREV-06 review-context tests are deterministic fixture and CLI contracts;
    # keep their changed coverage in fast shards (issue #9275).
    "test_review_context.py",
    # SREV-05 review-events tests are deterministic fixture and CLI contracts;
    # keep their changed coverage in fast shards (issue #9274).
    "test_review_events.py",
    # SREV-09 review-scene tests are deterministic fixture and CLI contracts;
    # keep their changed coverage in fast shards (issue #9278).
    "test_review_scene.py",
    # SREV-10 review-encode tests are deterministic fixture and CLI contracts;
    # keep their changed coverage in fast shards (issue #9279).
    "test_review_encode.py",
    # SREV-29 registry tests are deterministic discovery/invocation coverage
    # for the component registry leaf; keep changed coverage in fast shards
    # (issue #9290).
    "test_review_registry.py",
    # SREV-11 review-camera tests protect deterministic camera tracks and
    # pixel-metric freedom contracts for the new render component (issue #9280).
    "test_review_camera.py",
    # SREV-12 review-overlays tests protect deterministic telemetry overlays,
    # nonoverlapping labels, and timestamp mapping receipts (issue #9281).
    "test_review_overlays.py",
    # SREV-13 review-media-qa tests protect standalone video/visual-quality
    # checks and contact-sheet contracts for the new render component (issue #9282).
    "test_review_media_qa.py",
    # SREV-14 review-report tests protect traceable captions, numerical citations,
    # and scenario review report generation (issue #9283).
    "test_review_report.py",
    # Static trace viewer web asset export contract tests.
    "test_trace_viewer.py",
}
_LEGACY_SLOW_FILE_OVERRIDES = {
    # Native research episodes and parallel resume integration run in the full lane.
    "test_emergent_phenomena.py",
    "test_lane_formation_reference.py",
    "test_runner_resume_parallel.py",
    "test_edge_cases_recording.py",
    "test_runner_video.py",
}
_TEST_LANE_ENV = "ROBOT_SF_TEST_LANE"
_TEST_LANE_ALL = "all"
_TEST_LANE_CORE = "core"
_TEST_LANE_OPTIONAL = "optional"
_OPTIONAL_ALLOWLIST_PATH = Path(__file__).parent / "support" / "optional_test_allowlist.txt"


def _load_optional_allowlist() -> tuple[set[str], set[str]]:
    """Load the optional test allowlist from the single source of truth.

    Returns:
        A tuple of (directory_patterns, file_paths) where:
        - directory_patterns: set of directory patterns (with trailing /)
        - file_paths: set of specific file paths
    """
    allowlist_path = _OPTIONAL_ALLOWLIST_PATH
    if not allowlist_path.is_file():
        raise FileNotFoundError(f"Optional test allowlist file not found: {allowlist_path}")

    directory_patterns = set()
    file_paths = set()

    with open(allowlist_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            # Skip empty lines and comments
            if not line or line.startswith("#"):
                continue
            # Directory patterns end with /
            if line.endswith("/"):
                directory_patterns.add(line)
            else:
                file_paths.add(line)

    return directory_patterns, file_paths


# Load the allowlist once at module load time
_OPTIONAL_TEST_PATH_FRAGMENTS, _OPTIONAL_TEST_FILES = _load_optional_allowlist()


@pytest.fixture
def test_map() -> MapDefinition:
    """Provide a compact deterministic map for adversarial-route unit tests."""
    robot_spawn_zone = ((1.0, 1.0), (2.0, 1.0), (1.0, 2.0))
    robot_goal_zone = ((8.0, 8.0), (9.0, 8.0), (8.0, 9.0))
    ped_spawn_zone = ((1.0, 8.0), (2.0, 8.0), (1.0, 9.0))
    ped_goal_zone = ((8.0, 1.0), (9.0, 1.0), (8.0, 2.0))
    bounds = [
        (0.0, 10.0, 0.0, 0.0),
        (0.0, 10.0, 10.0, 10.0),
        (0.0, 0.0, 0.0, 10.0),
        (10.0, 10.0, 0.0, 10.0),
    ]
    robot_route = GlobalRoute(
        spawn_id=0,
        goal_id=0,
        waypoints=[(1.5, 1.5), (8.5, 8.5)],
        spawn_zone=robot_spawn_zone,
        goal_zone=robot_goal_zone,
    )
    ped_route = GlobalRoute(
        spawn_id=0,
        goal_id=0,
        waypoints=[(1.5, 8.5), (8.5, 1.5)],
        spawn_zone=ped_spawn_zone,
        goal_zone=ped_goal_zone,
    )
    return MapDefinition(
        width=10.0,
        height=10.0,
        obstacles=[],
        robot_spawn_zones=[robot_spawn_zone],
        ped_spawn_zones=[ped_spawn_zone],
        robot_goal_zones=[robot_goal_zone],
        bounds=bounds,
        robot_routes=[robot_route],
        ped_goal_zones=[ped_goal_zone],
        ped_crowded_zones=[],
        ped_routes=[ped_route],
        single_pedestrians=[],
    )


@pytest.fixture
def test_planner(test_map: MapDefinition) -> ClassicGlobalPlanner:
    """Provide deterministic classic planner for adversarial-route unit tests."""
    return ClassicGlobalPlanner(
        test_map,
        ClassicPlannerConfig(
            cells_per_meter=1.0,
            inflate_radius_meters=0.0,
            add_boundary_obstacles=False,
            algorithm="a_star",
        ),
    )


def _should_auto_mark_slow(path_str: str) -> bool:
    """Return True when a test path should be auto-marked as slow."""
    # Expensive tests declare pytest.mark.slow explicitly. Unregistered files
    # are admitted by default; duration reports inform later classification.
    del path_str
    return False


def _configured_test_lane() -> str:
    """Return the active pytest collection lane."""
    lane = os.environ.get(_TEST_LANE_ENV, _TEST_LANE_ALL).strip().lower()
    if lane in {_TEST_LANE_ALL, _TEST_LANE_CORE, _TEST_LANE_OPTIONAL}:
        return lane
    return _TEST_LANE_ALL


def _is_optional_readiness_test_path(path_str: str) -> bool:
    """Return whether a test path needs optional-extra readiness dependencies."""
    normalized = path_str.replace("\\", "/").split("::", maxsplit=1)[0]
    if "/fast-pysf/tests/" in normalized:
        rel = normalized.split("/fast-pysf/tests/", maxsplit=1)[1]
        normalized = f"fast-pysf/tests/{rel}"
    elif "/tests/" in normalized:
        rel = normalized.rsplit("/tests/", maxsplit=1)[1]
        normalized = f"tests/{rel}"
    return normalized in _OPTIONAL_TEST_FILES or any(
        fragment in normalized for fragment in _OPTIONAL_TEST_PATH_FRAGMENTS
    )


def _should_collect_in_lane(path_str: str, lane: str) -> bool:
    """Return whether a path belongs in the requested pytest lane."""
    is_optional = _is_optional_readiness_test_path(path_str)
    if lane == _TEST_LANE_CORE:
        return not is_optional
    if lane == _TEST_LANE_OPTIONAL:
        return is_optional
    return True


def pytest_ignore_collect(collection_path, path=None, config=None):  # type: ignore[missing-type-doc]
    """Skip fast or slow files before import when a lane is explicitly selected."""
    del path
    del config
    lane = _configured_test_lane()
    if lane == _TEST_LANE_ALL:
        return False

    path_obj = Path(str(collection_path))
    if path_obj.is_dir():
        return False
    return not _should_collect_in_lane(path_obj.as_posix(), lane)


_FAST_NODE_IDS = {
    "tests/benchmark/test_spawn_preflight_respawn_window.py::test_contact_continuation_preserves_negative_controls",
    "tests/benchmark/test_spawn_preflight_respawn_window.py::test_release_step1_collision_is_measured",
}


def pytest_collection_modifyitems(config, items):  # type: ignore[missing-type-doc]
    """Admit affected explicit slow tests; all other tests are fast by default."""
    config.addinivalue_line("markers", "affected: test affected by the committed PR diff")
    affected = set(os.environ.get("ROBOT_SF_AFFECTED_TEST_PATHS", "").splitlines())
    root = Path(__file__).resolve().parents[1]
    for item in items:
        item_path = Path(str(item.fspath)).resolve()
        relative = (
            item_path.relative_to(root).as_posix()
            if item_path.is_relative_to(root)
            else item_path.as_posix()
        )
        if (
            relative == "tests/benchmark/test_spawn_preflight_respawn_window.py"
            and item.nodeid.split("[", maxsplit=1)[0] not in _FAST_NODE_IDS
        ):
            item.add_marker(pytest.mark.slow)
        if relative in affected:
            item.add_marker(pytest.mark.affected)


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_call(item):  # type: ignore[missing-type-doc]
    """Wrap test call execution to record measured duration for the slow report.

    Args:
        item: Pytest test item being executed.
    """
    start = time.perf_counter()
    try:
        outcome = yield
    finally:
        # Always record duration, even if the test raised/failed (ensures slow report completeness).
        _SLOW_SAMPLES.append((item.nodeid, time.perf_counter() - start))
    return outcome


@pytest.hookimpl(trylast=True)
def pytest_terminal_summary(terminalreporter, exitstatus, config):  # type: ignore[missing-type-doc]
    """Emit slow test report and optionally enforce soft breaches.

    Enforcement logic (feature 124):
      * If ROBOT_SF_PERF_ENFORCE=1 and any soft breach occurs, convert to failure.
      * Hard breaches are expected to be handled by individual test timeouts / assertions.
    """
    del exitstatus, config
    if not _SLOW_SAMPLES:
        return
    if PerformanceBudgetPolicy is None or SlowTestSample is None:
        return
    policy = PerformanceBudgetPolicy()
    # Optional environment overrides (not part of public API; used for enforcement test)
    try:
        soft_override = os.environ.get("ROBOT_SF_PERF_SOFT")
        hard_override = os.environ.get("ROBOT_SF_PERF_HARD")
        if soft_override:
            policy.soft_threshold_seconds = float(soft_override)  # type: ignore[misc]
        if hard_override:
            policy.hard_timeout_seconds = float(hard_override)  # type: ignore[misc]
    except Exception:  # pragma: no cover
        pass
    samples = [SlowTestSample(test_identifier=n, duration_seconds=d) for n, d in _SLOW_SAMPLES]
    records = generate_report(samples, policy)
    if not records:
        return
    relax = os.environ.get(policy.relax_env_var) == "1"
    enforce = os.environ.get(getattr(policy, "enforce_env_var", "ROBOT_SF_PERF_ENFORCE")) == "1"
    terminalreporter.write_line(
        "\n"
        + format_report(records, policy)
        + ("\n(relax mode active)" if relax else "")
        + ("\n(enforce mode)" if enforce else "")
        + "\n",
    )
    if enforce and not relax:
        # Treat any soft or hard breach as failure. Hard breaches ideally already handled
        # by per-test timeout markers, but we enforce here for determinism in minimal runs.
        if any(r.breach_type in {"soft", "hard"} for r in records):
            msg = "Performance breach (soft/hard) detected under enforce mode"
            terminalreporter.write_line(msg)
            # Use pytest's exit API to set return code cleanly (avoids raw SystemExit trace noise)
            pytest.exit(msg, returncode=pytest.ExitCode.TESTS_FAILED)


# Coverage-specific fixtures for test isolation


@pytest.fixture
def sample_coverage_data():
    """
    Provide sample coverage data for testing coverage tools.

    Returns a minimal but complete coverage.json structure
    for unit testing formatters, analyzers, and comparators.
    """
    return {
        "meta": {
            "version": "7.0.0",
            "timestamp": "2025-10-23T12:00:00",
            "branch_coverage": False,
            "show_contexts": False,
        },
        "files": {
            "robot_sf/gym_env/environment.py": {
                "executed_lines": [1, 2, 3, 10, 11, 12, 20],
                "summary": {
                    "covered_lines": 7,
                    "num_statements": 10,
                    "percent_covered": 70.0,
                    "missing_lines": 3,
                    "excluded_lines": 0,
                },
                "missing_lines": [4, 5, 6],
            },
            "robot_sf/sim/simulator.py": {
                "executed_lines": [1, 2, 3, 4, 5],
                "summary": {
                    "covered_lines": 5,
                    "num_statements": 8,
                    "percent_covered": 62.5,
                    "missing_lines": 3,
                    "excluded_lines": 0,
                },
                "missing_lines": [10, 11, 12],
            },
        },
        "totals": {
            "covered_lines": 12,
            "num_statements": 18,
            "percent_covered": 66.67,
            "missing_lines": 6,
            "excluded_lines": 0,
        },
    }


@pytest.fixture
def sample_gap_data():
    """Provide sample gap analysis data for testing."""
    return {
        "gaps": [
            {
                "file": "robot_sf/gym_env/environment.py",
                "coverage_percent": 70.0,
                "uncovered_lines": 3,
                "priority_score": 4.5,
                "recommendation": "Add integration tests for reset() method",
            },
            {
                "file": "robot_sf/sim/simulator.py",
                "coverage_percent": 62.5,
                "uncovered_lines": 3,
                "priority_score": 4.5,
                "recommendation": "Add unit tests for step() method",
            },
        ],
        "summary": {
            "total_gaps": 2,
            "total_uncovered_lines": 6,
            "average_coverage": 66.25,
        },
    }


@pytest.fixture
def sample_trend_data():
    """Provide sample trend analysis data for testing."""
    return {
        "direction": "improving",
        "rate_per_week": 0.5,
        "current_coverage": 66.67,
        "oldest_coverage": 60.0,
        "snapshot_count": 10,
        "date_range": {
            "start": "2025-10-01",
            "end": "2025-10-23",
        },
    }


@pytest.fixture
def sample_baseline_data():
    """Provide sample baseline comparison data for testing."""
    return {
        "current_coverage": 66.67,
        "baseline_coverage": 70.0,
        "delta": -3.33,
        "threshold": 1.0,
        "changed_files": [
            {
                "file": "robot_sf/gym_env/environment.py",
                "current": 70.0,
                "baseline": 75.0,
                "delta": -5.0,
            },
        ],
    }


# =====================================================================# Occupancy Grid Fixtures
# ==============================================================


@pytest.fixture
def simple_grid_config():
    """Basic 10x10m grid with 0.1m resolution (100x100 cells)."""
    from robot_sf.nav.occupancy_grid import GridChannel, GridConfig

    return GridConfig(
        resolution=0.1,
        width=10.0,
        height=10.0,
        channels=[GridChannel.OBSTACLES, GridChannel.PEDESTRIANS],
    )


@pytest.fixture
def large_grid_config():
    """Larger 20x20m grid with 0.1m resolution (200x200 cells)."""
    from robot_sf.nav.occupancy_grid import GridChannel, GridConfig

    return GridConfig(
        resolution=0.1,
        width=20.0,
        height=20.0,
        channels=[GridChannel.OBSTACLES, GridChannel.PEDESTRIANS, GridChannel.ROBOT],
    )


@pytest.fixture
def coarse_grid_config():
    """Coarse 10x10m grid with 0.5m resolution (20x20 cells)."""
    from robot_sf.nav.occupancy_grid import GridChannel, GridConfig

    return GridConfig(
        resolution=0.5,
        width=10.0,
        height=10.0,
        channels=[GridChannel.OBSTACLES, GridChannel.PEDESTRIANS],
    )


@pytest.fixture
def single_channel_config():
    """Grid with only obstacles channel."""
    from robot_sf.nav.occupancy_grid import GridChannel, GridConfig

    return GridConfig(
        resolution=0.1,
        width=10.0,
        height=10.0,
        channels=[GridChannel.OBSTACLES],
    )


@pytest.fixture
def occupancy_grid(simple_grid_config):
    """Instantiated OccupancyGrid with simple config."""
    from robot_sf.nav.occupancy_grid import OccupancyGrid

    return OccupancyGrid(config=simple_grid_config)


@pytest.fixture
def robot_pose_center():
    """Robot at center of a 10x10m grid (world frame origin)."""
    return ((5.0, 5.0), 0.0)


@pytest.fixture
def robot_pose_corner():
    """Robot at corner of grid."""
    return ((1.0, 1.0), 0.0)


@pytest.fixture
def robot_pose_rotated():
    """Robot at center with 45° rotation."""
    import numpy as np

    return ((5.0, 5.0), np.pi / 4)


@pytest.fixture
def simple_obstacles():
    """Simple obstacle layout: two horizontal walls."""
    return [
        ((1.0, 3.0), (9.0, 3.0)),  # Horizontal wall at Y=3
        ((1.0, 7.0), (9.0, 7.0)),  # Horizontal wall at Y=7
    ]


@pytest.fixture
def complex_obstacles():
    """More complex obstacle layout: rectangular room with interior walls."""
    return [
        # Outer walls
        ((0.5, 0.5), (9.5, 0.5)),  # Bottom
        ((0.5, 9.5), (9.5, 9.5)),  # Top
        ((0.5, 0.5), (0.5, 9.5)),  # Left
        ((9.5, 0.5), (9.5, 9.5)),  # Right
        # Interior walls
        ((3.0, 2.0), (3.0, 8.0)),  # Vertical divider
        ((7.0, 2.0), (7.0, 8.0)),  # Vertical divider
    ]


@pytest.fixture
def simple_pedestrians():
    """Simple pedestrian layout: two pedestrians."""
    return [
        ((3.0, 5.0), 0.3),  # Pedestrian at (3, 5)
        ((7.0, 5.0), 0.3),  # Pedestrian at (7, 5)
    ]


@pytest.fixture
def crowded_pedestrians():
    """Crowded layout: 5 pedestrians in middle of grid."""
    return [
        ((4.5, 4.5), 0.3),
        ((5.5, 4.5), 0.3),
        ((5.0, 5.5), 0.3),
        ((4.5, 5.5), 0.3),
        ((5.5, 5.5), 0.3),
    ]


@pytest.fixture
def empty_pedestrians():
    """Empty pedestrian list."""
    return []


@pytest.fixture
def pre_generated_grid(occupancy_grid, simple_obstacles, simple_pedestrians, robot_pose_center):
    """Pre-generated grid with simple layout."""
    grid = occupancy_grid
    grid.generate(
        obstacles=simple_obstacles,
        pedestrians=simple_pedestrians,
        robot_pose=robot_pose_center,
        ego_frame=False,
    )
    return grid


# =====================================================================# Shared Subprocess Mock Fixture
# ==============================================================


def _build_matcher_predicate(
    matcher: list[str] | tuple[str, ...] | str | Callable[[list[str]], bool],
) -> Callable[[list[str], dict[str, Any]], bool]:
    def predicate(cmd: list[str], kwargs: dict[str, Any]) -> bool:
        del kwargs
        if callable(matcher):
            return bool(matcher(cmd))
        if isinstance(matcher, (list, tuple)):
            matcher_list = [str(x) for x in matcher]
            return cmd == matcher_list or cmd[: len(matcher_list)] == matcher_list
        if isinstance(matcher, str):
            return bool(cmd and cmd[0] == matcher)
        return False

    return predicate


def _make_exception_handler(exc: Exception) -> Callable[..., Any]:
    def exc_handler(cmd: list[str], *args: Any, **kwargs: Any) -> Any:
        del cmd, args, kwargs
        raise exc

    return exc_handler


def _make_completed_process_handler(
    result: Any,
    stdout: str | None,
    stderr: str,
    returncode: int,
) -> Callable[..., Any]:
    if stdout is not None or returncode != 0 or stderr != "":
        out = stdout or ""
        code = returncode
    elif isinstance(result, str):
        out = result
        code = returncode
    elif isinstance(result, int):
        out = ""
        code = result
    elif result is not None:

        def obj_handler(cmd: list[str], *args: Any, **kwargs: Any) -> Any:
            del cmd, args, kwargs
            return result

        return obj_handler
    else:
        out = stdout or ""
        code = returncode

    def proc_handler(cmd: list[str], *args: Any, **kwargs: Any) -> Any:
        del args, kwargs
        return subprocess.CompletedProcess(cmd, code, stdout=out, stderr=stderr)

    return proc_handler


def _build_result_handler(
    result: Any,
    stdout: str | None,
    stderr: str,
    returncode: int,
) -> Callable[..., Any]:
    if isinstance(result, Exception):
        return _make_exception_handler(result)
    if callable(result):
        return result
    if isinstance(result, subprocess.CompletedProcess):

        def pass_proc(cmd: list[str], *args: Any, **kwargs: Any) -> Any:
            del cmd, args, kwargs
            return result

        return pass_proc

    return _make_completed_process_handler(result, stdout, stderr, returncode)


class FakeSubprocess:
    """Configurable subprocess mock for test assertions and deterministic returns."""

    def __init__(self) -> None:
        """Initialize an empty FakeSubprocess recorder."""
        self.calls: list[list[str]] = []
        self.kwargs_history: list[dict[str, Any]] = []
        self._handlers: list[
            tuple[
                Callable[[list[str], dict[str, Any]], bool],
                Callable[..., Any],
            ]
        ] = []
        self._default_handler: Callable[..., Any] | None = None

    def register(
        self,
        matcher: list[str] | tuple[str, ...] | str | Callable[[list[str]], bool],
        result: Any = None,
        *,
        stdout: str | None = None,
        stderr: str = "",
        returncode: int = 0,
    ) -> FakeSubprocess:
        """Register a handler for matching command invocations."""
        predicate = _build_matcher_predicate(matcher)
        handler = _build_result_handler(result, stdout, stderr, returncode)
        self._handlers.append((predicate, handler))
        return self

    def set_default(
        self,
        result: Any = None,
        *,
        stdout: str | None = None,
        stderr: str = "",
        returncode: int = 0,
    ) -> FakeSubprocess:
        """Set fallback result when no registered matchers match."""
        self._default_handler = _build_result_handler(result, stdout, stderr, returncode)
        return self

    def called(
        self, matcher: list[str] | tuple[str, ...] | str | Callable[[list[str]], bool]
    ) -> bool:
        """Check if any recorded call matches the matcher."""
        for cmd in self.calls:
            if callable(matcher) and matcher(cmd):
                return True
            if isinstance(matcher, (list, tuple)):
                matcher_list = [str(x) for x in matcher]
                if cmd == matcher_list or cmd[: len(matcher_list)] == matcher_list:
                    return True
            if isinstance(matcher, str) and cmd and cmd[0] == matcher:
                return True
        return False

    @property
    def call_count(self) -> int:
        return len(self.calls)

    @property
    def last_call(self) -> list[str] | None:
        return self.calls[-1] if self.calls else None

    @property
    def last_kwargs(self) -> dict[str, Any] | None:
        return self.kwargs_history[-1] if self.kwargs_history else None

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        if args:
            cmd_arg = args[0]
            rest_args = args[1:]
        elif "args" in kwargs:
            cmd_arg = kwargs["args"]
            rest_args = ()
        elif "command" in kwargs:
            cmd_arg = kwargs["command"]
            rest_args = ()
        elif "cmd" in kwargs:
            cmd_arg = kwargs["cmd"]
            rest_args = ()
        else:
            raise TypeError("fake_subprocess requires command arguments")

        if isinstance(cmd_arg, str):
            cmd = [cmd_arg]
        elif isinstance(cmd_arg, (list, tuple)):
            cmd = [str(x) for x in cmd_arg]
        else:
            cmd = [str(cmd_arg)]

        self.calls.append(cmd)
        self.kwargs_history.append(kwargs)

        for predicate, handler in self._handlers:
            if predicate(cmd, kwargs):
                return handler(cmd, *rest_args, **kwargs)

        if self._default_handler is not None:
            return self._default_handler(cmd, *rest_args, **kwargs)

        raise AssertionError(f"Unexpected subprocess command: {cmd} with kwargs={kwargs}")


@pytest.fixture
def fake_subprocess() -> FakeSubprocess:
    """Provide a configurable FakeSubprocess instance for mocking subprocess calls."""
    return FakeSubprocess()
