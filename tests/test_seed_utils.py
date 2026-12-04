"""Tests for global seeding, torch determinism guards, and seed-state sampling."""

from __future__ import annotations

import importlib.util
import os
import random
import subprocess
import sys
from importlib.metadata import PackageNotFoundError

import pytest

import robot_sf.common.seed as seed_module
from robot_sf.common.seed import (
    _import_torch,
    _set_torch_deterministic_algorithms,
    get_seed_state_sample,
    set_global_seed,
)
from robot_sf.telemetry.gpu import classify_cuda_runtime


@pytest.fixture(autouse=True)
def restore_torch_determinism():
    """Reset torch deterministic knobs after each test to avoid bleed-over."""

    torch = _import_torch()
    if torch is None:
        yield
        return

    prev_algos = None
    if hasattr(torch, "are_deterministic_algorithms_enabled"):
        try:
            prev_algos = bool(torch.are_deterministic_algorithms_enabled())
        except Exception:  # pragma: no cover - defensive guard
            prev_algos = None

    prev_cudnn_det = getattr(getattr(torch, "backends", None), "cudnn", None)
    prev_det_flag = getattr(prev_cudnn_det, "deterministic", None) if prev_cudnn_det else None
    prev_bench_flag = getattr(prev_cudnn_det, "benchmark", None) if prev_cudnn_det else None

    yield

    try:
        if prev_algos is not None:
            _set_torch_deterministic_algorithms(torch, prev_algos)
        if prev_cudnn_det is not None:
            if prev_det_flag is not None:
                prev_cudnn_det.deterministic = prev_det_flag
            if prev_bench_flag is not None:
                prev_cudnn_det.benchmark = prev_bench_flag
    except Exception:  # pragma: no cover - best effort cleanup
        pass


def test_set_global_seed_determinism():
    """Re-seeding with the same seed reproduces the random and numpy state samples."""
    rep1 = set_global_seed(123, deterministic=True)
    s1 = get_seed_state_sample(n=5)
    rep2 = set_global_seed(123, deterministic=True)
    s2 = get_seed_state_sample(n=5)

    assert rep1.seed == rep2.seed == 123
    assert s1["random"] == s2["random"]
    assert s1["numpy"] == s2["numpy"]


essential = object()


def test_seed_changes_sequences():
    """Different global seeds produce different Python random sequences."""
    set_global_seed(111, deterministic=True)
    a = [random.random() for _ in range(3)]
    set_global_seed(222, deterministic=True)
    b = [random.random() for _ in range(3)]
    assert a != b


def test_matplotlib_headless_default():
    """Seeding sets MPLBACKEND to Agg for headless matplotlib rendering."""
    set_global_seed(0, deterministic=True)
    assert os.environ.get("MPLBACKEND") == "Agg"


@pytest.mark.parametrize(
    ("version", "compile_disabled"), [("2.13.0+cpu", "1"), ("2.14.1+cu130", "0")]
)
def test_torch_runtime_guard_preloads_triton(monkeypatch, version, compile_disabled):
    """Preload Triton for both affected releases and preserve 2.14 compilation."""
    monkeypatch.setattr(sys, "version_info", (3, 13))
    monkeypatch.setattr(seed_module, "package_version", lambda _name: version)
    for module_name in ("tensorflow", "tensorboard", "keras"):
        monkeypatch.delitem(sys.modules, module_name, raising=False)
    imported: list[str] = []
    monkeypatch.setattr(
        seed_module.importlib,
        "import_module",
        lambda name: imported.append(name) or object(),
    )
    monkeypatch.setenv("TORCH_COMPILE_DISABLE", "0")

    assert seed_module._configure_torch_runtime()
    assert imported == ["triton"]
    assert os.environ["TORCH_COMPILE_DISABLE"] == compile_disabled


def test_model_package_preloads_torch_runtime_before_direct_ppo_import():
    """Keep model resolution safe for callers that import SB3 immediately afterward."""
    try:
        version = seed_module.package_version("torch")
    except PackageNotFoundError:
        pytest.skip("Torch is not installed")
    if sys.version_info[:2] < (3, 11) or not str(version).split("+", 1)[0].startswith("2.13.0"):
        pytest.skip("the model-import boundary guard only applies to Torch 2.13/Python 3.11+")
    if importlib.util.find_spec("stable_baselines3") is None:
        pytest.skip("Stable-Baselines3 is not installed")

    thread_caps = {
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
    }
    probe = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import gymnasium as gym; import os, sys, importlib.util; "
                "assert os.environ.get('OMP_NUM_THREADS') == '1'; "
                "assert os.environ.get('MKL_NUM_THREADS') == '1'; "
                "assert os.environ.get('OPENBLAS_NUM_THREADS') == '1'; "
                "assert os.environ.get('NUMEXPR_NUM_THREADS') == '1'; "
                "import robot_sf.models; "
                "assert os.environ.get('TORCH_COMPILE_DISABLE') == '1'; "
                "assert importlib.util.find_spec('triton') is None or 'triton' in sys.modules; "
                "from stable_baselines3 import PPO; "
                "env = gym.make('CartPole-v1'); "
                "model = PPO('MlpPolicy', env, n_steps=8, batch_size=4, device='cpu'); "
                "assert model.policy.optimizer is not None; env.close()"
            ),
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
        env={**os.environ, **thread_caps},
    )
    assert probe.returncode == 0, f"stdout:\n{probe.stdout}\nstderr:\n{probe.stderr}"


def test_torch_213_runtime_guard_is_limited_to_supported_versions(monkeypatch):
    """Do not disable Torch compilation for unaffected interpreter/version pairs."""
    monkeypatch.setattr(sys, "version_info", (3, 10))
    monkeypatch.setattr(seed_module, "package_version", lambda _name: "2.13.0+cpu")
    monkeypatch.setenv("TORCH_COMPILE_DISABLE", "0")

    assert not seed_module._configure_torch_runtime()
    assert os.environ["TORCH_COMPILE_DISABLE"] == "0"


@pytest.mark.parametrize("conflicting_module", ("tensorflow", "tensorboard", "keras"))
def test_torch_213_runtime_guard_skips_triton_when_conflicting_modules_imported(
    monkeypatch, conflicting_module
):
    """Skip Triton when a conflicting module is already present in sys.modules."""
    monkeypatch.setattr(sys, "version_info", (3, 13))
    monkeypatch.setattr(seed_module, "package_version", lambda _name: "2.13.0+cpu")
    imported: list[str] = []
    monkeypatch.setattr(
        seed_module.importlib,
        "import_module",
        lambda name: imported.append(name) or object(),
    )
    monkeypatch.setenv("TORCH_COMPILE_DISABLE", "0")

    # Temporarily inject one conflicting top-level module into sys.modules.
    with monkeypatch.context() as ctx:
        ctx.setitem(sys.modules, conflicting_module, object())
        assert seed_module._configure_torch_runtime()
        # Should not have tried to import 'triton'
        assert imported == []
        assert os.environ["TORCH_COMPILE_DISABLE"] == "1"


def test_torch_optional_behavior():
    """Seed reports has_torch consistently with whether torch can be imported."""
    torch = _import_torch()
    rep = set_global_seed(7, deterministic=True)
    if torch is not None:
        assert rep.has_torch is True
    else:
        assert rep.has_torch is False


def test_torch_213_python311_plus_uses_c_level_determinism_setter(monkeypatch):
    """Avoid Torch 2.13.0's Python 3.11/3.12/3.13 Dynamo/Triton import path.

    The real Torch 2.13.0 ``_C._set_deterministic_algorithms`` builtin takes a
    single positional ``enabled`` flag. The double mirrors that exact arity so
    the test fails if the helper regresses to the 2-arg call that raised
    ``TypeError`` under the actual Torch 2.13.0 graph (issue #5556).
    """
    for py_ver in [(3, 11), (3, 12), (3, 13)]:
        monkeypatch.setattr(sys, "version_info", py_ver)

        calls: list[bool] = []

        class FakeC:
            def _set_deterministic_algorithms(self, enabled: bool):
                calls.append(bool(enabled))

        class FakeTorch:
            __version__ = "2.13.0rc1"
            _C = FakeC()

            @staticmethod
            def use_deterministic_algorithms(_enabled: bool):
                pytest.fail(f"Torch 2.13.0 Python {py_ver} guard must bypass the public wrapper")

        assert _set_torch_deterministic_algorithms(FakeTorch(), True)
        assert calls == [True]

        class MissingCSetterTorch:
            __version__ = "2.13.0"
            _C = object()

            @staticmethod
            def use_deterministic_algorithms(_enabled: bool):
                pytest.fail("Torch 2.13.0 fallback must not call the public wrapper")

        assert not _set_torch_deterministic_algorithms(MissingCSetterTorch(), False)


def test_torch_determinism_reports_unavailable_setter(monkeypatch):
    """Report incomplete torch determinism when no supported setter is available."""

    class FakeCudnn:
        deterministic = False
        benchmark = True

    class FakeBackends:
        cudnn = FakeCudnn()

    class FakeCuda:
        @staticmethod
        def is_available():
            return False

    class FakeTorch:
        __version__ = "2.13.0+cpu"
        _C = object()
        backends = FakeBackends()
        cuda = FakeCuda()

        @staticmethod
        def manual_seed(_seed: int):
            return None

    def fake_import_torch():
        return FakeTorch()

    monkeypatch.setattr(seed_module, "_import_torch", fake_import_torch)
    report = set_global_seed(11, deterministic=True)

    assert report.to_dict()["seed"] == 11
    assert report.torch_deterministic is None
    assert report.notes == "torch deterministic algorithm flag could not be applied"


torch = _import_torch()
_cuda_class = classify_cuda_runtime()
requires_cuda = pytest.mark.skipif(
    not _cuda_class.usable,
    reason=(
        "usable CUDA device required to exercise the Torch 2.13.0 GPU determinism path "
        f"(issue #5556); classified: {_cuda_class.status}: {_cuda_class.reason}"
    ),
)


@requires_cuda
def test_torch_213_determinism_guard_runs_on_cuda_device():
    """Exercise the merged Torch 2.13.0 determinism helpers on a real CUDA device.

    This is the remaining Definition-of-DoD item for issue #5556: prove the
    ``_set_torch_deterministic_algorithms`` C-level path does not segfault and
    actually enables deterministic algorithms when ``set_global_seed`` runs on a
    GPU. Skipped when no CUDA device is present, so it stays cheap-lane safe on
    CPU-only runners (it does not duplicate the mocked CPU-path coverage).
    """
    assert torch is not None and torch.cuda.is_available()

    report = set_global_seed(42, deterministic=True)
    assert report.has_torch is True
    assert report.torch_deterministic is True
    # The C-level setter must have flipped the global flag on, not silently no-op'd.
    assert torch.are_deterministic_algorithms_enabled() is True
    if hasattr(torch.backends, "cudnn"):
        assert torch.backends.cudnn.deterministic is True


@requires_cuda
def test_torch_213_cuda_seed_is_reproducible_across_calls():
    """A seeded CUDA RNG must produce identical tensors across two seeded calls.

    Reproduces the original regression contract (deterministic benchmark RNG) on
    the GPU without importing the Dynamo/Triton wrapper that segfaulted before the
    Torch 2.13.0 fix landed.
    """
    assert torch is not None
    set_global_seed(7, deterministic=True)
    a = torch.randn(4, 4, device="cuda")

    set_global_seed(7, deterministic=True)
    b = torch.randn(4, 4, device="cuda")

    assert torch.equal(a, b)


def test_startup_probe_overrides_inherited_thread_counts(monkeypatch):
    """The child starts bounded even when the parent allows eight BLAS threads."""
    thread_names = (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    )
    for name in thread_names:
        monkeypatch.setenv(name, "8")
    monkeypatch.setattr(seed_module, "package_version", lambda _name: "2.13.0+cpu")
    monkeypatch.setattr(importlib.util, "find_spec", lambda _name: object())
    calls = []

    def capture_probe(args, **kwargs):
        calls.append(args)
        child_env = kwargs.get("env", os.environ)
        assert {name: child_env[name] for name in thread_names} == dict.fromkeys(thread_names, "1")
        assert kwargs["timeout"] == 60
        return subprocess.CompletedProcess(args, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", capture_probe)
    test_model_package_preloads_torch_runtime_before_direct_ppo_import()
    assert len(calls) == 1
    assert "model.policy.optimizer is not None" in calls[0][2]
