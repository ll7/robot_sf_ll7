"""The corrected 0.2.0 learned profiles share one twenty-step predictor.

Keep the historical public download check independent of the staged successor.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

from robot_sf.models import registry as model_registry
from robot_sf.models.registry import get_registry_entry
from robot_sf.planner.predictive_cem import PredictiveCEMAdapter, build_predictive_cem_config
from robot_sf.planner.socnav import PredictionPlannerAdapter, SocNavPlannerConfig
from robot_sf.planner.socnav_base import _SOCNAV_CONFIG_INIT_KEYS

pytestmark = pytest.mark.new_feature_no_base(reason="The parent pins no retrained predictor.")

ROOT = Path(__file__).resolve().parents[2]
ALGOS = ROOT / "configs/algos"
RECIPE = "configs/training/predictive/predictor_v0_2_0_world_v2_h20.yaml"
MODEL_ID = "predictive_v0_2_0_world_v2_h20"
MODEL_SHA256 = "35243d4f18e2835de12c58e8d30cd8dbea52e0539abf7d84f09a04bf77d6b63a"
MODEL_BYTES = 5014905
HISTORICAL_ID = "predictive_v0_2_0_world_all57_v1"
RELEASE_TAG = "models-predictor-v0-2-0-all57-2026-12-14"
RELEASE_ASSET = f"{HISTORICAL_ID}-predictive_model.pt"
RELEASE_SHA256 = "34e9b08e3642ff0550a0ca1481c2479994f4430856e599b35a05c87baefac061"
A1_DEFECTIVE = {"predictive_proxy_selected_v2_full", "predictive_proxy_selected_v1"}
# The learned release profiles; the constant-velocity wave profiles name no model.
PROFILES = (
    "prediction_planner_release_v0_2_0_h20.yaml",
    "predictive_cem_release_v0_2_0_h20.yaml",
)


@pytest.fixture(autouse=True)
def _repo_root(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(ROOT)


def _yaml(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _socnav(profile: str):
    raw = _yaml(ALGOS / profile)
    if profile.startswith("predictive_cem"):
        return build_predictive_cem_config(raw).socnav
    allowed = set(SocNavPlannerConfig.__dataclass_fields__) | _SOCNAV_CONFIG_INIT_KEYS
    return SocNavPlannerConfig(**{key: value for key, value in raw.items() if key in allowed})


@pytest.mark.parametrize("profile", PROFILES)
def test_release_profiles_name_the_retrained_predictor(profile: str) -> None:
    raw = _yaml(ALGOS / profile)
    assert raw["predictive_model_id"] == MODEL_ID
    assert _socnav(profile).predictive_model_id == MODEL_ID
    assert raw["predictive_horizon_steps"] == 20
    assert raw["predictive_rollout_dt"] == 0.1


def test_registry_pins_the_recipe_checkpoint_until_its_release() -> None:
    entry = get_registry_entry(MODEL_ID)
    assert re.fullmatch(r"[0-9a-f]{64}", entry["sha256"])
    assert entry["size_bytes"] == MODEL_BYTES
    assert entry["sha256"] == MODEL_SHA256
    assert re.fullmatch(r"[0-9a-f]{40}", entry["commit"])
    assert entry["commit"] == "48de0c93b7576398ff8cd0c46cc68f725a7dd974"
    assert entry["config_path"] == RECIPE
    assert hashlib.sha256((ROOT / RECIPE).read_bytes()).hexdigest() == (
        "143255aa0103047f0635c38ef6ef4d2e4297241695d5a39c8546cc80815c046c"
    )
    assert _yaml(ROOT / RECIPE)["model_id"] == MODEL_ID
    assert entry["local_path"].endswith(f"{MODEL_ID}/{MODEL_ID}-predictive_model.pt")
    release = entry.get("github_release")
    if release is None:
        # Not yet uploaded: the repository's marker for a staged-only checkpoint.
        assert entry["local_only"] is True
        assert "Record a public release pointer before publication." in entry["notes"]
    else:
        assert not entry.get("local_only")
        assert entry["public_artifact_source"] == "github_release"
        assert release["sha256"] == entry["sha256"]
        assert release["size_bytes"] == entry["size_bytes"]


def test_fresh_checkout_resolves_the_historical_predictor_from_its_public_release(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Without a staged copy, resolution downloads the pinned asset instead of refusing."""
    entry = get_registry_entry(HISTORICAL_ID)
    assert not entry.get("local_only")
    assert entry["public_artifact_source"] == "github_release"
    release = entry["github_release"]
    assert release["repo"] == "ll7/robot_sf_ll7"
    assert release["tag"] == RELEASE_TAG
    assert release["asset_name"] == RELEASE_ASSET
    assert release["sha256"] == RELEASE_SHA256 == entry["sha256"]
    assert release["url"] == (
        f"https://github.com/ll7/robot_sf_ll7/releases/download/{RELEASE_TAG}/{RELEASE_ASSET}"
    )

    fetched: list[str] = []

    def _fake_download(url: str, target: Path, *, expected_sha256: str = "", **_: Any) -> None:
        fetched.append(url)
        assert expected_sha256 == RELEASE_SHA256
        target.write_bytes(b"")

    monkeypatch.setattr(model_registry, "_stream_download_url", _fake_download)
    monkeypatch.delenv("ROBOT_SF_DISABLE_MODEL_DOWNLOADS", raising=False)
    monkeypatch.chdir(tmp_path)  # no staged checkpoint at local_path here
    resolved = model_registry.resolve_model_path(
        HISTORICAL_ID, registry_path=ROOT / "model/registry.yaml", cache_dir=tmp_path / "cache"
    )
    assert fetched == [release["url"]]
    assert resolved == tmp_path / "cache" / HISTORICAL_ID / RELEASE_ASSET


def test_no_release_profile_keeps_an_a1_defective_predictor() -> None:
    for profile in PROFILES:
        assert _yaml(ALGOS / profile)["predictive_model_id"] not in A1_DEFECTIVE


@pytest.mark.parametrize("profile", PROFILES)
def test_staged_checkpoint_matches_the_pin_and_loads(profile: str) -> None:
    """Runs where the checkpoint is staged at local_path; skipped elsewhere."""
    entry = get_registry_entry(MODEL_ID)
    local = ROOT / entry["local_path"]
    if not local.is_file():
        pytest.skip("checkpoint not staged at local_path")
    data = local.read_bytes()
    assert hashlib.sha256(data).hexdigest() == entry["sha256"]
    assert len(data) == entry["size_bytes"]
    if profile.startswith("predictive_cem"):
        cem = PredictiveCEMAdapter(build_predictive_cem_config(_yaml(ALGOS / profile)))
        adapter = cem._predictor
    else:
        adapter = PredictionPlannerAdapter(_socnav(profile), allow_fallback=False)
    model = adapter._ensure_model()
    assert model is not None
    assert model.config.velocity_residual is True
    assert model.config.residual_dt == 0.1
    assert model.config.horizon_steps == 20
    record = adapter.foresight_diagnostics()["foresight_prediction"]
    assert record["load_status"] == "loaded"
    assert record["fallback_used"] is False
    assert record["observed_checkpoint_sha256"] == entry["sha256"]
    state = np.zeros((16, 4), dtype=np.float32)
    state[0] = [2.0, 0.0, -1.0, 0.0]
    mask = np.zeros(16, dtype=np.float32)
    mask[0] = 1.0
    future = adapter._predict_trajectories(state, mask)
    assert future.shape == (16, 20, 2)
    assert np.isfinite(future).all()
    # A walker 2 m ahead approaching at 1 m/s: the residual head stays near constant velocity
    # at the first 0.1 s step, and the forecast keeps approaching the robot.
    assert future[0, 0] == pytest.approx([1.9, 0.0], abs=0.05)
    assert future[0, -1, 0] < future[0, 0, 0]
