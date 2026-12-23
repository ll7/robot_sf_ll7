"""The corrected 0.2.0 learned profiles share one twenty-step predictor.

Check the release pointers of both the historical and corrected predictors.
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
RECIPE = "configs/training/predictive/predictor_v0_2_0_world_v3_h20.yaml"
MODEL_ID = "predictive_v0_2_0_world_v3_h20"
MODEL_SHA256 = "dab201de9dec63e5fe8a20ee95a78b16bd878bd9787c365b7d9f3159f9f0db7e"
MODEL_BYTES = 5014969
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


def test_registry_pins_the_released_recipe_checkpoint() -> None:
    entry = get_registry_entry(MODEL_ID)
    assert re.fullmatch(r"[0-9a-f]{64}", entry["sha256"])
    assert entry["size_bytes"] == MODEL_BYTES
    assert entry["sha256"] == MODEL_SHA256
    assert re.fullmatch(r"[0-9a-f]{40}", entry["commit"])
    assert entry["commit"] == "1b5f074ecd1362c99d6c15e5599e76af46a75e25"
    assert entry["config_path"] == RECIPE
    assert hashlib.sha256((ROOT / RECIPE).read_bytes()).hexdigest() == (
        "49db9c6618d76dff8ac83814d6d3d44dd241b6e2d6fba5dcf72e059d1bea441a"
    )
    assert _yaml(ROOT / RECIPE)["model_id"] == MODEL_ID
    assert entry["local_path"].endswith(f"{MODEL_ID}/{MODEL_ID}-predictive_model.pt")
    # The checkpoint of the final world gets its public release pointer before publication.
    release = entry.get("github_release")
    assert release or entry["local_only"] is True
    if release:
        assert release["size_bytes"] == entry["size_bytes"]
        assert release["metadata_asset"] == f"{MODEL_ID}-metadata.json"


@pytest.mark.parametrize(
    ("identifier", "tag", "asset", "digest"),
    [
        (HISTORICAL_ID, RELEASE_TAG, RELEASE_ASSET, RELEASE_SHA256),
        (
            "predictive_v0_2_0_world_v2_h20",
            "models-predictor-v0-2-0-world-v2-h20-2026-12-17",
            "predictive_v0_2_0_world_v2_h20-predictive_model.pt",
            "35243d4f18e2835de12c58e8d30cd8dbea52e0539abf7d84f09a04bf77d6b63a",
        ),
    ],
)
def test_fresh_checkout_resolves_the_pinned_predictor_from_its_public_release(
    identifier: str,
    tag: str,
    asset: str,
    digest: str,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Without a staged copy, resolution downloads the pinned asset instead of refusing."""
    entry = get_registry_entry(identifier)
    assert not entry.get("local_only")
    assert entry["public_artifact_source"] == "github_release"
    release = entry["github_release"]
    assert release["repo"] == "ll7/robot_sf_ll7"
    assert release["tag"] == tag
    assert release["asset_name"] == asset
    assert release["sha256"] == digest == entry["sha256"]
    assert release["url"] == (
        f"https://github.com/ll7/robot_sf_ll7/releases/download/{tag}/{asset}"
    )

    fetched: list[str] = []

    def _fake_download(url: str, target: Path, *, expected_sha256: str = "", **_: Any) -> None:
        fetched.append(url)
        assert expected_sha256 == digest
        target.write_bytes(b"")

    monkeypatch.setattr(model_registry, "_stream_download_url", _fake_download)
    monkeypatch.delenv("ROBOT_SF_DISABLE_MODEL_DOWNLOADS", raising=False)
    monkeypatch.chdir(tmp_path)  # no staged checkpoint at local_path here
    resolved = model_registry.resolve_model_path(
        identifier, registry_path=ROOT / "model/registry.yaml", cache_dir=tmp_path / "cache"
    )
    assert fetched == [release["url"]]
    assert resolved == tmp_path / "cache" / identifier / asset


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
