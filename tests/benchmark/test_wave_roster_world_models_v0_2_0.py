"""The 0.2.0 wave rosters load no learned model trained for another simulated world.

Maintainer decision 2026-12-14: the wave-1 and wave-2 campaigns leave out every planner whose
learned model was trained for another world. PPO and guarded PPO with their 0.0.8/0.1.x weights
leave the rosters. The two predictive planners run the pedestrian predictor retrained on the
0.2.0 world in the final waves; the matrix-certification base config and the historical plant keep
the constant-velocity predictor.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from robot_sf.benchmark.camera_ready._config import load_campaign_config
from robot_sf.benchmark.campaign.campaign_checkpoint_preflight import (
    iter_campaign_arm_checkpoint_references,
)
from robot_sf.benchmark.map_runner_policies.map_runner_policy_resolution import (
    _build_socnav_config,
    _resolve_policy_search_candidate_runtime,
)
from robot_sf.planner.predictive_mppi import build_predictive_mppi_config
from robot_sf.planner.socnav import PredictionPlannerAdapter

pytestmark = pytest.mark.new_feature_no_base(
    reason="The parent wave rosters still carry old-weight PPO and the learned predictor."
)

ROOT = Path(__file__).resolve().parents[2]
BENCHMARKS = ROOT / "configs/benchmarks"
STEM = "paper_experiment_matrix_v2_h600_s30_benchmark_data_v0_2_0"
# The separate PPO path (replacement and retrained 0.2.0 weights) is out of the wave rosters.
PPO_PATH = {f"{STEM}_ppo_replacement", f"{STEM}_ppo_retrained"}
WAVE_CONFIGS = sorted(
    path
    for path in BENCHMARKS.glob(f"{STEM}*.yaml")
    if path.stem not in PPO_PATH and "planners" in yaml.safe_load(path.read_text())
)
OLD_WORLD_PLANNERS = {"ppo", "guarded_ppo"}
PREDICTIVE = ("prediction_planner", "predictive_mppi")
# SA-CADRL runs the published GA3C-CADRL network as a literature baseline; robot_sf never
# trained it for any world, so the decision does not cover it.
LITERATURE_MODELS = {("sacadrl", "ga3c_cadrl_iros18")}
# The pedestrian predictor retrained on the 0.2.0 world (#10835) is the only robot_sf model left.
RETRAINED_0_2_0_MODELS = {(key, "predictive_v0_2_0_world_all57_v1") for key in PREDICTIVE}
CONSTANT_VELOCITY_CONFIGS = [BENCHMARKS / f"{STEM}.yaml", BENCHMARKS / f"{STEM}_legacy_plant.yaml"]


def _ids(paths: list[Path]) -> list[str]:
    return [path.stem.removeprefix(STEM) or "(base)" for path in paths]


def test_wave_configs_are_found() -> None:
    """The glob sees the base, wave-1, wave-2 and RQ3 campaigns, without the PPO path."""
    names = {path.stem for path in WAVE_CONFIGS}
    assert {STEM, f"{STEM}_main", f"{STEM}_main_w28", f"{STEM}_wave_2_w28"} <= names
    assert not names & PPO_PATH
    assert len(WAVE_CONFIGS) >= 30


@pytest.mark.parametrize("path", WAVE_CONFIGS, ids=_ids(WAVE_CONFIGS))
def test_wave_roster_has_no_old_weight_ppo(path: Path) -> None:
    planners = yaml.safe_load(path.read_text())["planners"]
    assert not {p["key"] for p in planners} & OLD_WORLD_PLANNERS
    assert not {p["algo"] for p in planners} & OLD_WORLD_PLANNERS


@pytest.mark.parametrize("path", WAVE_CONFIGS, ids=_ids(WAVE_CONFIGS))
def test_wave_roster_loads_no_model_trained_for_another_world(path: Path) -> None:
    """The preflight finds only SA-CADRL's literature network and the retrained 0.2.0 predictor."""
    references = iter_campaign_arm_checkpoint_references(load_campaign_config(path))
    found = {(ref.planner_key, ref.value) for ref in references}
    assert found <= LITERATURE_MODELS | RETRAINED_0_2_0_MODELS


def _resolved_socnav(entry: dict) -> object:
    """Build the predictive planner's SocNav config the way the map runner does."""
    algo, raw = _resolve_policy_search_candidate_runtime(
        default_algo=entry["algo"],
        algo_config_path=str(ROOT / entry["algo_config"]),
        scenario={},
        config_root=ROOT,
    )
    assert algo == entry["key"]
    if algo == "predictive_mppi":
        return build_predictive_mppi_config(raw).socnav
    return _build_socnav_config(raw)


@pytest.mark.parametrize("path", CONSTANT_VELOCITY_CONFIGS, ids=_ids(CONSTANT_VELOCITY_CONFIGS))
def test_certification_and_historical_plant_use_the_constant_velocity_predictor(
    path: Path,
) -> None:
    entries = [p for p in yaml.safe_load(path.read_text())["planners"] if p["key"] in PREDICTIVE]
    for entry in entries:
        socnav = _resolved_socnav(entry)
        assert socnav.predictive_pedestrian_predictor == "constant_velocity", entry["key"]
        adapter = PredictionPlannerAdapter(socnav, allow_fallback=False)
        record = adapter.foresight_diagnostics()["pedestrian_predictor"]
        assert record["load_status"] == "not_required"
        assert record["requested_model_id"] is None


def test_constant_velocity_arm_is_no_longer_a_separate_campaign() -> None:
    """The withdrawn _pred_cv arm stays withdrawn (#10830)."""
    assert not list(BENCHMARKS.glob(f"{STEM}_pred_cv*.yaml"))
