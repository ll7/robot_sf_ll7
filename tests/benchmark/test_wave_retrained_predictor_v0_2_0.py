"""The final 0.2.0 waves run the two predictive planners with the retrained predictor.

Maintainer decision 2026-12-14: the pedestrian predictor is retrained on the 0.2.0 world
(``predictive_v0_2_0_world_all57_v1``, #10835) and Prediction Planner and Predictive MPPI use it
in the final waves. Every wave arm is read against ``_main`` on matched keys, so each arm and its
28-worker twin names the same two learned release profiles. The matrix-certification base config,
the parked historical plant and the constant-velocity reference addenda ``_main_cvref`` and
``_wave_2_cvref`` (plan amendment 2026-12-15) keep the constant-velocity predictor.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from robot_sf.benchmark.map_runner_policies.map_runner_policy_resolution import (
    _build_socnav_config,
    _resolve_policy_search_candidate_runtime,
)
from robot_sf.planner.predictive_mppi import build_predictive_mppi_config
from robot_sf.planner.socnav_base import PREDICTIVE_PREDICTOR_LEARNED

pytestmark = pytest.mark.new_feature_no_base(
    reason="The parent wave rosters run the constant-velocity predictor."
)

ROOT = Path(__file__).resolve().parents[2]
BENCHMARKS = ROOT / "configs/benchmarks"
STEM = "paper_experiment_matrix_v2_h600_s30_benchmark_data_v0_2_0"
PREDICTIVE = ("prediction_planner", "predictive_mppi")
RETRAINED_MODEL_ID = "predictive_v0_2_0_world_all57_v1"
# Wave 1 (main and every arm read against it), the norm set and wave 2.
WAVE_ARMS = (
    "main",
    "speed_spread",
    "density_high",
    "legacy_planner_caps",
    "radius_030",
    "radius_040",
    "radius_045",
    "ped_radius_025",
    "ped_radius_030",
    "obs_noise_010",
    "latency_200ms",
    "perfect_perception",
    "ped_inattentive",
    "ped_late_reaction",
    "norm_width",
    "norm_set",
    "wave_2",
)
FINAL_WAVE = tuple(
    suffix
    for arm in WAVE_ARMS
    for suffix in (f"_{arm}", f"_{arm}_w28")
    if (BENCHMARKS / f"{STEM}{suffix}.yaml").is_file()
)
# Matrix-certification base config (development seeds) and the parked historical plant.
CONSTANT_VELOCITY = {"": "_pred_cv", "_legacy_plant": "_legacy_plant"}
# Constant-velocity reference addenda of _main and _wave_2 (plan amendment 2026-12-15); their
# like-for-like check is test_cv_reference_addenda_v0_2_0.py.
CV_REFERENCE_ADDENDA = dict.fromkeys(
    ("_main_cvref", "_main_cvref_w28", "_wave_2_cvref", "_wave_2_cvref_w28"), "_pred_cv"
)


def _planners(suffix: str) -> dict[str, dict]:
    payload = yaml.safe_load((BENCHMARKS / f"{STEM}{suffix}.yaml").read_text(encoding="utf-8"))
    return {entry["key"]: entry for entry in payload["planners"]}


def _resolved_socnav(entry: dict) -> object:
    """Build the planner's SocNav config the way the map runner does."""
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


def test_final_wave_covers_every_arm_and_its_28_worker_twin() -> None:
    assert len(FINAL_WAVE) == 32
    assert {"_main", "_main_w28", "_norm_set_w28", "_wave_2_w28", "_norm_width"} <= set(FINAL_WAVE)


def test_every_campaign_with_a_predictive_planner_is_classified() -> None:
    """A new 0.2.0 campaign with a predictive planner must choose its predictor here."""
    found = set()
    for path in BENCHMARKS.glob(f"{STEM}*.yaml"):
        planners = yaml.safe_load(path.read_text(encoding="utf-8")).get("planners", [])
        if {entry["key"] for entry in planners} & set(PREDICTIVE):
            found.add(path.stem.removeprefix(STEM))
    assert found == set(FINAL_WAVE) | set(CONSTANT_VELOCITY) | set(CV_REFERENCE_ADDENDA)


@pytest.mark.parametrize("suffix", FINAL_WAVE)
def test_final_wave_names_the_learned_release_profiles(suffix: str) -> None:
    entries = _planners(suffix)
    for planner in PREDICTIVE:
        assert entries[planner]["algo_config"] == f"configs/algos/{planner}_release_v0_2_0.yaml"


@pytest.mark.parametrize("suffix", FINAL_WAVE)
def test_final_wave_resolves_the_retrained_predictor(suffix: str) -> None:
    for planner in PREDICTIVE:
        socnav = _resolved_socnav(_planners(suffix)[planner])
        assert socnav.predictive_pedestrian_predictor == PREDICTIVE_PREDICTOR_LEARNED, planner
        assert socnav.predictive_model_id == RETRAINED_MODEL_ID, planner


@pytest.mark.parametrize("suffix", sorted(CONSTANT_VELOCITY | CV_REFERENCE_ADDENDA))
def test_certification_plant_and_reference_addenda_keep_constant_velocity(suffix: str) -> None:
    entries = _planners(suffix)
    for planner in PREDICTIVE:
        variant = (CONSTANT_VELOCITY | CV_REFERENCE_ADDENDA)[suffix]
        assert entries[planner]["algo_config"] == (
            f"configs/algos/{planner}_release_v0_2_0{variant}.yaml"
        )
        assert _resolved_socnav(entries[planner]).predictive_pedestrian_predictor == (
            "constant_velocity"
        )
