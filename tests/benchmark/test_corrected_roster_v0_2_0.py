"""Refuse same-size planner substitutions and stale predictors before the corrected freeze."""

from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
PREFIX = "paper_experiment_matrix_v2_h600_s30_benchmark_data_v0_2_0_"
PREDICTIVE = {"prediction_planner", "predictive_cem"}
ROSTER = {
    **{
        key: key
        for key in PREDICTIVE
        | {"goal", "social_force", "orca", "socnav_sampling", "sacadrl", "risk_dwa"}
    },
    "hybrid_rule_v4_fast_progress_static_escape": "hybrid_rule_local_planner",
    "hybrid_rule_v4_fast_progress_static_escape_continuous": "hybrid_rule_local_planner",
}
PARENTS = (
    "main speed_spread density_high radius_030 radius_040 radius_045 ped_radius_025 "
    "ped_radius_030 obs_noise_010 latency_200ms perfect_perception ped_inattentive "
    "ped_late_reaction norm_set wave_2"
).split()


def _check_roster(planners, profiles):
    enabled = [arm for arm in planners if arm.get("enabled", True)]
    if len(enabled) != len(ROSTER) or {a["key"]: a["algo"] for a in enabled} != ROSTER:
        raise ValueError("Unexpected corrected roster")
    for arm in enabled:
        if arm["key"] in PREDICTIVE:
            profile = profiles[arm["algo_config"]]
            if profile.get("predictive_model_id") != "predictive_v0_2_0_world_v2_h20":
                raise ValueError("Unexpected predictor")


def _load(arm):
    path = ROOT / "configs/benchmarks" / f"{PREFIX}{arm}.yaml"
    planners = yaml.safe_load(path.read_text(encoding="utf-8"))["planners"]
    profiles = {
        row["algo_config"]: yaml.safe_load((ROOT / row["algo_config"]).read_text(encoding="utf-8"))
        for row in planners
        if row["key"] in PREDICTIVE
    }
    return planners, profiles


@pytest.mark.parametrize("arm", PARENTS)
@pytest.mark.parametrize("suffix", ["", "_w28"])
def test_corrected_parent_roster(arm, suffix):
    """Check all ten identities in each execution variant, including the eight nonpredictive arms."""
    _check_roster(*_load(arm + suffix))


def test_same_size_roster_substitution():
    """Counting arms alone misses a substitution that retains both predictive planners."""
    planners, profiles = _load("main")
    next(p for p in planners if p["key"] == "goal")["algo"] = "orca"
    with pytest.raises(ValueError, match="roster"):
        _check_roster(planners, profiles)


@pytest.mark.parametrize("replaced", [1, 2])
def test_mixed_or_obsolete_predictor(replaced):
    """An old checkpoint in one or both profiles invalidates the corrected cohort."""
    planners, profiles = _load("main")
    for profile in list(profiles.values())[:replaced]:
        profile["predictive_model_id"] = "predictive_v0_2_0_world_all57_v1"
    with pytest.raises(ValueError, match="predictor"):
        _check_roster(planners, profiles)
