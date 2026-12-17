"""Constant-velocity pedestrian predictor of the 0.2.0 predictive planners.

Plan amendment 2026-12-14: the reference profiles are the former ``_pred_cv`` profiles without a
model id; the ``_pred_cv`` comparison arm is withdrawn because it would repeat ``_main``. The final
waves run the learned profiles with the predictor retrained on the 0.2.0 world
(test_wave_retrained_predictor_v0_2_0.py); the matrix-certification base config and the historical
plant keep constant velocity.
"""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any

import pytest
import yaml

from robot_sf.benchmark.map_runner_policies.map_runner_policy_resolution import (
    _build_socnav_config,
    _resolve_policy_search_candidate_runtime,
)
from robot_sf.planner.predictive_cem import build_predictive_cem_config
from robot_sf.planner.socnav import PredictionPlannerAdapter, SocNavPlannerConfig
from robot_sf.planner.socnav_base import _SOCNAV_CONFIG_INIT_KEYS

pytestmark = pytest.mark.new_feature_no_base(
    reason="The parent wave rosters use the learned predictor."
)

ROOT = Path(__file__).resolve().parents[2]
STEM = "configs/benchmarks/paper_experiment_matrix_v2_h600_s30_benchmark_data_v0_2_0"
ALGOS = ROOT / "configs/algos"
PLAN = ROOT / "configs/benchmarks/campaign_v0_2_0_analysis.md"
PREDICTIVE = ("prediction_planner", "predictive_cem")
SELECTOR = "predictive_pedestrian_predictor"
MODEL_ID = "predictive_model_id"
# The legacy plant keeps its own body radii; everything else equals the 0.2.0 reference.
LEGACY_PLANT_FIELDS = {("predictive_robot_radius",), ("predictive_pedestrian_radius",)}


def _yaml(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _differences(left: Any, right: Any, path: tuple = ()) -> set[tuple]:
    if isinstance(left, dict) and isinstance(right, dict):
        found: set[tuple] = set()
        for key in set(left) | set(right):
            if key not in left or key not in right:
                found.add((*path, key))
            else:
                found |= _differences(left[key], right[key], (*path, key))
        return found
    return set() if left == right else {path}


def _socnav_config(raw: dict[str, Any]) -> SocNavPlannerConfig:
    allowed = set(SocNavPlannerConfig.__dataclass_fields__) | _SOCNAV_CONFIG_INIT_KEYS
    return SocNavPlannerConfig(**{key: value for key, value in raw.items() if key in allowed})


@pytest.mark.parametrize("planner", PREDICTIVE)
def test_reference_differs_from_the_learned_profile_only_in_the_predictor(planner: str) -> None:
    """The reference selects constant velocity and names no model; nothing else changes."""
    learned = _yaml(ALGOS / f"{planner}_release_v0_2_0.yaml")
    reference = _yaml(ALGOS / f"{planner}_release_v0_2_0_h20_pred_cv.yaml")
    short = _yaml(ALGOS / f"{planner}_release_v0_2_0_pred_cv.yaml")
    fields = ["predictive_horizon_steps"]
    if planner == "predictive_cem":
        fields.append("horizon_steps")
    for field in fields:
        assert short[field] == 8
        assert reference[field] == 20
    assert _differences(reference, short) == {(field,) for field in fields}
    assert _differences(learned, reference) == {(SELECTOR,), (MODEL_ID,)}
    assert reference[SELECTOR] == "constant_velocity"
    assert MODEL_ID not in reference
    assert SELECTOR not in learned


@pytest.mark.parametrize("planner", PREDICTIVE)
def test_legacy_plant_profile_is_the_reference_with_the_legacy_radii(planner: str) -> None:
    reference = _yaml(ALGOS / f"{planner}_release_v0_2_0_pred_cv.yaml")
    legacy = _yaml(ALGOS / f"{planner}_release_v0_2_0_legacy_plant.yaml")
    assert _differences(reference, legacy) == LEGACY_PLANT_FIELDS
    assert legacy[SELECTOR] == "constant_velocity"


@pytest.mark.parametrize("planner", PREDICTIVE)
def test_reference_builds_a_constant_velocity_planner(planner: str) -> None:
    """The YAML key reaches the planner through the runtime config builders."""
    raw = _yaml(ALGOS / f"{planner}_release_v0_2_0_pred_cv.yaml")
    if planner == "predictive_cem":
        socnav = build_predictive_cem_config(raw).socnav
    else:
        socnav = _socnav_config(raw)
    assert socnav.predictive_pedestrian_predictor == "constant_velocity"
    adapter = PredictionPlannerAdapter(socnav, allow_fallback=False)
    record = adapter.foresight_diagnostics()["pedestrian_predictor"]
    assert record["load_status"] == "not_required"


def _resolved(algo_config: Path, planner: str) -> dict[str, Any]:
    """Resolve one profile the way the map runner does and flatten its config."""
    algo, raw = _resolve_policy_search_candidate_runtime(
        default_algo=planner, algo_config_path=str(algo_config), scenario={}, config_root=ROOT
    )
    if algo == "predictive_cem":
        built = build_predictive_cem_config(raw)
        socnav, flat = built.socnav, asdict(built)
        flat.pop("socnav")
    else:
        socnav, flat = _build_socnav_config(raw), {}
    flat.update({f"socnav.{k}": v for k, v in asdict(socnav).items()})
    flat.update({f"socnav.{k}": getattr(socnav, k) for k in _SOCNAV_CONFIG_INIT_KEYS})
    return {"algo": algo, **flat}


@pytest.mark.parametrize("planner", PREDICTIVE)
def test_resolved_reference_differs_from_learned_only_in_the_predictor(planner: str) -> None:
    """Every value the runner builds equals the learned profile except predictor and model id.

    The resolved config still carries the dataclass default model id, which the
    constant-velocity predictor never reads.
    """
    learned = _resolved(ALGOS / f"{planner}_release_v0_2_0.yaml", planner)
    reference = _resolved(ALGOS / f"{planner}_release_v0_2_0_h20_pred_cv.yaml", planner)
    assert learned["algo"] == reference["algo"] == planner
    changed = {k for k in learned.keys() | reference.keys() if learned.get(k) != reference.get(k)}
    assert changed <= {f"socnav.{SELECTOR}", f"socnav.{MODEL_ID}"}
    assert f"socnav.{SELECTOR}" in changed
    assert reference[f"socnav.{SELECTOR}"] == "constant_velocity"
    assert reference["socnav.goal_tolerance"] == learned["socnav.goal_tolerance"] == 0.20


def test_algo_diff_check_refuses_any_other_change() -> None:
    learned = _yaml(ALGOS / "prediction_planner_release_v0_2_0.yaml")
    for mutate in (
        lambda c: c.update(predictive_horizon_steps=12),
        lambda c: c.pop("goal_tolerance"),
    ):
        changed = {k: v for k, v in learned.items() if k != MODEL_ID}
        changed[SELECTOR] = "constant_velocity"
        mutate(changed)
        assert _differences(learned, changed) != {(SELECTOR,), (MODEL_ID,)}


@pytest.mark.parametrize("suffix", ["", "_legacy_plant"])
def test_campaigns_run_the_constant_velocity_profiles(suffix: str) -> None:
    entries = {p["key"]: p for p in _yaml(ROOT / f"{STEM}{suffix}.yaml")["planners"]}
    variant = "_legacy_plant" if suffix == "_legacy_plant" else "_pred_cv"
    for planner in PREDICTIVE:
        assert entries[planner]["algo_config"] == (
            f"configs/algos/{planner}_release_v0_2_0{variant}.yaml"
        )


def test_plan_records_the_decision_and_withdraws_the_arm() -> None:
    text = PLAN.read_text(encoding="utf-8")
    heading = "## Amendment 2026-12-14: no learned models trained for another world"
    assert heading in text
    section = text.split(heading, 1)[1].split("\n## ", 1)[0]
    for needle in ("constant-velocity", "`_pred_cv` withdrawn", "17,100", "PPO"):
        assert needle in section, needle
    arm = text.split("## Amendment 2026-12-11: constant-velocity predictor arm", 1)[1]
    assert arm.lstrip().startswith("Withdrawn on 2026-12-14")
    inventory = text.split("## Inputs and episode inventory", 1)[1].split("\n## ", 1)[0]
    assert "_pred_cv" not in inventory
