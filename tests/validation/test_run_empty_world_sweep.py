"""Tests for the empty-world sweep inputs and execution."""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path
from types import ModuleType

import pytest

from scripts.validation import run_empty_world_sweep as sweep

REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("seeds", [[1001], [1001, 1002], [1030], [1001, 1030]])
def test_seed_guard_accepts_dev_seeds(seeds: list[int]) -> None:
    """Development seeds 1001-1030 pass unchanged."""
    assert sweep.assert_dev_seeds(seeds) == seeds


@pytest.mark.parametrize(
    "seeds",
    [[111], [140], [125], [1000], [1031], [1001, 111], [], [True], ["x"], [1001.5]],
)
def test_seed_guard_rejects_everything_else(seeds: list[object]) -> None:
    """Holdout 111-140, out-of-range, empty and non-integer seeds abort."""
    with pytest.raises(sweep.SeedGuardError):
        sweep.assert_dev_seeds(seeds)


def test_main_aborts_on_holdout_seed_before_touching_anything(tmp_path: Path) -> None:
    """The CLI rejects a holdout seed before verifying the head or running a campaign."""
    with pytest.raises(sweep.SeedGuardError):
        sweep.main(["--head-sha", "HEAD", "--seeds", "111", "--output-dir", str(tmp_path / "out")])
    assert not (tmp_path / "out").exists()


def test_remove_pedestrians_clears_every_source_and_sets_dev_seeds() -> None:
    """Density, single pedestrians and groups are removed; the rest is kept."""
    scenario = {
        "name": "fixture",
        "map_id": "classic_cross_trap",
        "simulation_config": {
            "max_episode_steps": 600,
            "ped_density": 0.08,
            "population_size": 4,
            "goal_completion_policy": "goal_zone_entry_v1",
        },
        "single_pedestrians": [{"id": "p1"}],
        "social_groups": [{"id": "g1"}],
        "seeds": [131, 132],  # seed-holdout: synthetic-fixture
    }
    out = sweep.remove_pedestrians(scenario, [1001, 1002])
    assert sweep.pedestrian_residue(out) == []
    assert out["simulation_config"]["ped_density"] == 0.0
    assert out["simulation_config"]["max_episode_steps"] == 600
    assert out["simulation_config"]["goal_completion_policy"] == "goal_zone_entry_v1"
    assert out["single_pedestrians"] == []
    assert out["social_groups"] == []
    assert out["seeds"] == [1001, 1002]
    assert scenario["single_pedestrians"] == [{"id": "p1"}]  # input untouched
    assert scenario["seeds"] == [131, 132]  # seed-holdout: synthetic-fixture


def test_remove_pedestrians_refuses_holdout_seeds() -> None:
    """Pedestrian removal cannot smuggle in evaluation seeds."""
    with pytest.raises(sweep.SeedGuardError):
        sweep.remove_pedestrians({"name": "x", "simulation_config": {}}, [111, 112])


def test_residue_detects_a_scenario_that_still_has_pedestrians() -> None:
    """A scenario that was not passed through the removal is reported."""
    residue = sweep.pedestrian_residue(
        {"simulation_config": {"ped_density": 0.05}, "single_pedestrians": [{"id": "a"}]}
    )
    assert "ped_density != 0" in residue
    assert "single_pedestrians present" in residue
    assert "runtime map-pedestrian removal flag missing" in residue


def test_classify_outcome_prefers_flags_over_ambiguous_reason() -> None:
    """A horizon run with reason 'terminated' is a timeout, not a generic termination."""
    row = {"termination_reason": "terminated", "outcome": {"timeout_event": True}, "metrics": {}}
    assert sweep.classify_outcome(row) == "timeout"
    assert sweep.classify_outcome({"metrics": {"success": True}}) == "success"
    assert sweep.classify_outcome({"outcome": {"collision_event": True}}) == "collision"


def test_width_diagnostic_does_not_inherit_historical_snqi_anchors(tmp_path):
    """Actor-free v2 diagnostics must reach metrics without incompatible v1 anchors."""
    import yaml

    from robot_sf.benchmark.camera_ready_campaign import load_campaign_config

    cfg_path, _ = sweep.build_derived_inputs(
        "width",
        seeds=[1001],
        arms=["goal"],
        scenarios_filter=None,
        workers=1,
        out_dir=tmp_path,
        step_trace=True,
    )
    payload = yaml.safe_load(cfg_path.read_text())
    assert payload["snqi_weights"] is None
    assert payload["snqi_baseline"] is None
    cfg = load_campaign_config(cfg_path)
    assert cfg.snqi_weights_path is None
    assert cfg.snqi_baseline_path is None
    source = yaml.safe_load((REPO_ROOT / sweep.SUITES["width"]).read_text())
    assert source["snqi_weights"] is not None
    assert source["snqi_baseline"] is not None


def test_derived_inputs_do_not_need_the_plant_marker_of_a_newer_loader(tmp_path, monkeypatch):
    """A receipt runs this script against an older baseline whose loader has no plant marker."""
    from robot_sf import training
    from robot_sf.training import scenario_loader

    kwargs = {
        "seeds": [1001],
        "arms": ["goal"],
        "scenarios_filter": None,
        "workers": 1,
        "step_trace": False,
    }
    _, current = sweep.build_derived_inputs("width", out_dir=tmp_path / "current", **kwargs)
    marker = scenario_loader.FROZEN_ROBOT_PLANT_SOURCE
    real_load = scenario_loader.load_scenarios

    def older_load(*args, **kw):
        return [{k: v for k, v in item.items() if k != marker} for item in real_load(*args, **kw)]

    older_loader = ModuleType(scenario_loader.__name__)
    older_loader.__dict__.update(vars(scenario_loader))
    del older_loader.FROZEN_ROBOT_PLANT_SOURCE
    older_loader.load_scenarios = older_load
    monkeypatch.setattr(training, "scenario_loader", older_loader)
    monkeypatch.setitem(sys.modules, scenario_loader.__name__, older_loader)
    _, older = sweep.build_derived_inputs("width", out_dir=tmp_path / "older", **kwargs)
    assert older == current


@pytest.mark.parametrize("arm", ["prediction_planner", "predictive_cem"])
def test_width_sweep_binds_the_legacy_world_radius_into_the_release_presets(
    tmp_path: Path, arm: str
) -> None:
    """The radius-less 0.2.0 presets get the width world's radius; the guard stays strict."""
    import yaml

    from robot_sf.benchmark.camera_ready_campaign import load_campaign_config
    from robot_sf.benchmark.map_runner_policies.map_runner_policy_resolution import (
        require_bound_pedestrian_radius,
    )
    from robot_sf.sim.sim_config import SimulationSettings

    cfg_path, scenarios = sweep.build_derived_inputs(
        "width",
        seeds=[1001],
        arms=[arm],
        scenarios_filter=None,
        workers=1,
        out_dir=tmp_path,
        step_trace=False,
    )
    # The width worlds are legacy and author no radius, so the world uses the default.
    assert all("ped_radius" not in (item.get("simulation_config") or {}) for item in scenarios)
    (planner,) = load_campaign_config(cfg_path).planners
    derived = yaml.safe_load(Path(planner.algo_config_path).read_text(encoding="utf-8"))
    require_bound_pedestrian_radius(arm, derived)
    assert derived["predictive_pedestrian_radius"] == SimulationSettings.ped_radius

    preset_path = next(
        entry["algo_config"]
        for entry in yaml.safe_load((REPO_ROOT / sweep.FOUNDATION_MAIN_CAMPAIGN).read_text())[
            "planners"
        ]
        if entry["key"] == arm
    )
    preset = yaml.safe_load((REPO_ROOT / preset_path).read_text(encoding="utf-8"))
    assert {
        key: value for key, value in derived.items() if key != "predictive_pedestrian_radius"
    } == preset
    with pytest.raises(ValueError, match="no pedestrian radius"):
        require_bound_pedestrian_radius(arm, preset)


@pytest.mark.slow  # Runs the real planners, including the registered model checkpoints.
@pytest.mark.parametrize(
    ("suite", "scenario"),
    [("main", "classic_bottleneck_low"), ("width", "francis2023_narrow_doorway_width_2p20")],
)
def test_sweep_planner_configs_pass_first_step_validation(
    tmp_path: Path, suite: str, scenario: str
) -> None:
    """Run every available planner and verify refusal of unstaged width predictors."""
    from robot_sf.benchmark.algorithm_readiness import predictive_planner_key
    from robot_sf.benchmark.camera_ready_campaign import load_campaign_config, run_campaign
    from robot_sf.benchmark.campaign.campaign_checkpoint_preflight import (
        CampaignCheckpointPreflightError,
        check_campaign_arm_checkpoints_preflight,
        iter_campaign_arm_checkpoint_references,
    )
    from robot_sf.models.registry import get_registry_entry

    path, scenarios = sweep.build_derived_inputs(
        suite,
        seeds=[1001],
        arms=None,
        scenarios_filter=[scenario],
        workers=1,
        out_dir=tmp_path,
        step_trace=True,
    )
    cfg = replace(
        load_campaign_config(path),
        horizon=1,
        scenario_horizons_path=None,
        scenario_horizons_sha256=None,
    )
    if suite == "width":
        # The width diagnostic borrows both release profiles. A fresh checkout cannot
        # run their real first step until the local-only asset has been published.
        model_id = "predictive_v0_2_0_world_v2_h20"
        keys = {
            ref.planner_key
            for ref in iter_campaign_arm_checkpoint_references(cfg)
            if ref.value == model_id
        }
        assert sorted(map(predictive_planner_key, keys)) == ["prediction_planner", "predictive_cem"]
        entry = get_registry_entry(model_id)
        if entry.get("local_only") and not (REPO_ROOT / entry["local_path"]).exists():
            with pytest.raises(CampaignCheckpointPreflightError, match="local_only_missing") as exc:
                check_campaign_arm_checkpoints_preflight(cfg)
            assert set(exc.value.arms) == keys
            cfg = replace(cfg, planners=tuple(p for p in cfg.planners if p.key not in keys))
            assert cfg.planners
    result = run_campaign(
        cfg, output_root=tmp_path, skip_publication_bundle=True, arm_isolation="in_process"
    )
    root = Path(result["campaign_root"])
    rows, axes = sweep.reconcile_execution(
        cfg, scenarios, sweep.load_rows(root), root, result, step_trace=True
    )
    assert axes["complete"], [
        (row["_sweep_arm"], row.get("_sweep_execution_error"))
        for row in rows
        if row["_sweep_execution_status"] != "written"
    ]
    assert all(row["steps"] == 1 for row in rows)
