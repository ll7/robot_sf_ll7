"""Focused acceptance tests for the matched model comparison packet."""

import json
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import pytest

from robot_sf.benchmark.camera_ready._config import _load_campaign_scenarios

ROOT = Path(__file__).resolve().parents[2]
PLANNERS = ("orca", "social_force", "goal")
ARMS = ("sf_slow", "sf_typical", "hsfm_slow")
CELLS = {
    "classic_bottleneck_medium",
    "classic_doorway_low",
    "classic_head_on_corridor_low",
    "classic_urban_crossing_medium",
    "francis2023_perpendicular_traffic",
}
SOURCE = "a" * 40


@pytest.fixture
def packet():
    """Load the executable owned by this study."""
    path = Path(__file__).with_name("issue_10517_model_comparison.py")
    assert path.is_file(), "The matched model comparison admission contract is absent"
    spec = spec_from_file_location("issue_10517_model_comparison", path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_bound_design(packet, tmp_path):
    """Native campaign loading must retain the complete denominator and paired settings."""
    config = packet.load_design(packet.CONFIG)
    campaigns = packet.bind_campaigns(config, tmp_path, "campaign")
    assert tuple(campaigns) == ARMS
    inventories = []
    for key, campaign in campaigns.items():
        scenarios = _load_campaign_scenarios(campaign, repository_root=ROOT)
        assert tuple(p.key for p in campaign.planners) == PLANNERS
        assert len(scenarios) == 5
        assert {s["name"] for s in scenarios} == CELLS
        assert all(len(s["seeds"]) == 10 for s in scenarios)
        assert all(s["simulation_config"]["max_episode_steps"] == 600 for s in scenarios)
        assert all(
            s["simulation_config"]["pedestrian_model"]
            == ("hsfm_total_force_v1" if key == "hsfm_slow" else "social_force_default")
            for s in scenarios
        )
        assert all(
            s["simulation_config"]["desired_speed_mean"] == (1.29 if key == "sf_typical" else 0.65)
            for s in scenarios
        )
        inventories.append({(s["name"], seed) for s in scenarios for seed in s["seeds"]})
    assert inventories[0] == inventories[1] == inventories[2]
    assert all(1001 <= seed <= 1200 or 4001 <= seed <= 4600 for _, seed in inventories[0])
    assert len(ARMS) * len(PLANNERS) * len(inventories[0]) == 450


def _rows():
    """Two matched seeds with an authored SF/HSFM planner-order reversal."""
    rows = {arm: [] for arm in ARMS}
    winners = {"sf_slow": "orca", "sf_typical": "orca", "hsfm_slow": "goal"}
    for arm, winner in winners.items():
        for planner in PLANNERS:
            for seed in (1001, 1002):
                rows[arm].append(
                    {
                        "source_sha": SOURCE,
                        "scenario_id": "cell",
                        "planner": planner,
                        "seed": seed,
                        "outcome": "success" if planner == winner else "timeout",
                        "steps": 20,
                        "min_distance": 2.0,
                        "ped_force_mean": 1.0,
                        "collision": False,
                    }
                )
    return rows


def test_paired_analysis_retains_ties_and_reversals(packet):
    """A matched reversal is visible and shared ties have defined treatment."""
    result = packet.paired_analysis(_rows(), PLANNERS, bootstrap_samples=40)
    assert result["speed"]["kendall_tau_b"] == pytest.approx(1.0)
    assert result["family"]["kendall_tau_b"] == pytest.approx(-0.5)
    assert result["family"]["success_delta"]["orca"] == -1.0
    assert result["family"]["success_delta"]["goal"] == 1.0
    assert result["family"]["success_delta_interval"]["orca"] == [-1.0, -1.0]
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize(
    "corruption", ["missing", "duplicate", "unexpected", "old source", "identical"]
)
def test_census_refuses_invalid_comparison(packet, corruption):
    """A bad denominator or a whole misbound arm prevents downstream analysis."""
    rows = _rows()
    arm = rows["hsfm_slow"]
    if corruption == "missing":
        arm.pop()
    elif corruption == "duplicate":
        arm[-1] = arm[0].copy()
    elif corruption == "unexpected":
        arm[-1]["seed"] = 1003
    elif corruption == "old source":
        arm[-1]["source_sha"] = "b" * 40
    else:
        rows["hsfm_slow"] = [row.copy() for row in rows["sf_slow"]]
    expected = {(planner, "cell", seed) for planner in PLANNERS for seed in (1001, 1002)}
    symptoms = {
        "missing": "missing cells",
        "duplicate": "duplicate cell",
        "unexpected": "unexpected cell",
        "old source": "source mismatch",
        "identical": "indistinguishable from sf_slow",
    }
    with pytest.raises(ValueError, match=symptoms[corruption]):
        packet.admit_comparison(rows, expected, SOURCE)


def test_witness_refuses_equal_motion(packet):
    """An HSFM label on an identical deterministic trajectory must fail."""
    frames = [[(0.0, 0.0)], [(0.01, 0.0)]]
    with pytest.raises(ValueError, match="identical pedestrian motion"):
        packet.compare_motion(frames, frames, frames, frames)
    moved = [frames[0], [(0.02, 0.0)]]
    assert packet.compare_motion(frames, frames, moved, moved) == pytest.approx(0.01)
    with pytest.raises(ValueError, match="repeat"):
        packet.compare_motion(frames, moved, moved, moved)
