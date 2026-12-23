"""No run of the 0.2.0 study may draw its goals under the earlier rule by accident."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from scripts.tools.build_counter_experiment_parts import campaign_for, conditions

BENCHMARKS = Path(__file__).resolve().parents[2] / "configs/benchmarks"
PREFIX = "paper_experiment_matrix_v2_h600_s30_benchmark_data_v0_2_0_"
CAMPAIGNS = {
    path.stem.removeprefix(PREFIX): path for path in sorted(BENCHMARKS.glob(f"{PREFIX}*.yaml"))
}
#: These keep the earlier rule. A robot of 1.0 m radius belongs to the earlier study, and the
#: 1.22 m hallway of the width comparison leaves the 0.35 m robot 0.26 m on either side.
EARLIER_RULE = {"legacy_plant", "rq3_P0", "rq3_P0_w28", "rq3_P0r", "norm_width"}


def _rule(campaign: dict) -> str | None:
    settings = campaign.get("scenario_overrides", {}).get("simulation_config", {})
    return settings.get("robot_goal_sampling_policy")


def test_every_campaign_names_the_rule_except_the_listed_ones() -> None:
    """A new campaign has to take the rule or be listed here with its reason."""
    without = {
        name
        for name, path in CAMPAIGNS.items()
        if _rule(yaml.safe_load(path.read_text(encoding="utf-8"))) != "footprint_clearance_v2"
    }
    assert without == EARLIER_RULE


@pytest.mark.parametrize("name", sorted(conditions()))
def test_every_counter_experiment_inherits_the_rule(name: str) -> None:
    """The scene files of the extra situations still name the earlier rule; the campaign wins."""
    campaign, _ = campaign_for(name, conditions()[name])
    assert _rule(campaign) == "footprint_clearance_v2"
