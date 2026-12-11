"""Perception-noise and latency arms of 0.2.0 wave 1 (campaign configs and seeded reruns).

Each arm is the main campaign with one setting changed: 0.10 m tracking noise on the positions
of tracked pedestrians, or a 200 ms control-to-actuation delay. Episode runs use development
seeds only.
"""

from __future__ import annotations

import gzip
import json
import math
from pathlib import Path
from typing import Any

import pytest
import yaml

from robot_sf.benchmark.camera_ready._config import _apply_campaign_scenario_options
from robot_sf.benchmark.map_runner.map_runner import run_map_batch
from robot_sf.training.scenario_loader import build_robot_config_from_scenario
from tests.benchmark.test_episode_inventory_v0_2_0 import _test_campaign

pytestmark = pytest.mark.new_feature_no_base(
    reason="The parent has no perception-noise or latency arm for 0.2.0."
)

ROOT = Path(__file__).resolve().parents[2]
BENCHMARKS = ROOT / "configs/benchmarks"
STEM = "paper_experiment_matrix_v2_h600_s30_benchmark_data_v0_2_0"
PLAN = BENCHMARKS / "campaign_v0_2_0_analysis.md"
SCHEMA = "robot_sf/benchmark/schemas/episode.schema.v1.json"
NOISE_KEY = "scenario_overrides.observation_visibility.tracking_noise_std_m"
LATENCY_KEY = "scenario_overrides.simulation_config.action_latency_ms"
ARMS = {"_obs_noise_010": (NOISE_KEY, 0.10), "_latency_200ms": (LATENCY_KEY, 200.0)}


def _load(suffix: str) -> dict[str, Any]:
    return yaml.safe_load((BENCHMARKS / f"{STEM}{suffix}.yaml").read_text(encoding="utf-8"))


def _flatten(value: Any, prefix: str = "") -> dict[str, Any]:
    if isinstance(value, dict):
        out: dict[str, Any] = {}
        for key, item in value.items():
            out.update(_flatten(item, f"{prefix}.{key}" if prefix else str(key)))
        return out
    return {prefix: value}


# ---------------------------------------------------------------- campaign configs


@pytest.mark.parametrize(("suffix", "treatment"), sorted(ARMS.items()))
def test_arm_differs_from_main_only_in_name_and_its_treatment(suffix, treatment):
    """Each arm is _main with only its name and one setting changed."""
    key, value = treatment
    main = _flatten(_load("_main"))
    arm = _flatten(_load(suffix))
    changed = {k for k in main.keys() | arm.keys() if main.get(k) != arm.get(k)}
    assert changed == {"name", key}
    assert arm["name"] == f"{STEM}{suffix}"
    assert arm[key] == pytest.approx(value)


def test_noise_arm_leaves_velocities_and_visibility_as_main():
    """Only tracked positions are perturbed; velocities and the visibility model stay as main."""
    visibility = _load("_obs_noise_010")["scenario_overrides"]["observation_visibility"]
    assert visibility["enabled"] is True
    assert visibility["tracking_noise_std_m"] == pytest.approx(0.10)
    assert "tracking_noise_std_mps" not in visibility
    assert _load("_main")["scenario_overrides"]["observation_visibility"][
        "tracking_noise_std_m"
    ] == pytest.approx(0.0)


def test_diff_check_refuses_a_second_change():
    """A second changed setting fails the equality check."""
    main = _flatten(_load("_main"))
    arm = _flatten(_load("_latency_200ms"))
    arm["scenario_overrides.observation_visibility.tracking_noise_std_mps"] = 0.1
    changed = {k for k in main.keys() | arm.keys() if main.get(k) != arm.get(k)}
    assert changed != {"name", LATENCY_KEY}


@pytest.mark.parametrize("suffix", sorted(ARMS))
def test_arm_resolves_to_the_effective_setting(tmp_path, suffix):
    """The loaded scenes carry 0.10 m noise, or a 200 ms delay of two 0.1 s steps."""
    cfg = _test_campaign(tmp_path, suffix)
    assert cfg.episode_inventory.expected_count == 20520
    scenario = {
        "name": "case",
        "map_file": str(ROOT / "maps/svg_maps/classic_crossing.svg"),
        "simulation_config": {"max_episode_steps": 600},
    }
    (case,) = _apply_campaign_scenario_options([scenario], cfg=cfg, seeds=[1001])
    config = build_robot_config_from_scenario(case, scenario_path=ROOT / "case.yaml")
    sim = config.sim_config
    visibility = config.observation_visibility
    assert math.isclose(sim.time_per_step_in_secs, 0.1)
    if suffix == "_obs_noise_010":
        assert visibility.tracking_noise_std_m == pytest.approx(0.10)
        assert visibility.tracking_noise_std_mps == 0.0
        assert sim.resolved_action_latency_steps == 0
    else:
        assert visibility.tracking_noise_std_m == 0.0
        assert sim.action_latency_metadata() == {
            "configured_steps": 0,
            "configured_ms": 200.0,
            "effective_steps": 2,
            "effective_ms": 200.0,
        }


# ---------------------------------------------------------------- seeded reruns


def _run(tmp_path: Path, tag: str, suffix: str, seed: int) -> dict[str, Any]:
    """Run one short social-force episode on a crossing map with the arm's treatments."""
    (tmp_path / "cfg").mkdir()
    cfg = _test_campaign(tmp_path / "cfg", suffix)
    scenario = {
        "name": "crossing",
        "map_file": "maps/svg_maps/classic_crossing.svg",
        "simulation_config": {"max_episode_steps": 40},
    }
    (case,) = _apply_campaign_scenario_options([scenario], cfg=cfg, seeds=[seed])
    case.pop("planner_speed_profile", None)
    rows = tmp_path / f"{tag}.jsonl"
    result = run_map_batch(
        [case],
        rows,
        SCHEMA,
        horizon=40,
        algo="social_force",
        resume=False,
        telemetry={"analysis_trace": "gzip"},
    )
    assert result["written"] == 1, result
    row = json.loads(rows.read_text(encoding="utf-8").splitlines()[0])
    trace = json.loads(gzip.decompress((tmp_path / row["episode_trajectory"]["path"]).read_bytes()))
    return {"row": row, "digest": row["episode_trajectory"]["sha256"], "trace": trace}


@pytest.fixture(scope="module")
def runs(tmp_path_factory) -> dict[str, dict[str, Any]]:
    """Main, both arms twice at one development seed, and the noise arm at a second seed."""
    base = tmp_path_factory.mktemp("noise_latency_runs")
    plan = {
        "main": ("_main", 1001),
        "noise_a": ("_obs_noise_010", 1001),
        "noise_b": ("_obs_noise_010", 1001),
        "noise_other_seed": ("_obs_noise_010", 1002),
        "latency_a": ("_latency_200ms", 1001),
        "latency_b": ("_latency_200ms", 1001),
    }
    out = {}
    for tag, (suffix, seed) in plan.items():
        (base / tag).mkdir()
        out[tag] = _run(base / tag, tag, suffix, seed)
    return out


def _robot_path(run: dict[str, Any]) -> list[Any]:
    """Robot positions per recorded step; the file digest also covers config identity."""
    return [step["robot"]["position"] for step in run["trace"]["steps"]]


def test_noise_reruns_are_bit_identical_for_one_seed(runs):
    """The noise stream comes from the episode seed: same seed, same trajectory bytes."""
    assert runs["noise_a"]["digest"] == runs["noise_b"]["digest"]
    assert runs["noise_a"]["digest"] != runs["noise_other_seed"]["digest"]
    assert _robot_path(runs["noise_a"]) != _robot_path(runs["main"])
    recorded = runs["noise_a"]["row"]["algorithm_metadata"]["observation_visibility"]
    assert recorded["tracking_noise_std_m"] == pytest.approx(0.10)
    assert recorded["tracking_noise_std_mps"] == 0.0


def test_latency_reruns_are_bit_identical_and_record_two_steps(runs):
    """The delay is deterministic, recorded per episode, and changes the trajectory."""
    assert runs["latency_a"]["digest"] == runs["latency_b"]["digest"]
    assert _robot_path(runs["latency_a"]) != _robot_path(runs["main"])
    assert runs["latency_a"]["row"]["action_latency"] == {
        "configured_steps": 0,
        "configured_ms": 200.0,
        "effective_steps": 2,
        "effective_ms": 200.0,
    }
    assert runs["main"]["row"]["action_latency"]["effective_steps"] == 0


@pytest.mark.parametrize("tag", ["noise_a", "latency_a"])
def test_arm_starts_from_the_main_state(runs, tag):
    """Neither treatment touches the reset: step zero equals main, so pairs are state-matched."""
    main_step = runs["main"]["trace"]["steps"][0]
    arm_step = runs[tag]["trace"]["steps"][0]
    assert arm_step["robot"] == main_step["robot"]
    assert arm_step["pedestrians"] == main_step["pedestrians"]


def test_latency_arm_holds_the_robot_while_the_delay_fills(runs):
    """The queue starts with two zero commands, so the robot moves first after step two."""
    steps = runs["latency_a"]["trace"]["steps"]
    start = steps[0]["robot"]["position"]
    assert steps[1]["robot"]["position"] == start
    assert steps[2]["robot"]["position"] == start
    assert steps[3]["robot"]["position"] != start
    main_steps = runs["main"]["trace"]["steps"]
    assert main_steps[1]["robot"]["position"] != main_steps[0]["robot"]["position"]


# ---------------------------------------------------------------- plan amendment


def test_plan_registers_both_arms_in_a_dated_amendment():
    """The analysis plan carries a separate dated section naming both arms and their count."""
    text = PLAN.read_text(encoding="utf-8")
    heading = "## Amendment 2026-12-11: perception-noise and latency arms"
    assert heading in text
    section = text.split(heading, 1)[1].split("\n## ", 1)[0]
    for needle in ("_obs_noise_010", "_latency_200ms", "0.10 m", "200 ms", "20,520"):
        assert needle in section, needle
    table = text.split("## Inputs and episode inventory", 1)[1].split("\n## ", 1)[0]
    assert "`_obs_noise_010`, `_latency_200ms`" in table
