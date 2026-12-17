"""Exercise the development pairing check at its CLI and comparison boundaries."""

from __future__ import annotations

import json
import sys
from itertools import combinations
from math import dist
from typing import TYPE_CHECKING, Any

import pytest
import yaml

from robot_sf.benchmark.campaign_v0_2_0_analysis import comparison_config_path
from robot_sf.gym_env.robot_env import RobotEnv
from scripts.validation import check_step_zero_seed_pairing as pairing

if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture
def campaign_file(tmp_path: Path) -> Path:
    """Point a two-planner campaign at a real single-cell matrix."""
    config = tmp_path / "campaign.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "scenario_matrix": (
                    "configs/scenarios/single/francis2023_blind_corner_release_0_0_8_v1.yaml"
                ),
                "planners": [{"algo": "goal"}, {"algo": "social_force"}],
                "scenario_overrides": {"observation_visibility": {"tracking_noise_std_m": 0.0}},
            }
        ),
        encoding="utf-8",
    )

    return config


@pytest.mark.parametrize("shift_seed", [False, True])
def test_main_cli_captures_real_reset_and_reports_mismatch(
    campaign_file: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, shift_seed: bool
) -> None:
    """Stop before stepping and fail the main arm when one reset uses a different seed."""
    out = tmp_path / "report.json"

    def no_step(_env: RobotEnv, _action: Any) -> None:
        pytest.fail("The pairing check advanced the simulator")

    monkeypatch.setattr(RobotEnv, "step", no_step)
    if shift_seed:
        run_map_episode = pairing._run_map_episode

        def shifted_reset(scenario: dict, seed: int, **kwargs: Any) -> None:
            if kwargs["algo"] == "social_force":
                seed += 1
            run_map_episode(scenario, seed, **kwargs)

        monkeypatch.setattr(pairing, "_run_map_episode", shifted_reset)
    monkeypatch.setattr(
        sys,
        "argv",
        ["pairing", "--config", str(campaign_file), "--seeds", "1001", "--out", str(out)],
    )
    assert pairing.main() == int(shift_seed)
    result = json.loads(out.read_text(encoding="utf-8"))
    arm = result["arms"]["main"]
    assert result["step"] == 0
    assert arm["resets_captured"] == 2
    assert arm["reset_errors"] == 0
    assert all(row["state"]["pedestrian_positions_xy_m"] for row in arm["rows"])
    assert len({row["state_sha256"] for row in arm["rows"]}) == 1 + shift_seed
    assert len({row["geometry_sha256"] for row in arm["rows"]}) == 1 + shift_seed
    if shift_seed:
        assert "robot_pose" in arm["mismatches"][0]["fields"]


@pytest.mark.parametrize(
    ("comparison_case", "expected_exit"),
    [
        ("identical", 0),
        ("treatment-difference", 0),
        ("planner-disagreement", 1),
        ("reset-error", 1),
        ("missing-cell", 1),
        ("input-error", 1),
    ],
)
def test_cli_gates_comparison_arm_pairing(
    campaign_file: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    comparison_case: str,
    expected_exit: int,
) -> None:
    """Require complete, internally paired comparisons while permitting treatment differences."""
    comparison = tmp_path / "comparison.yaml"
    payload = yaml.safe_load(campaign_file.read_text(encoding="utf-8"))
    payload["dt"] = 0.1  # Identify the comparison in the stubbed reset.
    if comparison_case == "missing-cell":
        payload["scenario_matrix"] = "configs/scenarios/single/francis2023_intersection_wait.yaml"
    if comparison_case != "input-error":
        comparison.write_text(yaml.safe_dump(payload), encoding="utf-8")

    def capture(
        arm: pairing.CampaignArm, _cell: str, _seed: int, planner: Any
    ) -> tuple[dict, None]:
        x = 0
        if arm.dt == 0.1:
            if comparison_case == "reset-error":
                raise ValueError("comparison reset failed")
            if comparison_case == "treatment-difference" or (
                comparison_case == "planner-disagreement" and planner.key == "social_force"
            ):
                x = 1
        return {"robot_pose": [x, 0, 0], "pedestrian_positions_xy_m": [[2, 3]]}, None

    out = tmp_path / "report.json"
    monkeypatch.setattr(pairing, "_capture", capture)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "pairing",
            "--config",
            str(campaign_file),
            "--arm",
            f"comparison={comparison}",
            "--seeds",
            "1001",
            "--out",
            str(out),
        ],
    )
    exit_code = pairing.main()
    arms = json.loads(out.read_text(encoding="utf-8"))["arms"]
    assert arms["main"]["status"] == "paired"
    assert arms["comparison"]["status"] == (
        "paired" if comparison_case == "identical" else "unpaired"
    )
    assert exit_code == expected_exit


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        (None, []),
        ("robot_pose", ["robot_pose"]),
        (pairing.DESIRED_SPEEDS, [pairing.DESIRED_SPEEDS]),
    ],
)
def test_spread_exclusion_applies_only_between_arms(
    campaign_file: Path,
    monkeypatch: pytest.MonkeyPatch,
    change: str | None,
    expected: list[str],
) -> None:
    """Keep geometry and within-arm desired speeds in the comparison."""
    arm = pairing._load_arm(campaign_file)
    cell = next(iter(arm.scenarios))
    main = {"robot_pose": [0, 0, 0], pairing.DESIRED_SPEEDS: [1.3]}
    spread = {**main, pairing.DESIRED_SPEEDS: [1.1]}
    second = {**spread, "robot_pose": [1, 0, 0]} if change == "robot_pose" else spread
    if change == pairing.DESIRED_SPEEDS:
        second = main

    def capture(_arm: Any, _cell: str, _seed: int, planner: Any) -> tuple[dict, None]:
        state = spread if planner.key == "goal" else second
        return {**state, "pedestrian_positions_xy_m": [[2, 3]]}, None

    main["pedestrian_positions_xy_m"] = [[2, 3]]
    monkeypatch.setattr(pairing, "_capture", capture)
    result = pairing._check_arm(
        "speed_spread",
        arm,
        [cell],
        [1001],
        {(cell, 1001): {"goal": main}},
        (pairing.DESIRED_SPEEDS,),
    )
    assert result["status"] == ("unpaired" if expected else "paired")
    assert {field for mismatch in result["mismatches"] for field in mismatch["fields"]} == set(
        expected
    )


def test_legacy_plant_can_agree_internally_and_still_be_unpaired_from_main(
    campaign_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Report cross-arm position differences for both matched and fallback planner keys."""
    arm = pairing._load_arm(campaign_file)
    cell = next(iter(arm.scenarios))
    main = {"robot_pose": [0, 0, 0], "pedestrian_positions_xy_m": [[2, 3]]}
    legacy = {**main, "pedestrian_positions_xy_m": [[2, 4]]}

    def capture(_arm: Any, _cell: str, _seed: int, _planner: Any) -> tuple[dict, None]:
        return legacy, None

    monkeypatch.setattr(pairing, "_capture", capture)
    result = pairing._check_arm(
        "legacy_plant", arm, [cell], [1001], {(cell, 1001): {"goal": main}}, ()
    )

    assert result["status"] == "unpaired"
    assert len(result["mismatches"]) == 2
    assert {mismatch["planner"] for mismatch in result["mismatches"]} == {"goal", "social_force"}
    for mismatch in result["mismatches"]:
        assert mismatch["reference_arm"] == "main"
        assert mismatch["reference_planner"] == "goal"
        assert mismatch["fields"] == ["pedestrian_positions_xy_m"]


def test_spread_exclude_cli_accepts_initial_speeds(
    campaign_file: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Pass desired and initial speeds through to the speed_spread arm only."""
    seen: dict[str, tuple[str, ...]] = {}

    def record(name: str, *_args: Any) -> dict:
        seen[name] = _args[-1]
        return {
            "status": "paired",
            "resets_captured": 0,
            "reset_errors": 0,
            "mismatches": [],
            "missing_cells": [],
        }

    monkeypatch.setattr(pairing, "_check_arm", record)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "pairing",
            "--config",
            str(campaign_file),
            "--arm",
            f"speed_spread={campaign_file}",
            "--spread-exclude",
            pairing.DESIRED_SPEEDS,
            pairing.INITIAL_SPEEDS,
            "--seeds",
            "1001",
            "--out",
            str(tmp_path / "report.json"),
        ],
    )
    assert pairing.main() == 0
    assert seen == {
        "main": (),
        "speed_spread": (pairing.DESIRED_SPEEDS, pairing.INITIAL_SPEEDS),
    }


def test_seed_set_file_supplies_the_seeds_in_file_order(
    campaign_file: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A named seed set from a YAML file replaces the development default (plan: evaluation seeds)."""
    seen: dict[str, list[int]] = {}

    def record(name: str, _arm: Any, _cells: Any, seeds: list[int], *_args: Any) -> dict:
        seen[name] = seeds
        return {
            "status": "paired",
            "resets_captured": 0,
            "reset_errors": 0,
            "mismatches": [],
            "missing_cells": [],
        }

    seed_file = tmp_path / "seed_sets.yaml"
    seed_file.write_text(yaml.safe_dump({"sealed": [1003, 1001]}), encoding="utf-8")
    monkeypatch.setattr(pairing, "_check_arm", record)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "pairing",
            "--config",
            str(campaign_file),
            "--seed-set-file",
            str(seed_file),
            "--seed-set",
            "sealed",
            "--out",
            str(tmp_path / "report.json"),
        ],
    )
    assert pairing.main() == 0
    assert seen == {"main": [1003, 1001]}
    report = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
    assert report["seed_source"] == "seed_set_file"


@pytest.mark.parametrize(
    "extra",
    [["--seed-set", "missing"], ["--seeds", "1001"]],
)
def test_seed_set_file_refuses_missing_name_or_mixed_seed_sources(
    campaign_file: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, extra: list[str]
) -> None:
    """A missing set name or a second seed source stops before any reset."""
    seed_file = tmp_path / "seed_sets.yaml"
    seed_file.write_text(yaml.safe_dump({"sealed": [1001]}), encoding="utf-8")
    argv = ["pairing", "--config", str(campaign_file), "--seed-set-file", str(seed_file)]
    if extra[0] == "--seeds":
        argv += ["--seed-set", "sealed"]
    monkeypatch.setattr(sys, "argv", [*argv, *extra, "--out", str(tmp_path / "r.json")])
    with pytest.raises(SystemExit):
        pairing.main()


def test_dense_bottleneck_reset_keeps_full_crowd_across_planners() -> None:
    """A crowded development start must fit all walkers with no overlapping bodies."""
    arm = pairing._load_arm(comparison_config_path("density_high"))
    cell = "classic_realworld_double_bottleneck_high"
    planners = {planner.key: planner for planner in arm.planners}
    first, _ = pairing._capture(arm, cell, 1020, planners["goal"])
    second, _ = pairing._capture(arm, cell, 1020, planners["social_force"])
    assert first == second
    positions = first["pedestrian_positions_xy_m"]
    assert len(positions) == 146
    assert all(dist(a, b) >= 0.56 for a, b in combinations(positions, 2))
