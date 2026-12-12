"""Exercise emitted 0.0.8 sweep inputs and execution accounting without a campaign."""

import hashlib
import json
from collections import Counter

import pytest
import yaml

from robot_sf.benchmark.camera_ready._config import _load_campaign_scenarios
from robot_sf.benchmark.camera_ready_campaign import load_campaign_config
from robot_sf.common.robot_defaults import DEFAULT_ROBOT_RADIUS
from robot_sf.scenario_certification.v1 import scenario_actor_source_census
from robot_sf.training.scenario_loader import build_robot_config_from_scenario, load_scenarios
from scripts.validation import run_empty_world_sweep as sweep


@pytest.mark.parametrize(
    ("suite", "use_current_plant"), [("main", False), ("width", False), ("width", True)]
)
def test_unchanged_emitted_scenarios_load_from_arbitrary_output_dir(
    tmp_path, monkeypatch, suite, use_current_plant
):
    """Derived manifests reload with the source's effective robot plant and horizon."""
    if use_current_plant:
        template = yaml.safe_load((sweep.REPO_ROOT / sweep.SUITES[suite]).read_text())
        override = tmp_path / "override.yaml"
        override.write_text(
            yaml.safe_dump(
                {
                    "includes": [str(sweep.REPO_ROOT / template["scenario_matrix"])],
                    "scenario_overrides": {"robot_config": {"legacy_release_0_0_8": False}},
                }
            )
        )
        template["scenario_matrix"] = str(override)
        campaign = tmp_path / "campaign.yaml"
        campaign.write_text(yaml.safe_dump(template))
        monkeypatch.setitem(sweep.SUITES, suite, str(campaign))

    cfg_path, scenarios = sweep.build_derived_inputs(
        suite,
        seeds=[1001, 1002],
        arms=["goal"],
        scenarios_filter=None,
        workers=1,
        out_dir=tmp_path / "outside" / "inputs",
        step_trace=True,
    )
    cfg = load_campaign_config(cfg_path)
    assert cfg.horizon is None
    assert cfg.scenario_horizons_path is not None
    assert (
        cfg.scenario_horizons_sha256
        == hashlib.sha256(cfg.scenario_horizons_path.read_bytes()).hexdigest()
    )
    expected_budgets = {400: 24, 500: 13, 600: 9, 650: 1, 700: 1} if suite == "main" else {400: 3}
    assert Counter(row["simulation_config"]["max_episode_steps"] for row in scenarios) == (
        expected_budgets
    )
    consumed = load_scenarios(cfg.scenario_matrix_path)
    assert len(consumed) == len(scenarios)
    for scenario in consumed:
        config = build_robot_config_from_scenario(scenario, scenario_path=cfg.scenario_matrix_path)
        assert scenario_actor_source_census(config)["verified_empty"] is True
    # Campaigns deliberately normalize references against repository-root scoped_scenarios.
    resolved = _load_campaign_scenarios(cfg)
    assert Counter(row["simulation_config"]["max_episode_steps"] for row in resolved) == (
        expected_budgets
    )
    for scenario in resolved:
        config = build_robot_config_from_scenario(
            scenario, scenario_path=sweep.REPO_ROOT / "scoped_scenarios.json"
        )
        assert scenario_actor_source_census(config)["verified_empty"] is True
        plant = config.robot_config
        expected_plant = (DEFAULT_ROBOT_RADIUS, 3.2, 2.5) if use_current_plant else (1.0, 1.0, 1.0)
        assert (plant.radius, plant.max_angular_accel, plant.max_linear_decel) == expected_plant


@pytest.mark.parametrize("case", ["failed", "missing", "incomplete_trace", "complete", "raised"])
def test_cli_reports_failed_missing_and_incomplete_trace_slots(tmp_path, monkeypatch, case):
    import robot_sf.benchmark.camera_ready_campaign as campaign

    matrix = (
        sweep.REPO_ROOT / "configs/scenarios/classic_interactions_francis2023_release_0_0_8_v1.yaml"
    )
    output = tmp_path / "outside"
    root = output / "campaigns" / "empty_world_main"
    run = root / "runs" / "goal__differential_drive"
    run.mkdir(parents=True)
    if case == "failed":
        (run / "summary.json").write_text(
            json.dumps(
                {
                    "failures": [
                        {
                            "scenario_id": "classic_bottleneck_low",
                            "seed": 1001,
                            "error": "RuntimeError('documented runner failure')",
                        }
                    ]
                }
            )
        )
    elif case in {"incomplete_trace", "complete"}:
        from robot_sf.benchmark.map_runner.map_runner import _run_map_episode
        from robot_sf.training.scenario_loader import load_scenarios

        scenario = next(s for s in load_scenarios(matrix) if s["name"] == "classic_bottleneck_low")
        scenario = sweep.remove_pedestrians(scenario, [1001])
        row = _run_map_episode(
            scenario,
            1001,
            horizon=2,
            dt=0.1,
            record_forces=False,
            snqi_weights=None,
            snqi_baseline=None,
            algo="goal",
            scenario_path=matrix,
            record_simulation_step_trace=True,
        )
        if case == "incomplete_trace":
            row["algorithm_metadata"]["simulation_step_trace"]["steps"].pop()
        (run / "episodes.jsonl").write_text(json.dumps(row) + "\n")
    result = {
        "campaign_root": str(root),
        "campaign_execution_status": "failed" if case in {"failed", "raised"} else "completed",
        "status": "failed" if case in {"failed", "raised"} else "ok",
        "unexpected_failed_runs": int(case in {"failed", "raised"}),
        "exit_code": int(case in {"failed", "raised"}),
        "total_episodes": None
        if case == "raised"
        else int(case in {"incomplete_trace", "complete"}),
    }

    def simulated_campaign(*args, **kwargs):
        if case == "raised":
            raise RuntimeError("documented campaign failure")
        return result

    monkeypatch.setattr(campaign, "run_campaign", simulated_campaign)
    monkeypatch.setattr(sweep, "verify_head", lambda *_args, **_kwargs: "owned-test-head")
    code = sweep.main(
        [
            "--head-sha",
            "HEAD",
            "--suite",
            "main",
            "--arms",
            "goal",
            "--scenarios",
            "classic_bottleneck_low",
            "--workers",
            "1",
            "--seeds",
            "1001",
            "--output-dir",
            str(output),
        ]
    )
    assert code == int(case != "complete")
    rows = [json.loads(line) for line in (output / "episodes_main.jsonl").read_text().splitlines()]
    assert len(rows) == 1
    assert (
        rows[0]["execution_status"]
        == {
            "failed": "execution_failed",
            "missing": "missing_episode",
            "incomplete_trace": "incomplete_trace",
            "complete": "written",
            "raised": "execution_failed",
        }[case]
    )
    meta = json.loads((output / "execution_main.json").read_text())
    assert meta["campaign_execution_status"] == result["campaign_execution_status"]
    assert meta["unexpected_failed_runs"] == result["unexpected_failed_runs"]
    assert meta["exit_code"] == result["exit_code"]
    assert meta["complete"] is (case == "complete")
    assert rows[0]["execution_status"] in (output / "summary_main.csv").read_text()
    # Re-analysis retains exactly the same unavailable slot and nonzero completion status.
    assert sweep.main(
        [
            "--head-sha",
            "HEAD",
            "--suite",
            "main",
            "--arms",
            "goal",
            "--scenarios",
            "classic_bottleneck_low",
            "--workers",
            "1",
            "--seeds",
            "1001",
            "--output-dir",
            str(output),
            "--summarize-only",
        ]
    ) == int(case != "complete")
