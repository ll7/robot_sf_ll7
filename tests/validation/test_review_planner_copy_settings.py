"""Exercise the release review through its documented command."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

SCRIPT = Path(__file__).with_name("review_planner_copy_settings.py")
RUN_SETTINGS = {
    "max_linear_speed": 2.0,
    "max_angular_speed": 1.0,
    "max_linear_accel": 1.0,
    "max_linear_decel": 1.0,
    "max_angular_accel": 1.0,
    "robot_radius": 1.0,
    "forecast_horizon_steps": 8,
}


def _run_review(tmp_path, planners, resolved):
    campaign = tmp_path / "campaign.yaml"
    campaign.write_text(json.dumps({"dt": 0.1, "horizon": 600, "planners": planners}))
    records = tmp_path / "resolved.json"
    records.write_text(json.dumps({"run_settings": RUN_SETTINGS, "planners": resolved}))
    return subprocess.run(
        [sys.executable, str(SCRIPT), "--campaign", str(campaign), "--resolved", str(records)],
        capture_output=True,
        text=True,
        check=False,
    )


def test_reports_raw_copies_and_explains_only_supported_differences(tmp_path):
    """Report each configured copy, including nested fields and effective v4 clipping."""
    planners = [
        {"key": "older", "algo": "hybrid_rule_local_planner"},
        {"key": "newer", "algo": "hybrid_rule_local_planner"},
        {"key": "mppi", "algo": "predictive_mppi"},
        {"key": "off", "algo": "goal", "enabled": False},
    ]
    resolved = {
        "older": {
            "default": {
                "config": {
                    "max_linear_speed": 3.0,
                    "max_angular_speed": 1.2,
                    "max_linear_accel": 3.0,
                    "max_linear_decel": 2.5,
                    "max_angular_accel": 4.0,
                    "robot_radius_default": 0.3,
                }
            }
        },
        "newer": {
            "observed": {
                "config": {
                    "planner_variant": "hybrid_rule_v4_clearance_braking",
                    "max_angular_speed": 1.2,
                    "rollout_dt": 0.2,
                },
                "drive_limits": {"max_angular_speed": 1.0},
                "state_sources": {"dt": "observation.sim_timestep"},
            },
            "unverified": {
                "config": {
                    "planner_variant": "hybrid_rule_v4_clearance_braking",
                    "max_angular_speed": 1.2,
                }
            },
        },
        "mppi": {
            "default": {
                "config": {
                    "horizon_steps": 12,
                    "predictive_horizon_steps": 10,
                    "predictive_adaptive_horizon_enabled": True,
                    "predictive_horizon_boost_steps": 6,
                    "predictive_rollout_dt": 0.2,
                    "fallback_risk_dwa": [
                        {"robot_radius_m": 1.0, "max_linear_speed": 0.9, "dt": 0.1}
                    ],
                }
            }
        },
    }

    process = _run_review(tmp_path, planners, resolved)

    assert process.returncode == 0, process.stderr
    report = json.loads(process.stdout)
    rows = {
        (row["planner"], row["variant"], row["field"]): (
            row["planner_value"],
            row["run_value"],
            row["status"],
            row["disposition"],
        )
        for row in report["copies"]
    }
    assert rows == {
        ("older", "default", "max_linear_speed"): (3.0, 2.0, "MISMATCH", "review"),
        ("older", "default", "max_angular_speed"): (1.2, 1.0, "MISMATCH", "review"),
        ("older", "default", "max_linear_accel"): (3.0, 1.0, "MISMATCH", "review"),
        ("older", "default", "max_linear_decel"): (2.5, 1.0, "MISMATCH", "review"),
        ("older", "default", "max_angular_accel"): (4.0, 1.0, "MISMATCH", "review"),
        ("older", "default", "robot_radius_default"): (0.3, 1.0, "MISMATCH", "review"),
        ("newer", "observed", "max_angular_speed"): (1.2, 1.0, "MISMATCH", "drive_clipped"),
        ("newer", "observed", "rollout_dt"): (0.2, 0.1, "MISMATCH", "independent_rollout"),
        ("newer", "unverified", "max_angular_speed"): (1.2, 1.0, "MISMATCH", "review"),
        ("mppi", "default", "horizon_steps"): (12, 8, "MISMATCH", "review"),
        ("mppi", "default", "predictive_horizon_steps"): (10, 8, "MISMATCH", "review"),
        ("mppi", "default", "predictive_horizon_steps + predictive_horizon_boost_steps"): (
            16,
            8,
            "MISMATCH",
            "review",
        ),
        ("mppi", "default", "predictive_rollout_dt"): (0.2, 0.1, "MISMATCH", "review"),
        ("mppi", "default", "fallback_risk_dwa[0].robot_radius_m"): (1.0, 1.0, "MATCH", None),
        ("mppi", "default", "fallback_risk_dwa[0].max_linear_speed"): (
            0.9,
            2.0,
            "MISMATCH",
            "within_drive_limit",
        ),
        ("mppi", "default", "fallback_risk_dwa[0].dt"): (0.1, 0.1, "MATCH", None),
    }
    assert report["summary"] == {"planners": 3, "copies": 16, "mismatches": 14, "needs_review": 11}


def test_missing_enabled_planner_is_an_input_error(tmp_path):
    """A missing arm must never look like a check with zero mismatches."""
    process = _run_review(tmp_path, [{"key": "hybrid", "algo": "hybrid_rule_local_planner"}], {})

    assert process.returncode == 2
    assert "missing resolved planner: hybrid" in process.stderr
    assert not process.stdout


def test_missing_run_reference_needs_review(tmp_path):
    """Keep a declared planner value visible when the run has no reference for it."""
    process = _run_review(
        tmp_path,
        [{"key": "mppi", "algo": "predictive_mppi"}],
        {"mppi": {"default": {"config": {"forecast_horizon_s": 1.6}}}},
    )

    assert process.returncode == 0, process.stderr
    report = json.loads(process.stdout)
    assert report["copies"] == [
        {
            "planner": "mppi",
            "variant": "default",
            "field": "forecast_horizon_s",
            "setting": "forecast_horizon_s",
            "planner_value": 1.6,
            "run_value": None,
            "status": "NOT_DECLARED",
            "disposition": "review",
        }
    ]
    assert report["summary"]["needs_review"] == 1


def test_variant_run_settings_use_scenario_speed_limit(tmp_path):
    """Use the scenario cap for its variant and the campaign cap for the default."""
    process = _run_review(
        tmp_path,
        [{"key": "hybrid", "algo": "hybrid_rule_local_planner"}],
        {
            "hybrid": {
                "default": {"config": {"max_linear_speed": 2.0}},
                "overtaking": {
                    "config": {"max_linear_speed": 2.0},
                    "run_settings": {"max_linear_speed": 0.7},
                },
            }
        },
    )

    assert process.returncode == 0, process.stderr
    rows = json.loads(process.stdout)["copies"]
    assert [
        (row["variant"], row["run_value"], row["status"], row["disposition"]) for row in rows
    ] == [
        ("default", 2.0, "MATCH", None),
        ("overtaking", 0.7, "MISMATCH", "review"),
    ]


def test_foresight_time_step_remains_visible_when_foresight_is_disabled(tmp_path):
    """Distinguish disabled PPO foresight from a mismatched active predictor."""
    process = _run_review(
        tmp_path,
        [{"key": "policy", "algo": "ppo"}],
        {
            "policy": {
                "active": {
                    "config": {
                        "predictive_foresight_enabled": True,
                        "predictive_foresight_rollout_dt": 0.2,
                    }
                },
                "inactive": {
                    "config": {
                        "predictive_foresight_enabled": False,
                        "predictive_foresight_rollout_dt": 0.2,
                    }
                },
            }
        },
    )

    assert process.returncode == 0, process.stderr
    rows = json.loads(process.stdout)["copies"]
    assert [(row["variant"], row["status"], row["disposition"]) for row in rows] == [
        ("active", "MISMATCH", "review"),
        ("inactive", "MISMATCH", "inactive_foresight"),
    ]
