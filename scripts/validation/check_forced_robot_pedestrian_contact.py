"""Check one forced robot-pedestrian contact through the campaign result table.

Run from the repository root with a fresh output directory:

    uv run python scripts/validation/check_forced_robot_pedestrian_contact.py --out-dir output/g5-contact

The fixture uses the foundation wall profile. A stationary robot receives zero
commands while an authored pedestrian walks across its footprint. The fixture
disables the soft pedestrian-robot repulsion to force the encounter. The hard
pedestrian contact correction, runtime collision detection and reporting run
through their normal implementations.
"""

from __future__ import annotations

import argparse
import csv
import json
from math import dist
from pathlib import Path
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

from jsonschema import ValidationError
from pysocialforce.contact import VelocityProjection

from robot_sf.benchmark.aggregate import compute_aggregates, read_jsonl
from robot_sf.benchmark.camera_ready._artifacts import _write_table_artifacts
from robot_sf.benchmark.camera_ready._config_types import PlannerSpec
from robot_sf.benchmark.camera_ready._reporting import _planner_report_row
from robot_sf.benchmark.camera_ready.campaign import _CAMPAIGN_TABLE_HEADERS
from robot_sf.benchmark.map_runner.map_runner import _run_map_episode, _write_validated
from robot_sf.benchmark.schema_validator import load_schema
from robot_sf.benchmark.seed_bands import DEV_SEEDS

if TYPE_CHECKING:
    from robot_sf.benchmark.types import EpisodeRecordDict

SCENARIO = "forced_robot_pedestrian_contact"
ALGO = "native_command"
WALL_PROFILE = "moussaid_2009_nearest_v1"
SEED = 1001
COLLISION_COUNT_FIELDS = (
    "collisions_mean",
    "ped_collision_count_mean",
    "total_collision_count_mean",
)


def _write_map(path: Path) -> None:
    """Author one straight walker path through the robot's spawn zone."""
    layout = {
        "x_margin": [0, 20],
        "y_margin": [0, 12],
        "obstacles": [],
        "robot_spawn_zones": [[[5, 6], [5.02, 6], [5, 6.02]]],
        "robot_goal_zones": [[[15, 6], [15.02, 6], [15, 6.02]]],
        "robot_routes": [{"spawn_id": 0, "goal_id": 0, "waypoints": [[5, 6], [15, 6]]}],
        "ped_spawn_zones": [],
        "ped_goal_zones": [],
        "ped_crowded_zones": [],
        "ped_routes": [],
        "single_pedestrians": [{"id": "walker", "start": [10, 6.01], "goal": [2, 6.01]}],
    }
    path.write_text(json.dumps(layout, indent=2) + "\n", encoding="utf-8")


def _stationary_policy(*_args, **_kwargs):
    """Supply zero linear and angular commands under the runner's command contract.

    Returns:
        The fixture policy and its metadata.
    """
    return lambda _observation: (0.0, 0.0), {"algorithm": ALGO, "fixture": "standing_robot"}


def _run_contact_episode(map_path: Path, projection_trace: list[dict]) -> EpisodeRecordDict:
    """Run the standard episode with an observer around the real contact correction.

    Returns:
        The episode row produced by the map runner.
    """
    scenario = {
        "name": SCENARIO,
        "map_file": str(map_path.resolve()),
        "simulation_config": {
            "obstacle_force_law": WALL_PROFILE,
            "prf_config": {"is_active": False},
        },
    }
    project = VelocityProjection.__call__

    def observe(projector, velocity):
        peds = projector.sim.peds
        start = peds.pos().copy()
        step = {
            "step": len(projection_trace),
            "pedestrian_before_step_xy": start.tolist(),
            "pedestrian_before_correction_xy": (start + peds.d_t * velocity).tolist(),
        }
        projection_trace.append(step)
        corrected = project(projector, velocity)
        step["pedestrian_after_correction_xy"] = (start + peds.d_t * corrected).tolist()
        return corrected

    with patch.object(VelocityProjection, "__call__", observe):
        return _run_map_episode(
            scenario,
            SEED,
            horizon=120,
            dt=0.1,
            record_forces=False,
            snqi_weights=None,
            snqi_baseline=None,
            algo=ALGO,
            scenario_path=map_path,
            record_simulation_step_trace=True,
            policy_builder=_stationary_policy,
        )


def _write_result_table(out_dir: Path, record: dict) -> dict:
    """Write and read back the normal campaign table for the single episode.

    Returns:
        The only CSV row.
    """
    records = [record]
    row = _planner_report_row(
        PlannerSpec(key=SCENARIO, algo=ALGO),
        {"status": "ok", "algorithm_metadata": record["algorithm_metadata"]},
        compute_aggregates(records),
        kinematics="differential_drive",
        records=records,
    )
    csv_path, _ = _write_table_artifacts(
        out_dir, "campaign_table", [row], headers=_CAMPAIGN_TABLE_HEADERS
    )
    with csv_path.open(encoding="utf-8", newline="") as handle:
        (written_row,) = csv.DictReader(handle)
    return written_row


def _measure_steps(episode_steps: list[dict], projection_trace: list[dict]) -> list[dict]:
    """Measure matching step endpoints against the standing robot's centre.

    Returns:
        Distances before integration, at both projection endpoints and in the episode.
    """
    steps = []
    for episode_step, projection_step in zip(episode_steps, projection_trace, strict=False):
        if episode_step["step"] != projection_step["step"]:
            continue
        robot = episode_step["robot"]["position"]
        (pedestrian,) = episode_step["pedestrians"]
        (before_step,) = projection_step["pedestrian_before_step_xy"]
        (before,) = projection_step["pedestrian_before_correction_xy"]
        (after,) = projection_step["pedestrian_after_correction_xy"]
        steps.append(
            {
                "step": episode_step["step"],
                "time_s": episode_step["time_s"],
                "distance_before_step_m": dist(robot, before_step),
                "distance_before_correction_m": dist(robot, before),
                "distance_after_correction_m": dist(robot, after),
                "distance_in_episode_row_m": dist(robot, pedestrian["position"]),
                "correction_displacement_m": dist(before, after),
                "collision": episode_step["collision"],
            }
        )
    return steps


def _contact_checks(
    record: dict, projection_trace: list[dict], table_row: dict
) -> tuple[dict[str, bool], list[dict], dict | None]:
    """Apply the predeclared geometric, per-step, episode and table checks.

    Returns:
        Named checks, measured steps and the first proposed contact step.
    """
    trace = record["algorithm_metadata"]["simulation_step_trace"]
    physics = record["effective_physics"]
    radii = physics["clearance_definition"]
    threshold = radii["robot_radius_m"] + radii["pedestrian_radius_m"]
    steps = _measure_steps(trace["steps"], projection_trace)
    contact = next(
        (step for step in steps if step["distance_before_correction_m"] < threshold), None
    )
    contact_flags = contact["collision"] if contact else {}
    reset_position = trace["reset"]["robot"]["position"]
    reset_clearance = record["spawn_validity"]["reset_clearance"]
    checks = {
        "initially_clear": reset_clearance["robot_pedestrian_min_surface_clearance_m"] > 0.0,
        "robot_stood_still": all(
            step["robot"]["position"] == reset_position for step in trace["steps"]
        ),
        "projection_ran_each_step": (
            physics["pedestrian_contact_law"]["identity"] == "projection_v2"
            and len(steps) == len(trace["steps"]) == len(projection_trace) > 0
        ),
        "overlap_survived_projection": bool(
            contact
            and contact["distance_before_step_m"] >= threshold
            and contact["distance_after_correction_m"] < threshold
            and contact["distance_in_episode_row_m"] < threshold
            and contact["correction_displacement_m"] <= 1e-9
            and abs(contact["distance_after_correction_m"] - contact["distance_in_episode_row_m"])
            <= 1e-9
        ),
        "same_step_pedestrian_collision": (
            contact is not None
            and contact_flags.get("pedestrian") is True
            and contact_flags.get("obstacle") is False
            and contact_flags.get("robot") is False
            and contact["step"] == trace["steps"][-1]["step"]
        ),
        "episode_outcome_collision": (
            record["termination_reason"] == "collision"
            and record["outcome"]
            == {"route_complete": False, "collision_event": True, "timeout_event": False}
        ),
        "table_counts_one_pedestrian_collision": (
            table_row["episodes"] == "1"
            and all(float(table_row[field]) == 1.0 for field in COLLISION_COUNT_FIELDS)
            and float(table_row["obstacle_collision_count_mean"]) == 0.0
        ),
    }
    return checks, steps, contact


def main() -> int:
    """Run G5 and retain available evidence before reporting any failure.

    Returns:
        0 when all checks pass and 1 when the case fails.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-dir", type=Path, required=True, help="New directory for the evidence"
    )
    args = parser.parse_args()
    if SEED not in DEV_SEEDS:
        parser.error("the fixture seed must be in the development band")
    args.out_dir.mkdir(parents=True)
    map_path = args.out_dir / "map.json"
    _write_map(map_path)
    projection_trace: list[dict] = []
    checks: dict[str, bool] = {}
    report = {"seed": SEED, "projection_trace": projection_trace, "verdict": "FAIL"}
    try:
        record: dict[str, Any] = dict(_run_contact_episode(map_path, projection_trace))
        report["git_hash"] = record["git_hash"]
        report["radii"] = record["effective_physics"]["clearance_definition"]
        report["termination_reason"] = record["termination_reason"]
        report["outcome"] = record["outcome"]
        schema = load_schema("robot_sf/benchmark/schemas/episode.schema.v1.json")
        episode_path = args.out_dir / "episode.jsonl"
        _write_validated(episode_path, schema, record)
        (record,) = read_jsonl(episode_path)
        table_row = _write_result_table(args.out_dir, record)
        report["result_table"] = {
            field: table_row[field]
            for field in ("episodes", *COLLISION_COUNT_FIELDS, "obstacle_collision_count_mean")
        }
        checks, steps, contact = _contact_checks(record, projection_trace, table_row)
        report.update(checks=checks, steps=steps, contact_step=contact)
        if all(checks.values()):
            report["verdict"] = "PASS"
    except ValidationError as exc:
        report["error"] = f"Episode schema validation failed: {exc.message}"
    except (ValueError, KeyError, TypeError, RuntimeError, OSError) as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        path = args.out_dir / "contact_trace.json"
        path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(f"G5 {report['verdict']} ({path})")
    for name, passed in checks.items():
        print(f"{'PASS' if passed else 'FAIL'} {name}")
    if "error" in report:
        print(report["error"])
    return 0 if report["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
