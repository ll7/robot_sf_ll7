"""Check real benchmark resets for seed pairing before the first planner action.

Pass the main campaign YAML with --config and each comparison campaign YAML with
--arm NAME=YAML. By default, use every main matrix cell and seeds 1001, 1002, and
1003. Campaign seed policies are outside this check: before outcomes are opened, pass the
campaign's evaluation seeds with --seed-set-file and --seed-set (a named list in a seed-set
YAML kept in private custody). The analysis of the 0.0.8 plant comparison
(robot_sf/benchmark/campaign_v0_2_0_analysis.py --pairing-report) reads that report.

The JSON report binds each arm to its campaign, scenario sources and planner files.
It saves every captured state with SHA-256 digests of the full state, its geometry,
and the map and route inputs consumed at reset. Compare all fields exactly within
each arm. Across arms, compare each planner with its main counterpart when present,
or the first main planner otherwise. Only --spread-exclude can omit a field across
arms, and it applies to desired or initial speeds in the speed_spread arm. Reported
input errors, reset errors, missing cells, or within-arm mismatches in any arm cause
exit 1. Cross-arm differences alone are reported without failing the gate.

With --shifts TABLE (configs/benchmarks/start_shifts_v0_2_0.yaml) the arms carry the names of the
0.2.0 campaigns. The table then says what an arm sets itself and in which cells its start may
move. A difference elsewhere is marked as a fault and causes exit 1.
"""

from __future__ import annotations

import argparse
import hashlib
import math
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, NoReturn, cast

import numpy as np
import yaml

from robot_sf.benchmark.analysis_trace import sha256_json
from robot_sf.benchmark.camera_ready._config import (
    _campaign_scenario_id,
    _filter_scenario_candidates,
    _normalize_kinematics_matrix,
    _parse_planner_specs,
    _parse_scenario_candidates,
    _resolve_scenario_matrix_path,
    _scenario_with_kinematics,
)
from robot_sf.benchmark.classic_interactions_loader import load_classic_matrix
from robot_sf.benchmark.map_runner.map_runner import _run_map_episode
from robot_sf.benchmark.seed_bands import DEV_SEEDS
from robot_sf.benchmark.step_zero_provenance import campaign_reset_inputs, reset_assets_sha256
from robot_sf.common.atomic_io import atomic_write_json
from robot_sf.gym_env.unified_config import ObservationVisibilitySettings
from robot_sf.training.scenario_loader import scenario_manifest_sources_sha256

if TYPE_CHECKING:
    from robot_sf.benchmark.camera_ready._config_types import PlannerSpec
    from robot_sf.gym_env.robot_env import RobotEnv

DESIRED_SPEEDS = "pedestrian_desired_speeds_m_s"
INITIAL_SPEEDS = "pedestrian_initial_speeds_m_s"
GEOMETRY_FIELDS = ("robot_pose", "pedestrian_positions_xy_m")
RESET_ERRORS = (AssertionError, ImportError, OSError, RuntimeError, TypeError, ValueError)
INPUT_ERRORS = (OSError, TypeError, ValueError, yaml.YAMLError)


@dataclass(frozen=True)
class CampaignArm:
    """Campaign settings that affect construction of the benchmark reset."""

    matrix: Path
    scenarios: dict[str, dict[str, Any]]
    planners: list[PlannerSpec]
    dt: float | None
    observation_mode: str | None
    step_zero_inputs: dict[str, Any] | None


class ResetCaptured(Exception):
    """Return the snapshot through the benchmark runner's existing teardown path."""


def _load_arm(path: Path) -> CampaignArm:
    """Read campaign inputs used by the reset, without loading campaign seeds."""
    source = path.read_bytes()
    payload = yaml.safe_load(source.decode("utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a campaign mapping in {path.name}")
    matrix = _resolve_scenario_matrix_path(payload, config_path=path.resolve())
    planners = [
        planner
        for planner in _parse_planner_specs(payload.get("planners"), base_dir=path.resolve().parent)
        if planner.enabled
    ]
    if not planners or len({planner.key for planner in planners}) != len(planners):
        raise ValueError(f"Expected distinct enabled planner keys in {path.name}")
    dt = payload.get("dt")
    if dt is not None and (not math.isfinite(dt) or dt <= 0):
        raise ValueError(f"Invalid campaign dt in {path.name}")
    scenarios = load_classic_matrix(str(matrix))
    inputs = campaign_reset_inputs(
        hashlib.sha256(source).hexdigest(),
        scenario_manifest_sources_sha256(scenarios[0], matrix),
        planners,
    )
    by_cell = _campaign_scenarios(payload, matrix, scenarios)
    return CampaignArm(matrix, by_cell, planners, dt, payload.get("observation_mode"), inputs)


def _campaign_scenarios(
    payload: dict[str, Any], matrix: Path, scenarios: list[dict[str, Any]]
) -> dict[str, dict[str, Any]]:
    """Apply campaign defaults, cell settings, then campaign overrides in that order."""
    scenarios = _filter_scenario_candidates(
        scenarios,
        names=_parse_scenario_candidates(payload),
        matrix_path=matrix,
    )
    kinematics = _normalize_kinematics_matrix(
        payload.get("kinematics_matrix", ["differential_drive"])
    )
    if len(kinematics) != 1:
        raise ValueError(f"Expected one kinematics mode per arm in {matrix.name}")

    defaults = _scenario_sections(payload, "scenario_defaults")
    overrides = _scenario_sections(payload, "scenario_overrides")
    by_cell = {}
    for scenario in scenarios:
        cell = _campaign_scenario_id(scenario)
        if cell in by_cell:
            raise ValueError(f"Duplicate matrix cell {cell!r} in {matrix.name}")
        patched = dict(scenario)
        for section, values in defaults.items():
            patched[section] = {**values, **(scenario.get(section) or {})}
        for section, values in overrides.items():
            patched[section] = (
                values
                if section == "planner_speed_profile"
                else {**(patched.get(section) or {}), **values}
            )
        _omit_default_tracking_noise(patched)
        by_cell[cell] = _scenario_with_kinematics(
            patched,
            kinematics=kinematics[0],
            holonomic_command_mode=payload.get("holonomic_command_mode", "vx_vy"),
        )
    return by_cell


def _scenario_sections(payload: dict[str, Any], key: str) -> dict[str, Any]:
    """Validate reset overrides so a misspelled section cannot disappear silently."""
    sections = payload.get(key, {})
    if not isinstance(sections, dict):
        raise ValueError(f"{key} must be a mapping")
    allowed = {"robot_config", "simulation_config", "observation_visibility"}
    for section, values in sections.items():
        if key == "scenario_overrides" and section == "planner_speed_profile":
            if values in ("plant_bound", "legacy_planner_caps"):
                continue
        if section not in allowed or not isinstance(values, dict):
            raise ValueError(f"Invalid {key} section {section!r}")
    return sections


def _omit_default_tracking_noise(scenario: dict[str, Any]) -> None:
    """Accept explicit zero noise on loaders that only support the zero default."""
    visibility = scenario.get("observation_visibility")
    if not isinstance(visibility, dict):
        return
    noise = visibility.get("tracking_noise_std_m")
    if (
        type(noise) in (float, int)
        and noise == ObservationVisibilitySettings().tracking_noise_std_m == 0.0
    ):
        scenario["observation_visibility"] = {
            key: value for key, value in visibility.items() if key != "tracking_noise_std_m"
        }


def _snapshot(env: RobotEnv) -> dict[str, Any]:
    """Read live state in simulator pedestrian order and sort group memberships."""
    sim = env.simulator
    (x, y), heading = sim.robot_poses[0]
    positions = np.asarray(sim.ped_pos, dtype=float)
    speeds = np.linalg.norm(sim.ped_vel, axis=1)
    desired = np.asarray(sim.pysf_sim.peds.max_speeds, dtype=float)
    current_goal = np.asarray(sim.goal_pos[0], dtype=float)
    final_goal = np.asarray(sim.robot_navs[0].waypoints[-1], dtype=float)
    pose = [float(x), float(y), float(heading)]
    if positions.shape != (len(speeds), 2) or desired.shape != speeds.shape:
        raise ValueError("Pedestrian positions and speeds disagree on population size")
    if not all(
        np.isfinite(value).all()
        for value in (pose, positions, speeds, desired, current_goal, final_goal)
    ):
        raise ValueError("Non-finite value in step-0 state")
    return {
        "robot_pose": pose,
        "goal": {"current_xy_m": current_goal.tolist(), "final_xy_m": final_goal.tolist()},
        "pedestrian_positions_xy_m": positions.tolist(),
        DESIRED_SPEEDS: desired.tolist(),
        INITIAL_SPEEDS: speeds.tolist(),
        "groups": {
            "simulated": sorted(
                sorted(map(int, members)) for members in sim.groups.groups_as_lists
            ),
            "authored": {group.group_id: sorted(group.members) for group in sim.social_groups},
        },
    }


def _capture(
    arm: CampaignArm, cell: str, seed: int, planner: PlannerSpec
) -> tuple[dict[str, Any], str | None]:
    """Capture after the actual planner binds and resets, before the runner steps."""
    state = {}
    runtime_inputs: list[dict[str, str]] = []

    def stop_after_reset(env: object, _observation: object) -> NoReturn:
        state.update(_snapshot(cast("RobotEnv", env)))
        raise ResetCaptured

    try:
        if planner.algo_config_path is not None and not planner.algo_config_path.is_file():
            raise FileNotFoundError(f"Missing planner config {planner.algo_config_path.name}")
        _run_map_episode(
            arm.scenarios[cell],
            seed,
            horizon=None,
            dt=planner.dt_override if planner.dt_override is not None else arm.dt,
            record_forces=False,
            snqi_weights=None,
            snqi_baseline=None,
            algo=planner.algo,
            scenario_path=arm.matrix,
            algo_config_path=str(planner.algo_config_path) if planner.algo_config_path else None,
            adapter_impact_eval=planner.adapter_impact_eval,
            observation_mode=planner.observation_mode or arm.observation_mode,
            safety_wrapper=planner.safety_wrapper,
            pair_reset_hook=stop_after_reset,
            runtime_input_records=runtime_inputs,
        )
    except ResetCaptured:
        return state, reset_assets_sha256(runtime_inputs)
    raise RuntimeError("Benchmark runner returned without capturing the reset")


def _differing_fields(
    state: dict[str, Any], reference: dict[str, Any], excluded: tuple[str, ...] = ()
) -> list[str]:
    """Compare exact state hashes after projecting out the declared fields."""
    left = {key: value for key, value in state.items() if key not in excluded}
    right = {key: value for key, value in reference.items() if key not in excluded}
    if sha256_json(left) == sha256_json(right):
        return []
    return [
        key
        for key in sorted(left.keys() | right.keys())
        if sha256_json(left.get(key)) != sha256_json(right.get(key))
    ]


def _compare_states(
    states: dict[str, dict[str, Any]],
    references: dict[str, dict[str, Any]],
    reference_arm: str,
    exclusions: tuple[str, ...] = (),
) -> list[dict[str, Any]]:
    """Return mismatches against each planner's reference, with a shared default."""
    default_key = next(iter(references))
    mismatches = []
    for key, state in states.items():
        reference_key = key if key in references else default_key
        fields = _differing_fields(state, references[reference_key], exclusions)
        if fields:
            mismatches.append(
                {
                    "planner": key,
                    "reference_arm": reference_arm,
                    "reference_planner": reference_key,
                    "fields": fields,
                }
            )
    return mismatches


@dataclass(frozen=True)
class Shifts:
    """What a campaign sets itself, and the cells in which its start may move as a result."""

    leave_out: tuple[str, ...] = ()
    may_shift: frozenset[str] | None = frozenset()

    def allow(self, cell: str) -> bool:
        """Return whether the start of this cell may differ from its partner's."""
        return self.may_shift is None or cell in self.may_shift


def _load_shifts(path: Path, names: list[str], cells: list[str]) -> dict[str, Shifts]:
    """Read the table of shifts for these arms; refuse an unknown arm, field or cell."""
    table = yaml.safe_load(path.read_text(encoding="utf-8"))["campaigns"]
    shifts = {}
    for name in names:
        entry = table[name] or {}
        if set(entry) - {"compared_with", "sets", "leave_out", "may_shift"}:
            raise ValueError(f"{name}: unknown entry in the table of shifts")
        left, may = tuple(entry.get("leave_out", ())), entry.get("may_shift", [])
        if set(left) - {DESIRED_SPEEDS, INITIAL_SPEEDS}:
            raise ValueError(f"{name}: unknown part of the start")
        if may != "all" and (not isinstance(may, list) or set(may) - set(cells)):
            raise ValueError(f"{name}: unknown scene in the table of shifts")
        shifts[name] = Shifts(left, None if may == "all" else frozenset(may))
    return shifts


def _mark_faults(rows: list[dict[str, Any]], name: str, cell: str, shifts: Shifts | None) -> None:
    """Say of each difference whether the table of shifts allows it. Without a table say nothing."""
    if shifts is None:
        return
    for row in rows:
        across = row.get("reference_arm") == "main" and name != "main"
        row["fault"] = not (across and shifts.allow(cell))


def _check_arm(
    name: str,
    arm: CampaignArm,
    cells: list[str],
    seeds: list[int],
    main_states: dict[tuple[str, int], dict[str, dict[str, Any]]],
    exclusions: tuple[str, ...],
    shifts: Shifts | None = None,
) -> dict[str, Any]:
    """Save all observed resets and report mismatches against their references."""
    rows = []
    mismatches = []
    reset_errors = 0
    missing_cells = [cell for cell in cells if cell not in arm.scenarios]
    for cell in (cell for cell in cells if cell in arm.scenarios):
        for seed in seeds:
            states = {}
            for planner in arm.planners:
                row = {"cell": cell, "seed": seed, "arm": name, "planner": planner.key}
                try:
                    state, asset_digest = _capture(arm, cell, seed, planner)
                except RESET_ERRORS as exc:
                    row["error"] = f"{type(exc).__name__}: {exc}"
                    reset_errors += 1
                else:
                    states[planner.key] = state
                    row.update(
                        state=state,
                        reset_assets_sha256=asset_digest,
                        state_sha256=sha256_json(state),
                        geometry_sha256=sha256_json({key: state[key] for key in GEOMETRY_FIELDS}),
                    )
                rows.append(row)

            case_mismatches = []
            if states:
                first_key = next(iter(states))
                case_mismatches = _compare_states(states, {first_key: states[first_key]}, name)
            if name == "main":
                if len(states) == len(arm.planners) and not case_mismatches:
                    main_states[cell, seed] = states
            elif main_case := main_states.get((cell, seed)):
                case_mismatches.extend(_compare_states(states, main_case, "main", exclusions))
            else:
                case_mismatches.append({"error": "No paired main reference"})
            _mark_faults(case_mismatches, name, cell, shifts)
            mismatches.extend({"cell": cell, "seed": seed, **row} for row in case_mismatches)

    return {
        "status": "unpaired" if missing_cells or reset_errors or mismatches else "paired",
        "step_zero_inputs": arm.step_zero_inputs,
        "excluded_across_arms": exclusions,
        "resets_captured": len(rows) - reset_errors,
        "reset_errors": reset_errors,
        "missing_cells": missing_cells,
        "mismatches": mismatches,
        "rows": rows,
    }


def _named_seed_set(parser: argparse.ArgumentParser, path: Path, name: str) -> list[int]:
    """Read one named seed list in file order; stop without printing seed values.

    Returns:
        The seeds as integers.
    """
    try:
        payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except INPUT_ERRORS as exc:
        parser.error(f"--seed-set-file unreadable ({type(exc).__name__})")
    listed = payload.get(name) if isinstance(payload, dict) else None
    if not isinstance(listed, list) or not all(type(seed) is int for seed in listed):
        parser.error(f"--seed-set {name!r} is not a list of integers in the seed-set file")
    return list(listed)


def _resolve_seeds(
    parser: argparse.ArgumentParser, args: argparse.Namespace
) -> tuple[list[int], str]:
    """Return the seeds to reset and their source: development seeds or a named seed set.

    Returns:
        The seed list and ``development`` or ``seed_set_file``.
    """
    seed_source = "development"
    if args.seed_set_file is not None or args.seed_set is not None:
        if args.seeds is not None or args.seed_set_file is None or not args.seed_set:
            parser.error("--seed-set-file needs --seed-set and excludes --seeds")
        seeds = _named_seed_set(parser, args.seed_set_file, args.seed_set)
        seed_source = "seed_set_file"
    elif args.seeds is None:
        seeds = list(DEV_SEEDS[:3])
    elif set(args.seeds) - set(DEV_SEEDS):
        parser.error("--seeds requires distinct development seeds from 1001 through 1030")
    else:
        seeds = list(args.seeds)
    if not seeds or len(set(seeds)) != len(seeds):
        parser.error("the seed list must be non-empty and distinct")
    return seeds, seed_source


def main() -> int:
    """Run the pairing check and save a report, including on mismatch."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--config", required=True, type=Path, help="Main campaign YAML")
    parser.add_argument(
        "--arm",
        action="append",
        default=[],
        metavar="NAME=YAML",
        help="Comparison campaign YAML (repeat per arm)",
    )
    parser.add_argument("--scenario-ids", nargs="+", help="Matrix cells to check (default: all)")
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=None,
        help="Development seeds (default: 1001 1002 1003)",
    )
    parser.add_argument(
        "--seed-set-file",
        type=Path,
        help="Seed-set YAML that maps set names to seed lists (instead of --seeds)",
    )
    parser.add_argument("--seed-set", help="Name of the seed list in --seed-set-file")
    parser.add_argument(
        "--spread-exclude",
        nargs="+",
        choices=(DESIRED_SPEEDS, INITIAL_SPEEDS),
        default=[],
        help="Fields to exclude when comparing speed_spread against main",
    )
    parser.add_argument(
        "--shifts",
        type=Path,
        help="Table that says what each campaign sets and where its start may move",
    )
    parser.add_argument("--out", required=True, type=Path, help="JSON report path")
    args = parser.parse_args()
    args.seeds, seed_source = _resolve_seeds(parser, args)

    config_paths = {"main": args.config}
    for spec in args.arm:
        name, _, path = spec.partition("=")
        if not name or not path or name in config_paths:
            parser.error("--arm requires a distinct NAME=YAML")
        config_paths[name] = Path(path)
    if args.spread_exclude and "speed_spread" not in config_paths:
        parser.error("--spread-exclude requires a speed_spread arm")
    if args.spread_exclude and args.shifts:
        parser.error("--shifts already names what speed_spread leaves out")

    try:
        main_arm = _load_arm(args.config)
    except INPUT_ERRORS as exc:
        parser.error(str(exc))
    cells = args.scenario_ids or list(main_arm.scenarios)
    if set(cells) - main_arm.scenarios.keys() or len(set(cells)) != len(cells):
        parser.error("--scenario-ids requires distinct cells present in the main matrix")
    try:
        names = [name for name in config_paths if name != "main"]
        shifts = _load_shifts(args.shifts, names, list(main_arm.scenarios)) if args.shifts else {}
    except (*INPUT_ERRORS, KeyError) as exc:
        parser.error(f"--shifts: {exc}")

    arms = {}
    main_states = {}
    for name, path in config_paths.items():
        try:
            arm = main_arm if name == "main" else _load_arm(path)
        except INPUT_ERRORS as exc:
            arms[name] = {"status": "unpaired", "error": f"{type(exc).__name__}: {exc}"}
            print(f"{name}: unpaired (campaign inputs could not be loaded)")
            continue
        excluded = tuple(dict.fromkeys(args.spread_exclude)) if name == "speed_spread" else ()
        own = shifts.get(name)
        excluded = own.leave_out if own else excluded
        result = _check_arm(name, arm, cells, args.seeds, main_states, excluded, own)
        arms[name] = result
        print(
            f"{name}: {result['status']} ({result['resets_captured']} resets, "
            f"{result['reset_errors']} reset errors, {len(result['mismatches'])} mismatches, "
            + (f"{sum(r['fault'] for r in result['mismatches'])} faults, " if own else "")
            + f"{len(result['missing_cells'])} missing cells)",
            flush=True,
        )
    atomic_write_json(
        args.out,
        {"step": 0, "cells": cells, "seeds": args.seeds, "seed_source": seed_source, "arms": arms},
    )
    # Differences against main can be intentional treatment effects. The table of shifts says where.
    return int(
        any(
            result.get("error")
            or result["reset_errors"]
            or result["missing_cells"]
            or any(
                row.get("reference_arm", name) == name or row.get("fault")
                for row in result["mismatches"]
            )
            for name, result in arms.items()
        )
    )


if __name__ == "__main__":
    raise SystemExit(main())
