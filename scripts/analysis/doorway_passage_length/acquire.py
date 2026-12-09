"""Record opt-in simulation traces for the exploratory doorway length sweep."""

from __future__ import annotations

import argparse
import gzip
import json
import subprocess
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from hashlib import sha256
from importlib.metadata import version
from itertools import product
from pathlib import Path
from platform import python_version
from time import perf_counter

import yaml
from loguru import logger

from robot_sf.benchmark.map_runner.map_runner import _build_policy
from robot_sf.benchmark.map_runner.map_runner_episode import run_map_episode
from robot_sf.training.scenario_loader import load_scenarios

ROOT = Path(__file__).resolve().parents[3]
VARIANTS = "configs/scenarios/sets/doorway_passage_length.yaml"
SCENARIOS = "configs/scenarios/classic_interactions_francis2023_release_0_0_8_v1.yaml"
RELEASE = "configs/benchmarks/paper_experiment_matrix_v2_h600_s30_benchmark_data_v0_0_8_candidate_authored.yaml"
HORIZONS = "configs/benchmarks/horizon_schedules/release_0_0_8_authored_v1.yaml"
HYBRID = "hybrid_rule_v4_fast_progress_static_escape"
PLANNERS = ("goal", "orca", "socnav_sampling", HYBRID)
SEEDS = tuple(range(1001, 1031))
DENSITIES = {"low": 3, "medium": 6, "high": 9}


def digest(path: Path) -> str:
    """Return the SHA-256 digest of a file."""
    return sha256(path.read_bytes()).hexdigest()


def load_inputs(with_ppo: bool) -> tuple[list[dict], list[dict], dict]:
    """Bind the new maps to the release scenarios and select unchanged planner configs."""
    variants = []
    for scenario in load_scenarios(ROOT / VARIANTS):
        path = (ROOT / VARIANTS).parent / scenario["map_file"]
        variants.append(
            {
                "length_m": float(scenario["name"].split("_")[-1][:-1].replace("p", ".")),
                "map": path.resolve().relative_to(ROOT).as_posix(),
                "sha256": digest(path),
            }
        )
    scenarios = {s["name"]: s for s in load_scenarios(ROOT / SCENARIOS)}
    # Read the planner section only. The development schedule is declared above.
    planner_yaml = (ROOT / RELEASE).read_text().split("\nplanners:", 1)[1]
    roster = {p["key"]: p for p in yaml.safe_load("planners:" + planner_yaml)["planners"]}
    planners = [roster[key] for key in (*PLANNERS, "ppo") if key != "ppo" or with_ppo]
    return variants, planners, {tier: scenarios[f"classic_doorway_{tier}"] for tier in DENSITIES}


def persist(path: Path, payload: dict) -> None:
    """Write each episode atomically so an interrupted run can resume."""
    partial = path.with_suffix(".partial")
    with gzip.open(partial, "wt", compresslevel=1) as stream:
        json.dump(payload, stream, separators=(",", ":"), default=lambda value: value.tolist())
    partial.replace(path)


def run(variant: dict, tier: str, scenario: dict, planner: dict, seed: int) -> dict:
    """Use the benchmark episode runner with simulation tracing enabled."""
    scenario = deepcopy(scenario)
    scenario.pop("map_id", None)
    scenario["map_file"] = str(ROOT / variant["map"])
    scenario["simulation_config"]["route_spawn_seed"] = seed
    config_path = planner.get("algo_config")
    config = yaml.safe_load((ROOT / config_path).read_text()) if config_path else None
    record = run_map_episode(
        scenario,
        seed,
        horizon=500,
        dt=0.1,
        record_forces=True,
        snqi_weights=None,
        snqi_baseline=None,
        algo=planner["algo"],
        scenario_path=ROOT / SCENARIOS,
        algo_config=config,
        algo_config_path=config_path,
        adapter_impact_eval=planner.get("adapter_impact_eval", False),
        record_simulation_step_trace=True,
        policy_builder=_build_policy,
    )
    meta = record["algorithm_metadata"]
    trace = meta.get("simulation_step_trace", {})
    return {
        "length_m": variant["length_m"],
        "map_sha256": variant["sha256"],
        "density": scenario["simulation_config"]["ped_density"],
        "expected_pedestrians": DENSITIES[tier],
        "seed": seed,
        "planner": planner["key"],
        "source_commit": record["git_hash"],
        "planner_status": meta.get("status"),
        "execution_mode": meta.get("planner_kinematics", {}).get("execution_mode"),
        "fallback": bool(meta.get("fallback_triggered")),
        "checkpoint_status": meta.get("checkpoint_load_status"),
        "observation_level": meta.get("observation_level"),
        "observation_mode": meta.get("observation_mode"),
        "spawn_validity": record.get("spawn_validity"),
        "steps": record["steps"],
        "termination_reason": record.get("termination_reason"),
        "outcome": record.get("outcome"),
        "metrics": record["metrics"],
        "trace": trace,
    }


def _run_job(args: tuple) -> None:
    seed, (tier, scenario), planner, variant, output, commit = args
    dest = output / f"{seed}-{tier}-{planner['key']}-{variant['length_m']}.json.gz"
    if dest.exists():
        return
    start = perf_counter()
    row = run(variant, tier, scenario, planner, seed)
    if row["source_commit"] != commit:
        raise ValueError("Episode source commit differs from manifest")
    persist(dest, row)
    elapsed = perf_counter() - start
    print(f"{dest.name}: {row['termination_reason']} ({elapsed:.3f} s)", flush=True)


def acquire(output: Path, *, smoke: bool, with_ppo: bool, workers: int) -> None:
    """Record the fixed campaign or a one-seed smoke run."""
    output.mkdir(parents=True, exist_ok=True)
    logger.remove()
    variants, planners, scenarios = load_inputs(with_ppo)
    if smoke:
        variants = [v for v in variants if v["length_m"] == 2.0]
        scenarios = {"low": scenarios["low"]}
    seeds = SEEDS[:1] if smoke else SEEDS
    manifest = {
        "evidence_tier": "exploratory",
        "source_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "seeds": seeds,
        "horizon_steps": 500,
        "dt_s": 0.1,
        "kinematics": "differential_drive",
        "observations": "release runner defaults, resolved per planner",
        "record_forces": True,
        "workers": workers,
        "python": python_version(),
        "densities": {tier: s["simulation_config"]["ped_density"] for tier, s in scenarios.items()},
        "maps": variants,
        "planners": planners,
        "input_sha256": {
            name: digest(ROOT / name)
            for name in sorted(
                {VARIANTS, SCENARIOS, RELEASE, HORIZONS, "uv.lock"}
                | {p["algo_config"] for p in planners if "algo_config" in p}
            )
        },
        "packages": {
            name: version(name)
            for name in (
                "numpy",
                "PyYAML",
                "pyrvo2",
                *(("stable-baselines3", "torch") if with_ppo else ()),
            )
        },
        "ppo_checkpoint_sha256": (
            "764a7d88f5b608237641d973634899e05a67b25e65f8b1607cfca025459824bc" if with_ppo else None
        ),
        "expected_episodes": len(seeds) * len(variants) * len(planners) * len(scenarios),
    }
    manifest_path = output / "inputs.json"
    manifest_text = json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    if manifest_path.exists() and manifest_path.read_text() != manifest_text:
        raise ValueError(f"Different campaign inputs in {output}")
    manifest_path.write_text(manifest_text)

    jobs = product(
        seeds, scenarios.items(), planners, variants, [output], [manifest["source_commit"]]
    )
    if workers == 1:
        for job in jobs:
            _run_job(job)
    else:
        with ProcessPoolExecutor(workers) as pool:
            list(pool.map(_run_job, jobs))


def main() -> None:
    """Run the campaign with the published planner inputs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--with-ppo", action="store_true")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    acquire(args.output, smoke=args.smoke, with_ppo=args.with_ppo, workers=args.workers)


if __name__ == "__main__":
    main()
