"""Bind, acquire and verify the matched #10517 development campaign."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import logging
import re
import subprocess
import time
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import yaml
from loguru import logger
from scipy.stats import kendalltau

from robot_sf.benchmark.camera_ready._config import _load_campaign_scenarios, load_campaign_config
from robot_sf.benchmark.camera_ready_campaign import prepare_campaign_preflight, run_campaign
from robot_sf.benchmark.fallback_policy import algorithm_metadata_runtime_marker
from robot_sf.benchmark.map_runner.map_runner import _build_policy
from robot_sf.benchmark.map_runner.map_runner_episode import run_map_episode
from robot_sf.benchmark.orca_preflight import check_orca_rvo2_preflight
from robot_sf.benchmark.ped_model_sensitivity import load_jsonl_records

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs/benchmarks/issue_10517_model_comparison_v1.yaml"
ARMS = ("sf_slow", "sf_typical", "hsfm_slow")
PLANNERS = ("orca", "social_force", "goal")
WITNESS_TOLERANCE = 1e-8
OBSERVABLES = ("outcome", "steps", "min_distance", "ped_force_mean")
REPAIR = "8695aa562a13739dbf1f1c4c7be6253db4ccdcec"
OUTPUTS = ("analysis.json", "provenance.json", "witness.json", *(f"{arm}.jsonl" for arm in ARMS))


class ContractError(ValueError):
    """An admission failure with a public-safe error message."""


def require(condition, message):
    """Raise a campaign admission failure when a required invariant is absent."""
    if not condition:
        raise ContractError(message)


def sha256(path):
    """Hash the exact input or output file bytes."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    """Write stable, finite evidence records."""
    path.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n")


def load_design(path):
    """Validate the immutable experimental denominator before native loading."""
    design = yaml.safe_load(path.read_text())
    seeds = design["seed_policy"]["seeds"]
    comparison = design["model_comparison"]
    arms = comparison["arms"]
    require(
        design["workers"] == 8 and design["horizon"] == 600 and design["dt"] == 0.1,
        "campaign resources or integration boundary differ from the frozen design",
    )
    require(tuple(arms) == ARMS, "unexpected arm inventory")
    require(
        tuple((p["key"], p["algo"]) for p in design["planners"])
        == tuple(zip(PLANNERS, PLANNERS, strict=True)),
        "unexpected planner inventory",
    )
    require(
        len(seeds) == len(set(seeds)) == 10
        and all(
            type(seed) is int and (1001 <= seed <= 1200 or 4001 <= seed <= 4600) for seed in seeds
        ),
        "invalid paired development seed inventory",
    )
    require(comparison["witness_seed"] in seeds, "witness seed is outside the paired design")
    for key, model, speed in zip(
        ARMS,
        ("social_force_default", "social_force_default", "hsfm_total_force_v1"),
        (0.65, 1.29, 0.65),
        strict=True,
    ):
        require(
            arms[key]
            == {"pedestrian_model": model, "desired_speed_mean": speed, "desired_speed_std": 0.0},
            "invalid factorial arm binding",
        )
    return design


def bind_campaigns(design, scratch, mode):
    """Render per-arm inputs for the existing camera-ready campaign loader."""
    matrix = ROOT / design["scenario_matrix"]
    comparison = design["model_comparison"]
    children = {}
    for arm, treatment in comparison["arms"].items():
        matrix_path = scratch / f"{arm}-scenarios.yaml"
        matrix_path.write_text(
            yaml.safe_dump(
                {
                    "includes": [str(matrix)],
                    "scenario_overrides": {"simulation_config": treatment},
                }
            )
        )
        payload = {key: value for key, value in design.items() if key != "model_comparison"}
        payload.update(name=f"{design['name']}_{arm}", scenario_matrix=str(matrix_path))
        if mode == "smoke":
            payload.update(
                workers=1,
                scenario_candidates=[comparison["witness_scenario"]],
                seed_policy={"mode": "fixed-list", "seeds": [comparison["witness_seed"]]},
            )
        campaign_path = scratch / f"{arm}-campaign.yaml"
        campaign_path.write_text(yaml.safe_dump(payload))
        children[arm] = load_campaign_config(campaign_path)
    return children


def _index(rows, expected, source):
    """Admit exactly one fresh native row for every declared pairing key."""
    indexed = {}
    for row in rows:
        key = (row["planner"], row["scenario_id"], row["seed"])
        require(key in expected, "unexpected cell")
        require(key not in indexed, "duplicate cell")
        require(row["source_sha"] == source, "source mismatch")
        indexed[key] = row
    require(set(indexed) == expected, "missing cells")
    return indexed


def admit_comparison(rows, expected, source):
    """Refuse missing coverage and exact SF/HSFM arm duplication."""
    require(set(rows) == set(ARMS), "unexpected arm inventory")
    indexed = {arm: _index(items, expected, source) for arm, items in rows.items()}
    require(
        any(
            indexed["sf_slow"][key][metric] != indexed["hsfm_slow"][key][metric]
            for key in expected
            for metric in OBSERVABLES
        ),
        "hsfm_slow indistinguishable from sf_slow on every matched episode",
    )


def compare_motion(sf, sf_repeat, hsfm, hsfm_repeat):
    """Measure translation after matching starting state and testing repeatability."""
    sf = np.asarray(sf, dtype=float)
    hsfm = np.asarray(hsfm, dtype=float)
    require(
        sf.shape == hsfm.shape
        and sf.ndim == 3
        and sf.shape[0] > 1
        and sf.shape[1] > 0
        and sf.shape[2] == 2
        and np.isfinite(sf).all()
        and np.isfinite(hsfm).all(),
        "invalid pedestrian motion trace",
    )
    require(np.array_equal(sf[0], hsfm[0]), "pedestrian reset positions differ")
    require(
        np.array_equal(sf, sf_repeat) and np.array_equal(hsfm, hsfm_repeat),
        "pedestrian motion repeat differs",
    )
    difference = float(np.linalg.norm(sf[1:] - hsfm[1:], axis=-1).max())
    require(difference > WITNESS_TOLERANCE, "identical pedestrian motion in SF and HSFM witness")
    return difference


def _interval(samples):
    """Return a percentile interval conditional on finite bootstrap statistics."""
    finite = samples[np.isfinite(samples)]
    return np.percentile(finite, [2.5, 97.5]).tolist() if finite.size else None


def paired_analysis(rows, planners, *, bootstrap_samples, bootstrap_seed=10517):
    """Estimate two paired effects and tie-aware rank agreement over the shared seed blocks."""
    baseline = rows["sf_slow"]
    cells = sorted({row["scenario_id"] for row in baseline})
    seeds = sorted({row["seed"] for row in baseline})
    keys = list(itertools.product(planners, seeds, cells))
    blocks = np.random.default_rng(bootstrap_seed).integers(
        0, len(seeds), (bootstrap_samples, len(seeds))
    )
    metrics = ("success", "collision", "steps", "min_distance", "ped_force_mean")
    values = {}
    for arm, raw in rows.items():
        lookup = {(row["planner"], row["seed"], row["scenario_id"]): row for row in raw}
        ordered = [lookup[key] for key in keys]
        values[arm] = (
            np.array(
                [
                    [row["outcome"] == "success", *(row[metric] for metric in metrics[1:])]
                    for row in ordered
                ]
            )
            .reshape(len(planners), len(seeds), len(cells), len(metrics))
            .mean(axis=2)
        )

    means = {arm: samples.mean(axis=1) for arm, samples in values.items()}
    result = {
        "means": {
            arm: {
                planner: dict(zip(metrics, vector.tolist(), strict=True))
                for planner, vector in zip(planners, matrix, strict=True)
            }
            for arm, matrix in means.items()
        }
    }
    base_scores = means["sf_slow"][:, 0]
    base_counts = np.rint(base_scores * len(seeds) * len(cells)).astype(int)
    base_samples = np.rint(values["sf_slow"][:, blocks, 0].sum(axis=2) * len(cells)).T
    for contrast, arm in (("speed", "sf_typical"), ("family", "hsfm_slow")):
        scores = means[arm][:, 0]
        counts = np.rint(scores * len(seeds) * len(cells)).astype(int)
        samples = np.rint(values[arm][:, blocks, 0].sum(axis=2) * len(cells)).T
        taus = np.array(
            [kendalltau(a, b).statistic for a, b in zip(base_samples, samples, strict=True)]
        )
        tau = kendalltau(base_counts, counts).statistic
        delta = values[arm] - values["sf_slow"]
        result[contrast] = {
            "reference": "sf_slow",
            "comparison": arm,
            "success_counts": dict(zip(planners, counts.tolist(), strict=True)),
            "reference_success_counts": dict(zip(planners, base_counts.tolist(), strict=True)),
            "success_delta": dict(zip(planners, delta[:, :, 0].mean(axis=1).tolist(), strict=True)),
            "success_delta_interval": {
                planner: _interval(samples)
                for planner, samples in zip(planners, delta[:, blocks, 0].mean(axis=2), strict=True)
            },
            "metric_deltas": {
                planner: dict(zip(metrics, vector.tolist(), strict=True))
                for planner, vector in zip(planners, delta.mean(axis=1), strict=True)
            },
            "kendall_tau_b": float(tau) if np.isfinite(tau) else None,
            "kendall_tau_b_interval": _interval(taus),
            "undefined_rank_draw_fraction": float(np.mean(~np.isfinite(taus))),
            "planner_pairs": [
                {
                    "planners": [planners[i], planners[j]],
                    "reference_sign": int(np.sign(base_counts[i] - base_counts[j])),
                    "comparison_sign": int(np.sign(counts[i] - counts[j])),
                    "reversed": bool(
                        (counts[i] - counts[j]) * (base_counts[i] - base_counts[j]) < 0
                    ),
                }
                for i, j in itertools.combinations(range(len(planners)), 2)
            ],
        }
    return result


def _require_observed_speed(speed, arm):
    """Enforce the frozen speed treatment at acquisition and readback."""
    require(
        speed["identity"] == "clipped_normal_v1"
        and speed["mean_m_s"] == arm["desired_speed_mean"]
        and speed["sd_m_s"] == arm["desired_speed_std"]
        and speed["per_agent_caps_m_s"]
        and all(
            abs(cap - arm["desired_speed_mean"]) <= 1e-8 for cap in speed["per_agent_caps_m_s"]
        ),
        "observed pedestrian speed mismatch",
    )


def _observed_physics(row, arm):
    """Require native model and speed evidence from the constructed simulator."""
    physics = row["effective_physics"]
    speed = physics["pedestrian_speed_model"]
    kernel = physics["pedestrian_contact_law"]["social_kernel"]["kernel_version"]
    require(
        physics["pedestrian_model"]
        == row["evaluation_pedestrian_model"]
        == arm["pedestrian_model"],
        "observed pedestrian model mismatch",
    )
    _require_observed_speed(speed, arm)
    require(kernel == "wrapped_v2", "observed pedestrian kernel mismatch")
    return {
        "pedestrian_model": physics["pedestrian_model"],
        "speed": speed,
        "social_force_kernel": kernel,
    }


def _require_finite_metrics(distance, force):
    """Apply the same metric admission rule to native and retained rows."""
    require(np.isfinite([distance, force]).all(), "non-finite distance or force outcome")


def project_row(row, planner, treatment, campaign):
    """Retain only public-safe evidence fields from an admitted benchmark row."""
    metadata = row["algorithm_metadata"]
    require(
        row["algo"] == planner and metadata["algorithm"] == planner, "planner identity mismatch"
    )
    require(
        row["pedestrian_model"]["fallback_degraded_status"] == "native"
        and algorithm_metadata_runtime_marker(metadata, expected_algorithm=planner) is None,
        "fallback or degraded episode",
    )
    require(not row["integrity"]["contradictions"], "contradictory benchmark outcome")
    outcome = row["outcome"]
    collision = outcome["collision_event"]
    require(
        collision or outcome["route_complete"] or outcome["timeout_event"],
        "missing canonical episode outcome",
    )
    category = "collision" if collision else "success" if outcome["route_complete"] else "timeout"
    steps = row["steps"]
    require(
        row["horizon"] == campaign.horizon
        and row["effective_budget_steps"] == campaign.horizon
        and 0 < steps <= campaign.horizon + 1
        and row["effective_physics"]["integration"]["dt_s"] == campaign.dt,
        "effective horizon or integration step mismatch",
    )
    distance, force = (row["metrics"][key] for key in OBSERVABLES[2:])
    _require_finite_metrics(distance, force)
    return {
        "planner": planner,
        "scenario_id": row["scenario_id"],
        "seed": row["seed"],
        "source_sha": row["git_hash"],
        "outcome": category,
        "collision": collision,
        "steps": steps,
        "horizon": row["effective_budget_steps"],
        "dt": row["effective_physics"]["integration"]["dt_s"],
        "min_distance": distance,
        "ped_force_mean": force,
        "observed_physics": _observed_physics(row, treatment),
        "benchmark_episode_id": row["episode_id"],
        "benchmark_config_hash": row["config_hash"],
        "benchmark_wall_seconds": row["wall_time_sec"],
    }


def _inventory(campaigns, design, mode):
    """Check every native scenario binding before dispatch and hash the paired maps."""
    loaded = {
        arm: _load_campaign_scenarios(cfg, repository_root=ROOT) for arm, cfg in campaigns.items()
    }
    reference = loaded["sf_slow"]
    seeds = (
        design["seed_policy"]["seeds"]
        if mode != "smoke"
        else [design["model_comparison"]["witness_seed"]]
    )
    require(len(reference) == (1 if mode == "smoke" else 5), "unexpected scenario count")
    treatments = design["model_comparison"]["arms"]
    for arm, scenarios in loaded.items():
        require(len(scenarios) == len(reference), "unpaired scenario inventory")
        for control, treated in zip(reference, scenarios, strict=True):
            expected = {
                **control,
                "simulation_config": {**control["simulation_config"], **treatments[arm]},
            }
            require(
                expected == treated and treated["seeds"] == seeds, "unpaired native scenario inputs"
            )
    maps = {}
    for scenario in reference:
        name = scenario["name"]
        require(name not in maps, "duplicate scenario binding")
        path = (ROOT / scenario["map_file"]).resolve()
        maps[name] = {"map_file": path.relative_to(ROOT).as_posix(), "sha256": sha256(path)}
    return set(itertools.product(PLANNERS, maps, seeds)), maps, loaded


def _witness(campaigns, scenarios, design, source):
    """Exercise the authored corridor through the benchmark's native episode entry point."""
    spec = design["model_comparison"]
    horizon, seed = spec["witness_steps"], spec["witness_seed"]
    trajectories = []
    reset_states = []
    for arm in ("sf_slow", "hsfm_slow"):
        [scenario] = [cell for cell in scenarios[arm] if cell["name"] == spec["witness_scenario"]]
        cfg = campaigns[arm]
        for _ in range(2):
            row = run_map_episode(
                scenario,
                seed,
                scenario_path=ROOT / "scoped_scenarios.json",
                horizon=horizon,
                dt=cfg.dt,
                algo="goal",
                policy_builder=_build_policy,
                record_forces=True,
                record_simulation_step_trace=True,
                snqi_weights=None,
                snqi_baseline=None,
            )
            require(row["git_hash"] == source, "witness source mismatch")
            _observed_physics(row, spec["arms"][arm])
            trace = row["algorithm_metadata"]["simulation_step_trace"]
            frames = [trace["reset"], *trace["steps"]]
            require(len(frames) == horizon + 1, "incomplete witness trace")
            reset_states.append(
                [{k: ped[k] for k in ("position", "velocity")} for ped in frames[0]["pedestrians"]]
            )
            trajectories.append(
                [[ped["position"] for ped in frame["pedestrians"]] for frame in frames]
            )
    require(
        all(state == reset_states[0] for state in reset_states), "pedestrian reset states differ"
    )
    difference = compare_motion(*trajectories)
    return {
        "max_position_delta_m": difference,
        "tolerance_m": WITNESS_TOLERANCE,
        "scenario": spec["witness_scenario"],
        "seed": seed,
        "steps": horizon,
        "reset": reset_states[0],
        "sf_slow_position_runs": trajectories[:2],
        "hsfm_slow_position_runs": trajectories[2:],
    }


def _source_sha(pinned, mode):
    """Require a fresh, repaired checkout and a clean campaign tree."""
    require(re.fullmatch(r"[a-f0-9]{40}", pinned), "a full source SHA is required")
    actual = subprocess.check_output(
        ["git", "rev-parse", "--verify", "HEAD"], cwd=ROOT, text=True
    ).strip()
    require(actual == pinned, "checkout SHA mismatch")
    repair = subprocess.run(
        ["git", "merge-base", "--is-ancestor", REPAIR, actual], cwd=ROOT, check=False
    )
    require(repair.returncode == 0, "merged HSFM repair is absent")
    if mode == "campaign":
        status = subprocess.check_output(
            ["git", "status", "--porcelain", "--untracked-files=normal"], cwd=ROOT
        )
        require(not status, "campaign checkout has uncommitted inputs")
    return actual


def _analyse(rows, design):
    """Use the frozen analysis parameters for acquisition and readback."""
    spec = design["model_comparison"]
    return paired_analysis(
        rows,
        PLANNERS,
        bootstrap_samples=spec["bootstrap_samples"],
        bootstrap_seed=spec["bootstrap_seed"],
    )


def _checksums(output):
    """Regenerate the expected relative-file checksum inventory."""
    return "".join(f"{sha256(output / name)}  {name}\n" for name in sorted(OUTPUTS))


def _require_witness_reset(reset, runs):
    """Validate the retained initial state and match its positions in all traces."""
    require(isinstance(reset, list) and reset, "invalid witness reset")
    for pedestrian in reset:
        require(isinstance(pedestrian, dict), "invalid witness reset")
        for field in ("position", "velocity"):
            pair = pedestrian.get(field)
            require(
                isinstance(pair, list)
                and len(pair) == 2
                and all(type(value) in (int, float) for value in pair)
                and np.isfinite(pair).all(),
                "invalid witness reset",
            )
    positions = [pedestrian["position"] for pedestrian in reset]
    require(
        all(positions == run[0] for run in runs),
        "witness reset positions do not match trace frame zero",
    )


def verify_results(output, design, expected, planned):
    """Check durable bytes, episode results, source, census, witness, and analysis."""
    manifest = output / "SHA256SUMS"
    require(_checksums(output) == manifest.read_text(), "result checksum mismatch")
    require(
        (output / "VERIFIED").read_text() == f"{sha256(manifest)}  SHA256SUMS\n",
        "durable completion marker mismatch",
    )
    recorded = json.loads((output / "provenance.json").read_text())
    require(recorded["mode"] == "campaign", "receipt is outside campaign acquisition")
    for key in (
        "schema_version",
        "source_sha",
        "hsfm_repair_sha",
        "expected_rows",
        "maps",
        "inputs",
        "checkpoints",
    ):
        require(recorded[key] == planned[key], "acquisition provenance mismatch")
    require({tuple(key) for key in recorded["episode_keys"]} == expected, "receipt census mismatch")
    spec = design["model_comparison"]
    rows = {arm: load_jsonl_records(output / f"{arm}.jsonl") for arm in ARMS}
    for arm, records in rows.items():
        treatment = spec["arms"][arm]
        require(
            recorded["arms"][arm]["treatment"] == treatment
            and recorded["arms"][arm]["rows"] == len(expected)
            and recorded["arms"][arm]["native_status"] in {"ok", "benchmark_success"},
            "receipt arm treatment or execution mismatch",
        )
        for row in records:
            physics = row["observed_physics"]
            require(
                physics["pedestrian_model"] == treatment["pedestrian_model"]
                and physics["social_force_kernel"] == "wrapped_v2",
                "receipt observed physics mismatch",
            )
            _require_observed_speed(physics["speed"], treatment)
            require(
                row["horizon"] == design["horizon"] and row["dt"] == design["dt"],
                "receipt integration boundary mismatch",
            )
            outcome, collision, steps = row["outcome"], row["collision"], row["steps"]
            require(outcome in ("success", "collision", "timeout"), "invalid episode outcome")
            require(
                isinstance(collision, bool) and collision == (outcome == "collision"),
                "inconsistent episode collision flag",
            )
            require(
                type(steps) is int and 0 < steps <= design["horizon"] + 1,
                "invalid episode step count",
            )
            _require_finite_metrics(row["min_distance"], row["ped_force_mean"])
    admit_comparison(rows, expected, planned["source_sha"])
    witness = json.loads((output / "witness.json").read_text())
    require(
        witness["scenario"] == spec["witness_scenario"]
        and witness["seed"] == spec["witness_seed"]
        and witness["steps"] == spec["witness_steps"],
        "receipt witness identity mismatch",
    )
    sf, sf_repeat = witness["sf_slow_position_runs"]
    hsfm, hsfm_repeat = witness["hsfm_slow_position_runs"]
    runs = (sf, sf_repeat, hsfm, hsfm_repeat)
    frame_count = spec["witness_steps"] + 1
    require(
        all(len(run) == frame_count for run in runs),
        "incomplete witness trace",
    )
    _require_witness_reset(witness.get("reset"), runs)
    delta = compare_motion(*runs)
    require(delta == witness["max_position_delta_m"], "receipt witness measurement mismatch")
    require(
        _analyse(rows, design) == json.loads((output / "analysis.json").read_text()),
        "receipt paired analysis mismatch",
    )
    print(f"Verified durable campaign receipt with {len(expected) * len(ARMS)} paired rows")


def acquire(design, source, scratch, output, mode):
    """Run independently rendered native campaigns and admit the complete comparison."""
    started = time.monotonic()
    scratch.mkdir(mode=0o700)
    campaigns = bind_campaigns(design, scratch, mode)
    expected, maps, scenarios = _inventory(campaigns, design, mode)
    for cfg in campaigns.values():
        check_orca_rvo2_preflight(cfg)
    inputs = [CONFIG, ROOT / design["scenario_matrix"], ROOT / "uv.lock"]
    inputs.extend(ROOT / p["algo_config"] for p in design["planners"] if "algo_config" in p)
    provenance = {
        "schema_version": "issue-10517-model-comparison.v1",
        "source_sha": source,
        "hsfm_repair_sha": REPAIR,
        "mode": mode,
        "expected_rows_per_arm": len(expected),
        "expected_rows": len(expected) * len(ARMS),
        "maps": maps,
        "episode_keys": sorted(expected),
        "inputs": {p.relative_to(ROOT).as_posix(): sha256(p) for p in inputs},
        "orca_native_binary_sha256": sha256(Path(find_spec("rvo2").origin)),
        "checkpoints": [],
        "arms": {},
    }
    if mode == "plan":
        for arm, cfg in campaigns.items():
            prepare_campaign_preflight(cfg, output_root=scratch / "preflight", campaign_id=arm)
        print(json.dumps(provenance, indent=2, sort_keys=True))
        return
    if mode == "verify":
        verify_results(output, design, expected, provenance)
        return
    witness = _witness(campaigns, scenarios, design, source)
    rows = {}
    for arm, cfg in campaigns.items():
        arm_started = time.monotonic()
        print(f"Running native campaign arm {arm}", flush=True)
        result = run_campaign(
            cfg, output_root=scratch / "native", campaign_id=arm, skip_publication_bundle=True
        )
        require(
            result["exit_code"] == 0
            and result["benchmark_success"]
            and result["total_runs"] == len(PLANNERS)
            and result["successful_runs"] == len(PLANNERS)
            and result["total_episodes"] == len(expected),
            "native campaign did not pass",
        )
        treatment = design["model_comparison"]["arms"][arm]
        records = []
        paths = sorted((Path(result["campaign_root"]) / "runs").glob("*/episodes.jsonl"))
        require(len(paths) == len(PLANNERS), "unexpected native planner file count")
        for path in paths:
            planner = path.parent.name.split("__", 1)[0]
            require(planner in PLANNERS, "unexpected native planner output")
            records.extend(
                project_row(row, planner, treatment, cfg) for row in load_jsonl_records(path)
            )
        rows[arm] = sorted(
            records, key=lambda row: (row["planner"], row["scenario_id"], row["seed"])
        )
        provenance["arms"][arm] = {
            "treatment": treatment,
            "wall_seconds": time.monotonic() - arm_started,
            "rows": len(records),
            "workers": cfg.workers,
            "native_status": result["status"],
            "horizon": cfg.horizon,
            "dt": cfg.dt,
        }
    admit_comparison(rows, expected, source)
    analysis = _analyse(rows, design)
    provenance["wall_seconds"] = time.monotonic() - started
    output.mkdir(mode=0o700)
    for arm, records in rows.items():
        (output / f"{arm}.jsonl").write_text(
            "".join(json.dumps(row, sort_keys=True, allow_nan=False) + "\n" for row in records)
        )
    for filename, payload in (
        ("witness.json", witness),
        ("analysis.json", analysis),
        ("provenance.json", provenance),
    ):
        write_json(output / filename, payload)
    (output / "SHA256SUMS").write_text(_checksums(output))
    print(
        f"Verified paired census in memory: {len(expected)} per arm, {len(expected) * len(ARMS)} total"
    )


def main():
    """Run the planned census without dispatching any scheduler job."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("plan", "smoke", "campaign", "verify"))
    parser.add_argument("--source-sha", required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    logger.remove()
    logging.disable(logging.CRITICAL)
    try:
        source = _source_sha(args.source_sha, args.mode)
        acquire(load_design(CONFIG), source, args.scratch, args.output, args.mode)
    except ContractError as error:
        print(f"Admission refused: {error}", flush=True)
        return 2
    except (OSError, KeyError, TypeError, ValueError, RuntimeError) as error:
        print(f"Campaign failed closed ({type(error).__name__})", flush=True)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
