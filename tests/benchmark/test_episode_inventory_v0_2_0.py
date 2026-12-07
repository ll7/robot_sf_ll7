"""Campaign-file loading and inventory enforcement without starting a simulation."""

from __future__ import annotations

import json
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from robot_sf.benchmark.camera_ready._config import (
    _load_campaign_scenarios,
    _resolve_seed_override,
    load_campaign_config,
)
from robot_sf.benchmark.camera_ready._preflight import prepare_campaign_preflight
from robot_sf.benchmark.camera_ready.campaign import _collect_subprocess_episodes
from robot_sf.benchmark.camera_ready.episode_inventory import (
    build_inventory,
    staged_weight_hashes,
    write_inventory,
)

pytestmark = pytest.mark.new_feature_no_base(
    reason="The parent has no 0.2.0 campaign declarations or episode inventory."
)

ROOT = Path(__file__).resolve().parents[2]
BENCHMARKS = ROOT / "configs/benchmarks"
STEM = "paper_experiment_matrix_v2_h600_s30_benchmark_data_v0_2_0"
LEGACY_STEM = "paper_experiment_matrix_v2_h600_s30_benchmark_data_v0_0_8_candidate_authored"
MAIN_ROSTER = {
    arm["key"]
    for arm in yaml.safe_load((BENCHMARKS / f"{LEGACY_STEM}.yaml").read_text())["planners"]
}
DEV_SEEDS = list(range(1001, 1031))


def _test_campaign(tmp_path: Path, suffix: str):
    """Load the tracked config using small local stand-ins for pending inputs."""
    source = BENCHMARKS / f"{STEM}{suffix}.yaml"
    raw = yaml.safe_load(source.read_text())
    path = tmp_path / source.name
    raw.pop("scenario_horizons", None)
    raw.pop("scenario_horizons_sha256", None)
    path.write_text(yaml.safe_dump(raw))
    fixture_path = tmp_path / raw["scenario_matrix"]
    fixture_path.parent.mkdir(parents=True, exist_ok=True)
    fixture_path.write_text(
        yaml.safe_dump(
            {
                "scenarios": [
                    {
                        "name": "case",
                        "map_file": str(
                            ROOT / "maps/svg_maps/francis2023/francis2023_narrow_doorway.svg"
                        ),
                        "robot_config": {"max_linear_speed": 0.7},
                        "simulation_config": {"max_episode_steps": 600},
                        "seeds": [1001],
                    }
                ]
            }
        )
    )
    seed_path = tmp_path / raw["seed_policy"]["seed_sets_path"]
    seed_path.parent.mkdir(parents=True, exist_ok=True)
    seed_path.write_text(yaml.safe_dump({"release_eval_0_2_0": DEV_SEEDS}))
    register_path = tmp_path / raw["episode_inventory"]["register_path"]
    register_path.write_text("status: fixture\n")
    return load_campaign_config(path)


@pytest.mark.parametrize(
    ("suffix", "roster", "scenarios", "seed_count", "expected"),
    [
        ("_main", MAIN_ROSTER, 50, 30, 21000),
        ("_speed_spread", MAIN_ROSTER, 50, 10, 7000),
        ("_legacy_plant", MAIN_ROSTER, 48, 30, 20160),
        ("_extension", {"velocity_sampler", "dra_mppi"}, 50, 30, 3000),
    ],
)
def test_config_generates_full_deterministic_inventory(
    tmp_path, suffix, roster, scenarios, seed_count, expected
):
    """Check all coordinates, manifest byte stability and declared totals."""
    cfg = _test_campaign(tmp_path, suffix)
    assert cfg.workers == 40
    assert {planner.key for planner in cfg.planners} == roster
    assert cfg.seed_policy.seed_set == "release_eval_0_2_0"
    assert not cfg.seed_policy.seeds
    seeds = _resolve_seed_override(cfg.seed_policy)
    assert seeds == DEV_SEEDS[:seed_count]
    assert cfg.episode_inventory.expected_count == expected
    names = [f"case_{index}" for index in range(scenarios)]
    matrix = [{"name": name, "seeds": seeds} for name in names]
    inventory = build_inventory(cfg, matrix)
    assert len(inventory["episode_keys"]) == expected
    assert {tuple(key) for key in inventory["episode_keys"]} == set(
        product(roster, ["differential_drive"], names, DEV_SEEDS[:seed_count])
    )
    first, second = tmp_path / "first.json", tmp_path / "second.json"
    write_inventory(first, inventory)
    write_inventory(second, build_inventory(cfg, list(reversed(matrix))))
    assert first.read_bytes() == second.read_bytes()
    with pytest.raises(ValueError, match="existing registration"):
        write_inventory(first, {**inventory, "register_sha256": "changed"})


def test_native_loader_applies_main_plant_and_shared_spread_prefix(tmp_path):
    """Check actual scenario loader output and prevent unsupported spread execution."""
    main = _test_campaign(tmp_path, "_main")
    spread = _test_campaign(tmp_path, "_speed_spread")
    main_case = _load_campaign_scenarios(main)[0]
    spread_case = _load_campaign_scenarios(spread)[0]
    assert main_case["seeds"][:10] == spread_case["seeds"]
    assert main_case["simulation_config"]["desired_speed_mean"] == 1.3
    assert main_case["simulation_config"]["desired_speed_std"] == 0.0
    assert spread_case["simulation_config"]["desired_speed_std"] == 0.2
    assert spread_case["simulation_config"]["desired_speed_low"] == 0.8
    assert spread_case["simulation_config"]["desired_speed_high"] == 1.8
    assert main_case["robot_config"]["max_linear_speed"] == 0.7
    assert main_case["robot_config"]["radius"] == 0.45
    assert main_case["robot_config"]["allow_backwards"] is True
    assert main_case["observation_visibility"]["fov_degrees"] == 360.0
    with pytest.raises(ValueError, match="not runnable.*clipping"):
        prepare_campaign_preflight(spread)


@pytest.mark.parametrize("suffix", ["legacy_planner_caps", "orca_conversion"])
def test_placeholders_refuse_normal_config_loading(suffix):
    """Show that pending variants cannot fall back to another config."""
    with pytest.raises(ValueError, match="Campaign is not runnable"):
        load_campaign_config(BENCHMARKS / f"{STEM}_{suffix}.yaml")


def test_seed_inventory_refuses_duplicate_even_outside_selected_prefix(tmp_path):
    """Validate all 30 source entries before selecting the spread subset."""
    cfg = _test_campaign(tmp_path, "_speed_spread")
    cfg.seed_policy.seed_sets_path.write_text(
        yaml.safe_dump({"release_eval_0_2_0": [*DEV_SEEDS[:-1], DEV_SEEDS[-2]]})
    )
    with pytest.raises(ValueError, match="duplicate seeds"):
        _resolve_seed_override(cfg.seed_policy)


@pytest.mark.parametrize(
    "failure",
    [None, "missing", "duplicate", "unexpected", "changed_by_aggregation", "lost_in_summary"],
)
def test_subprocess_aggregation_checks_inventory_on_both_sides(tmp_path, failure):
    """Exercise campaign aggregation with mutated results and an identity readback."""
    sha = "a" * 64
    calls = []

    def aggregate(records, **_kwargs):
        calls.append(True)
        assert all(row["campaign_episode_identity"]["weight_sha256"] == sha for row in records)
        if failure == "changed_by_aggregation":
            records.append(records[0])
        reported_count = len(records) - (failure == "lost_in_summary")
        return {"_meta": {"evidence_eligibility": {"input_record_count": reported_count}}}

    keys = [["ppo", "differential_drive", "case", seed] for seed in DEV_SEEDS[:2]]
    rows = [
        {
            "scenario_id": "case",
            "seed": seed,
            "algorithm_metadata": {"observation_digest": {"sha256": sha}},
        }
        for seed in DEV_SEEDS[:2]
    ]
    if failure == "missing":
        rows.pop()
    elif failure == "duplicate":
        rows[-1] = rows[0]
    elif failure == "unexpected":
        rows[-1]["seed"] = DEV_SEEDS[2]
    episodes_path = tmp_path / "episodes.jsonl"
    episodes_path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    context = SimpleNamespace(
        cfg=SimpleNamespace(bootstrap_samples=1, bootstrap_confidence=0.95, bootstrap_seed=1001),
        inventory={"episode_keys": keys, "register_sha256": sha, "scenario_matrix_sha256": sha},
        weight_hashes={"ppo": sha},
        dependencies=SimpleNamespace(compute_aggregates_with_ci=aggregate),
    )
    run = SimpleNamespace(kinematics="differential_drive", episodes_path=episodes_path)
    planner = SimpleNamespace(
        key="ppo", planner_group="experimental", benchmark_profile="experimental"
    )
    args = {
        "planner": planner,
        "kinematics": run.kinematics,
        "status": "ok",
        "context": context,
        "warnings": [],
    }
    if failure is not None:
        with pytest.raises(ValueError, match="Episode inventory mismatch|Aggregate input count"):
            _collect_subprocess_episodes(run, **args)
        assert bool(calls) == (failure in {"changed_by_aggregation", "lost_in_summary"})
    else:
        _collect_subprocess_episodes(run, **args)
        assert calls == [True]
        identity = json.loads(episodes_path.read_text().splitlines()[0])[
            "campaign_episode_identity"
        ]
        assert identity == {
            "episode_key": keys[0],
            "weight_sha256": sha,
            "observation_digest": sha,
            "register_sha256": sha,
            "scenario_matrix_sha256": sha,
        }


def test_checkpoint_identity_requires_hash_measured_from_staged_bytes():
    """Reject registry-only and absent hash sources for learned weights."""
    sha = "a" * 64
    ref = {"checkpoint_sha256": sha, "hash_source": "computed_file"}
    planner = {
        "key": "ppo",
        "algo": "ppo",
        "enabled": True,
        "checkpoint_provenance": {"references": [ref]},
    }
    assert staged_weight_hashes([planner]) == {"ppo": sha}
    ref["hash_source"] = "registry_declared"
    with pytest.raises(ValueError, match="locally measured"):
        staged_weight_hashes([planner])
