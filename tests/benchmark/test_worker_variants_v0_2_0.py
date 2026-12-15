"""Check that smaller jobs resolve the same campaign and episode keys."""

import re
from dataclasses import replace
from pathlib import Path

import pytest
import yaml

from robot_sf.benchmark.camera_ready._config import _load_campaign_scenarios, load_campaign_config
from robot_sf.benchmark.camera_ready._config_types import CampaignConfig
from robot_sf.benchmark.camera_ready.episode_inventory import build_inventory

BENCHMARKS = Path(__file__).resolve().parents[2] / "configs/benchmarks"
PREFIX = "paper_experiment_matrix_v2_h600_s30_benchmark_data_v0_2_0_"
WORKERS_40 = re.compile(rb"(?m)^workers: 40(?=[ \t]*(?:#|\r?$))")
WAVE_ARMS = (
    "main",
    "speed_spread",
    "density_high",
    "radius_030",
    "radius_040",
    "radius_045",
    "ped_radius_025",
    "ped_radius_030",
    "obs_noise_010",
    "latency_200ms",
    "perfect_perception",
    "ped_inattentive",
    "ped_late_reaction",
    "norm_set",
    "rq3_P1",
    "rq3_P0",
    "wave_2",
    "main_cvref",
    "wave_2_cvref",
)


def test_28_worker_configs_cover_the_wave() -> None:
    """Require exactly one sibling for each wave campaign."""
    expected = {BENCHMARKS / f"{PREFIX}{arm}_w28.yaml" for arm in WAVE_ARMS}
    assert set(BENCHMARKS.glob(f"{PREFIX}*_w28.yaml")) == expected


def _episode_keys(cfg: CampaignConfig, seed_sets_path: Path) -> list[list[str | int]]:
    """Resolve keys using tracked scenarios and local substitutes for run inputs."""
    assert cfg.episode_inventory is not None
    cfg = replace(
        cfg,
        seed_policy=replace(cfg.seed_policy, seed_sets_path=seed_sets_path),
        episode_inventory=replace(
            cfg.episode_inventory,
            register_path=BENCHMARKS / "releases/foundation_register_v0_2_0.yaml",
        ),
    )
    return build_inventory(cfg, _load_campaign_scenarios(cfg))["episode_keys"]


@pytest.mark.parametrize("arm", WAVE_ARMS)
def test_28_worker_config_changes_only_workers(arm: str, tmp_path: Path) -> None:
    """Check the time-limit table, settings, and episode keys of a worker pair."""
    source = BENCHMARKS / f"{PREFIX}{arm}.yaml"
    sibling = source.with_stem(f"{source.stem}_w28")
    assert sibling.is_file(), f"Missing worker variant {sibling.name}"

    original = load_campaign_config(source)
    variant = load_campaign_config(sibling)
    assert original.scenario_horizons_path is not None, f"{source.name} needs a time-limit table"
    assert variant.scenario_horizons_path == original.scenario_horizons_path, (
        f"{sibling.name} must use its source's time-limit table"
    )
    assert original.workers == 40
    assert variant.workers == 28
    assert all(planner.workers_override is None for planner in variant.planners)
    comparable_variant = replace(
        variant,
        workers=original.workers,
        source_config_path=original.source_config_path,
        source_config_sha256=original.source_config_sha256,
    )
    if comparable_variant != original:
        pytest.fail(f"{sibling.name} must preserve all non-worker settings", pytrace=False)

    expected_bytes = WORKERS_40.sub(b"workers: 28", source.read_bytes(), count=1)
    if sibling.read_bytes() != expected_bytes:
        pytest.fail(f"{sibling.name} must change only the workers line", pytrace=False)

    policy = original.seed_policy
    assert policy.expected_seed_set_size is not None
    seed_sets = tmp_path / "seed-sets.yaml"
    seed_sets.write_text(
        yaml.safe_dump({policy.seed_set: list(range(policy.expected_seed_set_size))}),
        encoding="utf-8",
    )
    assert _episode_keys(variant, seed_sets) == _episode_keys(original, seed_sets)
