"""Observation v2 changes no planner input: PPO comparison tensor and map-runner trajectories.

Both tests run real 0.2.0 scenes on development seeds (1001-1200). The PPO comparison
checkpoints (schema ``comparison_ego_v2``) stay valid only if the policy tensor is the
same under v1 and v2; the classical planners stay comparable only if the map runner's
back-converter hands them the same observations and therefore the same trajectories.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
import yaml

from robot_sf.benchmark.map_runner.map_runner import run_map_batch
from robot_sf.gym_env.environment_factory import make_robot_env
from robot_sf.models.registry import resolve_model_path
from robot_sf.training.ppo_campaign_world import campaign_scenario_path, load_campaign_world
from robot_sf.training.ppo_comparison import load_comparison_campaign
from robot_sf.training.ppo_comparison_env import (
    ComparisonControllerInput,
    build_comparison_world,
)

if TYPE_CHECKING:
    from collections.abc import Mapping

_MAIN = Path(
    "configs/benchmarks/paper_experiment_matrix_v2_h600_s30_benchmark_data_v0_2_0_main.yaml"
)
_SCHEMA = "robot_sf/benchmark/schemas/episode.schema.v1.json"
# 0.2.0 world radius (main matrix simulation_config.ped_radius).
_WORLD_PED_RADIUS_M = 0.28
_GUARDED_PPO_PRESET = "configs/algos/guarded_ppo_release_v0_2_0.yaml"
_HORIZON_STEPS = 80


def _scene(scenes: list[Mapping[str, Any]], name: str) -> Mapping[str, Any]:
    """Return one named scene.

    Returns:
        Mapping[str, Any]: The resolved campaign scene.
    """
    return next(scene for scene in scenes if scene["name"] == name)


@pytest.mark.slow
@pytest.mark.parametrize(
    ("scene_name", "seed"),
    [("classic_doorway_medium", 1001), ("francis2023_perpendicular_traffic", 1057)],
)
def test_ppo_comparison_tensor_is_identical_under_v1_and_v2(scene_name: str, seed: int) -> None:
    """Every leaf of the comparison policy input agrees between v1 and v2 for 120 steps."""
    _, scenes = load_comparison_campaign("main")
    scene = _scene(scenes, scene_name)
    envs = {}
    for version in ("v1", "v2"):
        world = build_comparison_world(scene, seed)
        assert world.socnav_observation_version == "v2"
        world.socnav_observation_version = version
        envs[version] = make_robot_env(config=world, scenario_name=scene_name)
    try:
        raw = {version: env.reset(seed=seed)[0] for version, env in envs.items()}
        assert "pedestrians_observation_version" not in raw["v1"]
        assert "pedestrians_observation_version" in raw["v2"]
        inputs = {
            version: ComparisonControllerInput(env, walls=True) for version, env in envs.items()
        }
        rng = np.random.default_rng(seed)
        seen_pedestrians = 0
        for _ in range(120):
            v1 = inputs["v1"].observe(raw["v1"])
            v2 = inputs["v2"].observe(raw["v2"])
            assert v1.keys() == v2.keys()
            for key in v1:
                np.testing.assert_allclose(v2[key], v1[key], rtol=0.0, atol=1e-5, err_msg=key)
            seen_pedestrians += int(v1["pedestrians_count"][0])
            # The same command keeps both worlds on one trajectory.
            command = rng.uniform(-0.5, 0.5, size=2)
            for version, env in envs.items():
                raw[version] = env.step(command)[0]
        assert seen_pedestrians > 0, "the scene must present pedestrians to the policy"
    finally:
        for env in envs.values():
            env.close()


def _arm(key: str, tmp_path: Path) -> dict[str, Any]:
    """Return a main-matrix arm, or the guarded PPO preset that left that matrix with #10830.

    Returns:
        dict[str, Any]: The arm entry with a usable ``algo_config`` path.
    """
    if key != "guarded_ppo":
        return dict(
            next(p for p in yaml.safe_load(_MAIN.read_text())["planners"] if p["key"] == key)
        )
    config = yaml.safe_load(Path(_GUARDED_PPO_PRESET).read_text(encoding="utf-8"))
    try:
        resolve_model_path(config["model_id"], allow_download=False)
    except FileNotFoundError as exc:  # registry: not cached and downloads disabled
        pytest.skip(f"guarded PPO checkpoint unavailable offline: {exc}")
    # The batch preflight binds the world radius only after #10828; the episode binds the same.
    config["guard_pedestrian_radius_m"] = _WORLD_PED_RADIUS_M
    path = tmp_path / "guarded_ppo.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return {
        "key": key,
        "algo": "guarded_ppo",
        "algo_config": str(path),
        "benchmark_profile": "experimental",
    }


def _run(arm: dict[str, Any], scene: Mapping[str, Any], seed: int, version: str, out: Path) -> dict:
    """Run one map-runner episode with an explicit observation version.

    Returns:
        dict: The episode row.
    """
    scenario = copy.deepcopy(dict(scene))
    scenario["seeds"] = [seed]
    scenario["socnav_observation_version"] = version
    # The scenario budget binds the runner horizon; shorten both together.
    scenario["simulation_config"] = {
        **scenario["simulation_config"],
        "max_episode_steps": _HORIZON_STEPS,
    }
    run_map_batch(
        [scenario],
        out,
        _SCHEMA,
        scenario_path=campaign_scenario_path(),
        horizon=_HORIZON_STEPS,
        dt=0.1,
        record_forces=False,
        algo=arm["algo"],
        algo_config_path=arm.get("algo_config"),
        benchmark_profile=arm.get("benchmark_profile", "baseline-safe"),
        socnav_missing_prereq_policy=arm.get("socnav_missing_prereq_policy", "fail-fast"),
        record_simulation_step_trace=True,
        workers=1,
        resume=False,
    )
    (row,) = [json.loads(line) for line in out.read_text().splitlines() if line.strip()]
    return row


@pytest.mark.slow
@pytest.mark.parametrize(
    "arm_key", ["guarded_ppo", "risk_dwa", "orca", "hybrid_rule_v4_fast_progress_static_escape"]
)
def test_map_runner_trajectories_are_identical_under_v1_and_v2(
    arm_key: str, tmp_path: Path
) -> None:
    """The loop hands each adapter the v1 observation, so input and trace are bit-identical."""
    _, scenes = load_campaign_world(_MAIN)
    # On this scene and seed a float64-only inverse made ORCA diverge at step 36.
    scene = _scene(scenes, "corridor_8m_pillar_offset_1p2m__oncoming_3")
    arm = _arm(arm_key, tmp_path)

    rows = {v: _run(arm, scene, 1153, v, tmp_path / f"{v}.jsonl") for v in ("v1", "v2")}

    for version, row in rows.items():
        assert row["algorithm_metadata"]["socnav_observation"] == {
            "version": version,
            "policy_input_pedestrian_position_frame": "world",
        }
    traces = [r["algorithm_metadata"]["simulation_step_trace"]["steps"] for r in rows.values()]
    assert len(traces[0]) > 0
    assert traces[0] == traces[1]
    assert rows["v1"]["metrics"] == rows["v2"]["metrics"]
    # The policy received the same bytes under both versions.
    digests = [r["algorithm_metadata"]["observation_digest"] for r in rows.values()]
    assert digests[0]["steps"] > 0
    assert digests[0]["sha256"] == digests[1]["sha256"]
