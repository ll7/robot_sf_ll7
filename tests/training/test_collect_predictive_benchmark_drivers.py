"""Predictor data v2: PPO-comparison scenes, benchmark drivers, perceived inputs, truth targets."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from robot_sf.training.ppo_comparison import comparison_inventory, load_comparison_campaign
from robot_sf.training.predictive_supervision import validate_supervision_metadata
from scripts.training import collect_predictive_hardcase_data as collect

pytestmark = pytest.mark.new_feature_no_base(reason="The parent collector has one driver only.")

ROOT = Path(__file__).resolve().parents[2]
BLIND_CORNER = "wave_2_blind_corner_2p50_h10"


@pytest.fixture(autouse=True)
def _repo_root(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(ROOT)


def _frame(
    observed: dict[str, tuple[float, float]],
    truth: dict[str, tuple[float, float]] | None,
) -> collect.Frame:
    ids = tuple(observed)
    positions = np.asarray([observed[i] for i in ids], dtype=np.float32).reshape(-1, 2)
    return collect.Frame(
        robot_pos=np.zeros(2, dtype=np.float32),
        robot_heading=0.0,
        robot_speed=np.zeros(2, dtype=np.float32),
        goal_current=np.asarray((3.0, 4.0), dtype=np.float32),
        ped_positions_world=positions,
        ped_velocities_ego=np.zeros_like(positions),
        ped_count=len(ids),
        ped_ids=ids,
        truth_positions_world=(
            None
            if truth is None
            else np.asarray(list(truth.values()), dtype=np.float32).reshape(-1, 2)
        ),
        truth_ids=None if truth is None else tuple(truth),
    )


# ---------------------------------------------------------------- truth targets


def test_truth_target_follows_a_pedestrian_the_robot_no_longer_perceives() -> None:
    """Inputs are the perceived rows; targets come from simulator truth of the same id."""
    frames = [
        _frame({"a": (1.0, 0.0), "b": (2.0, 0.0)}, {"a": (1.0, 0.0), "b": (2.0, 0.0)}),
        # "a" is occluded now but still in the simulator; "b" left the world.
        _frame({}, {"a": (1.5, 0.5)}),
    ]
    _state, target, mask, target_mask = collect._frames_to_samples(
        frames, max_agents=3, horizon_steps=1, ego_conditioning=False
    )
    assert mask[0].tolist() == [1.0, 1.0, 0.0]
    assert target_mask[0, :, 0].tolist() == [1.0, 0.0, 0.0]
    np.testing.assert_allclose(target[0, 0, 0], (1.5, 0.5))


def test_truth_never_adds_an_input_row() -> None:
    """A pedestrian only the simulator knows is a target candidate, never an input."""
    frames = [
        _frame({"a": (1.0, 0.0)}, {"a": (1.0, 0.0), "hidden": (5.0, 5.0)}),
        _frame({"a": (1.1, 0.0)}, {"a": (1.1, 0.0), "hidden": (5.0, 5.1)}),
    ]
    state, _target, mask, target_mask = collect._frames_to_samples(
        frames, max_agents=3, horizon_steps=1, ego_conditioning=False
    )
    assert mask[0].tolist() == [1.0, 0.0, 0.0]
    assert target_mask[0, :, 0].tolist() == [1.0, 0.0, 0.0]
    assert not np.any(state[0, 1:])


def test_frames_without_truth_keep_observed_targets() -> None:
    """The scenario-matrix path (no truth recorded) keeps its observed-target behaviour."""
    frames = [_frame({"a": (1.0, 0.0)}, None), _frame({}, None)]
    _state, _target, _mask, target_mask = collect._frames_to_samples(
        frames, max_agents=2, horizon_steps=1, ego_conditioning=False
    )
    assert target_mask[0, 0, 0] == 0.0


# ---------------------------------------------------------------- manifest and drivers


def test_manifest_entries_may_name_their_driver(tmp_path: Path) -> None:
    path = tmp_path / "m.yaml"
    path.write_text(
        yaml.safe_dump({"s1": [{"seed": 100001, "driver": "orca"}, 100002], "s2": [100003]}),
        encoding="utf-8",
    )
    assert collect._load_episode_manifest(path, default_driver="goal") == {
        "s1": [(100001, "orca"), (100002, "goal")],
        "s2": [(100003, "goal")],
    }
    path.write_text(yaml.safe_dump({"s1": [{"seed": 1, "driver": "ppo"}]}), encoding="utf-8")
    with pytest.raises(ValueError, match="driver"):
        collect._load_episode_manifest(path, default_driver="goal")


def test_orca_driver_is_the_campaign_planner_entry() -> None:
    """ORCA runs from the campaign's own planner entry; nothing is copied into the collector."""
    for source in ("main", "wave_2"):
        cfg, _ = load_comparison_campaign(source)
        (entry,) = [planner for planner in cfg.planners if planner.key == "orca"]
        assert collect.driver_episode_kwargs("orca", source=source, max_speed=1.2) == {
            "algo": entry.algo,
            "algo_config": None,
            "algo_config_path": str(entry.algo_config_path),
        }
    assert collect.driver_episode_kwargs("goal", source="main", max_speed=1.2) == {
        "algo": "goal",
        "algo_config": {"max_speed": 1.2},
        "algo_config_path": None,
    }


def test_inventory_scenes_are_the_ppo_comparison_inventory() -> None:
    scenes, sources = collect.inventory_scenes()
    inventory = comparison_inventory()
    assert list(scenes) == [scene["name"] for scene in inventory.scenes]
    assert len(scenes) == 125
    assert {name for name, source in sources.items() if source == "main"} == set(inventory.main)
    assert {name for name, source in sources.items() if source == "wave_2"} == set(inventory.wave_2)


# ---------------------------------------------------------------- benchmark episodes


@pytest.mark.parametrize("driver", collect.DRIVERS)
def test_benchmark_episode_records_perceived_rows_and_simulator_truth(driver: str) -> None:
    """One short wave-2 episode per driver through the benchmark episode runner.

    At the blind corner the robot perceives some pedestrians while the wall hides others.
    """
    scenes, sources = collect.inventory_scenes()
    name = BLIND_CORNER
    frames, record = collect.run_benchmark_episode(
        scenes[name],
        seed=100123,
        driver=driver,
        source=sources[name],
        max_agents=24,
        max_speed=1.2,
        episode_id="test-episode",
    )
    assert record["algorithm_metadata"]["algorithm"] == driver
    assert len(frames) > 8
    assert any(frame.ped_ids for frame in frames)
    assert any(len(frame.truth_ids) > len(frame.ped_ids) for frame in frames)
    for frame in frames:
        truth = dict(zip(frame.truth_ids, frame.truth_positions_world, strict=True))
        assert set(frame.ped_ids) <= set(truth)
        for index, identity in enumerate(frame.ped_ids):
            # No tracking noise in the contract: a perceived row is the true position.
            np.testing.assert_allclose(frame.ped_positions_world[index], truth[identity], atol=1e-5)


def test_collector_writes_drivers_per_episode(tmp_path: Path) -> None:
    """The shard records each episode's scenario, source, seed and driver per sample."""
    _scenes, sources = collect.inventory_scenes()
    name = sorted(n for n, s in sources.items() if s == "wave_2")[0]
    manifest = tmp_path / "m.yaml"
    manifest.write_text(
        yaml.safe_dump(
            {name: [{"seed": 100123, "driver": "orca"}, {"seed": 100124, "driver": "goal"}]}
        ),
        encoding="utf-8",
    )
    out = tmp_path / "shard.npz"
    assert (
        collect.main(
            ["--scenes", collect.INVENTORY_SCENES, "--seed-manifest", str(manifest)]
            + ["--output", str(out)]
        )
        == 0
    )
    with np.load(out) as data:
        metadata = validate_supervision_metadata(data, path=out)
        episodes = json.loads(str(data["episodes_json"]))
        episode = np.asarray(data["episode"])
        assert episode.shape == (data["state"].shape[0],)
    assert metadata["target_source"] == collect.TARGET_SOURCE
    assert metadata["input_source"] == collect.INPUT_SOURCE
    assert [(e["scenario"], e["seed"], e["driver"], e["source"]) for e in episodes] == [
        (name, 100123, "orca", "wave_2"),
        (name, 100124, "goal", "wave_2"),
    ]
    assert [int((episode == i).sum()) for i in range(2)] == [e["samples"] for e in episodes]


def test_scenario_matrix_path_refuses_driver_entries(tmp_path: Path) -> None:
    manifest = tmp_path / "m.yaml"
    manifest.write_text(yaml.safe_dump({"x": [{"seed": 1, "driver": "orca"}]}), encoding="utf-8")
    with pytest.raises(ValueError, match="--scenes"):
        collect.main(
            ["--scenario-matrix", "configs/scenarios/predictor_world_v0_2_0.yaml"]
            + ["--seed-manifest", str(manifest), "--output", str(tmp_path / "o.npz")]
        )


def test_inventory_robot_motion_covers_every_executed_step(tmp_path):
    """Both drivers inherit the runner's bound cap, including the last transition."""
    manifest = tmp_path / "motion.yaml"
    manifest.write_text(
        yaml.safe_dump(
            {BLIND_CORNER: [{"seed": 1001, "driver": "goal"}, {"seed": 1002, "driver": "orca"}]}
        )
    )
    output = tmp_path / "motion.npz"
    collect.main(
        [
            "--scenes",
            collect.INVENTORY_SCENES,
            "--seed-manifest",
            str(manifest),
            "--horizon-steps",
            "20",
            "--max-speed",
            "1.2",
            "--output",
            str(output),
        ]
    )
    with np.load(output) as shard:
        episodes = json.loads(str(shard["episodes_json"]))
        assert "robot_motion" in shard.files
        motion = shard["robot_motion"]
        assert shard["target"].shape[2] == 20
    assert motion.shape == (sum(e["steps"] for e in episodes), 7)
    assert np.isfinite(motion).all()
    for episode, rows in zip(episodes, np.split(motion, [episodes[0]["steps"]]), strict=True):
        assert episode["effective_speed_m_s"] == episode["plant_cap_m_s"] == 1.67
        np.testing.assert_allclose(rows[:-1, 3:5], rows[1:, :2])
        speeds = np.linalg.norm(rows[:, 3:5] - rows[:, :2], axis=1) / 0.1
        np.testing.assert_allclose(rows[:, 6], speeds)
        assert (np.abs(rows[:, 5] - speeds) > 0.01).any()
