"""Characterization baseline for ``map_runner_episode.run_map_episode`` and ``map_runner._build_policy``.

These tests pin the *current observable behavior* of the two god-functions whose
decomposition is slice 4 of #4770. They are table-driven and assert golden
values on small synthetic inputs. The tests lock behavior so the later
decomposition can prove behavior-preservation.

Purpose (issue #4927, Refs #4770): pin observable behavior of the major internal
phases — policy construction per planner type on synthetic configs, episode-loop
outputs on a tiny deterministic scenario, error paths for missing
checkpoints/bad configs. Bugs found: document + file separately, never fix
inline.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime
from multiprocessing import get_all_start_methods, get_context
from pathlib import Path
from shutil import copyfile
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any
from unittest.mock import Mock

import numpy as np
import pytest

from robot_sf.benchmark.map_runner import map_runner, map_runner_episode
from robot_sf.benchmark.map_runner.map_runner import _build_policy, run_map_batch
from robot_sf.benchmark.map_runner.map_runner_episode import run_map_episode
from robot_sf.benchmark.runner import validate_and_write
from robot_sf.benchmark.seed_bands import DEV_SEEDS
from robot_sf.common.robot_defaults import DEFAULT_ROBOT_RADIUS
from robot_sf.common.types import Rect
from robot_sf.nav.global_route import GlobalRoute
from robot_sf.nav.map_config import MapDefinition
from robot_sf.ped_npc import ped_robot_force
from robot_sf.robot.differential_drive import DifferentialDriveSettings

if TYPE_CHECKING:
    from collections.abc import Callable

# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------


def _minimal_map_def() -> MapDefinition:
    """Build a minimal map definition fixture with one route."""
    width = 5.0
    height = 4.0
    spawn_zone: Rect = ((0.5, 0.5), (1.0, 0.5), (0.5, 1.0))
    goal_zone: Rect = ((3.5, 2.5), (4.0, 2.5), (3.5, 3.0))
    bounds = [
        ((0.0, 0.0), (width, 0.0)),
        ((width, 0.0), (width, height)),
        ((width, height), (0.0, height)),
        ((0.0, height), (0.0, 0.0)),
    ]
    route = GlobalRoute(
        spawn_id=0,
        goal_id=0,
        waypoints=[(0.75, 0.75), (3.75, 2.75)],
        spawn_zone=spawn_zone,
        goal_zone=goal_zone,
    )
    return MapDefinition(
        width=width,
        height=height,
        obstacles=[],
        robot_spawn_zones=[spawn_zone],
        ped_spawn_zones=[spawn_zone],
        robot_goal_zones=[goal_zone],
        bounds=bounds,
        robot_routes=[route],
        ped_goal_zones=[goal_zone],
        ped_crowded_zones=[],
        ped_routes=[route],
        single_pedestrians=[],
    )


def _dummy_scenario(name: str = "char_test") -> dict[str, Any]:
    """Build a minimal scenario dict for characterization tests."""
    return {
        "name": name,
        "simulation_config": {"max_episode_steps": 1},
        "robot_config": {"type": "differential_drive"},
    }


class _DummySim:
    """Simulator stub for characterization tests."""

    def __init__(self, map_def: MapDefinition) -> None:
        self.robot_pos = [np.array([0.0, 0.0], dtype=float)]
        self.ped_pos = np.zeros((0, 2), dtype=float)
        self.goal_pos = [np.array([1.0, 1.0], dtype=float)]
        self.map_def = map_def
        self.last_ped_forces = np.zeros((0, 2), dtype=float)


class _DummyEnv:
    """Environment stub for characterization tests."""

    def __init__(self, map_def: MapDefinition) -> None:
        self.simulator = _DummySim(map_def)

    def reset(self, seed: int | None = None):
        obs = {
            "robot": {"position": [0.0, 0.0], "heading": [0.0]},
            "goal": {"current": [1.0, 1.0]},
        }
        return obs, {}

    def step(self, action):
        obs = {
            "robot": {"position": [0.0, 0.0], "heading": [0.0]},
            "goal": {"current": [1.0, 1.0]},
        }
        return obs, 0.0, True, False, {"success": True}

    def close(self) -> None:
        return None


# ---------------------------------------------------------------------------
# _build_policy characterization: policy metadata shape per planner type
# ---------------------------------------------------------------------------


class TestBuildPolicyCharacterization:
    """Pin metadata shape and key fields returned by ``_build_policy``."""

    def test_goal_planner_returns_classical_baseline_category(self) -> None:
        """Goal planner must return classical baseline_category in metadata."""
        policy, meta = _build_policy(
            "goal",
            {},
            robot_kinematics="differential_drive",
        )
        assert callable(policy)
        assert meta["algorithm"] == "goal"
        assert meta["baseline_category"] == "classical"
        assert meta["status"] == "ok"
        assert "config_hash" in meta

    def test_social_force_planner_returns_classical_baseline(self) -> None:
        """Social force planner must return classical baseline category."""
        policy, meta = _build_policy(
            "social_force",
            {"max_speed": 1.0},
            robot_kinematics="differential_drive",
        )
        assert callable(policy)
        assert meta["algorithm"] == "social_force"
        assert meta["baseline_category"] == "classical"
        assert meta["status"] == "ok"

    def test_sampling_planner_returns_classical_baseline(self) -> None:
        """Sampling planner must return classical baseline category."""
        policy, meta = _build_policy(
            "socnav_sampling",
            {"max_speed": 1.0},
            robot_kinematics="differential_drive",
        )
        assert callable(policy)
        assert meta["algorithm"] == "socnav_sampling"
        assert meta["baseline_category"] == "classical"

    def test_unknown_algo_raises(self) -> None:
        """Unknown algorithm key must raise ValueError."""
        with pytest.raises((ValueError, KeyError)):
            _build_policy(
                "nonexistent_algo_xyz",
                {},
                robot_kinematics="differential_drive",
            )

    def test_metadata_has_kinematics_feasibility(self) -> None:
        """All planners must attach kinematics feasibility metadata."""
        _, meta = _build_policy(
            "goal",
            {},
            robot_kinematics="differential_drive",
        )
        feasibility = meta.get("kinematics_feasibility")
        assert isinstance(feasibility, dict)
        assert "commands_evaluated" in feasibility
        assert "infeasible_native_count" in feasibility
        assert "projected_count" in feasibility

    def test_metadata_has_planner_kinematics_block(self) -> None:
        """All planners must attach planner_kinematics metadata block."""
        _, meta = _build_policy(
            "goal",
            {},
            robot_kinematics="differential_drive",
        )
        planner_kin = meta.get("planner_kinematics")
        assert isinstance(planner_kin, dict)
        assert "robot_kinematics" in planner_kin
        assert planner_kin["robot_kinematics"] == "differential_drive"

    def test_goal_metadata_has_observation_spec(self) -> None:
        """Goal planner metadata must carry observation_spec with default_mode."""
        _, meta = _build_policy(
            "goal",
            {},
            robot_kinematics="differential_drive",
        )
        obs_spec = meta.get("observation_spec")
        assert isinstance(obs_spec, dict)
        assert obs_spec["default_mode"] == "goal_state"
        assert "goal_state" in obs_spec["supported_modes"]

    def test_social_force_metadata_has_observation_spec(self) -> None:
        """Social force metadata must carry observation_spec with socnav_state."""
        _, meta = _build_policy(
            "social_force",
            {"max_speed": 1.0},
            robot_kinematics="differential_drive",
        )
        obs_spec = meta.get("observation_spec")
        assert isinstance(obs_spec, dict)
        assert obs_spec["default_mode"] == "socnav_state"

    def test_goal_metadata_has_observation_level(self) -> None:
        """Goal planner metadata must carry observation_level with key."""
        _, meta = _build_policy(
            "goal",
            {},
            robot_kinematics="differential_drive",
        )
        obs_level = meta.get("observation_level")
        assert isinstance(obs_level, dict)
        assert obs_level["key"] == "oracle_full_state"

    def test_social_force_metadata_has_observation_level(self) -> None:
        """Social force metadata must carry observation_level with key."""
        _, meta = _build_policy(
            "social_force",
            {"max_speed": 1.0},
            robot_kinematics="differential_drive",
        )
        obs_level = meta.get("observation_level")
        assert isinstance(obs_level, dict)
        assert obs_level["key"] == "tracked_agents_no_noise"

    def test_metadata_has_planner_contract(self) -> None:
        """All planners must carry planner_contract metadata block."""
        _, meta = _build_policy(
            "goal",
            {},
            robot_kinematics="differential_drive",
        )
        contract = meta.get("planner_contract")
        assert isinstance(contract, dict)
        assert "planner_id" in contract
        assert contract["planner_id"] == "goal"

    def test_metadata_has_canonical_algorithm(self) -> None:
        """All planners must carry canonical_algorithm key."""
        _, meta = _build_policy(
            "goal",
            {},
            robot_kinematics="differential_drive",
        )
        assert meta["canonical_algorithm"] == "goal"

    def test_goal_policy_semantics(self) -> None:
        """Goal planner must report deterministic_goal_seeking semantics."""
        _, meta = _build_policy(
            "goal",
            {},
            robot_kinematics="differential_drive",
        )
        assert meta["policy_semantics"] == "deterministic_goal_seeking"

    def test_social_force_policy_semantics(self) -> None:
        """Social force must report social_force_adapter semantics."""
        _, meta = _build_policy(
            "social_force",
            {"max_speed": 1.0},
            robot_kinematics="differential_drive",
        )
        assert meta["policy_semantics"] == "social_force_adapter"


# ---------------------------------------------------------------------------
# run_map_episode characterization: episode-loop output structure
# ---------------------------------------------------------------------------


@pytest.mark.skipif("fork" not in get_all_start_methods(), reason="worker inherits test policy")
@pytest.mark.parametrize(
    ("algo", "extra_blocks"),
    [
        pytest.param("ppo", ("adapter_impact",), id="ppo"),
        pytest.param("sac", ("adapter_impact",), id="sac"),
        pytest.param(
            "guarded_ppo",
            ("adapter_impact", "guard_stats", "residual_clipping_stats"),
            id="guarded",
        ),
        pytest.param("goal", (), id="goal"),
    ],
)
def test_episode_counters_match_fresh_worker(tmp_path, monkeypatch, algo, extra_blocks):
    """The second cached episode reports the same counters as a fresh worker."""

    class FixedPolicy:
        def __init__(self, config, *, seed):
            self.config = config

        def step(self, _obs):
            return {"v": 0.1, "omega": 0.0}

        def close(self):
            pass

    monkeypatch.setattr(map_runner, "PPOPlanner", FixedPolicy)
    monkeypatch.setattr(map_runner, "SACPlanner", FixedPolicy)
    config = tmp_path / "policy.yaml"
    config.write_text("{}\n", encoding="utf-8")
    scenario = {
        "name": "classic_bottleneck_high",
        "map_file": "maps/svg_maps/classic_bottleneck_high.svg",
        "simulation_config": {"max_episode_steps": 3, "ped_density": 0.0},
        "seeds": list(DEV_SEEDS[:2]),
    }
    episode_rows = []
    for workers in (1, 2):
        output = tmp_path / f"episodes-{workers}.jsonl"
        result = run_map_batch(
            [scenario],
            output,
            "robot_sf/benchmark/schemas/episode.schema.v1.json",
            algo=algo,
            algo_config_path=str(config),
            horizon=3,
            benchmark_profile="experimental",
            # The PPO stub uses the vector adapter, which needs the pedestrian radius.
            observation_mode="socnav_state" if algo in {"ppo", "guarded_ppo"} else None,
            resume=False,
            adapter_impact_eval=True,
            workers=workers,
            multiprocessing_context=get_context("fork"),
        )
        assert result["written"] == 2, result["failures"]
        episode_rows.append(
            [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
        )

    serial_row, parallel_row = (rows[1] for rows in episode_rows)
    assert serial_row["seed"] == parallel_row["seed"]
    serial_meta = serial_row["algorithm_metadata"]
    parallel_meta = parallel_row["algorithm_metadata"]
    assert parallel_meta["kinematics_feasibility"]["commands_evaluated"] == 3
    if extra_blocks:
        impact = parallel_meta["adapter_impact"]
        assert impact["native_steps"] + impact["adapted_steps"] == 3
    keys = ("kinematics_feasibility", *extra_blocks)
    assert {key: serial_meta[key] for key in keys} == {key: parallel_meta[key] for key in keys}
    if algo == "guarded_ppo":
        for key in ("decision_count", "decision_counts", "intervention_count", "override_count"):
            assert serial_meta["shield_stats"][key] == parallel_meta["shield_stats"][key], key


@pytest.mark.parametrize(
    ("scenario_fields", "timing_enabled"),
    [
        pytest.param({}, True, id="batch-only"),
        pytest.param({"telemetry": {"analysis_trace": "all"}}, True, id="scenario-trace"),
        pytest.param(
            {"telemetry": {"analysis_trace": "all", "planner_decision_timing": "off"}},
            False,
            id="scenario-timing-off",
        ),
        pytest.param(
            {"metadata": {"telemetry": {"analysis_trace": "all"}}},
            True,
            id="metadata-trace",
        ),
        pytest.param(
            {
                "metadata": {
                    "telemetry": {"analysis_trace": "all", "planner_decision_timing": "off"},
                },
            },
            False,
            id="metadata-timing-off",
        ),
    ],
)
def test_map_batch_planner_decision_timing(
    tmp_path: Path, scenario_fields: dict[str, Any], timing_enabled: bool
) -> None:
    """Batch timing fills an omitted scenario selector while preserving scenario tracing."""
    scenario: dict[str, Any] = {
        "name": "map-batch-timing",
        "map_file": "maps/svg_maps/classic_crossing.svg",
        "simulation_config": {"max_episode_steps": 3},
        "seeds": [1001],
        **scenario_fields,
    }
    output_path = tmp_path / "episodes.jsonl"

    result = run_map_batch(
        [scenario],
        output_path,
        "robot_sf/benchmark/schemas/episode.schema.v1.json",
        horizon=3,
        resume=False,
        telemetry={"planner_decision_timing": "all"},
    )

    assert result["written"] == 1
    record = json.loads(output_path.read_text(encoding="utf-8"))
    if timing_enabled:
        assert record["planner_decision_timing"]["count"] == 3
    else:
        assert "planner_decision_timing" not in record
    if scenario_fields:
        assert record["algorithm_metadata"]["analysis_trace"]["steps"]


@pytest.mark.parametrize(
    ("batch_timing", "scenario_timing", "top_level"),
    [
        pytest.param("off", "off", False, id="disabled"),
        pytest.param("all", "off", False, id="scenario-opt-out"),
        pytest.param("off", "all", False, id="scenario-opt-in"),
        pytest.param("off", "off", True, id="top-level-disabled"),
    ],
)
def test_map_batch_timing_preserves_batch_analysis_trace(
    tmp_path: Path, batch_timing: str, scenario_timing: str, top_level: bool
) -> None:
    """A scenario timing choice leaves the batch analysis trace enabled."""
    scenario_telemetry = {"telemetry": {"planner_decision_timing": scenario_timing}}
    scenario = {
        "name": "map-batch-trace",
        "map_file": "maps/svg_maps/classic_crossing.svg",
        "simulation_config": {"max_episode_steps": 3},
        "seeds": [1001],
        **(scenario_telemetry if top_level else {"metadata": scenario_telemetry}),
    }
    output_path = tmp_path / "episodes.jsonl"

    result = run_map_batch(
        [scenario],
        output_path,
        "robot_sf/benchmark/schemas/episode.schema.v1.json",
        horizon=3,
        resume=False,
        telemetry={"analysis_trace": "all", "planner_decision_timing": batch_timing},
    )

    assert result["written"] == 1
    record = json.loads(output_path.read_text(encoding="utf-8"))
    if scenario_timing == "all":
        assert record["planner_decision_timing"]["count"] == 3
    else:
        assert "planner_decision_timing" not in record
    assert record["algorithm_metadata"]["analysis_trace"]["steps"]


def test_map_batch_scenario_yaml_timing_opt_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The YAML opt-out keeps the batch trace and skips decision-clock reads."""
    episode_clock = Mock(wraps=map_runner_episode.time)
    monkeypatch.setattr(map_runner_episode, "time", episode_clock)
    copyfile("maps/svg_maps/classic_crossing.svg", tmp_path / "classic_crossing.svg")
    scenario_path = tmp_path / "scenarios.yaml"
    scenario_path.write_text(
        """\
scenarios:
  - name: map-batch-yaml-timing-opt-out
    map_file: classic_crossing.svg
    simulation_config:
      max_episode_steps: 3
    seeds: [1001]
    telemetry:
      planner_decision_timing: 'off'
""",
        encoding="utf-8",
    )
    output_path = tmp_path / "episodes.jsonl"

    result = run_map_batch(
        scenario_path,
        output_path,
        "robot_sf/benchmark/schemas/episode.schema.v1.json",
        horizon=3,
        resume=False,
        telemetry={"analysis_trace": "all", "planner_decision_timing": "all"},
    )

    assert result["written"] == 1
    record = json.loads(output_path.read_text(encoding="utf-8"))
    assert record["algorithm_metadata"]["analysis_trace"]["steps"]
    assert "planner_decision_timing" not in record
    episode_clock.perf_counter_ns.assert_not_called()


class TestRunMapEpisodeCharacterization:
    """Pin the record shape returned by ``run_map_episode`` on a tiny scenario."""

    def _run_stubbed_episode(
        self,
        monkeypatch: pytest.MonkeyPatch,
        *,
        algo: str = "goal",
        algo_config: dict[str, Any] | None = None,
        telemetry: dict[str, str] | None = None,
        env_type: type[_DummyEnv] = _DummyEnv,
        horizon: int | None = None,
        advance_decision_clock: Callable[[], None] | None = None,
    ) -> dict[str, Any]:
        """Run a stubbed episode and return the record."""
        map_def = _minimal_map_def()
        dummy_config = SimpleNamespace(
            sim_config=SimpleNamespace(
                max_sim_steps=600, time_per_step_in_secs=0.1, ped_radius=0.4
            ),
            robot_config=DifferentialDriveSettings(max_linear_speed=2.0),
        )

        monkeypatch.setattr(
            "robot_sf.benchmark.map_runner.map_runner_episode._build_env_config",
            lambda scenario, scenario_path: dummy_config,
        )
        monkeypatch.setattr(
            "robot_sf.benchmark.map_runner.map_runner_episode.make_robot_env",
            lambda config, seed, debug: env_type(map_def),
        )
        monkeypatch.setattr(
            "robot_sf.benchmark.map_runner.map_runner_episode.sample_obstacle_points",
            lambda *args: None,
        )
        monkeypatch.setattr(
            "robot_sf.benchmark.map_runner.map_runner_episode.compute_shortest_path_length",
            lambda *args: 1.0,
        )
        monkeypatch.setattr(
            "robot_sf.benchmark.map_runner.map_runner_episode.compute_all_metrics",
            lambda *args, **kwargs: {"success": 0.0, "collisions": 0.0},
        )
        monkeypatch.setattr(
            "robot_sf.benchmark.map_runner.map_runner_episode.post_process_metrics",
            lambda metrics, **kwargs: metrics,
        )

        policy, _ = _build_policy(
            algo,
            algo_config or {},
            robot_kinematics="differential_drive",
        )

        def timed_policy(obs):
            assert advance_decision_clock is not None
            advance_decision_clock()
            return policy(obs)

        scenario = _dummy_scenario()
        if telemetry is not None:
            scenario["telemetry"] = telemetry
        return run_map_episode(
            scenario,
            seed=1,
            horizon=horizon,
            dt=0.1,
            record_forces=True,
            snqi_weights=None,
            snqi_baseline=None,
            algo=algo,
            scenario_path=Path("."),
            algo_config=algo_config,
            policy_builder=lambda *a, **kw: (
                policy if advance_decision_clock is None else timed_policy,
                _build_policy(algo, algo_config or {}, robot_kinematics="differential_drive")[1],
            ),
        )

    @pytest.mark.parametrize(
        (
            "contact_speed",
            "stop_gap",
            "braking_limit",
            "respawn_after_stop",
            "classification",
            "rest_seconds",
            "speed_at_stop",
        ),
        [
            (0.05, 0.35, None, False, "active", 0.0, None),
            (0.0, 0.20, None, False, "passive", 0.3, 1.2),
            # At 1.2 m/s, the stopping distances are 0.248 m (2.9) and 0.288 m (2.5).
            pytest.param(0.0, 0.27, None, False, "passive", 0.3, 1.2, id="between-braking-limits"),
            (0.0, 0.35, None, False, "passive_friendly", 0.3, 1.2),
            pytest.param(0.02, 0.35, None, False, "passive_friendly", 0.3, 1.2, id="near-rest"),
            pytest.param(
                0.049, 0.35, None, False, "passive_friendly", 0.3, 1.2, id="just-below-rest"
            ),
            (0.0, 0.20, 4.0, False, "passive_friendly", 0.3, 1.2),
            (0.0, 0.35, None, True, "passive", 0.3, None),
        ],
    )
    def test_first_pedestrian_contact_attribution(
        self,
        monkeypatch,
        contact_speed,
        stop_gap,
        braking_limit,
        respawn_after_stop,
        classification,
        rest_seconds,
        speed_at_stop,
    ):
        """Report the first contact's plant speeds and braking room without changing outcomes."""
        if braking_limit is not None:
            monkeypatch.setattr(
                ped_robot_force, "STOPPED_ROBOT_MAX_DECELERATION_M_S2", braking_limit
            )

        class ContactEnv(_DummyEnv):
            def __init__(self, map_def):
                super().__init__(map_def)
                self.frame = 0
                self.pedestrian_route = SimpleNamespace(global_ped_offset=0, respawn_epochs={})
                self.simulator.peds_behaviors = [self.pedestrian_route]
                self._set_frame(0.8, 0.7, 0.9)

            def _set_frame(self, robot_speed, gap, pedestrian_speed):
                simulator = self.simulator
                simulator.robot_velocity_xy = np.array([robot_speed, 0.0])
                simulator.robot_pos[0] += simulator.robot_velocity_xy * 0.1
                # Slot 1 is the contact partner. Its speed is distinct from the bystander's.
                simulator.ped_pos = simulator.robot_pos[0] + np.array(
                    [[0.0, 2.0], [DEFAULT_ROBOT_RADIUS + 0.4 + gap, 0.0]]
                )
                simulator.ped_vel = np.array([[0.0, 0.0], [-pedestrian_speed, 0.0]])

            def step(self, action):
                self.frame += 1
                if respawn_after_stop and self.frame == 13:
                    self.pedestrian_route.respawn_epochs[1] = 1
                if self.frame < 11:
                    self._set_frame(0.8, 0.7, 0.9)
                elif self.frame < 14:
                    self._set_frame(0.0, stop_gap, 1.2)
                elif self.frame == 14:
                    self._set_frame(contact_speed, -0.02, 0.9)
                else:
                    self._set_frame(0.7, -0.03, 0.2)
                obs = {
                    "robot": {"position": self.simulator.robot_pos[0], "heading": [0.0]},
                    "goal": {"current": [1.0, 1.0]},
                }
                return (
                    obs,
                    0.0,
                    self.frame == 15,
                    False,
                    {"meta": {"is_pedestrian_collision": self.frame >= 14}},
                )

        record = self._run_stubbed_episode(monkeypatch, env_type=ContactEnv, horizon=15)

        assert record["outcome"]["collision_event"] is True
        assert record["termination_reason"] == "collision"
        assert record["metrics"]["collisions"] == 1
        assert record["metrics"]["ped_collision_count"] == 1
        first = record["first_pedestrian_contact"]
        assert first["classification"] == classification
        assert first["robot_speed_at_contact_m_s"] == pytest.approx(contact_speed)
        assert first["robot_rest_duration_s"] == pytest.approx(rest_seconds)
        assert first["robot_deceleration_last_1s_m_s2"] == pytest.approx(0.8 - contact_speed)
        assert first["pedestrian_speed_at_contact_m_s"] == pytest.approx(0.9)
        if speed_at_stop is None:
            assert first["pedestrian_speed_at_robot_stop_m_s"] is None
        else:
            assert first["pedestrian_speed_at_robot_stop_m_s"] == pytest.approx(speed_at_stop)

    def test_planner_decision_timing_excludes_simulation_step(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Only completed policy calls should affect the timing summary."""
        now = 0
        cpu_now = 0
        decision_durations = iter((1_000_000, 3_000_000, 5_000_000))
        steps = 0

        def advance_decision_clock() -> None:
            nonlocal now, cpu_now
            duration = next(decision_durations)
            now += duration
            cpu_now += duration // 2

        class SlowSimulator(_DummyEnv):
            def step(self, action):
                nonlocal now, cpu_now, steps
                now += 1_000_000_000
                cpu_now += 500_000_000
                steps += 1
                obs, reward, _, truncated, info = super().step(action)
                return obs, reward, steps == 3, truncated, info if steps == 3 else {}

        monkeypatch.setattr(
            map_runner_episode,
            "time",
            SimpleNamespace(
                perf_counter_ns=lambda: now,
                thread_time_ns=lambda: cpu_now,
                time=lambda: now / 1e9,
            ),
        )
        record = self._run_stubbed_episode(
            monkeypatch,
            telemetry={"planner_decision_timing": "all"},
            env_type=SlowSimulator,
            horizon=3,
            advance_decision_clock=advance_decision_clock,
        )
        assert record["planner_decision_timing"] == pytest.approx(
            {"count": 3, "mean_ms": 3.0, "median_ms": 3.0, "p95_ms": 4.8, "max_ms": 5.0}
        )
        assert record["planner_decision_step_durations_ns"] == [1_000_000, 3_000_000, 5_000_000]
        assert record["planner_decision_cpu_step_durations_ns"] == [500_000, 1_500_000, 2_500_000]

    def test_default_episode_jsonl_matches_golden_bytes_with_timing_disabled(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """Pin default JSONL with deterministic provenance and planner timing disabled."""

        class FrozenDatetime(datetime):
            @classmethod
            def now(cls, tz=None):
                return cls(2025, 1, 1, tzinfo=tz)

        monkeypatch.setattr(map_runner_episode, "datetime", FrozenDatetime)
        monkeypatch.setattr(map_runner_episode, "time", SimpleNamespace(time=lambda: 0.0))
        monkeypatch.setattr(map_runner_episode, "_git_hash_fallback", lambda: "0" * 40)
        record = self._run_stubbed_episode(monkeypatch)
        assert "planner_decision_timing" not in record
        assert "planner_decision_step_durations_ns" not in record
        profile = record["metric_parameters"]["threshold_profile"]
        assert profile["comfort_force_definition"] == "recorded_robot_pedestrian_force_magnitude"
        output_path = tmp_path / "episodes.jsonl"
        validate_and_write(record, "robot_sf/benchmark/schemas/episode.schema.v1.json", output_path)
        # The golden bytes include null separation and its reason when tracking is disabled,
        # and the SocNav observation version block (v1 for this stub scenario).
        assert (
            hashlib.sha256(output_path.read_bytes()).hexdigest()
            == "c6bc20f407c02aa3a2f65d78e6cef19f99ccff616bd0b53faf2b72163231c12e"
        )

    def test_episode_record_has_required_top_level_keys(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Episode record must carry all required top-level keys."""
        record = self._run_stubbed_episode(monkeypatch)
        required_keys = {
            "scenario_id",
            "seed",
            "metrics",
            "algorithm_metadata",
            "observation_mode",
            "observation_level",
            "scenario_params",
            "episode_id",
            "timestamps",
        }
        assert required_keys.issubset(record.keys())

    def test_episode_record_scenario_id_matches_input(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Scenario ID in record must match input scenario name."""
        record = self._run_stubbed_episode(monkeypatch)
        assert record["scenario_id"] == "char_test"

    def test_episode_record_seed_matches_input(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Seed in record must match input seed."""
        record = self._run_stubbed_episode(monkeypatch)
        assert record["seed"] == 1

    def test_episode_record_metrics_is_dict(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Metrics must be a dictionary with expected keys."""
        record = self._run_stubbed_episode(monkeypatch)
        assert isinstance(record["metrics"], dict)
        assert "success" in record["metrics"]
        assert "collisions" in record["metrics"]

    def test_episode_record_algorithm_metadata_has_baseline_category(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Algorithm metadata must carry baseline_category."""
        record = self._run_stubbed_episode(monkeypatch)
        algo_md = record["algorithm_metadata"]
        assert algo_md["baseline_category"] == "classical"

    def test_episode_record_observation_mode_for_goal(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Goal planner must produce goal_state observation mode."""
        record = self._run_stubbed_episode(monkeypatch, algo="goal")
        assert record["observation_mode"] == "goal_state"
        assert record["observation_level"] == "oracle_full_state"

    def test_episode_record_has_algo_metadata_observation_spec(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Algorithm metadata must carry observation_spec with active_mode."""
        record = self._run_stubbed_episode(monkeypatch, algo="goal")
        algo_md = record["algorithm_metadata"]
        assert algo_md["observation_spec"]["active_mode"] == "goal_state"
        assert algo_md["observation_level"]["key"] == "oracle_full_state"

    def test_episode_record_has_kinematics_feasibility(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Algorithm metadata must carry kinematics_feasibility block."""
        record = self._run_stubbed_episode(monkeypatch, algo="goal")
        algo_md = record["algorithm_metadata"]
        feasibility = algo_md.get("kinematics_feasibility")
        assert isinstance(feasibility, dict)
        assert "commands_evaluated" in feasibility
        assert "infeasible_native_count" in feasibility
        assert "projected_count" in feasibility

    def test_episode_record_has_ammv_feasibility(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Algorithm metadata must carry AMMV feasibility block."""
        record = self._run_stubbed_episode(monkeypatch, algo="goal")
        algo_md = record["algorithm_metadata"]
        ammv = algo_md.get("ammv_feasibility")
        assert isinstance(ammv, dict)
        assert ammv["schema_version"] == "ammv_feasibility.v1"
        assert ammv["proxy_kind"] == "internal_non_hardware"
        assert isinstance(ammv["feasible"], bool)

    def test_episode_record_has_scenario_params(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Scenario params must mirror observation mode/level."""
        record = self._run_stubbed_episode(monkeypatch, algo="goal")
        assert record["scenario_params"]["observation_mode"] == "goal_state"
        assert record["scenario_params"]["observation_level"] == "oracle_full_state"


# ---------------------------------------------------------------------------
# Error-path characterization
# ---------------------------------------------------------------------------


class TestErrorPathCharacterization:
    """Pin error behavior for bad configs and missing checkpoints."""

    def test_safety_wrapper_and_cbf_cannot_both_be_enabled(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Enabling both safety_wrapper and cbf_safety_filter must raise."""
        dummy_config = SimpleNamespace(
            sim_config=SimpleNamespace(
                max_sim_steps=600, time_per_step_in_secs=0.1, ped_radius=0.4
            ),
            robot_config=DifferentialDriveSettings(max_linear_speed=2.0),
        )

        monkeypatch.setattr(
            "robot_sf.benchmark.map_runner.map_runner_episode._build_env_config",
            lambda scenario, scenario_path: dummy_config,
        )

        policy, _ = _build_policy(
            "goal",
            {},
            robot_kinematics="differential_drive",
        )
        scenario = _dummy_scenario()
        with pytest.raises(
            ValueError, match="safety_wrapper and cbf_safety_filter cannot both be enabled"
        ):
            run_map_episode(
                scenario,
                seed=1,
                horizon=None,
                dt=0.1,
                record_forces=False,
                snqi_weights=None,
                snqi_baseline=None,
                algo="goal",
                scenario_path=Path("."),
                safety_wrapper={"enabled": True, "arm_key": "wrapper_on"},
                cbf_safety_filter={"enabled": True, "arm_key": "cbf_collision_cone_on"},
                policy_builder=lambda *a, **kw: (
                    policy,
                    _build_policy("goal", {}, robot_kinematics="differential_drive")[1],
                ),
            )

    def test_ppo_paper_profile_without_provenance_raises(self) -> None:
        """PPO paper profile without provenance must raise ValueError."""
        with pytest.raises(ValueError, match="PPO paper profile requested but gate failed"):
            _build_policy(
                "ppo",
                {"profile": "paper"},
                robot_kinematics="differential_drive",
            )


# ---------------------------------------------------------------------------
# Policy callable contract characterization
# ---------------------------------------------------------------------------


class TestPolicyCallableContract:
    """Pin the callable contract of policies returned by ``_build_policy``."""

    def test_goal_policy_returns_tuple_of_two_floats(self) -> None:
        """Goal policy callable must return (linear, angular) float tuple."""
        policy, _ = _build_policy(
            "goal",
            {},
            robot_kinematics="differential_drive",
        )
        obs = {
            "dt": 0.1,
            "robot": {
                "position": np.array([0.0, 0.0]),
                "velocity": np.array([0.0, 0.0]),
                "heading": np.array([0.0]),
                "radius": np.array([0.3]),
            },
            "goal": {"current": np.array([1.0, 0.0])},
            "pedestrians": {
                "positions": np.zeros((0, 2)),
                "velocities": np.zeros((0, 2)),
                "radius": np.zeros(0),
            },
        }
        result = policy(obs)
        assert isinstance(result, tuple)
        assert len(result) == 2
        assert all(isinstance(v, float) for v in result)

    def test_social_force_policy_returns_tuple_of_two_floats(self) -> None:
        """Social force policy callable must return (linear, angular) float tuple."""
        policy, _ = _build_policy(
            "social_force",
            {"max_speed": 1.0},
            robot_kinematics="differential_drive",
        )
        obs = {
            "dt": 0.1,
            "robot": {
                "position": np.array([0.0, 0.0]),
                "velocity": np.array([0.0, 0.0]),
                "heading": np.array([0.0]),
                "radius": np.array([0.3]),
            },
            "goal": {"current": np.array([1.0, 0.0])},
            "pedestrians": {
                "positions": np.zeros((0, 2)),
                "velocities": np.zeros((0, 2)),
                "radius": np.zeros(0),
            },
        }
        result = policy(obs)
        assert isinstance(result, tuple)
        assert len(result) == 2
        assert all(isinstance(v, float) for v in result)

    def test_sampling_policy_returns_tuple_of_two_floats(self) -> None:
        """Sampling policy callable must return (linear, angular) float tuple."""
        policy, _ = _build_policy(
            "socnav_sampling",
            {"max_speed": 1.0},
            robot_kinematics="differential_drive",
        )
        obs = {
            "dt": 0.1,
            "robot": {
                "position": np.array([0.0, 0.0]),
                "velocity": np.array([0.0, 0.0]),
                "heading": np.array([0.0]),
                "radius": np.array([0.3]),
            },
            "goal": {"current": np.array([1.0, 0.0])},
            "pedestrians": {
                "positions": np.zeros((0, 2)),
                "velocities": np.zeros((0, 2)),
                "radius": np.zeros(0),
            },
        }
        result = policy(obs)
        assert isinstance(result, tuple)
        assert len(result) == 2
        assert all(isinstance(v, float) for v in result)

    def test_goal_policy_no_pedestrians_deterministic(self) -> None:
        """Goal policy with no pedestrians must return deterministic output."""
        policy, _ = _build_policy(
            "goal",
            {},
            robot_kinematics="differential_drive",
        )
        obs = {
            "dt": 0.1,
            "robot": {
                "position": np.array([0.0, 0.0]),
                "velocity": np.array([0.0, 0.0]),
                "heading": np.array([0.0]),
                "radius": np.array([0.3]),
            },
            "goal": {"current": np.array([1.0, 0.0])},
            "pedestrians": {
                "positions": np.zeros((0, 2)),
                "velocities": np.zeros((0, 2)),
                "radius": np.zeros(0),
            },
        }
        r1 = policy(obs)
        r2 = policy(obs)
        assert r1 == r2

    def test_goal_policy_linear_velocity_bounded(self) -> None:
        """Goal policy linear velocity must be bounded by max_speed."""
        policy, _ = _build_policy(
            "goal",
            {"max_speed": 0.5},
            robot_kinematics="differential_drive",
        )
        obs = {
            "dt": 0.1,
            "robot": {
                "position": np.array([0.0, 0.0]),
                "velocity": np.array([0.0, 0.0]),
                "heading": np.array([0.0]),
                "radius": np.array([0.3]),
            },
            "goal": {"current": np.array([100.0, 0.0])},
            "pedestrians": {
                "positions": np.zeros((0, 2)),
                "velocities": np.zeros((0, 2)),
                "radius": np.zeros(0),
            },
        }
        linear, _angular = policy(obs)
        assert abs(linear) <= 0.5 + 1e-6


# ---------------------------------------------------------------------------
# Multi-planner metadata key stability
# ---------------------------------------------------------------------------


class TestMultiPlannerMetadataKeyStability:
    """Pin that all planners return the same required metadata keys."""

    REQUIRED_META_KEYS = {
        "algorithm",
        "status",
        "config",
        "config_hash",
        "canonical_algorithm",
        "baseline_category",
        "observation_spec",
        "observation_level",
        "planner_kinematics",
        "planner_contract",
        "kinematics_feasibility",
    }

    @pytest.mark.parametrize(
        "algo,algo_config",
        [
            ("goal", {}),
            ("social_force", {"max_speed": 1.0}),
            ("socnav_sampling", {"max_speed": 1.0}),
        ],
    )
    def test_required_metadata_keys_present(self, algo: str, algo_config: dict[str, Any]) -> None:
        """All planners must return the required metadata keys."""
        _, meta = _build_policy(
            algo,
            algo_config,
            robot_kinematics="differential_drive",
        )
        # kinematics_feasibility is only finalized at episode level,
        # so verify it exists but with raw keys
        if "kinematics_feasibility" in meta:
            kf = meta["kinematics_feasibility"]
            assert isinstance(kf, dict)
            assert "commands_evaluated" in kf
        remaining_keys = self.REQUIRED_META_KEYS - {"kinematics_feasibility"}
        assert remaining_keys.issubset(meta.keys()), (
            f"Missing keys for {algo}: {remaining_keys - meta.keys()}"
        )
