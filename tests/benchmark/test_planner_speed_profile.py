"""Release speed profiles through the normal map episode reset."""

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import yaml

from robot_sf.benchmark.map_runner import map_runner
from robot_sf.training.scenario_loader import load_scenarios

RELEASE = Path(
    "configs/benchmarks/paper_experiment_matrix_v2_h600_s30_benchmark_data_v0_0_8_candidate_authored.yaml"
)
SCENARIOS = Path("configs/scenarios/classic_interactions_francis2023_release_0_0_8_v1.yaml")


@pytest.mark.parametrize(
    ("arm", "fields"),
    [
        ("goal", {"max_speed": 1.0}),
        ("risk_dwa", {"max_linear_speed": 1.2}),
        ("predictive_mppi", {"max_linear_speed": 1.5}),
        ("prediction_planner", {"max_linear_speed": 1.6}),
        ("guarded_ppo", {"v_max": 2.0, "fallback_risk_dwa.max_linear_speed": 0.9}),
        ("ppo", {"v_max": 2.0}),
        ("sacadrl", {"max_linear_speed": 2.0, "sacadrl_pref_speed": 1.0}),
        ("social_force", {"max_linear_speed": 2.0, "social_force_desired_speed": 1.0}),
        ("orca", {"max_linear_speed": 2.0}),
        ("socnav_sampling", {"max_linear_speed": 2.0}),
        ("scenario_adaptive_hybrid_orca_v2_bottleneck_yield_v4", {"max_linear_speed": 1.15}),
        ("scenario_adaptive_hybrid_orca_v2_collision_guard_v4", {"max_linear_speed": 1.15}),
        ("hybrid_rule_v4_fast_progress_static_escape", {"max_linear_speed": 2.0}),
        ("hybrid_rule_v4_fast_progress_static_escape_continuous", {"max_linear_speed": 2.0}),
    ],
)
@pytest.mark.parametrize("profile", ["plant_bound", "legacy_planner_caps"])
def test_release_profile_after_reset(monkeypatch, arm, fields, profile):
    """The builder uses live caps or the original resolved release settings."""
    scenario_id = "francis2023_leave_group"
    scenario = dict(next(s for s in load_scenarios(SCENARIOS) if s["name"] == scenario_id))
    scenario["planner_speed_profile"] = profile
    scenario["robot_config"] = {"max_linear_speed": 1.67}
    spec = next(p for p in yaml.safe_load(RELEASE.read_text())["planners"] if p["key"] == arm)
    make_env = map_runner.make_robot_env
    reset_caps = []
    built = []
    cached_metadata = {}

    def make_with_reset_cap(*args, **kwargs):
        env = make_env(*args, **kwargs)
        reset = env.reset

        def reset_with_cap(*args, **kwargs):
            result = reset(*args, **kwargs)
            assert env.simulator is not None
            env.simulator.robots[0].config.max_linear_speed = 1.53
            reset_caps.append(1.53)
            return result

        monkeypatch.setattr(env, "reset", reset_with_cap)
        return env

    def builder(algo, config, **kwargs):
        assert reset_caps == [1.53]
        built.append(config)
        policy, metadata = map_runner.build_map_policy("goal", {}, **kwargs)
        cached_metadata.update(metadata)
        return policy, cached_metadata

    monkeypatch.setattr(map_runner, "make_robot_env", make_with_reset_cap)
    row = map_runner._run_map_episode(
        scenario,
        seed=1001,
        horizon=1,
        dt=0.1,
        record_forces=False,
        snqi_weights=None,
        snqi_baseline=None,
        algo=spec["algo"],
        algo_config_path=spec.get("algo_config"),
        scenario_path=SCENARIOS.resolve(),
        policy_builder=builder,
    )
    assert len(built) == 1
    assert "planner_speed_profile" not in cached_metadata
    assert row["algorithm_metadata"]["planner_speed_profile"] == {
        "name": profile,
        "plant_cap_m_s": 1.53,
    }
    actual = built[0]
    if profile == "legacy_planner_caps":
        if arm == "goal":
            actual = {"max_speed": 1.0, **actual}
        if arm == "social_force":
            actual = {"social_force_desired_speed": 1.0, **actual}
    for field, legacy_value in fields.items():
        value: Any = actual
        for part in field.split("."):
            value = value[part]
        assert value == (1.53 if profile == "plant_bound" else legacy_value)


@pytest.mark.parametrize("bad_cap", [None, 0, float("inf"), True])
def test_missing_or_invalid_live_cap_refuses_before_planner_construction(monkeypatch, bad_cap):
    """An incomplete reset cannot silently select an inherited cap."""
    scenario = dict(load_scenarios(SCENARIOS)[0])
    scenario["planner_speed_profile"] = "plant_bound"
    make_env = map_runner.make_robot_env

    def make_without_cap(*args, **kwargs):
        env = make_env(*args, **kwargs)
        reset = env.reset

        def reset_without_cap(*args, **kwargs):
            result = reset(*args, **kwargs)
            assert env.simulator is not None
            env.simulator.robots[0].config = SimpleNamespace(max_linear_speed=bad_cap)
            return result

        monkeypatch.setattr(env, "reset", reset_without_cap)
        return env

    def builder(*args, **kwargs):
        pytest.fail("Planner construction preceded forward speed cap validation")

    monkeypatch.setattr(map_runner, "make_robot_env", make_without_cap)
    with pytest.raises(ValueError, match="plant forward speed cap"):
        map_runner._run_map_episode(
            scenario,
            seed=1001,
            horizon=1,
            dt=0.1,
            record_forces=False,
            snqi_weights=None,
            snqi_baseline=None,
            algo="goal",
            scenario_path=SCENARIOS.resolve(),
            policy_builder=builder,
        )
