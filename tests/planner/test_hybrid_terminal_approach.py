"""Both derived v4 candidates must keep aiming at the sampled final waypoint."""

import logging
from dataclasses import replace
from math import dist
from pathlib import Path

import numpy as np
import pytest

from robot_sf.benchmark.camera_ready._config import (
    _load_campaign_scenarios,
    _scenario_with_kinematics,
    load_campaign_config,
)
from robot_sf.benchmark.camera_ready._config_types import SeedPolicy
from robot_sf.benchmark.map_runner import map_runner
from robot_sf.benchmark.map_runner_policies.map_runner_policy_resolution import (
    resolve_episode_policy_runtime,
)
from robot_sf.planner.hybrid_rule_local_planner import (
    HybridRuleLocalPlannerAdapter,
    build_hybrid_rule_local_planner_config,
)
from tests.planner.test_hybrid_rule_local_planner import _bind_continuous_static_env, _obs

_ROOT = Path(__file__).resolve().parents[2]
_MAIN = (
    _ROOT / "configs/benchmarks/paper_experiment_matrix_v2_h600_s30_benchmark_data_v0_2_0_main.yaml"
)
_HALL = "francis2023_narrow_hallway_scaled_v1"
_FOLLOW = "francis2023_following_human"
_LOG = logging.getLogger(__name__)


@pytest.fixture(scope="module")
def campaign():
    """Use the main plant, perception and scheduled horizons with development starts."""
    cfg = replace(
        load_campaign_config(_MAIN),
        seed_policy=SeedPolicy(mode="fixed-list", seeds=(1002, 1003, 1011)),
    )
    return cfg, {s["name"]: s for s in _load_campaign_scenarios(cfg)}


@pytest.fixture(params=["", "_continuous"], ids=["plain", "continuous"])
def candidate(campaign, request):
    cfg, _ = campaign
    key = f"hybrid_rule_v4_fast_progress_static_escape{request.param}"
    return next(p for p in cfg.planners if p.key == key)


@pytest.fixture
def planner(candidate, campaign):
    _, scenes = campaign
    _, config = resolve_episode_policy_runtime(
        default_algo=candidate.algo,
        algo_config_path=str(candidate.algo_config_path),
        scenario=scenes[_HALL],
        seed=1003,
        config_root=_ROOT,
    )
    return HybridRuleLocalPlannerAdapter(build_hybrid_rule_local_planner_config(config))


@pytest.mark.parametrize(
    ("valid", "successor", "target"),
    [
        (False, (0, 0), (2.7, 2)),
        (True, (0, 0), (0, 0)),
        (True, (2.7, 3), (2.7, 3)),
    ],
    ids=["absent", "origin", "bend"],
)
def test_successor_selection(planner, valid, successor, target):
    """Only validity distinguishes an absent successor from one at the origin."""
    obs = _obs(robot=(2, 2), goal=(2.7, 2))
    obs["goal"].update(next=np.array(successor), next_valid=np.array([valid]))
    assert planner._extract_state(obs)["goal"] == pytest.approx(target)
    obs["robot"]["position"][0] = 1.7
    assert planner._extract_state(obs)["goal"] == pytest.approx((2.7, 2))


@pytest.mark.parametrize("blocker", ["person", "wall"])
def test_blocked_terminal_approach(planner, blocker):
    """Do not force a forward command through a nearby person or wall."""
    wall = np.array([[2.36, 1, 2.36, 3]]) if blocker == "wall" else None
    _bind_continuous_static_env(planner, obstacle_segments=wall)
    people = [(2.6, 2)] if blocker == "person" else []
    obs = _obs(robot=(2, 2), goal=(2.7, 2), ped_positions=people)
    obs["goal"].update(next=np.zeros(2), next_valid=np.zeros(1))
    linear, _ = planner.plan(obs)
    assert linear <= 0
    assert planner._extract_state(obs)["goal"] == pytest.approx((2.7, 2))


@pytest.mark.slow
@pytest.mark.parametrize(
    ("scene", "seed", "goal_x"),
    [(_HALL, 1003, 26.491), (_FOLLOW, 1002, 36.387), (_HALL, 1011, 26.015)],
    ids=["hall-deep", "following-deep", "hall-shallow"],
)
def test_free_terminal_approach(campaign, candidate, scene, seed, goal_x, monkeypatch):
    """Replay the actual runner and check its chosen target against the navigator."""
    cfg, scenes = campaign
    scenario = _scenario_with_kinematics(
        scenes[scene],
        kinematics="differential_drive",
        holonomic_command_mode=cfg.holonomic_command_mode,
    )
    scenario["map_file"] = str(Path(scenario["map_file"]).resolve())
    bind = HybridRuleLocalPlannerAdapter.bind_env
    plan = HybridRuleLocalPlannerAdapter.plan
    terminal = {}
    steps = []
    env = None

    def capture_env(self, bound):
        nonlocal env
        env = bound
        bind(self, bound)

    def capture_plan(self, observation):
        command = plan(self, observation)
        if env.simulator.next_goal_pos[0] is None:
            goal = self._socnav_fields(observation)[1]
            target = self._extract_state(observation)["goal"]
            decision = self.last_decision()
            terminal[len(steps)] = (env.simulator.goal_pos[0], goal, target, decision)
        steps.append(command)
        return command

    monkeypatch.setattr(HybridRuleLocalPlannerAdapter, "bind_env", capture_env)
    monkeypatch.setattr(HybridRuleLocalPlannerAdapter, "plan", capture_plan)
    row = map_runner._run_map_episode(
        scenario,
        seed,
        horizon=scenario["simulation_config"]["max_episode_steps"],
        dt=cfg.dt,
        record_forces=cfg.record_forces,
        snqi_weights=None,
        snqi_baseline=None,
        algo=candidate.algo,
        algo_config_path=str(candidate.algo_config_path),
        scenario_path=cfg.scenario_matrix_path,
        record_simulation_step_trace=True,
    )
    trace = row["algorithm_metadata"]["simulation_step_trace"]["steps"]
    assert terminal and len(steps) == len(trace)
    actual = next(iter(terminal.values()))[0]
    assert actual[0] == pytest.approx(goal_x, abs=0.001)
    for index, (waypoint, goal, target, decision) in terminal.items():
        _LOG.debug(
            "step=%s goal=%s selected=%s rejected=%s terms=%s pose=%s",
            index,
            goal,
            target,
            decision["rejection_counts"],
            decision["selected_terms"],
            trace[index]["robot"],
        )
        assert waypoint == actual
        assert target == pytest.approx(actual)
    for _, goal, _, _ in terminal.values():
        assert "next_valid" in goal, "runner omitted successor validity"
        assert goal["next_valid"].tolist() == [0]
        assert env.observation_space["goal_next_valid"].contains(goal["next_valid"])
    assert row["termination_reason"] == "success"
    assert not row["outcome"]["collision_event"]
    entry = next(t for t in trace if dist(t["robot"]["position"], actual) <= 0.80)
    assert trace[-1]["time_s"] - entry["time_s"] <= 5.0
