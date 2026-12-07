"""One reverse switch: the bound plant decides what every projection admits (issue #10675)."""

from __future__ import annotations

import copy
import hashlib
from pathlib import Path
from types import SimpleNamespace

import pytest

from robot_sf.benchmark.map_runner_policies.map_runner_policy_common import build_adapter_policy
from robot_sf.planner.classic_planner_adapter import PlannerActionAdapter
from robot_sf.robot.differential_drive import DifferentialDriveRobot, DifferentialDriveSettings
from robot_sf.robot.reverse_drive import plant_reverse_binding, plant_reverse_cap
from robot_sf.training.scenario_loader import _differential_robot_settings, load_scenarios

REPO = Path(__file__).resolve().parents[2]
FOUNDATION_REVERSE = (
    REPO / "configs/scenarios/classic_interactions_francis2023_foundation_reverse_v1.yaml"
)
LEGACY_RELEASE = REPO / "configs/scenarios/classic_interactions_francis2023_release_0_0_8_v1.yaml"
HYBRID_V4 = (
    REPO / "configs/policy_search/candidates/"
    "hybrid_rule_v4_fast_progress_static_escape_s30_h600_release_0_0_8_frozen.yaml"
)


class _ReverseCommandAdapter:
    """Planner stub that always asks for full-speed reverse."""

    def plan(self, obs):
        del obs
        return -3.0, 0.0


def _static_policy(algo_config: dict | None = None):
    """Build a map-runner adapter policy whose projection never sees the plant at bind time."""
    policy, _ = build_adapter_policy(
        algo_key="orca",
        algo_config=dict(algo_config or {}),
        meta={},
        adapter=_ReverseCommandAdapter(),
        adapter_name="_ReverseCommandAdapter",
        robot_kinematics="differential_drive",
        normalized_robot_command_mode=None,
    )
    return policy


def _profile_drive(path: Path, name: str = "francis2023_narrow_hallway"):
    scenario = {s["name"]: s for s in load_scenarios(path)}[name]
    return _differential_robot_settings(scenario.get("robot_config") or {})


def _drive_plant(drive: DifferentialDriveSettings, command, steps: int = 30) -> list[float]:
    robot = DifferentialDriveRobot(drive)
    adapter = PlannerActionAdapter(robot, robot.action_space, 0.1)
    speeds = []
    for _ in range(steps):
        robot.apply_action(adapter.from_velocity_command(command), 0.1)
        speeds.append(float(robot.current_speed[0]))
    return speeds


def test_negative_command_reaches_plant_through_the_single_switch_and_is_capped():
    """The 0.2.0 profile alone lets a projected reverse command reach the plant at 1.67 m/s."""
    drive = _profile_drive(FOUNDATION_REVERSE)
    assert drive.limited_reverse is True
    assert drive.max_reverse_speed == pytest.approx(1.67)
    assert drive.max_reverse_speed == pytest.approx(drive.max_linear_speed)
    policy = _static_policy()  # algo config carries no reverse selector at all
    with plant_reverse_binding(drive) as cap:
        assert cap == pytest.approx(1.67)
        command = policy({})
    assert command == pytest.approx((-1.67, 0.0))
    speeds = _drive_plant(drive, command)
    assert min(speeds) == pytest.approx(-1.67)
    assert speeds[-1] == pytest.approx(-1.67)


def test_every_foundation_scenario_has_reverse_cap_equal_to_forward_cap():
    for scenario in load_scenarios(FOUNDATION_REVERSE):
        drive = _differential_robot_settings(scenario.get("robot_config") or {})
        assert plant_reverse_cap(drive) == pytest.approx(drive.max_linear_speed), scenario["name"]


def test_legacy_profile_still_clips_reverse_even_if_algo_config_asks_for_it():
    drive = _profile_drive(LEGACY_RELEASE)
    assert plant_reverse_cap(drive) == 0.0
    for algo_config in ({}, {"allow_backwards": True}, {"limited_reverse": True}):
        with plant_reverse_binding(drive):
            assert _static_policy(algo_config)({}) == (0.0, 0.0)
    assert min(_drive_plant(drive, (-3.0, 0.0))) == 0.0


def test_allow_backwards_is_a_deprecated_alias_for_reverse_at_the_forward_cap():
    drive = _differential_robot_settings({"max_linear_speed": 1.67, "allow_backwards": True})
    assert drive.limited_reverse is True
    assert drive.max_reverse_speed == pytest.approx(1.67)
    assert plant_reverse_cap(drive) == pytest.approx(1.67)
    with plant_reverse_binding(drive):
        assert _static_policy()({}) == pytest.approx((-1.67, 0.0))


def test_programmatic_allow_backwards_plant_binds_the_projection_too():
    drive = DifferentialDriveSettings(max_linear_speed=1.2, allow_backwards=True)
    with plant_reverse_binding(drive):
        assert _static_policy()({}) == pytest.approx((-1.2, 0.0))


@pytest.mark.parametrize(
    "overrides",
    [
        {"allow_backwards": True, "limited_reverse": False},
        {"allow_backwards": False, "limited_reverse": True},
        {"allow_backwards": True, "limited_reverse": True, "max_reverse_speed": 0.5},
        {"max_linear_speed": 1.67, "allow_backwards": True, "max_reverse_speed": 1.0},
    ],
)
def test_contradictory_reverse_selectors_fail_closed(overrides):
    with pytest.raises(ValueError, match="contradictory reverse settings"):
        _differential_robot_settings(overrides)


def test_contradictory_programmatic_plant_fails_closed_at_binding():
    drive = DifferentialDriveSettings(
        max_linear_speed=1.67, allow_backwards=True, limited_reverse=True, max_reverse_speed=0.5
    )
    with pytest.raises(ValueError, match="contradictory reverse settings"):
        plant_reverse_cap(drive)


def test_consistent_explicit_pair_is_accepted():
    drive = _differential_robot_settings(
        {
            "max_linear_speed": 1.67,
            "allow_backwards": True,
            "limited_reverse": True,
            "max_reverse_speed": 1.67,
        }
    )
    assert plant_reverse_cap(drive) == pytest.approx(1.67)


# Pinned on origin/main f1c4d30d6 before this change: 300 post-step plant states
# (x, y, heading, v, omega) of hybrid v4 on the legacy 0.0.8 release input. The
# smoke probe saw this planner reverse from step 227 here once reverse was enabled.
LEGACY_STATE_DIGEST = "ad1d864991154d4414f43d79245826a55d9ac1da97d2bca89470a5c616cf8092"


@pytest.mark.slow
def test_legacy_0_0_8_profile_replays_byte_for_byte(tmp_path, monkeypatch):
    import robot_sf.sim.simulator as simulator_module
    from robot_sf.benchmark.map_runner.map_runner import run_map_batch

    states: list[str] = []
    original = simulator_module.Simulator.step_once

    def _record(self, actions, *args, **kwargs):
        out = original(self, actions, *args, **kwargs)
        (x, y), theta = self.robots[0].pose
        v, w = self.robots[0].current_speed
        states.append(f"{x:.12e},{y:.12e},{theta:.12e},{v:.12e},{w:.12e}")
        return out

    monkeypatch.setattr(simulator_module.Simulator, "step_once", _record)
    monkeypatch.chdir(REPO)
    scenario = copy.deepcopy(
        {s["name"]: s for s in load_scenarios(LEGACY_RELEASE)}["francis2023_narrow_hallway"]
    )
    scenario["seeds"] = [1005]
    run_map_batch(
        [scenario],
        tmp_path / "episodes.jsonl",
        "robot_sf/benchmark/schemas/episode.schema.v1.json",
        scenario_path=str(LEGACY_RELEASE.relative_to(REPO)),
        horizon=300,
        dt=0.1,
        algo="hybrid_rule_local_planner",
        algo_config_path=str(HYBRID_V4.relative_to(REPO)),
        benchmark_profile="experimental",
        socnav_missing_prereq_policy="fail-fast",
        workers=1,
        resume=False,
    )
    assert len(states) == 300
    assert hashlib.sha256("\n".join(states).encode()).hexdigest() == LEGACY_STATE_DIGEST
    assert all(float(row.split(",")[3]) >= 0.0 for row in states)


def test_policy_bind_reads_the_plant_not_the_limited_reverse_flag():
    """The bind-time path agrees with the episode binding for an allow_backwards plant."""
    from tests.planner.test_limited_reverse import _env

    adapter = SimpleNamespace(plan=lambda obs: (-3.0, 0.0), bind_env=lambda env: None)
    policy, _ = build_adapter_policy(
        algo_key="orca",
        algo_config={},
        meta={},
        adapter=adapter,
        adapter_name="stub",
        robot_kinematics="differential_drive",
        normalized_robot_command_mode=None,
    )
    policy._planner_bind_env(
        _env(DifferentialDriveSettings(max_linear_speed=1.5, allow_backwards=True))
    )
    assert policy._kinematics_model.project((-3.0, 0.0)) == pytest.approx((-1.5, 0.0))
