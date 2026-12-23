"""Backward driving at run time for the ten release planners.

In the study only ORCA and social force may drive backward. The other eight weigh no backward move,
ask for none and make none. Both states of each planner still work, through the settings listed in
docs/benchmark_planner_family_coverage.md, "Backward driving in the 0.2.0 comparison". Each run starts at
rest with the goal behind.
"""

from __future__ import annotations

import numpy as np
import pytest

from robot_sf.benchmark.backward_driving import apply_state, parse_backward_driving, state_for
from robot_sf.planner.hybrid_rule_local_planner import HybridRuleLocalPlannerAdapter
from robot_sf.planner.predictive_cem import PredictiveCEMAdapter
from robot_sf.planner.risk_dwa import RiskDWAPlannerAdapter
from robot_sf.planner.socnav_prediction import PredictionPlannerAdapter
from tests.planner import test_release_planner_inputs as inputs

CAP = 0.5
BACKWARD = {
    "orca",
    "social_force",
}  # the study's table, configs/benchmarks/backward_driving_v0_2_0.yaml
BEHIND = np.array([-1.0, 0.0])


def _drive(key: str, *, backward: bool | None) -> dict[str, list[float]]:
    """Drive 20 steps in an empty room and return the asked and the realised motion.

    ``backward`` forces a state; ``None`` leaves the one of the reference campaign.
    """
    scene = inputs._scenario("classic_doorway_medium", 1001)
    if backward is None:
        table = parse_backward_driving(
            inputs.RELEASE["backward_driving"], read=lambda name: (inputs.ROOT / name).read_text()
        )
        scene = apply_state(scene, state_for(table, key))
    algo, config = inputs._resolve(key, scene, 1001)
    config = dict(config)
    if backward is None:
        pass
    elif key == "orca":
        config["orca_velocity_conversion"] = "reverse_capable" if backward else "forward_only"
    elif key in (inputs.HYBRID, inputs.CONTINUOUS):
        config["v4_reverse_candidates_enabled"] = backward
    else:
        scene["robot_config"]["limited_reverse"] = backward
    env, _ = inputs._environment(scene, {}, 1001)
    try:
        passage, obs, _, _ = inputs._passage(env, 8.0, 0, 0, 0, speed=0, people=False)
        robot = inputs.DifferentialDriveRobot(env.simulator.robots[0].config)
        start = np.array([18.0, 18.0])
        robot.reset_state((tuple(start), 0.0))
        passage.simulator.robots = [robot]
        if key == "socnav_sampling":
            # Forward samples win ties, so a wall 0.15 m ahead must block them.
            x = float(start[0]) + inputs.R + 0.15
            passage.map_def.obstacles.append(((x, 14.0), (x, 22.0)))
        # Beyond 1.2 m the CEM forces its forward escape command.
        distance = 0.8 if key == "predictive_cem" else 3.0
        obs.update(
            goal_current=start + distance * BEHIND,
            goal_next_valid=np.zeros(1),
            goal_next=np.zeros(2),
        )
        fn = inputs._policy(algo, config, scene, passage, 1001)
        motion = {"asked": [], "driven": [], "turned": []}
        with inputs.plant_reverse_binding(robot.config):
            for _ in range(20):
                obs = inputs._observe(passage, robot, obs)
                command = fn(obs)
                motion["asked"].append(float(command[0]))
                action = inputs.loop._policy_command_to_env_action(
                    env=passage, config=env.config, command=command
                )
                robot.apply_action(robot.parse_action(action), inputs.DT)
                motion["driven"].append(robot.current_speed[0])
                motion["turned"].append(robot.current_speed[1])
        return motion
    finally:
        env.close()


@pytest.mark.parametrize("key", inputs.PLANNERS)
def test_backward_driving_can_be_switched(key):
    """On gives backward motion within the plant's cap, off gives none."""
    assert min(_drive(key, backward=False)["driven"]) >= -1e-9
    slowest = min(_drive(key, backward=True)["driven"])
    if key in ("goal", "sacadrl"):
        assert slowest >= -1e-9  # These two have no backward command.
    else:
        assert -CAP - 1e-9 <= slowest < -0.01


@pytest.fixture
def weighed(monkeypatch):
    """Record forward speed and turn of every move that a planner puts into its scoring."""
    moves: list[tuple[float, float]] = []

    def spy(owner, name, read):
        original = getattr(owner, name)

        def record(*args, **kwargs):
            moves.extend(map(tuple, np.reshape(read(args, kwargs), (-1, 2)).tolist()))
            return original(*args, **kwargs)

        monkeypatch.setattr(owner, name, record)

    # The sampling planner steers towards a heading; its turn is the way to that heading.
    spy(inputs.sampling, "_rollout", lambda a, k: (a[4], a[3] - a[1]))
    spy(RiskDWAPlannerAdapter, "_rollout_score", lambda a, k: k["command"])
    spy(PredictionPlannerAdapter, "_score_action", lambda a, k: (k["v"], k["w"]))
    spy(PredictionPlannerAdapter, "_score_action_sequence", lambda a, k: k["sequence"])
    spy(PredictiveCEMAdapter, "_sequence_rollout", lambda a, k: a[1])
    spy(PredictiveCEMAdapter, "_batch_sequence_rollout", lambda a, k: a[1])
    spy(
        HybridRuleLocalPlannerAdapter,
        "_evaluate_candidate",
        lambda a, k: (k["candidate"].linear, k["candidate"].angular),
    )
    return moves


WEIGHING = {
    "socnav_sampling",
    "risk_dwa",
    "prediction_planner",
    "predictive_cem",
    inputs.HYBRID,
    inputs.CONTINUOUS,
}


@pytest.mark.parametrize("key", inputs.PLANNERS)
def test_only_the_named_planners_of_the_study_drive_backward(key, weighed):
    """The others weigh, ask for and drive no backward move; all can turn on the spot."""
    motion = _drive(key, backward=None)
    if key in BACKWARD:
        assert -CAP - 1e-9 <= min(motion["driven"]) < -0.01
        return
    assert min(motion["asked"]) >= 0.0
    assert min(motion["driven"]) >= 0.0
    assert bool(weighed) == (key in WEIGHING)
    if weighed:
        assert min(v for v, _ in weighed) >= 0.0
        assert any(v == 0.0 and abs(w) > 0.1 for v, w in weighed)
    # The CEM stands still when the goal lies behind (docs/analysis/planner_input_checks.md,
    # "Goal beside a standing robot"); every other planner turns.
    assert (max(map(abs, motion["turned"])) > 0.1) == (key != "predictive_cem")
