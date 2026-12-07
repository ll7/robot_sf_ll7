"""Acceptance of the opt-in wall-point exponential wall laws against published data.

Each case names its published reference in ``scripts/validation/wall_law_acceptance.py``.
The released law runs the same cases as a control: it must show the stand-off
that the new laws remove, so a case that cannot tell old and new apart fails.
Only development seeds are used. The robot is absent, except held still in the
last test, which measures its share.
"""

import random
from pathlib import Path

import numpy as np
import pytest

from robot_sf.sim.simulator import init_simulators
from robot_sf.training.scenario_loader import build_robot_config_from_scenario, load_scenarios
from scripts.validation.wall_law_acceptance import (
    SEYFRIED_2009_SPECIFIC_FLOW,
    check_dev_seed,
    corner_case,
    corridor_case,
    door_case,
    flow_case,
)

NEW_LAWS = ["wall_point_exponential_v4", "wall_point_exponential_v4_body_edge"]
RELEASED = "legacy_shifted_gradient_v1"
SEEDS = range(1001, 1011)
WALKING_DRIVE_M_S2 = 1.3 / 0.5  # desired speed over relaxation time


def test_only_development_seeds_are_accepted():
    """Every seed outside the development ranges is refused before any simulation starts."""
    assert check_dev_seed(1001) == 1001
    assert check_dev_seed(4600) == 4600
    for seed in (0, 1000, 1201, 4000, 4601):
        with pytest.raises(ValueError, match="development seed"):
            check_dev_seed(seed)


@pytest.mark.parametrize("law", NEW_LAWS)
@pytest.mark.parametrize("width", [0.8, 0.9, 1.0])
def test_one_walker_passes_a_single_door(law, width):
    """One walker passes a 0.8-1.0 m door, slowing by at most 0.24 m/s, without wall contact.

    People pass apertures down to 0.9 shoulder widths and slow by about
    0.12-0.16 m/s at 1.3-2.1 shoulder widths (Wilmut et al. 2015, Fig. 3); the
    bound is the upper value plus half. The released law stops every walker
    more than 1.5 m in front of the same door.
    """
    rows = [door_case(law, width, seed) for seed in SEEDS]
    assert all(row["passed"] for row in rows)
    assert max(row["speed_dip_m_s"] for row in rows) <= 0.24
    assert min(row["min_clearance_m"] for row in rows) > 0.0
    assert max(row["wall_brake_max_m_s2"] for row in rows) < 0.5 * WALKING_DRIVE_M_S2

    control = [door_case(RELEASED, width, seed) for seed in SEEDS]
    assert not any(row["passed"] for row in control)
    assert min(row["stop_before_door_m"] for row in control) > 1.5


@pytest.mark.parametrize("law", NEW_LAWS)
def test_bottleneck_flow_is_near_the_measured_flow(law):
    """Sixty walkers pass a 1.0 m bottleneck at 70-120 % of the measured specific flow.

    Seyfried et al. (2009, Table 2) measured 1.90 persons/(m s) at 1.0 m. The
    released law lets under a third of the people through at all.
    """
    published = SEYFRIED_2009_SPECIFIC_FLOW[1.0]
    rows = [flow_case(law, 1.0, seed) for seed in (4001, 4002)]
    assert all(row["crossed"] == 60 for row in rows)
    flow = float(np.mean([row["specific_flow_persons_m_s"] for row in rows]))
    assert 0.70 * published <= flow <= 1.2 * published
    assert max(row["deepest_wall_overlap_m"] for row in rows) <= 0.02

    control = flow_case(RELEASED, 1.0, 4001)
    assert control["crossed"] < 20


@pytest.mark.parametrize("law", NEW_LAWS)
def test_corridor_walker_keeps_a_small_wall_distance_and_its_line(law):
    """A walker brushing a wall moves a few decimetres off it; one a metre away keeps its line.

    The released law pushes both walkers to the middle of a 5 m corridor.
    """
    close = corridor_case(law, 0.05)
    assert close["reached_end"]
    assert 0.25 <= close["end_clearance_m"] <= 0.70
    assert abs(corridor_case(law, 1.0)["lateral_shift_m"]) < 0.02

    control = corridor_case(RELEASED, 1.0)
    assert control["lateral_shift_m"] > 1.0


@pytest.mark.parametrize("law", NEW_LAWS)
def test_corner_is_rounded_without_stopping_or_oscillating(law):
    """A walker rounds a block corner at more than half its speed with at most one turn reversal."""
    rows = [corner_case(law, seed) for seed in SEEDS]
    assert all(row["rounded"] for row in rows)
    assert min(row["min_speed_m_s"] for row in rows) > 0.65
    assert min(row["min_clearance_m"] for row in rows) > 0.0
    assert max(row["turn_reversals"] for row in rows) <= 1

    assert not any(corner_case(RELEASED, seed)["rounded"] for seed in SEEDS)


@pytest.mark.parametrize("law", NEW_LAWS)
def test_robot_held_still_adds_its_own_share_only_near_the_robot(law):
    """With the robot held still behind the door, the wall share is unchanged and stays small.

    The robot's push is measured separately: it acts only inside its activation
    distance and does not stop a walker whose path passes 2.5 m beside it.
    """
    alone = [door_case(law, 1.0, seed) for seed in SEEDS]
    beside = [door_case(law, 1.0, seed, robot_xy=(13.0, 2.5)) for seed in SEEDS]
    assert all(row["passed"] for row in beside)
    assert [row["wall_brake_max_m_s2"] for row in beside] == pytest.approx(
        [row["wall_brake_max_m_s2"] for row in alone]
    )
    assert all(row["robot_brake_max_m_s2"] == 0.0 for row in alone)
    assert 0.0 < max(row["robot_brake_max_m_s2"] for row in beside) < 0.5

    # Under the released law the walker stalls before the robot can act on it at all.
    control = [door_case(RELEASED, 1.0, seed, robot_xy=(13.0, 2.5)) for seed in SEEDS]
    assert not any(row["passed"] for row in control)
    assert all(row["robot_brake_max_m_s2"] == 0.0 for row in control)


SLICE = Path("configs/scenarios/francis2023_narrow_doorway_three_width_release_0_0_8_v1.yaml")
SLICE_DOOR_FACE_X = 16.0


def _slice_walker(name: str, law: str, *, robot_push: bool) -> dict[str, float]:
    """Run one doorway-slice scenario in the benchmark simulator with the robot held still."""
    seed = check_dev_seed(1001)
    random.seed(seed)
    np.random.seed(seed)
    scenario = dict(next(s for s in load_scenarios(SLICE) if s["name"] == name))
    scenario.setdefault("simulation_config", {}).update(
        {"route_spawn_seed": seed, "archetype_seed": seed, "response_law_seed": seed}
    )
    config = build_robot_config_from_scenario(scenario, scenario_path=SLICE.resolve())
    config.sim_config.pedestrian_seed = seed
    config.sim_config.desired_speed_seed = seed
    config.sim_config.obstacle_force_law = law
    config.sim_config.prf_config.is_active = robot_push
    definition = next(iter(config.map_pool.map_defs.values()))
    simulator = init_simulators(config, definition, num_robots=1, random_start_pos=False)[0]
    robot = np.asarray(simulator.robot_pos[0], dtype=float)[:2]
    xs, robot_distance = [], np.inf
    for _ in range(400):
        simulator.step_once([(0.0, 0.0)])
        position = np.asarray(simulator.ped_pos, dtype=float)[0]
        xs.append(float(position[0]))
        robot_distance = min(robot_distance, float(np.hypot(*(position - robot))))
    return {"min_x": min(xs), "end_x": xs[-1], "min_robot_distance": robot_distance}


@pytest.mark.parametrize("law", NEW_LAWS)
@pytest.mark.parametrize(
    ("name", "released_stop_m"),
    [
        ("francis2023_narrow_doorway_width_2p20", 2.25),
        ("francis2023_narrow_doorway_width_2p80", 1.97),
    ],
)
def test_benchmark_doorway_walker_passes_with_the_robot_held_still(law, name, released_stop_m):
    """In the benchmark simulator the walker passes the 2.2 m and 2.8 m doors.

    The released law stops the walker 2.25 m and 1.97 m in front of the door
    (issue #10074), with the robot's push on or off: the robot stands 13 m
    away, so its share of that stand-off is zero. Under a new law the walker
    passes, and the robot's push then holds it about 2 m from the robot.
    """
    for robot_push in (True, False):
        released = _slice_walker(name, RELEASED, robot_push=robot_push)
        assert released["end_x"] - SLICE_DOOR_FACE_X == pytest.approx(released_stop_m, abs=0.05)
        assert released["min_robot_distance"] > 10.0

    pushed = _slice_walker(name, law, robot_push=True)
    free = _slice_walker(name, law, robot_push=False)
    assert pushed["min_x"] < 15.0 - 0.4
    assert free["min_x"] < 15.0 - 0.4
    assert 1.5 < pushed["min_robot_distance"] < 2.5
    assert free["min_robot_distance"] < 1.2
