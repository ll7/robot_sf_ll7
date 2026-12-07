"""Small end-to-end wall and doorway fixtures for both foundation registers."""

import numpy as np
import pytest
from pysocialforce.config import FOUNDATION_WALL_PAIRS, SimulatorConfig
from pysocialforce.simulator import Simulator

from robot_sf.benchmark.effective_physics import capture_effective_physics
from robot_sf.benchmark.map_runner.map_runner_env import build_env_config
from robot_sf.gym_env.environment_factory import make_robot_env
from robot_sf.training.scenario_loader import load_scenarios


@pytest.mark.parametrize("law", FOUNDATION_WALL_PAIRS)
@pytest.mark.parametrize("width", (0.8, 1.0, 3.6))
def test_lone_body_clears_door_without_fallback(law, width):
    """The terminal goal leaves enough room beyond the far face for the whole body."""
    half = width / 2
    walls = [
        (0, 0, half, 5),
        (0, 0, -5, -half),
        (0, 0.2, half, half),
        (0, 0.2, -half, -half),
        (0.2, 0.2, half, 5),
        (0.2, 0.2, -5, -half),
    ]
    config = SimulatorConfig()
    config.scene_config.agent_radius = 0.28
    config.obstacle_force_config.law_version = law
    config.pedestrian_contact_rule = "projection_v2"
    sim = Simulator(np.array([[-6, 0, 0, 0, 3, 0]], dtype=float), obstacles=walls, config=config)
    sim.peds.assign_desired_speeds(np.array([1.3]))
    for _ in range(150):
        sim.step()
        if sim.peds.pos()[0, 0] > 0.48:
            break
    assert sim.peds.pos()[0, 0] > 0.48
    assert sim.contact_projection_fallback_count == sim.contact_projection_unresolved_count == 0


@pytest.mark.parametrize("law", FOUNDATION_WALL_PAIRS)
def test_episode_physics_witness_retains_contact_flags_and_clears_them_on_reset(law):
    """Runtime evidence uses the registered parameters and per-episode contact counters."""
    from pathlib import Path

    path = Path("configs/scenarios/classic_interactions_francis2023_foundation_wall_v1.yaml")
    row = next(row for row in load_scenarios(path) if row["name"] == "classic_group_crossing_high")
    row = {**row, "simulation_config": {**row["simulation_config"], "obstacle_force_law": law}}
    config = build_env_config(row, scenario_path=path)
    env = make_robot_env(config, seed=1001)
    try:
        env.reset(seed=1001)
        sim = env.simulator.pysf_sim
        sim.contact_projection_fallback_count = 2
        snapshot = capture_effective_physics(env)
        wall = snapshot["release_design_parameters"]["wall_force_law"]
        contact = snapshot["pedestrian_contact_law"]
        assert wall["parameters"]["amplitude_m_s2"] == FOUNDATION_WALL_PAIRS[law][0]
        assert len(wall["register_sha256"]) == 64
        assert contact["hard_nonpenetration"]
        assert contact["parameters"]["passes"] == 3
        assert contact["parameters"]["contact_fallback"]
        assert contact["parameters"]["contact_fallback_steps"] == 2
        env.simulator.reset_state()
        assert sim.contact_projection_fallback_count == 0
    finally:
        env.close()
