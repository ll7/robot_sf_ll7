"""Pedestrian force parameters that the 0.2.0 foundation takes from the literature.

The foundation profile binds them; the 0.0.8 matrix keeps the inherited pysocialforce
defaults so its recorded replays stay frozen.
"""

from pathlib import Path

import pytest
import yaml

from robot_sf.benchmark.effective_physics import capture_effective_physics
from robot_sf.gym_env.environment_factory import make_robot_env
from robot_sf.training.scenario_loader import build_robot_config_from_scenario, load_scenarios

REPO = Path(__file__).resolve().parents[2]
REGISTER = REPO / "configs/benchmarks/releases/foundation_register_v0_2_0.yaml"
RELEASE = REPO / "configs/scenarios/classic_interactions_francis2023_release_v0_2_0.yaml"
LEGACY = REPO / "configs/scenarios/classic_interactions_francis2023_release_0_0_8_v1.yaml"
CELL = "francis2023_join_group"


@pytest.fixture(scope="module")
def pysf_configs() -> dict:
    """Return the pysocialforce configuration and recorded physics of one group cell."""
    configs = {}
    for label, matrix in (("release", RELEASE), ("legacy", LEGACY)):
        scenario = {s["name"]: s for s in load_scenarios(matrix)}[CELL]
        env = make_robot_env(
            config=build_robot_config_from_scenario(scenario, scenario_path=matrix)
        )
        try:
            env.reset(seed=1001)
            configs[label] = env.simulator.pysf_sim.config
            configs[f"{label}_physics"] = capture_effective_physics(env)
        finally:
            env.close()
    return configs


def _register_entry(field: str) -> dict:
    entries = yaml.safe_load(REGISTER.read_text(encoding="utf-8"))["entries"]
    (entry,) = [row for row in entries if field in (row.get("value") or {})]
    return entry


def test_pedestrian_interaction_amplitude_is_the_published_value(pysf_configs) -> None:
    """A = 4.5 (Moussaid et al. 2009, Proc. R. Soc. B 276) in 0.2.0; 0.0.8 keeps 5.1."""
    assert pysf_configs["release"].social_force_config.factor == pytest.approx(4.5)
    assert pysf_configs["legacy"].social_force_config.factor == pytest.approx(5.1)
    recorded = pysf_configs["release_physics"]["pedestrian_contact_law"]["parameters"]
    assert recorded["factor"] == pytest.approx(4.5)
    field = "effective_physics.pedestrian_contact_law.parameters.factor"
    entry = _register_entry(field)
    assert entry["value"][field] == 4.5
    assert "Moussaïd et al. (2009)" in entry["source"]


def test_group_repulsion_acts_beyond_body_contact(pysf_configs) -> None:
    """d0 = 0.8 m (Moussaid et al. 2010, PLoS ONE 5(4) e10047) exceeds contact at 2 r = 0.56 m."""
    release = pysf_configs["release"].group_repulsive_force_config.threshold
    assert release == pytest.approx(0.8)
    assert release > 2 * pysf_configs["release"].scene_config.agent_radius
    assert pysf_configs["legacy"].group_repulsive_force_config.threshold == pytest.approx(0.55)
    (group,) = [
        force
        for force in pysf_configs["release_physics"]["group_forces"]
        if force["identity"] == "GroupRepulsiveForce"
    ]
    assert group["parameters"]["threshold"] == pytest.approx(0.8)
    entry = _register_entry("effective_physics.pedestrian_contact_law.parameters.factor")
    assert "Moussaïd et al. (2010)" in entry["source"]
    assert "0.8 m" in entry["note"]
