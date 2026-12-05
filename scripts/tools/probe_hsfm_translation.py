#!/usr/bin/env python3
"""Compare one deterministic pedestrian step for Social Force and total-force HSFM."""

from types import SimpleNamespace

import numpy as np
from pysocialforce.config import SceneConfig
from pysocialforce.scene import PedState

from robot_sf.ped_npc.ped_grouping import PedestrianStates
from robot_sf.sim.pedestrian_model_variants import HSFM_TOTAL_FORCE_V1, SOCIAL_FORCE_DEFAULT
from robot_sf.sim.simulator import Simulator


def _step_position(model: str) -> np.ndarray:
    """Measure one actor with its body heading and velocity initially perpendicular."""
    state = np.array([[0.0, 0.0, 0.0, 1.0, 0.0, 10.0, 0.5]])
    scene = PedState(state, [[0]], SceneConfig())
    simulator = object.__new__(Simulator)
    simulator.pysf_sim = SimpleNamespace(peds=scene)
    simulator.pysf_state = PedestrianStates(lambda: scene.state)
    simulator.config = SimpleNamespace(time_per_step_in_secs=scene.d_t)
    simulator.pedestrian_model = model
    simulator.ped_headings = np.zeros(1)
    simulator._step_pedestrians(np.zeros((1, 2)), [[0]])
    return scene.state[0, :2]


if __name__ == "__main__":
    sf = _step_position(SOCIAL_FORCE_DEFAULT)
    hsfm = _step_position(HSFM_TOTAL_FORCE_V1)
    if not np.isfinite([sf, hsfm]).all():
        raise SystemExit("nonfinite pedestrian position")
    print("equal" if np.allclose(sf, hsfm, rtol=0.0, atol=1e-8) else "different")
