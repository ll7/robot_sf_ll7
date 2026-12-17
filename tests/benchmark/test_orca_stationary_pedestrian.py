"""Run ORCA against a pedestrian standing on the route."""

from math import hypot
from pathlib import Path

import pytest
import yaml

from robot_sf.benchmark.map_runner.map_runner import _run_map_episode
from robot_sf.planner import socnav
from robot_sf.training.scenario_loader import FROZEN_ROBOT_PLANT_SOURCE, load_scenarios

ROOT = Path(__file__).resolve().parents[2]
SCENARIOS = ROOT / "configs/scenarios/classic_interactions_francis2023_release_0_0_8_v1.yaml"
ORCA_CONFIG = ROOT / "configs/algos/orca_release_v0_0_8.yaml"


@pytest.mark.parametrize(
    ("backend", "pedestrian_count"),
    [("native", 1), ("heuristic", 1), ("native", 3)],
)
def test_orca_avoids_stationary_pedestrian_on_straight_route(
    backend, pedestrian_count, monkeypatch, tmp_path
) -> None:
    """The differential-drive robot must slow or steer before its footprint touches the actor."""
    scenario = next(
        row
        for row in load_scenarios(SCENARIOS)
        if row["name"] == "francis2023_pedestrian_obstruction"
    )
    # The modified trajectory is a diagnostic derived from the published scenario.
    scenario.pop(FROZEN_ROBOT_PLANT_SOURCE)
    scenario["robot_config"]["max_linear_speed"] = 1.67
    # The 60-second dwell exceeds this scenario's 400 steps at 0.1 seconds per step.
    standing_actor = scenario["single_pedestrians"][0]
    standing_actor["start_delay_s"] = 60.0
    if pedestrian_count == 3:
        # Put two more standing actors beside the original, leaving room past either end.
        source = ROOT / "maps/svg_maps/francis2023/francis2023_ped_obstruction.svg"
        markers = []
        for actor, y in (("h2", 4), ("h3", 6)):
            for kind, x in (("start", 22), ("goal", 35)):
                markers.append(
                    f'<circle cx="{x}" cy="{y}" r="0.6"'
                    f' inkscape:label="single_ped_{actor}_{kind}" />'
                )
            scenario["single_pedestrians"].append(
                {
                    "id": actor,
                    "start_delay_s": standing_actor["start_delay_s"],
                    "speed_m_s": standing_actor["speed_m_s"],
                }
            )
        group_map = tmp_path / "standing_group.svg"
        group_map.write_text(source.read_text().replace("</svg>", "\n".join(markers) + "</svg>"))
        scenario["map_file"] = str(group_map)
        scenario["map_id"] = None

    algo_config = yaml.safe_load(ORCA_CONFIG.read_text())
    if backend == "heuristic":
        monkeypatch.setattr(socnav, "rvo2", None)
        algo_config["allow_fallback"] = True
    elif socnav.rvo2 is None:
        pytest.skip("the reference RVO2 dependency is not installed")

    result = _run_map_episode(
        scenario,
        seed=1001 if pedestrian_count == 3 else 1003,
        horizon=None,
        dt=None,
        record_forces=False,
        snqi_weights=None,
        snqi_baseline=None,
        algo="orca",
        scenario_path=SCENARIOS,
        algo_config=algo_config,
        record_simulation_step_trace=True,
    )

    steps = result["algorithm_metadata"]["simulation_step_trace"]["steps"]
    assert steps
    assert all(len(step["pedestrians"]) == pedestrian_count for step in steps)
    assert all(ped["velocity"] == [0.0, 0.0] for step in steps for ped in step["pedestrians"])
    assert result["metrics"]["collisions"] == 0

    closest = min(
        steps, key=lambda step: min(ped["surface_clearance_m"] for ped in step["pedestrians"])
    )
    stationary_positions = [ped["position"] for ped in closest["pedestrians"]]
    combined_radius = 1.0 + 0.4
    passed_with_clearance = any(
        all(
            x >= ped_x and abs(y - ped_y) >= combined_radius
            for ped_x, ped_y in stationary_positions
        )
        for x, y in (step["robot"]["position"] for step in steps)
    )
    approach_speeds = [hypot(*step["robot"]["velocity"]) for step in steps[: closest["step"] + 1]]
    slowed_on_approach = hypot(*closest["robot"]["velocity"]) < max(approach_speeds) - 0.1
    assert passed_with_clearance or slowed_on_approach
