"""Exercise the comparison with two release campaigns and live reset settings."""

import json
from pathlib import Path

from scripts.validation.compare_campaign_effective_physics import main

CONFIG_PREFIX = (
    Path(__file__).resolve().parents[2]
    / "configs/benchmarks/paper_experiment_matrix_v2_h600_s30_benchmark_data_v0_2_0"
)


def test_comparison_resolves_world_and_planner_inputs(capsys):
    """The blind corner uses the authored budgets and the live plant's forward cap."""
    assert (
        main(
            [
                f"{CONFIG_PREFIX}_legacy_plant.yaml",
                f"{CONFIG_PREFIX}_main.yaml",
                "--scenario",
                "francis2023_blind_corner",
                "--seed",
                "1001",
            ]
        )
        == 0
    )
    header, *lines = capsys.readouterr().out.splitlines()
    assert header.split("\t") == [
        "parameter",
        f"{CONFIG_PREFIX.name}_legacy_plant.yaml",
        f"{CONFIG_PREFIX.name}_main.yaml",
    ]
    table = {key: (left, right) for key, left, right in (line.split("\t") for line in lines)}

    def values(key):
        return tuple(json.loads(cell) for cell in table[key])

    assert values("simulator.horizon_steps") == (400, 450)
    assert values("robot_drive.radius") == (1.0, 0.35)
    assert values("robot_drive.min_linear_speed") == (0.0, -0.5)
    assert values("sensing.visibility.enabled") == (False, True)
    assert values("effective_physics.release_design_parameters.wall_force_law.law_version") == (
        "legacy_shifted_gradient_v1",
        "moussaid_2009_nearest_v1",
    )
    assert values("effective_physics.pedestrian_speed_model.identity") == (
        "spawn_coupled_v1",
        "foundation_v0_cap_v1",
    )
    assert table["planner_inputs.goal.inputs.max_speed"] == ("—", "1.67")
