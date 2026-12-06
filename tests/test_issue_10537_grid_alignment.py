"""Cell-centre circle alignment is opt-in and preserves legacy grid bytes."""

import numpy as np
import pytest
from shapely.geometry import Point

from robot_sf.nav.occupancy_grid import GridChannel, GridConfig, OccupancyGrid
from robot_sf.nav.occupancy_grid_rasterization import rasterize_circle_fast, rasterize_polygon


def _config() -> GridConfig:
    return GridConfig(
        resolution=1.0,
        width=6.0,
        height=6.0,
        channels=[GridChannel.OBSTACLES, GridChannel.PEDESTRIANS, GridChannel.COMBINED],
    )


def _grid(config: GridConfig, pedestrians):
    return OccupancyGrid(config).generate(
        obstacles=[((0.0, 0.0), (5.0, 0.0))],
        pedestrians=pedestrians,
        robot_pose=((0.0, 0.0), 0.0),
    )


@pytest.mark.parametrize("array_input", [False, True])
def test_cell_centre_opt_in_aligns_pedestrian_and_combined_channels(array_input):
    """An interior circle and a clipped circle fill the cells containing their centres."""
    config = _config()
    config.cell_centered_circles = True
    pedestrians = [((2.5, 2.5), 1.1), ((-0.4, 2.5), 1.0)]
    if array_input:
        pedestrians = (np.array([[2.5, 2.5], [-0.4, 2.5]]), np.array([1.1, 1.0]))
    grid = _grid(config, pedestrians)

    expected_pedestrians = np.zeros((6, 6), dtype=np.float32)
    expected_pedestrians[1, 2] = 1
    expected_pedestrians[2, :4] = 1
    expected_pedestrians[3, 2] = 1
    expected_obstacles = np.zeros((6, 6), dtype=np.float32)
    expected_obstacles[0, :] = 1
    np.testing.assert_array_equal(grid[0], expected_obstacles)
    np.testing.assert_array_equal(grid[1], expected_pedestrians)
    np.testing.assert_array_equal(grid[2], np.maximum(expected_obstacles, expected_pedestrians))


def test_default_and_explicit_off_preserve_legacy_grid_bytes():
    """The known pre-fix grid remains exactly identical with the flag absent or false."""
    expected = np.zeros((3, 6, 6), dtype=np.float32)
    expected[0, 0, :] = 1
    expected[1, 2:4, 2:4] = 1
    expected[2, 0, :] = 1
    expected[2, 2:4, 2:4] = 1
    pedestrians = [((2.5, 2.5), 1.1)]
    default = _config()
    explicit_off = _config()
    explicit_off.cell_centered_circles = False
    assert _grid(default, pedestrians).tobytes() == expected.tobytes()
    assert _grid(explicit_off, pedestrians).tobytes() == expected.tobytes()


def test_cell_centre_circle_agrees_with_polygon_at_non_boundary_samples():
    """The circle and polygon rasterizers use the same physical cell centres."""
    config = _config()
    config.cell_centered_circles = True
    circle = np.zeros((6, 6), dtype=np.float32)
    polygon = np.zeros_like(circle)
    rasterize_circle_fast(((2.5, 2.5), 1.1), circle, config)
    rasterize_polygon(Point(2.5, 2.5).buffer(1.1, quad_segs=64), polygon, config)
    np.testing.assert_array_equal(circle, polygon)


def test_benchmark_scenario_passes_alignment_opt_in(monkeypatch, tmp_path):
    """The benchmark scenario selects the same grid alignment the environment uses."""
    from types import SimpleNamespace

    from robot_sf.benchmark.map_runner import map_runner_env

    monkeypatch.setattr(
        map_runner_env,
        "build_robot_config_from_scenario",
        lambda *_args, **_kwargs: SimpleNamespace(sim_config=SimpleNamespace()),
    )
    scenario = {"occupancy_grid_cell_centered_circles": True}
    config = map_runner_env.build_env_config(scenario, scenario_path=tmp_path / "scenario.yaml")
    assert getattr(config.grid_config, "cell_centered_circles", False) is True


def test_selected_scenario_override_reaches_benchmark_grid(tmp_path):
    """The scenario loader preserves the opt-in through real environment configuration."""
    from pathlib import Path

    from robot_sf.benchmark.map_runner.map_runner_env import build_env_config
    from robot_sf.training.scenario_loader import load_scenarios

    source = (
        Path(__file__).resolve().parents[1]
        / "configs/scenarios/classic_interactions_francis2023_release_0_0_8_v1.yaml"
    )
    manifest = tmp_path / "selection.yaml"
    manifest.write_text(
        f"includes:\n  - {source}\n"
        "select_scenarios:\n  - classic_urban_crossing_medium\n"
        "scenario_overrides:\n  occupancy_grid_cell_centered_circles: true\n"
    )
    scenarios = load_scenarios(manifest)
    assert len(scenarios) == 1
    assert scenarios[0]["occupancy_grid_cell_centered_circles"] is True
    config = build_env_config(dict(scenarios[0]), scenario_path=manifest)
    assert config.grid_config.cell_centered_circles is True


@pytest.mark.parametrize("invalid", ["false", 1, None])
def test_alignment_flag_rejects_non_boolean_values(invalid):
    """A string or number cannot silently select the wrong experimental condition."""
    with pytest.raises(ValueError, match="cell_centered_circles must be a boolean"):
        GridConfig(cell_centered_circles=invalid)
