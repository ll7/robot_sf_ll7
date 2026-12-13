"""Known map intersections and drive endpoints for the PPO comparison."""

from types import SimpleNamespace
from typing import TYPE_CHECKING, cast

import numpy as np
import pytest
from gymnasium import spaces
from torch import nn

from robot_sf.feature_extractors import grid_socnav_extractor
from robot_sf.robot import action_adapters
from robot_sf.robot.differential_drive import DifferentialDriveMotion, DifferentialDriveSettings

if TYPE_CHECKING:
    from robot_sf.nav.map_config import MapDefinition


@pytest.mark.parametrize(
    ("speed", "action", "target"),
    [
        ((0.0, 0.0), (1.0, 1.0), (0.10, 0.32)),
        ((0.10, 0.0), (-1.0, 0.0), (-0.06, 0.0)),
        ((0.10, 0.0), (-0.9375, 0.0), (-0.05, 0.0)),
        ((-0.10, 0.0), (1.0, 0.0), (0.06, 0.0)),
        ((0.69, -0.95), (1.0, -1.0), (0.70, -1.0)),
        ((-0.49, 0.2), (-1.0, 0.0), (-0.50, 0.2)),
        ((-0.25, 0.2), (0.0, 0.0), (-0.25, 0.2)),
    ],
)
def test_reachable_target_executes_in_one_drive_step(speed, action, target):
    """The signed normalized command interpolates reachable speeds around the current speed."""
    drive = DifferentialDriveSettings(
        max_linear_speed=0.7,
        max_angular_speed=1.0,
        max_linear_accel=1.0,
        max_linear_decel=2.5,
        max_angular_accel=3.2,
        limited_reverse=True,
    )
    mapper = getattr(action_adapters, "reachable_velocity_target", None)
    assert mapper is not None, "no normalized reachable-command mapping"
    actual = mapper(action, speed, 0.1, drive=drive)
    np.testing.assert_allclose(actual, target)
    requested_accel = action_adapters.unicycle_velocity_target_to_acceleration(
        actual, speed, 0.1, drive=drive
    )
    plant_command = float(requested_accel[0]), float(requested_accel[1])
    assert DifferentialDriveMotion(drive)._robot_velocity(
        speed, plant_command, 0.1
    ) == pytest.approx(target)


def test_exact_wall_distances_follow_heading_and_keep_map_bounds():
    """The three channels represent distance, hit and body clearance in each direction."""
    from robot_sf.feature_extractors.map_wall_distances import MapWallDistances

    # Flat map lines use x1, x2, y1, y2. The short diagonal crosses the x axis at x=2.
    geometry = SimpleNamespace(
        obstacles=[SimpleNamespace(lines=[(1.0, 3.0, -1.0, 1.0)])],
        bounds=[(0.0, 0.0, -4.0, 4.0)],
    )
    rays = MapWallDistances(cast("MapDefinition", geometry), robot_radius=0.35)
    wall = rays((1.0, 0.0), 0.0)
    assert wall.shape == (3, 144)
    assert wall[:, 0] == pytest.approx((0.1, 1.0, 0.065))
    assert wall[:, 72] == pytest.approx((0.1, 1.0, 0.065))
    assert wall[:, 36] == pytest.approx((1.0, 0.0, 0.965))
    np.testing.assert_allclose(rays((1.0, 0.0), np.pi / 2)[:, 0], wall[:, 36])
    assert rays((0.2, 0.0), np.pi)[:, 0] == pytest.approx((0.02, 1.0, -0.015))


@pytest.mark.parametrize(
    ("position", "north", "south"),
    [
        pytest.param((5.0, 1.0), (0.4, 1.0, 0.365), (0.1, 1.0, 0.065), id="north-far"),
        pytest.param((5.0, 4.0), (0.1, 1.0, 0.065), (0.4, 1.0, 0.365), id="south-far"),
    ],
)
def test_wall_distances_ignore_boundaries_behind_vertical_rays(position, north, south):
    """Opposite north and south rays see their own walls in an asymmetric rectangle."""
    from robot_sf.feature_extractors.map_wall_distances import MapWallDistances

    geometry = SimpleNamespace(
        obstacles=[],
        bounds=[
            (0.0, 20.0, 0.0, 0.0),
            (20.0, 20.0, 0.0, 5.0),
            (20.0, 0.0, 5.0, 5.0),
            (0.0, 0.0, 5.0, 0.0),
        ],
    )
    rays = MapWallDistances(cast("MapDefinition", geometry), robot_radius=0.35)
    wall = rays(position, 0.0)
    np.testing.assert_allclose(wall[:, [36, 108]].T, [north, south])


def test_wall_encoder_keeps_same_capacity_when_input_is_constant():
    """The optional observation keeps the grid branch and uses circular angle neighbors."""
    encoder = getattr(grid_socnav_extractor, "GridSocNavWallExtractor", None)
    assert encoder is not None, "no shared wall encoder for the factorial control and treatment"
    observation = spaces.Dict(
        occupancy_grid=spaces.Box(0, 1, shape=(3, 16, 16), dtype=np.float32),
        wall_distances=spaces.Box(-1, 1, shape=(3, 144), dtype=np.float32),
        robot_position=spaces.Box(-100, 100, shape=(2,), dtype=np.float32),
    )
    model = encoder(observation, dropout_rate=0.0)
    assert model.features_dim == 64 * 2 * 2 + 128 + 8 * 144
    assert any(
        isinstance(layer, nn.Conv1d) and layer.padding_mode == "circular"
        for layer in model.modules()
    )
    assert all(layer.p == 0.0 for layer in model.modules() if isinstance(layer, nn.Dropout))
