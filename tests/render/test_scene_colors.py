"""Scene roles are shared across display backends and isolated from image observations."""

from collections import deque
from types import SimpleNamespace

import numpy as np
import pygame
import pytest

from robot_sf.maps import map_visualizer
from robot_sf.nav.occupancy_grid import GridChannel
from robot_sf.render import colors
from robot_sf.render.interactive_playback import InteractivePlayback
from robot_sf.render.sim_view import SimulationView, VisualizableAction, VisualizableSimState
from robot_sf.sensor.image_sensor import ImageSensor, ImageSensorSettings


def test_scene_roles():
    assert colors.ROBOT == (31, 95, 168)
    assert colors.PEDESTRIAN == (217, 120, 26)
    assert colors.WALL == (43, 43, 43)
    assert map_visualizer.ROBOT_ROUTE_COLOR == colors.ROBOT_HEX
    assert map_visualizer.PED_ROUTE_COLOR == colors.PEDESTRIAN_HEX
    assert map_visualizer.OBSTACLE_COLOR == colors.WALL_HEX
    assert colors.contact("pedestrian_collision") == colors.PEDESTRIAN_HEX
    assert colors.contact("collision_obstacle") == colors.WALL_HEX
    assert colors.contact("collision") == colors.GRAY_HEX
    assert colors.contact("stopped") == colors.GRAY_HEX
    assert colors.contact("collision with person") == colors.PEDESTRIAN_HEX


def test_goal_and_plan_pixels():
    view = SimulationView(width=160, height=100, scaling=10)
    view.clear()
    view._augment_goal_position((12, 6))
    assert view.screen.get_at((120, 60))[:3] == colors.WHITE
    assert view.screen.get_at((117, 57))[:3] == colors.ROBOT
    view._draw_planned_path(SimpleNamespace(planned_path=[(1, 2), (7, 2), (13, 2)]))
    row = pygame.surfarray.array3d(view.screen)[15:124, 20]
    assert np.any(np.all(row == colors.ROBOT, axis=1))
    assert np.any(np.all(row == colors.WHITE, axis=1))


def test_sensor_sees_legacy_pixels_across_motion():
    view = SimulationView(width=160, height=100, scaling=10, focus_on_robot=False)
    legacy = SimulationView(
        width=160,
        height=100,
        scaling=10,
        focus_on_robot=False,
        color_overrides=colors.LEGACY_COLORS,
    )
    sensor = ImageSensor(ImageSensorSettings(width=160, height=100, normalize=False), view)
    for step in range(3):
        pose = ((2.0 + step, 4.0), 0.1)
        state = VisualizableSimState(
            step,
            VisualizableAction(pose, (0.4, 0.2), (12, 5)),
            pose,
            np.array([[8, 6]]),
            np.array([]),
            np.array([[[8, 6], [8, 7]]]),
            planned_path=[(2, 4), (12, 5)],
            time_per_step_in_secs=0.1,
        )
        view._prepare_frame(state)
        legacy._prepare_frame(state)
        expected = pygame.surfarray.array3d(legacy.screen).swapaxes(0, 1)
        np.testing.assert_array_equal(sensor.capture_frame(), expected)
        assert legacy.screen.get_at((77, 60))[:3] == (255, 50, 50)
        assert view.screen.get_at((77, 60))[:3] == colors.PEDESTRIAN


def _sensor_frame(overrides):
    """Return what the image sensor sees of a moving robot, one pedestrian and one ray."""
    view = SimulationView(
        width=160, height=100, scaling=10, focus_on_robot=False, color_overrides=overrides
    )
    sensor = ImageSensor(ImageSensorSettings(width=160, height=100, normalize=False), view)
    # Constant speed in the last step, so that the acceleration line does not cover the speed line.
    for step in range(3):
        pose = ((3.0 + 0.4 * step, 4.0), 0.0)
        view._prepare_frame(
            VisualizableSimState(
                step,
                VisualizableAction(pose, (1.0, 0.0), (14, 8)),
                pose,
                np.array([[8, 6]]),
                np.array([[[3.0, 4.0], [3.0, 9.0]]]),
                np.array([[[8, 6], [8, 7]]]),
                time_per_step_in_secs=0.1,
            )
        )
    colors_seen = {tuple(int(v) for v in pixel) for pixel in sensor.capture_frame().reshape(-1, 3)}
    view.clear()
    return colors_seen, tuple(int(v) for v in sensor.capture_frame()[99, 159])


def test_custom_colors_reach_the_image_sensor_as_before_the_shared_palette():
    """Overrides are part of the observation. Dropping them changes a policy's input."""
    custom = {
        "background": (70, 70, 70),
        "robot": (10, 20, 30),
        "robot_action": (11, 21, 31),
        "pedestrian": (12, 22, 32),
        "pedestrian_action": (13, 23, 33),
        "robot_goal": (14, 24, 34),
    }
    seen, cleared = _sensor_frame(custom)
    assert set(custom.values()) <= seen
    assert cleared == custom["background"]
    # The old robot and goal colors are gone. The speed lines keep theirs.
    assert not {(0, 0, 200), (0, 204, 102)} & seen
    assert {(65, 105, 225), (255, 50, 50)} <= seen


def test_display_only_roles_do_not_change_the_image_sensor():
    """Roles that could not be overridden before must not reach a policy now."""
    display_only = set(colors.LEGACY_COLORS) - set(colors.SENSOR_OVERRIDE_ROLES)
    assert {"lidar", "grid", "planned_path", "robot_speed"} <= display_only
    assert _sensor_frame(dict.fromkeys(display_only, (1, 2, 3))) == _sensor_frame(None)


def test_zone_and_route_marks():
    view = SimulationView(width=160, height=100, scaling=10)
    view.clear()
    view.map_def.ped_spawn_zones = [((1, 1), (2, 1), (2, 2))]
    view.map_def.ped_goal_zones = [((9, 1), (10, 1), (10, 2))]
    view._draw_spawn_zones()
    view._draw_goal_zones()
    assert view.screen.get_at((15, 15))[:3] == (241, 204, 168)
    assert view.screen.get_at((12, 12))[:3] == colors.PEDESTRIAN
    assert view.screen.get_at((95, 15))[:3] == colors.WHITE
    assert view.screen.get_at((92, 12))[:3] == colors.PEDESTRIAN


def test_grid_override_with_alpha_keeps_cell_alpha():
    """An RGBA override must not add a fifth value to the cell color."""
    view = SimulationView(
        width=160,
        height=100,
        scaling=10,
        grid_alpha=0.5,
        color_overrides={"grid_obstacle": (0, 200, 0, 10)},
    )
    view.clear()
    view.occupancy_grid = SimpleNamespace(
        to_observation=lambda: np.ones((1, 4, 4)),
        config=SimpleNamespace(
            resolution=1.0, channels=[GridChannel.OBSTACLES], use_ego_frame=False
        ),
        _grid_origin=(2.0, 2.0),
    )
    view._render_occupancy_grid(((3.0, 3.0), 0.0))
    pixels = pygame.surfarray.array3d(view.screen)
    # Alpha 127 of 255 over white: about half of 255 and half of 200 remain.
    assert np.any(np.all(np.abs(pixels.astype(int) - (128, 228, 128)) <= 2, axis=2))


@pytest.mark.parametrize(
    ("overrides", "robot", "pedestrian", "ego"),
    [
        (None, (31, 95, 168), (217, 120, 26), (217, 120, 26)),
        (colors.LEGACY_COLORS, (0, 100, 255), (255, 100, 100), (200, 0, 200)),
    ],
)
def test_playback_trails_use_role_colors(overrides, robot, pedestrian, ego):
    """Trails follow the shared roles, and the legacy preset restores the old colors."""
    state = VisualizableSimState(0, None, None, np.array([]), np.array([]), np.array([]))
    map_def = SimulationView(width=160, height=100).map_def
    player = InteractivePlayback([state], map_def, color_overrides=overrides)
    player.scaling, player.offset = 10, np.array([0, 0])
    player.show_trajectories = True
    player.robot_trajectory.extend([(1, 1), (9, 1)])
    player.ped_trajectories = {0: deque([(1, 3), (9, 3)])}
    player.ego_ped_trajectory.extend([(1, 5), (9, 5)])
    player.clear()
    player._draw_all_trajectories()
    assert [player.screen.get_at((50, y))[:3] for y in (10, 30, 50)] == [robot, pedestrian, ego]


def test_dash_phase_survives_duplicate_and_dense_samples():
    points = [(0, 0), (2, 0), (2, 0), (6, 0), (8, 0)]
    assert list(colors.dashes(points, length=4, gap=3)) == [
        ((0, 0), (2, 0)),
        ((2, 0), (4, 0)),
        ((7, 0), (8, 0)),
    ]


def test_replay_events_use_recorded_partner():
    from robot_sf.benchmark.episode_replay_figure import _draw_step_annotation_markers

    calls = []
    axis = SimpleNamespace(plot=lambda *args, **kwargs: calls.append(kwargs))
    for target in ("static_geometry", "boundary", "pedestrian", None):
        event = {
            "render_step_index": 0,
            "sample_time_s": 0.0,
            "event_time_s": 0.0,
            "collision_partner_type": target,
        }
        _draw_step_annotation_markers(
            axis,
            SimpleNamespace(x=1, y=2),
            0,
            {"collision_events": [event]},
            step_count=1,
            markersize=8,
        )
    assert [call["color"] for call in calls] == [
        colors.WALL_HEX,
        colors.WALL_HEX,
        colors.PEDESTRIAN_HEX,
        colors.GRAY_HEX,
    ]
