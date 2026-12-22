"""Scene roles are shared across display backends and isolated from image observations."""

from types import SimpleNamespace

import numpy as np
import pygame

from robot_sf.maps import map_visualizer
from robot_sf.render import colors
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


def test_sensor_sees_legacy_pixels_across_motion_and_overrides():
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
        if step == 2:
            view.color_overrides = {"background": (70, 70, 70)}
        view._prepare_frame(state)
        legacy._prepare_frame(state)
        expected = pygame.surfarray.array3d(legacy.screen).swapaxes(0, 1)
        np.testing.assert_array_equal(sensor.capture_frame(), expected)
        assert legacy.screen.get_at((77, 60))[:3] == (255, 50, 50)
        assert view.screen.get_at((77, 60))[:3] == colors.PEDESTRIAN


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
