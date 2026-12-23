"""The walls ORCA avoids must have the size of the real walls plus the registered margin."""

from itertools import pairwise
from types import SimpleNamespace

import numpy as np
import pytest
from shapely.geometry import LineString, Polygon, box
from shapely.ops import unary_union

from robot_sf.nav.occupancy_grid import GridChannel, GridConfig, OccupancyGrid
from robot_sf.planner.socnav import ORCAPlannerAdapter, SocNavPlannerConfig
from robot_sf.robot.differential_drive import DifferentialDriveSettings

pytest.importorskip("rvo2")
ROBOT_RADIUS = 0.35


def _corridor(width: float):
    """Build the walls of a straight passage around y = 3.

    Returns:
        Lower and upper wall.
    """
    return [box(0.0, 0.0, 20.0, 3.0 - width / 2), box(0.0, 3.0 + width / 2, 20.0, 6.0)]


def _observation(walls, position, heading, person=None, speed=0.0):
    """Rasterize the walls exactly as the benchmark does.

    ``person`` is the place of one pedestrian who walks along x at 1 m/s.

    Returns:
        SocNav observation with one robot, its pedestrians and the grid.
    """
    people = np.zeros((0, 2)) if person is None else np.array([person], dtype=float)
    walking = np.array([[np.cos(heading), -np.sin(heading)]])[: len(people)]
    grid = OccupancyGrid(
        GridConfig(
            resolution=0.2,
            width=32.0,
            height=32.0,
            channels=[GridChannel.OBSTACLES, GridChannel.PEDESTRIANS, GridChannel.COMBINED],
            use_ego_frame=True,
            center_on_robot=True,
            cell_centered_circles=True,
        )
    )
    grid.generate(
        obstacles=[],
        pedestrians=(people, np.full(len(people), 0.28)),
        robot_pose=(position, heading),
        obstacle_polygons=walls,
    )
    return {
        "robot": {
            "position": np.array(position),
            "heading": np.array([heading]),
            "speed": np.array([speed]),
            "radius": np.array([ROBOT_RADIUS]),
        },
        "goal": {"current": np.array([18.0, 3.0]), "next": np.array([0.0, 0.0])},
        "pedestrians": {
            "positions": people,
            "velocities": walking,
            "radius": np.array([0.28]),
            "count": np.array([len(people)]),
        },
        "sim": {"timestep": np.array([0.1])},
        "occupancy_grid": grid.to_observation(),
        **{f"occupancy_grid_meta_{key}": val for key, val in grid.metadata_observation().items()},
    }


@pytest.mark.parametrize("width", [1.22, 1.80, 2.50])
@pytest.mark.parametrize("heading", [0.0, 0.1])
def test_orca_receives_walls_of_true_size(width: float, heading: float, monkeypatch) -> None:
    """The free width between ORCA's walls equals the true width minus one margin per side."""
    walls = _corridor(width)
    adapter = ORCAPlannerAdapter(SocNavPlannerConfig(max_linear_speed=1.67))
    adapter.bind_env(_environment(polygons=walls))
    scenes = []
    solve = adapter._rvo2_simulator_for
    monkeypatch.setattr(
        adapter, "_rvo2_simulator_for", lambda scene: (scenes.append(scene), solve(scene))[1]
    )

    position = (10.0, 3.0)
    velocity = adapter.plan_velocity_world(_observation(walls, position, heading))

    solid = unary_union([Polygon(ring) for ring in scenes[0].obstacle_vertices])
    margin = 0.12
    for x in np.linspace(10.0, 12.0, 9):
        occupied = LineString([(x, 0.5), (x, 5.5)]).intersection(solid)
        free = LineString([(x, 0.5), (x, 5.5)]).difference(occupied).length
        assert free == pytest.approx(width - 2 * margin, abs=1e-5), f"free width at x={x}"
    # The passage is free: with nobody around, the robot must want to drive on.
    assert velocity[0] > 1.0


def _environment(segments=(), polygons=(), bounds=(), *, frozen=False):
    return SimpleNamespace(
        simulator=SimpleNamespace(robots=[]),
        env_config=SimpleNamespace(
            robot_config=None, sim_config=SimpleNamespace(frozen_wall_distance=frozen)
        ),
        map_def=SimpleNamespace(bounds=bounds),
        _get_static_grid_obstacles=lambda: (segments, polygons),
    )


def _solve(adapter, env, position=(10.0, 3.0)):
    adapter.bind_env(env)
    adapter.reset()
    observation = _observation([], position, 0.0)
    velocity = adapter.plan_velocity_world(observation)
    assert np.isfinite(velocity).all()
    return velocity


def test_border_hole_and_rebinding():
    """Flat map bounds enclose free space. A new empty map must drop the old constraints."""
    adapter = ORCAPlannerAdapter()
    bounds = [(0, 12, 0, 0), (12, 12, 0, 6), (0, 12, 6, 6), (0, 0, 0, 6)]
    velocity = _solve(adapter, _environment(bounds=bounds))
    # The robot can close the gap to the inset border over its three-second horizon.
    assert velocity[0] == pytest.approx((2 - 0.12 - 0.35) / 3, abs=1e-5)
    assert adapter._rvo2_sim.getAgentRadius(0) == pytest.approx(0.35)
    assert _solve(adapter, _environment())[0] == pytest.approx(adapter.config.max_linear_speed)
    assert adapter._rvo2_sim.getNumObstacleVertices() == 0


@pytest.mark.parametrize("margin", [0.0, 0.12])
def test_segment_and_thin_wall_survive(margin):
    """Either type of wall must constrain motion, including with a zero margin."""
    adapter = ORCAPlannerAdapter(SocNavPlannerConfig(orca_obstacle_margin=margin))
    for env in (
        _environment(segments=[((12, 0), (12, 6)), ((1, 1), (1, 1))]),
        _environment(polygons=[box(12, 0, 12.00001, 6)]),
    ):
        assert _solve(adapter, env)[0] == pytest.approx((2 - margin - 0.35) / 3, abs=1e-5)


def test_overlapping_walls_and_holes(monkeypatch):
    """Keep ordered, open rings with solids to the left, even at shared edges."""
    adapter = ORCAPlannerAdapter()
    shapes = [
        box(0, 0, 6, 6).difference(box(1, 1, 5, 5)),
        box(6, 0, 7, 6),
        box(6.5, 0, 8, 6),
    ]
    rings = []
    solve = adapter._rvo2_simulator_for

    def capture(scene):
        rings.extend(scene.obstacle_vertices)
        return solve(scene)

    monkeypatch.setattr(adapter, "_rvo2_simulator_for", capture)
    _solve(adapter, _environment([((0, 0), (6, 0))], shapes))
    assert len(rings) == 2
    assert all(len(set(r)) == len(r) for r in rings)
    outer, inner = (Polygon(r).exterior for r in rings)
    assert outer.is_ccw and not inner.is_ccw
    assert inner.bounds == pytest.approx((1.12, 1.12, 4.88, 4.88))
    # A square or mitred join extends too far along the diagonal.
    assert max(np.hypot(x, y) for x, y in rings[0] if x <= 0 and y <= 0) == pytest.approx(0.12)


def test_inside_clearance_band_and_frozen_grid():
    """Prevent advancing into the clearance band while preserving the frozen grid solve."""
    adapter = ORCAPlannerAdapter()
    env = _environment(polygons=[box(10.4, 0, 11, 6)])
    assert _solve(adapter, env)[0] == pytest.approx(0.0)
    # The frozen adapter sees only the deliberately empty grid.
    env.env_config.sim_config.frozen_wall_distance = True
    assert _solve(adapter, env)[0] == pytest.approx(adapter.config.max_linear_speed)


@pytest.mark.parametrize("side", [-1, 1])
@pytest.mark.parametrize("gap", [0.06, 0.11])
def test_heading_search_keeps_the_solvers_wall_constraints(side, gap, monkeypatch) -> None:
    """Within the 0.12 m margin the robot may not turn towards the wall to pass a person.

    State of `wave_2_turn_back_1p80_h06`, start 1004, shortly before the body touched the wall.
    """
    walls = _corridor(1.80)
    adapter = ORCAPlannerAdapter(SocNavPlannerConfig(max_linear_speed=1.67))
    adapter.bind_env(_environment(polygons=walls))
    chosen = []
    search = adapter._get_safe_heading

    def record(robot_pos, direction, observation):
        result = search(robot_pos, direction, observation)
        chosen.append((direction, result[0]))
        return result

    monkeypatch.setattr(adapter, "_get_safe_heading", record)
    # In the recorded run the adapter's side choice wishes to pass 17 degrees off the wall.
    wish = 1.67 * np.array([np.cos(np.radians(17.0)), -side * np.sin(np.radians(17.0))])
    monkeypatch.setattr(adapter, "_apply_commit_bias", lambda **_: wish)
    position = (10.0, 3.0 + side * (0.9 - ROBOT_RADIUS - gap))
    person = (11.9, 3.0 - side * 0.05)
    observation = _observation(walls, position, side * 0.045, person=person, speed=1.0)
    adapter.plan(observation)

    (asked, picked) = chosen[0]
    assert side * asked[1] <= 1e-6, "the solver itself does not steer into the wall"
    assert side * picked[1] <= 1e-6, f"the search turned towards the wall: {picked}"


def _backing_adapter(walls):
    """ORCA with the backward conversion, bound to a robot that may back up at 0.50 m/s."""
    drive = DifferentialDriveSettings(
        radius=ROBOT_RADIUS,
        max_linear_speed=1.67,
        max_angular_speed=1.0,
        limited_reverse=True,
        max_reverse_speed=0.5,
    )
    env = _environment(polygons=walls)
    env.env_config.robot_config = drive
    env.simulator.robots = [SimpleNamespace(config=drive)]
    lines = [segment for polygon in walls for segment in pairwise(list(polygon.exterior.coords))]
    env.simulator.map_def = env.map_def
    env.simulator.iter_obstacle_segments = lambda: lines
    env.simulator.get_obstacle_lines = lambda: np.reshape(lines, (-1, 4))
    config = SocNavPlannerConfig(max_linear_speed=1.67, orca_velocity_conversion="reverse_capable")
    adapter = ORCAPlannerAdapter(config)
    adapter.bind_env(env)
    return adapter


@pytest.mark.parametrize("side", [-1, 1])
@pytest.mark.parametrize("gap", [0.09, 0.11])
@pytest.mark.parametrize("permitted", [False, True], ids=["correction", "without_it"])
def test_backing_robot_keeps_the_solvers_wall_constraints(
    side, gap, permitted, monkeypatch
) -> None:
    """The state of the test above, driven backward at the robot's limit of 0.50 m/s."""
    walls = _corridor(1.80)
    adapter = _backing_adapter(walls)
    if permitted:
        monkeypatch.setattr(adapter, "_heading_permitted", lambda direction: True)
    chosen = []
    search = adapter._get_safe_heading

    def record(robot_pos, direction, observation):
        result = search(robot_pos, direction, observation)
        chosen.append((direction, result[0]))
        return result

    monkeypatch.setattr(adapter, "_get_safe_heading", record)
    wish = 1.67 * np.array([np.cos(np.radians(17.0)), -side * np.sin(np.radians(17.0))])
    monkeypatch.setattr(adapter, "_apply_commit_bias", lambda **_: wish)
    position = (10.0, 3.0 + side * (0.9 - ROBOT_RADIUS - gap))
    heading = np.pi + side * 0.045
    observation = _observation(
        walls, position, heading, person=(11.9, 3.0 - side * 0.05), speed=-0.5
    )
    linear, _ = adapter.plan(observation)

    (asked, picked) = chosen[0]
    assert side * asked[1] <= 1e-6
    turned_to_the_wall = bool(side * picked[1] > 1e-6)
    assert turned_to_the_wall is permitted
    if not permitted:
        assert linear < 0.0, "the robot backs up here"


@pytest.mark.parametrize("behind", [0.02, 0.30, 3.0])
def test_robot_does_not_back_into_a_wall(behind, monkeypatch) -> None:
    """The solver asks for 1 m/s straight back. A wall ends the room behind the robot."""
    back = 10.0 - ROBOT_RADIUS - behind
    walls = [box(back - 1.0, 0.0, back, 6.0)]
    adapter = _backing_adapter(walls)
    monkeypatch.setattr(adapter, "plan_velocity_world", lambda _: np.array([-1.0, 0.0]))
    monkeypatch.setattr(
        adapter, "_get_safe_heading", lambda pos, direction, observation: (direction, 0.0)
    )
    linear, _ = adapter.plan(_observation(walls, (10.0, 3.0), 0.0))
    if behind > 1.0:
        assert linear == pytest.approx(-0.5)  # room to stop, at the robot's limit
    else:
        assert linear == 0.0
