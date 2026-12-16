"""Production integration contracts for the opt-in bounded contact rule."""

import numpy as np
import pysocialforce
import pytest
from pysocialforce.config import SimulatorConfig


def simulator(state, *, passes=3, walls=None, gap=0.0):
    config = SimulatorConfig()
    config.scene_config.agent_radius = 0.28
    config.scene_config.enable_group = False
    # Assignment is parent-compatible: an ignored selector must fail numerically.
    config.pedestrian_contact_rule = "projection_v2"
    config.stopped_robot_surface_gap_m = gap
    config.pedestrian_contact_passes = passes
    return pysocialforce.Simulator(np.array(state, dtype=float), obstacles=walls, config=config)


@pytest.mark.parametrize("passes", [3, 10])
def test_head_on_disc_endpoints_and_swept_motion_do_not_overlap(passes):
    sim = simulator([[0, 0, 1.3, 0, 10, 0, 0.5], [0.7, 0, -1.3, 0, -10, 0, 0.5]], passes=passes)
    old = sim.peds.pos().copy()
    sim.step()
    delta = sim.peds.pos()[0] - sim.peds.pos()[1]
    assert np.linalg.norm(delta) >= 0.56 - 1e-12, "contact selector was ignored"
    for alpha in np.linspace(0, 1, 31):
        position = old + alpha * (sim.peds.pos() - old)
        assert np.linalg.norm(position[0] - position[1]) >= 0.56 - 1e-12
    assert np.max(np.linalg.norm(sim.peds.vel(), axis=1)) <= 1.69 + 1e-12


def test_wall_projection_preserves_tangent_and_body_clearance():
    sim = simulator([[0, 0.4, 0.2, -1, 10, -10, 0.5]], walls=[(-10, 10, 0, 0)])
    sim.step(5)
    assert sim.peds.pos()[0, 1] >= 0.28 - 1e-12
    assert sim.peds.pos()[0, 0] > 0


def test_held_body_does_not_move_when_neighbor_contacts_it():
    sim = simulator([[0, 0, 0, 0, 0, 0, 0.5], [0.7, 0, -1.3, 0, -10, 0, 0.5]])
    sim.peds.contact_held_indices = {0}
    sim.step(4)
    np.testing.assert_array_equal(sim.peds.state[0, :4], np.zeros(4))
    assert np.linalg.norm(sim.peds.pos()[1] - sim.peds.pos()[0]) >= 0.56 - 1e-12


def test_capped_dense_component_cannot_stop_an_isolated_walker():
    state = [[i * 0.58, 0, (-1) ** i * 1.3, 0, (-1) ** i * 100, 0, 0.5] for i in range(8)]
    state.append([40, 40, 1.3, 0, 100, 40, 0.5])
    sim = simulator(state)
    sim.step(8)
    assert sim.peds.pos()[-1, 0] > 40.8
    assert 3 <= sim.contact_projection_passes <= 10
    xy = sim.peds.pos()[:-1]
    distance = np.linalg.norm(xy[:, None] - xy[None, :], axis=-1)
    assert distance[np.triu_indices(8, 1)].min() >= 0.56 - 1e-12


@pytest.mark.parametrize("passes", [0, 2, 11, True, 3.5])
def test_invalid_pass_budget_is_refused(passes):
    with pytest.raises(ValueError, match="contact passes must be an integer in 3..10"):
        simulator([[0, 0, 1, 0, 10, 0, 0.5]], passes=passes)


def test_inadmissible_start_is_refused_without_position_repair():
    sim = simulator([[0, 0, 1, 0, 10, 0, 0.5], [0.1, 0, -1, 0, -10, 0, 0.5]])
    before = sim.peds.state.copy()
    with pytest.raises(ValueError, match="contact requires nonoverlapping initial bodies"):
        sim.step()
    np.testing.assert_array_equal(sim.peds.state, before)


@pytest.mark.parametrize("clearance", [-0.000150027, 0.000999973], ids=["overlap", "clear"])
def test_generated_route_respawn_checks_physical_corner_before_projection(clearance):
    """An overlapping spawn defers, while positive clearance permits the next step."""
    from dataclasses import replace

    from robot_sf.gym_env.unified_config import RobotSimulationConfig
    from robot_sf.nav.obstacle import Obstacle
    from robot_sf.ped_npc.ped_behavior import FollowRouteBehavior
    from robot_sf.sim.sim_config import SimulationSettings
    from robot_sf.sim.simulator import init_simulators
    from tests.sim.test_pedestrian_desired_speed import _minimal_map

    wall = Obstacle([(8.0, 8.0), (10.0, 8.0), (10.0, 10.0), (8.0, 10.0)])
    map_def = replace(_minimal_map(), obstacles=[wall])
    config = RobotSimulationConfig(
        sim_config=SimulationSettings(
            obstacle_force_law="moussaid_2009_nearest_v1",
            ped_radius=0.28,
            desired_speed_mean=1.3,
            desired_speed_std=0.0,
            population_size=1,
            pedestrian_seed=1001,
        ),
    )
    sim = init_simulators(config, map_def, random_start_pos=False)[0]
    behavior = next(b for b in sim.peds_behaviors if isinstance(b, FollowRouteBehavior))
    (gid,) = behavior.route_assignments

    # Place the zone between vertices of the rounded buffer at the square corner.
    theta = np.pi / 4 + np.pi / 64
    x, y = 10.0 + (0.28 + clearance) * np.array([np.cos(theta), np.sin(theta)])
    width = 1e-8
    behavior.route_assignments[gid].spawn_zone = ((x, y), (x + width, y), (x + width, y + width))
    before = sim.pysf_sim.peds.state.copy()

    behavior.respawn_group_at_start(gid)

    (position,) = sim.pysf_sim.peds.pos()
    assert np.linalg.norm(position - (10.0, 10.0)) >= 0.28
    if clearance < 0:
        np.testing.assert_array_equal(sim.pysf_sim.peds.state, before)
        assert behavior.contact_respawn_deferrals == 1
        assert behavior.respawn_epochs == {}
    else:
        np.testing.assert_allclose(position, (x, y), atol=width, rtol=0)
        assert behavior.contact_respawn_deferrals == 0
        assert behavior.respawn_epochs == {0: 1}

    sim.pysf_sim.step()
    assert sim.pysf_sim.contact_projection_unresolved_count == 0


def test_config_roundtrip_and_scenario_binding_keep_contact_explicit():
    """Actual production construction must bind the opt-in solver, not only native tests."""
    from copy import deepcopy
    from dataclasses import replace

    from robot_sf.gym_env.unified_config import RobotSimulationConfig
    from robot_sf.sim.sim_config import SimulationSettings
    from robot_sf.training.scenario_loader import _apply_simulation_overrides
    from tests.sim.test_pedestrian_desired_speed import _build_simulator

    law = "moussaid_2009_nearest_v1"
    settings = SimulationSettings(
        obstacle_force_law=law,
        pedestrian_seed=1001,
        groups=0.5,
        difficulty=0,
        ped_density_by_difficulty=[0.0],
        episode_step_limit=7,
        group_allocation_mode="exact_small_crowd_v1",
    )
    for copy in (replace(settings), deepcopy(settings), SimulationSettings(**settings.to_dict())):
        assert copy == settings
        assert copy.episode_step_limit == 7
        assert copy.group_allocation_mode == "exact_small_crowd_v1"
    sim = _build_simulator(settings)
    assert sim.pysf_sim.peds.velocity_projector.passes == 3
    assert sim.pysf_sim.config.obstacle_force_config.law_version == law
    assert sim.pysf_sim.peds.agent_radius == sim.config.ped_radius == 0.28
    assert sim.pysf_sim.contact_projection_fallback_count == 0
    sim.pysf_sim.contact_projection_fallback_count = 2
    sim.reset_state()
    assert sim.pysf_sim.contact_projection_fallback_count == 0
    assert not hasattr(_build_simulator(SimulationSettings()).pysf_sim.peds, "velocity_projector")
    candidate = RobotSimulationConfig()
    _apply_simulation_overrides(candidate, {"obstacle_force_law": law})
    assert candidate.sim_config.obstacle_force_law == law
    assert candidate.sim_config.desired_speed_mean == 1.3


def test_captured_step_diagnostics_match_executed_contact_motion():
    """Post-cap traces must describe the actual contact-constrained update."""
    sim = simulator([[0, 0, 1.3, 0, 10, 0, 0.5], [0.7, 0, -1.3, 0, -10, 0, 0.5]])
    before = sim.peds.pos().copy()
    sim.peds.step(sim.compute_forces(), capture_diagnostics=True)
    receipt = sim.peds.last_step_diagnostics
    np.testing.assert_array_equal(receipt.applied_velocity, sim.peds.vel())
    np.testing.assert_allclose(sim.peds.pos() - before, 0.1 * receipt.position_velocity, atol=1e-15)


def test_touching_convoy_keeps_collective_and_tangential_motion():
    """Coupled normal resolution advances a convoy instead of halting its component."""
    sim = simulator(
        [
            [0, 0, 1.3, 0.2, 10, 0, 0.5],
            [0.560000001, 0, 0.8, 0.2, 10, 0, 0.5],
            [1.120000002, 0, 0.3, 0.2, 10, 0, 0.5],
        ]
    )
    sim.peds.max_speeds = np.full(3, 3.0)
    sim.peds.step(np.zeros((3, 2)))
    # Isotonic normal projection: all three x velocities share their mean .8.
    np.testing.assert_allclose(sim.peds.vel()[:, 0], 0.8, atol=2e-7)
    np.testing.assert_allclose(sim.peds.vel()[:, 1], 0.2, atol=1e-12)
    assert sim.contact_projection_fallback_count == 0


def test_coupled_resolution_does_not_apply_tangential_friction():
    """Coupled normal exclusion cannot erase different tangential velocities."""
    sim = simulator(
        [
            [0, 0, 1.3, 0.2, 10, 0, 0.5],
            [0.560000001, 0, 0.8, -0.3, 10, 0, 0.5],
            [1.120000002, 0, 0.3, 0.1, 10, 0, 0.5],
        ]
    )
    sim.peds.max_speeds = np.full(3, 3.0)
    sim.peds.step(np.zeros((3, 2)))
    np.testing.assert_allclose(sim.peds.vel()[:, 0], 0.8, atol=2e-7)
    np.testing.assert_array_equal(sim.peds.vel()[:, 1], [0.2, -0.3, 0.1])
    assert sim.contact_projection_fallback_count == 0


def test_coupled_normal_projection_matches_independent_convex_oracle():
    """Basis changes must keep the nearest feasible velocity, not merely a safe halt."""
    from scipy.optimize import LinearConstraint, minimize

    xy = np.array([[0, 0], [0.58, 0], [0.29, 0.58 * np.sqrt(3) / 2], [0.87, 0.58 * np.sqrt(3) / 2]])
    first, second = np.triu_indices(4, 1)
    delta = xy[first] - xy[second]
    distance = np.linalg.norm(delta, axis=1)
    normals = delta / distance[:, None]
    constraints = np.zeros((len(first), 8))
    for k, (i, j) in enumerate(zip(first, second, strict=True)):
        constraints[k, 2 * i : 2 * i + 2] = normals[k]
        constraints[k, 2 * j : 2 * j + 2] = -normals[k]
    lower = -(distance - 0.56 - 1e-8) / 0.1
    rng = np.random.default_rng(1001)
    for _ in range(20):
        velocity = rng.normal(size=(4, 2))
        velocity *= 1.3 / np.linalg.norm(velocity, axis=1)[:, None]
        target = velocity.ravel()
        # All four preferred speeds are 1.3: the global projection's norm is
        # <=2.6, so the independent 3 m/s individual caps cannot bind here.
        result = minimize(
            lambda v: 0.5 * np.dot(v - target, v - target),
            np.zeros(8),
            jac=lambda v: v - target,
            constraints=[LinearConstraint(constraints, lower, np.inf)],
            method="SLSQP",
            options={"ftol": 1e-12, "maxiter": 100},
        )
        assert result.success
        state = np.column_stack([xy, velocity, xy + 10, np.full(4, 0.5)])
        sim = simulator(state)
        sim.peds.max_speeds = np.full(4, 3.0)
        sim.peds.step(np.zeros((4, 2)))
        np.testing.assert_allclose(sim.peds.vel().ravel(), result.x, atol=1e-7)
        assert sim.contact_projection_fallback_count == 0


def test_wall_contact_transmits_pressure_into_free_tangential_motion():
    """A stationary wall cannot halt an approaching pair's sliding motion."""
    state = [[-0.28, 0, 1, 0.2, 10, 0, 0.5], [-0.8, -0.25, 1.3, 0.2, 10, 0, 0.5]]
    state.extend([[-10 - 1.5 * i, 10, 1.3, 0, 0, 10, 0.5] for i in range(6)])
    sim = simulator(state, walls=[(0, 0, -20, 20)])
    sim.peds.max_speeds = np.full(8, 3.0)
    sim.peds.step(np.zeros((8, 2)))
    assert sim.peds.vel()[0, 1] > 0.5, "wall reaction erased free sliding motion"
    assert sim.peds.vel()[1, 0] > 0.4
    assert sim.peds.pos()[0, 0] <= -0.28 + 1e-10
    assert np.linalg.norm(sim.peds.pos()[0] - sim.peds.pos()[1]) >= 0.56 - 1e-10
    assert sim.contact_projection_fallback_count == 0


@pytest.mark.parametrize("gap", [0.0, 0.18, 0.36])
def test_stopped_disc_reserves_one_surface_gap_in_blocked_channel(gap):
    """Both walls prevent passage. The walker keeps trying to advance at 1.30 m/s."""
    sim = simulator(
        [[3.0, 0.0, -1.3, 0.0, -10.0, 0.0, 0.5]],
        walls=[(-10, 10, y, y) for y in (-0.55, 0.55)],
        gap=gap,
    )
    peds = sim.peds
    peds.get_contact_fixed_discs = lambda: ((0.0, 0.0, 0.35, 2.5),)
    peds.assign_speed_model(np.array([1.3]), np.array([1.3]))
    gaps = []
    for _ in range(60):
        peds.step((np.array([[-1.3, 0.0]]) - peds.vel()) / peds.d_t)
        gaps.append(np.linalg.norm(peds.pos()[0]) - 0.63)
    assert min(gaps) >= 0.0
    assert np.median(gaps[-20:]) == pytest.approx(gap, abs=1e-6)
    assert np.linalg.norm(peds.vel()) < 1e-6


@pytest.mark.parametrize("velocity", [(0.0, 0.0), (0.0, 0.5), (0.5, 0.0)])
def test_inside_preferred_gap_does_not_push_or_steal_tangent(velocity):
    """An already-close walker can stand still or leave without position repair."""
    sim = simulator([[0.7, 0, *velocity, 10, 0, 0.5]], gap=0.36)
    sim.peds.get_contact_fixed_discs = lambda: ((0.0, 0.0, 0.35, 2.5),)
    sim.peds.assign_speed_model(np.array([1.3]), np.array([1.69]))
    sim.peds.step(np.zeros((1, 2)))
    np.testing.assert_allclose(sim.peds.vel()[0], velocity)
    np.testing.assert_allclose(sim.peds.pos()[0], [0.7, 0.0] + sim.peds.d_t * np.array(velocity))


@pytest.mark.parametrize(("side_speed", "inward"), [(0.7, 0.25), (0.15, 0.0)])
def test_stop_beside_a_glancing_walker_preserves_a_clear_path(side_speed, inward):
    """At 0.72 m the faster sideways proposal misses the 0.63 m disc by 48 mm."""
    sim = simulator([[0.72, 0, -0.25, side_speed, -10, 0, 0.5]], gap=0.36)
    peds = sim.peds
    peds.get_contact_fixed_discs = lambda: ((0.0, 0.0, 0.35, 2.5),)
    peds.assign_speed_model(np.array([1.3]), np.array([1.69]))
    peds.step(np.zeros((1, 2)))
    np.testing.assert_allclose(peds.vel()[0], [-inward, side_speed], atol=1e-12)


@pytest.mark.parametrize(
    ("obstacle", "inward"),
    [("wall", 0.0), ("end", 0.0), ("walker", 0.0), ("robot", 0.0), ("far", 0.25)],
)
def test_glancing_path_requires_clear_space_to_brake(obstacle, inward):
    """The next step is free, but only the distant wall lies beyond braking reach."""
    state = [[0.72, 0, -0.25, 0.7, -10, 0, 0.5]]
    walls = {
        "wall": [(-1, 2, 0.55, 0.55)],
        "end": [(0.7, 1.0, 0.55, 0.55)],
        "far": [(-1, 2, 1.2, 1.2)],
    }
    discs = [(0.0, 0.0, 0.35, 2.5)]
    if obstacle == "walker":
        state.append([0.6, 0.85, 0, 0, 0.6, 0.85, 0.5])
    if obstacle == "robot":
        discs.append((0.45, 1.3, 0.35, 2.5))
    peds = simulator(state, walls=walls.get(obstacle), gap=0.36).peds
    peds.get_contact_fixed_discs = lambda: discs
    peds.assign_speed_model(np.full(len(state), 1.3), np.full(len(state), 1.69))
    peds.step(np.zeros((len(state), 2)))
    np.testing.assert_allclose(peds.vel()[0], [-inward, 0.7], atol=1e-12)
