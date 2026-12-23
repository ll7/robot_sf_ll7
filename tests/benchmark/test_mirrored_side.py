"""Reflections of the paired scripts, sampled routes and robot-frame contact bearings."""

from __future__ import annotations

import math
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from robot_sf.benchmark import mirrored_side as side
from robot_sf.benchmark.backward_driving import apply_state
from robot_sf.benchmark.camera_ready._config import _load_campaign_scenarios, load_campaign_config
from robot_sf.benchmark.camera_ready._config_types import SeedPolicy
from robot_sf.benchmark.map_runner import map_runner, map_runner_episode
from robot_sf.benchmark.release_map_mirror import reflect_map_definition
from scripts.tools import build_counter_experiment_parts as parts

ROOT = parts.REPO
LEADER = "wave_2_lead_stop_1p80_h10"
SCENES = (
    LEADER,
    LEADER + "__control",
    "wave_2_clutter_1p80",
    "wave_2_clutter_2p50",
    "wave_2_non_yielding_2p50",
    "classic_doorway_high_scaled_v1",
)
CONDITIONS = ["mirrored_leader", "mirrored_footway", "mirrored_doorway"]
DEVELOPMENT = tuple(range(1001, 1031))


@pytest.fixture(scope="module")
def scripts():
    rows = {}
    for family in ("wave_2", "main"):
        cfg = load_campaign_config(ROOT / parts.CAMPAIGN.format(family), repository_root=ROOT)
        policy = SeedPolicy(mode="fixed-list", seeds=DEVELOPMENT)
        for scene in _load_campaign_scenarios(replace(cfg, seed_policy=policy), ROOT):
            if scene["name"] in SCENES:
                row = apply_state(scene, False)
                row["telemetry"] = dict(cfg.telemetry)
                rows[scene["name"]] = row
    return rows


def test_generated_parts_cover_exactly_the_eight_pairs(tmp_path):
    (tmp_path / "tree").symlink_to(ROOT, target_is_directory=True)
    parts.main(["--only", ",".join(CONDITIONS), "--round", "test", "--out", str(tmp_path)])
    cells = {(name, "sacadrl") for name in SCENES} | {(name, "orca") for name in SCENES[:2]}
    trips = []
    for name in (tmp_path / "queue_rtest_here.txt").read_text().splitlines():
        cfg = load_campaign_config(tmp_path / "cfg" / f"{name}.yaml")
        (arm,) = cfg.planners
        assert cfg.backward_driving[arm.key] == (arm.key == "orca")
        for scene in _load_campaign_scenarios(cfg):
            assert scene["side_test"] == side.MIRROR
            trips.extend((scene["name"], arm.key, seed) for seed in scene["seeds"])
    assert len(trips) == len(set(trips)) == 240
    assert {(s, p) for s, p, _ in trips} == cells
    assert all(sum((s, p) == cell for s, p, _ in trips) == 30 for cell in cells)


def _pair(scene, seed, *, empty=False):
    base = deepcopy(scene)
    if empty:
        base["metadata"].pop("encounter", None)
    else:
        base["metadata"].pop("scenario_horizon")
    return [
        map_runner._run_map_episode(
            variant,
            seed,
            horizon=None if empty else 1,
            dt=0.1,
            record_forces=False,
            snqi_weights=None,
            snqi_baseline=None,
            algo="goal",
            scenario_path=ROOT / "scoped_scenarios.json",
        )
        for variant in (base, {**base, "side_test": side.MIRROR})
    ]


@pytest.mark.parametrize("name", SCENES)
def test_reset_and_first_step(name, scripts, monkeypatch):
    snapshots = []
    init = map_runner_episode._init_step_loop_state

    def capture(**kwargs):
        state = init(**kwargs)
        snapshots.append(
            (state.map_def, state.route_waypoints.copy(), state.initial_goal_vec.copy())
        )
        return state

    monkeypatch.setattr(map_runner_episode, "_init_step_loop_state", capture)
    for seed in DEVELOPMENT:
        snapshots.clear()
        a, b = _pair(scripts[name], seed)
        (world, route, goal), (other, path, target) = snapshots
        back = reflect_map_definition(other, "y")
        side.check_world(other, back)
        assert world.robot_routes[0].waypoints == pytest.approx(back.robot_routes[0].waypoints)
        for x, y in ((route, path), (goal, target)):
            np.testing.assert_allclose(y, x * [1, -1] + [0, world.height], rtol=0, atol=1e-9)
        assert "side_test" not in a and "side_test" not in a["scenario_params"]
        assert a["episode_id"] != b["episode_id"]
        first, second = (dict(row["algorithm_metadata"].get("encounter", {})) for row in (a, b))
        if first:
            assert first.pop("minimum_distance_m") == pytest.approx(
                second.pop("minimum_distance_m"), abs=1e-9
            )
        assert first == second
        frames = [r["_episode_trajectory_payload"]["steps"] for r in (a, b)]
        assert len(frames[0]) == len(frames[1]) == 2
        for first, second in zip(*frames, strict=True):
            side.check_frame(first, second, world.height)


@pytest.mark.parametrize("name", SCENES)
def test_empty_goal_path(name, scripts, monkeypatch):
    # Isolate route sampling on an empty fixture. The two campaign switches are exclusive.
    from robot_sf.training.scenario_loader import _remove_pedestrian_actors_for_diagnostic_variant

    build = map_runner._build_env_config

    def empty_world(*args, **kwargs):
        config = build(*args, **kwargs)
        _remove_pedestrian_actors_for_diagnostic_variant(config)
        return config

    monkeypatch.setattr(map_runner, "_build_env_config", empty_world)
    scene = scripts[name]
    config = map_runner_episode._build_env_config(
        scene, scenario_path=ROOT / "scoped_scenarios.json"
    )
    (world,) = config.map_pool.map_defs.values()
    a, b = _pair(scene, DEVELOPMENT[0], empty=True)
    assert a["status"] == b["status"]
    frames = [r["_episode_trajectory_payload"]["steps"] for r in (a, b)]
    assert len(frames[0]) > 2
    for first, second in zip(*frames, strict=True):
        assert not first["pedestrians"]
        side.check_frame(first, second, world.height)


def test_refuse_a_missing_trigger_group_or_heading(scripts):
    scene, _ = map_runner_episode.prepare_encounter(scripts[LEADER], DEVELOPMENT[0])
    config = map_runner_episode._build_env_config(
        scene, scenario_path=ROOT / "scoped_scenarios.json"
    )
    (world,) = config.map_pool.map_defs.values()
    other = reflect_map_definition(world, "y")
    other.single_pedestrians[0].metadata.pop("approach_event")
    with pytest.raises(ValueError, match="trigger"):
        side.check_world(world, other)
    other = reflect_map_definition(world, "y")
    other.single_pedestrians[0].initial_group_id = "unexpected"
    with pytest.raises(ValueError, match="group"):
        side.check_world(world, other)
    robot = {"position": [1, 2], "velocity": [0, 0], "radius_m": 0.35, "heading": 0.5}
    frame = {"robot": robot, "pedestrians": []}
    with pytest.raises(ValueError, match="heading"):
        side.check_frame(frame, frame, 4)


def test_contact_interpolates_pose_at_touch():
    wall = SimpleNamespace(obstacles_pysf=[(-3, 3, 1, 1)])
    a = {"robot": {"position": [0, 0], "heading": -math.pi / 2, "radius_m": 0.5}}
    b = {"robot": {"position": [0, 1], "heading": math.pi / 2, "radius_m": 0.5}}
    contact = side._touch({"collision_partner_type": "static_geometry"}, a, b, wall)
    assert contact["side"] == "left"
    assert contact["bearing_deg"] == pytest.approx(90)
    assert contact["step_fraction"] == pytest.approx(0.5)


def test_redraw_and_waypoint_noise_use_source_coordinates(scripts, monkeypatch):
    from robot_sf.nav import navigation

    scene = scripts[LEADER]
    config = map_runner_episode._build_env_config(
        scene, scenario_path=ROOT / "scoped_scenarios.json"
    )
    (world,) = config.map_pool.map_defs.values()
    mirrored = {**scene, "side_test": side.MIRROR}
    side.apply_side_test(config, mirrored)
    (other,) = config.map_pool.map_defs.values()
    blocked = SimpleNamespace(intersects=lambda point: True)
    monkeypatch.setattr(navigation, "robot_start_exclusions", lambda *args: [blocked])
    retries = []

    def draw(zone, count, *, rng=None, **kwargs):
        if rng is None:
            return [zone[0]]
        retries.append(rng.random())
        return [(zone[0][0], zone[0][1] + retries[-1])]

    monkeypatch.setattr(navigation, "sample_zone", draw)
    monkeypatch.setattr(np.random, "normal", lambda mean, std, size: np.full(size, 0.02))
    paths = []
    for layout in (world, other):
        monkeypatch.setattr(
            layout,
            "_navigation_settings",
            navigation.NavigationSettings(waypoint_noise_enabled=True, waypoint_noise_std=0.1),
            raising=False,
        )
        paths.append(
            navigation.sample_route(
                layout, 0, robot_radius=0.35, robot_goal_sampling_policy="footprint_clearance_v2"
            )
        )
    assert len(retries) == 2 and retries[0] == retries[1]
    expected = np.asarray(paths[0]) * [1, -1] + [0, world.height]
    np.testing.assert_allclose(paths[1], expected, rtol=0, atol=1e-10)
    side.apply_side_test(config, mirrored)
    (again,) = config.map_pool.map_defs.values()
    assert again is other


def test_mirrored_trip_refuses_legacy_social_force(monkeypatch):
    from robot_sf.sim import simulator

    class LegacySocialForce:
        pass

    monkeypatch.setattr(simulator, "SocialForce", LegacySocialForce)
    monkeypatch.setattr(simulator, "pysf_make_forces", lambda *_: [LegacySocialForce()])
    sim = SimpleNamespace(peds=SimpleNamespace())
    inactive = SimpleNamespace(is_active=False)
    with pytest.raises(RuntimeError, match=r"mirror_y.*check_fast_pysf_runtime"):
        simulator._make_ped_forces(sim, None, [], True, inactive, inactive, mirror_y=True)


def test_accompany_requires_explicit_lateral_offset(scripts):
    scene = {**scripts[LEADER], "side_test": side.MIRROR}
    config = map_runner_episode._build_env_config(
        scene, scenario_path=ROOT / "scoped_scenarios.json"
    )
    (world,) = config.map_pool.map_defs.values()
    walker = world.single_pedestrians[0]
    walker.role = "accompany"
    walker.role_offset = None
    with pytest.raises(ValueError, match="accompany.*role_offset"):
        side.apply_side_test(config, scene)

    walker.role_offset = (0.0, 1.0)
    side.apply_side_test(config, scene)
    (other,) = config.map_pool.map_defs.values()
    assert other.single_pedestrians[0].role_offset == (0.0, -1.0)
