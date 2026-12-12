"""Tests for benchmark metrics behavior and edge-case handling."""

from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import pytest

from robot_sf.benchmark import metrics as metrics_mod
from robot_sf.benchmark.metrics import (
    METRIC_NAMES,
    EpisodeData,
    build_distributional_disruption_block,
    collision_count,
    collisions,
    compute_all_metrics,
    evaluate_stability_margin,
    human_collisions,
    post_process_metrics,
    snqi,
    success,
    success_rate,
    time_to_goal,
)
from robot_sf.benchmark.schemas.episode_schema import EpisodeSchema
from robot_sf.common.robot_defaults import DEFAULT_ROBOT_RADIUS

DEFAULT_CONTACT_DISTANCE = DEFAULT_ROBOT_RADIUS + 0.4


def _make_episode(T: int, K: int) -> EpisodeData:
    """Create a synthetic EpisodeData structure with zeros for positions, velocities, and forces.

    Args:
        T: Number of timesteps in the episode.
        K: Number of pedestrians present in the episode.

    Returns:
        Populated EpisodeData instance.
    """
    robot_pos = np.zeros((T, 2))
    robot_vel = np.zeros((T, 2))
    robot_acc = np.zeros((T, 2))
    peds_pos = np.zeros((T, K, 2)) if K > 0 else np.zeros((T, 0, 2))
    ped_forces = np.zeros_like(peds_pos)
    goal = np.array([5.0, 0.0])
    return EpisodeData(
        robot_pos=robot_pos,
        robot_vel=robot_vel,
        robot_acc=robot_acc,
        peds_pos=peds_pos,
        ped_forces=ped_forces,
        goal=goal,
        dt=0.1,
        reached_goal_step=None,
    )


def _robot_force_config(*, active: bool = True) -> dict[str, object]:
    """Return a compact robot-force configuration for pure metric tests."""
    return {
        "prf_active": active,
        "prf_multiplier": 4.0,
        "prf_activation_m": 1.0,
        "prf_robot_radius_m": 0.5,
        "prf_ped_radius_m": 0.2,
    }


def _social_force_config() -> dict[str, float]:
    """Return the minimum SocialForce mapping consumed by the pair kernel."""
    return {
        "lambda_importance": 1.0,
        "gamma": 1.0,
        "n_prime": 1.0,
        "n": 1.0,
        "factor": 1.0,
        "activation_threshold": 10.0,
    }


def test_robot_force_recompute_covers_inactive_nan_and_response_multiplier_paths() -> None:
    """Robot-force recomputation preserves invalid rows and applies response weights."""
    episode = _make_episode(T=2, K=2)
    episode.peds_pos[:] = np.array(
        [
            [[1.0, 0.0], [np.nan, np.nan]],
            [[3.0, 0.0], [2.0, 0.0]],
        ]
    )
    config = {
        **_robot_force_config(),
        "response_multipliers": np.array([[2.0, 3.0], [4.0, 5.0]]),
    }

    force = metrics_mod.recompute_robot_ped_forces(episode, config)

    # The first pedestrian is within the 1.7 m cutoff and receives the explicit
    # response multiplier; the NaN row remains invalid and out-of-cutoff rows
    # contribute no force.
    assert force[0, 0, 0] == pytest.approx(8.0)
    assert np.isnan(force[0, 1]).all()
    assert np.array_equal(force[1], np.zeros((2, 2)))

    inactive = metrics_mod.recompute_robot_ped_forces(
        episode,
        {
            **_robot_force_config(active=False),
            "response_multipliers": config["response_multipliers"],
        },
    )
    assert inactive[0, 0].tolist() == [0.0, 0.0]
    assert np.isnan(inactive[0, 1]).all()


def test_robot_force_recompute_rejects_coincident_centers() -> None:
    """Coincident robot and pedestrian centers remain a singular model input."""
    episode = _make_episode(T=1, K=1)
    with pytest.raises(ValueError, match="undefined at coincident centers"):
        metrics_mod.recompute_robot_ped_forces(episode, _robot_force_config())


@pytest.mark.parametrize(
    ("forces", "dt", "reference", "message"),
    [
        (np.zeros((2, 2)), 0.1, 1.0, "shape"),
        (np.zeros((1, 1, 2)), 0.0, 1.0, "dt must be finite and positive"),
        (np.array([[[np.inf, 0.0]]]), 0.1, 1.0, "infinite robot force"),
    ],
)
def test_robot_force_reductions_reject_invalid_inputs(
    forces: np.ndarray, dt: float, reference: float, message: str
) -> None:
    """Reduction validation fails closed for malformed, invalid, or infinite input."""
    with pytest.raises(ValueError, match=message):
        metrics_mod.robot_force_reductions(forces, dt=dt, pp_equiv_reference=reference)


@pytest.mark.parametrize(
    "samples,social_config",
    [
        (None, None),
        ([{}], {}),
        ([{}, {}], None),
    ],
)
def test_robot_force_pp_equivalent_rejects_incomplete_alignment_guards(
    samples: list[dict[str, object]] | None, social_config: dict[str, float] | None
) -> None:
    """The counterfactual requires two samples and an explicit social-force config."""
    episode = _make_episode(T=2, K=1)
    episode.robot_force_samples = samples
    episode.social_force_config = social_config
    with pytest.raises(ValueError, match="at least two aligned force-input samples"):
        metrics_mod.robot_force_pp_equivalent(episode)


def test_robot_force_pp_equivalent_rejects_component_roster_drift() -> None:
    """Counterfactual replay rejects a changing component roster."""
    episode = _make_episode(T=2, K=1)
    episode.social_force_config = _social_force_config()
    episode.robot_force_samples = [
        {
            "peds_pos": [[1.0, 0.0]],
            "components": [{**_robot_force_config(), "robot_pos": [0.0, 0.0]}],
        },
        {"peds_pos": [[1.0, 0.0]], "components": []},
    ]
    with pytest.raises(ValueError, match="component roster changed"):
        metrics_mod.robot_force_pp_equivalent(episode)


@pytest.mark.parametrize(
    "robot_config,social_config",
    [
        (None, _social_force_config()),
        (_robot_force_config(), None),
    ],
)
def test_robot_force_metrics_requires_both_configurations(
    robot_config: dict[str, object] | None, social_config: dict[str, float] | None
) -> None:
    """Partial opt-in configuration is rejected instead of silently changing mode."""
    episode = _make_episode(T=1, K=1)
    episode.robot_force_config = robot_config
    episode.social_force_config = social_config
    with pytest.raises(ValueError, match="require robot and social force configuration"):
        metrics_mod.robot_force_metrics(episode)


def test_robot_force_metrics_records_posthoc_provenance() -> None:
    """Post-hoc estimates carry explicit provenance in the metric metadata."""
    episode = _make_episode(T=1, K=1)
    episode.peds_pos[:] = [[[1.0, 0.0]]]
    episode.robot_force_config = _robot_force_config(active=False)
    episode.social_force_config = _social_force_config()

    result = metrics_mod.robot_force_metrics(episode)

    assert result["robot_force_metadata"]["source"] == "posthoc_recomputed"
    assert result["robot_force_metadata"]["sample_timing"] == (
        "caller_supplied_positions_may_be_post_integration"
    )


def test_metrics_docstring_marks_implemented_and_not_stubbed():
    """Verify metrics module docstring documents implemented metrics without stub markings."""
    doc = (metrics_mod.__doc__ or "").lower()
    assert "stub" not in doc, "Docstring should not advertise implemented metrics as stubs"
    assert "implemented" in doc, "Docstring should describe implementation status"


def test_ped_turn_rate_wraps_heading_delta_at_pi_boundary() -> None:
    """Pedestrian turn rates use the shared half-open angle convention."""
    headings = np.array([math.pi - 0.1, -math.pi + 0.1])
    ped_vel = np.stack([np.cos(headings), np.sin(headings)], axis=1)[:, np.newaxis, :]

    turn_rate = metrics_mod._ped_turn_rate_magnitude(ped_vel, dt=1.0)

    assert turn_rate.shape == (1, 1)
    assert turn_rate[0, 0] == pytest.approx(0.2)


def test_metrics_keys_empty_crowd():
    """Verify compute_all_metrics returns all standard metric keys even when crowd is empty."""
    ep = _make_episode(T=5, K=0)
    values = compute_all_metrics(ep, horizon=10)
    for name in METRIC_NAMES:
        assert name in values, f"Missing metric key {name}"


def test_metrics_keys_all_collisions():
    """Verify collision and clearance metric counts when robot and pedestrians strictly overlap."""
    ep = _make_episode(T=5, K=3)
    # Overwrite positions to simulate overlap (robot at origin, peds too)
    ep.peds_pos[:] = 0.0
    values = compute_all_metrics(ep, horizon=10)
    for name in METRIC_NAMES:
        assert name in values
    # Collisions every timestep -> collisions == T
    assert values["collisions"] == 5
    assert values["ped_collision_count"] == 5
    assert values["obstacle_collision_count"] == 0
    assert values["total_collision_count"] == 5
    # Near misses zero because all are strict collisions
    assert values["near_misses"] == 0
    # Min distance is center-to-center; clearances are tracked separately.
    assert values["min_distance"] == pytest.approx(0.0)
    assert values["mean_distance"] == pytest.approx(0.0)
    assert values["min_clearance"] == pytest.approx(-DEFAULT_CONTACT_DISTANCE)
    assert values["mean_clearance"] == pytest.approx(-DEFAULT_CONTACT_DISTANCE)


def test_metrics_partial_success_flag_present():
    """Verify compute_all_metrics includes the success boolean flag."""
    ep = _make_episode(T=5, K=2)
    vals = compute_all_metrics(ep, horizon=10)
    assert "success" in vals


def test_near_miss_region_only():
    # Craft positions so robot at origin; pedestrians are close but non-overlapping.
    """Verify near-miss counts when pedestrians are within threshold but non-overlapping."""
    T, K = 4, 2
    ep = _make_episode(T=T, K=K)
    # The near-miss band extends 0.5 m beyond the radius-sum contact boundary.
    nearest = DEFAULT_CONTACT_DISTANCE + 0.1
    ep.peds_pos[:, 0, 0] = nearest
    ep.peds_pos[:, 1, 0] = DEFAULT_CONTACT_DISTANCE + 0.4
    values = compute_all_metrics(ep, horizon=10)
    # No collisions
    assert values["collisions"] == 0
    # Near miss each timestep because min clearance 0.1 inside [0.0, 0.5).
    assert values["near_misses"] == T
    assert np.isclose(values["min_distance"], nearest)
    assert np.isclose(values["mean_distance"], nearest)
    assert np.isclose(values["min_clearance"], 0.1)
    assert np.isclose(values["mean_clearance"], 0.1)


def test_ttc_near_miss_counts_fast_approach_beyond_distance_threshold():
    """Opt-in TTC near-miss flags a fast converging pair before distance threshold crossing."""
    ep = _make_episode(T=3, K=1)
    ep.dt = 1.0
    ep.robot_pos[:, 0] = [0.0, 1.0, 2.0]
    ep.robot_vel[:, 0] = 1.0
    ep.peds_pos[:, 0, 0] = [6.0, 5.0, 4.0]

    values = compute_all_metrics(ep, horizon=3, experimental_near_miss_ttc=True)

    assert values["near_misses"] == 0.0
    assert values["min_clearance"] == pytest.approx(2.0 - DEFAULT_CONTACT_DISTANCE)
    assert values["near_misses_ttc"] == 1.0
    assert values["near_misses_ttc_status"] == "ok"
    assert values["near_miss_ttc__max_closing_speed_mps"] == pytest.approx(2.0)
    assert values["near_miss_ttc__min_ttc_s"] == pytest.approx(1.0)


def test_ttc_near_miss_ignores_slow_drift_at_equal_clearance():
    """Opt-in TTC near-miss separates slow drift from fast approach at equal clearance."""
    ep = _make_episode(T=3, K=1)
    ep.dt = 1.0
    ep.robot_pos[:, 0] = [0.0, 0.1, 0.2]
    ep.robot_vel[:, 0] = 0.1
    ep.peds_pos[:, 0, 0] = 2.2

    baseline = compute_all_metrics(ep, horizon=3)
    values = compute_all_metrics(ep, horizon=3, experimental_near_miss_ttc=True)

    assert "near_misses_ttc" not in baseline
    assert values["near_misses"] == baseline["near_misses"] == 0.0
    assert (
        values["min_clearance"]
        == baseline["min_clearance"]
        == pytest.approx(2.0 - DEFAULT_CONTACT_DISTANCE)
    )
    assert values["near_misses_ttc"] == 0.0
    assert values["near_misses_ttc_status"] == "ok"
    assert values["near_miss_ttc__max_closing_speed_mps"] == pytest.approx(0.1)
    assert values["near_miss_ttc__min_ttc_s"] == pytest.approx(20.0)


def test_mixed_collision_and_near_miss():
    # First two timesteps overlap (collision), next two are positive-clearance near-misses.
    """Verify distance and clearance metrics on mixed collision and near-miss timesteps."""
    T = 4
    ep = _make_episode(T=T, K=1)
    dists = [0.1, 0.2, 0.95, 1.05]
    for t, d in enumerate(dists):
        ep.peds_pos[t, 0, 0] = d
    values = compute_all_metrics(ep, horizon=10)
    assert values["collisions"] == 2
    assert values["near_misses"] == 2
    assert np.isclose(values["min_distance"], 0.1)
    assert np.isclose(values["mean_distance"], 0.575)
    assert np.isclose(values["min_clearance"], 0.1 - DEFAULT_CONTACT_DISTANCE)
    assert np.isclose(values["mean_clearance"], 0.575 - DEFAULT_CONTACT_DISTANCE)


def test_metrics_include_agent_collisions_in_total_collision_count():
    """Other-agent collisions should contribute to total collisions and collision summaries."""
    ep = _make_episode(T=4, K=0)
    ep.other_agents_pos = np.zeros((4, 1, 2), dtype=float)
    values = compute_all_metrics(ep, horizon=10)
    assert values["collisions"] == 4
    assert values["ped_collision_count"] == 0
    assert values["obstacle_collision_count"] == 0
    assert values["agent_collision_count"] == 4
    assert values["total_collision_count"] == 4


def test_human_collisions_honors_custom_threshold():
    """Custom center-distance thresholds should translate into clearance thresholds."""
    ep = _make_episode(T=3, K=1)
    ep.peds_pos[:, 0, 0] = 1.6
    assert human_collisions(ep) == 0.0
    assert human_collisions(ep, threshold=1.7) == 3.0


def test_success_helper_fails_on_wall_collision_like_success_rate():
    """Legacy success helper should use benchmark success semantics."""
    ep = _make_episode(T=4, K=0)
    ep.reached_goal_step = 2
    ep.obstacles = np.array([[0.0, 0.0]], dtype=float)

    assert collision_count(ep) == 4.0
    assert success_rate(ep, horizon=10) == 0.0
    assert success(ep, horizon=10) == 0.0


def test_pedestrian_collision_defaults_to_episode_radius_clearance():
    """Default pedestrian collisions should use episode footprint radii."""
    ep = _make_episode(T=3, K=1)
    radii_sum = ep.robot_radius + ep.ped_radius
    ep.peds_pos[:, 0, 0] = radii_sum - 0.01

    assert collisions(ep) == 3.0
    assert human_collisions(ep) == 3.0
    vals = compute_all_metrics(ep, horizon=10)
    assert vals["ped_collision_count"] == 3.0
    assert vals["collisions"] == 3.0
    assert vals["success"] == 0.0


def test_radius_clearance_near_miss_is_not_collision():
    """Positive clearance inside the near-miss band should not count as collision."""
    ep = _make_episode(T=3, K=1)
    ep.reached_goal_step = 2
    radii_sum = ep.robot_radius + ep.ped_radius
    ep.peds_pos[:, 0, 0] = radii_sum + 0.1

    vals = compute_all_metrics(ep, horizon=10)
    assert vals["ped_collision_count"] == 0.0
    assert vals["collisions"] == 0.0
    assert vals["near_misses"] == 3.0
    assert vals["success"] == 1.0


def test_success_and_time_to_goal_norm_success_case():
    # Robot moves linearly to goal without collisions
    """Verify success flag, time-to-goal normalization, and path efficiency for direct goal navigation."""
    T = 6
    ep = _make_episode(T=T, K=0)
    # Create linear motion towards goal x=5.0 reached at step 5 (< horizon 10)
    xs = np.linspace(0, 5.0, T)
    ep.robot_pos[:, 0] = xs
    ep.reached_goal_step = 5
    vals = compute_all_metrics(ep, horizon=10)
    assert vals["success"] == 1.0
    assert np.isclose(vals["time_to_goal_norm"], 6 / 10)
    # path_efficiency should be 1 for straight line
    assert np.isclose(vals["path_efficiency"], 1.0)


def test_time_to_goal_metrics_fail_closed_when_success_metadata_is_inconsistent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Successful status without a goal step raises explicitly instead of relying on ``assert``."""
    ep = _make_episode(T=4, K=0)
    monkeypatch.setattr(metrics_mod, "success_rate", lambda *_args, **_kwargs: 1.0)

    for time_metric in (metrics_mod.time_to_goal_norm, metrics_mod.time_to_goal_norm_success_only):
        with pytest.raises(RuntimeError, match="successful episode has no recorded goal step"):
            time_metric(ep, horizon=10)


def test_time_to_goal_nan_when_goal_not_reached():
    """Verify time_to_goal returns NaN when goal was not reached."""
    ep = _make_episode(T=4, K=0)
    ep.reached_goal_step = None
    assert math.isnan(time_to_goal(ep))


def test_success_only_time_to_goal_metrics_flag_validity() -> None:
    """Success-only time metrics should expose explicit validity flags."""
    ep = _make_episode(T=6, K=0)
    ep.robot_pos[:, 0] = np.linspace(0, 5.0, 6)
    ep.reached_goal_step = 5
    vals = compute_all_metrics(ep, horizon=10, shortest_path_len=5.0, robot_max_speed=1.0)
    assert np.isclose(vals["time_to_goal_norm_success_only"], 0.6)
    assert vals["time_to_goal_success_only_valid"] == 1.0
    assert np.isclose(vals["time_to_goal_ideal_ratio"], 0.12)
    assert vals["time_to_goal_ideal_ratio_valid"] == 1.0


def test_success_only_time_to_goal_metrics_drop_on_failure() -> None:
    """Failed episodes should keep validity false and omit NaN success-only values."""
    ep = _make_episode(T=6, K=1)
    ep.reached_goal_step = 5
    ep.peds_pos[:, 0, 0] = 0.0  # force collision -> failure
    raw = compute_all_metrics(ep, horizon=10, shortest_path_len=5.0, robot_max_speed=1.0)
    assert math.isnan(raw["time_to_goal_norm_success_only"])
    assert raw["time_to_goal_success_only_valid"] == 0.0
    metrics = post_process_metrics(raw, snqi_weights=None, snqi_baseline=None)
    assert metrics["time_to_goal_success_only_valid"] is False
    assert "time_to_goal_norm_success_only" not in metrics
    assert metrics["time_to_goal_ideal_ratio_valid"] is False
    assert "time_to_goal_ideal_ratio" not in metrics


def test_evaluate_stability_margin_flags_rollover_threshold() -> None:
    """TWV stability margin should clamp to zero at the critical lateral acceleration."""
    critical_yaw_rate = 9.81 * (0.8 / (2.0 * 0.6)) * (0.5 / 1.2)

    assert evaluate_stability_margin(1.0, 0.0) == pytest.approx(1.0)
    assert evaluate_stability_margin(1.0, critical_yaw_rate) == pytest.approx(0.0)
    assert evaluate_stability_margin(1.0, critical_yaw_rate * 2.0) == pytest.approx(0.0)


def test_rollover_metrics_are_disabled_by_default() -> None:
    """Default metric output should not affect existing evidence surfaces."""
    ep = _make_episode(T=4, K=0)
    ep.robot_vel[:, 0] = 1.0

    vals = compute_all_metrics(ep, horizon=10)

    assert "rollover_critical_count" not in vals
    assert "rollover_min_stability_margin" not in vals


def test_rollover_metrics_emit_critical_event_when_enabled() -> None:
    """Opt-in TWV instrumentation should expose critical events beside counters."""
    ep = _make_episode(T=4, K=0)
    ep.robot_vel[:, 0] = 2.0
    ep.episode_metadata = {
        "rollover_stability": {
            "enabled": True,
            "yaw_rate": 3.0,
            "t_w": 0.8,
            "L": 1.2,
            "h_c": 0.6,
            "a": 0.5,
        }
    }

    vals = compute_all_metrics(ep, horizon=10)

    assert vals["rollover_stability_enabled"] == 1.0
    assert vals["rollover_critical"] == 1.0
    assert vals["rollover_critical_count"] == 4.0
    assert vals["rollover_critical_fraction"] == pytest.approx(1.0)
    assert vals["rollover_min_stability_margin"] == pytest.approx(0.0)
    assert vals["rollover_lateral_accel_abs_max"] == pytest.approx(6.0)
    assert vals["rollover_event"] == metrics_mod.ROLLOVER_CRITICAL_EVENT


def test_post_process_metrics_preserves_rollover_counters() -> None:
    """Campaign-table rows should keep rollover counters and boolean flags."""
    raw = {
        "success": 1.0,
        "rollover_stability_enabled": 1.0,
        "rollover_critical": 1.0,
        "rollover_critical_count": 2.0,
        "rollover_min_stability_margin": 0.0,
        "rollover_event": metrics_mod.ROLLOVER_CRITICAL_EVENT,
    }

    metrics = post_process_metrics(raw, snqi_weights=None, snqi_baseline=None)

    assert metrics["rollover_stability_enabled"] is True
    assert metrics["rollover_critical"] is True
    assert metrics["rollover_critical_count"] == 2
    assert metrics["rollover_min_stability_margin"] == 0.0
    assert metrics["rollover_event"] == metrics_mod.ROLLOVER_CRITICAL_EVENT


def test_clear_tracking_metrics_are_disabled_by_default() -> None:
    """CLEAR tracking columns should not appear unless metadata opts in."""
    ep = _make_episode(T=5, K=1)

    vals = compute_all_metrics(ep, horizon=10)

    assert "clear_tracking_enabled" not in vals
    assert "clear_mota" not in vals


def test_clear_tracking_metrics_emit_from_episode_metadata() -> None:
    """Opt-in CLEAR metadata should become flat campaign metric columns."""
    ep = _make_episode(T=5, K=1)
    ep.episode_metadata = {
        "clear_tracking_uncertainty": {
            "enabled": True,
            "ground_truth_count": 2,
            "detection_count": 1,
            "missed_detection_count": 1,
            "false_positive_count": 0,
            "id_switch_count": 0,
            "mota": 0.5,
            "motp_m": 0.25,
            "motp_match_count": 1,
        }
    }

    vals = compute_all_metrics(ep, horizon=10)

    assert vals["clear_tracking_enabled"] == 1.0
    assert vals["clear_mota"] == pytest.approx(0.5)
    assert vals["clear_motp_m"] == pytest.approx(0.25)
    assert vals["clear_missed_detection_count"] == 1.0


def test_post_process_metrics_adds_clear_tracking_block() -> None:
    """Post-processing should preserve CLEAR diagnostics as a structured block."""
    metrics = post_process_metrics(
        {
            "success": 1.0,
            "collisions": 0.0,
            "clear_tracking_enabled": 1.0,
            "clear_ground_truth_count": 2.0,
            "clear_detection_count": 1.0,
            "clear_missed_detection_count": 1.0,
            "clear_false_positive_count": 0.0,
            "clear_id_switch_count": 0.0,
            "clear_mota": 0.5,
            "clear_motp_m": 0.25,
            "clear_motp_match_count": 1.0,
        },
        snqi_weights=None,
        snqi_baseline=None,
    )

    block = metrics["clear_tracking_uncertainty"]
    assert block["schema_version"] == "clear-tracking-metrics.v1"
    assert block["mota"] == 0.5
    assert block["motp_m"] == 0.25
    assert block["counts"]["missed_detections"] == 1.0
    assert "not calibrated real-sensor evidence" in block["claim_boundary"]


def test_success_failure_due_to_collision():
    """Verify collision results in failure flag and penalty time_to_goal_norm."""
    T = 5
    ep = _make_episode(T=T, K=1)
    # Robot moves, but pedestrian collides at step 1
    ep.robot_pos[:, 0] = np.linspace(0, 1.0, T)
    ep.peds_pos[:, 0, 0] = 0.0  # always at origin -> collision early
    ep.reached_goal_step = 4
    vals = compute_all_metrics(ep, horizon=10)
    assert vals["collisions"] > 0
    assert vals["success"] == 0.0
    assert vals["time_to_goal_norm"] == 1.0  # failure case


def test_path_efficiency_curved_path_less_than_one():
    # Robot zig-zags to goal increasing actual length
    """Verify path efficiency is less than 1.0 when robot trajectory zig-zags."""
    T = 6
    ep = _make_episode(T=T, K=0)
    # Start (0,0) to goal (5,0); zig zag in y
    xs = np.linspace(0, 5.0, T)
    ys = np.array([0, 0.5, -0.5, 0.5, -0.5, 0])
    ep.robot_pos[:, 0] = xs
    ep.robot_pos[:, 1] = ys
    ep.reached_goal_step = 5
    vals = compute_all_metrics(ep, horizon=10)
    straight = 5.0
    # Recompute actual path length for assertion reference
    diffs = ep.robot_pos[1:] - ep.robot_pos[:-1]
    actual = np.linalg.norm(diffs, axis=1).sum()
    expected_eff = min(1.0, straight / actual)
    assert np.isclose(vals["path_efficiency"], expected_eff)


def test_force_metrics_basic():
    """Verify force quantile metrics, exceed events, and comfort exposure bounds."""
    T, K = 5, 3
    ep = _make_episode(T=T, K=K)
    # Populate forces with increasing pattern
    for t in range(T):
        for k in range(K):
            ep.ped_forces[t, k] = np.array([t + 1, k + 1])  # magnitude grows
    ep.robot_ped_forces = ep.ped_forces.copy()
    vals = compute_all_metrics(ep, horizon=10)
    # Quantiles should be finite
    assert (
        np.isfinite(vals["force_q50"])
        and np.isfinite(vals["force_q90"])
        and np.isfinite(vals["force_q95"])
    )
    # Some robot-force samples exceed the comfort threshold.
    assert vals["force_exceed_events"] > 0
    # Comfort exposure normalized in [0,1]
    assert 0 <= vals["comfort_exposure"] <= 1


def test_force_metrics_no_peds():
    """Verify force quantiles and exposure default to NaN or zero when no pedestrians exist."""
    ep = _make_episode(T=4, K=0)
    vals = compute_all_metrics(ep, horizon=10)
    assert np.isnan(vals["force_q50"])  # no pedestrians
    assert vals["force_exceed_events"] == 0
    assert vals["comfort_exposure"] == 0


def test_per_ped_force_quantiles_no_peds():
    """T001: Verify K=0 returns NaN for all per-ped quantile keys."""
    ep = _make_episode(T=4, K=0)
    vals = compute_all_metrics(ep, horizon=10)
    assert np.isnan(vals["ped_force_q50"]), "Expected NaN for ped_force_q50 with no peds"
    assert np.isnan(vals["ped_force_q90"]), "Expected NaN for ped_force_q90 with no peds"
    assert np.isnan(vals["ped_force_q95"]), "Expected NaN for ped_force_q95 with no peds"


def test_per_ped_force_quantiles_single_ped():
    """T002: Verify single ped quantiles equal that pedestrian's individual quantiles."""
    T, K = 5, 1
    ep = _make_episode(T=T, K=K)
    # Single ped with varying forces: magnitudes will be [1, 5, 10, 5, 1]
    forces = [1.0, 5.0, 10.0, 5.0, 1.0]
    for t, mag in enumerate(forces):
        ep.ped_forces[t, 0] = np.array([mag, 0.0])  # Force in x direction only

    vals = compute_all_metrics(ep, horizon=10)

    # For single ped, per-ped quantiles should equal individual quantiles
    # Expected quantiles of [1, 5, 10, 5, 1]: q50=5, q90=9.5, q95=9.75
    expected_q50 = np.quantile(forces, 0.5)
    expected_q90 = np.quantile(forces, 0.9)
    expected_q95 = np.quantile(forces, 0.95)

    assert np.isclose(vals["ped_force_q50"], expected_q50), (
        f"Expected ped_force_q50={expected_q50}, got {vals['ped_force_q50']}"
    )
    assert np.isclose(vals["ped_force_q90"], expected_q90), (
        f"Expected ped_force_q90={expected_q90}, got {vals['ped_force_q90']}"
    )
    assert np.isclose(vals["ped_force_q95"], expected_q95), (
        f"Expected ped_force_q95={expected_q95}, got {vals['ped_force_q95']}"
    )


def test_per_ped_force_quantiles_multi_ped_varying():
    """T003: Verify multi-ped with varying forces shows per-ped mean differs from aggregated."""
    T, K = 3, 3
    ep = _make_episode(T=T, K=K)

    # Ped 0: consistently high forces [10, 10, 10]
    # Ped 1, 2: consistently low forces [1, 1, 1]
    for t in range(T):
        ep.ped_forces[t, 0] = np.array([10.0, 0.0])
        ep.ped_forces[t, 1] = np.array([1.0, 0.0])
        ep.ped_forces[t, 2] = np.array([1.0, 0.0])

    vals = compute_all_metrics(ep, horizon=10)

    # Per-ped medians: ped0=10, ped1=1, ped2=1 → mean = (10+1+1)/3 = 4
    expected_per_ped_median = (10.0 + 1.0 + 1.0) / 3.0
    assert np.isclose(vals["ped_force_q50"], expected_per_ped_median), (
        f"Expected per-ped median ~{expected_per_ped_median}, got {vals['ped_force_q50']}"
    )

    # Aggregated median (existing force_q50) should be 1.0 (6 samples of 1, 3 samples of 10)
    # This demonstrates the difference between per-ped and aggregated approaches
    assert vals["force_q50"] == 1.0, "Aggregated median should be 1.0"
    assert vals["ped_force_q50"] > vals["force_q50"], (
        "Per-ped median should be higher than aggregated median in this case"
    )


def test_per_ped_force_quantiles_all_identical():
    """T004: Verify all identical forces yield identical quantiles."""
    T, K = 4, 2
    ep = _make_episode(T=T, K=K)

    # All forces = 5.0
    for t in range(T):
        for k in range(K):
            ep.ped_forces[t, k] = np.array([5.0, 0.0])

    vals = compute_all_metrics(ep, horizon=10)

    # All quantiles should equal 5.0
    assert np.isclose(vals["ped_force_q50"], 5.0), f"Expected 5.0, got {vals['ped_force_q50']}"
    assert np.isclose(vals["ped_force_q90"], 5.0), f"Expected 5.0, got {vals['ped_force_q90']}"
    assert np.isclose(vals["ped_force_q95"], 5.0), f"Expected 5.0, got {vals['ped_force_q95']}"


def test_per_ped_force_quantiles_in_compute_all():
    """T005: Verify keys present in compute_all_metrics output."""
    T, K = 3, 2
    ep = _make_episode(T=T, K=K)

    # Populate forces to ensure metrics treat data as present
    ep.ped_forces[..., 0] = 1.0

    vals = compute_all_metrics(ep, horizon=10)

    # Verify all three keys are present
    assert "ped_force_q50" in vals, "ped_force_q50 key missing from metrics"
    assert "ped_force_q90" in vals, "ped_force_q90 key missing from metrics"
    assert "ped_force_q95" in vals, "ped_force_q95 key missing from metrics"

    # Verify values are finite (not NaN) since we have pedestrians
    assert np.isfinite(vals["ped_force_q50"]), "ped_force_q50 should be finite with K>0"
    assert np.isfinite(vals["ped_force_q90"]), "ped_force_q90 should be finite with K>0"
    assert np.isfinite(vals["ped_force_q95"]), "ped_force_q95 should be finite with K>0"


def test_per_ped_force_quantiles_handles_missing_timesteps():
    """T015: Pedestrian appears mid-episode; NaNs for missing timesteps are ignored."""

    T, K = 4, 1
    ep = _make_episode(T=T, K=K)
    ep.ped_forces[:] = np.nan
    ep.ped_forces[2, 0] = np.array([5.0, 0.0])
    ep.ped_forces[3, 0] = np.array([7.0, 0.0])

    vals = compute_all_metrics(ep, horizon=10)
    # Quantiles should ignore NaNs from early timesteps and use the available samples.
    assert np.isclose(vals["ped_force_q50"], 6.0)
    assert np.isfinite(vals["ped_force_q90"])


def test_per_ped_force_quantiles_perf_smoke():
    """T016: Performance smoke for large (T=1000, K=50) array.

    Use the fastest timing across a few back-to-back runs to reduce flakiness when
    the full xdist suite is contending for CPU on shared CI workers.
    """

    T, K = 1000, 50
    ep = _make_episode(T=T, K=K)
    rng = np.random.default_rng(0)
    ep.ped_forces = rng.standard_normal((T, K, 2))

    timings: list[float] = []
    out = {}
    for _ in range(5):
        start = time.perf_counter()
        out = metrics_mod.per_ped_force_quantiles(ep)
        timings.append(time.perf_counter() - start)
    elapsed = min(timings)

    assert elapsed < 0.05, f"per_ped_force_quantiles too slow: {elapsed:.4f}s"
    assert all(np.isfinite(v) for v in out.values())


def test_episode_schema_accepts_ped_force_metrics():
    """T017: Episode schema validation with ped_force_* metrics present."""

    ep = _make_episode(T=3, K=1)
    ep.ped_forces[..., 0] = 2.0  # ensure finite force data
    metrics = compute_all_metrics(ep, horizon=5)
    collision = metrics.get("collisions", 0.0) > 0.0
    record = {
        "version": "v1",
        "episode_id": "demo-1",
        "scenario_id": "sc-demo",
        "seed": 123,
        "metrics": metrics,
        "termination_reason": "collision" if collision else "max_steps",
        "outcome": {
            "route_complete": False,
            "collision_event": collision,
            "timeout_event": not collision,
        },
        "integrity": {"contradictions": []},
        "timing": {"steps_per_second": 1.0},
    }
    schema_path = (
        Path(__file__).parents[1] / "robot_sf" / "benchmark" / "schemas" / "episode.schema.v1.json"
    )
    EpisodeSchema(schema_path).validate_episode_data(record)


def test_force_metrics_missing_force_data_flagged():
    """Force metrics return NaN when pedestrian force data is absent."""

    ep = _make_episode(T=4, K=2)  # ped_forces default to zeros (treated as missing)
    vals = compute_all_metrics(ep, horizon=10)

    assert math.isnan(vals["force_q50"])
    assert math.isnan(vals["ped_force_q50"])
    assert math.isnan(vals["force_exceed_events"])
    assert math.isnan(vals["comfort_exposure"])


def test_energy_and_jerk_mean():
    """Verify cumulative acceleration energy and mean jerk calculation."""
    T = 6
    ep = _make_episode(T=T, K=0)
    # Construct acceleration as linearly increasing in x: a_t = t
    for t in range(T):
        ep.robot_acc[t, 0] = t
    vals = compute_all_metrics(ep, horizon=10)
    # Energy = sum |a_t| = sum_{t=0}^{5} t = 15
    assert np.isclose(vals["energy"], 15.0)
    # Acceleration increases by 1m/s^2 every 0.1s: jerk is 10m/s^3.
    assert np.isclose(vals["jerk_mean"], 10.0)


def test_curvature_mean():
    """Verify mean curvature computation on a circular arc trajectory."""
    T = 6
    ep = _make_episode(T=T, K=0)

    # Create a simple circular arc path for known curvature
    # For a circle of radius R, curvature κ = 1/R
    R = 2.0  # radius

    # Generate positions for a quarter circle
    angles = np.linspace(0, np.pi / 2, T)
    for t in range(T):
        ep.robot_pos[t, 0] = R * np.cos(angles[t])
        ep.robot_pos[t, 1] = R * np.sin(angles[t])

    vals = compute_all_metrics(ep, horizon=10)

    # For a circle of radius 2, expected curvature should be 1/2 = 0.5
    # Due to discrete approximation, we allow some tolerance
    expected_curvature = 1.0 / R
    assert vals["curvature_mean"] > 0.0, "Curvature should be positive for curved path"
    assert abs(vals["curvature_mean"] - expected_curvature) < 0.5, (
        f"Expected curvature ~{expected_curvature}, got {vals['curvature_mean']}"
    )


def test_curvature_mean_straight_line():
    """Verify mean curvature is zero for a straight-line trajectory."""
    T = 6
    ep = _make_episode(T=T, K=0)

    # Create a straight line path (zero curvature)
    for t in range(T):
        ep.robot_pos[t, 0] = t * 1.0  # moving in x direction
        ep.robot_pos[t, 1] = 0.0  # constant y

    vals = compute_all_metrics(ep, horizon=10)

    # Straight line should have zero curvature
    assert np.isclose(vals["curvature_mean"], 0.0, atol=1e-6), (
        f"Expected zero curvature for straight line, got {vals['curvature_mean']}"
    )


def test_curvature_mean_insufficient_points():
    # Test with fewer than 4 points (should return 0.0)
    """Verify mean curvature returns 0.0 when trajectory has fewer than 4 points."""
    T = 3
    ep = _make_episode(T=T, K=0)

    vals = compute_all_metrics(ep, horizon=10)

    # Should return 0.0 for insufficient points
    assert vals["curvature_mean"] == 0.0, (
        f"Expected 0.0 for insufficient points, got {vals['curvature_mean']}"
    )


def test_curvature_mean_invalid_dt_zero():
    # dt == 0 should safely return 0.0
    """Verify mean curvature safely returns 0.0 when timestep dt is zero."""
    T = 6
    ep = _make_episode(T=T, K=0)
    ep.dt = 0.0
    # simple motion
    ep.robot_pos[:, 0] = np.linspace(0, 1.0, T)
    vals = compute_all_metrics(ep, horizon=10)
    assert vals["curvature_mean"] == 0.0


def test_curvature_mean_invalid_dt_nan():
    # dt NaN should safely return 0.0
    """Verify mean curvature safely returns 0.0 when timestep dt is NaN."""
    T = 6
    ep = _make_episode(T=T, K=0)
    ep.dt = float("nan")
    ep.robot_pos[:, 0] = np.linspace(0, 1.0, T)
    vals = compute_all_metrics(ep, horizon=10)
    assert vals["curvature_mean"] == 0.0


def test_force_gradient_requires_grid():
    """Verify force gradient metric returns NaN when force field grid is not provided."""
    ep = _make_episode(T=3, K=1)
    vals = compute_all_metrics(ep, horizon=10)
    assert math.isnan(vals["force_gradient_norm_mean"])


def test_force_gradient_norm_mean():
    # Create a simple linear force field Fx = x, Fy = y so |F| = sqrt(x^2+y^2).
    # Gradient norm of |F| is 1 everywhere except at origin where it's undefined (we exclude by path).
    """Verify mean force gradient norm calculation along trajectory across a force field grid."""
    nx, ny = 6, 4
    xs = np.linspace(0, 5, nx)
    ys = np.linspace(0, 3, ny)
    X, Y = np.meshgrid(xs, ys)
    Fx = X.copy()
    Fy = Y.copy()
    T = 5
    ep = _make_episode(T=T, K=0)
    # path along diagonal away from origin to avoid singularity at (0,0)
    ep.robot_pos[:, 0] = np.linspace(0.5, 4.5, T)
    ep.robot_pos[:, 1] = np.linspace(0.5, 2.5, T)
    ep.force_field_grid = {"X": X, "Y": Y, "Fx": Fx, "Fy": Fy}
    vals = compute_all_metrics(ep, horizon=10)
    g = vals["force_gradient_norm_mean"]
    # Expect close to 1
    assert np.isfinite(g)
    assert 0.9 <= g <= 1.1


def test_bilinear_many_matches_scalar_contract():
    """Vectorized bilinear interpolation should match scalar samples and NaN handling."""
    xs = np.linspace(-2.0, 3.0, 8)
    ys = np.linspace(1.0, 5.0, 7)
    X, Y = np.meshgrid(xs, ys)
    V = X * 0.75 - Y * 0.25 + X * Y * 0.1
    points = np.array(
        [
            [-2.0, 1.0],
            [-1.3, 1.7],
            [0.5, 3.4],
            [3.0, 5.0],
            [-2.1, 3.0],
            [2.0, 5.1],
            [np.nan, 2.0],
        ],
    )

    expected = np.array(
        [metrics_mod._bilinear(float(x), float(y), X, Y, V) for x, y in points],
    )
    actual = metrics_mod._bilinear_many(points[:, 0], points[:, 1], X, Y, V)

    np.testing.assert_allclose(actual, expected, equal_nan=True, rtol=1e-12, atol=1e-12)


def test_experimental_ped_impact_metrics_are_opt_in() -> None:
    """Experimental pedestrian-impact keys should only appear when explicitly enabled."""
    ep = _make_episode(T=8, K=1)
    ep.peds_pos[:, 0, 0] = 1.0

    base = compute_all_metrics(ep, horizon=10)
    assert not any(key.startswith("ped_impact_") for key in base)
    assert not any(key.startswith("social_proxemic_") for key in base)
    assert not any(key.startswith("human_proxy_") for key in base)
    assert "human_discomfort_exposure_m_s" not in base

    enabled = compute_all_metrics(ep, horizon=10, experimental_ped_impact=True)
    assert "ped_impact_radius_m" in enabled
    assert "ped_impact_window_steps" in enabled
    assert "ped_impact_accel_delta_valid" in enabled
    assert "ped_impact_turn_rate_delta_valid" in enabled
    assert "social_proxemic_radius_m" in enabled
    assert "social_proxemic_intrusion_steps" in enabled

    custom_radius = compute_all_metrics(
        ep,
        horizon=10,
        experimental_ped_impact=True,
        social_proxemic_radius_m=0.75,
    )
    assert custom_radius["social_proxemic_radius_m"] == 0.75


def test_experimental_human_interaction_proxy_metrics_are_opt_in() -> None:
    """Human-centered interaction proxy keys should only appear when explicitly enabled."""
    ep = _make_episode(T=4, K=1)
    ep.peds_pos[:, 0, 0] = 1.0

    base = compute_all_metrics(ep, horizon=4)
    assert "human_proxy_proxemic_radius_m" not in base

    enabled = compute_all_metrics(ep, horizon=4, experimental_human_interaction_proxy=True)
    assert enabled["human_proxy_available"] == 1.0
    assert enabled["human_proxy_proxemic_radius_m"] == 1.2
    assert enabled["human_proxy_yield_speed_mps"] == 0.15
    assert "human_discomfort_exposure_m_s" in enabled


def test_experimental_human_interaction_proxy_fixture() -> None:
    """Human-interaction proxies should follow documented formulas on a crafted trajectory."""
    ep = _make_episode(T=4, K=1)
    ep.dt = 0.5
    ep.robot_pos[:] = 0.0
    ep.robot_vel[:, 0] = np.array([1.0, 0.8, 0.05, 0.0])
    radii_sum = ep.robot_radius + ep.ped_radius
    clearances = np.array([1.5, 0.5, 0.1, 2.0])
    ep.peds_pos[:, 0, 0] = radii_sum + clearances
    ep.peds_pos[:, 0, 1] = np.array([0.0, 0.4, -0.4, 0.0])

    vals = compute_all_metrics(
        ep,
        horizon=4,
        experimental_human_interaction_proxy=True,
        social_proxemic_radius_m=1.2,
        human_proxy_yield_speed_mps=0.1,
    )

    assert vals["human_proxy_available"] == 1.0
    assert vals["human_proxy_ped_count"] == 1.0
    assert vals["human_proxy_timestep_count"] == 4.0
    center_distances = np.linalg.norm(ep.peds_pos[:, 0, :] - ep.robot_pos, axis=1)
    actual_clearances = center_distances - radii_sum
    expected_exposure = np.sum(np.maximum(1.2 - actual_clearances, 0.0)) * ep.dt
    assert vals["human_discomfort_exposure_m_s"] == pytest.approx(expected_exposure)
    assert vals["intrusion_duration_s"] == pytest.approx(1.0)
    assert vals["time_to_yield_s"] == pytest.approx(0.5)
    assert vals["robot_yield_distance_m"] == pytest.approx(center_distances[2])
    assert vals["pedestrian_path_deviation_proxy_m"] > 0.0
    assert vals["group_split_intrusion_available"] == 0.0


def test_experimental_human_interaction_proxy_handles_empty_crowd() -> None:
    """Human-interaction proxies should expose unavailable status for K=0."""
    ep = _make_episode(T=4, K=0)
    vals = compute_all_metrics(ep, horizon=4, experimental_human_interaction_proxy=True)

    assert vals["human_proxy_available"] == 0.0
    assert vals["human_proxy_ped_count"] == 0.0
    assert vals["human_proxy_timestep_count"] == 4.0
    assert vals["human_discomfort_exposure_m_s"] == 0.0
    assert vals["intrusion_duration_s"] == 0.0
    assert math.isnan(vals["time_to_yield_s"])
    assert math.isnan(vals["robot_yield_distance_m"])
    assert math.isnan(vals["pedestrian_path_deviation_proxy_m"])


def test_experimental_social_acceptability_proxemic_intrusion() -> None:
    """Proxemic intrusion should summarize personal-space clearance violations."""
    ep = _make_episode(T=4, K=1)
    ep.dt = 0.5
    ep.robot_pos[:] = 0.0
    radii_sum = ep.robot_radius + ep.ped_radius
    clearances = np.array([1.5, 0.5, 0.1, 2.0])
    ep.peds_pos[:, 0, 0] = radii_sum + clearances

    vals = compute_all_metrics(ep, horizon=4, experimental_ped_impact=True)

    assert vals["social_proxemic_available"] == 1.0
    assert vals["social_proxemic_radius_m"] == 1.2
    assert vals["social_proxemic_ped_count"] == 1.0
    assert vals["social_proxemic_intrusion_steps"] == 2.0
    assert vals["social_proxemic_intrusion_frac"] == 0.5
    assert vals["social_proxemic_min_clearance_m"] == pytest.approx(0.1)
    assert vals["social_proxemic_intrusion_area_m_s"] == pytest.approx(0.9)


def test_experimental_social_acceptability_handles_empty_crowd() -> None:
    """Proxemic pilot metrics should expose unavailable status for K=0."""
    ep = _make_episode(T=4, K=0)
    vals = compute_all_metrics(ep, horizon=4, experimental_ped_impact=True)

    assert vals["social_proxemic_available"] == 0.0
    assert vals["social_proxemic_ped_count"] == 0.0
    assert vals["social_proxemic_intrusion_steps"] == 0.0
    assert vals["social_proxemic_intrusion_frac"] == 0.0
    assert vals["social_proxemic_intrusion_area_m_s"] == 0.0
    assert math.isnan(vals["social_proxemic_min_clearance_m"])


def test_experimental_ped_impact_near_vs_far_deltas() -> None:
    """Near-vs-far split should expose positive disturbance deltas for a crafted trajectory."""
    ep = _make_episode(T=12, K=1)
    ep.dt = 0.1

    # Keep robot static at origin.
    ep.robot_pos[:] = 0.0

    # Far segment: smooth straight walk (distance > 2m).
    ep.peds_pos[:6, 0, 0] = np.linspace(4.0, 3.0, 6)
    ep.peds_pos[:6, 0, 1] = 0.0
    # Near segment: zig-zag close to robot (distance <= 2m) to induce
    # larger acceleration and heading-rate changes.
    ep.peds_pos[6:, 0, 0] = np.linspace(1.4, 1.1, 6)
    ep.peds_pos[6:, 0, 1] = np.array([0.20, -0.20, 0.25, -0.25, 0.20, -0.20])

    vals = compute_all_metrics(
        ep,
        horizon=12,
        experimental_ped_impact=True,
        ped_impact_radius_m=2.0,
        ped_impact_window_steps=1,
    )
    assert vals["ped_impact_accel_delta_valid"] == 1.0
    assert vals["ped_impact_turn_rate_delta_valid"] == 1.0
    assert vals["ped_impact_near_samples"] > 0.0
    assert vals["ped_impact_far_samples"] > 0.0
    assert vals["ped_impact_accel_delta_mean"] > 0.0
    assert vals["ped_impact_turn_rate_delta_mean"] > 0.0


def test_post_process_metrics_adds_schema_backed_pedestrian_impact_block() -> None:
    """Post-processing should preserve flat keys and add the structured metric block."""
    metrics = post_process_metrics(
        {
            "success": 1.0,
            "collisions": 0.0,
            "ped_impact_radius_m": 2.0,
            "ped_impact_window_steps": 1.0,
            "ped_impact_ped_count": 1.0,
            "ped_impact_near_samples": 4.0,
            "ped_impact_far_samples": 5.0,
            "ped_impact_near_sample_frac": 4.0 / 9.0,
            "ped_impact_accel_delta_mean": 0.75,
            "ped_impact_accel_delta_median": 0.70,
            "ped_impact_accel_delta_valid": 1.0,
            "ped_impact_turn_rate_delta_mean": 0.20,
            "ped_impact_turn_rate_delta_median": 0.18,
            "ped_impact_turn_rate_delta_valid": 1.0,
        },
        snqi_weights=None,
        snqi_baseline=None,
    )

    assert metrics["ped_impact_accel_delta_mean"] == 0.75
    block = metrics["pedestrian_impact"]
    assert block["schema_version"] == "pedestrian-impact.v1"
    assert block["parameters"] == {"near_radius_m": 2.0, "window_steps": 1}
    assert block["sample_counts"]["near_samples"] == 4
    assert block["units"]["accel"] == "m/s^2"
    assert block["canonical_reductions"]["accel_delta_mean"] == 0.75
    assert block["canonical_reductions"]["turn_rate_delta_mean"] == 0.20
    assert "interpretation" not in block


def test_post_process_metrics_adds_social_acceptability_pilot_block() -> None:
    """Post-processing should expose proxemic pilot metrics with exploratory provenance."""
    metrics = post_process_metrics(
        {
            "success": 1.0,
            "collisions": 0.0,
            "social_proxemic_available": 1.0,
            "social_proxemic_radius_m": 1.2,
            "social_proxemic_ped_count": 2.0,
            "social_proxemic_intrusion_steps": 3.0,
            "social_proxemic_intrusion_frac": 0.25,
            "social_proxemic_intrusion_area_m_s": 0.8,
            "social_proxemic_min_clearance_m": 0.15,
        },
        snqi_weights=None,
        snqi_baseline=None,
    )

    assert metrics["social_proxemic_intrusion_steps"] == 3
    assert metrics["social_proxemic_ped_count"] == 2
    block = metrics["social_acceptability"]
    assert block["schema_version"] == "social-acceptability-pilot.v1"
    assert block["status"] == "exploratory"
    assert block["parameters"] == {"proxemic_radius_m": 1.2}
    assert block["sample_counts"] == {"pedestrians": 2, "timesteps": 3}
    assert block["proxemic"]["intrusion_area_m_s"] == 0.8
    assert "not a replacement for SNQI" in block["interpretation"]


def test_post_process_metrics_adds_human_interaction_proxy_block() -> None:
    """Post-processing should expose human-interaction proxies with claim boundaries."""
    metrics = post_process_metrics(
        {
            "success": 1.0,
            "collisions": 0.0,
            "human_proxy_available": 1.0,
            "human_proxy_proxemic_radius_m": 1.2,
            "human_proxy_yield_speed_mps": 0.1,
            "human_proxy_ped_count": 2.0,
            "human_proxy_timestep_count": 4.0,
            "human_discomfort_exposure_m_s": 0.9,
            "intrusion_duration_s": 1.0,
            "time_to_yield_s": 0.5,
            "robot_yield_distance_m": 1.5,
            "pedestrian_path_deviation_proxy_m": 0.25,
            "group_split_intrusion_available": 0.0,
        },
        snqi_weights=None,
        snqi_baseline=None,
    )

    assert metrics["human_proxy_available"] is True
    assert metrics["human_proxy_ped_count"] == 2
    block = metrics["human_interaction_proxy"]
    assert block["schema_version"] == "human-interaction-proxy.v1"
    assert block["status"] == "simulation_proxy"
    assert block["parameters"] == {"proxemic_radius_m": 1.2, "yield_speed_mps": 0.1}
    assert block["sample_counts"] == {"pedestrians": 2, "timesteps": 4}
    assert block["canonical_reductions"]["time_to_yield_s"] == 0.5
    assert block["canonical_reductions"]["group_split_intrusion_available"] is False
    assert "human-subject" in block["interpretation"]
    assert "group-membership" in block["exclusions"]["group_split_intrusion"]


def test_post_process_metrics_adds_social_mini_game_rows() -> None:
    """Social Mini-Game rows should distinguish valid zero values from unavailable metrics."""
    metrics = post_process_metrics(
        {
            "success": 1.0,
            "collisions": 0.0,
            "_episode_metadata": {"mechanism_aware_suite_id": "doorway_yield"},
            "time_to_goal_ideal_ratio": 1.25,
            "time_to_goal_ideal_ratio_valid": 1.0,
            "socnavbench_path_length_ratio": 1.4,
            "failure_to_progress": 0.0,
            "distributional_disruption": {
                "schema_version": "distributional-disruption.v1",
                "support_counts": {"slow_speed_tier": 2},
                "cohort_metrics": {"slow_speed_tier": {"displacement_mean_m": 0.2}},
            },
            "human_proxy_available": 1.0,
            "human_proxy_proxemic_radius_m": 1.2,
            "human_proxy_yield_speed_mps": 0.1,
            "human_proxy_ped_count": 2.0,
            "human_proxy_timestep_count": 4.0,
            "human_discomfort_exposure_m_s": 0.0,
        },
        snqi_weights=None,
        snqi_baseline=None,
    )

    block = metrics["social_mini_game"]
    assert block["schema_version"] == "social-mini-game-metrics.v1"
    assert block["status"] == "diagnostic"
    assert block["mechanism_family"] == "doorway_yield"
    assert "_episode_metadata" not in metrics
    rows = {row["metric"]: row for row in block["rows"]}
    assert rows["makespan_ratio"]["value"] == 1.25
    assert rows["path_deviation_ratio"]["value"] == pytest.approx(0.4)
    assert rows["deadlock_frequency"]["status"] == "available"
    assert rows["deadlock_frequency"]["value"] == 0.0
    assert rows["flow_throughput"]["status"] == "unavailable"
    assert "arrival or exit counts" in rows["flow_throughput"]["unavailable_reason"]
    assert rows["distributional_inconvenience"]["support_count"] == 2
    assert rows["invasiveness"]["status"] == "available"
    assert rows["invasiveness"]["value"] == 0.0


def test_post_process_metrics_treats_invalid_distributional_support_counts_as_zero() -> None:
    """Malformed support-count payloads should not crash or inflate diagnostic support."""
    metrics = post_process_metrics(
        {
            "success": 1.0,
            "collisions": 0.0,
            "distributional_disruption": {
                "schema_version": "distributional-disruption.v1",
                "support_counts": ["slow_speed_tier"],
                "cohort_metrics": {"slow_speed_tier": {"displacement_mean_m": 0.2}},
            },
        },
        snqi_weights=None,
        snqi_baseline=None,
    )

    rows = {row["metric"]: row for row in metrics["social_mini_game"]["rows"]}
    assert rows["distributional_inconvenience"]["status"] == "available"
    assert rows["distributional_inconvenience"]["support_count"] == 0


def test_compute_all_metrics_emits_deadlock_source_metrics() -> None:
    """Deadlock source metrics should be available to Social Mini-Game post-processing."""
    ep = _make_episode(T=8, K=0)
    vals = compute_all_metrics(ep, horizon=8)

    assert "failure_to_progress" in vals
    assert "stalled_time" in vals


def test_experimental_ped_impact_handles_empty_crowd() -> None:
    """Experimental pedestrian-impact metrics should stay stable when K=0."""
    ep = _make_episode(T=8, K=0)
    vals = compute_all_metrics(
        ep,
        horizon=8,
        experimental_ped_impact=True,
        ped_impact_radius_m=2.5,
        ped_impact_window_steps=7,
    )
    assert vals["ped_impact_ped_count"] == 0.0
    assert vals["ped_impact_near_samples"] == 0.0
    assert vals["ped_impact_far_samples"] == 0.0
    assert vals["ped_impact_near_sample_frac"] == 0.0
    assert vals["ped_impact_accel_delta_valid"] == 0.0
    assert vals["ped_impact_turn_rate_delta_valid"] == 0.0
    assert vals["ped_impact_radius_m"] == 2.5
    assert vals["ped_impact_window_steps"] == 7.0


def test_snqi_scoring():
    # Construct two metric dicts: one ideal, one poor
    """Verify SNQI composite score computation and comparative ranking for good vs bad metrics."""
    good = {
        "success": 1.0,
        "time_to_goal_norm": 0.2,
        "collisions": 0.0,
        "near_misses": 1.0,
        "comfort_exposure": 0.05,
        "force_exceed_events": 2.0,
        "jerk_mean": 0.5,
        "curvature_mean": 0.1,
    }
    bad = {
        "success": 0.0,
        "time_to_goal_norm": 1.0,
        "collisions": 8.0,
        "near_misses": 12.0,
        "comfort_exposure": 0.4,
        "force_exceed_events": 20.0,
        "jerk_mean": 3.0,
        "curvature_mean": 2.5,
    }
    baseline = {
        "collisions": {"med": 1.0, "p95": 6.0},
        "near_misses": {"med": 2.0, "p95": 15.0},
        "force_exceed_events": {"med": 3.0, "p95": 25.0},
        "jerk_mean": {"med": 0.3, "p95": 2.5},
        "curvature_mean": {"med": 0.2, "p95": 2.0},
    }
    weights = {
        "w_success": 1.0,
        "w_time": 0.5,
        "w_collisions": 0.8,
        "w_near": 0.3,
        "w_comfort": 0.6,
        "w_force_exceed": 0.4,
        "w_jerk": 0.2,
        "w_curvature": 0.3,
    }
    s_good = snqi(good, weights, baseline_stats=baseline)
    s_bad = snqi(bad, weights, baseline_stats=baseline)
    assert s_good > s_bad
    # Ensure scores are finite
    assert np.isfinite(s_good) and np.isfinite(s_bad)


# =============================================================================
# Paper Metrics Tests (2306.16740v4)
# =============================================================================


def test_success_rate():
    """Test success_rate metric - binary success indicator."""
    from robot_sf.benchmark.metrics import success_rate

    # Success case: reached goal before horizon with no collisions
    ep = _make_episode(T=5, K=0)
    ep.reached_goal_step = 3
    assert success_rate(ep, horizon=10) == 1.0

    # Failure: timeout (no goal reached)
    ep.reached_goal_step = None
    assert success_rate(ep, horizon=10) == 0.0

    # Failure: reached but after horizon
    ep.reached_goal_step = 11
    assert success_rate(ep, horizon=10) == 0.0


def test_collision_count():
    """Test collision_count metric - sum of all collision types."""
    from robot_sf.benchmark.metrics import collision_count

    ep = _make_episode(T=5, K=2)
    # No obstacles or other agents -> only human collisions
    # Make pedestrians very close
    ep.peds_pos[:, 0, :] = ep.robot_pos + 0.01
    result = collision_count(ep)
    assert result >= 0.0
    assert np.isfinite(result)


def test_collision_split_metrics_are_consistent() -> None:
    """Collision split metrics should be internally consistent."""
    ep = _make_episode(T=5, K=1)
    # Human collisions on every step.
    ep.peds_pos[:, 0, :] = ep.robot_pos + 0.01
    # Wall collisions on every step.
    ep.obstacles = np.array([[0.01, 0.01]])
    vals = compute_all_metrics(ep, horizon=10)
    assert vals["ped_collision_count"] == 5
    assert vals["obstacle_collision_count"] == 5
    assert vals["total_collision_count"] == 10


def test_wall_collisions():
    """Test wall_collisions metric."""
    from robot_sf.benchmark.metrics import wall_collisions

    ep = _make_episode(T=5, K=0)

    # No obstacles -> 0.0
    ep.obstacles = None
    assert wall_collisions(ep) == 0.0

    # Add obstacles far away -> 0.0
    ep.obstacles = np.array([[10.0, 10.0], [15.0, 15.0]])
    assert wall_collisions(ep) == 0.0

    # Add obstacle close to robot -> should detect collision
    ep.obstacles = np.array([[0.01, 0.01]])  # Very close to origin
    result = wall_collisions(ep)
    assert result >= 0.0


def test_agent_collisions():
    """Test agent_collisions metric."""
    from robot_sf.benchmark.metrics import agent_collisions

    ep = _make_episode(T=5, K=0)

    # No other agents -> 0.0
    ep.other_agents_pos = None
    assert agent_collisions(ep) == 0.0

    # Add agents far away -> 0.0
    ep.other_agents_pos = np.ones((5, 2, 2)) * 10.0
    assert agent_collisions(ep) == 0.0

    # Add agent close to robot
    ep.other_agents_pos = np.zeros((5, 1, 2)) + 0.01
    result = agent_collisions(ep)
    assert result >= 0.0


def test_human_collisions():
    """Test human_collisions metric."""
    from robot_sf.benchmark.metrics import human_collisions

    ep = _make_episode(T=5, K=0)
    # No pedestrians -> 0.0
    assert human_collisions(ep) == 0.0

    # Add pedestrians far away
    ep = _make_episode(T=5, K=2)
    ep.peds_pos[:, :, :] = 10.0
    assert human_collisions(ep) == 0.0


def test_timeout():
    """Test timeout metric - binary timeout indicator."""
    from robot_sf.benchmark.metrics import timeout

    ep = _make_episode(T=5, K=0)

    # Goal reached -> no timeout
    ep.reached_goal_step = 3
    assert timeout(ep, horizon=10) == 0.0

    # Goal not reached -> timeout
    ep.reached_goal_step = None
    assert timeout(ep, horizon=10) == 1.0

    # Reached after horizon -> timeout
    ep.reached_goal_step = 11
    assert timeout(ep, horizon=10) == 1.0


def test_failure_to_progress():
    """Test failure_to_progress metric."""
    from robot_sf.benchmark.metrics import failure_to_progress

    # Robot moving toward goal -> low failures
    T = 50
    ep = _make_episode(T=T, K=0)
    ep.robot_pos[:, 0] = np.linspace(0, 4.0, T)
    ep.goal = np.array([5.0, 0.0])
    result = failure_to_progress(ep, distance_threshold=0.1, time_threshold=1.0)
    assert result >= 0.0
    assert np.isfinite(result)

    # Too short trajectory -> 0.0
    short_ep = _make_episode(T=2, K=0)
    assert failure_to_progress(short_ep, time_threshold=5.0) == 0.0


def test_stalled_time():
    """Test stalled_time metric."""
    from robot_sf.benchmark.metrics import stalled_time

    ep = _make_episode(T=10, K=0)

    # No velocity -> all time stalled
    ep.robot_vel[:, :] = 0.0
    result = stalled_time(ep, velocity_threshold=0.05)
    assert result == 10 * 0.1  # T * dt

    # High velocity -> no stalling
    ep.robot_vel[:, :] = 1.0
    result = stalled_time(ep, velocity_threshold=0.05)
    assert result == 0.0


def test_time_to_goal():
    """Test time_to_goal metric."""
    from robot_sf.benchmark.metrics import time_to_goal

    ep = _make_episode(T=10, K=0)

    # Goal reached at step 5
    ep.reached_goal_step = 5
    assert time_to_goal(ep) == 6 * 0.1

    # Goal not reached -> NaN
    ep.reached_goal_step = None
    assert np.isnan(time_to_goal(ep))


def test_path_length():
    """Test path_length metric."""
    from robot_sf.benchmark.metrics import path_length

    # Straight line path
    ep = _make_episode(T=11, K=0)
    ep.robot_pos[:, 0] = np.linspace(0, 10, 11)
    result = path_length(ep)
    assert np.isclose(result, 10.0, atol=0.01)

    # Single timestep -> 0.0
    ep_short = _make_episode(T=1, K=0)
    assert path_length(ep_short) == 0.0


def test_socnavbench_path_length_ratio():
    """Verify SocNavBench path_length_ratio matches distance/displacement formula."""
    from robot_sf.benchmark.metrics import socnavbench_path_length_ratio

    ep = _make_episode(T=11, K=0)
    ep.robot_pos[:, 0] = np.linspace(0, 10, 11)
    ep.goal = np.array([10.0, 0.0])
    result = socnavbench_path_length_ratio(ep)
    expected = (10.0 + 1e-5) / 10.0
    assert np.isclose(result, expected, atol=1e-6)


def test_socnavbench_path_irregularity_matches_reference():
    """Match SocNavBench path_irregularity reference computation for a simple path."""
    from robot_sf.benchmark.metrics import socnavbench_path_irregularity

    ep = _make_episode(T=3, K=0)
    ep.robot_pos = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]])
    ep.goal = np.array([2.0, 0.0])

    result = socnavbench_path_irregularity(ep)

    trajectory = np.column_stack([ep.robot_pos, np.array([0.0, 0.0, 0.0])])
    goal_config = np.array([ep.goal[0], ep.goal[1], 0.0])
    traj_xy = trajectory[:, :2]
    heading_vectors = np.column_stack([np.cos(trajectory[:, 2]), np.sin(trajectory[:, 2])])
    point_to_goal_traj = goal_config[:2] - traj_xy
    denom = np.linalg.norm(point_to_goal_traj, axis=1) + 1e-10
    cos_theta = np.sum(point_to_goal_traj * heading_vectors, axis=1) / denom
    cos_theta = np.clip(cos_theta, -1.0, 1.0)
    expected = float(np.mean(np.abs(np.arccos(cos_theta))))
    assert np.isclose(result, expected)


def test_socnavbench_path_irregularity_nonzero_for_turn():
    """SocNavBench path_irregularity is positive for a turning trajectory."""
    from robot_sf.benchmark.metrics import socnavbench_path_irregularity

    ep = _make_episode(T=3, K=0)
    ep.robot_pos = np.array([[1.0, 0.0], [1.0, 1.0], [2.0, 1.0]])
    ep.goal = np.array([2.0, 1.0])

    result = socnavbench_path_irregularity(ep)
    assert result > 0.0


def test_success_path_length():
    """Test success_path_length (SPL) metric."""
    from robot_sf.benchmark.metrics import success_path_length

    # Success with optimal path
    ep = _make_episode(T=11, K=0)
    ep.robot_pos[:, 0] = np.linspace(0, 5, 11)
    ep.reached_goal_step = 10
    ep.goal = np.array([5.0, 0.0])
    result = success_path_length(ep, horizon=20, optimal_length=5.0)
    assert result == 1.0  # Perfect efficiency

    # Failure -> 0.0
    ep.reached_goal_step = None
    result = success_path_length(ep, horizon=20, optimal_length=5.0)
    assert result == 0.0


def test_velocity_statistics():
    """Test velocity_min, velocity_avg, velocity_max metrics."""
    from robot_sf.benchmark.metrics import velocity_avg, velocity_max, velocity_min

    ep = _make_episode(T=10, K=0)
    # Varying velocity
    ep.robot_vel[:5, 0] = 1.0  # speed = 1.0
    ep.robot_vel[5:, 0] = 2.0  # speed = 2.0

    v_min = velocity_min(ep)
    v_avg = velocity_avg(ep)
    v_max = velocity_max(ep)

    assert v_min == 1.0
    assert v_max == 2.0
    assert 1.0 <= v_avg <= 2.0

    # Empty trajectory -> NaN
    ep_empty = _make_episode(T=0, K=0)
    ep_empty.robot_vel = np.empty((0, 2))
    ep_empty.robot_pos = np.empty((0, 2))
    ep_empty.robot_acc = np.empty((0, 2))
    ep_empty.peds_pos = np.empty((0, 0, 2))
    ep_empty.ped_forces = np.empty((0, 0, 2))
    assert np.isnan(velocity_min(ep_empty))


def test_acceleration_statistics():
    """Test acceleration_min, acceleration_avg, acceleration_max metrics."""
    from robot_sf.benchmark.metrics import acceleration_avg, acceleration_max, acceleration_min

    ep = _make_episode(T=10, K=0)
    ep.robot_acc[:5, 0] = 0.5
    ep.robot_acc[5:, 0] = 1.5

    a_min = acceleration_min(ep)
    a_avg = acceleration_avg(ep)
    a_max = acceleration_max(ep)

    assert a_min == 0.5
    assert a_max == 1.5
    assert 0.5 <= a_avg <= 1.5


def test_jerk_statistics():
    """Test jerk_min, jerk_avg, jerk_max metrics."""
    from robot_sf.benchmark.metrics import jerk_avg, jerk_max, jerk_min

    ep = _make_episode(T=10, K=0)
    # Linear acceleration change -> constant jerk
    ep.robot_acc[:, 0] = np.linspace(0, 1, 10)

    j_min = jerk_min(ep)
    j_avg = jerk_avg(ep)
    j_max = jerk_max(ep)

    assert np.isfinite(j_min)
    assert np.isfinite(j_avg)
    assert np.isfinite(j_max)
    assert j_min <= j_avg <= j_max

    # Too few timesteps -> NaN
    ep_short = _make_episode(T=1, K=0)
    assert np.isnan(jerk_min(ep_short))


def test_clearing_distance_statistics():
    """Test clearing_distance_min and clearing_distance_avg metrics."""
    from robot_sf.benchmark.metrics import clearing_distance_avg, clearing_distance_min

    ep = _make_episode(T=5, K=0)

    # No obstacles -> NaN
    ep.obstacles = None
    assert np.isnan(clearing_distance_min(ep))
    assert np.isnan(clearing_distance_avg(ep))

    # Add obstacles at varying distances
    ep.obstacles = np.array([[2.0, 0.0], [5.0, 0.0]])
    cd_min = clearing_distance_min(ep)
    cd_avg = clearing_distance_avg(ep)

    assert np.isfinite(cd_min)
    assert np.isfinite(cd_avg)
    assert cd_min <= cd_avg


def test_space_compliance():
    """Test space_compliance metric."""
    from robot_sf.benchmark.metrics import space_compliance

    # No pedestrians -> NaN
    ep = _make_episode(T=10, K=0)
    assert np.isnan(space_compliance(ep))

    # Pedestrians far away -> low compliance (0.0)
    ep = _make_episode(T=10, K=2)
    ep.peds_pos[:, :, :] = 10.0
    result = space_compliance(ep, threshold=0.5)
    assert result == 0.0

    # Pedestrians close -> high compliance (> 0)
    ep.peds_pos[:, 0, :] = 0.3  # Within 0.5m threshold
    result = space_compliance(ep, threshold=0.5)
    assert result > 0.0


def test_distance_to_human_min():
    """Test distance_to_human_min metric."""
    from robot_sf.benchmark.metrics import distance_to_human_min

    # No pedestrians -> NaN
    ep = _make_episode(T=5, K=0)
    assert np.isnan(distance_to_human_min(ep))

    # Pedestrians at known distances
    ep = _make_episode(T=5, K=2)
    ep.peds_pos[:, 0, :] = np.array([1.0, 0.0])
    ep.peds_pos[:, 1, :] = np.array([2.0, 0.0])
    result = distance_to_human_min(ep)
    assert np.isclose(result, 1.0, atol=0.01)


def test_time_to_collision_min():
    """Test time_to_collision_min metric."""
    from robot_sf.benchmark.metrics import time_to_collision_min

    # No pedestrians -> NaN
    ep = _make_episode(T=5, K=0)
    assert np.isnan(time_to_collision_min(ep))

    # Pedestrians with no approaching motion -> NaN
    ep = _make_episode(T=10, K=1)
    ep.robot_vel[:, :] = 0.0
    ep.peds_pos[:, 0, :] = np.array([5.0, 0.0])
    result = time_to_collision_min(ep)
    assert np.isnan(result)  # No relative motion or not approaching


def test_aggregated_time():
    """Test aggregated_time metric."""
    from robot_sf.benchmark.metrics import aggregated_time

    ep = _make_episode(T=10, K=0)
    ep.reached_goal_step = 8

    # Should return time_to_goal for single robot
    result = aggregated_time(ep)
    assert result == 9 * 0.1

    # No goal reached -> NaN
    ep.reached_goal_step = None
    result = aggregated_time(ep)
    assert np.isnan(result)


def test_compute_all_metrics_reuses_single_robot_ped_distance_matrix(monkeypatch):
    """Aggregate distance-derived metrics should share one distance matrix."""
    T, K = 8, 2
    ep = _make_episode(T=T, K=K)
    rng = np.random.default_rng(123)
    ep.peds_pos[:, :, 0] = rng.uniform(2.0, 5.0, (T, K))
    ep.peds_pos[:, :, 1] = rng.uniform(2.0, 5.0, (T, K))
    ep.reached_goal_step = 4

    calls = 0
    original = metrics_mod._compute_distance_matrix

    def counted_distance_matrix(data):
        nonlocal calls
        calls += 1
        return original(data)

    monkeypatch.setattr(metrics_mod, "_compute_distance_matrix", counted_distance_matrix)

    values = compute_all_metrics(ep, horizon=20)

    assert calls == 1
    assert values["success"] == metrics_mod.success_rate(ep, horizon=20)
    assert values["ped_collision_count"] == metrics_mod.human_collisions(ep)
    assert values["near_misses"] == metrics_mod.near_misses(ep)
    assert values["min_distance"] == metrics_mod.min_distance(ep)
    assert values["mean_distance"] == metrics_mod.mean_distance(ep)
    assert values["min_clearance"] == metrics_mod.min_clearance(ep)
    assert values["mean_clearance"] == metrics_mod.mean_clearance(ep)
    assert values["robot_ped_within_5m_frac"] == metrics_mod.robot_ped_within_5m_frac(ep)


def test_compute_all_metrics_empty_crowd_skips_robot_ped_distance_matrix(monkeypatch):
    """The empty-crowd aggregate path should preserve NaNs without matrix work."""
    ep = _make_episode(T=5, K=0)
    calls = 0
    original = metrics_mod._compute_distance_matrix

    def counted_distance_matrix(data):
        nonlocal calls
        calls += 1
        return original(data)

    monkeypatch.setattr(metrics_mod, "_compute_distance_matrix", counted_distance_matrix)

    values = compute_all_metrics(ep, horizon=20)

    assert calls == 0
    assert values["ped_collision_count"] == 0.0
    assert values["near_misses"] == 0.0
    assert math.isnan(values["min_distance"])
    assert math.isnan(values["mean_distance"])
    assert math.isnan(values["min_clearance"])
    assert math.isnan(values["mean_clearance"])
    assert math.isnan(values["robot_ped_within_5m_frac"])


def test_robot_ped_distance_summary_zero_timesteps():
    """The aggregate helper should not reduce empty timestep arrays."""
    ep = _make_episode(T=0, K=2)

    values = metrics_mod._compute_robot_ped_distance_summary(ep)

    assert values["human_collisions"] == 0.0
    assert values["near_misses"] == 0.0
    assert math.isnan(values["min_distance"])
    assert math.isnan(values["mean_distance"])
    assert math.isnan(values["min_clearance"])
    assert math.isnan(values["mean_clearance"])
    assert math.isnan(values["robot_ped_within_5m_frac"])


def test_compute_all_metrics_distance_summary_numeric_equivalence():
    """The aggregate summary should preserve scalar metric semantics."""
    T, K = 8, 2
    ep = _make_episode(T=T, K=K)
    rng = np.random.default_rng(123)
    ep.peds_pos[:, :, 0] = rng.uniform(0, 5, (T, K))
    ep.peds_pos[:, :, 1] = rng.uniform(0, 5, (T, K))
    ep.reached_goal_step = 6

    values = compute_all_metrics(ep, horizon=20)

    assert values["success"] == metrics_mod.success_rate(ep, horizon=20)
    assert values["time_to_goal_norm"] == metrics_mod.time_to_goal_norm(ep, 20)
    assert np.isclose(
        values["time_to_goal_norm_success_only"],
        metrics_mod.time_to_goal_norm_success_only(ep, 20),
        equal_nan=True,
    )
    assert np.isclose(
        values["time_to_goal_ideal_ratio"],
        metrics_mod.time_to_goal_ideal_ratio(
            ep,
            horizon=20,
            shortest_path_len=float(np.linalg.norm(ep.robot_pos[0] - ep.goal)),
            robot_max_speed=1.0,
        ),
        equal_nan=True,
    )
    assert values["ped_collision_count"] == metrics_mod.human_collisions(ep)
    assert values["near_misses"] == metrics_mod.near_misses(ep)
    assert values["min_distance"] == metrics_mod.min_distance(ep)
    assert values["mean_distance"] == metrics_mod.mean_distance(ep)
    assert values["min_clearance"] == metrics_mod.min_clearance(ep)
    assert values["mean_clearance"] == metrics_mod.mean_clearance(ep)
    assert values["robot_ped_within_5m_frac"] == metrics_mod.robot_ped_within_5m_frac(ep)


def test_all_paper_metrics_smoke():
    """Smoke test: all 22 paper metrics are callable and return float/NaN."""
    from robot_sf.benchmark.metrics import (
        acceleration_avg,
        acceleration_max,
        acceleration_min,
        agent_collisions,
        aggregated_time,
        clearing_distance_avg,
        clearing_distance_min,
        collision_count,
        distance_to_human_min,
        failure_to_progress,
        human_collisions,
        jerk_avg,
        jerk_max,
        jerk_min,
        path_length,
        space_compliance,
        stalled_time,
        success_path_length,
        success_rate,
        time_to_collision_min,
        time_to_goal,
        timeout,
        velocity_avg,
        velocity_max,
        velocity_min,
        wall_collisions,
    )

    ep = _make_episode(T=10, K=2)
    ep.reached_goal_step = 5
    ep.obstacles = np.array([[5.0, 5.0]])
    ep.other_agents_pos = np.ones((10, 1, 2)) * 8.0

    metrics = [
        (success_rate, {"horizon": 20}),
        (collision_count, {}),
        (wall_collisions, {}),
        (agent_collisions, {}),
        (human_collisions, {}),
        (timeout, {"horizon": 20}),
        (failure_to_progress, {}),
        (stalled_time, {}),
        (time_to_goal, {}),
        (path_length, {}),
        (success_path_length, {"horizon": 20, "optimal_length": 5.0}),
        (velocity_min, {}),
        (velocity_avg, {}),
        (velocity_max, {}),
        (acceleration_min, {}),
        (acceleration_avg, {}),
        (acceleration_max, {}),
        (jerk_min, {}),
        (jerk_avg, {}),
        (jerk_max, {}),
        (clearing_distance_min, {}),
        (clearing_distance_avg, {}),
        (space_compliance, {}),
        (distance_to_human_min, {}),
        (time_to_collision_min, {}),
        (aggregated_time, {}),
    ]

    for func, kwargs in metrics:
        result = func(ep, **kwargs)
        # Should return float or NaN (both are float type)
        assert isinstance(result, float), f"{func.__name__} did not return float"


def test_distributional_disruption_metric_block() -> None:
    """Distributional disruption reports supported cohorts and explicit omissions."""
    robot_pos = np.array([[0.0, 0.0], [0.5, 0.0], [1.0, 0.0]])
    robot_vel = np.array([[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]])
    robot_acc = np.array([[0.0, 0.0], [0.0, 0.0], [0.0, 0.0]])

    peds_pos = np.zeros((3, 5, 2))
    peds_pos[:, 0, :] = np.array([[0.0, 0.0], [0.2, 0.0], [0.4, 0.0]])
    peds_pos[:, 1, :] = np.array([[0.0, 0.0], [0.3, 0.0], [0.6, 0.0]])
    peds_pos[:, 2, :] = np.array([[0.0, 0.0], [0.7, 0.0], [1.4, 0.0]])
    peds_pos[:, 3, :] = np.array([[0.0, 0.0], [0.8, 0.0], [1.6, 0.0]])
    peds_pos[:, 4, :] = np.array([[0.0, 0.0], [1.1, 0.0], [2.2, 0.0]])

    data = EpisodeData(
        robot_pos=robot_pos,
        robot_vel=robot_vel,
        robot_acc=robot_acc,
        peds_pos=peds_pos,
        ped_forces=np.zeros((3, 5, 2)),
        goal=np.array([10.0, 0.0]),
        dt=0.5,
        reached_goal_step=2,
    )

    control_peds_pos = np.zeros((3, 5, 2))
    control_peds_pos[:, 0, :] = np.array([[0.0, 0.0], [0.3, 0.0], [0.6, 0.0]])
    control_peds_pos[:, 1, :] = np.array([[0.0, 0.0], [0.4, 0.0], [0.8, 0.0]])
    control_peds_pos[:, 2, :] = np.array([[0.0, 0.0], [0.7, 0.0], [1.4, 0.0]])
    control_peds_pos[:, 3, :] = np.array([[0.0, 0.0], [0.8, 0.0], [1.6, 0.0]])
    control_peds_pos[:, 4, :] = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]])

    control_data = EpisodeData(
        robot_pos=robot_pos,
        robot_vel=robot_vel,
        robot_acc=robot_acc,
        peds_pos=control_peds_pos,
        ped_forces=np.zeros((3, 5, 2)),
        goal=np.array([10.0, 0.0]),
        dt=0.5,
    )

    block = build_distributional_disruption_block(data, control_data, min_support=2)
    computed = compute_all_metrics(data, horizon=3, control_data=control_data)

    assert block["schema_version"] == "distributional-disruption.v1"
    assert computed["distributional_disruption"]["support_counts"] == block["support_counts"]
    assert computed["distributional_disruption"]["cohort_metrics"] == block["cohort_metrics"]
    assert "claim_boundary" in block
    assert "baseline_condition" in block
    assert "cohort_definitions" in block
    assert "units" in block
    assert block["metric_definitions"]["displacement_mean_m"]["denominator"] == (
        "matched timesteps per pedestrian, then supported pedestrians per cohort"
    )
    assert block["metric_definitions"]["delay_mean_s"]["denominator"] == (
        "supported pedestrians per cohort"
    )
    assert block["support_counts"] == {
        "slow_speed_tier": 2,
        "fast_speed_tier": 2,
        "extreme_speed_tier": 1,
    }

    assert "slow_speed_tier" in block["cohort_metrics"]
    slow_metrics = block["cohort_metrics"]["slow_speed_tier"]
    assert "displacement_mean_m" in slow_metrics
    assert "delay_mean_s" in slow_metrics

    assert math.isclose(slow_metrics["displacement_mean_m"], 0.1)
    assert math.isclose(slow_metrics["delay_mean_s"], 0.0)

    assert "fast_speed_tier" in block["cohort_metrics"]
    fast_metrics = block["cohort_metrics"]["fast_speed_tier"]
    assert math.isclose(fast_metrics["displacement_mean_m"], 0.0)
    assert math.isclose(fast_metrics["delay_mean_s"], 0.0)

    assert "extreme_speed_tier" not in block["cohort_metrics"]
    assert block["missing_data"]["extreme_speed_tier"]["status"] == "under_supported"
    assert block["missing_data"]["extreme_speed_tier"]["support_count"] == 1
    assert block["missing_data"]["extreme_speed_tier"]["minimum_support"] == 2

    forbidden = [
        "fairness",
        "equity",
        "bias",
        "protected attribute",
        "demographic group",
        "disparate impact",
    ]
    for key, val in block.items():
        if key in ["claim_boundary", "non_claims"]:
            continue
        for word in forbidden:
            assert word not in str(key).lower()
            assert word not in str(val).lower()


def test_distributional_disruption_missing_control_is_explicit() -> None:
    """Distributional disruption omits aggregates when the control trace is unavailable."""
    episode = _make_episode(T=3, K=2)

    block = build_distributional_disruption_block(episode, None, min_support=2)

    assert block["support_counts"] == {
        "slow_speed_tier": 0,
        "fast_speed_tier": 0,
        "extreme_speed_tier": 0,
    }
    assert block["cohort_metrics"] == {}
    assert {missing["status"] for missing in block["missing_data"].values()} == {"unavailable"}


def test_post_process_metrics_preserves_empty_distributional_disruption_schema_fields() -> None:
    """Required empty schema dictionaries should survive metric sanitization."""
    episode = _make_episode(T=3, K=2)
    raw = {
        "distributional_disruption": build_distributional_disruption_block(episode, None),
        "success": 1.0,
    }

    metrics = post_process_metrics(raw, snqi_weights=None, snqi_baseline=None)

    block = metrics["distributional_disruption"]
    assert block["cohort_metrics"] == {}
    assert block["missing_data"]["slow_speed_tier"]["status"] == "unavailable"
