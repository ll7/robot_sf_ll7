"""Constructed controls for the study's measurement and verdict rules."""

from importlib import import_module
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def study(monkeypatch):
    """Import the opt-in scripts as their command-line entry point does."""
    monkeypatch.syspath_prepend(str(Path(__file__).parent))
    return import_module


@pytest.mark.parametrize("density", [0.943, 1.0, 5.0, 5.1])
def test_seyfried_only_compares_published_density_domain(study, density):
    """The speed-fit domain does not license out-of-domain area comparisons."""
    fundamental = study("rsf10533_fundamental")
    assert fundamental.seyfried_band(density) is None
    assert fundamental.seyfried_band(1.44) == pytest.approx((0.657, 0.951), abs=0.002)


def trajectory(positions, velocities=None, directions=None):
    """Build a trace sampled at 0.1 s with the supplied frame geometry."""
    from robot_sf.research.emergent_phenomena import TrajectoryRecord

    positions = np.asarray(positions, dtype=float)
    if velocities is None:
        velocities = np.zeros_like(positions)
    if directions is None:
        directions = np.tile([1.0, 0.0], (positions.shape[1], 1))
    return TrajectoryRecord(positions, velocities, directions, np.arange(len(positions)) * 0.1, 0.1)


@pytest.mark.parametrize("drifting", [False, True])
def test_density_window_excludes_warmup_and_detects_drift(study, drifting):
    fundamental = study("rsf10533_fundamental")
    positions = np.tile([[-1.0, 0.0], [1.0, 0.0]], (101, 1, 1))
    velocities = np.tile([0.6, 0.0], (101, 2, 1))
    velocities[:30, :, 0] = 1.2
    if drifting:
        positions[65:, 1, 0] = 3.0
        velocities[65:, :, 0] = 0.5
    metrics = fundamental.measure(trajectory(positions, velocities), 2)
    assert metrics["late_minus_early_density_m2"] == pytest.approx(-0.05 if drifting else 0)
    assert metrics["late_minus_early_speed_m_s"] == pytest.approx(-0.1 if drifting else 0)
    if not drifting:
        assert metrics["forward_speed_m_s"] == pytest.approx(0.6)
        assert metrics["speed_over_cap"] == pytest.approx(0.6 / 0.65)


@pytest.mark.parametrize("crossover", [False, True])
@pytest.mark.parametrize("handedness", [-1, 1])
def test_head_on_distinguishes_crossover_and_overlap(study, crossover, handedness):
    head = study("rsf10533_head_on")
    x = np.array([[-7, 7], [-2, 2], [2, -2], [7, -7]])
    lateral = np.array([0.3, 0.1, -0.5, -0.7] if crossover else [0.5, 0.7, 0.7, 0.5])
    y = handedness * np.column_stack((lateral, -lateral))
    metrics = head.measure(trajectory(np.stack((x, y), axis=-1)))
    assert metrics["passed"] and metrics["departed"] and metrics["other_encounter_criteria_met"]
    assert metrics["passing_lateral_m"] == pytest.approx(0.4 if crossover else 1.4)
    assert metrics["passed_on_opposite_side"] is crossover
    assert metrics["overlap_collision_disc"] is crossover
    assert metrics["overlap_force_disc"] is crossover
    if crossover:
        assert metrics["longitudinal_gap_at_crossover_m"] == pytest.approx(8 / 3)
    else:
        assert metrics["longitudinal_gap_at_crossover_m"] is None


def test_head_on_reports_both_disc_conventions(study):
    head = study("rsf10533_head_on")
    trace = trajectory([[[-1.0, 0.375], [1.0, -0.375]], [[1.0, 0.375], [-1.0, -0.375]]])
    metrics = head.measure(trace)
    assert metrics["closest_center_distance_m"] == pytest.approx(0.75)
    assert metrics["overlap_collision_disc"]
    assert not metrics["overlap_force_disc"]


@pytest.mark.parametrize(("curved", "dense"), [(True, True), (False, True), (True, False)])
def test_arch_requires_both_curvature_and_concentration(study, curved, dense):
    arch = study("rsf10533_arching")
    bulk_x = 1.0 if dense else 7.0
    centre_x = 8.9 if curved else 8.2
    frame = [[bulk_x, -3.0], [bulk_x, 3.0], [8.2, -1.0], [centre_x, 0], [8.2, 1.0]]
    metrics = arch.measure(trajectory(np.tile(frame, (21, 1, 1))), 9.0, 0.5)
    assert (metrics["exit_density_ratio"] >= 2.0) is dense
    assert metrics["curved_frame_fraction"] == float(curved)
    assert metrics["arch_hit"] is (curved and dense)


@pytest.mark.parametrize(
    ("pattern", "positive_y", "negative_y", "purity"),
    [
        ("two bands", [1.2] * 4, [-1.2] * 4, 1.0),
        ("mixed", [-1.2, -1.2, 1.2, 1.2], [-1.2, -1.2, 1.2, 1.2], 0.0),
        ("symmetric three bands", [-1.2, -1.2, 1.2, 1.2], [0.0] * 4, 1.0),
    ],
)
def test_lane_index_and_purity_resolve_different_patterns(
    study, pattern, positive_y, negative_y, purity
):
    lanes = study("rsf10533_lanes")
    frame = np.column_stack((8 + np.tile(np.linspace(-1, 1, 4), 2), positive_y + negative_y))
    directions = np.repeat([[1.0, 0.0], [-1.0, 0.0]], 4, axis=0)
    motion = 0.4 * directions
    times = np.arange(21) * 0.1
    positions = frame + times[:, None, None] * motion
    metrics = lanes.measure(trajectory(positions, np.tile(motion, (21, 1, 1)), directions), 16, 4)
    assert metrics["eligible_overlap_s"] >= 1.0
    assert metrics["overlap_lane_index"] == pytest.approx(float(pattern == "two bands"))
    assert metrics["overlap_band_purity"] == pytest.approx(purity)


@pytest.mark.parametrize(
    ("omega", "detected"), [(0.0, False), (0.15, False), (0.20, True), (-0.20, True)]
)
def test_vortex_detects_persistent_rotation_at_released_cap(study, omega, detected):
    vortex = study("rsf10533_vortex")
    directions = np.tile([[1.0, 0.0], [0.0, 1.0]], (4, 1))
    radii = np.tile([1.01, 1.03], 4)
    angles = np.repeat(np.pi / 4 + np.arange(4) * np.pi / 2, 2)
    times = np.arange(22) * 0.1
    angles = angles + omega * times[:, None]
    positions = radii[None, :, None] * np.stack((np.cos(angles), np.sin(angles)), axis=-1)
    if omega == 0:
        velocities = np.tile(0.1 * directions, (len(times), 1, 1))
        positions += times[:, None, None] * velocities
    else:
        velocities = omega * np.stack((-positions[..., 1], positions[..., 0]), axis=-1)
    metrics = vortex.measure(trajectory(positions, velocities, directions), 0.65)
    assert metrics["eligible_crossing_s"] >= 2.0
    assert metrics["persistent_coherence"] == pytest.approx(
        abs(omega) * 1.02 / (2 * 0.65), abs=0.004
    )
    assert metrics["vortex_hit"] is detected


@pytest.mark.parametrize("oscillates", [False, True])
def test_doorway_counts_reversals_only_through_the_aperture(study, oscillates):
    supplement = study("rsf10533_supplement")
    ticks = np.arange(41)
    x = np.column_stack((ticks >= 5, ticks < 15, ticks >= 35)).astype(float) * 2 - 1
    y = np.broadcast_to([0.0, 0.0 if oscillates else 0.8, 0.0], x.shape)
    metrics = supplement.doorway_measure(trajectory(np.stack((x, y), axis=-1)), 0.0, 0.5)
    assert metrics["reversals"] == (2 if oscillates else 0)
    assert metrics["doorway_hit"] is oscillates


@pytest.mark.parametrize("abreast", [False, True])
def test_group_shape_distinguishes_abreast_from_a_v(study, abreast):
    supplement = study("rsf10533_supplement")
    apex = 0.0 if abreast else -1.0
    frame = [[0.0, -1.0], [apex, 0.0], [0.0, 1.0]]
    metrics = supplement.group_measure(trajectory(np.tile(frame, (121, 1, 1))))
    assert metrics["apex_forward_m"] == pytest.approx(apex)
    assert metrics["apex_angle_deg"] == pytest.approx(180 if abreast else 90)
    assert metrics["abreast_fraction"] == float(abreast)


def test_archive_manifest_records_resolved_pedestrian_kernel(study, monkeypatch, tmp_path):
    """The archive names the effective angle rule even when the plant defaults it."""
    import json
    from argparse import Namespace

    run = study("rsf10533_run")
    core = study("rsf10533_core")
    roster = tmp_path / "roster.txt"
    roster.touch()
    output = tmp_path / "archive"
    (tmp_path / "uv.lock").touch()
    for setting in run.THREAD_SETTINGS:
        monkeypatch.setenv(setting, "1")
    monkeypatch.setattr(run, "activate_plant", lambda _: ({}, {}))
    monkeypatch.setattr(
        run, "git", lambda _, command, *_args: run.PLANT_SHA if command == "rev-parse" else ""
    )
    monkeypatch.setattr(
        run, "registry", lambda: {"group": ([core.Case("empty", 1, 0)], None, None)}
    )
    monkeypatch.setattr(
        run,
        "parse_args",
        lambda: Namespace(
            plant=tmp_path,
            seed_file=roster,
            output=output,
            pilot=True,
            workers=1,
            doorway_only=False,
        ),
    )

    run.main()

    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest.get("pedestrian_kernel") == "legacy_unwrapped_v1"


@pytest.mark.parametrize(
    ("null_hit", "expected"),
    [(False, "criterion met above matched null"), (True, "not established on the experiment code")],
)
def test_doorway_verdict_uses_matched_control(study, null_hit, expected):
    """Frequent reversals qualify only if the no-interaction control is quiet."""
    run = study("rsf10533_run")
    supplement = study("rsf10533_supplement")
    case = supplement.doorway_cases()[0]
    rows = [
        {
            "pattern": name,
            "cell": case.name,
            "speed": case.speed,
            "replicate": replicate,
            "metrics": {"doorway_hit": hit},
        }
        for name, hit in (("doorway", True), ("doorway_null", null_hit))
        for replicate in range(case.replicates)
    ]

    summary = run.summarize(rows, run.registry())

    assert summary["doorway"][0]["verdict"] == expected
    control = summary["doorway_null"][0]
    assert control["metrics"]["doorway_hit"]["mean"] == float(null_hit)
    assert control["case"]["settings"] == {**case.settings, "pedestrian_interaction": False}
