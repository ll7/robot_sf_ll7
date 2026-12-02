"""Deterministic checks for opt-in empirical trajectory measurements."""

import json
from dataclasses import replace

import numpy as np
import pytest

from robot_sf.data.external.eth_ucy_trajectories import EthUcyTrack, EthUcyTrackSet
from robot_sf.data.external.pedestrian_calibration import (
    MeasurementArea,
    TrajectoryRun,
    bottleneck_flow,
    from_eth_ucy_tracks,
    lane_order,
    load_juelich_run,
    speed_density,
)

pytestmark = pytest.mark.new_feature_no_base(reason="adds the empirical calibration data adapter")


@pytest.mark.parametrize(
    ("experiment", "contents", "fps"),
    [
        ("BaSiGo_bidirectional_corridor", "1 5 150 250 170\n1 6 160 250 170\n", 25),
        (
            "BaSiGo_unidirectional_corridor",
            "# framerate: 25 fps\n# id frame x/m y/m z/m\n1 5 1.5 2.5 1.7\n1 6 1.6 2.5 1.7\n",
            25,
        ),
        (
            "BaSiGo_Crossing_90",
            "# <number> <frame> <x> [in m] <y> [in m] <z> [in m]\n"
            "1 5 1.5 2.5 1.7 0 42 1\n1 6 1.6 2.5 1.7 0 42 1\n",
            16,
        ),
    ],
)
def test_juelich_converts_position_and_frame_and_keeps_run_geometry(
    tmp_path, experiment, contents, fps
):
    """Distinguish source position units and frame-rate overrides with a matched sidecar."""
    path = tmp_path / "example.txt"
    path.write_text(contents, encoding="utf-8")
    metadata = tmp_path / "metadata.json"
    wkt = "POLYGON ((0 0, 3 0, 3 3, 0 3, 0 0))"
    metadata.write_text(
        json.dumps(
            {
                "experiment": {
                    "experiment_name": experiment,
                    "run": [
                        {
                            "run_name": "example",
                            "wkt_geometry": wkt,
                            "parameter": {"width [m]": "3"},
                            "notes": None,
                        }
                    ],
                }
            }
        ),
        encoding="utf-8",
    )

    run = load_juelich_run(path, metadata)

    np.testing.assert_array_equal(run.pedestrian_id, [1, 1])
    np.testing.assert_allclose(run.t_s, [5 / fps, 6 / fps])
    np.testing.assert_allclose(run.xy_m, [[1.5, 2.5], [1.6, 2.5]])
    assert run.geometry.wkt_m == wkt
    assert run.geometry.parameters == {"width [m]": "3"}


def test_eth_ucy_adapter_preserves_relative_times_and_id():
    """Adapt fully parsed tracks and refuse a partial set with skipped formats."""
    track_set = EthUcyTrackSet(
        asset_id="eth-ucy",
        group="eth",
        split="eth",
        format="obsmat",
        docs_path="",
        tracks=(EthUcyTrack(7, np.array([0.0, 0.8]), np.array([[1.0, 2.0], [3.0, 4.0]])),),
        skipped_formats=(),
        frame_period_s=0.4,
    )

    run = from_eth_ucy_tracks(track_set)

    np.testing.assert_array_equal(run.pedestrian_id, [7, 7])
    np.testing.assert_array_equal(run.t_s, [0.0, 0.8])
    np.testing.assert_array_equal(run.xy_m, [[1.0, 2.0], [3.0, 4.0]])
    assert run.geometry is None

    with pytest.raises(ValueError, match="skipped formats"):
        from_eth_ucy_tracks(replace(track_set, skipped_formats=("vsp",)))


def test_duplicate_observation_is_rejected():
    """A repeated ID/frame would inflate count-based density."""
    with pytest.raises(ValueError, match="duplicate pedestrian ID and frame"):
        TrajectoryRun.from_samples("duplicate", np.array([[1, 0, 0, 0], [1, 0, 1, 0]]), fps=1)


def test_fundamental_diagram_uses_occupancy_and_signed_contiguous_speeds():
    """Keep gap observations in density and separate reverse motion from forward motion."""
    run = TrajectoryRun.from_samples(
        "corridor",
        np.array(
            [
                [2, 2, 2, 0],
                [1, 1, 2, 0],
                [1, 0, 0, 0],
                [2, 0, 1, 0],
                [3, 0, 4, 0],
                [3, 1, 4, 0],
                [4, 0, 1, 1],
                [4, 1, 0, 1],
            ]
        ),
        fps=2,
    )
    result = speed_density(run, MeasurementArea((0, 4), (0, 2)), (0, 1), axis="x", direction=1)
    # Five observations over two frames in 8 m², and signed speeds +4 and -2 m/s.
    assert result.density_ped_m2 == pytest.approx(5 / 16)
    assert result.forward_speed_m_s == pytest.approx(1)
    assert (result.observed_frames, result.speed_samples) == (2, 2)


def test_window_with_missing_first_frame_is_rejected():
    """A globally unobserved boundary frame cannot be treated as measurement time."""
    run = TrajectoryRun.from_samples(
        "gap", np.array([[1, 0, 0, 0], [1, 2, 2, 0], [1, 3, 3, 0]]), fps=1
    )
    with pytest.raises(ValueError, match="unobserved frames"):
        speed_density(run, MeasurementArea((0, 4), (0, 2)), (1, 4), axis="x", direction=1)


def test_window_with_interior_unobserved_frame_is_rejected():
    """Reject an interior gap even when both window boundaries are observed."""
    run = TrajectoryRun.from_samples(
        "g", np.array([[1, 0, 0, 0], [1, 1, 1, 0], [1, 3, 3, 0], [1, 4, 3.5, 0]]), fps=1
    )
    with pytest.raises(ValueError, match="unobserved frames"):
        speed_density(run, MeasurementArea((0, 4), (0, 2)), (0, 5), axis="x", direction=1)


def test_bottleneck_counts_only_directed_in_aperture_passages():
    """Gate crossings use consecutive pairs and the interpolated lateral position."""
    run = TrajectoryRun.from_samples(
        "exit",
        np.array(
            [
                [1, 0, -1, -1],
                [1, 1, 1, 2],
                [2, 0, -1, 2],
                [2, 1, 1, 2],
                [3, 0, 1, 0],
                [3, 1, -1, 0],
                [4, 0, -1, 0],
                [4, 1, 0, 0],
                [4, 2, 1, 0],
                [5, 0, -1, 0],
                [5, 2, 1, 0],
            ]
        ),
        fps=2,
    )
    result = bottleneck_flow(
        run,
        MeasurementArea((-2, 0), (-1, 1)),
        (0, 1),
        axis="x",
        direction=1,
        plane_m=0,
        aperture_m=(0, 1),
    )
    assert result.crossing_count == 2
    assert result.flow_ped_s == pytest.approx(2)
    assert result.density_ped_m2 == pytest.approx(4 / 8)


@pytest.mark.parametrize(
    ("separation", "lateral_by_direction", "expected"),
    [
        (0.0, ((-1, -1, -1), (1, 1, 1)), 1.0),
        (0.0, ((-1, 0, 1), (-1, 0, 1)), 0.0),
        (4.0, ((-1, -1, -1), (1, 1, 1)), None),
    ],
)
def test_lane_order_distinguishes_overlap_from_spatially_separate_streams(
    separation, lateral_by_direction, expected
):
    """Only locally overlapping streams inform the direction/lateral correlation."""
    rows = []
    for direction, lateral in zip((1, -1), lateral_by_direction, strict=True):
        for index, y_m in enumerate(lateral):
            ped_id = 2 * index + int(direction > 0)
            for frame in range(3):
                x_m = index - 1 + direction * (separation + frame / 4)
                rows.append([ped_id, frame, x_m, y_m])
    run = TrajectoryRun.from_samples("lanes", np.array(rows), fps=2)

    result = lane_order(run, MeasurementArea((-7, 7), (-2, 2)), (0, 1), axis="x")

    if expected is None:
        assert result.index is None
        assert result.eligible_overlap_s == 0
    else:
        assert result.index == pytest.approx(expected)
        assert result.eligible_overlap_s == pytest.approx(1)
