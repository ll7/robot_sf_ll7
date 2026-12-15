"""Check release seed sizing against fixed formulas and missing-support cases."""

from pathlib import Path

import numpy as np
import pytest

from scripts.analysis.release_seed_precision import (
    METRICS,
    OVER_BAND,
    Estimate,
    Pilot,
    cell_estimate,
    first_t_size,
    metric_values,
    pooled_estimate,
    wilson_half_width,
)


def test_wilson_boundary_and_worst_case() -> None:
    """Use finite, symmetric bounds even when pilot events are absent."""
    metric = METRICS[0]
    assert wilson_half_width(0, 30) == pytest.approx(0.0567567)
    assert wilson_half_width(0, 30) == wilson_half_width(1, 30)
    assert cell_estimate(np.zeros(30), metric).required == 16
    assert cell_estimate(np.tile([0, 1], 15), metric).required == 93


def test_t_size_checks_the_integer_crossing_and_cap() -> None:
    """Require the first count meeting the target, with an explicit range limit."""
    assert first_t_size(1.0, 0.5) == 18
    assert first_t_size(0.0, 0.5) == 2
    assert first_t_size(100, 0.1) == OVER_BAND


def test_success_only_size_counts_whole_episodes() -> None:
    """Scale the t calculation by the pilot's successful-episode fraction."""
    metric = METRICS[-1]
    data = np.asarray([0.3, 0.4, 0.5] * 5 + [np.nan] * 15)
    actual = cell_estimate(data, metric)
    assert actual.mean == pytest.approx(0.4)
    assert actual.support == 15
    assert actual.required == 28
    assert cell_estimate(np.full(30, np.nan), metric) == Estimate()


def test_pool_respects_seed_blocks_and_missing_support() -> None:
    """Keep opposite scenario deviations paired and use observed counts in the ratio."""
    metric = METRICS[0]
    paired = np.array([[0, 1], [1, 0]] * 15)
    assert pooled_estimate(paired, metric) == Estimate(0.5, 60, 0.0, 2)
    partial = np.array([[1.0, 0.0], [1.0, np.nan], [1.0, np.inf]])
    fit = pooled_estimate(partial, metric)
    assert fit.mean == 0.75
    assert fit.support == 4
    assert fit.half_width == pytest.approx(4.30265273 * 0.1875)


def test_episode_metric_semantics() -> None:
    """Keep nonpassage time at the limit and empty distance undefined."""
    row = {
        "outcome": {"collision_event": True},
        "interaction_exposure": {"interaction_exposure_status": "not_derivable_no_pedestrians"},
        "metrics": {
            "success": False,
            "total_collision_count": 1,
            "ped_collision_count": 0,
            "obstacle_collision_count": 1,
            "near_misses": 0,
            "time_to_goal_norm": 1.0,
            "time_to_goal_norm_success_only": None,
        },
    }
    values = metric_values(row)
    assert values[:4] == (0.0, 1.0, 0, 1)
    assert np.isnan(values[4])
    assert values[5:-1] == (0, 1.0)
    assert np.isnan(values[-1])
    row["outcome"]["collision_event"] = False
    with pytest.raises(ValueError, match="inconsistent collision"):
        metric_values(row)


def test_archive_must_match_public_digest(tmp_path: Path) -> None:
    """A different artifact cannot be analyzed under the release label."""
    archive = tmp_path / "other.tar.gz"
    archive.write_bytes(b"not the release bundle")
    with pytest.raises(ValueError, match="archive SHA-256"):
        Pilot(archive)
