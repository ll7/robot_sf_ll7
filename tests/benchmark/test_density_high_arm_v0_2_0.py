"""Dense-crowd comparison for 0.2.0 (amendment "denser pedestrian traffic").

`_density_high` is `_main` with a denser background crowd in the 25 scenarios that have one.
Analysis fixtures are small synthetic campaigns; seeds are development seeds only.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from robot_sf.benchmark import campaign_v0_2_0_analysis as ana
from tests.benchmark.test_campaign_v0_2_0_analysis import (
    SEEDS,
    analyze,
    bind_arm,
    full_grid,
    refusal_codes,
    row,
    write_campaign,
)

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.new_feature_no_base(reason="The parent has no dense-crowd comparison.")

CROWD = "classic_doorway_low"
CONTROL = "control_without_background_crowd"


def test_treated_scenarios_are_the_dense_matrix_overrides() -> None:
    treated = ana.density_treated_scenarios()
    assert len(treated) == len(set(treated)) == 25
    assert CROWD in treated
    assert CONTROL not in treated


def test_density_high_pairs_crowd_scenarios_and_reports_controls(tmp_path: Path) -> None:
    """The primary shift covers only crowd scenarios; zero-density scenarios are controls."""
    assert "density_high" in ana.COMPARISONS
    scenarios = [CROWD, CONTROL]
    main = write_campaign(
        tmp_path / "main",
        {"x": full_grid(scenarios), "y": full_grid(scenarios)},
        scenarios=scenarios,
    )
    dense = [row(CROWD, k, "collision") for k in SEEDS] + [row(CONTROL, k) for k in SEEDS]
    other = write_campaign(
        tmp_path / "other", {"x": dense, "y": full_grid(scenarios)}, scenarios=scenarios
    )
    result = analyze(main, compare_root=other, comparison="density_high")
    comparison = result["comparison"]
    assert comparison["kind"] == "density_high"
    assert comparison["paired_scenarios"] == 1
    assert "denser background crowds minus main" in comparison["reading"]
    shift = comparison["planners"]["x"]
    assert shift["completion"]["delta"] == pytest.approx(-1.0)
    assert shift["collision"]["delta"] == pytest.approx(1.0)
    assert comparison["controls"]["scenarios"] == [CONTROL]
    assert comparison["controls"]["planners"]["x"]["completion"]["delta"] == pytest.approx(0.0)
    assert "ranking_reversals" in comparison
    report = ana.render_markdown(result)
    assert "scenarios with a background crowd" in report
    assert "1 control scenarios without a background crowd" in report


def test_density_high_needs_the_full_reference_grid(tmp_path: Path) -> None:
    """An arm run that lacks a planner of main is refused instead of pairing a subset."""
    grid = full_grid([CROWD])
    main = write_campaign(tmp_path / "main", {"x": grid, "y": grid}, scenarios=[CROWD])
    other = write_campaign(tmp_path / "arm", {"x": grid}, scenarios=[CROWD])
    with pytest.raises(ana.AnalysisRefused) as exc:
        analyze(main, compare_root=other, comparison="density_high")
    assert refusal_codes(exc) == {"unpaired_comparison"}


def test_density_high_input_must_come_from_its_campaign_file(tmp_path: Path) -> None:
    """A run of another campaign file cannot pass as the dense arm."""
    grid = full_grid([CROWD])
    main = write_campaign(tmp_path / "main", {"x": grid}, scenarios=[CROWD])
    other = write_campaign(tmp_path / "arm", {"x": grid}, scenarios=[CROWD])
    bind_arm(main, "main", reference_for="density_high")
    bind_arm(other, "main", reference_for="density_high")
    with pytest.raises(ana.AnalysisRefused) as exc:
        analyze(main, compare_root=other, comparison="density_high", bind=False)
    assert refusal_codes(exc) == {"comparison_arm_mismatch"}
