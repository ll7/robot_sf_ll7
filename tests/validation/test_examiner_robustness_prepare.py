"""Round-trip coverage for the examiner robustness treatment matrices."""

from __future__ import annotations

from loguru import logger

from robot_sf.benchmark.map_runner.map_runner_env import build_env_config
from robot_sf.training.scenario_loader import load_scenarios
from scripts.validation import examiner_robustness_20261012 as examiner


def test_prepared_treatments_reload_with_legacy_drive(tmp_path, monkeypatch):
    """All ten matrices retain their treatment radii and historical drive limits."""
    for subdir in ("configs", "maps"):
        (tmp_path / subdir).symlink_to(examiner.ROOT / subdir, target_is_directory=True)
    config_dir = tmp_path / "generated"
    monkeypatch.setattr(examiner, "ROOT", tmp_path)
    monkeypatch.setattr(examiner, "CONFIG", config_dir)
    monkeypatch.setattr(examiner, "EVIDENCE", tmp_path / "evidence")
    monkeypatch.setattr(logger, "remove", lambda: None)

    examiner.prepare()

    radii = {"legacy": 1.0}
    radii.update(
        {
            f"r{radius:g}_v{speed:g}": radius
            for radius in (0.3, 0.5, 1.0)
            for speed in (0.65, 1, 1.3)
        }
    )
    for treatment, radius in radii.items():
        matrix = config_dir / f"{treatment}.yaml"
        scenarios = load_scenarios(matrix, base_dir=tmp_path)
        assert sorted(row["name"] for row in scenarios) == sorted(examiner.FAMILIES.values())
        for scenario in scenarios:
            # The runner resolves reloaded map paths against its loader base directory.
            resolved = dict(scenario, map_file=str((tmp_path / scenario["map_file"]).resolve()))
            robot = build_env_config(resolved, scenario_path=matrix).robot_config
            assert robot.radius == radius
            assert robot.max_angular_speed == 1.0
            assert robot.max_angular_accel == 1.0
            assert robot.max_linear_accel == robot.max_linear_decel == 1.0
