"""Robot geometry defaults and fail-closed runtime binding."""

from __future__ import annotations

import pytest

from robot_sf.common.robot_defaults import DEFAULT_ROBOT_RADIUS, get_default_robot_radius
from robot_sf.robot.bicycle_drive import BicycleDriveSettings
from robot_sf.robot.differential_drive import DifferentialDriveSettings
from robot_sf.robot.holonomic_drive import HolonomicDriveSettings


class TestDefaultRobotRadiusConstant:
    """Tests for the central DEFAULT_ROBOT_RADIUS constant."""

    def test_constant_has_expected_value(self) -> None:
        """T001: Verify DEFAULT_ROBOT_RADIUS is 0.35 metres."""
        assert DEFAULT_ROBOT_RADIUS == 0.35

    def test_get_default_robot_radius_returns_constant(self) -> None:
        """T002: Verify get_default_robot_radius() returns the constant."""
        assert get_default_robot_radius() == DEFAULT_ROBOT_RADIUS


class TestRobotSettingsUseConstant:
    """Tests that robot settings classes use the central constant."""

    def test_differential_drive_settings_default_radius(self) -> None:
        """T003: Verify DifferentialDriveSettings uses the central constant."""
        settings = DifferentialDriveSettings()
        assert settings.radius == DEFAULT_ROBOT_RADIUS, (
            "DifferentialDriveSettings should use DEFAULT_ROBOT_RADIUS"
        )

    def test_bicycle_drive_settings_default_radius(self) -> None:
        """T004: Verify BicycleDriveSettings uses the central constant."""
        settings = BicycleDriveSettings()
        assert settings.radius == DEFAULT_ROBOT_RADIUS, (
            "BicycleDriveSettings should use DEFAULT_ROBOT_RADIUS"
        )

    def test_holonomic_drive_settings_default_radius(self) -> None:
        """T005: Verify HolonomicDriveSettings uses the central constant."""
        settings = HolonomicDriveSettings()
        assert settings.radius == DEFAULT_ROBOT_RADIUS, (
            "HolonomicDriveSettings should use DEFAULT_ROBOT_RADIUS"
        )


class TestDivergentDefaultsDocumented:
    """Tests that divergent defaults are documented."""

    def test_occupancy_grid_default_is_documented(self) -> None:
        """T006: Verify occupancy_grid.py documents its divergent default (0.3m)."""
        from robot_sf.nav.occupancy_grid import GridConfig

        config = GridConfig()
        # The occupancy grid default is 0.3m, which differs from DEFAULT_ROBOT_RADIUS
        # This is intentional to avoid changing benchmark metrics
        assert config.robot_radius == 0.3, (
            "GridConfig robot_radius should be 0.3m (divergent, documented)"
        )

    def test_base_env_planner_rejects_missing_radius(self) -> None:
        """Map planner construction requires a configured footprint."""
        from types import SimpleNamespace
        from unittest.mock import MagicMock

        from robot_sf.gym_env.base_env import attach_planner_to_map

        env_config = SimpleNamespace(use_planner=True, planner_backend="custom", robot_config=None)
        with pytest.raises(ValueError, match="radius"):
            attach_planner_to_map(MagicMock(_use_planner=False), env_config)


def test_snqi_proxy_rejects_missing_radius() -> None:
    """The SNQI proxy does not invent a footprint for clearance metrics."""
    from types import SimpleNamespace

    from robot_sf.gym_env.snqi_proxy import _resolve_robot_radius

    with pytest.raises(ValueError, match="radius"):
        _resolve_robot_radius(SimpleNamespace())
