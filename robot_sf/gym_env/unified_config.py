"""
Consolidated configuration classes for environments.

This module provides a unified configuration hierarchy that eliminates
duplication and provides clear separation of concerns.
"""

import importlib
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from loguru import logger

if TYPE_CHECKING:
    from robot_sf.ped_ego.unicycle_drive import UnicycleDrivePedestrian

from robot_sf.common.forecast_variants import FORECAST_VARIANT_CHOICES
from robot_sf.gym_env.observation_config import (
    ObservationStackSettings,
    sync_observation_stack_settings,
)
from robot_sf.gym_env.observation_mode import ObservationMode
from robot_sf.gym_env.telemetry_config import TelemetryConfigMixin
from robot_sf.nav.map_config import MapDefinitionPool
from robot_sf.nav.navigation import NavigationSettings
from robot_sf.nav.occupancy_grid import GridConfig
from robot_sf.ped_ego.unicycle_drive import UnicycleDriveSettings
from robot_sf.planner.classic_global_planner import ClassicPlannerConfig
from robot_sf.robot.bicycle_drive import BicycleDriveRobot, BicycleDriveSettings
from robot_sf.robot.differential_drive import (
    DifferentialDriveRobot,
    DifferentialDriveSettings,
)
from robot_sf.robot.holonomic_drive import HolonomicDriveRobot, HolonomicDriveSettings
from robot_sf.robot.rollover_proxy import RolloverProxyParams
from robot_sf.sensor.image_sensor import ImageSensorSettings
from robot_sf.sensor.range_sensor import LidarScannerSettings
from robot_sf.sim.sim_config import SimulationSettings

__all__ = [
    "BaseSimulationConfig",
    "EnvSettings",
    "GridConfig",
    "ImageRobotConfig",
    "MultiRobotConfig",
    "ObservationVisibilitySettings",
    "PedestrianSimulationConfig",
    "RobotSimulationConfig",
    "sync_pedestrian_obstacle_force_alias",
]

PED_OBSTACLE_FORCE_ALIAS_WARNING = (
    "peds_have_obstacle_forces is deprecated; use peds_have_static_obstacle_forces instead."
)


def sync_pedestrian_obstacle_force_alias(
    config: object,
    override: bool | None = None,
    *,
    warn: bool = True,
) -> bool:
    """Synchronize the deprecated pedestrian obstacle-force alias on a config object.

    Args:
        config: Environment config that may expose ``peds_have_static_obstacle_forces``
            and/or the deprecated ``peds_have_obstacle_forces`` alias.
        override: Optional legacy kwarg value. When provided, it wins for backwards
            compatibility and is copied into the canonical static-obstacle field.
        warn: Emit the deprecation warning when a legacy value changes the canonical value.

    Returns:
        bool: Effective static-obstacle force setting to pass to simulator construction.
    """
    static_value = bool(getattr(config, "peds_have_static_obstacle_forces", True))
    alias_value = override
    if alias_value is None:
        alias_value = getattr(config, "peds_have_obstacle_forces", None)

    if alias_value is not None:
        alias_bool = bool(alias_value)
        if warn and alias_bool != static_value:
            logger.warning(PED_OBSTACLE_FORCE_ALIAS_WARNING)
        static_value = alias_bool
        if hasattr(config, "peds_have_static_obstacle_forces"):
            config.peds_have_static_obstacle_forces = static_value  # type: ignore[attr-defined]

    if hasattr(config, "peds_have_obstacle_forces"):
        config.peds_have_obstacle_forces = static_value  # type: ignore[attr-defined]

    return static_value


@dataclass
class ObservationVisibilitySettings:
    """Geometric visibility and synthetic measurement settings for SocNav observations."""

    enabled: bool = True
    fov_degrees: float = 360.0
    max_range_m: float | None = 10.0
    static_occlusion: bool = True
    dynamic_occlusion: bool = True
    tracking_noise_std_m: float = 0.0
    memory_for_lost_pedestrians: bool = True
    # Calibrated on the release scenarios. See docs/benchmark_observation_visibility.md.
    lost_pedestrian_memory_horizon_s: float = 0.5
    ordering_tie_break: str = "legacy"
    include_track_ids: bool = False
    tracking_config: dict[str, Any] | None = None
    tracking_noise_std_mps: float = 0.0

    def __post_init__(self) -> None:
        """Validate geometric limits and observation-derived identity settings."""
        if not 0.0 < self.fov_degrees <= 360.0:
            raise ValueError("fov_degrees must be <= 360 and positive")
        if self.max_range_m is not None and (
            not math.isfinite(self.max_range_m) or self.max_range_m <= 0.0
        ):
            raise ValueError("max_range_m must be finite and positive")
        if not math.isfinite(self.tracking_noise_std_m) or self.tracking_noise_std_m < 0:
            raise ValueError("tracking_noise_std_m must be finite and non-negative")
        if not math.isfinite(self.tracking_noise_std_mps) or self.tracking_noise_std_mps < 0:
            raise ValueError("tracking_noise_std_mps must be finite and non-negative")
        if (
            not math.isfinite(self.lost_pedestrian_memory_horizon_s)
            or self.lost_pedestrian_memory_horizon_s < 0
        ):
            raise ValueError("lost_pedestrian_memory_horizon_s must be finite and non-negative")
        ordering = str(self.ordering_tie_break).strip().lower()
        if ordering not in {"legacy", "stable"}:
            raise ValueError("ordering_tie_break must be 'legacy' or 'stable'")
        self.ordering_tie_break = ordering
        if type(self.include_track_ids) is not bool:
            raise TypeError("include_track_ids must be a bool")
        if self.tracking_config is not None:
            if not isinstance(self.tracking_config, Mapping):
                raise TypeError("tracking_config must be a mapping or None")
            self.tracking_config = dict(self.tracking_config)

    def to_metadata(self) -> dict[str, Any]:
        """Return JSON-safe visibility settings metadata."""
        return {
            "enabled": bool(self.enabled),
            "fov_degrees": float(self.fov_degrees),
            "max_range_m": None if self.max_range_m is None else float(self.max_range_m),
            "static_occlusion": bool(self.static_occlusion),
            "dynamic_occlusion": bool(self.dynamic_occlusion),
            "tracking_noise_std_m": float(self.tracking_noise_std_m),
            "tracking_noise_std_mps": float(self.tracking_noise_std_mps),
            "memory_for_lost_pedestrians": bool(self.memory_for_lost_pedestrians),
            "lost_pedestrian_memory_horizon_s": float(self.lost_pedestrian_memory_horizon_s),
            "ordering_tie_break": self.ordering_tie_break,
            "include_track_ids": bool(self.include_track_ids),
            "tracking_config": (
                None if self.tracking_config is None else dict(self.tracking_config)
            ),
        }

    def effective_metadata(self) -> dict[str, Any]:
        """Return the contract in use, including effective values for the control."""
        metadata = self.to_metadata()
        if not self.enabled:
            metadata.update(
                fov_degrees=360.0,
                max_range_m=None,
                static_occlusion=False,
                dynamic_occlusion=False,
                tracking_noise_std_m=0.0,
                tracking_noise_std_mps=0.0,
            )
        if (
            not self.enabled
            or not self.memory_for_lost_pedestrians
            or self.lost_pedestrian_memory_horizon_s == 0.0
        ):
            metadata.update(
                memory_for_lost_pedestrians=False,
                lost_pedestrian_memory_horizon_s=0.0,
            )
        return metadata


@dataclass
class BaseSimulationConfig(TelemetryConfigMixin):
    """
    Core simulation configuration shared by all environments.

    This replaces the multiple overlapping configuration classes with
    a single, consistent base configuration.
    """

    sim_config: SimulationSettings = field(default_factory=SimulationSettings)
    map_pool: MapDefinitionPool = field(default_factory=MapDefinitionPool)
    # Optional map id to select deterministically from map_pool. When None, selection is random.
    map_id: str | None = None
    lidar_config: LidarScannerSettings = field(default_factory=LidarScannerSettings)
    # Optional UI/render scaling factor for SimulationView; when None, defaults apply.
    render_scaling: int | None = None
    # Backend selection and sensor wiring via registries
    backend: str = "fast-pysf"
    sensors: list[dict] = field(default_factory=list)
    observation_mode: ObservationMode = ObservationMode.DEFAULT_GYM
    observation_stack: ObservationStackSettings = field(default_factory=ObservationStackSettings)
    observation_visibility: ObservationVisibilitySettings = field(
        default_factory=ObservationVisibilitySettings,
    )
    sample_positions_globally: bool = field(
        default=False,
        metadata={
            "doc": "When True, sample start/goal anywhere in free space instead of spawn/goal zones."
        },
    )

    def __post_init__(self):
        """Validate that all required fields are initialized.

        Raises:
            ValueError: When any of the required fields are missing.
        """
        if not self.sim_config or not self.map_pool or not self.lidar_config:
            raise ValueError("All configuration fields must be initialized!")
        sync_observation_stack_settings(self)
        self._validate_telemetry()


@dataclass
class RobotSimulationConfig(BaseSimulationConfig):
    """
    Configuration for robot-based environments.

    Extends base configuration with robot-specific settings.
    """

    robot_config: DifferentialDriveSettings | BicycleDriveSettings | HolonomicDriveSettings = field(
        default_factory=DifferentialDriveSettings,
    )
    # Opt-in PPO interface; existing environments retain acceleration actions.
    ppo_action_semantics: str = "acceleration"
    # Environment behavior flags
    use_image_obs: bool = field(default=False)
    # Internal non-hardware three-wheeled rollover proxy. Disabled by default so
    # existing benchmark/training runs keep identical episode semantics.
    rollover_proxy_enabled: bool = field(default=False)
    rollover_proxy_params: RolloverProxyParams = field(default_factory=RolloverProxyParams)
    rollover_proxy_penalty: float = field(default=0.0)
    # Explicit force flags (new API).
    peds_have_static_obstacle_forces: bool = field(default=True)
    peds_have_robot_repulsion: bool | None = field(default=None)
    # Deprecated alias (obstacle forces only). Kept for backwards compatibility.
    peds_have_obstacle_forces: bool | None = field(default=None)
    use_planner: bool = field(default=False)
    planner_clearance_margin: float = field(default=0.3)

    # Occupancy grid configuration
    grid_config: GridConfig | None = field(default=None)
    use_occupancy_grid: bool = field(default=False)
    # Grid observation flag - when True, includes occupancy grid in observation space
    include_grid_in_observation: bool = field(default=False)
    # Grid visualization configuration
    show_occupancy_grid: bool = field(
        default=False, metadata={"doc": "Show occupancy grid overlay in pygame visualization"}
    )
    grid_visualization_alpha: float = field(
        default=0.5,
        metadata={"doc": "Alpha blending for grid overlay (0.0=transparent, 1.0=opaque)"},
    )
    # Planner backend selection: "classic" (default) or "visibility"
    planner_backend: str = field(default="classic")
    planner_classic_config: ClassicPlannerConfig | None = field(default=None)
    navigation_settings: NavigationSettings = field(default_factory=NavigationSettings)
    # Forecast variant selection for planners that consume ProbabilisticPredictor baselines.
    # "none" disables baseline forecast consumption and uses the planner's default behavior.
    forecast_variant: str = field(default="none")
    predictive_foresight_enabled: bool = field(default=False)
    predictive_foresight_model_id: str = field(default="predictive_proxy_selected_v2_full")
    predictive_foresight_checkpoint_path: str | None = field(default=None)
    predictive_foresight_device: str = field(default="cpu")
    predictive_foresight_max_agents: int = field(default=16)
    predictive_foresight_horizon_steps: int = field(default=8)
    predictive_foresight_rollout_dt: float = field(default=0.2)
    predictive_foresight_ego_conditioning: bool = field(default=False)
    predictive_foresight_near_distance: float = field(default=0.7)
    predictive_foresight_front_corridor_length: float = field(default=3.0)
    predictive_foresight_front_corridor_half_width: float = field(default=1.0)
    # Route waypoint observation for DWA global-route probe (flag-gated, default OFF)
    include_route_waypoints: bool = field(default=False)
    include_goal_next_valid: bool = field(default=False)
    # SocNav observation layout: v1 publishes pedestrian positions in world coordinates
    # (historical); v2 publishes the whole pedestrian list in the robot frame (#9752).
    socnav_observation_version: str = field(default="v1")

    def __post_init__(self):
        """Validate robot-specific configuration.

        Raises:
            ValueError: If required configs are missing or invalid.
        """
        super().__post_init__()
        if not self.robot_config:
            raise ValueError("Robot configuration must be initialized!")

        self._sync_force_flags()
        self._init_grid_config()
        self._validate_grid_observation()
        self._validate_grid_visualization()
        self._validate_planner_config()
        self._validate_global_sampling()
        self._validate_rollover_proxy()
        self._validate_forecast_variant()
        self._validate_predictive_foresight()
        if self.socnav_observation_version not in ("v1", "v2"):
            raise ValueError(
                "socnav_observation_version must be 'v1' or 'v2'; "
                f"got {self.socnav_observation_version!r}"
            )

    def _validate_rollover_proxy(self) -> None:
        """Validate opt-in rollover proxy reward settings."""
        if not isinstance(self.rollover_proxy_params, RolloverProxyParams):
            raise TypeError(
                "rollover_proxy_params must be a RolloverProxyParams instance; "
                f"got {type(self.rollover_proxy_params)!r}"
            )
        if not math.isfinite(self.rollover_proxy_penalty) or self.rollover_proxy_penalty > 0.0:
            raise ValueError("rollover_proxy_penalty must be a finite non-positive value.")

    def _validate_forecast_variant(self) -> None:
        """Validate the forecast variant selector when configured."""
        if self.forecast_variant not in FORECAST_VARIANT_CHOICES:
            raise ValueError(
                f"forecast_variant must be one of {list(FORECAST_VARIANT_CHOICES)}; "
                f"got {self.forecast_variant!r}"
            )

    def _validate_predictive_foresight(self) -> None:
        """Validate predictive foresight numeric parameters when configured."""
        checks = {
            "predictive_foresight_max_agents": (
                int(self.predictive_foresight_max_agents) > 0,
                "must be > 0",
            ),
            "predictive_foresight_horizon_steps": (
                int(self.predictive_foresight_horizon_steps) > 0,
                "must be > 0",
            ),
            "predictive_foresight_rollout_dt": (
                float(self.predictive_foresight_rollout_dt) > 0.0,
                "must be > 0",
            ),
            "predictive_foresight_near_distance": (
                float(self.predictive_foresight_near_distance) >= 0.0,
                "must be >= 0",
            ),
            "predictive_foresight_front_corridor_length": (
                float(self.predictive_foresight_front_corridor_length) >= 0.0,
                "must be >= 0",
            ),
            "predictive_foresight_front_corridor_half_width": (
                float(self.predictive_foresight_front_corridor_half_width) >= 0.0,
                "must be >= 0",
            ),
        }
        for field_name, (ok, expectation) in checks.items():
            if not ok:
                raise ValueError(f"{field_name} {expectation}")

    def _init_grid_config(self) -> None:
        """Initialize and validate the occupancy grid configuration.

        Raises:
            ValueError: When grid_config is of the wrong type.
        """
        if self.use_occupancy_grid and self.grid_config is None:
            self.grid_config = GridConfig()

        if self.grid_config is not None and not isinstance(self.grid_config, GridConfig):
            raise ValueError(
                f"grid_config must be GridConfig instance, got {type(self.grid_config)}"
            )

    def _validate_grid_observation(self) -> None:
        """Validate observation-related grid settings.

        Raises:
            ValueError: When observation flags are inconsistent with grid usage.
        """
        if not self.include_grid_in_observation:
            return

        if not self.use_occupancy_grid:
            raise ValueError("include_grid_in_observation=True requires use_occupancy_grid=True")

        if self.grid_config is None:
            raise ValueError("include_grid_in_observation=True requires valid grid_config")

    def _validate_grid_visualization(self) -> None:
        """Validate grid visualization settings.

        Raises:
            ValueError: When visualization flags are inconsistent or alpha is out of range.
        """
        if not self.show_occupancy_grid:
            return

        if not self.use_occupancy_grid:
            raise ValueError("show_occupancy_grid=True requires use_occupancy_grid=True")

        if not 0.0 <= self.grid_visualization_alpha <= 1.0:
            raise ValueError("grid_visualization_alpha must be between 0.0 and 1.0")

    def _validate_planner_config(self) -> None:
        """Validate planner-related configuration."""
        if self.planner_clearance_margin < 0:
            raise ValueError("planner_clearance_margin cannot be negative")
        if self.planner_backend not in {"visibility", "classic"}:
            raise ValueError("planner_backend must be one of {'visibility', 'classic'}")

    def _sync_force_flags(self) -> None:
        """Sync deprecated force flags and prf_config for backwards compatibility."""
        sync_pedestrian_obstacle_force_alias(self)

        if self.peds_have_robot_repulsion is not None:
            self.sim_config.prf_config.is_active = bool(self.peds_have_robot_repulsion)
        else:
            self.peds_have_robot_repulsion = bool(self.sim_config.prf_config.is_active)

    def _validate_global_sampling(self) -> None:
        """Ensure global sampling is only enabled when planner-based routing is active."""
        if self.sample_positions_globally and not self.use_planner:
            raise ValueError("sample_positions_globally=True requires use_planner=True")

    def robot_factory(self) -> DifferentialDriveRobot | BicycleDriveRobot | HolonomicDriveRobot:
        """Create a robot instance based on configuration.

        Returns:
            Robot instance (DifferentialDriveRobot or BicycleDriveRobot) from config.
        """
        if isinstance(self.robot_config, DifferentialDriveSettings):
            return DifferentialDriveRobot(self.robot_config)
        elif isinstance(self.robot_config, BicycleDriveSettings):
            return BicycleDriveRobot(self.robot_config)
        elif isinstance(self.robot_config, HolonomicDriveSettings):
            return HolonomicDriveRobot(self.robot_config)
        else:
            raise NotImplementedError(f"Unsupported robot type: {type(self.robot_config)}")


@dataclass
class ImageRobotConfig(RobotSimulationConfig):
    """
    Configuration for robot environments with image observations.

    Automatically enables image observations and includes image sensor settings.
    """

    image_config: ImageSensorSettings = field(default_factory=ImageSensorSettings)
    use_image_obs: bool = field(default=True)  # Override default to True

    def __post_init__(self):
        """Validate image-specific configuration."""
        super().__post_init__()
        if not self.image_config:
            raise ValueError(
                "Image configuration must be initialized when using image observations!",
            )


@dataclass
class PedestrianSimulationConfig(RobotSimulationConfig):
    """
    Configuration for pedestrian environments.

    Includes both robot and ego pedestrian configurations for adversarial training.
    """

    ego_ped_config: UnicycleDriveSettings = field(default_factory=UnicycleDriveSettings)
    ego_ped_lidar_config: LidarScannerSettings | None = None
    spawn_near_robot: bool = True  # Whether to spawn the ego pedestrian near the robot

    def __post_init__(self):
        """Validate pedestrian-specific configuration."""
        super().__post_init__()
        if not self.ego_ped_config:
            raise ValueError("Ego pedestrian configuration must be initialized!")
        if isinstance(self.ego_ped_lidar_config, dict):
            self.ego_ped_lidar_config = LidarScannerSettings(**self.ego_ped_lidar_config)
        elif self.ego_ped_lidar_config is not None and not isinstance(
            self.ego_ped_lidar_config,
            LidarScannerSettings,
        ):
            raise TypeError(
                "ego_ped_lidar_config must be a LidarScannerSettings instance, dict, or None",
            )
        if not isinstance(self.spawn_near_robot, bool):
            raise TypeError("spawn_near_robot must be a bool")

        # Ensure radius consistency between ego pedestrian and simulation
        self.ego_ped_config.radius = self.sim_config.ped_radius

    def pedestrian_factory(self) -> "UnicycleDrivePedestrian":
        """Create a pedestrian instance based on configuration.

        Returns:
            UnicycleDrivePedestrian instance created from ego_ped_config.
        """
        module = importlib.import_module("robot_sf.ped_ego.unicycle_drive")
        UnicycleDrivePedestrian = module.UnicycleDrivePedestrian

        if isinstance(self.ego_ped_config, UnicycleDriveSettings):
            return UnicycleDrivePedestrian(self.ego_ped_config)
        else:
            raise NotImplementedError(f"Unsupported pedestrian type: {type(self.ego_ped_config)}")


@dataclass
class MultiRobotConfig(RobotSimulationConfig):
    """
    Configuration for multi-robot environments.
    """

    num_robots: int = field(default=1)

    def __post_init__(self):
        """Validate multi-robot configuration."""
        super().__post_init__()
        if self.num_robots < 1:
            raise ValueError("Number of robots must be at least 1!")


# Backward compatibility - these can be deprecated gradually
@dataclass
class EnvSettings(RobotSimulationConfig):
    """Deprecated: Use RobotSimulationConfig instead."""


@dataclass
class RobotEnvSettings(ImageRobotConfig):
    """Deprecated: Use ImageRobotConfig instead."""


@dataclass
class PedEnvSettings(PedestrianSimulationConfig):
    """Deprecated: Use PedestrianSimulationConfig instead."""
