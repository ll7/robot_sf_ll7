"""PyGame simulation renderer for RobotSF.

This module renders simulator states to a pygame surface, handles playback
interactions, and optionally records image sequences for visualization artifacts.
"""

import os
import sys
from copy import copy
from dataclasses import dataclass, field
from math import ceil, cos, floor, pi, sin
from typing import cast

os.environ["PYGAME_HIDE_SUPPORT_PROMPT"] = "hide"

import numpy as np

try:
    import pygame
except ImportError as err:
    pygame = None  # type: ignore[assignment]
    _PYGAME_IMPORT_ERROR = err

from loguru import logger

from robot_sf.common.robot_defaults import DEFAULT_ROBOT_RADIUS
from robot_sf.common.types import PedPose, RobotPose, Vec2D
from robot_sf.nav.map_config import MapDefinition, Obstacle
from robot_sf.nav.occupancy_grid import (
    OCCUPANCY_FREE_THRESHOLD,
    GridChannel,
    OccupancyGrid,
)
from robot_sf.render import colors
from robot_sf.render.sim_state import VisualizableAction
from robot_sf.render.sim_state import VisualizableSimState as _VisualizableSimState

# Make moviepy optional
try:
    from moviepy import ImageSequenceClip

    MOVIEPY_AVAILABLE = True
except (ImportError, PermissionError):
    # MoviePy loads a discovered .env while importing. An unreadable optional
    # configuration must not break CLI help or users who do not record video.
    MOVIEPY_AVAILABLE = False
    logger.warning(
        "MoviePy is not available. Video recording is disabled. Have you installed ffmpeg?",
    )

from robot_sf.render.sim_view_text_overlay import SimViewTextOverlay

## Note: PYGAME_HIDE_SUPPORT_PROMPT is set before importing pygame above


BACKGROUND_COLOR = colors.WHITE
BACKGROUND_COLOR_TRANSP = (*colors.WHITE, 128)
OBSTACLE_COLOR = colors.WALL
PED_SPAWN_COLOR = PED_GOAL_COLOR = PED_COLOR = colors.PEDESTRIAN
EGO_PED_COLOR = EGO_PED_ACTION_COLOR = PED_ACTION_COLOR = PED_ROUTE_COLOR = colors.PEDESTRIAN
ROBOT_ROUTE_COLOR = ROBOT_COLOR = ROBOT_GOAL_COLOR = colors.ROBOT
ROBOT_ACTION_COLOR = ROBOT_ACCEL_COLOR = ROBOT_ROTATION_ACTION_COLOR = colors.ROBOT
COLLISION_COLOR = colors.GRAY
ROBOT_LIDAR_COLOR = (*colors.GRAY, 128)
TEXT_COLOR = (255, 255, 255)  # White text
TEXT_BACKGROUND = (0, 0, 0, 180)  # Semi-transparent black background
TEXT_OUTLINE_COLOR = (0, 0, 0)  # Black outline
TELEMETRY_PANE_PADDING = 10

# Occupancy grid visualization colors
GRID_OBSTACLE_COLOR = colors.WALL
GRID_PEDESTRIAN_COLOR = colors.PEDESTRIAN
GRID_FREE_ALPHA = 0  # Transparent for free cells (no rendering)
_DEFAULT_SPRITE_DIR = os.path.join(os.path.dirname(__file__), "assets")
_DEFAULT_ROBOT_SPRITE = os.path.join(_DEFAULT_SPRITE_DIR, "robot.png")
_DEFAULT_PED_SPRITE = os.path.join(_DEFAULT_SPRITE_DIR, "pedestrian.png")
_DEFAULT_EGO_PED_SPRITE = os.path.join(_DEFAULT_SPRITE_DIR, "ego_pedestrian.png")
_SPRITE_HEADING_OFFSET_RAD = np.pi / 2.0


def _empty_map_definition() -> MapDefinition:
    """Return a minimal valid MapDefinition used as a safe default.

    This avoids needing callers to always supply a map and keeps SimulationView
    construction lightweight for utility or test contexts. The map is a 1x1 square
    with a single spawn/goal triangle; routes are empty.

    Returns:
        MapDefinition: A 1x1 minimal map with single spawn/goal triangle and empty routes.
    """
    rect = ((0.0, 0.0), (1.0, 0.0), (0.0, 1.0))
    bounds = [
        (0.0, 0.0, 1.0, 0.0),
        (1.0, 0.0, 1.0, 1.0),
        (1.0, 1.0, 0.0, 1.0),
        (0.0, 1.0, 0.0, 0.0),
    ]
    return MapDefinition(
        width=1.0,
        height=1.0,
        obstacles=[],
        robot_spawn_zones=[rect],
        ped_spawn_zones=[rect],
        robot_goal_zones=[rect],
        bounds=bounds,  # type: ignore[arg-type]  # bounds format compatible at runtime
        robot_routes=[],
        ped_goal_zones=[rect],
        ped_crowded_zones=[],
        ped_routes=[],
    )


@dataclass
class VisualizableSimState(_VisualizableSimState):
    """Backward-compatible sim_view export using this module's patchable logger."""

    def __post_init__(self):
        """Validate the visualizable state."""
        if self.time_per_step_in_secs is None:
            logger.warning("time_per_step_in_secs is None, defaulting to 0.1s.")
            self.time_per_step_in_secs = 0.1


@dataclass
class SimulationView:
    """
    SimulationView class for rendering the simulation using PyGame.

    Attributes:
        width (float): Width of the simulation window.
        height (float): Height of the simulation window.
        scaling (float): Scaling factor for rendering.
        robot_radius (float): Radius of the robot.
        ego_ped_radius (float): Radius of the ego pedestrian.
        ped_radius (float): Radius of the pedestrian.
        goal_radius (float): Radius of the goal.
        map_def (MapDefinition): Definition of the map.
        obstacles (List[Obstacle]): List of obstacles in the simulation.
        caption (str): Caption of the simulation window.
        focus_on_robot (bool): Whether to focus the camera on the robot.
        focus_on_ego_ped (bool): Whether to focus the camera on the ego pedestrian.
        record_video (bool): Whether to record the simulation as a video.
        video_path (str): Path to save the recorded video.
        video_fps (float | None): Explicit frames per second for the recorded video. When unset,
            the latest render target FPS is used. When lower than the render target, frame capture
            is downsampled deterministically to this cadence.
        frames (List[np.ndarray]): List of frames recorded for the video.
        clock (pygame.time.Clock): PyGame clock for controlling frame rate.
        screen (pygame.surface.Surface): PyGame surface for rendering.
        font (pygame.font.Font): PyGame font for rendering text.
        size_changed (bool): Whether the window size has changed.
        redraw_needed (bool): Whether a redraw is needed.
        is_exit_requested (bool): Whether an exit is requested.
        is_abortion_requested (bool): Whether an abortion is requested.
        offset (np.ndarray): Offset for the camera.
        display_robot_info (int): Level of robot information to display.
        display_help (bool): Whether to display help text.
        current_target_fps (float): Current target frames per second for rendering.
        display_text: bool = False: Whether to display text on the screen.

    Methods:
        __post_init__(): Initialize PyGame components.
        render(state: VisualizableSimState, target_fps: float = 100):
            Render one frame and handle events.
        exit_simulation(return_frames: bool = False): Exit the simulation.
        clear(): Clears the screen and updates the display.
    """

    width: float = 1280
    height: float = 720
    scaling: float = 10
    robot_radius: float = DEFAULT_ROBOT_RADIUS
    ego_ped_radius: float = 0.4
    ped_radius: float = 0.4
    goal_radius: float = 1.0
    # Provide a minimal valid default map definition (see _empty_map_definition)
    map_def: MapDefinition = field(default_factory=_empty_map_definition)
    obstacles: list[Obstacle] = field(default_factory=list)
    caption: str = "RobotSF Simulation"
    focus_on_robot: bool = True
    focus_on_ego_ped: bool = False
    manual_view_mode: str = "fixed_map"
    record_video: bool = False
    video_path: str | None = None
    video_fps: float | None = None
    frames: list[np.ndarray] = field(default_factory=list)
    clock: pygame.time.Clock = field(init=False)

    # Add UI state fields
    screen: pygame.surface.Surface = field(init=False)
    font: pygame.font.Font = field(init=False)
    size_changed: bool = field(init=False, default=False)
    redraw_needed: bool = field(init=False, default=False)
    is_exit_requested: bool = field(init=False, default=False)
    is_abortion_requested: bool = field(init=False, default=False)
    offset: np.ndarray = field(default_factory=lambda: np.array([0, 0]))
    display_robot_info: int = field(default=0)  # Add this line
    display_help: bool = field(default=False)  # Also add this for help text
    current_target_fps: float = field(default=60.0)  # Add field for current_target_fps
    display_text: bool = field(default=False)  # Add this field to control text visibility
    ped_velocity_scale: float = field(default=1.0)  # Velocity visualization scaling factor
    action_horizon_s: float = field(default=1.0)  # Distance horizon for speed vectors (m/s * s)
    direction_line_length_m: float = field(default=0.5)  # Always-visible direction indicator
    direction_line_width_px: int = field(default=1)
    speed_line_width_px: int = field(default=3)
    speed_line_scale: float = field(default=1.0)
    acceleration_horizon_s: float = field(default=1.0)
    acceleration_line_width_px: int = field(default=3)
    acceleration_line_scale: float = field(default=1.0)
    rotation_arc_radius_scale: float = field(default=1.0)
    rotation_arc_width_px: int = field(default=4)
    robot_rotation_action_max_abs: float = field(default=1.0)
    # Internal flag: True when a display window is created via pygame.display.set_mode
    _use_display: bool = field(init=False, default=False)
    # Maximum number of frames to retain in memory when recording. None means no hard cap.
    # Default chosen to balance typical 720p usage (<~4.4GB for 1200 frames) vs runaway memory.
    max_frames: int | None = field(default=2000)
    _frame_cap_warned: bool = field(init=False, default=False)
    _recording_render_count: int = field(init=False, default=0)
    _recording_capture_credit: float = field(init=False, default=0.0)
    # Grid visualization state
    show_occupancy_grid: bool = field(default=False)  # Show occupancy grid overlay
    occupancy_grid: OccupancyGrid | None = field(default=None)  # Current occupancy grid
    grid_channel_visibility: dict[int, bool] = field(  # Per-channel visibility toggles
        default_factory=lambda: {0: True, 1: True}
    )
    grid_alpha: float = field(default=0.5)  # Alpha blending for grid overlay
    show_lidar: bool = field(default=False)  # Manual lidar ray visualization toggle
    show_observation_space: bool = field(default=False)  # Toggle observation-space overlay
    observation_space_mode: str = field(default="auto")  # auto|lidar|grid|image
    robot_render_mode: str = field(default="circle")  # circle|sprite
    ped_render_mode: str = field(default="circle")  # circle|sprite
    ego_ped_render_mode: str = field(default="circle")  # circle|sprite
    robot_sprite_path: str | None = field(default=None)
    ped_sprite_path: str | None = field(default=None)
    ego_ped_sprite_path: str | None = field(default=None)
    # Pass colors.LEGACY_COLORS to reproduce the original marks and colors.
    legacy_marks: bool = field(default=False, kw_only=True)
    capture_sensor_frame: bool = field(init=False, default=False)
    sensor_screen: pygame.Surface | None = field(init=False, default=None, repr=False)
    color_overrides: dict[str, tuple[int, ...]] | None = field(default=None)
    _sprite_cache: dict[str, pygame.surface.Surface | None] = field(
        init=False, default_factory=dict
    )
    _sprite_warning_once: set[str] = field(init=False, default_factory=set)
    _ped_last_directions: list[tuple[float, float]] = field(init=False, default_factory=list)
    _robot_start: Vec2D | None = field(init=False, default=None)
    _prev_robot_pose_xy: tuple[float, float] | None = field(init=False, default=None)
    _prev_robot_speed_vec: np.ndarray | None = field(init=False, default=None)
    _camera_center_world: tuple[float, float] | None = field(init=False, default=None)
    _camera_rotation_rad: float | None = field(init=False, default=None)
    _camera_rotation_cos: float | None = field(init=False, default=None)
    _camera_rotation_sin: float | None = field(init=False, default=None)
    _prev_offset_for_ego_up: tuple[float, float] | None = field(init=False, default=None)
    # Telemetry pane state
    show_telemetry_panel: bool = field(default=False)
    telemetry_session: object | None = field(default=None)
    telemetry_layout: str = field(default="vertical_split")

    def __post_init__(self):
        """Initialize PyGame components."""
        if pygame is None:
            raise ImportError(
                "Visualization features require optional dependency 'pygame'. "
                "Install with: pip install robot_sf[viz] (or uv sync --extra viz)"
            ) from _PYGAME_IMPORT_ERROR
        logger.debug("Initializing the simulation view.")
        # Environment variable override for max_frames (e.g., runtime tuning / CI scenarios)
        env_cap = os.environ.get("ROBOT_SF_MAX_VIDEO_FRAMES")
        if env_cap is not None:
            raw = env_cap.strip().lower()
            if raw in {"none", "", "-1"}:
                self.max_frames = None
                logger.debug(
                    "ROBOT_SF_MAX_VIDEO_FRAMES set to '{}' -> disabling frame cap (max_frames=None)",
                    env_cap,
                )
            else:
                try:
                    parsed = int(raw)
                    if parsed <= 0:
                        raise ValueError
                    self.max_frames = parsed
                    logger.debug(
                        "ROBOT_SF_MAX_VIDEO_FRAMES override applied: max_frames={}",
                        parsed,
                    )
                except (ValueError, TypeError):  # pragma: no cover - invalid-config diagnostic
                    # Surface the caught exception's traceback: the invalid value and
                    # default were previously discarded by the printf-% template (#6837).
                    logger.opt(exception=True).warning(
                        "Invalid ROBOT_SF_MAX_VIDEO_FRAMES value '{}' (expected positive int or 'none'). Using default {}.",
                        env_cap,
                        self.max_frames,
                    )
        pygame.init()
        pygame.font.init()
        self.clock = pygame.time.Clock()

        if self.record_video and not self.video_path:
            logger.warning(
                "record_video=True but no video_path provided; frames will be buffered but no file will be written.",
            )

        # Check if we're running in a headless environment
        is_headless = self._is_headless_environment()

        if self.record_video or is_headless:
            # Create offscreen surface for recording or headless mode
            self._use_display = False
            self.screen = pygame.Surface((int(self.width), int(self.height)))
            if self.record_video:
                logger.debug("Created offscreen surface for video recording")
            else:
                logger.debug("Created offscreen surface for headless mode")
        else:
            # Create window for display
            self._use_display = True
            self.screen = pygame.display.set_mode(
                (int(self.width), int(self.height)),
                pygame.RESIZABLE,
            )
            pygame.display.set_caption(self.caption)
        self.font = pygame.font.Font(None, 36)
        # Text-overlay collaborator (god-class split, see #4989/#4770). Held as
        # an instance attribute and reached through delegating methods so the
        # public/protected text-overlay surface stays on SimulationView.
        self._text_overlay = SimViewTextOverlay(self)
        self._validate_render_modes()

    def _validate_render_modes(self) -> None:
        """Validate configured render modes and coerce invalid values to circle."""
        valid_modes = {"circle", "sprite"}
        for attr_name in ("robot_render_mode", "ped_render_mode", "ego_ped_render_mode"):
            mode = getattr(self, attr_name)
            if mode not in valid_modes:
                logger.warning(
                    "Invalid {} '{}'; falling back to 'circle'.",
                    attr_name,
                    mode,
                )
                setattr(self, attr_name, "circle")
        valid_obs_modes = {"auto", "lidar", "grid", "image"}
        if self.observation_space_mode not in valid_obs_modes:
            logger.warning(
                "Invalid observation_space_mode '{}'; falling back to 'auto'.",
                self.observation_space_mode,
            )
            self.observation_space_mode = "auto"

    @property
    def _legacy_marks(self) -> bool:
        """Keep the original geometry for the legacy and presentation presets."""
        return self.legacy_marks or self.color_overrides == colors.LEGACY_COLORS

    def _style_color(self, role: str, default: tuple[int, ...]) -> tuple[int, ...]:
        """Resolve one role color through the opt-in presentation overrides.

        Returns:
            The override for ``role`` when ``color_overrides`` names it,
            otherwise ``default`` unchanged.
        """
        if self.color_overrides is not None and role in self.color_overrides:
            return self.color_overrides[role]
        return default

    def _is_headless_environment(self) -> bool:
        """Return True if the runtime should be treated as headless.

        Rules:
        1) Always consider headless when SDL_VIDEODRIVER == "dummy" (cross-platform).
        2) On Linux, consider headless only when both DISPLAY and WAYLAND_DISPLAY
           are missing or empty (covers X11 and Wayland).
        3) Do not use MPLBACKEND as a signal for pygame headless decisions.

        Returns:
            bool: True if environment is headless (dummy driver or missing display on Linux).
        """
        sdl_driver = os.environ.get("SDL_VIDEODRIVER", "")
        display = os.environ.get("DISPLAY", "")
        wayland = os.environ.get("WAYLAND_DISPLAY", "")

        # Universal dummy video driver implies headless
        if sdl_driver == "dummy":
            logger.debug(
                "Headless environment detected: "
                f"DISPLAY='{display}', WAYLAND_DISPLAY='{wayland}', SDL_VIDEODRIVER='{sdl_driver}'",
            )
            return True

        # Platform-specific handling
        if sys.platform.startswith("linux"):
            is_headless = display == "" and wayland == ""
            if is_headless:
                logger.debug(
                    "Headless environment detected: "
                    f"DISPLAY='{display}', WAYLAND_DISPLAY='{wayland}', SDL_VIDEODRIVER='{sdl_driver}'",
                )
            return is_headless

        # On non-Linux platforms, rely on SDL driver only (do not treat missing DISPLAY as headless)
        return False

    def render(self, state: VisualizableSimState, target_fps: float = 60) -> None:
        """
        Render one frame and handle events.

        Args:
            state (VisualizableSimState): The current state of the simulation to be visualized.
            target_fps (float, optional): Target frames per second for displaying the simulation.
                Defaults to 60 fps.
        """
        # Handle events on main thread
        self._process_events()

        if self.is_exit_requested:
            self._handle_exit()
            return

        # Render the frame
        self._prepare_frame(state)

        # Capture or display the frame
        self._finalize_frame(target_fps)

    def _process_events(self):
        """Process pygame events."""
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self._handle_quit()
            elif event.type == pygame.VIDEORESIZE:
                self._handle_video_resize(event)
            elif event.type == pygame.KEYDOWN:
                self._handle_keydown(event)

    def _handle_exit(self):
        """Handle the exit state."""
        pygame.quit()

    def _prepare_frame(self, state: VisualizableSimState):
        """Prepare a new frame with the given state."""
        # Adjust the view based on the focus
        self._move_camera(state)
        if self.capture_sensor_frame:
            # Snapshot before drawing updates velocity history. Never process
            # events, tick the clock or append a video frame on the sensor pass.
            sensor = copy(self)
            sensor._ped_last_directions = self._ped_last_directions.copy()
            sensor._text_overlay = SimViewTextOverlay(sensor)
            sensor.legacy_marks = True
            sensor.color_overrides = colors.sensor_colors(self.color_overrides)
            if (
                self.sensor_screen is None
                or self.sensor_screen.get_size() != self.screen.get_size()
            ):
                self.sensor_screen = pygame.Surface(self.screen.get_size())
            sensor.screen = self.sensor_screen
            sensor._paint_frame(state)
        self._paint_frame(state)

    def _paint_frame(self, state: VisualizableSimState) -> None:
        """Paint one surface using the current camera and style."""
        self.screen.fill(self._style_color("background", BACKGROUND_COLOR))

        # Draw scene components in order
        self._draw_static_elements()
        self._draw_dynamic_elements(state)
        self._draw_information(state)
        self._render_telemetry_panel()

    def _draw_static_elements(self):
        """Draw static elements like obstacles and grid."""
        if self.map_def.obstacles:
            self._draw_obstacles()
        self._draw_grid(grid_color=self._style_color("grid", colors.LIGHT_GRAY))

    def _draw_dynamic_elements(self, state: VisualizableSimState):
        """Draw dynamic elements based on the simulation state."""
        mode = self._observation_overlay_mode(state)
        self._draw_sensor_data(state, mode=mode)
        if not self._legacy_marks:
            self._draw_planned_path(state)
            if getattr(state, "timestep", None) == 0:
                pose = getattr(state, "robot_pose", None)
                self._robot_start = tuple(pose[0]) if pose is not None else None
            if self._robot_start is not None:
                self._square(self._robot_start, self._style_color("robot", ROBOT_COLOR), start=True)
        self._draw_actions(state)
        self._draw_entities(state)
        if self._legacy_marks:
            self._draw_planned_path(state)
        # Draw occupancy grid overlay after entities so it appears on top
        if (
            (mode == "grid" or self.show_occupancy_grid)
            and hasattr(state, "robot_pose")
            and state.robot_pose is not None
            and (not isinstance(state.robot_pose, np.ndarray) or state.robot_pose.size > 0)
        ):
            self._render_occupancy_grid(state.robot_pose)
        if mode == "image":
            self._render_observation_image(getattr(state, "observation_image", None))

    def _draw_sensor_data(self, state: VisualizableSimState, mode: str | None = None):
        """Draw sensor data like lidar rays."""
        if mode is None:
            mode = self._observation_overlay_mode(state)
        if not (self.show_lidar or mode == "lidar"):
            return
        if hasattr(state, "ray_vecs") and state.ray_vecs is not None:
            self._augment_lidar(state.ray_vecs)
        if (
            hasattr(state, "ego_ped_pose")
            and state.ego_ped_pose
            and hasattr(state, "ego_ped_ray_vecs")
        ):
            # ego_ped_ray_vecs is Optional; skip if None to avoid TypeError
            if state.ego_ped_ray_vecs is not None:
                self._augment_lidar(state.ego_ped_ray_vecs)

    def _observation_overlay_mode(self, state: VisualizableSimState) -> str:
        """Resolve active observation-space visualization mode for current state.

        Returns:
            str: One of ``none``, ``lidar``, ``grid``, or ``image``.
        """
        if not self.show_observation_space:
            return "none"
        if self.observation_space_mode != "auto":
            return self.observation_space_mode
        if getattr(state, "observation_image", None) is not None:
            return "image"
        if self.occupancy_grid is not None:
            return "grid"
        if getattr(state, "ray_vecs", None) is not None:
            return "lidar"
        return "none"

    def _draw_actions(self, state: VisualizableSimState):
        """Draw action indicators for all entities."""
        if hasattr(state, "ped_actions"):
            self._augment_ped_actions(state.ped_actions)

        if hasattr(state, "robot_pose") and state.robot_pose is not None:
            self._augment_robot_measured_kinematics(state)
        if hasattr(state, "robot_action") and state.robot_action and state.robot_pose is not None:
            self._augment_robot_rotation_action(state.robot_pose, state.robot_action)
            if hasattr(state.robot_action, "goal"):
                goal = state.robot_action.goal
                path = getattr(state, "planned_path", None)
                if not self._legacy_marks and path and len(path) > 2:
                    pygame.draw.circle(
                        self.screen,
                        self._style_color("waypoint", ROBOT_COLOR),
                        self._scale_tuple(goal),
                        max(3, round(self.scaling * 0.25)),
                        width=2,
                    )
                else:
                    self._augment_goal_position(goal)

        if (
            hasattr(state, "ego_ped_pose")
            and hasattr(state, "ego_ped_action")
            and state.ego_ped_action
        ):
            self._augment_action(
                state.ego_ped_action, self._style_color("ego_ped_action", EGO_PED_ACTION_COLOR)
            )

    def _draw_entities(self, state: VisualizableSimState):
        """Draw all entities (robot, pedestrians, etc.)."""
        if hasattr(state, "pedestrian_positions"):
            ped_actions = getattr(state, "ped_actions", None)
            self._draw_pedestrians(state.pedestrian_positions, ped_actions)

        if hasattr(state, "robot_pose"):
            self._draw_robot(state.robot_pose)

        if hasattr(state, "ego_ped_pose") and state.ego_ped_pose:
            self._draw_ego_ped(state.ego_ped_pose)

    def _draw_information(self, state: VisualizableSimState):
        """Draw UI information elements."""
        if self.display_text:
            # Full text display
            self._add_text(state.timestep, state)
            if self.display_help:
                self._add_help_text()
        else:
            # Minimal hint when text is disabled
            self._add_minimal_hint()

    def _finalize_frame(self, target_fps: float):
        """Capture or display the completed frame."""
        # Store the effective render cadence for video encoding and diagnostics.
        self.current_target_fps = target_fps
        if self.record_video:
            if self._should_capture_recording_frame(target_fps):
                self._capture_frame()
        else:
            if self._use_display:
                pygame.display.update()
            # Control frame rate with pygame's clock
            self.clock.tick(target_fps)

    def _effective_video_fps(self) -> float:
        """Return the FPS used when encoding captured frames."""
        if self.video_fps is not None:
            return float(self.video_fps)
        return float(self.current_target_fps)

    def _should_capture_recording_frame(self, target_fps: float) -> bool:
        """Return whether the current render frame should be buffered for video."""
        self._recording_render_count += 1
        capture_fps = self._effective_video_fps()
        render_fps = float(target_fps)
        if capture_fps <= 0.0 or render_fps <= 0.0 or capture_fps >= render_fps:
            return True
        if self._recording_render_count == 1:
            return True

        self._recording_capture_credit += capture_fps / render_fps
        if self._recording_capture_credit + 1e-12 < 1.0:
            return False
        self._recording_capture_credit -= 1.0
        return True

    def _capture_frame(self):
        """Capture the current frame for video recording."""
        # Enforce frame cap (if configured) before capturing new frame
        if self.max_frames is not None and len(self.frames) >= self.max_frames:
            if not self._frame_cap_warned:
                est_bytes = int(self.width * self.height * 3 * len(self.frames))
                est_gb = est_bytes / (1024**3)
                logger.warning(
                    "Max video frame buffer reached (max_frames={}, ~{:.2f} GiB est). "
                    "Halting further frame capture to prevent excessive memory use. "
                    "You can raise this via SimulationView(max_frames=...) or disable via max_frames=None.",
                    self.max_frames,
                    est_gb,
                )
                self._frame_cap_warned = True
            return

        # Use a view for speed, then transpose to (H, W, C) and copy to detach from the Surface.
        # pixels3d() avoids an immediate copy like array3d() does, improving per-frame performance.
        surf_view = pygame.surfarray.pixels3d(self.screen)
        frame_data = np.transpose(surf_view, (1, 0, 2)).copy()
        # Ensure the surface is unlocked before returning (explicitly drop the view)
        del surf_view
        self.frames.append(frame_data)

    @property
    def _timestep_text_pos(self) -> Vec2D:
        """Return the default screen position for timestep text.


        Returns:
            Default ``(x, y)`` text position in screen pixels.
        """
        return (16, 16)

    def _scale_tuple(self, tup: tuple[float, float]) -> tuple[float, float]:
        """scales a tuple of floats by the scaling factor and adds the offset.

        Returns:
            tuple[float, float]: Scaled and offset-adjusted (x, y) coordinates.
        """
        if self._camera_center_world is not None and self._camera_rotation_rad is not None:
            dx = float(tup[0]) - self._camera_center_world[0]
            dy = float(tup[1]) - self._camera_center_world[1]
            x = (
                dx * self._camera_rotation_cos - dy * self._camera_rotation_sin
            ) * self.scaling + self.width / 2
            y = (
                dx * self._camera_rotation_sin + dy * self._camera_rotation_cos
            ) * self.scaling + self.height / 2
            return (x, y)
        x = tup[0] * self.scaling + self.offset[0]
        y = tup[1] * self.scaling + self.offset[1]
        return (x, y)

    def set_manual_view_mode(self, view_mode: object) -> None:
        """Configure the renderer camera mode used by manual-control sessions."""
        normalized = str(getattr(view_mode, "value", view_mode))
        if normalized not in {"fixed_map", "ego_up", "robot_static"}:
            raise NotImplementedError(f"manual view mode is not implemented: {normalized}")
        if normalized in {"ego_up", "robot_static"}:
            if self._prev_offset_for_ego_up is None:
                self._prev_offset_for_ego_up = (
                    float(self.offset[0]),
                    float(self.offset[1]),
                )
            self.manual_view_mode = normalized
            return
        # fixed_map restores any previously saved pan offset.
        self.manual_view_mode = normalized
        self._camera_center_world = None
        self._camera_rotation_rad = None
        self._camera_rotation_cos = None
        self._camera_rotation_sin = None
        if self._prev_offset_for_ego_up is not None:
            self.offset[0] = self._prev_offset_for_ego_up[0]
            self.offset[1] = self._prev_offset_for_ego_up[1]
            self._prev_offset_for_ego_up = None

    def exit_simulation(self, return_frames: bool = False) -> list[np.ndarray] | None:
        """Exit the simulation.

        Returns:
            list[np.ndarray] | None: Captured frames when requested, otherwise ``None``.
        """
        logger.debug("Exiting the simulation.")
        self.is_exit_requested = True
        # Diagnostic guard: warn if recording requested but no frames captured
        if self.record_video:
            if not self.frames:
                logger.warning(
                    "record_video=True but zero frames were captured; video file will not be written. "
                    "Likely causes: (1) render() was never called; (2) early exit before any frame finalized. "
                    "Call render() each step (or enable debug mode) to populate frames.",
                )
            else:
                # Heuristic: sample up to first 5 frames; if all sums are zero, content may be blank
                try:  # pragma: no cover - defensive
                    sample = self.frames[:5]
                    if sample and all(np.array(f).sum() == 0 for f in sample):
                        logger.warning(
                            "record_video=True but captured frames appear empty (all-zero pixel data). "
                            "Ensure drawing code executed before frame capture; verify entities are rendered.",
                        )
                except (TypeError, ValueError) as exc:  # pragma: no cover - defensive diagnostic
                    # Defensive: conversion/summation failed for unexpected frame data
                    logger.debug("Frame sample check failed: {}", exc)
        if return_frames:
            intermediate_frames = self.frames
        self._handle_quit()
        if return_frames:
            logger.debug("Returning intermediate frames.")
            return intermediate_frames

    def _handle_quit(self, _event=None):
        """Handle the quit event of the pygame window."""
        self.is_exit_requested = True
        self.is_abortion_requested = True
        if self.record_video and self.frames and MOVIEPY_AVAILABLE and self.video_path:
            logger.debug("Writing video file.")
            resolved_fps = self._effective_video_fps()
            clip = ImageSequenceClip(self.frames, fps=resolved_fps)
            clip.write_videofile(self.video_path, fps=resolved_fps)
            self.frames = []
        elif self.record_video and self.frames and MOVIEPY_AVAILABLE and not self.video_path:
            logger.warning(
                "record_video=True but video_path is None; cannot write video file. Skipping write.",
            )
        elif self.record_video and self.frames and not MOVIEPY_AVAILABLE:
            logger.warning("MoviePy is not available. Cannot write video file.")

    def _handle_video_resize(self, e):
        """Handle the resize event of the pygame window."""
        self.size_changed = True
        self.width, self.height = e.w, e.h

    def _handle_keydown(self, e):
        """Handle key presses for the simulation view."""
        new_offset = 100
        new_scaling = 1
        if pygame.key.get_mods() & pygame.KMOD_CTRL:
            new_offset = 250
            new_scaling = 10

        if pygame.key.get_mods() & pygame.KMOD_ALT:
            new_offset = 10

        key_action_map = {
            # scale the view
            pygame.K_PLUS: lambda: setattr(self, "scaling", self.scaling + new_scaling),
            pygame.K_MINUS: lambda: setattr(self, "scaling", max(self.scaling - new_scaling, 1)),
            # move the view
            pygame.K_LEFT: lambda: self.offset.__setitem__(0, self.offset[0] + new_offset),
            pygame.K_RIGHT: lambda: self.offset.__setitem__(0, self.offset[0] - new_offset),
            pygame.K_UP: lambda: self.offset.__setitem__(1, self.offset[1] + new_offset),
            pygame.K_DOWN: lambda: self.offset.__setitem__(1, self.offset[1] - new_offset),
            # reset the view
            pygame.K_r: lambda: self.offset.__setitem__(slice(None), (0, 0)),
            # focus on the robot or ped
            pygame.K_f: lambda: setattr(self, "focus_on_robot", not self.focus_on_robot),
            pygame.K_p: lambda: setattr(self, "focus_on_ego_ped", not self.focus_on_ego_ped),
            # display help
            pygame.K_h: lambda: setattr(self, "display_help", not self.display_help),
            # display robotinfo
            pygame.K_q: lambda: setattr(
                self,
                "display_robot_info",
                (self.display_robot_info + 1) % 3,
            ),
            # toggle text display (add this line)
            pygame.K_t: lambda: setattr(self, "display_text", not self.display_text),
            # toggle observation-space visualization overlay (auto mode by default)
            pygame.K_o: lambda: setattr(
                self,
                "show_observation_space",
                not self.show_observation_space,
            ),
        }

        if e.key in key_action_map:
            key_action_map[e.key]()
            if e.key in (pygame.K_PLUS, pygame.K_MINUS):
                # for the scaling, we need to redraw the obstacles
                # this is not necessary for a fixed offset
                self.redraw_needed = True

    def _process_event_queue(self):
        """Process the event queue with better timing control."""
        event_handler_map = {
            pygame.QUIT: self._handle_quit,
            pygame.VIDEORESIZE: self._handle_video_resize,
            pygame.KEYDOWN: self._handle_keydown,
        }

        # Use pygame's clock for consistent timing
        while not self.is_exit_requested:
            for e in pygame.event.get():
                handler = event_handler_map.get(e.type)
                if handler:
                    handler(e)

            # Limit this loop to 30 event checks per second (sufficient for UI interaction)
            self.clock.tick(30)

    def clear(self) -> None:
        """
        Clears the screen and updates the display.

        This method fills the screen with the background color,
        adds text at position 0, and updates the display.
        """
        self._robot_start = None
        if self.sensor_screen is not None:
            self.sensor_screen.fill(colors.sensor_colors(self.color_overrides)["background"])
        self.screen.fill(self._style_color("background", BACKGROUND_COLOR))
        if self._use_display:
            pygame.display.update()

    def _resize_window(self):
        """Recreate the render surface using current window dimensions."""
        logger.debug("Resizing the window.")
        old_surface = self.screen
        if self._use_display:
            self.screen = pygame.display.set_mode((self.width, self.height), pygame.RESIZABLE)
        else:
            # In offscreen mode, just recreate the Surface at the new size
            self.screen = pygame.Surface((int(self.width), int(self.height)))
        self.screen.blit(old_surface, (0, 0))
        if self.sensor_screen is not None:
            previous = self.sensor_screen
            self.sensor_screen = pygame.Surface(self.screen.get_size())
            self.sensor_screen.blit(previous, (0, 0))

    def _move_camera(self, state: VisualizableSimState):
        """Moves the camera based on the focused object."""
        self._camera_center_world = None
        self._camera_rotation_rad = None
        self._camera_rotation_cos = None
        self._camera_rotation_sin = None
        if self.manual_view_mode == "ego_up":
            (r_x, r_y), theta = state.robot_pose
            self._camera_center_world = (float(r_x), float(r_y))
            self._camera_rotation_rad = -pi / 2.0 - float(theta)
            self._camera_rotation_cos = cos(self._camera_rotation_rad)
            self._camera_rotation_sin = sin(self._camera_rotation_rad)
            return
        if self.manual_view_mode == "robot_static":
            r_x, r_y = state.robot_pose[0]
            self._camera_center_world = (float(r_x), float(r_y))
            self._camera_rotation_rad = 0.0
            self._camera_rotation_cos = 1.0
            self._camera_rotation_sin = 0.0
            return
        if self.focus_on_robot:
            r_x, r_y = state.robot_pose[0]
            self.offset[0] = int(r_x * self.scaling - self.width / 2) * -1
            self.offset[1] = int(r_y * self.scaling - self.height / 2) * -1
        if self.focus_on_ego_ped and state.ego_ped_pose:
            r_x, r_y = state.ego_ped_pose[0]
            self.offset[0] = int(r_x * self.scaling - self.width / 2) * -1
            self.offset[1] = int(r_y * self.scaling - self.height / 2) * -1

    def _sprite_path_for_entity(self, entity: str) -> str:
        """Resolve sprite path for an entity.

        Returns:
            str: Absolute or relative filesystem path to the sprite asset.
        """
        if entity == "robot":
            return self.robot_sprite_path or _DEFAULT_ROBOT_SPRITE
        if entity == "ped":
            return self.ped_sprite_path or _DEFAULT_PED_SPRITE
        if entity == "ego_ped":
            return self.ego_ped_sprite_path or _DEFAULT_EGO_PED_SPRITE
        raise ValueError(f"Unknown sprite entity '{entity}'")

    def _get_entity_sprite(self, entity: str) -> pygame.surface.Surface | None:
        """Return a cached sprite surface, or None when unavailable."""
        sprite_path = self._sprite_path_for_entity(entity)
        cache_key = f"{entity}:{sprite_path}"
        if cache_key in self._sprite_cache:
            return self._sprite_cache[cache_key]

        if not os.path.exists(sprite_path):
            warning_key = f"{entity}:missing:{sprite_path}"
            if warning_key not in self._sprite_warning_once:
                logger.warning(
                    "Sprite for {} not found at '{}'; using circle fallback.",
                    entity,
                    sprite_path,
                )
                self._sprite_warning_once.add(warning_key)
            self._sprite_cache[cache_key] = None
            return None

        try:
            sprite_surface = pygame.image.load(sprite_path)
        except (pygame.error, OSError) as exc:  # pragma: no cover - asset-load diagnostic
            warning_key = f"{entity}:load:{sprite_path}"
            if warning_key not in self._sprite_warning_once:
                logger.warning(
                    "Failed loading sprite for {} from '{}' ({}); using circle fallback.",
                    entity,
                    sprite_path,
                    exc,
                )
                self._sprite_warning_once.add(warning_key)
            self._sprite_cache[cache_key] = None
            return None

        self._sprite_cache[cache_key] = sprite_surface
        return sprite_surface

    def _draw_sprite(
        self,
        sprite: pygame.surface.Surface,
        center: tuple[float, float],
        radius_px: float,
        theta: float | None = None,
    ) -> None:
        """Draw a sprite centered at a world-space position."""
        diameter = max(1, round(radius_px * 2))
        scaled = pygame.transform.smoothscale(sprite, (diameter, diameter))
        if theta is not None:
            scaled = pygame.transform.rotate(scaled, -float(np.degrees(theta)))
        rect = scaled.get_rect(center=center)
        self.screen.blit(scaled, rect)

    def _draw_body(self, center, radius, color, *, robot=False):
        """Keep the outline inside the footprint and mark the robot center."""
        if (
            self._legacy_marks
            or radius < 2
            or (self.color_overrides and color in self.color_overrides.values())
        ):
            pygame.draw.circle(self.screen, color, center, radius)
            return
        fill = colors.body_fill(color)
        pygame.draw.circle(self.screen, fill, center, radius)
        pygame.draw.circle(self.screen, color, center, radius, width=2 if radius >= 4 else 1)
        if robot:
            pygame.draw.circle(self.screen, color, center, 2)

    def _draw_robot(self, pose: RobotPose):
        """Draw the robot as a scaled circle with a heading indicator."""
        position, theta = pose
        center = self._scale_tuple(position)
        radius_px = self.robot_radius * self.scaling

        if self.robot_render_mode == "sprite":
            sprite = self._get_entity_sprite("robot")
            if sprite is not None:
                # Asset forward direction is drawn upward; simulation heading 0 points right.
                self._draw_sprite(
                    sprite, center, radius_px, theta=theta + _SPRITE_HEADING_OFFSET_RAD
                )
                return

        color = self._style_color("robot", ROBOT_COLOR)
        self._draw_body(center, radius_px, color, robot=True)

        # Draw heading arrow to indicate facing direction
        arrow_length = max(radius_px * 1.2, 6) if self._legacy_marks else radius_px
        end_x = position[0] + (arrow_length / self.scaling) * np.cos(theta)
        end_y = position[1] + (arrow_length / self.scaling) * np.sin(theta)
        pygame.draw.line(
            self.screen,
            self._style_color("robot_action", ROBOT_ACTION_COLOR),
            center,
            self._scale_tuple((end_x, end_y)),
            width=3,
        )

    def _draw_ego_ped(self, pose: PedPose):
        """Draw the ego pedestrian using sprite or circle rendering.

        Args:
            pose: Ego pedestrian pose ``((x, y), theta)`` in world coordinates.
        """
        center = self._scale_tuple(pose[0])
        radius_px = self.ego_ped_radius * self.scaling
        if self.ego_ped_render_mode == "sprite":
            sprite = self._get_entity_sprite("ego_ped")
            if sprite is not None:
                self._draw_sprite(
                    sprite,
                    center,
                    radius_px,
                    theta=pose[1] + _SPRITE_HEADING_OFFSET_RAD,
                )
                return

        self._draw_body(center, radius_px, self._style_color("ego_ped", EGO_PED_COLOR))

    def _draw_pedestrians(self, ped_pos: np.ndarray, ped_actions: np.ndarray | None = None):
        """Draw pedestrians scaled to their radius with an optional motion indicator.

        Action rows are matched by pedestrian index instead of the former
        O(P*A) nearest-neighbor scan (issue #6460): ``ped_pos`` and
        ``ped_actions`` are both derived from ``pysf_sim.peds.pos()``, so row
        ``i`` of ``ped_actions`` belongs to pedestrian ``i`` of ``ped_pos``.
        The ego-pedestrian simulators append one trailing ego action row, which
        has no ``ped_pos`` entry and is simply not drawn. With exactly
        duplicate pedestrian positions the old dict-based match collapsed to a
        single action; index matching draws each pedestrian's own action.
        """
        num_actions = len(ped_actions) if ped_actions is not None else 0

        radius_px = self.ped_radius * self.scaling
        ped_sprite = self._get_entity_sprite("ped") if self.ped_render_mode == "sprite" else None
        for ped_idx, (ped_x, ped_y) in enumerate(ped_pos):
            center = self._scale_tuple((ped_x, ped_y))
            if ped_sprite is not None:
                self._draw_sprite(ped_sprite, center, radius_px)
            else:
                self._draw_body(center, radius_px, self._style_color("pedestrian", PED_COLOR))

            # If we have an action for this ped, draw a direction line
            if ped_idx < num_actions:
                _, end = ped_actions[ped_idx]
                pygame.draw.line(
                    self.screen,
                    self._style_color("pedestrian_action", PED_ACTION_COLOR),
                    center,
                    self._scale_tuple(end),
                    width=2,
                )

    def _draw_obstacles(self):
        # Iterate over each obstacle in the list of obstacles
        """Draw obstacle polygons from the loaded map."""
        for obstacle in self.map_def.obstacles:
            # Scale and offset the vertices of the obstacle
            scaled_vertices = [(self._scale_tuple((x, y))) for x, y in obstacle.vertices_np]
            # Draw the obstacle as a polygon on the screen
            pygame.draw.polygon(
                self.screen, self._style_color("obstacle", OBSTACLE_COLOR), scaled_vertices
            )

    def _draw_spawn_zones(self):
        """Draw pedestrian starts at the centers of the map zones."""
        color = self._style_color("ped_spawn_zone", PED_SPAWN_COLOR)
        self._draw_pedestrian_zones(self.map_def.ped_spawn_zones, color, start=True)

    def _draw_goal_zones(self):
        """Draw pedestrian goals at the centers of the map zones."""
        color = self._style_color("ped_goal_zone", PED_GOAL_COLOR)
        self._draw_pedestrian_zones(self.map_def.ped_goal_zones, color, start=False)

    def _draw_pedestrian_zones(self, zones, color, *, start):
        for zone in zones:
            if self._legacy_marks:
                pygame.draw.polygon(
                    self.screen, color, [self._scale_tuple(point) for point in zone]
                )
            else:
                center = (np.asarray(zone[0]) + zone[2]) / 2
                self._square(center, color, start=start)

    def _square(self, point, color, *, start=False):
        """Draw a point marker without implying a physical footprint."""
        size = max(5, round(self.scaling * 0.55))
        rect = pygame.Rect(0, 0, size, size)
        # Pygame accepts float centers and rounds them to the nearest pixel.
        rect.center = cast("tuple[int, int]", self._scale_tuple(point))
        fill = (
            colors.body_fill(color) if start else self._style_color("background", BACKGROUND_COLOR)
        )
        pygame.draw.rect(self.screen, fill, rect)
        pygame.draw.rect(self.screen, color, rect, width=max(1, size // 5))

    def _augment_goal_position(self, robot_goal: Vec2D):
        """Draw the robot goal marker in world space.

        Args:
            robot_goal: Goal position as ``(x, y)`` world coordinates.
        """
        radius_px = self.goal_radius * self.scaling
        if not self._legacy_marks:
            self._square(robot_goal, self._style_color("robot_goal", ROBOT_GOAL_COLOR))
            return
        # Keep the ring visible at minimum zoom without letting it dominate large goals.
        outline_width_px = max(1, min(3, round(radius_px * 0.1)))
        pygame.draw.circle(
            self.screen,
            self._style_color("robot_goal", ROBOT_GOAL_COLOR),
            self._scale_tuple(robot_goal),
            radius_px,
            width=outline_width_px,
        )

    def _augment_lidar(self, ray_vecs: np.ndarray):
        """Draw lidar rays given an array of point pairs.

        Accepts an empty array and returns early. If None is provided, does nothing.
        """
        if ray_vecs is None:
            return
        # Handle empty arrays/lists gracefully
        try:
            if len(ray_vecs) == 0:  # works for np.ndarray and list-like
                return
        except TypeError:
            # Not iterable or no length; nothing to draw
            return

        for p1, p2 in ray_vecs:
            pygame.draw.line(
                self.screen,
                self._style_color("lidar", ROBOT_LIDAR_COLOR),
                self._scale_tuple(p1),
                self._scale_tuple(p2),
            )

    def _augment_action(self, action: VisualizableAction, color):
        """Render a direction and speed indicator for an entity action.

        Args:
            action: Pose and command tuple used for visualization.
            color: RGB or RGBA line color.
        """
        r_x, r_y = action.pose[0]
        theta = float(action.pose[1])
        direction = np.array([cos(theta), sin(theta)], dtype=float)
        speed_mps = float(action.action[0]) if len(action.action) > 0 else 0.0
        self._draw_direction_and_speed(
            origin=(float(r_x), float(r_y)),
            direction=direction,
            speed_mps=speed_mps,
            color=color,
            speed_scale=1.0,
        )

    def _draw_direction_and_speed(
        self,
        origin: tuple[float, float],
        direction: np.ndarray,
        speed_mps: float,
        color: tuple[int, ...],
        speed_scale: float,
    ) -> None:
        """Draw a thin direction line plus a speed line scaled by horizon."""
        norm = float(np.linalg.norm(direction))
        if norm <= 1e-8:
            unit = np.array([1.0, 0.0], dtype=float)
        else:
            unit = direction / norm

        direction_end = (
            origin[0] + float(unit[0]) * self.direction_line_length_m,
            origin[1] + float(unit[1]) * self.direction_line_length_m,
        )
        pygame.draw.line(
            self.screen,
            color,
            self._scale_tuple(origin),
            self._scale_tuple(direction_end),
            width=max(1, int(self.direction_line_width_px)),
        )

        speed_len_m = speed_mps * self.action_horizon_s * self.speed_line_scale * speed_scale
        speed_end = (
            origin[0] + float(unit[0]) * speed_len_m,
            origin[1] + float(unit[1]) * speed_len_m,
        )
        pygame.draw.line(
            self.screen,
            color,
            self._scale_tuple(origin),
            self._scale_tuple(speed_end),
            width=max(1, int(self.speed_line_width_px)),
        )

    def _draw_vector_line(
        self,
        origin: tuple[float, float],
        direction: np.ndarray,
        length_m: float,
        color: tuple[int, ...],
        width_px: int,
    ) -> None:
        """Draw a single vector line from an origin in world-space meters."""
        norm = float(np.linalg.norm(direction))
        if norm <= 1e-8:
            return
        unit = direction / norm
        end = (
            origin[0] + float(unit[0]) * length_m,
            origin[1] + float(unit[1]) * length_m,
        )
        pygame.draw.line(
            self.screen,
            color,
            self._scale_tuple(origin),
            self._scale_tuple(end),
            width=max(1, int(width_px)),
        )

    def _augment_robot_measured_kinematics(self, state: VisualizableSimState) -> None:
        """Draw measured robot speed (blue) and acceleration (yellow) overlays."""
        pose = state.robot_pose
        origin = (float(pose[0][0]), float(pose[0][1]))
        heading_dir = np.array([cos(float(pose[1])), sin(float(pose[1]))], dtype=float)
        dt = float(state.time_per_step_in_secs or 0.1)
        dt = max(dt, 1e-6)
        episode_start = int(getattr(state, "timestep", -1)) <= 0
        if episode_start:
            self._prev_robot_pose_xy = None
            self._prev_robot_speed_vec = None

        if self._prev_robot_pose_xy is None:
            speed_vec = np.array([0.0, 0.0], dtype=float)
        else:
            speed_vec = (
                np.array(origin, dtype=float) - np.array(self._prev_robot_pose_xy, dtype=float)
            ) / dt
        speed_mps = float(np.linalg.norm(speed_vec))
        speed_dir = speed_vec if speed_mps > 1e-8 else heading_dir
        self._draw_direction_and_speed(
            origin=origin,
            direction=speed_dir,
            speed_mps=speed_mps,
            color=self._style_color(
                "robot_speed", self._style_color("robot_action", ROBOT_ACTION_COLOR)
            ),
            speed_scale=1.0,
        )

        if self._prev_robot_speed_vec is None:
            accel_vec = np.array([0.0, 0.0], dtype=float)
        else:
            accel_vec = (speed_vec - self._prev_robot_speed_vec) / dt
        accel_mps2 = float(np.linalg.norm(accel_vec))
        accel_dir = accel_vec if accel_mps2 > 1e-8 else speed_dir
        accel_len_m = (
            0.5
            * accel_mps2
            * self.acceleration_horizon_s
            * self.acceleration_horizon_s
            * self.acceleration_line_scale
        )
        self._draw_vector_line(
            origin=origin,
            direction=accel_dir,
            length_m=accel_len_m,
            color=self._style_color("robot_accel", ROBOT_ACCEL_COLOR),
            width_px=self.acceleration_line_width_px,
        )

        self._prev_robot_pose_xy = origin
        self._prev_robot_speed_vec = speed_vec

    def _augment_robot_rotation_action(
        self,
        pose: RobotPose,
        action: VisualizableAction,
    ) -> None:
        """Draw a perimeter arc that visualizes commanded robot rotation action."""
        if len(action.action) < 2:
            return
        angular_cmd = float(action.action[1])
        if abs(angular_cmd) <= 1e-8:
            return

        max_abs = max(1e-8, float(self.robot_rotation_action_max_abs))
        norm = min(1.0, abs(angular_cmd) / max_abs)
        span_signed = np.sign(angular_cmd) * (norm * np.pi)
        theta = float(pose[1])
        if abs(span_signed) <= 1e-8:
            return

        center = self._scale_tuple(pose[0])
        base_radius_px = float(self.robot_radius * self.scaling)
        arc_radius_px = max(2.0, base_radius_px * float(self.rotation_arc_radius_scale))
        start_angle = theta
        end_angle = theta + span_signed
        segments = max(8, int(abs(span_signed) / (np.pi / 24.0)))
        angles = np.linspace(start_angle, end_angle, segments + 1)
        points = [
            (
                float(center[0]) + arc_radius_px * float(np.cos(angle)),
                float(center[1]) + arc_radius_px * float(np.sin(angle)),
            )
            for angle in angles
        ]
        pygame.draw.lines(
            self.screen,
            self._style_color("robot_rotation", ROBOT_ROTATION_ACTION_COLOR),
            False,
            points,
            width=max(1, int(self.rotation_arc_width_px)),
        )

    def _augment_ped_actions(self, ped_actions: np.ndarray):
        """Draw the actions of the pedestrians as lines with optional velocity scaling."""
        count = len(ped_actions)
        if len(self._ped_last_directions) < count:
            self._ped_last_directions.extend(
                [(1.0, 0.0)] * (count - len(self._ped_last_directions))
            )
        elif len(self._ped_last_directions) > count:
            self._ped_last_directions = self._ped_last_directions[:count]

        for idx, (p1, p2) in enumerate(ped_actions):
            velocity = np.array(p2, dtype=float) - np.array(p1, dtype=float)
            speed_mps = float(np.linalg.norm(velocity))
            if speed_mps > 1e-8:
                direction = velocity / speed_mps
                self._ped_last_directions[idx] = (float(direction[0]), float(direction[1]))
            else:
                direction = np.array(self._ped_last_directions[idx], dtype=float)

            self._draw_direction_and_speed(
                origin=(float(p1[0]), float(p1[1])),
                direction=direction,
                speed_mps=speed_mps,
                color=self._style_color(
                    "pedestrian_speed", self._style_color("pedestrian_action", PED_ACTION_COLOR)
                ),
                speed_scale=float(self.ped_velocity_scale),
            )

    def _draw_pedestrian_routes(self):
        """Draw pedestrian plans with short dashes."""
        for route in self.map_def.ped_routes:
            self._draw_route(
                route.waypoints,
                self._style_color("ped_route", PED_ROUTE_COLOR),
                colors.PEDESTRIAN_DASH,
            )

    def _draw_robot_routes(self):
        """Draw robot plans with long dashes."""
        for route in self.map_def.robot_routes:
            self._draw_route(
                route.waypoints,
                self._style_color("robot_route", ROBOT_ROUTE_COLOR),
                colors.ROBOT_DASH,
            )

    def _draw_route(self, points, color, dash):
        if len(points) < 2:
            return
        scaled = [self._scale_tuple(point) for point in points]
        if self._legacy_marks:
            pygame.draw.lines(self.screen, color, False, scaled, width=1)
            return
        for start, end in colors.dashes(scaled, 2 * dash[0], 2 * dash[1]):
            pygame.draw.line(self.screen, color, start, end, width=2)
        self._square(points[0], color, start=True)
        self._square(points[-1], color)

    def _draw_planned_path(self, state: VisualizableSimState) -> None:
        """Draw the current planned path (debug helper)."""
        path = getattr(state, "planned_path", None)
        if not path or len(path) < 2:
            return
        scaled = [self._scale_tuple((x, y)) for x, y in path]
        color = self._style_color(
            "planned_path", self._style_color("robot_route", ROBOT_ROUTE_COLOR)
        )
        if not self._legacy_marks:
            for start, end in colors.dashes(
                scaled, 2 * colors.ROBOT_DASH[0], 2 * colors.ROBOT_DASH[1]
            ):
                pygame.draw.line(self.screen, color, start, end, width=2)
            self._square(path[-1], self._style_color("robot_goal", ROBOT_GOAL_COLOR))
            return
        pygame.draw.lines(self.screen, color, False, scaled, width=3)
        for pt in scaled:
            pygame.draw.circle(
                self.screen,
                self._style_color("waypoint", color),
                pt,
                max(3, int(self.scaling * 0.2)),
            )

    def _draw_coordinates(self, x, y):
        """
        Draws the coordinates (x, y) on the screen.
        """
        text = self.font.render(f"({x}, {y})", False, TEXT_COLOR)
        self.screen.blit(text, (x, y))

    def _add_text(self, timestep: int, state: VisualizableSimState):
        """Render diagnostic overlay text for the current frame.

        Delegates to the :class:`~robot_sf.render.sim_view_text_overlay.SimViewTextOverlay`
        collaborator (god-class split, see #4989/#4770). Behavior is unchanged.
        Kept as an overridable method so subclasses (e.g. ``InteractivePlayback``)
        can extend it via ``super()._add_text(...)``.

        Args:
            timestep: Simulation step index shown in the overlay.
            state: Current visualizable state used to build display lines.
        """
        self._text_overlay._add_text(timestep, state)

    def _get_display_info_lines(self, state: VisualizableSimState) -> list[str]:
        """Get lines for robot/pedestrian info display based on display mode.

        Delegates to the text-overlay collaborator; behavior is unchanged.

        Returns:
            list[str]: Info lines for robot (mode 1), pedestrian (mode 2), or empty (mode 0).
        """
        return self._text_overlay._get_display_info_lines(state)

    def _get_robot_info_lines(self, state: VisualizableSimState) -> list[str]:
        """Get robot information lines for display.

        Delegates to the text-overlay collaborator; behavior is unchanged.

        Returns:
            list[str]: Robot pose, action, and goal info lines, or empty list if unavailable.
        """
        return self._text_overlay._get_robot_info_lines(state)

    def _get_pedestrian_info_lines(self, state: VisualizableSimState) -> list[str]:
        """Get pedestrian information lines for display.

        Delegates to the text-overlay collaborator; behavior is unchanged.

        Returns:
            list[str]: Ego pedestrian pose, action, goal, and distance info, or empty list if unavailable.
        """
        return self._text_overlay._get_pedestrian_info_lines(state)

    def _has_pedestrian_data(self, state: VisualizableSimState) -> bool:
        """Check if the state has complete pedestrian data.

        Delegates to the text-overlay collaborator; behavior is unchanged.

        Returns:
            bool: True if state has valid ego_ped_pose and ego_ped_action.
        """
        return self._text_overlay._has_pedestrian_data(state)

    def _build_text_lines(
        self, timestep: int, state: VisualizableSimState, info_lines: list[str]
    ) -> list[str]:
        """Build the complete list of text lines for display.

        Delegates to the text-overlay collaborator; behavior is unchanged.

        Returns:
            list[str]: Combined list of timestep, scaling, speedup, and optional robot/ped info lines.
        """
        return self._text_overlay._build_text_lines(timestep, state, info_lines)

    def _render_text_display(self, text_lines: list[str]):
        """Render the text display on screen.

        Delegates to the text-overlay collaborator; behavior is unchanged.
        """
        self._text_overlay._render_text_display(text_lines)

    def _render_text_line(self, surface, text: str, line_index: int):
        """Render a single text line with outline effect.

        Delegates to the text-overlay collaborator; behavior is unchanged.
        """
        self._text_overlay._render_text_line(surface, text, line_index)

    def _add_minimal_hint(self):
        """Show a minimal hint when text display is disabled."""
        hint_text = "Press T to show text"

        # Create a smaller font for the hint
        hint_font = pygame.font.Font(None, 12)  # Reduced from 36 to 24

        # Create a semi-transparent surface for the hint
        text_render = hint_font.render(hint_text, True, TEXT_COLOR)
        text_outline = hint_font.render(hint_text, True, TEXT_OUTLINE_COLOR)

        width, height = hint_font.size(hint_text)
        hint_surface = pygame.Surface((width + 10, height + 10), pygame.SRCALPHA)
        hint_surface.fill((0, 0, 0, 128))  # More transparent than normal

        # Position for the text
        pos = (5, 5)

        # Draw outline
        for dx, dy in [(-1, -1), (-1, 1), (1, -1), (1, 1)]:
            hint_surface.blit(text_outline, (pos[0] + dx, pos[1] + dy))

        # Draw main text
        hint_surface.blit(text_render, pos)

        # Display the hint in the corner
        self.screen.blit(hint_surface, (16, 16))

    def _add_help_text(self):
        """Render the help text overlay showing keyboard shortcuts.

        Returns:
            None: Help text is rendered directly to the screen surface.
        """
        text_lines = [
            "Move camera: arrow keys",
            "Move fast: CTRL + arrow keys",
            "Move slow: ALT + arrow keys",
            "Reset view: r",
            "Focus robot: f",
            "Focus ego_ped: p",
            "Scale up: +",
            "Scale down: -",
            "Display robot info: q",
            "Toggle text: t",  # Add this line
            "Toggle observation overlay: o",
            "Help: h",
        ]

        # Determine max width of the text
        text_surface = self.font.render(text_lines[1], False, TEXT_COLOR)

        max_width = max(self.font.size(line)[0] for line in text_lines)
        text_height = len(text_lines) * self.font.get_linesize()
        text_surface = pygame.Surface((max_width + 10, text_height + 10), pygame.SRCALPHA)
        text_surface.fill(TEXT_BACKGROUND)

        for i, text in enumerate(text_lines):
            text_render = self.font.render(text, True, TEXT_COLOR)
            text_outline = self.font.render(text, True, TEXT_OUTLINE_COLOR)

            pos = (5, i * self.font.get_linesize() + 5)

            # Draw text outline
            for dx, dy in [(-1, -1), (-1, 1), (1, -1), (1, 1)]:
                text_surface.blit(text_outline, (pos[0] + dx, pos[1] + dy))

            # Draw main text
            text_surface.blit(text_render, pos)

        # Blit and return the rect to allow children to position additional help relative to this
        return self.screen.blit(
            text_surface,
            (self.width - max_width - 10, self._timestep_text_pos[1]),
        )

    def _render_occupancy_grid(self, robot_pose: RobotPose) -> None:  # noqa: C901
        """
        Render the occupancy grid overlay on the pygame surface.

        Renders the occupancy grid with color-coded channels (obstacles in near-black,
        pedestrians in orange) and supports ego-frame rotation. Uses alpha blending
        for transparency.

        Args:
            robot_pose (RobotPose): Current robot pose for ego-frame alignment and rotation.
        """
        if self.occupancy_grid is None:
            return

        grid = self.occupancy_grid
        try:
            grid_data = grid.to_observation()  # Shape: [C, H, W] in [0, 1]
        except RuntimeError as exc:
            logger.debug("Skipping occupancy grid render: {}", exc)
            return

        if grid_data.size == 0:
            return

        start_time = pygame.time.get_ticks()

        num_channels = grid_data.shape[0]
        grid_height = grid_data.shape[1]
        grid_width = grid_data.shape[2]

        # Cell size in world coords
        cell_size_m = grid.config.resolution
        cell_pixel_size = max(1, int(self.scaling * cell_size_m))

        # Create a temporary surface for grid rendering with per-pixel alpha
        grid_surface = pygame.Surface(
            (
                grid_width * cell_pixel_size,
                grid_height * cell_pixel_size,
            ),
            pygame.SRCALPHA,
        )

        # Colors keyed by channel enum; fallback uses obstacle color
        channel_color_map: dict[GridChannel, tuple[int, ...]] = {
            GridChannel.OBSTACLES: self._style_color("grid_obstacle", GRID_OBSTACLE_COLOR),
            GridChannel.PEDESTRIANS: self._style_color("grid_pedestrian", GRID_PEDESTRIAN_COLOR),
        }
        if not self._legacy_marks:
            channel_color_map.update(
                {GridChannel.ROBOT: colors.ROBOT, GridChannel.COMBINED: colors.GRAY}
            )
        alpha_scale = float(np.clip(self.grid_alpha, 0.0, 1.0))

        # Render each cell with color based on occupancy and channel visibility
        for ch_idx in range(num_channels):
            channel_enum = (
                grid.config.channels[ch_idx]
                if ch_idx < len(grid.config.channels)
                else GridChannel.OBSTACLES
            )
            # Each cell supplies its own alpha, so an override's alpha is not used.
            red, green, blue = channel_color_map.get(
                channel_enum, channel_color_map[GridChannel.OBSTACLES]
            )[:3]

            # Skip rendering if channel visibility is toggled off
            if not self.grid_channel_visibility.get(ch_idx, True):
                continue

            channel_data = grid_data[ch_idx]
            occupied_rows, occupied_cols = np.nonzero(channel_data >= OCCUPANCY_FREE_THRESHOLD)

            if occupied_rows.size == 0:
                continue

            # Batch rendering with strict=True to catch row/col length mismatches
            # Collect rectangles to draw in bulk for better performance
            rects_to_draw: list[tuple[pygame.Rect, tuple[int, int, int, int]]] = []

            for row, col in zip(occupied_rows, occupied_cols, strict=True):
                occupancy = float(channel_data[row, col])
                alpha = int(255 * min(occupancy, 1.0) * alpha_scale)
                if alpha <= 0:
                    continue
                alpha = max(alpha, 30)  # reduce edge artifacts with a minimum visible alpha

                rect = pygame.Rect(
                    col * cell_pixel_size,
                    row * cell_pixel_size,
                    cell_pixel_size,
                    cell_pixel_size,
                )
                rects_to_draw.append((rect, (red, green, blue, alpha)))

            # Batch draw all rectangles for this channel (more efficient than per-cell draw calls)
            for rect, color in rects_to_draw:
                pygame.draw.rect(grid_surface, color, rect)

        # Draw grid extent border for clarity
        border_rect = pygame.Rect(
            0,
            0,
            grid_width * cell_pixel_size,
            grid_height * cell_pixel_size,
        )
        pygame.draw.rect(
            grid_surface,
            (0, 0, 0, int(255 * alpha_scale)),
            border_rect,
            width=max(1, int(self.scaling * 0.1)),  # scale border thickness with zoom
        )

        # Apply rotation for ego-frame grids
        position, heading = robot_pose
        if grid.config.use_ego_frame:
            # Grid rotates with robot heading
            heading_deg = -np.degrees(heading)
            grid_surface = pygame.transform.rotate(grid_surface, heading_deg)

        # Position grid at robot center or world origin
        if grid.config.use_ego_frame:
            # Ego-frame: center on robot
            robot_screen_x, robot_screen_y = self._scale_tuple(position)
            grid_rect = grid_surface.get_rect(center=(robot_screen_x, robot_screen_y))
        else:
            # World-frame: position at actual grid origin (supports center_on_robot)
            origin_x, origin_y = getattr(grid, "_grid_origin", (0.0, 0.0))
            grid_origin_x, grid_origin_y = self._scale_tuple((origin_x, origin_y))
            grid_rect = grid_surface.get_rect(topleft=(grid_origin_x, grid_origin_y))

        # Blit grid surface onto main screen
        self.screen.blit(grid_surface, grid_rect)

        # Log rendering performance
        elapsed_ms = pygame.time.get_ticks() - start_time
        if elapsed_ms > 10:
            logger.debug(f"Grid rendering took {elapsed_ms}ms for {grid_width}x{grid_height} grid")

    def _render_observation_image(self, image_obs: np.ndarray | None) -> None:
        """Render an image-observation overlay panel when available."""
        if image_obs is None:
            return
        try:
            obs = np.asarray(image_obs)
            if obs.ndim == 3 and obs.shape[0] in (1, 3, 4) and obs.shape[-1] not in (1, 3, 4):
                obs = np.transpose(obs, (1, 2, 0))
            if obs.ndim == 2:
                obs = np.stack([obs, obs, obs], axis=-1)
            if obs.ndim != 3 or obs.shape[2] not in (1, 3, 4):
                return
            if obs.shape[2] == 1:
                obs = np.repeat(obs, 3, axis=2)
            if np.issubdtype(obs.dtype, np.floating):
                obs = np.clip(obs, 0.0, 1.0) * 255.0
            obs_u8 = obs.astype(np.uint8, copy=False)
            surface = pygame.surfarray.make_surface(np.transpose(obs_u8[:, :, :3], (1, 0, 2)))
        except (TypeError, ValueError, pygame.error):
            return

        max_w = max(64, int(self.width * 0.3))
        max_h = max(64, int(self.height * 0.3))
        w, h = surface.get_size()
        scale = min(max_w / max(1, w), max_h / max(1, h))
        target_w = max(1, int(w * scale))
        target_h = max(1, int(h * scale))
        scaled = pygame.transform.scale(surface, (target_w, target_h))

        panel = pygame.Surface((target_w + 8, target_h + 28), pygame.SRCALPHA)
        panel.fill((0, 0, 0, 120))
        panel.blit(scaled, (4, 20))
        label = self.font.render(f"obs image {w}x{h}", True, TEXT_COLOR)
        panel.blit(label, (4, 2))
        panel_x, panel_y = self._observation_panel_position(panel)
        self.screen.blit(panel, (panel_x, panel_y))

    def _observation_panel_position(
        self,
        panel: pygame.surface.Surface,
    ) -> tuple[int, int]:
        """Return top-right panel placement while avoiding telemetry overlap."""
        panel_x = self.width - panel.get_width() - 8
        panel_y = 8
        if not (self.show_telemetry_panel and self.telemetry_layout == "vertical_split"):
            return panel_x, panel_y

        telemetry_surface = None
        if self.telemetry_session is not None:
            try:
                telemetry_surface = self.telemetry_session.render_surface()
            except AttributeError:
                telemetry_surface = None
        if telemetry_surface is None:
            return panel_x, panel_y

        _, pane_h = telemetry_surface.get_size()
        panel_y = max(panel_y, pane_h + TELEMETRY_PANE_PADDING + 6)
        return panel_x, panel_y

    def _render_telemetry_panel(self) -> None:
        """Render the docked telemetry panel if enabled."""
        if not self.show_telemetry_panel or self.telemetry_session is None:
            return
        # Pygame may already be shut down (e.g. after exit handling in tests or teardown).
        # In that state blitting to a stale display surface raises `pygame.error`.
        if not pygame.get_init():
            return
        surface = None
        try:
            surface = self.telemetry_session.render_surface()
        except AttributeError:
            return
        if surface is None:
            return
        pane_w, pane_h = surface.get_size()
        if self.telemetry_layout == "horizontal_split":
            dest = (TELEMETRY_PANE_PADDING, self.height - pane_h - TELEMETRY_PANE_PADDING)
        else:
            dest = (self.width - pane_w - TELEMETRY_PANE_PADDING, TELEMETRY_PANE_PADDING)
        try:
            self.screen.blit(surface, dest)
        except pygame.error:
            return

    def toggle_grid_channel_visibility(self, channel_idx: int) -> None:
        """
        Toggle visibility of a specific grid channel.

        Allows interactive toggling of grid channels (e.g., show/hide obstacles,
        pedestrians) during playback.

        Args:
            channel_idx (int): Index of the channel to toggle (0=obstacles, 1=pedestrians).
        """
        current = self.grid_channel_visibility.get(channel_idx, True)
        self.grid_channel_visibility[channel_idx] = not current
        logger.debug(f"Grid channel {channel_idx} visibility: {not current}")
        self.redraw_needed = True

    def _draw_grid(self, grid_increment: int = 50, grid_color: tuple[int, ...] = colors.LIGHT_GRAY):
        """
        Draw a grid on the screen.
        :param grid_increment: The increment of the grid in pixels.
        :param grid_color: The color of the grid lines.
        """
        if self.manual_view_mode == "ego_up":
            return
        if self._camera_center_world is not None and self._camera_rotation_rad is not None:
            self._draw_camera_aligned_grid(grid_increment, grid_color)
            return
        scaled_grid_size = grid_increment * self.scaling
        font = pygame.font.Font(None, 24)
        # draw the vertical lines
        start_x = ((-self.offset[0]) // scaled_grid_size) * scaled_grid_size
        for x in range(int(start_x), int(self.width - self.offset[0]), int(scaled_grid_size)):
            pygame.draw.line(
                self.screen,
                grid_color,
                (x + self.offset[0], 0),
                (x + self.offset[0], self.height),
            )
            label = font.render(str(int(x / self.scaling)), 1, grid_color)
            self.screen.blit(label, (x + self.offset[0], 0))

        # draw the horizontal lines
        start_y = ((-self.offset[1]) // scaled_grid_size) * scaled_grid_size
        for y in range(int(start_y), int(self.height - self.offset[1]), int(scaled_grid_size)):
            pygame.draw.line(
                self.screen,
                grid_color,
                (0, y + self.offset[1]),
                (self.width, y + self.offset[1]),
            )
            label = font.render(str(int(y / self.scaling)), 1, grid_color)
            self.screen.blit(label, (0, y + self.offset[1]))

    def _draw_camera_aligned_grid(
        self,
        grid_increment: int,
        grid_color: tuple[int, ...],
    ) -> None:
        """Draw an unrotated grid through the active camera transform."""
        if self._camera_center_world is None:
            return
        step_world = float(grid_increment)
        if step_world <= 0.0:
            return
        center_x, center_y = self._camera_center_world
        world_left = center_x - self.width / (2.0 * self.scaling)
        world_right = center_x + self.width / (2.0 * self.scaling)
        world_top = center_y - self.height / (2.0 * self.scaling)
        world_bottom = center_y + self.height / (2.0 * self.scaling)

        font = pygame.font.Font(None, 24)
        x = floor(world_left / step_world) * step_world
        end_x = ceil(world_right / step_world) * step_world
        while x <= end_x + 1e-9:
            screen_x, _ = self._scale_tuple((x, center_y))
            pygame.draw.line(
                self.screen,
                grid_color,
                (screen_x, 0),
                (screen_x, self.height),
            )
            label = font.render(str(int(x)), 1, grid_color)
            self.screen.blit(label, (screen_x, 0))
            x += step_world

        y = floor(world_top / step_world) * step_world
        end_y = ceil(world_bottom / step_world) * step_world
        while y <= end_y + 1e-9:
            _, screen_y = self._scale_tuple((center_x, y))
            pygame.draw.line(
                self.screen,
                grid_color,
                (0, screen_y),
                (self.width, screen_y),
            )
            label = font.render(str(int(y)), 1, grid_color)
            self.screen.blit(label, (0, screen_y))
            y += step_world
