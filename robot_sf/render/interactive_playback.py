"""
Interactive playback module for recorded simulation states.

This module extends the SimulationView to provide interactive navigation through
recorded simulation states, allowing users to step forward/backward through frames
and control playback speed. Includes trajectory visualization for entities with
proper episode boundary handling to prevent "teleport" trails.

Key Features:
    - Episode boundary detection and trajectory clearing
    - Support for JSONL-format recordings with per-episode files
    - Batch playback from directories or manifest files
    - Entity reset event handling
    - Backward compatibility with pickle files
"""

from collections import deque
from pathlib import Path

import pygame
from loguru import logger

from robot_sf.nav.map_config import MapDefinition
from robot_sf.render import colors as scene
from robot_sf.render.jsonl_playback import BatchPlayback, JSONLPlaybackLoader, PlaybackEpisode
from robot_sf.render.playback_recording import load_states
from robot_sf.render.sim_view import (
    TEXT_BACKGROUND,
    TEXT_COLOR,
    SimulationView,
    VisualizableSimState,
)
from robot_sf.telemetry.history import TelemetryReplay, TelemetryReplaySnapshot

# Trajectory visualization colors
ROBOT_TRAJECTORY_COLOR = scene.ROBOT
PED_TRAJECTORY_COLOR = scene.PEDESTRIAN
EGO_PED_TRAJECTORY_COLOR = scene.PEDESTRIAN

# UI frame rate target (Hz)
UI_FPS = 60
DEFAULT_VISIBLE_METRICS = 4
MAX_OVERLAY_ROWS = 8
ROW_HEIGHT = 18
_ANALYZER_TIMELINE_COLORS = (
    (59, 130, 246),
    (16, 185, 129),
    (245, 158, 11),
    (239, 68, 68),
    (168, 85, 247),
)


class InteractivePlayback(SimulationView):
    """
    Interactive playback viewer that allows navigating through recorded simulation states.

    This class extends SimulationView to add playback controls and trajectory visualization:
    - Step forward/backward through frames
    - Jump to specific frames
    - Play/pause functionality
    - Display current frame index
    - Visualize entity trajectories during playback
    - Handle episode boundaries to prevent "teleport" trails
    - Support batch playback from multiple episodes

    Attributes:
        states (List[VisualizableSimState]): List of states to playback
        current_frame (int): Index of the current frame being displayed
        is_playing (bool): Whether playback is currently running
        playback_speed (float): Multiplier for playback speed
        show_trajectories (bool): Whether to display entity trajectories
        max_trajectory_length (int): Maximum number of points in trajectory trails
        robot_trajectory (Deque[Tuple[float, float]]): Robot position history
        ped_trajectories (Dict[int, Deque[Tuple[float, float]]]): Pedestrian position histories
        ego_ped_trajectory (Deque[Tuple[float, float]]): Ego pedestrian position history

        # Episode-aware attributes
        episodes (Optional[List[PlaybackEpisode]]): List of episodes for batch playback
        current_episode_idx (int): Index of current episode in batch playback
        episode_boundaries (List[int]): Frame indices where episodes start
        reset_points (List[int]): Frame indices where entity resets occurred
    """

    def __init__(
        self,
        states: list[VisualizableSimState],
        map_def: MapDefinition,
        sleep_time: float = 0.1,  # Default to 0.1 explicitly
        caption: str = "RobotSF Interactive Playback",
        # New episode-aware parameters
        episodes: list[PlaybackEpisode] | None = None,
        telemetry_replay: TelemetryReplay | None = None,
        color_overrides: dict[str, tuple[int, ...]] | None = None,
    ):
        """
        Initialize the interactive playback viewer.

        Args:
            states: List of VisualizableSimState objects to playback
            map_def: Map definition for the simulation
            sleep_time: Time to sleep between frames (default: 0.1s)
            caption: Window caption
            episodes: Optional list of episodes for batch playback
            telemetry_replay: Optional replay-aligned telemetry stream for analyzer overlays.
            color_overrides: Optional scene colors, including the legacy preset.
        """
        super().__init__(map_def=map_def, caption=caption, color_overrides=color_overrides)
        self.states = states
        self.current_frame = 0
        self.sleep_time = sleep_time  # Store this directly as an instance variable
        self.is_playing = False
        self.playback_speed = 1.0
        self.total_frames = len(states)

        # Time tracking for playback
        self.last_update_time = 0

        # Trajectory visualization attributes
        self.show_trajectories = False
        # Use a private backing field during init to avoid triggering updates prematurely
        self._max_trajectory_length = 100  # Default trail length
        self.robot_trajectory: deque[tuple[float, float]] = deque(
            maxlen=self._max_trajectory_length,
        )
        self.ped_trajectories: dict[int, deque[tuple[float, float]]] = {}
        self.ego_ped_trajectory: deque[tuple[float, float]] = deque(
            maxlen=self._max_trajectory_length,
        )

        # Episode-aware attributes
        self.episodes = episodes
        self.telemetry_replay = telemetry_replay
        self.current_episode_idx = 0
        self.episode_boundaries = []
        self.reset_points = []
        self.current_snapshot: TelemetryReplaySnapshot | None = None
        self.available_metric_keys: list[str] = []
        self.visible_metric_keys: set[str] = set()
        self.selected_metric_idx = 0
        self._metric_series: dict[str, list[tuple[int, float]]] = {}
        self._max_telemetry_frame = 0

        # Initialize episode boundaries and reset points
        self._initialize_episode_data()
        self._initialize_analyzer_state()

        # Add playback controls to the help text
        self._extend_help_text()

    def _initialize_episode_data(self):
        """Initialize episode boundaries and reset points for trajectory clearing."""
        if self.episodes:
            # For batch playback, calculate episode boundaries
            frame_offset = 0
            for episode in self.episodes:
                self.episode_boundaries.append(frame_offset)

                # Add reset points relative to global frame indices
                if episode.reset_points:
                    for reset_point in episode.reset_points:
                        self.reset_points.append(frame_offset + reset_point)

                frame_offset += len(episode.states)
        else:
            # Single episode - no boundaries, but might have reset points from legacy detection
            self.episode_boundaries = [0]

    def _extend_help_text(self):
        """Extend the help text with playback controls."""
        self._playback_help_lines = [
            "--- Playback Controls ---",
            "Space: Play/pause",
            "Period (.): Next frame",
            "Comma (,): Previous frame",
            "n: First frame",
            "m: Last frame",
            "k: Speed up",
            "j: Slow down",
            "--- Trajectory Controls ---",
            "v: Toggle trajectories",
            "b: Increase trail length",
            "c: Decrease trail length",
            "x: Clear trajectories",
            "--- Analyzer Controls ---",
            "]: Next metric",
            "[: Previous metric",
            "f: Toggle selected metric",
        ]

    def _initialize_analyzer_state(self) -> None:
        """Initialize analyzer metric selection state and pre-calculate series."""

        if self.telemetry_replay is None:
            return

        metric_keys: set[str] = set()
        for sample in self.telemetry_replay.samples:
            frame_idx = sample.get("frame_idx")
            if not isinstance(frame_idx, int):
                continue
            self._max_telemetry_frame = max(self._max_telemetry_frame, frame_idx)
            self._collect_sample_metric_series(sample, frame_idx, metric_keys)

        self.available_metric_keys = sorted(metric_keys)
        self.visible_metric_keys = set(self.available_metric_keys[:DEFAULT_VISIBLE_METRICS])
        self.selected_metric_idx = 0

    def _collect_sample_metric_series(
        self,
        sample: dict,
        frame_idx: int,
        metric_keys: set[str],
    ) -> None:
        """Accumulate analyzer metric series from one telemetry sample."""

        for source in ("step_metrics", "metrics"):
            data = sample.get(source)
            if not isinstance(data, dict):
                continue
            for key, value in data.items():
                if not isinstance(key, str):
                    continue
                if source == "metrics" and key in {"fps", "reward"}:
                    continue
                try:
                    numeric = float(value)
                except (TypeError, ValueError):
                    continue
                metric_keys.add(key)
                self._metric_series.setdefault(key, []).append((frame_idx, numeric))

    def _add_help_text(self):
        """Override the help text method to include playback controls."""
        # Call the parent method and get the rect of the standard help block
        parent_rect = super()._add_help_text()

        # Add playback specific help text below the standard help
        text_lines = self._playback_help_lines

        # Calculate position for the playback controls (below standard help),
        # using the actual height of the parent's help rect
        y_offset = parent_rect.bottom + 10

        max_width = max(self.font.size(line)[0] for line in text_lines)
        text_height = len(text_lines) * self.font.get_linesize()
        text_surface = pygame.Surface((max_width + 10, text_height + 10), pygame.SRCALPHA)
        text_surface.fill(TEXT_BACKGROUND)

        for i, text in enumerate(text_lines):
            text_render = self.font.render(text, True, TEXT_COLOR)
            text_outline = self.font.render(text, True, (0, 0, 0))

            pos = (5, i * self.font.get_linesize() + 5)

            # Draw text outline
            for dx, dy in [(-1, -1), (-1, 1), (1, -1), (1, 1)]:
                text_surface.blit(text_outline, (pos[0] + dx, pos[1] + dy))

            # Draw main text
            text_surface.blit(text_render, pos)

        self.screen.blit(text_surface, (self.width - max_width - 10, y_offset))

    def _handle_keydown(self, e):
        """Handle key presses for both simulation view and playback controls."""
        # Quick toggle for play/pause
        if e.key == pygame.K_SPACE:
            self.is_playing = not self.is_playing
            return

        # Playback navigation and speed controls
        if self._handle_playback_key(e):
            return

        # Trajectory controls
        if self._handle_trajectory_key(e):
            return

        if self._handle_analyzer_key(e):
            return

        # If not a playback control key, let parent handle it
        super()._handle_keydown(e)

    def _handle_playback_key(self, e) -> bool:
        """Handle playback navigation and speed keys; return True if handled.

        Returns:
            bool: True if the key event was handled, False otherwise.
        """
        # Next frame (using period '.' instead of right arrow)
        if e.key == pygame.K_PERIOD and not self.is_playing:
            old_frame = self.current_frame
            self.current_frame = min(self.current_frame + 1, len(self.states) - 1)
            if self.current_frame != old_frame:
                self.redraw_needed = True
            return True

        # Previous frame (using comma ',' instead of left arrow)
        if e.key == pygame.K_COMMA and not self.is_playing:
            old_frame = self.current_frame
            self.current_frame = max(self.current_frame - 1, 0)
            if self.current_frame != old_frame:
                # When going backwards, rebuild trajectories
                self._rebuild_trajectories_up_to_frame(self.current_frame)
                self.redraw_needed = True
            return True

        # First frame
        if e.key == pygame.K_n:
            self.current_frame = 0
            self._rebuild_trajectories_up_to_frame(self.current_frame)
            self.redraw_needed = True
            return True

        # Last frame
        if e.key == pygame.K_m:
            self.current_frame = len(self.states) - 1
            self._rebuild_trajectories_up_to_frame(self.current_frame)
            self.redraw_needed = True
            return True

        # Speed up
        if e.key == pygame.K_k:
            self.playback_speed = min(self.playback_speed * 1.5, 10.0)
            return True

        # Slow down
        if e.key == pygame.K_j:
            self.playback_speed = max(self.playback_speed / 1.5, 0.1)
            return True

        return False

    def _handle_trajectory_key(self, e) -> bool:
        """Handle trajectory-related keys; return True if handled.

        Returns:
            bool: True if the key event was handled, False otherwise.
        """
        if e.key == pygame.K_v:
            self.show_trajectories = not self.show_trajectories
            if self.show_trajectories:
                self._rebuild_trajectories_up_to_frame(self.current_frame)
            logger.info(f"Trajectory display: {'ON' if self.show_trajectories else 'OFF'}")
            return True

        if e.key == pygame.K_b:
            self.set_trail_length(min(self.max_trajectory_length + 20, 500))
            logger.info(f"Trail length increased to: {self.max_trajectory_length}")
            return True

        if e.key == pygame.K_c:
            self.set_trail_length(max(self.max_trajectory_length - 20, 10))
            logger.info(f"Trail length decreased to: {self.max_trajectory_length}")
            return True

        if e.key == pygame.K_x:
            self._clear_trajectories()
            logger.info("Trajectories cleared")
            return True

        return False

    def _handle_analyzer_key(self, e) -> bool:
        """Handle metric-filter controls for the recorded-step analyzer.

        Returns:
            bool: True when the key event was consumed by analyzer controls.
        """

        if not self.available_metric_keys:
            return False

        if e.key == pygame.K_RIGHTBRACKET:
            self.selected_metric_idx = (self.selected_metric_idx + 1) % len(
                self.available_metric_keys
            )
            return True

        if e.key == pygame.K_LEFTBRACKET:
            self.selected_metric_idx = (self.selected_metric_idx - 1) % len(
                self.available_metric_keys
            )
            return True

        if e.key == pygame.K_f:
            selected = self.available_metric_keys[self.selected_metric_idx]
            if selected in self.visible_metric_keys:
                self.visible_metric_keys.remove(selected)
            else:
                self.visible_metric_keys.add(selected)
            return True

        return False

    def _update_trajectory_maxlen(self):
        """Update the maximum length of trajectory deques."""
        # Update robot trajectory
        new_robot_trajectory = deque(self.robot_trajectory, maxlen=self.max_trajectory_length)
        self.robot_trajectory = new_robot_trajectory

        # Update pedestrian trajectories
        for ped_id in self.ped_trajectories:
            new_ped_trajectory = deque(
                self.ped_trajectories[ped_id],
                maxlen=self.max_trajectory_length,
            )
            self.ped_trajectories[ped_id] = new_ped_trajectory

        # Update ego pedestrian trajectory
        new_ego_trajectory = deque(self.ego_ped_trajectory, maxlen=self.max_trajectory_length)
        self.ego_ped_trajectory = new_ego_trajectory

    def set_trail_length(self, length: int) -> None:
        """Set the maximum trajectory trail length and reconfigure existing deques.

        This is the preferred public API; it clamps to [10, 500] and reapplies
        the current maxlen to robot/ped/ego trajectories.
        """
        self.max_trajectory_length = length  # delegate to property setter

    # Property to ensure direct assignment also updates deques
    @property
    def max_trajectory_length(self) -> int:
        """Get the maximum trajectory trail length.


        Returns:
            Maximum number of points stored in trajectory deques (clamped to [10, 500]).
        """
        return getattr(self, "_max_trajectory_length", 100)

    @max_trajectory_length.setter
    def max_trajectory_length(self, value: int) -> None:
        """Set the maximum trajectory trail length and reconfigure existing deques.

        Args:
            value: Desired maximum length (will be clamped to [10, 500]).
        """
        clamped = max(10, min(int(value), 500))
        old = getattr(self, "_max_trajectory_length", None)
        if old == clamped:
            self._max_trajectory_length = clamped
            return
        self._max_trajectory_length = clamped
        # Reconfigure existing deques if they are already created
        if hasattr(self, "robot_trajectory"):
            self._update_trajectory_maxlen()

    def _clear_trajectories(self):
        """Clear all trajectory histories."""
        self.robot_trajectory.clear()
        self.ped_trajectories.clear()
        self.ego_ped_trajectory.clear()

    def _update_trajectories(self, state: VisualizableSimState):
        """Update trajectory histories with current state."""
        if not self.show_trajectories:
            return

        # Check if we're at an episode boundary or reset point - clear trajectories if so
        if self._should_clear_trajectories():
            self._clear_trajectories()

        # Update robot trajectory
        if hasattr(state, "robot_pose") and state.robot_pose:
            robot_pos = state.robot_pose[0]  # Get position from pose
            self.robot_trajectory.append((robot_pos[0], robot_pos[1]))

        # Update pedestrian trajectories
        if hasattr(state, "pedestrian_positions") and state.pedestrian_positions is not None:
            for ped_id, pos in enumerate(state.pedestrian_positions):
                if ped_id not in self.ped_trajectories:
                    self.ped_trajectories[ped_id] = deque(maxlen=self.max_trajectory_length)
                self.ped_trajectories[ped_id].append((pos[0], pos[1]))

        # Update ego pedestrian trajectory
        if hasattr(state, "ego_ped_pose") and state.ego_ped_pose:
            ego_pos = state.ego_ped_pose[0]  # Get position from pose
            self.ego_ped_trajectory.append((ego_pos[0], ego_pos[1]))

    def _should_clear_trajectories(self) -> bool:
        """Check if trajectories should be cleared at current frame.

        Returns:
            bool: True if current frame is an episode boundary or reset point.
        """
        return (
            self.current_frame in self.episode_boundaries or self.current_frame in self.reset_points
        )

    def _draw_trajectory(
        self,
        trajectory: deque[tuple[float, float]],
        color: tuple[int, int, int],
        width: int = 2,
    ):
        """Draw a trajectory as connected lines."""
        if len(trajectory) < 2:
            return

        points = []
        for pos in trajectory:
            scaled_pos = self._scale_tuple(pos)
            points.append(scaled_pos)

        # Draw trajectory as connected lines
        if len(points) >= 2:
            pygame.draw.lines(self.screen, color, False, points, width)

    def _draw_all_trajectories(self):
        """Draw all entity trajectories if enabled."""
        if not self.show_trajectories:
            return

        # Draw robot trajectory
        if len(self.robot_trajectory) > 1:
            self._draw_trajectory(
                self.robot_trajectory, self._style_color("robot_trail", ROBOT_TRAJECTORY_COLOR), 3
            )

        # Draw pedestrian trajectories
        for trajectory in self.ped_trajectories.values():
            if len(trajectory) > 1:
                self._draw_trajectory(
                    trajectory, self._style_color("ped_trail", PED_TRAJECTORY_COLOR), 2
                )

        # Draw ego pedestrian trajectory
        if len(self.ego_ped_trajectory) > 1:
            self._draw_trajectory(
                self.ego_ped_trajectory,
                self._style_color("ego_ped_trail", EGO_PED_TRAJECTORY_COLOR),
                3,
            )

    def _rebuild_trajectories_up_to_frame(self, target_frame: int):
        """Rebuild trajectory histories up to the specified frame."""
        if not self.show_trajectories:
            return

        # Clear existing trajectories
        self._clear_trajectories()

        # Ensure current deques reflect the active max length before refilling
        self._update_trajectory_maxlen()

        # Rebuild trajectories from frame 0 to target_frame
        for frame_idx in range(min(target_frame + 1, len(self.states))):
            state = self.states[frame_idx]

            # Update robot trajectory
            if hasattr(state, "robot_pose") and state.robot_pose:
                robot_pos = state.robot_pose[0]
                self.robot_trajectory.append((robot_pos[0], robot_pos[1]))

            # Update pedestrian trajectories
            if hasattr(state, "pedestrian_positions") and state.pedestrian_positions is not None:
                for ped_id, pos in enumerate(state.pedestrian_positions):
                    if ped_id not in self.ped_trajectories:
                        self.ped_trajectories[ped_id] = deque(maxlen=self.max_trajectory_length)
                    self.ped_trajectories[ped_id].append((pos[0], pos[1]))

            # Update ego pedestrian trajectory
            if hasattr(state, "ego_ped_pose") and state.ego_ped_pose:
                ego_pos = state.ego_ped_pose[0]
                self.ego_ped_trajectory.append((ego_pos[0], ego_pos[1]))

    def render_current_frame(self) -> None:
        """Render the current frame at a smooth UI framerate."""
        if 0 <= self.current_frame < len(self.states):
            current_state = self.states[self.current_frame]
            self.current_snapshot = self._scrub_analyzer_snapshot()

            # Update trajectories with current state
            self._update_trajectories(current_state)

            # Prepare base frame (map, entities, UI)
            self._prepare_frame(current_state)

            # Draw trajectories on top of everything else before finalizing
            self._draw_all_trajectories()
            self._render_analyzer_panel()

            # Finalize at UI FPS (avoid using sleep_time as FPS)
            self._finalize_frame(UI_FPS)
        else:
            logger.error(f"Invalid frame index: {self.current_frame}")

    def _scrub_analyzer_snapshot(self) -> TelemetryReplaySnapshot | None:
        """Return the telemetry snapshot nearest the currently displayed frame."""

        if self.telemetry_replay is None:
            return None
        try:
            return self.telemetry_replay.scrub_snapshot_to_frame(self.current_frame, tolerance=1)
        except ValueError:
            return None

    def _render_analyzer_panel(self) -> None:
        """Render a recorded-step analyzer overlay when telemetry replay is available."""

        snapshot = self.current_snapshot
        if snapshot is None:
            return

        panel_w = min(460, max(320, self.width // 2))
        panel_h = min(280, max(220, self.height // 3))
        panel = pygame.Surface((panel_w, panel_h), pygame.SRCALPHA)
        panel.fill((0, 0, 0, 180))

        header = (
            f"Analyzer frame={snapshot.frame_idx} "
            f"episode={snapshot.episode_id if snapshot.episode_id is not None else '-'} "
            f"status={snapshot.status or 'unknown'}"
        )
        panel.blit(self.font.render(header, True, TEXT_COLOR), (8, 8))

        selected_metric = (
            self.available_metric_keys[self.selected_metric_idx]
            if self.available_metric_keys
            else None
        )
        if selected_metric is not None:
            metric_hint = f"selected={selected_metric} visible={'yes' if selected_metric in self.visible_metric_keys else 'no'}"
            panel.blit(self.font.render(metric_hint, True, TEXT_COLOR), (8, 26))

        reward_total = "n/a" if snapshot.reward_total is None else f"{snapshot.reward_total:.3f}"
        reward_title = self.font.render(f"Reward total: {reward_total}", True, TEXT_COLOR)
        panel.blit(reward_title, (8, 48))
        self._blit_mapping_rows(
            panel,
            rows=snapshot.reward_terms,
            origin=(8, 68),
            empty_label="No reward terms",
            max_rows=MAX_OVERLAY_ROWS,
        )

        metric_rows = {
            key: value
            for key, value in snapshot.step_metrics.items()
            if not self.visible_metric_keys or key in self.visible_metric_keys
        }
        metric_panel_x = panel_w // 2
        panel.blit(self.font.render("Step metrics", True, TEXT_COLOR), (metric_panel_x, 48))
        self._blit_mapping_rows(
            panel,
            rows=metric_rows,
            origin=(metric_panel_x, 68),
            empty_label="No visible metrics",
            max_rows=MAX_OVERLAY_ROWS,
        )

        timeline_rect = pygame.Rect(8, panel_h - 92, panel_w - 16, 80)
        pygame.draw.rect(panel, (255, 255, 255, 50), timeline_rect, width=1)
        self._draw_metric_timeline(panel, timeline_rect, snapshot.frame_idx)

        self.screen.blit(panel, (8, self.height - panel_h - 8))

    def _blit_mapping_rows(
        self,
        surface: pygame.Surface,
        *,
        rows: dict[str, float],
        origin: tuple[int, int],
        empty_label: str,
        max_rows: int = MAX_OVERLAY_ROWS,
    ) -> None:
        """Render a small key-value table into the analyzer overlay."""

        x, y = origin
        if not rows:
            surface.blit(self.font.render(empty_label, True, TEXT_COLOR), (x, y))
            return

        sorted_items = sorted(rows.items())
        for idx, (key, value) in enumerate(sorted_items[:max_rows]):
            line = f"{key}: {value:.3f}"
            surface.blit(self.font.render(line, True, TEXT_COLOR), (x, y + idx * ROW_HEIGHT))
        if len(sorted_items) > max_rows:
            surface.blit(
                self.font.render("...", True, TEXT_COLOR),
                (x, y + max_rows * ROW_HEIGHT),
            )

    def _draw_metric_timeline(
        self,
        surface: pygame.Surface,
        rect: pygame.Rect,
        current_frame: int,
    ) -> None:
        """Draw a simple metric timeline aligned to the current playback frame."""

        if self.telemetry_replay is None or not self.visible_metric_keys:
            label = self.font.render("Timeline: no visible metrics", True, TEXT_COLOR)
            surface.blit(label, (rect.x + 6, rect.y + 6))
            return

        pygame.draw.line(
            surface,
            (255, 255, 255, 80),
            (rect.x, rect.bottom - 16),
            (rect.right, rect.bottom - 16),
            1,
        )

        frame_span = max(self._max_telemetry_frame, 1)

        for color_idx, key in enumerate(sorted(self.visible_metric_keys)):
            series = self._timeline_series_for_key(key)
            if len(series) < 2:
                continue

            values = [value for _, value in series]
            min_val = min(values)
            max_val = max(values)
            denom = max(max_val - min_val, 1e-6)
            color = _ANALYZER_TIMELINE_COLORS[color_idx % len(_ANALYZER_TIMELINE_COLORS)]
            points = []
            for frame_idx, value in series:
                x = rect.x + int((frame_idx / frame_span) * max(rect.width - 1, 1))
                normalized = (value - min_val) / denom
                y = rect.bottom - 18 - int(normalized * max(rect.height - 24, 1))
                points.append((x, y))
            if len(points) >= 2:
                pygame.draw.lines(surface, color, False, points, 2)
                label = self.font.render(key, True, color)
                surface.blit(label, (rect.x + 6, rect.y + 6 + color_idx * 16))

        marker_x = rect.x + int((current_frame / frame_span) * max(rect.width - 1, 1))
        pygame.draw.line(surface, (255, 255, 255), (marker_x, rect.y), (marker_x, rect.bottom), 1)

    def _timeline_series_for_key(self, key: str) -> list[tuple[int, float]]:
        """Collect numeric timeline values for one metric key.

        Returns:
            list[tuple[int, float]]: Ordered ``(frame_idx, value)`` pairs for ``key``.
        """
        return self._metric_series.get(key, [])

    def update(self) -> None:
        """Update the playback state and render the current frame."""
        current_time = pygame.time.get_ticks()

        # Handle automatic playback
        if self.is_playing:
            time_since_update = (
                current_time - self.last_update_time
            ) / 1000.0  # Convert to seconds
            frames_to_advance = (
                time_since_update * self.playback_speed * 10
            )  # Assume 10 fps base rate

            if frames_to_advance >= 1:
                # Advance frames
                self.current_frame = min(
                    int(self.current_frame + frames_to_advance),
                    len(self.states) - 1,
                )
                self.last_update_time = current_time

                # Loop back to beginning if at the end
                if self.current_frame >= len(self.states) - 1:
                    self.current_frame = 0
        else:
            self.last_update_time = current_time

        # Render the current frame - no sleep_time needed
        self.render_current_frame()

    def run(self) -> None:
        """Run the interactive playback loop."""
        self.last_update_time = pygame.time.get_ticks()

        while not self.is_exit_requested:
            # Process events
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    self._handle_quit()
                elif event.type == pygame.VIDEORESIZE:
                    self._handle_video_resize(event)
                elif event.type == pygame.KEYDOWN:
                    self._handle_keydown(event)

            if self.is_exit_requested:
                break

            self.update()  # No sleep_time parameter needed

    def _add_text(self, timestep: int, state: VisualizableSimState):
        """Override parent _add_text to include playback information"""
        # First call the parent method to add standard text
        super()._add_text(timestep, state)

        # Then add our playback-specific text
        # This ensures text is rendered in one place consistently
        status_lines = [
            f"Frame: {self.current_frame + 1}/{self.total_frames}",
            f"Playing: {'Yes' if self.is_playing else 'No'}",
            f"Speed: {self.playback_speed:.1f}x",
            f"Trajectories: {'ON' if self.show_trajectories else 'OFF'}",
            f"Trail Length: {self.max_trajectory_length}",
        ]

        max_width = max(self.font.size(line)[0] for line in status_lines)
        text_height = len(status_lines) * self.font.get_linesize()
        text_surface = pygame.Surface((max_width + 10, text_height + 10), pygame.SRCALPHA)
        text_surface.fill(TEXT_BACKGROUND)

        for i, text in enumerate(status_lines):
            text_render = self.font.render(text, True, TEXT_COLOR)
            text_outline = self.font.render(text, True, (0, 0, 0))

            pos = (5, i * self.font.get_linesize() + 5)

            # Draw text outline
            for dx, dy in [(-1, -1), (-1, 1), (1, -1), (1, 1)]:
                text_surface.blit(text_outline, (pos[0] + dx, pos[1] + dy))

            # Draw main text
            text_surface.blit(text_render, pos)

        # Position at the bottom right of the screen
        pos_x = self.width - max_width - 10
        pos_y = self.height - text_height - 10
        self.screen.blit(text_surface, (pos_x, pos_y))


def load_and_play_interactively(filename: str) -> None:
    """
    Load recorded states from a file and play them back interactively.

    Args:
        filename: Path to the pickle file containing states and map_def
    """
    logger.info(f"Loading states from {filename}")
    states, map_def = load_states(filename)

    logger.info(f"Starting interactive playback with {len(states)} states")
    player = InteractivePlayback(states, map_def)
    player.run()


def load_and_play_jsonl_interactively(source: str | Path) -> None:
    """
    Load JSONL recorded states and play them back interactively.

    Args:
        source: Path to JSONL file, directory with episodes, or manifest file
    """
    loader = JSONLPlaybackLoader()

    source_path = Path(source)

    if source_path.is_file() and source_path.suffix == ".jsonl":
        # Single episode file
        episode, map_def = loader.load_single_episode(source)
        states = episode.states
        episodes = [episode]

        logger.info(f"Starting interactive playback with {len(states)} states from single episode")
        player = InteractivePlayback(states, map_def, episodes=episodes)
        player.run()

    elif source_path.is_file() and source_path.suffix == ".pkl":
        # Legacy pickle file
        episode, map_def = loader.load_single_episode(source)
        states = episode.states
        episodes = [episode]

        logger.info(
            f"Starting interactive playback with {len(states)} states from legacy pickle file"
        )
        player = InteractivePlayback(states, map_def, episodes=episodes)
        player.run()

    elif source_path.is_dir() or (source_path.is_file() and source_path.suffix == ".json"):
        # Directory or manifest - batch playback
        batch = loader.load_batch(source)

        # Concatenate all episode states
        states = []
        for episode in batch.episodes:
            states.extend(episode.states)

        logger.info(
            f"Starting batch interactive playback with {len(states)} total states from {batch.total_episodes} episodes"
        )
        player = InteractivePlayback(states, batch.map_def, episodes=batch.episodes)
        player.run()

    else:
        raise ValueError(f"Unsupported source: {source}")


def create_interactive_playback_from_batch(batch: BatchPlayback) -> InteractivePlayback:
    """
    Create an InteractivePlayback viewer from a BatchPlayback object.

    Args:
        batch: BatchPlayback object containing episodes and map definition

    Returns:
        Configured InteractivePlayback instance
    """
    # Concatenate all episode states
    states = []
    telemetry_samples = []
    frame_offset = 0
    for episode in batch.episodes:
        states.extend(episode.states)
        for sample in episode.telemetry_samples or []:
            merged = dict(sample)
            frame_idx = merged.get("frame_idx")
            if isinstance(frame_idx, int):
                merged["frame_idx"] = frame_idx + frame_offset
            merged.setdefault("episode_id", episode.episode_id)
            telemetry_samples.append(merged)
        frame_offset += len(episode.states)

    telemetry_replay = TelemetryReplay(samples=telemetry_samples) if telemetry_samples else None
    return InteractivePlayback(
        states,
        batch.map_def,
        episodes=batch.episodes,
        telemetry_replay=telemetry_replay,
    )


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        sys.exit(1)

    state_file = sys.argv[1]
    load_and_play_interactively(state_file)

    # Uncomment for testing with a specific recording
    # load_and_play_interactively("robot_sf/data/recording_2021-09-01_15-23-51.pkl")
