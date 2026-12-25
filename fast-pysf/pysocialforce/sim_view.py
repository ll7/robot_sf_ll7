"""
sim_view.py
handle the visualisation of pysocialforce in pygame
"""

import os
import sys
from dataclasses import dataclass, field
from signal import SIGINT, signal
from threading import Thread
from time import sleep
from types import ModuleType

import numpy as np
import pygame

from pysocialforce.map_config import MapDefinition
from pysocialforce.simulator import SimState

# PySocialForce can also be installed without the simulator.
scene: ModuleType | None = None
try:
    from robot_sf.render import colors
except ModuleNotFoundError as error:
    if error.name != "robot_sf":
        raise
else:
    scene = colors

os.environ["PYGAME_HIDE_SUPPORT_PROMPT"] = "hide"

Vec2D = tuple[float, float]
RobotPose = tuple[Vec2D, float]
RobotAction = tuple[float, float]
RgbColor = tuple[int, int, int]


BACKGROUND_COLOR = (255, 255, 255)
BACKGROUND_COLOR_TRANSP = (255, 255, 255, 128)
OBSTACLE_COLOR = scene.WALL if scene else (20, 30, 20, 128)
PED_COLOR = scene.PEDESTRIAN if scene else (255, 50, 50)
PED_ACTION_COLOR = PED_COLOR
TEXT_COLOR = (0, 0, 0)


@dataclass
class VisualizableSimState:
    """Representing a collection of properties to display
    the simulator's state at a discrete timestep."""

    timestep: int
    pedestrian_positions: np.ndarray
    ped_actions: np.ndarray


def to_visualizable_state(step: int, sim_state: SimState) -> VisualizableSimState:
    """Convert simulator state to visualizable format.

    Args:
        step: Current simulation timestep.
        sim_state: Simulation state tuple (pedestrian state, groups).

    Returns:
        VisualizableSimState: Formatted state for rendering.
    """
    state, _groups = sim_state
    ped_pos = np.array(state[:, 0:2])
    ped_vel = np.array(state[:, 2:4])
    actions = np.concatenate(
        (np.expand_dims(ped_pos, axis=1), np.expand_dims(ped_pos + ped_vel, axis=1)),
        axis=1,
    )
    return VisualizableSimState(step, ped_pos, actions)


@dataclass
class SimulationView:
    """
    The SimulationView class represents the graphical view of the simulation.

    Attributes:
        width (float): The width of the simulation view.
        height (float): The height of the simulation view.
        scaling (float): The scaling factor for the simulation view.
        ped_radius (float): The radius of the pedestrians in the simulation.
        obstacles (List[Obstacle]): The list of obstacles in the simulation.
        size_changed (bool): Flag indicating if the size of the view has changed.
        is_exit_requested (bool): Flag indicating if an exit is requested.
        is_abortion_requested (bool): Flag indicating if an abortion is requested.
        screen (pygame.surface.Surface): The surface representing the screen.
        font (pygame.font.Font): The font used for rendering text on the screen.
        redraw_needed (bool): Flag indicating if a redraw is needed.
        offset (np.array): The offset of the view.
    """

    width: int = 1200
    height: int = 800
    scaling: float = 15
    ped_radius: float = 0.4
    map_def: MapDefinition = field(default_factory=lambda: MapDefinition([], [], []))
    size_changed: bool = field(init=False, default=False)
    is_exit_requested: bool = field(init=False, default=False)
    is_abortion_requested: bool = field(init=False, default=False)
    screen: pygame.surface.Surface = field(init=False)
    font: pygame.font.Font = field(init=False)
    redraw_needed: bool = field(init=False, default=False)
    offset: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0]))

    @property
    def timestep_text_pos(self) -> Vec2D:
        """Get position for timestep text display.

        Returns:
            Vec2D: (x, y) position coordinates.
        """
        return (16, 16)

    def __post_init__(self):
        """Initialize the simulation view after dataclass field processing.

        Sets up Pygame display, creates font, and processes obstacles."""
        pygame.init()
        pygame.font.init()
        self.screen = pygame.display.set_mode((self.width, self.height), pygame.RESIZABLE)
        pygame.display.set_caption("RobotSF Simulation")
        self.font = pygame.font.SysFont("Consolas", 14)
        self.surface_obstacles = self.preprocess_obstacles()
        self.clear()

    def preprocess_obstacles(self) -> pygame.Surface:
        # Scale the vertices of the obstacles
        """Preprocess obstacles into a Pygame surface for efficient rendering.

        Returns:
            pygame.Surface: Surface containing rendered obstacles.
        """
        obst_vertices = [o.vertices_np * self.scaling for o in self.map_def.obstacles]

        # Initialize the minimum and maximum x and y coordinates
        min_x, max_x, min_y, max_y = np.inf, -np.inf, np.inf, -np.inf

        # Find the minimum and maximum x and y coordinates among all the obstacles
        for vertices in obst_vertices:
            min_x, max_x = (
                min(np.min(vertices[:, 0]), min_x),
                max(np.max(vertices[:, 0]), max_x),
            )
            min_y, max_y = (
                min(np.min(vertices[:, 1]), min_y),
                max(np.max(vertices[:, 1]), max_y),
            )

        # Calculate the width and height of the surface needed to draw the obstacles
        width, height = max_x - min_x, max_y - min_y

        # Create a new surface with the calculated width and height
        surface = pygame.Surface((width, height), pygame.SRCALPHA)

        # Fill the surface with a transparent background color
        surface.fill(BACKGROUND_COLOR_TRANSP)

        # Draw each obstacle on the surface
        for vertices in obst_vertices:
            # Shift the vertices so that the minimum x and y coordinates are 0
            shifted_vertices = vertices - [min_x, min_y]
            # Draw the obstacle as a polygon with the shifted vertices
            pygame.draw.polygon(surface, OBSTACLE_COLOR, [(x, y) for x, y in shifted_vertices])

        # Return the surface with the drawn obstacles
        return surface

    def show(self):
        """
        Starts a separate thread to process the event queue and handles SIGINT signal.

        This method starts a new thread to process the event queue in the background.
        It also sets up a signal handler for SIGINT to handle the interruption of the program.
        """
        self.ui_events_thread = Thread(target=self._process_event_queue)
        self.ui_events_thread.start()

        def handle_sigint(signum, frame):
            """Handle SIGINT signal for graceful exit.

            Args:
                signum: Signal number.
                frame: Current stack frame.
            """
            self.is_exit_requested = True
            self.is_abortion_requested = True

        signal(SIGINT, handle_sigint)

    def exit(self):
        """Exit the simulation view and join UI thread."""
        self.is_exit_requested = True
        self.ui_events_thread.join()

    def _handle_quit(self, e=None):
        """Handle the quit event of the pygame window."""
        self.is_exit_requested = True
        self.is_abortion_requested = True

    def _handle_video_resize(self, e):
        """Handle the resize event of the pygame window."""
        self.size_changed = True
        self.width, self.height = e.w, e.h

    def _handle_keydown(self, e):
        """Handle key presses for the simulation view."""
        key_action_map = {
            # scale the view
            pygame.K_PLUS: lambda: setattr(self, "scaling", self.scaling + 1),
            pygame.K_MINUS: lambda: setattr(self, "scaling", max(self.scaling - 1, 1)),
            # move the view
            pygame.K_LEFT: lambda: self.offset.__setitem__(0, self.offset[0] - 10),
            pygame.K_RIGHT: lambda: self.offset.__setitem__(0, self.offset[0] + 10),
            pygame.K_UP: lambda: self.offset.__setitem__(1, self.offset[1] - 10),
            pygame.K_DOWN: lambda: self.offset.__setitem__(1, self.offset[1] + 10),
            # reset the view
            pygame.K_r: lambda: self.offset.__setitem__(slice(None), (0, 0)),
        }

        if e.key in key_action_map:
            key_action_map[e.key]()
            if e.key in (pygame.K_PLUS, pygame.K_MINUS):
                # for the scaling, we need to redraw the obstacles
                # this is not necessary for a fixed offset
                self.redraw_needed = True

    def _process_event_queue(self):
        """Process the event queue of the pygame window."""
        event_handler_map = {
            pygame.QUIT: self._handle_quit,
            pygame.VIDEORESIZE: self._handle_video_resize,
            pygame.KEYDOWN: self._handle_keydown,
        }
        while not self.is_exit_requested:
            for e in pygame.event.get():
                handler = event_handler_map.get(e.type)
                if handler:
                    handler(e)
            sleep(0.01)  # Consider removing or replacing with a frame rate clock

    def clear(self):
        """
        Clears the screen and updates the display.

        This method fills the screen with the background color,
        adds text at position 0, and updates the display.
        """
        self.screen.fill(BACKGROUND_COLOR)
        self._add_text(0)
        pygame.display.update()

    def render(self, state: VisualizableSimState, fps: int = 60):
        """
        Renders the simulation state on the pygame screen.

        Args:
            state (VisualizableSimState): The simulation state to be rendered.
            fps (int, optional): The frames per second for rendering. Defaults to 60.
        """
        sleep(1 / fps)
        # info: event handling needs to be processed
        #       in the main thread to access UI resources
        if self.is_exit_requested:
            pygame.quit()
            self.ui_events_thread.join()
            if self.is_abortion_requested:
                sys.exit()
        if self.size_changed:
            self._resize_window()
            self.size_changed = False
        if self.redraw_needed:
            self.surface_obstacles = self.preprocess_obstacles()
            self.redraw_needed = False
        state = self._scale_pedestrian_state(state)

        # static objects
        self.screen.fill(BACKGROUND_COLOR)
        self._draw_obstacles()
        self._draw_grid()
        self._draw_pedestrian_routes()

        # dynamic objects
        self._augment_ped_actions(state.ped_actions)
        self._draw_pedestrians(state.pedestrian_positions)
        self._add_text(state.timestep)
        pygame.display.update()

    def _resize_window(self):
        """Resize the simulation window."""
        old_surface = self.screen
        self.screen = pygame.display.set_mode((self.width, self.height), pygame.RESIZABLE)
        self.screen.blit(old_surface, (0, 0))

    def _scale_pedestrian_state(self, state: VisualizableSimState) -> VisualizableSimState:
        """Scale pedestrian state to screen coordinates.

        Args:
            state: Input visualizable state.

        Returns:
            VisualizableSimState: State with scaled coordinates.
        """
        state.pedestrian_positions *= self.scaling
        state.ped_actions *= self.scaling
        return state

    def _draw_pedestrians(self, ped_pos: np.ndarray):
        """Draw pedestrians as circles on the screen.

        Args:
            ped_pos: Array of pedestrian positions.
        """
        for ped_x, ped_y in ped_pos:
            center = (ped_x + self.offset[0], ped_y + self.offset[1])
            radius = self.ped_radius * self.scaling
            pygame.draw.circle(self.screen, PED_COLOR, center, radius)
            if scene and radius > 2:
                pygame.draw.circle(self.screen, scene.PEDESTRIAN_FILL, center, radius - 2)

    def _draw_obstacles(self):
        # Iterate over each obstacle in the list of obstacles
        """Draw obstacles as polygons on the screen."""
        for obstacle in self.map_def.obstacles:
            # Scale and offset the vertices of the obstacle
            scaled_vertices = [
                (x * self.scaling + self.offset[0], y * self.scaling + self.offset[1])
                for x, y in obstacle.vertices_np
            ]
            # Draw the obstacle as a polygon on the screen
            pygame.draw.polygon(self.screen, OBSTACLE_COLOR, scaled_vertices)

    def _augment_ped_actions(self, ped_actions: np.ndarray):
        """Draw the actions of the pedestrians as lines."""
        for p1, p2 in ped_actions:
            pygame.draw.line(
                self.screen,
                PED_ACTION_COLOR,
                p1 + self.offset,
                p2 + self.offset,
                width=3,
            )

    def _draw_pedestrian_routes(self):
        """
        draw the map_def.routes on the screen
        """
        for route in self.map_def.routes:
            points = [
                (x * self.scaling + self.offset[0], y * self.scaling + self.offset[1])
                for x, y in route.waypoints
            ]
            if len(points) < 2:
                continue
            if scene is None:
                pygame.draw.lines(self.screen, (0, 0, 255), False, points)
                continue
            for start, end in scene.dashes(
                points, 2 * scene.PEDESTRIAN_DASH[0], 2 * scene.PEDESTRIAN_DASH[1]
            ):
                pygame.draw.line(self.screen, PED_COLOR, start, end, width=2)
            for point, fill in ((points[0], scene.PEDESTRIAN_FILL), (points[-1], scene.WHITE)):
                mark = pygame.Rect(0, 0, 6, 6)
                mark.center = point
                pygame.draw.rect(self.screen, fill, mark)
                pygame.draw.rect(self.screen, PED_COLOR, mark, width=1)

    def _add_text(self, timestep: int):
        """Add timestep and view parameters as text overlay.

        Args:
            timestep: Current simulation timestep.
        """
        text_lines = [
            f"step: {timestep}",
            f"scaling: {self.scaling}",
            f"x-offset: {self.offset[0] / self.scaling:.2f}",
            f"y-offset: {self.offset[1] / self.scaling:.2f}",
        ]
        for i, text in enumerate(text_lines):
            text_surface = self.font.render(text, False, TEXT_COLOR)
            pos = (
                self.timestep_text_pos[0],
                self.timestep_text_pos[1] + i * self.font.get_linesize(),
            )
            self.screen.blit(text_surface, pos)

    def _draw_grid(self, grid_increment: int = 50, grid_color: RgbColor = (200, 200, 200)):
        """
        Draw a grid on the screen.
        :param grid_increment: The increment of the grid in pixels.
        :param grid_color: The color of the grid lines.
        """
        # Use integer pixel values for grid computations
        scaled_grid_size = max(1, int(grid_increment * self.scaling))
        font = pygame.font.Font(None, 24)
        # draw the vertical lines
        start_x = int(((-int(self.offset[0])) // scaled_grid_size) * scaled_grid_size)
        end_x = int(self.width - self.offset[0])
        for x in range(start_x, end_x, scaled_grid_size):
            pygame.draw.line(
                self.screen,
                grid_color,
                (x + self.offset[0], 0),
                (x + self.offset[0], self.height),
            )
            label = font.render(str(int(x / self.scaling)), 1, grid_color)
            self.screen.blit(label, (x + self.offset[0], 0))

        # draw the horizontal lines
        start_y = int(((-int(self.offset[1])) // scaled_grid_size) * scaled_grid_size)
        end_y = int(self.height - self.offset[1])
        for y in range(start_y, end_y, scaled_grid_size):
            pygame.draw.line(
                self.screen,
                grid_color,
                (0, y + self.offset[1]),
                (self.width, y + self.offset[1]),
            )
            label = font.render(str(int(y / self.scaling)), 1, grid_color)
            self.screen.blit(label, (0, y + self.offset[1]))
