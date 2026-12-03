"""Synthetic pedestrian behavior with social groups
simulation according to the Extended Social Force model.

See Helbing and Molnár 1998 and Moussaïd et al. 2010
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Protocol
from warnings import warn

import numpy as np

from pysocialforce import forces
from pysocialforce.config import (
    GROUPED_WALL_V1,
    OBSTACLE_FORCE_DISTANCE_FLOOR,
    SimulatorConfig,
    obstacle_force_law_metadata,
)
from pysocialforce.force_trace import ForceComputationResult, compute_force_components
from pysocialforce.map_config import MapDefinition
from pysocialforce.ped_behavior import PedestrianBehavior
from pysocialforce.ped_grouping import PedestrianGroupings, PedestrianStates
from pysocialforce.ped_population import populate_simulation
from pysocialforce.scene import EnvState, PedState

Line2D = tuple[float, float, float, float]
SimState = tuple[np.ndarray, list[list[int]]]
EMPTY_MAP = MapDefinition([], [], [])
SimPopulator = Callable[
    [SimulatorConfig, MapDefinition],
    tuple[PedestrianStates, PedestrianGroupings, list[PedestrianBehavior]],
]


class ForceContext(Protocol):
    """Protocol for simulators compatible with force construction."""

    peds: PedState

    def get_obstacles(self) -> list[np.ndarray]:
        """Get obstacles as list of obstacle arrays.

        Returns:
            List of obstacle arrays, each representing one obstacle.
        """
        ...

    def get_raw_obstacles(self) -> np.ndarray:
        """Get obstacles in raw format.

        Returns:
            Raw obstacles array in format expected by force computation.
        """
        ...


ForceFactory = Callable[[ForceContext, SimulatorConfig], list[forces.Force]]


def _obstacle_force_parameters(config: SimulatorConfig, agent_radius: float) -> dict[str, float]:
    """Return the fast-pysf obstacle parameters used by the configured site."""
    obstacle_config = config.obstacle_force_config
    threshold = float(obstacle_config.threshold)
    sigma = float(obstacle_config.sigma)
    radius = float(agent_radius)
    return {
        "factor": float(obstacle_config.factor),
        "sigma": sigma,
        "threshold": threshold,
        "agent_radius": radius,
        "effective_offset": threshold + radius * sigma,
        "distance_floor": OBSTACLE_FORCE_DISTANCE_FLOOR,
    }


def _sum_forces_explicitly(force_list: list[forces.Force], ped_state: PedState) -> np.ndarray:
    """Accumulate force components without generator-sum intermediate arrays.

    Returns:
        np.ndarray: Combined force array for all pedestrians.
    """
    combined = np.zeros_like(ped_state.pos())
    for force in force_list:
        combined += force()
    return combined


def _wall_contact_segments(config: SimulatorConfig, force_list: list[forces.Force]):
    if config.obstacle_force_config.law_version == GROUPED_WALL_V1:
        for force in force_list:
            if isinstance(force, forces.ObstacleForce):
                return force.contact_segments()
    return None


def make_forces(sim: ForceContext, config: SimulatorConfig) -> list[forces.Force]:
    """Initialize forces required for simulation.

    Args:
        sim: Simulation context providing entities.
        config: Simulator configuration.

    Returns:
        list[forces.Force]: Force instances for the simulator.
    """
    enable_group = config.scene_config.enable_group
    force_list = [
        forces.DesiredForce(config.desired_force_config, sim.peds),
        forces.SocialForce(config.social_force_config, sim.peds),
        forces.ObstacleForce(config.obstacle_force_config, sim),
    ]
    group_forces = [
        forces.GroupCoherenceForceAlt(config.group_coherence_force_config, sim.peds),
        forces.GroupRepulsiveForce(config.group_repulsive_force_config, sim.peds),
        forces.GroupGazeForceAlt(config.group_gaze_force_config, sim.peds),
    ]
    return force_list + group_forces if enable_group else force_list


class Simulator_v2:
    """Main simulation engine implementing the Extended Social Force model.

    This class manages the complete simulation including pedestrian states,
    forces, behaviors, and map configuration. It provides stepping functionality
    to advance the simulation through time steps.

    Attributes:
        config: Simulator configuration
        states: Current pedestrian states
        groupings: Group membership information
        behaviors: Active pedestrian behaviors
        env: Environment state with obstacles
        peds: Pedestrian state accessor
        forces: Active force components
        t: Current simulation time
    """

    def __init__(
        self,
        map_definition: MapDefinition = EMPTY_MAP,
        config: SimulatorConfig | None = None,
        make_forces: ForceFactory = make_forces,
        populate: SimPopulator = lambda s, m: populate_simulation(
            s.scene_config.tau, s.ped_spawn_config, m.routes, m.crowded_zones
        ),
        on_step: Callable[[int, SimState], None] = lambda t, s: None,
    ):
        """
        Initializes a Simulator_v2 object.

        Args:
            map_definition (MapDefinition, optional): The definition of the map. Defaults to EMPTY_MAP.
            config (SimulatorConfig, optional): The configuration for the simulator. Defaults to SimulatorConfig().
            make_forces (ForceFactory, optional): A function that creates a list of forces. Defaults to make_forces.
            populate (SimPopulator, optional): A function that populates the simulation with initial states, groupings, and behaviors. Defaults to a lambda function.
            on_step (Callable[[SimState], None], optional): A function that is called after each step. Defaults to a lambda function.
        """
        if config is None:
            config = SimulatorConfig()
        self.config = config
        self.on_step = on_step
        self.states, self.groupings, self.behaviors = populate(self.config, map_definition)
        obstacles = (
            [line for o in map_definition.obstacles for line in o.lines]
            if map_definition.obstacles
            else []
        )
        group_sizes = tuple(len(o.lines) for o in map_definition.obstacles or [] if o.lines)
        self.env = EnvState(obstacles, self.config.scene_config.resolution, group_sizes)
        self.peds: PedState = PedState(
            self.states.raw_states, self.groupings.groups_as_lists, self.config.scene_config
        )
        self.forces = make_forces(self, self.config)
        self.t = 0

    @property
    def current_state(self) -> SimState:
        """
        Returns the current state of the simulation.

        Returns:
            SimState: The current state of the simulation.
        """
        return self.peds.state, self.peds.groups

    def compute_force_components(self) -> ForceComputationResult:
        """Evaluate the registered forces once and retain their exact aggregate.

        This diagnostic path is opt-in.  The regular stepping path continues to
        use the historical aggregate helper and does not allocate provenance data.

        Returns:
            The ordered force components and exact aggregate.
        """
        return compute_force_components(self.forces, self.peds)

    def obstacle_force_law_metadata(self) -> dict[str, object]:
        """Return the configured fast-pysf obstacle-law metadata."""
        obstacle_force = next(
            (force for force in self.forces if isinstance(force, forces.ObstacleForce)),
            None,
        )
        if obstacle_force is not None:
            return obstacle_force.law_metadata()
        return obstacle_force_law_metadata(
            getattr(self.config.obstacle_force_config, "law_version", None),
            site="fast_pysf",
            geometry_convention="map_line_endpoints_orthogonal_vector",
            radius_convention="threshold_plus_agent_radius_sigma",
            enabled=False,
            applied=False,
            resolution_mode=getattr(
                self.config.obstacle_force_config,
                "obstacle_force_law_resolution_mode",
                None,
            ),
            parameters=_obstacle_force_parameters(
                self.config,
                float(getattr(self.peds, "agent_radius", 0.0)),
            ),
        )

    @property
    def obstacles(self) -> list[np.ndarray]:
        """
        Returns the obstacles in the environment.

        Returns:
            List[Line]: The obstacles in the environment.
        """
        return self.env.obstacles

    @property
    def raw_obstacles(self) -> np.ndarray:
        """
        Returns the raw obstacles in the environment.

        Returns:
            List[Line]: The raw obstacles in the environment.
        """
        return self.env.obstacles_raw

    def get_obstacles(self) -> list[np.ndarray]:
        """
        Returns the obstacles in the environment.

        Returns:
            List[Line]: The obstacles in the environment.
        """
        return self.env.obstacles

    def get_raw_obstacles(self) -> np.ndarray:
        """
        Returns the raw obstacles in the environment.

        Returns:
            List[Line]: The raw obstacles in the environment.
        """
        return self.env.obstacles_raw

    def _step_once(self) -> None:
        """
        Performs a single step in the simulation.
        """
        forces = _sum_forces_explicitly(self.forces, self.peds)
        segments = _wall_contact_segments(self.config, self.forces)
        if segments is None:
            self.peds.step(forces)
        else:
            self.peds.step(forces, contact_segments=segments)
        for behavior in self.behaviors:
            behavior.step()

    def step(self, n: int = 1) -> None:
        """
        Performs n steps in the simulation.

        Args:
            n (int, optional): The number of steps to perform. Defaults to 1.
        """
        for _ in range(n):
            self._step_once()
            self.on_step(self.t, self.current_state)
            self.t += 1


class Simulator:
    """Lightweight simulator wrapper for stepping pedestrian dynamics."""

    def __init__(
        self,
        state: np.ndarray,
        groups: list[list[int]] | None = None,
        obstacles: list[Line2D] | None = None,
        config: SimulatorConfig | None = None,
        make_forces: ForceFactory = make_forces,
        on_step: Callable[[int, SimState], None] = lambda t, s: None,
        *,
        obstacle_group_sizes: tuple[int, ...] | None = None,
    ):
        """Initialize the simulator with an initial state.

        Args:
            state: Raw pedestrian state array.
            groups: Optional group membership lists.
            obstacles: Optional list of obstacle line segments.
            config: Simulator configuration.
            make_forces: Factory to build force components.
            on_step: Optional callback executed after each step.
            obstacle_group_sizes: Consecutive edges per polygon or physical border.
                If omitted, each supplied segment is an independent border.
        """
        if config is None:
            config = SimulatorConfig()
        self.config = config
        self.on_step = on_step
        resolution = self.config.scene_config.resolution
        self.env = EnvState(obstacles or [], resolution, obstacle_group_sizes)
        self.peds: PedState = PedState(state, groups or [], self.config.scene_config)
        self.forces = make_forces(self, self.config)
        self.t = 0

    def compute_forces(self):
        """Compute the combined force for the current simulation state.

        Returns:
            np.ndarray: Combined force array for all pedestrians.
        """
        return _sum_forces_explicitly(self.forces, self.peds)

    def compute_force_components(self) -> ForceComputationResult:
        """Evaluate the registered forces once and retain their exact aggregate.

        This diagnostic path is opt-in.  ``compute_forces`` keeps its historical
        implementation and return semantics for callers that do not request
        privileged force provenance.

        Returns:
            The ordered force components and exact aggregate.
        """
        return compute_force_components(self.forces, self.peds)

    def obstacle_force_law_metadata(self) -> dict[str, object]:
        """Return the configured fast-pysf obstacle-law metadata."""
        obstacle_force = next(
            (force for force in self.forces if isinstance(force, forces.ObstacleForce)),
            None,
        )
        if obstacle_force is not None:
            return obstacle_force.law_metadata()
        return obstacle_force_law_metadata(
            getattr(self.config.obstacle_force_config, "law_version", None),
            site="fast_pysf",
            geometry_convention="map_line_endpoints_orthogonal_vector",
            radius_convention="threshold_plus_agent_radius_sigma",
            enabled=False,
            applied=False,
            resolution_mode=getattr(
                self.config.obstacle_force_config,
                "obstacle_force_law_resolution_mode",
                None,
            ),
            parameters=_obstacle_force_parameters(
                self.config,
                float(getattr(self.peds, "agent_radius", 0.0)),
            ),
        )

    @property
    def current_state(self) -> SimState:
        """Return the current state and groupings.

        Returns:
            SimState: Tuple of raw pedestrian state and group lists.
        """
        return self.peds.state, self.peds.groups

    def get_states(self):
        """Return the current pedestrian states.

        Returns:
            tuple[np.ndarray, list[list[int]]]: Raw states and groupings.
        """
        warn(
            "For performance reasons This function does not retrieve the whole \
              state history (it used to facilitate video recordings). \
              Please use the on_step callback for recording purposes instead!",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.peds.get_states()

    def get_length(self):
        """Get the number of recorded states.

        Returns:
            int: Number of recorded state entries.
        """
        return len(self.get_states()[0])

    def get_obstacles(self) -> list[np.ndarray]:
        """Return obstacle line segments as numpy arrays.

        Returns:
            list[np.ndarray]: Obstacle line segments.
        """
        return self.env.obstacles

    def get_raw_obstacles(self) -> np.ndarray:
        """Return the raw obstacle array with orthogonal vectors.

        Returns:
            np.ndarray: Obstacle array of shape (n, 6).
        """
        return self.env.obstacles_raw

    def advance_pedestrians(
        self,
        force: np.ndarray,
        groups: list[list[int]] | None = None,
        *,
        capture_diagnostics: bool = False,
    ) -> None:
        """Integrate a supplied force with the configured static contact rule."""
        segments = _wall_contact_segments(self.config, self.forces)
        if segments is not None:
            self.peds.step(
                force, groups, capture_diagnostics=capture_diagnostics, contact_segments=segments
            )
        elif capture_diagnostics:
            self.peds.step(force, groups, capture_diagnostics=True)
        elif groups is not None:
            self.peds.step(force, groups)
        else:
            self.peds.step(force)

    def step_once(self) -> None:
        """Integrate the current forces for one step."""
        self.advance_pedestrians(self.compute_forces())

    def step(self, n: int = 1) -> None:
        """Step n time"""
        for _ in range(n):
            self.step_once()
            self.on_step(self.t, self.current_state)
            self.t += 1
