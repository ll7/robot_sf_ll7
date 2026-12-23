"""Changes to one running episode, for counter-experiments only.

``simulation_config.interventions`` holds at most these five parts. An episode without the entry
never enters this module, and the entry is part of the recorded scenario.

* ``hold_outside``: the robot waits in front of a narrow passage until the people inside are out.
* ``person_waits_outside``: a person who comes toward the robot waits before a narrow passage
  until the robot is out of it.
* ``delay_release``: from one step on the robot gets a zero command for some seconds.
* ``clear_passing_side``: one person forgets the side on which they walk around a resting robot.
* ``decision_period_s``: the planner decides at this period although the simulation steps faster.

The planner is asked as usual while the robot is held, so its own state goes on. What acted is
written to ``algorithm_metadata.episode_interventions``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields
from math import dist, isfinite
from typing import Any

import numpy as np

from robot_sf.ped_npc.ped_behavior import SinglePedestrianBehavior
from robot_sf.planner.hybrid_rule_local_planner import braking_speed_limit


def _numbers(owner: object, *, positive: tuple[str, ...] = ()) -> None:
    """Refuse values that are not finite numbers, or not positive where that is needed."""
    for item in fields(owner):  # type: ignore[arg-type]
        value = getattr(owner, item.name)
        if isinstance(value, bool) or not isinstance(value, int | float) or not isfinite(value):
            raise ValueError(f"interventions: {item.name} must be a finite number")
        if value < 0 or (item.name in positive and value == 0):
            raise ValueError(f"interventions: {item.name} is too small")


def _steps(owner: object, *names: str) -> None:
    for name in names:
        if not isinstance(getattr(owner, name), int):
            raise ValueError(f"interventions: {name} must be a whole number")


@dataclass(frozen=True)
class HoldOutside:
    """Wait before a passage that runs along +x, for a robot that comes from smaller x.

    The hold covers every person who walks toward the robot from the passage or from behind it,
    from the first step on which they do so until their body has left the passage on the robot's
    side. Meanwhile the forward speed is limited so that braking with ``deceleration_m_s2``, after
    one more step at the commanded speed, stops the robot's front ``gap_m`` before the entry. The
    limit goes to zero without a jump, and the robot may turn as the planner asks. A robot whose
    front has reached the entry is no longer held.
    """

    entry_x_m: float
    exit_x_m: float
    gap_m: float
    deceleration_m_s2: float

    def __post_init__(self) -> None:
        """Check the passage."""
        _numbers(self, positive=("deceleration_m_s2",))
        if self.entry_x_m >= self.exit_x_m:
            raise ValueError("interventions: entry_x_m must lie before exit_x_m")

    def limit(self, env: Any, awaited: set[int], dt: float) -> float | None:
        """Return the forward speed limit in m/s, or None when the robot may drive freely.

        ``awaited`` holds the rows of the people the robot waits for and is updated.
        """
        simulator = env.simulator
        config = env.config if hasattr(env, "config") else env.env_config
        x, radius = float(simulator.robot_pos[0][0]), float(config.robot_config.radius)
        body = float(config.sim_config.ped_radius)
        places = np.asarray(simulator.ped_pos, dtype=float).reshape(-1, 2)[:, 0]
        speeds = np.asarray(simulator.ped_vel, dtype=float).reshape(-1, 2)[:, 0]
        for row, (place, speed) in enumerate(zip(places, speeds, strict=True)):
            if place + body <= self.entry_x_m:
                awaited.discard(row)
            elif speed < 0.0 or place - body < self.exit_x_m:
                awaited.add(row)
        if x + radius >= self.entry_x_m or not awaited:
            return None
        room = self.entry_x_m - self.gap_m - radius - x
        return braking_speed_limit(room, self.deceleration_m_s2, dt)


@dataclass(frozen=True)
class PersonWaitsOutside:
    """People give way at a passage that runs along +x, to a robot that comes from smaller x.

    It concerns people whose script leads from beyond the passage to before it. While a part of the
    robot is in the passage, such a person who has not entered walks to a place ``gap_m`` before
    their entry and ``aside_m`` beside their line, on the side of their start, and stands there. Once
    the robot is out and past this place, or back before the passage, they return to their line and
    go on; earlier they would step in front of it. Whoever is in first goes first: a person
    whose body has entered is left alone.
    """

    entry_x_m: float
    exit_x_m: float
    gap_m: float
    aside_m: float

    def __post_init__(self) -> None:
        """Check the passage."""
        _numbers(self)
        if self.entry_x_m >= self.exit_x_m:
            raise ValueError("interventions: entry_x_m must lie before exit_x_m")


class _PeopleGiveWay:
    """Carry out ``PersonWaitsOutside`` in the people's own script."""

    def __init__(self, part: PersonWaitsOutside, env: Any, acted: Any) -> None:
        """Take over the scripts of the people in ``env``; ``acted`` counts a changed step."""
        config = env.config if hasattr(env, "config") else env.env_config
        self._part, self._acted = part, acted
        self._robot = float(config.robot_config.radius)
        self._body = float(config.sim_config.ped_radius)
        self._state: dict[int, str] = {}
        self.step = 0
        behaviors = [
            b for b in env.simulator.peds_behaviors if isinstance(b, SinglePedestrianBehavior)
        ]
        if not any(self._concerns(r) for b in behaviors for r in b._runtimes):
            raise ValueError("person_waits_outside: nobody walks through the passage to the robot")
        for behavior in behaviors:
            behavior.script_override = self

    def _concerns(self, runtime: Any) -> bool:
        path = runtime.trajectory
        return bool(
            path
            and runtime.definition.start[0] - self._body >= self._part.exit_x_m
            and path[-1][0] < self._part.entry_x_m
        )

    def __call__(self, behavior: Any, runtime: Any) -> bool:
        """Return whether this person's script pauses in this step."""
        if not self._concerns(runtime) or self._state.get(runtime.ped_id) == "goes on":
            return False
        part, who = self._part, runtime.ped_id
        here = tuple(float(v) for v in behavior.states.pos_of(who))
        if here[0] - self._body < part.exit_x_m:
            self._state[who] = "goes on"
            return False
        robot_x = float(behavior.robot_pose_provider()[0][0][0])
        line = runtime.definition.start[1]
        place = part.exit_x_m + part.gap_m + self._body
        # Somebody who already gives way waits until the robot's back has passed them, too.
        until = place + self._body if who in self._state else part.exit_x_m
        robot_in = robot_x + self._robot > part.entry_x_m and robot_x - self._robot < until
        side = 1.0 if line >= runtime.trajectory[-1][1] else -1.0
        if robot_in:
            target = (place, line + side * part.aside_m)
            wanted = "waits" if dist(here, target) <= behavior.goal_proximity_threshold else "aside"
            if self._state.get(who) == "waits" or wanted == "waits":
                self._state[who] = "waits"
                behavior._hold_position(runtime)
            elif self._state.get(who) != "aside":
                self._state[who] = "aside"
                behavior.states.redirect(who, target)
        elif who not in self._state:
            return False
        elif abs(here[1] - line) <= behavior.goal_proximity_threshold:
            self._state[who] = "goes on"
            behavior.states.redirect(who, runtime.trajectory[runtime.waypoint_index])
            return False
        elif self._state[who] != "back":
            self._state[who] = "back"
            behavior.states.redirect(who, (place, line))
        self._acted("person_waits_outside", self.step)
        return True


@dataclass(frozen=True)
class DelayRelease:
    """Send a zero command from step ``step`` on for ``seconds``."""

    step: int
    seconds: float

    def __post_init__(self) -> None:
        """Check the time window."""
        _numbers(self, positive=("seconds",))
        _steps(self, "step")


@dataclass(frozen=True)
class ClearPassingSide:
    """Clear the remembered side of person ``pedestrian`` before steps ``first_step`` to ``last_step``."""

    pedestrian: int
    first_step: int
    last_step: int

    def __post_init__(self) -> None:
        """Check the person's row and the steps."""
        _numbers(self)
        _steps(self, "pedestrian", "first_step", "last_step")
        if self.first_step > self.last_step:
            raise ValueError("interventions: first_step must not come after last_step")


_PARTS = {
    "hold_outside": HoldOutside,
    "person_waits_outside": PersonWaitsOutside,
    "delay_release": DelayRelease,
    "clear_passing_side": ClearPassingSide,
}


def parse_interventions(raw: Any) -> dict[str, Any]:
    """Check the scenario entry.

    Returns:
        The parts by name.

    Raises:
        ValueError: For an unknown part, a missing or unknown field, or an impossible value.
    """
    if not isinstance(raw, Mapping) or not raw:
        raise ValueError("simulation_config.interventions must name at least one intervention")
    parts: dict[str, Any] = {}
    for name, values in raw.items():
        if name == "decision_period_s":
            if isinstance(values, bool) or not isinstance(values, int | float) or not values > 0:
                raise ValueError("interventions: decision_period_s must be positive")
            parts[name] = float(values)
        elif name in _PARTS and isinstance(values, Mapping):
            try:
                parts[name] = _PARTS[name](**values)
            except TypeError as error:
                raise ValueError(f"interventions: {name}: {error}") from error
        else:
            raise ValueError(f"simulation_config.interventions: unknown or empty part {name!r}")
    return parts


class EpisodeInterventions:
    """Apply the parts during one episode and count the steps on which each one acted."""

    def __init__(self, raw: Any, *, dt: float) -> None:
        """Resolve the parts for simulation steps of ``dt`` seconds."""
        self._parts = parse_interventions(raw)
        self._dt = float(dt)
        self._counts = dict.fromkeys(self._parts, 0)
        self._first: dict[str, int] = {}
        self._awaited: set[int] = set()
        self._people: _PeopleGiveWay | None = None
        self._command: Any = None
        self._every = 1
        period = self._parts.get("decision_period_s")
        if period is not None:
            self._every = round(period / self._dt)
            if self._every < 1 or abs(self._every * self._dt - period) > 1e-9:
                raise ValueError("interventions: decision_period_s must be a multiple of the step")

    def _acted(self, name: str, step: int) -> None:
        self._counts[name] += 1
        self._first.setdefault(name, step)

    def kept_command(self, step: int) -> Any | None:
        """Return the last command on steps between two decisions, otherwise None."""
        if step % self._every == 0:
            return None
        self._acted("decision_period_s", step)
        return self._command

    def observation(self, obs: Any) -> Any:
        """Return the observation with the time between two decisions as its time step."""
        if self._every == 1:
            return obs
        if not isinstance(obs, Mapping):
            raise TypeError("decision_period_s needs a mapping observation")
        period = self._every * self._dt
        if "sim_timestep" in obs:
            return {**obs, "sim_timestep": np.full_like(obs["sim_timestep"], period)}
        if isinstance(obs.get("sim"), Mapping) and "timestep" in obs["sim"]:
            sim = {**obs["sim"], "timestep": np.full_like(obs["sim"]["timestep"], period)}
            return {**obs, "sim": sim}
        return obs

    def apply(self, step: int, command: Any, env: Any) -> Any:
        """Change this step's planner command and the people's memory where a part asks for it.

        Returns:
            The planner's command, or the held one.
        """
        self._command = command
        self._clear_side(step, env)
        waits = self._parts.get("person_waits_outside")
        if waits is not None:
            if self._people is None:
                self._people = _PeopleGiveWay(waits, env, self._acted)
            self._people.step = step
        hold, delay = self._parts.get("hold_outside"), self._parts.get("delay_release")
        if hold is None and delay is None:
            return command
        if not isinstance(command, tuple | list | np.ndarray) or len(command) != 2:
            raise TypeError("a held robot needs (forward speed, turn rate) commands")
        speed, turn = float(command[0]), float(command[1])
        limit = None if hold is None else hold.limit(env, self._awaited, self._dt)
        if limit is not None and speed > limit:
            self._acted("hold_outside", step)
            speed = limit  # turning stays the planner's
        if delay is not None and 0 <= step - delay.step < round(delay.seconds / self._dt):
            self._acted("delay_release", step)
            speed, turn = 0.0, 0.0
        return (speed, turn)

    def _clear_side(self, step: int, env: Any) -> None:
        part = self._parts.get("clear_passing_side")
        if part is None or not part.first_step <= step <= part.last_step:
            return
        passing = env.simulator.pysf_sim.peds.resting_robot_passing
        if passing is None:
            raise ValueError("clear_passing_side needs people who walk around a resting robot")
        if part.pedestrian >= len(env.simulator.ped_pos):
            raise ValueError("clear_passing_side names a person who does not exist")
        if passing.forget_side(part.pedestrian):
            self._acted("clear_passing_side", step)

    def record(self) -> dict[str, Any]:
        """Return how many steps each part changed, and the first of them."""
        return {
            name: {"steps_changed": count, "first_step": self._first.get(name)}
            for name, count in self._counts.items()
        }


def interventions_for(scenario: Mapping[str, Any] | None, *, dt: float) -> Any | None:
    """Return the interventions a scenario asks for, or None."""
    settings = (scenario or {}).get("simulation_config") or {}
    raw = settings.get("interventions")
    return None if raw is None else EpisodeInterventions(raw, dt=dt)
