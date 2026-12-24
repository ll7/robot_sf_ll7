"""Changes to one running episode, for counter-experiments only.

``simulation_config.interventions`` holds these optional parts. An episode without the entry
never enters this module, and the entry is part of the recorded scenario.

* ``planter_stop``: brake before the planter until a single release decision.
* ``hold_outside``: the robot waits in front of a narrow passage until the people inside are out.
* ``robot_backs_out``: a robot that meets somebody inside is driven back out and waits there.
* ``person_waits_outside``: a person who comes toward the robot waits before a narrow passage
  until the robot has gone past.
* ``delay_release``: from one step on the robot gets a zero command for some seconds.
* ``clear_passing_side``: one person forgets the side on which they walk around a resting robot.
* ``decision_period_s``: the planner decides at this period although the simulation steps faster.

The planner is asked as usual while the robot is held, so its own state goes on. What acted is
written to ``algorithm_metadata.episode_interventions``.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, fields
from math import cos, dist, isfinite, pi, remainder, sin
from typing import Any, ClassVar

import numpy as np

from robot_sf.ped_npc.ped_behavior import SinglePedestrianBehavior
from robot_sf.planner.hybrid_rule_local_planner import braking_speed_limit
from robot_sf.robot.reverse_drive import bound_drive_settings, plant_reverse_binding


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
class RobotBacksOut:
    """Drive the robot back out of a passage along +x that it entered from smaller x.

    It acts when the robot's front is in the passage while a person ahead of it is in the passage or
    less than ``near_exit_m`` beyond it; with 0 it starts when a part of both is inside. The robot
    then drives back along ``line_y_m`` with at most ``speed_m_s`` until its front is ``gap_m``
    before the entry, and stands there until nobody is ahead in this stretch any more. Behind it, it
    stops for people with ``behind_m`` to spare, measured to where they are now. Every
    stop is planned with ``deceleration_m_s2`` for a drive that covers the mean of the speeds before
    and after each step.

    The planner keeps a robot without a backward gear and is asked as usual; its command is replaced.
    Only while a replaced step is carried out does the robot have the gear, see
    ``EpisodeInterventions.gear``.
    """

    entry_x_m: float
    exit_x_m: float
    line_y_m: float
    near_exit_m: float
    gap_m: float
    behind_m: float
    speed_m_s: float
    deceleration_m_s2: float

    def __post_init__(self) -> None:
        """Check the passage and the speed."""
        _numbers(self, positive=("speed_m_s", "deceleration_m_s2"))
        if self.entry_x_m >= self.exit_x_m:
            raise ValueError("interventions: entry_x_m must lie before exit_x_m")

    def command(self, env: Any, active: bool, dt: float) -> tuple[float, float] | None:
        """Return this step's command, or None when the planner's own command holds.

        ``active`` says whether the part already replaced the last command.
        """
        simulator = env.simulator
        config = env.config if hasattr(env, "config") else env.env_config
        (x, y), heading = simulator.robots[0].pose
        now = float(simulator.robots[0].current_speed[0])
        radius, body = float(config.robot_config.radius), float(config.sim_config.ped_radius)
        people = np.asarray(simulator.ped_pos, dtype=float).reshape(-1, 2)
        near_line = np.abs(people[:, 1] - self.line_y_m) < self._half_width
        ahead = bool(
            np.any(
                near_line
                & (people[:, 0] > max(x, self.entry_x_m - body))
                & (people[:, 0] - body < self.exit_x_m + self.near_exit_m)
            )
        )
        place = self.entry_x_m - self.gap_m - radius
        if not active:
            if not ahead or not self.entry_x_m - radius < x < self.exit_x_m:
                return None
        elif not ahead and x <= place + 0.05 and abs(now) < 1e-6:
            return None
        if x - place <= 1e-3:
            return 0.0, 0.0
        room = x - place
        for px, py in people:
            if px < x and abs(py - y) < radius + body + self.behind_m:
                room = min(room, x - px - radius - body - self.behind_m)
        # This step covers half of the present speed and half of the next one; the last, incomplete
        # step of the braking covers up to a dt^2 / 8 more than the formula.
        room -= max(0.0, -now) * dt / 2 + self.deceleration_m_s2 * dt**2 / 8
        speed = min(self.speed_m_s, braking_speed_limit(room, self.deceleration_m_s2, dt / 2))
        heading = remainder(heading, 2.0 * pi)
        wanted = max(-0.3, min(0.3, 0.8 * (y - self.line_y_m)))
        return -speed, max(-1.0, min(1.0, 2.0 * (wanted - heading)))

    #: People farther beside the line than this do not come through the passage, in metres.
    _half_width: ClassVar[float] = 1.5


@dataclass(frozen=True)
class PersonWaitsOutside:
    """People give way at a passage that runs along +x, to a robot that comes from smaller x.

    It concerns people whose script leads from beyond the passage to before it. While a part of the
    robot is in the passage, such a person who has not entered walks to a place ``gap_m`` before
    their entry and ``aside_m`` beside their line, on the side of their start, and waits there until
    the robot has gone past, or is back before the passage. Then they return to their line and go on.
    This is longer than until the robot is out, and it favors the robot: a person who returned at
    once would step in front of it. ``extra_wait_s`` records the time between the two moments.
    Whoever is in first goes first: a person whose body has entered is left alone.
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
        self.extra_steps = 0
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
            self.extra_steps += robot_x - self._robot >= part.exit_x_m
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


@dataclass(frozen=True)
class PlanterStop:
    """Hold the front short of x=9 on the planter map. Release only once."""

    rule: str
    gap_m: float

    def __post_init__(self) -> None:
        """Refuse other rules and places."""
        if self.rule not in ("clock", "edge", "path") or self.gap_m not in (2.25, 0.75):
            raise ValueError("planter_stop: unknown rule or place")

    def decide(
        self, env: Any, step: int, dt: float, obs: Mapping[str, Any]
    ) -> tuple[float | None, dict[str, Any]]:
        """Return a speed cap or the evidence for lifting it before this command."""
        config = env.config if hasattr(env, "config") else env.env_config
        radius = float(config.robot_config.radius)
        x, y = map(float, env.simulator.robot_pos[0])
        now = round(step * dt, 9)
        check: dict[str, Any] = {"step": step, "time_s": now, "reason": self.rule}
        clear = now >= 7.0
        if self.rule != "clock":
            people = obs.get("pedestrians", obs)
            prefix = "" if "pedestrians" in obs else "pedestrians_"
            count = np.asarray(people.get(prefix + "count", [0])).item()
            sensors = getattr(getattr(env, "state", None), "sensors", None)
            live = getattr(sensors, "current_pedestrian_visibility", None)
            check["visible"] = count == 1 and (live is None or tuple(live) == (True,))
            if not check["visible"]:
                return braking_speed_limit(9.0 - self.gap_m - radius - x, 1.5, dt), check
            px, py = map(float, np.asarray(people[prefix + "positions"]).reshape(-1, 2)[0])
            vx, vy = map(float, np.asarray(people[prefix + "velocities"]).reshape(-1, 2)[0])
            # SocNav supplies map positions but rotates velocities by minus heading.
            heading = float(
                np.asarray(
                    obs["robot"]["heading"] if "robot" in obs else obs["robot_heading"]
                ).item()
            )
            vx, vy = cos(heading) * vx - sin(heading) * vy, sin(heading) * vx + cos(heading) * vy
            body = float(config.sim_config.ped_radius)
            if not all(map(isfinite, (px, py, vx, vy, x, y, radius, body))):
                raise ValueError("planter_stop requires finite observations")
            check.update(position_m=[float(px), float(py)], velocity_m_s=[float(vx), float(vy)])
            if self.rule == "edge":
                margin = 9.0 - px - body
                clear = margin >= -1e-9
            else:
                # The intervening segment matters even when both ends are clear.
                from shapely import LineString, Point  # noqa: PLC0415

                route = LineString([(x, y), (8.6, 6.0), (14.2, 6.0), (16.0, 6.0)])
                walk = LineString([(px, py), (px + vx, py + vy)]) if vx or vy else Point(px, py)
                margin = route.distance(walk) - radius - body
                clear = margin > 1e-9
            check["clearance_m"] = float(margin)
        if clear:
            return None, check
        return braking_speed_limit(9.0 - self.gap_m - radius - x, 1.5, dt), check


_PARTS = {
    "planter_stop": PlanterStop,
    "hold_outside": HoldOutside,
    "robot_backs_out": RobotBacksOut,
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
    if "planter_stop" in parts and len(parts) > 1:
        raise ValueError("interventions: planter_stop stands alone")
    if "robot_backs_out" in parts and len(parts) > 1:
        raise ValueError("interventions: robot_backs_out replaces commands and stands alone")
    if "person_waits_outside" in parts and len(parts) > 1:
        raise ValueError("interventions: person_waits_outside stands alone")
    return parts


class EpisodeInterventions:
    """Apply the parts during one episode and count the steps on which each one acted."""

    def __init__(self, raw: Any, *, dt: float) -> None:
        """Resolve the parts for simulation steps of ``dt`` seconds."""
        self._parts = parse_interventions(raw)
        self._dt = float(dt)
        self._obs: Mapping[str, Any] = {}
        self._release: dict[str, Any] | None = None
        self._observations: list[dict[str, Any]] = []
        self._last_held: dict[str, Any] | None = None
        self._counts = dict.fromkeys(self._parts, 0)
        self._first: dict[str, int] = {}
        self._awaited: set[int] = set()
        self._people: _PeopleGiveWay | None = None
        self._backs_out = False
        self._backed_out: list[list[int]] = []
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
        if "planter_stop" in self._parts:
            self._obs = obs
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

    def apply(self, step: int, command: Any, env: Any) -> Any:  # noqa: C901 - isolated intervention branches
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
        out = self._parts.get("robot_backs_out")
        if out is not None:
            replaced = out.command(env, self._backs_out, self._dt)
            self._backs_out = replaced is not None
            if replaced is not None:
                self._acted("robot_backs_out", step)
                if self._backed_out and self._backed_out[-1][1] == step - 1:
                    self._backed_out[-1][1] = step
                else:
                    self._backed_out.append([step, step])
                return replaced
        if "planter_stop" in self._parts:
            return self._planter_command(step, command, env)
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

    def _planter_command(self, step: int, command: Any, env: Any) -> Any:
        if self._release is not None:
            return command
        planter = self._parts["planter_stop"]
        limit, check = planter.decide(env, step, self._dt, self._obs)
        self._observations.append(check)
        if limit is None:
            self._release = check
        else:
            self._last_held = check
            if command[0] > limit:
                self._acted("planter_stop", step)
                return limit, command[1]
        return command

    @contextmanager
    def gear(self, env: Any) -> Iterator[None]:
        """Give the robot its backward gear while a step of ``robot_backs_out`` is carried out.

        The planner decides outside this block and never sees the gear.
        """
        part = self._parts.get("robot_backs_out")
        if part is None or not self._backs_out:
            yield
            return
        drive = bound_drive_settings(env)
        before = drive.limited_reverse, drive.max_reverse_speed
        drive.limited_reverse, drive.max_reverse_speed = True, part.speed_m_s
        try:
            with plant_reverse_binding(drive):
                yield
        finally:
            drive.limited_reverse, drive.max_reverse_speed = before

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
        """Return how many steps each part changed, and the first of them.

        ``robot_backs_out`` names all its steps, as first and last step of each stretch, because only
        there the robot may move backward. ``person_waits_outside`` adds the time for which people
        waited although the robot was already out.
        """
        record: dict[str, Any] = {
            name: {"steps_changed": count, "first_step": self._first.get(name)}
            for name, count in self._counts.items()
        }
        if "planter_stop" in record:
            record["planter_stop"].update(
                release=self._release, last_held=self._last_held, observations=self._observations
            )
        if "robot_backs_out" in record:
            record["robot_backs_out"]["changed_steps"] = self._backed_out
        if "person_waits_outside" in record:
            extra = 0 if self._people is None else self._people.extra_steps
            record["person_waits_outside"]["extra_wait_s"] = round(extra * self._dt, 9)
        return record


def interventions_for(scenario: Mapping[str, Any] | None, *, dt: float) -> Any | None:
    """Return the interventions a scenario asks for, or None."""
    settings = (scenario or {}).get("simulation_config") or {}
    raw = settings.get("interventions")
    return None if raw is None else EpisodeInterventions(raw, dt=dt)
