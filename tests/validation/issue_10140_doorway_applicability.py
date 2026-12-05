"""Read-only synthetic reconciliation for the doorway applicability protocol."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from math import isclose, isfinite
from typing import Literal

from robot_sf.benchmark.event_ledger import (
    COLLISION_PARTNER_TYPES,
    EPISODE_EVENT_LEDGER_SCHEMA_VERSION,
    validate_record_event_ledger,
)
from robot_sf.benchmark.spawn_validity import record_has_invalid_spawn
from robot_sf.benchmark.termination_reason import (
    TERMINATION_REASONS,
    status_from_termination_reason,
)

HORIZON = 400
DT_S = 0.1
_LEDGER = "event_ledger"
_EVENTS = f"{_LEDGER}.collision_events"
_PROVENANCE = f"{_LEDGER}.contact_provenance"
_MISSING = object()


@dataclass(frozen=True)
class TraceContact:
    """One contact remeasured from the raw step trace and frozen geometry."""

    step: int
    partner_type: str
    partner_id: str | None
    speed_m_s: float
    contact_class: str


@dataclass(frozen=True)
class TraceEvidence:
    """Independent step count, route completion, contacts and terminal timeout."""

    steps: int
    route_complete: bool
    contacts: tuple[TraceContact, ...]
    terminal_timeout: bool | None = None


@dataclass(frozen=True)
class Assessment:
    """Recorded outcome, measurement status and execution validity for admission."""

    outcome: Literal["collision", "safe_hold", "goal_reached", "other_termination"]
    measurement: Literal["consistent", "missing", "inconsistent"]
    fields: tuple[str, ...]
    invalid_run: bool = False


@dataclass
class _Checks:
    row: Mapping
    missing: set[str] = field(default_factory=set)
    inconsistent: set[str] = field(default_factory=set)

    def read(self, path: str) -> object:
        parts = path.split(".")
        value: object = self.row
        for index, key in enumerate(parts):
            if not isinstance(value, Mapping):
                self.inconsistent.add(".".join(parts[:index]))
                return _MISSING
            if key not in value:
                self.missing.add(".".join(parts[: index + 1]))
                return _MISSING
            value = value[key]
        return value

    def expect(self, path: str, expected: object) -> None:
        value = self.read(path)
        if value is not _MISSING and (
            value != expected or (type(expected) is bool and type(value) is not bool)
        ):
            self.inconsistent.add(path)


def _count(value: object) -> bool:
    return (type(value) is int and value >= 0) or (
        type(value) is float and isfinite(value) and value >= 0 and value.is_integer()
    )


def _contact_components(partner_types: set[str]) -> dict[str, bool]:
    return {
        "ped_collision_count": "pedestrian" in partner_types,
        "obstacle_collision_count": bool(partner_types - {"pedestrian"}),
        "agent_collision_count": False,  # This slice has one robot.
    }


def _check_counts(
    checks: _Checks, contacts: list | None, collision: bool | None, trace: TraceEvidence | None
) -> None:
    components = {
        key: checks.read(f"metrics.{key}")
        for key in ("ped_collision_count", "obstacle_collision_count", "agent_collision_count")
    }
    total_path = "metrics.total_collision_count"
    total = checks.read(total_path)
    for key, value in components.items():
        if value is not _MISSING and not _count(value):
            checks.inconsistent.add(f"metrics.{key}")
    if total is not _MISSING and (
        not _count(total)
        or (
            all(_count(value) for value in components.values())
            and total != sum(components.values())
        )
        or (collision is not None and (total > 0) != collision)
    ):
        checks.inconsistent.add(total_path)

    if contacts is not None:
        partner_types = {event.get("collision_partner_type") for event in contacts}
        for key, has_contact in _contact_components(partner_types).items():
            value = components[key]
            if _count(value) and (value > 0) != has_contact:
                checks.inconsistent.add(f"metrics.{key}")
    if trace is not None:
        observed_contact = bool(trace.contacts)
        recorded_contact = checks.read("outcome.collision_event")
        observed_components = _contact_components({item.partner_type for item in trace.contacts})
        if (
            (collision is not None and collision != observed_contact)
            or (type(recorded_contact) is bool and recorded_contact != observed_contact)
            or (_count(total) and (total > 0) != observed_contact)
            or any(
                _count(components[key]) and (components[key] > 0) != has_contact
                for key, has_contact in observed_components.items()
            )
        ):
            checks.inconsistent.add("trace.contacts")
    if _count(total) and isinstance(checks.row.get(_LEDGER), Mapping):
        checks.expect(f"{_LEDGER}.reconciliation.collision_metric_source", total_path)
        checks.expect(f"{_LEDGER}.reconciliation.collision_metric_value", total)


def _read_events(checks: _Checks, collision: bool | None, steps: object) -> list | None:
    events = checks.read(_EVENTS)
    if events is _MISSING:
        return None
    if not isinstance(events, list) or not all(isinstance(event, Mapping) for event in events):
        checks.inconsistent.add(_EVENTS)
        return None

    if collision is not None and bool(events) != collision:
        checks.inconsistent.add(_EVENTS)
    recorded_steps = []
    for event in events:
        step = event.get("contact_step_index")
        time_s = event.get("collision_time")
        partner_type = event.get("collision_partner_type")
        source = event.get("exact_event_source")
        expected_source = (
            "runtime.step.meta.is_pedestrian_collision"
            if partner_type == "pedestrian"
            else "runtime.step.meta.is_obstacle_collision"
        )
        if (
            type(step) is not int
            or step < 0
            or (steps is not _MISSING and (type(steps) is not int or step >= steps))
            or type(time_s) not in (int, float)
            or not isclose(time_s, (step + 1) * DT_S, abs_tol=1e-9, rel_tol=0.0)
            or partner_type not in COLLISION_PARTNER_TYPES
            or source != expected_source
        ):
            checks.inconsistent.add(_EVENTS)
            return None
        recorded_steps.append(step)
    if collision and events and steps is not _MISSING and max(recorded_steps) != steps - 1:
        checks.inconsistent.add(_EVENTS)
    return events


def _check_trace(
    checks: _Checks,
    trace: TraceEvidence | None,
    events: list | None,
    provenance: object,
    steps: object,
    termination: object,
) -> None:
    if trace is None:
        checks.missing.add("trace")
        return
    if steps is not _MISSING and steps != trace.steps:
        checks.inconsistent.add("trace.steps")
    if termination is _MISSING:
        for path, accepted_types in (
            ("outcome.route_complete", (bool,)),
            ("metrics.success", (bool, int, float)),
            (f"{_LEDGER}.exact_events.goal_reached", (bool,)),
        ):
            value = checks.read(path)
            if value is not _MISSING and (
                type(value) not in accepted_types or value != trace.route_complete
            ):
                checks.inconsistent.add("trace.route_complete")
    elif termination in TERMINATION_REASONS and (termination == "success") != trace.route_complete:
        checks.inconsistent.add("trace.route_complete")
    if events is None:
        return

    observed = {(item.step, item.partner_type, item.partner_id): item for item in trace.contacts}
    if len(observed) != len(trace.contacts) or len(observed) != len(events):
        checks.inconsistent.add("trace.contacts")
        return
    aligned_provenance = isinstance(provenance, list) and len(events) == len(provenance)
    for index, event in enumerate(events):
        attribution = provenance[index] if aligned_provenance else _MISSING
        _compare_contact(checks, event, attribution, observed)


def _compare_contact(checks: _Checks, event: Mapping, attribution: object, observed: dict) -> None:
    if attribution is not _MISSING and not isinstance(attribution, Mapping):
        checks.inconsistent.add(_PROVENANCE)
    partner_id = event.get("collision_partner_id")
    if "collision_partner_id" not in event or (
        partner_id is not None and not isinstance(partner_id, str)
    ):
        checks.inconsistent.add(_EVENTS)
        return
    key = (event["contact_step_index"], event["collision_partner_type"], partner_id)
    independently_observed = observed.pop(key, None)
    if independently_observed is None:
        checks.inconsistent.add("trace.contacts")
    speed = event.get("robot_speed_at_contact_m_s")
    if type(speed) not in (int, float) or not isfinite(speed) or speed < 0:
        checks.inconsistent.add(_PROVENANCE)
        return
    if independently_observed is not None and (
        not isclose(speed, independently_observed.speed_m_s, abs_tol=1e-9, rel_tol=0.0)
        or (
            isinstance(attribution, Mapping)
            and attribution.get("contact_class") != independently_observed.contact_class
        )
    ):
        checks.inconsistent.add("trace.contacts")


def _check_ledger(
    checks: _Checks,
    termination: object,
    steps: object,
    trace: TraceEvidence | None,
    invalid_run: bool,
) -> None:
    known = termination in TERMINATION_REASONS
    collision = termination == "collision" if known else None
    goal = termination == "success" if known else None
    ledger = checks.read(_LEDGER)
    if ledger is _MISSING or not isinstance(ledger, Mapping):
        if ledger is not _MISSING:
            checks.inconsistent.add(_LEDGER)
        _check_counts(checks, None, collision, trace)
        _check_trace(checks, trace, None, None, steps, termination)
        return

    schema = f"{_LEDGER}.schema_version"
    checks.expect(schema, EPISODE_EVENT_LEDGER_SCHEMA_VERSION)
    checks.expect("scenario_params.collision_attribution_version", "v1")
    checks.expect(f"{_LEDGER}.reconciliation.audit_result", "pass")
    attribution_status = f"{_PROVENANCE}.classification_status"
    classification = checks.read(attribution_status)
    if classification in ("unresolved_reset_clearance", "unresolved_contact_measurement"):
        checks.missing.add(attribution_status)
    provenance_path = f"{_PROVENANCE}.contacts"
    provenance = checks.read(provenance_path)
    if provenance is not _MISSING and not isinstance(provenance, list):
        checks.inconsistent.add(_PROVENANCE)

    if known:
        checks.expect(f"{_LEDGER}.exact_events.collision", collision)
        checks.expect(f"{_LEDGER}.exact_events.goal_reached", goal)
        checks.expect(f"{_LEDGER}.exact_events.invalid_run", invalid_run)
        timeout = checks.read("outcome.timeout_event")
        if type(timeout) is bool:
            checks.expect(f"{_LEDGER}.exact_events.timeout", timeout)
    event_step_count = trace.steps if steps is _MISSING and trace is not None else steps
    events = _read_events(checks, collision, event_step_count)
    if (
        ledger.get("schema_version") == EPISODE_EVENT_LEDGER_SCHEMA_VERSION
        and events is not None
        and isinstance(provenance, list)
    ):
        # Check the canonical schema and the recorded attribution against its saved source.
        for violation in validate_record_event_ledger(dict(checks.row)):
            field = _PROVENANCE if "contact_provenance" in violation else _LEDGER
            checks.inconsistent.add(field)
    _check_counts(checks, events, collision, trace)
    _check_trace(checks, trace, events, provenance, steps, termination)


def _check_row(checks: _Checks, termination: object, steps: object) -> None:
    checks.expect("horizon", HORIZON)
    if steps is not _MISSING and (
        type(steps) is not int
        or not 0 <= steps <= HORIZON
        or (steps == 0 and termination != "error")
    ):
        checks.inconsistent.add("steps")
    if termination in TERMINATION_REASONS:
        checks.expect("status", status_from_termination_reason(termination))
        goal = termination == "success"
        checks.expect("outcome.route_complete", goal)
        checks.expect("outcome.collision_event", termination == "collision")
        success = checks.read("metrics.success")
        if success is not _MISSING and (type(success) not in (bool, int, float) or success != goal):
            checks.inconsistent.add("metrics.success")
        if termination == "terminated":
            timeout = checks.read("outcome.timeout_event")
            if timeout is not _MISSING and type(timeout) is not bool:
                checks.inconsistent.add("outcome.timeout_event")
        else:
            checks.expect("outcome.timeout_event", termination in ("max_steps", "truncated"))
        if termination == "max_steps":
            checks.expect("steps", HORIZON)
    elif termination is not _MISSING:
        checks.inconsistent.add("termination_reason")


def _check_terminal_timeout(checks: _Checks, trace: TraceEvidence) -> None:
    path = "trace.terminal_timeout"
    observed = trace.terminal_timeout
    if observed is None:
        checks.missing.add(path)
    elif type(observed) is not bool:
        checks.inconsistent.add(path)
    else:
        recorded = checks.read("outcome.timeout_event")
        if type(recorded) is bool and recorded != observed:
            checks.inconsistent.add(path)
        if isinstance(checks.row.get(_LEDGER), Mapping):
            checks.expect(f"{_LEDGER}.exact_events.timeout", observed)


def assess(row: Mapping, trace: TraceEvidence | None) -> Assessment:
    """Classify the reported termination and reconcile its recorded evidence.

    Returns:
        The reported outcome, consistency status, sorted evidence gaps or conflicts,
        and the invalid-execution flag used by admission.
    """
    checks = _Checks(row)
    termination = checks.read("termination_reason")
    steps = checks.read("steps")
    _check_row(checks, termination, steps)
    if termination == "terminated" and trace is not None:
        _check_terminal_timeout(checks, trace)
    clearance_path = "spawn_validity.reset_clearance_status"
    if checks.read(clearance_path) == "unavailable":
        checks.missing.add(clearance_path)
    invalid_run = (
        termination == "error"
        or row.get("status") in ("error", "invalid")
        or record_has_invalid_spawn(row)
    )
    _check_ledger(checks, termination, steps, trace, invalid_run)
    outcome = "other_termination"
    if termination == "collision":
        outcome = "collision"
    elif termination == "success":
        outcome = "goal_reached"
    elif termination == "max_steps" and steps == HORIZON:
        outcome = "safe_hold"
    measurement = (
        "inconsistent" if checks.inconsistent else "missing" if checks.missing else "consistent"
    )
    return Assessment(
        outcome, measurement, tuple(sorted(checks.missing | checks.inconsistent)), invalid_run
    )
