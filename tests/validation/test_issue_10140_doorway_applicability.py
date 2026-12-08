"""Headless positive and negative controls for the doorway measurement protocol."""

from __future__ import annotations

from dataclasses import replace

import pytest

from robot_sf.benchmark.event_ledger import build_event_ledger
from robot_sf.benchmark.spawn_validity import build_spawn_validity
from tests.validation.issue_10140_doorway_applicability import (
    Assessment,
    TraceContact,
    TraceEvidence,
    assess,
)


def episode(termination="max_steps", *, steps=400, partner=None):
    """Build a producer-shaped synthetic row with an independent trace projection."""
    collision = partner is not None
    goal = termination == "success"
    timeout = termination in {"max_steps", "truncated"}
    row = {
        "scenario_id": "francis2023_narrow_doorway",
        "seed": 4600,
        "algo": "synthetic",
        "status": {"success": "success", "collision": "collision"}.get(termination, "failure"),
        "steps": steps,
        "horizon": 400,
        "termination_reason": termination,
        "spawn_validity": {"reset_clearance_status": "available"},
        "scenario_params": {"collision_attribution_version": "v1"},
        "outcome": {"route_complete": goal, "collision_event": collision, "timeout_event": timeout},
        "metrics": {
            "success": float(goal),
            "ped_collision_count": float(partner == "pedestrian"),
            "obstacle_collision_count": float(
                partner in {"static_geometry", "boundary", "goal_artifact"}
            ),
            "agent_collision_count": 0.0,
            "total_collision_count": float(collision),
        },
    }
    events = []
    contacts = ()
    if collision:
        pedestrian = partner == "pedestrian"
        events.append(
            {
                "collision_partner_type": partner,
                "collision_partner_id": "0" if pedestrian else "obstacle:0",
                "collision_time": steps / 10,
                "relative_speed_at_contact": 0.4,
                "clearance_series_source": (
                    "runtime.step.pedestrian_positions"
                    if pedestrian
                    else "runtime.step.map.obstacles"
                ),
                "exact_event_source": (
                    "runtime.step.meta.is_pedestrian_collision"
                    if pedestrian
                    else "runtime.step.meta.is_obstacle_collision"
                ),
                "contact_step_index": steps - 1,
                "robot_speed_at_contact_m_s": 0.4,
            }
        )
        contact_class = "moving_robot_pedestrian_contact" if pedestrian else "geometry_contact"
        contacts = (
            TraceContact(
                steps - 1, partner, "0" if pedestrian else "obstacle:0", 0.4, contact_class
            ),
        )
    row["event_ledger"] = build_event_ledger(row, collision_events=events)
    return row, TraceEvidence(
        steps, goal, contacts, terminal_timeout=False if termination == "terminated" else None
    )


@pytest.mark.parametrize("partner", ["static_geometry", "pedestrian"])
def test_consistent_collision_remains_a_collision(partner):
    row, trace = episode("collision", steps=103, partner=partner)

    assert assess(row, trace) == Assessment("collision", "consistent", ())


@pytest.mark.parametrize(
    ("trace_changes", "measurement", "fields"),
    [
        ({}, "missing", ("steps",)),
        ({"partner_id": "obstacle:1"}, "inconsistent", ("steps", "trace.contacts")),
        ({"step": 101}, "inconsistent", ("steps", "trace.contacts")),
    ],
)
def test_missing_steps_preserve_collision_and_reconcile_typed_contacts(
    trace_changes, measurement, fields
):
    row, trace = episode("collision", steps=103, partner="static_geometry")
    del row["steps"]
    trace = replace(trace, contacts=(replace(trace.contacts[0], **trace_changes),))

    assert assess(row, trace) == Assessment("collision", measurement, fields)


def test_malformed_steps_leave_collision_inconsistent():
    row, trace = episode("collision", steps=103, partner="static_geometry")
    row["steps"] = None

    result = assess(row, trace)

    assert (result.outcome, result.measurement) == ("collision", "inconsistent")
    assert "steps" in result.fields


def test_consistent_safe_hold_requires_h400():
    row, trace = episode()

    assert assess(row, trace) == Assessment("safe_hold", "consistent", ())


def test_consistent_route_completion_is_a_goal():
    row, trace = episode("success", steps=212)

    assert assess(row, trace) == Assessment("goal_reached", "consistent", ())


@pytest.mark.parametrize(
    ("route_complete", "only_source"),
    [
        (True, None),
        (False, None),
        (False, "outcome"),
        (False, "metrics"),
        (False, "ledger"),
    ],
)
def test_missing_termination_reconciles_available_route_completion(route_complete, only_source):
    row, trace = episode("success", steps=212)
    del row["termination_reason"]
    if only_source is not None:
        if only_source != "outcome":
            del row["outcome"]["route_complete"]
        if only_source != "metrics":
            del row["metrics"]["success"]
        if only_source != "ledger":
            del row["event_ledger"]["exact_events"]["goal_reached"]

    result = assess(row, replace(trace, route_complete=route_complete))

    assert result.outcome == "other_termination"
    assert result.measurement == ("missing" if route_complete else "inconsistent")
    assert "termination_reason" in result.fields
    assert ("trace.route_complete" in result.fields) is not route_complete


@pytest.mark.parametrize("termination", ["terminated", "truncated", "error"])
def test_non_horizon_termination_is_never_safe_hold(termination):
    row, trace = episode(termination, steps=120)

    assert assess(row, trace) == Assessment(
        "other_termination", "consistent", (), invalid_run=termination == "error"
    )


@pytest.mark.parametrize(
    ("reported_timeout", "terminal_timeout", "expected"),
    [
        (False, False, "consistent"),
        (True, True, "consistent"),
        (True, False, "inconsistent"),
        (False, True, "inconsistent"),
        (False, None, "missing"),
    ],
)
def test_terminated_row_reconciles_timeout_to_the_independent_terminal_step(
    reported_timeout, terminal_timeout, expected
):
    row, _ = episode("terminated", steps=120)
    row["outcome"]["timeout_event"] = reported_timeout
    row["event_ledger"] = build_event_ledger(row)
    trace = TraceEvidence(120, False, (), terminal_timeout=terminal_timeout)

    result = assess(row, trace)

    assert (result.outcome, result.measurement) == ("other_termination", expected)
    if expected == "consistent":
        assert result.fields == ()
    else:
        assert "trace.terminal_timeout" in result.fields


def test_premature_max_steps_contradicts_horizon():
    row, trace = episode(steps=120)

    assert assess(row, trace) == Assessment("other_termination", "inconsistent", ("steps",))


@pytest.mark.parametrize(
    ("path", "replacement", "reason"),
    [
        (("status",), "success", "status"),
        (("horizon",), 399, "horizon"),
        (("outcome", "route_complete"), True, "outcome.route_complete"),
        (("outcome", "timeout_event"), True, "outcome.timeout_event"),
        (("metrics", "success"), 1.0, "metrics.success"),
        (("metrics", "ped_collision_count"), 1.0, "metrics.ped_collision_count"),
        (("metrics", "obstacle_collision_count"), 0.0, "metrics.obstacle_collision_count"),
        (("metrics", "agent_collision_count"), 1.0, "metrics.agent_collision_count"),
        (("metrics", "total_collision_count"), 2.0, "metrics.total_collision_count"),
        (
            ("event_ledger", "exact_events", "collision"),
            False,
            "event_ledger.exact_events.collision",
        ),
        (
            ("event_ledger", "exact_events", "goal_reached"),
            True,
            "event_ledger.exact_events.goal_reached",
        ),
        (("event_ledger", "collision_events"), [], "event_ledger.collision_events"),
        (("event_ledger", "contact_provenance", "contacts"), [], "event_ledger.contact_provenance"),
    ],
)
def test_contradictions_do_not_erase_recorded_collision(path, replacement, reason):
    row, trace = episode("collision", steps=103, partner="static_geometry")
    parent = row
    for component in path[:-1]:
        parent = parent[component]
    parent[path[-1]] = replacement

    result = assess(row, trace)

    assert (result.outcome, result.measurement) == ("collision", "inconsistent")
    assert reason in result.fields


@pytest.mark.parametrize(
    "trace",
    [
        TraceEvidence(103, False, ()),
        TraceEvidence(
            103,
            False,
            (TraceContact(102, "static_geometry", "obstacle:0", 0.2, "geometry_contact"),),
        ),
        TraceEvidence(
            103,
            False,
            (TraceContact(102, "static_geometry", "obstacle:0", 0.4, "respawn_contact"),),
        ),
        TraceEvidence(
            103,
            False,
            (TraceContact(101, "static_geometry", "obstacle:0", 0.4, "geometry_contact"),),
        ),
        TraceEvidence(
            103,
            False,
            (TraceContact(102, "static_geometry", "obstacle:1", 0.4, "geometry_contact"),),
        ),
        TraceEvidence(
            103, False, (TraceContact(102, "boundary", "obstacle:0", 0.4, "geometry_contact"),)
        ),
    ],
)
def test_saved_ledger_needs_independent_attribution(trace):
    row, _ = episode("collision", steps=103, partner="static_geometry")

    assert assess(row, trace) == Assessment("collision", "inconsistent", ("trace.contacts",))


@pytest.mark.parametrize(
    ("trace_changes", "measurement", "trace_fields"),
    [
        pytest.param({}, "missing", (), id="matching"),
        pytest.param(
            {"partner_id": "obstacle:1"}, "inconsistent", ("trace.contacts",), id="partner-id"
        ),
        pytest.param({"step": 101}, "inconsistent", ("trace.contacts",), id="step"),
        pytest.param({"speed_m_s": 0.2}, "inconsistent", ("trace.contacts",), id="speed"),
        pytest.param(
            {"partner_type": "boundary"}, "inconsistent", ("trace.contacts",), id="partner-type"
        ),
    ],
)
def test_typed_contacts_reconcile_even_without_contact_provenance(
    trace_changes, measurement, trace_fields
):
    row, trace = episode("collision", steps=103, partner="static_geometry")
    del row["event_ledger"]["contact_provenance"]
    trace = replace(trace, contacts=(replace(trace.contacts[0], **trace_changes),))

    assert assess(row, trace) == Assessment(
        "collision", measurement, ("event_ledger.contact_provenance", *trace_fields)
    )


@pytest.mark.parametrize("missing", ["event_ledger", "metrics.total_collision_count", "trace"])
def test_missing_evidence_stays_visible(missing):
    row, trace = episode()
    if missing == "metrics.total_collision_count":
        del row["metrics"]["total_collision_count"]
    elif missing == "event_ledger":
        del row["event_ledger"]
    else:
        trace = None

    assert assess(row, trace) == Assessment("safe_hold", "missing", (missing,))


@pytest.mark.parametrize("missing", ["event_ledger", "event_ledger.contact_provenance"])
def test_observed_contact_conflicts_with_safe_hold_even_when_ledger_evidence_is_missing(missing):
    row, _ = episode()
    _, trace = episode("collision", partner="static_geometry")
    if missing == "event_ledger":
        del row["event_ledger"]
    else:
        del row["event_ledger"]["contact_provenance"]

    assert assess(row, trace) == Assessment(
        "safe_hold", "inconsistent", (missing, "trace.contacts")
    )


def test_observed_partner_conflicts_with_component_counts_even_when_ledger_is_missing():
    row, _ = episode("collision", steps=103, partner="static_geometry")
    _, trace = episode("collision", steps=103, partner="pedestrian")
    del row["event_ledger"]

    assert assess(row, trace) == Assessment(
        "collision", "inconsistent", ("event_ledger", "trace.contacts")
    )


def test_consistent_ledger_requires_available_reset_clearance():
    row, trace = episode()
    row["spawn_validity"]["reset_clearance_status"] = "unavailable"
    row["event_ledger"] = build_event_ledger(row)

    assert assess(row, trace) == Assessment(
        "safe_hold",
        "missing",
        (
            "event_ledger.contact_provenance.classification_status",
            "spawn_validity.reset_clearance_status",
        ),
    )


def test_unmeasured_reset_is_missing_evidence_and_invalid_execution():
    row, trace = episode()
    row["spawn_validity"] = build_spawn_validity(None, [])
    row["event_ledger"] = build_event_ledger(row)

    result = assess(row, trace)

    assert (result.outcome, result.measurement) == ("safe_hold", "missing")
    assert result.fields == ("spawn_validity.reset_clearance_status",)
    assert result.invalid_run is True


def test_measured_spawn_overlap_reconciles_but_is_invalid_execution():
    row, trace = episode()
    row["spawn_validity"] = build_spawn_validity({"overlap": True}, [])
    row["event_ledger"] = build_event_ledger(row)

    result = assess(row, trace)

    assert (result.outcome, result.measurement, result.fields) == ("safe_hold", "consistent", ())
    assert result.invalid_run is True


def test_stored_audit_failure_remains_a_conflict():
    row, trace = episode()
    row["event_ledger"]["reconciliation"]["audit_result"] = "fail"

    assert assess(row, trace) == Assessment(
        "safe_hold", "inconsistent", ("event_ledger.reconciliation.audit_result",)
    )


def test_malformed_flag_is_not_missing_evidence():
    row, trace = episode()
    row["outcome"]["collision_event"] = 0

    assert assess(row, trace) == Assessment(
        "safe_hold", "inconsistent", ("outcome.collision_event",)
    )


def test_known_contradiction_takes_precedence_over_missing_trace():
    row, _ = episode()
    row["status"] = "success"

    assert assess(row, None) == Assessment("safe_hold", "inconsistent", ("status", "trace"))
