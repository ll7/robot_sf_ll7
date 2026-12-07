"""Versioned scenario certification for benchmark-facing scenario manifests."""

from __future__ import annotations

import hashlib
import json
import math
import os
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from itertools import pairwise
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import yaml
from shapely.errors import GEOSException
from shapely.geometry import GeometryCollection, LineString, Point, Polygon, box
from shapely.ops import unary_union

from robot_sf.gym_env.unified_config import RobotSimulationConfig
from robot_sf.nav.map_config import MapDefinitionPool
from robot_sf.nav.occupancy import ContinuousOccupancy
from robot_sf.planner.classic_global_planner import (
    ClassicGlobalPlanner,
    ClassicPlannerConfig,
    PlanningError,
)
from robot_sf.robot.bicycle_drive import BicycleDriveSettings
from robot_sf.robot.differential_drive import DifferentialDriveSettings
from robot_sf.robot.holonomic_drive import HolonomicDriveSettings
from robot_sf.scenario_certification.footprint_path import find_footprint_path
from robot_sf.scenario_certification.input_identity import (
    runtime_input_records_match,
    scenario_input_identity,
    scenario_manifest_records_match,
)
from robot_sf.training import scenario_loader
from robot_sf.training.scenario_loader import build_robot_config_from_scenario, load_scenarios

if TYPE_CHECKING:
    from robot_sf.common.types import Vec2D
    from robot_sf.nav.global_route import GlobalRoute
    from robot_sf.nav.map_config import MapDefinition, SinglePedestrianDefinition

CERT_SCHEMA_VERSION = "scenario_cert.v1"
ACTOR_SOURCE_CENSUS_SCHEMA = "scenario_actor_source_census.v1"

VALID = "valid"
INVALID = "invalid"
GEOMETRICALLY_INFEASIBLE = "geometrically_infeasible"
KINODYNAMICALLY_INFEASIBLE = "kinodynamically_infeasible"
DYNAMICALLY_OVERCONSTRAINED = "dynamically_overconstrained"
KNIFE_EDGE = "knife_edge"
HARD_BUT_SOLVABLE = "hard_but_solvable"

EXCLUDED_STATUSES = {
    INVALID,
    GEOMETRICALLY_INFEASIBLE,
    KINODYNAMICALLY_INFEASIBLE,
    DYNAMICALLY_OVERCONSTRAINED,
}

_STATUS_SEVERITY = {
    INVALID: 60,
    GEOMETRICALLY_INFEASIBLE: 50,
    KINODYNAMICALLY_INFEASIBLE: 40,
    DYNAMICALLY_OVERCONSTRAINED: 30,
    KNIFE_EDGE: 20,
    HARD_BUT_SOLVABLE: 10,
    VALID: 0,
}


@dataclass(frozen=True)
class CertificationSettings:
    """Tunable thresholds for ``scenario_cert.v1`` classification."""

    planner_cells_per_meter: float = 2.0
    knife_edge_clearance_margin_m: float = 0.15
    hard_clearance_margin_m: float = 0.35
    hard_path_length_ratio: float = 1.5
    knife_edge_path_length_ratio: float = 2.5
    hard_turn_count: int = 3


@dataclass(frozen=True)
class RouteCertificate:
    """Certificate evidence for one applicable robot route."""

    route_id: str
    spawn_id: int
    goal_id: int
    classification: str
    benchmark_eligibility: str
    reasons: list[str]
    checks: dict[str, Any]
    evidence: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ScenarioCertificate:
    """Machine-readable scenario certificate for benchmark inclusion decisions."""

    schema_version: str
    scenario_id: str
    source: str
    classification: str
    benchmark_eligibility: str
    reasons: list[str]
    checks: dict[str, Any]
    route_certificates: list[RouteCertificate]
    evidence: dict[str, Any] = field(default_factory=dict)


def certify_scenario_file(
    scenario_path: Path,
    *,
    scenario_id: str | None = None,
    settings: CertificationSettings | None = None,
    runtime_input_records: list[dict[str, str]] | None = None,
) -> list[ScenarioCertificate]:
    """Certify all scenarios, or one selected scenario, from a scenario manifest.

    Returns:
        List of certificates in manifest order, or a single selected certificate. Each
        file-produced certificate carries optional producer-owned source and effective-input
        digests in its open ``evidence`` object. The digests are marked stable only when the
        loaded manifest closure and parser-consumed map/route snapshots match. When
        ``runtime_input_records`` is supplied, it also receives those parser-consumed snapshots.
        The optional evidence keys do not change the ``scenario_cert.v1`` schema version.
    """

    scenarios = load_scenarios(scenario_path)
    selected = [
        scenario
        for scenario in scenarios
        if scenario_id is None or _scenario_id(scenario).lower() == scenario_id.lower()
    ]
    if scenario_id is not None and not selected:
        raise ValueError(f"Scenario id '{scenario_id}' not found in {scenario_path}")
    certificates = []
    for scenario in selected:
        consumed_runtime_inputs: list[dict[str, str]] = []
        certificate = certify_scenario(
            scenario,
            scenario_path=scenario_path,
            settings=settings,
            runtime_input_records=consumed_runtime_inputs,
        )
        certificate = _bind_file_certificate_input_identity(
            certificate,
            scenario,
            scenario_path=scenario_path,
            consumed_runtime_inputs=consumed_runtime_inputs,
        )
        if runtime_input_records is not None:
            runtime_input_records.extend(consumed_runtime_inputs)
        certificates.append(certificate)
    return certificates


def _bind_file_certificate_input_identity(
    certificate: ScenarioCertificate,
    scenario: Mapping[str, Any],
    *,
    scenario_path: Path,
    consumed_runtime_inputs: list[dict[str, str]],
) -> ScenarioCertificate:
    """Attach producer-time source/input identities to a file-generated certificate.

    Returns:
        Certificate with optional v1 evidence fields bound to the manifest closure and the
        exact map/route snapshots consumed by the certifier. A missing or inconsistent input
        identity is recorded as unstable, so legacy fail-closed consumers retain the case.
    """
    scenario_id = _scenario_id(scenario)
    identity = scenario_input_identity(scenario_path, scenario_id=scenario_id)
    manifest_matches = identity.get("status") == "available" and scenario_manifest_records_match(
        identity, scenario
    )
    consumed_inputs_match = manifest_matches and runtime_input_records_match(
        identity,
        consumed_runtime_inputs,
        scenario_id=scenario_id,
    )
    stable = bool(consumed_inputs_match)
    if identity.get("status") != "available":
        failure_reason = identity.get("reason_code") or "scenario_input_identity_unavailable"
    elif not manifest_matches:
        failure_reason = "scenario_manifest_parse_identity_mismatch"
    elif not consumed_inputs_match:
        failure_reason = "scenario_runtime_input_snapshots_mismatch"
    else:
        failure_reason = None

    evidence = {
        **certificate.evidence,
        "source_artifact_sha256": identity.get("source_artifact_sha256"),
        "effective_input_sha256": identity.get("effective_input_sha256"),
        "effective_input_identity_stable": stable,
        "runtime_input_identity_stable": stable,
        "runtime_input_identity_failure_reason": failure_reason,
    }
    return replace(certificate, evidence=evidence)


def certify_scenario(
    scenario: Mapping[str, Any],
    *,
    scenario_path: Path,
    settings: CertificationSettings | None = None,
    runtime_input_records: list[dict[str, str]] | None = None,
) -> ScenarioCertificate:
    """Build a ``scenario_cert.v1`` certificate from a scenario-loader entry.

    Returns:
        Scenario certificate with fail-closed classification and evidence. When
        ``runtime_input_records`` is supplied, it receives the parser-consumed external
        map and route-override snapshots without changing the ``scenario_cert.v1`` payload.
    """

    cert_settings = settings or CertificationSettings()
    sid = _scenario_id(scenario)
    map_id_binding, map_id_binding_error = _capture_map_id_input_binding(
        scenario, scenario_path=scenario_path
    )
    try:
        if runtime_input_records is None:
            config = build_robot_config_from_scenario(scenario, scenario_path=scenario_path)
        else:
            config = build_robot_config_from_scenario(
                scenario,
                scenario_path=scenario_path,
                runtime_input_records=runtime_input_records,
            )
    except Exception as exc:  # noqa: BLE001 - certificate must fail closed on loader errors.
        return _invalid_scenario_certificate(
            scenario,
            scenario_id=sid,
            source=scenario_path.as_posix(),
            reason=f"scenario_loader_error: {exc}",
            scenario_path=scenario_path,
            map_id_input_binding=(
                map_id_binding
                if map_id_binding_error is None
                else _unknown_map_id_input_binding(map_id_binding_error)
            ),
        )

    if scenario.get("map_id") is not None:
        after_binding, after_error = _capture_map_id_input_binding(
            scenario, scenario_path=scenario_path
        )
        if (
            map_id_binding_error is not None
            or after_error is not None
            or map_id_binding is None
            or after_binding != map_id_binding
        ):
            map_id_binding = _unknown_map_id_input_binding(
                map_id_binding_error
                or after_error
                or "scenario_map_id_input_changed_during_certification"
            )

    map_defs = list(config.map_pool.map_defs.items())
    if not map_defs:
        return _invalid_scenario_certificate(
            scenario,
            scenario_id=sid,
            source=scenario_path.as_posix(),
            reason="map_pool_empty",
            scenario_path=scenario_path,
            map_id_input_binding=map_id_binding,
        )

    route_certs: list[RouteCertificate] = []
    for map_name, map_def in map_defs:
        route_certs.extend(
            _certify_routes_for_map(
                map_def,
                scenario=scenario,
                map_name=map_name,
                config=config,
                settings=cert_settings,
            )
        )

    if not route_certs:
        return _invalid_scenario_certificate(
            scenario,
            scenario_id=sid,
            source=scenario_path.as_posix(),
            reason="no_applicable_robot_routes",
            scenario_path=scenario_path,
            map_id_input_binding=map_id_binding,
        )
    certificate = _aggregate_scenario_certificate(
        scenario,
        scenario_id=sid,
        source=scenario_path.as_posix(),
        route_certs=route_certs,
        settings=cert_settings,
        scenario_path=scenario_path,
        map_id_input_binding=map_id_binding,
    )
    return replace(
        certificate,
        evidence={
            **certificate.evidence,
            "actor_source_census": scenario_actor_source_census(config),
        },
    )


def certify_map_definition(
    map_def: MapDefinition,
    *,
    scenario: Mapping[str, Any] | None = None,
    source: str = "programmatic",
    robot_config: DifferentialDriveSettings
    | BicycleDriveSettings
    | HolonomicDriveSettings
    | None = None,
    sim_config: Any | None = None,
    settings: CertificationSettings | None = None,
) -> ScenarioCertificate:
    """Certify a programmatic map definition without loading a YAML scenario.

    Returns:
        Scenario certificate for the supplied map definition and optional scenario payload.
    """

    scenario_payload = scenario or {"name": "programmatic"}
    config = RobotSimulationConfig(map_pool=MapDefinitionPool(map_defs={"programmatic": map_def}))
    if robot_config is not None:
        config.robot_config = robot_config
    if sim_config is not None:
        config.sim_config = sim_config
    route_certs = _certify_routes_for_map(
        map_def,
        scenario=scenario_payload,
        map_name="programmatic",
        config=config,
        settings=settings or CertificationSettings(),
    )
    if not route_certs:
        return _invalid_scenario_certificate(
            scenario_payload,
            scenario_id=_scenario_id(scenario_payload),
            source=source,
            reason="no_applicable_robot_routes",
        )
    certificate = _aggregate_scenario_certificate(
        scenario_payload,
        scenario_id=_scenario_id(scenario_payload),
        source=source,
        route_certs=route_certs,
        settings=settings or CertificationSettings(),
    )
    return replace(
        certificate,
        evidence={
            **certificate.evidence,
            "actor_source_census": scenario_actor_source_census(config),
        },
    )


def scenario_actor_source_census(config: RobotSimulationConfig) -> dict[str, Any]:
    """Inventory effective pedestrian actors and actor-context changes after loading.

    Returns:
        A versioned census over every effective map, including scenario overlays already
        applied by ``build_robot_config_from_scenario``. The empty-scene assertion is
        deliberately conservative: a forced population, map-authored pedestrian, or
        density-backed route/crowded zone means the case is not verified empty. Social
        groups are tracked separately because they alter planner-visible context without
        spawning actors themselves.
    """
    density = getattr(config.sim_config, "peds_per_area_m2", None)
    forced_population_size = getattr(config.sim_config, "population_size", None)
    map_defs = getattr(getattr(config, "map_pool", None), "map_defs", None)
    result: dict[str, Any] = {
        "schema_version": ACTOR_SOURCE_CENSUS_SCHEMA,
        "status": "unknown",
        "verified_empty": False,
        "density_per_m2": density,
        "forced_population_size": forced_population_size,
        "effective_map_count": 0,
        "maps": [],
        "dynamic_actor_source_reasons": [],
        "planner_context_equivalent": False,
    }
    if (
        not isinstance(density, (int, float))
        or isinstance(density, bool)
        or not math.isfinite(density)
        or density < 0
        or (
            forced_population_size is not None
            and (
                not isinstance(forced_population_size, int)
                or isinstance(forced_population_size, bool)
                or forced_population_size < 0
            )
        )
        or not isinstance(map_defs, Mapping)
        or not map_defs
    ):
        result["dynamic_actor_source_reasons"] = ["effective_actor_inventory_incomplete"]
        return result

    map_rows: list[dict[str, Any]] = []
    dynamic_reasons: list[str] = []
    context_equivalent = True
    complete = True
    for map_id, map_def in sorted(map_defs.items(), key=lambda item: str(item[0])):
        single_pedestrians = getattr(map_def, "single_pedestrians", None)
        ped_routes = getattr(map_def, "ped_routes", None)
        crowded_zones = getattr(map_def, "ped_crowded_zones", None)
        social_groups = getattr(map_def, "social_groups", None)
        if not all(
            isinstance(value, list)
            for value in (single_pedestrians, ped_routes, crowded_zones, social_groups)
        ):
            complete = False
            continue

        reasons: list[str] = []
        if single_pedestrians:
            reasons.append("map_single_pedestrians")
        if forced_population_size is not None and forced_population_size > 0:
            reasons.append("forced_population_size")
        if density > 0 and ped_routes:
            reasons.append("density_backed_pedestrian_routes")
        if density > 0 and crowded_zones:
            reasons.append("density_backed_crowded_zones")
        if social_groups:
            context_equivalent = False
        dynamic_reasons.extend(f"{map_id}:{reason}" for reason in reasons)
        map_rows.append(
            {
                "map_id": str(map_id),
                "single_pedestrian_count": len(single_pedestrians),
                "pedestrian_route_count": len(ped_routes),
                "crowded_zone_count": len(crowded_zones),
                "social_group_count": len(social_groups),
                "dynamic_actor_source_reasons": reasons,
                "verified_empty": not reasons and not social_groups,
            }
        )

    result.update(
        {
            "status": "complete" if complete and len(map_rows) == len(map_defs) else "unknown",
            "verified_empty": (
                complete
                and len(map_rows) == len(map_defs)
                and context_equivalent
                and not dynamic_reasons
            ),
            "effective_map_count": len(map_rows),
            "maps": map_rows,
            "dynamic_actor_source_reasons": list(dict.fromkeys(dynamic_reasons)),
            "planner_context_equivalent": context_equivalent,
        }
    )
    if not complete or len(map_rows) != len(map_defs):
        result["dynamic_actor_source_reasons"] = list(
            dict.fromkeys(
                [*result["dynamic_actor_source_reasons"], "map_actor_inventory_incomplete"]
            )
        )
    return result


def certificate_to_dict(certificate: ScenarioCertificate) -> dict[str, Any]:
    """Convert a certificate dataclass into JSON-safe primitives.

    Returns:
        JSON-serializable dictionary representation of the certificate.
    """

    return _sanitize_json_value(asdict(certificate))


def _certify_routes_for_map(
    map_def: MapDefinition,
    *,
    scenario: Mapping[str, Any],
    map_name: str,
    config: RobotSimulationConfig,
    settings: CertificationSettings,
) -> list[RouteCertificate]:
    """Certify the scenario-relevant robot routes for one parsed map.

    Returns:
        list[RouteCertificate]: Per-route certification records.
    """
    routes = _applicable_routes(map_def, scenario)
    return [
        _certify_route(
            route,
            map_def=map_def,
            map_name=map_name,
            config=config,
            settings=settings,
        )
        for route in routes
    ]


def _require_route_geometry(
    start: Vec2D | None,
    goal: Vec2D | None,
    route_line: LineString | None,
) -> tuple[Vec2D, Vec2D, LineString]:
    """Return route geometry after enforcing validated-route invariants."""
    if start is None:
        raise RuntimeError("Unexpected: route validated as non-empty produced None start")
    if goal is None:
        raise RuntimeError("Unexpected: route validated as non-empty produced None goal")
    if route_line is None:
        raise RuntimeError("Unexpected: route validated as non-empty produced None route_line")
    return start, goal, route_line


@dataclass
class _RouteCertificationState:
    """Mutable per-route state threaded through the staged certification pipeline."""

    route: GlobalRoute
    route_id: str
    map_def: MapDefinition
    config: RobotSimulationConfig
    settings: CertificationSettings
    robot_radius: float
    ped_radius: float
    start: Vec2D | None
    goal: Vec2D | None
    route_line: LineString | None
    obstacle_union: Any
    map_bounds: Polygon
    reasons: list[str] = field(default_factory=list)
    checks: dict[str, Any] = field(default_factory=dict)
    evidence: dict[str, Any] = field(default_factory=dict)
    planned_line: LineString | None = None


def _route_certification_state(
    route: GlobalRoute,
    *,
    map_def: MapDefinition,
    map_name: str,
    config: RobotSimulationConfig,
    settings: CertificationSettings,
) -> _RouteCertificationState:
    """Build the initial certification state for one route.

    Returns:
        _RouteCertificationState: Envelope, geometry, and check accumulators.
    """
    route_id = route.source_label or f"robot_route_{route.spawn_id}_{route.goal_id}"
    robot_radius = float(getattr(config.robot_config, "radius", 1.0))
    ped_radius = float(getattr(config.sim_config, "ped_radius", 0.4))
    start, goal = _route_start_goal(route)
    route_line = _line_from_points(route.waypoints)
    obstacle_union = _obstacle_union(map_def)
    map_bounds = box(0.0, 0.0, float(map_def.width), float(map_def.height))
    return _RouteCertificationState(
        route=route,
        route_id=route_id,
        map_def=map_def,
        config=config,
        settings=settings,
        robot_radius=robot_radius,
        ped_radius=ped_radius,
        start=start,
        goal=goal,
        route_line=route_line,
        obstacle_union=obstacle_union,
        map_bounds=map_bounds,
        checks={
            "map_name": map_name,
            "robot_radius_m": robot_radius,
            "ped_radius_m": ped_radius,
            "start": list(start) if start else None,
            "goal": list(goal) if goal else None,
            "waypoint_count": len(route.waypoints),
        },
    )


def _certify_route(
    route: GlobalRoute,
    *,
    map_def: MapDefinition,
    map_name: str,
    config: RobotSimulationConfig,
    settings: CertificationSettings,
) -> RouteCertificate:
    """Run geometric, kinodynamic, and dynamic checks for one route.

    Returns:
        RouteCertificate: Route classification, eligibility, checks, and evidence.
    """
    state = _route_certification_state(
        route,
        map_def=map_def,
        map_name=map_name,
        config=config,
        settings=settings,
    )
    status = _check_route_shape(state)
    if status is None:
        status = _check_geometric_feasibility(state)
    if status is None:
        status = _check_kinodynamics(state)
    if status is None:
        status = _check_infrastructure(state)
    if status is None:
        status = _check_dynamics(state)
    if status is None:
        status = _finalize_solvable_route(state)
    return _route_certificate(
        route,
        route_id=state.route_id,
        status=status,
        reasons=state.reasons,
        checks=state.checks,
        evidence=state.evidence,
    )


def _check_route_shape(state: _RouteCertificationState) -> str | None:
    """Fail closed on unusable route geometry before planner-based certification.

    Returns:
        str | None: ``INVALID`` after recording reasons, or ``None`` when usable.
    """
    invalid_reasons = _validate_route_shape(
        state.route,
        state.start,
        state.goal,
        state.map_bounds,
        state.obstacle_union,
    )
    if invalid_reasons:
        state.reasons.extend(invalid_reasons)
        return INVALID
    return None


def _check_geometric_feasibility(state: _RouteCertificationState) -> str | None:
    """Verify a footprint path, searching continuous free space if the grid misses one.

    Returns:
        str | None: Early-exit certification status, or ``None`` when feasible.
    """
    start, goal, route_line = _require_route_geometry(state.start, state.goal, state.route_line)
    state.start, state.goal, state.route_line = start, goal, route_line
    state.checks["direct_start_goal_distance_m"] = float(Point(start).distance(Point(goal)))
    state.checks["authored_route_length_m"] = _polyline_length(state.route.waypoints)
    state.checks["minimum_static_clearance_m"] = _minimum_static_clearance(
        route_line,
        obstacle_union=state.obstacle_union,
        robot_radius=state.robot_radius,
    )
    planned_path, planner_info, planner_error = _plan_inflated_shortest_path(
        state.map_def,
        start=start,
        goal=goal,
        robot_radius=state.robot_radius,
        settings=state.settings,
    )
    if planned_path is None and not planner_info.get("grid_candidate_unavailable"):
        state.reasons.append(f"no_inflated_collision_free_path: {planner_error}")
        state.checks["inflated_collision_free_path"] = False
        return GEOMETRICALLY_INFEASIBLE
    if planned_path is not None:
        grid_state = replace(state, checks=state.checks.copy(), reasons=state.reasons.copy())
        grid_status = _record_geometric_path(grid_state, planned_path, start, goal, planner_info)
        if grid_status != GEOMETRICALLY_INFEASIBLE:
            state.checks, state.reasons = grid_state.checks, grid_state.reasons
            state.planned_line = grid_state.planned_line
            return grid_status

    try:
        path, outcome = find_footprint_path(
            start,
            goal,
            bounds=state.map_bounds,
            obstacles=state.obstacle_union,
            radius=state.robot_radius,
        )
    except GEOSException as exc:
        state.reasons.append(f"continuous_footprint_path_unverifiable: {exc}")
        state.checks["inflated_collision_free_path"] = False
        return INVALID
    if path is not None:
        return _record_geometric_path(
            state,
            path,
            start,
            goal,
            {"algorithm": "continuous_visibility_graph", "inflation_radius_m": state.robot_radius},
        )
    state.checks["inflated_collision_free_path"] = False
    if outcome == "continuous_free_space_disconnected":
        state.checks["footprint_path_status"] = "impassable"
    state.reasons.append(f"no_inflated_collision_free_path: {outcome}")
    return GEOMETRICALLY_INFEASIBLE


def _record_geometric_path(
    state: _RouteCertificationState,
    planned_path: list[Vec2D],
    start: Vec2D,
    goal: Vec2D,
    planner_info: dict[str, Any],
) -> str | None:
    """Record the candidate after swept-disc and runtime collision checks.

    Returns:
        The exclusion status when a check fails, or ``None`` for a verified path.
    """
    planned_line, shortest_length, path_length_ratio = _planned_path_metrics(
        planned_path,
        state.checks["direct_start_goal_distance_m"],
    )
    collision_status = _check_planned_path_collisions(
        state,
        planned_path=planned_path,
        goal=goal,
        planner_info=planner_info,
        shortest_length=shortest_length,
        path_length_ratio=path_length_ratio,
    )
    if collision_status is not None:
        return collision_status

    # A grid path uses cell centers. Check its connections to the exact
    # endpoints too, with strictly positive clearance from walls and map edges.
    endpoint_path = LineString([start, *planned_path, goal])
    if (
        not state.map_bounds.covers(endpoint_path)
        or endpoint_path.distance(state.map_bounds.boundary) <= state.robot_radius
        or (
            not state.obstacle_union.is_empty
            and endpoint_path.distance(state.obstacle_union) <= state.robot_radius
        )
    ):
        state.reasons.append("planned_path_lacks_positive_footprint_clearance")
        state.checks["inflated_collision_free_path"] = False
        return GEOMETRICALLY_INFEASIBLE
    state.checks.update(
        {
            "inflated_collision_free_path": True,
            "footprint_path_status": "passable",
            "shortest_path_length_m": shortest_length,
            "path_length_ratio": path_length_ratio,
            "planner": planner_info,
            "planned_waypoint_count": len(planned_path),
            "planned_turn_count": _turn_count(planned_path),
        }
    )
    state.planned_line = planned_line
    return None


def _check_planned_path_collisions(
    state: _RouteCertificationState,
    *,
    planned_path: list[Vec2D],
    goal: Vec2D,
    planner_info: dict[str, Any],
    shortest_length: float,
    path_length_ratio: float | None,
) -> str | None:
    """Re-validate the planned path continuously against obstacle geometry.

    Returns:
        str | None: Early-exit certification status, or ``None`` when collision-free.
    """
    # Issue #6139: re-validate every candidate against the parsed obstacle geometry
    # and the runtime collision component before accepting its swept envelope.
    collision_checks = _planned_path_collision_checks(
        planned_path,
        map_def=state.map_def,
        goal=goal,
        obstacle_union=state.obstacle_union,
        robot_radius=state.robot_radius,
    )
    state.checks.update(collision_checks)
    swept_envelope = collision_checks["swept_envelope"]
    simulator_collision = collision_checks["simulator_obstacle_collision"]
    unverified = next(
        ((name, verdict) for name, verdict in collision_checks.items() if not verdict["validated"]),
        None,
    )
    if unverified is not None:
        check_name, check_verdict = unverified
        state.reasons.append(f"planned_path_{check_name}_unverifiable: {check_verdict['blocker']}")
        state.checks["inflated_collision_free_path"] = False
        return INVALID
    if swept_envelope["clips_obstacle"]:
        state.reasons.append(
            "planned_path_swept_envelope_clips_obstacle: "
            f"full_polyline_clearance_m={swept_envelope['clearance_m']:.6g}"
        )
        _mark_planned_path_collision_failure(
            state,
            planned_path=planned_path,
            planner_info=planner_info,
            shortest_length=shortest_length,
            path_length_ratio=path_length_ratio,
        )
        return GEOMETRICALLY_INFEASIBLE
    if simulator_collision["collides_obstacle"]:
        state.reasons.append(
            "planned_path_simulator_collision: "
            f"first_collision_sample_index={simulator_collision['first_collision_sample_index']}"
        )
        _mark_planned_path_collision_failure(
            state,
            planned_path=planned_path,
            planner_info=planner_info,
            shortest_length=shortest_length,
            path_length_ratio=path_length_ratio,
        )
        return GEOMETRICALLY_INFEASIBLE
    return None


def _mark_planned_path_collision_failure(
    state: _RouteCertificationState,
    *,
    planned_path: list[Vec2D],
    planner_info: dict[str, Any],
    shortest_length: float,
    path_length_ratio: float | None,
) -> None:
    """Record planned-path evidence after a continuous collision failure."""
    state.checks["inflated_collision_free_path"] = False
    state.checks.update(
        {
            "shortest_path_length_m": shortest_length,
            "path_length_ratio": path_length_ratio,
            "planner": planner_info,
            "planned_waypoint_count": len(planned_path),
            "planned_turn_count": _turn_count(planned_path),
        }
    )


def _check_kinodynamics(state: _RouteCertificationState) -> str | None:
    """Record robot-kinematics compatibility and fail closed on violations.

    Returns:
        str | None: ``KINODYNAMICALLY_INFEASIBLE``, or ``None`` when compatible.
    """
    kinodynamic_reasons, kinodynamic_checks = _kinodynamic_checks(
        state.route,
        robot_config=state.config.robot_config,
    )
    state.checks["kinodynamic"] = kinodynamic_checks
    if kinodynamic_reasons:
        state.reasons.extend(kinodynamic_reasons)
        return KINODYNAMICALLY_INFEASIBLE
    return None


def _check_infrastructure(state: _RouteCertificationState) -> str | None:
    """Record infrastructure-zone restrictions and fail closed on violations.

    Returns:
        str | None: ``INVALID``, or ``None`` when route traversal is legal.
    """
    route_line = cast("LineString", state.route_line)
    infrastructure_reasons, infrastructure_checks = _infrastructure_checks(
        state.map_def,
        route_line=route_line,
    )
    state.checks["infrastructure"] = infrastructure_checks
    if infrastructure_reasons:
        state.reasons.extend(infrastructure_reasons)
        return INVALID
    return None


def _check_dynamics(state: _RouteCertificationState) -> str | None:
    """Record pedestrian dynamics and fail closed on static route blockers.

    Returns:
        str | None: ``DYNAMICALLY_OVERCONSTRAINED``, or ``None`` when passable.
    """
    dynamic_reasons, dynamic_checks = _dynamic_checks(
        state.map_def,
        planned_line=state.planned_line,
        robot_radius=state.robot_radius,
        ped_radius=state.ped_radius,
    )
    state.checks["dynamic"] = dynamic_checks
    if dynamic_reasons:
        state.reasons.extend(dynamic_reasons)
        return DYNAMICALLY_OVERCONSTRAINED
    return None


def _finalize_solvable_route(state: _RouteCertificationState) -> str:
    """Classify a feasible route and attach difficulty evidence.

    Returns:
        str: Solvable-route certification status.
    """
    route_status = _classify_solvable_route(state.checks, settings=state.settings)
    state.reasons.extend(_solvable_reasons(route_status, state.checks, settings=state.settings))
    state.evidence["difficulty_analysis"] = {
        "source": "docs/context/issue_692_scenario_difficulty_analysis.md",
        "role": "optional_diagnostic_evidence_only",
    }
    return route_status


def _aggregate_scenario_certificate(
    scenario: Mapping[str, Any],
    *,
    scenario_id: str,
    source: str,
    route_certs: list[RouteCertificate],
    settings: CertificationSettings,
    scenario_path: Path | None = None,
    map_id_input_binding: dict[str, Any] | None = None,
) -> ScenarioCertificate:
    """Aggregate per-route certificates into one scenario-level certificate.

    Returns:
        ScenarioCertificate: Scenario classification and route evidence summary.
    """
    status = max(route_certs, key=lambda cert: _STATUS_SEVERITY[cert.classification]).classification
    reasons = sorted({reason for cert in route_certs for reason in cert.reasons})
    footprint_statuses = {cert.checks.get("footprint_path_status") for cert in route_certs}
    footprint_status = "unknown"
    if "impassable" in footprint_statuses:
        footprint_status = "impassable"
    elif footprint_statuses == {"passable"}:
        footprint_status = "passable"
    checks = {
        "route_count": len(route_certs),
        "settings": asdict(settings),
        "geometric_feasibility": {
            "robot_radius_m": route_certs[0].checks["robot_radius_m"],
            "status": footprint_status,
        },
        "all_routes_benchmark_eligible": all(
            cert.benchmark_eligibility == "eligible" for cert in route_certs
        ),
    }
    evidence = _scenario_evidence(
        scenario,
        scenario_path=scenario_path,
        map_id_input_binding=map_id_input_binding,
    )
    return ScenarioCertificate(
        schema_version=CERT_SCHEMA_VERSION,
        scenario_id=scenario_id,
        source=source,
        classification=status,
        benchmark_eligibility=_benchmark_eligibility(status),
        reasons=reasons,
        checks=checks,
        route_certificates=route_certs,
        evidence=evidence,
    )


def _invalid_scenario_certificate(
    scenario: Mapping[str, Any],
    *,
    scenario_id: str,
    source: str,
    reason: str,
    scenario_path: Path | None = None,
    map_id_input_binding: dict[str, Any] | None = None,
) -> ScenarioCertificate:
    """Build an excluded scenario certificate when route certification cannot run.

    Returns:
        ScenarioCertificate: Invalid certificate carrying the supplied exclusion reason.
    """
    return ScenarioCertificate(
        schema_version=CERT_SCHEMA_VERSION,
        scenario_id=scenario_id,
        source=source,
        classification=INVALID,
        benchmark_eligibility="excluded",
        reasons=[reason],
        checks={"route_count": 0},
        route_certificates=[],
        evidence=_scenario_evidence(
            scenario,
            scenario_path=scenario_path,
            map_id_input_binding=map_id_input_binding,
        ),
    )


def _route_certificate(
    route: GlobalRoute,
    *,
    route_id: str,
    status: str,
    reasons: list[str],
    checks: dict[str, Any],
    evidence: dict[str, Any],
) -> RouteCertificate:
    """Build a route certificate with benchmark eligibility derived from status.

    Returns:
        RouteCertificate: JSON-safe route certification payload.
    """
    return RouteCertificate(
        route_id=route_id,
        spawn_id=int(route.spawn_id),
        goal_id=int(route.goal_id),
        classification=status,
        benchmark_eligibility=_benchmark_eligibility(status),
        reasons=reasons,
        checks=checks,
        evidence=evidence,
    )


def _benchmark_eligibility(status: str) -> str:
    """Map a certification status to benchmark eligibility.

    Returns:
        str: ``excluded``, ``stress_only``, or ``eligible``.
    """
    if status in EXCLUDED_STATUSES:
        return "excluded"
    if status == KNIFE_EDGE:
        return "stress_only"
    return "eligible"


def _scenario_id(scenario: Mapping[str, Any]) -> str:
    """Resolve the stable scenario identifier from common manifest fields.

    Returns:
        str: Non-empty scenario id, or ``"unknown"``.
    """
    raw = scenario.get("name") or scenario.get("scenario_id") or scenario.get("id")
    return str(raw or "unknown").strip() or "unknown"


def _scenario_evidence(
    scenario: Mapping[str, Any],
    *,
    scenario_path: Path | None = None,
    map_id_input_binding: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Extract reusable provenance and plausibility evidence from a scenario.

    Returns:
        dict[str, Any]: JSON-safe evidence block for scenario certificates.
    """
    metadata = scenario.get("metadata")
    evidence: dict[str, Any] = {
        "scenario_fingerprint": _fingerprint_mapping(
            scenario,
            scenario_path=scenario_path,
            source_root=Path(__file__).resolve().parents[2] if scenario_path is not None else None,
        )
    }
    if scenario.get("map_id") is not None:
        evidence["map_id_input_binding"] = map_id_input_binding or _unknown_map_id_input_binding(
            "map_id_input_binding_not_available"
        )
    if isinstance(metadata, Mapping):
        plausibility = metadata.get("plausibility")
        if isinstance(plausibility, Mapping):
            evidence["plausibility"] = _sanitize_json_value(dict(plausibility))
        for key in ("archetype", "primary_capability", "target_failure_mode", "determinism"):
            if key in metadata:
                evidence[key] = _sanitize_json_value(metadata[key])
    evidence["difficulty_analysis"] = {
        "source": "docs/context/issue_692_scenario_difficulty_analysis.md",
        "role": "optional_diagnostic_evidence_only",
    }
    return evidence


def _unknown_map_id_input_binding(reason: str) -> dict[str, str]:
    """Represent unavailable map-id provenance without implying that it was checked.

    Returns:
        dict[str, str]: Explicit unknown status and reason.
    """
    return {"status": "unknown", "reason": reason}


def _map_id_input_binding_from_paths(
    *,
    map_id: str,
    required_profile: str,
    registry_path: Path,
    registry_row: Mapping[str, Any],
    map_path: Path,
    map_sha256: str,
    scenario_path: Path,
    source_root: Path,
) -> dict[str, Any]:
    """Bind the selected registry entry and resolved map without hashing unrelated rows.

    Returns:
        dict[str, Any]: Portable map-id binding with selected-entry and map digests.
    """
    checkout_root = Path(source_root).resolve()
    scenario_parent = Path(scenario_path).resolve().parent
    selected_entry = _sanitize_json_value(dict(registry_row))
    selected_entry_sha256 = hashlib.sha256(
        json.dumps(selected_entry, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return {
        "schema_version": "scenario_map_id_input_binding.v1",
        "map_id": map_id,
        "required_profile": required_profile,
        "registry_locator": _portable_reference_locator(
            Path(registry_path).resolve(),
            checkout_root=checkout_root,
            scenario_parent=scenario_parent,
        ),
        "selected_registry_entry": selected_entry,
        "selected_registry_entry_sha256": selected_entry_sha256,
        "resolved_map_locator": _portable_reference_locator(
            Path(map_path).resolve(),
            checkout_root=checkout_root,
            scenario_parent=scenario_parent,
        ),
        "resolved_map_sha256": map_sha256,
    }


def _capture_map_id_input_binding(  # noqa: C901 - explicit fail-closed gates
    scenario: Mapping[str, Any],
    *,
    scenario_path: Path,
    source_root: Path | None = None,
) -> tuple[dict[str, Any] | None, str | None]:
    """Resolve and digest current registry/map inputs with a stable-read check.

    Returns:
        tuple[dict[str, Any] | None, str | None]: Portable binding and error, if any.
    """
    raw_map_id = scenario.get("map_id")
    if raw_map_id is None:
        return None, None
    if not isinstance(raw_map_id, str) or not raw_map_id.strip():
        return None, "scenario_map_id_invalid"
    registry_override = os.environ.get("ROBOT_SF_MAP_REGISTRY")
    registry_path = scenario_loader._resolve_map_registry_path()
    if registry_path is None:
        return None, "scenario_map_registry_unavailable"
    registry_path = registry_path.expanduser().resolve()
    try:
        required_profile = scenario_loader._resolve_required_map_profile(
            scenario, source=scenario_path
        )
        registry_bytes = registry_path.read_bytes()
        registry_payload = yaml.safe_load(registry_bytes.decode("utf-8"))
        if not isinstance(registry_payload, Mapping):
            return None, "scenario_map_registry_invalid_shape"
        scenario_loader._validate_catalog_header(registry_payload, registry_path=registry_path)
        map_registry: dict[str, Any] = {}
        selected_registry_row: dict[str, Any] | None = None
        for resolved_map_id, row in scenario_loader._iter_map_registry_entries(
            registry_payload, registry_path=registry_path
        ):
            scenario_loader._register_map_entry(
                map_registry,
                map_id=resolved_map_id,
                row=row,
                registry_path=registry_path,
            )
            if resolved_map_id == raw_map_id.strip():
                selected_registry_row = dict(row)
        if selected_registry_row is None:
            return None, "scenario_map_registry_entry_unavailable"
        map_path = scenario_loader._resolve_map_id(
            raw_map_id.strip(),
            map_registry=map_registry,
            source=scenario_path,
            required_profile=required_profile,
        ).resolve()
        map_bytes = map_path.read_bytes()
        registry_bytes_after = registry_path.read_bytes()
        map_bytes_after = map_path.read_bytes()
    except (OSError, ValueError, TypeError, yaml.YAMLError, UnicodeDecodeError) as exc:
        return None, f"scenario_map_id_resolution_failed:{type(exc).__name__}"
    if registry_bytes != registry_bytes_after or map_bytes != map_bytes_after:
        return None, "scenario_map_registry_or_map_changed_during_certification"
    if os.environ.get("ROBOT_SF_MAP_REGISTRY") != registry_override:
        return None, "scenario_map_registry_environment_changed_during_certification"

    raw_map_file = scenario.get("map_file")
    if not isinstance(raw_map_file, str) or not raw_map_file.strip():
        return None, "scenario_map_id_resolved_map_file_missing"
    scenario_map_path = Path(raw_map_file).expanduser()
    if not scenario_map_path.is_absolute():
        scenario_map_path = Path(scenario_path).resolve().parent / scenario_map_path
    try:
        if scenario_map_path.resolve() != map_path:
            return None, "scenario_map_id_resolved_map_path_mismatch"
    except (OSError, RuntimeError):
        return None, "scenario_map_id_resolved_map_path_unavailable"

    checkout_root = source_root or Path(__file__).resolve().parents[2]
    return (
        _map_id_input_binding_from_paths(
            map_id=raw_map_id.strip(),
            required_profile=required_profile,
            registry_path=registry_path,
            registry_row=selected_registry_row,
            map_path=map_path,
            map_sha256=hashlib.sha256(map_bytes).hexdigest(),
            scenario_path=scenario_path,
            source_root=checkout_root,
        ),
        None,
    )


def _fingerprint_mapping(
    payload: Mapping[str, Any],
    *,
    scenario_path: Path | None = None,
    source_root: Path | None = None,
) -> str:
    """Fingerprint a mapping with checkout-independent, content-bound file references.

    File references resolved by the scenario loader contain checkout-specific absolute paths.
    Normalize those locators relative to the source checkout (or scenario directory for an
    external fixture) and bind the referenced bytes so a path move does not weaken provenance.

    Returns:
        str: Short SHA-256 fingerprint for provenance comparisons.
    """
    normalized = _sanitize_json_value(dict(payload))
    if scenario_path is not None:
        scenario_parent = Path(scenario_path).resolve().parent
        checkout_root = (
            Path(source_root).resolve()
            if source_root is not None
            else Path(__file__).resolve().parents[2]
        )
        for field_name in ("map_file", "route_overrides_file"):
            raw_reference = payload.get(field_name)
            if not isinstance(raw_reference, str):
                continue
            candidate = Path(raw_reference)
            if not candidate.is_absolute():
                candidate = scenario_parent / candidate
            resolved = candidate.resolve()
            locator = _portable_reference_locator(
                resolved, checkout_root=checkout_root, scenario_parent=scenario_parent
            )
            try:
                content_sha256 = hashlib.sha256(resolved.read_bytes()).hexdigest()
            except OSError:
                content_sha256 = None
            normalized[field_name] = {
                "locator": locator,
                "content_sha256": content_sha256,
            }
    encoded = json.dumps(normalized, sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]


def _portable_reference_locator(path: Path, *, checkout_root: Path, scenario_parent: Path) -> str:
    """Render a referenced file path without embedding a checkout's absolute prefix.

    Returns:
        str: Scenario-relative, repository-relative, or explicit external locator.
    """
    for prefix, base in (("scenario:", scenario_parent), ("repo:", checkout_root)):
        try:
            return prefix + path.relative_to(base).as_posix()
        except ValueError:
            continue
    return "external:" + path.as_posix()


def _applicable_routes(map_def: MapDefinition, scenario: Mapping[str, Any]) -> list[GlobalRoute]:
    """Select routes that apply to the scenario override or full map.

    Returns:
        list[GlobalRoute]: Scenario-specific route when configured, otherwise all robot routes.
    """
    spawn_id = scenario.get("robot_spawn_id")
    goal_id = scenario.get("robot_goal_id")
    if isinstance(spawn_id, int) and isinstance(goal_id, int):
        route = map_def.find_route(spawn_id, goal_id)
        return [route] if route is not None else []
    return list(map_def.robot_routes)


def _route_start_goal(route: GlobalRoute) -> tuple[Vec2D | None, Vec2D | None]:
    """Return start and goal waypoints when a route has enough points.

    Returns:
        tuple[Vec2D | None, Vec2D | None]: Start and goal, or ``None`` pair.
    """
    if len(route.waypoints) < 2:
        return None, None
    return tuple(route.waypoints[0]), tuple(route.waypoints[-1])


def _validate_route_shape(
    route: GlobalRoute,
    start: Vec2D | None,
    goal: Vec2D | None,
    map_bounds: Polygon,
    obstacle_union: Any,
) -> list[str]:
    """Validate basic route geometry before planner-based certification.

    Returns:
        list[str]: Invalidity reasons; empty when the route shape is usable.
    """
    reasons: list[str] = []
    if start is None or goal is None:
        return ["route_requires_at_least_two_waypoints"]
    for label, point in (("start", start), ("goal", goal)):
        if not _finite_point(point):
            reasons.append(f"{label}_point_not_finite")
            continue
        if not map_bounds.covers(Point(point)):
            reasons.append(f"{label}_outside_map_bounds")
        if not obstacle_union.is_empty and obstacle_union.covers(Point(point)):
            reasons.append(f"{label}_inside_static_obstacle")
    for idx, waypoint in enumerate(route.waypoints):
        if not _finite_point(waypoint):
            reasons.append(f"waypoint_{idx}_not_finite")
    return reasons


def _finite_point(point: Vec2D) -> bool:
    """Return whether a point has two finite coordinates."""
    return len(point) == 2 and all(math.isfinite(float(coord)) for coord in point)


def _obstacle_union(map_def: MapDefinition) -> Any:
    """Union all obstacle polygons from a map definition.

    Returns:
        Geometry collection or unioned polygonal geometry.
    """
    polygons = []
    for obstacle in map_def.obstacles:
        polygons.extend(obstacle.iter_polygons())
    if not polygons:
        return GeometryCollection()
    return unary_union(polygons)


def _line_from_points(points: list[Vec2D]) -> LineString | None:
    """Build a valid Shapely line from route points.

    Returns:
        LineString | None: Valid route line, or ``None`` when unusable.
    """
    if len(points) < 2:
        return None
    line = LineString(points)
    if line.is_empty or not line.is_valid:
        return None
    return line


def _minimum_static_clearance(
    line: LineString,
    *,
    obstacle_union: Any,
    robot_radius: float,
) -> float | None:
    """Compute route clearance from static obstacles after robot-radius inflation.

    Returns:
        float | None: Clearance margin in meters, or ``None`` without obstacles.
    """
    if obstacle_union.is_empty:
        return None
    return float(line.distance(obstacle_union) - robot_radius)


def measure_planned_path_clearance(
    path: Sequence[Vec2D],
    obstacle_union: Any,
    robot_radius: float,
) -> tuple[int, float | None, float | None]:
    """Measure vertex and full-polyline clearance of a planned path.

    This is the canonical continuous swept-envelope clearance check shared by the
    certifier (issue #6139) and the diagnostic oracle. ``clearance`` is the signed
    distance from the path geometry to the parsed obstacle union minus the robot
    envelope radius: a negative value means the swept robot disc intersects an
    obstacle (a clipped corner); zero or positive means the full swept envelope is
    collision-free. Any non-finite measurement returns ``None`` clearances so the
    caller can fail closed without emitting non-standard JSON.

    Args:
        path: Planned polyline waypoints in world coordinates.
        obstacle_union: Unioned static obstacle geometry (may be empty).
        robot_radius: Robot collision-envelope radius in meters.

    Returns:
        Tuple of ``(clipped_vertex_count, minimum_vertex_clearance_m,
        minimum_path_clearance_m)``. Clearance values are ``None`` when the
        obstacle set is empty or the measurement is non-finite.
    """
    if obstacle_union.is_empty:
        return 0, None, None
    clipped = 0
    min_vertex_clearance: float | None = None
    for vertex in path:
        vertex_clearance = float(Point(vertex).distance(obstacle_union) - robot_radius)
        if not math.isfinite(vertex_clearance):
            return clipped, None, None
        if vertex_clearance < 0.0:
            clipped += 1
        if min_vertex_clearance is None or vertex_clearance < min_vertex_clearance:
            min_vertex_clearance = vertex_clearance

    path_clearance = float(LineString(path).distance(obstacle_union) - robot_radius)
    if not math.isfinite(path_clearance):
        return clipped, None, None
    return clipped, min_vertex_clearance, path_clearance


def _validate_planned_path_swept_envelope(
    planned_path: list[Vec2D],
    *,
    obstacle_union: Any,
    robot_radius: float,
) -> dict[str, Any]:
    """Validate the continuous swept envelope of a planned A* path.

    Records the occupancy-grid/A* verdict together with the continuous swept-disc
    geometry verdict so a diagonally adjacent blocked-cell fixture cannot certify by
    corner cutting. Invalid, empty, or unverifiable geometry fails closed.

    Args:
        planned_path: Planned polyline waypoints in world coordinates.
        obstacle_union: Unioned static obstacle geometry (may be empty).
        robot_radius: Robot collision-envelope radius in meters.

    Returns:
        JSON-safe verdict dict with ``validated``, ``clips_obstacle``, ``clearance_m``,
        ``vertex_clearance_m``, ``clipped_vertex_count``, and ``planned_waypoint_count``.
    """
    base: dict[str, Any] = {
        "validated": False,
        "clips_obstacle": None,
        "clearance_m": None,
        "vertex_clearance_m": None,
        "clipped_vertex_count": None,
        "planned_waypoint_count": len(planned_path),
        "blocker": None,
    }
    if len(planned_path) < 2:
        return {**base, "blocker": "planned_path_has_fewer_than_two_waypoints"}
    if not math.isfinite(robot_radius) or robot_radius < 0.0:
        return {**base, "blocker": "robot_radius_must_be_finite_and_non_negative"}
    try:
        planned_line = LineString(planned_path)
    except (ValueError, TypeError) as exc:
        return {**base, "blocker": f"planned_path_geometry_invalid: {exc}"}
    if planned_line.is_empty or not planned_line.is_valid:
        return {**base, "blocker": "planned_path_geometry_empty_or_invalid"}
    if obstacle_union.is_empty:
        # No static obstacles to clip: the swept envelope is trivially collision-free.
        return {
            **base,
            "validated": True,
            "clips_obstacle": False,
            "clearance_m": None,
            "vertex_clearance_m": None,
            "clipped_vertex_count": 0,
        }
    try:
        clipped, min_vertex_clearance, min_path_clearance = measure_planned_path_clearance(
            planned_path,
            obstacle_union,
            robot_radius,
        )
    except Exception as exc:  # noqa: BLE001 - certifier must fail closed on geometry errors.
        return {**base, "blocker": f"clearance_measurement_error: {exc}"}
    if min_vertex_clearance is None or min_path_clearance is None:
        return {**base, "blocker": "clearance_measurement_is_non_finite"}
    clips = clipped > 0 or min_path_clearance < 0.0
    return {
        "validated": True,
        "clips_obstacle": clips,
        "clearance_m": float(min_path_clearance),
        "vertex_clearance_m": float(min_vertex_clearance),
        "clipped_vertex_count": int(clipped),
        "planned_waypoint_count": len(planned_path),
        "blocker": None,
    }


def _planned_path_collision_checks(
    planned_path: list[Vec2D],
    *,
    map_def: MapDefinition,
    goal: Vec2D,
    obstacle_union: Any,
    robot_radius: float,
) -> dict[str, dict[str, Any]]:
    """Return all independent collision verdicts for one planned path."""
    return {
        "swept_envelope": _validate_planned_path_swept_envelope(
            planned_path,
            obstacle_union=obstacle_union,
            robot_radius=robot_radius,
        ),
        "simulator_obstacle_collision": _validate_planned_path_simulator_collision(
            planned_path,
            map_def=map_def,
            goal=goal,
            robot_radius=robot_radius,
        ),
    }


def _planned_path_metrics(
    planned_path: list[Vec2D], direct_length: float
) -> tuple[LineString | None, float, float | None]:
    """Compute reusable planned-path geometry and length metrics.

    Returns:
        Planned line, its polyline length, and its ratio to direct start-goal length.
    """
    shortest_length = _polyline_length(planned_path)
    return (
        _line_from_points(planned_path),
        shortest_length,
        _safe_ratio(shortest_length, direct_length),
    )


def _validate_planned_path_simulator_collision(
    planned_path: list[Vec2D],
    *,
    map_def: MapDefinition,
    goal: Vec2D,
    robot_radius: float,
) -> dict[str, Any]:
    """Replay a planned path through the runtime simulator obstacle-collision component.

    ``ContinuousOccupancy.is_obstacle_collision`` is the collision verdict consumed by
    the robot simulation state. Replaying conservative, evenly spaced path samples
    through that component provides executable runtime collision evidence alongside
    the planner's occupancy result and the exact swept-envelope geometry check.

    Args:
        planned_path: Planned polyline waypoints in world coordinates.
        map_def: Parsed map whose runtime obstacle segments are checked.
        goal: Route goal supplied to the occupancy component.
        robot_radius: Runtime robot collision radius in meters.

    Returns:
        JSON-safe runtime collision verdict. A malformed path or obstacle payload is
        marked unverifiable so the caller can fail closed.
    """
    base: dict[str, Any] = {
        "validated": False,
        "collides_obstacle": None,
        "runtime_component": "ContinuousOccupancy.is_obstacle_collision",
        "obstacle_source": "MapDefinition.obstacles_pysf_runtime_normalized",
        "sample_spacing_m": None,
        "checked_sample_count": 0,
        "first_collision_sample_index": None,
        "blocker": None,
    }
    if len(planned_path) < 2:
        return {**base, "blocker": "planned_path_has_fewer_than_two_waypoints"}
    if not math.isfinite(robot_radius) or robot_radius < 0.0:
        return {**base, "blocker": "robot_radius_must_be_finite_and_non_negative"}
    try:
        samples, sample_spacing_m = _runtime_collision_samples(planned_path, robot_radius)
        stored_lines = np.asarray(map_def.obstacles_pysf, dtype=float).reshape(-1, 4)
        # ``MapDefinition.obstacles_pysf`` stores (start_x, end_x, start_y,
        # end_y), whereas the runtime collision component receives the fast-pysf
        # normalized (start_x, start_y, end_x, end_y) array via
        # ``Simulator.get_obstacle_lines``.
        obstacle_lines = stored_lines[:, [0, 2, 1, 3]]
    except (TypeError, ValueError) as exc:
        return {**base, "blocker": f"runtime_collision_input_invalid: {exc}"}
    if obstacle_lines.size == 0:
        return {**base, "blocker": "runtime_collision_obstacle_lines_empty"}

    current_position = samples[0]
    occupancy = ContinuousOccupancy(
        width=float(map_def.width),
        height=float(map_def.height),
        get_agent_coords=lambda: current_position,
        get_goal_coords=lambda: goal,
        get_obstacle_coords=lambda: obstacle_lines,
        get_pedestrian_coords=lambda: np.empty((0, 2), dtype=float),
        agent_radius=robot_radius,
    )
    for sample_index, sample in enumerate(samples):
        current_position = sample
        if occupancy.is_obstacle_collision:
            return {
                **base,
                "validated": True,
                "collides_obstacle": True,
                "sample_spacing_m": sample_spacing_m,
                "checked_sample_count": sample_index + 1,
                "first_collision_sample_index": sample_index,
            }
    return {
        **base,
        "validated": True,
        "collides_obstacle": False,
        "sample_spacing_m": sample_spacing_m,
        "checked_sample_count": len(samples),
    }


def _runtime_collision_samples(
    path: Sequence[Vec2D], robot_radius: float
) -> tuple[list[Vec2D], float]:
    """Return conservative samples for executable runtime collision replay.

    The runtime collision component is point-in-time, whereas a certificate holds a
    polyline. A 5 cm upper bound (and at most one quarter of the robot radius) avoids
    treating waypoint-only checks as path-level evidence; the analytic swept-envelope
    check remains the exact fail-closed authority for between-sample geometry.
    """
    sample_spacing_m = min(0.05, max(robot_radius / 4.0, 0.005))
    samples: list[Vec2D] = []
    for index, point in enumerate(path):
        x, y = float(point[0]), float(point[1])
        if not math.isfinite(x) or not math.isfinite(y):
            raise ValueError(f"path waypoint {index} is non-finite")
        if not samples:
            samples.append((x, y))
    for start, end in pairwise(path):
        start_x, start_y = float(start[0]), float(start[1])
        end_x, end_y = float(end[0]), float(end[1])
        distance = math.hypot(end_x - start_x, end_y - start_y)
        segment_samples = max(1, math.ceil(distance / sample_spacing_m))
        for step in range(1, segment_samples + 1):
            fraction = step / segment_samples
            samples.append(
                (
                    start_x + (end_x - start_x) * fraction,
                    start_y + (end_y - start_y) * fraction,
                )
            )
    return samples, sample_spacing_m


def _plan_inflated_shortest_path(
    map_def: MapDefinition,
    *,
    start: Vec2D,
    goal: Vec2D,
    robot_radius: float,
    settings: CertificationSettings,
) -> tuple[list[Vec2D] | None, dict[str, Any], str | None]:
    """Plan an inflated A* path used as geometric feasibility proof.

    Returns:
        tuple[list[Vec2D] | None, dict[str, Any], str | None]: Planned path,
        planner metadata, and optional error text.
    """
    planner_config = ClassicPlannerConfig(
        cells_per_meter=settings.planner_cells_per_meter,
        inflate_radius_meters=robot_radius,
        algorithm="a_star",
    )
    planner = ClassicGlobalPlanner(map_def, planner_config)
    try:
        path, info = planner.plan(start, goal, algorithm="a_star", allow_inflation_fallback=False)
    except PlanningError as exc:
        return None, {"grid_candidate_unavailable": True}, str(exc)
    except (ValueError, RuntimeError) as exc:
        return None, {"algorithm": "a_star", "inflation_fallback": False}, str(exc)
    if not path:
        return None, {"grid_candidate_unavailable": True}, "empty_path"
    planner_info = {
        "algorithm": "a_star",
        "cells_per_meter": settings.planner_cells_per_meter,
        "inflation_radius_m": robot_radius,
        "inflation_fallback": False,
    }
    if isinstance(info, Mapping):
        planner_info["raw_info"] = _sanitize_json_value(dict(info))
    return [(float(x), float(y)) for x, y in path], planner_info, None


def _kinodynamic_checks(
    route: GlobalRoute,
    *,
    robot_config: DifferentialDriveSettings | BicycleDriveSettings | HolonomicDriveSettings,
) -> tuple[list[str], dict[str, Any]]:
    """Check route compatibility with the configured robot kinematics.

    Returns:
        tuple[list[str], dict[str, Any]]: Infeasibility reasons and check metadata.
    """
    checks: dict[str, Any] = {
        "robot_model": type(robot_config).__name__,
        "command_limits_valid": True,
    }
    reasons: list[str] = []
    if isinstance(robot_config, BicycleDriveSettings):
        max_steer = float(robot_config.max_steer)
        if max_steer <= 0:
            checks["command_limits_valid"] = False
            return ["bicycle_max_steer_non_positive"], checks
        min_turning_radius = float(robot_config.wheelbase / math.tan(max_steer))
        route_min_radius = _minimum_route_turn_radius(route.waypoints)
        checks.update(
            {
                "minimum_turning_radius_m": min_turning_radius,
                "route_minimum_turn_radius_m": route_min_radius,
            }
        )
        if route_min_radius is not None and route_min_radius < min_turning_radius:
            reasons.append(
                "route_turn_radius_below_bicycle_limit: "
                f"{route_min_radius:.3f} < {min_turning_radius:.3f}"
            )
    elif isinstance(robot_config, DifferentialDriveSettings):
        checks["minimum_turning_radius_m"] = 0.0
        checks["controller_semantics"] = "can_rotate_in_place"
    elif isinstance(robot_config, HolonomicDriveSettings):
        checks["minimum_turning_radius_m"] = 0.0
        checks["controller_semantics"] = robot_config.command_mode
    else:
        checks["command_limits_valid"] = False
        reasons.append(f"unsupported_robot_config: {type(robot_config).__name__}")
    return reasons, checks


def _minimum_route_turn_radius(points: list[Vec2D]) -> float | None:
    """Estimate the tightest turn radius across route triplets.

    Returns:
        float | None: Minimum finite circumradius, or ``None`` for straight/short routes.
    """
    radii: list[float] = []
    for p0, p1, p2 in zip(points[:-2], points[1:-1], points[2:], strict=False):
        radius = _circumradius(p0, p1, p2)
        if radius is not None:
            radii.append(radius)
    return min(radii) if radii else None


def _circumradius(p0: Vec2D, p1: Vec2D, p2: Vec2D) -> float | None:
    """Compute the circumradius through three route points.

    Returns:
        float | None: Circumradius, or ``None`` for degenerate triplets.
    """
    a = math.dist(p1, p2)
    b = math.dist(p0, p2)
    c = math.dist(p0, p1)
    area2 = abs((p1[0] - p0[0]) * (p2[1] - p0[1]) - (p1[1] - p0[1]) * (p2[0] - p0[0]))
    if a <= 1e-9 or b <= 1e-9 or c <= 1e-9 or area2 <= 1e-9:
        return None
    return float((a * b * c) / (2.0 * area2))


def _infrastructure_checks(
    map_def: MapDefinition,
    *,
    route_line: LineString,
) -> tuple[list[str], dict[str, Any]]:
    """Check certification-only public-space restrictions for AMV routes.

    Returns:
        tuple[list[str], dict[str, Any]]: Invalidity reasons and diagnostics.
    """
    zones = list(getattr(map_def, "infrastructure_zones", []))
    checks: dict[str, Any] = {
        "zone_count": len(zones),
        "intersected_zone_ids": [],
        "illegal_amv_zone_ids": [],
    }
    if not zones:
        return [], checks

    illegal: list[dict[str, str]] = []
    intersected: list[str] = []
    for zone in zones:
        if not route_line.intersects(zone.polygon()):
            continue
        intersected.append(zone.id)
        allowed = set(zone.allowed_actor_types)
        if allowed.isdisjoint({"all", "amv", "robot", "vehicle"}):
            illegal.append({"id": zone.id, "zone_type": zone.zone_type})

    checks["intersected_zone_ids"] = intersected
    checks["illegal_amv_zone_ids"] = [entry["id"] for entry in illegal]
    checks["illegal_amv_zones"] = illegal
    if not illegal:
        return [], checks
    labels = ", ".join(f"{entry['id']}({entry['zone_type']})" for entry in illegal)
    return [f"illegal_amv_infrastructure_traversal: {labels}"], checks


def _dynamic_checks(
    map_def: MapDefinition,
    *,
    planned_line: LineString | None,
    robot_radius: float,
    ped_radius: float,
) -> tuple[list[str], dict[str, Any]]:
    """Check static pedestrian blockers and dynamic interaction presence.

    Returns:
        tuple[list[str], dict[str, Any]]: Dynamic overconstraint reasons and diagnostics.
    """
    pedestrians = list(getattr(map_def, "single_pedestrians", []))
    checks = {
        "single_pedestrian_count": len(pedestrians),
        "static_blocking_pedestrian_ids": [],
    }
    if planned_line is None or not pedestrians:
        return [], checks
    blocking_threshold = robot_radius + ped_radius
    blocking: list[str] = []
    dynamic_count = 0
    for ped in pedestrians:
        if _pedestrian_is_static(ped):
            if planned_line.distance(Point(ped.start)) <= blocking_threshold:
                blocking.append(str(ped.id))
        else:
            dynamic_count += 1
    checks["dynamic_interaction_count"] = dynamic_count
    checks["static_blocking_pedestrian_ids"] = blocking
    if blocking:
        return [f"static_pedestrians_block_route: {', '.join(blocking)}"], checks
    return [], checks


def _pedestrian_is_static(pedestrian: SinglePedestrianDefinition) -> bool:
    """Return whether a pedestrian definition has no dynamic target or role."""
    return (
        pedestrian.goal is None
        and pedestrian.trajectory is None
        and getattr(pedestrian, "role", None) is None
    )


def _classify_solvable_route(checks: Mapping[str, Any], *, settings: CertificationSettings) -> str:
    """Classify a feasible route by clearance, detour, turns, and dynamics.

    Returns:
        str: Certification status for a solvable route.
    """
    clearance = checks.get("minimum_static_clearance_m")
    ratio = checks.get("path_length_ratio")
    dynamic = checks.get("dynamic")
    dynamic_count = (
        int(dynamic.get("dynamic_interaction_count", 0)) if isinstance(dynamic, Mapping) else 0
    )
    turn_count = int(checks.get("planned_turn_count", 0))
    if isinstance(clearance, (int, float)) and clearance <= settings.knife_edge_clearance_margin_m:
        return KNIFE_EDGE
    if isinstance(ratio, (int, float)) and ratio >= settings.knife_edge_path_length_ratio:
        return KNIFE_EDGE
    if isinstance(clearance, (int, float)) and clearance <= settings.hard_clearance_margin_m:
        return HARD_BUT_SOLVABLE
    if isinstance(ratio, (int, float)) and ratio >= settings.hard_path_length_ratio:
        return HARD_BUT_SOLVABLE
    if turn_count >= settings.hard_turn_count:
        return HARD_BUT_SOLVABLE
    if dynamic_count > 0:
        return HARD_BUT_SOLVABLE
    return VALID


def _solvable_reasons(
    status: str,
    checks: Mapping[str, Any],
    *,
    settings: CertificationSettings,
) -> list[str]:
    """Explain why a solvable route received its hardness classification.

    Returns:
        list[str]: Human-readable certification reasons.
    """
    if status == VALID:
        return ["inflated_path_found_with_nominal_clearance"]
    if status == KNIFE_EDGE:
        return ["solvable_but_near_certification_threshold"]
    reasons: list[str] = []
    clearance = checks.get("minimum_static_clearance_m")
    ratio = checks.get("path_length_ratio")
    dynamic = checks.get("dynamic")
    if isinstance(clearance, (int, float)) and clearance <= settings.hard_clearance_margin_m:
        reasons.append("low_static_clearance_margin")
    if isinstance(ratio, (int, float)) and ratio >= settings.hard_path_length_ratio:
        reasons.append("long_detour_relative_to_direct_distance")
    if isinstance(dynamic, Mapping) and int(dynamic.get("dynamic_interaction_count", 0)) > 0:
        reasons.append("dynamic_interaction_present")
    if not reasons:
        reasons.append("solvable_with_hardness_caveat")
    return reasons


def _polyline_length(points: list[Vec2D]) -> float:
    """Compute total route polyline length.

    Returns:
        float: Sum of consecutive segment lengths.
    """
    if len(points) < 2:
        return 0.0
    return float(sum(math.dist(a, b) for a, b in pairwise(points)))


def _turn_count(points: list[Vec2D]) -> int:
    """Count non-collinear interior turns in a waypoint sequence.

    Returns:
        int: Number of detected turns.
    """
    turns = 0
    for p0, p1, p2 in zip(points[:-2], points[1:-1], points[2:], strict=False):
        dx1 = p1[0] - p0[0]
        dy1 = p1[1] - p0[1]
        dx2 = p2[0] - p1[0]
        dy2 = p2[1] - p1[1]
        if abs(dx1 * dy2 - dy1 * dx2) > 1e-9:
            turns += 1
    return turns


def _safe_ratio(numerator: float, denominator: float) -> float | None:
    """Divide two positive-scale quantities with zero-denominator protection.

    Returns:
        float | None: Ratio, or ``None`` when the denominator is effectively zero.
    """
    if denominator <= 1e-9:
        return None
    return float(numerator / denominator)


def _sanitize_json_value(value: Any) -> Any:
    """Convert values into JSON-safe primitives for certificates.

    Returns:
        Any: JSON-safe representation with non-finite floats replaced by ``None``.
    """
    if isinstance(value, Mapping):
        return {str(key): _sanitize_json_value(val) for key, val in value.items()}
    if isinstance(value, list | tuple):
        return [_sanitize_json_value(item) for item in value]
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if value is None or isinstance(value, bool | int | str):
        return value
    return str(value)
