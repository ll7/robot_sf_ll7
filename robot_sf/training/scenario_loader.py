"""Helpers for loading scenario definitions into environment configs."""

from __future__ import annotations

import hashlib
import json
import math
import os
import pickle
from collections.abc import Iterable, Mapping
from copy import deepcopy
from dataclasses import dataclass, field, replace
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import yaml
from loguru import logger

from robot_sf.common.robot_defaults import (
    DEFAULT_ROBOT_RADIUS,
    LEGACY_0_0_8_ROBOT_RADIUS,
    require_robot_radius,
)

if TYPE_CHECKING:
    from robot_sf.gym_env.unified_config import ObservationVisibilitySettings, RobotSimulationConfig
    from robot_sf.nav.global_route import GlobalRoute
    from robot_sf.nav.map_config import (
        MapDefinition,
        PedestrianWaitRule,
        SinglePedestrianDefinition,
    )
    from robot_sf.robot.bicycle_drive import BicycleDriveSettings
    from robot_sf.robot.differential_drive import DifferentialDriveSettings
    from robot_sf.robot.holonomic_drive import HolonomicDriveSettings

_MAP_REGISTRY_ENV = "ROBOT_SF_MAP_REGISTRY"
_MAP_REGISTRY_PATH = Path("maps/registry.yaml")
_MAP_CATALOG_SCHEMA = "robot_sf.map_catalog.v2"
_MAP_CATALOG_PARSER_VERSION = "parser-capability-metadata.v1"
_DEFAULT_MAP_PROFILE = "robot_runtime"
_MAP_PROFILE_CAPABILITIES = {
    "robot_runtime": "robot_runtime",
    "pedestrian_runtime": "pedestrian_runtime",
    "route_only": "route_only",
    "obstacle_source": "obstacle_source",
    "benchmark_candidate": "benchmark_candidate",
}
_PLATFORM_SEMANTIC_STATUSES = {"metadata_only", "require_consumers"}
_PLATFORM_SEMANTIC_KINDS = {"hazard", "keep_clear"}
_PLATFORM_SEMANTIC_SHAPES = {"polygon", "bbox"}


@dataclass(frozen=True)
class _MapRegistryEntry:
    """One map registry row resolved to local filesystem state."""

    map_id: str
    path: Path
    capabilities: Mapping[str, bool] | None = None
    source_sha256: str | None = None
    role: str | None = None
    profile: str | None = None
    limitations: tuple[str, ...] = ()
    validation_status: str | None = None


@dataclass(frozen=True)
class ScenarioManifestSource:
    """One manifest read while expanding a scenario definition."""

    path: Path
    data: Any
    content_sha256: str | None = None


@dataclass(frozen=True)
class ScenarioEntryIssue:
    """A row or included-manifest issue found during tolerant validation."""

    source: Path
    index: int | None
    message: str
    entry: Any = None


@dataclass(frozen=True)
class ScenarioValidationReport:
    """Provenance-preserving result from tolerant canonical scenario loading."""

    scenarios: list[Mapping[str, Any]]
    manifest_sources: list[ScenarioManifestSource]
    entry_issues: list[ScenarioEntryIssue]
    load_issues: list[ScenarioEntryIssue]
    load_error: str | None
    raw_entry_count: int


class _ScenarioSourceMapping(dict[str, Any]):
    """Expanded scenario mapping carrying parse-source identity internally."""

    def __init__(
        self,
        scenario: Mapping[str, Any],
        *,
        source_file: Path,
        manifest_sources: tuple[tuple[str, str], ...] | None = None,
        source_row_sha256: str | None = None,
        current_row_sha256: str | None = None,
    ) -> None:
        super().__init__(scenario)
        self._scenario_source_file = source_file
        self._scenario_manifest_sources = manifest_sources
        self._scenario_source_row_sha256 = source_row_sha256
        self._scenario_current_row_sha256 = (
            current_row_sha256 if current_row_sha256 is not None else source_row_sha256
        )


@dataclass
class _ScenarioValidationCollector:
    """Mutable collector shared by one recursive validation load."""

    manifest_sources: list[ScenarioManifestSource] = field(default_factory=list)
    entry_issues: list[ScenarioEntryIssue] = field(default_factory=list)
    load_issues: list[ScenarioEntryIssue] = field(default_factory=list)
    raw_entry_count: int = 0

    @property
    def issue_count(self) -> int:
        """Return the number of issues collected so far."""
        return len(self.entry_issues) + len(self.load_issues)


def _load_yaml_documents(path: Path) -> Any:
    """Load YAML content from disk.

    Args:
        path: Filesystem path to the YAML file.

    Returns:
        Any: Parsed YAML content.
    """
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def _load_yaml_documents_with_digest(path: Path) -> tuple[Any, str]:
    """Parse YAML from one byte buffer and return that buffer's digest.

    Returns:
        Parsed YAML value and the SHA-256 of the exact bytes parsed.
    """
    content = path.read_bytes()
    return yaml.safe_load(content.decode("utf-8")), hashlib.sha256(content).hexdigest()


def _load_yaml_for_scenario_expansion(
    path: Path,
    *,
    capture_digest: bool,
) -> tuple[Any, str | None]:
    """Load legacy YAML normally or capture exact parse bytes for validation callers.

    Returns:
        Parsed YAML document and an optional digest of the exact bytes consumed.
    """
    if capture_digest:
        return _load_yaml_documents_with_digest(path)
    return _load_yaml_documents(path), None


def _load_scenario_manifest(
    data: Any,
    *,
    source: Path,
) -> tuple[list[Any], list[Path], list[Path]]:
    """Extract scenario entries, includes, and search paths from loaded YAML.

    Returns:
        tuple[list[Any], list[Path], list[Path]]: Scenarios, include paths, and
        resolved map search paths.
    """
    scenarios: list[Any] = []
    includes: list[Path] = []
    local_map_search_paths = (
        _resolve_map_search_paths(data, source=source) if isinstance(data, Mapping) else []
    )
    if local_map_search_paths:
        logger.info(
            "Scenario manifest '{}' configured map_search_paths: {}",
            source,
            ", ".join(str(path) for path in local_map_search_paths),
        )
    if isinstance(data, Mapping):
        includes = _resolve_includes(data, source=source)
        if "scenarios" in data:
            scenarios = data["scenarios"]
            if not isinstance(scenarios, list):
                raise ValueError(f"Scenario config 'scenarios' must be a list: {source}")
        elif not includes:
            raise ValueError(f"Scenario config must contain a 'scenarios' list: {source}")
    elif isinstance(data, list):
        scenarios = data
    else:  # pragma: no cover - malformed input handled by caller
        raise ValueError(f"Scenario config must contain a 'scenarios' list: {source}")
    _reject_authored_frozen_plant_source(data, scenarios, source=source)
    return scenarios, includes, local_map_search_paths


FROZEN_ROBOT_PLANT_SOURCE = "_frozen_robot_plant_source_sha256"
_FROZEN_0_0_8_MATRICES = {
    "classic_interactions_francis2023_release_0_0_8_v1.yaml": (
        "af4e9a7a22f9d5f373eb4a3323984e0de6d79edd4263f1c023e9efddff2fd25f"
    ),
    "francis2023_narrow_doorway_three_width_release_0_0_8_v1.yaml": (
        "9de1d058c6a9145f76c84be63787d5c704be1db288b47fd9c1d31f3f56367778"
    ),
    "francis2023_blind_corner_release_0_0_8_v1.yaml": (
        "a08ca72f273ebd7532d9a22f1650112133c20606d5a7bc9f31535563b8ce7785"
    ),
}


def _reject_authored_frozen_plant_source(data: Any, scenarios: list[Any], *, source: Path) -> None:
    """Reserve the verified plant provenance field for the scenario loader."""
    entries = list(scenarios)
    if isinstance(data, Mapping):
        entries.append(data.get("scenario_overrides"))
        by_name = data.get("scenario_overrides_by_name")
        if isinstance(by_name, Mapping):
            entries.extend(by_name.values())
    if any(isinstance(entry, Mapping) and FROZEN_ROBOT_PLANT_SOURCE in entry for entry in entries):
        raise ValueError(f"{FROZEN_ROBOT_PLANT_SOURCE} is reserved for verified inputs: {source}")


def has_verified_frozen_robot_plant(scenario: Mapping[str, Any]) -> bool:
    """Return whether the loader bound the legacy selector from pinned manifest bytes."""
    overrides = scenario.get("robot_config")
    return (
        isinstance(overrides, Mapping)
        and overrides.get("legacy_release_0_0_8") is True
        and scenario.get(FROZEN_ROBOT_PLANT_SOURCE) in _FROZEN_0_0_8_MATRICES.values()
    )


def _bind_frozen_scenario_plant(
    data: Mapping[str, Any], frozen_digest: str | None, content_sha256: str | None
) -> Mapping[str, Any]:
    """Bind the legacy plant to the published bytes, including in a detached source tree.

    Returns:
        The manifest with the historical plant override when its digest matches.
    """
    if frozen_digest is not None and content_sha256 == frozen_digest:
        return _deep_merge_mapping(
            {
                "scenario_overrides": {
                    FROZEN_ROBOT_PLANT_SOURCE: content_sha256,
                    "robot_config": {"legacy_release_0_0_8": True},
                }
            },
            data,
        )
    return data


_SCENARIO_MANIFEST_KEYS = frozenset(
    {
        "scenarios",
        "includes",
        "include",
        "scenario_files",
        "map_search_paths",
        "select_scenarios",
        "scenario_overrides",
        "scenario_overrides_by_name",
        "authored_pose_check",
    }
)


def load_scenarios_for_discovery(
    path: str | Path,
    *,
    base_dir: Path | None = None,
) -> list[Mapping[str, Any]] | None:
    """Load a YAML candidate through the canonical scenario loader.

    YAML files under ``configs/scenarios`` also include auxiliary metadata. A
    mapping without scenario-manifest keys is therefore ignored by discovery,
    while an empty, malformed, or structurally invalid manifest fails closed.
    Scenario includes, selection, overrides, path rebasing, and map registry
    resolution remain owned by :func:`load_scenarios`.

    Returns:
        list[Mapping[str, Any]] | None: Loaded scenarios, or ``None`` for a
        valid auxiliary YAML mapping that is not a scenario manifest.

    Raises:
        OSError: If the candidate cannot be read.
        ValueError: If the candidate is empty or is a malformed manifest.
        yaml.YAMLError: If the candidate contains malformed YAML syntax.
    """
    resolved = Path(path).resolve()
    data = _load_yaml_documents(resolved)
    if data is None:
        raise ValueError(f"Scenario discovery candidate is empty: {resolved}")
    if isinstance(data, Mapping):
        if not _SCENARIO_MANIFEST_KEYS.intersection(data):
            return None
    elif not isinstance(data, list):
        raise ValueError(f"Scenario discovery candidate must contain a manifest: {resolved}")
    # Listing manifests stays import-light: the authored pose check builds runtime
    # configurations and runs on every runtime load instead.
    return load_scenarios(resolved, base_dir=base_dir, check_authored_poses=False)


def load_scenarios(
    path: str | Path,
    *,
    base_dir: Path | None = None,
    check_authored_poses: bool = True,
) -> list[Mapping[str, Any]]:
    """Load scenario definitions from a YAML file.

    Supports a list of scenarios, a mapping with ``scenarios``, and optional
    include lists (``includes``, ``include``, or ``scenario_files``) for
    composing per-scenario and per-archetype files into a single list.
    Manifests can also provide ``select_scenarios`` to keep only an explicit,
    deterministic subset of the expanded scenarios by name, ``scenario_overrides``
    to apply the same nested override block to every expanded scenario, and
    ``scenario_overrides_by_name`` to apply nested overrides to specific named
    scenarios after expansion. A top-level ``authored_pose_check: fail_closed_v1`` makes
    the load refuse invalid authored pedestrian poses (#10673); ``check_authored_poses``
    is turned off only by manifest discovery, which lists scenarios without running them.

    Returns:
        list[Mapping[str, Any]]: Parsed scenario entries from the file(s).
    """
    from robot_sf.training.task_bundles import (  # noqa: PLC0415
        is_task_bundle_reference,
        load_task_bundle_scenarios,
    )

    if is_task_bundle_reference(path):
        return load_task_bundle_scenarios(path)

    path = Path(path)
    resolved = path.resolve()
    if base_dir is None:
        root = resolved
    else:
        root = base_dir.resolve()
        if not root.exists():
            raise ValueError(f"Scenario base_dir does not exist: {root}")
    manifest_sources: list[ScenarioManifestSource] = []
    scenarios = _load_scenarios_recursive(
        resolved,
        visited=set(),
        root=root,
        manifest_sources=manifest_sources,
    )
    bound = _bind_scenario_manifest_sources(scenarios, manifest_sources, fallback_source=resolved)
    if check_authored_poses:
        _enforce_manifest_authored_pose_check(bound, manifest_sources, source=resolved)
    return bound


def _enforce_manifest_authored_pose_check(
    scenarios: list[Mapping[str, Any]],
    manifest_sources: list[ScenarioManifestSource],
    *,
    source: Path,
) -> None:
    """Run the fail-closed authored pose check when the top-level manifest opts in (#10673).

    Raises:
        AuthoredPoseError: If an authored pose is refused; poses are never moved.
    """
    from robot_sf.training.authored_pose_check import (  # noqa: PLC0415
        enforce_authored_poses,
        resolve_authored_pose_policy,
    )

    top = next((entry for entry in manifest_sources if entry.path == source), None)
    if top is None or resolve_authored_pose_policy(top.data, source=source) is None:
        return
    enforce_authored_poses(scenarios, scenario_path=source)


def load_scenarios_for_validation(
    path: str | Path,
    *,
    base_dir: Path | None = None,
) -> ScenarioValidationReport:
    """Expand scenarios with provenance while retaining row-level failures.

    This uses the same recursive loader, path rebasing, selection, override,
    and registry logic as :func:`load_scenarios`. Unlike the strict runtime
    entry point, malformed rows and broken includes are recorded so a caller
    can report them alongside valid neighboring rows.

    Returns:
        ScenarioValidationReport: Expanded rows, all manifests read, and
        tolerant-load diagnostics.
    """
    from robot_sf.training.task_bundles import (  # noqa: PLC0415
        is_task_bundle_reference,
        load_task_bundle_scenarios,
    )

    collector = _ScenarioValidationCollector()
    try:
        if is_task_bundle_reference(path):
            scenarios = list(load_task_bundle_scenarios(path))
            collector.raw_entry_count = len(scenarios)
            return ScenarioValidationReport(
                scenarios=scenarios,
                manifest_sources=[],
                entry_issues=[],
                load_issues=[],
                load_error=None,
                raw_entry_count=collector.raw_entry_count,
            )

        resolved = Path(path).resolve()
        if base_dir is None:
            root = resolved
        else:
            root = base_dir.resolve()
            if not root.exists():
                raise ValueError(f"Scenario base_dir does not exist: {root}")
        scenarios = _load_scenarios_recursive(
            resolved,
            visited=set(),
            root=root,
            collector=collector,
        )
    except (OSError, ValueError, RuntimeError, TypeError, yaml.YAMLError) as exc:
        return ScenarioValidationReport(
            scenarios=[],
            manifest_sources=collector.manifest_sources,
            entry_issues=collector.entry_issues,
            load_issues=collector.load_issues,
            load_error=str(exc),
            raw_entry_count=collector.raw_entry_count,
        )

    return ScenarioValidationReport(
        scenarios=_bind_scenario_manifest_sources(
            scenarios,
            collector.manifest_sources,
            fallback_source=resolved,
        ),
        manifest_sources=collector.manifest_sources,
        entry_issues=collector.entry_issues,
        load_issues=collector.load_issues,
        load_error=None,
        raw_entry_count=collector.raw_entry_count,
    )


def _bind_scenario_manifest_sources(
    scenarios: list[Mapping[str, Any]],
    manifest_sources: list[ScenarioManifestSource],
    *,
    fallback_source: Path,
) -> list[Mapping[str, Any]]:
    """Attach the exact parsed manifest closure to every expanded scenario row.

    Returns:
        Scenario rows carrying parse-time source identity as internal attributes.
    """
    binding: tuple[tuple[str, str], ...] | None = None
    if manifest_sources and all(source.content_sha256 is not None for source in manifest_sources):
        source_digests: dict[str, str] = {}
        for source in manifest_sources:
            path = source.path.resolve().as_posix()
            digest = str(source.content_sha256).lower()
            if path in source_digests and source_digests[path] != digest:
                break
            source_digests[path] = digest
        else:
            binding = tuple(sorted(source_digests.items()))
    bound_scenarios: list[Mapping[str, Any]] = []
    for scenario in scenarios:
        source_file = getattr(scenario, "_scenario_source_file", fallback_source)
        if not isinstance(source_file, Path):
            source_file = fallback_source
        bound_scenarios.append(
            _ScenarioSourceMapping(
                scenario,
                source_file=source_file,
                manifest_sources=binding,
                source_row_sha256=scenario_mapping_sha256(scenario),
            )
        )
    return bound_scenarios


def scenario_mapping_sha256(scenario: Mapping[str, Any]) -> str | None:
    """Hash one expanded scenario mapping with deterministic JSON encoding.

    The digest binds the normalized row values to the source manifest closure. A value that
    cannot be represented as finite JSON receives no identity and therefore cannot support
    oracle classification.

    Returns:
        SHA-256 hex digest, or ``None`` when the mapping is not canonical finite JSON.
    """
    try:
        canonical = json.dumps(
            dict(scenario),
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
    except (TypeError, ValueError):
        return None
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def scenario_manifest_sources_sha256(scenario: Mapping[str, Any], matrix_path: Path) -> str | None:
    """Hash the matrix and its includes as parsed, using paths relative to the matrix.

    Returns:
        The source digest, or None if the scenario carries no parse-time binding.
    """
    binding = getattr(scenario, "_scenario_manifest_sources", None)
    if binding is None:
        return None
    parent = matrix_path.resolve().parent
    return scenario_mapping_sha256({os.path.relpath(path, parent): sha for path, sha in binding})


def _load_scenarios_recursive(
    path: Path,
    *,
    visited: set[Path],
    root: Path,
    map_search_paths: list[Path] | None = None,
    collector: _ScenarioValidationCollector | None = None,
    manifest_sources: list[ScenarioManifestSource] | None = None,
) -> list[Mapping[str, Any]]:
    """Load scenarios from path, expanding any include references.

    Returns:
        list[Mapping[str, Any]]: Combined scenario entries.
    """
    resolved = path.resolve()
    issues_before = collector.issue_count if collector is not None else 0
    source_sink = collector.manifest_sources if collector is not None else manifest_sources
    if resolved in visited:
        raise ValueError(f"Scenario include cycle detected at '{resolved}'.")
    visited.add(resolved)
    try:
        frozen_digest = _FROZEN_0_0_8_MATRICES.get(resolved.name)
        data, content_sha256 = _load_yaml_for_scenario_expansion(
            resolved,
            capture_digest=source_sink is not None or frozen_digest is not None,
        )
        if source_sink is not None:
            source_sink.append(
                ScenarioManifestSource(resolved, data, content_sha256=content_sha256)
            )
        scenarios, includes, local_map_search_paths = _load_scenario_manifest(
            data,
            source=resolved,
        )
        if collector is not None:
            collector.raw_entry_count += len(scenarios)
        combined: list[Mapping[str, Any]] = []
        inherited_search_paths = map_search_paths or []
        effective_search_paths = _merge_map_search_paths(
            inherited_search_paths,
            local_map_search_paths,
        )
        for include_path in includes:
            try:
                combined.extend(
                    _load_scenarios_recursive(
                        include_path,
                        visited=visited,
                        root=root,
                        map_search_paths=effective_search_paths,
                        collector=collector,
                        manifest_sources=manifest_sources,
                    )
                )
            except (OSError, ValueError, RuntimeError, TypeError, yaml.YAMLError) as exc:
                if collector is None:
                    raise
                collector.load_issues.append(
                    ScenarioEntryIssue(
                        source=include_path.resolve(),
                        index=None,
                        message=str(exc),
                    )
                )
        combined.extend(
            _normalize_scenarios(
                scenarios,
                source=resolved,
                root=root,
                map_search_paths=effective_search_paths,
                collector=collector,
            )
        )
        if isinstance(data, Mapping):
            data = _bind_frozen_scenario_plant(data, frozen_digest, content_sha256)
            combined = _apply_scenario_selection(
                combined,
                data=data,
                source=resolved,
                collector=collector,
            )
            combined = _apply_scenario_overrides(
                combined,
                data=data,
                source=resolved,
                root=root,
                map_search_paths=effective_search_paths,
                collector=collector,
            )
            combined = _apply_scenario_overrides_by_name(
                combined,
                data=data,
                source=resolved,
                root=root,
                map_search_paths=effective_search_paths,
                collector=collector,
            )
        if not combined:
            if collector is not None and collector.issue_count > issues_before:
                return []
            raise ValueError(f"Scenario config missing scenarios: {resolved}")
        return combined
    finally:
        visited.remove(resolved)


def _resolve_includes(data: Mapping[str, Any], *, source: Path) -> list[Path]:
    """Resolve include entries into absolute paths.

    Returns:
        list[Path]: Absolute include paths.
    """
    raw = data.get("includes") or data.get("include") or data.get("scenario_files")
    if raw is None:
        return []
    if isinstance(raw, (str, Path)):
        entries = [raw]
    elif isinstance(raw, list):
        entries = raw
    else:
        raise ValueError(f"Include list must be a list or string in '{source}'.")
    includes: list[Path] = []
    for entry in entries:
        if not isinstance(entry, (str, Path)):
            raise ValueError(f"Include entry '{entry}' must be a string in '{source}'.")
        candidate = Path(entry)
        if not candidate.is_absolute():
            candidate = (source.parent / candidate).resolve()
        if candidate.is_dir():
            raise ValueError(
                f"Include entry '{entry}' resolves to a directory; "
                f"list scenario files explicitly in '{source}'."
            )
        includes.append(candidate)
    return includes


def _resolve_scenario_selection(data: Mapping[str, Any], *, source: Path) -> list[str]:
    """Resolve explicit scenario selection names from a manifest.

    Returns:
        list[str]: Ordered scenario names to keep.
    """
    raw = data.get("select_scenarios")
    if raw is None:
        return []
    if isinstance(raw, (str, Path)):
        entries = [raw]
    elif isinstance(raw, list):
        entries = raw
    else:
        raise ValueError(f"select_scenarios must be a list or string in '{source}'.")
    selected: list[str] = []
    seen: set[str] = set()
    for entry in entries:
        if not isinstance(entry, (str, Path)):
            raise ValueError(f"select_scenarios entry '{entry}' must be a string in '{source}'.")
        name = str(entry).strip()
        if not name:
            raise ValueError(f"select_scenarios entry must not be empty in '{source}'.")
        key = name.lower()
        if key in seen:
            raise ValueError(f"Duplicate select_scenarios entry '{name}' in '{source}'.")
        seen.add(key)
        selected.append(name)
    if not selected:
        raise ValueError(f"select_scenarios must not be empty in '{source}'.")
    return selected


def _apply_scenario_selection(
    scenarios: list[Mapping[str, Any]],
    *,
    data: Mapping[str, Any],
    source: Path,
    collector: _ScenarioValidationCollector | None = None,
) -> list[Mapping[str, Any]]:
    """Apply explicit scenario selection after manifest expansion.

    Returns:
        list[Mapping[str, Any]]: Filtered scenarios in selector order.
    """
    selected_names = _resolve_scenario_selection(data, source=source)
    if not selected_names:
        return scenarios

    scenario_map: dict[str, Mapping[str, Any]] = {}
    for idx, scenario in enumerate(scenarios):
        try:
            name = _scenario_identifier(scenario, source=source, index=idx)
        except (TypeError, ValueError) as exc:
            if collector is None:
                raise
            collector.entry_issues.append(
                ScenarioEntryIssue(source=source, index=idx, message=str(exc), entry=scenario)
            )
            continue
        key = name.lower()
        if key in scenario_map:
            raise ValueError(
                f"Duplicate scenario name '{name}' in '{source}' prevents select_scenarios."
            )
        scenario_map[key] = scenario

    selected: list[Mapping[str, Any]] = []
    for name in selected_names:
        key = name.lower()
        if key not in scenario_map:
            raise ValueError(f"Unknown select_scenarios entry '{name}' in '{source}'.")
        selected.append(scenario_map[key])
    return selected


def _resolve_scenario_overrides(
    data: Mapping[str, Any],
    *,
    source: Path,
) -> Mapping[str, Any]:
    """Resolve manifest-wide scenario overrides.

    Returns:
        Mapping[str, Any]: Nested override mapping applied to each expanded
            scenario.
    """
    raw = data.get("scenario_overrides")
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        raise ValueError(f"scenario_overrides must be a mapping in '{source}'.")
    return raw


def _deep_merge_mapping(base: Mapping[str, Any], overrides: Mapping[str, Any]) -> dict[str, Any]:
    """Iteratively merge a nested override mapping into a scenario mapping.

    Iterative implementation avoids stack exhaustion on deeply nested override
    payloads from external manifests.

    Returns:
        dict[str, Any]: Deep-merged mapping with override values taking
            precedence.
    """
    merged: dict[str, Any] = deepcopy(dict(base))
    stack: list[tuple[dict[str, Any], Mapping[str, Any]]] = [(merged, overrides)]
    while stack:
        target, source = stack.pop()
        for key, value in source.items():
            current = target.get(key)
            if isinstance(current, Mapping) and isinstance(value, Mapping):
                nested = dict(current)
                target[key] = nested
                stack.append((nested, value))
            else:
                target[key] = deepcopy(value)
    return merged


def _scenario_validation_source(scenario: Mapping[str, Any], fallback: Path) -> Path:
    """Return an expanded row's source manifest, or the current manifest."""
    source_file = getattr(scenario, "_scenario_source_file", fallback)
    return source_file if isinstance(source_file, Path) else fallback


def _apply_scenario_overrides(
    scenarios: list[Mapping[str, Any]],
    *,
    data: Mapping[str, Any],
    source: Path,
    root: Path,
    map_search_paths: list[Path],
    collector: _ScenarioValidationCollector | None = None,
) -> list[Mapping[str, Any]]:
    """Apply manifest-wide nested overrides after include expansion.

    Returns:
        list[Mapping[str, Any]]: Scenario list with overrides applied to each
            scenario.
    """
    overrides = _resolve_scenario_overrides(data, source=source)
    if not overrides:
        return scenarios
    merged = [_deep_merge_mapping(scenario, overrides) for scenario in scenarios]
    merged = [
        _ScenarioSourceMapping(
            scenario,
            source_file=_scenario_validation_source(original, source),
        )
        for original, scenario in zip(scenarios, merged, strict=True)
    ]
    return _normalize_scenarios(
        merged,
        source=source,
        root=root,
        map_search_paths=map_search_paths,
        collector=collector,
    )


def _resolve_scenario_overrides_by_name(
    data: Mapping[str, Any],
    *,
    source: Path,
) -> Mapping[str, Mapping[str, Any]]:
    """Resolve per-scenario override blocks keyed by scenario name.

    Returns:
        Mapping[str, Mapping[str, Any]]: Nested override mappings to apply to
            matching expanded scenario names.
    """
    raw = data.get("scenario_overrides_by_name")
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        raise ValueError(f"scenario_overrides_by_name must be a mapping in '{source}'.")

    overrides: dict[str, Mapping[str, Any]] = {}
    seen_names: dict[str, str] = {}
    for name, payload in raw.items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError(
                f"scenario_overrides_by_name keys must be non-empty strings in '{source}'."
            )
        resolved_name = name.strip()
        name_key = resolved_name.lower()
        if name_key in seen_names:
            raise ValueError(
                "Duplicate case-insensitive scenario_overrides_by_name entries "
                f"in '{source}': {seen_names[name_key]}, {resolved_name}"
            )
        if not isinstance(payload, Mapping):
            raise ValueError(
                f"scenario_overrides_by_name entry '{name}' must be a mapping in '{source}'."
            )
        seen_names[name_key] = resolved_name
        overrides[resolved_name] = payload
    return overrides


def _apply_scenario_overrides_by_name(
    scenarios: list[Mapping[str, Any]],
    *,
    data: Mapping[str, Any],
    source: Path,
    root: Path,
    map_search_paths: list[Path],
    collector: _ScenarioValidationCollector | None = None,
) -> list[Mapping[str, Any]]:
    """Apply nested overrides to specific scenario names after expansion.

    Returns:
        list[Mapping[str, Any]]: Scenario list with matching named overrides
            applied.
    """
    overrides_by_name = _resolve_scenario_overrides_by_name(data, source=source)
    if not overrides_by_name:
        return scenarios

    unused = {name.lower(): name for name in overrides_by_name}
    target_keys = set(unused)
    merged: list[Mapping[str, Any]] = []
    applied_targets: set[str] = set()
    for index, scenario in enumerate(scenarios):
        try:
            name = _scenario_identifier(scenario, source=source, index=index)
        except (TypeError, ValueError) as exc:
            if collector is None:
                raise
            collector.entry_issues.append(
                ScenarioEntryIssue(source=source, index=index, message=str(exc), entry=scenario)
            )
            merged.append(scenario)
            continue
        key = name.lower()
        if key in target_keys and key in applied_targets:
            raise ValueError(
                f"Duplicate scenario name '{name}' in '{source}' prevents "
                "scenario_overrides_by_name."
            )
        if key in target_keys:
            applied_targets.add(key)
        override_name = unused.pop(key, None)
        if override_name is None:
            merged.append(scenario)
            continue
        merged_scenario = _deep_merge_mapping(scenario, overrides_by_name[override_name])
        merged_scenario = _ScenarioSourceMapping(
            merged_scenario,
            source_file=_scenario_validation_source(scenario, source),
        )
        merged.append(merged_scenario)

    if unused:
        unknown = ", ".join(sorted(unused.values()))
        raise ValueError(
            f"Unknown scenario_overrides_by_name entr{'y' if len(unused) == 1 else 'ies'} "
            f"in '{source}': {unknown}"
        )

    return _normalize_scenarios(
        merged,
        source=source,
        root=root,
        map_search_paths=map_search_paths,
        collector=collector,
    )


def _scenario_identifier(
    scenario: Mapping[str, Any],
    *,
    source: Path,
    index: int,
) -> str:
    """Return the stable scenario identifier used for selection and deduping."""
    name = scenario.get("name") or scenario.get("scenario_id")
    if name is None:
        raise ValueError(f"Scenario entry {index} in '{source}' is missing a name or scenario_id.")
    if not isinstance(name, str):
        raise ValueError(f"Scenario name must be a string in '{source}' at index {index}.")
    normalized = name.strip()
    if not normalized:
        raise ValueError(
            f"Scenario name must be a non-empty string in '{source}' at index {index}."
        )
    return normalized


def _resolve_map_search_paths(data: Mapping[str, Any], *, source: Path) -> list[Path]:
    """Resolve optional map search paths for the scenario manifest.

    Returns:
        list[Path]: Resolved search paths.
    """
    raw = data.get("map_search_paths")
    if raw is None:
        return []
    if isinstance(raw, (str, Path)):
        entries = [raw]
    elif isinstance(raw, list):
        entries = raw
    else:
        raise ValueError(f"map_search_paths must be a list or string in '{source}'.")
    resolved: list[Path] = []
    base_root = source.parent
    for entry in entries:
        if not isinstance(entry, (str, Path)):
            raise ValueError(f"map_search_paths entry '{entry}' must be a string in '{source}'.")
        candidate = Path(entry)
        if not candidate.is_absolute():
            candidate = (base_root / candidate).resolve()
        if not candidate.exists():
            logger.warning("map_search_paths entry does not exist: {}", candidate)
            continue
        resolved.append(candidate)
    return resolved


def _merge_map_search_paths(*path_groups: list[Path]) -> list[Path]:
    """Combine map search paths while preserving order and removing duplicates.

    Returns:
        list[Path]: Deduplicated search paths in first-seen order.
    """
    merged: list[Path] = []
    seen: set[Path] = set()
    for group in path_groups:
        for path in group:
            resolved = path.resolve()
            if resolved in seen:
                continue
            seen.add(resolved)
            merged.append(resolved)
    return merged


def _resolve_map_registry_path() -> Path | None:
    """Resolve the map registry path from the environment or repo default.

    Returns:
        Path | None: Path to the registry file, or None if unavailable.
    """
    override = os.getenv(_MAP_REGISTRY_ENV)
    if override:
        return Path(override).expanduser()
    repo_root = Path(__file__).resolve().parents[2]
    return repo_root / _MAP_REGISTRY_PATH


def _iter_registry_mapping(entries: Mapping[str, Any]) -> Iterable[tuple[str, Mapping[str, Any]]]:
    """Yield map_id/path pairs from a mapping-form registry.

    Yields:
        tuple[str, Mapping[str, Any]]: Map id and normalized row data.
    """
    for map_id, map_path in entries.items():
        if map_id == "version":
            continue
        if not isinstance(map_path, str):
            logger.warning("Skipping map registry entry '{}' with non-string path.", map_id)
            continue
        yield str(map_id), {"map_id": str(map_id), "path": map_path}


def _iter_registry_list(entries: list[Any]) -> Iterable[tuple[str, Mapping[str, Any]]]:
    """Yield map_id/path pairs from a list-form registry.

    Yields:
        tuple[str, Mapping[str, Any]]: Map id and normalized row data.
    """
    for entry in entries:
        if not isinstance(entry, Mapping):
            logger.warning("Skipping non-mapping map registry entry: {}", entry)
            continue
        map_id = entry.get("map_id") or entry.get("id")
        map_path = entry.get("path") or entry.get("map_file")
        if not isinstance(map_id, str) or not isinstance(map_path, str):
            logger.warning("Skipping invalid map registry entry: {}", entry)
            continue
        yield map_id, entry


def _iter_map_registry_entries(
    data: Mapping[str, Any],
    *,
    registry_path: Path,
) -> Iterable[tuple[str, Mapping[str, Any]]]:
    """Yield map registry entries from the loaded registry data.

    Yields:
        tuple[str, Mapping[str, Any]]: Map id and row entries.
    """
    entries = data.get("maps", data if "maps" not in data else None)
    if isinstance(entries, Mapping):
        yield from _iter_registry_mapping(entries)
        return
    if isinstance(entries, list):
        yield from _iter_registry_list(entries)
        return
    raise ValueError(f"Map registry '{registry_path}' has invalid format.")


def _register_map_entry(
    registry: dict[str, _MapRegistryEntry],
    *,
    map_id: str,
    row: Mapping[str, Any],
    registry_path: Path,
) -> None:
    """Insert a map registry entry, resolving relative paths."""
    key = map_id.strip()
    if not key:
        raise ValueError(f"Map registry entry in '{registry_path}' has empty map_id.")
    if key in registry:
        raise ValueError(f"Duplicate map_id '{key}' in map registry '{registry_path}'.")
    map_path = row.get("path") or row.get("map_file")
    if not isinstance(map_path, str):
        raise ValueError(f"Map registry entry '{key}' in '{registry_path}' has invalid path.")
    candidate = Path(map_path)
    if not candidate.is_absolute():
        candidate = (registry_path.parent / candidate).resolve()
    registry[key] = _MapRegistryEntry(
        map_id=key,
        path=candidate,
        capabilities=_coerce_capabilities(row.get("capabilities")),
        source_sha256=row.get("source_sha256")
        if isinstance(row.get("source_sha256"), str)
        else None,
        role=row.get("role") if isinstance(row.get("role"), str) else None,
        profile=row.get("profile") if isinstance(row.get("profile"), str) else None,
        limitations=_coerce_limitations(row.get("limitations")),
        validation_status=_coerce_validation_status(row.get("validation")),
    )


def _coerce_capabilities(raw: Any) -> Mapping[str, bool] | None:
    """Return boolean capability fields from a registry row, if present."""
    if not isinstance(raw, Mapping):
        return None
    return {
        key: value for key, value in raw.items() if isinstance(key, str) and isinstance(value, bool)
    }


def _coerce_limitations(raw: Any) -> tuple[str, ...]:
    """Return stable limitation labels from a registry row."""
    if not isinstance(raw, list):
        return ()
    return tuple(str(item) for item in raw if isinstance(item, str))


def _coerce_validation_status(raw: Any) -> str | None:
    """Return the catalog validation status string, if present."""
    if not isinstance(raw, Mapping):
        return None
    status = raw.get("status")
    return status if isinstance(status, str) else None


def _sha256_file(path: Path) -> str:
    """Return the SHA-256 digest for a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_catalog_header(data: Mapping[str, Any], *, registry_path: Path) -> None:
    """Fail closed when a v2 catalog has stale schema/parser headers."""
    version = data.get("version")
    if version != 2:
        return
    if data.get("schema") != _MAP_CATALOG_SCHEMA:
        raise ValueError(
            f"Map registry '{registry_path}' has stale schema "
            f"{data.get('schema')!r}; expected {_MAP_CATALOG_SCHEMA}."
        )
    if data.get("parser_version") != _MAP_CATALOG_PARSER_VERSION:
        raise ValueError(
            f"Map registry '{registry_path}' has stale parser_version "
            f"{data.get('parser_version')!r}; expected {_MAP_CATALOG_PARSER_VERSION}."
        )


@lru_cache(maxsize=4)
def _load_map_registry(path: Path | None = None) -> dict[str, _MapRegistryEntry]:
    """Load map registry entries, returning map_id -> catalog entry.

    Returns:
        dict[str, _MapRegistryEntry]: Map registry map_id to resolved catalog entries.
    """
    registry_path = path or _resolve_map_registry_path()
    if registry_path is None or not registry_path.exists():
        return {}
    data = yaml.safe_load(registry_path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, Mapping):
        raise ValueError(f"Map registry '{registry_path}' must contain a mapping.")
    _validate_catalog_header(data, registry_path=registry_path)
    registry: dict[str, _MapRegistryEntry] = {}
    for map_id, row in _iter_map_registry_entries(data, registry_path=registry_path):
        _register_map_entry(
            registry,
            map_id=map_id,
            row=row,
            registry_path=registry_path,
        )
    return registry


def _resolve_map_id(
    map_id: str,
    *,
    map_registry: Mapping[str, _MapRegistryEntry],
    source: Path,
    required_profile: str = _DEFAULT_MAP_PROFILE,
) -> Path:
    """Resolve a map_id to a filesystem path using the registry.

    Returns:
        Path: Absolute path to the map file.
    """
    if not map_registry:
        raise ValueError(
            f"Scenario in '{source}' references map_id '{map_id}', but the map registry is empty."
        )
    if map_id not in map_registry:
        raise ValueError(f"Unknown map_id '{map_id}' in '{source}'.")
    entry = map_registry[map_id]
    if not entry.path.exists():
        raise ValueError(f"Map registry entry '{map_id}' points to missing file: {entry.path}")
    _validate_map_catalog_entry(
        entry,
        source=source,
        required_profile=required_profile,
    )
    return entry.path


def resolve_map_id(
    map_id: str,
    *,
    source: str | Path,
    required_profile: str = _DEFAULT_MAP_PROFILE,
) -> Path:
    """Resolve a scenario ``map_id`` through the canonical map registry.

    Args:
        map_id: Registry identifier to resolve.
        source: Scenario or manifest path used in error messages.
        required_profile: Capability profile required by the scenario.

    Returns:
        Path: Existing map path registered for ``map_id``.
    """
    return _resolve_map_id(
        map_id.strip(),
        map_registry=_load_map_registry(),
        source=Path(source),
        required_profile=required_profile,
    )


def _validate_map_catalog_entry(
    entry: _MapRegistryEntry,
    *,
    source: Path,
    required_profile: str,
) -> None:
    """Validate a resolved catalog entry for a requested map profile."""
    if entry.source_sha256 is not None and _sha256_file(entry.path) != entry.source_sha256:
        raise ValueError(
            f"Scenario in '{source}' requested profile '{required_profile}' for map_id "
            f"'{entry.map_id}', but registry source_sha256 is stale for {entry.path}."
        )
    if entry.capabilities is None:
        return
    required_capability = _MAP_PROFILE_CAPABILITIES.get(required_profile)
    if required_capability is None:
        raise ValueError(
            f"Scenario in '{source}' requested unknown map profile '{required_profile}' "
            f"for map_id '{entry.map_id}'."
        )
    if entry.capabilities.get(required_capability):
        return
    raise ValueError(
        f"Scenario in '{source}' requested profile '{required_profile}' for map_id "
        f"'{entry.map_id}', but missing capability '{required_capability}' for {entry.path}. "
        f"catalog_status={entry.validation_status or 'unknown'}; "
        f"role={entry.role or 'unknown'}; profile={entry.profile or 'unknown'}; "
        f"limitations={list(entry.limitations)}"
    )


def _normalize_scenarios(
    scenarios: list[Any],
    *,
    source: Path,
    root: Path,
    map_search_paths: list[Path],
    collector: _ScenarioValidationCollector | None = None,
) -> list[Mapping[str, Any]]:
    """Filter and validate scenario mappings while preserving order.

    Returns:
        list[Mapping[str, Any]]: Normalized scenario entries.
    """
    map_registry: dict[str, _MapRegistryEntry] = {}
    if any(isinstance(entry, Mapping) and entry.get("map_id") for entry in scenarios):
        map_registry = _load_map_registry()
    normalized: list[Mapping[str, Any]] = []
    for idx, scenario in enumerate(scenarios):
        scenario_source = _scenario_validation_source(scenario, source)
        if not isinstance(scenario, Mapping):
            error_message = (
                f"Scenario entry {idx} in '{source}' must be a mapping; "
                f"got {type(scenario).__name__}."
            )
            if collector is None:
                raise ValueError(error_message)
            collector.entry_issues.append(
                ScenarioEntryIssue(
                    source=source,
                    index=idx,
                    message=error_message,
                    entry=scenario,
                )
            )
            continue
        try:
            _validate_scenario_entry(scenario, source=source, index=idx)
            normalized_scenario = _rebase_scenario_paths(
                scenario,
                source=source,
                root=root,
                map_search_paths=map_search_paths,
                map_registry=map_registry,
            )
            normalized.append(
                _ScenarioSourceMapping(normalized_scenario, source_file=scenario_source)
            )
        except (OSError, TypeError, ValueError, RuntimeError, yaml.YAMLError) as exc:
            if collector is None:
                raise
            collector.entry_issues.append(
                ScenarioEntryIssue(
                    source=source,
                    index=idx,
                    message=str(exc),
                    entry=scenario,
                )
            )
            # Keep malformed mappings available for the validator and asset
            # classifier; only non-mapping rows are omitted from the expanded
            # mapping list because they cannot produce a scenario summary.
            normalized.append(_ScenarioSourceMapping(dict(scenario), source_file=scenario_source))
    return normalized


def _validate_scenario_entry(
    scenario: Mapping[str, Any],
    *,
    source: Path,
    index: int,
) -> None:
    """Emit helpful errors/warnings for common schema expectations."""
    name = scenario.get("name") or scenario.get("scenario_id")
    if name is None:
        logger.warning("Scenario entry {} in '{}' is missing a name or scenario_id.", index, source)
    elif not isinstance(name, str):
        raise ValueError(f"Scenario name must be a string in '{source}' at index {index}.")

    _validate_map_reference(scenario, name=name, source=source, index=index)
    _resolve_required_map_profile(scenario, source=source)
    _validate_optional_mapping(scenario, key="simulation_config", source=source, index=index)
    _validate_optional_mapping(scenario, key="robot_config", source=source, index=index)
    _validate_optional_mapping(scenario, key="observation_visibility", source=source, index=index)
    _validate_optional_mapping(scenario, key="metadata", source=source, index=index)
    _validate_platform_semantics(scenario, source=source, index=index)
    _validate_seed_list(scenario, source=source, index=index)


def _validate_map_reference(
    scenario: Mapping[str, Any],
    *,
    name: str | None,
    source: Path,
    index: int,
) -> None:
    """Validate that a scenario has a usable map reference shape."""
    map_id = scenario.get("map_id")
    map_file = scenario.get("map_file")
    if map_id is None and map_file is None:
        logger.warning("Scenario '{}' in '{}' has no map_file or map_id.", name or index, source)
        return
    if map_id is not None:
        if not isinstance(map_id, str) or not map_id.strip():
            raise ValueError(f"map_id must be a non-empty string in '{source}' at index {index}.")
    if map_file is not None and not isinstance(map_file, str):
        raise ValueError(f"map_file must be a string in '{source}' at index {index}.")
    if map_id is not None and map_file is not None:
        logger.warning(
            "Scenario '{}' in '{}' defines both map_id and map_file; map_id will be used.",
            name or index,
            source,
        )


def _resolve_required_map_profile(
    scenario: Mapping[str, Any],
    *,
    source: Path,
) -> str:
    """Resolve the capability profile a scenario requires from a map_id row.

    Returns:
        str: Required map capability profile.
    """
    raw = scenario.get("required_map_profile") or scenario.get("map_profile")
    if raw is None:
        return _DEFAULT_MAP_PROFILE
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(f"required_map_profile must be a non-empty string in '{source}'.")
    profile = raw.strip()
    if profile not in _MAP_PROFILE_CAPABILITIES:
        raise ValueError(f"Unknown required_map_profile '{profile}' in '{source}'.")
    return profile


def _rebase_scenario_paths(
    scenario: Mapping[str, Any],
    *,
    source: Path,
    root: Path,
    map_search_paths: list[Path],
    map_registry: Mapping[str, _MapRegistryEntry],
) -> Mapping[str, Any]:
    """Rewrite relative map paths to be relative to the root scenario file.

    A relative ``map_file`` in an included manifest resolves beside that manifest first.
    When a different file with the same relative path also exists beside the root
    manifest, the reference is ambiguous and rejected instead of silently picking one.

    Returns:
        Mapping[str, Any]: Scenario entry with rebased paths when applicable.

    Raises:
        ValueError: If an included scenario's relative map path names two different files.
    """
    search_root = root if root.is_dir() else root.parent
    map_id = scenario.get("map_id")
    if isinstance(map_id, str) and map_id.strip():
        resolved = _resolve_map_id(
            map_id,
            map_registry=map_registry,
            source=source,
            required_profile=_resolve_required_map_profile(scenario, source=source),
        )
        rel = os.path.relpath(resolved, search_root)
        updated = dict(scenario)
        updated["map_file"] = Path(rel).as_posix()
        return _rebase_route_override_path(updated, source=source)

    map_file = scenario.get("map_file")
    if not isinstance(map_file, str):
        return _rebase_route_override_path(scenario, source=source)
    candidate = Path(map_file)
    if candidate.is_absolute():
        return _rebase_route_override_path(scenario, source=source)
    probe = (search_root / candidate).resolve()
    if source.parent != search_root:
        abs_target = (source.parent / candidate).resolve()
        if abs_target.exists():
            if probe.exists() and probe != abs_target:
                raise ValueError(
                    f"Scenario {scenario.get('name')!r} in {source}: map_file {map_file!r} is "
                    f"ambiguous; it exists beside the including manifest ({abs_target}) and "
                    f"beside the root manifest ({probe}). Rename one file or use a path that "
                    "names only one of them."
                )
            rel = os.path.relpath(abs_target, search_root)
            updated = dict(scenario)
            updated["map_file"] = Path(rel).as_posix()
            return _rebase_route_override_path(updated, source=source)
    if probe.exists():
        return _rebase_route_override_path(scenario, source=source)
    resolved = _resolve_map_with_search_paths(
        map_file,
        map_search_paths=map_search_paths,
        root=search_root,
        source=source,
    )
    if resolved is None:
        _emit_map_resolution_error(
            map_file,
            map_search_paths=map_search_paths,
            root=search_root,
            source=source,
        )
        return _rebase_route_override_path(scenario, source=source)
    rel = os.path.relpath(resolved, search_root)
    updated = dict(scenario)
    updated["map_file"] = Path(rel).as_posix()
    return _rebase_route_override_path(updated, source=source)


def _rebase_route_override_path(
    scenario: Mapping[str, Any],
    *,
    source: Path,
) -> Mapping[str, Any]:
    """Rewrite relative route override paths to the root scenario manifest base.

    Returns:
        Mapping[str, Any]: Scenario entry with a rebased ``route_overrides_file`` when needed.
    """
    route_file = scenario.get("route_overrides_file")
    if not isinstance(route_file, str):
        return scenario
    candidate = Path(route_file)
    if candidate.is_absolute():
        return scenario
    abs_target = (source.parent / candidate).resolve()
    if not abs_target.exists():
        return scenario
    updated = dict(scenario)
    updated["route_overrides_file"] = abs_target.as_posix()
    return updated


def _resolve_map_with_search_paths(
    map_file: str,
    *,
    map_search_paths: list[Path],
    root: Path,
    source: Path,
) -> Path | None:
    """Resolve a map path relative to the manifest root or configured search paths.

    Returns:
        Path | None: Existing map path, or ``None`` when no candidate resolves.
    """
    candidate = Path(map_file)
    if candidate.is_absolute():
        return candidate if candidate.exists() else None
    probe = (root / candidate).resolve()
    if probe.exists():
        return probe
    for base in map_search_paths:
        probe = (base / candidate).resolve()
        if probe.exists():
            return probe
    logger.debug(
        "Map '{}' not resolved relative to '{}' or search paths from '{}'.",
        map_file,
        root,
        source,
    )
    return None


def _emit_map_resolution_error(
    map_file: str,
    *,
    map_search_paths: list[Path],
    root: Path,
    source: Path,
) -> None:
    """Log an actionable warning for a map path that could not be resolved."""
    search_desc = ", ".join(str(path) for path in map_search_paths) if map_search_paths else "-"
    logger.warning(
        "Could not resolve map_file '{}' from '{}'. Tried root '{}' and map_search_paths [{}]. "
        "Consider fixing the map_file path or setting map_search_paths in the manifest.",
        map_file,
        source,
        root,
        search_desc,
    )


def _validate_optional_mapping(
    scenario: Mapping[str, Any],
    *,
    key: str,
    source: Path,
    index: int,
) -> None:
    """Validate that an optional scenario section is a mapping when present."""
    value = scenario.get(key)
    if value is not None and not isinstance(value, Mapping):
        raise ValueError(f"{key} must be a mapping in '{source}' at index {index}.")


def _validate_seed_list(
    scenario: Mapping[str, Any],
    *,
    source: Path,
    index: int,
) -> None:
    """Validate optional scenario seed overrides."""
    seeds = scenario.get("seeds")
    if seeds is None:
        return
    if not isinstance(seeds, list):
        raise ValueError(f"seeds must be a list in '{source}' at index {index}.")
    if not all(isinstance(seed, int) for seed in seeds):
        raise ValueError(f"seeds must contain integers in '{source}' at index {index}.")


def _validate_platform_semantics(
    scenario: Mapping[str, Any],
    *,
    source: Path,
    index: int,
) -> None:
    """Validate optional platform hazard and keep-clear semantic metadata."""
    semantics = scenario.get("platform_semantics")
    if semantics is None:
        return
    if not isinstance(semantics, Mapping):
        raise ValueError(f"platform_semantics must be a mapping in '{source}' at index {index}.")

    status = semantics.get("status", "metadata_only")
    if status not in _PLATFORM_SEMANTIC_STATUSES:
        raise ValueError(
            f"platform_semantics.status must be one of "
            f"{sorted(_PLATFORM_SEMANTIC_STATUSES)} in '{source}' at index {index}."
        )

    regions = semantics.get("regions")
    if not isinstance(regions, list) or not regions:
        raise ValueError(
            f"platform_semantics.regions must be a non-empty list in '{source}' at index {index}."
        )
    for region_idx, region in enumerate(regions):
        _validate_platform_semantic_region(
            region,
            source=source,
            index=index,
            region_idx=region_idx,
        )


def _validate_platform_semantic_region(
    region: Any,
    *,
    source: Path,
    index: int,
    region_idx: int,
) -> None:
    """Validate one platform semantic region."""
    prefix = f"platform_semantics.regions[{region_idx}]"
    if not isinstance(region, Mapping):
        raise ValueError(f"{prefix} must be a mapping in '{source}' at index {index}.")
    region_id = region.get("id")
    if not isinstance(region_id, str) or not region_id.strip():
        raise ValueError(f"{prefix}.id must be a non-empty string in '{source}' at index {index}.")
    kind = region.get("kind")
    if kind not in _PLATFORM_SEMANTIC_KINDS:
        raise ValueError(
            f"{prefix}.kind must be one of {sorted(_PLATFORM_SEMANTIC_KINDS)} "
            f"in '{source}' at index {index}."
        )
    shape = region.get("shape")
    if shape not in _PLATFORM_SEMANTIC_SHAPES:
        raise ValueError(
            f"{prefix}.shape must be one of {sorted(_PLATFORM_SEMANTIC_SHAPES)} "
            f"in '{source}' at index {index}."
        )
    if shape == "polygon":
        _validate_platform_semantic_polygon(region, prefix=prefix, source=source, index=index)
    else:
        _validate_platform_semantic_bbox(region, prefix=prefix, source=source, index=index)


def _validate_platform_semantic_polygon(
    region: Mapping[str, Any],
    *,
    prefix: str,
    source: Path,
    index: int,
) -> None:
    """Validate polygon platform semantics and point coordinates."""
    points = region.get("points")
    if not isinstance(points, list) or len(points) < 3:
        raise ValueError(
            f"{prefix}.points must contain at least 3 points in '{source}' at index {index}."
        )
    for point_idx, point in enumerate(points):
        try:
            _coerce_point(point, f"{prefix}.points[{point_idx}]")
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{prefix}.points[{point_idx}] must be an [x, y] point.") from exc


def _validate_platform_semantic_bbox(
    region: Mapping[str, Any],
    *,
    prefix: str,
    source: Path,
    index: int,
) -> None:
    """Validate bounding-box platform semantics and coordinate ordering."""
    bounds = region.get("bounds")
    if not isinstance(bounds, (list, tuple)) or len(bounds) != 4:
        raise ValueError(f"{prefix}.bounds must be [min_x, min_y, max_x, max_y].")
    min_x, min_y, max_x, max_y = (float(value) for value in bounds)
    if min_x >= max_x or min_y >= max_y:
        raise ValueError(f"{prefix}.bounds must have min values below max values.")


def select_scenario(
    scenarios: list[Mapping[str, Any]],
    scenario_id: str | None,
) -> Mapping[str, Any]:
    """Return the scenario matching ``scenario_id`` or the first entry.

    Returns:
        Mapping[str, Any]: Selected scenario entry.
    """

    if scenario_id:
        for sc in scenarios:
            name = str(sc.get("name") or sc.get("scenario_id") or "").strip()
            if name.lower() == scenario_id.lower():
                return sc
        raise ValueError(f"Scenario id '{scenario_id}' not found in scenario config")
    return scenarios[0]


def _load_map_definition(map_path: str, geometry_contract: str = "legacy") -> MapDefinition | None:
    """Load the current map snapshot, using content rather than path as cache identity.

    Returns:
        MapDefinition | None: Parsed map definition for supported map formats.
    """
    definition, _source_sha256 = _load_map_definition_with_digest(
        map_path, geometry_contract=geometry_contract
    )
    return definition


def _load_map_definition_with_digest(
    map_path: str, *, geometry_contract: str = "legacy"
) -> tuple[MapDefinition | None, str | None]:
    """Load and convert one map using a content-bound cache key.

    The wrapper reads the source once to derive its content key. The cached parser
    reads a second immutable byte buffer, verifies that it has the same digest, and
    parses that buffer. A concurrent replacement therefore either retries against
    the new content or fails closed; it cannot return a stale path-only cache entry.

    Returns:
        Parsed map definition and the digest of the immutable bytes it parsed.
    """
    from robot_sf.nav.nav_types import (  # noqa: PLC0415
        SUPPORTED_GEOMETRY_CONTRACTS,
    )

    if geometry_contract not in SUPPORTED_GEOMETRY_CONTRACTS:
        raise ValueError(
            f"Unknown geometry_contract {geometry_contract!r} for map {map_path!r}. "
            f"Supported contracts: {sorted(SUPPORTED_GEOMETRY_CONTRACTS)}."
        )
    path = Path(map_path).resolve()
    for _attempt in range(3):
        try:
            source_bytes = path.read_bytes()
        except OSError:
            logger.warning("Scenario map file not found or unreadable: {}", path)
            return None, None
        content_sha256 = hashlib.sha256(source_bytes).hexdigest()
        try:
            snapshot = _load_map_definition_cached(str(path), geometry_contract, content_sha256)
        except _MapFileChangedDuringLoad:
            continue
        if snapshot is None:
            return None, content_sha256
        # Every caller gets a private copy, so no episode can change the map of the next one.
        return pickle.loads(snapshot), content_sha256
    logger.warning("Scenario map file changed repeatedly while loading: {}", path)
    return None, None


class _MapFileChangedDuringLoad(RuntimeError):
    """Signal a source replacement between the cache-key read and parser snapshot."""


@lru_cache(maxsize=256)
def _load_map_definition_cached(
    map_path: str,
    geometry_contract: str,
    content_sha256: str,
) -> bytes | None:
    """Parse a map snapshot, caching by path, geometry contract, and source digest.

    The cache holds the parsed map as pickled bytes, which cannot be changed in place;
    ``_load_map_definition_with_digest`` unpickles a private copy for each caller.

    The cache size is set to 256 to accommodate all unique maps across typical
    multi-scenario SAC training runs. ``classic_interactions.yaml`` alone
    references 12 distinct SVG maps; the previous ``maxsize=8`` caused
    repeated cache evictions and redundant SVG parsing whenever more than
    8 unique maps were active in the same training session.

    Returns:
        bytes | None: Pickled map definition, or ``None`` when the format is unsupported.
    """
    definition = _parse_map_definition_snapshot(map_path, geometry_contract, content_sha256)
    if definition is None:
        return None
    return pickle.dumps(definition, protocol=pickle.HIGHEST_PROTOCOL)


def _parse_map_definition_snapshot(
    map_path: str,
    geometry_contract: str,
    content_sha256: str,
) -> MapDefinition | None:
    """Parse one map file whose bytes must still match ``content_sha256``.

    Returns:
        MapDefinition | None: Parsed map definition for SVG maps, else ``None``.
    """

    from robot_sf.nav.map_config import serialize_map  # noqa: PLC0415
    from robot_sf.nav.nav_types import (  # noqa: PLC0415
        GEOMETRY_CONTRACT_LEGACY,
        SUPPORTED_GEOMETRY_CONTRACTS,
    )
    from robot_sf.nav.svg_map_parser import convert_map  # noqa: PLC0415

    if geometry_contract not in SUPPORTED_GEOMETRY_CONTRACTS:
        raise ValueError(
            f"Unknown geometry_contract {geometry_contract!r} for map {map_path!r}. "
            f"Supported contracts: {sorted(SUPPORTED_GEOMETRY_CONTRACTS)}."
        )

    path = Path(map_path)
    try:
        source_bytes = path.read_bytes()
    except OSError as exc:
        raise _MapFileChangedDuringLoad from exc
    if hashlib.sha256(source_bytes).hexdigest() != content_sha256:
        raise _MapFileChangedDuringLoad
    if path.suffix.lower() == ".svg":
        return convert_map(
            str(path), geometry_contract=geometry_contract, source_bytes=source_bytes
        )
    if path.suffix.lower() in {".json", ".yaml", ".yml"}:
        if geometry_contract != GEOMETRY_CONTRACT_LEGACY:
            raise ValueError(
                f"geometry_contract {geometry_contract!r} is only supported for SVG maps; "
                f"map {map_path!r} is {path.suffix.lower()} and uses the legacy map format."
            )
        data = yaml.safe_load(source_bytes.decode("utf-8"))
        if not isinstance(data, dict):
            logger.warning("Map definition '{}' must contain a mapping.", path)
            return None
        return serialize_map(data)
    logger.warning("Unsupported map extension '{}' for scenario maps", path.suffix)
    return None


def check_separate_conditions(scenario: Mapping[str, Any], *, replay: bool = False) -> None:
    """Reject mixed counter-experiments before constructing or replaying a world."""
    settings = scenario.get("simulation_config")
    if not isinstance(settings, Mapping):
        if settings is not None:
            raise ValueError("simulation_config must be a mapping")
        settings = {}
    conditions = []
    if replay:
        conditions.append("pedestrian replay")
    if "side_test" in scenario:
        conditions.append("side_test")
    if scenario.get("narrow_course") is not None:
        conditions.append("narrow_course")
    if scenario.get("_diagnostic_remove_pedestrian_actors"):
        conditions.append("empty scene")
    if "robot_route_again_margin_m" in settings or "robot_route_again_after_standing" in settings:
        conditions.append("route planning")
    if "interventions" in settings:
        conditions.append("interventions")
    if len(conditions) > 1:
        raise ValueError(f"Run as separate conditions: {', '.join(conditions)}")


def build_robot_config_from_scenario(
    scenario: Mapping[str, Any],
    *,
    scenario_path: Path,
    runtime_input_records: list[dict[str, str]] | None = None,
) -> RobotSimulationConfig:
    """Create a ``RobotSimulationConfig`` derived from a scenario definition.

    Args:
        scenario: A single scenario definition mapping, such as one returned by
            ``load_scenarios``.
        scenario_path: Path to the scenario YAML file, not its containing directory.
            Relative map and route-override references are resolved from
            ``scenario_path.parent``.
        runtime_input_records: Optional sink for exact map/route byte identities consumed
            while building the configuration.

    Returns:
        RobotSimulationConfig: Config populated with overrides and map pool.
    """

    from robot_sf.gym_env.unified_config import RobotSimulationConfig  # noqa: PLC0415

    _reject_required_platform_semantic_consumers(scenario)
    check_separate_conditions(scenario)

    config = RobotSimulationConfig()
    # Authored packets without a selector predate #10017. Preserve their
    # historical identity; an explicit override below can opt into the 0.1.0 law.
    config.sim_config.obstacle_force_law = {}
    consumed_inputs: list[dict[str, str]] | None = [] if runtime_input_records is not None else None
    simulation = scenario.get("simulation_config", {})
    course = scenario.get("narrow_course")
    if course is not None:
        simulation = dict(simulation)
        offset = simulation.pop("narrow_course_offset_m", 0.0)
    _apply_simulation_overrides(config, simulation)
    config.sim_config.frozen_wall_distance = has_verified_frozen_robot_plant(scenario)
    robot_overrides = scenario.get("robot_config") or {}
    _apply_robot_overrides(config, robot_overrides)
    if robot_overrides.get("legacy_release_0_0_8") is True:
        config.sim_config.prf_config.robot_radius = LEGACY_0_0_8_ROBOT_RADIUS
        config.sim_config.apf_config.robot_radius = LEGACY_0_0_8_ROBOT_RADIUS
    _apply_observation_visibility_overrides(
        config,
        scenario.get("observation_visibility"),
    )
    _apply_map_pool(config, scenario, scenario_path, consumed_inputs)
    if course is not None:
        from robot_sf.nav.narrow_course import bind_course  # noqa: PLC0415

        ((key, world),) = config.map_pool.map_defs.items()
        config.map_pool.map_defs[key] = bind_course(
            world, course, offset, config.robot_config.radius
        )
    _apply_generated_replay_runtime(config, scenario.get("generated_replay"))
    _apply_route_overrides(
        config,
        scenario.get("route_overrides_file"),
        scenario_path,
        consumed_inputs,
        scenario_id=_scenario_runtime_identity(scenario),
    )
    _apply_single_pedestrian_overrides(
        config,
        scenario.get("single_pedestrians"),
        default_hold_ref_point=_scenario_conflict_point(scenario),
    )
    _apply_social_group_overrides(config, scenario.get("social_groups"))
    if "_diagnostic_remove_pedestrian_actors" in scenario:
        if scenario.get("_diagnostic_remove_pedestrian_actors") is not True:
            raise ValueError("_diagnostic_remove_pedestrian_actors must be true when provided")
        _remove_pedestrian_actors_for_diagnostic_variant(config)
    if runtime_input_records is not None and consumed_inputs is not None:
        runtime_input_records.extend(consumed_inputs)
    _certify_authored_pedestrian_starts(config, scenario_id=_scenario_runtime_identity(scenario))
    return config


def _certify_authored_pedestrian_starts(config: RobotSimulationConfig, *, scenario_id: str) -> None:
    """Fail the scenario at load when an authored start violates robot clearance (#10644).

    Only the foundation speed model never moves authored starts; the frozen 0.0.8 path
    keeps its reset guard, so this check applies to the foundation model only.
    """
    from robot_sf.sim.pedestrian_speed_model import (  # noqa: PLC0415
        FOUNDATION_SPEED_MODEL,
        FOUNDATION_WALKER_DESIRED_SPEED_M_S,
        certify_authored_spawn_clearance,
    )

    sim_config = config.sim_config
    if sim_config.pedestrian_speed_model != FOUNDATION_SPEED_MODEL:
        return
    map_defs = getattr(getattr(config, "map_pool", None), "map_defs", None) or {}
    population_speed = (
        sim_config.desired_speed_mean
        if sim_config.desired_speed_mean is not None
        else FOUNDATION_WALKER_DESIRED_SPEED_M_S
    )
    for map_def in map_defs.values():
        certify_authored_spawn_clearance(
            map_def,
            scenario_id=scenario_id,
            robot_radius=float(config.robot_config.radius),
            ped_radius=float(sim_config.ped_radius),
            population_desired_speed=float(population_speed),
            arm=cast("str", sim_config.pedestrian_speed_arm),
            population_desired_speed_std=sim_config.desired_speed_std,
        )


def _remove_pedestrian_actors_for_diagnostic_variant(
    config: RobotSimulationConfig,
) -> None:
    """Remove effective pedestrian actors from a transient diagnostic config.

    Scenario-level empty overrides cannot remove actors authored by a map or generated
    replay, and a forced population can synthesize actors even at zero density. Clone the
    loaded maps before clearing explicit actors and planner-visible groups so cached map
    definitions remain unchanged.
    """
    map_pool = getattr(config, "map_pool", None)
    map_defs = getattr(map_pool, "map_defs", None)
    if not isinstance(map_defs, dict) or not map_defs:
        raise ValueError("actor-free diagnostic variant requires a loaded map pool")
    config.map_pool.map_defs = {
        map_id: _remove_map_pedestrian_actors(map_def) for map_id, map_def in map_defs.items()
    }
    difficulty = config.sim_config.difficulty
    if (
        not isinstance(difficulty, int)
        or isinstance(difficulty, bool)
        or not 0 <= difficulty < len(config.sim_config.ped_density_by_difficulty)
    ):
        raise ValueError("actor-free diagnostic variant has an unresolved difficulty index")
    config.sim_config.ped_density_by_difficulty[difficulty] = 0.0
    config.sim_config.population_size = None


def _remove_map_pedestrian_actors(map_def: MapDefinition) -> MapDefinition:
    """Clone one effective map and clear its explicit pedestrians and group context.

    Returns:
        A cloned map with no explicit pedestrian actors or social-group context.
    """
    clone = deepcopy(map_def)
    clone.single_pedestrians = []
    clone.social_groups = []
    return clone


def _scenario_runtime_identity(scenario: Mapping[str, Any]) -> str:
    """Return the stable scenario identifier used by runtime input records."""
    for key in ("name", "scenario_id", "id"):
        value = scenario.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return "unknown"


def _apply_generated_replay_runtime(config: RobotSimulationConfig, runtime: object) -> None:
    """Apply a generated-only trace replay block after its source map is loaded."""

    if runtime is None:
        return
    if config.map_pool is None or not config.map_pool.map_defs:
        raise ValueError("generated_replay requires a successfully loaded source map")
    from robot_sf.benchmark.scenario_generation.replay_adapter import (  # noqa: PLC0415
        apply_generated_replay_runtime,
    )

    map_name, source_map = next(iter(config.map_pool.map_defs.items()))
    config.map_pool.map_defs[map_name] = apply_generated_replay_runtime(source_map, runtime)


def _reject_required_platform_semantic_consumers(scenario: Mapping[str, Any]) -> None:
    """Fail closed when scenario semantics require consumers that do not exist yet."""
    semantics = scenario.get("platform_semantics")
    if not isinstance(semantics, Mapping):
        return
    if semantics.get("status", "metadata_only") == "require_consumers":
        raise NotImplementedError(
            "platform_semantics consumers are not implemented; use status='metadata_only' "
            "for provenance-only regions or add explicit planner/metric support."
        )


def _coerce_finite_float(value: Any, *, field_name: str) -> float:
    """Parse and validate a finite float value for scenario robot_config fields.

    Returns:
        float: Parsed finite float value.
    """
    parsed = float(value)
    if not math.isfinite(parsed):
        prefix = "" if "." in field_name else "robot_config."
        raise ValueError(f"{prefix}{field_name} must be finite.")
    return parsed


def _coerce_non_negative_float(value: Any, *, field_name: str) -> float:
    """Parse and validate a non-negative finite float for scenario robot_config fields.

    Returns:
        float: Parsed finite float value that is ``>= 0``.
    """
    parsed = _coerce_finite_float(value, field_name=field_name)
    if parsed < 0.0:
        prefix = "" if "." in field_name else "robot_config."
        raise ValueError(f"{prefix}{field_name} must be >= 0.")
    return parsed


def _coerce_positive_float(value: Any, *, field_name: str) -> float:
    """Parse and validate a positive finite float for scenario fields.

    Returns:
        float: Parsed finite float that is ``> 0``.
    """
    parsed = _coerce_finite_float(value, field_name=field_name)
    if parsed <= 0.0:
        prefix = "" if "." in field_name else "robot_config."
        raise ValueError(f"{prefix}{field_name} must be > 0.")
    return parsed


def _coerce_bool(value: Any, *, field_name: str) -> bool:
    """Coerce boolean-like override values with strict validation.

    Returns:
        bool: Parsed boolean value.
    """
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"true", "1", "yes", "y"}:
            return True
        if normalized in {"false", "0", "no", "n"}:
            return False
    prefix = "" if "." in field_name else "robot_config."
    raise ValueError(f"{prefix}{field_name} must be a boolean.")


def _apply_observation_visibility_overrides(
    config: RobotSimulationConfig,
    overrides: Mapping[str, Any] | None,
) -> None:
    """Apply planner-facing visibility limits from scenario YAML."""
    config.observation_visibility = resolve_observation_visibility(
        overrides, defaults=config.observation_visibility
    )


def resolve_observation_visibility(
    overrides: Mapping[str, Any] | None,
    *,
    defaults: ObservationVisibilitySettings | None = None,
) -> ObservationVisibilitySettings:
    """Resolve partial scenario overrides against the shared SocNav defaults.

    Returns:
        Validated settings shared by runtime observation generation and resume identity.
    """
    from robot_sf.gym_env.unified_config import ObservationVisibilitySettings  # noqa: PLC0415

    defaults = defaults if defaults is not None else ObservationVisibilitySettings()
    if overrides is None:
        return defaults
    if not isinstance(overrides, Mapping):
        raise ValueError("observation_visibility must be a mapping.")
    boolean_fields = {
        "enabled",
        "static_occlusion",
        "dynamic_occlusion",
        "include_track_ids",
        "memory_for_lost_pedestrians",
    }
    non_negative_fields = {
        "tracking_noise_std_m",
        "tracking_noise_std_mps",
        "lost_pedestrian_memory_horizon_s",
    }
    allowed = (
        boolean_fields
        | non_negative_fields
        | {
            "fov_degrees",
            "max_range_m",
            "ordering_tie_break",
            "tracking_config",
        }
    )
    unknown = sorted(set(overrides) - allowed)
    if unknown:
        raise ValueError(f"observation_visibility contains unknown keys: {', '.join(unknown)}.")

    values = dict(overrides)
    for key in boolean_fields & values.keys():
        values[key] = _coerce_bool(values[key], field_name=f"observation_visibility.{key}")
    if "fov_degrees" in values:
        values["fov_degrees"] = _coerce_positive_float(
            values["fov_degrees"], field_name="observation_visibility.fov_degrees"
        )
    if values.get("max_range_m") is not None:
        values["max_range_m"] = _coerce_positive_float(
            values["max_range_m"], field_name="observation_visibility.max_range_m"
        )
    for key in non_negative_fields & values.keys():
        values[key] = _coerce_non_negative_float(
            values[key], field_name=f"observation_visibility.{key}"
        )
    if "ordering_tie_break" in values and not isinstance(values["ordering_tie_break"], str):
        raise ValueError("observation_visibility.ordering_tie_break must be a string.")
    try:
        return replace(defaults, **values)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"observation_visibility.{exc}") from exc


def _robot_type_alias(raw: str) -> str:
    """Normalize scenario robot type aliases to canonical labels.

    Returns:
        str: Canonical robot type label.
    """
    robot_type = raw.lower()
    if robot_type in {"diff_drive", "diff", "differential"}:
        return "differential_drive"
    if robot_type in {"bicycle", "bike"}:
        return "bicycle_drive"
    if robot_type in {"omni", "omnidirectional"}:
        return "holonomic"
    return robot_type


def _reverse_robot_settings(overrides: Mapping[str, Any]) -> dict[str, Any]:
    """Parse the opt-in reverse fields shared by both drive models.

    Returns:
        Explicit reverse overrides, with missing fields omitted.
    """
    kwargs: dict[str, Any] = {}
    if "limited_reverse" in overrides:
        kwargs["limited_reverse"] = _coerce_bool(
            overrides["limited_reverse"], field_name="limited_reverse"
        )
    if "max_reverse_speed" in overrides:
        if isinstance(overrides["max_reverse_speed"], bool):
            raise ValueError("robot_config.max_reverse_speed must be finite and positive")
        kwargs["max_reverse_speed"] = _coerce_finite_float(
            overrides["max_reverse_speed"], field_name="max_reverse_speed"
        )
    return kwargs


def scenario_robot_radius(overrides: Mapping[str, Any]) -> float:
    """Resolve the radius while constructing a scenario's robot configuration.

    Returns:
        The scenario robot radius in metres.
    """
    if "radius" in overrides:
        return require_robot_radius(overrides["radius"])
    if overrides.get("legacy_release_0_0_8") is True:
        return LEGACY_0_0_8_ROBOT_RADIUS
    return DEFAULT_ROBOT_RADIUS


def _resolve_reverse_alias(kwargs: dict[str, Any], *, forward_cap: float) -> None:
    """Map the deprecated ``allow_backwards`` selector onto the one reverse switch.

    ``limited_reverse`` with ``max_reverse_speed`` is the canonical reverse switch
    (issue #10675). ``allow_backwards: true`` remains accepted as a deprecated
    alias for reverse at the forward cap and is completed in place, so planners
    that read either selector see the same plant. Contradictory pairs fail closed.

    Raises:
        ValueError: If the two selectors disagree.
    """
    from robot_sf.robot.reverse_drive import check_reverse_selectors  # noqa: PLC0415

    allow = kwargs.get("allow_backwards")
    limited = kwargs.get("limited_reverse")
    if allow is False and limited is True:
        raise ValueError(
            "contradictory reverse settings: allow_backwards=false with limited_reverse=true; "
            "drop allow_backwards and set limited_reverse and max_reverse_speed"
        )
    if allow is not True:
        return
    if limited is False:
        raise ValueError(
            "contradictory reverse settings: allow_backwards=true with limited_reverse=false; "
            "set limited_reverse=true and max_reverse_speed instead"
        )
    if limited is True or "max_reverse_speed" in kwargs:
        check_reverse_selectors(
            allow_backwards=True,
            limited_reverse=True,
            max_reverse_speed=kwargs.get("max_reverse_speed", 0.5),
            forward_cap=forward_cap,
        )
    else:
        logger.warning(
            "robot_config.allow_backwards is deprecated; read as limited_reverse=true with "
            "max_reverse_speed equal to the forward cap {} m/s (issue #10675)",
            forward_cap,
        )
    kwargs["limited_reverse"] = True
    kwargs["max_reverse_speed"] = float(forward_cap)


def _differential_robot_settings(overrides: Mapping[str, Any]) -> DifferentialDriveSettings:
    """Build differential-drive settings from scenario overrides.

    Returns:
        DifferentialDriveSettings: Parsed settings object.
    """
    from robot_sf.robot.differential_drive import DifferentialDriveSettings  # noqa: PLC0415

    kwargs: dict[str, Any] = {"radius": scenario_robot_radius(overrides)}
    if overrides.get("legacy_release_0_0_8") is True:
        kwargs.update(max_angular_speed=1.0, max_angular_accel=1.0, max_linear_accel=1.0)
        kwargs["max_linear_decel"] = None
    if "max_linear_speed" in overrides:
        kwargs["max_linear_speed"] = _coerce_finite_float(
            overrides["max_linear_speed"], field_name="max_linear_speed"
        )
    if "max_angular_speed" in overrides:
        kwargs["max_angular_speed"] = _coerce_finite_float(
            overrides["max_angular_speed"], field_name="max_angular_speed"
        )
    if "max_linear_accel" in overrides:
        kwargs["max_linear_accel"] = _coerce_finite_float(
            overrides["max_linear_accel"], field_name="max_linear_accel"
        )
    if "max_linear_decel" in overrides:
        kwargs["max_linear_decel"] = _coerce_finite_float(
            overrides["max_linear_decel"], field_name="max_linear_decel"
        )
    if "max_angular_accel" in overrides:
        kwargs["max_angular_accel"] = _coerce_finite_float(
            overrides["max_angular_accel"], field_name="max_angular_accel"
        )
    if "wheel_radius" in overrides:
        kwargs["wheel_radius"] = _coerce_finite_float(
            overrides["wheel_radius"], field_name="wheel_radius"
        )
    if "interaxis_length" in overrides:
        kwargs["interaxis_length"] = _coerce_finite_float(
            overrides["interaxis_length"], field_name="interaxis_length"
        )
    if "allow_backwards" in overrides:
        kwargs["allow_backwards"] = _coerce_bool(
            overrides["allow_backwards"],
            field_name="allow_backwards",
        )
    kwargs.update(_reverse_robot_settings(overrides))
    _resolve_reverse_alias(
        kwargs,
        forward_cap=kwargs.get("max_linear_speed", DifferentialDriveSettings.max_linear_speed),
    )
    return DifferentialDriveSettings(**kwargs)


def _bicycle_robot_settings(overrides: Mapping[str, Any]) -> BicycleDriveSettings:
    """Build bicycle-drive settings from scenario overrides.

    Returns:
        BicycleDriveSettings: Parsed settings object.
    """
    from robot_sf.robot.bicycle_drive import BicycleDriveSettings  # noqa: PLC0415

    kwargs: dict[str, Any] = {}
    if "radius" in overrides or overrides.get("legacy_release_0_0_8") is True:
        kwargs["radius"] = scenario_robot_radius(overrides)
    if "wheelbase" in overrides:
        kwargs["wheelbase"] = _coerce_finite_float(overrides["wheelbase"], field_name="wheelbase")
    if "max_steer" in overrides:
        kwargs["max_steer"] = _coerce_finite_float(overrides["max_steer"], field_name="max_steer")
    if "max_velocity" in overrides:
        kwargs["max_velocity"] = _coerce_finite_float(
            overrides["max_velocity"], field_name="max_velocity"
        )
    if "max_accel" in overrides:
        kwargs["max_accel"] = _coerce_finite_float(overrides["max_accel"], field_name="max_accel")
    if "max_decel" in overrides:
        kwargs["max_decel"] = _coerce_finite_float(overrides["max_decel"], field_name="max_decel")
    if "creep_speed" in overrides:
        kwargs["creep_speed"] = _coerce_non_negative_float(
            overrides["creep_speed"], field_name="creep_speed"
        )
    if "allow_backwards" in overrides:
        kwargs["allow_backwards"] = _coerce_bool(
            overrides["allow_backwards"],
            field_name="allow_backwards",
        )
    kwargs.update(_reverse_robot_settings(overrides))
    _resolve_reverse_alias(
        kwargs, forward_cap=kwargs.get("max_velocity", BicycleDriveSettings.max_velocity)
    )
    return BicycleDriveSettings(**kwargs)


def _holonomic_robot_settings(overrides: Mapping[str, Any]) -> HolonomicDriveSettings:
    """Build holonomic-drive settings from scenario overrides.

    Returns:
        HolonomicDriveSettings: Parsed settings object.
    """
    from robot_sf.robot.holonomic_drive import HolonomicDriveSettings  # noqa: PLC0415

    kwargs: dict[str, Any] = {}
    if "radius" in overrides or overrides.get("legacy_release_0_0_8") is True:
        kwargs["radius"] = scenario_robot_radius(overrides)
    if "max_speed" in overrides:
        kwargs["max_speed"] = _coerce_finite_float(overrides["max_speed"], field_name="max_speed")
    if "max_angular_speed" in overrides:
        kwargs["max_angular_speed"] = _coerce_finite_float(
            overrides["max_angular_speed"], field_name="max_angular_speed"
        )
    if "command_mode" in overrides:
        kwargs["command_mode"] = str(overrides["command_mode"]).strip().lower()
    return HolonomicDriveSettings(**kwargs)


def _apply_robot_overrides(
    config: RobotSimulationConfig,
    overrides: Mapping[str, Any] | None,
) -> None:
    """Apply optional scenario-level robot kinematics overrides."""
    if not isinstance(overrides, Mapping) or not overrides:
        return
    if "control_latency_s" in overrides:
        if isinstance(overrides["control_latency_s"], bool):
            raise ValueError("robot_config.control_latency_s must be a non-negative number.")
        latency_s = _coerce_non_negative_float(
            overrides["control_latency_s"], field_name="control_latency_s"
        )
        config.sim_config.action_latency_ms = latency_s * 1000.0
        config.sim_config._validate_action_latency_config()
    config.robot_config = scenario_robot_settings(overrides)


def scenario_robot_settings(
    overrides: Mapping[str, Any],
) -> DifferentialDriveSettings | BicycleDriveSettings | HolonomicDriveSettings:
    """Resolve effective robot settings for runtime construction and identity.

    Returns:
        Configured settings for the selected kinematic model.
    """
    raw_type = str(overrides.get("type", overrides.get("model", "differential_drive"))).strip()
    robot_type = _robot_type_alias(raw_type)
    if robot_type == "differential_drive":
        return _differential_robot_settings(overrides)
    if robot_type == "bicycle_drive":
        return _bicycle_robot_settings(overrides)
    if robot_type == "holonomic":
        return _holonomic_robot_settings(overrides)
    raise ValueError(
        "robot_config.type must be one of 'differential_drive', 'bicycle_drive', or 'holonomic'."
    )


def resolve_map_definition(
    map_file: str | None,
    *,
    scenario_path: Path,
    geometry_contract: str = "legacy",
    runtime_input_records: list[dict[str, str]] | None = None,
    scenario_id: str = "unknown",
    map_id: str | None = None,
) -> MapDefinition | None:
    """Resolve and load a map definition from a scenario map file reference.

    Returns:
        MapDefinition | None: Loaded map definition when the file exists, otherwise ``None``.
    """
    if not map_file:
        return None
    candidate = Path(map_file)
    if not candidate.is_absolute():
        candidate = (scenario_path.parent / candidate).resolve()
    if not candidate.exists():
        logger.error(
            "Scenario map file '{}' resolved from '{}' does not exist. "
            "Check map_file or manifest map_search_paths.",
            map_file,
            scenario_path,
        )
    resolved = candidate.resolve()
    if runtime_input_records is None:
        return _load_map_definition(str(resolved), geometry_contract)
    definition, source_sha256 = _load_map_definition_with_digest(
        str(resolved), geometry_contract=geometry_contract
    )
    if runtime_input_records is not None and definition is not None and source_sha256 is not None:
        runtime_input_records.append(
            {
                "role": "map_file",
                "scenario_id": scenario_id,
                "sha256": source_sha256,
                "path": resolved.as_posix(),
                "parser": ("svg" if resolved.suffix.lower() == ".svg" else "legacy_serialized_map"),
                **({"map_id": map_id.strip()} if map_id and map_id.strip() else {}),
            }
        )
    return definition


def apply_single_pedestrian_overrides(
    map_def: MapDefinition,
    overrides: list[Mapping[str, Any]] | None,
    *,
    default_hold_ref_point: tuple[float, float] | None = None,
) -> None:
    """Apply single-pedestrian overrides from scenario YAML onto a map definition."""
    if not overrides:
        return
    if not map_def.single_pedestrians:
        raise ValueError("single_pedestrians overrides provided but map has no single pedestrians")

    overrides_by_id: dict[str, Mapping[str, Any]] = {}
    for idx, entry in enumerate(overrides):
        if not isinstance(entry, Mapping):
            raise ValueError(f"single_pedestrians[{idx}] must be a mapping")
        ped_id = str(entry.get("id") or "").strip()
        if not ped_id:
            raise ValueError(f"single_pedestrians[{idx}] missing non-empty id")
        if ped_id in overrides_by_id:
            raise ValueError(f"single_pedestrians contains duplicate id '{ped_id}'")
        overrides_by_id[ped_id] = entry

    updated: list[SinglePedestrianDefinition] = []
    for ped in map_def.single_pedestrians:
        entry = overrides_by_id.pop(ped.id, None)
        if entry is None:
            updated.append(ped)
            continue
        updated.append(
            _apply_single_pedestrian_override(
                ped,
                entry,
                map_def,
                default_hold_ref_point=default_hold_ref_point,
            )
        )

    if overrides_by_id:
        unknown = ", ".join(sorted(overrides_by_id.keys()))
        raise ValueError(f"Unknown single_pedestrians ids in overrides: {unknown}")

    map_def.single_pedestrians = updated


def _apply_single_pedestrian_overrides(
    config: RobotSimulationConfig,
    overrides: list[Mapping[str, Any]] | None,
    *,
    default_hold_ref_point: tuple[float, float] | None = None,
) -> None:
    """Apply single-pedestrian overrides to the loaded map pool."""
    if not overrides:
        return
    if not getattr(config, "map_pool", None) or not config.map_pool.map_defs:
        logger.warning("single_pedestrians overrides provided but no map_pool is loaded")
        return
    map_name, map_def = next(iter(config.map_pool.map_defs.items()))
    # Avoid mutating cached map definitions shared across scenarios.
    map_def = deepcopy(map_def)
    config.map_pool.map_defs[map_name] = map_def
    apply_single_pedestrian_overrides(
        map_def,
        overrides,
        default_hold_ref_point=default_hold_ref_point,
    )


def _apply_social_group_overrides(
    config: RobotSimulationConfig,
    overrides: list[Mapping[str, Any]] | None,
) -> None:
    """Apply scenario-level social group overrides to cloned map definitions."""
    if not overrides:
        return
    if config.map_pool is None:
        raise ValueError("social_groups overrides provided but config has no map pool")

    from robot_sf.nav.map_config import (  # noqa: PLC0415
        MapDefinitionPool,
        parse_social_group_definitions,
    )

    cloned_maps = dict(config.map_pool.map_defs)
    for map_id, map_def in cloned_maps.items():
        updated = deepcopy(map_def)
        updated.social_groups = parse_social_group_definitions(overrides)
        updated._validate_social_groups()
        cloned_maps[map_id] = updated
    config.map_pool = MapDefinitionPool(map_defs=cloned_maps)


def _scenario_conflict_point(scenario: Mapping[str, Any]) -> tuple[float, float] | None:
    """Extract the public-requirement event-contract conflict point, if present.

    Returns:
        tuple[float, float] | None: The conflict point used as the default proximity-hold
        reference, or ``None`` when the scenario declares no such contract.
    """
    metadata = scenario.get("metadata")
    if not isinstance(metadata, Mapping):
        return None
    public_requirement = metadata.get("public_requirement")
    if not isinstance(public_requirement, Mapping):
        return None
    event_contract = public_requirement.get("event_contract")
    if not isinstance(event_contract, Mapping):
        return None
    conflict_point = event_contract.get("conflict_point")
    if conflict_point is None:
        return None
    return _coerce_point(conflict_point, "event_contract.conflict_point")


_MISSING = object()


def _resolve_point_override(
    entry: Mapping[str, Any],
    *,
    key: str,
    poi_key: str,
    map_def: MapDefinition,
) -> tuple[object, bool]:
    """Resolve a point override from coordinates or POI label.

    Returns:
        tuple[object, bool]: Resolved point (or sentinel) and whether the key was specified.
    """
    if key in entry and poi_key in entry:
        raise ValueError(f"Specify only one of '{key}' or '{poi_key}'")
    if poi_key in entry:
        label = entry.get(poi_key)
        if label is None:
            return None, True
        if not isinstance(label, str) or not label.strip():
            raise ValueError(f"'{poi_key}' must be a non-empty string")
        try:
            return map_def.get_poi_by_label(label), True
        except KeyError as exc:
            raise ValueError(str(exc)) from exc
    if key in entry:
        point = entry.get(key)
        if point is None:
            return None, True
        return _coerce_point(point, key), True
    return _MISSING, False


def _resolve_trajectory_override(
    entry: Mapping[str, Any],
    *,
    map_def: MapDefinition,
) -> tuple[object, list[str] | None, bool]:
    """Resolve a trajectory override from coordinates or POI labels.

    Returns:
        tuple[object, list[str] | None, bool]: Resolved trajectory (or sentinel),
            optional POI labels, and whether a trajectory was specified.
    """
    if "trajectory" in entry and "trajectory_poi" in entry:
        raise ValueError("Specify only one of 'trajectory' or 'trajectory_poi'")
    if "trajectory_poi" in entry:
        points, labels = _resolve_trajectory_poi_override(
            entry.get("trajectory_poi"),
            map_def=map_def,
        )
        return points, labels, True
    if "trajectory" in entry:
        points = _resolve_trajectory_points_override(entry.get("trajectory"))
        return points, None, True
    return _MISSING, None, False


def _resolve_trajectory_poi_override(
    labels: Any,
    *,
    map_def: MapDefinition,
) -> tuple[list[tuple[float, float]] | None, list[str] | None]:
    """Resolve a POI trajectory override into coordinates and labels.

    Args:
        labels: Raw value from the override entry.
        map_def: Map definition providing POI lookups.

    Returns:
        tuple[list[tuple[float, float]] | None, list[str] | None]: Resolved coordinates
            and the labels used (or ``None`` if labels are unset).
    """
    if labels is None:
        return None, None
    if not isinstance(labels, list):
        raise ValueError("'trajectory_poi' must be a list of POI labels")
    points: list[tuple[float, float]] = []
    for idx, label in enumerate(labels):
        if not isinstance(label, str) or not label.strip():
            raise ValueError(f"'trajectory_poi' entry {idx} must be a non-empty string")
        try:
            points.append(map_def.get_poi_by_label(label))
        except KeyError as exc:
            raise ValueError(str(exc)) from exc
    return points, [str(label_value) for label_value in labels]


def _resolve_trajectory_points_override(traj: Any) -> list[tuple[float, float]] | None:
    """Resolve a coordinate trajectory override into points.

    Args:
        traj: Raw trajectory list from the override entry.

    Returns:
        list[tuple[float, float]] | None: Normalized points or ``None`` when unset.
    """
    if traj is None:
        return None
    if not isinstance(traj, list):
        raise ValueError("'trajectory' must be a list of [x, y] points")
    return [_coerce_point(point, "trajectory") for point in traj]


def _coerce_point(value: Any, label: str) -> tuple[float, float]:
    """Coerce a list/tuple into a (x, y) pair.

    Returns:
        tuple[float, float]: Normalized coordinate pair.
    """
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"'{label}' must be a 2-item list or tuple, got: {value!r}")
    point = (float(value[0]), float(value[1]))
    if not math.isfinite(point[0]) or not math.isfinite(point[1]):
        raise ValueError(f"'{label}' coordinates must be finite, got: {value!r}")
    return point


def _coerce_positive_finite_float(value: object, label: str) -> float:
    """Coerce a scenario scalar that must be finite and strictly positive.

    Returns:
        float: Validated scenario scalar.
    """
    parsed = float(value)
    if not math.isfinite(parsed):
        raise ValueError(f"'{label}' must be finite, got: {value!r}")
    if parsed <= 0.0:
        raise ValueError(f"'{label}' must be > 0, got: {value!r}")
    return parsed


def _parse_wait_overrides(
    wait_entries: list[Mapping[str, Any]] | None,
    *,
    trajectory: list[tuple[float, float]] | None,
    trajectory_labels: list[str] | None,
) -> list[PedestrianWaitRule] | None:
    """Parse wait rules from overrides.

    Returns:
        list[PedestrianWaitRule] | None: Parsed wait rules or ``None`` when unset.
    """
    if wait_entries is None:
        return None
    if trajectory is None:
        raise ValueError("wait_at requires a trajectory to be set")
    if not isinstance(wait_entries, list):
        raise ValueError("wait_at must be a list of wait rules")

    from robot_sf.nav.map_config import PedestrianWaitRule  # noqa: PLC0415

    rules: list[PedestrianWaitRule] = []
    for idx, entry in enumerate(wait_entries):
        if not isinstance(entry, Mapping):
            raise ValueError(f"wait_at[{idx}] must be a mapping")
        wait_s = entry.get("wait_s")
        if wait_s is None:
            raise ValueError(f"wait_at[{idx}] missing wait_s")
        waypoint_index = _resolve_wait_waypoint_index(
            entry,
            idx,
            trajectory_labels=trajectory_labels,
            trajectory_len=len(trajectory),
        )
        note = entry.get("note")
        rules.append(
            PedestrianWaitRule(
                waypoint_index=waypoint_index,
                wait_s=float(wait_s),
                note=str(note) if note is not None else None,
            )
        )
    return rules


def _resolve_wait_waypoint_index(
    entry: Mapping[str, Any],
    idx: int,
    *,
    trajectory_labels: list[str] | None,
    trajectory_len: int,
) -> int:
    """Resolve a wait rule to a trajectory waypoint index.

    Returns:
        int: Waypoint index into the trajectory.
    """
    if "poi" in entry:
        if not trajectory_labels:
            raise ValueError("wait_at.poi requires trajectory_poi to be set")
        poi_label = entry.get("poi")
        if not isinstance(poi_label, str) or not poi_label.strip():
            raise ValueError(f"wait_at[{idx}].poi must be a non-empty string")
        try:
            waypoint_index = trajectory_labels.index(poi_label)
        except ValueError as exc:
            raise ValueError(f"wait_at[{idx}].poi '{poi_label}' not in trajectory_poi") from exc
    elif "waypoint_index" in entry:
        waypoint_index = int(entry["waypoint_index"])
    else:
        raise ValueError(f"wait_at[{idx}] must define 'poi' or 'waypoint_index'")
    if waypoint_index < 0 or waypoint_index >= trajectory_len:
        raise ValueError(f"wait_at[{idx}] waypoint_index out of range")
    return waypoint_index


def _resolve_goal_trajectory_override(
    ped: SinglePedestrianDefinition,
    entry: Mapping[str, Any],
    map_def: MapDefinition,
) -> tuple[tuple[float, float] | None, list[tuple[float, float]] | None, list[str] | None]:
    """Resolve goal/trajectory overrides while enforcing mutual exclusivity.

    Returns:
        tuple[Vec2D | None, list[Vec2D] | None, list[str] | None]:
            Updated goal, trajectory, and optional trajectory label list.
    """
    goal_override, goal_specified = _resolve_point_override(
        entry,
        key="goal",
        poi_key="goal_poi",
        map_def=map_def,
    )
    trajectory_override, trajectory_labels, trajectory_specified = _resolve_trajectory_override(
        entry,
        map_def=map_def,
    )

    if goal_specified and trajectory_specified:
        if goal_override is not None and trajectory_override is not None:
            raise ValueError(f"single_pedestrians '{ped.id}' cannot set both goal and trajectory")

    goal = ped.goal if not goal_specified else goal_override
    trajectory = ped.trajectory if not trajectory_specified else trajectory_override

    if goal is not None and trajectory is not None:
        raise ValueError(f"single_pedestrians '{ped.id}' cannot define both goal and trajectory")

    return goal, trajectory, trajectory_labels


def _resolve_speed_override(
    ped: SinglePedestrianDefinition,
    entry: Mapping[str, Any],
) -> float | None:
    """Resolve speed override for a pedestrian definition.

    Returns:
        float | None: Resolved speed override or existing speed.
    """
    if "speed_m_s" not in entry:
        return ped.speed_m_s
    value = entry.get("speed_m_s")
    return float(value) if value is not None else None


def _resolve_start_override(
    ped: SinglePedestrianDefinition,
    entry: Mapping[str, Any],
) -> tuple[float, float]:
    """Resolve an optional coordinate override for a pedestrian start position.

    Returns:
        tuple[float, float]: Existing or overridden start position.
    """
    if "start" not in entry:
        return ped.start
    value = entry.get("start")
    if value is None:
        raise ValueError("'start' must be a 2-item list or tuple")
    return _coerce_point(value, "start")


def _resolve_wait_override(
    ped: SinglePedestrianDefinition,
    entry: Mapping[str, Any],
    *,
    trajectory: list[tuple[float, float]] | None,
    trajectory_labels: list[str] | None,
) -> list[PedestrianWaitRule] | None:
    """Resolve wait overrides for a pedestrian definition.

    Returns:
        list[PedestrianWaitRule] | None: Resolved wait rules or existing waits.
    """
    if "wait_at" not in entry:
        return ped.wait_at
    return _parse_wait_overrides(
        entry.get("wait_at"),
        trajectory=trajectory,
        trajectory_labels=trajectory_labels,
    )


def _resolve_start_delay_override(
    ped: SinglePedestrianDefinition,
    entry: Mapping[str, Any],
) -> float:
    """Resolve bounded start-delay dwell overrides for a pedestrian definition.

    Returns:
        float: Existing or overridden start-delay duration in seconds.
    """
    if "start_delay_s" not in entry:
        return float(ped.start_delay_s)
    value = entry.get("start_delay_s")
    return float(value) if value is not None else 0.0


def _resolve_note_override(
    ped: SinglePedestrianDefinition,
    entry: Mapping[str, Any],
) -> str | None:
    """Resolve an optional note override for a pedestrian definition.

    Returns:
        str | None: Resolved note text or existing note.
    """
    if "note" not in entry:
        return ped.note
    value = entry.get("note")
    return str(value) if value is not None else None


def _resolve_role_overrides(
    ped: SinglePedestrianDefinition,
    entry: Mapping[str, Any],
) -> tuple[str | None, str | None, tuple[float, float] | None]:
    """Resolve role, target, and offset overrides for a pedestrian definition.

    Returns:
        tuple[str | None, str | None, tuple[float, float] | None]: Role, target id,
        and role offset tuple.
    """
    if "role" in entry:
        role_value = entry.get("role")
        role = str(role_value) if role_value is not None else None
    else:
        role = ped.role

    if "role_target_id" in entry:
        target_value = entry.get("role_target_id")
        role_target_id = str(target_value) if target_value is not None else None
    else:
        role_target_id = ped.role_target_id

    if "role_offset" in entry:
        offset_value = entry.get("role_offset")
        role_offset = (
            _coerce_point(offset_value, "role_offset") if offset_value is not None else None
        )
    else:
        role_offset = ped.role_offset

    return role, role_target_id, role_offset


def _resolve_hold_overrides(
    ped: SinglePedestrianDefinition,
    entry: Mapping[str, Any],
    *,
    default_hold_ref_point: tuple[float, float] | None,
) -> tuple[float | None, tuple[float, float] | None, float | None]:
    """Resolve proximity-hold overrides for a pedestrian definition.

    When ``hold_until_robot_within_m`` is set without an explicit ``hold_ref_point``, the
    reference point defaults to the scenario event-contract ``conflict_point`` so authors do
    not have to repeat the coordinate.

    Returns:
        tuple[float | None, tuple[float, float] | None, float | None]: Hold radius, reference
        point, and timeout in seconds.
    """
    if "hold_until_robot_within_m" in entry:
        value = entry.get("hold_until_robot_within_m")
        hold_within = (
            _coerce_positive_finite_float(value, "hold_until_robot_within_m")
            if value is not None
            else None
        )
    else:
        hold_within = ped.hold_until_robot_within_m

    if "hold_ref_point" in entry:
        ref_value = entry.get("hold_ref_point")
        hold_ref_point = (
            _coerce_point(ref_value, "hold_ref_point") if ref_value is not None else None
        )
    else:
        hold_ref_point = ped.hold_ref_point

    if "hold_timeout_s" in entry:
        timeout_value = entry.get("hold_timeout_s")
        hold_timeout_s = (
            _coerce_positive_finite_float(timeout_value, "hold_timeout_s")
            if timeout_value is not None
            else None
        )
    else:
        hold_timeout_s = ped.hold_timeout_s

    if hold_within is not None and hold_ref_point is None and default_hold_ref_point is not None:
        hold_ref_point = default_hold_ref_point
    if hold_within is not None and hold_ref_point is None:
        raise ValueError(
            f"Pedestrian '{ped.id}': hold_until_robot_within_m requires hold_ref_point "
            "or scenario public_requirement.event_contract.conflict_point"
        )

    return hold_within, hold_ref_point, hold_timeout_s


def _resolve_metadata_override(
    ped: SinglePedestrianDefinition,
    entry: Mapping[str, Any],
) -> dict[str, Any]:
    """Resolve additive per-pedestrian metadata from a scenario override.

    Returns:
        dict[str, Any]: Existing metadata merged with override metadata when present.
    """
    if "metadata" not in entry:
        return dict(ped.metadata)
    raw_metadata = entry.get("metadata")
    if raw_metadata is None:
        return {}
    if not isinstance(raw_metadata, Mapping):
        raise ValueError(f"single_pedestrians '{ped.id}' metadata must be a mapping")
    metadata = dict(ped.metadata)
    metadata.update(dict(raw_metadata))
    return metadata


def _apply_single_pedestrian_override(
    ped: SinglePedestrianDefinition,
    entry: Mapping[str, Any],
    map_def: MapDefinition,
    *,
    default_hold_ref_point: tuple[float, float] | None = None,
) -> SinglePedestrianDefinition:
    """Apply overrides to a single pedestrian definition.

    Returns:
        SinglePedestrianDefinition: Updated pedestrian definition.
    """
    start = _resolve_start_override(ped, entry)
    goal, trajectory, trajectory_labels = _resolve_goal_trajectory_override(ped, entry, map_def)
    speed = _resolve_speed_override(ped, entry)
    wait_at = _resolve_wait_override(
        ped,
        entry,
        trajectory=trajectory,
        trajectory_labels=trajectory_labels,
    )
    start_delay_s = _resolve_start_delay_override(ped, entry)
    note = _resolve_note_override(ped, entry)
    role, role_target_id, role_offset = _resolve_role_overrides(ped, entry)
    hold_within, hold_ref_point, hold_timeout_s = _resolve_hold_overrides(
        ped,
        entry,
        default_hold_ref_point=default_hold_ref_point,
    )
    metadata = _resolve_metadata_override(ped, entry)

    from robot_sf.nav.map_config import SinglePedestrianDefinition  # noqa: PLC0415

    return SinglePedestrianDefinition(
        id=ped.id,
        start=start,
        goal=goal,
        trajectory=trajectory,
        speed_m_s=speed,
        wait_at=wait_at,
        start_delay_s=start_delay_s,
        note=note,
        role=role,
        role_target_id=role_target_id,
        role_offset=role_offset,
        hold_until_robot_within_m=hold_within,
        hold_ref_point=hold_ref_point,
        hold_timeout_s=hold_timeout_s,
        metadata=metadata,
        initial_group_id=entry.get("initial_group_id", ped.initial_group_id),
        join_radius_m=entry.get("join_radius_m", ped.join_radius_m),
    )


# Opt-in pedestrian-model config attribute -> (config dataclass name, activating model selector).
# Each entry drives both the nested-mapping override path and the ``pedestrian_model``
# selector path below, so adding a new opt-in force model is a single-line change here.
_OPT_IN_PEDESTRIAN_MODEL_CONFIGS: dict[str, tuple[str, str]] = {
    "ttc_predictive_force": ("TtcPredictiveForceConfig", "hsfm_ttc_predictive_v1"),
    "zanlungo_collision_prediction": (
        "ZanlungoCollisionPredictionConfig",
        "hsfm_zanlungo_collision_prediction_v1",
    ),
    "anisotropic_fov": ("AnisotropicFovConfig", "hsfm_anisotropic_fov_v1"),
    "alignment_torque": ("AlignmentTorqueConfig", "hsfm_alignment_torque_v1"),
}
# Reverse lookup: activating model selector -> its opt-in config attribute name.
_PEDESTRIAN_MODEL_ENABLE_ATTR: dict[str, str] = {
    selector: attr for attr, (_, selector) in _OPT_IN_PEDESTRIAN_MODEL_CONFIGS.items()
}


def _set_simulation_override_attr(
    config: RobotSimulationConfig,
    attr: str,
    overrides: Mapping[str, Any],
) -> None:
    """Apply one scenario-level simulation override attribute."""
    config_spec = _OPT_IN_PEDESTRIAN_MODEL_CONFIGS.get(attr)
    if config_spec is not None and isinstance(overrides[attr], Mapping):
        # Nested opt-in force config given directly; auto-enable when its selector is active.
        config_cls_name, selector_model = config_spec
        from robot_sf.sim import sim_config  # noqa: PLC0415

        config_cls = getattr(sim_config, config_cls_name)
        sub_overrides = dict(overrides[attr])
        # Auto-enable when the selector model is active either via this scenario's overrides or
        # via the already-applied base config; checking only the overrides would silently reset
        # ``enabled`` to False when the base config selects the model but the scenario omits
        # ``pedestrian_model`` (provenance-loss regression flagged in review).
        if (
            overrides.get("pedestrian_model") == selector_model
            or config.sim_config.pedestrian_model == selector_model
        ):
            sub_overrides["enabled"] = True
        setattr(config.sim_config, attr, config_cls(**sub_overrides))
    elif attr == "pedestrian_model" and overrides[attr] in _PEDESTRIAN_MODEL_ENABLE_ATTR:
        # Selecting an opt-in model marks its companion config enabled for provenance.
        setattr(config.sim_config, attr, overrides[attr])
        enable_attr = _PEDESTRIAN_MODEL_ENABLE_ATTR[overrides[attr]]
        setattr(
            config.sim_config,
            enable_attr,
            replace(getattr(config.sim_config, enable_attr), enabled=True),
        )
    elif attr == "goal_completion_policy":
        from robot_sf.nav.map_config import normalize_goal_completion_policy  # noqa: PLC0415

        setattr(
            config.sim_config,
            attr,
            normalize_goal_completion_policy(overrides[attr]),
        )
    elif attr == "robot_goal_sampling_policy":
        from robot_sf.nav.map_config import normalize_robot_goal_sampling_policy  # noqa: PLC0415

        setattr(
            config.sim_config,
            attr,
            normalize_robot_goal_sampling_policy(overrides[attr]),
        )
    elif attr in {
        "pedestrian_uncertainty_envelope_enabled",
        "reset_heading_toward_target",
        "pedestrian_following_speed",
        "robot_route_again_after_standing",
        "pedestrian_robot_line_of_sight",
        "pedestrian_robot_steering",
        "pedestrian_robot_braking",
        "oracle_force_trace_enabled",
        "sampler_capture_enabled",
    }:
        setattr(
            config.sim_config,
            attr,
            _coerce_bool(overrides[attr], field_name=f"simulation_config.{attr}"),
        )
    elif attr == "pedestrian_uncertainty_alpha_mps":
        alpha = _coerce_finite_float(overrides[attr], field_name=f"simulation_config.{attr}")
        if alpha < 0.0:
            raise ValueError("simulation_config.pedestrian_uncertainty_alpha_mps must be >= 0.")
        setattr(config.sim_config, attr, alpha)
    elif attr in {"action_latency_steps", "action_latency_ms"}:
        setattr(config.sim_config, attr, overrides[attr])
        config.sim_config._validate_action_latency_config()
    else:
        setattr(config.sim_config, attr, overrides[attr])


_PRF_CONFIG_OVERRIDE_FIELDS = (
    "is_active",
    "robot_radius",
    "activation_threshold",
    "force_multiplier",
)


def _apply_prf_config_override(
    config: RobotSimulationConfig,
    overrides: Mapping[str, Any] | None,
) -> None:
    """Apply scenario-level pedestrian-robot force calibration overrides (issue #4974).

    The TTC law accepts ``is_active``. Its radii come from the simulated bodies,
    and its force scale and horizon belong to the versioned law. Preserve the
    historical calibration surface for the inverse-cubic law.
    """
    if overrides is None:
        return
    if not isinstance(overrides, Mapping):
        raise ValueError("simulation_config.prf_config must be a mapping.")
    unknown = sorted(set(overrides) - set(_PRF_CONFIG_OVERRIDE_FIELDS))
    if unknown:
        raise ValueError(
            f"simulation_config.prf_config contains unknown keys: {', '.join(unknown)}."
        )
    from robot_sf.ped_npc.ped_robot_force import (  # noqa: PLC0415
        POSITION_ONLY_ROBOT_FORCE,
        TTC_ROBOT_FORCE,
        PedRobotForceConfig,
    )

    if config.sim_config.resolved_pedestrian_robot_force_law == TTC_ROBOT_FORCE:
        unsupported = sorted(set(overrides) - {"is_active"})
        if unsupported:
            raise ValueError(
                f"simulation_config.prf_config overrides unsupported by {TTC_ROBOT_FORCE}: "
                f"{', '.join(unsupported)}. Use robot_config.radius for the robot footprint "
                f"or select {POSITION_ONLY_ROBOT_FORCE} for inverse-cubic calibration."
            )
    base = config.sim_config.prf_config
    kwargs: dict[str, Any] = {
        "is_active": base.is_active,
        "robot_radius": base.robot_radius,
        "activation_threshold": base.activation_threshold,
        "force_multiplier": base.force_multiplier,
    }
    if "is_active" in overrides:
        kwargs["is_active"] = _coerce_bool(
            overrides["is_active"], field_name="prf_config.is_active"
        )
    if "robot_radius" in overrides:
        kwargs["robot_radius"] = _coerce_positive_float(
            overrides["robot_radius"], field_name="prf_config.robot_radius"
        )
    if "activation_threshold" in overrides:
        kwargs["activation_threshold"] = _coerce_positive_float(
            overrides["activation_threshold"], field_name="prf_config.activation_threshold"
        )
    if "force_multiplier" in overrides:
        kwargs["force_multiplier"] = _coerce_finite_float(
            overrides["force_multiplier"], field_name="prf_config.force_multiplier"
        )
    config.sim_config.prf_config = PedRobotForceConfig(**kwargs)


def _apply_residual_adversary_override(
    config: RobotSimulationConfig,
    overrides: Any,
) -> None:
    """Apply a validated residual-adversary mapping from a scenario config.

    Scenario loading mutates an already-created ``SimulationSettings`` instance, so
    assigning a raw mapping would bypass its construction-time normalization. Build
    the nested dataclass here to keep malformed or unknown fields fail-closed.
    """
    if not isinstance(overrides, Mapping):
        raise ValueError("simulation_config.residual_adversary must be a mapping.")
    from robot_sf.ped_npc.residual_adversary import ResidualAdversaryConfig  # noqa: PLC0415

    config.sim_config.residual_adversary = ResidualAdversaryConfig(**dict(overrides))


def _normalize_desired_speed_overrides(
    config: RobotSimulationConfig, overrides: Mapping[str, Any]
) -> None:
    """Validate speed fields together after applying scenario overrides."""
    speed_fields = {
        "ped_speed_tier",
        "desired_speed_mean",
        "desired_speed_std",
        "desired_speed_seed",
    }
    if not speed_fields.intersection(overrides):
        return
    for attr in ("desired_speed_mean", "desired_speed_std"):
        value = getattr(config.sim_config, attr)
        if value is not None:
            setattr(
                config.sim_config,
                attr,
                _coerce_finite_float(value, field_name=f"simulation_config.{attr}"),
            )
    seed = config.sim_config.desired_speed_seed
    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int) or seed < 0):
        raise ValueError("simulation_config.desired_speed_seed must be a non-negative integer.")
    # Normalize after all fields are assigned so explicit values override the tier.
    config.sim_config._validate_desired_speed_config()
    if (
        config.sim_config.desired_speed_std is not None
        and config.sim_config.desired_speed_mean is None
    ):
        raise ValueError(
            "simulation_config.desired_speed_std requires desired_speed_mean or a pedestrian speed tier."
        )


_SIMULATION_OVERRIDE_ATTRS = (
    "peds_speed_mult",
    "ped_speed_tier",
    "desired_speed_mean",
    "desired_speed_std",
    "desired_speed_seed",
    "peds_reset_follow_route_at_start",
    "action_latency_steps",
    "action_latency_ms",
    "pedestrian_integration_scheme",
    "oracle_force_trace_enabled",
    "sampler_capture_enabled",
    "pedestrian_uncertainty_envelope_enabled",
    "pedestrian_uncertainty_alpha_mps",
    "goal_radius",
    "goal_completion_policy",
    "robot_goal_sampling_policy",
    "robot_route_again_margin_m",
    "robot_route_again_after_standing",
    "reset_heading_toward_target",
    "pedestrian_model",
    "obstacle_force_law",
    # The wall profile supplies the nominal radius before any explicit radius override.
    "ped_radius",
    "pedestrian_robot_force_law",
    "pedestrian_robot_reaction_delay_s",
    "pedestrian_robot_line_of_sight",
    "stopped_robot_surface_gap_m",
    "pedestrian_robot_steering",
    "pedestrian_robot_braking",
    "pedestrian_following_speed",
    "social_force_kernel_version",
    "ttc_predictive_force",
    "zanlungo_collision_prediction",
    "anisotropic_fov",
    "alignment_torque",
    "route_spawn_distribution",
    "route_spawn_jitter_frac",
    "route_spawn_seed",
    "archetype_composition",
    "archetype_speed_factors",
    "archetype_seed",
    "response_law_composition",
    "response_law_seed",
    "population_size",
    "non_reactive_response_multiplier",
    "hesitating_response_multiplier",
    # After obstacle_force_law, so an explicit selector wins over the wall profile's.
    "pedestrian_speed_model",
    "pedestrian_speed_arm",
)


def _apply_group_allocation_mode(
    config: RobotSimulationConfig, overrides: Mapping[str, Any]
) -> None:
    """Apply the opt-in group law without changing the default sampling mode."""
    if "group_allocation_mode" in overrides:
        mode = overrides["group_allocation_mode"]
        if mode not in {"legacy", "exact_small_crowd_v1"}:
            raise ValueError(
                "simulation_config.group_allocation_mode must be legacy or exact_small_crowd_v1"
            )
        config.sim_config.group_allocation_mode = mode


def _apply_simulation_overrides(  # noqa: C901, PLR0912
    config: RobotSimulationConfig,
    overrides: Mapping[str, Any] | None,
) -> None:
    """Apply scenario-level simulation overrides to a config instance."""
    if overrides is None:
        return
    if not isinstance(overrides, Mapping):
        raise ValueError("simulation_config must be a mapping")
    supported = set(_SIMULATION_OVERRIDE_ATTRS) | {
        "time_per_step_in_secs",
        "max_episode_steps",
        "difficulty",
        "ped_density",
        "max_peds_per_group",
        "groups",
        "group_allocation_mode",
        "prf_config",
        "residual_adversary",
        "interventions",
    }
    unknown = sorted(set(overrides) - supported)
    if unknown:
        raise ValueError(f"simulation_config contains unknown keys: {', '.join(unknown)}")
    if "interventions" in overrides:
        # The episode runner applies them; a wrong entry must fail when the scenario loads.
        from robot_sf.benchmark.map_runner.episode_interventions import (  # noqa: PLC0415
            parse_interventions,
        )

        parse_interventions(overrides["interventions"])
    # A second spelling of the same trip would give it another identity and checksum.
    if overrides.get("robot_route_again_after_standing", True) is not True:
        raise ValueError(
            "simulation_config.robot_route_again_after_standing takes only true; "
            "it is off without the entry, so leave it out"
        )
    if type(overrides.get("robot_route_again_margin_m", 0.0)) not in (int, float):
        raise ValueError(
            "simulation_config.robot_route_again_margin_m takes only a number; "
            "it is off without the entry, so leave it out"
        )
    _apply_group_allocation_mode(config, overrides)
    if "groups" in overrides:
        groups = _coerce_finite_float(overrides["groups"], field_name="simulation_config.groups")
        if not 0.0 <= groups <= 1.0:
            raise ValueError("simulation_config.groups must be in [0, 1]")
        config.sim_config.groups = groups
    if "time_per_step_in_secs" in overrides:
        dt = _coerce_finite_float(
            overrides["time_per_step_in_secs"], field_name="simulation_config.time_per_step_in_secs"
        )
        if dt <= 0:
            raise ValueError("simulation_config.time_per_step_in_secs must be positive")
        config.sim_config.time_per_step_in_secs = dt
    if "max_episode_steps" in overrides:
        steps = max(1, int(overrides["max_episode_steps"]))
        config.sim_config.sim_time_in_secs = steps * config.sim_config.time_per_step_in_secs
    # Apply difficulty first so ped_density uses the correct index
    if "difficulty" in overrides:
        config.sim_config.difficulty = overrides["difficulty"]
    if "ped_density" in overrides:
        density = float(overrides["ped_density"])
        difficulty = min(
            max(config.sim_config.difficulty, 0),
            len(config.sim_config.ped_density_by_difficulty) - 1,
        )
        config.sim_config.ped_density_by_difficulty[difficulty] = density
    if "max_peds_per_group" in overrides:
        config.sim_config.max_peds_per_group = int(overrides["max_peds_per_group"])
    for attr in _SIMULATION_OVERRIDE_ATTRS:
        if attr in overrides:
            _set_simulation_override_attr(config, attr, overrides)
    _normalize_desired_speed_overrides(config, overrides)
    # Expose the pedestrian-robot force as a calibration surface (issue #4974):
    # coefficient (force_multiplier), effective radius (robot_radius), activation
    # distance, and active flag can be tuned per-scenario without touching defaults.
    if "prf_config" in overrides:
        _apply_prf_config_override(config, overrides["prf_config"])
    if "residual_adversary" in overrides:
        _apply_residual_adversary_override(config, overrides["residual_adversary"])


def _apply_map_pool(
    config: RobotSimulationConfig,
    scenario: Mapping[str, Any],
    scenario_path: Path,
    runtime_input_records: list[dict[str, str]] | None,
) -> None:
    """Load a scenario map file into the config map pool.

    Raises:
        ValueError: When ``map_file`` is explicitly specified in the scenario but
            the file cannot be resolved or loaded.  Failing early here prevents
            the silent fallback to the default map pool — which would either use
            an unrelated map (``uni_campus_big``) or raise a confusing
            ``"Map pool is empty!"`` error much later during the first scenario
            reset (the original issue #830 failure mode on long SLURM runs).
    """
    from robot_sf.nav.map_config import MapDefinitionPool  # noqa: PLC0415
    from robot_sf.nav.nav_types import (  # noqa: PLC0415
        GEOMETRY_CONTRACT_LEGACY,
        SUPPORTED_GEOMETRY_CONTRACTS,
    )

    map_file = scenario.get("map_file")
    geometry_contract = scenario.get("map_geometry_contract", "legacy")
    if geometry_contract not in SUPPORTED_GEOMETRY_CONTRACTS:
        scenario_name = scenario.get("name") or scenario.get("scenario_id") or "unknown"
        raise ValueError(
            f"Scenario '{scenario_name}': unknown map_geometry_contract "
            f"{geometry_contract!r}. Supported contracts: "
            f"{sorted(SUPPORTED_GEOMETRY_CONTRACTS)}."
        )
    if not map_file and geometry_contract != GEOMETRY_CONTRACT_LEGACY:
        scenario_name = scenario.get("name") or scenario.get("scenario_id") or "unknown"
        raise ValueError(
            f"Scenario '{scenario_name}': map_geometry_contract {geometry_contract!r} "
            "requires an explicit SVG map_file."
        )
    if not map_file:
        map_id_without_file = scenario.get("map_id")
        if map_id_without_file:
            # The loader currently leaves the default pool active for this shape;
            # input_identity classifies it unavailable because the named resource
            # cannot be bound to a concrete file.
            return
        if runtime_input_records is not None:
            scenario_id = _scenario_runtime_identity(scenario)
            config.map_pool.load_map_definitions_with_source_records()
            runtime_input_records.extend(
                {**record, "scenario_id": scenario_id}
                for record in config.map_pool.source_input_records
            )
    map_def = resolve_map_definition(
        map_file,
        scenario_path=scenario_path,
        geometry_contract=geometry_contract,
        runtime_input_records=runtime_input_records,
        scenario_id=_scenario_runtime_identity(scenario),
        map_id=(str(scenario.get("map_id")) if isinstance(scenario.get("map_id"), str) else None),
    )
    if map_def is None:
        if map_file:
            scenario_name = scenario.get("name") or scenario.get("scenario_id") or "unknown"
            raise ValueError(
                f"Scenario '{scenario_name}': map_file '{map_file}' could not be "
                f"resolved or loaded from scenario_path='{scenario_path}'. "
                "Check the map_file path or manifest map_search_paths."
            )
        return
    map_id = scenario.get("map_id")
    map_name = str(map_id) if isinstance(map_id, str) and map_id.strip() else None
    if not map_name:
        map_name = Path(map_file).stem if map_file else "scenario_map"
    config.map_pool = MapDefinitionPool(map_defs={map_name: map_def})
    config.map_id = map_name


def _resolve_route_overrides_path(path_value: str, *, scenario_path: Path) -> Path:
    """Resolve a route override file path relative to scenario YAML.

    Returns:
        Path: Absolute route override file path.
    """
    candidate = Path(path_value)
    if not candidate.is_absolute():
        candidate = (scenario_path.parent / candidate).resolve()
    return candidate


def _route_zone_from_map(
    map_def: MapDefinition,
    *,
    is_robot: bool,
    spawn_id: int,
    goal_id: int,
    waypoints: list[tuple[float, float]],
) -> tuple[Any, Any]:
    """Resolve spawn/goal zone geometry for a route payload entry.

    Returns:
        tuple[Any, Any]: Spawn and goal zone geometries.
    """
    spawn_zones = map_def.robot_spawn_zones if is_robot else map_def.ped_spawn_zones
    goal_zones = map_def.robot_goal_zones if is_robot else map_def.ped_goal_zones
    routes = map_def.robot_routes if is_robot else map_def.ped_routes

    if 0 <= spawn_id < len(spawn_zones):
        spawn_zone = spawn_zones[spawn_id]
    else:
        spawn_zone = next(
            (route.spawn_zone for route in routes if route.spawn_id == spawn_id),
            (
                (waypoints[0][0], waypoints[0][1]),
                (waypoints[0][0] + 0.1, waypoints[0][1]),
                (waypoints[0][0] + 0.1, waypoints[0][1] + 0.1),
            ),
        )
    if 0 <= goal_id < len(goal_zones):
        goal_zone = goal_zones[goal_id]
    else:
        goal_zone = next(
            (route.goal_zone for route in routes if route.goal_id == goal_id),
            (
                (waypoints[-1][0], waypoints[-1][1]),
                (waypoints[-1][0] + 0.1, waypoints[-1][1]),
                (waypoints[-1][0] + 0.1, waypoints[-1][1] + 0.1),
            ),
        )
    return spawn_zone, goal_zone


def _coerce_route_payload(
    map_def: MapDefinition,
    route_entries: list[Any],
    *,
    is_robot: bool,
) -> list[GlobalRoute]:
    """Coerce a list of route payload dictionaries into GlobalRoute objects.

    Returns:
        list[GlobalRoute]: Parsed route objects for the selected entity class.
    """
    from robot_sf.nav.global_route import GlobalRoute  # noqa: PLC0415

    coerced: list[GlobalRoute] = []
    entity_name = "robot_routes" if is_robot else "ped_routes"
    for idx, entry in enumerate(route_entries):
        if not isinstance(entry, Mapping):
            raise ValueError(f"{entity_name}[{idx}] must be a mapping")
        if "spawn_id" not in entry or "goal_id" not in entry:
            raise ValueError(f"{entity_name}[{idx}] missing spawn_id/goal_id")
        if "waypoints" not in entry:
            raise ValueError(f"{entity_name}[{idx}] missing waypoints")
        spawn_id = int(entry["spawn_id"])
        goal_id = int(entry["goal_id"])
        waypoints_raw = entry["waypoints"]
        if not isinstance(waypoints_raw, list) or len(waypoints_raw) < 2:
            raise ValueError(f"{entity_name}[{idx}].waypoints must be a list with >=2 points")
        waypoints = [
            _coerce_point(point, f"{entity_name}[{idx}].waypoints") for point in waypoints_raw
        ]
        spawn_zone, goal_zone = _route_zone_from_map(
            map_def,
            is_robot=is_robot,
            spawn_id=spawn_id,
            goal_id=goal_id,
            waypoints=waypoints,
        )
        coerced.append(
            GlobalRoute(
                spawn_id=spawn_id,
                goal_id=goal_id,
                waypoints=waypoints,
                spawn_zone=spawn_zone,
                goal_zone=goal_zone,
                source_label="override_adversarial",
            )
        )
    return coerced


def apply_route_overrides(
    map_def: MapDefinition,
    route_payload: Mapping[str, Any],
) -> None:
    """Apply route payload overrides to a map definition in-place."""
    robot_entries = route_payload.get("robot_routes", [])
    ped_entries = route_payload.get("ped_routes", [])
    if not isinstance(robot_entries, list):
        raise ValueError("route_payload.robot_routes must be a list")
    if not isinstance(ped_entries, list):
        raise ValueError("route_payload.ped_routes must be a list")
    if robot_entries:
        map_def.robot_routes = _coerce_route_payload(map_def, robot_entries, is_robot=True)
    if ped_entries:
        map_def.ped_routes = _coerce_route_payload(map_def, ped_entries, is_robot=False)
    map_def.__post_init__()


def _load_route_override_payload(
    route_overrides_path: Path,
    *,
    runtime_input_records: list[dict[str, str]] | None = None,
    scenario_id: str = "unknown",
) -> Mapping[str, Any]:
    """Load route override payload from YAML artifact file.

    Returns:
        Mapping[str, Any]: Payload containing robot_routes/ped_routes lists.
    """
    if runtime_input_records is not None:
        source_bytes = route_overrides_path.read_bytes()
        runtime_input_records.append(
            {
                "role": "route_overrides_file",
                "scenario_id": scenario_id,
                "sha256": hashlib.sha256(source_bytes).hexdigest(),
                "path": route_overrides_path.resolve().as_posix(),
                "parser": "yaml",
            }
        )
        data = yaml.safe_load(source_bytes.decode("utf-8")) or {}
    else:
        data = yaml.safe_load(route_overrides_path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, Mapping):
        raise ValueError(f"Route override file must contain a mapping: {route_overrides_path}")
    if "route_payload" in data:
        payload = data["route_payload"]
        if not isinstance(payload, Mapping):
            raise ValueError("route_payload must be a mapping")
        return payload
    return data


def _apply_route_overrides(
    config: RobotSimulationConfig,
    route_overrides_file: Any,
    scenario_path: Path,
    runtime_input_records: list[dict[str, str]] | None = None,
    *,
    scenario_id: str = "unknown",
) -> None:
    """Apply route overrides artifact to the active scenario map."""
    if route_overrides_file is None:
        return
    if not isinstance(route_overrides_file, str) or not route_overrides_file.strip():
        raise ValueError("route_overrides_file must be a non-empty string path")
    if not getattr(config, "map_pool", None) or not config.map_pool.map_defs:
        raise ValueError("route_overrides_file provided but no map_pool is loaded")
    route_overrides_path = _resolve_route_overrides_path(
        route_overrides_file, scenario_path=scenario_path
    )
    if not route_overrides_path.exists():
        raise ValueError(f"route_overrides_file does not exist: {route_overrides_path}")
    map_name, map_def = next(iter(config.map_pool.map_defs.items()))
    map_copy = deepcopy(map_def)
    payload = _load_route_override_payload(
        route_overrides_path,
        runtime_input_records=runtime_input_records,
        scenario_id=scenario_id,
    )
    apply_route_overrides(map_copy, payload)
    config.map_pool.map_defs[map_name] = map_copy


def map_cache_info() -> dict[str, int]:
    """Return hit/miss/eviction statistics for the map-definition cache.

    Useful for diagnosing content-keyed cache churn during multi-scenario runs.
    Example::

        from robot_sf.training.scenario_loader import map_cache_info

        info = map_cache_info()
        # {'hits': 42, 'misses': 12, 'maxsize': 256, 'currsize': 12}

    Returns:
        dict[str, int]: Mapping of ``hits``, ``misses``, ``maxsize``, and
        ``currsize`` from the underlying LRU cache.
    """
    ci = _load_map_definition_cached.cache_info()
    maxsize = ci.maxsize if ci.maxsize is not None else 0
    return {
        "hits": ci.hits,
        "misses": ci.misses,
        "maxsize": maxsize,
        "currsize": ci.currsize,
    }


__all__ = [
    "ScenarioEntryIssue",
    "ScenarioManifestSource",
    "ScenarioValidationReport",
    "_apply_social_group_overrides",
    "apply_route_overrides",
    "apply_single_pedestrian_overrides",
    "build_robot_config_from_scenario",
    "load_scenarios",
    "load_scenarios_for_discovery",
    "load_scenarios_for_validation",
    "map_cache_info",
    "resolve_map_definition",
    "resolve_map_id",
    "select_scenario",
]
