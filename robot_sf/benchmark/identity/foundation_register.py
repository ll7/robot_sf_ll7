"""Canonical foundation register and strict comparison with episode records."""

from __future__ import annotations

import json
import re
from typing import TYPE_CHECKING, Any

import yaml

from robot_sf.benchmark.identity.hash_utils import canonical_dumps

if TYPE_CHECKING:
    from pathlib import Path

FOUNDATION_REGISTER_SOURCE = "configs/benchmarks/releases/foundation_register_v0_2_0.yaml"
FOUNDATION_REGISTER_OUTPUT = "output/release/foundation_register_v0_2_0.yaml"
FROZEN_KINDS = frozenset({"metric", "outcome-rule", "plant-rule"})
KINDS = FROZEN_KINDS | {
    "diagnostic",
    "plant-value",
    "process",
    "protocol",
    "roster",
    "scenario-rule",
    "thesis-tooling",
}
#: Ways to give a value per case: selector, the episode field that names the case, its label.
_SELECTORS = {
    "$by_scenario": ("scenario_id", "scenario"),
    "$by_planner": ("algo", "planner"),
}
#: The register or the episode has no value here; JSON null is a value.
MISSING = object()


class _RegisterLoader(yaml.SafeLoader):
    """Reject ambiguous YAML mappings before interpreting register values."""

    def construct_mapping(self, node: yaml.MappingNode, deep: bool = False) -> dict:
        """Read a mapping with unique string keys.

        Returns:
            The decoded mapping.
        """
        mapping = {}
        for key_node, value_node in node.value:
            key = self.construct_object(key_node, deep=deep)
            if not isinstance(key, str) or key in mapping:
                raise ValueError(
                    f"register mapping requires unique string keys (line {key_node.start_mark.line + 1})"
                )
            mapping[key] = self.construct_object(value_node, deep=deep)
        return mapping


def load_register(path: Path) -> list[dict[str, Any]]:
    """Read the register and require each item to declare its comparison status.

    Returns:
        Validated register entries in their declared order.
    """
    register = _RegisterLoader(path.read_text(encoding="utf-8")).get_single_data()
    if not isinstance(register, dict) or (register.get("schema"), register.get("release")) != (
        "foundation-register.v1",
        "0.2.0",
    ):
        raise ValueError("expected foundation-register.v1 for release 0.2.0")
    entries = register.get("entries")
    if not isinstance(entries, list) or not entries:
        raise ValueError("register entries must be a non-empty list")

    seen = set()
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("register entry must be a mapping")
        entry_id = entry.get("id")
        if (
            not isinstance(entry_id, str)
            or not re.fullmatch(r"F-\d{2}", entry_id)
            or entry_id in seen
        ):
            raise ValueError(f"invalid or duplicate register id: {entry_id}")
        seen.add(entry_id)
        _validate_entry(entry)

    if not any(entry["kind"] in FROZEN_KINDS for entry in entries):
        raise ValueError("register has no checksum entries")
    if not any(entry["value"] for entry in entries):
        raise ValueError("register has no recorded values to compare")
    return entries


def _validate_entry(entry: dict[str, Any]) -> None:
    """Require applicable fields and finite, comparable JSON values."""
    entry_id = entry["id"]
    kind = entry.get("kind")
    if not isinstance(kind, str) or kind not in KINDS or "value" not in entry:
        raise ValueError(f"{entry_id}: expected a register kind and value")
    values = entry["value"]
    pending = entry.get("pending")
    scope = entry.get("scope")
    if pending is not None and (not isinstance(pending, str) or not pending.strip()):
        raise ValueError(f"{entry_id}: invalid pending dependency")
    if scope is not None and (
        not isinstance(scope, str) or not scope.strip() or values is not None or pending is not None
    ):
        raise ValueError(f"{entry_id}: scope notes cannot also declare values or pending checks")
    comparisons = entry.get("comparisons", {})
    if not isinstance(comparisons, dict) or (comparisons and values is None):
        raise ValueError(f"{entry_id}: invalid comparisons")
    if values is None:
        if pending is None and (scope is None or kind in FROZEN_KINDS):
            raise ValueError(f"{entry_id}: missing value without a pending dependency")
        return
    if not isinstance(values, dict) or not values:
        raise ValueError(f"{entry_id}: value must map episode field paths to expected values")
    _validate_episode_values(entry_id, values)
    for arm, changes in comparisons.items():
        if (
            not arm.strip()
            or arm == "main"
            or not changes
            or not isinstance(changes, dict)
            or changes.keys() - values.keys()
        ):
            raise ValueError(f"{entry_id}: invalid comparison fields for {arm}")
        _validate_episode_values(entry_id, changes)


def _validate_episode_values(entry_id: str, values: dict[str, Any]) -> None:
    """Validate field paths and optional per-scenario expectations."""
    for field, expected in values.items():
        if not re.fullmatch(
            r"(?:action_latency|effective_physics|algorithm_metadata|metric_parameters|metrics|outcome|scenario_params)"
            r"(?:\.[\w-]+)+",
            field,
        ):
            raise ValueError(f"{entry_id}: invalid episode field path: {field}")
        for selector, (_, label) in _SELECTORS.items():
            if not isinstance(expected, dict) or selector not in expected:
                continue
            cases = expected[selector]
            if (
                len(expected) != 1
                or not isinstance(cases, dict)
                or not cases.keys() - {"default"}
                or any(not name.strip() for name in cases)
            ):
                raise ValueError(f"{entry_id}: invalid {label}-specific value for {field}")
    json.dumps(values, sort_keys=True, allow_nan=False)


def frozen_register_json(entries: list[dict[str, Any]]) -> str:
    """Encode the frozen items to the exact content the campaign hashes.

    Returns:
        Compact, sorted-key JSON of the frozen triples, ordered by entry id.
    """
    triples = [
        [entry["id"], entry["kind"], entry["value"]]
        for entry in sorted(entries, key=lambda row: row["id"])
        if entry["kind"] in FROZEN_KINDS
    ]
    return canonical_dumps(triples)


def comparison_entries(
    entries: list[dict[str, Any]], arm: str
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Apply the registered treatment without modifying the shared reference.

    Returns:
        The complete expectations for this comparison and the fields to retain in its receipt.
    """
    expected = []
    changes = {}
    for entry in entries:
        treatment = entry.get("comparisons", {}).get(arm)
        if treatment:
            changes.update(treatment)
            expected.append({**entry, "value": {**entry["value"], **treatment}})
        else:
            expected.append(entry)
    if not changes:
        raise ValueError(f"no registered foundation comparison for {arm}")
    return expected, changes


def compare_episode(entries: list[dict[str, Any]], episode: Any) -> None:
    """Require every concrete register value to match the effective episode value."""
    if not isinstance(episode, dict) or not isinstance(episode.get("effective_physics"), dict):
        raise ValueError("missing effective_physics witness")
    if episode["effective_physics"].get("schema_version") != "effective-physics.v1":
        raise ValueError("expected effective-physics.v1 witness")
    for entry in entries:
        for field, expected in (entry["value"] or {}).items():
            expected = value_for_episode(episode, entry["id"], expected)
            if expected is not MISSING:
                _compare_field(episode, entry["id"], field, expected)


def value_for_episode(episode: dict[str, Any], entry_id: str, expected: Any) -> Any:
    """Return the value for this episode's scenario or planner, or the one value for all.

    Returns:
        The expected value; ``MISSING`` when the register names no value for this episode.
    """
    for selector, (name_field, label) in _SELECTORS.items():
        if isinstance(expected, dict) and selector in expected:
            name = episode.get(name_field)
            if not isinstance(name, str) or not name.strip():
                raise ValueError(f"{entry_id}: missing {name_field} for {label}-specific value")
            cases = expected[selector]
            return cases.get(name, cases.get("default", MISSING))
    return expected


def _compare_field(episode: dict[str, Any], entry_id: str, field: str, expected: Any) -> None:
    """Distinguish a required omission in a historical record from a JSON null."""
    observed = _episode_field(episode, field)
    if expected == {"$absent": True}:
        if observed is not MISSING:
            raise ValueError(f"{entry_id}: {field} mismatch (expected absent)")
        return
    if observed is MISSING:
        raise ValueError(f"{entry_id}: missing episode field {field}")
    if canonical_dumps(observed) != canonical_dumps(expected):
        raise ValueError(
            f"{entry_id}: {field} mismatch (expected {expected!r}, recorded {observed!r})"
        )


def _episode_field(episode: dict[str, Any], field: str) -> Any:
    """Follow a register field path through a raw episode object.

    Returns:
        The recorded value or a sentinel for an absent key.
    """
    observed: Any = episode
    for part in field.split("."):
        if not isinstance(observed, dict) or part not in observed:
            return MISSING
        observed = observed[part]
    return observed
