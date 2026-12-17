"""Content identities shared by the campaign runner and step-zero pairing check."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

from robot_sf.benchmark.identity.hash_utils import sha256_file, stable_hash

if TYPE_CHECKING:
    from collections.abc import Iterable

    from robot_sf.benchmark.camera_ready._config_types import PlannerSpec


def campaign_reset_inputs(
    config_sha256: str | None, scenario_sources_sha256: str | None, planners: Iterable[PlannerSpec]
) -> dict[str, Any] | None:
    """Bind a campaign YAML, its parsed matrix closure, and each enabled planner file.

    Returns:
        The input digests, or None if the inputs cannot be bound to source bytes.
    """
    if not config_sha256 or not scenario_sources_sha256:
        return None
    try:
        planner_hashes = {
            p.key: sha256_file(p.algo_config_path) if p.algo_config_path else None
            for p in planners
            if p.enabled
        }
    except OSError:
        return None
    return {
        "campaign_config_sha256": config_sha256,
        "scenario_sources_sha256": scenario_sources_sha256,
        "planner_config_sha256": planner_hashes,
    }


def reset_assets_sha256(records: Any) -> str | None:
    """Hash the parser-consumed map and route records without including private paths.

    Returns:
        The reset asset digest, or None if the records cannot establish it.
    """
    if not isinstance(records, list) or not records:
        return None
    inputs = []
    for record in records:
        if not isinstance(record, dict):
            return None
        digest = record.get("sha256")
        role, parser, map_id = record.get("role"), record.get("parser"), record.get("map_id", "")
        if not isinstance(digest, str) or re.fullmatch(r"[a-f0-9]{64}", digest) is None:
            return None
        if not all(isinstance(value, str) for value in (role, parser, map_id)):
            return None
        inputs.append((role, parser, map_id, digest))
    return stable_hash(sorted(inputs))
