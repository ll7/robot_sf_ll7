"""Preregister episode keys and retain their input identity through aggregation."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from itertools import product
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml

from robot_sf.benchmark.algorithm_readiness import (
    has_predictive_alias_collision,
    predictive_planner_key,
)
from robot_sf.benchmark.identity.hash_utils import sha256_file
from robot_sf.benchmark.json_artifacts import episode_json_record
from robot_sf.common.atomic_io import atomic_write_json, atomic_write_text
from robot_sf.planner.socnav_base import PREDICTIVE_PREDICTOR_CONSTANT_VELOCITY

if TYPE_CHECKING:
    from collections.abc import Iterable

    from robot_sf.benchmark.camera_ready._config_types import CampaignConfig


EpisodeKey = tuple[str, str, str, int]
INVENTORY_FILENAME = "episode_inventory.json"
_LEARNED_ALGORITHMS = {"ppo", "guarded_ppo", "sacadrl", "prediction_planner", "predictive_cem"}
# Prediction Planner and Predictive CEM load no weights when their profile selects the
# constant-velocity pedestrian predictor (plan amendments 2026-12-11 and 2026-12-15).
_PREDICTIVE_ALGORITHMS = {"prediction_planner", "predictive_cem"}
_PREDICTOR_SELECTOR = "predictive_pedestrian_predictor"
_REPOSITORY_ROOT = Path(__file__).resolve().parents[3]


def build_inventory(cfg: CampaignConfig, scenarios: list[dict[str, Any]]) -> dict[str, Any]:
    """Return a deterministic manifest of planner, kinematics, scenario and seed keys."""
    spec = cfg.episode_inventory
    if spec is None:
        raise ValueError("Campaign has no episode_inventory declaration")
    planners = [planner.key for planner in cfg.planners if planner.enabled]
    if has_predictive_alias_collision(planners):
        raise ValueError("duplicate predictive_cem planner in inventory")
    arms = product(planners, cfg.kinematics_matrix)
    cells = [(scenario["name"], seed) for scenario in scenarios for seed in scenario["seeds"]]
    keys = sorted((*arm, *cell) for arm, cell in product(arms, cells))
    check_keys(keys, keys)
    if len(keys) != spec.expected_count:
        raise ValueError(
            f"Episode inventory expected {spec.expected_count} keys, found {len(keys)}"
        )
    return {
        "schema_version": "campaign-episode-inventory.v1",
        "campaign": cfg.name,
        "campaign_config_sha256": cfg.source_config_sha256,
        "scenario_matrix_sha256": sha256_file(cfg.scenario_matrix_path),
        "register_sha256": sha256_file(spec.register_path),
        "episode_keys": [list(key) for key in keys],
    }


def write_inventory(path: Path, payload: dict[str, Any]) -> None:
    """Write the plan atomically and refuse changes to an existing registration."""
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != payload:
            raise ValueError("Episode inventory differs from the existing registration")
        return
    atomic_write_json(path, payload)


def check_keys(expected: Iterable[EpisodeKey], rows: Iterable[EpisodeKey]) -> None:
    """Refuse missing, duplicate or unregistered episode keys without printing seeds."""
    expected_set = set(expected)
    observed = Counter(rows)
    duplicates = sum(count - 1 for count in observed.values())
    missing = len(expected_set - observed.keys())
    unexpected = len(observed.keys() - expected_set)
    if duplicates or missing or unexpected:
        raise ValueError(
            f"Episode inventory mismatch (missing={missing}, duplicate={duplicates}, "
            f"unexpected={unexpected})"
        )


def staged_weight_hashes(planners: list[dict[str, Any]]) -> dict[str, str | None]:
    """Return each arm's checkpoint hash from the locally measured preflight inputs."""
    hashes = {}
    for planner in planners:
        if not planner["enabled"]:
            continue
        key = planner["key"]
        refs = planner["checkpoint_provenance"]["references"]
        uses_cv = _selects_constant_velocity(planner)
        if not refs and (
            predictive_planner_key(planner["algo"]) not in _LEARNED_ALGORITHMS or uses_cv
        ):
            hashes[key] = None
            continue
        digests = {ref.get("checkpoint_sha256") for ref in refs}
        if (
            len(digests) != 1
            or any(ref.get("hash_source") != "computed_file" for ref in refs)
            or not _is_sha256(next(iter(digests)))
        ):
            raise ValueError(f"Episode identity needs a locally measured weight SHA-256 for {key}")
        hashes[key] = next(iter(digests))
    return hashes


def _selects_constant_velocity(planner: dict[str, Any]) -> bool:
    """Return True for a predictive arm whose profile selects the constant-velocity predictor.

    Such an arm extrapolates observed pedestrian velocities and loads no checkpoint, so it has no
    weight hash. Any other learned arm without a measured hash stays refused.
    """
    raw_path = planner.get("algo_config_path")
    if predictive_planner_key(planner["algo"]) not in _PREDICTIVE_ALGORITHMS or not raw_path:
        return False
    path = Path(str(raw_path))
    if not path.is_absolute():
        path = _REPOSITORY_ROOT / path
    try:
        profile = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError):
        return False
    if (
        isinstance(profile, dict)
        and str(profile.get("forecast_variant", "none")).strip().lower() == "cv"
    ):
        raise ValueError(
            "Release profiles cannot use forecast_variant=cv. Use the constant_velocity selector."
        )
    return (
        isinstance(profile, dict)
        and profile.get(_PREDICTOR_SELECTOR) == PREDICTIVE_PREDICTOR_CONSTANT_VELOCITY
    )


def _is_sha256(value: object) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[a-f0-9]{64}", value) is not None


def _row_keys(
    rows: Iterable[dict[str, Any]], planner: str, kinematics: str
) -> Iterable[EpisodeKey]:
    for row in rows:
        scenario, seed = row.get("scenario_id"), row.get("seed")
        if not isinstance(scenario, str) or type(seed) is not int:
            raise ValueError("Episode row has an invalid scenario or seed key")
        yield planner, kinematics, scenario, seed


def retain_arm_identity(
    *,
    inventory: dict[str, Any],
    planner: str,
    kinematics: str,
    weight_sha256: str | None,
    rows: list[dict[str, Any]],
    episodes_path: Path,
) -> list[EpisodeKey]:
    """Check raw rows against preregistration and atomically attach row identity.

    Returns:
        The arm's registered keys for the post-aggregation check.
    """
    expected = [tuple(key) for key in inventory["episode_keys"] if key[:2] == [planner, kinematics]]
    row_keys = list(_row_keys(rows, planner, kinematics))
    check_keys(expected, row_keys)
    for row, key in zip(rows, row_keys, strict=True):
        observation = row.get("algorithm_metadata", {}).get("observation_digest")
        digest = observation.get("sha256") if isinstance(observation, dict) else None
        identity = {
            "episode_key": list(key),
            "scenario_matrix_sha256": inventory["scenario_matrix_sha256"],
            "register_sha256": inventory["register_sha256"],
            "weight_sha256": weight_sha256,
            "observation_digest": digest,
        }
        if "campaign_episode_identity" in row and row["campaign_episode_identity"] != identity:
            raise ValueError("Retained episode identity differs from the current registration")
        row.update(episode_json_record(row))
        row["campaign_episode_identity"] = identity
    atomic_write_text(
        episodes_path,
        "".join(json.dumps(row, allow_nan=False) + "\n" for row in rows),
    )
    return expected


def check_aggregated_arm(
    rows: list[dict[str, Any]], expected: list[EpisodeKey], planner: str, kinematics: str
) -> None:
    """Recheck the key set on the rows retained after aggregation."""
    check_keys(expected, _row_keys(rows, planner, kinematics))


def main() -> None:
    """Write an episode inventory without launching a benchmark."""
    from robot_sf.benchmark.camera_ready._config import (  # noqa: PLC0415
        _load_campaign_scenarios,
        load_campaign_config,
    )

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cfg = load_campaign_config(args.config)
    write_inventory(args.output, build_inventory(cfg, _load_campaign_scenarios(cfg)))


if __name__ == "__main__":
    main()
