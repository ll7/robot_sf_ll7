"""Steps of the 0.2.0 pedestrian-predictor retrain, driven by one recipe file.

Subcommands (run from the repository root):

* ``draw-master``: draw a master seed from the training band and print it.
* ``split``: seed-disjoint seed manifests from the recipe and a master seed; the test role
  holds out whole scenario families (``family_holdout``) or only seeds (``seed_holdout``).
  A recipe with ``collection.drivers`` also assigns each episode its robot driver.
* ``dev-split``: manifests for the recipe's development seeds (1001-1200 only).
* ``collect``: run the predictive collector on one manifest with the recipe's settings.
* ``merge``: concatenate collector shards of one role; refuses mixed metadata.
* ``train``: run the predictor trainer with the recipe's settings and the validation file.
* ``evaluate``: ADE/FDE of checkpoints and constant velocity on a held-out set, per gate
  group when the data carry an episode table, and the recipe's acceptance gate.

The recipes are ``configs/training/predictive/predictor_v0_2_0_world_residual.yaml``
(family holdout), ``configs/training/predictive/predictor_v0_2_0_world_all57.yaml`` (seed
holdout) and ``configs/training/predictive/predictor_v0_2_0_world_v2.yaml`` (seed holdout on
the PPO comparison's scenes with two drivers); the Slurm entry point is
``SLURM/predictor_v0_2_0_retrain.sbatch``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import secrets
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from robot_sf.benchmark.runtime_seed_guard import check_simulation_seed
from robot_sf.training.layout_seed_journal import (
    TRAINING_LAYOUT_RANGE,
    require_training_layout_seed,
)
from robot_sf.training.scenario_loader import load_scenarios

RECIPE_SCHEMA = "predictor_retrain_recipe.v1"
ROLES = ("train", "val", "test")
FAMILY_HOLDOUT = "family_holdout"
SEED_HOLDOUT = "seed_holdout"
TEST_SPLITS = (FAMILY_HOLDOUT, SEED_HOLDOUT)
DEVELOPMENT_SEEDS = range(1001, 1201)
INVENTORY_WORLD = "ppo_comparison_inventory"
DRIVERS = ("goal", "orca")
GROUP_KEYS = ("source", "driver")
COLLECTOR = Path("scripts/training/collect_predictive_hardcase_data.py")
TRAINER = Path("scripts/training/train_predictive_planner.py")
_ARRAYS = ("state", "target", "mask", "target_mask")


def load_recipe(path: Path) -> dict[str, Any]:
    """Load and check a predictor retrain recipe.

    Returns:
        The recipe mapping.
    """
    recipe = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(recipe, dict) or recipe.get("schema_version") != RECIPE_SCHEMA:
        raise ValueError(f"{path} is not a {RECIPE_SCHEMA} recipe")
    if recipe["seeds"]["band"] == "training_layout":
        recipe["seeds"]["band"] = list(TRAINING_LAYOUT_RANGE)
    if tuple(recipe["seeds"]["band"]) != TRAINING_LAYOUT_RANGE:
        raise ValueError(f"seed band must be the training band {TRAINING_LAYOUT_RANGE}")
    if set(recipe["seeds"]["per_scenario"]) != set(ROLES):
        raise ValueError(f"seed counts must name exactly the roles {ROLES}")
    mode = split_mode(recipe)
    if mode not in TEST_SPLITS:
        raise ValueError(f"test_split must be one of {TEST_SPLITS}, not {mode!r}")
    if mode == FAMILY_HOLDOUT and not recipe.get("heldout_families"):
        raise ValueError("a family_holdout recipe must name its heldout_families")
    if mode == SEED_HOLDOUT and "heldout_families" in recipe:
        raise ValueError("a seed_holdout recipe holds out no families; drop heldout_families")
    if recipe["world"] == INVENTORY_WORLD and mode != SEED_HOLDOUT:
        raise ValueError(f"the {INVENTORY_WORLD} world supports only seed_holdout")
    _check_drivers(recipe)
    _check_acceptance(recipe)
    return recipe


def _check_drivers(recipe: dict[str, Any]) -> None:
    """Refuse unknown drivers, shares that do not sum to one or that split no count exactly."""
    shares = recipe["collection"].get("drivers")
    if shares is None:
        return
    if recipe["world"] != INVENTORY_WORLD:
        raise ValueError(f"drivers need the {INVENTORY_WORLD} world")
    if not shares or set(shares) - set(DRIVERS):
        raise ValueError(f"drivers must be a subset of {DRIVERS}, not {sorted(shares)}")
    if (
        any(float(v) <= 0 for v in shares.values())
        or abs(sum(map(float, shares.values())) - 1) > 1e-9
    ):
        raise ValueError("driver shares must be positive and sum to one")
    dev = recipe.get("acceptance", {}).get("development_seeds")
    counts = [int(n) for n in recipe["seeds"]["per_scenario"].values()]
    if dev:
        counts.append(int(dev[1]) - int(dev[0]) + 1)
    for count in counts:
        for share in shares.values():
            if abs(count * float(share) - round(count * float(share))) > 1e-9:
                raise ValueError(f"driver share {share} of {count} episodes is not a whole number")


def _check_acceptance(recipe: dict[str, Any]) -> None:
    acceptance = recipe.get("acceptance", {})
    dev = acceptance.get("development_seeds")
    if dev is not None:
        first, last = (int(v) for v in dev)
        if first > last or first not in DEVELOPMENT_SEEDS or last not in DEVELOPMENT_SEEDS:
            raise ValueError(f"development_seeds must lie within the development seeds {dev}")
    if "release_tolerance_m" in acceptance:
        groups = acceptance.get("gate_groups", [])
        expected = {"overall", "source=main", "source=wave_2", "driver=goal", "driver=orca"}
        if len(groups) != len(expected) or set(groups) != expected:
            raise ValueError("Release requires exactly the five protocol groups")
        if acceptance["release_tolerance_m"] != 0.001:
            raise ValueError("Release tolerance must be 0.001 m")
        if (
            acceptance["horizon_steps"] != recipe["collection"]["horizon_steps"]
            or acceptance["dt"] != recipe["training"]["residual_dt"]
        ):
            raise ValueError("Collector, trainer and scoring time grids must match")
    for group in acceptance.get("gate_groups", ["overall"]):
        key, _, value = str(group).partition("=")
        allowed = {"source": ("main", "wave_2"), "driver": DRIVERS}
        if group != "overall" and value not in allowed.get(key, ()):
            raise ValueError(f"unknown gate group {group!r}")


def split_mode(recipe: dict[str, Any]) -> str:
    """Return the recipe's test split; recipes without the key hold out whole families.

    Returns:
        ``family_holdout`` or ``seed_holdout`` (or the unchecked value of the key).
    """
    return str(recipe.get("test_split", FAMILY_HOLDOUT))


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def family_split(recipe: dict[str, Any]) -> dict[str, list[str]]:
    """Return scenario names per role family set: ``fit`` (train and val) and ``test``.

    Under ``family_holdout`` the two sets are disjoint whole families. Under ``seed_holdout``
    both are every scenario of the world; the roles then differ only in their seeds, which
    ``check_seeds`` keeps disjoint.

    Returns:
        Mapping with sorted scenario names for ``fit`` and ``test``.
    """
    if recipe["world"] == INVENTORY_WORLD:
        every = sorted(scenario_sources(recipe))
        return {"fit": every, "test": list(every)}
    families: dict[str, list[str]] = defaultdict(list)
    for scenario in load_scenarios(Path(recipe["world"])):
        archetype = (scenario.get("metadata") or {}).get("archetype")
        if not archetype:
            raise ValueError(f"scenario {scenario.get('name')} has no metadata.archetype")
        families[str(archetype)].append(str(scenario["name"]))
    if split_mode(recipe) == SEED_HOLDOUT:
        every = sorted(n for names in families.values() for n in names)
        return {"fit": every, "test": list(every)}
    heldout = set(recipe["heldout_families"])
    missing = heldout - set(families)
    if missing:
        raise ValueError(f"held-out families absent from the world: {sorted(missing)}")
    fit = sorted(n for f, names in families.items() if f not in heldout for n in names)
    test = sorted(n for f, names in families.items() if f in heldout for n in names)
    return {"fit": fit, "test": test}


def _inventory() -> Any:
    from robot_sf.training.ppo_comparison import comparison_inventory

    return comparison_inventory()


def scenario_sources(recipe: dict[str, Any]) -> dict[str, str]:
    """Return each scene's source matrix (``main`` or ``wave_2``) of the inventory world.

    Returns:
        Scene name to source; empty for a scenario-file world.
    """
    if recipe["world"] != INVENTORY_WORLD:
        return {}
    inventory = _inventory()
    return {**dict.fromkeys(inventory.main, "main"), **dict.fromkeys(inventory.wave_2, "wave_2")}


def world_sha256(recipe: dict[str, Any]) -> str:
    """Hash the world: the scenario file, or the inventory's fully resolved scenes.

    Returns:
        The SHA-256 hex digest.
    """
    if recipe["world"] != INVENTORY_WORLD:
        return _sha256(Path(recipe["world"]))
    scenes = json.dumps(list(_inventory().scenes), sort_keys=True, default=str)
    return hashlib.sha256(scenes.encode("utf-8")).hexdigest()


def assign_drivers(
    recipe: dict[str, Any], seeds: list[int], *, master_seed: int, stream: str
) -> list[int] | list[dict[str, Any]]:
    """Give each episode its driver in the recipe's exact shares, shuffled under the master seed.

    Returns:
        The seeds unchanged for a recipe without drivers; otherwise one ``{seed, driver}``
        entry per seed, in seed order.
    """
    shares = recipe["collection"].get("drivers")
    if not shares:
        return list(seeds)
    labels = [d for d in sorted(shares) for _ in range(round(len(seeds) * float(shares[d])))]
    if len(labels) != len(seeds):
        raise ValueError(f"driver shares do not split {len(seeds)} episodes exactly")
    key = int.from_bytes(hashlib.sha256(stream.encode("utf-8")).digest()[:8], "big")
    np.random.default_rng(np.random.SeedSequence([int(master_seed), key])).shuffle(labels)
    return [{"seed": int(s), "driver": d} for s, d in zip(seeds, labels, strict=True)]


def _driver_counts(manifest_entries: list[list[Any]]) -> dict[str, int]:
    counts = dict.fromkeys(DRIVERS, 0)
    for entries in manifest_entries:
        for entry in entries:
            if isinstance(entry, dict):
                counts[entry["driver"]] += 1
    return {d: n for d, n in counts.items() if n}


def draw_role_seeds(recipe: dict[str, Any], master_seed: int) -> dict[str, list[int]]:
    """Draw disjoint per-role seed lists from the training band under one master seed.

    Returns:
        Sorted seed lists for train, val and test.
    """
    require_training_layout_seed(master_seed)
    lower, upper = TRAINING_LAYOUT_RANGE
    counts = recipe["seeds"]["per_scenario"]
    total = sum(int(counts[role]) for role in ROLES)
    rng = np.random.default_rng(np.random.SeedSequence(int(master_seed)))
    drawn = rng.choice(np.arange(lower, upper + 1), size=total, replace=False)
    seeds: dict[str, list[int]] = {}
    start = 0
    for role in ROLES:
        stop = start + int(counts[role])
        seeds[role] = sorted(int(seed) for seed in drawn[start:stop])
        start = stop
    return seeds


def check_seeds(seeds: dict[str, list[int]]) -> None:
    """Refuse overlap between roles and any seed outside the training band.

    The training band is disjoint from the development seeds and from every evaluation band
    (campaign loading refuses an evaluation set that overlaps it), so no evaluation or sealed
    seed list is read here.
    """
    every = [seed for role in ROLES for seed in seeds[role]]
    if len(set(every)) != len(every):
        raise ValueError("seed roles overlap")
    for seed in every:
        require_training_layout_seed(seed)
        check_simulation_seed(seed, boundary="predictor retrain split")
    blocked = set(every) & set(DEVELOPMENT_SEEDS)
    if blocked:
        raise ValueError(f"{len(blocked)} drawn seeds are development seeds")


def write_split(recipe_path: Path, master_seed: int, out: Path) -> dict[str, Any]:
    """Write per-shard seed manifests and the split summary.

    Returns:
        The split summary.
    """
    recipe = load_recipe(recipe_path)
    if out.exists():
        raise FileExistsError(f"refusing to reuse split directory {out}")
    scenarios = family_split(recipe)
    seeds = draw_role_seeds(recipe, master_seed)
    check_seeds(seeds)
    out.mkdir(parents=True)
    shards = recipe["collection"]["shards"]
    manifests: dict[str, list[str]] = {}
    by_driver: dict[str, dict[str, int]] = {}
    for role in ROLES:
        names = scenarios["test" if role == "test" else "fit"]
        count = int(shards[role])
        manifests[role] = []
        written: list[list[Any]] = []
        for index in range(count):
            mapping = {
                name: assign_drivers(
                    recipe, seeds[role], master_seed=master_seed, stream=f"{role}:{name}"
                )
                for name in names[index::count]
            }
            if not mapping:
                continue
            written += list(mapping.values())
            path = out / f"{role}_shard{index:02d}.yaml"
            path.write_text(yaml.safe_dump(mapping, sort_keys=True), encoding="utf-8")
            manifests[role].append(path.name)
        by_driver[role] = _driver_counts(written)
    summary = {
        "schema_version": "predictor_retrain_split.v1",
        "recipe": str(recipe_path),
        "recipe_sha256": _sha256(recipe_path),
        "world": recipe["world"],
        "world_sha256": world_sha256(recipe),
        "master_seed": int(master_seed),
        "seed_band": list(TRAINING_LAYOUT_RANGE),
        "test_split": split_mode(recipe),
        "heldout_families": sorted(recipe.get("heldout_families", [])),
        "fit_scenarios": scenarios["fit"],
        "test_scenarios": scenarios["test"],
        "seeds": seeds,
        "episodes": {
            role: len(scenarios["test" if role == "test" else "fit"]) * len(seeds[role])
            for role in ROLES
        },
        "manifests": manifests,
    }
    if recipe["collection"].get("drivers"):
        summary["drivers"] = dict(recipe["collection"]["drivers"])
        summary["episodes_by_driver"] = by_driver
    if recipe["world"] == INVENTORY_WORLD:
        summary["scenario_sources"] = scenario_sources(recipe)
    (out / "split_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def write_development_split(recipe_path: Path, master_seed: int, out: Path) -> dict[str, Any]:
    """Write manifests for the recipe's development seeds over every scene of its world.

    Only seeds inside 1001-1200 are accepted (``load_recipe`` checks the range). Drivers
    are assigned as in :func:`write_split`, under the run's master seed.

    Returns:
        The development split summary.
    """
    recipe = load_recipe(recipe_path)
    dev = recipe.get("acceptance", {}).get("development_seeds")
    if not dev:
        raise ValueError(f"{recipe_path} names no acceptance.development_seeds")
    if out.exists():
        raise FileExistsError(f"refusing to reuse split directory {out}")
    require_training_layout_seed(master_seed)
    seeds = list(range(int(dev[0]), int(dev[1]) + 1))
    for seed in seeds:
        if seed not in DEVELOPMENT_SEEDS:
            raise ValueError(f"seed {seed} is not a development seed")
        check_simulation_seed(seed, boundary="predictor development split")
    names = family_split(recipe)["test"]
    count = int(recipe["collection"]["shards"]["test"])
    out.mkdir(parents=True)
    manifests: list[str] = []
    written: list[list[Any]] = []
    for index in range(count):
        mapping = {
            name: assign_drivers(recipe, seeds, master_seed=master_seed, stream=f"dev:{name}")
            for name in names[index::count]
        }
        if not mapping:
            continue
        written += list(mapping.values())
        path = out / f"dev_shard{index:02d}.yaml"
        path.write_text(yaml.safe_dump(mapping, sort_keys=True), encoding="utf-8")
        manifests.append(path.name)
    summary = {
        "schema_version": "predictor_retrain_dev_split.v1",
        "recipe": str(recipe_path),
        "recipe_sha256": _sha256(recipe_path),
        "world": recipe["world"],
        "world_sha256": world_sha256(recipe),
        "master_seed": int(master_seed),
        "scenarios": names,
        "seeds": seeds,
        "episodes": len(names) * len(seeds),
        "episodes_by_driver": _driver_counts(written),
        "manifests": manifests,
    }
    (out / "dev_split_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def collector_argv(recipe: dict[str, Any], manifest: Path, output: Path) -> list[str]:
    """Return the collector command for one manifest.

    Returns:
        The argument vector, starting with the running interpreter.
    """
    collection = recipe["collection"]
    if recipe["world"] == INVENTORY_WORLD:
        # Episodes run to the campaign horizon in the benchmark episode runner.
        world = ["--scenes", INVENTORY_WORLD]
    else:
        world = ["--scenario-matrix", str(recipe["world"])]
        world += ["--max-steps", str(collection["max_steps"])]
    return [
        sys.executable,
        str(COLLECTOR),
        *world,
        "--seed-manifest",
        str(manifest),
        "--max-agents",
        str(collection["max_agents"]),
        "--horizon-steps",
        str(collection["horizon_steps"]),
        "--max-speed",
        str(collection["max_speed"]),
        "--output",
        str(output),
    ]


def _append_episode_table(
    data: Any,
    episodes: list[dict[str, Any]],
    episode_parts: list[np.ndarray],
    motion: list[np.ndarray],
) -> bool:
    """Append one shard's episode table; its indices shift past the episodes merged so far.

    Returns:
        Whether the shard carries an episode table.
    """
    if "episodes_json" not in data.files:
        return False
    episode_parts.append(np.asarray(data["episode"], dtype=np.int32) + len(episodes))
    rows = json.loads(str(data["episodes_json"]))
    if "robot_motion" in data.files:
        steps = data["robot_motion"]
        if len(steps) != sum(e["steps"] for e in rows):
            raise ValueError("Incomplete robot motion table")
        motion.append(steps)
    episodes += rows
    return True


def _merge_motion(motion: list[np.ndarray], count: int) -> dict[str, np.ndarray]:
    """Keep earlier datasets readable but never silently drop steps from a mixed set."""
    if not motion:
        return {}
    if len(motion) != count:
        raise ValueError("Incomplete robot motion table")
    return {"robot_motion": np.concatenate(motion, axis=0)}


def merge_shards(shards: list[Path], out: Path) -> dict[str, Any]:
    """Concatenate one role's shards; refuse mixed collector metadata or overwrite.

    Returns:
        A short summary of the merged dataset.
    """
    if out.exists():
        raise FileExistsError(f"refusing to overwrite {out}")
    parts: dict[str, list[np.ndarray]] = {key: [] for key in _ARRAYS}
    metadata: tuple[str, str] | None = None
    tables: list[bool] = []
    episodes: list[dict[str, Any]] = []
    episode_parts: list[np.ndarray] = []
    motion: list[np.ndarray] = []
    for shard in shards:
        with np.load(shard) as data:
            shard_meta = (str(data["supervision_metadata_json"]), str(data["feature_schema_json"]))
            if metadata is None:
                metadata = shard_meta
            elif shard_meta != metadata:
                raise ValueError(f"collector metadata differs in {shard}")
            for key in _ARRAYS:
                parts[key].append(np.asarray(data[key]))
            tables.append(_append_episode_table(data, episodes, episode_parts, motion))
    if metadata is None:
        raise ValueError("no shards to merge")
    if len(set(tables)) > 1:
        raise ValueError("some shards carry an episode table and others do not")
    arrays = {key: np.concatenate(values, axis=0) for key, values in parts.items()}
    extra: dict[str, Any] = {}
    if tables[0]:
        extra = {
            "episode": np.concatenate(episode_parts, axis=0),
            "episodes_json": json.dumps(episodes, sort_keys=True),
        }
    extra.update(_merge_motion(motion, len(shards)))
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        **arrays,
        supervision_metadata_json=metadata[0],
        feature_schema_json=metadata[1],
        **extra,
    )
    summary: dict[str, Any] = {
        "out": str(out),
        "shards": [Path(shard).name for shard in shards],
        "samples": int(arrays["state"].shape[0]),
    }
    if tables[0]:
        summary["episodes"] = len(episodes)
    return summary


def trainer_argv(
    recipe: dict[str, Any], *, train: Path, val: Path, output_dir: Path, seed: int
) -> list[str]:
    """Return the trainer command; the master seed also seeds training.

    Returns:
        The argument vector, starting with the running interpreter.
    """
    training = recipe["training"]
    argv = [
        sys.executable,
        str(TRAINER),
        "--dataset",
        str(train),
        "--val-dataset",
        str(val),
        "--output-dir",
        str(output_dir),
        "--model-id",
        str(recipe["model_id"]),
        "--epochs",
        str(training["max_epochs"]),
        "--early-stop-patience",
        str(training["early_stop_patience"]),
        "--batch-size",
        str(training["batch_size"]),
        "--lr",
        str(training["lr"]),
        "--weight-decay",
        str(training["weight_decay"]),
        "--hidden-dim",
        str(training["hidden_dim"]),
        "--message-passing-steps",
        str(training["message_passing_steps"]),
        "--max-val-ade",
        str(training["max_val_ade"]),
        "--max-val-fde",
        str(training["max_val_fde"]),
        "--seed",
        str(int(seed)),
    ]
    if bool(training["velocity_residual"]):
        argv += ["--velocity-residual", "--residual-dt", str(training["residual_dt"])]
    return argv


def _taus(horizon: int, dt: float) -> np.ndarray:
    return (np.arange(1, horizon + 1, dtype=np.float32) * float(dt))[None, None, :, None]


def _per_sample_sums(predict, data: dict[str, np.ndarray], batch: int = 1024) -> np.ndarray:
    """Return, per sample, the error sum and point count over all steps and at the last step.

    Returns:
        Array of shape (samples, 4): error sum, points, final error sum, final points.
    """
    sums = np.zeros((data["state"].shape[0], 4))
    for start in range(0, data["state"].shape[0], batch):
        part = slice(start, start + batch)
        predicted = predict(data["state"][part], data["mask"][part])
        valid = data["target_mask"][part]
        error = np.linalg.norm(predicted - data["target"][part], axis=-1)
        sums[part, 0] = (error * valid).sum(axis=(1, 2))
        sums[part, 1] = valid.sum(axis=(1, 2))
        sums[part, 2] = (error[..., -1] * valid[..., -1]).sum(axis=1)
        sums[part, 3] = valid[..., -1].sum(axis=1)
    return sums


def _errors(sums: np.ndarray) -> dict[str, float | int]:
    """Pool per-sample sums into ADE and FDE over valid target points.

    Returns:
        ADE, FDE and the counted points.
    """
    total = sums.sum(axis=0)
    return {
        "ade_m": float(total[0] / max(total[1], 1.0)),
        "fde_m": float(total[2] / max(total[3], 1.0)),
        "valid_windows": int(np.count_nonzero(sums[:, 1])),
        "final_windows": int(np.count_nonzero(sums[:, 3])),
        "points": int(total[1]),
        "final_points": int(total[3]),
    }


def _displacement_errors(
    predict, data: dict[str, np.ndarray], batch: int = 1024
) -> dict[str, float | int]:
    """Accumulate ADE and FDE over valid target points.

    Returns:
        ADE, FDE and the counted points.
    """
    return _errors(_per_sample_sums(predict, data, batch))


GATE_RULE = (
    "candidate ADE and FDE both strictly below constant velocity; "
    "a tie on either, or no valid target point, fails"
)


def gate_passes(candidate: dict[str, Any], baseline: dict[str, Any]) -> bool:
    """Apply the acceptance gate: the candidate must beat constant velocity on both errors.

    A tie on either error keeps constant velocity, the simpler predictor.

    Returns:
        Whether the candidate's ADE and FDE are both strictly lower.

    Raises:
        ValueError: Either result counts no valid target point or no final point.
    """
    for result in (candidate, baseline):
        if int(result["points"]) <= 0 or int(result["final_points"]) <= 0:
            raise ValueError("no valid target points to compare")
    return bool(candidate["ade_m"] < baseline["ade_m"] and candidate["fde_m"] < baseline["fde_m"])


def _checkpoint_predictor(path: Path):
    """Load a checkpoint on the CPU and return its batch predictor.

    Returns:
        A function from (state, mask) arrays to predicted future positions.
    """
    import torch

    from robot_sf.planner.predictive_model import load_predictive_checkpoint

    model, _payload = load_predictive_checkpoint(path, map_location="cpu")
    model.eval()

    def learned(state: np.ndarray, mask: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            inputs = torch.from_numpy(np.ascontiguousarray(state[:, :, : model.config.input_dim]))
            out = model(inputs, torch.from_numpy(np.ascontiguousarray(mask)))["future_positions"]
        return out.numpy()

    return learned


def _sample_groups(raw: Any, samples: int) -> dict[str, np.ndarray]:
    """Select samples per group: overall, each source and driver, and each source-driver cell.

    Returns:
        Group name to boolean sample mask; only ``overall`` without an episode table.
    """
    groups = {"overall": np.ones(samples, dtype=bool)}
    if "episodes_json" not in raw.files:
        return groups
    episodes = json.loads(str(raw["episodes_json"]))
    index = np.asarray(raw["episode"], dtype=np.int64)
    labels = {key: np.asarray([str(e[key]) for e in episodes])[index] for key in GROUP_KEYS}
    for key in GROUP_KEYS:
        for value in sorted(set(labels[key])):
            groups[f"{key}={value}"] = labels[key] == value
    for source in sorted(set(labels["source"])):
        for driver in sorted(set(labels["driver"])):
            groups[f"source={source},driver={driver}"] = (labels["source"] == source) & (
                labels["driver"] == driver
            )
    return groups


def _release_check(
    groups: dict[str, Any], candidate: str, acceptance: dict[str, Any]
) -> dict[str, Any]:
    """Report the engineering tolerance separately from the original strict test."""
    limit = acceptance["release_tolerance_m"]
    verdicts = {}
    for key in acceptance["gate_groups"]:
        scores = groups[key]
        model, cv = scores[candidate], scores["constant_velocity"]
        paired = all(
            model[k] == cv[k] > 0
            for k in ("points", "final_points", "valid_windows", "final_windows")
        )
        verdicts[key] = paired and all(
            np.isfinite(model[k]) and np.isfinite(cv[k]) and model[k] <= cv[k] + limit
            for k in ("ade_m", "fde_m")
        )
    return {"tolerance_m": limit, "groups": verdicts, "passed": all(verdicts.values())}


def evaluate(
    recipe: dict[str, Any], dataset: Path, checkpoints: dict[str, Path], candidate: str
) -> dict[str, Any]:
    """Score checkpoints and constant velocity on a held-out set; apply the gate per group.

    Returns:
        Per-predictor ADE/FDE overall (``results``) and per group (``groups``), and the gate
        verdict for ``candidate`` in each of the recipe's gate groups.
    """
    acceptance = recipe["acceptance"]
    with np.load(dataset) as raw:
        data = {key: np.asarray(raw[key], dtype=np.float32) for key in _ARRAYS}
        groups = _sample_groups(raw, data["state"].shape[0])
    horizon = int(data["target"].shape[2])
    if horizon != int(acceptance["horizon_steps"]):
        raise ValueError(f"test horizon {horizon} differs from the recipe's")
    taus = _taus(horizon, float(acceptance["dt"]))

    def constant_velocity(state: np.ndarray, _mask: np.ndarray) -> np.ndarray:
        return state[:, :, None, 0:2] + state[:, :, None, 2:4] * taus

    sums = {"constant_velocity": _per_sample_sums(constant_velocity, data)}
    hashes: dict[str, str] = {}
    for label, path in checkpoints.items():
        sums[label] = _per_sample_sums(_checkpoint_predictor(path), data)
        hashes[label] = _sha256(path)
    if candidate not in sums:
        raise ValueError(f"candidate {candidate!r} is not among the checkpoints")
    by_group = {
        group: {
            label: {
                **_errors(values[selected]),
                **({"checkpoint_sha256": hashes[label]} if label in hashes else {}),
            }
            for label, values in sums.items()
        }
        for group, selected in groups.items()
    }
    gate_groups = [str(g) for g in acceptance.get("gate_groups", ["overall"])]
    verdicts: dict[str, bool] = {}
    for group in gate_groups:
        if group not in by_group:
            raise ValueError(f"gate group {group} has no samples in {dataset}")
        verdicts[group] = gate_passes(
            by_group[group][candidate], by_group[group]["constant_velocity"]
        )
    report = {
        "dataset": str(dataset),
        "dataset_sha256": _sha256(dataset),
        "results": by_group["overall"],
        "groups": by_group,
        "gate": {
            "candidate": candidate,
            "baseline": "constant_velocity",
            "rule": GATE_RULE + "; in every gate group",
            "groups": verdicts,
            "passed": all(verdicts.values()),
        },
    }
    if "release_tolerance_m" in acceptance:
        report["release_check"] = _release_check(by_group, candidate, acceptance)
    return report


def _parse_checkpoint(spec: str) -> tuple[str, Path]:
    label, _, path = spec.partition("=")
    if not label or not path:
        raise argparse.ArgumentTypeError("use label=path")
    return label, Path(path)


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line parser.

    Returns:
        The parser with one subparser per step.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("draw-master")
    split = sub.add_parser("split")
    split.add_argument("--recipe", type=Path, required=True)
    split.add_argument("--master-seed", type=int, required=True)
    split.add_argument("--out", type=Path, required=True)
    dev = sub.add_parser("dev-split")
    dev.add_argument("--recipe", type=Path, required=True)
    dev.add_argument("--master-seed", type=int, required=True)
    dev.add_argument("--out", type=Path, required=True)
    collect = sub.add_parser("collect")
    collect.add_argument("--recipe", type=Path, required=True)
    collect.add_argument("--manifest", type=Path, required=True)
    collect.add_argument("--output", type=Path, required=True)
    merge = sub.add_parser("merge")
    merge.add_argument("--out", type=Path, required=True)
    merge.add_argument("shards", type=Path, nargs="+")
    train = sub.add_parser("train")
    train.add_argument("--recipe", type=Path, required=True)
    train.add_argument("--train", type=Path, required=True)
    train.add_argument("--val", type=Path, required=True)
    train.add_argument("--output-dir", type=Path, required=True)
    train.add_argument("--seed", type=int, required=True)
    train.add_argument("trainer_extra", nargs=argparse.REMAINDER)
    score = sub.add_parser("evaluate")
    score.add_argument("--recipe", type=Path, required=True)
    score.add_argument("--dataset", type=Path, required=True)
    score.add_argument("--checkpoint", type=_parse_checkpoint, action="append", required=True)
    score.add_argument("--candidate", required=True)
    score.add_argument("--out", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run one retrain step.

    Returns:
        The step's exit code.
    """
    args = build_parser().parse_args(argv)
    if args.command == "draw-master":
        lower, upper = TRAINING_LAYOUT_RANGE
        print(lower + secrets.randbelow(upper - lower + 1))
        return 0
    if args.command == "split":
        summary = write_split(args.recipe, args.master_seed, args.out)
        print(json.dumps(summary["episodes"]))
        return 0
    if args.command == "dev-split":
        summary = write_development_split(args.recipe, args.master_seed, args.out)
        print(json.dumps({"episodes": summary["episodes"], **summary["episodes_by_driver"]}))
        return 0
    if args.command == "collect":
        return subprocess.call(collector_argv(load_recipe(args.recipe), args.manifest, args.output))
    if args.command == "merge":
        print(json.dumps(merge_shards(args.shards, args.out)))
        return 0
    if args.command == "train":
        extra = [item for item in args.trainer_extra if item != "--"]
        command = trainer_argv(
            load_recipe(args.recipe),
            train=args.train,
            val=args.val,
            output_dir=args.output_dir,
            seed=args.seed,
        )
        return subprocess.call(command + extra)
    report = evaluate(load_recipe(args.recipe), args.dataset, dict(args.checkpoint), args.candidate)
    if args.out.exists():
        raise FileExistsError(f"refusing to overwrite {args.out}")
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["gate"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
