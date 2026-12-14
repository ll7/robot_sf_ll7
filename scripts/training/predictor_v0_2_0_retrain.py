"""Steps of the 0.2.0 pedestrian-predictor retrain, driven by one recipe file.

Subcommands (run from the repository root):

* ``draw-master``: draw a master seed from the training band and print it.
* ``split``: seed-disjoint seed manifests from the recipe and a master seed; the test role
  holds out whole scenario families (``family_holdout``) or only seeds (``seed_holdout``).
* ``collect``: run the predictive collector on one manifest with the recipe's settings.
* ``merge``: concatenate collector shards of one role; refuses mixed metadata.
* ``train``: run the predictor trainer with the recipe's settings and the validation file.
* ``evaluate``: ADE/FDE of checkpoints and constant velocity on the held-out test set, and
  the recipe's acceptance gate.

The recipes are ``configs/training/predictive/predictor_v0_2_0_world_residual.yaml``
(family holdout) and ``configs/training/predictive/predictor_v0_2_0_world_all57.yaml`` (seed
holdout); the Slurm entry point is ``SLURM/predictor_v0_2_0_retrain.sbatch``.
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
    return recipe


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
    for role in ROLES:
        names = scenarios["test" if role == "test" else "fit"]
        count = int(shards[role])
        manifests[role] = []
        for index in range(count):
            mapping = dict.fromkeys(names[index::count], seeds[role])
            if not mapping:
                continue
            path = out / f"{role}_shard{index:02d}.yaml"
            path.write_text(yaml.safe_dump(mapping, sort_keys=True), encoding="utf-8")
            manifests[role].append(path.name)
    summary = {
        "schema_version": "predictor_retrain_split.v1",
        "recipe": str(recipe_path),
        "recipe_sha256": _sha256(recipe_path),
        "world": recipe["world"],
        "world_sha256": _sha256(Path(recipe["world"])),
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
    (out / "split_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def collector_argv(recipe: dict[str, Any], manifest: Path, output: Path) -> list[str]:
    """Return the collector command for one manifest.

    Returns:
        The argument vector, starting with the running interpreter.
    """
    collection = recipe["collection"]
    return [
        sys.executable,
        str(COLLECTOR),
        "--scenario-matrix",
        str(recipe["world"]),
        "--seed-manifest",
        str(manifest),
        "--max-steps",
        str(collection["max_steps"]),
        "--max-agents",
        str(collection["max_agents"]),
        "--horizon-steps",
        str(collection["horizon_steps"]),
        "--max-speed",
        str(collection["max_speed"]),
        "--output",
        str(output),
    ]


def merge_shards(shards: list[Path], out: Path) -> dict[str, Any]:
    """Concatenate one role's shards; refuse mixed collector metadata or overwrite.

    Returns:
        A short summary of the merged dataset.
    """
    if out.exists():
        raise FileExistsError(f"refusing to overwrite {out}")
    parts: dict[str, list[np.ndarray]] = {key: [] for key in _ARRAYS}
    metadata: tuple[str, str] | None = None
    for shard in shards:
        with np.load(shard) as data:
            shard_meta = (str(data["supervision_metadata_json"]), str(data["feature_schema_json"]))
            if metadata is None:
                metadata = shard_meta
            elif shard_meta != metadata:
                raise ValueError(f"collector metadata differs in {shard}")
            for key in _ARRAYS:
                parts[key].append(np.asarray(data[key]))
    if metadata is None:
        raise ValueError("no shards to merge")
    arrays = {key: np.concatenate(values, axis=0) for key, values in parts.items()}
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        **arrays,
        supervision_metadata_json=metadata[0],
        feature_schema_json=metadata[1],
    )
    return {
        "out": str(out),
        "shards": [Path(shard).name for shard in shards],
        "samples": int(arrays["state"].shape[0]),
    }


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


def _displacement_errors(
    predict, data: dict[str, np.ndarray], batch: int = 1024
) -> dict[str, float | int]:
    """Accumulate ADE and FDE over valid target points.

    Returns:
        ADE, FDE and the counted points.
    """
    sums = np.zeros(4)
    for start in range(0, data["state"].shape[0], batch):
        part = slice(start, start + batch)
        predicted = predict(data["state"][part], data["mask"][part])
        valid = data["target_mask"][part]
        error = np.linalg.norm(predicted - data["target"][part], axis=-1)
        sums += [
            float((error * valid).sum()),
            float(valid.sum()),
            float((error[..., -1] * valid[..., -1]).sum()),
            float(valid[..., -1].sum()),
        ]
    return {
        "ade_m": sums[0] / max(sums[1], 1.0),
        "fde_m": sums[2] / max(sums[3], 1.0),
        "points": int(sums[1]),
        "final_points": int(sums[3]),
    }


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


def evaluate(
    recipe: dict[str, Any], dataset: Path, checkpoints: dict[str, Path], candidate: str
) -> dict[str, Any]:
    """Score checkpoints and constant velocity on the held-out test set; apply the gate.

    Returns:
        Per-predictor ADE/FDE and the gate verdict for ``candidate``.
    """
    import torch

    from robot_sf.planner.predictive_model import load_predictive_checkpoint

    acceptance = recipe["acceptance"]
    with np.load(dataset) as raw:
        data = {key: np.asarray(raw[key], dtype=np.float32) for key in _ARRAYS}
    horizon = int(data["target"].shape[2])
    if horizon != int(acceptance["horizon_steps"]):
        raise ValueError(f"test horizon {horizon} differs from the recipe's")
    taus = (np.arange(1, horizon + 1, dtype=np.float32) * float(acceptance["dt"]))[
        None, None, :, None
    ]

    def constant_velocity(state: np.ndarray, _mask: np.ndarray) -> np.ndarray:
        return state[:, :, None, 0:2] + state[:, :, None, 2:4] * taus

    results = {"constant_velocity": _displacement_errors(constant_velocity, data)}
    for label, path in checkpoints.items():
        model, _payload = load_predictive_checkpoint(path, map_location="cpu")
        model.eval()

        def learned(state: np.ndarray, mask: np.ndarray, model=model) -> np.ndarray:
            with torch.no_grad():
                inputs = torch.from_numpy(state[:, :, : model.config.input_dim])
                out = model(inputs, torch.from_numpy(mask))["future_positions"]
            return out.numpy()

        results[label] = {**_displacement_errors(learned, data), "checkpoint_sha256": _sha256(path)}
    if candidate not in results:
        raise ValueError(f"candidate {candidate!r} is not among the checkpoints")
    baseline = results["constant_velocity"]
    chosen = results[candidate]
    passed = gate_passes(chosen, baseline)
    return {
        "dataset": str(dataset),
        "dataset_sha256": _sha256(dataset),
        "results": results,
        "gate": {
            "candidate": candidate,
            "baseline": "constant_velocity",
            "rule": GATE_RULE,
            "passed": passed,
        },
    }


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
