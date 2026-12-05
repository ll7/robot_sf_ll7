"""Profile PPO training environments, measure fixed-action throughput, and save replay bytes.

Run from the checkout being measured with the training extra installed. Match
numerical thread limits and PYTHONHASHSEED across the two checkouts. For replay,
compare the decompressed byte streams, since gzip headers include metadata.
"""

import argparse
import cProfile
import gzip
import json
import os
import pstats
import random
import struct
import subprocess
import sys
import tempfile
import time
from functools import partial
from pathlib import Path

os.environ["LOGURU_LEVEL"] = "ERROR"
os.environ["PYGAME_HIDE_SUPPORT_PROMPT"] = "1"

import numpy as np
from stable_baselines3.common.vec_env import SubprocVecEnv

from scripts.training.train_ppo import (
    _make_training_env,
    load_expert_training_config,
    load_scenarios,
)

RECIPE = "configs/training/ppo/expert_ppo_release_contract_b_seed1002.yaml"
SCENARIOS = (
    "classic_bottleneck_medium",
    "classic_doorway_low",
    "classic_urban_crossing_medium",
)
DEV_SEEDS = (1002, 1019, 1031, 1047, 1063, 1079, 1093, 1117)


def make_env(rank, map_index=None):
    """Build the training-configured environment for one fixed map or a cycling worker."""
    config = load_expert_training_config(RECIPE)
    selected = {
        row["name"]: row
        for row in load_scenarios(config.scenario_config)
        if row["name"] in SCENARIOS
    }
    scenarios = [selected[name] for name in SCENARIOS]
    return _make_training_env(
        DEV_SEEDS[rank],
        scenario=scenarios[map_index] if map_index is not None else None,
        scenario_definitions=scenarios,
        scenario_path=config.scenario_config,
        exclude_scenarios=(),
        suite_name="ppo_imitation",
        algorithm_name=config.policy_id,
        env_overrides=config.env_overrides,
        env_factory_kwargs=config.env_factory_kwargs,
        scenario_sampling={"strategy": "cycle", "episode_seed_pool": DEV_SEEDS},
        domain_randomization=config.domain_randomization,
    )()


def start_worker(rank, map_index=None):
    """Seed process-local generators before initializing the training environment."""
    random.seed(DEV_SEEDS[rank])
    np.random.seed(DEV_SEEDS[rank])
    return make_env(rank, map_index)


def actions(tick, workers):
    """Return a fixed sequence of forward/backward and left/right commands."""
    turn = 0.03 if (tick // 23) % 2 == 0 else -0.03
    speed = 0.2 if (tick // 43) % 2 == 0 else -0.2
    return np.tile(np.array([speed, turn], dtype=np.float32), (workers, 1))


def record(output, obs, *, grid_only=False):
    """Write all observation fields with their names, shapes, dtypes, and bytes."""
    for name in ("occupancy_grid",) if grid_only else sorted(obs):
        value = np.asarray(obs[name])
        output.write(json.dumps([name, value.dtype.str, value.shape]).encode() + b"\n")
        output.write(value.tobytes(order="C"))


def replay(prefix, warm_profile, *, grid_only=False):
    """Profile steps across fixed map/seed episodes and save full observation streams."""
    if warm_profile:
        for map_index in range(len(SCENARIOS)):
            env = start_worker(0, map_index)
            try:
                env.reset(seed=DEV_SEEDS[0])
                for tick in range(96):
                    _, _, done, truncated, _ = env.step(actions(tick, 1)[0])
                    if done or truncated:
                        break
            finally:
                env.close()
    per_episode = []
    step_profile = cProfile.Profile()
    with gzip.open(str(prefix) + ".obs.gz", "wb", compresslevel=1) as output:
        for map_index, name in enumerate(SCENARIOS):
            for rank in range(len(DEV_SEEDS)):
                env = start_worker(rank, map_index)
                try:
                    obs, _ = env.reset(seed=DEV_SEEDS[rank])
                    output.write(f"{name} {DEV_SEEDS[rank]}\n".encode())
                    record(output, obs, grid_only=grid_only)
                    step = env.step if grid_only else partial(step_profile.runcall, env.step)
                    tick = 0
                    while True:
                        action = actions(tick, 1)[0]
                        obs, reward, terminated, truncated, _ = step(action)
                        output.write(struct.pack("<d??", reward, terminated, truncated))
                        record(output, obs, grid_only=grid_only)
                        tick += 1
                        if terminated or truncated:
                            break
                    per_episode.append((name, DEV_SEEDS[rank], tick))
                finally:
                    env.close()
    print(json.dumps({"episodes": per_episode, "steps": sum(row[-1] for row in per_episode)}))
    if grid_only:
        return
    step_profile.dump_stats(str(prefix) + ".prof")
    pstats.Stats(step_profile).strip_dirs().sort_stats("cumulative").print_stats(10)
    pstats.Stats(step_profile).strip_dirs().sort_stats("time").print_stats(10)
    pstats.Stats(step_profile).strip_dirs().sort_stats("cumulative").print_stats("occupancy_grid")


def check_grid_equivalence(reference: Path) -> None:
    """Compare every raster cell on the fixed workload with the pre-change checkout."""
    harness = Path(__file__).resolve()
    candidate = harness.parents[2]
    reference = reference.resolve()
    if reference == candidate:
        raise ValueError("use a separate checkout with the reference rasterizer")
    with tempfile.TemporaryDirectory(prefix="occupancy-equivalence-") as directory:
        captures = []
        for side, checkout in (("reference", reference), ("candidate", candidate)):
            prefix = Path(directory) / side
            env = {
                **os.environ,
                "PYTHONPATH": os.pathsep.join(map(str, (checkout, checkout / "fast-pysf"))),
                "PYTHONHASHSEED": "0",
                "CUDA_VISIBLE_DEVICES": "",
                **dict.fromkeys(
                    (
                        "OMP_NUM_THREADS",
                        "OPENBLAS_NUM_THREADS",
                        "MKL_NUM_THREADS",
                        "NUMEXPR_NUM_THREADS",
                        "NUMBA_NUM_THREADS",
                    ),
                    "1",
                ),
            }
            subprocess.run(
                [sys.executable, str(harness), "--grid-replay", str(prefix)],
                cwd=checkout,
                env=env,
                check=True,
            )
            captures.append(prefix.with_suffix(".obs.gz"))

        with gzip.open(captures[0], "rb") as old, gzip.open(captures[1], "rb") as new:
            offset = 0
            while expected := old.read(1 << 20):
                actual = new.read(len(expected))
                if actual != expected:
                    raise AssertionError(f"occupancy replay differs in block at byte {offset}")
                offset += len(expected)
            if new.read(1):
                raise AssertionError("candidate occupancy replay has extra data")
            print(f"Occupancy grid replay matched exactly ({offset:,} bytes).")


def bench(workers, steps, reps):
    """Measure warmed environment throughput over SB3's subprocess transport."""
    with_vec = SubprocVecEnv(
        [partial(start_worker, i) for i in range(workers)], start_method="spawn"
    )
    fixed_actions = [actions(t, workers) for t in range(steps)]
    results = []
    try:
        # Seed the ScenarioSwitchingEnv via the fixed pool and warm the process before timing.
        with_vec.reset()
        for a in fixed_actions[:96]:
            with_vec.step(a)
        for _ in range(reps):
            start = time.perf_counter()
            for a in fixed_actions:
                with_vec.step(a)
            seconds = time.perf_counter() - start
            results.append(
                {"seconds": seconds, "steps": steps * workers, "sps": steps * workers / seconds}
            )
        print(
            json.dumps(
                {
                    "workers": workers,
                    "trials": results,
                    "coverage": with_vec.get_attr("scenario_coverage"),
                }
            )
        )
    finally:
        with_vec.close()


def vector_replay(workers, steps, target):
    """Capture the first worker's full replay stream at one subprocess width."""
    with_vec = SubprocVecEnv(
        [partial(start_worker, i) for i in range(workers)], start_method="spawn"
    )
    try:
        with gzip.open(target, "wb", compresslevel=1) as output:
            obs = with_vec.reset()
            record(output, {name: value[0] for name, value in obs.items()})
            for tick in range(steps):
                obs, rewards, dones, infos = with_vec.step(actions(tick, workers))
                output.write(
                    struct.pack("<d??", rewards[0], dones[0], infos[0]["TimeLimit.truncated"])
                )
                if dones[0]:
                    record(output, infos[0]["terminal_observation"])
                record(output, {name: value[0] for name, value in obs.items()})
        print(
            json.dumps(
                {
                    "workers": workers,
                    "shared_rank": 0,
                    "steps": steps,
                    "coverage": with_vec.get_attr("scenario_coverage")[0],
                }
            )
        )
    finally:
        with_vec.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--replay", type=Path)
    modes.add_argument("--grid-replay", type=Path, help=argparse.SUPPRESS)
    modes.add_argument(
        "--check-grid-equivalence",
        type=Path,
        metavar="REFERENCE_CHECKOUT",
        help="compare all occupancy cells against a checkout of the pre-change source",
    )
    parser.add_argument("--warm-profile", action="store_true")
    modes.add_argument("--vec-replay", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--reps", type=int, default=3)
    args = parser.parse_args()
    if not 1 <= args.workers <= len(DEV_SEEDS):
        parser.error(f"--workers must be between 1 and {len(DEV_SEEDS)}")
    if args.steps < 1 or args.reps < 1:
        parser.error("--steps and --reps must be positive")
    if args.check_grid_equivalence:
        check_grid_equivalence(args.check_grid_equivalence)
    elif args.grid_replay:
        replay(args.grid_replay, False, grid_only=True)
    elif args.replay:
        replay(args.replay, args.warm_profile)
    elif args.vec_replay:
        vector_replay(args.workers, args.steps, args.vec_replay)
    else:
        bench(args.workers, args.steps, args.reps)
