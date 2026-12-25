#!/usr/bin/env python3
"""Generate the three CPU-only beginner quickstart notebooks for Issue #5798.

Writes:
    notebooks/01_run_first_episode.ipynb
    notebooks/02_compare_two_planners.ipynb
    notebooks/03_visualize_trace.ipynb

Each notebook is headless (``SDL_VIDEODRIVER=dummy`` / ``MPLBACKEND=Agg`` set in
its first code cell), deterministic (fixed seeds), and writes its small artifact
under ``output/notebooks/``. The notebooks reuse existing env/planner/trace APIs
and add no new simulation logic.

Regenerate with:
    uv run python scripts/dev/generate_quickstart_notebooks.py
    uv run python scripts/dev/generate_quickstart_notebooks.py --only \
        01_run_first_episode.ipynb 03_visualize_trace.ipynb

Verify committed notebooks without writing:
    uv run python scripts/dev/generate_quickstart_notebooks.py --check
"""

from __future__ import annotations

import argparse
import hashlib
import json
import textwrap
from pathlib import Path
from typing import TYPE_CHECKING, Any

import nbformat as nbf

if TYPE_CHECKING:
    from collections.abc import Sequence

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "notebooks"


def _dedent(src: str) -> str:
    """Strip surrounding blank lines and common leading indentation.

    Notebook source is written as indented triple-quoted strings inside this
    generator; cells must be emitted as clean top-level code/markdown.
    """
    return textwrap.dedent(src).strip("\n")


def _code(src: str) -> nbf.notebooknode:
    return nbf.v4.new_code_cell(_dedent(src))


def _md(src: str) -> nbf.notebooknode:
    return nbf.v4.new_markdown_cell(_dedent(src))


#: Comment marker that documents one intentional internal import when the public
#: facade has no supported equivalent. The notebook contract test verifies that
#: every ``from robot_sf.<submodule>`` import in a generated notebook carries it.
INTERNAL_IMPORT_MARKER = "# internal-import-exception:"


def _shared_setup_cell(notebook_slug: str, seed: int) -> nbf.notebooknode:
    """Build the shared headless setup/discovery cell used by every notebook.

    The cell centralizes headless environment variables, quiet logging, the
    notebook-safe matplotlib helper, repository-root discovery, the git-ignored
    output directory, and the fixed seed so the three notebooks cannot drift
    into divergent setup patterns.

    Args:
        notebook_slug: Output subdirectory name under ``output/notebooks/``.
        seed: Deterministic seed shared by environment and planner setup.

    Returns:
        The generated setup code cell.
    """
    return _code(
        f"""
        import os
        import sys
        from IPython import get_ipython

        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")


        def _inline_matplotlib() -> None:
            # (Re-)arm the notebook inline backend for the next figure.
            ip = get_ipython()
            if ip is not None:
                ip.run_line_magic("matplotlib", "inline")


        # Keep log output quiet so the executed notebook stays readable.
        from loguru import logger
        logger.remove()
        logger.add(sys.stderr, level="ERROR")

        from pathlib import Path

        import matplotlib.pyplot as plt
        import numpy as np

        SEED = {seed}

        # Resolve the repo root robustly regardless of launch directory.
        def _repo_root() -> Path:
            here = Path.cwd()
            for candidate in [here, *here.parents]:
                if (candidate / "pyproject.toml").exists():
                    return candidate
            return here

        REPO_ROOT = _repo_root()

        OUTPUT_DIR = REPO_ROOT / "output/notebooks/{notebook_slug}"
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        print("Repo root:", REPO_ROOT)
        print("Artifacts will be written to:", OUTPUT_DIR.relative_to(REPO_ROOT))
        """
    )


# --------------------------------------------------------------------------------------
# Notebook 01: run a first episode
# --------------------------------------------------------------------------------------
def build_notebook_01() -> nbf.notebooknode:
    """Build the "run a first episode" notebook."""
    nb = nbf.v4.new_notebook()
    nb.metadata = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
    }
    cells = [
        _md(
            """
            # 01 — Run your first Robot SF episode

            This notebook runs a short, **fully deterministic** episode in a Robot SF
            navigation environment using a random policy, then plots the per-step reward.

            **You will learn how to:**
            1. Build a robot navigation environment with the factory function.
            2. Reset it and step it with random actions.
            3. Read the reward signal and plot it with matplotlib.

            > CPU-only, headless, no rendering window, no training. Runs in a few seconds.
            >
            > It mirrors the canonical example at
            > `examples/quickstart/01_basic_robot.py`.
            """
        ),
        _shared_setup_cell("01_run_first_episode", 87234),
        _md(
            "## 1. Build and reset the environment\n\n`robot_sf.make_env()` is the public facade entry point. We seed the factory, the reset, and the action space explicitly so the action/reward trace is reproducible."
        ),
        _code(
            """
            from robot_sf import make_env

            # Seed the factory (Python random + NumPy + env RNGs), the reset, and the
            # action space explicitly. We deliberately avoid set_global_seed here: it
            # also seeds the private Torch/TensorFlow RNGs, which can crash the kernel
            # on the installed stack, and it does NOT seed Gymnasium's action_space RNG.
            env = make_env(debug=False, seed=SEED)
            try:
                observation, info = env.reset(seed=SEED)
            except BaseException:
                # A failed reset must not leak the created environment.
                env.close()
                raise
            env.action_space.seed(SEED)
            print("Environment created and reset.")
            print("Observation type:", type(observation).__name__)
            if hasattr(observation, "keys"):
                print("Observation keys:", list(observation.keys()))
            print("Action space:", env.action_space)
            """
        ),
        _md(
            """
            ## 2. Step the environment with random actions

            Each call to `env.step(action)` returns the Gymnasium 5-tuple
            `(observation, reward, terminated, truncated, info)`. We collect the
            reward at every step. If the episode ends early (collision or success),
            we reset and keep going so the budget is filled.
            """
        ),
        _code(
            """
            N_STEPS = 60
            rewards = []
            collisions = 0

            try:
                for step in range(1, N_STEPS + 1):
                    action = env.action_space.sample()  # random policy
                    observation, reward, terminated, truncated, info = env.step(action)
                    rewards.append(float(reward))
                    if bool(info.get("collision")):
                        collisions += 1
                    if terminated or truncated:
                        observation, info = env.reset()
            finally:
                # Release environment resources on normal and exceptional paths.
                env.close()

            print(f"Stepped {N_STEPS} times.")
            print(f"Total reward: {sum(rewards):.3f}")
            print(f"Collisions: {collisions}")
            """
        ),
        _md(
            "## 3. Plot the reward over time\n\nWe save the figure to `output/` and also display it inline."
        ),
        _code(
            """
            _inline_matplotlib()
            fig, ax = plt.subplots(figsize=(8, 3.2))
            ax.plot(range(1, N_STEPS + 1), rewards, marker=".", linewidth=1)
            ax.axhline(0.0, color="black", linewidth=0.6, alpha=0.5)
            ax.set_xlabel("Simulation step")
            ax.set_ylabel("Reward")
            ax.set_title(f"Per-step reward (random policy, seed={SEED})")
            ax.grid(True, alpha=0.3)
            fig.tight_layout()

            plot_path = OUTPUT_DIR / "reward_curve.png"
            fig.savefig(plot_path, dpi=120)
            print("Saved:", plot_path.relative_to(REPO_ROOT))
            plt.show()
            """
        ),
        _md(
            """
            ## Done

            You built an environment, ran a deterministic episode, and inspected the
            reward signal. The environment is closed as soon as the rollout finishes,
            including on error paths. Next, try **02 — Compare two planners** to see how
            two different navigation strategies behave, or **03 — Visualize a trace** to
            watch an episode as an interactive viewer + trajectory plot.
            """
        ),
    ]
    nb.cells = cells
    return nb


# --------------------------------------------------------------------------------------
# Notebook 02: compare two planners
# --------------------------------------------------------------------------------------
def build_notebook_02() -> nbf.notebooknode:
    """Build the "compare two planners" notebook."""
    nb = nbf.v4.new_notebook()
    nb.metadata = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
    }
    cells = [
        _md(
            """
            # 02 — Compare two planners

            This notebook runs the **same scenario** with **two different planners**
            and compares their outcomes side by side.

            The two planners are:

            - **`simple_policy`** — a built-in goal-seeking policy that steers the
              robot toward its goal.
            - **`random`** — a random policy that ignores the goal (a control/baseline).

            We reuse the benchmark episode runner
            (`robot_sf.benchmark.runner.run_episode`), which loads each planner from
            the baseline registry, builds observations, translates actions, and
            computes a rich metrics dictionary. **No new logic is added** — we only
            call the existing public API and chart the results.

            > CPU-only, deterministic (fixed seed), no model weights required.
            >
            > The metrics here are a small illustrative sample for a single seed —
            > they are **not** a benchmark result.
            """
        ),
        _shared_setup_cell("02_compare_two_planners", 270),
        _md(
            "## 1. Load the shared scenario\n\nWe use the bundled `quickstart_demo_crossing_basic` scenario so both planners face the identical situation."
        ),
        _code(
            """
            from robot_sf import load_scenario

            # internal-import-exception: the facade does not own named-algorithm
            # episode execution or the baseline planner registry; benchmark owners do.
            from robot_sf.benchmark.runner import run_episode  # internal-import-exception: named-algorithm episode runner
            from robot_sf.baselines import list_baselines  # internal-import-exception: baseline planner registry

            SCENARIO_NAME = "quickstart_demo_crossing_basic"

            scenario = load_scenario(SCENARIO_NAME)
            print("Loaded scenario:", scenario["name"])
            print("Map file:", scenario.get("map_file"))
            print("Registered baseline planners:", sorted(list_baselines()))
            print("(plus the built-in goal-seeker known as 'simple_policy' / 'goal')")
            """
        ),
        _md(
            """
            ## 2. Run each planner for one episode

            `run_episode` returns a record whose `metrics` dictionary contains the
            quantities we compare. We keep the horizon short so the notebook stays
            fast.
            """
        ),
        _code(
            """
            HORIZON = 60
            DT = 0.1
            PLANNERS = ["simple_policy", "random"]

            records = {}
            for algo in PLANNERS:
                rec = run_episode(scenario, SEED, horizon=HORIZON, dt=DT, algo=algo)
                records[algo] = rec
                m = rec["metrics"]
                print(
                    f"{algo:>14s}: steps={rec['steps']:>3d}  "
                    f"collisions={int(m['collisions']):>2d}  "
                    f"avg_speed={float(m['avg_speed']):.3f}  "
                    f"path_length={float(m['socnavbench_path_length']):.2f}  "
                    f"success={bool(m['success'])}"
                )
            """
        ),
        _md(
            """
            ## 3. Compare key metrics

            We chart four beginner-friendly metrics for both planners:

            | Metric | Meaning |
            | --- | --- |
            | `collisions` | Number of pedestrian/obstacle collisions in the episode |
            | `avg_speed` | Mean robot speed (m/s) |
            | `socnavbench_path_length` | Total path length travelled (m) |
            | `path_efficiency` | Completion reference distance divided by actual path; N/A for unsuccessful episodes |
            """
        ),
        _code(
            """
            metric_keys = ["collisions", "avg_speed", "socnavbench_path_length", "path_efficiency"]
            metric_labels = ["Collisions", "Avg speed (m/s)", "Path length (m)", "Path efficiency"]

            values = np.array(
                [
                    [
                        float(value) if value is not None else np.nan
                        for value in (records[a]["metrics"][k] for k in metric_keys)
                    ]
                    for a in PLANNERS
                ],
                dtype=float,
            )

            _inline_matplotlib()
            fig, axes = plt.subplots(1, len(metric_keys), figsize=(13, 3.4))
            x = np.arange(len(PLANNERS))
            for j, (ax, label) in enumerate(zip(axes, metric_labels)):
                ax.bar(x, values[:, j], color=["#4C72B0", "#DD8452"])
                ax.set_xticks(x)
                ax.set_xticklabels(PLANNERS, rotation=20, ha="right")
                ax.set_title(label)
                ax.grid(True, axis="y", alpha=0.3)
                for xi, vi in zip(x, values[:, j]):
                    if np.isfinite(vi):
                        ax.text(xi, vi, f"{vi:.2f}", ha="center", va="bottom", fontsize=9)
                    else:
                        ax.text(
                            xi, 0.0, "N/A", transform=ax.get_xaxis_transform(),
                            ha="center", va="bottom", fontsize=9,
                        )
            fig.suptitle(f"Two planners on the same scenario (seed={SEED}, horizon={HORIZON})", y=1.04)
            fig.tight_layout()
            plot_path = OUTPUT_DIR / "planner_comparison.png"
            fig.savefig(plot_path, dpi=120, bbox_inches="tight")
            print("Saved:", plot_path.relative_to(REPO_ROOT))
            plt.show()
            """
        ),
        _md(
            """
            ## 4. Summary table

            A compact, machine-readable comparison written to `output/` alongside the
            figure.
            """
        ),
        _code(
            """
            import json

            summary = {
                "schema_version": "robot_sf_notebook_02_planner_compare.v1",
                "scenario": SCENARIO_NAME,
                "seed": SEED,
                "horizon": HORIZON,
                "dt": DT,
                "claim_boundary": (
                    "Single-seed illustrative comparison for a beginner notebook; "
                    "not a benchmark result."
                ),
                "planners": {
                    algo: {
                        k: records[algo]["metrics"][k] for k in metric_keys
                    }
                    for algo in PLANNERS
                },
            }
            summary_path = OUTPUT_DIR / "comparison_summary.json"
            summary_path.write_text(json.dumps(summary, indent=2) + "\\n", encoding="utf-8")
            print("Saved:", summary_path.relative_to(REPO_ROOT))
            print(json.dumps(summary["planners"], indent=2))
            """
        ),
        _md(
            """
            ## Interpretation

            - The **goal-seeker** (`simple_policy`) usually travels further and faster
              because it actively aims for the goal — but on a crowded map it may
              collide with pedestrians along the way.
            - The **random** planner wanders without purpose, so it tends to stall,
              cover less ground, and time out — but without committing to a direction
              it may also happen to avoid collisions.

            The exact numbers depend on the seed and the single short horizon; this is
            a teaching comparison, not a rigorous evaluation. To draw real conclusions
            you would repeat over many seeds and scenarios (see the benchmark tooling
            under `scripts/benchmark*`).

            Next: **03 — Visualize a trace**.
            """
        ),
    ]
    nb.cells = cells
    return nb


# --------------------------------------------------------------------------------------
# Notebook 03: visualize a trace
# --------------------------------------------------------------------------------------
def build_notebook_03() -> nbf.notebooknode:
    """Build the "visualize a trace" notebook."""
    nb = nbf.v4.new_notebook()
    nb.metadata = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
    }
    cells = [
        _md(
            """
            # 03 — Visualize an episode trace

            This notebook records one deterministic episode to disk (JSONL), then
            produces **three artifacts** that let you *see* what happened:

            1. A **2D trajectory plot** (robot path + pedestrian positions) via matplotlib.
            2. A **top-down map thumbnail** (PNG).
            3. An **interactive Three.js browser viewer** (open `index.html`).

            It reuses the exact recording + playback + viewer pipeline that powers
            `uv run robot-sf demo` (see `scripts/demo/quickstart_demo.py`) — no new
            logic, only the existing public APIs.

            > CPU-only, headless, deterministic (fixed seed).
            """
        ),
        _shared_setup_cell("03_visualize_trace", 270),
        _md(
            """
            ## 1. Run one deterministic, recorded episode

            We build the environment with JSONL recording enabled, drive it with the
            bundled random planner at a fixed seed, and stop the recording when the
            episode finishes. The per-step simulation states are written to a `.jsonl`
            file we can replay.
            """
        ),
        _code(
            """
            from robot_sf import load_scenario, make_env
            from robot_sf.common.artifact_paths import resolve_artifact_path  # internal-import-exception: artifact path policy helper is not exposed by the facade
            from robot_sf.baselines.random_policy import RandomPlanner  # internal-import-exception: random baseline planner is not exposed by the facade

            SCENARIO_NAME = "quickstart_demo_crossing_basic"

            scenario = load_scenario(SCENARIO_NAME)
            recording_dir = resolve_artifact_path(OUTPUT_DIR / "recordings")

            env = make_env(
                scenario=scenario,
                seed=SEED,
                debug=False,
                recording_enabled=True,
                use_jsonl_recording=True,
                recording_dir=str(recording_dir),
                suite_name="notebook",
                scenario_name=SCENARIO_NAME,
                algorithm_name="random",
                recording_seed=SEED,
            )
            try:
                planner = RandomPlanner({"mode": "velocity", "v_max": 1.5}, seed=SEED)
                env.reset(seed=SEED)
                planner.reset(seed=SEED)
            except BaseException:
                # Planner or reset setup failures must not leak the environment.
                env.close()
                raise

            steps = 0
            terminated = truncated = False
            try:
                while not truncated:
                    decision = planner.step({"dt": 0.1, "robot": {}, "agents": []})
                    action = np.array([float(decision["vx"]), float(decision["vy"])], dtype=np.float32)
                    _obs, _reward, terminated, truncated, _info = env.step(action)
                    steps += 1
                    if terminated:
                        break

                env.end_episode_recording()
            finally:
                # Close the environment and recorder on normal and exceptional paths.
                env.close()
            print(f"Episode finished after {steps} steps.")
            """
        ),
        _code(
            """
            # Consume the exact path reported by the recorder. Do not glob the directory:
            # a previous notebook run may have left a newer-looking, stale recording there.
            env_path = getattr(env, "last_recorded_jsonl", None)
            if env_path is None:
                raise FileNotFoundError(
                    "No JSONL recording was produced; the episode recorder did not report "
                    "an output path."
                )
            episode_jsonl = Path(env_path)
            if not episode_jsonl.is_file():
                raise FileNotFoundError(
                    f"The episode recorder reported a missing JSONL file: {episode_jsonl}"
                )
            # Promote a stable copy next to the other artifacts.
            stable_jsonl = OUTPUT_DIR / "episode.jsonl"
            stable_jsonl.write_bytes(episode_jsonl.read_bytes())
            print("Recorded episode:", episode_jsonl.name)
            print("Stable copy:", stable_jsonl.relative_to(REPO_ROOT))
            """
        ),
        _md(
            """
            ## 2. Load the recording and plot the trajectory

            `JSONLPlaybackLoader` reads the JSONL back into a list of visualizable
            states. Each state exposes the robot pose and the pedestrian positions, so
            we can draw the robot's path and the pedestrians' final footprint.
            """
        ),
        _code(
            """
            from robot_sf.render.jsonl_playback import JSONLPlaybackLoader  # internal-import-exception: JSONL playback loader is not exposed by the facade

            episode, map_def = JSONLPlaybackLoader().load_single_episode(stable_jsonl)
            states = episode.states
            print(f"Loaded {len(states)} recorded states.")

            from robot_sf.render import colors as scene  # internal-import-exception: shared scene palette is not exposed by the facade

            robot_path = np.array([s.robot_pose[0] for s in states])
            # Final pedestrian positions (last recorded frame).
            final_peds = states[-1].pedestrian_positions

            _inline_matplotlib()
            fig, ax = plt.subplots(figsize=(6.4, 6.4))
            ax.plot(robot_path[:, 0], robot_path[:, 1], "-", color=scene.ROBOT_HEX, linewidth=2, label="Robot path")
            ax.plot(robot_path[0, 0], robot_path[0, 1], "s", markerfacecolor=scene.ROBOT_FILL_HEX, color=scene.ROBOT_HEX, markersize=9, label="Start")
            ax.plot(robot_path[-1, 0], robot_path[-1, 1], "x", color=scene.ROBOT_HEX, markersize=9, label="End")
            if final_peds.size:
                ax.scatter(final_peds[:, 0], final_peds[:, 1], c=scene.PEDESTRIAN_HEX, s=70, label="Pedestrians (last frame)", zorder=5)
            ax.set_aspect("equal")
            ax.set_xlabel("x (m)")
            ax.set_ylabel("y (m)")
            ax.set_title(f"Episode trace: {SCENARIO_NAME} (random, seed={SEED})")
            ax.grid(True, alpha=0.3)
            ax.legend(loc="best")
            fig.tight_layout()
            plot_path = OUTPUT_DIR / "trace_trajectory.png"
            fig.savefig(plot_path, dpi=120)
            print("Saved:", plot_path.relative_to(REPO_ROOT))
            plt.show()
            """
        ),
        _md(
            "## 3. Render a top-down map thumbnail\n\nWe reuse the map visualizer that the one-command demo uses."
        ),
        _code(
            """
            from robot_sf.maps.map_visualizer import visualize_map_definition  # internal-import-exception: map thumbnail helper is not exposed by the facade

            thumbnail_path = OUTPUT_DIR / "map_thumbnail.png"
            visualize_map_definition(map_def, output_path=thumbnail_path, title=f"{SCENARIO_NAME} (random)")
            print("Saved:", thumbnail_path.relative_to(REPO_ROOT))
            """
        ),
        _md(
            """
            ## 4. Export the interactive browser viewer

            `export_threejs_viewer` turns the JSONL recording into a static
            `index.html` Three.js scene you can open in any browser (no server
            needed). Run the cell, then open the printed path.
            """
        ),
        _code(
            """
            from robot_sf.render.threejs_viewer import export_threejs_viewer  # internal-import-exception: Three.js viewer export is not exposed by the facade

            viewer_dir = OUTPUT_DIR / "viewer"
            result = export_threejs_viewer(stable_jsonl, viewer_dir)
            print("Open this file in a browser to watch the recording:")
            try:
                viewer_rel = Path(result.html_path).relative_to(REPO_ROOT)
            except ValueError:
                viewer_rel = Path(result.html_path)
            print("  ", viewer_rel)
            print("Viewer files:", sorted(p.name for p in viewer_dir.iterdir()))
            """
        ),
        _md(
            """
            ## Summary

            Artifacts written under `output/notebooks/03_visualize_trace/`:

            | File | What it is |
            | --- | --- |
            | `episode.jsonl` | The recorded per-step simulation states |
            | `trace_trajectory.png` | Robot path + pedestrians (matplotlib) |
            | `map_thumbnail.png` | Top-down map thumbnail |
            | `viewer/index.html` | Interactive Three.js browser viewer |

            You have now run an episode, **and** seen it three ways. These three
            notebooks together form the beginner quickstart: **run → compare →
            visualize**.
            """
        ),
    ]
    nb.cells = cells
    return nb


NOTEBOOK_BUILDERS = {
    "01_run_first_episode.ipynb": build_notebook_01,
    "02_compare_two_planners.ipynb": build_notebook_02,
    "03_visualize_trace.ipynb": build_notebook_03,
}


def _cell_source(cell: nbf.notebooknode) -> str:
    """Return a cell's source as a string for stable identity matching."""
    source = cell.get("source", "")
    return "".join(source) if isinstance(source, list) else source


def _assign_stable_cell_ids(nb: nbf.notebooknode, path: Path) -> None:
    """Keep existing IDs and deterministically assign IDs to new cells.

    ``nbformat`` generates random IDs for new cells. Preserving matching IDs
    keeps regeneration focused on intentional source changes, while the hash
    fallback makes generation into a fresh directory reproducible.
    """
    existing_ids: dict[tuple[str, str], list[str]] = {}
    existing_cells: list[nbf.notebooknode] = []
    if path.is_file():
        existing = nbf.read(path, as_version=4)
        existing_cells = list(existing.cells)
        for cell in existing.cells:
            cell_id = cell.get("id")
            if cell_id:
                key = (cell.cell_type, _cell_source(cell))
                existing_ids.setdefault(key, []).append(cell_id)

    used_ids: set[str] = set()
    for index, cell in enumerate(nb.cells):
        key = (cell.cell_type, _cell_source(cell))
        matching_ids = existing_ids.get(key, [])
        cell_id = matching_ids.pop(0) if matching_ids else None
        if cell_id is None and index < len(existing_cells):
            previous_cell = existing_cells[index]
            previous_id = previous_cell.get("id")
            if previous_cell.cell_type == cell.cell_type and previous_id not in used_ids:
                cell_id = previous_id
        if cell_id is None or cell_id in used_ids:
            digest_input = f"{index}\0{cell.cell_type}\0{_cell_source(cell)}"
            cell_id = hashlib.sha256(digest_input.encode("utf-8")).hexdigest()[:16]
            while cell_id in used_ids:
                digest_input += "\0"
                cell_id = hashlib.sha256(digest_input.encode("utf-8")).hexdigest()[:16]
        cell.id = cell_id
        used_ids.add(cell_id)


#: Stable schema id for the generator/committed parity report.
PARITY_SCHEMA = "quickstart_notebook_parity.v1"

#: Notebook metadata keys that are stable across machines; everything else
#: (display names, versions, lexer hints) is treated as transient.
_CANONICAL_NOTEBOOK_METADATA_KEYS = ("kernelspec", "language_info")
_CANONICAL_KERNELSPEC_KEYS = ("language", "name")


def _canonical_notebook_metadata(metadata: dict[str, Any]) -> dict[str, Any]:
    """Return the machine-stable subset of notebook metadata.

    Returns:
        Canonical metadata with environment-specific fields removed.
    """

    canonical: dict[str, Any] = {}
    kernelspec = metadata.get("kernelspec")
    if isinstance(kernelspec, dict):
        canonical["kernelspec"] = {key: kernelspec.get(key) for key in _CANONICAL_KERNELSPEC_KEYS}
    language_info = metadata.get("language_info")
    if isinstance(language_info, dict):
        canonical["language_info"] = {"name": language_info.get("name")}
    return canonical


def _canonical_notebook(nb: nbf.notebooknode) -> dict[str, Any]:
    """Return the canonical parity payload for one notebook.

    Execution counts, outputs, transient cell ids, widget state, and
    environment-specific metadata are removed so the comparison rejects
    meaningful source changes without rejecting harmless execution state.

    Returns:
        A JSON-serializable canonical payload.
    """

    cells: list[dict[str, Any]] = []
    for cell in nb.cells:
        tags = cell.get("metadata", {}).get("tags") or []
        cells.append(
            {
                "cell_type": cell.cell_type,
                "source": _cell_source(cell),
                "tags": sorted(str(tag) for tag in tags),
            }
        )
    return {
        "nbformat": nb.get("nbformat"),
        "nbformat_minor": nb.get("nbformat_minor"),
        "metadata": _canonical_notebook_metadata(dict(nb.get("metadata") or {})),
        "cells": cells,
    }


def _transient_state_issues(nb: nbf.notebooknode) -> list[str]:
    """Return committed transient-state findings that must never be checked in.

    Returns:
        Human-readable findings for executed outputs or execution counts.
    """

    issues: list[str] = []
    for index, cell in enumerate(nb.cells):
        if cell.cell_type != "code":
            continue
        if cell.get("outputs"):
            issues.append(f"cells[{index}].outputs")
        if cell.get("execution_count") is not None:
            issues.append(f"cells[{index}].execution_count")
    return issues


def _diff_paths(expected: Any, actual: Any, prefix: str = "") -> list[str]:
    """Return dotted paths where two canonical payloads differ.

    Returns:
        Sorted mismatch paths; an empty list means the payloads are equal.
    """

    if isinstance(expected, dict) and isinstance(actual, dict):
        paths: list[str] = []
        for key in sorted(set(expected) | set(actual)):
            child = f"{prefix}.{key}" if prefix else str(key)
            if key not in expected or key not in actual:
                paths.append(child)
            else:
                paths.extend(_diff_paths(expected[key], actual[key], child))
        return paths
    if isinstance(expected, list) and isinstance(actual, list):
        if len(expected) != len(actual):
            return [prefix]
        paths = []
        for index, (item, other) in enumerate(zip(expected, actual, strict=True)):
            paths.extend(_diff_paths(item, other, f"{prefix}[{index}]"))
        return paths
    if expected != actual:
        return [prefix]
    return []


def _mismatch_reason_codes(paths: Sequence[str]) -> list[str]:
    """Map canonical mismatch paths to stable reason codes.

    Returns:
        Sorted unique reason codes.
    """

    codes: set[str] = set()
    for path in paths:
        if ".source" in path:
            codes.add("cell_source_changed")
        elif path.endswith("metadata") or ".metadata" in path:
            codes.add("metadata_changed")
        elif path.startswith("cells[") and "]." not in path:
            codes.add("cell_structure_changed")
        else:
            codes.add("content_changed")
    return sorted(codes)


def _generator_source_digest() -> str:
    """Return the SHA-256 digest of this generator source file."""

    return hashlib.sha256(Path(__file__).resolve().read_bytes()).hexdigest()


def _canonical_digest(payload: dict[str, Any]) -> str:
    """Return the SHA-256 digest of a canonical payload."""

    encoded = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def notebook_parity_report(
    notebook_names: tuple[str, ...] | None = None,
    *,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    """Rebuild every notebook in memory and compare canonical JSON to the committed file.

    Args:
        notebook_names: Optional subset of canonical notebook names to check.
        out_dir: Optional directory holding the committed notebooks (defaults
            to the repository ``notebooks/`` directory).

    Returns:
        A deterministic ``quickstart_notebook_parity.v1`` report.
    """

    names = notebook_names or tuple(NOTEBOOK_BUILDERS)
    directory = Path(out_dir) if out_dir is not None else OUT_DIR
    reports: list[dict[str, Any]] = []
    for name in names:
        rebuilt = _canonical_notebook(NOTEBOOK_BUILDERS[name]())
        rebuilt_digest = _canonical_digest(rebuilt)
        path = directory / name
        entry: dict[str, Any] = {
            "notebook": name,
            "generator_digest": _generator_source_digest(),
            "rebuilt_digest": rebuilt_digest,
            "committed_digest": None,
            "status": "match",
            "mismatch_paths": [],
            "reason_codes": [],
            "transient_state_issues": [],
        }
        if not path.is_file():
            entry["status"] = "missing"
            entry["reason_codes"] = ["missing_committed_notebook"]
            reports.append(entry)
            continue
        committed_nb = nbf.read(path, as_version=4)
        transient = _transient_state_issues(committed_nb)
        committed = _canonical_notebook(committed_nb)
        committed_digest = _canonical_digest(committed)
        entry["committed_digest"] = committed_digest
        entry["transient_state_issues"] = transient
        mismatches = _diff_paths(rebuilt, committed)
        entry["mismatch_paths"] = mismatches
        reason_codes = _mismatch_reason_codes(mismatches)
        if transient:
            reason_codes = sorted({*reason_codes, "transient_state_present"})
        entry["reason_codes"] = reason_codes
        if mismatches or transient:
            entry["status"] = "drift"
        reports.append(entry)

    drifted = [entry for entry in reports if entry["status"] != "match"]
    return {
        "schema": PARITY_SCHEMA,
        "generator_digest": _generator_source_digest(),
        "status": "match" if not drifted else "drift",
        "mismatch_count": len(drifted),
        "notebooks": reports,
    }


def check(
    notebook_names: tuple[str, ...] | None = None,
    *,
    out_dir: Path | None = None,
    as_json: bool = False,
) -> int:
    """Verify committed notebooks match the generator without writing files.

    The check rebuilds each notebook in memory, strips execution counts,
    outputs, transient cell ids, widget state, and environment-specific
    metadata, and compares canonical JSON. Committed notebooks that carry
    executed output or execution counts fail even when the canonical content
    matches.

    Args:
        notebook_names: Optional subset of canonical notebook names to check.
        out_dir: Optional committed-notebooks directory override.
        as_json: When True, print the full parity report as JSON.

    Returns:
        ``0`` when every checked notebook matches canonically and is clean,
        ``1`` when one or more notebooks drifted, are missing, or carry
        transient execution state.
    """

    report = notebook_parity_report(notebook_names, out_dir=out_dir)
    if as_json:
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0 if report["status"] == "match" else 1

    for entry in report["notebooks"]:
        if entry["status"] == "match":
            print(f"OK: {entry['notebook']}")
            continue
        reasons = ", ".join(entry["reason_codes"]) or "unknown"
        print(f"DRIFT: {entry['notebook']} ({reasons})")
        for path in entry["mismatch_paths"]:
            print(f"  mismatch: {path}")
        for issue in entry["transient_state_issues"]:
            print(f"  transient state: {issue}")
    if report["status"] != "match":
        print(
            f"ERROR: {report['mismatch_count']} notebook(s) drifted; rerun "
            "scripts/dev/generate_quickstart_notebooks.py"
        )
        return 1
    print(f"Notebooks up to date: {len(report['notebooks'])} checked")
    return 0


def main(notebook_names: tuple[str, ...] | None = None) -> int:
    """Generate selected notebooks into ``notebooks/``.

    When ``notebook_names`` is omitted, all canonical notebooks are generated.
    """
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    names = notebook_names or tuple(NOTEBOOK_BUILDERS)
    for name in names:
        builder = NOTEBOOK_BUILDERS[name]
        nb = builder()
        path = OUT_DIR / name
        _assign_stable_cell_ids(nb, path)
        nbf.write(nb, path)
        try:
            display = path.relative_to(ROOT)
        except ValueError:
            display = path
        print(f"Wrote {display}")
    print("Done. Validate with:")
    print(
        "  SDL_VIDEODRIVER=dummy uv run jupyter nbconvert --execute "
        "notebooks/*.ipynb --to notebook --inplace"
    )
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--only",
        nargs="+",
        choices=tuple(NOTEBOOK_BUILDERS),
        metavar="NOTEBOOK",
        help="Regenerate only the named canonical notebook(s).",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify committed notebooks match the generator without writing files.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="With --check, print the canonical parity report as JSON.",
    )
    args = parser.parse_args()
    selection = tuple(args.only) if args.only else None
    if args.check:
        raise SystemExit(check(selection, as_json=args.json))
    raise SystemExit(main(selection))
