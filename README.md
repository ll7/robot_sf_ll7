# Robot SF

[![CI](https://github.com/ll7/robot_sf_ll7/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/ll7/robot_sf_ll7/actions/workflows/ci.yml?query=branch%3Amain)
[![License](https://img.shields.io/github/license/ll7/robot_sf_ll7)](LICENSE)
[![Python >=3.11](https://img.shields.io/badge/Python-%3E%3D3.11-blue)](pyproject.toml)
[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.19563812-blue)](https://doi.org/10.5281/zenodo.19563812)

Gymnasium-based social navigation simulation and benchmarking for a robot moving through
pedestrian-filled environments.

> **Status:** Active development. Start here for a quick first touch, then use the linked docs for
> detailed workflows, benchmarks, and contributor guidance.

![Robot SF demo](docs/video/demo_01.gif)

## Start here

| I want to... | Go to |
| --- | --- |
| **Install and use Robot SF (newcomer path)** | [`docs/user-guide.md`](docs/user-guide.md) — task-oriented: install, run a demo, load a map, choose a planner, run a benchmark, visualize results, troubleshoot |
| Continue after a host or access window ends | [`docs/post_access_local_analysis_runbook.md`](docs/post_access_local_analysis_runbook.md) — restore public-safe inputs, verify them locally, and label unavailable capabilities |
| Understand the project quickly | [Why Robot SF?](#why-robot-sf) |
| Decode an acronym or project term | [`docs/glossary.md`](docs/glossary.md) |
| Install dependencies and run the first demos | [Quickstart](#quickstart) |
| Browse runnable examples | [`examples/README.md`](examples/README.md) |
| Use benchmarks with evidence discipline | [`docs/research-guide.md`](docs/research-guide.md) |
| Discover and explain interesting benchmark cases | [`docs/case_workbench.md`](docs/case_workbench.md) |
| Find architecture, contribution, and CI docs | [`docs/developer-guide.md`](docs/developer-guide.md) |
| Browse all docs by audience | [`docs/README.md`](docs/README.md) |
| Follow the contributor workflow | [`docs/dev_guide.md`](docs/dev_guide.md) |
| Contribute docs, planners, scenarios, or fixes | [`CONTRIBUTING.md`](CONTRIBUTING.md) |
| Review repository conventions for agents and contributors | [`AGENTS.md`](AGENTS.md) |
| See the historical public Zenodo-backed release artifact | [DOI 10.5281/zenodo.19563812](https://doi.org/10.5281/zenodo.19563812) |
| Trace upstream lineage and citations | [`ACKNOWLEDGMENTS.md`](ACKNOWLEDGMENTS.md) |

### Try the 0.2.0 planners

[Run one head-on encounter with eight planners](docs/release/0.2.0/first_run.md)
after installation, with no additional model downloads. The guide uses the
**0.2.0 tag** and includes a [paired drive with pedestrian response on and off](docs/release/0.2.0/first_run.md#compare-one-drive-with-and-without-pedestrian-response).

When [choosing planners](docs/release/0.2.0/first_run.md#choose-planners),
`prediction_planner` and `predictive_cem` both require separate v3 forecast
weights. Verify the file before adding either planner.

### Current benchmark-data release

The approved benchmark-data release is the 14-arm S30/H600 matrix (48
scenarios, 30 seeds, differential-drive kinematics). Its bounded runtime smoke
is documented in
[`docs/benchmark_release_reproducibility.md`](docs/benchmark_release_reproducibility.md)
and uses
[`configs/benchmarks/releases/paper_experiment_matrix_v2_h600_s30_runtime_smoke_v0_2.yaml`](configs/benchmarks/releases/paper_experiment_matrix_v2_h600_s30_runtime_smoke_v0_2.yaml).
Before a full campaign, the four hybrid arms must also pass the predeclared
[fallback-prone stress smoke](docs/benchmark_release_hybrid_stress_smoke.md).
The old DOI above is historical; the live S30/H600 benchmark-data record is release 0.0.7:
concept DOI `10.5281/zenodo.22814342`, version DOI `10.5281/zenodo.22814343` (tag
`paper-matrix-v2-h600-s30-2026-09-07f7e8d43084de748915e1b1eb8b2a1603357c6e`, producer commit
`07f7e8d43084de748915e1b1eb8b2a1603357c6e`, archive SHA-256
`684da7c557c426756f22ddbf5cb3270141ee8ae385669a39d36f324852a6fb2f`), frozen in
[`docs/analysis/issue_9431_release_0_0_7_closeout.md`](docs/analysis/issue_9431_release_0_0_7_closeout.md).
The September 2026 erratum (version DOI `10.5281/zenodo.22265925`) is superseded and kept
as history in
[`configs/benchmarks/releases/benchmark_data_release_s30_h600_2026_09_erratum_1.json`](configs/benchmarks/releases/benchmark_data_release_s30_h600_2026_09_erratum_1.json).
Social Navigation Quality Index (SNQI) is
advisory/no-ranking, and the benchmark-data release remains separate from the
software/package release.

## Why Robot SF?

- **Factory-based environments:** reusable Gymnasium entry points for robot and pedestrian
  simulations.
- **Curated examples:** quickstart, advanced, benchmark, and plotting workflows live in
  [`examples/README.md`](examples/README.md).
- **Benchmark-oriented tooling:** reproducible evaluation, metrics aggregation, and analysis docs are
  indexed in [`docs/README.md`](docs/README.md).
- **Repo-native contributor workflow:** setup, validation, and shared `scripts/dev/` entry points
  are documented in [`docs/dev_guide.md`](docs/dev_guide.md).


> Platform-specific paths (Linux, macOS, headless): [Platform Setup Profiles](docs/quickstart_platforms.md).
## Quickstart

The repository uses `uv` for dependency management and keeps generated artifacts under the
git-ignored `output/` directory.

```bash
git clone https://github.com/ll7/robot_sf_ll7
cd robot_sf_ll7

scripts/dev/check_runtime_requirements.sh
# Give Matplotlib a writable configuration directory even with a read-only home.
export MPLCONFIGDIR="$PWD/output/matplotlib"
mkdir -p "$MPLCONFIGDIR"
uv sync --all-extras

# One-command visual demo: run a tiny deterministic episode and open a viewer.
uv run robot-sf demo

uv run python examples/quickstart/01_basic_robot.py
uv run python examples/quickstart/02_trained_model.py
uv run python examples/quickstart/03_custom_map.py
```

`uv run robot-sf demo` runs a short deterministic scenario, writes a recorded episode
(`episode.jsonl`), a static browser viewer (`viewer/index.html`), a map thumbnail
(`thumbnail.png`), and a plain-English summary under `output/demo/latest/`. It is the
fastest install → run → *see something* path and is CPU-only. Open
`output/demo/latest/viewer/index.html` in a browser to replay the episode.

If setup misbehaves, run `uv run robot-sf doctor` and follow the per-check remedies in
[`docs/troubleshooting/doctor.md`](docs/troubleshooting/doctor.md).

### Beginner notebooks

For an interactive, plotted walkthrough (run → compare → visualize), open the
CPU-only notebooks under [`notebooks/`](notebooks/README.md):

```bash
uv run jupyter notebook notebooks/01_run_first_episode.ipynb
```

Each notebook is deterministic and writes its small artifact under `output/notebooks/`.
Run all three headless with `uv run python scripts/validation/run_notebooks_smoke.py`.

### Packaging smoke (wheel install smoke)

To validate a wheel install path in a clean environment:

```bash
uv build
scripts/validation/wheel_install_smoke.sh
```

The smoke installs the built wheel into a temporary venv, verifies a minimal environment
step, and invokes every advertised console script's `--help` command from outside the
source checkout. It is a `clean install + entry-point` guardrail, not a full runtime
benchmark install. The CARLA bridge commands are import-safe without CARLA; commands
that need a live CARLA server fail closed with an availability result until the optional
`carla` dependency and pinned Docker runtime are supplied.

Core simulation imports and basic environment creation are lightweight by default. Optional feature stacks can be installed via extras:

```bash
# Individual feature extras
uv sync --extra viz         # PyGame, Matplotlib, MoviePy, Seaborn
uv sync --extra maps        # OSMnx, GeoPandas, PyProj map tooling
uv sync --extra benchmark   # Pandas, SciPy benchmark & reporting tools
uv sync --extra training    # Stable-Baselines3, PyTorch, Optuna, W&B, TensorBoard

# Or install all feature extras
uv sync --extra all
```

CARLA is not installed by `uv sync --all-extras`. On CARLA-capable Linux x86_64 hosts, opt into
the pinned host-side client with `uv sync --all-extras --group carla` and check the Docker runtime
with `scripts/dev/check_carla_runtime.sh`.

### Prepared software release metadata

This untagged tree carries non-authorizing preparation metadata for the planned software release
`v0.0.6`. It is awaiting maintainer approval; no package upload, GitHub Release, Zenodo deposit,
DOI, or tag is created by this preparation.

The planned sanitized package surface includes the `all` extra and these twelve supported extras:
`viz`, `maps`, `benchmark`, `training`, `gpu`, `recurrent`, `progress`, `analytics`, `browser`,
`sacadrl`, `socnav`, and `criticality`. `rllib` remains development-only and is omitted from the
sanitized candidate metadata. ORCA and `pyrvo2` remain external optional infrastructure.

The sanitized candidate source excludes repository-level `examples/`, `model/`, and `maps/` payloads.
The quickstart commands above that read those paths require a development checkout; they are not
candidate-package runtime proof. A clean wheel-install check and exact candidate source/archive
proof remain release gates.

These three scripts provide the fastest first-touch path:

1. `01_basic_robot.py` introduces the environment factory and a headless rollout.
2. `02_trained_model.py` replays the bundled PPO benchmark example.
3. `03_custom_map.py` shows how to load and simulate a custom SVG map.

For host packages, optional capabilities, and a fuller setup walkthrough, see
[`docs/dev_guide.md`](docs/dev_guide.md) and [`docs/dev_runtime_requirements.md`](docs/dev_runtime_requirements.md).

## Where to go next

- **Examples:** [`examples/README.md`](examples/README.md) organizes the quickstart path plus
  advanced features, benchmark runners, and plotting utilities.
- **Documentation index:** [`docs/README.md`](docs/README.md) is the central map for architecture,
  benchmarking, training, analysis, and context notes.
- **Benchmark and artifact context:** the historical release artifact is published at
  [10.5281/zenodo.19563812](https://doi.org/10.5281/zenodo.19563812). For current S30/H600
  benchmark semantics and caveats, follow the benchmark docs linked from `docs/README.md`.

## Dissertation and academic use

This repository is used as the Robot SF evidence base for dissertation work on scenario-based
safety validation for autonomous micromobility vehicles. If you are:

- **Reviewing the dissertation**: use the current benchmark-data release DOI
  `10.5281/zenodo.22814343` (release 0.0.7) and the repository tag
  named by the dissertation or artifact metadata. The dissertation repository maps claims to Robot
  SF evidence and reproduction steps.

- **Reproducing benchmark results**: clone this repository, check out the release tag or commit
  specified by the artifact, and follow the [Quickstart](#quickstart) plus the benchmark section in
  [`docs/README.md`](docs/README.md).

- **Building on this work**: use [`CONTRIBUTING.md`](CONTRIBUTING.md) and
  [`docs/contributing_planner.md`](docs/contributing_planner.md) for current extension paths.

- **Citing this work**: use the DOI badge above (`10.5281/zenodo.19563812`) only for the
  historical release artifact. The current S30/H600 benchmark-data record is release 0.0.7:
  version DOI `10.5281/zenodo.22814343` (concept DOI `10.5281/zenodo.22814342`),
  frozen in [`docs/analysis/issue_9431_release_0_0_7_closeout.md`](docs/analysis/issue_9431_release_0_0_7_closeout.md).
  The September 2026 erratum (version DOI `10.5281/zenodo.22265925`) is superseded history.

## Development workflow

Use the development guide as the source of truth for contributor commands. The common local flow is:

```bash
uv run pre-commit install
scripts/dev/ruff_fix_format.sh
scripts/dev/run_tests_parallel.sh
BASE_REF=origin/main scripts/dev/pr_ready_check.sh
```

If you are contributing through an agent workflow or want the repository-specific automation rules,
start with [`AGENTS.md`](AGENTS.md).

## Contributing

Contributions are welcome. Start with [`CONTRIBUTING.md`](CONTRIBUTING.md) for contribution types,
PR expectations, and extension pathways. Before starting work:

1. Check [`AGENTS.md`](AGENTS.md) for agent-specific workflow guidance.
2. Read [`docs/dev_guide.md`](docs/dev_guide.md) for local setup and validation.
3. Run tests locally with `scripts/dev/run_tests_parallel.sh`.
4. Run the final gate with `BASE_REF=origin/main scripts/dev/pr_ready_check.sh`.

For substantial changes, please open an issue first to discuss the approach.

## Extending robot_sf

The framework is designed to be extended. Common extension points:

### Adding a New Planner

Planner adapters usually live under [`robot_sf/planner/`](robot_sf/planner/__init__.py), with metadata and
benchmark wiring described in [`docs/contributing_planner.md`](docs/contributing_planner.md).

### Adding Scenario Families

Scenario definitions live under [`configs/scenarios/`](configs/scenarios/). See
[`docs/benchmark_suites.md`](docs/benchmark_suites.md), [`docs/scenario_zoo/index.md`](docs/scenario_zoo/index.md),
and [`examples/README.md`](examples/README.md) for how to load and customize scenarios.

### Custom Maps

Maps are SVG files under [`maps/svg_maps/`](maps/svg_maps/) and related map assets under
[`maps/`](maps/registry.yaml). To add a new map, create valid SVG geometry, update the relevant map/scenario
config, and test with `examples/quickstart/03_custom_map.py`.

## Acknowledgments and provenance

The root README stays intentionally short. Upstream lineage, cited papers, and related repositories
are preserved in [`ACKNOWLEDGMENTS.md`](ACKNOWLEDGMENTS.md).
