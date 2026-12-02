# Planner and simulation performance study

The diagnostic runner executes one complete native differential-drive episode with a supplied
paper-matrix arm and authored scenario budget. It can record a cProfile capture, measure
process CPU time at the main episode boundaries, or activate one experimental backend in
the current process. The released dataset remains a read-only workload reference.

## Measurement design

Use paired A/B benchmarks with the same input, scenario, horizon, planner config and
thread settings. Capture the source revision, traces and outcome for each pair. Keep
the experiments on a short-lived branch with explicit backend selection in the runner.
A full factorial sweep exceeds the study's three-hour compute budget.

## Run an episode

Use a frozen project environment with the benchmark and planner extras for the arms under
test. Install the vendored ORCA extension for its native arm. Set native numerical thread
counts before Python imports. Use the same input and thread settings for paired runs.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1 LOGURU_LEVEL=WARNING

uv run --no-sync python -m scripts.benchmark.perfplan.profile_episode \
  --arm predictive_mppi --scenario francis2023_blind_corner \
  --seed "$EPISODE_SEED" --trace --stage-timing --output "$BASELINE_OUTPUT"

uv run --no-sync python -m scripts.benchmark.perfplan.profile_episode \
  --arm predictive_mppi --scenario francis2023_blind_corner \
  --seed "$EPISODE_SEED" --trace --stage-timing --variant numpy-numba \
  --output "$CANDIDATE_OUTPUT"

uv run --no-sync python -m scripts.benchmark.perfplan.compare_episodes \
  "$BASELINE_OUTPUT/episode.jsonl" "$CANDIDATE_OUTPUT/episode.jsonl"
```

Add `--profile` in a separate run to collect internal hot spots. Use the direct stage
timers for phase totals if a profiler capture loses its enclosing Python frame. These
timers group robot-state sensor reads and occupancy-grid generation under sensing.
They time the actual plant drive separately from the planner's drive forecasts.
The pair-force kernel includes neighbour selection because the compiled function
performs both operations in the same call.

## Experimental variants

| Variant | Scope |
| --- | --- |
| `numpy` | Predictive MPPI endpoint and swept GEOS clearance in one vector query per step |
| `numba` | Predictive MPPI native drive with braking, batched into one nopython call |
| `cuda` | The same numeric rollout on Torch CUDA with a fused Triton kernel and host read-back |
| `numpy-numba`, `numpy-cuda` | Batched GEOS with the corresponding rollout backend |
| `numpy-path` | Vectorized grid indexing for supported path occupancy queries |
| `numpy-numba-path` | Batched GEOS, Numba drive and vectorized grid indexing |
| `numpy-numba-path-coast` | Combined CPU prototype with batched terminal braking clearance |
| `fused-forces` | Fused pair filtering and accumulation plus a legacy wall-force loop |
| `rust-force` | Rust pair-force extension with zero-copy strided input views |
| `grid-route` | Compiled square obstacle inflation and Manhattan clearance map |

The CUDA path requires a compatible Torch CUDA and Triton installation. GEOS, occupancy
costs, predictor inference and candidate arbitration run on the CPU. The Rust crate is
an experiment with its own wheel and Cargo lock. Build it with Maturin and install the
wheel into the study environment before enabling it.

```bash
maturin build --release --locked \
  --manifest-path scripts/benchmark/perfplan/rust_force/Cargo.toml \
  --interpreter "$(command -v python)" --out "$WHEEL_OUTPUT"

uv run --no-sync python -m scripts.benchmark.perfplan.measure_kernels --cuda --rust
```

Omit either optional flag if that backend is unavailable. Kernel measurements report
first-call and warmed latency, output classification and Numba specialization modes.
CUDA measurements include device transfers. The neighbour-preparation case is a
standalone proxy with an extra checksum reduction to keep gathered arrays live.

## Weight the profiles

Profile each published arm into its own subdirectory. Pass the extracted publication
bundle's run directory and the directory that holds the profiles. For an arm with an
incomplete enclosing cProfile frame, add its matched baseline stage summary. A py-spy
speedscope recording named `episode.speedscope.json` can accompany a run with direct
stage timing. The summary uses the fraction of active episode-loop stacks to estimate
kernel shares in that run.

```bash
uv run --no-sync python -m scripts.benchmark.perfplan.summarize_matrix \
  "$ARCHIVE_RUNS" --profiles "$PROFILE_OUTPUT" --stage-summary "$STAGE_SUMMARY"
```

The phase projection scales each measured CPU fraction by the archived arm's summed
episode time, which is its row count times its mean. The count-weighted CPU estimate
scales current episode-loop time by the same row counts. Where a direct stage capture
is available, it supplies the loop time and the profile supplies kernel fractions.
Kernel entries are child timings that can overlap. Both projections use one scenario
per arm.
Compare paired outcome flags, actions, robot and pedestrian traces and metrics before
interpreting runtime gains. The raw timing, trace and profiler artifacts are local inputs.
