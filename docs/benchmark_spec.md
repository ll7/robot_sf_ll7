# Benchmark Spec: Social Navigation (Classic Interactions)

Purpose: Define the canonical scenario split, seed policy, baseline categories, and reproducible
commands for the Robot SF social navigation benchmark.

Canonical benchmark fallback policy:

- `docs/context/issue_691_benchmark_fallback_policy.md`

Scenario certification contract:

- [`docs/scenario_certification.md`](./scenario_certification.md)

Francis-guideline crosswalk for the current benchmark contract:

- [Francis Guideline Mapping For Robot SF](./context/issue_759_francis_guideline_mapping.md)

## Scope

This spec documents the map-based benchmark workflow driven by scenario manifests under
[`configs/scenarios/`](../configs/scenarios/). The benchmark uses **all scenarios** from the
classic interactions and Francis 2023 suites; holdout is defined by **seed sets**, not by
scenario exclusion. This spec focuses on reproducible episode generation, baseline labeling, and
metric definitions/caveats.

## Scenario Suite + Seeds

**Scenario manifests**
* All scenarios: [`configs/scenarios/classic_interactions_francis2023.yaml`](../configs/scenarios/classic_interactions_francis2023.yaml)
* Classic interactions subset: [`configs/scenarios/classic_interactions.yaml`](../configs/scenarios/classic_interactions.yaml)
* Francis 2023 subset: [`configs/scenarios/francis2023.yaml`](../configs/scenarios/francis2023.yaml)
* Map references can use `map_id` via [`maps/registry.yaml`](../maps/registry.yaml); see
  [`configs/scenarios/README.md`](../configs/scenarios/README.md) for details.

**Seed holdout policy**
* Training: use random seeds (no fixed list).
* Evaluation: use the fixed seed sets in
  [`configs/benchmarks/seed_sets_v1.yaml`](../configs/benchmarks/seed_sets_v1.yaml).
  * `dev`: `[101, 102, 103]`
  * `eval`: `[111, 112, 113]`
* Per-scenario `seeds` in YAML are still honored when no named seed set is supplied.
* If a scenario omits `seeds` and no seed set is requested, the map runner falls back to
  [`configs/benchmarks/seed_list_v1.yaml`](../configs/benchmarks/seed_list_v1.yaml).

## Baseline Categories (Diagnostic / Classical / Learning)

Baselines are labeled by category to keep comparisons explicit. Not every runner exposes every
baseline; use the entrypoint noted below.

| Baseline | Category | Entrypoint |
| --- | --- | --- |
| `fast_pysf_planner` | diagnostic | `scripts/tools/policy_analysis_run.py --policy fast_pysf_planner` |
| `random` | diagnostic | Registry-only baseline (not wired into policy_analysis_run.py) |
| `social_force` | classical | `scripts/run_classic_interactions.py --algo social_force` |
| `orca` | classical | `scripts/run_classic_interactions.py --algo orca` |
| `goal` / `simple` | classical | `scripts/run_classic_interactions.py --algo goal` |
| `ppo` | learning | `scripts/run_classic_interactions.py --algo ppo` or `scripts/tools/policy_analysis_run.py --policy ppo --model-path ...` |

Notes:
* Map-based benchmark runs use `scripts/run_classic_interactions.py` (see below) and accept the
  `--algo` names shown above.
* Learned baselines require model checkpoints; for policy analysis, provide `--model-path`.
* `random` is exposed via the baseline registry for non-map scenario matrices and is not currently
  wired into `policy_analysis_run.py`.
* `random` is the **stochastic reference baseline**: it samples actions from a configured uniform
  distribution (seeded RNG), and is intentionally distinct from deterministic `goal`.
* `ppo` is available in both map-based benchmark runs and policy-analysis runs; policy analysis
  remains the preferred path when you need richer learned-policy diagnostics (videos, per-policy
  reports, and policy sweep metadata).
* ORCA requires the rvo2 binding; install with `uv sync --extra orca`.
* Fallback execution may still be used for explicit diagnostics, but it is not benchmark-success
  evidence and must fail closed in benchmark mode.
* `scenario_cert.v1` certificates classify malformed, infeasible, stress-only, and
  hard-but-solvable scenarios before benchmark interpretation. Treat `excluded` certificates as
  non-benchmark evidence and `stress_only` certificates as caveated stress coverage unless a
  separate benchmark issue promotes them.
* `socnav_bench` requires SocNavBench prerequisites (including `skfmm`); install with
  `uv sync --extra socnav` for native upstream execution.
* `socnav_sampling` uses the in-repo sampling adapter baseline, while `socnav_bench` is the
  upstream SocNavBench sampling wrapper.

## Algorithm Readiness Profiles

Canonical readiness profiles are versioned in
[`configs/benchmarks/paper_baseline_algorithms_v1.yaml`](../configs/benchmarks/paper_baseline_algorithms_v1.yaml).

CLI gating:
* `--benchmark-profile baseline-safe` (default): allows only baseline-ready algorithms.
* `--benchmark-profile paper-baseline`: publication profile; allows PPO only when paper-grade
  provenance and quality-gate fields are present in the algo config.
* `--benchmark-profile experimental`: allows baseline-ready + experimental algorithms.
* `--adapter-impact-eval` (optional): records adapter-impact metadata (native vs adapted step
  counts where measurable, currently most informative for PPO command conversion).
* `--observation-mode <mode>` (optional): requests a declared planner observation contract for
  controlled input-modality checks. Unsupported planner/mode combinations fail before episodes
  are written.

Observation-mode declarations are metadata contracts, not automatic environment rewrites. The
current standard modes are:

* `goal_state`: robot state plus route goal only.
* `socnav_state`: structured robot, goal, and pedestrian state.
* `headed_socnav_state`: structured social-navigation state with headed robot fields.
* `sensor_fusion_state`: configured sensor-fusion stack used by learned checkpoint policies.
* `lidar_human_state` / `gst_human_state`: upstream learned-wrapper input contracts.

The built-in `goal` planner declares both `goal_state` and `socnav_state`, making it the initial
two-mode demonstration path. Extra channels in `socnav_state` are ignored by that planner, so this
is useful for input-contract parity checks but is not a claim of pure planner-logic attribution.

For parallel grid/SocNav-state, LiDAR, privileged, and adapter-derived evidence lanes, use the
observation-track architecture in
[`docs/context/issue_1612_observation_track_architecture.md`](./context/issue_1612_observation_track_architecture.md).
That note defines the proposed `benchmark_track` metadata, aggregation boundary, and config/result
naming convention. Track-aware map benchmark runs now preserve `benchmark_track` and
`track_schema_version` in episode rows, `scenario_params`, algorithm metadata, and resume identity.
Keep incompatible observation contracts out of the same aggregate unless a report explicitly opts
into cross-track diagnostics. Aggregate and report CLIs (`aggregate`, `table`, `rank`,
`plot-pareto`, `plot-distributions`, `snqi-ablate`, and `seed-variance`) fail closed by default
when an input JSONL mixes tracks. Use
`--observation-track-mode diagnostic-cross-track` only for explicitly caveated diagnostic
comparisons; those reports namespace rows by `benchmark_track` and record that fallback, degraded,
failed, or diagnostic-stub rows are caveats rather than benchmark-success evidence.

The placeholder `rvo` planner is hard-blocked for benchmark runs. The implemented `dwa` and `teb`
planners remain experimental/testing-only and require explicit opt-in.

## Success And Collision Semantics

Episode-level `success` is true only when the route reaches the goal before the horizon and total
collisions are zero. Total collisions are the sum of:

* pedestrian collisions: robot-pedestrian footprint overlap, using the episode `robot_radius` and
  `ped_radius`;
* wall/obstacle collisions: robot center within `collision_distance_m` of a sampled obstacle point;
* other-agent collisions: robot center within `collision_distance_m` of another robot/agent.

Near misses use pedestrian surface clearance, not center distance:
`0 <= min_clearance_m < near_miss_distance_m`. Synthetic benchmark-runner episodes resolve
robot/pedestrian radii from scenario metadata when present and otherwise use the same defaults for
planner observations and metric `EpisodeData`.

## Planner Inclusion Check

Use the mechanical inclusion check before proposing that an experimental planner move into a
promoted or baseline-safe benchmark set:

```bash
uv run robot_sf_bench planner-inclusion-check \
  --algo orca \
  --matrix configs/scenarios/planner_sanity_matrix_v1.yaml \
  --output-dir output/planner_inclusion/orca
```

The command runs one planner on a small reference slice, validates episode writes through the
standard benchmark runner/schema path, aggregates the output, and writes a versioned JSON report
under the selected output directory. The default gates are intentionally minimal:

* every scheduled episode must produce a schema-valid record,
* aggregate values must be finite, with no NaN or infinite values,
* runtime must stay within `--max-runtime-sec` (default `60`),
* at least `--min-episodes` records must be written,
* `success` mean must be at least `--min-success-rate` (default `0.5`),
* `collisions` mean must be at most `--max-collision-rate` (default `0.0`).

The report decision is either `pass` or `revise`, with per-check failure reasons. Passing the gate
does not automatically change planner status, create a leaderboard claim, or replace paper-facing
benchmark evidence; it is a reproducible review input for a promotion PR.

## Reproducible Command (One-Liner)

Run the full suite with a single command (seed-holdout eval set):

```bash
uv run python scripts/tools/policy_analysis_run.py \
  --scenario configs/scenarios/classic_interactions_francis2023.yaml \
  --policy-sweep \
  --seed-set eval \
  --output output/benchmarks/seed_holdout_eval
```

Expected outputs:
* `output/benchmarks/seed_holdout_eval/combined_report.md` (multi-policy summary)
* `output/benchmarks/seed_holdout_eval/<policy>/episodes.jsonl` (episode records)
* `output/benchmarks/seed_holdout_eval/<policy>/summary.json` (run summary)
* `output/benchmarks/seed_holdout_eval/<policy>/report.md` (policy report)

To re-run a different baseline, change `--policy` or supply `--policies`. For deterministic runs,
use `--seed-set dev|eval` and a fresh output folder (or delete existing JSONL files).

**Recommended CI invocation (machine-readable):**

```bash
robot_sf_bench run \
  --matrix configs/scenarios/classic_interactions.yaml \
  --out output/benchmarks/ci/episodes.jsonl \
  --algo goal \
  --benchmark-profile baseline-safe \
  --structured-output jsonl \
  --external-log-noise auto
```

## Resume Semantics (Map Runs)

Map-runner resume identity is scoped to the full run unit, not just `(scenario, seed)`.
Each episode identity includes:

* scenario payload + seed
* algorithm (`algo`)
* algorithm config hash (`algo_config_hash`)
* run-shaping overrides when provided (`run_horizon`, `run_dt`, `record_forces`)
* observation-noise profile/hash when enabled (`observation_noise_profile`,
  `observation_noise_hash`)

This guarantees that resuming across mixed algorithm/config batches does not accidentally skip
jobs that belong to a different algorithm or planner configuration.

## Observation Noise Profiles

Benchmark map runs can inject controlled planner-input observation noise without changing the
simulator state or ground-truth metric computation. This is intended for robustness checks only; the
profile is not calibrated to any real sensor model and should be reported with that caveat.

Direct run usage:

```bash
robot_sf_bench run \
  --matrix configs/scenarios/planner_sanity_matrix_v1.yaml \
  --out output/benchmarks/noise_smoke/episodes.jsonl \
  --algo goal \
  --benchmark-profile baseline-safe \
  --observation-noise configs/benchmarks/observation_noise/robustness_smoke_v1.yaml \
  --horizon 5 \
  --workers 1 \
  --no-video \
  --no-resume
```

Campaign configs can set the same profile with a top-level block or path:

```yaml
observation_noise: configs/benchmarks/observation_noise/robustness_smoke_v1.yaml
```

Supported fields include:
* `profile`, `enabled`, and optional deterministic `seed`
* `pose_noise_std_m` and `heading_noise_std_rad`
* `lidar_dropout_prob` and `lidar_dropout_value`
* `pedestrian_false_negative_prob`
* `pedestrian_false_positive_prob`, `pedestrian_false_positive_radius_m`, and
  `pedestrian_false_positive_radius`

Episode records include `observation_noise`, `observation_noise_hash`, and
`observation_noise_stats`. Campaign preflight, matrix summaries, manifests, and campaign summaries
also record the profile/hash. Absent or all-zero settings normalize to `profile: none` and leave
planner observations unchanged.

## Campaign Credibility Scorecard

Campaign reports include `reports/campaign_analysis.json` and a matching Markdown table in `reports/campaign_analysis.md` (emitted by `scripts/tools/analyze_camera_ready_campaign.py`). The schema version is `nasa-7009-style-credibility-scorecard.v1`, a lightweight credibility summary adapted from NASA-STD-7009B for model and simulation reporting. It helps readers see which trust dimensions are supported by campaign artifacts.

The scorecard evaluates five factors, mapping scores dynamically to a status (`pass`, `warning`, `fail`):

| Factor ID / check_id | Label | Description | Status Mapping | Score Range | Blocker Criteria |
|---|---|---|---|---|---|
| `traceable_campaign_artifacts` | Traceable campaign artifacts | Verifies presence of planner runs and corresponding non-empty episode record files (`episodes.jsonl`). | `pass` if present; `fail` if empty/missing. | `1.0` (present) or `0.0` (missing) | Yes, fails campaign credibility (adds `No episode evidence found` blocker). |
| `verification_consistency` | Verification consistency | Checks for consistency between planner summary rows and episode records (e.g. success, collision, or SNQI mean mismatches) and portability (absence of absolute map paths). | `pass` (score >= 0.8), `warning` (score >= 0.5), or `fail` (score < 0.5). | `[0.0, 1.0]`. Starts at `1.0`; `-0.4` for row-episode mismatches, `-0.2` for absolute map paths. | Yes, fails check if score < 0.5. |
| `validation_coverage` | Validation coverage | Checks if the campaign exposures/reports include a scenario difficulty breakdown for validation analysis. | `pass` if breakdown available; `warning` otherwise. | `1.0` (available) or `0.5` (unavailable) | No. |
| `uncertainty_characterization` | Uncertainty characterization | Verifies the declaration of seed variability analysis artifacts to assess metric uncertainty. | `pass` if declared; `warning` otherwise. | `1.0` (declared) or `0.5` (undeclared) | No. |
| `limitations_explicit` | Limitations explicit | Checks for explicit limitations such as fallback/degraded planner runs or general campaign findings. | `pass` if no findings or fallbacks; `warning` otherwise. | `1.0` (none) or `0.5` (any fallback/findings) | Any fallback/degraded run adds an overall campaign-level blocker. |

The scorecard is reporting metadata only; it is not benchmark proof, paper evidence, or real-world validation.

### Worked-Example Scorecard

Below is the credibility scorecard emitted for the camera-ready campaign `paper_experiment_matrix_7planners_v1_release_v0_0_2_20260414_134316`:

- **Status**: `credible_diagnostic`
- **Score**: `0.8200`
- **Claim boundary**: Diagnostic campaign-report credibility only; not paper-facing evidence and not a benchmark-success promotion.

| check | status | score | evidence | blocker |
|---|---|---:|---|---|
| Traceable campaign artifacts | pass | 1.0000 | 7 planner runs with 987 episode records | - |
| Verification consistency | warning | 0.6000 | 7 planner consistency finding(s) | - |
| Validation coverage | pass | 1.0000 | 47 scenario difficulty row(s) | - |
| Uncertainty characterization | pass | 1.0000 | Seed variability artifact declared: `output/benchmarks/camera_ready/paper_experiment_matrix_7planners_v1_release_v0_0_2_20260414_134316/reports/seed_variability_by_scenario.json` | - |
| Limitations explicit | warning | 0.5000 | 0 fallback/degraded run(s); 7 campaign finding(s) | - |

## Metrics: Definitions + Caveats (Summary)

Full details live in
[`docs/dev/issues/social-navigation-benchmark/metrics_spec.md`](./dev/issues/social-navigation-benchmark/metrics_spec.md).

Metric meaning is versioned separately from the episode envelope:
`robot-sf-metrics.v2` fixes route-goal references, window deadlock, physical jerk,
and completed-step time/path geometry. Route stalls use projected remaining arclength;
path efficiency is success-only, NaN/JSON null on failure, and unclipped with an explicit
reference-violation flag. Zone-entry shortest/ideal references terminate at the goal polygon;
waypoint-radius completion retains the point reference. Unmarked 0.0.7 rows are v1; changed metrics
have no direct cross-version release contrast, and SNQI requires matching anchors. Unmarked
v2-only fields fail closed. Simulation-step/native paired trace schemas are v2; readers accept
each historical version separately and refuse mixed pairs/cohorts.
See [the metric migration](context/issue_10007_fxm_metrics.md).

**Core metrics**
* `success`: goal reached before horizon without collision.
* `time_to_goal_norm`: backward-compatible horizon normalization (clamped to `1.0` on failure).
* `time_to_goal_norm_success_only`: same normalization, but only valid for successful episodes.
* `time_to_goal_ideal_ratio`: success-only ratio of achieved time to ideal time
  (`shortest_path_len / robot_max_speed`).
* `outcome.collision_event`: canonical per-episode collision event flag for new episode outputs.
* `event_ledger.collision_events`: typed exact collision-event records (`EpisodeEventLedger.v2`)
  carrying partner type/id, collision time, relative contact speed, and source provenance.
* `spawn_validity.v2`: reset overlap and unavailable reset clearance invalidate an episode
  regardless of its observed route outcome. Attributed route-end respawn contact invalidates
  an incomplete route. Invalid rows remain in raw episode records with their reason but are
  excluded from nominal rates and SNQI-v2 calibration. The event ledger preserves an observed
  `goal_reached` alongside `invalid_run` only when the versioned spawn block explains the
  invalid start; that pair is not a successful benchmark row. Rate readers also
  exclude inconsistent v2 reset telemetry even when its `invalid_run` flag says
  false. Historical v1 rows retain their original diagnostic comparison behavior.
* `metrics.collisions`: collision count metric based on distance thresholds. For schema v1 episode
  outputs it must agree with `outcome.collision_event`: positive when the canonical event is true
  and zero when the canonical event is false.
* `near_misses`: count based on distance thresholds.
* `min_distance`: closest approach. `path_efficiency`: shortest completion reference / actual
  travel, among successful runs only; undefined failures are excluded from its mean.
* `aggregated_time`: implementation-only cooperative completion-time diagnostic. When
  `cooperative_agents` is provided, it returns the maximum first goal-reaching step times
  `EpisodeData.dt` from the explicit `EpisodeData.cooperative_goal_steps` mapping. The legacy
  `cooperative_agents=None` path remains `time_to_goal`; missing or malformed cooperative data
  returns `NaN`, and there is no implicit all-agent sentinel. Current episode producers do not
  populate this optional field, so no benchmark result is implied.

**Force/comfort**

* `force_quantiles` (q50/q90/q95) and `per_ped_force_quantiles` summarize total force.
* `force_exceed_events` counts one event per pedestrian and timestep when the force from
  the robot to that pedestrian exceeds 2.0 m/s² in magnitude. `comfort_exposure` divides
  the count by the number of pedestrian-timestep slots. See the
  [metric specification](ped_metrics/metrics_spec.md#comfort-metrics). The synthetic runner
  has force-field samples and leaves these two metrics undefined for episodes with pedestrians
  because it has no recorded force from the robot to the pedestrians.

**Smoothness**
* `jerk_mean`,  `curvature_mean`,  `energy`

**Experimental pedestrian-impact (opt-in)**
* `ped_impact_*` metrics (enabled only via
  `compute_all_metrics(..., experimental_ped_impact=True)`).
* Post-processed episode records also include a schema-backed
  `metrics.pedestrian_impact` block with `schema_version: pedestrian-impact.v1`.
* Current prototype exposes near-vs-far deltas for pedestrian acceleration and
  heading turn-rate, plus sample/validity counters.
* Near/far semantics: distance to robot `<= ped_impact_radius_m` is "near",
  `> ped_impact_radius_m` is "far".
* Time-window semantics: signal smoothing uses trailing rolling means over
  `ped_impact_window_steps`.
* Episode reduction strategy: compute per-pedestrian `(near_mean - far_mean)` first,
  then reduce across pedestrians (mean/median) to reduce density bias.
* Aggregate reduction path: `robot_sf.benchmark.aggregate` flattens
  `metrics.pedestrian_impact.canonical_reductions` into aggregate-ready
  `ped_impact_accel_delta_{mean,median,valid}` and
  `ped_impact_turn_rate_delta_{mean,median,valid}` columns, then reports the
  normal mean/median/p95 aggregate statistics.

**SocNavBench subset (vendored)**
* `socnavbench_path_length`,  `socnavbench_path_length_ratio`,  `socnavbench_path_irregularity`
  (subset of upstream SocNavBench metrics).

**SNQI (composite)**
* Weighted combination of normalized metrics using baseline statistics (median/p95).
* Weights and normalization stats can be supplied via `--snqi-weights` / `--snqi-baseline`.

**Caveats**
* If forces are not recorded, force-based metrics are `NaN`.
* If there are no pedestrians, distance/force metrics may be `NaN` while collisions are `0`.
* Curvature excludes near-zero velocities; invalid samples are filtered.
* `time_to_goal_norm` includes failures via clamp-to-`1.0`; for success-only reporting, use
  `time_to_goal_norm_success_only` together with the numeric validity flag
  `time_to_goal_success_only_valid == 1.0`.
* The scalar `collision` / `outcome.collision_event` flag is a termination indicator, not a typed
  safety interpretation. Safety claims should cite `event_ledger.collision_events` (for example, do
  not reinterpret a non-collision doorway trace with ~1.37 m clearance as collision evidence).
* Experimental `ped_impact_*` metrics are exploratory and should be reported
  with the associated validity/sample counters from `metrics.pedestrian_impact.sample_counts`.
  Deltas can be undefined when a pedestrian has only near or only far samples.
* Thresholds (e.g., collision/near-miss distances, force thresholds) are defined in the metrics
  spec and implemented in `robot_sf/benchmark/metrics.py` .

**Operational quantities for external cost models (opt-in, diagnostic-only)**
* `robot_sf/benchmark/operational_quantities.py` (issue #9350) exposes simulator-measured
  quantities (distance, simulated/active/idle time, goal result, exposure, IDs) as typed inputs
  to an optional external total-cost model. Queue time stays unknown (no simulator timer);
  productive distance, orders, passenger load, prices, and supervision are external assumptions
  with currency, period, source/date, provenance, and uncertainty.
* Missing inputs block with named reasons instead of implicit zeros; trajectory-only data
  cannot produce a numeric total. Results are a sensitivity surface, not a market-price
  forecast, and never enter planner rankings. Postprocessor:
  `scripts/analysis/extract_operational_quantities_issue_9350.py`.

## Expected Schema & Provenance

Each episode record is schema-validated against
`robot_sf/benchmark/schemas/episode.schema.v1.json` and includes:
* `scenario_id`,  `seed`,  `scenario_params`,  `metrics`, timing fields
* Map-runner episodes also include the `episode_runtime_input_identity.v1` extension, described by
  `robot_sf/benchmark/schemas/episode_runtime_input_identity.v1.json`. It contains
  `runtime_input_records`: producer-captured hashes and paths for
  the map and route files consumed while building that episode's environment. These records are
  covered by the episode-store digest in result provenance; consumers that need external-resource
  identity must keep older rows without them as unknown. The extension also provides
  `selected_map_identity` when the producer can bind the realized map ID to exactly one
  parser-captured map resource. This distinguishes a selected map from the full closure of a default
  map pool. Admissibility comparisons require matching map ID, digest, and source role across
  executions; missing, ambiguous, or mismatched selected-map provenance remains unknown. Absolute
  paths support producer-to-candidate binding but are not compared across checkouts.
* `algorithm_metadata.baseline_category` (`diagnostic|classical|learning`) and
  `algorithm_metadata.policy_semantics`
* `algorithm_metadata.planner_kinematics` including `execution_mode` (`native|adapter|mixed`) and
  adapter markers for compatibility interpretation. Contract now also includes
  `planner_command_space` (`unicycle_vw|holonomic_vxy`) for kinematics-aware interpretation.
* `observation_mode` and `algorithm_metadata.observation_spec`, including the planner's default
  mode, supported modes, active mode, and whether an override was applied.
* `algorithm_metadata.kinematics_feasibility` with command-level intervention diagnostics:
  `commands_evaluated`, `infeasible_native_count`, `projected_count`,
  `projection_rate`, `infeasible_rate`, `mean/max abs delta` for linear and angular commands.
* `metric_parameters.threshold_profile` + `metric_parameters.threshold_signature`
  for threshold provenance and reproducibility
* Git/config hashes for reproducibility

### Unavailable numbers in JSON

Episode rows, campaign manifests and the 0.2.0 analysis (schema v6) use standard JSON. A number
that cannot be represented as a finite value is written as `null`. The top-level
`nonfinite_values` object records the reason at each converted field. Its keys are JSON
Pointers, which locate a value by listing its keys and array indices from the document root.
For example, `/metrics/min_separation_corrupted_m` points to the minimum separation in the
metrics block. An existing `null` can still have a field-specific meaning, such as a statistic
with no eligible episodes.

- `tracking_disabled_no_samples` means tracking precision was off, so the episode recorded
  no corrupted separation. The reason applies to both the metrics and the observation summary.
- `no_finite_separation_sample` means the input contained no finite distance. This includes
  predicted separation in an episode without pedestrians, in both copies of `metric_values`.
  It also covers episodes with tracking enabled but no finite corrupted separation.
- `undefined`, `positive_infinity` and `negative_infinity` identify other non-finite numeric
  results. If a field uses positive infinity for an unbounded interval, its reason preserves
  that distinction.

Readers use the finite values as before and treat unavailable measurements as missing.
Readers of historical rows can still encounter `Infinity` or `NaN` at these locations.
Publication archives preserve the bytes of their inputs, including trajectory files. Rebuild
any input containing these legacy tokens before exporting a new archive.

### Optional planner decision timing

Add this block to a camera-ready campaign YAML to record planner timings.

```yaml
telemetry:
  planner_decision_timing: all
```

For the benchmark batch or synthetic episode API, pass
`telemetry={"planner_decision_timing": "all"}`. The default is `"off"`, which
omits the `planner_decision_timing` field and skips the per-decision clock reads.
When a map batch, synthetic batch, or camera-ready campaign enables timing,
or when a scenario explicitly selects a timing mode, scenario selectors take
precedence over the batch or campaign defaults.
The scenario uses its top-level telemetry, falling back to `metadata.telemetry`.
In a scenario YAML file, use `planner_decision_timing: 'off'` to opt out. The
quotes keep `off` a string. A scenario that sets only this selector inherits the
configured analysis trace.

The optional episode field contains `count`, `median_ms`, `p95_ms`, and
`max_ms`. The median and p95 use linear interpolation over completed planner
calls in that episode. An episode with zero calls has a zero count and null
durations. Individual samples stay in memory until the summary is calculated.

The timer measures elapsed wall time of the policy callable, including any
synchronous observation adaptation, inference, and command preparation inside
it. Simulator stepping, environment observation preparation, and runner-side
action handling outside that callable are excluded. The existing
`wall_time_sec` still reports whole-episode runtime. Host load, hardware,
software, and warm-up can affect the measurements. The summary describes the
observed run and provides no real-time guarantee or deployment-hardware evidence.

Collision compatibility: schema v1 consumers should read `outcome.collision_event` for the
canonical per-episode collision status and treat `metrics.collisions` as the agreeing count metric.
Older bundles that only carry legacy `status`, `collision_rate`, or inconsistent collision counts
should be migrated with `scripts/tools/migrate_episode_schema_v1.py`; new bundles fail validation
when `outcome.collision_event` and `metrics.collisions` disagree.

Batch/campaign-level metadata returned by `run_map_batch` (not individual
records from `_run_map_episode`) includes:
* `preflight.learned_policy_contract` for learned planners (currently PPO), including:
  * contract schema (allowed observation/action modes)
  * captured runtime config values
  * `status` (`pass|warn|fail|not_applicable`)
  * explicit mismatch/warning lists for auditability

For aggregation, use the utilities in `robot_sf/benchmark/aggregate.py` or the CLI
( `robot_sf_bench aggregate` ) to compute mean/median/p95 and optional bootstrap CIs.
Aggregation validates threshold-profile consistency and rejects mixed profiles.
Consumers that need to trace one numeric aggregate cell should construct
`AggregateCellIdentity(group_identity, metric_id, statistic)` and call
`resolve_aggregate_cell_provenance` from `robot_sf.benchmark.aggregate`. The reader returns the
exact eligible episode IDs from the same eligibility, grouping, observation-track, and statistic
path as `compute_aggregates`. Canonical aliases and derived IDs are resolved per episode by
`resolve_canonical_metric_value` in the metric-layer owner, and are exposed only in this
provenance reader; no fields are added to serialized aggregate output. Metric IDs must be exact
keys from `robot_sf.benchmark.metric_layers.CANONICAL_METRICS`. Use `resolve_metric_source_binding`
to retrieve their canonical episode field paths, owner, reduction, direction, and source kind.
For derived metrics, those paths enumerate every canonical input consulted by the resolver; the
per-episode selected source identifies the decisive input (collision before timeout before route
completion for `failure_to_progress_rate`). The resolver validates the route-completion flag before
applying collision or timeout exclusions, so malformed or non-finite outcomes remain unavailable
instead of being inferred from partial metadata.
Unit or source-channel metadata that the registry does not own remains explicitly `unavailable` or
`unsupported`; display-name matching and inferred aliases fail closed.
When bootstrap sampling is enabled, aggregate output also includes an additive
`pairwise_contrasts` block when at least two planner groups share paired episode identities. The
contrast pairing key is `(scenario_id, seed)` with `seed_index` as a fallback, the reported delta is
`right_minus_left`. Duplicate keys within either comparison group are rejected;
repeated episodes must first be reduced under an explicitly declared repeat policy.
Each
metric contrast includes the paired mean delta, percentile bootstrap interval, two-sided bootstrap
sign p-value, Holm-adjusted p-value, and paired Cohen's dz effect size. Holm correction is applied
within the current aggregate family (`family="all"`) separately for each metric; run aggregation on
scenario-family-filtered inputs when family-specific correction is required. These contrasts are
descriptive benchmark summaries and do not by themselves establish high-power inference for small
or weakly paired evidence bases.

For threshold studies, run `scripts/benchmark_threshold_sensitivity.py` to quantify
distance/comfort threshold impacts across scenario families and to compare speed-aware
near-miss alternatives (relative-speed weighting and TTC-gating).

## AMMV Benchmark Protocol Manifest

The Assured Multi-Metric Validation (AMMV) benchmark protocol is versioned as a checked-in
manifest:

```text
benchmarks/ammv_benchmark_v0.yaml
```

A benchmark run that claims compliance with this protocol should record the protocol reference in
run metadata, reports, and claim artifacts as:

```yaml
benchmark_protocol:
  id: ammv_benchmark_v0
  path: benchmarks/ammv_benchmark_v0.yaml
```

The manifest declares scenario classes, planner panel, metric layers, and claim rules required for
AMMV benchmark comparison. This slice is descriptive: loading the manifest validates protocol shape,
but does not execute scenarios, instantiate planners, or enforce CI/release gates.

### Robot-attributable force metrics

When force recording is enabled, `robot_force_*` measures the simulator's own robot-repulsion
component, **not measured human discomfort**. Accelerations are in m/s² (unit mass), with
inverse-cubic distance dependence and linear scaling by `force_multiplier`. The six reductions
are total magnitude integral and integral per exposed pedestrian (m/s), peak and active-only
mean (m/s²), time with any pedestrian above the reference (s), and exposed pedestrian count.
Empty exposure gives zero total, peak, time and count; conditional means are undefined (NaN/null).
Despawned NaN rows are excluded. Pedestrian identity is the stable simulation row, not proximity order.

`robot_force_metadata` declares configured radii, activation, multiplier, SocialForce parameters,
the acquisition source and sample timing, and the computed reference. Exact recorded values declare
`source: recorded_robot_pedestrian_social_force` and `sample_timing: pre_integration`; explicit
recomputation from caller-supplied snapshots declares `source: posthoc_recomputed`. The reference is
the full pedestrian-pair force magnitude at contact
(2 × pedestrian radius) and 1 m/s relative head-on speed. Current defaults give
3.7030154332523164 m/s² for radius 0.35 m; the approximate 2.6 in issue #9666 omitted the kernel's
lateral contribution. This reference is a model comparison, not an empirical discomfort threshold.

`record_simulation_step_trace: true` explicitly enables persistence of
`algorithm_metadata.robot_force_samples` (outside scalar `metrics`),
including per-step vectors and pre-integration force inputs. Ordinary episode rows retain only
reductions and metadata; samples remain in memory for all force reductions. Existing
post-integration trajectories are unchanged. `recompute_robot_ped_forces(data, cfg)` accepts aligned
inputs without a simulator, including explicitly supplied response multipliers. Reconstructing from
post-integration legacy snapshots is a post-hoc estimate, not exact recorded-force parity.
When recorded robot forces are absent, supplying both `robot_force_config` and
`social_force_config` explicitly opts `robot_force_metrics` into this post-hoc path. Metadata
declares `source: posthoc_recomputed` and timing as caller-supplied positions that may be
post-integration. Supplying only one configuration fails closed. Absent optional fields produce
no new metric keys and preserve legacy calculations; the recorded-force path is unchanged.

`robot_force_pp_equiv_*` is experimental: it evaluates the pedestrian-pair kernel with robot
position and finite-difference velocity, reducing center distance by the robot/pedestrian radius
difference (floored at zero for overlap). Velocity uses backward differences, with a forward
first sample. At least two samples are required. It is a counterfactual, never applied to dynamics
or included automatically in the Social Navigation Quality Index. Its reductions use the same
reference and units. Validation campaign evidence remains separate from release evaluation.

### Campaign reporting cohort counts

New campaign tables use `episodes` for the evidence-eligible N that contributes to
metric means. `episodes_total` counts all object episode rows run, and
`episodes_excluded = episodes_total - episodes`. These columns appear in the main,
core/experimental, parity and scenario/family tables, campaign summary JSON and
publication payload. The count schema is
[`campaign-table-row.v2.json`](../robot_sf/benchmark/schemas/campaign-table-row.v2.json)
and is exported as `reports/campaign_table.schema.json` alongside the tables.
Historical reports with absent eligibility markers retain their previous N and
means; readers of old tables default total to `episodes` and excluded to zero.

Legacy SNQI diagnostics filter at the campaign episode collector before baseline
construction, contract evaluation, calibration, ordering and sensitivity. Their
`evidence_cohort` block records total, eligible and excluded counts plus exclusion
reason counts. Invalid or unmeasured spawn takes precedence over foresight
ineligibility when both apply, so reasons sum to the excluded N.

Scenario/family breakdowns and seed variability retain all-excluded arms with N=0,
no metric samples, and explicit total/excluded counts. Seed lists/counts describe
eligible seeds; per-seed rows also retain excluded-only seeds with zero eligible N.

Release acceptance checks planned counts against `episodes_total` (legacy fallback: `episodes`); `invalid_or_unmeasured_spawn` exclusions are named campaign-defect blockers with K, while `foresight_ineligible` exclusions are reported counts and do not themselves block acceptance.

## Sealed 0.0.8 evaluation schedule (D-049)

0.0.8 uses `release_eval_0_0_8` from `configs/benchmarks/seed_sets_0_0_8.yaml`.
The source of truth is `robot_sf.benchmark.seed_bands.EVAL_SEEDS_0_0_8`; static
tests bind the YAML to the approved SHA-256 derivation. Both that set and retired
0.0.7 seeds 111..140 remain forbidden for tuning, development and calibration.
Development episodes use 1001..1030. Historical `paper_eval_s30` remains unchanged for static validation of archived
0.0.7 artifacts only; seeds 111..140 must never be stepped again (D-049). The release grid has 48 x 30 = 1,440 identities per arm
and 14 x 1,440 = 20,160 total; these counts are computed without running episodes.
See [D-049](release/0.0.8/decisions.md) and the [runbook](release/0.0.8/runbook.md).


### Development trace slice and resolved comparator identity

D-057 diagnostics use a separate checkout at the named freeze commit and dev seed
1001. For a small producer trace slice, run
`uv run python scripts/validation/generate_step_traces_dev_seeds.py --matrix configs/scenarios/single/francis2023_blind_corner_release_0_0_8_v1.yaml --algo goal --seeds 1001 --horizon 400 --dt 0.1 --out output/dev-traces/episodes.jsonl`,
then `uv run python scripts/validation/check_step_trace_invariants.py output/dev-traces --fail-on-violation`.
Record the exact source SHA with the output. Campaign-derived slices must override
`scenario_overrides.seeds` at matrix level as well as the campaign seed policy,
and print the resolved per-scenario seed lists before execution; a campaign seed
policy alone can retain authored scenario seeds. Keep diagnostic traces separate
from release rows and never acquire traces on sealed seeds.

A `slot-paired-successor.v1` comparator manifest may bind the release loader's
resolved publication fields through `campaign_config.publication_identity`:
`{"release_tag": "<resolved tag>", "doi": "<resolved version DOI>"}`. The manifest
digest covers both fields. The detached source resolver applies exactly these
two fields, matching `load_release_campaign_config`, before reconstructing the
campaign runtime hash. All scientific inputs still come from the pinned source;
additional fields and mismatching runtime hashes are refused. This binding is
not release-identity verification or scientific admission. Partial development
comparisons remain diagnostics.
