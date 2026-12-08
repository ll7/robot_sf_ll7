# Benchmark Schema Management

[← Back to Documentation Index](./README.md)

## Schema Consolidation

The RobotSF benchmark system uses a consolidated schema management approach to ensure consistency and prevent duplication across the codebase.

> **Looking for runnable examples?** See `examples/benchmarks/demo_full_classic_benchmark.py`
> for a programmatic walkthrough and consult [`examples/README.md`](../examples/README.md)
> for the full benchmarks catalog.

**See also**: [SNQI Weight Tools](./snqi-weight-tools/README.md) for weight recomputation and optimization, and [Distribution Plots](./distribution_plots.md) for visualization guidance.

## Pedestrian Walking-Speed Calibration

**Caveat for interpreting benchmark results.** The default simulated pedestrian
walks at approximately **0.65 m/s** for the whole episode. This is a side effect
of coupling the desired (preferred) walking speed to the spawn speed: the
spawn velocity defaults to 0.5 m/s (`PedSpawnConfig.initial_speed`) and the
goal-driving speed is derived as `peds_speed_mult * initial_speed` (1.3 × 0.5).
This is roughly **half** the ~1.3 m/s preferred walking speed reported for
unimpeded adults (Moussaïd et al. 2010, "The walking behaviour of pedestrian
social groups", doi:10.1371/journal.pone.0010047). Two consequences:

1. The default interaction regime is systematically gentler/slower than typical
   sidewalk traffic, which flatters reactive planners (more time to react).
2. Coupling desired speed to *spawn* speed is surprising: making pedestrians
   walk faster required spawning them faster.

Until a major campaign re-base, the **legacy default is intentionally preserved**
so existing benchmark numbers stay reproducible. Issue #4972 adds a decoupled
*desired-speed* axis and a **speed-tier** selector (`slow` / `typical` / `brisk`)
on `SimulationSettings` (`ped_speed_tier`) and `SceneConfig`
(`desired_speed_mean` / `desired_speed_std`):

- `slow` (~0.65 m/s) reproduces the legacy default as an explicit tier value;
- `typical` (~1.3 m/s) matches the literature preferred walking speed;
- `brisk` (~1.6 m/s) stress-tests reactive planners.

Benchmark reports and comparisons that vary pedestrian pace **must** record the
speed tier or desired-speed distribution alongside results, and should treat any
ranking computed only at the slow default as conditional on that regime. See
`robot_sf/sim/pedestrian_speed_tiers.py` for the tier mapping.

## Local Smoke Benchmark Demo

For a quick local sanity check that the benchmark runner can execute a small map scenario with two
low-cost planners, run:

```bash
uv run python scripts/demo/run_robot_sf_smoke.py
```

The command runs `configs/scenarios/single/planner_sanity_simple.yaml` with `simple_policy` and
`social_force`, then writes disposable local artifacts under
`output/demo/smoke_benchmark/`:

- `summary.json`: machine-readable planner status and aggregate metrics.
- `report.md`: short human-readable result table and artifact pointers.
- `episodes/*.jsonl`: per-planner episode records used to build the summary.

Pass `--verbose` when debugging simulator or map-runner logs.

These outputs are a local demo only. They are not durable benchmark evidence and should not be used
for paper-facing or promotion claims unless promoted separately with the repository's normal
artifact provenance and validation process.

## Tracking-Uncertainty Metrics

Robot SF has a bounded CLEAR Multi-Object Tracking (CLEAR MOT) diagnostic layer for
perception-gap evaluation. ScenarioBelief adapters can compare an oracle belief with a
visibility-limited or tracking-noise belief and emit Multiple Object Tracking Accuracy (MOTA) and
Multiple Object Tracking Precision (MOTP). MOTA counts missed detections, false positives, and ID
switches against the ground-truth detection count. MOTP reports mean matched localization error in
meters.

Tracking uncertainty remains disabled by default. Scenarios opt into synthetic planner-facing
visibility and centroid-offset stress through `observation_visibility.tracking_noise_std_m`; use
`0.0` for exact zero-noise reproduction. Benchmark planner-input vector noise continues to use the
existing `observation_noise` profile path in `robot_sf.benchmark.observation_noise`.

When a noise or perception-limited evaluation records CLEAR metrics, store them under the existing
`metrics.clear_tracking_uncertainty` block with `enabled`, `mota`, `motp_m`, and `counts` fields.
The aggregate/reporting path flattens that block into columns such as `clear_mota`,
`clear_motp_m`, `clear_missed_detection_count`, and `clear_false_positive_count`. These values are
diagnostic unless backed by an explicit perception-gap campaign and provenance.

Validation protocol:

```bash
uv run pytest tests/representation/test_scenario_belief.py \
  tests/test_metrics.py tests/test_aggregate.py
```

## Mechanism-Aware Diagnostic Reproduction

For a bounded one-command reproduction of a mechanism-aware diagnostic case, run:

```bash
uv run python scripts/demo/reproduce_mechanism_report.py --case topology-primary-route
```

The command wraps the topology-hypothesis diagnostic for the `topology_guided_hybrid_rule_v0`
candidate, whose registry `claim_scope` is `diagnostic_only`, on the double-bottleneck route case.
It writes disposable local artifacts under `output/demo/mechanism_report/topology_primary_route/`.
Its claim boundary is `diagnostic_only_not_benchmark_success`: a successful run shows that the
local diagnostic path can expose topology hypotheses for the selected case, not that the planner is
better, benchmark-successful, or paper-grade.

Benchmark outcomes are separate from dense training rewards. Benchmark claims must rely on
schema-checked episode records, deterministic metrics, termination/outcome fields, and explicit
runtime/readiness metadata; training reward totals are not benchmark-success evidence. See
[Robot SF Environment Contract And Training Provenance](./training/environment_contract.md) and the
[benchmark fallback policy](./context/issue_691_benchmark_fallback_policy.md).

For routine, low-stress planner calibration, use `configs/scenarios/nominal_v1.yaml`. This matrix
is intentionally separate from stress, adversarial, and camera-ready surfaces; nominal success is a
sanity check for basic shared-space competence, not safety or robustness evidence.

### Canonical Schema Location

**Canonical schema locations**:
- Episode schema: `robot_sf/benchmark/schemas/episode.schema.v1.json`
- Scenario schema: `robot_sf/benchmark/schemas/scenarios.schema.json`

### Runtime Schema Resolution

Use the schema loader for runtime resolution:

```python
from robot_sf.benchmark.schema_loader import load_schema, get_schema_version

# Load episode schema
schema = load_schema("episode.schema.v1.json")

# Get schema version
version = get_schema_version("episode.schema.v1.json")
print(f"Schema version: {version}")  # SchemaVersion(major=1, minor=0, patch=0)
```

### Schema Validation

Schemas are automatically validated against JSON Schema draft 2020-12:

```python
from robot_sf.benchmark.validation_utils import validate_schema_integrity

errors = validate_schema_integrity(schema_data)
if errors:
    print(f"Schema validation errors: {errors}")
```

### Version Management

Schema evolution follows semantic versioning:

```python
from robot_sf.benchmark.version_utils import detect_breaking_changes, determine_version_bump

# Detect breaking changes between schema versions
breaking_changes = detect_breaking_changes(old_schema, new_schema)

# Determine appropriate version bump
bump_type = determine_version_bump(breaking_changes)  # 'major', 'minor', or 'patch'
```

### Git Hook Prevention

Git hooks prevent duplicate schema files from being committed:

```bash
# Pre-commit hook automatically blocks duplicate schemas
git add duplicate_episode_schema.json
git commit -m "Add schema"
# ERROR: Duplicate schema detected: duplicate_episode_schema.json
#        Canonical location: robot_sf/benchmark/schemas/episode.schema.v1.json
```

### Performance Characteristics

Schema loading is optimized with caching:
- First load: <50ms (typical)
- Cached loads: <1ms
- Performance budget: <100ms hard limit

### Migration Notes


## Algorithm Grouping & Aggregation Diagnostics

The classic benchmark aggregates metrics **per algorithm**. To guarantee separation:

  - emits a Loguru warning with `event="aggregation_missing_algorithms"`, and
  - annotates the JSON summary with `_meta.missing_algorithms`, `_meta.group_by`, and `_meta.effective_group_key` (`"scenario_params.algo | algo | scenario_id"`).
  - `event="episode_metadata_injection"` (nested value added) and
  - `event="episode_metadata_mismatch"` (nested value corrected to match top-level `algo`).

## Map Verification (CI Quality Gate)

The benchmark pipeline includes a Map Verification step that validates SVG assets before metrics aggregation. It guards against malformed or poorly organized maps that could skew navigation performance results.

### Why It Matters
Maps encode obstacles, corridors, and spawn semantics. Structural issues (invalid XML, unreadable files, oversized geometry, missing labeled layer groups) silently degrade benchmark comparability. Early detection preserves data integrity.

### Running Verification
CI invocation (excerpt):
```yaml
  - name: Map verification (CI mode)
    run: uv run python scripts/validation/verify_maps.py --scope ci --mode ci --output output/benchmarks/map_verification_manifest.json
```

Local smoke test:
```bash
uv run python scripts/validation/verify_maps.py --scope ci --mode ci --output output/tmp/verify_manifest.json
```

### Rule Set
| Rule | Severity | Description | Remediation |
|------|----------|-------------|-------------|
| R001 | ERROR | File must exist & be readable | Fix path/permissions |
| R002 | ERROR | Must parse as valid XML/SVG | Correct XML syntax, encoding |
| R003 | WARNING | File size > 5 MB | Simplify geometry, remove unused defs |
| R004 | WARNING | No Inkscape-labeled groups found | Add `inkscape:label` to semantic `<g>` groups |
| R005 | INFO | Layer stats (labeled vs total) | Ensure critical semantics have labels |

### Manifest Structure (excerpt)
```json
{
  "run_id": "map_verification_20251120_220354_bb7cc5f6",
  "mode": "ci",
  "scope": "ci",
  "results": [
    {"map_id": "classic_corridor", "status": "warn", "rule_ids": ["R004"], "message": "No labeled layers found"},
    {"map_id": "classic_overtaking", "status": "warn", "rule_ids": ["R004"], "message": "No labeled layers found"}
  ],
  "summary": {"total": 25, "passed": 0, "failed": 0, "warned": 25}
}
```

### Usage Guidance
1. ERROR: Block merge; fix immediately.
2. WARNING: Schedule asset hygiene improvement; does not block benchmarks.
3. INFO: Iterative refinement hints; label more semantic groups over time.

### Extending Rules
Add new checks in `robot_sf/maps/verification/rules.py` (follow existing pattern). Prefer INFO or WARNING unless correctness is compromised.

### Validation Checklist

- Spot-check the first line of `episodes.jsonl`: `record["algo"] == record["scenario_params"]["algo"]`.
- Confirm aggregate outputs include `_meta.effective_group_key` and, when applicable, warnings describing any missing algorithms.
- Treat `AggregationMetadataError` as a signal to regenerate the episode data—legacy files lacking mirrored metadata are no longer accepted silently.

## Parquet Analytics Export

`episodes.jsonl` remains the source of truth for benchmark runs. For larger campaign analysis,
convert it into Parquet tables with the optional analytics extra:

```bash
uv sync --extra analytics
uv run robot_sf_bench export-parquet \
  --in output/benchmarks/classic_interactions/episodes.jsonl \
  --out-dir output/benchmarks/classic_interactions/parquet
```

The export writes:

- `episodes.parquet`: one fixed top-level row per episode.
- `metrics.parquet`: long-form typed metric rows keyed by `episode_id` and dotted `metric_path`.
- `scenario_params.parquet`: long-form scenario parameter rows keyed by dotted `param_path`.
- `algorithm_metadata.parquet`: long-form planner metadata rows keyed by dotted `metadata_path`.
- `metadata.json`: source JSONL hashes, row counts, table files, and export schema version.
- `duckdb_examples.sql`: copy-paste SQL examples for grouped safety metrics and failure mining.

Example DuckDB query:

```sql
SELECT
    e.algo,
    e.scenario_family,
    AVG(CASE WHEN m.metric_path = 'min_ttc' THEN m.value_number END) AS avg_min_ttc,
    AVG(CASE WHEN m.metric_path = 'clearance' THEN m.value_number END) AS avg_clearance
FROM read_parquet('episodes.parquet') AS e
JOIN read_parquet('metrics.parquet') AS m USING (episode_id)
GROUP BY e.algo, e.scenario_family
ORDER BY e.algo, e.scenario_family;
```

Use `--overwrite` only when replacing a known derived export. The metadata file records that the
Parquet files are derived views so downstream reports can trace back to the canonical JSONL input.

### Curated DuckDB Recipes

For repeatable analysis without notebooks, run a curated SQL recipe against the Parquet export:

```bash
uv run python scripts/tools/run_benchmark_sql_recipe.py \
  --recipe planner_outcome_summary \
  --export-dir output/benchmarks/classic_interactions/parquet \
  --output-csv output/benchmarks/classic_interactions/tables/planner_outcome_summary.csv \
  --output-markdown output/benchmarks/classic_interactions/tables/planner_outcome_summary.md
```

Recipes live under `scripts/tools/benchmark_sql_recipes/` with a manifest that records stable
recipe IDs, required tables and columns, output columns, and caveats. The runner validates required
Parquet files and columns before executing SQL so schema drift fails closed instead of producing
misleading zeros.

Initial recipes:

- `planner_outcome_summary`: planner-by-scenario-family success, collision, and safety summary.
- `failure_near_miss_mining`: rows for failures, collisions, and low-minimum-TTC episodes.
- `seed_variability_by_planner`: seed-level success variability by planner and scenario family.

Recipe outputs are derived analysis artifacts. Use them as inputs to table or figure generation
only together with the source Parquet export metadata and the original JSONL provenance.

## Native-Command Execution Contract

The benchmark runner supports a first-class `native_command` execution arm (Issue #5887) to run external planner binaries as subprocesses. This arm bypasses python-level adapters, providing direct integration for compiled planner implementations (such as the SIPP four-geometry planner).

For the frozen #5416 SIPP smoke, use the tracked CPU-only configuration
`configs/algos/sipp_lattice_native_command.yaml`. It binds the live static map
segments and boundaries into every command request, hashes the tracked
`scripts/benchmark/sipp_native_command.py` entrypoint, and fails closed when
that geometry is missing. Run the one-row transport/eligibility check with:

```bash
uv run python scripts/validation/check_issue_5416_sipp_native_smoke.py \
  --packet configs/benchmarks/issue_5416_sipp_four_geometry_preregistration.yaml \
  --native-config configs/algos/sipp_lattice_native_command.yaml \
  --scenario-id classic_head_on_corridor_low --seed 111 --horizon 500 --dt 0.1 \
  --workers 1 --output-dir output/issue_5416_native_sipp_smoke --json
```

This is smoke evidence that the native path is analyzer-eligible, not a full
benchmark campaign or a safety/liveness result.

### Execution Modes

The runner supports two execution modes configured in the algorithm configuration payload:

- **Per-Episode Process (`per_episode`)**: Spawns a fresh process for each simulated episode.
- **Persistent Process (`persistent`)**: Spawns a single process at the start of the episode and keeps it alive, communicating via stdin/stdout request-response lines.

### Subprocess Contract

- **Arguments & Environment**: The canonical contract uses an `argv` list and an `env` dictionary. The map-runner compatibility arm also accepts `command` as an alias for `argv`.
- **Template Substitution**: Template tokens in `argv` and `env` are dynamically replaced at runtime per episode:
  - `{scenario_id}`: Resolved scenario name or ID.
  - `{seed}`: Active simulation seed.
  - `{horizon}`: Maximum timesteps for the episode.
  - `{dt}`: Simulation timestep duration in seconds.
- **I/O Protocol**: At each step, the runner writes a single-line JSON payload to stdin, terminated by a newline:
  ```text
  {"robot": {"position": [x, y], "heading": [h]}, "goal": {"current": [gx, gy]}, "pedestrians": [...] }
  ```
  The process must respond on stdout with a single-line JSON payload, terminated by a newline:
  ```text
  {"linear_velocity": v, "angular_velocity": w}
  ```
  The unicycle aliases `v`/`omega`, holonomic aliases `vx`/`vy`, and the
  `linear`/`angular` pair are accepted for compatibility. All parsed values must be finite.
- **Timeouts & Exit Codes**: Each request/response step is bounded by `timeout_s` (the map-runner compatibility alias is `step_timeout_sec`; the map arm defaults to 30.0s and the standard runner to 1.0s when omitted). Persistent mode uses a bounded line reader, so a child that does not answer cannot block the episode indefinitely. A timeout, non-zero exit, invalid JSON, or malformed response produces a zero-velocity fallback for that step and increments the diagnostic counters.

### Diagnostics & Metrics

Every native-command episode record includes additive fields:

- `metrics.deadlock`: A boolean flag indicating whether the robot stalled (failed to make goal progress over a sliding step window).
- `metrics.deadlock_stall`: A detailed diagnostic block detailing the parameters and statistics of the deadlock check.
- `algorithm_metadata.planner_diagnostics`: High-resolution stats detailing subprocess runtimes (`planner_step_runtime_seconds`), exit codes (`exit_codes` / `last_exit_code`), timeouts (`runtime_bound_exits`), and fallbacks (`fallback_count`). This is the canonical location consumed by the issue #5416 analyzer.
- `algorithm_metadata.native_command`: Subprocess launch configuration, invocation provenance, and the resolved binary path/content hash when readable. The map-runner compatibility arm records both the canonical names (`argv`, `timeout_s`, `persistent`) and its legacy aliases.


## Common planner speed ceiling

For diagnostic campaigns that compare the release planner configurations at one
global speed ceiling, see the [speed-limit audit and opt-in campaign option](benchmark_common_speed_cap.md).
The audit also explains the conditional limits that remain planner-specific.

## Runtime physics in campaign manifests

Main's campaign writer emits `benchmark-camera-ready-campaign.v2` when runtime
witnesses exist, or v1 when none exist (including resumed pre-change campaigns). Preflight
metadata describes intended execution; the final `campaign_manifest.json` adds
`effective_physics.v1` witnesses captured from the running map environment before
teardown. Publication bundles preserve that campaign manifest and episode records.
Historical v1 manifests remain readable and are not rewritten.

Each native episode carries `effective_physics` and the dissertation intake's
`release_design_parameters` mapping. The snapshot records contact, force, metric,
placement and occupancy-grid radius roles; the sampler's actual distribution
inputs and per-agent speed caps; active wall, social and group force parameters;
robot interaction and effective reverse cap; plant identity; pedestrian timestep
and integrator; and executing metric definitions for TTC and surface clearance.
The absence of a separate robot-steering force is recorded explicitly. Heading
model variants are identified separately from that force graph.

The final manifest retains each distinct full snapshot within a scenario/configuration,
identified by its source episode and seed. Identical snapshots can share a representative;
differences in kinematics, integration, radius roles, model/force parameters or per-agent
speed caps are preserved even when the configuration hash is the same. Every recorded
episode is validated; only equal, non-null intake fields across every episode appear in
the global mapping. Scenario-dependent values stay in witnesses and episode mappings.

A campaign with no runtime witnesses emits v1 with no physics block. A mixed campaign
emits v2 with explicit source-identified `physics_witness: "missing"` markers,
`effective_physics_status: "incomplete"`, total/witnessed/missing episode counts and an
empty global intake mapping. Missing rows carry no invented physics. This permits
completion of interrupted campaigns while making their incomplete physics coverage
visible. Malformed snapshots and contradictory declarations still block writing.

For the legacy spawn-coupled speed model, normal mean/spread and a scalar global
cap do not exist. These three snapshot fields are null, the cap rule and per-agent
caps are explicit, and the fields are omitted from the global intake mapping.
The dissertation intake will keep them unverified until its consumer supports this
model's definition or uses a reviewed source witness. For the clipped-normal model,
all 15 intake fields are recorded with usable values; fields that differ across
scenarios are verified through the episode mappings rather than global defaults.

`robot_sf.benchmark.effective_physics.validate_effective_physics(snapshot, env=env)`
checks the JSON schema and equality with live objects. Without `env`, it checks
schema and finite JSON values.
`validate_campaign_physics(manifest)` checks version, coverage, sample identities,
snapshot schemas and consistency of global fields with the runtime samples. It returns
a complete/incomplete report (including missing markers), or unavailable for v1;
incomplete coverage does not raise, while malformed or contradictory claims do.
Neither validator treats a planner's configuration or observed velocity as proof
of a pedestrian-model parameter.
