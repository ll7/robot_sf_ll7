# Benchmark Release Protocol v0.1

This document defines the benchmark release model used for immutable,
paper-facing benchmark artifacts in `robot_sf_ll7`.

The current approved benchmark-data surface is the S30/H600 release: 14
planner arms, 48 scenarios, 30 seeds, horizon 600, and differential-drive
kinematics. The historical seven-planner/S3 manifest remains available for
reproduction of old artifacts only; it is not the current release contract.

## Scope

This protocol covers the benchmark release process only. It does not declare the
repository or Python package to be `1.0`.

Benchmark-data and software releases are separate. A benchmark-data tag freezes
the campaign config, manifest, assets, and evidence; a software tag freezes the
installable package. A benchmark-data release must use a fresh Zenodo concept,
not an existing software or historical benchmark concept.

Three version concepts are intentionally separate:

1. Repository/package version
   - source tree and installable software lifecycle
2. Benchmark protocol version
   - release-process contract for benchmark publication artifacts
3. Benchmark release id / tag
   - one immutable benchmark artifact set built from a frozen config

The current benchmark protocol is:

- `benchmark_protocol_version: 0.1.0`
- maturity: `pre-1.0`

## Versioning Policy

Benchmark release versioning is independent from `pyproject.toml`.

- Patch:
  - documentation repair
  - provenance repair
  - release tooling bugfix
  - no intended metric/contract change
- Minor:
  - comparable benchmark contract extension or clarification
  - for example: new provenance fields, stricter release validation, additional
    reproducibility metadata
- Major:
  - non-comparable benchmark change
  - for example: changed scenario suite, seed policy, kinematics contract,
    metric contract, planner set, or SNQI normalization basis

While the release process is still evolving, benchmark releases remain in the
`0.x.y` line.

### Line rule in 0.x (D-024)

From 0.1.0 on, the minor number in `0.x` names a plant line. This overrides
the patch/minor/major split above for `0.x` releases.

- `0.1.y`: the 0.0.8 plant and pedestrian model with defaults unchanged. A
  patch may add opt-in scenarios, metrics, diagnostics or evaluation-tier
  confirmations. It never changes a previously released row: every earlier
  released `0.1.y` row must reproduce byte for byte.
- `0.2.y`: the successor plant. Not comparable with `0.0.x` or `0.1.x`.
- Zenodo: one concept per line; each patch is a version of its line's concept.
- Seeds: development-tier bundles may carry their development seed values in
  their rows. Release notes, issues and milestone text stay seed-free.
- Reopen if a `0.1.x` patch is found to change an earlier released row. Record:
  [`docs/release/0.1.0/decisions.md`](release/0.1.0/decisions.md) D-024.

Starting with 0.1.1, follow the [planner-copy settings review](benchmark_camera_ready_release.md#planner-copy-settings-review-for-01y) before tagging each benchmark-data release.

## Historical 0.0.7 Canonical Release Unit

The approved S30/H600 benchmark-data campaign is:

- campaign config:
  - `configs/benchmarks/paper_experiment_matrix_v2_h600_s30_benchmark_data_2026_08.yaml`
- historical concrete v0.1 manifest (compatibility only):
  - `configs/benchmarks/releases/benchmark_data_release_s30_h600.yaml`
- historical DOI coordinates for that concrete manifest:
  - concept DOI `10.5281/zenodo.22077447`
  - version DOI `10.5281/zenodo.22077448`
- source contract:
  - 14 planner arms, `paper_eval_s30`, `horizon: 600`, and
    `kinematics_matrix: [differential_drive]`
- bounded runtime smoke manifest:
  - `configs/benchmarks/releases/paper_experiment_matrix_v2_h600_s30_runtime_smoke_v0_2.yaml`

The smoke selects one scenario (`francis2023_blind_corner`) and seed `111` but
retains all 14 arms and H600. It proves construction and runtime compatibility;
it is not a substitute for the full 20,160-episode benchmark-data release.
The historical v1/S3 manifest is a compatibility/reproduction input only.

### 0.0.7 settings errata

The settings review in [#10543](https://github.com/ll7/robot_sf_ll7/issues/10543)
compared the frozen 0.0.7 declarations with the intended test. The review
records differences and their possible effects. The published data and tag
stay frozen.

The planner values below come from the resolved configurations at the
benchmark-data release commit `07f7e8d4`. The v3 hybrids use their own
limits to generate and score candidates. The differential drive applies its
limits when it executes the selected commands.

| Setting | Declared in 0.0.7 | Review reference | Can change a reported 0.0.7 result? |
| --- | --- | --- | --- |
| Pedestrian-overtaking robot speed (I32) | No scenario-specific speed limit | 0.7 m/s scenario limit | Yes. A different limit can change that scenario. Whether the limit was intended for 0.0.7 is undocumented. |
| Robot-crowding pedestrian density (I45) | 0.12 | 0.21 | Yes. A different pedestrian density can change the robot-crowding results. |
| Planner yaw-rate limits (I54, X01) | 1.2 rad/s in the v3 hybrids, prediction planner, risk-DWA and guarded-PPO `fallback_risk_dwa.max_angular_speed`. 1.3 rad/s in predictive MPPI. | 1.0 rad/s drive limit | Possible. The planners can score turns the drive cannot deliver, including when guarded PPO invokes its fallback. The size of the effect is unknown. |
| v3 hybrid linear speed (`max_linear_speed`) | 3.0 m/s | 2.0 m/s drive limit | Possible. The planner can score candidates that travel faster than the drive allows. |
| v3 hybrid linear acceleration (`max_linear_accel`) | 3.0 m/s² | 1.0 m/s² drive limit | Possible. The planner can score candidates that gain speed faster than the drive allows. |
| v3 hybrid linear braking deceleration (`max_linear_decel`) | 2.5 m/s² | 1.0 m/s² drive limit | Possible. The planner can score candidates that brake faster than the drive allows. |
| v3 hybrid angular acceleration (`max_angular_accel`) | 4.0 rad/s² | 1.0 rad/s² drive limit | Possible. The planner can score candidates that change yaw rate faster than the drive allows. |
| Prediction-planner robot radius (I55, X04) | 0.25 m | 1.0 m robot radius | Yes. The planner uses its radius directly to calculate clearance. |
| Prediction-planner forecast request (I55, X04) | Adaptive boost of 6 steps, requesting up to 14 | 8 steps | No from the longer request. The model caps the request at 8 steps. |
| Predictive MPPI forecast lengths | `horizon_steps: 12`, `predictive_horizon_steps: 10`, and an adaptive request of 16 steps (10 + 6) | 8 steps from the release forecast model | No effect from these longer requests in the released runs. The predictor and MPPI rollout both cap their step counts at the eight-step forecast. |
| Hybrid fallback robot radius (X04) | 0.3 m | 1.0 m robot radius | Unlikely in the reviewed runs. The planner reads the radius from its observation and uses the copy only if the observation lacks it. |
| Pedestrian-collision boundary (I69) | Centre distance below 1.4 m (overlap) | Centre distance at or below 1.4 m (touching or overlap) | No effect identified in the release. The rules differ only at exactly 1.4 m, and the review did not identify such a case. |

## Release Manifest

The release manifest is a thin wrapper over existing benchmark tooling. It does
not replace the camera-ready execution stack.

Canonical fields:

- benchmark protocol version
- release id and release tag
- canonical campaign config path and SHA-256
- scenario matrix path and SHA-256
- seed policy
- SNQI asset paths and SHA-256
- planner keys and planner-group expectations
- kinematics contract
- required campaign artifacts
- repository URL and distinct reserved concept/version DOI identities
- citation/checklist references

The publication-grade manifest uses
`schema_version: benchmark-release-manifest.v0.2`. In addition to the fields
above, it pins the exact latest-green base commit, expected 20,160 episode
identities, suite policy and route-certification hashes, resolved seeds
`EVAL_SEEDS_0_0_8` for 0.0.8 (`release_eval_0_0_8`; D-049), the `advisory_no_ranking` SNQI claim policy, direct Zenodo dataset
channel, and distinct fresh concept/version DOIs. `provenance.doi` must equal
the reserved version DOI.

The release claim boundary must also state:

- Social Navigation Quality Index (SNQI) is advisory only; calibration warnings
  do not authorize planner ranking
- runtime smoke output is diagnostic execution evidence, not full benchmark
  evidence
- software package/version claims are outside the benchmark-data manifest
- Zenodo uses a fresh concept; `10.5281/zenodo.19482025` and
  `10.5281/zenodo.19563812` are historical records and must not be reused

### Future tracked-template identity resolution

A future `benchmark-data` v0.2 release must not try to record the SHA of the
commit containing its own tracked manifest. Instead, review and commit a stable
template, freeze the exact clean source commit and intended full-SHA tag, then
render bootstrap metadata before the first Zenodo reservation. The reservation
returns the concept/version DOIs needed to generate the final resolved release
identity. Use these tracked files:

- `configs/benchmarks/releases/benchmark_data_release_s30_h600.template.yaml`
  is the reusable release-identity template;
- `configs/benchmarks/paper_experiment_matrix_v2_h600_s30_benchmark_data_template.yaml`
  is its identity-slot campaign template; and
- `configs/benchmarks/releases/benchmark_data_release_s30_h600_zenodo_metadata.template.json`
  is the matching benchmark-only Zenodo metadata template.

The resolver derives `latest_main_base_commit` (and the optional
`planning_base_sha`) from the exact first parent of the selected source commit.
For a normal squash/merge candidate this is the mainline commit immediately
before the release change. This avoids following a moving `origin/main` and
keeps the base identity reproducible in a cold checkout.

The tracked template:

- declares
  `identity_resolution.schema_version: benchmark-release-identity-template.v1`
- omits `source_sha`
- uses `{{release_tag}}` for both `release_id` and `release_tag`
- uses `{{latest_main_base_commit}}` for `latest_main_base_commit` and
  `planning_base_sha`
- uses `{{concept_doi}}` and `{{version_doi}}` in the publication block and
  `{{version_doi}}` for `provenance.doi`
- hashes a campaign template whose `release_tag` and `doi` fields use
  `{{release_tag}}` and `{{version_doi}}`
- hashes a tracked Zenodo JSON template containing all five identity slots,
  including `{{source_sha}}` and `{{latest_main_base_commit}}`
- satisfies the existing open-dataset Zenodo metadata and source-tag contract
- retains every reviewed scientific input path and SHA-256

The resolved `planners.config_identities` list records every configured arm,
including the exact repository-relative `algo_config` path and SHA-256 (or
explicit nulls for arms without an external config). Checkpoint files are
runtime inputs and stay in the enforced staged-checkpoint receipt; the public
runner binds that receipt and its per-arm checkpoint SHA-256 values alongside
this resolved identity before execution.

Generate only into a Git-ignored path. The tag must contain one exact full-SHA
suffix derived from the selected commit. `bootstrap-metadata` is the pre-
reservation step: it resolves the source SHA, first-parent base, and release
tag while retaining exactly the `{{concept_doi}}` and `{{version_doi}}` tokens
in the description. Reserve exactly once with that output, then generate the
final identity from the assigned coordinates:

```bash
set -euo pipefail
SOURCE_COMMIT="$(git rev-parse --verify HEAD^{commit})"
RELEASE_TAG="${RELEASE_PREFIX:?set the reviewed release prefix}-${SOURCE_COMMIT}"
TRACKED_RELEASE_TEMPLATE=configs/benchmarks/releases/benchmark_data_release_s30_h600.template.yaml
BOOTSTRAP_METADATA=output/release/zenodo_metadata.bootstrap.json
ZENODO_STATE=output/release/zenodo-deposition.json
test -z "$(git status --porcelain=v1 --untracked-files=normal)"
uv run python scripts/tools/resolve_benchmark_release_identity.py bootstrap-metadata \
  --template "$TRACKED_RELEASE_TEMPLATE" \
  --output "$BOOTSTRAP_METADATA" \
  --source-commit "$SOURCE_COMMIT" \
  --release-tag "$RELEASE_TAG"
uv run robot-sf release zenodo reserve \
  --token-file "${ZENODO_TOKEN_FILE:?set the token file path; never print its contents}" \
  --state "$ZENODO_STATE" \
  --metadata "$BOOTSTRAP_METADATA"
RESERVED_CONCEPT_DOI="10.5281/zenodo.$(jq -er '.concept_record_id' "$ZENODO_STATE")"
RESERVED_VERSION_DOI="$(jq -er '.doi' "$ZENODO_STATE")"
uv run python scripts/tools/resolve_benchmark_release_identity.py generate \
  --template "$TRACKED_RELEASE_TEMPLATE" \
  --output output/release/release_identity.resolved.json \
  --source-commit "$SOURCE_COMMIT" \
  --release-tag "$RELEASE_TAG" \
  --concept-doi "$RESERVED_CONCEPT_DOI" \
  --version-doi "$RESERVED_VERSION_DOI"
uv run python scripts/tools/resolve_benchmark_release_identity.py verify \
  --identity output/release/release_identity.resolved.json
```

Bootstrap generation and final identity generation leave tracked source
untouched and emit canonical JSON. Reproduce the bootstrap metadata in a cold
checkout before the tag exists; reproduce and verify the final identity and
resolved metadata at the same paths. Verification reconstructs them byte for
byte from the tracked templates at the exact clean `HEAD`. It rejects an unreachable
or different commit, dirty source, changed tracked inputs, non-canonical bytes,
path or symlink escapes, stale metadata, malformed or colliding tag identity,
and mismatched publication coordinates. Run the passing release doctor with the
resolved identity before creating the GitHub tag; after publication, check the
exact tag/source/assets rather than rerunning the unused-tag check. Pass the
verified resolved identity—not the tracked template—to the release runner,
release doctor, and full-release acceptance path. A reservation allocates a
DOI even when unpublished: if its response or local state write has an
uncertain outcome, do not retry or reserve a replacement; locate and recover
the same draft first.

## Benchmark Claim Artifact

The BenchmarkClaim artifact is the reviewable boundary for paper-facing
benchmark statements. It does not replace release manifests or publication
bundles: release manifests define the frozen execution contract, publication
bundles package the durable files, and BenchmarkClaim records the compact
machine-checkable evidence for one claim.

Use:

```bash
uv run robot_sf_bench claim \
  --claim-id <claim-id> \
  --statement "<paper-facing benchmark statement>" \
  --scenario-matrix <scenario-matrix.yaml> \
  --scenario-matrix-sha256 <sha256> \
  --policy-metadata <policy-metadata.json> \
  --training-episodes <training-episodes.jsonl> \
  --validation-episodes <validation-episodes.jsonl> \
  --final-benchmark-episodes <final-benchmark-episodes.jsonl> \
  --aggregate-report <aggregate-summary.json> \
  --dependency-group dev \
  --output-json <benchmark-claim.json>
```

The command writes a `schema_version: benchmark_claim.v1` JSON artifact. The
artifact keeps training, validation, and final benchmark episodes distinct, and
fails closed when the scenario matrix hash, policy artifact hashes, or
schema/version markers are missing. Final benchmark episodes are required;
training and validation episodes are optional provenance inputs and must not be
silently substituted for final benchmark evidence.

## Release Entrypoint

Use:

```bash
uv run python scripts/benchmark/preflight_campaign_checkpoints.py \
  --config configs/benchmarks/paper_experiment_matrix_v2_h600_s30_runtime_smoke.yaml \
  --stage \
  --report-path output/release/checkpoints/runtime_smoke_staging_receipt.json
uv run python scripts/tools/run_benchmark_release.py \
  --manifest configs/benchmarks/releases/paper_experiment_matrix_v2_h600_s30_runtime_smoke_v0_2.yaml \
  --checkpoint-receipt output/release/checkpoints/runtime_smoke_staging_receipt.json
```

This command is the bounded smoke path. The tracked
`benchmark_data_release_s30_h600.yaml` is a concrete historical v0.1
compatibility manifest, not the input for a new v0.2 campaign. For a new v0.2
release, complete the bootstrap/resolution sequence above and use
`output/release/release_identity.resolved.json` for the full publication
campaign. Do not replace either path with the historical seven-planner/S3
manifest.

The release entrypoint:

1. validates the manifest,
2. rejects a missing, stale, config-mismatched, or non-submit-safe checkpoint receipt,
3. rejects same-campaign resume unless a fresh, hash-bound receipt classifies the
   interruption as infrastructure-only with the source/config/checkpoint inputs unchanged,
4. checks reset clearance, footprint reachability, passage widths, and early pedestrian
   respawns against the manifest's exact scenario matrix and resolved seed set,
5. runs preflight through the existing camera-ready stack,
6. runs the canonical campaign,
7. fails closed unless the exact 14-arm, 48-scenario, 30-seed, H600 identity
   product succeeds once at one source commit with no fallback, degraded,
   failed, or unavailable evidence,
8. injects benchmark-release provenance into campaign artifacts,
9. exports a publication bundle only for benchmark-valid runs,
10. writes archival release metadata under `<campaign_root>/release/`.

The matrix setup gate uses the release manifest's checksummed matrix and seed set without
development-matrix or seed overrides. It requires 0.10 m surface clearance and checks the robot
footprint through every navigator waypoint in order on a 0.10 m occupancy grid, then holds the
robot stationary for 20 steps to catch early route-end respawn overlap. A pedestrian walking
into the parked robot is recorded separately from respawn failure.
Pedestrian contact on step 1 remains blocking with reason
`pedestrian_contact_at_first_step` and `step1_collision=true`: the planner has no chance
to avoid that initial contact. Only when the first pedestrian contact occurs after step 1
may a positively identified pedestrian-only episode end continue. The separate preflight environment
continues through the public simulator/state APIs for the remaining stationary steps, without
resetting or clearing terminal flags. Contact flags and their window steps are retained in
`respawn_safety.contact_events`; `step1_collision` reports only measured first-step contact.
Actual respawn overlaps, robot motion, timeouts, truncation and unknown or other termination
causes still block. This continuation belongs only to the preflight environment, which is closed
after the check; campaign episodes retain their normal termination behavior. A conservative grid block
can be cleared only by a continuous-geometry proof. There are two proofs. The buffered proof
buffers obstacles and insets map bounds by the robot radius plus the clearance margin, then
requires every ordered route leg to share free space. The exact straight-segment certificate is
tried first and is what clears the 2.2 m doorway, where the buffered free space has no area. It
passes only if every
straight leg between waypoints keeps at least the robot radius plus the 0.10 m margin from the
full wall geometry and stays inside the inset map bounds. The distance to the walls is computed
exactly, with a 1e-12 m rounding allowance only. In both cases the report retains the failed grid
check and certifies only the required opening-width lower bound; it does not infer a route length
or a measured opening width. JSON and
Markdown reports
are retained under
`<campaign_root>/reports/spawn_matrix_preflight.v1.{json,md}`. A blocked row stops the release
before planner execution. Their recorded SHA-256 digests are checked again after the campaign and
in the publication bundle. These reports are setup diagnostics; they are not planner-performance,
navigation-success, or release-success evidence. A declared
`expected_outcome: infeasible_safe_hold` is admitted as an infeasibility probe in two ways. A
separate, checksummed manifest with `release_kind: benchmark-infeasibility-probe` may declare it.
The nominal 48-scenario main-grid manifest admits it for one scenario only,
`francis2023_narrow_doorway` (the pinned 2.0 m doorway). The scenario must carry the exact
`benchmark-main-grid-infeasibility-probe.v1` declaration, must have no `map_id`, and must load the
map file whose SHA-256 is pinned in the code. Any other declaration, scenario, or map bytes is
rejected. The preflight must also confirm by the continuous proof that the route is infeasible. Such
a row is labelled `infeasibility_probe`, not `valid`, and the probe is not release-success
evidence. Any other scenario with this declaration in a nominal manifest is rejected; it needs a
versioned feasible successor.

To inspect the same manifest gate directly, use the manifest-bound command and provide both report
paths:

```bash
uv run python scripts/benchmark/preflight_spawn_clearance.py \
  --manifest configs/benchmarks/releases/benchmark_data_release_s30_h600.yaml \
  --workers 4 \
  --json-output output/preflight/spawn_matrix_preflight.v1.json \
  --markdown-output output/preflight/spawn_matrix_preflight.v1.md
```

The entrypoint is intentionally a release wrapper, not a second benchmark
execution engine.

For a no-campaign rehearsal of a v0.2 release, use the named `rehearsal` mode
with both the enforced-staged checkpoint receipt and the exact-source runtime
smoke receipt:

```bash
REHEARSAL_SOURCE_COMMIT="$(git rev-parse --verify HEAD)"
RELEASE_IDENTITY=output/release/release_identity.resolved.json
test -z "$(git status --porcelain=v1 --untracked-files=all)"
uv run python scripts/tools/run_benchmark_release.py \
  --manifest "$RELEASE_IDENTITY" \
  --mode rehearsal \
  --source-commit "$REHEARSAL_SOURCE_COMMIT" \
  --checkpoint-receipt output/release/checkpoints/staging_receipt.json \
  --runtime-smoke-receipt output/benchmarks/camera_ready/<smoke_id>/release/release_result.json
```

Rehearsal normalizes repository-relative inputs, verifies the checked-out
source/config/manifest identities, and reports startup, planner-roster,
checkpoint, and runtime-smoke admissions. It returns success only when all
admissions pass, while explicitly reporting `campaign_execution_status` as
`not_started`; it creates no campaign output, episode, publication bundle, or
scheduler submission. The runtime-smoke admission must carry the exact SHA-256
of its own embedded staged-checkpoint receipt. The release and runtime-smoke
receipts are validated independently; their wrapper hashes may differ because
their campaign-config bindings differ, but their checkpoint arm identities and
model-byte SHA-256 values must match. Allocation and resume options, including
`--resume-receipt-max-age-hours`, are rejected in this mode.
The v0.2 resolved identity declares `source_sha`; it is authoritative, and the
explicit `--source-commit` must match it and the clean checked-out `HEAD`. The
older concrete v0.1 manifest omits `source_sha`, so only historical rehearsal
of that frozen contract requires supplying the exact checked-out SHA directly.

`release/release_result.json` preserves the wrapped campaign semantics in the
top-level `status`, `status_reason`, `benchmark_success`, `exit_code`,
`campaign_execution_status`, `evidence_status`, and `row_status_summary`
fields. Release-wrapper state is recorded separately under
`release_status`, `release_status_reason`, `release_benchmark_success`, and
`release_exit_code`. Exit code `3` means the campaign finished as
`accepted_unavailable_only`: still non-success and still fail-closed.

`benchmark_success` now means the campaign produced fully valid benchmark
evidence, not merely that the core planner subset completed. Accepted
unavailable/excluded rows therefore keep `benchmark_success=false` even when
the campaign execution finished cleanly. Distinguish the axes as follows:

- `campaign_execution_status`
  - `completed`: the campaign finished without unexpected row failures
  - `failed`: malformed payloads or unexpected failed rows
  - `interrupted`: unexpected failure with fewer executed rows than expected
- `evidence_status`
  - `valid`: every executed row produced benchmark-valid evidence
  - `partial`: at least one successful evidence row plus accepted unavailable rows
  - `blocked`: only accepted unavailable/excluded rows were produced
  - `invalid`: unexpected failures or malformed payloads
- `row_status_summary`
  - `successful_evidence_rows`
  - `accepted_unavailable_rows`
  - `unexpected_failed_rows`
  - `fallback_or_degraded_rows`

## Release Outputs

Each successful release writes:

- camera-ready campaign artifacts under `output/benchmarks/camera_ready/<campaign_id>/`
- release metadata:
  - `release/release_manifest.resolved.json`
  - `release/release_result.json`
- publication bundle under `output/benchmarks/publication/`

The campaign summary now carries benchmark-release provenance:

- `benchmark_protocol_version`
- `benchmark_release_id`
- `benchmark_release_tag`
- `benchmark_release_manifest_path`
- `benchmark_release_manifest_sha256`
- `canonical_release_config`

## Related Documents

- `docs/benchmark_camera_ready.md`
- `docs/benchmark_camera_ready_release.md`
- `docs/benchmark_artifact_publication.md`
- `docs/benchmark_release_reproducibility.md`
- `docs/RELEASE.md`

Historical 0.0.7 manifests retain `paper_eval_s30` (111..140). Both that retired
band and the fresh 0.0.8 list remain sealed for development and calibration.
See the [0.0.8 runbook](release/0.0.8/runbook.md).

## Bound doorway width slice

The v0.2 strict runner also accepts `benchmark-doorway-width-slice.v1`. The unchanged
`benchmark-width-slice` template spelling requires the same explicit v1 width contract.
This gate binds the main campaign's exact 14-arm roster and sealed 30-seed inventory to
the authored 2.2, 2.8 and 3.6 m doorway scenarios: 1,260 unique cells. The tracked
width-slice contract requests 400 steps. The matrix declares a null fixed horizon,
`scenario_horizons` and its digest, binding
`configs/benchmarks/horizon_schedules/three_width_doorway_release_0_0_8_authored_v1.yaml`.
The schedule supplies 400 steps for each width; acceptance checks the effective
episode budgets and their provenance. A 0.0.8 main release refuses a fixed horizon
and takes its 400–700 step budgets from the authored schedule. The main gate still
requires 20,160 cells and 48 scenarios. Runtime smoke, checkpoint identity, resume,
manifest and result privacy admissions remain mandatory; a development projection cannot be
admitted as the sealed release.
