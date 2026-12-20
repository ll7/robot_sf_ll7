# Behaviour receipt gate integration

## 0.2.0 foundation phase

`RECEIPT_GATE_MODE = "report-only"` in `scripts/ci/behaviour_receipt.py` applies
to every PR into `main` during the foundation rebuild. The gate logs when a
missing v2 receipt or an otherwise valid receipt awaiting independent review
would have blocked the PR. The nightly run on `main` compares behaviour with
the previous night's run. [#10629 tracks the receipt backfill](https://github.com/ll7/robot_sf_ll7/issues/10629).

Changes to the main suite's pinned campaign, matrix, maps, or included scenario
manifests still require premerge evidence, as do PRs into release branches.
The gate still rejects invalid receipts, including receipts for a different PR
head. The other PR contract checks still apply.

At the 0.2.0 release, re-arm the gate by changing `RECEIPT_GATE_MODE` to
`"enforcing"` in a one-line PR. The setting takes effect once it lands on
`main` because CI uses the target branch's policy. Premerge receipt enforcement
resumes automatically at `2027-01-01T00:00:00Z` even if the setting remains
`"report-only"`.

## Foundation phase before 0.1.0

The event-base validator uses `RECEIPT_PHASE = "postmerge"` for ordinary PRs
into `main`. Those PRs still need the exact-head independent MERGE verdict,
acceptance trailers, and focused checks. The daily full development run on
`main` reports changes after merge. Each PR body states `Expected behaviour effect: none` or describes the expected change, naming its planners, scenario
families, and metrics when known.

Changes to receipt or gate tooling, changes to frozen 0.0.x inputs, and PRs to
release branches still use the premerge receipt check. Set `RECEIPT_PHASE` to
`"premerge"` to restore receipt admission for ordinary PRs in scope. Release
promotion, freezing, and campaign admission still require their existing
evidence on the release commit.

For the 0.0.8 doorway release, premerge scope also covers the unversioned
inputs named by the release manifests, campaigns, and scenario matrix. These
include both campaign configurations and all three doorway maps.

The event-base receipt inventory also keeps the main release suite's pinned
campaign, scenario matrix, and listed map files in premerge scope. The gate uses
the scenario loader to resolve all direct and transitive includes of that matrix
from the event base. Changes to any of those manifests require a premerge receipt
even when the top-level matrix digest stays the same.

Premerge scope also covers the receipt validator's dependencies that resolve
planner configuration, derive command modes, load scenario rows, and classify
dependency changes.

## Default-path equivalence for additive opt-in PRs

The base-owned `ENFORCING` switch in `scripts/ci/default_path_equivalence.py`
enables this alternative to the full v2 receipt once the switch is on the PR's
base. Adoption (#10530) follows the report-only trial in #10532 and requires an
independent review of the adoption PR's exact head under the #10451 policy.
When premerge receipt admission applies, the gate accepts a valid
equivalence receipt. A refused or missing receipt leaves the gate blocked.
CI runs the validator from the PR base.

### When the mode applies

An additive PR, for example a new opt-in scenario such as #10524, may present a
*default-path equivalence* receipt instead of the full v2 receipt only when all
four conditions hold:

1. **Additive diff, by allow-list.** In the merge-base..head diff (rename
   detection off), every **added** file must be a regular file on this
   allow-list. Every other added file refuses the mode.
   - **(a) Data** with a `.yaml`, `.yml`, `.json`, `.svg`, `.csv` or `.txt`
     suffix (exact, lower case) under one of the directories that the
     repository's scenario configs and maps live in (`DATA_DIRECTORIES`):
     `configs/scenarios/`, `configs/benchmarks/`, `maps/svg_maps/`,
     `maps/successor_svg_maps/` and `maps/imported/`. The scenario `map_file`
     entries under `configs/scenarios/` and `configs/benchmarks/` resolve to
     these map directories, or to map files under `configs/scenarios/` itself.
     Condition 2 catches any data file the default path discovers.
   - **(b) Python** `.py` files under `tests/` only. The
     base name must not match any name in this list (case-insensitive):
     - names that are imported implicitly: `sitecustomize`, `usercustomize`,
       `conftest`, `__main__`;
     - stdlib and builtin modules;
     - top-level names of installed distributions;
     - any top-level module the gate's interpreter can import from `sys.path`;
     - the base's top-level entries in the repository root and `fast-pysf/`;
     - any top-level name a base Python file imports, including optional
       imports.

     A new directory under `tests/` is admitted only if its name is not on
     the list above, and an `__init__.py` file only inside such a new
     directory. `tests/` is safe because pytest runs with
     `--import-mode=importlib`, which does not put test directories on
     `sys.path`, and no default-path script runs from `tests/`.

     `scripts/validation/` is **not** admitted (round 4, J1). Every script
     there, the canonical smoke included, runs with that directory as
     `sys.path[0]`. A new module there runs whenever installed third-party
     code try-imports its name as an optional dependency (for example
     `colorama` from numba, or `xxhash` from pooch). Those names change with
     the lockfile and cannot be enumerated. A new validation script therefore
     needs the full v2 receipt, or must live under `tests/` (for example
     `tests/validation/`).

   Refused explicitly, whatever their place: `.pth` files, which run import
   lines at every interpreter start; symlinks and gitlinks; root-level files;
   new `.py` files anywhere outside `tests/`, for example under `robot_sf/` or
   `scripts/validation/`; compiled or extension modules; added Markdown.

   **Existing files** may change only in two ways. A Markdown file (`.md`) may
   be edited or deleted. A file listed in the base-owned `OPT_IN_REGISTRY_FILES`
   may gain lines, but no existing line may change or be removed. That list is
   **empty**. The qualifying doorway configs need no registry edit, and the
   sampled planner registrations also change shared executable code. Adding a
   registry requires evidence that its additions are inert on the default path
   and a separate gate-policy review. Any other edit, deletion or mode change
   is refused, also outside trigger paths.
   An example is `robot_sf/__init__.py`, which is not a trigger path but runs on
   every import of the package. Any change to the scope inventory or to a
   dependency file (`uv.lock`, `pyproject.toml`, root or `fast-pysf/`) is
   refused too.

   PR #10524's initial head `34eb5afe5` added two allowed YAML files, an
   allowed test module and a runner under `scripts/validation/`. The runner
   caused the refusal. Head `0932f5df3` moved the runner under
   `tests/validation/` and passed the equivalence replay.
   `test_pr_10524_layout_is_refused_for_its_validation_runner` and
   `test_pr_10524_layout_with_runner_under_tests_is_eligible` pin both cases.

2. **Byte-identical default-path smoke.** The *canonical default-path smoke*
   is the gate's own sweep in derive-only mode: every arm, every scenario of
   both suites (`main` and `width`), and the gate seeds 1001–1030.

   ```bash
   uv run --frozen python scripts/validation/run_empty_world_sweep.py --check-only \
     --head-sha "$SHA" --suite both --seeds $(seq 1001 1030) --output-dir "$OUT"
   ```

   It runs the same `load_campaign_config` / `load_scenarios` derivation that
   the full sweep executes, writes the derived campaign configs and the
   actor-free scenario matrices, and stops before simulating. The digest
   manifest has two kinds of entry:
   - `out:` entries hash each output, after the checkout root and the output
     root are replaced by fixed placeholders;
   - `ref:` entries hash every repository file the outputs name, followed
     transitively through referenced YAML and JSON: maps, algorithm configs,
     horizon schedules and model paths.

   The base and head manifests must be equal.
3. **Binding.** The receipt binds the merge-base SHA, the head SHA, the exact
   smoke identity, both manifests and their canonical SHA-256 aggregates
   (sorted keys, `separators=(",", ":")`).
4. **Base-owned recomputation.** The receipt is a claim, never evidence on
   its own. Once conditions 1 and 3 hold, the base-owned validator reruns the
   canonical smoke at the merge base and at the head, in clean temporary
   detached checkouts. It uses its own interpreter and locked environment,
   with only the checkout's code on `PYTHONPATH`, and gives the smoke an
   environment without credentials. Both claimed manifests must equal the
   recomputed ones. A forged but self-consistent manifest is therefore
   refused, and so is a validation with no recomputation. The smoke runs
   only after the additive check, so no edited default-path code runs.
   Both smokes share one 480 s deadline (measured: about 12–33 s together),
   which stays well below the 20-minute job limit. Any failure while proving
   equivalence, including a timeout or an output that does not parse, is a
   refusal. Setting `ENFORCING = False` restores report-only behaviour.

Any change to existing default behaviour still needs the full v2 receipt.

### Why an allow-list, and why the deny-list was dropped

The first three revisions of this mode admitted any new file and then refused
known-dangerous ones. Each independent review round found a new way for added
code to run on the default path while the smoke outputs stayed byte-identical:

| Round | Reviewed head | Finding | Vector |
| --- | --- | --- | --- |
| 1 | `8640f3c39` | F2 | a new module named `yaml` in `scripts/training/` shadows PyYAML for every `__main__` script there |
| 2 | `aff738b6b` | G1 | a sourceless `yaml` bytecode module in `scripts/validation/`, outside trigger scope, shadows PyYAML for the smoke itself |
| 3 | `2e93607b6` | H1 | a root-level `sitecustomize/` package runs in every interpreter, because `site` imports it by name |
| 4 | `1b967b7ff` | J1 | an allow-listed new module named `colorama` in `scripts/validation/` runs inside the smoke, because numba try-imports `colorama` and the smoke's directory is `sys.path[0]` |

A deny-list has to enumerate every way Python can load a file: by import name,
by suffix, by `site` hooks, by `.pth` files, by pytest discovery. Rounds 1-3 show that this enumeration stays incomplete. An allow-list inverts the
burden. A file is admitted only if its kind is known to be inert on the default
path: data the smoke digests, or a test module under `tests/` that nothing
imports by its name. Round 4 (J1) showed that a name check is still a
deny-list wherever the directory is on `sys.path`, so `scripts/validation/`
was removed from the allow-list. Admitting a new kind is a base-owned policy change that
needs its own review. The allow-list also covers changes to existing files, so
existing code outside trigger paths can no longer change silently. The cost is
that some harmless additions, such as a new helper under `robot_sf/` or a new
validation script under `scripts/validation/`, now need the full v2 receipt.
The mode exists for opt-in scenario PRs such as #10524; those stay eligible
when their runner lives under `tests/`.

Tests that pin the rules: `test_allow_list_refuses_every_other_added_file`
(H1 and siblings: `sitecustomize`, `usercustomize`, `conftest`, `.pth`,
root-level files, new packages under `robot_sf/` and `scripts/validation/`,
data outside the data directories, importable names),
`test_h1_sitecustomize_is_refused_end_to_end` (also with `ENFORCING = True`),
`test_changes_to_existing_non_markdown_files_are_refused`,
`test_j1_new_python_outside_tests_is_refused`,
`test_j1_try_imported_name_is_refused_end_to_end` (also with `ENFORCING = True`),
`test_pr_10524_layout_is_refused_for_its_validation_runner`,
`test_pr_10524_layout_with_runner_under_tests_is_eligible`, and
`test_h2_unequal_recomputed_outputs_are_refused`. The last one pins the
base-equals-head check: with that check replaced by `pass`, it is the test
that fails.

### Producing and verifying

```bash
# Author: build the PR-body block (about 21 KB) from fresh detached checkouts.
uv run python scripts/ci/default_path_equivalence.py produce \
  --base-ref origin/main --head "$PR_HEAD"
# Independent reviewer: recompute both sides and compare with the PR body.
# Run the tool from a checkout of the merge base, never from the PR head:
# scripts/ci/ is not a trigger path, so the PR could have changed the tool.
git worktree add --detach ../gate-base "$(git merge-base origin/main "$PR_HEAD")"
(cd ../gate-base && uv run python scripts/ci/default_path_equivalence.py verify \
  --base-ref origin/main --head "$PR_HEAD" --body-file pr_body.md)
```

`--scratch DIR` keeps the checkouts' smoke logs; a relative `DIR` is resolved
against the caller's working directory.

Paste the printed `<!-- behaviour-default-path-equivalence:v1 ... -->` block
into the PR body. The gate prints a `default_path_equivalence` report line when
the body mentions the marker. It shows `mode`, `state` (`absent`, `eligible` or
`refused`), `reason` on refusal, and `merge_authorized: false` because merge
admission still depends on the other checks. A change to the receipt's merge
base or head requires a new receipt.

### Justification

The full gate compares the outcomes of executing the default sweep at head and
at the release baseline. An additive PR cannot change those outcomes unless one
of two things happens:

- something the default sweep loads changes. Condition 1 forbids changes to
  existing trigger files. Condition 2 forbids changes to every file that the
  derived inputs name.
- the default path discovers a new file, through a glob, a scenario include or
  a registry. The derived inputs would then differ, and condition 2 fails.

Under those conditions the head's default execution is the base's default
execution. Re-running 21,420 episodes per side would only re-measure the same
inputs. The receipt therefore proves *default-path equivalence*, not the
correctness of the new opt-in feature. The new feature still needs its own
tests and review.

A live negative control appended one comment line to a main-suite map SVG.
The mode was refused, and the manifest diff named exactly
`ref:maps/successor_svg_maps/issue_10063_classic_station_platform_safe_spawn_v1.svg`.
An edit to the horizon schedule made the smoke itself fail, because the
schedule is digest-pinned. That also counts as a refusal.

**Known limits.** The smoke cannot see a directory scan that happens only while
an episode runs. At this base, the campaign resolves every scenario map
through an explicit `map_file`. The only default-pool directory scan reads
`robot_sf/maps/`, which is not a trigger path (#10531), so the full gate does not cover
it either. Dependency and environment identity are held equal by refusing
dependency-file changes, not by measurement. Digests establish byte identity,
not scientific truth. The smoke's reference closure also names seven
default-path inputs outside the trigger scope: six under `configs/policy_search/`
and one under `docs/context/`. An edit to one of them needs no receipt today,
although this mode now refuses it, because only Markdown may change.
Equivalence is also proved at the merge base, not at the merge result. Both are
tracked in #10545. Reopen the mode if an eligible PR is later shown to have
changed a default-path outcome.

### Burden estimate

| Path | Compute per PR | Wall time | Reviewer work |
| --- | --- | --- | --- |
| Full v2 receipt | about 353–360 allocated CPU-hours per side (#10451 measurement), plus a release baseline; scalar jobs currently hit the 24 h limit (#10323) | days | full classification and refute review |
| Default-path equivalence | two derive-only smokes, on one core | about 46 s measured for #10524 with the first `produce` (base and head together, warm `uv` cache, 0.55 GB peak RSS); about 12–13 s after the smokes moved to the gate's own interpreter | the same recomputation, which CI now runs itself, plus checking the diff is additive |

### Adoption evidence and burden (X6)

The report-only replay for #10530 checked six source heads across five PRs
with zero submitted equivalence receipts. Local receipt probes produced five
refusals and one eligible result, all in agreement with manual diff review.
The initial #10524 head added a runner beside the canonical smoke. #10506
and #10513 changed existing production policy code and added files outside
the allow-list. Merged PRs #10295 and #10278 changed existing trigger files.
These five refusals occurred before smoke recomputation. The refreshed #10524
head passed real smoke recomputation after moving the runner under `tests/`.
CI emits an equivalence line only when the body mentions the receipt marker.

A local positive control used only the two opt-in YAML additions from #10524
on `f513f2fcf`. The real derive-only smoke produced equal manifests and the
report returned `eligible`. Receipt generation took 17.5 s and validation took
13.7 s (about 0.3 and 0.2 minutes). Under concurrent test load, those steps
took 55.6 s and 38.1 s on the refreshed #10524 head. The enforcing CI entry
point, which recomputes for admission and reporting, took 1.7 minutes on the
positive control under concurrent test load. Estimate 1–2 minutes to triage
an allow-list refusal and 3–5 minutes to review an eligible receipt by
inspecting the diff, confirming its SHA binding and reading the CI result.
The replay measured compute wall time. The reviewer timings are estimates.

## Reduced paired receipt for existing opt-in code (report-only)

The reduced tier covers work such as #10551 and #10552, where an opt-in feature
edits existing runtime Python on the default path. The additive tier cannot
establish equivalence for those edits from derived inputs alone. The reduced
tier executes the default path and compares each complete raw episode, including
commands, traces, outcomes, metrics, and fallback and integrity fields.

Base policy identifies a candidate by its diff. It permits ordinary in-place
edits to existing `robot_sf/` Python files in the behaviour gate scope and
regular Markdown and inert Python test companions under `docs/` and `tests/`.
Runtime additions, deletions, mode changes, dependency and config edits, and
changes to producer or gate files are outside this tier. An independent reviewer
confirms from the exact diff that the feature is opt-in. The diff filter alone
does not establish that property.

### Acquisition and comparison

The tier uses paired back-to-back (differential) regression testing on a fixed
stratified sample of the paper grid. As in reproducible-build verification, it
compares canonicalized outputs byte for byte. It deliberately skips
tolerance-based statistical equivalence testing, such as two one-sided tests
(TOST), because any byte difference requires full v2. It also skips exhaustive
seed coverage because full v2 covers the complete seed grid.

- Freeze the latest merge base and exact PR head. Use one identical locked
  dependency environment and clean detached worktrees. On each side the
  orchestrator executes the empty-world producer file extracted from the merge
  base, importing the runtime from the checkout under test. The acquisition
  inherits no credentials from the invoking environment.
- Derive the main paper matrix from the reviewed scope and exclude the separate
  doorway-width suite. Run every one of the 14 arms at every one of the 48 cells
  with the three fixed development seeds selected by base policy. This is 2,016
  episodes per side. The default horizon, planner configuration, and trace
  recording apply.
- Before the sweep, replay the same first paper cell and three development
  seeds at one and six workers for `goal`, `prediction_planner`, and
  `predictive_mppi` on both revisions. A comparison job checks the six
  within-revision pairs. The sweep array depends on its successful exit,
  and every sweep observation binds the independently checked preflight digest.
- The collector checks the expected source, arm, worker count, and complete
  slot set. It uses the v2 real-row audit to refuse fallback, degraded, or
  incomplete execution. It compares episode bytes by SHA-256 keyed by
  arm, cell, and seed. Both sides must contain exactly the expected slot
  inventory, and each digest must match. Row ordering across workers is
  immaterial. A missing, extra, duplicate, or different row requires full v2.
- The raw row must use the existing sorted JSONL encoding. Comparison
  canonically serializes that row after removing exactly four wall-clock
  fields: `timestamps.start`, `timestamps.end`, `wall_time_sec`, and
  `timing.steps_per_second`. Other timing fields are compared, including
  simulation time. There is no tolerance, rounding, metric projection, or
  wildcard clock exclusion.

The source commit is independently bound to each run. These row fields replace
that exact source SHA with a fixed token when it occurs:
`git_hash`, `provenance.git_hash`, `result_provenance.repo_commit`,
`event_ledger.software_commit`, `algorithm_metadata.analysis_trace.git_hash`,
`algorithm_metadata.paired_effect_native_trace.source_commit`,
`algorithm_metadata.paired_effect_metric_producer.source.source_commit`, and
`algorithm_metadata.obstacle_force_law.sites.*.source_commit`. Other values
at these fields are retained. The checkout prefix is similarly canonicalized
at `selected_map_identity.path`, `runtime_input_records.*.path`,
`algorithm_metadata.planner_runtime.checkpoint_provenance.checkpoint_path`,
and `algorithm_metadata.planner_runtime.foresight_prediction.requested_checkpoint_path`.
Relative paths, map and checkpoint digests, and all other fields are compared.

### Running and reporting

Run the orchestration script from a trusted checkout. The plan selects the
base-owned producer even for a PR whose merge base predates the reduced tier.
Stage the pinned learned-planner checkpoints in both worktrees before enabling
network isolation. Resolve the model IDs referenced by the base campaign's arm
configs with the base registry's `resolve_model_path`, then provide the same
verified checkpoint bytes at the corresponding paths in the two worktrees.
Public release assets use the registry's checksum-verified model cache.

With the two exact-source worktrees prepared and the locked environment installed:

```bash
receipt_cli=(uv run --frozen python scripts/ci/run_reduced_behaviour_receipt.py
  --base-ref origin/main --head "$PR_HEAD" --output-dir "$ACQUISITION_DIR")
"${receipt_cli[@]}" plan
"${receipt_cli[@]}" submit --base-checkout "$BASE_WORKTREE" \
  --head-checkout "$HEAD_WORKTREE" --isolation-wrapper "$ISOLATION_WRAPPER"
"${receipt_cli[@]}" verify
```

The scheduler submits two arrays separated by the preflight comparison job. Each
sweep task owns one arm and either two cells for the two expensive planners or six
cells for the other arms. It requests six CPUs and applies no niceness adjustment.
The default concurrency is 16 tasks across base and head. `--partition`,
`--account`, and `--parallel-tasks` are cluster inputs. Each shard writes a
complete observation atomically and preserves its raw output and log in its own
directory. To retry a failed shard, use `run-task --stage STAGE --index INDEX`
with the same checkout arguments and acquisition directory. Retain the frozen
inputs, raw rows, and logs in independent custody.

The cluster operator supplies an isolation wrapper invoked as
`WRAPPER CHECKOUT TASK_SCRATCH COMMAND ...`. It must run the command with the
checkout, base producer file, and dependency environment read-only, allow writes
only to task scratch, and prevent access to other task outputs, credentials, the
trusted verifier, and the network. The verifier runs outside that boundary.
Local diagnostics on reviewed sources can use `run-task` directly.

`verify` reconstructs the manifest from every shard and prints a compact
`behaviour-reduced-paired:v1` body block. An independent operator can verify an
existing claim with `verify --body-file PR_BODY`, using observations from the
operator's own acquisition. The body block and raw outputs supplied by the
author carry no authority. The hosted report can validate the compact claim
against an independently published immutable owner record. That record uses
`record.json` with `schema`, the verified `manifest`, and `opt_in_reviewed: true`,
at `artifact/behaviour-reduced-<manifest digest>`. The base policy pins the
authorized owner IDs and reuses the train gate's immutable release asset
lookup. Until owner provisioning, a submitted body claim cannot become hosted
`eligible`. The no-claim `candidate` report and local verification are available
for the trial.

The base-owned `ENFORCING` switch is off under #10451. Candidate, eligible, and
refused reports have no merge authority. A separate adoption PR needs an
independent review and must configure the trusted owner before enabling the
switch. A source or acquisition-policy change invalidates both the claim and the observations. The
full v2 path remains available, and a mismatch, untrusted record, or missing
preflight still requires it if the reduced tier is eventually adopted.

### Coverage and burden

This catches deterministic changes to default execution that a derive-only
smoke cannot see, including a changed command or step in an otherwise identical
outcome. Its scope is the empty-world paper grid with a development sample.
Seed-specific effects outside the sample, pedestrian interactions, the doorway
width slice, and a result that changes only after integration require other
evidence. The independent reviewer must inspect the switch and its call sites.

A diff replay of seven PR heads on 2026-12-02 flagged two candidates, #10551
and #10552. #10524, #10506, #10513, #10295, and #10278 were outside the
reduced tier's diff scope. This is a targeted comparison cohort, so 2/7
estimates hits in that cohort only. No reduced receipt verdict follows from
the diff replay.

The campaign runs 4,032 paired episodes plus 36 preflight episodes. Scaling
the 353–360 allocated CPU-hours per full side measured in #10451 by episode
count gives roughly 66–68 allocated CPU-hours for the pair. At 96 occupied
CPU slots this is about 42 minutes before preflight, startup, and shard
imbalance. Budget about 60–75 minutes per hit after allocation and 5–10
reviewer minutes to inspect the scope, switch, source binding and verdict.
These are planning estimates. #10323 documents why a scalar estimate alone
is insufficient. The report-only trial must measure real scheduler wall
time, startup, and the expensive shard tail before adoption.

## Frozen train reports (v3, shadow only)

Train scheduling, external preflight and promotion reports are **report-only**.
They never authorize merging. The existing v2 receipt gate remains authoritative:
a v3-only body still waits for its v2 receipt, and a valid v2 receipt is not vetoed
by a missing, malformed or rejected v3 report. There is no adoption switch in the
PR body, manifest, environment or CLI. Separate independent review and adoption
must precede any future use of v3 as merge evidence.

| Reported state | Meaning |
| --- | --- |
| `admitted` | Component scheduling phase; no merge authority. |
| `WAITING_FOR_TRAIN` | Existing receipt missing; admission remains nonzero. |
| `candidate` | Candidate/train freeze is available from its independent owner. |
| `executing` | Acquisition phase reported by the caller. |
| `blocked` | Evidence or identity check failed. |
| `ready` | Full shadow validation passed; no merge authority. |

Scheduling output carries `mode: shadow` and `merge_authorized: false`.
`merge_blocked` and the process exit status still reflect the existing receipt
gate. Caller-supplied phases cannot override that result. External preflight is a
separate `preflight` report, so its verdict does not alter existing admission.

### Independent owner records

`OWNER_REPOSITORY`, `FREEZE_OWNER_IDS`, `ACQUISITION_OWNER_IDS` and
`EVIDENCE_OWNER_IDS` in the base-owned `scripts/ci/frozen_candidate.py` define
trusted authority. They ship **unconfigured**. An independent adoption owner must
select a repository controlled separately from candidate/evidence authors and
account IDs for the freeze, acquisition and independent evidence-review roles.
The worker and its envelope cannot select or grant those owners. Source review
remains a separate requirement in the existing receipt validator.

Each owner record is a `record.json` asset of a published **immutable** GitHub
release in that owner repository. The resolver checks the immutable flag, exact
tag, authorized release author and asset uploader, bounded asset size and API
SHA-256 digest against downloaded bytes. Only assets carry authority; release
notes remain editable. Immutable tags cannot be reused after deletion, so deleting
a record causes refusal rather than allowing replacement at the same identity.
See [GitHub's immutable release contract](https://docs.github.com/en/code-security/concepts/supply-chain-security/immutable-releases).
These commands read existing records; they never publish releases, tags, reviews,
artifacts or statuses. Publication and custody belong to the independent owners.

The freeze owner publishes one record **before acquisition** at deterministic tag
`artifact/behaviour-freeze-<train_id>-<candidate_sha>`:

```json
{"schema_version":"behaviour-freeze-record.v1","manifest":{"...":"complete frozen manifest"}}
```

The `behaviour-candidate.v1` manifest contains:

- `train_id`: explicit train identity, restricted to letters, digits, underscore
  and hyphen (at most 64 characters). A replacement needs a new candidate/train
  identity, new acquisition pins and new evidence acceptance.
- `candidate_sha`, `base_sha`, `candidate_tree`: exact source identities, with the
  base preserved as candidate ancestry.
- `components`: original `{pr, head_sha, reviews}` records, preserving component
  ancestry and `{head_sha, verdict: "accepted", uri}` source reviews.
- `suite_sha256`, `config_sha256`, `baseline_sha256`,
  `evaluation_policy_sha256`: canonical trusted inventory, effective resolved
  config, baseline and validator/schema/policy identities.

Canonical JSON uses sorted keys and `separators=(",", ":")`, encoded as UTF-8.
`policy_digest()` hashes the trusted validator, receipt schema and frozen policy.
The caller's local file is only a copy. `freeze` resolves the original owner
record and refuses different content for that identity, even at another output
path. Exclusive creation protects local files from accidental overwrite; it does
not establish authority or immutability.

```bash
uv run python scripts/ci/behaviour_receipt.py freeze \
  --input "$MANIFEST_INPUT" --output "$FROZEN_MANIFEST" \
  --candidate "$CANDIDATE_SHA" --expected-base "$BASE_SHA"
```

Every episode execution entry carries its existing row/source/execution identity
plus `train_id`, `manifest_sha256` and `freeze_record_id`. For each distinct
`execution_sha256`, the acquisition owner publishes the actual observed identity
at `artifact/behaviour-execution-<execution_sha256>`:

```json
{
  "schema_version":"behaviour-acquisition.v1",
  "candidate_sha":"<candidate>",
  "train_id":"<train>",
  "manifest_sha256":"<original manifest digest>",
  "freeze_record_id":"<numeric owner release ID>",
  "execution_sha256":"<actual execution identity>",
  "started_at":"<observed acquisition start in timezone-aware ISO format>"
}
```

The actual record ID is an integer. The observed start must follow publication of
the original freeze and precede publication of the acquisition record. Assembly
and promotion resolve these owner records again and compare every execution pin.
A caller-supplied hash alone cannot satisfy the acquisition-owner check. Production
acquisition must measure effective config, assets, loaded model capability and
runtime dependency identities; these read-only reports do not supply that proof.

### Evidence acceptance and assembly

Evidence acceptance binds four values: `candidate_sha`, `manifest_sha256`,
`content_sha256`, and `episode_executions_sha256`. The content digest is the full
receipt with `refute_review` removed, including all results and classifications.
The source review still passes the unchanged exact-head validator separately.
Excluding the verdict avoids a self-referential reviewed-content hash.

The independent evidence owner publishes the exact binding tuple plus
`schema_version: behaviour-evidence-acceptance.v1` and `verdict: accepted` as
`record.json` at `artifact/behaviour-verdict-<canonical binding tuple digest>`.
The resolver fetches this acceptance from the trusted owner instead of trusting
an envelope's verdict. Changing results, classifications, manifest or execution
inventory requires a new independent acceptance, even at the same source SHA.

```bash
uv run python scripts/ci/behaviour_receipt.py assemble \
  --repo ll7/robot_sf_ll7 --manifest "$FROZEN_MANIFEST" \
  --receipt "$FULL_RECEIPT" --config "$RESOLVED_CONFIG" \
  --executions "$EPISODE_IDENTITIES" --output "$EVIDENCE_JSON"
```

Assembly validates the complete existing receipt, original freeze, acquisition
records and evidence acceptance. Its external envelope is
`behaviour-candidate-evidence.v1`, with `manifest`, `receipt`, `config`,
`episode_executions`, `receipt_sha256` and `episode_executions_sha256`.
Local writes use exclusive creation; interrupted or partial files must be rejected
and replaced at a new local output path without changing the owner's record.

Publish the envelope as exactly one `evidence.json` in a same-repository immutable
Actions artifact at the candidate SHA. The shadow reference is:

```text
<!-- behaviour-change-receipt:v3
{"artifact_id": 701, "sha256": "<archive digest>", "manifest_sha256": "<original manifest digest>"}
-->
```

Shadow preflight verifies candidate-run identity, retention, metadata/archive
checksums, bounded decoded size, original freeze and independent acceptance.
The existing v2 reference remains required alongside it for merge admission.
Live producer/publisher integration and a real startup canary remain with their
existing owners; synthetic tests do not establish that those integrations exist.

### Read-only promotion check

```bash
uv run python scripts/ci/behaviour_receipt.py promotion \
  --repo ll7/robot_sf_ll7 --reference "$REFERENCE_JSON" \
  --candidate "$CANDIDATE_SHA" --expected-base "$BASE_SHA" \
  --landed "$PROPOSED_LANDED_SHA" --receipt-sha256 "$RECEIPT_SHA256" \
  --executions-sha256 "$EXECUTIONS_SHA256"
```

Promotion retains **full** receipt coverage, classifications, baseline and
native/adapter controller checks, original-freeze and acquisition checks, and
independent evidence acceptance. It reads live GitHub main and rejects a changed
base, source, tree, receipt or execution inventory. A permitted landing is the
candidate itself, a same-tree squash whose sole parent is expected main, or a
same-tree merge whose ordered parents are expected main and the candidate.
Unrelated same-tree history is rejected. The landed mapping records source
execution separately; it never transfers a verdict to a new integration candidate.

The report always has `mode: shadow` and `merge_authorized: false`. Its nonzero
result reports a failed plan without replacing the existing merge gate. The
independent promotion owner still needs serialized landing and an atomic
compare-and-swap against expected main: this read-only check cannot prevent main
from moving after its final read. Existing CI, domain, review and release gates
remain in force.

## Legacy committed transport (v2)

Behaviour PRs carry a compact `<!-- behaviour-change-receipt:v2 ... -->` JSON
header in their GitHub body. Rows and detailed classifications live in a committed
`receipts/behaviour/*.json` file, read from the event's exact PR source SHA.
The payload has `schema_version: behaviour-change-rows.v1`, `rows` and
`classifications`. It does **not** embed its enclosing commit SHA: committing a
file containing that SHA would create a circular identity requirement.

The header uses `schema_version: behaviour-change-receipt-header.v2`. It carries
`head_sha`, `scheduler` (Slurm job and source SHA), `scope_sha256`, external
`artifact` URI/SHA-256, `baseline`, `vehicle`, `exceptions`, `totals`,
`interaction_audit` and `refute_review` URI/verdict/head. `rows_artifact` gives
the committed `path` and SHA-256 of its exact bytes. `classifications` is a
compact `{count, sha256}` summary: the SHA-256 hashes the full classification
array serialized with sorted keys and `separators=(",", ":")`. Moving detailed
classifications to the payload keeps the header small even if many episodes
regress. The schema definitions for both transport objects live alongside the
full receipt schema in `scripts/ci/behaviour_receipt.schema.json`.

The gate rejects inline all-row v1 bodies, oversized bodies (GitHub's 65,536
character limit), payloads over 32 MiB, uncommitted files, symlinks, paths outside
`receipts/behaviour/`, byte-digest mismatches and inconsistent classification
summaries. It reconstructs the full receipt and applies the existing coverage,
source, baseline, execution, totals, exception and classification checks.
Changes to dirty worktree payload bytes do not replace the source Git blob.

The compact CI gate verifies the committed payload bytes, digests and policy
fields. Independent review binds the compact summaries to the raw episodes by
recomputing both sides from the retained raw artifacts. The compact gate has
no trusted raw episode input. [#10604](https://github.com/ll7/robot_sf_ll7/issues/10604)
tracks replay-based verification.

Run the sweep and real-row audit on their recorded source commit(s), then commit
the rows/classifications. Set the PR header's `head_sha` and refute review's
`head_sha` to that final PR head. Keep `scheduler.source_sha` and
`interaction_audit.source_sha` at the commits where they actually executed.
Each execution source must be an ancestor of head. Its two-tree Git diff to head
must contain only paths under `receipts/behaviour/`, with rename detection disabled
so both endpoints are checked. Any other changed path invalidates that identity,
including docs, tests and attribute-policy edits.
The refute review must cover the final head. Committing the header is unnecessary.

The repository already uses Git LFS, so `.gitattributes` routes
`receipts/behaviour/*.json` through LFS. Commit that attribute policy before the
run; changing it afterward is a non-receipt change. The loader reads the source
blob with `git cat-file blob`, resolves its LFS pointer through Git LFS, then
verifies the payload's byte digest and declared size. It never reads dirty
checkout payloads. CI requires Git LFS and access to the referenced objects;
missing objects fail closed. The 32 MiB limit applies to decoded payloads,
including LFS objects; use only receipt data rather than raw traces in these
files, and keep traces at the external artifact URI.

## Producer flow

Use `scripts/ci/make_behaviour_receipt.py` to build the committed payload and
the compact PR-body header. The default baseline is the latest published
software release, including release records whose semver appears in the release
name rather than the tag. Selection preserves publication order. Conflicting
versions, an unversioned newest publication, duplicate highest-version records,
or tied latest publications fail closed. Older unversioned dataset publications
do not displace a uniquely identified newest release. For real evidence, run
the Slurm preflight and array for each side, then merge each completed array.
Pass the merged directories to `--mode existing` to write
`receipts/behaviour/<id>.json` and print the header.

### Submit and merge the full sweep

The acquisition uses scatter/gather over a Slurm job array with an `afterok`
dependency on the preflight. Merge verifies each sealed SHA-256 manifest on a
staged copy, then publishes the merged sweep atomically with `rename`. The 31
static tasks need no workflow engine such as Snakemake or Nextflow. Failed runs
are resubmitted to a fresh directory, so the workflow skips requeue and
checkpoint/resume. The determinism preflight compares one and two workers and
skips comparison at the 40-worker production width.

On the Slurm submission machine, prepare read-only checkouts at the exact head
execution commit and the published release source. Prepare each checkout's own
frozen `.venv`, native planner dependencies and checkpoint assets before
submission. Use an immutable tooling checkout and a shared evidence directory
with room for both the original and merged sweeps. Apply any site-specific
partition or account settings through the standard Slurm submission environment.
The array uses the tooling checkout's empty-world sweep harness with each
source checkout's interpreter, runtime, and campaign inputs. The harness keeps
all width cells and omits the archived SNQI anchors, which use v1 definitions
and are incompatible with the v2 episode metrics.

For each side, run the array launcher with its exact source SHA. The legacy
single-job producer does not enable composite recording.

```bash
uv run --no-sync python scripts/ci/behaviour_receipt_array.py submit \
  --checkout "$SOURCE_CHECKOUT" --source-sha "$SOURCE_SHA" \
  --run-dir "$EVIDENCE_DIR/arrays/$SIDE"
```

Each side records its array inputs and scheduler IDs under its run directory.
The preflight compares canonical raw rows at one and two workers for every arm,
on one main scenario and every width scenario, with two development repetitions
per cell. It compares canonical raw rows after excluding the runner's
wall-clock fields `timestamps`, `wall_time_sec` and `timing`. For Guarded PPO it
compares the verified per-episode component evidence, simulation trace, outcome,
and planner decision trace, including the shield's selected evaluation and controller
diagnostics. The comparison excludes `finished_at_utc` and `total_runtime` within
each shield decision. Guarded PPO's adapter counters must account for the full
episode's decisions. For the frozen single-worker runner, the verifier checks the
increment since the previous episode in the same shard and policy configuration.
It checks episode-local counts directly for parallel workers. A runner or audit failure also blocks the
dependent array. The underlying source and checkpoint must support both suites. For
example, the published baseline has recorded width-checkpoint and worker
determinism failures in [#10323](https://github.com/ll7/robot_sf_ll7/issues/10323).

The array takes up to six tasks at a time, each with 40 CPUs, one numerical
thread per worker, and a four-hour limit. Each task covers one suite and arm
over an assigned scenario group. Main predictive MPPI is split into four
groups of 12 scenarios. The rest of the matrix uses one task per suite and arm,
for 31 tasks per side. At the pinned costs in #10323, six available allocations
give an estimated **36–45 minutes per side for the array**, with the longest
task at about 19 minutes. Doubling the conservative cost and adding ten minutes
per task gives about **2 h 25 min per side**, with the longest task at 47 minutes.
Queueing, the separate preflight, merge and artifact transfer are additional.
These estimates use 40-worker waves and the issue's measured per-episode rates,
which were sampled with eight workers.

The preflight and array enforce the same one-thread limits for OpenMP,
OpenBLAS, MKL, Torch, NumExpr, BLIS and vecLib. These limits take precedence
over thread settings inherited from the submission environment.

After Slurm accounting shows completion, merge each side into a new directory.

```bash
for side in head baseline; do
  uv run --no-sync python scripts/ci/behaviour_receipt_array.py merge \
    --run-dir "$EVIDENCE_DIR/arrays/$side" \
    --output-dir "$EVIDENCE_DIR/merged/$side"
done
HEAD_SWEEP_DIR="$EVIDENCE_DIR/merged/head"
BASELINE_SWEEP_DIR="$EVIDENCE_DIR/merged/baseline"
HEAD_JOB_ID=$(jq -er .array_job_id "$EVIDENCE_DIR/arrays/head/submission.json")
BASELINE_JOB_ID=$(jq -er .array_job_id "$EVIDENCE_DIR/arrays/baseline/submission.json")
```

Merge requires successful preflight and task accounting, exactly one sealed
artifact per task, matching file digests, exact suite/arm/scenario coverage and
auditable raw controller evidence. It publishes only a completed union and
preserves each shard's original files inside it. If accounting has not caught
up, retry merge when all task records are visible. For a failed preflight or
task, preserve the run and its logs, fix the failure, and submit to a fresh run
directory. Publish the exact merged directories in durable evidence storage
appropriate for raw campaign files. The existing producer uses the same v2
schema and digest rules. Equivalent raw evidence yields identical receipt
payload and audit digests. Each artifact digest binds the bytes of its own
sweep directory, including the shard provenance in a merged artifact.

### Acquire Guarded PPO on both sides

Use this policy from the reviewed base before acquiring receipts for #10590
and #10594. For those receipts the tooling checkout also needs #10594's frozen
width launcher. Use the same tooling pin for baseline and both heads. Start
with a fresh baseline submission and check its preflight before submitting
the heads. The array enables `adapter_impact_eval` and
`record_planner_decision_trace` for the Guarded PPO shard of each suite on each
side. Confirm `adapter_impact.requested=true` in the raw rows. Keep the
campaign manifests and both traces with the sealed shards.

The versioned scope names `guarded_ppo`, its PPO checkpoint, its shield and
the RiskDWA controller the shield can select. The raw verifier binds the
campaign's computed checkpoint hash to a successful load in each row. It
joins the proposed command, guard choice, selected command and simulator
input by step. A policy command, a safe RiskDWA substitution and a safe stop
are all choices of this planner. A fallback that replaces the planner, a
failed checkpoint load, an unsupported guard decision or a trace gap fails
the audit. The frozen writer emits safe stops as `stop_safe`. The receipt
counts them as `stop`.

The receipt binds the checkpoint, command-trace digest and component counts
on each side. It still requires every Guarded PPO slot. Keep earlier
acquisitions for diagnosis and use their original policy revision to replay
their historical results. Equality in the development recording probe only
shows that enabling the counters preserved actions in that probe. Admission
requires a complete paired acquisition and independent review of its evidence.

### Collect the receipt

One-command collection flow after both sweeps complete (no `PYTHONPATH` needed):

```bash
uv run python scripts/ci/make_behaviour_receipt.py \
  --head-sha "$FINAL_OR_EXECUTION_SHA" \
  --baseline latest \
  --receipt-id "$PR_NUMBER" \
  --mode existing \
  --head-sweep-dir "$HEAD_SWEEP_DIR" \
  --baseline-sweep-dir "$BASELINE_SWEEP_DIR" \
  --job-id "$HEAD_JOB_ID" \
  --baseline-job-id "$BASELINE_JOB_ID" \
  --head-artifact-uri https://example.org/replace-with-head-sweep \
  --baseline-artifact-uri https://example.org/replace-with-baseline-sweep \
  --audit-uri https://example.org/replace-with-real-row-audit \
  --classification-evidence-base-uri https://example.org/replace-with-classifications
```

Production receipt generation uses the full gate seed set (`1001..1030`) because
that is what the validator admits today; the producer rejects seeds outside the
wider development range (`1001..1200`) and also rejects currently unsupported
development seeds above `1030` instead of emitting a receipt the gate cannot
accept. Existing sweeps must have matching `execution_<suite>.json` source,
suite, seed, completion and row-count metadata for every consumed summary.
The audit reads the summary's linked raw campaign episode, including complete
step traces and selected controller actions, rather than inferring execution
from a written summary. Missing controller evidence fails the audit; fallback
or degraded evidence produces a failed or degraded audit. Both head and baseline
are audited, and unsuccessful audits prevent receipt emission.

Guarded PPO writes the default `not_calibrated` in
`algorithm_metadata.safety_shield_contract.calibration_status` and in
`prediction.calibration.status` within the serialized `last_decision` copies
in `algorithm_metadata.planner_runtime` and `algorithm_metadata.shield_stats`.
The audit binds those values to verified guarded PPO identity and the enclosing
`safety-shield-contract.v1` or `shield-decision.v1` schema. The same typed
contract identifies the configured fallback controller class. These fields
describe setup and calibration provenance. The audit still checks sibling
fields, actual runtime fallback and degradation, and the required command mode.
A completed trace with a `mixed` mode still fails the native/adapter receipt
check. Source identity, full paired coverage, and independent refute review
remain required for admission.

Receipt assembly decodes each linked raw campaign file once per invocation and
indexes its scenario/seed identities and compact receipt evidence. Duplicate
matches, wrong arms, summary/raw
outcome disagreements and escaping source paths retain their existing rejection
checks. The index is discarded after each load; another invocation rereads current
bytes. Keep input artifacts immutable during assembly, as with the artifact digest.

For a bounded tooling cost comparison, run
`scripts/validation/profile_receipt_loading.py --reference <pre-change-sha>
--output-dir <new-directory>`. This clones one archived trace across dev seeds
1001–1030, measures reference/current loading, checks identical serialized outputs
and preserves compressed inputs/results. It executes no simulator episodes and
emits no receipt. The [recorded cost diagnostics](../../tests/analysis/fixtures/valgate_cost_20261012/README.md)
distinguish loader timing from the incomplete MPPI acquisition profile. The full
gate's roster, seeds, horizons, controller traces, audits and independent refute
requirements are unchanged.

The artifact digest is SHA-256 of a canonical JSON mapping from every relative
sweep file path to its SHA-256 (sorted keys, `separators=(",", ":")`). Supplied
`--head-artifact-sha256` / `--baseline-artifact-sha256` values must match those
actual bytes. Preserve and publish the same files at the artifact URI.

The producer always emits `refute_review.verdict: pending_independent_review`,
including when `--refute-review-uri` supplies a candidate link. This deliberate
placeholder leaves the receipt awaiting review. When premerge enforcement
applies, the independent reviewer must fill in the final-head review URI and set
`verdict: accepted` after completing review. During report-only mode, the gate
can report a receipt with pending review only if its remaining fields, including
the review URI, pass validation.

Because the payload commit changes the PR head, the exact-head sequence is:

```bash
RUN_SOURCE=$(git rev-parse HEAD)
uv run python scripts/ci/make_behaviour_receipt.py --head-sha "$RUN_SOURCE" ... \
  > /tmp/behaviour-header.before-commit.txt
git add receipts/behaviour/<id>.json
git commit -m "ci: add behaviour receipt for PR <id>"
FINAL_HEAD=$(git rev-parse HEAD)
uv run python scripts/ci/make_behaviour_receipt.py --head-sha "$FINAL_HEAD" \
  --mode existing \
  --head-sweep-dir <completed-head-sweep> \
  --baseline-sweep-dir <completed-baseline-sweep> \
  --receipt-id <id> \
  --head-source-sha "$RUN_SOURCE" \
  --audit-source-sha "$RUN_SOURCE" \
  --refute-review-uri <candidate-review-url>
```

Paste the final `<!-- behaviour-change-receipt:v2 ... -->` block into the PR
body. Keep `scheduler.source_sha` and `interaction_audit.source_sha` at the
actual execution commits; only `head_sha` and `refute_review.head_sha` should
move to the final receipt commit.
`--head-source-sha` explicitly identifies the recorded sweep source when
`--head-sha` names its receipt-only descendant; the existing gate's ancestor
check verifies that relationship. Baseline metadata must match the published
tag source exactly and cannot use this descendant allowance.

## Scope and dependency rule

Production triggers cover planner/adapters, simulator/dynamics, maps/scenarios,
benchmark configuration and writers/metrics, algorithm/baseline/planner/robot
configs, model weights/registry, sensors, pedestrian logic, shared runtime code,
training, prediction, feature extractors (including `robot_sf/feature_extractor.py`),
`robot_sf/ped_ego/`, all `fast-pysf/` code and benchmark
runners under `scripts/`. Markdown files are exempt under every prefix, as are
docs-only changes and the owner inventory itself. Mixed planner/inventory PRs
remain in scope. The top-level extractor is imported by
`feature_extractors/config.py`. `ped_ego/unicycle_drive.py` is used by
`gym_env/unified_config.py` and `sim/simulator.py`, and pedestrian environment
state comes from `ped_ego/pedestrian_state.py`. The current checkout has no
benchmark/planner runtime imports of the additive `robot_sf/core/` facade, so it
remains exempt; revisit this decision when those consumers adopt it.

A separate base-owned `DEPENDENCY_RECEIPTS_ENABLED` rule examines `uv.lock`
and `pyproject.toml` (root and `fast-pysf/`) through the existing Dependabot policy parsers. A change to
`torch`, `stable-baselines3`, `numpy` or `gymnasium` requires a receipt; other
package bumps, comments and metadata edits stay exempt. Added/removed packages
and changed dependency-group requirements count. Comparison uses the source's
merge base, so runtime dependency updates made only on main do not taint a stale
branch. Ambiguous/malformed dependency inputs fail closed. An author ruling can
change this one constant without switching off production path triggers.

## Trusted policy and source checkout

CI keeps GitHub's default synthetic merge checkout with complete history/tags.
Existing seed-holdout and added-file guards therefore compare the combined tree
against the current base. `BEHAVIOUR_PR_HEAD_SHA` separately binds the receipt
to `github.event.pull_request.head.sha`; source and merge identities are distinct.
The published baseline resolves to the latest published software release tag,
excluding model and other artifact releases.

The workflow creates a detached worktree at the immutable event base SHA and
executes **that base's** validator, schema, owner inventory, algorithm registry
and dependency parser. It independently collects the source diff from Git rather
than trusting a head-owned changed-file list. Head policy edits cannot weaken
admission in the same PR. The head contract checker does not import receipt
policy; the base validator is a separate blocking workflow step. Before the gate
is first installed on base, CI reports it inactive and never substitutes head
policy. Gate changes take effect on subsequent PRs after landing on base.

## Owner inventory and evidence limits

The release integration inventory at
`configs/benchmarks/releases/behaviour_gate_0_1_0.json` binds 14 named arms and
51 scenario/map slots from the empty-world sweep's `main` and `width` inputs.
Scenario names identify slots, including distinct configurations sharing SVGs.
It includes arm-to-registry mappings, repository-relative map paths and
campaign/matrix/map digests. Receipts bind its canonical JSON SHA-256.

The width source selects `three_width_doorway_diagnostic_v2.yaml`, matching
`run_empty_world_sweep.py --suite width`. Its MPPI profile binds the selected
eight-output predictor to eight steps at 0.1 s, with fallback disabled in
preflight. The historical width campaign and camera-ready profile remain
unchanged; their twelve-step MPPI request cannot execute with this predictor.
This is a development diagnostic binding, not revised 0.0.8 release evidence.
The inventory-only exemption does not exempt a PR that also changes planner
configs or the sweep runner. CI still uses the event base's inventory and policy;
updating this binding does not grant a same-PR receipt waiver.

The vehicle is `differential_drive_r1m`, the current differential-drive body with
1.0 m radius. The existing 2.0 m narrow doorway remains an infeasible-by-design
exception, linked to its declaration at the integration base. Release integration
owns inventory maintenance; missing inventory blocks behaviour admission.

Each row binds its effective algorithm and command execution mode. The array
verifier and receipt gate resolve the reviewed campaign's planner config for
that scenario through the release runner's policy resolver. For example, the
bottleneck-yield arm uses the hybrid adapter on `classic_bottleneck_low` and
the ORCA adapter on `francis2023_leave_group`. The registry
supplies the effective planner's default execution mode. Plain PPO uses native
commands when its reviewed configuration specifies unicycle commands. Guarded
PPO uses composite mode under its versioned declaration.
`controller_executed` must be true and `fallback`/`degraded` false. Every new
failure/collision must be classified with evidence. No success rate is
required, and this gate does not test pedestrian interaction.

Digests establish byte identity, not scientific truth. A fabricated receipt can
be internally consistent: independent review must verify its linked job,
execution artifacts, body/config/source provenance and classifications. Review
plus the digest/binding checks remain the safeguards against receipt forgery.
Synthetic test rows prove validator behaviour only.
