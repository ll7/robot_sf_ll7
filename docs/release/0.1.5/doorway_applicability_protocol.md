# Doorway applicability preregistration

This development protocol addresses [#10140](https://github.com/ll7/robot_sf_ll7/issues/10140).
It asks whether the fixed SNQI v2 calibration is interpretable at each of
2.2, 2.8 and 3.6 m when the episode measurements reconcile. Preregister the
rules and inputs before dispatch. Freeze measurement adjudication while planner
identities and SNQI terms are masked. The scope is a fixed development grid.
The protocol uses the saved episode ledger and headless falsification fixtures.
A new release admission gate would preempt the independent applicability decision.

## Historical result and authority

The [2026-10-05 ruling](https://github.com/ll7/robot_sf_ll7/issues/10140#issuecomment-5990052134)
kept 0.0.8 SNQI claims out of the doorway companion and moved the prospective
study beyond that release. The later [main-only amendment](../0.0.8/main_only_scope_amendment_20261009.md)
excluded the entire failed doorway dataset from the 0.0.8 release. The
[claim-scope disclosure](../0.0.8/doorway_claim_scope.md) retains the earlier
raw-metrics-only boundary for the companion evidence.

[Slurm 21364 v0](https://wandb.ai/ll7/robot_sf/artifacts/campaign-preservation/campaign-issue9667_snqi_box3_doorway_f2_dev1004_1005_20261004/v0)
used source `66f402ba176b13e45210d0da0b2cf20fcdc0cc02`. The preserved criteria,
evaluator and `control/box3-outcome-receipt.json` record **INCONCLUSIVE** under
4(a). There were 112 unique rows and 24 contacts, including eight 2.0 m obstacle
collisions in goal, ppo, prediction_planner and sacadrl across both development
seeds. The author treated those eight as deterministic planner behaviour.
The remaining 20 control rows met `infeasible_safe_hold`. Every feasible-width
U/D count was below 7/14. These are historical observations. The new rules
apply prospectively. The preservation manifest digest is
`sha256:a64753e091ed734cd12c6bb454015fc1a0869a4933ca441593c0304c98409e17`.

## Fixed grid and pre-dispatch admission

The proposed development split is the paired seeds **4599 and 4600**, with one
row per arm, width and seed, for 112 expected rows. The separation from the
historical development pair and accepted calibration input must be verified by
identity before dispatch. Keep training, calibration and evaluation inventories
disjoint from this split. The acquisition owner must confirm eligibility and
freshness for both seeds. A conflict requires an independently reviewed revision
before dispatch. The old packet grants no seed expansion. Retain all 14 arm
identities and the differential-drive embodiment from the preserved matrix.

Use H400 and dt = 0.1 s at every width, the original single pedestrian, the
goal-zone-entry policy, wrapped-v2 observations and footprint-clearance goal
sampling. Preserve planner safety interventions. Identify the authored infeasible
control by both width 2.0 m and matrix position 0. Preserve its preflight name
exactly. Verify the four saved SVG byte pins.

| Position | Width | Scenario ID | SVG SHA-256 |
| --- | --- | --- | --- |
| 0 | 2.0 m | `francis2023_narrow_doorway` | `7538ed173d462a5107afc1a1e43b5b2e6d2bc5c9604035cdec9a551e20a8b15e` |
| 1 | 2.2 m | `francis2023_narrow_doorway_width_2p20` | `1f396dbdf772bb40b1a8b67c596366ceb4ad9b526f8bafb9cb0f4fc9c6018050` |
| 2 | 2.8 m | `francis2023_narrow_doorway_width_2p80` | `d3b38e97864e1d068f0a01a9f9e517b748807bac1d68d16ba1efc99a9ec643d7` |
| 3 | 3.6 m | `francis2023_narrow_doorway_width_3p60` | `06724b2d79fda03fd86194384a295a925e74d5765c662f6d37a6ea39e4c0d115` |

The acquisition owner must bind one source commit, the resolved campaign
config/matrix and complete 112-key inventory, all SVGs and effective scenario
parameters, planner configs and checkpoint digests, staged checkpoint receipts,
and the lockfile, installed package inventory, numerical execution context,
thread settings and seeds. Pin the episode, scoring and trace-projection code,
the goal zone, route, collision and clearance definitions, and the intervention
settings. Require opt-in collision attribution v1 and recorded raw step traces
on every prospective row. Preserve all reset and respawn observations. Report
geometry and preflight checks before reset. Refuse an unavailable arm, fallback,
degraded mode, imputation or input mismatch. This protocol requires the frozen
14-arm panel at acquisition, including checkpoint preflight for any later
execution binding. Its synthetic checks run without that binding or planner.

Use raw development rows with `release_eligible: false`. Before dispatch the
independent acquisition reviewer must check the resolved inventory, split,
preflight, historical comparability and durable custody plan. They must confirm
that the successor scoring implementation reproduces the pinned definitions
on fixed inputs. The accepted calibration A contributes these fixed inputs.

| Input | SHA-256 |
| --- | --- |
| Acquired anchors | `8d86636bcb33a27bab6ba97318516145112aaebe4a4a9713665ec2e39fbc7349` |
| Weights v2.0 | `684db941093dbd05dc87f3e59e9492494e6f2876f2d05997341a4291de033a25` |
| Family v2.0 | `6ba0e5f4c1e1d5530e4ae773e22f811e2af9ee39f975c4e42554ca167ea09942` |

Record the immutable admission receipt before seeing new outcomes. Freeze the
mapping from masked row IDs to arm/seed keys in custody. The measurement
reviewer sees the trace and the fields needed for geometry and reconciliation,
with arm identity, U/D results and diagnostic score/rank withheld. Freeze both
classification values and the field-level reasons before unmasking. The
scoring reviewer then joins by the frozen key mapping. Publish eligibility,
contact and outcome counts, including every unresolved row. Duplicate, missing,
unavailable, fallback, degraded, invalid and imputed cells stay visible against
the original grid. Thresholds, weights, anchors and denominator are fixed.

## Two values per row

Record the **reported planner outcome** from `termination_reason`. Collision
maps to `collision`, success to `goal_reached`, and `max_steps` at 400
recorded steps to `safe_hold`. All remaining cases are `other_termination`.
This value is provisional until read alongside **measurement consistency**.
A consistently recorded collision remains a collision. A setup or goal-artifact
contact also keeps its recorded collision label and gets its own attribution.
Across the two seeds, report repeated physical contacts by arm and partner
class. The measurement label alone establishes neither planner causation nor
determinism for a new encounter.

Reconcile these sources for each raw row.

| Surface | Required agreement |
| --- | --- |
| Status and stop | `status` agrees with `termination_reason` under the canonical runner mapping. `horizon` is 400 and integral `steps` are within the budget. Zero steps are allowed only for a recorded error. A safe hold requires exactly 400 steps, `max_steps` and `failure`. A `truncated` or `terminated` row remains other termination even if it is contact-free. |
| Goal and timeout | `outcome.route_complete` and `metrics.success` agree with success termination and the independently reconstructed route completion. `outcome.collision_event` agrees with collision termination. `outcome.timeout_event` is true on `max_steps` or `truncated`, false on collision, success or error. For `terminated`, retain the recorded timeout bit and reconcile it to the raw terminal step. |
| Typed ledger | Require a saved `EpisodeEventLedger.v2`. `exact_events.goal_reached`, `collision`, `timeout` and `invalid_run` must reconcile with the outcome, termination and execution validity. Invalid runs are excluded by admission. `collision_events` are empty for a contact-free outcome. A collision termination requires a typed event at the terminal step. Reconcile step, type, optional partner ID, finite event time, exact source and ledger metric provenance. Times use `(contact_step_index + 1) × dt` within 1e-9 s. |
| Counts | `metrics.ped_collision_count`, `obstacle_collision_count`, `agent_collision_count` and `total_collision_count` are nonnegative integral counts. Total equals their sum and agrees with the ledger's saved collision metric and source. Pedestrian events corroborate positive pedestrian counts. Static geometry, boundary and goal-artifact events corroborate positive obstacle counts. The single-robot grid requires zero agent collisions. The counts measure sampled or floored contacts, so compare component presence with the typed ledger and preserve their magnitudes. |
| Attribution | Require the saved `contact_provenance.v1` block and compare each contact to its saved exact event. Preserve partner type/identity, step, robot speed, attribution class, reset and respawn provenance and the ledger's causation status. Independently remeasure contact from raw per-step robot/pedestrian positions, footprint, geometry/boundary and goal-zone data and step-level reset/respawn/stop signals. Match contact multiplicity, partner type and ID, step, recomputed speed within 1e-9 m/s and attribution class under the ledger's stationary-speed rule. Separately reconstruct route completion and actual step count from the trace. Derive the projection without using saved ledger contacts, outcome bits or SNQI terms. |

Use `consistent` when all required measurements agree, `missing` when a
required field or independent evidence is absent, and `inconsistent` when
present evidence conflicts or is malformed. A known contradiction takes
precedence over a missing field. Preserve field-level reasons and the reported
outcome in both cases. Treat unresolved attribution or unavailable clearance as
incomplete evidence. Record the invalid-execution flag separately and exclude
invalid runs at admission even when the available measurements agree. A
near-miss or sampled clearance proxy alone supplies neither exact contact nor
corroboration. A consistent 2.0 m collision may
satisfy the control only when the independent evidence attributes it to
physical contact during a valid run. Preserve planner interventions, setup
and goal-artifact classes for review.

The [headless synthetic controls](../../../tests/validation/test_issue_10140_doorway_applicability.py)
exercise the reconciliation contract using a producer-shaped ledger and an
independent, hand-specified trace projection. They must keep a matching
collision and safe hold distinct, detect contradictory fields and missing
evidence, and classify early or non-horizon stops outside safe hold. The
fixtures validate measurement logic. Simulator behaviour, raw trace projection,
custody and scientific applicability require their own evidence. The existing
[release acceptance tests](../../../tests/benchmark/test_doorway_release_acceptance.py)
continue to cover fixed width and horizon admission.

## Per-seed scoring and decision

Compute diagnostic terms only after classification freeze. Retain rows,
unscored metrics, raw and normalized terms, weights, weighted penalties,
denominators and reasons. Use the fixed spec with each arm's expected algorithm.
Retain finite, unit-labelled raw F/J/K and force provenance, including explicit
reasons for any genuine zero-force rows. Keep collision outcomes and contact
classes visible alongside score diagnostics.

- For each feasible width and each of the two seeds, report all 14 arm positions
  and a U count for each of T, N, F, J and K. Count an arm exactly when its
  normalized term equals float64 `1.0`.
- Report a D count for each of C, T, N, F, J and K on the same positions. Compute
  `p[c] = float64(weight[c]) × float64(term[c])`. Sum the float64 penalties
  left to right in C, T, N, F, J, K order. Count an arm when
  `float64(p[c] / total) > float64(0.5)`. Exclude the success reward S.
  Zero total makes all D indicators false only when every penalty is zero.
  Negative, nonfinite or otherwise invalid contributions give missing scoring
  evidence. Apply thresholds before any display rounding.
- The denominator for every width/seed/component is the 14 expected arms.
  Display the number measured out of 14 and mark incomplete U/D cells as
  provisional. A material count is at least 7 of 14. Never substitute the
  observed subset as denominator or pool across seeds. Publish the separate
  28-row control table by arm and seed, plus the outcome and attribution counts
  for each feasible width and seed.

For each feasible width apply the first matching rule.

1. **INCONCLUSIVE, measurement conflict.** Any known measurement inconsistency
   at that width or its shared 2.0 m control blocks interpretation even when
   other evidence is missing.
2. **INCONCLUSIVE, observed outcome.** Any adjudicated contact at that feasible
   width retains the earlier contact veto. In the 2.0 m control, a consistent
   safe hold or a consistent, independently attributed physical collision
   during a valid run satisfies the control. Any other consistently recorded
   control outcome fails it. A collision meeting the control remains visible
   and never triggers the measurement-conflict rule by itself.
3. **PARTIAL, incomplete evidence.** Any gap in the 112-row expected inventory,
   valid execution, independent trace, attribution, scoring or custody blocks
   a PASS. Missing data take precedence over threshold comparisons.
4. **INCONCLUSIVE, seed-sensitive threshold.** At that width, for any single U
   or D component, exactly one seed reaches 7/14. This takes precedence over
   a both-seeds threshold on another component at the same width.
5. **PARTIAL, material clipping or dominance.** At that width, both seeds reach
   7/14 for any single U or D component.
6. **PASS, eligible for scientific review.** Every U and D count is below
   7/14 for both seeds at that width, with complete admissible evidence and the
   shared control satisfied.

Report a width verdict table and one slice verdict. Any INCONCLUSIVE width
makes the slice INCONCLUSIVE. Otherwise any PARTIAL width makes the slice
PARTIAL. Three PASS verdicts make the slice eligible for independent review.
A PASS supports only the preregistered width and development grid. Independent
cold readback must verify the hashes, raw custody and regeneration of the
classifications and U/D tables. An independent scientific reviewer must decide
applicability by width before any scope reopening. The release owner controls
any subsequent admission decision. No acquisition, recalibration or release
admission is authorized by this protocol.
