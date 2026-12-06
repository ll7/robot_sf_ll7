# Matched effective speed ceilings

Part of #10540. This development diagnostic tests how the ranking changes when the forward
drive ceiling is 1.0 m/s for configurations that can use that ceiling. The comparison preserves
the released 0.0.8 binding for each planner, including learned weights, action scales, branch
settings and candidate grids. The study adds a separate invocation under D-024. Its evidence tier
is development diagnostic. Acquisition and rank analysis are pending.

## Manipulation check

The original selector is implicit. The explicit `common` selector uses the scenario ceiling
materialized by the reviewed #10553 helper. Both arms use the original planner bindings. The
helper's derived controller files stay in scratch. For each of the 140 binding–cell combinations,
the runner resolves scenario-specific planner overrides, verifies the same effective planner
configuration in both arms and reads each drive ceiling from the scenario loader. It refuses to
raise any lower authored drive ceiling.

| Release binding | Inner forward ceiling (m/s) | Original drive (m/s) | Common effective ceiling (m/s) | Matched disposition |
| --- | ---: | ---: | ---: | --- |
| `prediction_planner` | 1.6 | 2.0 | 1.0 | Eligible |
| `goal` | 1.0 | 2.0 | 1.0 | Eligible, already limited to target |
| `social_force` | 1.0 desired speed within 2.0 max | 2.0 | 1.0 | Eligible, already limited to target |
| `orca` | 2.0 | 2.0 | 1.0 | Eligible |
| `ppo` | 2.0 action clamp | 2.0 | 1.0 | Eligible |
| `socnav_sampling` | 2.0 | 2.0 | 1.0 | Eligible |
| `sacadrl` | 1.0 preferred speed × maximum action multiplier 1.0 | 2.0 | 1.0 | Eligible, already limited to target |
| `scenario_adaptive_hybrid_orca_v2_bottleneck_yield_v4` | 2.0 hybrid, 1.15 in the `francis2023_leave_group` ORCA switch | 2.0 | 1.0 | Eligible |
| `scenario_adaptive_hybrid_orca_v2_collision_guard_v4` | 2.0 hybrid, 1.15 in the `francis2023_leave_group` ORCA switch | 2.0 | 1.0 | Eligible |
| `hybrid_rule_v4_fast_progress_static_escape` | 2.0 | 2.0 | 1.0 | Eligible |
| `hybrid_rule_v4_fast_progress_static_escape_continuous` | 2.0 | 2.0 | 1.0 | Eligible |
| `guarded_ppo` | 2.0 PPO, 0.9 nominal Risk-DWA branch | 2.0 | 1.0 PPO, 0.9 Risk-DWA | Ineligible in all ten cells. The unchanged shield can select the lower-speed branch. |
| `predictive_mppi` | 1.5 | 2.0 | 1.0 | Eligible |
| `risk_dwa` | 1.2 max and top grid value | 2.0 | 1.0 | Eligible |

The original effective ceiling is the smaller of the original drive and the applicable inner
ceiling. Clearance, braking, obstacle avoidance, reverse, yielding, angular motion and recovery
commands retain their controller semantics. The Risk-DWA branch has a 0.9 m/s nominal forward
ceiling. Its reachability window can require a deceleration transient from a higher incoming
speed. The cap comparison concerns the steady forward envelope.

The runtime witness challenges each distinct binding and runtime algorithm with a saturating
drive request and a request at the inner ceiling. It checks the drive trajectory's plateau and
samples bounded native map-runner episodes in both arms. The Guarded PPO Risk-DWA component
receives a separate open-path request at steady speed. Rank analysis requires a verified
manipulation record from the acquisition job. The short episode traces can stay below either
ceiling because of their starting state and controller decisions.

## Frozen comparison

Use the [versioned study configuration](../../configs/benchmarks/issue_10540_equal_caps_v1.yaml).
It binds ten published cells, including both hybrid-to-ORCA switches, and the published horizon
schedule for those cells. The selection covers classic and Francis encounters with an original
outer ceiling of at least 1.0 m/s. The lower-cap Francis pedestrian-overtaking cell is outside
this design. Each binding and cell uses the same 30 development identities in both arms, for a
full design of 14 × 10 × 30 × 2 = 8,400 rows. The eligible acquisition is
13 × 10 × 30 × 2 = 7,800 rows, or 3,900 pairs. The job runs the original arm first and the common
arm second within one CPU allocation, with the same worker count, environment, checkpoint bytes,
scenario source, seed and horizon. Order effects remain possible.

Show each ineligible binding with its affected cells, original and common effective cap by
branch, and reason. Retain its row slots in the ledger and omit it from the matched rank table.
Keep incomplete or failed pairs visible in a census with their refusal reason. A missing,
duplicate, off-ledger, wrong-binding, fallback or degraded member invalidates the pair. The
census verifies the recorded arm, release binding and effective planner hash for each cell and
seed, including cells that switch to ORCA. The acquisition publishes a completion marker only
after strict census and checksum verification for both arms.
Analysis must refuse matched rank claims from a partial bundle or unequal planner support.
For eligible complete data, compute success-rate ranks over the same cells and identities,
using equal cell weighting and average ranks for ties. Report the paired success-rate change
with a 95% interval from resampling the 30 seed identities jointly across all cells,
bindings and arms. Report collisions and timeouts on the same denominators. Display already
limited bindings as such. Avoid causal claims about controller equivalence or held-out behavior.

## Execution and custody

First stage the registry-pinned checkpoints with the repository campaign checkpoint preflight.
Use the release template named in the study config and run the staging check in the same pinned
checkout the job will read. The job rechecks the verified files and the SA-CADRL bundle members.
Use the [Slurm job](../../SLURM/issue_10540_speed_caps.sbatch) with one node, 10 CPUs, 48 GiB and
a fixed 24-hour limit. Both arms run through the camera-ready campaign runner with publication
export disabled. Derive time from the issue's historical 5.6 wall seconds per episode with
10 workers. The resulting estimate for 7,800 rows is 12.13 wall hours and 121.33 core-hours.
The request allocates up to 240 core-hours. These values have distinct bases.

The durable bundle contains the cap ledger, manipulation record, execution and checkpoint
provenance, and one portable episode JSONL per binding and arm. Its map and route input records
carry parser roles and digests. Source row digests identify the bytes before projection to the
portable format. Represent undefined infinite or NaN metric values as null with their original
nonfinite category recorded. Verify the SHA-256 inventory and its digest in `COMPLETE` before
analysis. An interrupted or refused run has no admitted completion record. The orchestrator
owns submission, review and custody of the results.

Use a private durable destination for the job. The launcher retains both process streams in a
sibling file with the `.log` suffix. An acquisition refused during the arm census writes
`failure_census.json` and the cap ledger to the destination. Join the refusal entries on binding,
cell and seed to account for affected pairs. The census includes worker errors when available and
identifies any later arm that did not start. Keep these diagnostics private.
