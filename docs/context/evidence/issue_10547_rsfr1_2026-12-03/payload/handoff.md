<!-- AI-GENERATED NEEDS-REVIEW -->

# Paired crowd-speed comparison on the frozen 0.0.8 plant

Diagnostic evidence for [#10547](https://github.com/ll7/robot_sf_ll7/issues/10547).
The paired acquisition compared the inherited 0.65 m/s crowd behavior with the opt-in
1.3 m/s inherited target and speed cap. The campaign held spawn velocities, scripted pedestrians,
checkpoints, cell weights, authored horizons, and the respawn exclusion buffer fixed. These results
apply to the simulated plant. Release or paper use requires a separate author decision.

## Design and verification

Each planner contributed 1,440 matched pairs across 48 cells and 30 evaluation identities. The
complete grid comprises 14 planner configurations, 20,160 pairs and 40,320 episodes. The baseline
and treatment ran together in each single-node Slurm task with Python 3.13.14 and 40 CPUs per task.
The verifier recorded 13 shards on AMD EPYC 9354P and two on Intel Xeon Silver 4310. Its hardware
summary is at shard-count level. The verifier reported all 15 shards, a clean and complete grid,
and an empty quality-flag list. Ordinary simulated failures contribute to the outcomes.

The [preregistration](PREREGISTRATION.md) defines collision-free route completion (`route_complete`
and no `collision_event`) as primary. Collision and timeout are descriptive secondary endpoints.
Contrasts are treatment minus baseline with equal cell weights. Uncertainty uses 10,000 whole-identity
paired bootstrap resamples. The primary decisions use Bonferroni intervals across 14 planners with
family alpha 0.05, an absolute difference of at least five percentage points, and interval exclusion
of zero. [Effects](effects.json) preserves the exact rates, differences, marginal 95% intervals and
primary adjusted intervals for all 14 planners. [Verification](verification.json) carries the exact
per-planner denominators, hardware counts, arm outcome totals and quality summary.

## Material decreases under the registered rule

Eight planners met the rule for a decrease. Zero met it for an increase. Rates and intervals below
are rounded for display.

| Planner | Baseline | Treatment | Difference | Adjusted interval |
| --- | ---: | ---: | ---: | ---: |
| `goal` | 44.24% | 38.82% | -5.42 pp | [-8.62, -1.81] pp |
| `hybrid_rule_v4_fast_progress_static_escape` | 84.58% | 78.40% | -6.18 pp | [-7.92, -4.24] pp |
| `hybrid_rule_v4_fast_progress_static_escape_continuous` | 87.22% | 78.82% | -8.40 pp | [-10.50, -5.97] pp |
| `orca` | 90.69% | 83.96% | -6.74 pp | [-9.52, -4.10] pp |
| `scenario_adaptive_hybrid_orca_v2_bottleneck_yield_v4` | 86.32% | 79.44% | -6.88 pp | [-8.62, -4.93] pp |
| `scenario_adaptive_hybrid_orca_v2_collision_guard_v4` | 86.32% | 79.44% | -6.88 pp | [-8.62, -4.93] pp |
| `social_force` | 65.69% | 59.24% | -6.46 pp | [-9.39, -3.47] pp |
| `socnav_sampling` | 90.42% | 78.54% | -11.87 pp | [-14.79, -9.24] pp |

## Rows for author decision

Six rows carry `refer_to_author` in the preserved effects. Guarded PPO, PPO and risk DWA fell below
the materiality threshold despite adjusted intervals below zero. The adjusted intervals for the
prediction planner, predictive MPPI and SACADRL included zero. These rows remain open for the author.

| Planner | Baseline | Treatment | Difference | Adjusted interval |
| --- | ---: | ---: | ---: | ---: |
| `guarded_ppo` | 65.14% | 61.25% | -3.89 pp | [-7.30, -0.89] pp |
| `ppo` | 63.33% | 58.61% | -4.72 pp | [-7.71, -1.67] pp |
| `prediction_planner` | 43.26% | 43.33% | +0.07 pp | [-2.08, +2.08] pp |
| `predictive_mppi` | 62.50% | 61.25% | -1.25 pp | [-4.73, +2.29] pp |
| `risk_dwa` | 81.74% | 77.01% | -4.72 pp | [-7.15, -2.36] pp |
| `sacadrl` | 30.97% | 30.76% | -0.21 pp | [-3.47, +3.06] pp |

## Provenance and custody

The [campaign manifest](campaign.json) records the release commit, exact repaired producer
manifest digest, frozen configuration and checkpoint bindings, paired denominator and verifier
result. Its launch receipts bind the [owner exception](https://github.com/ll7/robot_sf_ll7/issues/10547#issuecomment-7351256826)
and the recorded pre-launch GO. The manifest also records the version, digest and checksum
inventory for the private W&B artifact.

Independent readback matched the exact W&B version and metadata, the `SHA256SUMS` digest and every
non-episode member of the preserved artifact, including the three byte-identical public summaries.
The bulk episode stream stays in private custody. Its SHA-256 is recorded from the checked
inventory. The original acquisition and custody verification supply the episode evidence for this
handoff.
