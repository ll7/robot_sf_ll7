# Static-constriction baseline replication

Refs #10539; earlier co-design trial: #4205.

## Scope and pre-run definition

This diagnostic study repeats the earlier trial's frozen PPO baseline on its three
named static-constriction scenarios: `classic_bottleneck_low`,
`classic_head_on_corridor_low`, and `narrow_passage`. Issue #10539 does not name
the three failure cells or a planner; these are the cells and baseline named by
the earlier trial. Their selection does not establish that they were the
originally failing cells. The historical failure source's geometry buckets do
not by themselves establish a trace-verified failure mechanism.

Use the baseline arm in
`configs/research/issue_4205_static_constriction_codesign_loop_v1.yaml`, with
its original scenario matrix and algorithm configuration. The published model
must match its registry digest and the algorithm configuration must match the
co-design contract. No wrapper or CBF hardening is enabled. Report any inability
to establish identity with the earlier run's private checkpoint separately.

Use every member of the author-approved `DEV_SEEDS` band in
`robot_sf/benchmark/seed_bands.py`, after excluding all seeds in the earlier
trial. The runtime seed guard rejects any held-out overlap before execution.
Require exactly 30 eligible seeds and run each
scenario once per eligible seed. The seed values are not written to public
study artifacts. This gives 30 episodes per scenario and 90 overall; the pooled
rate is descriptive because scenarios share seeds.

For this study, an episode has a **deadlock** when the robot's actual planar
speed remains strictly below 0.05 m/s for at least 5.0 consecutive simulated
seconds during the episode. Speed is measured from the recorded simulation
step trace, not from an intended command. This is a low-speed operational
indicator: it can include pedestrian waiting, contact, or other stalls and is
not by itself proof that static geometry caused the stall. Missing, incomplete,
fallback, or degraded traces are not non-deadlocks and must be excluded with
explicit accounting. The outcome definition differs from other deadlock
metrics and is not directly comparable to their counts.

For each cell report deadlocked episodes, valid episodes, their proportion, and
the two-sided Wilson 95% confidence interval. Also report invalid or missing
episodes. No mitigation or planner superiority conclusion follows from this
baseline-only study.

The earlier trial's packet reported zero deadlocks in nine baseline episodes;
its campaign summarizer converts missing `deadlock_count` values to zero, so
that published aggregate alone does not prove that the field was observed. The
underlying episode records would be needed to remove that caveat.

## Results

The speed-defined criterion occurred in **1 of 90 valid episodes** (1.1%) on
the earlier trial's three scenarios. All 90 planned episodes completed; none
was excluded for invalid, unavailable, fallback, or degraded execution.

| Scenario | Valid episodes | Speed-defined deadlocks | Rate | Wilson 95% interval | Collision episodes |
| --- | ---: | ---: | ---: | ---: | ---: |
| `classic_bottleneck_low` | 30 | 0 | 0.0% | 0.0–11.4% | 30 |
| `classic_head_on_corridor_low` | 30 | 1 | 3.3% | 0.6–16.7% | 8 |
| `narrow_passage` | 30 | 0 | 0.0% | 0.0–11.4% | 29 |

The single flagged robot remained slow for 10.4 seconds, then reached its goal
without collision. Two pedestrians were present; their closest recorded surface
clearance during that interval was approximately 6.0 m. The existing
route-progress deadlock metric was false for the episode. The speed rule thus
found a temporary stall, but this evidence does **not** establish reproduction
of a persistent static-obstacle deadlock or identify its cause. The other
scenario-specific intervals are compatible with nonzero rates. Wilson intervals
use a binomial model for each fixed development set; the 90-case aggregate is
only descriptive because the same seeds are reused across scenarios.

The first two scenarios used a 500-step horizon and `narrow_passage` used a
320-step horizon, all at 0.1 s per step. There were 67 collision terminations;
10 `classic_bottleneck_low` episodes ended before five simulated seconds had
elapsed, so they could not have met the full slow-window criterion. Collisions
remain in the denominators rather than being silently discarded.

The execution source was
`09d6fd48fe22b5a0d9390b2245f28554ed2f3b02`. The registry digests of the PPO and
prediction checkpoints and the earlier trial's algorithm-configuration hash
matched before execution. The public record identifies the earlier trial's
model but does not expose that run's private checkpoint digest, so exact byte
identity with the earlier run was not independently established. The run
manifest, per-episode speed series, accounting, and SHA-256 checksums preserve
the observed diagnostic evidence separately from the released benchmark.

An independent pass recomputed classifications from the raw step velocities,
checked the selected development band against the earlier trial and held-out
sets, verified runtime and spawn status, and reproduced each Wilson interval.
All exported checksums verified. The SHA-256 digest of the exported checksum
list is `9552ba60e37b3c645869cbed995233624ac81ebae30769738c2cac82cef160b6`.
The same 90 cases were acquired earlier and repeated after the logging,
seed-guard, and type-check refinements; terminal outcomes and recorded speed
series matched exactly. These repeats use the same cases and are not counted as additional
independent observations.
This study leaves the issue's hardening leg and the identification of the
original failure-expressing cells open.
