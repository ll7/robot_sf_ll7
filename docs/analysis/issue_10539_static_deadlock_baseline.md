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
trial and all held-out seeds. Require exactly 30 eligible seeds and run each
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

The study has not yet run. Results will be filled in after valid episodes are
recorded and checked.
