# Preregistration for the 0.0.8 crowd-speed sensitivity study

For each of the 14 frozen planner configurations, evaluate all 48 release cells at all 30 frozen evaluation identities. A pair uses the same planner, cell, evaluation identity, checkpoints, and authored horizon. Both arms run in the same single-node Slurm task with the same Python 3.13.14 locked environment. The baseline uses the inherited 0.65 m/s crowd behavior with the opt-in absent. The treatment sets the inherited crowd target and hard cap to 1.3 m/s. Spawn velocities, scripted pedestrians, and the original route-respawn exclusion buffer retain their frozen settings. The archived release is used for runtime sizing. Inference uses the fresh paired rows.

## Endpoints and estimand

The primary endpoint is binary collision-free route completion (`outcome.route_complete` and no `outcome.collision_event`). The two secondary endpoints are binary collision and timeout, using `outcome.collision_event` and `outcome.timeout_event`. Report each arm's rate and the paired treatment-minus-baseline rate difference for each planner and endpoint, in proportions. Compute an equal-weight mean across all 48 cells within each evaluation identity and then average the 30 paired seed-block differences. Planner ordering by arm-level primary rate is descriptive. The registration covers no pairwise rank inference.

## Intervals and decisions

Draw 10,000 bootstrap samples, each containing 30 evaluation identities sampled with replacement. Keep each sampled identity's full vector of cells, arms, planners and endpoints together. Use the same draws for all contrasts with NumPy PCG64 initialized to 0 as an analysis RNG constant. Report the two-sided 95% percentile interval for each contrast using linear quantile interpolation. For the 14 primary contrasts, use the Bonferroni-adjusted percentile interval with tails at `0.05/(2×14)` and `1−0.05/(2×14)` for decisions. Secondary results are descriptive with marginal intervals.

Call a planner's primary effect a material simulated increase or decrease only when the absolute point difference is at least 5 percentage points and the adjusted interval excludes zero. Refer any smaller, null or inconclusive result to the author. Changing the endpoint, threshold, simulation identities or decision rule would require a new registration. A null result does not establish equivalence.

## Integrity and scope

Missing or duplicate rows, invalid outcomes, source or receipt mismatches, failed execution, runtime fallback or degradation, and non-empty integrity contradictions block inference for the registered grid. There are no outcome-based exclusions or imputations. Ordinary simulated collisions and timeouts are retained. The analysis runs only after a complete, clean evaluation merge. Development rows are rehearsal evidence.

This study concerns sensitivity on the simulated 0.0.8 plant, including the inherited respawn exclusion buffer. Paper or release admission remains a separate decision. The manifest binds this registration, the analysis implementation and verifier. Record the final package checksum digest and UTC timestamp privately before evaluation.
