# Scenario matrix 0.2.0

Issue: [#10673](https://github.com/ll7/robot_sf_ll7/issues/10673). Matrix:
`configs/scenarios/classic_interactions_francis2023_release_v0_2_0.yaml`. Campaign:
`configs/benchmarks/paper_experiment_matrix_v2_h600_s30_benchmark_data_v0_2_0.yaml`.

The 0.2.0 matrix includes the published 0.0.8 matrix unchanged and adds its corrections on
top. A scenario in this file is called a *cell*: one map with its robot route and its
pedestrians. The 0.0.8 files keep their bytes, so 0.0.8 rows can still be reproduced.

## Role checks: analysis fixed before the runs

Written on 2026-12-07 before the first role-check episode. The runner is
`scripts/validation/run_issue_10673_matrix_checks.py`.

- **Planners and seeds.** `goal` (no planner config, as in the campaign) and `orca`
  (`configs/algos/orca_release_v0_0_8.yaml`, as in the campaign). Role checks use the 30
  development seeds 1001-1030; the smoke over all cells uses 1001-1005.
- **Scripted pedestrian.** A pedestrian authored in the scenario with a fixed goal or
  trajectory. Crowd pedestrians on routes and role-driven pedestrians (follow, lead,
  accompany, join, wait) are not scored.
- **Encounter.** At some step before the episode ends, the surface distance between the robot
  and a scripted pedestrian is at most 1.0 m (trace field `surface_clearance_m`).
- **Stuck pedestrian.** A scripted pedestrian whose centre moves less than 0.10 m within a
  5.0 s window while its last target is more than 0.5 m away, outside its authored start
  delay and waits, and while the robot is more than 1.5 m (surface) away, so the route is
  free.
- **Moved pedestrian.** A scripted pedestrian whose reset position differs from its authored
  start by more than 1 mm.

A cell keeps its place only if **both** planners pass all of the following over the 30
seeds:

| Rule | Applies to | Pass |
| --- | --- | --- |
| R0 | every role-checked cell | no moved and no stuck scripted pedestrian in 30/30 seeds |
| R1 | pillar centred, pillar offset, 135° crossing | encounter in at least 27/30 seeds |
| R1b | `classic_bottleneck_low` | encounter in 30/30 seeds (acceptance of #10643) |
| R2a | pillar centred | the robot reaches the decision point in front of the pillar (centre at x >= 12.6 m: pillar face 14.6 m minus the 1.0 m robot radius minus 1.0 m) in 30/30 seeds; the side is reported, not scored |
| R2b | pillar offset | whenever h1 passes the pillar (x = 15 m), it passes on the narrow side (y > 6.6 m); whenever the robot passes it, the robot is on the wide side (y < 5.8 m) |

Amendment, made before the first run on seeds 1001-1030: tuning runs on the separate
seeds 1031-1035 showed that the first R2a threshold (x >= 13.6 m) meant "touching the
pillar", not "at the pillar". It now reads x >= 12.6 m. The cell timing was tuned on those
seeds only; the role check uses 1001-1030. One earlier probe ran seed 1001 on the first
draft of the centred-pillar cell, before any tuning.

**Which simulator decides.** The tuning showed that the cells behave very differently on
today's main simulator (pedestrians walk about 0.7 m/s with a 0.4 m radius, robot radius
1.0 m, legacy wall force) and on the 0.2.0 simulator the campaign will run (pedestrian
radius 0.28 m at 1.3 m/s and the Moussaïd 2009 wall force from #10661, robot radius
0.45 m from #10676). On main, a walker stalls before the 2.4 m gap of the offset-pillar
cell, which is the wall-force weakness #10661 removes. The keep-or-drop decision therefore
uses a scratch integration of this branch with #10661 and #10676 and the wall selector
`obstacle_force_law: moussaid_2009_nearest_v1`. The same rules on main are reported
beside it.

A cell that fails is dropped from the matrix and listed below with the failing rule. The
smoke over all cells reports, per cell and planner, stuck and moved pedestrians and the
encounter count; it decides nothing by itself.
