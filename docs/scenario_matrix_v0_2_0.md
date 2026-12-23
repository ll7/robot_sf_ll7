# Scenario matrix 0.2.0

Issue: [#10673](https://github.com/ll7/robot_sf_ll7/issues/10673). Matrix:
`configs/scenarios/classic_interactions_francis2023_release_v0_2_0.yaml`. Campaign:
`configs/benchmarks/paper_experiment_matrix_v2_h600_s30_benchmark_data_v0_2_0.yaml`.

The 0.2.0 matrix includes the published 0.0.8 matrix and adds its corrections on
top. A scenario in this file is called a *cell*: one map with its robot route and its
pedestrians. Most 0.0.8 scenario files keep their bytes. The single-scenario files of
`francis2023_join_group` and `francis2023_leave_group` changed after 0.0.8: since #10216 they
name the starting group (`initial_group_id`), and the joining walker has a join radius
(`join_radius_m`). The changes table below lists both.

## Role checks: analysis fixed before the runs

Written on 2026-12-07 before the first role-check episode. The runner is
`scripts/validation/run_issue_10673_matrix_checks.py`.

- **Planners and seeds.** `goal` (no planner config, as in the campaign) and `orca`
  (`configs/algos/orca_release_v0_0_8.yaml`, as in the campaign). Role checks use the 30
  development seeds 1001-1030; the smoke over all cells uses 1001-1005.
  Update of 2026-12-22: the runner and the campaign now name
  `configs/algos/orca_release_v0_2_0.yaml`. The resolved ORCA settings are the same.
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
| R1b | historical `classic_bottleneck_low` counter-flow draft | encounter in 30/30 seeds (original acceptance of #10643) |
| R2a | pillar centred | the robot reaches the decision point in front of the pillar (centre at x >= 12.6 m: pillar face 14.6 m minus the 1.0 m robot radius minus 1.0 m) in 30/30 seeds; the side is reported, not scored |
| R2b | pillar offset | whenever h1 passes the pillar (x = 15 m), it passes on the narrow side (y > 6.6 m); whenever the robot passes it, the robot is on the wide side (y < 5.8 m) |

Amendment, made before the first run on seeds 1001-1030: tuning runs on the separate
seeds 1031-1035 showed that the first R2a threshold (x >= 13.6 m) meant "touching the
pillar", not "at the pillar". It now reads x >= 12.6 m. The cell timing was tuned on those
seeds only; the role check uses 1001-1030. One earlier probe ran seed 1001 on the first
draft of the centred-pillar cell, before any tuning.

**Which simulator decides.** The tuning showed that the cells behave very differently on
the pre-#10661 baseline (pedestrians walk about 0.7 m/s with a 0.4 m radius, robot radius
1.0 m, legacy wall force) and on the 0.2.0 rehearsal simulator (pedestrian
radius 0.28 m at 1.3 m/s and the Moussaïd 2009 wall force from #10661, robot radius
0.45 m from #10676). On the baseline, a walker stalls before the 2.4 m gap of the offset-pillar
cell, which is the wall-force weakness #10661 removes. The keep-or-drop decision therefore
uses a scratch integration of this branch with #10661 and #10676 and the wall selector
`obstacle_force_law: moussaid_2009_nearest_v1`. The release matrix selects that wall law
following the landing of #10661.

A cell that fails is dropped from the matrix and listed below with the failing rule. The
smoke over all cells reports, per cell and planner, stuck and moved pedestrians and the
encounter count; it decides nothing by itself.

## Role-check results (seeds 1001-1030)

Decision simulator: scratch integration of this branch with #10661 (head `68cc51b17`) and
#10676 (head `5f8e0ccca`), wall selector `moussaid_2009_nearest_v1`. Encounters are
counted per planner out of 30 episodes; R0 counts episodes with a stuck or moved
pedestrian.

The low bottleneck entries in these role-check tables describe the historical counter-flow draft.

| Cell | Planner | Encounters | Stuck / moved (R0) | Cell rule | Decision |
| --- | --- | --- | --- | --- | --- |
| `classic_bottleneck_low` | goal | 30/30 | 0 / 0 | R1b met | keep |
| | orca | 30/30 | 0 / 0 | R1b met | |
| `corridor_8m_pillar_offset_1p2m__oncoming_3` | goal | 30/30 | 0 / 0 | R2b met (h1 on the narrow side in 30/30, robot on the wide side) | keep |
| | orca | 30/30 | 0 / 0 | R2b met (30/30) | |
| `plaza_28m__crossing_stream_4__angle_135` | goal | 30/30 | 0 / 0 | R1 met | keep |
| | orca | 30/30 | 0 / 0 | R1 met | |
| `corridor_8m_pillar_center__oncoming_3` | goal | 30/30 | 0 / 0 | R2a met | **drop** |
| | orca | **24/30** | 0 / 0 | R2a met; sides 22 lower / 8 upper | R1 fails (needs 27/30) |

The centred-pillar cell is kept, unchanged, in
`configs/scenarios/sets/issue_10673_pillar_center_dropped_v1.yaml` for the extension suite.

The same rules on the pre-#10661 baseline simulator (diagnostic):

| Cell | goal encounters | orca encounters | Stuck episodes |
| --- | --- | --- | --- |
| `classic_bottleneck_low` | 25/30 | 30/30 | 0 |
| `corridor_8m_pillar_offset_1p2m__oncoming_3` | 30/30 | 30/30 | orca 23/30 (h1 stalls at x = 17.5 m before the 2.4 m gap) |
| `plaza_28m__crossing_stream_4__angle_135` | 30/30 | 30/30 | 0 |
| `corridor_8m_pillar_center__oncoming_3` | 0/30 | 30/30 | 0 |

Re-run the offset-pillar role check on the final campaign configuration before the campaign.

## Bottleneck empty control

The [maintainer decision](https://github.com/ll7/robot_sf_ll7/pull/10689#issuecomment-7492775941)
restores the marker-free low bottleneck map with zero pedestrian density. This keeps the geometry
available as an empty control alongside the one- and three-pedestrian interaction cells.

Diagnostic smoke on this PR head's simulator, seed 1001. Each planner ran one episode per cell.

| Cell | Role | Pedestrians | Goal termination / encounter | ORCA termination / encounter |
| --- | --- | ---: | --- | --- |
| `classic_bottleneck_low` | empty control | 0 | success / n/a | success / n/a |
| `classic_bottleneck_medium` | interaction | 1 | collision / yes | success / yes |
| `classic_bottleneck_high` | interaction | 3 | collision / yes | collision / yes |

For each planner the two interaction cells contributed two encounters in two episodes and no stuck
pedestrians. For pooled rates, sum `interaction_encounters` or `interaction_stuck_episodes`
and divide by the sum of `interaction_episodes` from the runner's `--summarize` output. Empty
controls contribute zero to those counts and remain visible in the per-cell termination totals.

## Width-scaled confinement cells

Use the seven cells with the `_scaled_v1` suffix to study constrained passage. The inherited
cells keep their map and scenario settings for comparisons with the 0.0.8 plant. The *free*
width is the opening minus the robot diameter. The *joint* width also subtracts one
pedestrian diameter. The scaled openings preserve the 0.0.8 joint width with the 0.2.0
diameters of 0.90 m for the robot and 0.56 m for a pedestrian.
[#10722](https://github.com/ll7/robot_sf_ll7/issues/10722)

| Inherited passage | Opening (m) | Inherited free / joint at 0.0.8 sizes (m) | Inherited free / joint at 0.2.0 sizes (m) | Scaled opening (m) |
| --- | ---: | ---: | ---: | ---: |
| `classic_doorway_{low,medium,high}` | 3.30 | 1.30 / 0.50 | 2.40 / 1.84 | 1.96 |
| `classic_bottleneck_{low,medium,high}` (neck) | 4.31 | 2.31 / 1.51 | 3.41 / 2.85 | 2.97 |
| `francis2023_narrow_hallway` | 4.00 | 2.00 / 1.20 | 3.10 / 2.54 | 2.66 |
| `classic_realworld_double_bottleneck_high` (west / east neck) | 4.00 / 5.00 | 2.00 / 1.20 and 3.00 / 2.20 | 3.10 / 2.54 and 4.10 / 3.54 | — |
| `francis2023_{entering,exiting}_room` | 4.00 | 2.00 / 1.20 | 3.10 / 2.54 | — |
| `francis2023_{entering,exiting}_elevator` | 4.80 | 2.80 / 2.00 | 3.90 / 3.34 | — |

In each scaled cell the lead pedestrian walks toward the robot, waits to one side of the
opening, then continues. The scaled doorway bands have one, two or three walkers. The scaled
low and medium bottlenecks each have one walker with a different starting point and wait
location. The high bottleneck has three. The hallway has one. The original low bottleneck
remains the empty control, and `francis2023_narrow_doorway` remains the impassable probe.

Run the role check with the main campaign settings using development seeds 1001–1200.
Reuse R0 and the R1 encounter threshold of 90% for Goal and ORCA. Check that the robot
passes the waiting lead pedestrian inside the passage, reaches its goal without contact,
and the pedestrian resumes walking. Confirm progress for all walkers through the passage.
Each seed needs a successful passage with at least one of the two planners. Report
failures as planner outcomes as well as counting the successful passages.

## Changes against 0.0.8

| Cell | Change | Source |
| --- | --- | --- |
| `classic_doorway_low`, `classic_doorway_medium`, `classic_doorway_high` | The doorway map requires each pedestrian spawn to have a clear straight leg to its first waypoint. The route label ends in `_clear_spawn_leg` to select this sampling rule. | #10805 |
| `classic_t_intersection_low`, `classic_t_intersection_medium` | Both routes use the coordinates shown in the drawing. The entire robot goal zone clears the wall margin at all four radii. | #10805 |
| `classic_realworld_double_bottleneck_high` | Pedestrian lanes moved into the openings, as in the 0.1.0 authoring file (0.0.8 walked them along y = 9.0 to 10.5 into the posts), with its route crowd at density 0.08. Re-authored here: lanes at y = 13.70 / 14.46 and 15.54 / 16.30, 0.76 m apart (0.56 m body plus 0.20 m) and 0.70 m inside the post corners; waypoints at both mouths of each opening, because walkers pushed off the 0.1.0 lanes pinned on a post face in a pedestrian-only run; l-lane starts moved 3.0-3.5 m forward, at least 3.5 m from the robot spawn zone. | GOALLOS, SPAWNAUDIT, #10673 |
| `classic_station_platform_medium` | p3 waits at (60, 5.5) instead of inside the stair block at (60, 8.0); horizon 650 -> 850 steps. | 0.1.0 authoring (`90c4052b6`); horizon rule |
| `classic_realworld_double_bottleneck_high` | The four eastbound walkers continue past the robot goal. The westbound source starts at x = 57.25 m. Moving the western anchors forward offsets the detour around the goal. Each route remains 46 m long. | #10849 |
| `classic_station_platform_medium` | After the stair wait, p1 leaves the arrival path for a side bay. | #10849 |
| `francis2023_pedestrian_obstruction`, `francis2023_robot_overtaking` | The slow walker turns aside after the shared approach. | #10849 |
| `francis2023_entering_elevator`, `francis2023_exiting_elevator` | The passenger in the cabin moves into the far corner. The passenger outside walks away from the arrival path. | #10849 |
| `classic_realworld_double_bottleneck_high` | The four westbound walkers turn off north of the robot's start area, each to its own place. | [scripted walks](analysis/people_and_scene_checks.md) |
| `classic_realworld_double_bottleneck_high` | New version of the scene (v4, moved eastbound source), not a repaired fault. The eastbound source of the route crowd mirrors the westbound one about the robot's route line. Before, it lay across that line in front of the robot's start area, and people who start their route again appeared there, at the 2.42 m the restart rule asks for or farther. Start places and number of people are unchanged. | [people and scenes](analysis/people_and_scene_checks.md) |
| `classic_station_platform_medium` | At the end p3 steps aside to (9.0, 2.0). | [scripted walks](analysis/people_and_scene_checks.md) |
| `francis2023_blind_corner` | After the corner h1 goes on to (27.0, 28.0), off both legs of the route. | [scripted walks](analysis/people_and_scene_checks.md) |
| `classic_doorway_{low,medium,high}_scaled_v1` | At the end h1 steps aside to (31.5, 15.5). | [scripted walks](analysis/people_and_scene_checks.md) |
| `classic_bottleneck_low` | Marked as an empty control using the inherited 0.0.8 map and no pedestrians. | F-20 (#10643), maintainer decision on #10689 |
| `classic_merging_low`, `classic_merging_medium` | Horizon 600 -> 650 steps. | horizon rule |
| `francis2023_blind_corner` | Horizon 400 -> 450 steps. | horizon rule |
| `francis2023_pedestrian_overtaking` | Horizon 600 -> 750 steps (its own 0.7 m/s robot cap). | horizon rule |
| `francis2023_following_human` | The person walks on their own at 1.30 m/s, straight ahead of the robot from (8.53, 3.0) to (33, 3), then steps aside to (35, 7). Before, the person's target was always the point 2 m ahead of the robot, so the person stopped and turned with it. The source has the person lead ("Lead robot"). | [Francis et al. 2023](https://arxiv.org/abs/2306.16740), Table III and Fig. 7r; [fault sheet 3](analysis/people_and_escape_checks.md) |
| `francis2023_accompanying_peer` | New version of the scene, not a repaired fault. The person's place 1.0 m to the left is measured across the robot's route. Before, it turned with the robot's heading, so a robot that turned on the spot sent the person around itself. | [Francis et al. 2023](https://arxiv.org/abs/2306.16740), Fig. 7t; [people and scenes](analysis/people_and_scene_checks.md), sheet 8 |
| `francis2023_join_group` | h3 starts at (5.80, 13.39) instead of (5.50, 12.50), a 0.939 m move. Its distance to the nearest possible robot start rises from 1.581 m to 2.5203 m. The robot route, group goals and h3's target stay in place. | 0.45 m robot radius (#10659) and 2.52 m spawn clearance (#10644) |
| `francis2023_join_group` | h1 and h2 start in group `anchors` (`initial_group_id`); h3 counts as joined within 0.8 m of the group centre (`join_radius_m`). Changed in the shared single-scenario file after 0.0.8. | #10216 |
| `francis2023_leave_group` | h1, h2 and h3 start in group `anchors` (`initial_group_id`); h1 leaves it toward the exit. Changed in the shared single-scenario file after 0.0.8. | #10216 |
| `corridor_8m_pillar_offset_1p2m__oncoming_3` | New cell. | SCENSEARCH rank 2; author approval 2026-12-07 |
| `plaza_28m__crossing_stream_4__angle_135` | New cell. | SCENSEARCH rank 4; author approval 2026-12-07 |
| `classic_doorway_{low,medium,high}_scaled_v1` | Three new cells with a 1.96 m opening. | #10722 |
| `classic_bottleneck_{low,medium,high}_scaled_v1` | Three new cells with a 2.97 m neck. | #10722 |
| `francis2023_narrow_hallway_scaled_v1` | New cell with a 2.66 m hallway. | #10722 |

The matrix selects `simulation_config.obstacle_force_law: moussaid_2009_nearest_v1` for all
57 cells. It sets the environment's runtime collision radius to 0.35 m for every planner
(0.45 m before the 2026-12-11 amendment), down from 1.0 m in 0.0.8. The load-time checks use that same radius. The #10676
development comparison with the previous drive limits showed lower collision rates and
higher success rates for Goal and ORCA across the Classic and Francis roster. Planners that
still declare a 1.0 m radius use a different footprint for planning until #10676 binds planner
geometry to the environment. `robot_config.legacy_release_0_0_8: false` selects the foundation
robot once #10676 lands.

## Horizons

Rule: horizon >= 1.5 x free driving time, the longest robot route of the cell (spawn-zone
centre, waypoints, goal-zone centre) at 1.67 m/s or the cell's own lower speed cap
(`scripts/validation/certify_issue_10673_horizons.py`). Five cells fell short and were
raised to the next multiple of 50 steps:

| Cell | Route (m) | Free time (s) | Before | Ratio before | After | Ratio after |
| --- | --- | --- | --- | --- | --- | --- |
| `classic_station_platform_medium` | 90.43 | 54.15 | 650 | 1.20 | 850 | 1.57 |
| `francis2023_pedestrian_overtaking` (0.7 m/s cap) | 33.09 | 47.27 | 600 | 1.27 | 750 | 1.59 |
| `classic_merging_low` | 70.36 | 42.13 | 600 | 1.42 | 650 | 1.54 |
| `classic_merging_medium` | 70.36 | 42.13 | 600 | 1.42 | 650 | 1.54 |
| `francis2023_blind_corner` | 44.70 | 26.77 | 400 | 1.49 | 450 | 1.68 |

The schedule `configs/benchmarks/horizon_schedules/release_v0_2_0_authored_v1.yaml` repeats
the authored values, as the release check requires.

## Names

The 48 0.0.8 cell ids stay the scenario ids of 0.2.0. Planner configs select per-cell
settings by id (`robot_sf/benchmark/policy_search_manifest.py`: the family from the
`francis2023_` or `classic_` prefix, and `scenario_overrides` and `scenario_algo_overrides`
by exact id). The 0.2.0 roster's hybrid arms carry such entries for
`francis2023_blind_corner`, `francis2023_perpendicular_traffic`, `classic_bottleneck_high`,
`classic_merging_low` and `francis2023_leave_group`; a rename would silently drop them.
The readable names from the scenario search are in
`configs/scenarios/classic_interactions_francis2023_release_v0_2_0_names.yaml`, one row
per cell with the 0.0.8 id as join key.

## Load-time pose check

`authored_pose_check: fail_closed_v1` in the matrix makes the loader refuse the whole matrix
when an authored pedestrian start overlaps a wall (centre clearance below the resolved
pedestrian radius), another authored body (centre distance below twice that radius), or
a robot body anywhere in a robot spawn zone (distance to the zone below the sum of the
robot and pedestrian radii). An authored goal, waypoint, or straight segment between
authored positions also needs wall clearance at the resolved pedestrian radius. A detour
requires authored waypoints with clearance along each segment. The error names the scenario,
actor, rule and distance. The check leaves every authored pose in place. On the 0.0.8
matrix, run report-only, the check finds exactly the known defects of the double bottleneck
and the station platform.

Manifest discovery skips this check. `load_scenario` validates the selected runtime manifest
whether requested by path or by scenario ID, including loads through `make_env`.

## Smoke over all cells (seeds 1001-1005, goal and orca)

Historical run on the 0.2.0 rehearsal simulator described above, 500 episodes, before the low
bottleneck was designated the empty control. Encounters count only scripted pedestrians, so
crowd-only cells show 0 by design.

- **Stuck scripted pedestrians: none** in any of the 49 cells run with the robot (98 cell
  and planner groups, 490 episodes). **Moved authored poses: none.**
- `classic_realworld_double_bottleneck_high` cannot record the step trace the runner needs:
  the trace refuses route pedestrians without an archetype label
  ([#10678](https://github.com/ll7/robot_sf_ll7/issues/10678); the 0.1.0 authoring file fails
  the same way, and the campaign does not record this trace). Its check therefore ran in two
  parts. Robot episodes without the trace: goal and orca 5/5 success. Pedestrian-only runs on
  tuning seeds 1031-1035: all 8 walkers reach their goals in 5/5 seeds; one walker paused
  once for 5 s, 0.6 m before its goal. With the first re-authored lanes (0.5 m inside the
  post corners, no mouth waypoints) 2-4 walkers per seed pinned on a post face for the rest
  of the episode; the waypoints above fix that.
- Terminations worth a look, not defects of the matrix: goal times out in both merging
  cells (5/5) and on the station platform (5/5); goal collides in `francis2023_join_group`
  (5/5), `francis2023_leave_group` (5/5) and `francis2023_pedestrian_obstruction` (5/5).

On the pre-#10661 baseline the double bottleneck behaves differently: the 1.0 m robot starts
inside the route crowd's spawn zone (density 0.08 from the 0.1.0 authoring file), and goal
collides within 1-10 s in 5/5 seeds; orca reaches the goal once and times out three times.
