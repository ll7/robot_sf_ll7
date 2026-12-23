# Planner input regression checks

22 December 2026. The comparison starts at `107a7f4bb`. The input tests in `5f7b0e7e6` reproduced twelve discrepancies with `--runxfail`. One belongs to the separate ORCA wall change. The tests use simulator segments, body radii and native drive commands as references. Arrival counts play no part in choosing a correction.

## What changed

| Change | Fault and independent check | Correction |
| --- | --- | --- |
| Sampling | In 24 of 96 straight placements the old lower bound protruded more than a cell diagonal. The recorded maximum on real maps was 51.08 cm. | The bounded sampler specifies a footprint sweep against the grid. Measure from each pose to the nearest occupied square. Keep its threshold, off-grid rejection and discrete escape rule. |
| CEM proposal | The outer scorer had the drive and map. The initial proposal saw infinite room and predicted 16.7 cm in one tick from rest. | Bind the prediction adapter after resolving its body size. The test checks line clearance and 0.5 cm of travel at 1 m/s² for 0.1 s on every placement. |
| People | The shared producer used the old 35 cm radius and tested circles at cell corners. This displaced a symmetric body 10 cm along each axis and could add or miss occupied space. | Select the configured body radius and cell centres together before generating both channels. Test the radius before quantization and the centroid afterwards. |
| Hybrid scores | Each variant credited up to 9 cm of nonexistent room in the straight passages, while the independent collision bracket passed. At 1,188 poses on the 57 release maps the old reading was up to 24 cm too generous and 30 cm too strict. | Measure centre-to-segment distance on the bound map. The scoring and clearance terms still apply their own margins. Keep the grid lookup for frozen replay and grid-only input. |
| Oblique walls | Rounding both ends before drawing could fill squares that the segment missed. The 28.3415 cm intrusion exceeded a 20 cm cell diagonal by 0.0572 cm. In 4,000 random placements 1.2 % of slanted walls exceeded it, by up to 4.3 cm. | Trace the intervals between grid crossings for every planner that reads the grid. The first version did so only for the two square-distance readers and left ORCA's probes, the CEM path cost and the hybrids' route search on the old lines. |
| Reversal | Changing from +0.10 to −0.05 m/s gave 0.3333 cm instead of 0.2500 cm. The 1 cm position allowance for people and exact walls does not apply to a drive equation. | Use the runner's two-phase acceleration conversion for native, prediction and sampling rollouts. Check the first step against the real drive. The symmetric batch implementation already agrees. |
| Slow commands | Breaks register entry A-53, see the [fault sheet](#fault-sheet-both-predictive-planners-stop-short-of-the-goal). A person-free scene removed the 0.167 and 0.334 m/s choices. At 0.36 m from the goal the standalone prediction planner could stay at rest. | Include the existing near-field speed ratios in both bound prediction lattices. Keep the heading choices and the risk cap conditional. Check the straight candidates directly. |
| CEM terminal heading | Breaks register entry A-53, same sheet. For identical trajectories ending 5 cm either side of the centre, costs differed by 1.6 after removing progress. A position-only goal requires no turn once reached. | Treat heading as satisfied inside the existing stop circle in both scalar and batched scores. Keep progress, collision checks and all weights. Test both costs and drive both predictive planners into the 20 cm circle from rest. |

## Fault sheet: both predictive planners stop short of the goal

* **Requirement.** Register entry A-53 of 11 December (`configs/benchmarks/assumptions_register_v0_2_0.yaml`): "Planners with
  a stopping tolerance stop within the arrival radius", 0.20 m. The check of 12 December says that the
  planner "must keep going until 0.20 m" (`tests/planner/test_release_v0_2_0_arrival_radius.py`).
* **Broken.** In an empty room both planners stood still 0.23 to 0.45 m before the goal. From 40 random
  poses the uncorrected CEM reached the circle in 20 cases within 20 s.
* **Cause, prediction planner.** It holds one speed for its look-ahead of 2 s and scores where the drive
  ends. Without people nearby its slowest speed was 0.42 m/s. From rest that is 0.75 m of travel, so
  closer than 0.37 m every drive ended farther away than standing. The rule that follows: slowest
  speed times look-ahead must stay below twice the stop circle, here below 0.20 m/s.
* **Cause, CEM.** Its proposal comes from the same speeds. Its score also charged a plan that ended
  inside the circle for not facing the centre. The two corrections are needed together. With the slow
  speeds alone it reaches the circle from 37 of 40 random poses, but on a straight approach it stands
  0.25 to 0.27 m before the goal for 12 to 28 s (10 of 10) until a random draw frees it. With both it needs about 1 s.
* **Correction.** Offer the slow speeds that the settings already list, now without people nearby too.
  0.167 m/s meets the rule. Do not charge the heading once a plan ends inside the circle. No weight and no number is new.
* **Planners concerned.** The rule applies to every planner that holds a speed and scores where it ends:
  these two, risk-DWA and both hybrids. The last three met it before, because their slowest
  speeds from rest are 0.10 m/s or less. The empty-room drives cover all eight planners with a
  stopping tolerance.
* **Known before.** The gain was known when this was called a fault. In an earlier development
  comparison the finer speeds alone raised the arrivals of the prediction planner from 464 to 519
  of 570 and those of the CEM from 476 to 487. The reason for the correction is A-53, not this gain.
* **Side effect.** The slow speeds apply everywhere, so they change paths far from the goal as well. In
  one of 25 paired runs (group crossing) the prediction planner now backs away from the group,
  turns its rear to the goal and drives the last 10 m backward for 19.9 s. See
  [below](#why-the-prediction-planner-drives-backward).
* **Tests.** `test_slowest_held_speed_ends_nearer_to_the_goal` for the rule,
  `test_empty_room_reaches_the_stop_circle` for the drives and
  `test_cem_terminal_bearing_inside_goal` for the heading.

## Fault sheet: goals nearer to a wall than the planners drive

Written on 23 December 2026 before the effect of the correction was measured.

* **Requirement.** Register entry A-53 again: a planner with a stopping tolerance goes on until 0.20 m from the goal.
* **Broken.** In 103 of 37,500 development runs (57 reference scenarios, 68 footway events, starts 1001 to 1030) both hybrids, risk-DWA
  and the predictive CEM stood still 0.21 to 0.32 m before the goal, one run at 0.52 m. The goal zone was not entered either, so the run timed out.
* **Cause.** The goal could be drawn 0.10 m plus the robot radius from a wall. In 97 of the 103 runs it is one start whose goal
  leaves 0.15 m between body and wall. The CEM keeps 0.35 m there for its first step, risk-DWA 0.30 m, the hybrid with corridor goals 0.20 m.
  The other hybrid keeps 0.05 m, but its score prefers a clear wall to the last centimeters. The goal asked for
  something the planners' own settings advise against.
* **Correction.** `robot_goal_sampling_policy: footprint_clearance_v2`. The goal is drawn as before. Only a goal that leaves less
  than 0.35 m between body and wall is drawn again, from a generator of its own that starts from the rejected goal. The start, every other goal and all later random draws
  stay the same. The number is the largest distance to a wall in the settings of the ten planners; a test reads it there. New register entry A-91.
* **Room.** Every goal zone of the 17 campaigns has room for it with robots of 0.30 to 0.45 m radius. The 1.22 m hallway of the
  `norm_width` addendum and one scaled hallway with a robot of 1.0 m radius do not and keep the first version.
* **Planners concerned.** All ten get the same goals. The rule helps the four that stopped; that was known when this was called a fault.
* **Not corrected: starts.** A start can also lie inside a planner's own distance. That is a situation a robot can be in,
  for example after making way for someone, and how a planner gets out of it is a result.
* **Tests.** `tests/nav/test_goal_wall_distance.py`. With the first version the wall test fails.
* **Effect, measured afterwards.** 1,910 pairs with the same start, before and after: every run of the reference, the events and the
  sidewalks with starts 1001 to 1010 whose goal moves, all ten planners. The part was fixed before the first run. No run gains or loses
  an encounter with a person at 1.0 m or at 0.5 m; three contacts of the goal baseline right before the goal disappear. Six
  endings change, all to an arrival. The two paths of a pair part at most 1.63 m before the old goal.
  The 103 runs that stopped belong to starts 1011 and 1015, which this part does not hold. In the 45 pairs of these two starts measured so far
  6 stop before the goal with the first version and none with the second.

## Reported, not corrected

### Goal beside a standing robot

The CEM stands still for good when it is at rest and the goal lies about 90 degrees to its side, up to 0.9 m
away, or 60 to 120 degrees at 0.25 to 0.30 m. The prediction planner comes to rest 0.24 to 0.28 m
from the goal when it starts within 0.6 m of it and the goal lies at 105 to 120 degrees. An earlier check also saw the CEM stand with the goal behind it. That was
the check itself: it drove without the reverse binding of the episode loop, which cut every reverse
command to zero. With the binding the CEM reaches 37 of 40 random poses instead of 26. The table of
paired development runs below was measured without the binding too, so its counts for the two predictive planners show
the older check, not the episode loop.

Two steps of the CEM act together:

1. **The search misses the better plan.** Its proposal is to stand. Every one of the 20 steps gets its own independent
   noise, so a drawn plan is jerky, pays for the jerks and never holds a turn. Plans that beat standing under
   the same score exist. With noise held for 5 steps the search finds one in 9 of 9 cases.
2. **The final comparison discards it.** The planner does not compare the best plan with standing. It compares the
   plan's first command, held for the whole 2 s. A plan that turns first and then drives becomes 2 s of
   turning and loses. With the better plan placed among the samples the robot still stands at 0.3 and
   0.6 m, 3 of 3 each, and drives at 0.9 m, where the best plan is a single curve. Judged by the plan's own cost
   it drives in all of them.

Removing the pull towards the proposal, or drawing 20 times as many samples, does not help.

Independent noise is the published method, and correlated noise is its known remedy
([Pinneri et al. 2020](https://arxiv.org/abs/2008.06389), sections 2 and 3.1). The published method runs the first command of the best plan
and has no second comparison. That comparison is this planner's own rule. The project documented
both steps and this standstill as a limitation on 30 September
([baseline notes](../context/issue_9750_baseline_physical_faithfulness.md#documented-limitations)). Either change would alter
every decision of the planner, not only those beside the goal. The planner therefore stays as it is and the
two strict expected failures in `test_empty_room_goal_beside_the_robot` hold the finding.

The second comparison has been there since the first version of the planner on 5 March, together with
the distance limits that every step of a plan must keep. The report of that day says that these limits
ended the early crossing contacts of a first draft. It gives no reason for the comparison, and the module text of the same day
says that the first command of the best plan runs. The plan's own check covers more than the
comparison needs: people and walls at every step of the 2 s, walls again while the robot brakes to a stop after them,
and larger distances for the first step. What it cannot promise is the next decision, because the
search starts anew and does not keep the plan.

`predictive_cem_release_v0_2_0_best_plan.yaml` is a counter-experiment that judges the plan by its own cost.
It ends a recorded standstill in a doorway (`test_cem_comparison_decides_in_the_doorway`). It does not end
the standstill beside the goal at 0.3 and 0.6 m, because there the search has to find the plan first.

The goal baseline and GA3C-CADRL have no stopping tolerance, so A-53 does not apply. From the same 40 poses,
0.25 to 2 m from the goal, they pass within 0.20 m in 35 and 13 cases within 20 s. In the others
they circle the goal at full turn rate, the baseline at 0.2 to 0.6 m and GA3C-CADRL at 0.4 to 2.1 m.

### Why the prediction planner drives backward

Once its rear points at the goal it keeps driving backward at 0.5 m/s. Wider turns among its commands
do not change this. The score counts progress after 2 s, but half a turn takes 3.1 s at 1 rad/s. By the same
score backward driving wins for look-aheads up to 5 s and turning first wins from 6 s. The look-ahead equals the trained
forecast, so this is a property of the planner.

## Pedestrian grid consumers

The release grid has static, pedestrian and combined layers. The combined layer is the union. Changing a person cell under an occupied wall can leave the combined layer unchanged.

* Social force checks people when validating reverse motion. ORCA reads combined occupancy for heading and motion probes. Its solver's wall implementation is unchanged.
* Prediction reads the pedestrian cost for both action and sequence search. CEM uses that proposal and scores the combined layer plus half the people layer. A changed people-only sample contributes 1.5 before weighting. Their trained forecast network reads structured rows. The tensor schema and weights stay the same.
* The goal policy and the released GA3C-CADRL network use no pedestrian raster. Bounded sampling uses the wall layer and pedestrian discs. The two hybrid scores and bound risk-DWA use continuous walls and structured people. No change to their people inputs is intended.

Outside the ten-policy roster, direct users of the combined channel include grid route, safety barrier, DWA, social MPPI and social NMPC. SIPP scores combined and pedestrian cells. The legacy and upstream sampling paths and the SA-CADRL heuristic use the shared occupancy heading search. The risk-DWA grid fallback uses combined occupancy. TEB and other static-channel readers can fall back to combined occupancy if the wall layer is absent. Wrappers inherit the inputs of the planner they call. Guarded PPO also shares the native reversal calculation.

Grid-based PPO, guarded PPO and SAC checkpoints retain their existing layout. This includes grid inputs to `GridSocNavExtractor`, its asymmetric policy and pinned actor. The separate comparison PPO producer uses the v2 radius with its training alignment and `GridSocNavWallExtractor`. Changing an existing network's raster requires matching the producer in training and evaluation, recording a new input version and retraining or validating the checkpoint before switching. The ORCA residual training contract also declares grid input. The structured forecast and GA3C models need no input conversion. A change to the trajectories used for training is a separate reason to regenerate data and validate a new model.

## Paired development runs

The measurements cover 1,860 short runs and 23,875 decisions. Each row compares 30 starts in each geometry. The starts 1001 through 1030 draw a centreline goal distance uniformly from 0.32 to 0.42 m. The robot starts at rest. The empty passage is 1.22 m wide. The other scene faces 40 degrees in world coordinates with a 1.80 m opening halfway to the goal and a stationary person 0.50 m back and 1.20 m left of its centre. These are short terminal approaches. The stopping condition is entry into the 0.20 m circle or 20 native steps of 0.10 s. Entry does not require the entire body to clear the doorway.

Each cell shows arrivals out of 30 and mean milliseconds per decision before → after. Times cover the policy call, including any lazy initialization, and exclude grid construction, the environment step and policy construction. Local concurrent work adds timing noise. The [aggregate records](planner_input_runs.csv) include total decisions, mean final distance, source revision and SHA-256 over the ordered little-endian float64 commands, poses and realized velocities.

| Change | Policy | Passage | Doorway |
| --- | --- | --- | --- |
| Square distance | Sampling | 29 → 30, 51.48 → 44.05 ms | 30 → 30, 50.79 → 41.35 ms |
| Proposal | CEM | 0 → 0, 331.27 → 358.32 ms | 10 → 0, 489.75 → 504.30 ms |
| People | Social force | 30 → 30, 1.26 → 0.84 ms | 30 → 30, 1.16 → 0.96 ms |
| People | ORCA | 0 → 0, 1.68 → 1.40 ms | 30 → 30, 6.16 → 5.79 ms |
| People | Prediction | 0 → 0, 98.19 → 95.51 ms | 0 → 0, 169.41 → 166.15 ms |
| People | CEM | 0 → 0, 358.32 → 360.49 ms | 0 → 0, 504.30 → 521.18 ms |
| Wall score | Hybrid | 30 → 30, 74.59 → 87.82 ms | 30 → 30, 97.65 → 118.93 ms |
| Wall score | Continuous hybrid | 30 → 30, 57.97 → 68.35 ms | 30 → 30, 105.29 → 119.63 ms |
| Crossings | Social force | 30 → 30, 0.84 → 0.85 ms | 30 → 30, 0.96 → 1.10 ms |
| Crossings | Sampling | 30 → 30, 52.69 → 49.56 ms | 30 → 30, 52.20 → 51.88 ms |
| Reversal | Social force | 30 → 30, 0.85 → 1.01 ms | 30 → 30, 1.10 → 1.10 ms |
| Reversal | Sampling | 30 → 30, 49.56 → 53.06 ms | 30 → 30, 51.88 → 60.31 ms |
| Reversal | Prediction | 0 → 0, 95.51 → 90.50 ms | 0 → 0, 166.15 → 162.14 ms |
| Reversal | CEM | 0 → 0, 360.49 → 370.91 ms | 0 → 0, 521.18 → 502.27 ms |
| Slow speeds | Prediction | 0 → 30, 90.50 → 116.06 ms | 0 → 0, 162.14 → 138.85 ms |
| Slow speeds | CEM | 0 → 0, 370.91 → 398.74 ms | 0 → 0, 502.27 → 484.08 ms |
| Goal bearing | CEM | 0 → 30, 398.74 → 400.52 ms | 0 → 0, 484.08 → 481.76 ms |
| Control | Goal | 30 → 30, 0.05 → 0.04 ms | 30 → 30, 0.05 → 0.03 ms |
| Control | Risk-DWA | 0 → 0, 47.43 → 39.75 ms | 0 → 0, 63.46 → 55.90 ms |
| Control | GA3C-CADRL | 30 → 30, 84.42 → 74.00 ms | 30 → 30, 84.56 → 83.16 ms |

## Additional checks and limits

Both predictive planners entered the circle on all four original 4 m empty passages at widths 0.90, 1.22, 1.80 and 2.50 m. Prediction took 59, 61, 62 and 63 ticks. CEM took 66 in each. The two-second doorway probe still ended outside tolerance for both. The CEM proposal correction cost ten doorway arrivals in this probe. No result was used to choose a parameter, revert a correction or alter a safety check.

Across 20 live decisions for every policy on each of the corridor, station platform and overtaking maps, all 600 observations passed the drive, body, visibility and goal checks. The largest nearest-wall intrusion was 27.39 cm for sampling and 26.79 cm for social force. Both hybrid distance errors were below 0.001 cm. ORCA's wall distances were outside the limit in that build. The separate wall change corrected them. The predictor used the registered checkpoint without fallback.

The three control policies matched all command and motion digests across 180 paired approaches. Their 180 live decisions also matched the original recording on every common field except the intentionally corrected grid radii. Both hybrid traces happened to match on these approaches despite the score correction. The grid and reversal changes also left the measured approach traces unchanged at their respective steps. These checks cover the sampled inputs, not every possible action or map.

A separate reverse probe now distinguishes a 10 cm front gap from a blocked front. At the original gap a forward arc travels at most 5.6 cm and ties a clear reverse arc. The sampler still selects forward on ties. With the wall at the body surface the same test requires reverse within the plant cap.

The scenario loader's verified 0.0.8 marker selects the original planner inputs. A spot check with the pinned plant and six affected adapters matched the baseline commands, sampled clearances and predictive candidate lists on the same synthetic scene. This was not a replay of the archived campaign. No models were retrained.

## Reproduction

Run `python -m pytest -q tests/planner/test_release_planner_inputs.py` in the project environment. The two expected failures are the standstills beside the goal described above. For paired measurements run `python -m tests.planner.measure_planner_inputs` with optional planner keys. Use the same test and measurement files with the runtime sources from each listed revision, the release manifests and the registered 20-step forecast model. Run on CPU with one numerical thread. The table reuses the most recent unchanged input for each policy. The final CEM timing precedes extraction of the identical scalar and batch heading rule into a shared helper.
