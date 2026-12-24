# Robot SF 0.2.0 campaign analysis

For the [17 comparison campaigns](../../docs/release/0.2.0/release_notes.md#which-files-to-use),
read the final input amendment and [D13](#evaluation-seeds-d13) below.
The dated decisions about v2 and eight-step navigation controls describe earlier inputs.
The two learned planners now use [v3](../training/predictive/predictor_v0_2_0_world_v3_h20.md).
Both constant-velocity controls match the learned horizon of 20 × 0.1 s.
[Counter-experiments](../../docs/counter_experiments.md) have their own start and pairing rules.

The original plan fixed the comparisons before the first episode. Later amendments
record what was already known. Robot SF tests navigation
planners in simulated pedestrian traffic. Here an episode is one planner attempt on one
scenario and seed. The seed fixes the random inputs for pairing.

## Inputs and episode inventory

| Configuration suffix | Planners | Scenarios | Seeds | Episodes |
| --- | ---: | ---: | ---: | ---: |
| `_main` | 10 | 57 | 30 | 17,100 |
| `_speed_spread` | 10 | 57 | 30 | 17,100 |
| `_density_high` | 10 | 57 | 30 | 17,100 |
| `_legacy_plant` | 10 | 48 | 30 | 14,400 |
| `_legacy_planner_caps` | 10 affected entries | 57 | 30 | 17,100 |
| `_radius_030`, `_radius_040`, `_radius_045` | 10 each | 57 | 30 | 17,100 each (51,300) |
| `_ped_radius_025`, `_ped_radius_030` | 10 each | 57 | 30 | 17,100 each (34,200) |
| `_obs_noise_010`, `_latency_200ms` | 10 each | 57 | 30 | 17,100 each (34,200) |
| `_ped_inattentive`, `_ped_late_reaction` | 10 each | 57 | 30 | 17,100 each (34,200) |
| `_norm_width` (amendment below) | 10 | 14 | 30 | 4,200 |
| `_main_cvref` (amendment below) | 2 | 57 | 30 | 3,420 |

The inventory uses the release scenario matrix and its authored time budgets.
The main roster comes from 0.0.8. Prediction Planner, Predictive CEM and Risk DWA use 0.2.0
copies of their configurations that bind the robot radius from the world. Since the
[amendment of 2026-12-14](#amendment-2026-12-14-no-learned-models-trained-for-another-world) the
roster has 10 planners: it runs no learned model trained for another simulated world.
[#10673](https://github.com/ll7/robot_sf_ll7/issues/10673)

**Hybrid roster (changed 2026-12-10 before any evaluation result was opened).**
Hybrid v4 fast-progress static-escape and its continuous variant each use their
frozen 0.0.8 defaults in every scenario. The per-scenario clearance settings were
written for a robot radius of 1.0 m and a pedestrian radius of 0.4 m. The roster
drops the two ORCA-v2 hybrids that switched settings or planners by scenario.
The 0.0.8 plant comparison runs the same two uniform hybrid candidates as main to
hold these planner settings fixed across plants (amended 2026-12-11, see the threshold
amendment below).
The [later arrival-radius amendment](#arrival-radius-amendment-2026-12-11) records the
change to their stopping tolerance.

After the world is frozen, retrain PPO on 0.2.0. Declare the selection metric before training
and use only development seeds to select the best policy. Rerun only PPO and guarded PPO with
those weights under `ppo_v0_2_0` and `guarded_ppo_v0_2_0`. These runs replace the old-weight PPO
and guarded PPO runs in the reported results. Keep the old-weight runs in their own labelled table
in the release records. (Since 2026-12-14 `_main` has no old-weight PPO runs, so these runs are
added instead; see the amendment of that date.)
[Maintainer ruling](https://github.com/ll7/robot_sf_ll7/pull/10709#issuecomment-7525553560) ·
[#10629 F-24](https://github.com/ll7/robot_sf_ll7/issues/10629)

The main condition gives ordinary walkers a uniform desired speed of 1.30 m/s, based on
Moussaïd et al. (2009, §4(a)). The spread arm uses `pedestrian_speed_arm: spread_truncnormal_v1`
on the same 30 evaluation seeds as the main run. Background pedestrians in crowds and on
routes draw from a normal distribution with mean 1.30 m/s and standard deviation 0.26 m/s
(Weidmann, 1993, §3.3). The named stream is derived from the episode seed and redraws outside
[0.65, 1.95] m/s, the campaign bounds at ±2.5 standard deviations. Encounter actors
keep their authored or uniform speed except in the pillar corridor and crossing plaza,
where actors without a speed or role draw a speed from the spread distribution.
[Moussaïd et al. 2009](https://pmc.ncbi.nlm.nih.gov/articles/PMC2839952/) ·
[Weidmann 1993, §3.3](https://doi.org/10.3929/ethz-b-000242008) ·
[Maintainer ruling](https://github.com/ll7/robot_sf_ll7/pull/10709#issuecomment-7525553560) ·
[#10687](https://github.com/ll7/robot_sf_ll7/pull/10687)

Before the scaled confinement cells were added, all 50 scenarios built and reset with the
1.95 m/s upper bound at every development seed from 1001 through 1010. The 2,090 applied draws
had a mean of 1.262 m/s and a standard deviation of 0.234 m/s. The sampler rejected 19 of
2,109 proposals for those draws (0.90%). The other 260 pedestrian instances kept their authored
or uniform speeds.

Both arms use the same plant, observation and planners, including plant-bound caps. They
share the main wall profile with coefficient `a = 3`, the nearest point on the physical wall
and the same contact rule.
[Moussaïd et al. 2009, §4(a), eq. 4.2](https://pmc.ncbi.nlm.nih.gov/articles/PMC2839952/) ·
[#10661](https://github.com/ll7/robot_sf_ll7/pull/10661)

The 0.2.0 wall and contact profile uses a time step of 0.1 s. The author's pre-freeze
comparison of 0.1 s against 0.05 s (and 0.025 s for pedestrians) reported differences of
at most 1.7% in pedestrian flow and speed, 1.25 percentage points in robot outcome rates,
and 0.035 m in median minimum distance. That comparison is the basis for retaining 0.1 s.
[Pre-freeze record](https://github.com/ll7/robot_sf_ll7/blob/65a329b9ecd043a62d1eaab43b8dbb00481a3f3a/configs/benchmarks/campaign_v0_2_0_analysis.md#L34-L37)

The planner-cap comparison applies the #10686 original settings to the 12 entries
in the revised roster (changed 2026-12-10 before any evaluation result was opened).
Dropping the two adaptive hybrids also drops their special speed cap in
`francis2023_leave_group`. The comparison shares the scenarios, horizons, seeds, plant
and observation settings with main. Execution requires the planner-cap runtime binding.
[#10686](https://github.com/ll7/robot_sf_ll7/pull/10686)

The robot radius is 0.35 m (amended 2026-12-11, see the radius amendment below). The default forward limit is 1.67 m/s and the reverse limit
is 0.50 m/s. In pedestrian overtaking the forward limit is 0.70 m/s. The drive
uses 1.0 m/s² for acceleration as an operating assumption and 2.5 m/s² for braking.
It turns at up to 1.0 rad/s and 3.2 rad/s². The view uses a 10 m ideal tracker with both
wall and pedestrian occlusion. Two opposing scanners with 270° sweeps motivate the
360° simulation assumption. The 10 m cutoff follows the white-target specification.
[Reverse cap and sources](../scenarios/classic_interactions_francis2023_foundation_reverse_v1.yaml) ·
[Maintainer ruling](https://github.com/ll7/robot_sf_ll7/pull/10709#issuecomment-7525553560) ·
[#10659](https://github.com/ll7/robot_sf_ll7/issues/10659) ·
[#10676](https://github.com/ll7/robot_sf_ll7/pull/10676) ·
[Clearpath Husky A200, planner settings, lines 7–17](https://github.com/husky/husky/blob/41e15d283a8d955938204e79554a875264417bb9/husky_navigation/config/planner.yaml#L7-L17) ·
[#10662](https://github.com/ll7/robot_sf_ll7/issues/10662) ·
[Hokuyo UST-10LX specification C-42-04077, p. 3](https://hokuyo-usa.com/application/files/9916/8011/8552/UST-10LX_Specifications_REV.pdf#page=3)

Stage the named seed set and frozen register at the config's ignored paths in private custody.
At startup the campaign records the SHA-256 of the active seed list in its configured order.
Generate `episode_inventory.json` in the private campaign output directory before running.
For example, set `CAMPAIGN_CONFIG` to the selected YAML and `CAMPAIGN_OUTPUT` to the
campaign directory. Keep the inventory with the raw results.

```sh
python -m robot_sf.benchmark.camera_ready.episode_inventory \
  --config "$CAMPAIGN_CONFIG" --output "$CAMPAIGN_OUTPUT/episode_inventory.json"
```

The inventory fixes all planner, drive type, scenario and seed keys. If the run finds an
existing inventory, it must contain the same keys and input hashes. Each row retains the key, matrix
file hash, register hash, staged weight hash for learned arms and policy observation digest
when emitted by the observation recorder. Before aggregation check the raw keys. After
aggregation check the retained keys again and compare the reported input count. A missing, extra or duplicate key stops analysis.
A complete inventory still requires valid outcomes, verified staged checkpoints and the
expected effective plant and observation settings. Use the existing JSON and JSONL files
for these checks. A separate results database would add no value for this fixed grid.

## Comparisons and reading

Report equal-weighted scenario rates for completion, collision and timeout, with separate
pedestrian and wall collision rates. Use all registered episodes for terminal outcome rates.
Report median travel time only on joint successes in paired comparisons and give the
denominator. Exclude the deliberately impassable safety probe from completion rankings.
Read a zero-contact stop on the probe as the intended safe outcome.

Use within-scenario seed pairs for the spread, planner-cap and 0.0.8 plant comparisons. Treat the
scenario set as fixed. For intervals, resample seed pairs jointly across planners and
scenarios and report paired 95% percentile bootstrap intervals. Use 300 draws with the
configured analysis seed. Flag completion or timeout shifts of at least two percentage
points and collision shifts of at least one point when the interval excludes zero. Report
any observed increase in collision rate and its interval, including increases below that
threshold. A result below a threshold or with an interval spanning zero is inconclusive
about a meaningful change. These thresholds guide interpretation only.

A seed pair is *state-matched* when both worlds agree at step zero, before the first planner
action, on the robot pose, the active and final goal, every pedestrian position and the group
membership. Speeds may differ by design: in the speed-spread arm the desired, maximum and
initial speeds of background pedestrians, and in the 0.0.8 plant arm the pedestrian speeds.
In the earlier development check, all planners in each arm shared the step-zero state
in all 171 cases. That check covered every planner in the revised roster, so the
within-arm ranking compares planners from the same starting states.

| Result row | Comparison and default reading |
| --- | --- |
| Main | A planner's outcomes describe performance on the frozen 0.2.0 tasks. Read collision rate alongside completion before describing any rank. |
| Constrained passage | Use the seven width-scaled cells for the passage group. Read each cell's completion and collision rates before pooling across the group. Retain the inherited cells in the main results and use them for the 0.0.8 plant comparison where they meet its pairing rules. |
| Speed spread | Compare each planner against its main rows for the same seeds. Call a ranking reversal only when an adjacent planner pair switches order with a completion gap of at least two points in both conditions and both paired gap intervals exclude zero. Otherwise report the estimated shifts and uncertainty. |
| Speed spread, treated scenarios | Secondary reading, declared before the run. Repeat the speed-spread comparison on the 32 treated scenarios listed below, with the same rule for ranking reversals. The primary speed-spread row stays the reading over all 57 scenarios. |
| 0.0.8 plant, unchanged tasks | Use shared scenario IDs with unchanged geometry, intent, starts, goals and time budget. Check pairing against the run inputs. Interpret differences as the joint effect of the plant, observation and any foundation adapter changes. |
| 0.0.8 plant, common tasks | Include the unchanged tasks and shared tasks whose only scenario change is the time budget. Show the unchanged-only result alongside it. Attribute the expanded comparison to the full protocol change. |
| 0.0.8 plant, changed tasks | Report the bottlenecks, station platform and any changed probe separately, and show new scenarios as 0.2.0-only. The changes mix task and plant effects. A shared ID or seed alone is insufficient to identify a plant effect. |
| Legacy planner caps | Report each affected planner beside its paired main results. Keep cap-comparison rows out of pooled main rates. |

The spread changes desired speeds only for background walkers and for scripted pedestrians
without an authored speed or role. In the two new cells `corridor_8m_pillar_offset_1p2m__oncoming_3`
and `plaza_28m__crossing_stream_4__angle_135` these include the encounter actors; whether they
should keep 1.30 m/s is open in [#10740](https://github.com/ll7/robot_sf_ll7/issues/10740).
A scenario is *treated* when, at the same seed, at least one
pedestrian's desired speed differs between the spread and main worlds. In the other
25 scenarios both arms build the same pedestrians with the same desired speeds,
so the spread arm equals the main run there by construction. The 32 treated
scenarios are:

<!-- speed-spread-treated-scenarios:start -->
- `classic_bottleneck_high`
- `classic_bottleneck_high_scaled_v1`
- `classic_bottleneck_medium`
- `classic_cross_trap_high`
- `classic_cross_trap_low`
- `classic_cross_trap_medium`
- `classic_doorway_high`
- `classic_doorway_high_scaled_v1`
- `classic_doorway_low`
- `classic_doorway_medium`
- `classic_doorway_medium_scaled_v1`
- `classic_group_crossing_high`
- `classic_group_crossing_low`
- `classic_group_crossing_medium`
- `classic_head_on_corridor_low`
- `classic_head_on_corridor_medium`
- `classic_merging_low`
- `classic_merging_medium`
- `classic_overtaking_low`
- `classic_overtaking_medium`
- `classic_realworld_double_bottleneck_high`
- `classic_station_platform_medium`
- `classic_t_intersection_low`
- `classic_t_intersection_medium`
- `classic_urban_crossing_medium`
- `corridor_8m_pillar_offset_1p2m__oncoming_3`
- `francis2023_circular_crossing`
- `francis2023_crowd_navigation`
- `francis2023_parallel_traffic`
- `francis2023_perpendicular_traffic`
- `francis2023_robot_crowding`
- `plaza_28m__crossing_stream_4__angle_135`
<!-- speed-spread-treated-scenarios:end -->

[`list_speed_spread_treated_scenarios.py`](../../scripts/validation/list_speed_spread_treated_scenarios.py)
derives this list. It builds and resets every world of both campaign files at development seeds
1001-1003 and fails if a scenario's status depends on the seed:

```sh
uv run python scripts/validation/list_speed_spread_treated_scenarios.py
```

The analysis reads the treated scenarios from the list above and reports the secondary reading
next to the primary one; a test keeps the list equal to the script's output.

Freeze the three task groups against the final matrix changelog before any outcomes are
opened. The 0.0.8 plant comparison is seed-matched, not state-matched: spawn placement keeps
clearances that depend on the body radii, and these differ between the two plants. Before any
outcomes are opened, run
[`check_step_zero_seed_pairing.py`](../../scripts/validation/check_step_zero_seed_pairing.py)
on the evaluation seeds. Move every scenario-seed case whose robot start or goal, pedestrian
start positions or groups differ from the unchanged and common task groups to the changed-task
group, and publish these counts with the frozen groups. On development seeds 1001-1003, 53 of
144 shared cases were not state-matched: 26 differed in robot start or goal and 33 in
pedestrian start positions or groups. Expect a share of this order on the evaluation seeds.
A missing row, invalid run or model fallback remains visible as an
evidence failure with its own count.

The following implementation of this rule was fixed on 2026-12-10, before any evaluation result
was opened. Run the check with the main and `legacy_plant` campaign files and the evaluation
seed set (`--seed-set-file` and `--seed-set`), and pass its report to the analysis
(`--pairing-report`). For each arm, the report and campaign manifest must agree on the content
digests of the campaign YAML, the parsed matrix and its includes, and configured planner files.
Each captured reset must also agree with the corresponding episode on the digests of the maps
and route overrides consumed by the parser. The analysis refuses missing or different input
provenance. Keep the report and run artifacts in private custody.

The regrouping works on single scenario-seed cases, not on whole scenarios.
A case stays in the unchanged and common groups only when the robot pose, the active and final
goal, the pedestrian positions and the groups agree at step zero; a case without a captured
reset in either arm also moves. Each group reports, per planner, both absolute rates and their
paired difference, and the completion ranking of each arm, both rankings on the same
state-matched pairs and without the safety probe. Scenarios keep equal weight. A bootstrap draw
that leaves a scenario without any of its state-matched pairs is replaced and the replacements
are counted. The changed-task group lists each moved case by scenario with its reason and count.

## Amendment 2026-12-11: NORM-WIDTH arm

Written on 2026-12-11, before any episode of this arm ran on the evaluation seeds and before
any of its outcomes existed. It adds an arm and its readings; it changes no row, threshold or
reading above.

**Why.** The narrowest task passages of the release matrix are wider than the clear widths
that pedestrian design norms set for real footways and doors. The inherited cells keep
openings of at least 3.30 m, and the width-scaled cells keep 1.96 m (doorways), 2.97 m
(bottleneck necks) and 2.66 m (hallway), for a robot that is 0.70 m wide. Published clear
widths are 0.90 m for a door (DIN 18040-1), 1.0 m past an obstacle (Inclusive Mobility),
1.22 m for a minimum footway (PROWAG), 1.50 m for a corridor (DIN 18040-1), and 1.80 m clear
and 2.50 m total for a footway (EFA).

**Cells.** Each of the seven width-scaled cells gets two variants whose task passage is
1.80 m wide (EFA clear footway, `*_norm180_v1`) or 1.22 m wide (PROWAG minimum,
`*_norm122_v1`). [`norm_width_cells.py`](../../robot_sf/benchmark/scenario/norm_width_cells.py)
derives them from the scaled cells: the two passage walls move symmetrically about the passage
centreline; the robot route with its start and goal zones, and a pedestrian lane, move across
the passage only where the body no longer fits with 0.10 m to each wall; every other setting
is the parent's. Tests measure each passage at its registered width within 0.01 m and run the
route-clearance preflight at the 0.35 m robot radius. The arm runs the `_main` roster and the
sealed evaluation seeds on these 14 cells:
[`_norm_width`](paper_experiment_matrix_v2_h600_s30_benchmark_data_v0_2_0_norm_width.yaml),
14 × 10 × 30 = 4,200 episodes.

**Width levels.** Three levels per scenario family: the scaled cells of `_main` (*scaled*),
1.80 m and 1.22 m. The clearance ratio is the passage width divided by the 0.70 m robot
width:

| Family | Scaled | 1.80 m | 1.22 m |
| --- | ---: | ---: | ---: |
| Doorway (low, medium, high) | 1.96 m, 2.80 | 2.57 | 1.74 |
| Bottleneck (low, medium, high) | 2.97 m, 4.24 | 2.57 | 1.74 |
| Narrow hallway | 2.66 m, 3.80 | 2.57 | 1.74 |

Below a passage width of 1.26 m (0.70 m robot plus a 0.56 m pedestrian) the robot and a
pedestrian cannot pass each other inside the passage, so at 1.22 m one of them must wait
outside it. In the 1.22 m hallway the corridor is the whole route and the walker walks to the
robot's start zone, so there is no place to wait and no contact-free way past the
walker. Read that cell for how a planner fails, collision or timeout; inspect the trajectory
of any success there before reading it.

**Pairing.** Cells pair across levels by parent cell, planner and seed. Where the robot route
moved (doorways at 1.22 m, bottlenecks at both widths, hallway at 1.22 m) the start and goal differ
from the parent, so the pairs are seed-matched, not state-matched, as in the 0.0.8 plant
comparison.

| Result row | Comparison and default reading |
| --- | --- |
| Width level, per planner | Completion, collision and timeout rate of each planner at each of the three levels, equal-weighted over the seven cells of a level, and the paired differences 1.80 m − scaled, 1.22 m − scaled and 1.22 m − 1.80 m. Call a planner width-sensitive when its completion falls by at least two points, or its collision rate rises by at least one point, from scaled to 1.22 m and the interval excludes zero. |
| Clearance ratio, per family | Each planner's completion at the three clearance ratios of a family, as a three-point curve with intervals. Read a family as width-limited for a planner when completion falls at both steps (scaled to 1.80 m, 1.80 m to 1.22 m) by at least two points; otherwise report the curve without a trend claim. Pool families only after the per-family curves are shown. |
| Guard effect | Not computed since 2026-12-14: `_main` no longer runs `ppo` and `guarded_ppo`, its only guard contrast. `_main` runs both hybrids with the hard guard on and has no guard-off hybrid arm, so the hybrid guard effect is not computed for this arm; the guard-off hybrid arms of RQ3 do not run these cells. |
| Goal completion near the edge | The arm runs with the #10776 fix (amendment "goal completion near the rectangle edge" and the arrival-radius amendment below): a route also completes within 0.20 m of its sampled target. Report per planner and level how many successes completed by that radius rather than by entering the rectangle, and, separately, the timeouts that ended within 1.5 m of the target outside the rectangle, which the fix does not remove when a planner stops farther away (the hybrid terminal-waypoint case, [#10779](https://github.com/ll7/robot_sf_ll7/issues/10779)). The goal rectangles keep their parents' size and orientation and move only sideways with the route, and the goal policies are the parents', so the sampling of target points along the route is the same at all three levels. |

Intervals, draws, analysis seed and thresholds are those of the comparisons section: paired
95% percentile bootstrap over seed pairs, resampled jointly across planners and cells, 300
draws with seed 1001. Report every row, including inconclusive ones. These rows form an
addendum and enter no pooled main rate or ranking.

Development smoke, 2026-12-11: seeds 1001-1002, two cells per family
(`classic_doorway_low_norm180_v1`, `classic_doorway_high_norm122_v1`,
`classic_bottleneck_low_norm180_v1`, `classic_bottleneck_high_norm122_v1` and both hallway
cells), ORCA and the continuous hybrid; 24 episodes ran through the camera-ready runner and
are not part of any reading.

Revised on 2026-12-12, before any evaluation run of this arm: the arm follows the amendments
on the 0.35 m robot radius and the 0.20 m arrival radius and copies `_main`'s final planner
configurations. The passage widths are unchanged. Applied to the 0.35 m robot, the route rule
above no longer moves the route in the 1.80 m doorways and moves every other moved route 0.10 m
less. The development smoke above used the earlier geometry and the 0.45 m robot.

## Force from the robot to pedestrians

These reporting choices are fixed before opening the sealed results. The primary measure is
episode impulse while the robot moves. Episode impulse (`robot_force_impulse_total`, m/s) sums
the recorded acceleration magnitudes over pedestrians and steps and multiplies by the step
duration. The analysis splits each episode's steps by the robot speed in the per-step
trajectory record. A step counts as at rest when the robot is slower than 0.05 m/s, the rest
speed that contact attribution uses, and as moving otherwise. Report the impulse over the moving
steps first, with the total and the at-rest impulse next to it and the at-rest share of the
total. The secondary measure is episode peak (`robot_force_peak`, m/s²), the largest recorded
acceleration magnitude. A recorded peak more than 10⁻⁹ m/s² above the 2.9 m/s² cap is an
evidence failure.

The moving part became the primary reading on 2026-12-10, before any evaluation result was
opened. A pedestrian who waits in front of a stopped robot receives the full robot force at
every step. In the development bug hunt (finding F2), most of the impulse of the planners that
stop often fell on steps with the robot standing still, and the planner order by total impulse
reversed once those steps were left out. A robot that stops for a pedestrian should not receive
the worst comfort score for stopping. The at-rest part keeps the force on waiting pedestrians
in view.

The plan does not report the share of episodes whose peak reaches the cap (finding F3). The
recorded force already includes the pedestrian's heading weight, and the per-step records do not
keep the pedestrian and robot velocities the force law used, so they cannot show whether the
cap bound before the weight.

For each planner and measure, take the mean across seeds within each scenario, then give each
scenario mean equal weight. For impulse and peak, also give the median and 90th percentile of
the individual episode values. Include recorded zeros in every summary. Report how many episodes
are missing a force trace or a per-step record and exclude them from the summaries that need
it. Keep comfort events as a diagnostic, split like impulse into moving, at-rest and total
parts. Under ruling R45, an event is a pedestrian-step with a recorded robot-only force
magnitude strictly above 2.0 m/s². Comfort exposure divides the events by the episode's
pedestrian-steps.
[R45 definition](../../docs/release/0.2.0/interaction_comfort.md)

In the analysis of 7,980 development-seed episodes, the Spearman rank correlation between impulse
and minimum gap was −0.79. Impulse and peak had a correlation of 0.985 across all episodes and
0.89 among episodes with a nonzero robot force. Durations above the thresholds tested had rank
correlations of 0.90–0.97 with impulse. The development analysis supports keeping impulse as the
main measure and peak as the secondary measure.

## Retrained learned planners

Declared on 2026-12-10, before any retraining run started. This section fixes how the retrained
PPO policies are chosen and compared. It adds an addendum to the results and leaves the main
comparisons, their thresholds and their default readings unchanged.

The selected v3 and v4 policies were trained with grid v1, which draws pedestrians with a
0.35 m radius. The retrained and replacement comparisons use that same grid. For a future
retrain with the pedestrian body radius in the grid, set
`scenario_overrides.occupancy_grid.observation_version: v2` in the campaign used for both
training and evaluation.

Two arms retrain simple PPO on the frozen 0.2.0 world. Each arm trains twice, once per master
seed. A master seed is the single number from which a run derives all of its random training
streams. The masters were drawn at random from 100000–199999, and each run records its master in
its training layout journal and startup log.

| Arm | Recipe | Reward | Master seeds |
| --- | --- | --- | --- |
| v3 (control) | [`expert_ppo_release_contract_b_v0_2_0.yaml`](../training/ppo/expert_ppo_release_contract_b_v0_2_0.yaml) | `route_completion_v3` | 198788, 112686 |
| v4 | [`expert_ppo_release_contract_b_v0_2_0_impulse.yaml`](../training/ppo/expert_ppo_release_contract_b_v0_2_0_impulse.yaml) | `route_completion_v4` | 161496, 123267 |

The v3 arm is the control: the B1002 recipe with only the world changed to 0.2.0. The v4 arm
differs from it only in the reward, which adds a comfort cost proportional to the force impulse
the robot applies to pedestrians.
[#10712](https://github.com/ll7/robot_sf_ll7/pull/10712) ·
[#10731](https://github.com/ll7/robot_sf_ll7/pull/10731)

Checkpoint selection uses development seeds only. The candidates are the checkpoints saved at the
recipe's periodic evaluations of one training run. Each candidate is scored on that periodic
evaluation: 100 episodes over the B1002 training scenes with the development seed list in
[`ppo_release_contract_dev_eval_seeds.yaml`](../training/ppo/ppo_release_contract_dev_eval_seeds.yaml).
Select the candidate with the most successes. If other candidates come within five successes of
it, select the one among them with the fewest collisions; a remaining tie goes to more successes,
then to the earlier training step. This gives one selected policy per master seed: two per arm and
four in total. The same rule, applied to the four selected policies, chooses the weights that
replace the old weights as described under inputs above. The original round required the
evaluation seeds to stay sealed until all four policies were selected. Every retraining round
uses only development seeds for selection.

Run all four selected policies as simple PPO on the `_main` configuration with the frozen
evaluation seeds. An arm's value on a measure is the mean of its two policies. Its master-seed
spread is the absolute difference between those two policies on the same measure, and shows how
far two trainings of the same recipe land apart. Two paired comparisons use these runs:

| Result row | Comparison and default reading |
| --- | --- |
| Retrained vs transfer | Each of the four selected policies against PPO with its existing weights in `_main`. Read collision rate alongside completion. A completion gain with a flagged collision increase is not an improvement. Since 2026-12-14 `_main` has no old-weight PPO, so the analysis reports this row as not available. |
| v4 vs v3 | The difference v4 − v3 of the arm values for completion, collision and force impulse (the primary force measure above), each with its interval and next to the master-seed spread of both arms. Read a difference as an effect of the reward only if it exceeds the larger of the two spreads; for completion and collision it must also meet the thresholds of the comparisons section. Otherwise read it as no evidence that the comfort cost changes outcomes. |

The analysis reads the addendum run with `--comparison ppo_retrained`. Its planner keys are
`ppo_retrained_v3_a`, `ppo_retrained_v3_b`, `ppo_retrained_v4_a` and `ppo_retrained_v4_b`, one per
master seed in table order, and the old-weight arm is `ppo` in `_main` (added 2026-12-10, before
any evaluation result was opened).

Both comparisons use the pairing, bootstrap intervals and thresholds of the comparisons section.
The plan states no multiplicity correction. Its thresholds guide interpretation and no row is a
significance test, so no correction is applied. Report every row of both comparisons, including
inconclusive ones. These rows form an addendum. They change neither the rows nor the readings of
the main comparisons.

## First pedestrian contact

Added on 2026-12-10, before any evaluation result was opened. Each episode records the class
of its first pedestrian contact: `active`, `passive` or `passive_friendly`
([recording rules](../../docs/release/0.2.0/recording.md)). For each planner in `_main`, report
the count of each class with two denominators: all registered episodes and the episodes with a
pedestrian collision. An episode with a pedestrian collision but no contact record counts as a
missing record, separate from an episode without pedestrian contact. These counts are a
diagnostic: they support no ranking claim, and the collision rate still counts every recorded
contact.

### Impact speed at first contact

For each planner and campaign arm, report the speed of the first robot–pedestrian contact in
each episode. Use the first pedestrian event in the time-ordered collision records. If several
pedestrians make contact on that step, the record uses the nearest one. The recorded speed is
the magnitude of the difference between the robot's and pedestrian's velocities during that
simulation step.

The descriptive bins are below 0.5 m/s, 0.5 to below 1.0 m/s, 1.0 through 1.5 m/s, and above
1.5 m/s. The boundaries at 1.0 and 1.5 m/s use two speeds tested by
[Paez-Granados and Billard (2022)](https://doi.org/10.1038/s41598-022-09349-9). The 0.5 m/s
boundary gives more detail at low speeds. These bins describe speed alone. Injury risk also
depends on factors such as robot mass and the part of the body struck.

A contact with no usable speed enters `unknown_speed`, including older episodes that report a
pedestrian collision without a collision record. In `analysis.json`, `contact_severity` shows
counts and shares of all first pedestrian contacts, including contacts with unknown speed.
With zero contacts, counts are zero and shares are `null`. The counts also appear in `tables.md`.

## Perfect perception

Added on 2026-12-11, before any outcome of this arm existed. In `_main` each planner sees only
the pedestrians that the visibility model lets through: those within 10 m that no wall and no
nearer pedestrian hides, plus a pedestrian lost from view for at most 0.5 s. The `_perfect_perception`
arm repeats `_main` with only that model switched off, so every planner sees every pedestrian.
Everything else stays the same: the 10 planners, the 57 scenarios, the 30 sealed evaluation
seeds and the registered count of 17,100 episodes. The 0.0.8 plant comparison changes the
perception together with the plant; this arm isolates the perception.

Pair each planner's rows with its `_main` rows on identical scenario and seed keys. Switching
the visibility model off changes no step-zero state, so every pair is state-matched by
construction. Report, per planner, the paired difference perfect perception minus implemented
perception in completion and collision rate (and, as in the other paired readings, pedestrian
and wall collision and timeout), with the paired bootstrap intervals and the thresholds of the
comparisons section: flag a completion or timeout shift of at least two percentage points and
a collision shift of at least one point when its interval excludes zero, and report every
collision increase with its interval.

| Result row | Comparison and default reading |
| --- | --- |
| Gain from perfect perception | Completion higher or collision lower under perfect perception, flagged. The visibility model costs this planner measurable performance; its `_main` result is the result under limited view, not its best case. |
| No flagged shift | Below the thresholds or an interval spanning zero. The data show no meaningful cost of limited view for this planner; say so as inconclusive about a small effect. |
| Loss from perfect perception | Completion lower or collision higher under perfect perception, flagged. Report it as observed; do not explain it without a trace inspection. |
| Goal planner | It reads no pedestrian, so its rows must agree in every pair. Any difference marks a run or determinism fault and stops the reading of this arm. |

As a mechanism statistic, report for each planner the share of decision steps in its `_main`
rows with at least one pedestrian within 10 m that is absent from its observation. The runner
writes the per-pedestrian visibility label into every trajectory record, so this needs no
replay. Absent pedestrians beyond 10 m are counted separately as range only. The statistic is
descriptive and has no threshold.

The analysis reads the arm with `--comparison perfect_perception`. These rows form an addendum:
`_main` stays the reported condition, and this arm changes neither the rows nor the readings of
the other comparisons.

## Not computed for 0.2.0

Added on 2026-12-10, before any evaluation result was opened. The analysis computes no variance
decomposition of outcomes by planner and scenario family for 0.2.0, so no claim about such
shares is made for this release. It computes no composite index (SNQI) for 0.2.0, so no claim
about a composite ranking is made for this release.

## Amendment 2026-12-11: goal completion near the rectangle edge

**Defect.** Found after evaluation outcomes were opened. Every cell of the 0.2.0 and 0.0.8
release matrices scores a route as complete when the robot centre enters the goal rectangle (`goal_zone_entry_v1`). The
robot's final target point is sampled anywhere inside that rectangle
(`footprint_clearance_v1`), including a few centimetres from its edge. A planner that stops at
its goal tolerance short of such a point never enters the rectangle, and the episode is scored as
a timeout although the robot reached its target. The width-scaled cells, whose rectangles are
0.4 m across the route, are hit hardest.
[#10776](https://github.com/ll7/robot_sf_ll7/issues/10776)

**Fix.** A route now also completes when the robot centre comes within 0.25 m of its sampled
target point; entering the rectangle still completes it. The same 0.25 m applies to every
planner. It is the largest configured stopping tolerance in the 0.2.0 roster: `goal_tolerance`
of Prediction Planner, Social Force, SocNav sampling, SA-CADRL, both hybrids, Guarded PPO,
Predictive CEM and Risk DWA; Goal, ORCA and PPO have no stopping tolerance. A sampling margin
of 0.25 m to every edge was rejected because it cannot fit a rectangle 0.4 m wide. Gymnasium
reset metadata records the rule in `success_definition.v2` with `target_tolerance_m: 0.25`.

**Reruns.** With only the #10780 scoring change, the new rule can only end an episode earlier,
and only when the robot passes within 0.25 m of its target while outside the rectangle.
Every scenario of both matrices admits such
targets for some seeds
([`check_issue_10776_goal_target_exposure.py`](../../scripts/validation/check_issue_10776_goal_target_exposure.py)),
so no cell is unaffected and every cell is rerun. Each frozen campaign is rerun in full on the
same sealed seeds with the fixed code:

| Campaign | Episodes rerun |
| --- | ---: |
| `_main` | 17,100 |
| `_legacy_plant` | 14,400 |
| `_speed_spread` | 17,100 |
| `_legacy_planner_caps` | 17,100 |
| `_rq3_P1` | 13,680 |
| `_rq3_P0` | 12,000 |
| `_ppo_replacement`, `_ppo_retrained` (not yet run) | 3,420 and 6,840 |
| P0r, perfect-perception and normal-width arms (not yet run; #10773, #10777, #10778) | all, with the fixed code |

The not-yet-run arms simply run with the fixed code. When a rerun uses the frozen commit with
only this fix added, each episode whose original trace never came within 0.25 m of its target
outside the rectangle must reproduce the original `termination_reason`, `outcome`, `steps` and
simulation-derived values in `metrics`, including time to goal and collision counts. Compare
those fields directly so timestamps, runtime measurements and provenance stay outside the check.

**What the fix does not change.** The hybrid timeouts on `francis2023_narrow_hallway_scaled_v1`
that led to #10776 stay. There, the hybrid never gets within 0.25 m of its target, because
within 0.9 m of its final waypoint it steers toward an absent next waypoint. That is a planner
defect, decided separately.
[#10779](https://github.com/ll7/robot_sf_ll7/issues/10779)

**Reporting.** The corrected runs are the primary results. The original runs are kept unchanged
in the release records and reported as a recorded deviation from this plan, with this amendment
as its reason. The comparisons, thresholds and default readings above stay as declared.
The RQ3 comparison with the published 0.0.8 results discloses the different completion rules
because a reported completion difference can include a scoring-rule effect.

**Rectangle-based diagnostics.** The shortest-path reference for `path_efficiency` and
`time_to_goal_ideal_ratio` still ends at the rectangle. A completion outside the rectangle can
end at most one arrival radius away in straight-line distance (0.25 m for #10780 alone and
0.20 m under the [later amendment](#arrival-radius-amendment-2026-12-11)). If the travelled
path and the straight segment from its endpoint to the sampled target lie in the reference
free space, the rectangle reference can exceed the travelled length by at most that radius.
A stop outside the rectangle can
therefore yield `path_efficiency > 1` and set `path_efficiency_reference_violation`. The ideal
time in `time_to_goal_ideal_ratio` also uses the rectangle distance, so the ratio describes
performance against that reference. The 0.2.0 campaign and RQ3 analyses use other endpoints.

## Arrival-radius amendment (2026-12-11)

This amendment was made after evaluation outcomes were opened. For 0.2.0, a route completes
when the robot centre enters the goal rectangle or comes within 0.20 m of its sampled target.
Each planner with a stopping tolerance uses 0.20 m. For both hybrids this holds in the
`…_release_0_2_0_derived.yaml` candidates that every arm on the 0.2.0 robot runs and in the
`…_release_0_2_0_uniform*.yaml` candidates that `_legacy_plant` and the RQ3 runs keep.
The 0.20 m value follows the Husky A200 `xy_goal_tolerance` setting. The previous 0.25 m planner
tolerance has no recorded source.
[Husky planner settings](https://github.com/husky/husky/blob/41e15d283a8d955938204e79554a875264417bb9/husky_navigation/config/planner.yaml#L23-L26) ·
[Sidewalk design, §4](../../docs/scenario_norm_set_v0_2_0.md#4-goal-zones-and-arrival-radius)

This amendment supersedes the 0.25 m arrival and stopping tolerances in the #10776 amendment
above. Runs using the 0.20 m settings supply the primary 0.2.0 results.
The lower planner tolerances can change behaviour within 0.25 m of a goal or, for Guarded PPO,
an active waypoint, so an episode can continue and end differently, including in a collision.
The [maintainer ruling on #10785](https://github.com/ll7/robot_sf_ll7/pull/10785#issuecomment-7633760171)
is the authority for this amendment in `dev`. The author confirms or reverts the 0.20 m choice
through domain approval on the final `dev` → `main` PR.

## Amendment 2026-12-11: robot radius 0.35 m and radius sensitivity series

The main robot becomes a disc of radius 0.35 m, half the 697 mm length of a Starship-class
sidewalk delivery robot (697 × 569 mm). The earlier 0.45 m disc was the circle around that
footprint. The reason is new information on real vehicle dimensions and on passage norms,
not any outcome. Every 0.2.0 configuration that copies `_main` now uses 0.35 m; the 0.0.8
plant comparison keeps its 1.0 m robot.
[Science Museum Group collection record, length 697 mm, width 569 mm](https://collection.sciencemuseumgroup.org.uk/objects/co8697500/starship-technologies-self-driving-delivery-robot) ·
IEEE Robots Guide, entry "Starship"

**Results already seen.** Results of the 0.2.0 campaigns with the 0.45 m robot were seen
before this amendment was written. The series below keeps 0.45 m as one of its radii; its
readings are fixed here, before any run at the other radii.

**Radius sensitivity series.** Three arms rerun `_main` with only the robot radius changed:
`_radius_030` (0.30 m), `_radius_040` (0.40 m) and `_radius_045` (0.45 m). Each has the same
scenario list, planners, horizons and seed-set file as `_main`: 10 planners × 57 scenarios ×
30 seeds = 17,100 episodes per arm, 51,300 for the three. A test allows no other difference
from `_main`. The series replaces any comparison with the 1.0 m plant of 0.0.8 in the thesis.
The scenario geometry is the same in every arm. The width-scaled cells keep the openings
they were scaled for with the 0.45 m robot, so they leave more room at smaller radii.

**Impassable doorway probe.** The 0.80 m opening lets a 0.70 m disc through. The probe now
has to block every disc of the series and still let its pedestrian (0.28 m body radius)
pass the authored-pose check, which needs 0.56 m. The earlier rule, 0.05 m of overlap per
side, would need an opening below 0.50 m for the 0.30 m disc and so cannot hold together
with the pedestrian. The opening is therefore set from the smallest radius in the series:
0.30 m + 0.28 m = 0.58 m, which leaves 0.01 m of overlap per side for the 0.30 m disc
(0.06 m at 0.35 m, 0.16 m at 0.45 m) and 0.01 m of clearance per side for the pedestrian.
The spawn and route gates verify the declaration at each radius. The probe stays out of
completion rankings as before.

**Registered reading of the series.** For each planner, report completion, collision and
timeout rates at 0.30, 0.35, 0.40 and 0.45 m with the pairing, intervals and thresholds of
the comparisons section, each radius against `_main` on the same seeds. Flag a shift by its
thresholds; otherwise read it as no evidence that radius changes that outcome in this range.
Then ask whether the planner order on completion changes across radius, with the
ranking-reversal rule of the speed-spread row: a reversal needs an adjacent planner pair
whose order switches with a completion gap of at least two points at both radii and both
paired gap intervals excluding zero. Read collision rate alongside completion for every
planner. PPO and guarded PPO do not run in these arms (amendment of 2026-12-14).

**Learned planners.** PPO and the inner guarded PPO policy are retrained at 0.35 m with the
recipes [`expert_ppo_release_contract_b_v0_2_0_radius_035.yaml`](../training/ppo/expert_ppo_release_contract_b_v0_2_0_radius_035.yaml)
and [`expert_ppo_release_contract_b_v0_2_0_impulse_radius_035.yaml`](../training/ppo/expert_ppo_release_contract_b_v0_2_0_impulse_radius_035.yaml).
They change only the training world and the policy ID. Selection and replacement follow
"Retrained learned planners" unchanged, with new masters drawn from 100000–199999 and logged
by each run. The weights trained at 0.45 m keep their recipes, which now name the
`_radius_045` world they were trained in.

## Amendment 2026-12-11: hybrid thresholds derived for the 0.35 m robot

Both hybrids slow down or stop at set distances from people and walls. Four of these
distances follow from the size and braking of the robot they were written for: the 0.0.8 robot
with a 1.0 m radius, 0.4 m pedestrians and 1.0 m/s² braking. Following the maintainer's ruling of
2026-12-11, they are recomputed with the same formulas for the 0.2.0 robot (0.35 m radius, 0.28 m
pedestrians, 2.5 m/s² braking, one 0.1 s step of reaction), and no planner is tuned. A speed level
must lie beyond the stopping distance of the speed allowed above it, `v × 0.1 s + v² / (2 × 2.5 m/s²)
+ 0.1 m`, rounded up to 0.05 m: the stop level stays 0.15 m (0.12 m for 0.15 m/s) and the slow
level falls from 0.35 m to 0.25 m (0.23 m for 0.6 m/s). The moderate level keeps the 2.0 m
centre distance of the older hybrid, so its gap between body surfaces rises from 0.6 m to
2.0 − 0.35 − 0.28 = 1.37 m. The lowest wall distance at which the static escape aids may act is the
robot radius, measured from the robot centre: 1.0 m becomes 0.35 m. With 1.0 m these aids could
never act for a 0.35 m robot: they start only when the robot centre is no more than 0.28 m beyond the
robot radius from a wall (its 0.05 m or 0.20 m safety margin plus at most 0.08 m). The same formulas return the frozen values for the 0.0.8 robot, so
`_legacy_plant` keeps its candidates. Its hybrids therefore differ from main in three of the four distances,
as Prediction Planner, Predictive CEM and Risk DWA already differ by plant-specific
configurations. Every arm on the 0.2.0 robot runs the
`hybrid_rule_v4_fast_progress_static_escape{,_continuous}_s30_h600_release_0_2_0_derived.yaml`
candidates, and the radius arms keep the 0.35 m values so that only the robot changes; the RQ3 runs
keep their pinned candidates. The other eight planners read robot radius, pedestrian radius and
braking from the simulated world at run time. Their remaining distance and time limits have no
recorded formula and stay unchanged. SocNav sampling's 1.6 m near-field distance was derived from
the 0.0.8 sizes, but it only scales a pedestrian push that the release configuration switches off.
Every planner runs at 0.35 m without retuning, so none uses the development-seed tuning budget
(seeds 1001–1200, at most 20 configurations).
No evaluation outcome was used; a development check on seeds 1001–1005 only confirmed that both
hybrids run.
`tests/benchmark/test_derived_planner_thresholds_v0_2_0.py` recomputes each value.

## Amendment 2026-12-11: perception-noise and latency arms

Added on 2026-12-11, before any outcome of these arms existed. The two arms test errors in observed
pedestrian positions and delays in applying commands. Each repeats `_main` with one
setting changed and keeps the 10 planners, the 57 scenarios, the horizons and the 30 sealed
evaluation seeds: 17,100 episodes per arm, 34,200 for the two. A test allows no other difference
from `_main`. The values follow the maintainer ruling of 2026-12-11.

**Perception noise, `_obs_noise_010`.** Every pedestrian position that the visibility model passes
to the planner gets independent Gaussian noise with a standard deviation of 0.10 m on each axis
(`observation_visibility.tracking_noise_std_m: 0.10`). A fresh draw is made at every decision
step, so the error does not persist from one step to the next. A pedestrian kept in view by the
0.5 s memory keeps its last noisy position. Pedestrian velocities in the observation stay exact:
the arm changes only the position. The noise comes from its own random stream, derived from the
episode seed and separate from the simulation's streams, so a rerun with the same seed repeats
every draw and the simulated world starts from the same state as in `_main`. The register entry
F-15 states `_main`'s zero noise; this arm differs from it in that value only.

**Latency, `_latency_200ms`.** Each planner command reaches the robot 200 ms after the planner
issues it (`simulation_config.action_latency_ms: 200.0`), which is two 0.1 s control steps. The
robot holds still for the first two steps while the delay fills. For the differential-drive robot
the delayed command is the planner's speed and turn-rate setpoint, converted to an acceleration at
the step that applies it. The delay has no random part, and each episode records it in
`action_latency`.

**Registered reading.** Pair each planner's rows with its `_main` rows on identical scenario and
seed keys; neither treatment changes the step-zero state, so every pair is state-matched. Report,
per planner and arm, the paired difference arm minus `_main` in completion and collision rate
(and pedestrian and wall collision and timeout) with the paired bootstrap intervals and the
thresholds of the comparisons section: flag a completion or timeout shift of at least two
percentage points and a collision shift of at least one point when its interval excludes zero,
and report every collision increase with its interval. A flagged loss shows sensitivity to position noise
in the noise arm or to command delay in the latency arm. Without a flagged shift, the evidence
for a small effect is inconclusive. The Goal planner reads no pedestrian, so
its noise-arm rows must agree with `_main` in every pair; any difference marks a run or
determinism fault and stops the reading of that arm. These rows are an addendum: `_main` stays
the reported condition.

## Amendment 2026-12-11: pedestrians that do not give way

Added on 2026-12-11, before any outcome of these arms on the evaluation seeds existed. A
development smoke on seeds outside the evaluation set checked only that both arms run and
repeat exactly. Outcomes of other 0.2.0 configurations were seen before this amendment.

In the main campaign and its arms, each pedestrian reacts to the robot. It predicts the
time to collision from the positions and velocities of both bodies and steps aside or slows
down when contact is less than 3 s away
([pedestrian clearance around the robot](../../docs/release/0.2.0/pedestrian_robot_avoidance.md)).
It perceives the robot at once and through walls. A planner that relies on pedestrians
giving way can therefore look better than it would among people who do not notice the
robot. Two arms measure how much of each planner's result depends on that yielding:

- `_ped_inattentive` repeats `_main` with the robot force switched off
  (`prf_config.is_active: false`). Pedestrians then ignore the robot: they neither steer
  around it nor brake for it when it stands still. Their goals, walls and the forces
  between pedestrians stay as in `_main`, and body contact still counts as a collision.
- `_ped_late_reaction` repeats `_main` with pedestrians reacting to the position and
  velocity the robot had 0.5 s earlier (`pedestrian_robot_reaction_delay_s: 0.5`, five
  0.1 s steps). During the first 0.5 s of an episode they react to the robot's starting
  state. Braking for a robot at rest still uses its current position. The 0.5 s is a
  sensitivity value, not a measured reaction time.

The arm delays the reaction instead of shortening its range because the time-to-collision
force has no distance range: it starts when contact is predicted within 3 s, and the
loader refuses a range setting for this force. Shortening the 3 s horizon would change the
force model itself and need a value without a source. The delay leaves the force unchanged
and shifts only the robot state that pedestrians react to.

Each arm keeps the 10 planners, the 57 scenarios, the 30 sealed evaluation seeds and the
registered count: 17,100 episodes per arm, 34,200 for both. A test allows no other
difference from `_main`. Neither setting acts before the first planner action, so every
pair is state-matched by construction.

Pair each planner's rows with its `_main` rows on identical scenario and seed keys. Report,
per planner, the paired difference arm minus `_main` in completion, collision (pedestrian
and wall) and timeout rate, with the paired bootstrap intervals and thresholds of the
comparisons section. The analysis reads the arms with `--comparison ped_inattentive` and
`--comparison ped_late_reaction`.

| Result row | Default reading |
| --- | --- |
| Collision higher or completion lower in the arm, flagged | The planner's `_main` result depends on pedestrians giving way. Report the shift next to its `_main` result. |
| No flagged shift | The data show no meaningful dependence on yielding for this planner; say so as inconclusive about a small effect. |
| Collision lower or completion higher in the arm, flagged | Report it as observed; do not explain it without a trace inspection. |
| Goal planner | It ignores pedestrians, so its shift shows how many collisions the pedestrians' own avoidance prevents. Read the other planners' shifts against it. |

These rows form an addendum: `_main` stays the reported condition, and these arms change
neither the rows nor the readings of the other comparisons. The setting
`pedestrian_robot_line_of_sight` (default off) removes the robot force for a pedestrian
whose straight line to the robot centre crosses a wall. No arm uses it.

## Amendment 2026-12-11: constant-velocity predictor arm

Withdrawn on 2026-12-14: every roster now uses the constant-velocity predictor, so the arm would
repeat `_main` (see the amendment of that date). The text below records the original arm.

Prediction Planner and Predictive CEM forecast pedestrians with learned checkpoints trained in
the 0.0.8 world (pedestrian radius 0.4 m, robot radius 1.0 m) on data from a collector that
rotated pedestrian velocities twice, a defect fixed in `da0d2c9ea` without retraining. In a
development measurement on held-out scenario families (development seeds only; not benchmark
evidence), simply extrapolating each pedestrian's current velocity predicted the positions
0.8 s ahead more accurately than these checkpoints and than every retrained variant so far.
The `_pred_cv` arm therefore runs `_main` restricted to these two planners, each with only
`predictive_pedestrian_predictor: constant_velocity` added to its final 0.2.0 configuration: the
planner extrapolates at constant velocity over the same 8 × 0.1 s horizon and loads no
checkpoint. Everything else equals `_main`, including the 0.20 m stopping tolerance: 2 planners ×
57 scenarios × 30 sealed seeds = 3,420 episodes; a test builds both planners as the runner does
and allows no other difference. Results of the 0.2.0 campaigns with the
learned predictors were seen before this amendment was written, but its reading is fixed
before any outcome of this arm exists. Pair each planner's rows with its `_main` rows on
identical scenario and seed keys and report constant velocity minus learned predictor in
completion, collision and timeout rate, with the intervals and thresholds of the comparisons
section (`--comparison pred_cv`). For each planner, a flagged completion gain or collision
decrease without a flagged loss in the other measure is evidence for constant velocity; a flagged
completion loss or collision increase without a flagged gain is evidence for the learned
predictor; flagged shifts in opposite directions are reported as a trade-off. No flagged shift is
no evidence of a difference and, as in the comparisons section, inconclusive about a small effect;
it does not show that the two predictors perform alike. The arm is an ablation: `_main` keeps the
learned predictors as its reported condition whatever the arm shows, and changing a default is a
separate, dated decision. If that decision is taken without a flagged difference, choosing
constant velocity, which needs no checkpoint, is a preference for the simpler predictor under
uncertainty, not a finding of equal performance. A retrained checkpoint takes the place of the
learned predictor in this reading only after its ADE and FDE on the held-out families are both
strictly lower than those of constant velocity; a tie on either does not qualify, and an
evaluation without valid target points is refused (`gate_passes` in
`scripts/training/predictor_v0_2_0_retrain.py`). Revised on 2026-12-12, still before any outcome
of this arm existed: the two configurations now copy `_main`'s final ones, the retrain gate
refuses ties and empty test data, and the no-shift case reads as inconclusive.

## Amendment 2026-12-14 (post hoc): seed-holdout gate for the retrained predictor

Written on 2026-12-14 after the family-holdout result was known. The previous amendment admits a
retrained predictor only if it beats constant velocity on held-out scenario families. The retrain
under that gate
([`predictor_v0_2_0_world_residual.yaml`](../training/predictive/predictor_v0_2_0_world_residual.yaml),
model `predictive_v0_2_0_world_v1`) failed it. On its eight held-out families (16 scenarios),
constant velocity was more accurate: ADE/FDE 0.0231/0.0550 m against 0.0282/0.0668 m. A variant
with the same settings, trained on all 57 scenarios, was more accurate than constant velocity on
development seeds 1151–1200 over all 57 scenarios: 0.0241/0.0541 m against 0.0278/0.0641 m. The
variant was chosen after the first result and ran outside a checked-in recipe. Both results are
development findings, not benchmark evidence.

The family holdout measures transfer to scenario families the predictor has never seen. The 0.2.0
campaigns do not need that transfer: both planners use the predictor on the same 57 scenarios,
only with sealed seeds. The retrained PPO policies are likewise trained on the campaign's scenes
and evaluated on sealed seeds. The predictor gate therefore holds out seeds instead of families.
The recipe
[`predictor_v0_2_0_world_all57.yaml`](../training/predictive/predictor_v0_2_0_world_all57.yaml)
(model `predictive_v0_2_0_world_all57_v1`) trains, validates and tests on all 57 scenarios with
disjoint seeds from the training band. Its other settings are those of the family-holdout recipe.

Gate, fixed before this recipe's run: its checkpoint replaces the learned predictors of both
planners only if its ADE and FDE are both strictly lower than those of constant velocity on the
same windows, both on the recipe's seed-holdout test set and on development seeds 1151–1200 over
all 57 scenarios. As before, a tie on either error does not qualify, and an evaluation without
valid target points is refused. This gate replaces the family-holdout condition at the end of the
previous amendment. The other readings of that amendment stay unchanged.

Reopen this choice if a predictor passes the family-holdout gate, or if a `_pred_cv` result
favours constant velocity under the reading of the previous amendment.

Note added on 2026-12-14 after this recipe's run, when the amendment "no learned models trained
for another world" was merged: the wave campaigns now run the constant-velocity profiles, so this
checkpoint enters only the learned release profiles `prediction_planner_release_v0_2_0.yaml` and
`predictive_cem_release_v0_2_0.yaml`, for a later retrained-predictor campaign. With `_pred_cv`
withdrawn, its reopen condition applies to the paired comparison of that campaign with `_main`,
whose two predictive planners use constant velocity. The gate above is unchanged.

## Amendment 2026-12-12: a nearer route target for `sacadrl`

The 0.2.0 `sacadrl` planner gives its learned model a target up to 5 m ahead on the
route segment leading to the active waypoint. Some development routes gave the model
a waypoint 22 m away. SocNavBench uses local targets about 4–7 m ahead. In paired
development runs, wall contacts fell from 60 to zero across the empty 2.50 m corridor
and the width-scaled hallway, and completions in the corridor with an off-centre
pillar rose from 26 of 30 to 30 of 30. A 3 m look-ahead gave the same results. The
navigator keeps the waypoint order and the existing arrival rule.
[SocNavBench, section 4.1](https://arxiv.org/abs/2103.00047)

## Amendment 2026-12-12 — denser pedestrian traffic

We added `_density_high` after evaluation outcomes were opened to test whether denser crowds
change the order of planners by completion rate. Only background pedestrian density changes.
In the 25 scenarios with a background crowd, the Classic low, medium and high settings rise
to 0.30, 0.40 and 0.50 pedestrians/m² respectively. The Francis scenarios use the same three
levels for `_main` densities of 0.04, 0.06 and 0.08–0.21 respectively. Inverting the three densities
gives 3.33 and 2.50 m² per walker at walkway level of service C and 2.00 m² at D
([FHWA, Table 4](https://www.fhwa.dot.gov/publications/research/safety/pedbike/98107/section3.cfm)).
The simulator uses `simulation_config.ped_density` to set the starting count. It multiplies
density by the area of [3 m wide route strips](../../robot_sf/ped_npc/ped_population.py#L561)
or [crowd zones](../../robot_sf/ped_npc/ped_population.py#L702) and rounds up. Local crowding can
therefore differ from the target. For each planner, pair the 25 scenarios with `_main` by
scenario and seed, allowing the starting crowds to differ. Report collision rates alongside
completion and use the paired intervals and ranking reversal rule from the speed-spread
comparison. The 32 scenarios with zero background density serve as unchanged controls.

## Amendment 2026-12-12 — campaign inventory and interpretation

These corrections were made **after evaluation outcomes were opened**. The first runs
with the 0.45 m robot had already exposed the missed completions at the edge of the
goal rectangle. Keep those runs and the recorded deviation alongside the corrected reruns.

**When the choices were made.** On 10 December the revised roster, pairing rules and
policy selection were set before the first evaluation results. On 11 December the
goal correction extended rectangle entry to include the target tolerance. The radius
series replaced the single 0.45 m reference with a 0.35 m reference and three comparisons.
The 0.45 m results were already known when the readings for the other radii were set.
Perfect perception, position noise and command delay were each specified before results
from that arm existed. Their timing claims apply only to those comparisons.

The 11 December threshold decision replaced the uniform 0.0.8 settings in the main
hybrids. Of four distances recomputed, the stop level stayed at 0.15 m after rounding.
The slow level, moderate gap and static escape floor changed. Setting the floor to the
robot radius was an inference from the old setting. The development runs checked that
the hybrids worked. They did not select thresholds. The radius series keeps these
settings fixed. The older plant and the guard and escape study (RQ3) retain their
own controllers.

**Pedestrian body radius.** D-004 sets a nominal radius of 0.28 m and a sensitivity range
from 0.25 to 0.30 m. The two arms use the ends of that range with the same robot, scenarios,
time limits, planners and seed policy as main. The simulator uses the configured radius for
contact, pedestrian forces, clearance metrics and placement. The planner observation reports
the body radius as a number. The grid that existing PPO weights read still draws pedestrians
at 0.35 m, as in main. The Moussaïd wall force still uses distance from the pedestrian centre
to the wall with the same amplitude and decay.

Compare each arm with main on matched scenario and seed keys at each planner. Use the same
outcomes, thresholds and ranking-reversal rule as for the robot radius series. Keep the 0.58 m
doorway in the run inventory as the F-18 robot infeasibility probe. The authored pedestrian leg
has 0.29 m of wall clearance, so the authored-pose diagnostic rejects it at 0.30 m body radius.
The 0.60 m pedestrian diameter also exceeds the opening. Interpret outcomes for that arm with
both the robot and pedestrian constraints in view. The 28-worker files change execution capacity
only and represent the same comparisons.

**Current inventory.** This table supersedes the opening list for run preparation.
Each row names one campaign file by suffix. The parent gives the reference for that
comparison. Counts describe scheduled combinations, including reruns and replacements
that must stay separate. Each campaign uses 30 seeds. The final column counts the registered
keys for the impassable doorway.

<!-- campaign-inventory:start -->
| Suffix | Scope | Parent | Status | Episodes | Probe |
| --- | --- | --- | --- | ---: | ---: |
| `_main` | Reference | Original 0.2.0 | Rerun | 17,100 | 300 |
| `_speed_spread` | Walking speeds | Main | Rerun | 17,100 | 300 |
| `_density_high` | Denser background crowds | Main | Addendum | 17,100 | 300 |
| `_legacy_planner_caps` | Planner speed limits | Main | Rerun | 17,100 | 300 |
| `_radius_030` | Radius 0.30 m | Main | Defined | 17,100 | 300 |
| `_radius_040` | Radius 0.40 m | Main | Defined | 17,100 | 300 |
| `_radius_045` | Radius 0.45 m | Main | Defined | 17,100 | 300 |
| `_ped_radius_025` | Pedestrian body radius 0.25 m | Main | Defined | 17,100 | 300 |
| `_ped_radius_030` | Pedestrian body radius 0.30 m | Main | Defined | 17,100 | 300 |
| `_obs_noise_010` | Position noise | Main | Defined | 17,100 | 300 |
| `_latency_200ms` | Command delay | Main | Defined | 17,100 | 300 |
| `_perfect_perception` | Visibility | Main | Addendum | 17,100 | 300 |
| `_ped_inattentive` | Pedestrians ignore the robot | Main | Addendum | 17,100 | 300 |
| `_ped_late_reaction` | Pedestrians react 0.5 s late | Main | Addendum | 17,100 | 300 |
| `_norm_width` | Passages 1.80 m and 1.22 m wide | Main, width-scaled cells | Addendum | 4,200 | 0 |
| `_norm_set` | Sidewalk widths | Main | Separate protocol | 6,300 | 0 |
| `_ppo_retrained` | Four policies | Main cells | Addendum | 6,840 | 120 |
| `_ppo_replacement` | Two selected-policy entries | Main cells | Addition | 3,420 | 60 |
| `_legacy_plant` | Historical plant | Main on shared tasks | Rerun | 14,400 | 300 |
| `_rq3_P1` | Guard and escape | RQ3 at 0.45 m | Historical rerun | 13,680 | 240 |
| `_rq3_P0` | Guard and escape | P1 on shared tasks | Historical rerun | 12,000 | 0 |
| `_rq3_P0r` | Guard and escape, radius only | P1 with the 1.0 m radius | Defined | 10,800 | 0 |
| `_wave_2` | Further footways | Main | Separate wave | 20,400 | 0 |
| `_main_cvref` | Constant-velocity predictor, two predictive planners | Main | Addendum | 3,420 | 60 |
| `_wave_2_cvref` | Constant-velocity predictor, two predictive planners | Wave 2 | Addendum | 4,080 | 0 |
<!-- campaign-inventory:end -->

The norm set shares the main radius. RQ3 P1 retains its 0.80 m opening and P0 excludes
the probe. Count each registered probe key once. The historical 420 applies only to
the original 14-planner roster. Missing or repeated keys stop analysis.

**Recording and checks.** Record compressed trajectories for the spread, planner-cap
and historical plant comparisons as for main. Without a per-step speed record, the
moving impulse cannot be recovered from total impulse. Keep the shared register digest
and the [comparison receipt](../../docs/release/0.2.0/foundation_identity.md) together.
The receipt checks each declared change and the remaining reference values.

Use each radius suffix without its leading underscore as the comparison name. Compare
each with main using the paired intervals and ranking rule above. Check Goal outcomes
pair by pair for position noise and perfect perception. Opposite changes can cancel
in a mean. A command delay can change even Goal's motion while its view remains current.

**Seed custody.** The 0.35 m round reuses a campaign whose earlier outcomes have been
seen. Keep the evaluation list outside definition review, training and policy selection.
Use the public development list for selection. If overlap needs checking, give the
proposed training split to the evaluation custodian and return only the decision.
Private run preparation, pairing and authorized analysis retain the evaluation list.

**Corrections to earlier wording.** The following replacements preserve the record of
what changed.

| Earlier wording | Corrected wording |
| --- | --- |
| “This plan fixes the comparisons before the first episode.” | “The original plan fixed the comparisons before the first episode. Later amendments record what was already known.” |
| “Actors whose motion defines the encounter keep their authored speed in both arms, or the uniform 1.30 m/s when the scenario gives no explicit speed.” | “Encounter actors keep their authored or uniform speed except in the pillar corridor and crossing plaza, where actors without a speed or role draw a speed from the spread distribution.” |
| “The frozen evaluation seeds stay sealed until all four runs have a selected policy.” | “The original round required the evaluation seeds to stay sealed until all four policies were selected. Every retraining round uses only development seeds for selection.” |
| “Its hybrids therefore differ from main by these four values,” | “Its hybrids therefore differ from main in three of the four distances,” |
| “Two arms ask how much each planner's result depends on a clean, instant view of the world.” | “The two arms test errors in observed pedestrian positions and delays in applying commands.” |
| “A flagged loss means the planner's `_main` result depends on clean or instant perception at this level; no flagged shift reads as no evidence of such a dependence, inconclusive about a small effect.” | “A flagged loss shows sensitivity to position noise in the noise arm or to command delay in the latency arm. Without a flagged shift, the evidence for a small effect is inconclusive.” |

## Amendment 2026-12-12: wave 2 footway encounters

Grid v1 draws pedestrians with a radius of 0.35 m in both frozen 0.2.0 waves.
The main wave 1 world and the wave 2 world use a body radius of 0.28 m for
contact, forces, placement, metrics and the pedestrian list. The legacy RQ3
comparison has its own body sizes in the foundation register.

Added on 12 December 2026, before any wave 2 outcome on the evaluation seeds existed. Two
development checks preceded it, on public development seeds only: a calibration of all 12
planners on seeds 1001 and 1002 with Goal on 1001 to 1010, and a Goal check of the retimed
encounters on 1001 to 1010. They informed the settings and the error margins below and
contribute no episodes. Outcomes of the main campaign and its arms were seen before this
amendment. This section applies only to the [wave 2 campaign](paper_experiment_matrix_v2_h600_s30_benchmark_data_v0_2_0_wave_2.yaml).

**Question.** For each planner, how does switching on a scripted pedestrian encounter change
the share of runs with pedestrian contact on the same footway route? The comparison is event
minus control, separately for each planner and each of the five paired families. Read it
together with success, timeouts and contact with fixed obstacles. A robot can avoid contact by
never reaching the encounter.

**Settings (maintainer decisions of 12 December).** The robot has the main drive in all 68
scenarios, including reverse up to 0.50 m/s (F-12). The script starts or changes a pedestrian's
motion. After that the pedestrian avoids the robot as in the main campaign, in both members of
every pair and in the queue, clutter and approach scenarios. The two oncoming scenarios
`wave_2_non_yielding_1p80` and `_2p50` keep avoidance off. That is the treatment of their
family, and F-14 lists it as the only exception. The arrival rule is the main rule. The
analysis checks both settings in every episode record and refuses the reading on any mismatch.

**Design.** Five paired families (doorway entry, hidden corner, second crossing, leader stops,
leader turns back) each have two widths (1.80 and 2.50 m) and three nominal headways (0.6, 1.0
and 1.6 s). Each event scenario has one `__control` twin in the same run, identical except that
the scripted action is off. Four further families (oncoming walker, queue departure, temporary
blockage, directed approach) have one scenario per width and no control. With 10 planners and
30 seeds this gives 9,000 matched pairs and 2,400 unpaired episodes, 20,400 in total. Several
controls repeat the same inputs across headways, and width and headway also change actor speed
or braking (see the [coverage note](../../docs/footway_scenario_coverage_v0_2_0.md)). The
readings therefore describe these fixed settings, not isolated effects of width or headway.

**Pairing and refusal.** `robot_sf/benchmark/wave_2_analysis.py` pairs each event episode with
its twin on planner key, kinematics and seed, keeping the two hybrid keys apart. It refuses the
reading, naming counts, planners and scenarios but no seed values, when:

- the scenario grid is not exactly 30 pairs and eight unpaired scenarios, or a twin differs
  from its event in anything except its name and the encounter switch;
- any registered episode is missing, extra or duplicated, comes from another commit, or the
  runner reports an invalid run, an unavailable planner, a fallback or a degraded record;
- an event or control lacks its encounter record, the records disagree on family, headway or
  switch, the two random variations differ, or a control fires;
- an episode's recorded reverse limit or pedestrian avoidance differs from F-12 or F-14;
- the step-zero report of `scripts/validation/check_step_zero_seed_pairing.py`, run on the wave 2
  campaign file alone, is missing, covers other seeds or scenarios, or shows a twin whose
  complete reset state (robot pose, goals, pedestrian positions, speeds and groups) or map and
  route digests differ from its event;
- a required outcome value is missing. A missing value never becomes zero;
- the preview, the producer manifest, the episode inventory and the reset report do not all
  record the SHA-256 of the same approved wave 2 campaign file, or one of them records none.
  The approved file is the tracked one; a caller digest for another file is accepted only in
  diagnostic mode.

**Release and diagnostic readings.** The analysis runs in release mode unless the caller asks
for `--mode diagnostic`. A release reading requires, independent of the package, the 10 planner
keys and the seed policy of the tracked wave 2 file (named set `release_eval_0_2_0`, 30 seeds),
an ordered seed list whose digest equals the approved digest the caller passes with
`--approved-seed-sha256` (the form the runner records as `resolved_seeds_sha256`), and an
episode inventory that holds each of the 20,400 registered keys exactly once. Any other package
is refused. A diagnostic reading may cover a subset of planners or development seeds; its
`analysis.json` records `analysis_mode: diagnostic` with a claim boundary, and its tables are
titled as not release evidence.

**Every assigned pair stays in.** Early stops, collisions before the trigger, timeouts and events
that never fire stay in their pair. A planner can prevent a trigger by slowing down, so selecting
fired events would select on the planner's own behaviour. For each planner and family report the
assigned events, how many fired and how many did not, and the recorded response after the
trigger (brake, evade, both or none). These counts are descriptive and never select episodes.

**Outcomes.** Per episode, an indicator for pedestrian contact (`metrics.ped_collision_count > 0`,
any walker, any time) is the primary outcome. Success, contact with a fixed obstacle or wall,
timeout and near miss (`metrics.near_misses > 0`) are secondary. For each planner and family
report both arm counts over the 180 assigned pairs, both rates, the event-only and control-only
counts, and the mean paired difference. To form it, average the six settings within each seed,
then average the 30 seed means. Positive means more of the outcome with the event. Report every
increase in contact, however small. Time to goal is the median paired difference over pairs in
which both runs succeed, with their count. For the unpaired families report absolute counts and
rates per planner, with each width weighted one half.

**Error margins.** Resample seeds jointly across planners, families, both twins and the unpaired
scenarios: 120,000 draws of 30 seed positions with replacement from NumPy `default_rng` with the
campaign's analysis seed. The first 10,000 draws give pointwise 95% percentile intervals. All
draws give Bonferroni-adjusted intervals for the 50 primary differences (10 planners × 5
families) at quantiles 0.05/100 and 1 − 0.05/100. A primary difference is flagged when it is at
least one percentage point, its adjusted interval excludes zero and its seed means vary.
Secondary outcomes and the unpaired families are descriptive. Mark zero-width intervals as
degenerate. No flag means the data cannot show a difference, not that there is none.

The development calibration ran before the retiming and the 0.20 m arrival rule. Its Goal
runs on ten seeds give planning margins. At 30 seeds the
projected pointwise half-width of a family difference in contact is about ±9.4 percentage points
for doorway entry, ±4.9 for the hidden corner, ±4.4 for the second crossing and ±6.2 for the turn
back. The stopping leader showed no variation, which gives no usable margin. The most variable
single setting, the second crossing at 1.80 m and 0.6 s, projects ±22.6 points. Margins for the
other planners can be larger: two seeds cannot size them. The grid stays at 30 seeds per scenario.
A reading that needs ±10 points for every primary difference at once would need a new design
before the freeze.

**Learned planners.** Wave 2 runs no PPO arm: the amendment of 2026-12-14 left the old-weight
PPO and guarded PPO out of every wave. The retraining and replacement campaigns cover the 57
main scenarios only and add no wave 2 row.

**Turn-back at the short headway.** With avoidance on, the walker in the 0.6 s turn-back cells
mostly slows instead of walking back, because the robot is close behind at the trigger. In the
development check it walked back faster than 0.10 m/s in 10 of 20 Goal runs, against 20 of 20
with avoidance off. These cells stay in their family as assigned. Read them as closer to a stop.

**Limits.** Wave 2 estimates what changes when the script is switched on, on these fixed routes
and under these simulation settings. It gives no real-world frequency, field safety rate or
general ranking across waves. The clutter road edge is a virtual line beside a level strip
without traffic. An observed response describes motion, not intent. No contact does not certify
safety.

**Correction to earlier wording.** In the pedestrian-yielding amendment, “In every 0.2.0
configuration so far, each pedestrian reacts to the robot.” now reads “In the main campaign and
its arms, each pedestrian reacts to the robot.” The two wave 2 oncoming scenarios are the
exception.

## Amendment 2026-12-14: no learned models trained for another world

Maintainer decision of 14 December 2026. The wave 1 and wave 2 campaigns leave out every learned
model that was trained for another simulated world. Retrained models come later as their own
campaigns on the same evaluation seeds.

- **PPO and guarded PPO.** Their weights were trained in the 0.0.8 and 0.1.x worlds. The keys
  `ppo` and `guarded_ppo` leave every wave campaign file, including the 28-worker twins, so each
  roster has 10 planners. The separate PPO path (`_ppo_retrained`, `_ppo_replacement`) is
  unchanged and runs later.
- **Prediction Planner and Predictive CEM.** Both stay, with the constant-velocity pedestrian
  predictor of the 2026-12-11 amendment instead of the learned checkpoints, which were trained in
  the 0.0.8 world on data from a collector that rotated pedestrian velocities twice. They run
  `prediction_planner_release_v0_2_0_pred_cv.yaml` and `predictive_cem_release_v0_2_0_pred_cv.yaml`.
  These files no longer name a model, so no predictor checkpoint is staged or loaded;
  `_legacy_plant` sets the same predictor in its own two files. This is the separate, dated
  decision that the constant-velocity amendment reserved. It prefers the predictor that needs no
  checkpoint; it does not find that the two predictors perform alike. A retrained 0.2.0
  predictor may come later as its own campaign.
- **`_pred_cv` withdrawn.** With the predictor switched in `_main`, the arm would repeat
  `_main`'s two predictive planners on the same keys. Its campaign files and the `pred_cv`
  comparison are removed.
- **SA-CADRL.** The decision names PPO, guarded PPO and the learned predictor. SA-CADRL, which
  runs the published GA3C-CADRL network, is not covered by it and stays.

**Counts.** 10 planners × 57 scenarios × 30 seeds = 17,100 episodes for `_main` and for each arm
on the main scenarios; `_legacy_plant` 14,400, `_norm_set` 6,300, `_norm_width` 4,200 and
`_wave_2` 20,400. Each robot-radius probe holds 300 registered keys. The tables and counts above
were updated with this amendment; the episode counts inside the RQ3 and PPO campaigns are
unchanged.

**Readings that change.**

- The norm-width guard effect is not computed, because `_main` has no guard contrast left.
- The retrained-PPO addendum reports v4 − v3 as declared. Its retrained-vs-transfer row needs
  old-weight PPO in `_main` and is reported as not available.
- A replacement run adds its rows under `ppo` and `guarded_ppo` when `_main` has no old-weight
  rows; there is then no old-weight table.
- Wave 2 adjusts its intervals for 50 primary differences (10 planners × 5 families).

## Amendment 2026-12-14: the final waves use the retrained predictor

Maintainer decision of 14 December 2026, written before any final-wave episode. The pedestrian
predictor retrained on the 0.2.0 world, `predictive_v0_2_0_world_all57_v1`, passed the gate of
the seed-holdout amendment: its ADE and FDE were strictly lower than those of constant velocity on
the recipe test set and on the development panel. Prediction Planner and Predictive CEM
now use it in the final waves. This replaces the predictor bullet of the amendment "no learned
models trained for another world"; its other bullets stay. The predictor is a model trained for
the 0.2.0 world, so it is not a model "trained for another world".

- **Which campaigns.** `_main`, `_speed_spread`, `_density_high`, `_legacy_planner_caps`, the
  robot radius arms, the pedestrian radius arms, `_obs_noise_010`, `_latency_200ms`,
  `_perfect_perception`, `_ped_inattentive`, `_ped_late_reaction`, `_norm_width`, `_norm_set` and
  `_wave_2`, each with its 28-worker twin where one exists. They name
  `prediction_planner_release_v0_2_0.yaml` and `predictive_cem_release_v0_2_0.yaml`. These
  profiles differ from the constant-velocity profiles only in the predictor: they name the model
  and omit the constant-velocity selector. Every arm read against `_main` keeps the same two
  profiles as `_main`, so a paired difference never mixes a predictor change with the arm's
  treatment.
- **Which keep constant velocity.** The matrix-certification base config without a suffix, which
  runs development seeds, and `_legacy_plant`, which is parked. A probe run from a commit before
  this amendment also used constant velocity. Its rows are not pooled with final-wave rows.
- **Staging.** The campaign checkpoint preflight now stages the predictor from its public
  release `models-predictor-v0-2-0-all57-2026-12-14` and checks its SHA-256 before the first
  episode.

**Readings.** The comparisons, thresholds and counts above are unchanged. Every final-wave
result for the two predictive planners describes the retrained predictor. The final waves hold
no constant-velocity arm (`_pred_cv` stays withdrawn), so the reopen condition of the
seed-holdout amendment has no wave comparison to read. The gate result is the evidence for this
choice.

## Amendment 2026-12-15: predictor data v2 (scenes, drivers, perception)

Written on 15 December 2026, before the run of the recipe below. The retrained predictor
`predictive_v0_2_0_world_all57_v1` learned from data that differ from its use in three ways.
It saw only the 57 main scenes, while the PPO comparison trains on the 57 main and 68 wave-2
scenes. A goal-seeking rule drove the robot, while in use the planner itself drives. And its
world kept observation visibility off, so it saw every pedestrian; in the campaigns a planner
sees only the pedestrians within 10 m that walls and other people do not hide. The recipe
[`predictor_v0_2_0_world_v2.yaml`](../training/predictive/predictor_v0_2_0_world_v2.yaml)
(model `predictive_v0_2_0_world_v2`) aligns the training data with that use:

- **Scenes.** The 125 scenes of `comparison_inventory()` in
  `robot_sf/training/ppo_comparison.py`, with a seed holdout as for the all57 recipe.
- **Drivers.** Each episode runs in the benchmark episode runner, driven either by the goal
  planner or by the campaign's ORCA planner. The share is 50/50 per scene and role, drawn
  under the run's master seed and recorded per episode.
- **Inputs and targets.** The inputs are the pedestrians the robot perceives under the campaign
  perception, without the memory for lost pedestrians. The targets are the true positions of
  the same pedestrians 1–8 steps later. They are training labels only; the trained predictor
  never reads simulator truth when a planner uses it.

**Gate, fixed before the run.** The checkpoint passes only if its ADE and FDE are both strictly
lower than those of constant velocity on the same windows in each of five groups: all windows,
main scenes, wave-2 scenes, goal-driven episodes and ORCA-driven episodes. This must hold on the
recipe's seed-holdout test set and on development seeds 1151–1200 over all 125 scenes, with
drivers drawn as in training. A tie on either error fails, and so does a group without valid
target points. The four cells of source by driver are reported but not gated. The all57 model
is scored on the same windows.

**Decision rule.** If the gate passes and the new model's overall ADE and FDE are both strictly
lower than those of the all57 model on both sets, the new model gets the registry entry
`predictive_v0_2_0_world_v2` and its own pair of planner profiles. If the gate fails, the all57
model stays. Either way, no final-wave campaign file and no `*_release_v0_2_0` profile changes.
The final waves are frozen and running with the all57 model; switching them would discard those
runs, which is an author decision. Its evidence is the new-minus-all57 difference per source
and driver.

**Readings.** The errors are not comparable with the all57 gate table: the windows now hold only
perceived pedestrians, and their targets include pedestrians that later become hidden. A group
where the new model is more accurate than the all57 model shows what the new data contribute
there. A group where it is less accurate is a cost of the change and is reported as such. These
are development findings, not benchmark evidence.

Note added on 2026-12-15 after this recipe's run (pinned commit `92c306860`, master seed
106589). **The gate failed**, so `predictive_v0_2_0_world_all57_v1` stays and no registry entry
or profile was added. The new model beat constant velocity in all five groups on the test set
(2,500 episodes). On the development seeds (6,250 episodes) it failed in one group: main scenes,
where its ADE was 0.02741 m against 0.02737 m for constant velocity. Its FDE there was lower
(0.0598 against 0.0614 m). ADE/FDE in metres over 8 × 0.1 s:

| Development seeds 1151–1200 | new | constant velocity | all57 model |
|---|---|---|---|
| all windows | 0.0227 / 0.0495 | 0.0280 / 0.0633 | 0.0342 / 0.0765 |
| main scenes | 0.0274 / 0.0598 | 0.0274 / 0.0614 | 0.0312 / 0.0688 |
| wave-2 scenes | 0.0116 / 0.0256 | 0.0294 / 0.0678 | 0.0411 / 0.0944 |
| goal-driven | 0.0212 / 0.0463 | 0.0302 / 0.0690 | 0.0333 / 0.0749 |
| ORCA-driven | 0.0235 / 0.0514 | 0.0266 / 0.0599 | 0.0347 / 0.0775 |

On these windows the all57 model was less accurate than constant velocity in every group, on both
sets. On windows of its own recipe's collector (development seeds 1151–1160) it was more
accurate than constant velocity (0.0237/0.0521 m against 0.0283/0.0649 m), as at its gate, and
the new model was less accurate (0.0358/0.0805 m). Each model thus beats constant velocity only
on the windows of its own collector path. The target definition does not explain this: on main
scenes driven by the goal planner in the benchmark episode runner (development seeds
1151–1155), the all57 model was less accurate than constant velocity both with simulator-truth
targets and with targets limited to pedestrians still perceived later (0.0245 against 0.0238 m
ADE). The cause lies between the recipe collector's own episode loop and the benchmark episode
runner and is not identified here. Whether the final waves keep the all57 model is left to the
author, as this amendment states.

Correction to the first paragraph of this amendment: the all57 recipe's world did not keep
observation visibility off. `predictor_world_v0_2_0.yaml` sets no `observation_visibility`, so
the defaults apply: range 10 m with static and dynamic occlusion, the same contract as the
campaigns, with memory for lost pedestrians switched off by the collector. Its inputs were
therefore perceived pedestrians as well. Its targets differed: only pedestrians the robot still
perceived 1–8 steps later.

## Amendment 2026-12-15: constant-velocity reference addenda

Written on 15 December 2026, before any episode of the two addenda below exists. The final waves
keep the retrained predictor `predictive_v0_2_0_world_all57_v1` (maintainer decision of 15
December). The previous amendment found that on windows from the benchmark episode runner this
model was less accurate than constant velocity in every group. Its results in the final waves
therefore need a reference: the same two planners with constant velocity, under the same
conditions. The withdrawn `_pred_cv` arm provided this when `_main` ran the learned checkpoints
of 0.0.8; the two addenda below provide it for the retrained predictor.

- **`_main_cvref`** runs `_main` restricted to Prediction Planner and Predictive CEM, each with
  its constant-velocity profile (`prediction_planner_release_v0_2_0_pred_cv.yaml`,
  `predictive_cem_release_v0_2_0_pred_cv.yaml`) instead of the profile that names the
  retrained predictor: 2 planners × 57 scenarios × 30 sealed seeds = 3,420 episodes.
- **`_wave_2_cvref`** does the same for `_wave_2`: 2 planners × 68 scenarios × 30 sealed seeds
  = 4,080 episodes.

Each has a 28-worker twin that differs only in `workers`. Everything else equals the parent file:
scenario matrix, time limits, seed set, overrides, recording and run settings. The two profiles
differ from the learned ones only in the predictor selector and the model id; a test checks both
the campaign files and the resolved planner settings. The addenda change neither the rows nor
the readings of the final waves.

**Reading of `_main_cvref`.** Pair each planner's rows with its `_main` rows on identical
scenario and seed keys and report constant velocity minus retrained predictor in completion,
collision and timeout rate, with the intervals and thresholds of the comparisons section
(`--comparison main_cvref`). For each planner, a flagged completion gain or collision decrease
without a flagged loss in the other measure is evidence for constant velocity; a flagged
completion loss or collision increase without a flagged gain is evidence for the retrained
predictor; flagged shifts in opposite directions are reported as a trade-off. No flagged shift
is no evidence of a difference and inconclusive about a small effect; it does not show that the
two predictors perform alike.

**Reading of `_wave_2_cvref`.** Pair each planner's rows with its `_wave_2` rows on identical
scenario and seed keys. The primary outcome is pedestrian contact as defined in the wave 2
amendment. Report constant velocity minus retrained predictor per planner over all 68 scenarios
with equal weight, using the intervals of the comparisons section, and flag a contact shift of
at least one percentage point whose interval excludes zero. Success and timeout are secondary
and use the two-point threshold. Per family, report the same difference and, next to it, the
event-minus-control difference of the wave 2 amendment for each predictor; these family rows are
descriptive. The default readings are those of `_main_cvref`, with pedestrian contact in place
of collision. The wave 2 release analysis requires its 10 planner keys, so this reading needs
its own entry point; it is added before the wave 2 analysis runs and follows this text.

**What the addenda decide.** They are a reference, not a selection: the final waves keep the
retrained predictor as their reported condition whatever the addenda show, and changing it is a
separate, dated decision. `_main_cvref` is the paired comparison with `_main` that the reopen
condition of the seed-holdout amendment names.

## Corrected-world predictor protocol, 2026-12-17

**Dated amendment to record, 2026-12-15.** The original PREDB2 criterion required strictly smaller average and final displacement errors (ADE and FDE) than constant velocity in all five groups on both sets. The recipe test passed. On development main scenes only, ADE was **0.02741 vs 0.02737 m**, a miss of **0.00004 m**. FDE there was 0.0598 vs 0.0614 m. The gate failed. After seeing this result the author chose the v2 collection method for both planners in every learned arm, with paired CV references and no v1 result rows. This supersedes the retain-v1 clauses of `configs/benchmarks/campaign_v0_2_0_analysis.md:1160–1284` and S07's old freeze. Keep the failed test visible in the protocol. Never round it into a pass, claim superiority or describe the choice as prospectively selected.

**Prospective engineering check, fixed before collection.** Following review of the
predictor's role and the horizon decision of 2026-12-16, train one
`predictive_v0_2_0_world_v2_h20` on the corrected scenes, current ORCA adapter and
stationary-robot gap response. Use twenty consecutive targets at 0.1 s intervals through
2.0 s for training, scoring, Prediction Planner and Predictive CEM. Use the same grid
for the model-free constant-velocity (CV) selector in the new profiles. Preserve the
eight-step CV reference profiles and both reference matrices including their worker
twins. Their paired navigation contrast changes both predictor and horizon. It cannot
isolate the predictor effect. Exclude the separate proportional forecast variant.

Use the 57 main and 68 wave-2 scenes, without the norm set. Hold out episodes by seed
only, including in wave 2. Split each scene equally between Goal and ORCA within each
role, under one logged training master. Collect 50 training, 8 validation and 20 test
episodes per scene, then 50 development episodes per scene on 1151–1200. Use the
campaign runner with plant-bound speed, perceived inputs without lost-track memory
and masked future simulator positions only as labels. Preserve configured memory in
evaluation. Record motion from robot poses separately from the training inputs.

On the test and development sets separately, pair every valid window against CV.
Report average displacement error (ADE over valid target points) and final
displacement error (FDE over valid endpoints) in metres, lower is better. Report
counts and errors overall, for each source and for each driver, plus all four
descriptive source-by-driver cells. Score the original strict test unchanged on
the five groups in each set and retain its verdict. For release require complete
paired coverage, positive counts and finite scores in every group on both sets.
For each metric in each group require model minus CV ≤ +0.001 m. This prospective
engineering tolerance establishes no equivalence. Stop for review on failure.
Do not retry, substitute v1 or use evaluation data for selection.

Use one checkpoint in both learned rows of each corrected ten-planner parent.
On development starts 1001–1030 require identical keys and initial states for each
planner and its reference. Verify command changes in an artificial crossing.
Report arrivals, collisions and timeouts in either direction as development evidence.

**Run record, 2026-12-17.** The [dataset and model card](../training/predictive/predictor_v0_2_0_world_v2_h20.md)
gives the new checkpoint identity, counts and paired scores. The strict comparison and
the engineering tolerance both passed on the two-second grid on both sets.

## Amendment 2026-12-17 — corrected comparison

Earlier outcomes informed these changes. Keep the earlier runs as development
evidence and exclude their rows from the corrected comparison.

Both v4 hybrids retain the sampled target on final approach under the existing
0.20 m arrival rule (F1). The revised scenarios move recurring pedestrian sources away from
the robot’s arrival area and relocate obstructing endpoints. Some pedestrians
start in the arrival area once and walk away without respawning (F2).
We retain the existing ORCA adapter (F3). In the [17 December follow-up sweep](../../docs/experiments/10675-orca/results.md#selection-outcome),
the highest arrival count among the alternatives was 1,585 in 1,680 scored starts. Confirmation
required at least 1,595 arrivals.

Pedestrians aim for a 0.36 m surface gap at a stopped robot (F4). The additional
bypass rule is excluded. Predictive CEM is the new name for the elite-refitting
planner formerly called Predictive MPPI (F5). For F6, the eight-step PREDB2
strict test failed. The separate two-second model passed the strict comparison
and the engineering tolerance. Its navigation references retain eight steps.

### Combined development checks (A2)

The combined changes met the prespecified development criteria. At revision
`6f7089cf2`, the two hybrids reached the goal in all 240 runs across the two
scenarios that exposed the target-selection error (seeds 1001–1030 and
1031–1060). In four other scenarios, we compared 480 matched pairs with and
without F1. Incorrect target choices fell from 35 runs to zero. Every pair
had the same outcome, with 283 arrivals, 193 timeouts and four collisions
in each version.

For six scenarios we compared the revisions before and after the change to
pedestrian behaviour near a stopped robot (F4). The baseline `e3ee13872`
already included F1, F2 and F5. We used seeds 1031–1060. All 480 pairs had matching reset and input records. We excluded
32 repeat runs per version from the counts. The reference-density hybrid
runs in the crowding, double-bottleneck and narrow-doorway scenarios came
from `7a6d98b02`, which differs from `6f7089cf2` only in documentation and
the tuning record. Across these 180 pairs, sustained tangency at rest fell
from 13 runs to zero. The same two runs showed overlap in each version.
Neither hybrid crossed the impassable doorway in the 60 runs per version.

We continued the pedestrian scripts after early robot termination. The
full-horizon endpoint checks at the station platform and double bottleneck
each passed in 192 of 192 runs, including 12 repeats. At the station platform,
none of the 827 recorded endpoint stays in the 180 regular runs blocked the
arrival area under the predefined criterion. This check assesses endpoint
placement, not collision avoidance. The other four scenarios
had no fixed pedestrian endpoint within reach of the robot’s arrival area.
At the double bottleneck, pedestrians traversed both openings in both
directions in all 30 starts for each of six planner–density combinations
(minimum 27). Across openings, directions, planners and densities, the largest
relative change in the median crossing count over the first 30 seconds was
4.35% (limit 15%). The archived F2 comparisons used `212506dc7`, which has
the same pedestrian motion in these scenarios as `e3ee13872`.

### Additional finding at high density

The reference-density contact criterion did not cover the high-density
double bottleneck. Here, runs with overlapping robot and pedestrian footprints
rose from 26 to 35 of 90. Counts rose from 1 to 6 for the standard hybrid,
from 0 to 2 for the continuous hybrid and from 25 to 27 for ORCA. Neither
version produced an arrival. Of the 90 pairs, 24 had collisions in both
versions, two only before F4 and eleven only after F4. All eleven
new collisions replaced timeouts. Overlap at termination ranged from 0.66
to 32.01 mm in these eleven cases.

In all seven new hybrid cases, the robot’s absolute forward speed was below
0.05 m/s at the first sample showing overlap. In six cases the robot was
already stationary throughout the preceding 0.1 s step. In the seventh it
moved 7.50 mm during that step. The simulation terminated on overlap, so
these observations cannot establish contact duration. The comparison does
not isolate individual components of F4 or establish a general safety
improvement.

### Constant-velocity reference looks ahead as far as the learned forecast (2026-12-23)

`_main_cvref` and `_wave_2_cvref` name `prediction_planner_release_v0_2_0_h20_pred_cv.yaml` and
`predictive_cem_release_v0_2_0_h20_pred_cv.yaml`. The profiles named before look 8 steps of 0.1 s
ahead, the learned ones 20. A difference between the campaigns then had two possible causes.
`robot_sf/benchmark/forecast_comparison.py` refuses rows whose two forecasts look ahead
differently. It reads the settings each row ran with. Rows of the earlier files are no reference
for the learned forecast with 20 steps.

### Goals, backward driving and the forecast model (2026-12-23)

Three inputs changed after development runs and before any run on the evaluation seeds of D13. None was
chosen for its effect on arrivals.

- **Goals.** Every campaign with the ten planners except `_norm_width` draws a goal again that leaves less than
  0.35 m between the robot's body and a wall (`footprint_clearance_v2`). Several planners keep up to that distance
  themselves and stopped short of nearer goals. [Fault sheet](../../docs/analysis/planner_input_checks.md)
- **Backward driving.** The robot can reverse at up to 0.50 m/s. A planner is offered this only if its
  published method or its first configuration here provides for it, which holds for ORCA and social
  force. [One table](backward_driving_v0_2_0.yaml) decides it for all campaigns. The sentences above on the
  reverse limit hold for these two. Register entry F-12 names the limit per planner.
- **Forecast model.** People, scenes, goals and ORCA's drive changed, so the model was trained again with the
  recipe of 2026-12-17. The check stayed the same: at most 0.001 m worse than constant velocity in
  mean and final error, over all, by source and by driver. [Model card](../training/predictive/predictor_v0_2_0_world_v3_h20.md)

Earlier development rows have other inputs and cannot be pooled with rows of this state.

### Evaluation seeds (D13)

This rule supersedes earlier instructions to reuse seeds. After fixing the
inputs, draw 30 new seeds using operating-system randomness. Exclude the
registered inventory and screen for literal matches across all advertised
public refs and the current private revision. Check the overlap count with
the previous evaluation panel without disclosing seed values. Any overlap
requires a new attempt and a fresh draw before freezing the panel. Record the
commitment, count and exclusion digest in an independently dated record before
evaluation. Never redraw after observing an outcome.

Use the same ordered panel for 17 of the 25 campaigns in the inventory above.
These comprise 15 ten-planner campaigns and the two constant-velocity references
(`_main_cvref` and `_wave_2_cvref`). This comparison excludes `_legacy_plant`,
`_legacy_planner_caps`, `_norm_width`, `_rq3_P0`, `_rq3_P0r`, `_rq3_P1`,
`_ppo_retrained` and `_ppo_replacement`. Changing the worker count does not
create a separate campaign.

### Technical retries (C1)

Repeat an arm only for a documented scheduler or node failure, an expired
job time limit or a refused input check. Record the decision from the job
state before reading any outcome row for that arm. Keep all inputs and the
committed panel unchanged. Assign a new attempt ID and list every attempt
in the release record. Never combine rows from different attempts or rerun
an arm because of its results.
