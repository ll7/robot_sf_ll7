# Robot radius and pedestrian desired speed in Robot SF 0.2.0

## Design

Use a paired factorial sensitivity analysis with one fixed scenario, four
planners and nine settings. Keep the robot motion limits, pedestrian model
and planner tuning fixed except for the two declared factors. Skip a full
scenario and planner roster to keep the test focused on one controlled
encounter.

| Factor | Smaller or slower | 0.2.0 reference | Larger or faster |
| --- | ---: | ---: | ---: |
| Robot radius (m) | 0.30 | 0.45 | 0.50 |
| Pedestrian desired speed (m/s) | 1.00 | 1.30 | 1.60 |

- The two outer radii come from the [0.0.8 sweep configuration](https://github.com/ll7/robot_sf_ll7/tree/e7d5cf188173557b09715b458eb1f0804e47ee08/configs/benchmarks/robsweep).
  The lower radius keeps the historical small-robot contrast. The 0.50 m
  radius gives a local test above the new reference. The old 1.00 m
  radius was the old reference and can make a doorway geometrically
  impassable. [0.0.8 sweep verdict](https://github.com/ll7/robot_sf_ll7/blob/e251a2f94e9478ab7fd5252e88d0296666876ab1/docs/context/robsweep/VERDICT.md)
- The 1.00 m/s speed retains the intermediate level of the 0.0.8 sweep.
  The new 1.30 m/s reference was its fastest speed and is also the mean
  desired speed in the simulation of Moussaïd et al. (2010, “Model and
  Simulation Design”). The 1.60 m/s setting is one standard deviation
  above the assumed mean in Helbing and Molnár (1995, p. 4284,
  1.34 + 0.26 m/s). Assign the same desired speed to each pedestrian
  within a setting, as in the release's deterministic speed profile.
  Desired speed is the target of the pedestrian model. The speed reached
  during an encounter depends on surrounding people and obstacles.
  [Moussaïd et al.](https://doi.org/10.1371/journal.pone.0010047)
  [Helbing and Molnár](https://doi.org/10.1103/PhysRevE.51.4282)
- Inherit the reference radius and speed, speed spread of zero, 0.1 s
  step, differential-drive kinematics, observation model and scenario
  horizon from the [0.2.0 main campaign inputs](paper_experiment_matrix_v2_h600_s30_benchmark_data_v0_2_0_main.yaml)
  at foundation commit `7218144ae05a819559fdab6a3f75bc8208271a5b`,
  which includes [the scenario fix](https://github.com/ll7/robot_sf_ll7/pull/10715).
  Use the release row `francis2023_robot_crowding` with its authored
  400-step horizon. The opt-in speed override keeps the release wall
  force and its contact rule. It changes the desired speed and the
  initial speeds and caps derived from it by the foundation model.
  This crowded encounter is shared with the historical sweep and was
  sensitive there to robot size. All nine settings reuse the same map,
  scenario identity and seed list. The release's spawn rules can
  respond to radius and speed, so a matched seed need not produce
  identical starting positions.
- Keep the four non-learned arms from the old sweep. **Goal** drives
  towards the goal without avoiding obstacles, to show how much the
  encounter demands avoidance. **ORCA** represents reciprocal
  velocity-based avoidance. **Social force** represents steering by
  attraction and repulsion. **Static hybrid v4** combines hand-coded
  navigation rules with a fixed escape strategy. Reuse their 0.2.0
  campaign bindings and keep their tuning fixed. A later PPO comparison
  requires completed 0.2.0 retraining and a separately declared analysis.

## Comparisons and sample size

Use 199 matched development seeds (1002–1200) for each setting and
planner, giving 796 episodes per setting and 7,164 overall. Use seed 1001
exclusively for the 36-episode smoke. The primary comparison is whether
**Goal and ORCA exchange success order** between the reference
(0.45 m, 1.30 m/s) and the small/faster corner (0.30 m, 1.60 m/s). In the
historical sweep, the goal baseline moved up the success order when the
robot was smaller and pedestrians were faster. The new comparison
asks whether the order actually reverses in the selected encounter.

Power is a planning calculation on hypothetical outcomes. For each of the
two Goal–ORCA gaps, let `q` be the fraction of seed pairs expected to
disagree, and `d` the absolute success-rate gap. The number of disagreements
`M` follows a binomial distribution with parameters `199, q`. Given `M=m`,
the count favoring the truly better planner has binomial parameters
`m, (q+d)/(2q)`. Sum over `m` the probability of a sign-correct exact
two-sided McNemar rejection at 0.04. A lower bound for detecting both
directions of a true reversal is the sum of their individual powers minus
one, allowing any dependence between the gaps. A swing from an 18-point
lead to an 18-point deficit gives at least 87% power when `q=0.50` in
both settings. With `q=0.75` the corresponding bound is 87% for a
22-point gap in each direction. Even with `q=1` the bound is 80% for
24-point gaps. These are large reversals. Treat weaker effects and the
secondary comparisons as potentially unresolved at this budget.
[Power for correlated binary pairs](https://pmc.ncbi.nlm.nih.gov/articles/PMC3898531/)

## Analysis fixed before acquisition

1. Check complete, unique episode records keyed by setting, planner
   and seed. Require the registered execution path for each arm
   (Goal runs natively and the other three use their differential-drive
   adapters). Retain the command, source commit, resolved
   campaign inputs and episode records. Replace failed runs only by
   replaying the identical key. Withhold an affected comparison if a
   row is still missing, failed, fallback or degraded. Count all valid
   episodes in the denominator. Success is the benchmark's
   `metrics.success` flag. Collision is `metrics.collisions > 0`,
   so several contacts still count as one episode with a collision.
2. In each setting, sort planners by decreasing success and by increasing
   collision incidence. Keep exact ties from the episode counts. For
   each metric report Kendall's tau-b against the order in the reference
   setting. Tau-b measures agreement and allows for ties. If either order
   is all tied, report tau-b as undefined. For each planner, also report
   both rates and the setting-minus-reference differences in percentage
   points. Record each planner pair's gap at the reference, its gap in
   the tested setting and the change in the gap.
3. For uncertainty, draw 20,000 bootstrap samples with NumPy
   `default_rng(1001)`. Draw 199 seeds with replacement per sample from
   the ascending seed list. Use the same sampled indices across all
   settings and planners. Recompute the rates, paired differences,
   planner-pair gaps, changes in gaps and tau-b on each draw. Report
   pointwise 95% percentile intervals (2.5th and 97.5th percentiles,
   linear interpolation). For tau-b, report the undefined-draw fraction
   and give the interval among defined draws. If every draw is
   undefined, omit the interval. Use tau-b to describe agreement because
   four planners give only six pairwise orderings.
4. To mark a rate difference, test the paired binary change for that
   planner and metric with a two-sided exact McNemar test, the two-sided
   binomial test at probability 0.5 on the discordant pairs. Use
   `p=1` if no pairs disagree. For a rank reversal require the two
   observed planner gaps to have opposite signs. The reversal p-value is
   the larger of the two exact McNemar p-values comparing those planners
   within their respective settings. Use `p=1` for a tie or same-direction
   gaps. This requires evidence of a lead on both sides. Report the
   paired interval on the gap change to show its size. Use 0.04 for
   the one primary reversal and Holm's step-down correction at 0.01
   across the 159 secondary tests (64 rate differences and 95 other
   reversals across the eight non-reference settings and two metrics).
   Keep unavailable tests in that family at `p=1`. The two allocations
   bound the overall false-positive rate at 0.05. The pointwise
   bootstrap intervals describe uncertainty. Use the exact tests and
   the declared correction for significance marks.

## Figure and thesis reading

Show success and collision agreement in two 3 × 3 panels with radius
and desired speed labeled in physical units. Print tau-b (or “NA”) and
outline the reference cell. Add **R** to cells with a significant rank
reversal and **D** to cells with a significant planner rate difference,
separately for the metric in each panel. Use a distinct **R★** for the
primary result if significant. A companion table identifies each marked
planner or pair, the direction and size of the change, its paired interval
and the p-value used for the mark. Use “incomplete” for a missing
comparison. An unmarked cell means no difference was detected by these
tests. A change in one factor or both describes a contrast with the
reference. An interaction between the factors would require a
difference-of-differences test and is outside this analysis.

> Compared with the reference robot and walking speed, the clearest
> supported change was [setting and metric, or “none of the tested
> settings gave a clear change”]. [Planner] changed by [signed percentage
> points and paired interval], and [name any supported pair reversal and
> give the two gaps, or say no order reversal was detected]. [Give the
> small-robot/faster-pedestrian result explicitly if it was not the
> clearest change.] [If rates shifted but order held, say that the setting
> changed how difficult the encounter was while the detected order held.
> If an order reversal was supported, say which comparison depends on
> the chosen robot size and walking speed.] The result applies to this
> crowded encounter with these fixed planner settings.

## Rehearsal

Use a clean checkout and its locked benchmark environment with the
`benchmark` and `viz` extras and the development dependencies for ORCA.
Materialize
the nine smoke manifests in a fresh directory with
`uv run --locked python scripts/benchmark/prepare_radius_pedspeed_grid.py
<new-config-directory> --smoke`. On the intended execution environment,
run `uv run --locked python scripts/tools/run_camera_ready_benchmark.py
--config <manifest> --output-root <new-run-directory> --mode preflight`
for each manifest. Verify the four arms, one scenario and 1001 as the
sole seed. Reset the live world for each setting and check its actual
radius and per-pedestrian desired speeds before the first simulation
step. Then rerun with `--mode run`. Capture wall time and process-tree
user plus system CPU time for the nine commands with one worker and
one thread per numerical library. Redirect runner output to the run
directory. Verify execution status, episode identities and effective
radius and speed, with outcome data kept closed. Report the
measured smoke workload and times, and label the CPU-hours for the planned
grid as an extrapolation from that smoke. Omit `--smoke` to prepare the
analysis acquisition separately when it is authorized.
