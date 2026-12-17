# ORCA development experiment for 0.2.0

## Inputs

Use a blocked full factorial and a paired ablation. A block is one scenario and
seed, replayed for every relevant setting. Use the existing map runner and
native RVO2. This small development screen uses counts and minimum distances.
A new benchmark framework and significance testing would add overhead without
changing the release rules.

- Part A uses `standing_person` from capability suite PR #10660 at
  `326f26482870c03647fa14cc9e5595e5e4fd2343`, and the authored release
  `francis2023_join_group`, `francis2023_leave_group` and
  `francis2023_pedestrian_obstruction` scenarios. Use seeds 1001–1030 in each.
- Part B uses the same four cases and seeds, plus the authored
  `francis2023_narrow_hallway` and `francis2023_frontal_approach`, the foundation
  `francis2023_narrow_doorway` probe from PR #10676 at
  `0f3dcd3914ad64072ff68cfb347fad0aee16df1b`, and `slow_walker` from
  the pinned capability suite. Check transfer on seeds 4001–4010 in
  `standing_person`, `francis2023_narrow_hallway` and the doorway probe.
- Use the authored horizons and time step. Both conversion arms use the same
  reverse-capable differential-drive plant. Set the 0.45 m robot radius,
  1.0 m/s² acceleration, 2.5 m/s² braking, 1.0 rad/s turn rate and 3.2 rad/s²
  angular acceleration from PR #10676 through existing settings. Set the
  symmetric 1.67 m/s cap from #10675 in both planner and plant. Hold the physical
  pedestrian radius at 0.28 m ([D-004][decisions]) and the scripted speed
  multiplier at 1.0 (F-17, #10640). Use the wrapped pedestrian kernel. Keep
  scenario geometry, actor roles and observation paths from the pinned inputs.
- Before running, freeze the code and inputs, verify native solver and effective
  environment on the execution node, then stop after setup and before any
  episode. Missing cases, fallback and execution errors invalidate the paired
  comparison. Retain one row per scenario, seed and setting.

## Part A

Cross stationary avoidance share (0.5 or 1.0), forward braking (off or on),
and the planner's pedestrian radius (0.40 m or 0.28 m). Moving agents always
use share 0.5. Both levels represent a stationary person by an agent disc
with the same extra 0.12 m inherited from #10657, so only the stationarity
coefficient changes between levels. Use exactly zero observed velocity to
identify standing people, as in #10657. The inherited polygon path is the
default for callers that omit the study selector. Forward braking, when on,
bounds forward speed so one control step plus the plant's braking distance
fits before the first stationary pedestrian disc along the current heading.
Use forward-only conversion throughout Part A.

Every scenario contributes the same 30 episodes. Among settings whose pooled
success is within 2 percentage points of the highest pooled success, select
the fewest collision episodes. Break ties in this order: share 0.5 (RVO2
reciprocity), braking off (no extra braking in RVO2), radius 0.28 m (physical
radius). The measured success and collision rates drive the decision. Timeout
and clearance explain differences.

## Part B and outcome rows

Hold the Part A winner fixed. Compare the current forward projection with
a signed differential-drive projection inspired by non-holonomic ORCA's
bounded tracking of a planar velocity. Match runs by case and seed. Report
for both variants, on each case and seed set, the following rows.

| Row | Definition and direction for selection |
| --- | --- |
| Success | Episodes with a completed route and no collision. Higher is better. |
| Collision | Episodes with any collision (pedestrian, robot or obstacle). Lower is better. |
| Timeout | Episodes that end at the time limit without success or contact. Lower is better on passable routes. Higher is better on the declared infeasible doorway probe, where ending at the limit without contact is intended. |
| Minimum clearance | Lowest sampled physical robot surface clearance to a pedestrian or wall, including the reset sample, in metres. Higher is better. Compare with a numerical tolerance of 0.000001 m. |

Select reverse-capable only if it is at least as good on every row in
every case and seed set, with at least one improvement. Keep forward-only
otherwise and report both arms. Report applied reverse steps and episodes
separately so equal outcomes can be read alongside actual use of reverse.
The transfer check only informs conversion selection.

## Methods sources

Van den Berg, J., Guy, S. J., Lin, M., and Manocha, D. (2011).
Reciprocal n-body collision avoidance. In *Robotics Research*, Springer
Tracts in Advanced Robotics 70, 3–19, §5.1. [DOI][orca]

Alonso-Mora, J., Breitenmoser, A., Rufli, M., Beardsley, P., and Siegwart, R.
(2013). Optimal Reciprocal Collision Avoidance for Multiple Non-Holonomic
Robots. In *Distributed Autonomous Robotic Systems: The 10th International
Symposium* (DARS 2010), Springer Tracts in Advanced Robotics 83, 203–216,
§§2–3. [DOI][nhorca]

[decisions]: ../../release/0.1.0/decisions.md
[orca]: https://doi.org/10.1007/978-3-642-19457-3_1
[nhorca]: https://doi.org/10.1007/978-3-642-32723-0_15
