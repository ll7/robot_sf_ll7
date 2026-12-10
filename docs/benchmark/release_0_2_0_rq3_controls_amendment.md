# 0.2.0 guard and escape protocol amendment

**10 December 2026.** Written before any 0.2.0 RQ3 results on evaluation
seeds. This amendment updates the guard and escape section of the [0.2.0
controls plan][controls]. The pedestrian-delay section continues to govern
the separate robot-free control.

## Paired runs

Run all four settings separately for hybrid v4 continuous
(`hybrid_rule_v4_fast_progress_static_escape_continuous`) and hybrid v4
(`hybrid_rule_v4_fast_progress_static_escape`). Use one frozen parameter set
per controller across all scenarios. Keep the scenarios, seeds, drive,
observations and time limits matched across arms. The hard guard rejects
candidate commands based on predicted contact, clearance or braking distance.
Set `ablation_disable_hard_guard` to `true` for `G0` and `false` for `G1`.
This leaves the speed caps in place. [Runtime switch][guard]

Use the [binding amendment][bindings] for the parent campaign path and both
controllers. It replaces the single controller binding in the original
guard/escape addendum and pins each uniform candidate to its frozen effective
configuration from the [main roster][roster]. At the campaign freeze, resolve
both planner keys from the integrated parent and verify their candidate paths
and effective `G1E1` configuration digests. Inherit the paired episode inputs
from that parent and verify the applied treatment in the planned dry stop before
acquisition. [Control execution][acquisition]

For `E1`, retain the frozen values of the controller's four escape switches.
For `E0`, disable all four. They control slow moves out of tight clearance,
turns to find a safe forward heading, travel through a narrow corridor, and
a temporary target along the corridor. Both `G1E1` arms therefore retain
their corresponding frozen settings.
[Escape switches][settings], [0.0.8 evaluation protocol][old]

Use the [registered groups][groups] for narrow passages (static constriction),
doorways and transitions (portal), and crowding controls. Match renamed
scenarios before the run and report additional scenarios separately. Compare
the 0.2.0 results with the corresponding controller from the 0.0.8 evaluation.
A change in the estimated effect cannot be attributed to the model alone
because the policy for setting planner parameters changed too.
[0.0.8 evaluation protocol][old]

## Effects and interpretation

For each outcome and group, let `Y00`, `Y01`, `Y10` and `Y11` be the means
for `G0E0`, `G0E1`, `G1E0` and `G1E1`. The guard main effect is
`((Y10 - Y00) + (Y11 - Y01)) / 2`. The escape main effect is
`((Y01 - Y00) + (Y11 - Y10)) / 2`. The interaction is
`(Y11 - Y01) - (Y10 - Y00)`. Show both conditional differences for each
factor. A positive interaction on collision-free completion means that the
guard effect is larger with escape on.

Give every scenario in a group equal weight. Draw 10,000 paired bootstrap
samples of whole seed blocks, so every draw keeps all scenarios and all arms
together for each sampled seed. Use the same draws across contrasts and
report pointwise 95% percentile intervals. An incomplete or compromised
pairing prevents a confirmatory reading. [0.0.8 evaluation protocol][old]

Keep the five-percentage-point rule for collision-free completion from the
0.0.8 protocol. A group effect qualifies if its point estimate is at least
five points from zero and its interval excludes zero. The same five points
in both directions set the equivalence margin. An interval strictly inside
(−5, +5) percentage points supports a negligible effect for that group. An
interval reaching both −5 and +5 includes meaningful benefit and meaningful
harm. [0.0.8 evaluation protocol][old]

For each controller, the preregistered expectation is a positive guard main
effect on collision-free completion in confinement. This follows the old-plant
development results for [hybrid v4][standard] and [hybrid v4 continuous][continuous].
For both controllers, the escape main effect, the interaction and all four
conditional differences are descriptive. The development studies did not
establish a directional reading for those contrasts. Report signed estimates
and the same paired intervals. The [binding amendment][bindings] records each
contrast's status. For the directional contrast, use the following readings in
order.

- **Holds** if at least one confinement group qualifies in the expected
  direction, neither qualifies in the opposite direction, and the absolute
  crowding-control estimate is smaller than every qualifying confinement effect.
- **Reverses** if the same conditions hold in the opposite direction.
- **Negligible** if both confinement intervals lie strictly inside (−5, +5).
- **Inconclusive** if neither directional rule nor equivalence holds and at
  least one confinement interval includes both meaningful benefit and meaningful
  harm.
- **Partial** for the remaining complete comparisons. State whether the limit
  was conflicting group effects, the crowding comparison, or a one-sided or
  sub-threshold effect that fell short of qualification.

## Outputs

Show success, timeout and wall and pedestrian contact results together.
Report guard vetoes, the subset due to braking, and escape use by arm and
group. Give the share of runs with each event and the distribution of counts
and first steps among those runs. A veto counts a candidate command. Escape
counts a planner decision that used an escape aid in the selected command.

Show a matched four-arm trajectory set per group and controller. Choose the
scenario and seed with the largest spread in binary success across the arms.
Break ties by scenario ID and then seed. Mark the first guard and escape
activation and termination in each trajectory. Use the examples to show how
individual runs unfolded. Read effects from the paired group estimates.

[controls]: https://github.com/ll7/robot_sf_ll7/blob/b2a2e5e059a4c201ea80cc921f30b0435ac78ba7/docs/benchmark/release_0_2_0_rq3_controls.md
[guard]: https://github.com/ll7/robot_sf_ll7/pull/10713
[bindings]: ../../configs/benchmarks/releases/benchmark_data_release_0_2_0_rq3_ablation_bindings.yaml
[roster]: https://github.com/ll7/robot_sf_ll7/pull/10754
[acquisition]: https://github.com/ll7/robot_sf_ll7/issues/10669
[standard]: https://github.com/ll7/robot_sf_ll7/pull/10443
[continuous]: https://github.com/ll7/robot_sf_ll7/pull/10426
[settings]: https://github.com/ll7/robot_sf_ll7/blob/b2a2e5e059a4c201ea80cc921f30b0435ac78ba7/configs/benchmarks/releases/benchmark_data_release_0_2_0_rq3_ablation.yaml
[groups]: ../context/guard_escape_ablation/inputs/groups.yaml
[old]: ../context/evidence/issue_10534_10535_rsfeval1_2026-12-02/payload/PREREGISTRATION.md
