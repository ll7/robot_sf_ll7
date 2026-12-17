# 0.2.0 guard and escape protocol amendment 2

**10 December 2026.** Written before any 0.2.0 RQ3 episode on evaluation seeds
exists. This second amendment extends the [first amendment][first], which
stays in force without change. The original static constriction, portal and
crowding-control groups under the 0.2.0 plant remain the primary comparison
with the 0.0.8 evaluation. The additions below are a new group and a new
factor, each with its reading fixed now.

No 0.2.0 RQ3 output existed when this was written. The RQ3 acquisition in
[#10669][acquisition] and its parent campaign in [#10648][parent] are open. The
RQ3 campaign file is still in the open [#10681][controls-pr], and the sealed
0.2.0 evaluation seed set is not staged in the repository. No guard and escape
evidence package in the repository is from the 0.2.0 world.

## Width-scaled confinement group

Add a fourth group, *width-scaled confinement*, with the seven cells whose
names end in `_scaled_v1` in the [0.2.0 scenario matrix][matrix]:

- `classic_doorway_low_scaled_v1`, `classic_doorway_medium_scaled_v1`,
  `classic_doorway_high_scaled_v1`
- `classic_bottleneck_low_scaled_v1`, `classic_bottleneck_medium_scaled_v1`,
  `classic_bottleneck_high_scaled_v1`
- `francis2023_narrow_hallway_scaled_v1`

The robot is now smaller, so the inherited doorways and bottlenecks no longer
force it to squeeze past a pedestrian. The scaled cells narrow each opening by
a fixed rule: the gap left after one 0.90 m robot and one 0.56 m pedestrian
equals the gap the 0.0.8 sizes left in the inherited cell. The rule depends on
body sizes only, not on any planner, and the cells were fixed in
[#10722][scaled] before this amendment. [Scaled openings][scaled-table]

These cells already run in every RQ3 arm as additional scenarios. Naming the
group costs no episodes and changes no existing group. Use the estimator,
paired bootstrap, five-point rule and (−5, +5) point equivalence range of the
first amendment. Read each cell's completion and collision rates before
pooling the group.

The group gets its own guard reading, reported next to the primary result and
never merged into it. It **holds** if its guard main effect on collision-free
completion qualifies as positive and the absolute crowding-control estimate is
smaller. It **reverses** under the same conditions in the opposite direction. It
is **negligible** if its interval lies strictly inside (−5, +5), and
**inconclusive** if the interval reaches both −5 and +5. Any other result is
**partial**. Escape effects and interactions in this group are descriptive.

## Robot plant as a third factor

Cross the robot plant with guard and escape. Every guard and escape arm runs
once with the 0.2.0 plant (`P1`) and once with the legacy plant (`P0`), for
both controllers. This gives eight arms per controller. Both plants use the
same controller files, scenarios, time limits, seeds, drive type and switch
settings.

`P1` is the parent campaign's plant. `P0` takes `scenario_defaults` and
`scenario_overrides` from the existing [legacy plant campaign][legacy] file and
applies them to the 0.2.0 scenarios. No new physics is added. The legacy plant
has no reverse, but the 0.2.0 scenario matrix enables a 0.5 m/s reverse cap in
each scenario. The loader refuses that pair, so `P0` also sets
`robot_config.limited_reverse: false`, which keeps the legacy no-reverse drive.
[Bindings][bindings]

The plant is a declared moderator of the guard effect, chosen from
development seeds before any evaluation result. With the 1.0 m legacy robot
radius, all 357 wall-collision episodes of the development study were in
guard-off arms. The guard changed the static-constriction wall-collision rate
by −43.5 points. [Development study][old-dev] On the 0.2.0 plant with its 0.45 m
radius, the development check on seeds 1001–1010 recorded no wall contact in
any arm of the static-constriction and portal cells. [0.2.0 development check][mechanism-pr] How much room the robot has in an
opening appears to decide whether the guard has walls to protect against.

The factor compares two settings bundles, not radius alone. `P0` also uses
the legacy wall force, a 360° view without occlusion or range limit, the legacy
drive limits and the scenario's own pedestrian radius. A plant effect is
therefore read as the effect of the whole legacy plant. Radius is its declared
mechanism, not a separately estimated cause.

### Plant readings

For each controller and group, let `Γ1` and `Γ0` be the guard main effects of
the first amendment within `P1` and `P0`. The plant moderation is
`M = Γ1 − Γ0`. Its directional outcome is the share of episodes with at least
one wall contact (`wall_collisions` above zero). The expectation is `M > 0` in
the static constriction and portal groups: the guard removes more wall
contacts with the larger legacy robot.

Read `M` with the five rules of the first amendment for the directional
contrast, using wall-contact share in place of collision-free completion. Keep
the five-point threshold and the (−5, +5) equivalence range so that main
effects and moderation are judged on one scale. Each bootstrap draw keeps all
eight arms of a sampled seed together, with 10,000 draws as before.

The following are descriptive: `M` on collision-free completion, the plant
main effect, the plant-by-escape interaction, the three-way interaction and
all eight arm rates. Under `P0`, the width-scaled group is descriptive only.
Its scaled doorways open 1.96 m, narrower than the 2.00 m diameter of the
legacy robot, so those cells cannot be completed under `P0`. Report their
contacts and time-outs.

The `P0` rows use the 0.2.0 scenarios and time limits. Keep them apart from
the 0.0.8 evaluation and from the legacy plant campaign, which runs the 0.0.8
scenario matrix. The pedestrian-delay control keeps the 0.2.0 world only.

## Additions to the first amendment's outputs

The first amendment already defines an inconclusive reading, the (−5, +5)
equivalence range for the guard effect, mechanism outputs and a matched
trajectory set. Two details were missing.

- **Mechanism source and status.** Read guard vetoes, braking vetoes, escape
  steps and their first steps from `algorithm_metadata.hybrid_mechanism` in
  each episode record. Report them by plant as well as by arm and group. They
  are descriptive and have no threshold, because they show how an effect
  arises and do not decide whether it exists. A hybrid row with a `null`
  block stops the analysis, because the count would otherwise read as zero.
- **Paired trajectories across plants.** Add one matched eight-arm set per
  group and controller, chosen by the first amendment's rule over all eight
  arms. It shows the same scenario and seed with both robot sizes.

## Cost

Unit: one controller on one scenario and seed in one arm. The parent matrix has
57 scenarios and 30 evaluation seeds.

| Change | Additional episodes | Basis |
| --- | ---: | --- |
| Width-scaled group | 0 | The seven cells already run in every arm. |
| Legacy plant arms | 13,680 | 2 controllers × 4 arms × 57 scenarios × 30 seeds |
| **RQ3 robot arms after this amendment** | **27,360** | 13,680 under the first amendment, doubled by the plant |

The `G1E1` rows of the legacy plant campaign cannot replace the new `P0` rows,
because that campaign runs the 0.0.8 scenarios. Using the 32.32 s average
episode time of the 0.0.8 continuous hybrid v4 archive as a proxy, the plant
arms need about 123 worker-hours. This is an **unmeasured estimate**. The 1.0 m
robot may stop or time out at different rates. [RQ3 controls cost][controls]

## Launch check

In the planned dry stop before the first episode, confirm for every arm that
the applied robot radius is 1.0 m under `P0` and 0.45 m under `P1`. Confirm
that `limited_reverse` is false under `P0`, and that both plants list the same
scenario IDs and the same seed-list digest. Refuse an arm whose applied plant
differs from its binding.

[first]: release_0_2_0_rq3_controls_amendment.md
[acquisition]: https://github.com/ll7/robot_sf_ll7/issues/10669
[parent]: https://github.com/ll7/robot_sf_ll7/issues/10648
[controls-pr]: https://github.com/ll7/robot_sf_ll7/pull/10681
[matrix]: ../../configs/scenarios/classic_interactions_francis2023_release_v0_2_0.yaml
[scaled]: https://github.com/ll7/robot_sf_ll7/issues/10722
[scaled-table]: ../scenario_matrix_v0_2_0.md#width-scaled-confinement-cells
[legacy]: ../../configs/benchmarks/paper_experiment_matrix_v2_h600_s30_benchmark_data_v0_2_0_legacy_plant.yaml
[bindings]: ../../configs/benchmarks/releases/benchmark_data_release_0_2_0_rq3_ablation_bindings.yaml
[old-dev]: ../context/guard_escape_ablation/provenance/independent_review.md
[mechanism-pr]: https://github.com/ll7/robot_sf_ll7/pull/10755
[controls]: https://github.com/ll7/robot_sf_ll7/blob/b2a2e5e059a4c201ea80cc921f30b0435ac78ba7/docs/benchmark/release_0_2_0_rq3_controls.md#cost-and-launch-check
