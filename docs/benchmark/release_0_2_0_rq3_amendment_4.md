# 0.2.0 guard and escape protocol amendment 4

**11 December 2026.** Written before any episode of the plant added here exists
on evaluation seeds. It is not written blind: the `P1` and `P0` campaigns of
the [second][second] and [third][third] amendments have run, and their
registered readings are known. Among them, the plant moderation `M` holds:
under the legacy plant the guard removes more wall contacts in the
confinement groups than under the 0.2.0 plant. This amendment asks which part of the legacy plant causes
that. The first three amendments stay in force; nothing below changes a rule
they set or a reading they produced.

## Why the radius gets its own plant

`P0` differs from `P1` in a bundle of settings, not in one. The legacy robot is
larger (radius 1.0 m instead of 0.45 m). The legacy plant also uses another
wall force, which in turn selects another pedestrian response to the robot
(`inverse_cubic_center_distance_v1` instead of `karamouzas_2014_ttc_v1`). It
keeps each scenario's own pedestrian radius and speeds instead of the 0.2.0
values (0.28 m, 1.30 m/s), sees all around without occlusion or range limit,
and drives with the legacy speed, acceleration and turning limits and without
reverse. [Plant settings][p1-config], [Legacy plant][legacy]

The second amendment named the radius as the declared mechanism but said that
the bundle, not the radius, is what `P0` estimates. A development study on the
0.0.8 plant suggested that the room a robot has in an opening decides whether
the guard has walls to protect against. [Development study][old-dev] The
frozen campaigns cannot yet say whether the radius alone reproduces the
moderation.

## The radius-only plant `P0r`

`P0r` is `P1` with one change: `robot_config.radius` is 1.0 m. The robot
keeps the 0.2.0 drive limits, reverse cap, wall force, pedestrian response,
pedestrian sizes and speeds, and limited view. The [campaign file][p0r] is a
copy of the `P1` file that changes only its name, its episode count, the radius
and its scenario list. A test compares the two files key by key and allows
only those four differences and the goal rule. The simulator passes the robot
radius to the pedestrian force, so pedestrians react to the larger body.
[P0r tests][tests]

The goal rule differs since the correction of 23 December 2026: `P1` draws goals
that leave 0.35 m between body and wall, `P0r` keeps the earlier 0.10 m. The
1.0 m robot has no such goal in `francis2023_narrow_hallway_scaled_v1`. A
comparison of `P0r` with `P1` therefore includes slightly different goals.

The design matches the other plants: the same two hybrids, the same eight
arms (guard on or off × escape on or off), the same 30 sealed evaluation seeds,
time limits and controller files. No arm is taken from an earlier campaign.

### Which cells `P0r` runs

Two load-time checks decide which cells a 1.0 m robot can run under the 0.2.0
plant. Both were measured with the `P0r` file on development seeds.

- **Route clearance.** The same seven cells as in the third amendment fail,
  with the same margins: the three scaled doorways (−0.46 m), the three scaled
  bottlenecks (−0.105 m) and `francis2023_narrow_doorway` (−0.60 m). The
  declared-probe exception does not apply at radius 1.0.
- **Start clearance.** The 0.2.0 pedestrian model refuses an authored
  pedestrian start closer to any possible robot start than the robot radius
  plus the pedestrian radius plus 0.1 m plus one second at the speed cap.
  With the 1.0 m robot this distance is 3.07 m. Five cells fail:
  `francis2023_down_path`, `francis2023_following_human`,
  `francis2023_leading_human` and `francis2023_accompanying_peer` (2.83 m) and
  `francis2023_join_group` (2.52 m). `P0` loads them because the check belongs
  to the 0.2.0 pedestrian model, which `P0` does not use.
  [Start clearance][start]

So `P0r` runs 45 of the 57 cells; the [bindings][bindings] list the twelve
excluded cells under `plant.P0r.excluded_scenarios`. None of the twelve is in
the static constriction, portal or crowding-control group, so every
registered reading below is computed on complete groups. The width-scaled
group is read under `P1` only, as in the third amendment.

## Registered readings

For each controller and group, let `Γ1`, `Γ0` and `Γr` be the guard main
effects of the first amendment under `P1`, `P0` and `P0r`, on the share of
episodes with at least one wall contact. The second amendment's moderation is
`M = Γ1 − Γ0`. Define the radius moderation `Mr = Γ1 − Γr` and the remainder
`D = M − Mr = Γr − Γ0`, the part of the moderation that the radius alone does
not reproduce.

**`radius_moderation`.** Read `Mr` exactly as the second amendment reads `M`:
the static constriction and portal groups, the crowding-control group as
control, the expectation `Mr > 0`, the five rules of the first amendment in
their order (holds, reverses, negligible, inconclusive, partial), the
five-point threshold and the (−5, +5) equivalence range.

**`radius_share`.** For each confinement group, in this order:

1. If `M` does not qualify as positive (point estimate at least 5 points and
   interval above zero), there is nothing to share: `no_plant_moderation`.
2. If `Mr` qualifies as positive and the interval of `D` lies strictly inside
   (−5, +5): **radius carries it**.
3. If `Mr` does not qualify as positive and `D` qualifies as positive:
   **other plant parts matter**.
4. Otherwise: **partial**. This covers a radius that reproduces part of `M`,
   a radius that reproduces more than `M`, and intervals too wide to decide.

Groups with `no_plant_moderation` do not vote. If no group votes, the reading
is not applicable. If every voting group gives the same reading 2 or 3, that is
the reading for the controller; any other mix is partial. The share `Mr / M`
is reported for each voting group as a description; the reading uses only
the rules above.

The bootstrap is the one the other RQ3 readings use: 10,000 paired draws of
whole seed blocks and 95 % percentile intervals. The earlier amendments fixed
no generator seed; this one takes the first declared evaluation seed, as the
0.0.8 protocol does. [0.0.8 protocol][old-protocol] One analysis covers all
three plants, and it is the reported analysis for `P0` and `P1` as well: if
the earlier `P0`/`P1` analysis used another generator seed, its intervals are
replaced by this one's, while point estimates do not depend on the seed. Each draw keeps all twelve arms of a sampled seed together, so
`M`, `Mr` and `D` come from the same draws, and adding `P0r` changes no `P0`
or `P1` number of an analysis with the same generator seed.

Descriptive only: `Mr` on collision-free completion, the radius main effect,
the radius-by-escape and three-way interactions, all `P0r` arm and cell rates,
and the mechanism counts under `P0r`.

## Cost

Unit: one controller on one scenario and seed in one arm.

| Change | Episodes | Basis |
| --- | ---: | --- |
| `P0r` arms | 10,800 | 2 controllers × 4 arms × 45 scenarios × 30 seeds |
| **RQ3 robot arms after this amendment** | **36,480** | 25,680 of the third amendment plus `P0r` |

A development-seed smoke run of `P0r` on two cells (`classic_doorway_low`,
`francis2023_entering_room`), seeds 1001–1002 and the arms `G0E0` and `G1E1`
of hybrid v4 ran 8 episodes in 18.1 s each on average. All 8 succeeded within
86–181 steps. Every record shows radius 1.0 m, reverse enabled, the 0.2.0
pedestrian response and a mechanism block; only the `G1E1` arm records guard
vetoes. Taking 18.1 s per episode, the 10,800 episodes need about 54
worker-hours. That is a lower bound, because the smoke episodes ended early.
If every episode ran to the mean horizon of the 45 cells (492 steps), at the
0.079 s per step fitted for the earlier plant campaigns, the need would be
about 142 worker-hours. Both figures are **unmeasured estimates**.

## Launch check

In the dry stop before the first episode, confirm for every `P0r` arm that the
applied robot radius is 1.0 m, that `legacy_release_0_0_8` is false and
`limited_reverse` true, as under `P1`, and that the scenario IDs equal the
`P1` IDs without the twelve excluded cells, in the same order. The seed-list
digest must equal that of `P1` and `P0`.

[second]: release_0_2_0_rq3_amendment_2.md
[third]: release_0_2_0_rq3_amendment_3.md
[p1-config]: ../../configs/benchmarks/paper_experiment_matrix_v2_h600_s30_benchmark_data_v0_2_0_rq3_P1.yaml
[legacy]: ../../configs/benchmarks/paper_experiment_matrix_v2_h600_s30_benchmark_data_v0_2_0_legacy_plant.yaml
[old-dev]: ../context/guard_escape_ablation/provenance/independent_review.md
[p0r]: ../../configs/benchmarks/paper_experiment_matrix_v2_h600_s30_benchmark_data_v0_2_0_rq3_P0r.yaml
[tests]: ../../tests/benchmark/test_release_0_2_0_rq3_amendment_4.py
[start]: ../../robot_sf/sim/pedestrian_speed_model.py
[bindings]: ../../configs/benchmarks/releases/benchmark_data_release_0_2_0_rq3_ablation_bindings.yaml
[old-protocol]: ../context/evidence/issue_10534_10535_rsfeval1_2026-12-02/payload/PREREGISTRATION.md
