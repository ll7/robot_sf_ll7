# Issue #10675: Hybrid v4 With Reverse, Paired On Development Seeds

This note records the paired check of the four frozen hybrid v4 planners when the robot may drive
backwards (0.2.0 decision F-12, [#10675](https://github.com/ll7/robot_sf_ll7/issues/10675)). It is
development evidence, not benchmark evidence: ten development seeds and four hand-picked scenarios.

## Setup

- Code: the PR branch for #10675 at commit 574f2e6fa (single reverse switch, reverse metrics,
  direction dwell).
- Scenarios from the 0.0.8 release input: `francis2023_narrow_hallway`, `francis2023_narrow_doorway`
  (the declared impassable doorway probe), `francis2023_frontal_approach`,
  `francis2023_pedestrian_obstruction` (a slow person ahead). Seeds 1001-1010, horizon 600, dt 0.1.
- Arms, all with a forward cap of 1.67 m/s:
  - `off`: reverse off (0.0.8 release input with `max_linear_speed: 1.67`).
  - `on`: `classic_interactions_francis2023_foundation_reverse_v1.yaml` (reverse cap 1.67 m/s) with
    the plant-derived direction dwell of 3.34 s.
  - `on_nodwell`: as `on` with `params.reverse_direction_dwell_s: 0`, the behaviour before the dwell.
- The replay harness explicitly selects `params.v4_reverse_candidates_enabled: true` for both
  reverse arms. The 0.2.0 main profile keeps the Hybrid v4 candidate set forward-only.
- Rocking is `direction_changes` per episode. The analysis plan was written before the run:
  [ANALYSIS_PLAN.md](evidence/issue_10675_reverse_hybrid_v4_2026-12-07/ANALYSIS_PLAN.md).
- Reproduce: `python docs/context/evidence/issue_10675_reverse_hybrid_v4_2026-12-07/run_arm.py <variant> <arm> <outdir>` from the repository root, then
  `python docs/context/evidence/issue_10675_reverse_hybrid_v4_2026-12-07/summarize.py docs/context/evidence/issue_10675_reverse_hybrid_v4_2026-12-07/rows.jsonl`.

## Result

S/C/F = success / collision / non-collision failure over ten seeds. All 480 published rows
have `timeout: null` because the runner read `metrics.timeout`. All 184 non-collision
failures have the generic `termination: terminated`, so the published rows support only the
broader failure category in place of the preregistered timeout counts.

| Variant | Scenario | off S/C/F | on S/C/F | on, no dwell S/C/F | S->F on vs off | F->S on vs off | rocking on: mean / max / eps>=4 | rocking no dwell: mean / max / eps>=4 | reverse eps on |
|---|---|---|---|---|---|---|---|---|---|
| fast_progress_static_escape | narrow_hallway | 9/0/1 | 9/0/1 | 7/0/3 | 0 | 0 | 1.6 / 4 / 1 | 3.9 / 13 / 3 | 7 |
| fast_progress_static_escape | narrow_doorway | 0/0/10 | 0/0/10 | 0/0/10 | 0 | 0 | 7.3 / 8 / 10 | 10.5 / 11 / 10 | 10 |
| fast_progress_static_escape | frontal_approach | 9/0/1 | 8/0/2 | 7/0/3 | 1 | 0 | 1.7 / 6 / 3 | 3.7 / 14 / 3 | 4 |
| fast_progress_static_escape | pedestrian_obstruction | 9/0/1 | 8/0/2 | 7/0/3 | 1 | 0 | 0.9 / 3 / 0 | 2.1 / 8 / 3 | 4 |
| fast_progress_static_escape_continuous | narrow_hallway | 8/0/2 | 6/0/4 | 7/0/3 | 3 | 1 | 2.3 / 5 / 3 | 4.4 / 16 / 4 | 8 |
| fast_progress_static_escape_continuous | narrow_doorway | 0/0/10 | 0/0/10 | 0/0/10 | 0 | 0 | 7.3 / 8 / 10 | 9.8 / 11 / 10 | 10 |
| fast_progress_static_escape_continuous | frontal_approach | 8/0/2 | 9/0/1 | 7/0/3 | 1 | 2 | 1.7 / 5 / 4 | 3.3 / 12 / 3 | 4 |
| fast_progress_static_escape_continuous | pedestrian_obstruction | 10/0/0 | 9/0/1 | 7/0/3 | 1 | 0 | 1.4 / 5 / 2 | 2.9 / 10 / 3 | 4 |
| bottleneck_yield_v4 | narrow_hallway | 9/0/1 | 10/0/0 | 8/0/2 | 0 | 1 | 0.9 / 4 / 1 | 2.8 / 13 / 2 | 3 |
| bottleneck_yield_v4 | narrow_doorway | 0/0/10 | 0/0/10 | 0/0/10 | 0 | 0 | 7.2 / 8 / 10 | 10.3 / 11 / 10 | 10 |
| bottleneck_yield_v4 | frontal_approach | 9/0/1 | 8/0/2 | 7/0/3 | 1 | 0 | 1.6 / 5 / 3 | 3.6 / 13 / 3 | 4 |
| bottleneck_yield_v4 | pedestrian_obstruction | 10/0/0 | 8/0/2 | 7/0/3 | 2 | 0 | 1.2 / 4 / 1 | 2.6 / 9 / 3 | 4 |
| collision_guard_v4 | narrow_hallway | 9/0/1 | 10/0/0 | 8/0/2 | 0 | 1 | 0.9 / 4 / 1 | 2.8 / 13 / 2 | 3 |
| collision_guard_v4 | narrow_doorway | 0/0/10 | 0/0/10 | 0/0/10 | 0 | 0 | 7.2 / 8 / 10 | 10.3 / 11 / 10 | 10 |
| collision_guard_v4 | frontal_approach | 9/0/1 | 8/0/2 | 7/0/3 | 1 | 0 | 1.6 / 5 / 3 | 3.6 / 13 / 3 | 4 |
| collision_guard_v4 | pedestrian_obstruction | 10/0/0 | 8/0/2 | 7/0/3 | 2 | 0 | 1.2 / 4 / 1 | 2.6 / 9 / 3 | 4 |

Totals over 160 paired episodes per arm: off 109/0/51, on 101/0/59, on without dwell 86/0/74.
Against off, reverse with the dwell turns 13 successes into non-collision failures and
5 non-collision failures into successes. Without the dwell the counts are 24 and 1. All arms
recorded zero collisions. Direction changes fall from 792 to 460 in total. Episodes with four or
more changes fall from 75 to 63 (35 to 23 outside the doorway probe).

## Interpretation

- With dwell, 63 episodes still have at least four direction changes, so the arm misses the
  preset bar. Dwell reduces direction changes and recovers 15 successes versus reverse without
  dwell.
- Reverse with dwell yields fewer successes for each Hybrid v4 variant across these development
  scenarios. Each variant has more success-to-failure flips than failure-to-success flips.
