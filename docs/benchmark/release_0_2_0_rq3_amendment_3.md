# 0.2.0 guard and escape protocol amendment 3

**10 December 2026.** Written before any 0.2.0 RQ3 episode on evaluation seeds
exists. This third amendment narrows the legacy plant `P0` of the [second
amendment][second] to the cells its robot can pass. The [first
amendment][first] and the second amendment stay in force except where this
text says otherwise. The 0.2.0 plant `P1` does not change.

## Why seven cells leave `P0`

Before a campaign runs its first episode, the benchmark checks every scenario
route against the robot body. This route-clearance preflight measures the
smallest distance from the route's centre line to a wall. If that distance is
smaller than the robot radius, the robot cannot follow the route without
touching the wall, and the campaign stops before any episode.
[Route-clearance preflight][preflight] The one declared exception is the
0.2.0 impassable probe, `francis2023_narrow_doorway`, under the 0.2.0 plant.

A launch rehearsal of the `P0` campaign stopped at this check. With the 1.0 m
legacy radius, the routes of seven of the 57 cells pass closer to a wall than
the robot radius. Under `P1` with its 0.45 m radius, all 57 cells pass. The
margins below were measured with both campaign files on development seeds
1001–1002.

| Cell | Closest wall to route centre line (m) | `P0` margin (m) | `P1` margin (m) |
| --- | ---: | ---: | ---: |
| `classic_doorway_{low,medium,high}_scaled_v1` | 0.54 | −0.46 | 0.09 |
| `classic_bottleneck_{low,medium,high}_scaled_v1` | 0.895 | −0.105 | 0.445 |
| `francis2023_narrow_doorway` | 0.40 | −0.60 | −0.05 (declared probe) |

In these cells a `P0` episode could only record a blocked robot, whatever the
guard and escape switches do. Such episodes carry no information about the
guard or the escape. The seventh width-scaled cell,
`francis2023_narrow_hallway_scaled_v1`, passes under `P0` with a margin of
0.03 m and stays in both plants.

**Decision (orchestrator, 10 December 2026).** Before any 0.2.0 RQ3
evaluation data exists, `P0` excludes exactly these seven cells. `P1` keeps
all 57. The `P0` campaign lists its 50 cells by name, and the
[bindings][bindings] record the seven excluded cells under
`plant.P0.excluded_scenarios`.

## What changes

- **Width-scaled confinement group.** Six of its seven cells run under `P1`
  only. The group's guard reading of the second amendment is read under
  `P1`, as before. Its plant contrast is reported as structurally infeasible
  under the legacy plant: the six cells have no `P0` episodes, and the
  preflight margins above are the record. The second amendment already made
  this group descriptive under `P0`. The `P0` rows of
  `francis2023_narrow_hallway_scaled_v1` stay descriptive, with their contacts
  and time-outs.
- **Impassable probe.** `francis2023_narrow_doorway` stays a `P1` probe and
  has no `P0` rows.
- **Plant moderation `M`.** `M = Γ1 − Γ0` on the wall-contact share is
  computed on the three original groups of the [group file][groups]: static
  constriction, portal and crowding control. None of their 18 cells is
  excluded, so each group is complete in both plants. The expectation
  `M > 0` still applies to the static constriction and portal groups. `M` is
  not computed for the width-scaled group.
- **Paired trajectories across plants.** For the width-scaled group, the
  matched eight-arm set is chosen from the one cell that runs in both plants,
  `francis2023_narrow_hallway_scaled_v1`.
- **Launch check.** The second amendment's dry stop asked both plants to list
  the same scenario IDs. Now the `P0` IDs must equal the `P1` IDs without the
  seven excluded cells, in the same order. Both plants keep the same seed-list
  digest.

No other registered rule changes: estimator, bootstrap, thresholds,
equivalence range, readings, horizons, seeds and switch settings stay as the
first two amendments set them.

## Cost

Unit: one controller on one scenario and seed in one arm.

| Change | Episodes | Basis |
| --- | ---: | --- |
| `P1` arms | 13,680 | 2 controllers × 4 arms × 57 scenarios × 30 seeds, unchanged |
| `P0` arms | 12,000 | 2 controllers × 4 arms × 50 scenarios × 30 seeds |
| **RQ3 robot arms after this amendment** | **25,680** | 1,680 fewer than the 27,360 of the second amendment |

With the second amendment's proxy of 32.32 s per episode, the `P0` arms need
about 108 worker-hours instead of 123. This is an **unmeasured estimate**.

[first]: release_0_2_0_rq3_controls_amendment.md
[second]: release_0_2_0_rq3_amendment_2.md
[preflight]: ../../robot_sf/benchmark/camera_ready/_route_clearance.py
[bindings]: ../../configs/benchmarks/releases/benchmark_data_release_0_2_0_rq3_ablation_bindings.yaml
[groups]: ../context/guard_escape_ablation/inputs/groups.yaml
