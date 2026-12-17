# ORCA development results for 0.2.0

## Selection outcome on 2026-12-17

**No setting qualified.** The original adapter reached 1,628 goals in
1,680 episodes (96.905%). The two-point allowance requires at least
1,595 arrivals. A loss of 34 arrivals would exceed two percentage points.
The highest adapted count was 1,585 (94.345%). Both settings with a
0.06 m buffer and half share fell ten arrivals short. Relative to the
original, they had 33 fewer collision episodes and 76 more timeouts,
leaving 43 fewer arrivals (−2.560 percentage points). The protocol
therefore stops before confirmation. The preset remains the untuned
development control.

### Selection on 1001–1030

Each row counts 1,680 episodes. Settings list the moving buffer in metres,
correction share and stationary braking. Walls count episodes with a wall
collision. All recorded collision episodes involved pedestrians. The last
three counts before eligibility describe drive commands. An infeasible
command means the search found no admissible sample and requested braking.
The original adapter had no such check, so its counters are unavailable.

| Setting | Arrivals | Collisions | Walls | Timeouts | Commands | Unchecked | Infeasible | Eligible |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 1,628 | 50 | 0 | 2 | 314,448 | — | — | — |
| 0.00 / 0.5 / off | 1,583 | 66 | 0 | 31 | 354,842 | 0 | 38,099 | no |
| 0.00 / 0.5 / on | 1,583 | 66 | 0 | 31 | 354,842 | 0 | 38,099 | no |
| 0.00 / 1.0 / off | 1,544 | 100 | 0 | 36 | 357,305 | 0 | 44,660 | no |
| 0.00 / 1.0 / on | 1,544 | 100 | 0 | 36 | 357,305 | 0 | 44,660 | no |
| 0.06 / 0.5 / off | 1,585 | 17 | 0 | 78 | 388,682 | 0 | 62,228 | no |
| 0.06 / 0.5 / on | 1,585 | 17 | 0 | 78 | 388,682 | 0 | 62,228 | no |
| 0.06 / 1.0 / off | 1,567 | 20 | 0 | 93 | 398,326 | 0 | 73,753 | no |
| 0.06 / 1.0 / on | 1,567 | 20 | 0 | 93 | 398,326 | 0 | 73,753 | no |
| 0.12 / 0.5 / off | 1,584 | 1 | 0 | 95 | 400,468 | 0 | 70,391 | no |
| 0.12 / 0.5 / on | 1,584 | 1 | 0 | 95 | 400,468 | 0 | 70,391 | no |
| 0.12 / 1.0 / off | 1,554 | 1 | 0 | 125 | 418,149 | 0 | 88,051 | no |
| 0.12 / 1.0 / on | 1,554 | 1 | 0 | 125 | 418,149 | 0 | 88,051 | no |

For each paired start the runner recorded 13 distinct effective configuration
hashes. Switching stationary braking alone left all scored trajectory hashes
unchanged at each buffer and share on this panel. The table below changes one
factor at a time from the untuned control (0.00 / 0.5 / off). Differences are
counts for the changed setting minus counts for the control.

| Setting | Δ arrivals | Δ collisions | Δ walls | Δ timeouts | Δ infeasible |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.00 / 0.5 / on | +0 | +0 | +0 | +0 | +0 |
| 0.00 / 1.0 / off | -39 | +34 | +0 | +5 | +6,561 |
| 0.06 / 0.5 / off | +2 | -49 | +0 | +47 | +24,129 |
| 0.12 / 0.5 / off | +1 | -65 | +0 | +64 | +32,292 |

### Confirmation on 1031–1060

| Arm | Scored episodes run | Result |
| --- | ---: | --- |
| Original | 0 | No eligible comparison |
| Adapted | 0 | No setting locked |

The confirmation starts remain unused. No contact speeds or collision
reductions are claimed for that panel.

### Execution and budget

Run the main campaign through `_run_map_episode` with the fixed development
list, differential drive, force recording and the simulation step trace.
The original used the code and preset at `7a6d98b02`. The twelve settings
used `b6cb403b2` and the grid in the locked protocol below. Both used the
main horizon schedule, native RVO2 and the same scene-specific speed limits.
Use `episode_values` for terminal counts. Match the robot pose and speed,
pedestrian positions and observation after reset. Check endpoint replays
against the step trace, commands, outcomes and adapted infeasibility counts.

The 21,840 scored episodes comprise 1,680 original and 20,160 adapted runs.
All 390 separate doorway probes timed out without collision or passage.
All 1,482 endpoint replays matched. Across the 23,712 retained runs, every
paired start matched, the stopped-robot gap was 0.36 m and no invalid reset,
degraded view or solver fallback was recorded. All 5,175,174 adapted commands
were checked, including the probes and replays.

One additional original-adapter attempt stopped during metadata validation.
The check expected the default 1.67 m/s cap in the pedestrian overtaking
scene. [F-09](../../../configs/benchmarks/releases/foundation_register_v0_2_0.yaml)
requires 0.70 m/s there. The corrected check verified that limit on both
the plant and the planner. The simulation inputs stayed fixed. Only missing
records were filled, with one scored result per key.

The [effort history](../../../configs/benchmarks/tuning_effort_history_v1.yaml)
records the development budget separately from historical campaigns.
The SHA-256 of the ordered selection records is
`2afb7abb08a0320fbb6258ed5c0c53b17871d4c28b8bdb9e146d7e0c9e42d8db`.

## Selection and confirmation protocol locked on 2026-12-17

The question is whether one adapted ORCA setting reduces collisions while
maintaining goal arrivals on the main routes. Both arms use the corrected
scenes from #10855 and the stopped-robot response from #10856 at
`7a6d98b022cfa3385935ab341604abf05c57a424`. Pedestrians who can brake in
time aim for a 0.36 m surface gap. The bypass in #10857 is excluded.
Run the unmodified ORCA adapter and preset from that same commit once per
scene and start as the reference. No other planner enters the comparison.

Use a paired factorial design with one held-out confirmation. The twelve
adapted settings all check what the differential drive can execute. Cross
moving pedestrian buffers of 0, 0.06 and 0.12 m with correction shares
of 0.5 and 1.0 and stationary braking off and on. A share of 1.0 assigns
the full avoidance correction to the robot. Keep the standing share at
0.5 and the grid and standing margin at 0.12 m. Report all settings and
each single-factor change from the untuned control (0 m, 0.5, off).

Use the main campaign's maps, horizons, perception, speed limits and
0.1 s step. Score every terminal outcome with `episode_values`. Each of
the 56 feasible scenes contributes 30 starts per arm, so each has equal
weight. Compare identical resets. Verify native RVO2 execution, complete
keys, valid starts, intact observations and deterministic replay of the
first and last start for every scene and arm. Record checked, unchecked
and infeasible commands separately. The original adapter has no drive
check. Report its command count separately from the adapted counters.

- **Select once** on development starts 1001–1030. Score 21,840 episodes
  across the reference and twelve settings. A setting qualifies if its
  goal arrival rate is at least the reference rate minus two percentage
  points. Of those that qualify, choose the fewest collision episodes,
  then more arrivals, smaller buffer, smaller share and finally braking
  on. Publish the entire table and one global choice before confirmation.
  Stop if none qualify.
- **Confirm once** on 1031–1060. Score 3,360 episodes across the reference
  and that choice. Require the same arrival floor, strictly fewer collision
  episodes, no more wall collision episodes, no false doorway success and
  zero unchecked commands from the adapted drive. Record timeouts, the
  active and passive first contacts, and robot and relative contact speeds.
  A failure ends the comparison. No runner-up or further tuning is allowed.

Keep the impassable 0.58 m doorway outside both scores. Count an arrival
or a crossing to the far side of the wall as a false success. The two
stages add 390 and 60 doorway probes and 1,482 and 228 endpoint replays,
respectively. Replays never enter the scores. These runs use development
starts only. Sealed evaluation starts are excluded.

## Adapted ORCA development protocol, 2026-12-15

The original experiment below compared settings for standing people and
reverse driving. The crossing contacts in #10851 motivate a separate test.
A walking pedestrian may contribute less than half of the motion needed to
avoid contact. Even when the planar velocity clears the pedestrian, a robot
that must turn first may enter the pedestrian's path.

On 2026-12-15 the foundation preset identified the **untuned development
control** with zero moving buffer, half share and stationary braking off.
The corrected scenarios and pedestrian response were still pending. The
original results below do not establish how this adapter performs.

Native RVO2 constructs the velocity constraints. Adapted ORCA moves each
agent's constraint by its assigned share of the correction from the robot's
current velocity. Grid walls retain priority and their original offsets.
The robot uses the observed pedestrian velocity through its next command
and a simulated stop. It projects queued setpoints first, then checks reachable
turns and forward speeds against the constraints and swept clearances.
It chooses the closest sampled velocity, preferring less turn on ties.
At rest it can turn to align. When no sample passes, it records infeasibility
and brakes as hard as the drive allows. This is a bounded search with
constant-velocity observations and carries no collision-free guarantee.

### Paired comparison

Use the main runner, its horizons, perception and speed profile for every
setting. Keep the standing share at 0.5 and the grid and standing margin at
0.12 m. Cross moving buffers of 0, 0.06 and 0.12 m with moving shares of
0.5 and 1.0 and stationary braking off and on. Compare all 12 settings
with the original adapter on the same resets. Report the single-factor
differences from the untuned control.

On development starts 1001–1030, weight the 56 feasible scenes equally
and count every terminal outcome. Keep settings within two percentage
points of the original adapter's completion rate or better. Choose once
by lowest collision rate, then higher completion, smaller buffer, smaller
share and finally braking on. Stop if none qualify. Keep the impassable
doorway as a separate refusal probe.

Confirm only that choice against the original adapter on 1031–1060.
Require the same completion floor, strictly fewer collision episodes,
no increase in wall collisions, no false doorway success and no unchecked
commands. Check all keys and resets, exclude fallback execution and repeat
the first and last start of each scene and setting to verify replay.
Report contact speeds, moving and stopped contacts, infeasible commands and
timeouts. A failed confirmation ends the comparison.

## Original experiment

All eight factorial settings completed 120 of 120 routes without contact or
timeout. The registered tie-breaks select a 0.5 avoidance share, no extra
braking and a 0.28 m planner radius. Minimum observed clearance varied between
0.1127 m and 0.2262 m across settings. The decision rule uses clearance to
describe the differences.

Reverse-capable and forward-only produced equal success, collision and timeout
counts throughout the paired comparison. Reverse was used only at the
impassable doorway. Clearance fell from 0.3010 m to 0.0004 m on the development
seeds and from 0.3250 m to 0.0013 m on the transfer seeds. The registered
no-regression rule selects forward-only.

### Original release settings

The [foundation preset](../../../configs/algos/orca_release_v0_2_0.yaml)
at `01109351c` defines the original comparator.
Its signed action range supports switching to `reverse_capable` when the bound
plant permits reverse. The conversion tracks a planar ORCA velocity using
bounded differential-drive commands. It picks the shorter rear-aligned turn
for aft targets and checks rear clearance along a predicted arc through
braking. Sections 2–3 of Alonso-Mora et al. motivate tracking the planar
reference. Their algorithm also restricts the solver to velocities with a
bounded tracking error. The adapter implements the command conversion and
uses a geometric rear check. [Alonso-Mora et al. (2013, DARS 2010)][nhorca]

The 1.67 m/s travel cap is the operating assumption in #10675. The 1.0 rad/s
turn limit is the plant setting in #10676. The 0.12 m margin for stationary
people is inherited from #10657. The ORCA agent range (10 m), neighbor cap (10),
agent and obstacle horizons (6 s and 3 s), occupancy heading search, commitment
bias and forward steering gain and slowdown are inherited from the stacked
adapter. The experiments held these fixed. Use the new binding for the
standalone ORCA row in the campaign prepared by #10680.

## Run scope and custody

The [protocol](protocol.md) was committed at
`cfc06c4d28ee5d032940067f593c18cc37512306` before any experiment episode.
The runtime source was frozen at `b80bf9f2f860cdaeab4300a8bf9b557fab423792`.
The native solver and effective plant were checked on the execution node at
reset, before the first planner action, in all eight scenarios. Both parts
exited 0 with all 1,500 requested rows present. These are development and
transfer checks on the stacked simulator with explicit foundation limits.
The integrated observation and drive updates in #10676, #10677 and #10679
are separate from this experiment.

The recorded JSON Lines outputs have these SHA-256 digests.

| Part | SHA-256 |
| --- | --- |
| A | `6017e4fea5390493ef541729474b828119071cce6279fda844d49bb8ec59d3dc` |
| B | `2ed5997bc40fa25a6644f0fc2bb5224b792de1ee7a8fdb4bce58e4554c8dd9e0` |

Measured wall times were 142.24 s for 960 Part A episodes and 115.22 s for
540 Part B episodes, each using the commands below with seven one-thread
workers. This is the workload timing on the frozen study source. The pre-study
baseline ran zero episodes of this matrix. No runtime comparison is claimed.

Reproduce from the repository root with the vendored RVO2 dependency and a
Python 3.13 environment. Put the capability fixture files under
`scratch/configs/scenarios/` and the foundation probe SVG under
`scratch/maps/successor_svg_maps/`, retaining their original relative paths
at the commits named in the protocol.

```sh
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1 SDL_VIDEODRIVER=dummy
PYTHONPATH=. python docs/experiments/10675-orca/run.py --fixtures scratch --part preflight
PYTHONPATH=. python docs/experiments/10675-orca/run.py --fixtures scratch --part a --workers 7 > part-a.jsonl
PYTHONPATH=. python docs/experiments/10675-orca/run.py --fixtures scratch --part b --part-a part-a.jsonl --workers 7 > part-b.jsonl
```

The tables show episode counts and the lowest sampled surface clearance over
each row. Each Part A setting pools 30 episodes per case. In Part B, F and R
mean forward-only and reverse-capable, respectively. A contact-free timeout
is the intended outcome at the impassable doorway.

[nhorca]: https://doi.org/10.1007/978-3-642-32723-0_15

### Part A pooled over the four cases

| Share | Brake | Planner radius (m) | Success | Collision | Timeout | Min clearance (m) |
| ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| 0.5 | off | 0.28 | 120 | 0 | 0 | 0.1127 |
| 0.5 | off | 0.40 | 120 | 0 | 0 | 0.2262 |
| 0.5 | on | 0.28 | 120 | 0 | 0 | 0.1127 |
| 0.5 | on | 0.40 | 120 | 0 | 0 | 0.2262 |
| 1.0 | off | 0.28 | 120 | 0 | 0 | 0.1200 |
| 1.0 | off | 0.40 | 120 | 0 | 0 | 0.1668 |
| 1.0 | on | 0.28 | 120 | 0 | 0 | 0.1200 |
| 1.0 | on | 0.40 | 120 | 0 | 0 | 0.1668 |

### Part A by case

| Scenario | Share | Brake | Planner radius (m) | Success | Collision | Timeout | Min clearance (m) |
| --- | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| standing_person | 0.5 | off | 0.28 | 30 | 0 | 0 | 0.1603 |
| standing_person | 0.5 | off | 0.40 | 30 | 0 | 0 | 0.2262 |
| standing_person | 0.5 | on | 0.28 | 30 | 0 | 0 | 0.1603 |
| standing_person | 0.5 | on | 0.40 | 30 | 0 | 0 | 0.2262 |
| standing_person | 1.0 | off | 0.28 | 30 | 0 | 0 | 0.1885 |
| standing_person | 1.0 | off | 0.40 | 30 | 0 | 0 | 0.2388 |
| standing_person | 1.0 | on | 0.28 | 30 | 0 | 0 | 0.1885 |
| standing_person | 1.0 | on | 0.40 | 30 | 0 | 0 | 0.2388 |
| francis2023_join_group | 0.5 | off | 0.28 | 30 | 0 | 0 | 0.1127 |
| francis2023_join_group | 0.5 | off | 0.40 | 30 | 0 | 0 | 0.2308 |
| francis2023_join_group | 0.5 | on | 0.28 | 30 | 0 | 0 | 0.1127 |
| francis2023_join_group | 0.5 | on | 0.40 | 30 | 0 | 0 | 0.2308 |
| francis2023_join_group | 1.0 | off | 0.28 | 30 | 0 | 0 | 0.1200 |
| francis2023_join_group | 1.0 | off | 0.40 | 30 | 0 | 0 | 0.1668 |
| francis2023_join_group | 1.0 | on | 0.28 | 30 | 0 | 0 | 0.1200 |
| francis2023_join_group | 1.0 | on | 0.40 | 30 | 0 | 0 | 0.1668 |
| francis2023_leave_group | 0.5 | off | 0.28 | 30 | 0 | 0 | 0.1178 |
| francis2023_leave_group | 0.5 | off | 0.40 | 30 | 0 | 0 | 0.2380 |
| francis2023_leave_group | 0.5 | on | 0.28 | 30 | 0 | 0 | 0.1178 |
| francis2023_leave_group | 0.5 | on | 0.40 | 30 | 0 | 0 | 0.2380 |
| francis2023_leave_group | 1.0 | off | 0.28 | 30 | 0 | 0 | 0.1201 |
| francis2023_leave_group | 1.0 | off | 0.40 | 30 | 0 | 0 | 0.2401 |
| francis2023_leave_group | 1.0 | on | 0.28 | 30 | 0 | 0 | 0.1201 |
| francis2023_leave_group | 1.0 | on | 0.40 | 30 | 0 | 0 | 0.2401 |
| francis2023_pedestrian_obstruction | 0.5 | off | 0.28 | 30 | 0 | 0 | 0.3262 |
| francis2023_pedestrian_obstruction | 0.5 | off | 0.40 | 30 | 0 | 0 | 0.3221 |
| francis2023_pedestrian_obstruction | 0.5 | on | 0.28 | 30 | 0 | 0 | 0.3262 |
| francis2023_pedestrian_obstruction | 0.5 | on | 0.40 | 30 | 0 | 0 | 0.3221 |
| francis2023_pedestrian_obstruction | 1.0 | off | 0.28 | 30 | 0 | 0 | 0.3262 |
| francis2023_pedestrian_obstruction | 1.0 | off | 0.40 | 30 | 0 | 0 | 0.3221 |
| francis2023_pedestrian_obstruction | 1.0 | on | 0.28 | 30 | 0 | 0 | 0.3262 |
| francis2023_pedestrian_obstruction | 1.0 | on | 0.40 | 30 | 0 | 0 | 0.3221 |

### Part B paired results

| Seeds | Scenario | Success F→R | Collision F→R | Timeout F→R | Min clearance F→R (m) | Reverse episodes | Reverse steps |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1001–1030 | standing_person | 30→30 | 0→0 | 0→0 | 0.1603→0.1603 | 0 | 0 |
| 1001–1030 | francis2023_join_group | 30→30 | 0→0 | 0→0 | 0.1127→0.1127 | 0 | 0 |
| 1001–1030 | francis2023_leave_group | 30→30 | 0→0 | 0→0 | 0.1178→0.1178 | 0 | 0 |
| 1001–1030 | francis2023_pedestrian_obstruction | 30→30 | 0→0 | 0→0 | 0.3262→0.3262 | 0 | 0 |
| 1001–1030 | francis2023_narrow_hallway | 30→30 | 0→0 | 0→0 | 0.3840→0.3840 | 0 | 0 |
| 1001–1030 | francis2023_narrow_doorway | 0→0 | 0→0 | 30→30 | 0.3010→0.0004 | 30 | 3222 |
| 1001–1030 | francis2023_frontal_approach | 30→30 | 0→0 | 0→0 | 0.4082→0.4082 | 0 | 0 |
| 1001–1030 | slow_walker | 30→30 | 0→0 | 0→0 | 0.3110→0.3110 | 0 | 0 |
| 4001–4010 | standing_person | 10→10 | 0→0 | 0→0 | 0.1743→0.1743 | 0 | 0 |
| 4001–4010 | francis2023_narrow_hallway | 10→10 | 0→0 | 0→0 | 0.3803→0.3803 | 0 | 0 |
| 4001–4010 | francis2023_narrow_doorway | 0→0 | 0→0 | 10→10 | 0.3250→0.0013 | 10 | 959 |
