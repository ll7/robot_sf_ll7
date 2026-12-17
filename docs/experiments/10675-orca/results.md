# ORCA development results for 0.2.0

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

## Selection outcome

**0.2.0 verdict — no admissible candidate; existing adapter kept.**

The [pre-declared rule][selection] for the follow-up sweep on 2026-12-17
allowed the arrival rate to fall by at most two percentage points from the
existing adapter's rate. The qualifying candidate with the fewest collisions
would advance to confirmation. The best candidate reached 1,585 arrivals,
ten short of the required 1,595. Confirmation did not run.

`fixf3b_report.md` gives the rule and counts below. Each setting used the
same 1,680 scored starts on development seeds 1001–1030. Tied settings
share a row. Counts are per setting and exclude the impassable doorway probe.

| Adapter or candidate | Arrivals | Collisions | Timeouts |
| --- | ---: | ---: | ---: |
| Existing adapter | 1,628 | 50 | 2 |
| Most arrivals among candidates (`m06-s05-b0`, `m06-s05-b1`) | 1,585 | 17 | 78 |
| Fewest collisions (`m12-s05-b0`, `m12-s05-b1`) | 1,584 | 1 | 95 |
| Fewest collisions (`m12-s10-b0`, `m12-s10-b1`) | 1,554 | 1 | 125 |

`orcadiag1_report.md` traced 52 of the 95 timeouts for `m12-s05-b0` to
five doorway scenes. The stationary braking switch reached the adapter.
Turning it on changed no command across 10,080 paired comparisons, as
verified by matching trace hashes. [Draft PR #10854][draft] contains the
tuning code and the full comparison.

[selection]: https://github.com/ll7/robot_sf_ll7/blob/b6cb403b2c13699265768716ca29a37bda1521b2/docs/experiments/10675-orca/results.md#L3-L48
[draft]: https://github.com/ll7/robot_sf_ll7/pull/10854

## Release settings

The ORCA binding for 0.2.0 is
[`configs/algos/orca_release_v0_2_0.yaml`](../../../configs/algos/orca_release_v0_2_0.yaml).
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
