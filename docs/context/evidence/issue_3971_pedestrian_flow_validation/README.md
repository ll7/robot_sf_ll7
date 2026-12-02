# Issue #3971 Pedestrian Flow Validation Evidence

Claim boundary: diagnostic-only pedestrian-flow validation; no realism thresholds, build gates, robot-vs-crowd safety claims, or benchmark-strength claims.

Evidence status: diagnostic-only smoke evidence. No pass/fail realism threshold was applied.

Major caveats: short CPU fixtures, synthetic maps, no robot inserted, no human-subject realism validation, and no benchmark-strength claim.

## Run Summary

- Schema: `pedestrian_flow_validation.report.v1`
- Scenarios: bidirectional_corridor, bottleneck, forked_route
- Pedestrian counts: [2, 6]
- Duration: 2.0 s
- Timestep: 0.1 s
- Robot inserted: False
- Thresholds applied: False

## Flow Metrics

| scenario | peds | density | avg speed | jam s |
| --- | ---: | ---: | ---: | ---: |
| bidirectional_corridor | 2 | 0.0417 | 1.3977 | 0.0000 |
| bidirectional_corridor | 6 | 0.1250 | 1.3206 | 0.0000 |
| bottleneck | 2 | 0.0417 | 1.2217 | 0.0000 |
| bottleneck | 6 | 0.1250 | 1.1065 | 0.0000 |
| forked_route | 2 | 0.0278 | 1.3928 | 0.0000 |
| forked_route | 6 | 0.0833 | 1.2816 | 0.0000 |

## PATCAL development calibration study (#10554)

### Hypotheses and study design

Written before the first simulation. Development base
`3db9299afadd314b732a23fb126080bd91455f24`, clean at checkout. Scenario and metric
harness from [PR #10550 at adca689](https://github.com/ll7/robot_sf_ll7/tree/adca6891fed71c3c2e722339453c1534889b8bc3/tests/rsf10533_study).
The historical 0.8 m arching miss applies to released speed. The faster arm
already met the criterion. The Seyfried envelope and the Weidmann curve are distinct.

#### Force paths and predictions

- **Speed–density.** Away from the goal the driving acceleration is
  `(v0 e_goal − v)/tau`. The harness starts walkers at 0.50 m/s and the
  plant uses 1.3 times spawn speed for both the target and the Euclidean
  velocity cap, hence a hard 0.65 m/s upper bound even without neighbors.
  Raising the target should remove this ceiling but may overshoot at high
  density. Heterogeneous targets, stronger or longer-range braking and longer
  relaxation can lower the forward speed of a stream. Finite observation
  windows can lose faster walkers and change attained density.
- **Head-on.** The pair acceleration is a sum of two components along and
  perpendicular to `D = normalize(r_hat + lambda (v_j − v_i))`.
  Both contain `exp(−d/B)`, with `B = gamma |r_hat + lambda (v_j − v_i)|`.
  The along and lateral components multiply this by `exp(−(n' B theta)^2)`
  and `−sign(theta) exp(−(n B theta)^2)`, respectively. The legacy angle is
  a raw atan2 difference. This is relative-velocity anisotropy, with no
  separate view-angle gate. Stronger or earlier lateral repulsion should
  raise center clearance, but longer range can suppress turning via the
  angular damping and stall an encounter. A larger tau should let avoidance
  compete longer with goal recovery. The kernel has no pair radius or hard
  contact. Reducing the scored radius can eliminate measured overlap with
  identical trajectories. The 0.80 m comparison must therefore be retained.
- **Arching.** In the legacy wall force the effective distance is
  `q = max(d − (threshold + radius × sigma), epsilon)`; the acceleration
  is proportional to the displacement from the wall or endpoint divided
  by `q^4`. Default sigma is zero, so the 0.35 m agent radius is inactive
  here. Competing repulsion at the two jambs, the low drive and the goal's
  0.20 m braking zone on the aperture plane can inhibit feeding into the
  narrowest opening. Greater drive, a changed wall law or strength, or less
  crowd braking may recover curvature there. Faster discharge can also
  erase the sustained upstream arc at wider doors. A dense arc can be a
  stalled queue. Track unique center crossings separately.
- **Lanes.** Relative motion makes opposing encounters yield a different
  B and angle from following encounters. Greater lateral influence or
  corrected angle wrapping, along with reduced goal recentering (larger
  tau), may enhance segregation. Higher desired speed shortens exposure and
  can increase braking, and large speed spread can disrupt following.
  Wall force changes the usable corridor width. Finite streams and the
  overlap eligibility rule may leave too few measurable episodes.
- **Vortex.** Orthogonal flows can deflect, but straight goals pull agents
  out of a turn and the stack has no persistent shared turning direction.
  We expect parameter changes to increase short-lived deflection more
  readily than same-sign circulation across four quadrants for 2 s.
  Alternative angular response, pair range and tau could allow symmetry
  breaking. This geometry has no walls. A lack of simultaneous occupancy
  cannot establish a failure to circulate.
- **Integration and cap across patterns.** Semi-implicit Euler applies
  `v_next = cap(v + dt a, v_cap)` and advances with `v_next`. The 0.10 s
  step is one fifth of the default 0.50 s drive relaxation time. A smaller
  step at fixed duration probes sensitivity near stiff contacts/jambs, and
  a separate cap factor probes the suppression of lateral acceleration
  without changing the drive target.

#### Run order and evidence

Use the repository development roster, paired across all arms. Keep every
original geometry for the five patterns. Run base, then one factor at a
time, then a small full factorial selected from the observed screen. Keep
the original fixed disc alongside radius-aware head-on metrics. Follow
the upstream episode-level Student/Wilson intervals and thresholds.
Missing eligibility stays visible. Use atomic local shards, aggregate-only
public checkpoints and a fixed CPU envelope. Neither the screening
intervals nor the factorial are held-out confirmation.

#### Reference values

Helbing and Molnár (1995), Sec. IV, used a Gaussian desired speed of
1.34 ± 0.26 m/s and a 0.50 s relaxation time. Their angular weighting and
potential are different from the development kernel, so their force
coefficients do not directly transfer. [Paper](https://arxiv.org/abs/cond-mat/9805244)

Helbing, Farkas and Vicsek (2000) used diameters 0.50–0.70 m and a
0.50 s relaxation time in their escape model. A 0.20 m radius is a
sensitivity bound, while 0.25–0.30 m lies within their modeled range.
[Paper](https://arxiv.org/abs/cond-mat/0009448)

The corridor comparators follow Seyfried et al. (2005), Eq. 2 and Fig. 8,
and Weidmann's planar relation. The Seyfried measurement was single-file,
with an envelope for comparison to planar data. [Seyfried et al.](https://arxiv.org/abs/physics/0506170)
[Weidmann](https://doi.org/10.3929/ethz-b-000242008)

### Sweep checkpoints

<details>
<summary>baseline · 380 episodes</summary>

Aggregate JSON SHA-256 `64eb8c9eace00b093097da8693f55bfb1040aecc54d61a5fc76990b887cf18fe`.

**Fundamental**

| Setting | Geometry | Episodes | density m2 | forward speed m s | delta lower m s | delta upper m s | delta weidmann m s | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| development default | n10 | 10 | 0.160 [0.157, 0.162] (10) | 0.588 [0.586, 0.589] (10) | — (0) | — (0) | -0.752 [-0.754, -0.751] (10) | not measurable |
| development default | n100 | 10 | 1.440 [1.433, 1.447] (10) | 0.558 [0.554, 0.561] (10) | -0.100 [-0.102, -0.097] (10) | -0.393 [-0.397, -0.390] (10) | -0.276 [-0.279, -0.274] (10) | not reproduced |
| development default | n28 | 10 | 0.414 [0.396, 0.431] (10) | 0.601 [0.597, 0.605] (10) | — (0) | — (0) | -0.720 [-0.726, -0.715] (10) | not measurable |
| development default | n46 | 10 | 0.671 [0.653, 0.688] (10) | 0.580 [0.575, 0.586] (10) | — (0) | — (0) | -0.649 [-0.656, -0.643] (10) | not measurable |
| development default | n64 | 10 | 0.943 [0.938, 0.949] (10) | 0.568 [0.565, 0.572] (10) | -0.416 [-0.423, -0.409] (10) | -0.432 [-0.435, -0.428] (10) | -0.520 [-0.526, -0.515] (10) | not reproduced |
| development default | n82 | 10 | 1.197 [1.175, 1.220] (10) | 0.561 [0.556, 0.567] (10) | -0.230 [-0.244, -0.215] (10) | -0.439 [-0.444, -0.433] (10) | -0.392 [-0.404, -0.380] (10) | not reproduced |

**Head on**

| Setting | Geometry | Episodes | closest center distance m | mean lateral deflection m | fixed overlap | safe avoidance | adapted overlap | adapted safe avoidance | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| development default | offset_0.00 | 10 | 0.610 [0.608, 0.612] (10) | 0.309 [0.303, 0.314] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |
| development default | offset_0.15 | 10 | 0.595 [0.594, 0.596] (10) | 0.372 [0.372, 0.373] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |
| development default | offset_0.30 | 10 | 0.584 [0.582, 0.587] (10) | 0.442 [0.441, 0.443] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |
| development default | offset_0.45 | 10 | 0.573 [0.570, 0.575] (10) | 0.511 [0.510, 0.512] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |
| development default | offset_0.60 | 10 | 0.558 [0.557, 0.560] (10) | 0.579 [0.578, 0.580] (10) | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | 10/10 [0.722, 1.000] | 0/10 [0.000, 0.278] | not reproduced |

**Arching**

| Setting | Geometry | Episodes | curved frame fraction | arch hit | unique exit passes | Verdict |
| --- | --- | --- | --- | --- | --- | --- |
| development default | door_0.8 | 30 | 0.056 [0.032, 0.080] (30) | 0/30 [0.000, 0.114] | 0.400 [0.190, 0.610] (30) | not reproduced |
| development default | door_1.2 | 30 | 0.535 [0.508, 0.562] (30) | 21/30 [0.521, 0.833] | 13.200 [12.869, 13.531] (30) | reproduced |
| development default | door_1.8 | 30 | 0.947 [0.931, 0.963] (30) | 26/30 [0.703, 0.947] | 23.800 [23.499, 24.101] (30) | reproduced |
| development default | door_2.4 | 30 | 1.000 [1.000, 1.000] (30) | 29/30 [0.833, 0.994] | 28.700 [28.438, 28.962] (30) | reproduced |

**Lanes**

| Setting | Geometry | Episodes | overlap lane index | eligible overlap s | Verdict |
| --- | --- | --- | --- | --- | --- |
| development default | 16x3.5 | 30 | 0.396 [0.334, 0.458] (30) | 16.370 [15.859, 16.881] (30) | not reproduced |
| development default | 16x5 | 30 | 0.209 [0.178, 0.241] (30) | 14.100 [13.717, 14.483] (30) | not reproduced |
| development default | 24x3.5 | 30 | 0.374 [0.307, 0.440] (30) | 18.677 [18.113, 19.240] (30) | not reproduced |
| development default | 24x5 | 30 | 0.278 [0.224, 0.332] (30) | 16.013 [15.594, 16.432] (30) | not reproduced |

**Vortex**

| Setting | Geometry | Episodes | persistent coherence | vortex hit | eligible crossing s | Verdict |
| --- | --- | --- | --- | --- | --- | --- |
| development default | orthogonal | 30 | 0.000 [-0.000, 0.000] (30) | 0/30 [0.000, 0.114] | 9.717 [9.431, 10.002] (30) | not reproduced |

</details>
