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

## Pedestrian patterns on the 0.0.8 release plant (#10533)

This is pedestrian-only development evidence for these geometries and initial conditions.
The run imported `robot_sf` and `fast-pysf` from release commit
`373dbfde4f39667cf9e8732dabe7df5118bdeab1` and used the release's default
pedestrian force stack, 0.1 s timestep and legacy force laws. It used explicit
initial states and goals without the robot, population respawns or benchmark
route management. The released-calibration speed cap was 0.65 m/s. Faster
sensitivity cells reused the historical 1.3 m/s calibration with a 0.2 m/s
spread for the existing scenes and a homogeneous cap for crossing and group
scenes. Their results describe the speed intervention only.

The study reused the corrected release builders and order parameters for arching,
doorways and lanes. [Earlier corrected-wall replay](../issue_10056_wall_order_2026-09/README.md) It follows the measurement goals of #10074 (V3/V4, V6 and
V7) where the designs overlap. The companion #10075 harness is outside the pinned
tree. The bottleneck measurements here describe an exit arch and aperture crossings.
The head-on measure is lateral deviation with two reactive walkers. Huber et al.'s
published turning-onset distance measures a different quantity with a prescribed
interferer. [Huber et al. (2014)](https://doi.org/10.1371/journal.pone.0089589)

### Measures and verdict rules

- **Fundamental diagram.** Mean count divided by area and person-time-weighted forward
  speed in the central 5 m × 4 m section from 3 to 10 s. Initial positions fill a
  16 m × 4 m patch in a straight corridor, with no recycling. Compare paired
  episode speed-minus-reference-bound differences at the attained local density.
  The published envelope uses Seyfried et al. Eq. 2 and Fig. 8, with
  `rho = 1 / ((0.36 + 1.06 v) (0.46 + beta v))` and the two published
  effective width coefficients, `beta = 0.05 s` and `0.30 s`. Inversion is
  limited to the reported fit domain of 0.1–1.0 m/s. The envelope reflects the
  range of width assumptions. Weidmann's planar curve is shown as a point
  comparator across all cells. For a band verdict, every episode in the cell
  needs a band comparison, and the intervals for both signed differences
  must establish either agreement or a clear miss. [Seyfried et al. (2005), Eq. 2,
  Fig. 8 and reference 25](https://arxiv.org/abs/physics/0506170)
- **Head-on.** Interpolate lateral centre separation and each walker's departure
  from their initial straight path at the first longitudinal position exchange.
  Measure the continuous closest approach between adjacent states. Safe
  avoidance requires at least 0.10 m mean lateral deflection, 0.80 m minimum
  centre separation (the release collision-disc diameter), both walkers
  departing the encounter and neither leaving the walls. Separation and
  deflection intervals refer to passes only. Each cell starts on a collision course.
- **Arching.** Reuse the legacy exit concentration ratio and require an
  additional spatial signal. In the last half of the 50 s run, measure the
  closest upstream pedestrian in the centre band and in each flank, within
  4 m upstream and 3 m laterally of the exit. A frame shows curvature when
  both flanks sit at least 0.20 m behind the central front. A hit requires
  this curvature in at least half the frames and a legacy ratio of at least
  2.0. Aperture passes use interpolated crossing positions.
- **Lanes.** Absolute direction–lateral position correlation in the central
  8 m, when at least three walkers per direction are progressing above
  0.10 m/s and the two directions' longitudinal ranges overlap. Require
  at least 1 s of overlap per episode and 15 eligible episodes per cell.
  Compare the mean with the historical clear-lane threshold of 0.50.
  The full-trajectory second-half index is a separate legacy diagnostic.
- **Crossing vortex.** Use the velocity component perpendicular to each
  stream's original heading, removing apparent angular motion from straight
  crossing alone. In a central 2.5 m radius, divide the signed tangential
  moment in each quadrant by the sum of radius times speed cap. A hit requires
  one common sign and a magnitude of at least 0.15 in all four quadrants for
  2 s continuously. A valid window has all quadrants occupied and at least
  two walkers from each stream. Require 15 eligible episodes. This is a
  descriptive kinematic screen with a study-defined threshold.
- **Supplementary checks.** Doorway reversals count sign changes in nonzero
  one-second aperture-crossing balances. At least two reversals constitutes
  a hit. For the three-person group, report the middle walker's forward
  displacement relative to the wings, the apex angle, and the proportion
  of frames from 4 to 12 s with both wings within 0.20 m longitudinally of
  the middle walker.

Intervals are pointwise 95% Student intervals across episode means and Wilson
intervals for event fractions. A binary-pattern verdict requires the Wilson
interval to resolve a 50% event rate. The width/length and speed cells share
the same development replicate roster. The analysis treats each cell separately
and makes no family-wide inference. A cell can be **not measurable** because
the comparison lacks coverage or the interval fails to resolve its criterion.
The band is a published reference envelope with no associated coverage probability.

The speed and density observations are from a finite unidirectional planar
corridor window. The measured population can disperse below its initial density.
Seyfried's underlying experiment was periodic and single-file. Some high-population
cells start with intersecting 0.40 m discs, and the legacy plant does not enforce
pedestrian non-penetration. This limits the comparison to a diagnostic result at
the measured densities. No threshold or scene was tuned to the outcomes.

### Reproduce

Use the release lock's benchmark and visualization dependencies and a separate,
clean checkout at the pinned release SHA. The approved development roster is an
input file with one integer per line. The runner writes environment and script
hashes, the case configuration, trajectories, episode measures and aggregates.

```bash
python -B tests/rsf10533_study/rsf10533_run.py \
  --plant "$PLANT_WORKTREE" --seed-file "$DEVELOPMENT_ROSTER" \
  --workers 6 --output "$STUDY_OUTPUT"
```

### Results

The archived bundle includes all 950 native trajectories and the acquisition manifest. Its `SHA256SUMS` digest is
`d5de8380b293a7a0caf35cada846ec61d1301e86bfe5a711d9995dcefa809d92`.

The campaign ran 950 episodes using six single-threaded workers in **37.72 s wall**
and **171.68 CPU s** (user plus system time, including startup and artifact writing).
The following tables use the pinned release plant.

| Pattern | Released-speed observations | n | Verdict |
| --- | --- | ---: | --- |
| Fundamental diagram | Mean speed below the Seyfried envelope at all three comparable densities and below the Weidmann curve at all six tested densities | 60; 30 within band domain | not reproduced |
| Head-on avoidance | All pairs passed and departed, with 0.559–0.610 m cell-mean lateral separation and 0.190–0.242 m mean disc overlap | 50 | not reproduced |
| Exit arching | Curvature and concentration reproduced at 1.2, 1.8 and 2.4 m exits. At 1.2 m, 21/30 hit the criterion (95% CI 52.1–83.3%) | 120; 30 per width | reproduced at 1.2, 1.8 and 2.4 m |
| Bidirectional lanes | Mean overlap-conditioned segregation index of 0.209–0.396 across the four corridor cells. All 95% upper bounds were below 0.50 | 120; 30 per geometry | not reproduced |
| Crossing vortex | 0/30 episodes met the persistent four-quadrant circulation criterion (95% CI 0–11.4%) | 30 | not reproduced |

The 0.8 m exit did not reproduce arching. Passage counts measure centre crossings
within the physical opening. The existing arching builder puts the walking goal
on the exit plane, so these crossings do not measure verified clearance to a downstream goal.

#### Speed versus density

| n | Attained density (people/m²) | Speed (m/s) | Seyfried band (m/s) | Speed minus lower bound (m/s) | Weidmann (m/s) | Speed minus Weidmann (m/s) | Band verdict |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 10 | 0.160 [0.157, 0.162] | 0.588 [0.586, 0.589] | — | — | 1.340 | -0.752 [-0.754, -0.751] | not measurable |
| 10 | 0.414 [0.396, 0.431] | 0.601 [0.597, 0.605] | — | — | 1.321 | -0.720 [-0.726, -0.715] | not measurable |
| 10 | 0.671 [0.653, 0.688] | 0.580 [0.575, 0.586] | — | — | 1.230 | -0.649 [-0.656, -0.643] | not measurable |
| 10 | 0.943 [0.938, 0.949] | 0.568 [0.565, 0.572] | 0.984–1.000 | -0.416 [-0.423, -0.409] | 1.089 | -0.520 [-0.526, -0.515] | not reproduced |
| 10 | 1.197 [1.175, 1.220] | 0.561 [0.556, 0.567] | 0.791–1.000 | -0.230 [-0.244, -0.215] | 0.954 | -0.392 [-0.404, -0.380] | not reproduced |
| 10 | 1.440 [1.433, 1.447] | 0.558 [0.554, 0.561] | 0.657–0.951 | -0.100 [-0.102, -0.097] | 0.834 | -0.276 [-0.279, -0.274] | not reproduced |

Published reference columns show the means of episode-specific reference values at measured densities.

#### Head-on encounters

| Initial offset (m) | n | Passing lateral separation (m) | Mean per-walker deflection (m) | Disc overlap (m) | Safe avoidance [95% CI] | Verdict |
| --- | --- | --- | --- | --- | --- | --- |
| 0.0 | 10 | 0.610 [0.608, 0.613] | 0.309 [0.303, 0.314] | 0.190 [0.188, 0.192] | 0/10 [0.0%, 27.8%] | not reproduced |
| 0.15 | 10 | 0.595 [0.594, 0.596] | 0.372 [0.372, 0.373] | 0.205 [0.204, 0.206] | 0/10 [0.0%, 27.8%] | not reproduced |
| 0.3 | 10 | 0.584 [0.582, 0.587] | 0.442 [0.441, 0.443] | 0.216 [0.213, 0.218] | 0/10 [0.0%, 27.8%] | not reproduced |
| 0.45 | 10 | 0.573 [0.570, 0.575] | 0.511 [0.510, 0.512] | 0.227 [0.225, 0.230] | 0/10 [0.0%, 27.8%] | not reproduced |
| 0.6 | 10 | 0.559 [0.557, 0.560] | 0.579 [0.578, 0.580] | 0.242 [0.240, 0.243] | 0/10 [0.0%, 27.8%] | not reproduced |

#### Exit arching

| Speed | Exit (m) | n | Density ratio | Curved frame fraction | Mean unique aperture crossings | Arch hits [95% CI] | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Released | 0.8 | 30 | 1.629 [1.507, 1.751] | 0.056 [0.032, 0.080] | 0.400 [0.190, 0.610] | 0/30 [0.0%, 11.4%] | not reproduced |
| Released | 1.2 | 30 | 2.247 [2.214, 2.279] | 0.535 [0.508, 0.562] | 13.200 [12.869, 13.531] | 21/30 [52.1%, 83.3%] | reproduced |
| Released | 1.8 | 30 | 2.089 [2.064, 2.113] | 0.947 [0.931, 0.963] | 23.800 [23.499, 24.101] | 26/30 [70.3%, 94.7%] | reproduced |
| Released | 2.4 | 30 | 2.167 [2.143, 2.192] | 1.000 [1.000, 1.000] | 28.700 [28.438, 28.962] | 29/30 [83.3%, 99.4%] | reproduced |
| Faster | 0.8 | 30 | 2.253 [2.225, 2.282] | 0.614 [0.558, 0.670] | 13.900 [13.387, 14.413] | 23/30 [59.1%, 88.2%] | reproduced |
| Faster | 1.2 | 30 | 2.212 [2.186, 2.238] | 0.976 [0.962, 0.991] | 23.000 [22.551, 23.449] | 30/30 [88.6%, 100.0%] | reproduced |
| Faster | 1.8 | 30 | 2.275 [2.248, 2.302] | 1.000 [1.000, 1.000] | 26.833 [26.394, 27.273] | 30/30 [88.6%, 100.0%] | reproduced |
| Faster | 2.4 | 30 | 2.295 [2.268, 2.322] | 0.982 [0.968, 0.996] | 28.733 [28.254, 29.213] | 30/30 [88.6%, 100.0%] | reproduced |

#### Bidirectional lanes

| Speed | Length × width (m) | n | Overlap-conditioned index | Legacy second-half index | Verdict |
| --- | --- | --- | --- | --- | --- |
| Released | 16 × 3.5 | 30 | 0.396 [0.334, 0.458] | 0.090 [0.070, 0.109] | not reproduced |
| Released | 16 × 5 | 30 | 0.209 [0.178, 0.241] | 0.108 [0.079, 0.138] | not reproduced |
| Released | 24 × 3.5 | 30 | 0.374 [0.307, 0.440] | 0.136 [0.112, 0.159] | not reproduced |
| Released | 24 × 5 | 30 | 0.278 [0.224, 0.332] | 0.132 [0.106, 0.159] | not reproduced |
| Faster | 16 × 3.5 | 30 | 0.284 [0.222, 0.346] | 0.107 [0.074, 0.141] | not reproduced |
| Faster | 16 × 5 | 30 | 0.223 [0.176, 0.271] | 0.127 [0.084, 0.170] | not reproduced |
| Faster | 24 × 3.5 | 30 | 0.324 [0.259, 0.390] | 0.104 [0.073, 0.136] | not reproduced |
| Faster | 24 × 5 | 30 | 0.166 [0.124, 0.207] | 0.126 [0.084, 0.168] | not reproduced |

#### Crossing vortex

| Speed | n | Eligible time (s) | Persistent coherence | Vortex hits [95% CI] | Verdict |
| --- | --- | --- | --- | --- | --- |
| Released | 30 | 9.717 [9.431, 10.002] | 0.000 [0.000, 0.000] | 0/30 [0.0%, 11.4%] | not reproduced |
| Faster | 30 | 4.580 [4.476, 4.684] | 0.000 [0.000, 0.000] | 0/30 [0.0%, 11.4%] | not reproduced |

#### Supplementary doorway and group checks

| Speed | Aperture (m) | n | Direction reversals | Crossings/s | Oscillation hits [95% CI] | Verdict |
| --- | --- | --- | --- | --- | --- | --- |
| Released | 0.8 | 30 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0/30 [0.0%, 11.4%] | not reproduced |
| Released | 1.2 | 30 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0/30 [0.0%, 11.4%] | not reproduced |
| Released | 1.8 | 30 | 0.433 [0.200, 0.667] | 0.119 [0.111, 0.126] | 2/30 [1.8%, 21.3%] | not reproduced |
| Released | 2.4 | 30 | 3.533 [2.808, 4.259] | 0.299 [0.293, 0.306] | 24/30 [62.7%, 90.5%] | reproduced |
| Faster | 0.8 | 30 | 0.000 [0.000, 0.000] | 0.001 [-0.001, 0.003] | 0/30 [0.0%, 11.4%] | not reproduced |
| Faster | 1.2 | 30 | 1.967 [1.649, 2.284] | 0.139 [0.128, 0.151] | 22/30 [55.6%, 85.8%] | reproduced |
| Faster | 1.8 | 30 | 6.167 [5.231, 7.103] | 0.386 [0.379, 0.393] | 29/30 [83.3%, 99.4%] | reproduced |
| Faster | 2.4 | 30 | 5.800 [5.038, 6.562] | 0.480 [0.480, 0.480] | 30/30 [88.6%, 100.0%] | reproduced |

| Speed | n | Apex forward displacement (m) | Apex angle (deg) | Abreast frame fraction |
| --- | --- | --- | --- | --- |
| Released | 30 | -0.306 [-0.419, -0.194] | 66.437 [61.033, 71.842] | 0.000 [0.000, 0.000] |
| Faster | 30 | -0.435 [-0.563, -0.307] | 68.391 [61.567, 75.215] | 0.000 [0.000, 0.000] |

The centre walker trailed the outer walkers at both speeds in this three-person scenario.
