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
pedestrian force stack with the legacy-unwrapped pedestrian kernel
(`legacy_unwrapped_v1`) and a 0.1 s timestep. All #10533 measurements and
verdicts below apply to this kernel in the pedestrian-only development scenes.
The benchmark selects `wrapped_v2`, which this study did not measure.
The scenes used explicit initial states and goals without a robot, population
respawns or benchmark route management. The released-calibration speed cap was 0.65 m/s. Faster
sensitivity cells reused the historical 1.3 m/s calibration with a 0.2 m/s
spread for the existing scenes and a homogeneous cap for crossing and group
scenes. Their results describe the speed intervention only.

The study reused the corrected release builders and order parameters for exits,
doorways and lanes. It follows the measurement goals of #10074 (V3/V4, V6 and V7)
where the designs overlap. The companion #10075 harness is outside the pinned
tree. [Earlier corrected-wall replay](../issue_10056_wall_order_2026-09/README.md)

### Measures and verdict rules

- **Fundamental diagram.** Mean count divided by area and person-time-weighted forward
  speed in the central 5 m × 4 m section. Walkers start in a 16 m × 4 m patch in
  a straight corridor with no recycling. Exclude the first 3 s as warm-up. Check
  stationarity with paired late-minus-early changes in density and speed for
  [6.5, 10] s versus [3, 6.5) s. Report speed relative to the 0.65 m/s release cap
  and in m/s. Compare episode speed-minus-reference-bound differences at the
  episode's attained local density. The Seyfried comparison is confined to
  `1 < rho < 5 people/m²` and the fitted speed domain of 0.1–1.0 m/s. The envelope
  inverts `rho = 1 / ((0.36 + 1.06 v) (0.46 + beta v))` using the two published
  effective width coefficients `beta = 0.05 s` and `0.30 s`. Weidmann's planar
  curve provides a point comparator at all six densities. A band verdict
  requires a comparison for every episode and intervals that resolve whether
  the two signed differences place the cell inside or outside the band.
  [Seyfried et al. (2005), Eq. 2 and Fig. 8](https://arxiv.org/abs/physics/0506170)
- **Head-on.** Interpolate the signed lateral centre gap during approach and
  at the first longitudinal position exchange. A negative gap means the
  walkers switched sides relative to their starting offset. A centred start
  has no reference side. The original encounter rubric requires at least
  0.10 m mean lateral deflection, at least 0.80 m continuous minimum centre
  separation between steps, both walkers departing the encounter and neither
  leaving the walls. The 0.80 m diameter is twice the release collision-accounting
  `ped_radius` of 0.40 m. The force backend's 0.35 m `agent_radius` gives a
  separate 0.70 m overlap comparison. Huber et al. measure turning onset
  against a prescribed interferer. [Huber et al. (2014)](https://doi.org/10.1371/journal.pone.0089589)
- **Exit front curvature.** In the last 25 s, find the closest upstream
  pedestrian in the centre band and in each flank, within 4 m upstream
  and 3 m laterally of the exit. A frame counts as curved when both flanks
  sit at least 0.20 m behind the central front. A hit requires curvature
  in at least half the frames and a legacy concentration ratio of at least
  2.0. That ratio uses a longitudinal strip count divided by a disc area,
  relative to bulk density estimated from the position envelope. For the
  2.4 m released-speed aperture, rerun with no jambs and separately with
  the pedestrian-pedestrian force set to zero.
- **Lanes.** Measure absolute direction–lateral position correlation in the
  central 8 m when at least three walkers per direction are progressing above
  0.10 m/s and the two directions' longitudinal ranges overlap. Require
  at least 1 s of overlap per episode and 15 eligible episodes per cell.
  The clear-lane cut of 0.50 is the repository's `LANE_SEGREGATION_CLEAR`.
  Symmetric alternating lanes can cancel the correlation. Report purity as
  the sum of absolute directional count imbalances in six equal corridor
  bands, divided by occupancy across those same eligible frames. The null
  uses the same initial conditions with the pedestrian-pedestrian force set
  to zero. Report differences across paired eligible episodes. The
  full-trajectory second-half index is a separate legacy diagnostic.
- **Crossing vortex.** Project out each stream's original forward velocity
  and compute the signed tangential moment in each quadrant within 0.25–2.5 m
  of the crossing centre. Divide by the sum of radius times speed cap for the
  corresponding quadrant. Require a common sign and score of at least 0.15
  for 2 s continuously with all quadrants occupied and at least two walkers
  from each stream. Require 15 eligible episodes. At the released speed cap,
  the synthetic symmetric ring at about 1 m radius detects rigid rotation of
  0.20 rad/s in either direction and misses 0.15 rad/s. Sensitivity depends
  on radius, stream membership and speed cap. The 0.15 score cut is
  study-defined. Diagonal stripes are the documented crossing-flow pattern
  and were not tested. [Cividini et al., EPL 102, 20002 (2013)](https://arxiv.org/abs/1209.1529)
- **Supplementary checks.** Doorway reversals count sign changes in nonzero
  one-second aperture-crossing balances. At least two reversals constitutes
  a hit. Match each aperture and speed to a control with the same initial
  conditions and the pedestrian-pedestrian force set to zero. A doorway cell
  meets the criterion above the null when the interaction Wilson interval is
  entirely above a 50% hit rate and the null interval is entirely below it.
  Frequent hits in the null can arise from independent crossings in both
  directions. For the three-person group, report the middle walker's forward
  displacement relative to the wings, the apex angle, and the proportion
  of frames from 4 to 12 s with both wings within 0.20 m longitudinally of
  the middle walker.

Intervals are pointwise 95% Student intervals across episodes or paired episode
differences, and Wilson intervals for event fractions. A binary-pattern verdict
requires the Wilson interval to resolve a 50% event rate. Each cell has its own
inference and there is no family-wise correction. A cell can be **not measurable**
when the comparison lacks coverage or its interval fails to resolve the criterion.
The published reference envelope has no associated coverage probability.

The speed and density observations come from a finite planar corridor window.
Seyfried's underlying experiment was periodic and single-file. Some high-population
cells start with intersecting 0.40 m discs and the legacy plant evolves them
without a non-penetration constraint. The comparisons are diagnostic at the
measured densities.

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

The constructed controls in `test_rsf10533_controls.py` cover out-of-domain
density comparisons, warm-up exclusion and measured drift, crossing and
overlap geometry, curved versus flat or dilute exit fronts, segregated versus
mixed lane bands, rigid rotation versus straight flow and subthreshold
rotation, doorway reversals, and abreast versus V-shaped groups.
Use `--doorway-only` to acquire just the doorway cells and their paired controls.
The archive manifest records the plant's resolved pedestrian kernel.

### Results

These results use the 0.0.8 plant's default legacy-unwrapped pedestrian kernel.
The refreshed archive covers all 1,250 episodes, including 300 matched
control episodes. The SHA-256 digest of its `SHA256SUMS` inventory is
`1b3e479c41dbce4aefc45b01530447148ec465b23199f135afa606bade8fc679`.
The acquisition used six single-threaded workers and took
48.10 s wall and 274.62 CPU s.
The kernel provenance addendum binds the resolved rule to the two earlier
archive inventories without changing those inventories. Its manifest SHA-256
is `b449d4be24a3ae85ed5cb0695fed579415f807cec694ebdf9b37832c6c9b6655`.

| Pattern | Released-speed observations | Verdict |
| --- | --- | --- |
| Fundamental diagram | Weak speed response in a transient window. Speeds below the Seyfried band at the two in-domain densities. | not established on the experiment code |
| Head-on | All pairs passed and departed. All non-centred pairs switched sides. Every pair overlapped under the 0.80 m collision convention. | Overlap-free passage not established on the experiment code |
| Exit front | Convex upstream fronts at 1.2–2.4 m. The room remained blocked at 0.8 m. | Convex-front criterion met at 1.2–2.4 m |
| Bidirectional lanes | All clear-lane index upper bounds below 0.50. Band purity above the no-interaction null in each released-speed corridor. | Segregation present but below the repository cut |
| Crossing vortex | 0/30 persistent four-quadrant rotation hits. Diagonal stripes were not tested. | Persistent rotation not established on the experiment code |

#### Speed versus density

Mean forward speed fell about 5%, from 0.588 to 0.558 m/s (0.904 to 0.858 of
the release cap), over the attained 0.160–1.440 people/m² endpoint range. Weidmann's
curve fell about 38%, from 1.340 to 0.834 m/s. The 0.65 m/s cap constrains attainable
absolute speed and lies below the mean lower Seyfried bound in both comparable cells.
The normalized speeds show the weak density response within that cap. Reference
columns average the episode-specific values at the measured densities.

| n | Attained density (people/m²) | Speed (m/s) | Speed / cap | Seyfried band (m/s) | Speed minus lower bound (m/s) | Weidmann (m/s) | Speed minus Weidmann (m/s) | Band verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 10 | 0.160 [0.157, 0.162] | 0.588 [0.586, 0.589] | 0.904 | — | — | 1.340 | -0.752 [-0.754, -0.751] | not measurable |
| 10 | 0.414 [0.396, 0.431] | 0.601 [0.597, 0.605] | 0.924 | — | — | 1.321 | -0.720 [-0.726, -0.715] | not measurable |
| 10 | 0.671 [0.653, 0.688] | 0.580 [0.575, 0.586] | 0.893 | — | — | 1.230 | -0.649 [-0.656, -0.643] | not measurable |
| 10 | 0.943 [0.938, 0.949] | 0.568 [0.565, 0.572] | 0.874 | — | — | 1.089 | -0.520 [-0.526, -0.515] | not measurable |
| 10 | 1.197 [1.175, 1.220] | 0.561 [0.556, 0.567] | 0.864 | 0.791–1.000 | -0.230 [-0.244, -0.215] | 0.954 | -0.392 [-0.404, -0.380] | not established on the experiment code |
| 10 | 1.440 [1.433, 1.447] | 0.558 [0.554, 0.561] | 0.858 | 0.657–0.951 | -0.100 [-0.102, -0.097] | 0.834 | -0.276 [-0.279, -0.274] | not established on the experiment code |

The late-minus-early density intervals all exclude zero, with decreases of
0.022–0.161 people/m². Four of six speed intervals also exclude zero. The open
corridor therefore provides a transient measurement even after the initial
3 s warm-up.

| Attained density (people/m²) | Late minus early density (people/m²) | Late minus early speed (m/s) |
| --- | --- | --- |
| 0.160 | -0.022 [-0.031, -0.014] | 0.052 [0.044, 0.060] |
| 0.414 | -0.026 [-0.043, -0.009] | -0.005 [-0.014, 0.003] |
| 0.671 | -0.065 [-0.080, -0.049] | -0.015 [-0.023, -0.007] |
| 0.943 | -0.082 [-0.091, -0.073] | -0.005 [-0.011, 0.002] |
| 1.197 | -0.114 [-0.124, -0.104] | -0.008 [-0.009, -0.006] |
| 1.440 | -0.161 [-0.174, -0.148] | -0.013 [-0.018, -0.008] |

The unpublished PATREP periodic-corridor replication used
`legacy_unwrapped_v1`. Its report describes a stationary window. After
excluding 40 s of warm-up, run means
across 0.50–2.50 people/m² showed an endpoint fall of 0.020 m/s (paired 95% CI
0.017–0.023), compared with a 0.847 m/s Weidmann fall. Its largest absolute
first-to-last 20 s speed change was 0.00133 m/s and every paired drift interval
lay within ±0.00378 m/s. Density stayed at its assigned level. The replication
was within the Seyfried conversions at 1.70 people/m² and above both at 2.50,
where it also exceeded Weidmann.
These unpublished results are context for interpreting the transient #10533
corridor measurements. Corroboration requires a publicly inspectable artifact.

#### Head-on encounters

Walkers were already drawn toward each other's starting lines at about 11 m
longitudinal separation.
All 40 non-centred pairs switched sides. At a 0.60 m initial offset the mean gap
reached zero at 3.44 m longitudinal separation. Pairs passed at about 0.56–0.61 m
lateral separation, on the opposite side for every non-centred start. All
50 pairs passed and both walkers departed within the walls. All met the
deflection criterion (cell means 0.309–0.579 m). The 0.80 m collision disc was
the sole failing component of the original rubric. All 50 pairs also overlapped
if evaluated at the force backend's 0.70 m diameter.

| Initial offset (m) | Lateral gap at 11 m | At 6 m | At 3 m | Longitudinal gap at switch (m) | Absolute passing gap (m) | Swapped sides | Overlap depth at 0.80 m | Overlap at 0.80 m | Overlap at 0.70 m |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | — | — | — | — | 0.610 [0.608, 0.613] | — | 0.190 [0.188, 0.192] | 10/10 | 10/10 |
| 0.15 | 0.132 | 0.030 | -0.101 | 5.074 [5.056, 5.092] | 0.595 [0.594, 0.596] | 10/10 | 0.205 [0.204, 0.206] | 10/10 | 10/10 |
| 0.3 | 0.264 | 0.083 | -0.086 | 4.272 [4.257, 4.287] | 0.584 [0.582, 0.587] | 10/10 | 0.216 [0.213, 0.218] | 10/10 | 10/10 |
| 0.45 | 0.396 | 0.136 | -0.068 | 3.788 [3.774, 3.801] | 0.573 [0.570, 0.575] | 10/10 | 0.227 [0.225, 0.230] | 10/10 | 10/10 |
| 0.6 | 0.527 | 0.187 | -0.048 | 3.437 [3.425, 3.449] | 0.559 [0.557, 0.560] | 10/10 | 0.242 [0.240, 0.243] | 10/10 | 10/10 |

The unpublished PATREP head-on replication used `legacy_unwrapped_v1` in a
different corridor and offset design. Its report records passage, departure
and overlap under both release radius conventions for all 50 pairs.

#### Exit front curvature

A convex upstream front formed at released speed at apertures of 1.2–2.4 m.
At 2.4 m the full criterion fired in 29/30 runs and curvature occupied the
entire measured window. Removing the jambs left the concentration ratio above
2.0, while curvature fell to 21% of frames and the combined criterion never
fired. Removing pedestrian-pedestrian force also yielded zero hits.

The 0.8 m opening equals the 0.80 m collision-disc diameter. It blocked room
clearance in all 30 runs, and 19/30 had zero forward aperture crossings.
A mean 0.4 of 40 pedestrians crossed at
least once in 50 s. The closest walker in the aperture band ended a mean
0.59 m upstream. The goal sits on the aperture plane and draws walkers back
toward it. Centre crossings measure passage through the plane. The front
criterion measures curvature and concentration and does not diagnose clogging
arches.

| Speed | Exit (m) | Density ratio | Curved frame fraction | Mean unique aperture crossings | Convex-front hits [95% CI] | Verdict |
| --- | --- | --- | --- | --- | --- | --- |
| Released | 0.8 | 1.629 [1.507, 1.751] | 0.056 [0.032, 0.080] | 0.400 [0.190, 0.610] | 0/30 [0.0%, 11.4%] | not established on the experiment code |
| Released | 1.2 | 2.247 [2.214, 2.279] | 0.535 [0.508, 0.562] | 13.200 [12.869, 13.531] | 21/30 [52.1%, 83.3%] | criterion met |
| Released | 1.8 | 2.089 [2.064, 2.113] | 0.947 [0.931, 0.963] | 23.800 [23.499, 24.101] | 26/30 [70.3%, 94.7%] | criterion met |
| Released | 2.4 | 2.167 [2.143, 2.192] | 1.000 [1.000, 1.000] | 28.700 [28.438, 28.962] | 29/30 [83.3%, 99.4%] | criterion met |
| Faster | 0.8 | 2.253 [2.225, 2.282] | 0.614 [0.558, 0.670] | 13.900 [13.387, 14.413] | 23/30 [59.1%, 88.2%] | criterion met |
| Faster | 1.2 | 2.212 [2.186, 2.238] | 0.976 [0.962, 0.991] | 23.000 [22.551, 23.449] | 30/30 [88.6%, 100.0%] | criterion met |
| Faster | 1.8 | 2.275 [2.248, 2.302] | 1.000 [1.000, 1.000] | 26.833 [26.394, 27.273] | 30/30 [88.6%, 100.0%] | criterion met |
| Faster | 2.4 | 2.295 [2.268, 2.322] | 0.982 [0.968, 0.996] | 28.733 [28.254, 29.213] | 30/30 [88.6%, 100.0%] | criterion met |

| Released 2.4 m control | Density ratio | Curved frame fraction | Convex-front hits [95% CI] |
| --- | --- | --- | --- |
| without jambs | 2.797 [2.769, 2.825] | 0.213 [0.186, 0.240] | 0/30 [0.0%, 11.4%] |
| without pedestrian force | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0/30 [0.0%, 11.4%] |

#### Bidirectional lanes

Each run was one finite pass of 12 against 12 walkers without recycling.
At released speed the overlap-conditioned mean index was 0.209–0.396
against 0.152–0.173 with no pedestrian-pedestrian force. The paired index
interval excluded zero in three of four corridors. Six-band purity was
0.480–0.620 against 0.175–0.207, with all four paired purity intervals
above zero. All correlation upper bounds stayed below the repository cut,
so clear lanes by that criterion were not established on the experiment code.
The constructed symmetric three-band control had purity 1 and correlation 0.
The full-trajectory legacy index was 0.090–0.136 at released speed and
0.104–0.126 in the faster sensitivity runs.

For the released-speed 16 × 5 m cell, remeasurement of all 30 stored
trajectories in the original checksum-verified archive confirmed the
overlap-conditioned index of 0.209 [0.178, 0.241] and band purity of
0.480 [0.450, 0.511]. The independent review reports a separate acquisition
at 0.289 [0.235, 0.343]. The archived row is specific to its original
episodes.

| Speed | Length × width (m) | Index | Null index | Paired index change | Band purity | Null purity | Paired purity change |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Released | 16 × 3.5 | 0.396 [0.334, 0.458] | 0.152 | 0.244 [0.171, 0.316] | 0.567 [0.539, 0.594] | 0.175 | 0.391 [0.343, 0.440] |
| Released | 16 × 5 | 0.209 [0.178, 0.241] | 0.154 | 0.055 [-0.004, 0.114] | 0.480 [0.450, 0.511] | 0.175 | 0.305 [0.242, 0.368] |
| Released | 24 × 3.5 | 0.374 [0.307, 0.440] | 0.171 | 0.203 [0.121, 0.284] | 0.620 [0.594, 0.646] | 0.207 | 0.413 [0.367, 0.459] |
| Released | 24 × 5 | 0.278 [0.224, 0.332] | 0.173 | 0.105 [0.035, 0.175] | 0.567 [0.516, 0.617] | 0.207 | 0.360 [0.302, 0.417] |
| Faster | 16 × 3.5 | 0.284 [0.222, 0.346] | 0.167 | 0.117 [0.057, 0.177] | 0.528 [0.494, 0.561] | 0.182 | 0.346 [0.295, 0.397] |
| Faster | 16 × 5 | 0.223 [0.176, 0.271] | 0.165 | 0.059 [-0.003, 0.120] | 0.419 [0.382, 0.456] | 0.182 | 0.237 [0.195, 0.280] |
| Faster | 24 × 3.5 | 0.324 [0.259, 0.390] | 0.183 | 0.142 [0.064, 0.219] | 0.634 [0.603, 0.665] | 0.212 | 0.423 [0.372, 0.473] |
| Faster | 24 × 5 | 0.166 [0.124, 0.207] | 0.182 | -0.017 [-0.078, 0.044] | 0.525 [0.470, 0.580] | 0.212 | 0.313 [0.239, 0.388] |

#### Crossing vortex

The screen found no persistent four-quadrant rotation at the coherence
corresponding to about 0.20 rad/s in the released-speed calibration. The
threshold describes the calibrated synthetic geometry. No diagonal-stripe
measure was applied.

| Speed | n | Eligible time (s) | Persistent coherence | Vortex hits [95% CI] | Verdict |
| --- | --- | --- | --- | --- | --- |
| Released | 30 | 9.717 [9.431, 10.002] | 0.000 | 0/30 [0.0%, 11.4%] | not established on the experiment code |
| Faster | 30 | 4.580 [4.476, 4.684] | 0.000 | 0/30 [0.0%, 11.4%] | not established on the experiment code |

#### Supplementary doorway and group checks

The separate doorway archive contains eight geometry-speed cells, each with
30 paired interaction and control episodes (480 total). Its manifest records
`legacy_unwrapped_v1`. Its `SHA256SUMS` inventory digest is
`8f6d69ba32a74d11dc4dbd8090d5de5928b9964f563fd77434d9131e7ffe2aa2`.
At the 2.4 m released-speed aperture the detector fired in 24/30 interaction
episodes and 29/30 no-interaction controls. The 1.2 m faster cell met the
criterion above its matched null. At the 2.4 m faster aperture, the null
interval spans the 50% hit-rate threshold.

| Speed | Aperture (m) | Direction reversals | Crossings/s | Interaction hits [95% CI] | Null reversals | Null hits [95% CI] | Verdict against matched null |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Released | 0.8 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0/30 [0.0%, 11.4%] | 0.000 [0.000, 0.000] | 0/30 [0.0%, 11.4%] | not established on the experiment code |
| Released | 1.2 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0/30 [0.0%, 11.4%] | 0.000 [0.000, 0.000] | 0/30 [0.0%, 11.4%] | not established on the experiment code |
| Released | 1.8 | 0.433 [0.200, 0.667] | 0.119 [0.111, 0.126] | 2/30 [1.8%, 21.3%] | 0.000 [0.000, 0.000] | 0/30 [0.0%, 11.4%] | not established on the experiment code |
| Released | 2.4 | 3.533 [2.808, 4.259] | 0.299 [0.293, 0.306] | 24/30 [62.7%, 90.5%] | 3.567 [3.070, 4.064] | 29/30 [83.3%, 99.4%] | not established on the experiment code |
| Faster | 0.8 | 0.000 [0.000, 0.000] | 0.001 [-0.001, 0.003] | 0/30 [0.0%, 11.4%] | 0.000 [0.000, 0.000] | 0/30 [0.0%, 11.4%] | not established on the experiment code |
| Faster | 1.2 | 1.967 [1.649, 2.284] | 0.139 [0.128, 0.151] | 22/30 [55.6%, 85.8%] | 0.067 [-0.028, 0.161] | 0/30 [0.0%, 11.4%] | criterion met above matched null |
| Faster | 1.8 | 6.167 [5.231, 7.103] | 0.386 [0.379, 0.393] | 29/30 [83.3%, 99.4%] | 3.767 [3.149, 4.384] | 29/30 [83.3%, 99.4%] | not established on the experiment code |
| Faster | 2.4 | 5.800 [5.038, 6.562] | 0.480 [0.480, 0.480] | 30/30 [88.6%, 100.0%] | 2.467 [1.941, 2.992] | 19/30 [45.5%, 78.1%] | not measurable |

| Speed | n | Apex forward displacement (m) | Apex angle (deg) | Abreast frame fraction |
| --- | --- | --- | --- | --- |
| Released | 30 | -0.306 [-0.419, -0.194] | 66.437 [61.033, 71.842] | 0.000 [0.000, 0.000] |
| Faster | 30 | -0.435 [-0.563, -0.307] | 68.391 [61.567, 75.215] | 0.000 [0.000, 0.000] |

The centre walker trailed the outer walkers at both speeds in this three-person scenario.
